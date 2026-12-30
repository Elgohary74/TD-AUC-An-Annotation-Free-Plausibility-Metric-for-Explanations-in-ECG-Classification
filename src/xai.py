"""Attribution methods, Lead Contribution Profiles (LCP), TD-AUC, deletion faithfulness,
and model-randomisation sanity checks.

Includes targeted revision utilities:
- Full 2x2 lead-deletion ablation ({zero-fill, NORM-replace} x {signed, magnitude}),
  computed separately for MI-only and pooled cohorts with configurable random baselines.
- Multi-initialisation randomisation sanity check (including optional KernelSHAP/LIME).
- KernelSHAP / LIME sample-count convergence check.
- Integrated Gradients convergence-delta audit.
"""
import json
import os
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata

from .data import CLASSES, LEADS, TERRITORIES
from .features_xgb import extract_features, feature_lead_index
from .metrics import auc_safe, bootstrap_ci, sigmoid
from .models import build_model
from .train import get_device

XAI_CFG = dict(
    n_win=10,                        # 1-s segments -> 12 leads x 10 = 120 lead-segments
    n_mi_per_cohort=150, n_cd_per_cohort=100, seed=0,
    grad_bs=16, ig_steps=32, ig_ibs=128, sg_n=16, sg_bs=8, sg_std=1.0,
    ks_samples=300, lime_samples=300, ppe=64,
    del_rand=20, sanity_n=150, n_examples=2,
)
GRAD_METHODS = ['saliency', 'gxi', 'ig', 'smoothgrad', 'deeplift']
PERT_METHODS = ['occlusion', 'kernelshap', 'lime']
UNSIGNED = {'saliency', 'smoothgrad', 'attention', 'energy'}
METHOD_ORDER = GRAD_METHODS + PERT_METHODS + ['treeshap', 'attention', 'prototype', 'energy']
METHOD_DISPLAY = {
    'saliency': 'Saliency', 'gxi': 'Grad×Input', 'ig': 'Integrated Gradients', 'smoothgrad': 'SmoothGrad',
    'deeplift': 'DeepLIFT', 'occlusion': 'Occlusion', 'kernelshap': 'KernelSHAP', 'lime': 'LIME',
    'treeshap': 'TreeSHAP', 'attention': 'Attention rollout', 'prototype': 'Prototype-IG',
    'energy': 'Input energy (control)',
}
METHOD_FAMILY = {
    'saliency': 'G', 'gxi': 'G', 'ig': 'G', 'smoothgrad': 'G', 'deeplift': 'G',
    'occlusion': 'P', 'kernelshap': 'P', 'lime': 'P',
    'treeshap': 'T', 'attention': 'I', 'prototype': 'I', 'energy': 'C',
}


def methods_for(name):
    if name == 'xgb_features':
        return PERT_METHODS + ['treeshap', 'energy']
    m = GRAD_METHODS + PERT_METHODS
    if name == 'sa_transformer_ae':
        m = m + ['attention']
    if name == 'protoecg1d':
        m = m + ['prototype']
    return m + ['energy']


def select_xai_samples(data, xai_root, cfg=XAI_CFG):
    """Fixed explanation set shared by all models: test-fold ECGs of the four territory cohorts."""
    path = os.path.join(xai_root, 'samples.json')
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    rng = np.random.default_rng(cfg['seed'])
    out = dict(idx=[], target=[], task=[], cohort=[])
    for tname, terr in TERRITORIES.items():
        tcls = CLASSES.index(terr['target'])
        cap = cfg['n_mi_per_cohort'] if tname == 'MI' else cfg['n_cd_per_cohort']
        col = data.meta[f'cohort_{tname}'].astype(str).values
        for coh in (terr['pos'], terr['neg']):
            cand = data.te[(col[data.te] == coh) & (data.Y[data.te, tcls] == 1)]
            if len(cand) > cap:
                cand = np.sort(rng.choice(cand, cap, replace=False))
            out['idx'] += [int(i) for i in cand]
            out['target'] += [tcls] * len(cand)
            out['task'] += [tname] * len(cand)
            out['cohort'] += [coh] * len(cand)
            print(f'[xai] cohort {tname}/{coh}: {len(cand)} test ECGs')
    with open(path, 'w') as f:
        json.dump(out, f)
    return out


class TorchPredictor:
    def __init__(self, model, device, bs=256):
        self.model, self.device, self.bs = model.eval().to(device), device, bs

    @torch.no_grad()
    def margin_np(self, X):
        out = []
        for i in range(0, len(X), self.bs):
            xb = torch.as_tensor(np.ascontiguousarray(X[i:i + self.bs]), dtype=torch.float32, device=self.device)
            out.append(self.model(xb).float().cpu().numpy())
        return np.concatenate(out)

    def prob_np(self, X):
        return sigmoid(self.margin_np(X))

    def forward_t(self, x):
        return self.model(x)


class XGBPredictor:
    def __init__(self, run_dir):
        import xgboost as xgb
        self.xgb, self.device, self.model, self.boosters = xgb, torch.device('cpu'), None, []
        for c in CLASSES:
            b = xgb.Booster()
            b.load_model(os.path.join(run_dir, f'booster_{c}.json'))
            b.set_param({'device': 'cpu'})
            self.boosters.append(b)

    def margin_np(self, X):
        dm = self.xgb.DMatrix(extract_features(X))
        return np.stack([b.predict(dm, output_margin=True) for b in self.boosters], 1).astype(np.float32)

    def prob_np(self, X):
        return sigmoid(self.margin_np(X))

    def forward_t(self, x):
        return torch.from_numpy(self.margin_np(x.detach().cpu().numpy())).to(x.device)


def load_predictor(name, run_root, seed, device):
    rd = os.path.join(run_root, f'{name}_s{seed}')
    if name == 'xgb_features':
        return XGBPredictor(rd)
    model = build_model(name)
    model.load_state_dict(torch.load(os.path.join(rd, 'final.pt'), map_location=device))
    return TorchPredictor(model, device)


def block_reduce(A, n_win):
    n, L, T = A.shape
    w = T // n_win
    a = A[:, :, :w * n_win].reshape(n, L, n_win, w)
    return a.sum(-1), np.abs(a).sum(-1)


def block_ids(T, n_win, L=12):
    t = np.minimum(np.arange(T) // (T // n_win), n_win - 1)
    return (np.arange(L)[:, None] * n_win + t[None, :]).astype(np.int64)


def lead_profile(M):
    """LCP: share of attribution magnitude per lead (rows sum to 1)."""
    m = M.sum(-1)
    return m / (m.sum(1, keepdims=True) + 1e-12)


def _grad_attr(method, model, X, targets, device, cfg):
    from captum.attr import Saliency, InputXGradient, IntegratedGradients, NoiseTunnel, DeepLift
    model.eval()
    out = np.zeros(X.shape, np.float32)
    bs = cfg['grad_bs']
    has_rnn = any(isinstance(m, nn.RNNBase) for m in model.modules())
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], device=device).requires_grad_(True)
        t = torch.as_tensor(targets[i:i + bs], device=device).long()
        z = torch.zeros_like(x)
        with torch.backends.cudnn.flags(enabled=not has_rnn):
            if method == 'saliency':
                a = Saliency(model).attribute(x, target=t, abs=True)
            elif method == 'gxi':
                a = InputXGradient(model).attribute(x, target=t)
            elif method == 'ig':
                a = IntegratedGradients(model).attribute(
                    x, baselines=z, target=t, n_steps=cfg['ig_steps'], internal_batch_size=cfg['ig_ibs']
                )
            elif method == 'smoothgrad':
                a = NoiseTunnel(Saliency(model)).attribute(
                    x, nt_type='smoothgrad', nt_samples=cfg['sg_n'],
                    nt_samples_batch_size=cfg['sg_bs'], stdevs=cfg['sg_std'], target=t, abs=True,
                )
            elif method == 'deeplift':
                a = DeepLift(model).attribute(x, baselines=z, target=t)
            else:
                raise ValueError(method)
        out[i:i + bs] = a.detach().float().cpu().numpy()
    return out


def ig_convergence_deltas(model, X, targets, device, n_steps=32, bs=16, internal_bs=128):
    """Audit Integrated Gradients approximation error (Captum convergence delta)."""
    from captum.attr import IntegratedGradients
    model.eval()
    deltas = []
    has_rnn = any(isinstance(m, nn.RNNBase) for m in model.modules())
    ig = IntegratedGradients(model)
    for i in range(0, len(X), bs):
        x = torch.as_tensor(X[i:i + bs], device=device).requires_grad_(True)
        t = torch.as_tensor(targets[i:i + bs], device=device).long()
        z = torch.zeros_like(x)
        with torch.backends.cudnn.flags(enabled=not has_rnn):
            _, d = ig.attribute(
                x, baselines=z, target=t, n_steps=n_steps,
                internal_batch_size=internal_bs, return_convergence_delta=True,
            )
        deltas.append(d.detach().float().cpu().numpy())
    deltas = np.concatenate(deltas)
    abs_d = np.abs(deltas)
    return dict(
        n_steps=int(n_steps),
        mean_abs_delta=float(abs_d.mean()),
        median_abs_delta=float(np.median(abs_d)),
        p95_abs_delta=float(np.percentile(abs_d, 95)),
    )


class _ProtoSimilarity(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.similarities(x)


def _proto_attr(model, X, targets, device, cfg):
    wrap = _ProtoSimilarity(model)
    sims = TorchPredictor(wrap, device).margin_np(X)
    ppc = model.ppc
    top = np.array([t * ppc + int(np.argmax(sims[i, t * ppc:(t + 1) * ppc])) for i, t in enumerate(targets)])
    return _grad_attr('ig', wrap, X, top, device, cfg), top


@torch.no_grad()
def _attention_rollout(model, X, device, bs=32):
    model.eval()
    model.set_store_attention(True)
    out = np.zeros(X.shape, np.float32)
    try:
        for i in range(0, len(X), bs):
            model(torch.as_tensor(X[i:i + bs], device=device))
            R = None
            for blk in model.blocks:
                a = blk.att.float()
                a = 0.5 * a + 0.5 * torch.eye(a.shape[-1], device=a.device)
                a = a / a.sum(-1, keepdim=True)
                R = a if R is None else a @ R
            r = R[:, 0, 1:].reshape(-1, model.leads, model.P)
            out[i:i + bs] = (r.repeat_interleave(model.patch, -1) / model.patch).cpu().numpy()
    finally:
        model.set_store_attention(False)
    return out


def _occlusion(pred, X, targets, cfg):
    n, L, T = X.shape
    W = cfg['n_win']
    w = T // W
    base = pred.margin_np(X)[np.arange(n), targets]
    V = np.zeros((n, L, W), np.float32)
    for i in range(n):
        xb = np.repeat(X[i:i + 1], L * W, 0)
        for l in range(L):
            for k in range(W):
                xb[l * W + k, l, k * w:(k + 1) * w] = 0.0
        V[i] = (base[i] - pred.margin_np(xb)[:, targets[i]]).reshape(L, W)
    return V


def _lime_kernel(original_inp, perturbed_inp, perturbed_interpretable_inp, **kwargs):
    z = perturbed_interpretable_inp.float()
    cos = torch.sqrt(z.sum() / z.numel())
    return torch.exp(-((1.0 - cos) ** 2) / 0.25 ** 2)


def _captum_perturb(method, pred, X, targets, cfg):
    from captum.attr import KernelShap, Lime
    from captum._utils.models.linear_model import SkLearnRidge
    n, L, T = X.shape
    W = cfg['n_win']
    w = T // W
    mask = torch.as_tensor(block_ids(T, W, L)[None], device=pred.device)
    if method == 'kernelshap':
        expl, ns = KernelShap(pred.forward_t), cfg['ks_samples']
    else:
        expl = Lime(pred.forward_t, interpretable_model=SkLearnRidge(alpha=1.0), similarity_func=_lime_kernel)
        ns = cfg['lime_samples']
    V = np.zeros((n, L, W), np.float32)
    for i in range(n):
        x = torch.as_tensor(X[i:i + 1], device=pred.device)
        a = expl.attribute(
            x, baselines=0.0, target=int(targets[i]), feature_mask=mask,
            n_samples=ns, perturbations_per_eval=cfg['ppe'],
        )
        V[i] = a[0].detach().float().cpu().numpy().reshape(L, W, w)[:, :, 0]
    return V


def _treeshap(pred, X, targets):
    Fe = extract_features(X)
    lead_of = feature_lead_index()
    phi = np.zeros(Fe.shape, np.float32)
    for c in np.unique(targets):
        sel = targets == c
        phi[sel] = pred.boosters[c].predict(pred.xgb.DMatrix(Fe[sel]), pred_contribs=True)[:, :-1]
    Ls = np.stack([phi[:, lead_of == l].sum(1) for l in range(12)], 1)
    La = np.stack([np.abs(phi[:, lead_of == l]).sum(1) for l in range(12)], 1)
    gfrac = np.abs(phi[:, lead_of < 0]).sum(1) / (np.abs(phi).sum(1) + 1e-12)
    return Ls, La, gfrac


def compute_attributions(method, pred, X, targets, cfg):
    W = cfg['n_win']
    w = X.shape[-1] // W
    extra = {}
    if method in GRAD_METHODS:
        A = _grad_attr(method, pred.model, X, targets, pred.device, cfg)
    elif method == 'prototype':
        A, extra['top_proto'] = _proto_attr(pred.model, X, targets, pred.device, cfg)
    elif method == 'attention':
        A = _attention_rollout(pred.model, X, pred.device)
    elif method == 'energy':
        A = np.abs(X).astype(np.float32)
    elif method in PERT_METHODS:
        V = _occlusion(pred, X, targets, cfg) if method == 'occlusion' else _captum_perturb(method, pred, X, targets, cfg)
        return V, np.abs(V), np.repeat(V, w, axis=-1) / w, extra
    elif method == 'treeshap':
        Ls, La, extra['global_frac'] = _treeshap(pred, X, targets)
        return np.repeat(Ls[:, :, None] / W, W, -1), np.repeat(La[:, :, None] / W, W, -1), None, extra
    else:
        raise ValueError(method)
    S, M = block_reduce(A, W)
    return S, M, A, extra


def deletion_curves(pred, X, targets, orders, unit, cfg, chunk=16):
    n, L, T = X.shape
    W = cfg['n_win']
    w = T // W
    K = orders.shape[1]
    steps = np.arange(K + 1) if unit == 'lead' else np.unique(np.linspace(0, K, 21).round().astype(int))
    out = np.zeros((n, len(steps)), np.float32)
    for i0 in range(0, n, chunk):
        rows = np.arange(i0, min(n, i0 + chunk))
        batch = np.repeat(X[rows], len(steps), axis=0)
        for r, i in enumerate(rows):
            for s, k in enumerate(steps):
                xb = batch[r * len(steps) + s]
                for u in orders[i, :k]:
                    if unit == 'lead':
                        xb[u] = 0.0
                    else:
                        l, b = divmod(int(u), W)
                        xb[l, b * w:(b + 1) * w] = 0.0
        p = pred.prob_np(batch).reshape(len(rows), len(steps), -1)
        out[rows] = p[np.arange(len(rows)), :, targets[rows]]
    return out, steps / K


def _area(curves, x):
    return ((curves[:, 1:] + curves[:, :-1]) / 2 * np.diff(x)[None]).sum(1)


def random_deletion_reference(pred, X, targets, cfg, seed=0):
    rng = np.random.default_rng(seed)
    ref = {}
    for unit, K in (('lead', 12), ('block', 12 * cfg['n_win'])):
        areas = []
        for _ in range(cfg['del_rand']):
            orders = np.stack([rng.permutation(K) for _ in range(len(X))])
            c, x = deletion_curves(pred, X, targets, orders, unit, cfg)
            areas.append(_area(c, x))
        ref[unit] = np.mean(areas, 0)
    return ref


def territory_metrics(lcp, cohorts, n_boot=1000, seed=0):
    res = {}
    for tname, terr in TERRITORIES.items():
        pos = [LEADS.index(l) for l in terr['pos_leads']]
        neg = [LEADS.index(l) for l in terr['neg_leads']]
        sel = np.isin(cohorts, [terr['pos'], terr['neg']])
        y = (cohorts[sel] == terr['pos']).astype(int)
        s = lcp[sel][:, pos].sum(1) - lcp[sel][:, neg].sum(1)
        auc = auc_safe(y, s)
        ci = bootstrap_ci(lambda i: auc_safe(y[i], s[i]), len(y), n_boot, seed) if np.isfinite(auc) else (np.nan, np.nan)
        lp, ln = lcp[cohorts == terr['pos']], lcp[cohorts == terr['neg']]
        res[f'td_auc_{tname}'] = auc
        res[f'td_auc_{tname}_ci'] = list(ci)
        res[f'n_{tname}'] = [int(y.sum()), int((1 - y).sum())]
        res[f'lift_{tname}_pos'] = float(lp[:, pos].sum(1).mean() / (len(pos) / 12)) if len(lp) else np.nan
        res[f'lift_{tname}_neg'] = float(ln[:, neg].sum(1).mean() / (len(neg) / 12)) if len(ln) else np.nan
    return res


def evaluate_attributions(method, S, M, pred, X, targets, cohorts, ref, cfg):
    lcp = lead_profile(M)
    res = territory_metrics(lcp, cohorts)
    R = M if method in UNSIGNED else S
    n = len(X)
    c, x = deletion_curves(pred, X, targets, np.argsort(-R.sum(-1), 1, kind='stable'), 'lead', cfg)
    a = _area(c, x)
    g = ref['lead'] - a
    res.update(ldg=float(g.mean()), ldg_se=float(g.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
               audc_lead=float(a.mean()))
    if method != 'treeshap':
        c, x = deletion_curves(pred, X, targets, np.argsort(-R.reshape(n, -1), 1, kind='stable'), 'block', cfg)
        a = _area(c, x)
        g = ref['block'] - a
        res.update(sdg=float(g.mean()), sdg_se=float(g.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
                   audc_block=float(a.mean()))
    else:
        res.update(sdg=np.nan, sdg_se=np.nan, audc_block=np.nan)
    return res, lcp


def run_xai(name, data, run_root, seed=0, methods=None, cfg=None, overwrite=False):
    cfg = {**XAI_CFG, **(cfg or {})}
    xroot = os.path.join(run_root, 'xai')
    os.makedirs(xroot, exist_ok=True)
    smp = select_xai_samples(data, xroot, cfg)
    idx, targets = np.asarray(smp['idx'], int), np.asarray(smp['target'], int)
    cohorts = np.asarray(smp['cohort'])
    if len(idx) == 0:
        print('[xai] no territory-cohort ECGs found; check the cohort columns in meta.csv')
        return {}
    X = data.X[idx]
    pred = load_predictor(name, run_root, seed, get_device())
    od = os.path.join(xroot, f'{name}_s{seed}')
    os.makedirs(od, exist_ok=True)
    summ_p = os.path.join(od, 'summary.json')
    summary = {}
    if os.path.exists(summ_p) and not overwrite:
        with open(summ_p) as f:
            summary = json.load(f)
    probs = pred.prob_np(X)
    np.save(os.path.join(od, 'probs.npy'), probs)
    p_t = probs[np.arange(len(idx)), targets]
    ex = []
    for coh in np.unique(cohorts):
        j = np.where(cohorts == coh)[0]
        ex += j[np.argsort(-p_t[j])[:cfg['n_examples']]].tolist()
    ex = np.array(sorted(ex), dtype=int)
    ref_p = os.path.join(od, 'deletion_random.npz')
    if os.path.exists(ref_p) and not overwrite:
        ref = dict(np.load(ref_p))
    else:
        t0 = time.time()
        ref = random_deletion_reference(pred, X, targets, cfg, seed)
        np.savez(ref_p, **ref)
        print(f'[xai] {name}: random-deletion reference in {time.time() - t0:.0f}s')
    for m in (methods or methods_for(name)):
        if summary.get(m, {}).get('status') == 'ok' and not overwrite:
            print(f'[xai] {name}/{m}: already done')
            continue
        t0 = time.time()
        try:
            S, M, A, extra = compute_attributions(m, pred, X, targets, cfg)
            t_attr = time.time() - t0
            res, lcp = evaluate_attributions(m, S, M, pred, X, targets, cohorts, ref, cfg)
        except Exception as e:
            traceback.print_exc(limit=3)
            summary[m] = dict(status='failed', error=f'{type(e).__name__}: {e}'[:500])
            print(f'[xai] {name}/{m}: FAILED ({type(e).__name__}: {e})')
            with open(summ_p, 'w') as f:
                json.dump(summary, f, indent=1)
            continue
        np.savez_compressed(
            os.path.join(od, f'{m}.npz'), S=S, M=M, lcp=lcp, ex_idx=ex,
            A_ex=(A[ex] if A is not None else np.zeros(0, np.float32)), **extra,
        )
        res.update(status='ok', attr_time_s=t_attr, total_time_s=time.time() - t0, n=int(len(idx)))
        summary[m] = res
        with open(summ_p, 'w') as f:
            json.dump(summary, f, indent=1)
        print('[xai] %s/%s: TD-AUC MI %.3f CD %.3f | LDG %.3f SDG %.3f | %.0fs' % (
            name, m, res['td_auc_MI'], res['td_auc_CD'], res['ldg'], res['sdg'], t_attr))
    return summary


def _rowwise_spearman(a, b):
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra, rb = ra - ra.mean(1, keepdims=True), rb - rb.mean(1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))


def run_sanity(name, data, run_root, seed=0, methods=None, cfg=None, overwrite=False,
               n_inits=5, mi_only=True, include_perturb=False):
    """Model-parameter randomisation test (Adebayo et al., 2018) with multiple random inits.

    By default evaluates on MI-only test ECGs (balanced inferior/anterior) across `n_inits`
    independent random weight initialisations, returning mean/sd of rho_rand and TD-AUC_MI_rand.
    Set `include_perturb=True` to also run KernelSHAP and LIME.
    """
    if name == 'xgb_features':
        return {}
    cfg = {**XAI_CFG, **(cfg or {})}
    xroot = os.path.join(run_root, 'xai')
    od = os.path.join(xroot, f'{name}_s{seed}')
    os.makedirs(od, exist_ok=True)
    fname = 'sanity_v2.json' if (n_inits > 1 or mi_only or include_perturb) else 'sanity.json'
    path = os.path.join(od, fname)
    if os.path.exists(path) and not overwrite:
        with open(path) as f:
            return json.load(f)
    smp = select_xai_samples(data, xroot, cfg)
    cohorts_all = np.asarray(smp['cohort'])
    if mi_only:
        pool = np.where(np.isin(cohorts_all, ['inferior', 'anterior']))[0]
    else:
        pool = np.arange(len(smp['idx']))
    if len(pool) == 0:
        return {}
    rng = np.random.default_rng(cfg['seed'] + 1)
    if len(pool) > cfg['sanity_n']:
        sub = np.sort(rng.choice(pool, cfg['sanity_n'], replace=False))
    else:
        sub = pool
    idx = np.asarray(smp['idx'])[sub]
    targets = np.asarray(smp['target'])[sub]
    cohorts = cohorts_all[sub]
    X = data.X[idx]
    device = get_device()
    trained = load_predictor(name, run_root, seed, device)
    skip = {'energy'} if include_perturb else {'kernelshap', 'lime', 'energy'}
    method_list = methods or [mm for mm in methods_for(name) if mm not in skip]
    out = {}
    for m in method_list:
        try:
            _, M1, _, _ = compute_attributions(m, trained, X, targets, cfg)
            l1 = lead_profile(M1)
            tm1 = territory_metrics(l1, cohorts, n_boot=200)
            rhos_l, rhos_b, tds_mi, tds_cd = [], [], [], []
            for k in range(n_inits):
                torch.manual_seed(10000 + seed * 100 + k)
                rand = TorchPredictor(build_model(name), device)
                _, M2, _, _ = compute_attributions(m, rand, X, targets, cfg)
                l2 = lead_profile(M2)
                tm2 = territory_metrics(l2, cohorts, n_boot=200)
                rhos_l.append(float(np.nanmean(_rowwise_spearman(l1, l2))))
                rhos_b.append(float(np.nanmean(_rowwise_spearman(M1.reshape(len(X), -1), M2.reshape(len(X), -1)))))
                tds_mi.append(tm2['td_auc_MI'])
                tds_cd.append(tm2['td_auc_CD'])
            out[m] = dict(
                status='ok', n=int(len(X)), n_inits=int(n_inits), mi_only=bool(mi_only),
                td_auc_MI_trained_sub=tm1['td_auc_MI'],
                rho_lead=float(np.nanmean(rhos_l)), rho_lead_sd=float(np.nanstd(rhos_l)),
                rho_block=float(np.nanmean(rhos_b)),
                td_auc_MI_rand=float(np.nanmean(tds_mi)), td_auc_MI_rand_sd=float(np.nanstd(tds_mi)),
                td_auc_MI_rand_all=[float(v) for v in tds_mi],
                td_auc_CD_rand=float(np.nanmean(tds_cd)),
            )
            print('[sanity] %s/%s: rho(lead) %.3f±%.3f | TD-MI trained %.3f vs rand %.3f±%.3f' % (
                name, m, out[m]['rho_lead'], out[m]['rho_lead_sd'],
                out[m]['td_auc_MI_trained_sub'], out[m]['td_auc_MI_rand'], out[m]['td_auc_MI_rand_sd']))
        except Exception as e:
            out[m] = dict(status='failed', error=f'{type(e).__name__}: {e}'[:500])
            print(f'[sanity] {name}/{m}: FAILED ({type(e).__name__}: {e})')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    return out


def _donor_indices(data, n, seed=0):
    te = data.te
    norm_only = te[(data.Y[te, CLASSES.index('NORM')] == 1) & (data.Y[te].sum(1) == 1)]
    return np.random.default_rng(seed + 7).choice(norm_only if len(norm_only) else te, n, replace=True)


def lead_deletion_curves(pred, X, targets, orders, R, chunk=16):
    n, L, T = X.shape
    steps = np.arange(L + 1)
    out = np.zeros((n, len(steps)), np.float32)
    for i0 in range(0, n, chunk):
        rows = np.arange(i0, min(n, i0 + chunk))
        batch = np.repeat(X[rows], len(steps), axis=0)
        for r, i in enumerate(rows):
            for k in steps:
                xb = batch[r * len(steps) + k]
                for u in orders[i, :k]:
                    xb[u] = R[i, u]
        p = pred.prob_np(batch).reshape(len(rows), len(steps), -1)
        out[rows] = p[np.arange(len(rows)), :, targets[rows]]
    return out, steps / L


def run_faithfulness_ablation(name, data, run_root, seed=0, cfg=None, overwrite=False, n_rand=20):
    """Full 2x2 lead-deletion ablation reusing saved attribution maps:
      - ldg_signed_zero:  signed ranking (mag for unsigned) + zero-fill   (original LDG)
      - ldg_mag_zero:     magnitude ranking                 + zero-fill   (LDG_mag)
      - ldg_signed_norm:  signed ranking (mag for unsigned) + NORM donor
      - ldg_mag_norm:     magnitude ranking                 + NORM donor  (LDG*)
    Reported both pooled (all 408 ECGs) and MI-only (300 ECGs), with `n_rand` random baselines.
    """
    cfg = {**XAI_CFG, **(cfg or {})}
    xroot = os.path.join(run_root, 'xai')
    od = os.path.join(xroot, f'{name}_s{seed}')
    summ_p, path = os.path.join(od, 'summary.json'), os.path.join(od, 'faith_ablation.json')
    if not os.path.exists(summ_p):
        print(f'[faith_ablation] {name} s{seed}: run_xai first')
        return {}
    with open(summ_p) as f:
        summ = json.load(f)
    out = {}
    if os.path.exists(path) and not overwrite:
        with open(path) as f:
            out = json.load(f)
    todo = [
        m for m, r in summ.items()
        if r.get('status') == 'ok' and out.get(m, {}).get('status') != 'ok'
        and os.path.exists(os.path.join(od, f'{m}.npz'))
    ]
    if not todo:
        print(f'[faith_ablation] {name} s{seed}: already done')
        return out
    smp = select_xai_samples(data, xroot, cfg)
    idx, targets = np.asarray(smp['idx'], int), np.asarray(smp['target'], int)
    mi_mask = np.isin(np.asarray(smp['cohort']), ['inferior', 'anterior'])
    X = data.X[idx]
    R0, RD = np.zeros_like(X), data.X[_donor_indices(data, len(idx), cfg['seed'])]
    pred = load_predictor(name, run_root, seed, get_device())
    ref_p = os.path.join(od, f'faith_ablation_random_r{n_rand}.npz')
    if os.path.exists(ref_p) and not overwrite:
        ref = dict(np.load(ref_p))
    else:
        rng, ref = np.random.default_rng(seed + 11), {}
        for tag, R in (('zero', R0), ('donor', RD)):
            areas = []
            for _ in range(n_rand):
                orders = np.stack([rng.permutation(12) for _ in range(len(X))])
                c, x = lead_deletion_curves(pred, X, targets, orders, R)
                areas.append(_area(c, x))
            ref[tag] = np.mean(areas, 0)
        np.savez(ref_p, **ref)
    for m in todo:
        t0 = time.time()
        try:
            z = np.load(os.path.join(od, f'{m}.npz'))
            S, M = z['S'], z['M']
            R_signed = M if m in UNSIGNED else S
            ord_signed = np.argsort(-R_signed.sum(-1), 1, kind='stable')
            ord_mag = np.argsort(-M.sum(-1), 1, kind='stable')
            res = dict(n_rand=int(n_rand))
            combos = [
                ('ldg_signed_zero', ord_signed, 'zero', R0),
                ('ldg_mag_zero', ord_mag, 'zero', R0),
                ('ldg_signed_norm', ord_signed, 'donor', RD),
                ('ldg_mag_norm', ord_mag, 'donor', RD),
            ]
            for key, order, tag, R in combos:
                c, x = lead_deletion_curves(pred, X, targets, order, R)
                g = ref[tag] - _area(c, x)
                g_mi = g[mi_mask]
                res[key] = float(g.mean())
                res[key + '_se'] = float(g.std(ddof=1) / np.sqrt(len(g)))
                res[key + '_MI'] = float(g_mi.mean())
                res[key + '_MI_se'] = float(g_mi.std(ddof=1) / np.sqrt(len(g_mi)))
            res.update(status='ok', time_s=time.time() - t0)
            print('[faith_ablation] %s/%s (MI): s+0 %.3f | m+0 %.3f | s+N %.3f | m+N %.3f' % (
                name, m, res['ldg_signed_zero_MI'], res['ldg_mag_zero_MI'],
                res['ldg_signed_norm_MI'], res['ldg_mag_norm_MI']))
        except Exception as e:
            res = dict(status='failed', error=f'{type(e).__name__}: {e}'[:500])
            print(f'[faith_ablation] {name}/{m}: FAILED ({type(e).__name__}: {e})')
        out[m] = res
        with open(path, 'w') as f:
            json.dump(out, f, indent=1)
    return out


def run_perturbation_convergence(name, data, run_root, seed=0, methods=('kernelshap', 'lime'),
                                 sample_counts=(300, 1000, 2000), n_ecgs=60, cfg=None):
    """Convergence study for KernelSHAP / LIME sample budgets on a balanced MI subset."""
    cfg = {**XAI_CFG, **(cfg or {})}
    xroot = os.path.join(run_root, 'xai')
    smp = select_xai_samples(data, xroot, cfg)
    cohorts_all = np.asarray(smp['cohort'])
    rng = np.random.default_rng(cfg['seed'] + 99)
    half = n_ecgs // 2
    sub_inf = rng.choice(np.where(cohorts_all == 'inferior')[0], half, replace=False)
    sub_ant = rng.choice(np.where(cohorts_all == 'anterior')[0], half, replace=False)
    sub = np.sort(np.concatenate([sub_inf, sub_ant]))
    idx = np.asarray(smp['idx'])[sub]
    targets = np.asarray(smp['target'])[sub]
    cohorts = cohorts_all[sub]
    X = data.X[idx]
    pred = load_predictor(name, run_root, seed, get_device())
    out = {}
    for m in methods:
        out[m] = {}
        lcps = {}
        for ns in sample_counts:
            c2 = {**cfg, 'ks_samples': ns, 'lime_samples': ns}
            t0 = time.time()
            _, M, _, _ = compute_attributions(m, pred, X, targets, c2)
            lcp = lead_profile(M)
            lcps[ns] = lcp
            tm = territory_metrics(lcp, cohorts, n_boot=500)
            out[m][str(ns)] = dict(
                n_samples=int(ns), n_ecgs=int(len(X)),
                td_auc_MI=tm['td_auc_MI'], td_auc_MI_ci=tm['td_auc_MI_ci'],
                time_s=round(time.time() - t0, 1),
            )
            print(f'[conv] {name}/{m} n_samples={ns}: TD-AUC_MI={tm["td_auc_MI"]:.3f} ({out[m][str(ns)]["time_s"]}s)')
        ref_ns = max(sample_counts)
        for ns in sample_counts:
            if ns != ref_ns:
                out[m][str(ns)][f'rho_vs_{ref_ns}'] = float(np.nanmean(_rowwise_spearman(lcps[ns], lcps[ref_ns])))
    od = os.path.join(xroot, f'{name}_s{seed}')
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, 'perturb_convergence.json'), 'w') as f:
        json.dump(out, f, indent=1)
    return out
