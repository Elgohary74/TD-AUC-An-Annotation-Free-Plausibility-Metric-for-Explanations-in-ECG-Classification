"""Paper asset generation: LaTeX tables, figures, and macros.

Fixes applied over the initial draft:
- Multi-seed paired bootstrap CIs for classification macro-AUC (using saved preds.npz across all seeds),
  guaranteeing the multi-seed mean lies inside its reported 95% CI.
- Removes meaningless ±.00 from the model-independent input-energy control row in Table III.
- Reports SDG and LDG_mag alongside LDG and LDG* when available.
- Marks DeepLIFT fallback models clearly.
"""
import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import CLASSES, LEADS, FS, TERRITORIES
from .metrics import auc_safe, multi_seed_bootstrap_ci
from .models import DISPLAY_NAMES, ORIGIN, DEEPLIFT_FALLBACK_MODELS
from .xai import (
    XAI_CFG, PERT_METHODS, METHOD_ORDER, METHOD_DISPLAY, METHOD_FAMILY,
    methods_for, territory_metrics,
)

FAMILIES = {
    'Grad': ['saliency', 'smoothgrad'],
    'Inputx': ['gxi', 'ig', 'deeplift'],
    'Pert': ['occlusion', 'kernelshap', 'lime'],
}
FAMILY_MARKER = {
    'saliency': 'o', 'smoothgrad': 'o', 'gxi': 's', 'ig': 's', 'deeplift': 's',
    'occlusion': '^', 'kernelshap': '^', 'lime': '^', 'treeshap': 'D', 'attention': 'P', 'prototype': 'P',
}
SHORT_MODEL = {
    'fcn_wang': 'FCN', 'xresnet1d50': 'XResNet', 'inceptiontime': 'Inception', 'tcn': 'TCN',
    'xecgarch': 'xECGArch', 'cnn_bilstm': 'CNN-BiLSTM', 'stft_cnn2d': 'STFT-CNN',
    'sa_transformer_ae': 'SA-Transf.', 'protoecg1d': 'ProtoECG', 'xgb_features': 'XGBoost',
}


def _jload(p):
    with open(p) as f:
        return json.load(f)


def _f(v, nd=3):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return '--'
    if not np.isfinite(v):
        return '--'
    s = f'{v:.{nd}f}'
    return s.replace('0.', '.', 1) if abs(v) < 1 else s


def _bold(s, flag):
    return r'\textbf{' + s + '}' if flag and s != '--' else s


def _tex(s):
    return str(s).replace('&', r'\&').replace('%', r'\%').replace('_', r'\_').replace('#', r'\#')


def collect_performance(run_root):
    rows = []
    for p in sorted(glob.glob(os.path.join(run_root, '*_s*', 'results.json'))):
        r = _jload(p)
        row = dict(
            model=r['model'], seed=r['seed'], params=r.get('params', np.nan),
            n_trees=r.get('n_trees', np.nan), macro_auc=r['macro_auc'],
            ci_lo=r['macro_auc_ci'][0], ci_hi=r['macro_auc_ci'][1],
            macro_f1=r['macro_f1'], macro_auprc=r['macro_auprc'],
            train_time_s=r.get('train_time_s', np.nan),
        )
        for c in CLASSES:
            row['auc_' + c] = r['per_class_auc'][c]
            row['f1_' + c] = r.get('per_class_f1', {}).get(c, np.nan)
            row['ap_' + c] = r.get('per_class_auprc', {}).get(c, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_multiseed_perf_cis(run_root, data, models, n_boot=1000, seed=0):
    """Compute paired multi-seed bootstrap 95% CIs for each model's mean test macro-AUC."""
    cis = {}
    if data is None:
        return cis
    Yt = data.Y[data.te]
    for m in models:
        preds = []
        for p in sorted(glob.glob(os.path.join(run_root, f'{m}_s*', 'preds.npz'))):
            z = np.load(p)
            if 'test' in z and len(z['test']) == len(Yt):
                preds.append(z['test'])
        if preds:
            cis[m] = multi_seed_bootstrap_ci(Yt, preds, n_boot=n_boot, seed=seed)
    return cis


def collect_xai(run_root, seed=0):
    rows = []
    for d in sorted(glob.glob(os.path.join(run_root, 'xai', f'*_s{seed}'))):
        name = os.path.basename(d)[:-len(f'_s{seed}')]
        sp = os.path.join(d, 'summary.json')
        sanp = os.path.join(d, 'sanity_v2.json')
        if not os.path.exists(sanp):
            sanp = os.path.join(d, 'sanity.json')
        fp = os.path.join(d, 'faith2.json')
        fabp = os.path.join(d, 'faith_ablation.json')
        if not os.path.exists(sp):
            continue
        summ = _jload(sp)
        san = _jload(sanp) if os.path.exists(sanp) else {}
        fa = _jload(fp) if os.path.exists(fp) else {}
        fab = _jload(fabp) if os.path.exists(fabp) else {}
        for m, r in summ.items():
            s, f2, fa2 = san.get(m, {}), fa.get(m, {}), fab.get(m, {})
            s_ok, f_ok, fab_ok = s.get('status') == 'ok', f2.get('status') == 'ok', fa2.get('status') == 'ok'
            ci_mi = r.get('td_auc_MI_ci') or [np.nan, np.nan]
            rows.append(dict(
                model=name, method=m, status=r.get('status'),
                td_MI=r.get('td_auc_MI', np.nan), td_MI_lo=ci_mi[0], td_MI_hi=ci_mi[1],
                td_CD=r.get('td_auc_CD', np.nan),
                lift_MI_pos=r.get('lift_MI_pos', np.nan), lift_MI_neg=r.get('lift_MI_neg', np.nan),
                ldg=r.get('ldg', np.nan), sdg=r.get('sdg', np.nan),
                ldg_mag=fa2.get('ldg_mag_zero', np.nan) if fab_ok else (f2.get('ldg_mag', np.nan) if f_ok else np.nan),
                ldg_ms=fa2.get('ldg_mag_norm', np.nan) if fab_ok else (f2.get('ldg_ms', np.nan) if f_ok else np.nan),
                ldg_signed_norm=fa2.get('ldg_signed_norm', np.nan) if fab_ok else np.nan,
                ldg_ms_MI=fa2.get('ldg_mag_norm_MI', np.nan) if fab_ok else np.nan,
                attr_time_s=r.get('attr_time_s', np.nan),
                rho_rand=s.get('rho_lead', np.nan) if s_ok else np.nan,
                td_MI_rand=s.get('td_auc_MI_rand', np.nan) if s_ok else np.nan,
                deeplift_fallback=(m == 'deeplift' and name in DEEPLIFT_FALLBACK_MODELS),
            ))
    cols = [
        'model', 'method', 'status', 'td_MI', 'td_MI_lo', 'td_MI_hi', 'td_CD',
        'lift_MI_pos', 'lift_MI_neg', 'ldg', 'sdg', 'ldg_mag', 'ldg_ms',
        'ldg_signed_norm', 'ldg_ms_MI', 'attr_time_s', 'rho_rand', 'td_MI_rand', 'deeplift_fallback',
    ]
    return pd.DataFrame(rows, columns=cols)


def available_xai_seeds(run_root):
    ok = {}
    for p in glob.glob(os.path.join(run_root, 'xai', '*_s*', 'summary.json')):
        name, s = os.path.basename(os.path.dirname(p)).rsplit('_s', 1)
        if s.isdigit():
            ok.setdefault(int(s), {})[name] = {m for m, r in _jload(p).items() if r.get('status') == 'ok'}
    if not ok:
        return []
    base = ok[min(ok)]
    return [s for s in sorted(ok) if all(base[n] <= ok[s].get(n, set()) for n in base)]


def collect_xai_seeds(run_root, seeds):
    xs = pd.concat([collect_xai(run_root, s).assign(seed=s) for s in seeds], ignore_index=True)
    ok = xs[xs.status == 'ok']
    num = [c for c in ok.columns if c not in ('model', 'method', 'status', 'seed', 'deeplift_fallback')]
    g = ok.groupby(['model', 'method'])
    avg = g[num].mean().reset_index()
    avg['status'] = 'ok'
    avg['n_seeds'] = g.size().values
    avg['deeplift_fallback'] = [
        (r.method == 'deeplift' and r.model in DEEPLIFT_FALLBACK_MODELS) for _, r in avg.iterrows()
    ]
    return xs, avg


def seed_stability(xs):
    ok = xs[(xs.status == 'ok') & (xs.method != 'energy')]
    g = ok.groupby(['model', 'method'])
    sd_mi, sd_ldg = float(g['td_MI'].std().mean()), float(g['ldg'].std().mean())
    rhos = []
    for _, gm in ok.groupby('model'):
        piv = gm.pivot_table(index='method', columns='seed', values='td_MI').dropna()
        cols = list(piv.columns)
        if len(piv) < 3:
            continue
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r = spearmanr(piv[cols[i]], piv[cols[j]])[0]
                if np.isfinite(r):
                    rhos.append(r)
    return sd_mi, sd_ldg, (float(np.mean(rhos)) if rhos else float('nan'))


def _params_str(r):
    p, t = r.get('params', np.nan), r.get('n_trees', np.nan)
    if p is not None and np.isfinite(p):
        return f'{p / 1e6:.1f}M' if p >= 1e6 else f'{p / 1e3:.0f}k'
    if t is not None and np.isfinite(t):
        return f'{int(t)} trees'
    return '--'


def _model_order(perf):
    return perf.groupby('model')['macro_auc'].mean().sort_values(ascending=False).index.tolist()


def perf_table(perf, multiseed_cis=None):
    cols = ['macro_auc', 'macro_f1', 'macro_auprc'] + ['auc_' + c for c in CLASSES]
    g = perf.groupby('model')
    mean, sd, cnt = g[cols].mean(), g[cols].std(), g.size()
    first = perf.sort_values('seed').groupby('model').first()
    order = _model_order(perf)
    multi = int(cnt.max()) > 1
    best = {c: mean[c].max() for c in cols}
    ci_desc = '1000-sample paired multi-seed bootstrap' if multiseed_cis else '1000-sample seed-0 bootstrap'
    L = [
        r'\begin{table*}[!t]', r'\centering',
        r'\caption{Classification on the PTB-XL test fold (fold 10, $n=\NTest$). Macro-AUC: mean over \NSeeds{} seed(s)'
        + (r' ($\pm$ s.d.)' if multi else '') + f'; 95\\% CI: {ci_desc}. '
        r'F1 uses per-class thresholds tuned on fold 9. Best value per column in bold.}',
        r'\label{tab:perf}', r'\footnotesize', r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{llr' + 'c' * 9 + '}', r'\toprule',
        r'Model & Src & Params & Macro-AUC & 95\% CI & Macro-F1 & AUPRC & ' + ' & '.join(CLASSES) + r' \\',
        r'\midrule',
    ]
    for m in order:
        r = first.loc[m]
        v = _bold(_f(mean.loc[m, 'macro_auc']), abs(mean.loc[m, 'macro_auc'] - best['macro_auc']) < 5e-4)
        if multi and cnt[m] > 1:
            v += r'$\pm$' + _f(sd.loc[m, 'macro_auc'])
        lo, hi = multiseed_cis[m] if (multiseed_cis and m in multiseed_cis) else (r['ci_lo'], r['ci_hi'])
        cells = [_tex(DISPLAY_NAMES.get(m, m)), ORIGIN.get(m, ''), _params_str(r), v,
                 '[' + _f(lo) + ', ' + _f(hi) + ']']
        cells += [_bold(_f(mean.loc[m, c]), abs(mean.loc[m, c] - best[c]) < 5e-4) for c in cols[1:]]
        L.append(' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    return '\n'.join(L)


def xai_table(xai):
    ok = xai[xai.status == 'ok']
    cols = ['td_MI', 'td_CD', 'ldg', 'ldg_mag', 'ldg_ms', 'sdg', 'rho_rand']
    ok = ok.assign(**{c: np.nan for c in cols if c not in ok.columns})
    g = ok.groupby('method')
    mean, sd, cnt = g[cols].mean(), g[cols].std(), g.size()
    methods = [m for m in METHOD_ORDER if m in mean.index]
    real = [m for m in methods if m != 'energy'] or methods
    best = {c: (mean.loc[real, c].min() if c == 'rho_rand' else mean.loc[real, c].max()) for c in cols}
    L = [
        r'\begin{table*}[!t]', r'\centering',
        r'\caption{Explanation quality averaged over the $n_m$ models each method applies to and over \NXAISeeds{} '
        r'training seed(s). Note: $n_m$ varies across families (9 deep models for gradients, 10 for perturbations, '
        r'1 for model-specific methods). $\pm$ denotes s.d.\ across models (omitted for the model-independent '
        r'input-energy control). DeepLIFT falls back to gradients on SA-Transformer-AE, CNN-BiLSTM, and STFT-2D-CNN.}',
        r'\label{tab:xai}', r'\scriptsize', r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{lccccccccc}', r'\toprule',
        r'Method & Fam. & $n_m$ & TD-AUC$_\mathrm{MI}$ & TD-AUC$_\mathrm{CD}$ & LDG & LDG$_\mathrm{mag}$ & '
        r'LDG$^*$ & SDG & $\rho_\mathrm{rand}$ \\', r'\midrule',
    ]
    for m in methods:
        if m == 'energy':
            L.append(r'\midrule')
        nm_str = '--' if m == 'energy' else str(int(cnt[m]))
        cells = [_tex(METHOD_DISPLAY[m]), METHOD_FAMILY[m], nm_str]
        for c in cols:
            v = mean.loc[m, c]
            s = _f(v, 3 if c in ('ldg', 'ldg_mag', 'ldg_ms', 'sdg') else 2)
            if m != 'energy':
                s = _bold(s, bool(np.isfinite(v) and abs(v - best[c]) < 5e-4))
            if c in ('td_MI', 'td_CD') and m != 'energy' and cnt[m] > 1 and np.isfinite(sd.loc[m, c]):
                s += r'{\tiny$\pm$' + _f(sd.loc[m, c], 2) + '}'
            cells.append(s)
        L.append(' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    return '\n'.join(L)


def inventory(run_root, models, seeds, xai_seeds):
    rows = []
    for m in models:
        for s in seeds:
            rd, xd = os.path.join(run_root, f'{m}_s{s}'), os.path.join(run_root, 'xai', f'{m}_s{s}')
            done = os.path.exists(os.path.join(rd, 'results.json'))
            row = dict(model=m, seed=s, trained='yes' if done else (
                'partial' if os.path.exists(os.path.join(rd, 'last.pt')) else 'no'))
            if s in xai_seeds:
                exp = methods_for(m)
                js = {k: (_jload(os.path.join(xd, f)) if os.path.exists(os.path.join(xd, f)) else {})
                      for k, f in (('xai', 'summary.json'), ('san', 'sanity.json'), ('f2', 'faith2.json'))}
                n_ok = lambda d, ms: sum(d.get(k, {}).get('status') == 'ok' for k in ms)
                san = [k for k in exp if k not in ('kernelshap', 'lime', 'energy')] if m != 'xgb_features' else []
                row.update(
                    explained=f'{n_ok(js["xai"], exp)}/{len(exp)}',
                    sanity=f'{n_ok(js["san"], san)}/{len(san)}' if san else 'n/a',
                    ldg_star=f'{n_ok(js["f2"], exp)}/{len(exp)}',
                )
            else:
                row.update(explained='-', sanity='-', ldg_star='-')
            rows.append(row)
    return pd.DataFrame(rows)
