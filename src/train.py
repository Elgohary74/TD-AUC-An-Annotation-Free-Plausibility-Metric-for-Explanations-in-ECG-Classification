"""Unified training loop for all deep models with per-epoch checkpointing."""
import importlib
import json
import os
import platform
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .features_xgb import train_xgb
from .metrics import sigmoid, macro_auc, classification_report
from .models import N_CLASSES, build_model, count_params, train_config


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _atomic_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _grad_scaler(enabled):
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def predict_logits(model, X, idx, device, bs=512, amp=True):
    model.eval()
    use_amp = amp and device.type == 'cuda'
    out = []
    for i in range(0, len(idx), bs):
        xb = torch.from_numpy(X[idx[i:i + bs]]).to(device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_CLASSES), np.float32)


@torch.no_grad()
def push_prototypes(model, data, device, bs=256):
    """Project every prototype onto its nearest latent segment among training ECGs of its own class."""
    model.eval()
    P = model.n_protos
    best = torch.full((P,), float('inf'), device=device)
    best_vec = model.protos.detach().clone()
    src_rec, src_pos = [-1] * P, [-1] * P
    pc = model.proto_class.to(device)
    for i in range(0, len(data.tr), bs):
        b = data.tr[i:i + bs]
        f = model.encoder(torch.from_numpy(data.X[b]).to(device)).float()
        d = model.distances(f)
        y = torch.from_numpy(data.Y[b]).to(device)
        d = d.masked_fill(~(y[:, pc] > 0)[:, :, None], float('inf'))
        dl, pos = d.min(-1)
        v, bi = dl.min(0)
        for p in torch.nonzero(v < best).flatten().tolist():
            j = int(bi[p])
            l = int(pos[j, p])
            best[p] = v[p]
            best_vec[p] = f[j, :, l]
            src_rec[p], src_pos[p] = int(b[j]), l
    model.protos.data.copy_(best_vec)
    return dict(src_record=src_rec, src_latent_pos=src_pos, latent_stride=model.stride, rf_samples=model.rf,
                push_dist=best.cpu().tolist(), proto_class=model.proto_class.tolist())


def finetune_last_layer(model, data, device, epochs=5, bs=128, lr=1e-3, seed=0):
    """Convex last-layer step of ProtoPNet: encoder and prototypes frozen, L1 on off-class weights."""
    model.eval()
    with torch.no_grad():
        S = torch.cat([model.similarities(torch.from_numpy(data.X[data.tr[i:i + 512]]).to(device)).float()
                       for i in range(0, len(data.tr), 512)])
    Y = torch.from_numpy(data.Y[data.tr]).to(device)
    opt = torch.optim.Adam([model.last.weight], lr=lr)
    mask = model.off_class_mask().to(device)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(S), generator=g).to(device)
        for i in range(0, len(S), bs):
            b = perm[i:i + bs]
            loss = (
                nn.functional.binary_cross_entropy_with_logits(model.last(S[b]), Y[b])
                + 1e-4 * (model.last.weight * mask).abs().sum()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()


def _proto_finalize(model, data, rd, device, cfg):
    info_p, pushed_p = os.path.join(rd, 'prototypes.json'), os.path.join(rd, 'pushed.pt')
    if os.path.exists(info_p) and os.path.exists(pushed_p):
        model.load_state_dict(torch.load(pushed_p, map_location=device))
        with open(info_p) as f:
            return json.load(f)

    def vauc():
        return macro_auc(data.Y[data.va], sigmoid(predict_logits(model, data.X, data.va, device, amp=False)))

    before = vauc()
    info = push_prototypes(model, data, device)
    after_push = vauc()
    finetune_last_layer(model, data, device, epochs=cfg.get('last_epochs', 5))
    info.update(val_auc_before_push=before, val_auc_after_push=after_push, val_auc_after_last_layer=vauc())
    _atomic_save(model.state_dict(), pushed_p)
    with open(info_p, 'w') as f:
        json.dump(info, f)
    print(f'[proto] val macro-AUC before push {before:.4f} | after push {after_push:.4f} | '
          f'after last-layer fine-tune {info["val_auc_after_last_layer"]:.4f}')
    return info


def train_torch(name, data, run_root, seed=0, verbose=True, **overrides):
    cfg = train_config(name, **overrides)
    rd = os.path.join(run_root, f'{name}_s{seed}')
    os.makedirs(rd, exist_ok=True)
    res_path = os.path.join(rd, 'results.json')
    if os.path.exists(res_path):
        print(f'[train] {name} seed {seed}: already done')
        with open(res_path) as f:
            return json.load(f)
    dev = get_device()
    set_seed(seed)
    model = build_model(name).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    spe = max(1, len(data.tr) // cfg['bs'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg['lr'], total_steps=cfg['epochs'] * spe,
                                                pct_start=0.3)
    use_amp = cfg['amp'] and dev.type == 'cuda'
    scaler = _grad_scaler(use_amp)
    st = dict(epoch=0, best=-1.0, bad=0, history=[], train_time=0.0)
    last_p, best_p = os.path.join(rd, 'last.pt'), os.path.join(rd, 'best.pt')
    if os.path.exists(last_p):
        ck = torch.load(last_p, map_location=dev, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        scaler.load_state_dict(ck['scaler'])
        st = ck['state']
        print(f'[train] {name} seed {seed}: resuming after epoch {st["epoch"]}')
    bce = nn.BCEWithLogitsLoss()
    print(f'[train] {name} seed {seed}: {count_params(model):,} parameters on {dev}')
    for ep in range(st['epoch'], cfg['epochs']):
        if st['bad'] >= cfg['patience']:
            break
        model.train()
        t0 = time.time()
        perm = np.random.default_rng(seed * 100003 + ep).permutation(data.tr)
        tot = 0.0
        for s in range(spe):
            b = np.sort(perm[s * cfg['bs']:(s + 1) * cfg['bs']])
            xb = torch.from_numpy(data.X[b]).to(dev, non_blocking=True)
            yb = torch.from_numpy(data.Y[b]).to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                logits = model(xb)
                loss = bce(logits.float(), yb)
                if hasattr(model, 'aux_loss'):
                    loss = loss + model.aux_loss(yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.detach())
        vauc = macro_auc(data.Y[data.va], sigmoid(predict_logits(model, data.X, data.va, dev, amp=cfg['amp'])))
        st['train_time'] += time.time() - t0
        st['history'].append(dict(epoch=ep + 1, loss=tot / spe, val_macro_auc=vauc))
        improved = vauc > st['best']
        if improved:
            st['best'], st['bad'] = vauc, 0
            _atomic_save(model.state_dict(), best_p)
        else:
            st['bad'] += 1
        st['epoch'] = ep + 1
        _atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                          scaler=scaler.state_dict(), state=st), last_p)
        if verbose:
            print(f'[train] {name} s{seed} ep {ep + 1:02d}/{cfg["epochs"]} loss {tot / spe:.4f} '
                  f'val macro-AUC {vauc:.4f}{" *" if improved else ""} ({time.time() - t0:.0f}s)')
    model.load_state_dict(torch.load(best_p, map_location=dev))
    extra = {}
    if getattr(model, 'is_proto', False):
        extra['prototypes'] = _proto_finalize(model, data, rd, dev, cfg)
    _atomic_save(model.state_dict(), os.path.join(rd, 'final.pt'))
    pv = sigmoid(predict_logits(model, data.X, data.va, dev, amp=False))
    pt = sigmoid(predict_logits(model, data.X, data.te, dev, amp=False))
    np.savez_compressed(os.path.join(rd, 'preds.npz'), val=pv, test=pt, val_idx=data.va, test_idx=data.te)
    rep = classification_report(data.Y[data.va], pv, data.Y[data.te], pt, seed=seed)
    res = dict(model=name, seed=seed, params=count_params(model), epochs_run=st['epoch'],
               best_val_macro_auc=st['best'], train_time_s=st['train_time'], config=cfg,
               history=st['history'], **extra, **rep)
    with open(res_path, 'w') as f:
        json.dump(res, f, indent=1)
    lo, hi = rep['macro_auc_ci']
    print(f'[train] {name} seed {seed}: TEST macro-AUC {rep["macro_auc"]:.4f} [{lo:.4f}, {hi:.4f}] '
          f'macro-F1 {rep["macro_f1"]:.4f}')
    return res


def run_model(name, data, run_root, seed=0, epochs=None, xgb_trees=None):
    if name == 'xgb_features':
        return train_xgb(data, run_root, seed=seed, n_estimators=xgb_trees or 1000)
    return train_torch(name, data, run_root, seed=seed, epochs=epochs)


def record_environment(run_root):
    """Record software versions and GPU(s) used."""
    p = os.path.join(run_root, 'environment.json')
    env = {'gpus': []}
    if os.path.exists(p):
        with open(p) as f:
            env = json.load(f)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    if gpu not in env.setdefault('gpus', []):
        env['gpus'].append(gpu)
    env['python'] = platform.python_version()
    for mod in ('torch', 'captum', 'xgboost', 'numpy', 'scipy', 'sklearn', 'pandas'):
        try:
            env[mod] = importlib.import_module(mod).__version__
        except Exception:
            pass
    os.makedirs(run_root, exist_ok=True)
    with open(p, 'w') as f:
        json.dump(env, f, indent=1)
    print('[env]', {k: env[k] for k in ('gpus', 'torch', 'captum', 'xgboost') if k in env})
    return env
