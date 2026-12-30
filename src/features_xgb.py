"""Lead-resolved hand-crafted ECG features (388 features) + XGBoost (one booster per class)."""
import glob
import json
import os
import time

import numpy as np
import torch
from scipy.signal import find_peaks

from .data import CLASSES, LEADS, FS
from .metrics import classification_report
from .models import N_CLASSES

TEMPLATE_PRE, TEMPLATE_POST, TEMPLATE_BIN = 25, 45, 5   # -0.25 s .. +0.45 s around R, 50-ms bins @100 Hz
STAT_NAMES = ['mean', 'std', 'min', 'max', 'ptp', 'skew', 'kurt', 'p05', 'p25', 'p50', 'p75', 'p95',
              'linelen', 'zcr']
BANDS = [(0.5, 5.0), (5.0, 15.0), (15.0, 40.0)]
GLOBAL_NAMES = ['hr', 'rr_std', 'rmssd', 'n_beats']
N_TBINS = (TEMPLATE_PRE + TEMPLATE_POST) // TEMPLATE_BIN


def feature_names():
    per = (STAT_NAMES + [f'band_{a:g}_{b:g}Hz' for a, b in BANDS] + ['dom_freq'] +
           [f'tmpl_{(i * TEMPLATE_BIN - TEMPLATE_PRE) * 10:+d}ms' for i in range(N_TBINS)])
    return [f'{l}_{f}' for l in LEADS for f in per] + [f'global_{g}' for g in GLOBAL_NAMES]


def feature_lead_index():
    n_per = len(STAT_NAMES) + len(BANDS) + 1 + N_TBINS
    return np.array([l for l in range(12) for _ in range(n_per)] + [-1] * len(GLOBAL_NAMES))


def detect_r_peaks(x, fs=FS):
    """R-peak candidates from lead-summed absolute slope (robust to single-lead occlusion)."""
    env = np.abs(np.diff(x, axis=1)).sum(0)
    if not np.isfinite(env).all() or env.max() <= 0:
        return np.array([], dtype=int)
    env = np.convolve(env, np.ones(5) / 5, mode='same')
    pk, _ = find_peaks(env, height=0.35 * np.percentile(env, 99), distance=int(0.3 * fs))
    if len(pk) == 0:
        return pk.astype(int)
    mag = np.abs(x).sum(0)
    out = [max(0, p - 5) + int(np.argmax(mag[max(0, p - 5):p + 6])) for p in pk]
    return np.unique(np.array(out, dtype=int))


def _beat_features(x, fs=FS):
    pk = detect_r_peaks(x, fs)
    valid = pk[(pk >= TEMPLATE_PRE) & (pk + TEMPLATE_POST <= x.shape[1])]
    if len(valid):
        idx = valid[:, None] + np.arange(-TEMPLATE_PRE, TEMPLATE_POST)[None]
        tmpl = np.median(x[:, idx], axis=1)
        tf = tmpl.reshape(12, N_TBINS, TEMPLATE_BIN).mean(-1)
    else:
        tf = np.full((12, N_TBINS), np.nan)
    if len(pk) >= 2:
        rr = np.diff(pk) / fs
        g = [60.0 / rr.mean(), rr.std(), np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else np.nan, len(pk)]
    else:
        g = [np.nan, np.nan, np.nan, len(pk)]
    return tf, np.asarray(g, float)


def _features_chunk(X, fs):
    n, L, T = X.shape
    mean, std, mn, mx = X.mean(-1), X.std(-1), X.min(-1), X.max(-1)
    z = (X - mean[..., None]) / (std[..., None] + 1e-8)
    skew, kurt = (z ** 3).mean(-1), (z ** 4).mean(-1) - 3.0
    pct = np.percentile(X, [5, 25, 50, 75, 95], axis=-1)
    linelen = np.abs(np.diff(X, axis=-1)).mean(-1)
    sgn = X > mean[..., None]
    zcr = (sgn[..., 1:] != sgn[..., :-1]).mean(-1)
    spec = np.abs(np.fft.rfft(X, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(T, 1.0 / fs)
    tot = spec[..., (freqs >= 0.5) & (freqs <= 45)].sum(-1) + 1e-8
    bands = [spec[..., (freqs >= a) & (freqs < b)].sum(-1) / tot for a, b in BANDS]
    dom = freqs[np.argmax(spec * (freqs >= 0.5), axis=-1)]
    tmpl = np.empty((n, L, N_TBINS))
    glob_ = np.empty((n, len(GLOBAL_NAMES)))
    for j in range(n):
        tmpl[j], glob_[j] = _beat_features(X[j], fs)
    stats = np.stack([mean, std, mn, mx, mx - mn, skew, kurt, *pct, linelen, zcr] + bands + [dom], -1)
    per = np.concatenate([stats, tmpl], -1)
    return np.concatenate([per.reshape(n, -1), glob_], 1).astype(np.float32)


def extract_features(X, fs=FS, chunk=512):
    return np.concatenate([_features_chunk(np.asarray(X[i:i + chunk], np.float32), fs)
                           for i in range(0, len(X), chunk)])


def train_xgb(data, run_root, seed=0, n_estimators=1000, max_depth=6, learning_rate=0.05):
    import xgboost as xgb
    name = 'xgb_features'
    rd = os.path.join(run_root, f'{name}_s{seed}')
    os.makedirs(rd, exist_ok=True)
    res_path = os.path.join(rd, 'results.json')
    if os.path.exists(res_path):
        print(f'[train] {name} seed {seed}: already done')
        with open(res_path) as f:
            return json.load(f)
    t0 = time.time()
    fpath = os.path.join(rd, 'features.npy')
    cached = [p for p in [fpath] + sorted(glob.glob(os.path.join(run_root, 'xgb_features_s*', 'features.npy')))
              if os.path.exists(p)]
    Fe = np.load(cached[0]) if cached else None
    if Fe is None or len(Fe) != len(data.X):
        Fe = extract_features(data.X)
        np.save(fpath, Fe)
        print(f'[xgb] features {Fe.shape} extracted in {time.time() - t0:.0f}s')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Pv, Pt, trees = np.zeros((len(data.va), N_CLASSES)), np.zeros((len(data.te), N_CLASSES)), 0
    dva, dte = xgb.DMatrix(Fe[data.va]), xgb.DMatrix(Fe[data.te])
    for c, cname in enumerate(CLASSES):
        kw = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, subsample=0.8,
                  colsample_bytree=0.5, tree_method='hist', eval_metric='auc', early_stopping_rounds=50,
                  random_state=seed + c)
        fit = dict(eval_set=[(Fe[data.va], data.Y[data.va, c])], verbose=False)
        try:
            clf = xgb.XGBClassifier(device=device, **kw)
            clf.fit(Fe[data.tr], data.Y[data.tr, c], **fit)
        except Exception as e:
            print(f'[xgb] falling back to CPU ({type(e).__name__})')
            clf = xgb.XGBClassifier(**kw)
            clf.fit(Fe[data.tr], data.Y[data.tr, c], **fit)
        booster = clf.get_booster()[: clf.best_iteration + 1]
        booster.set_param({'device': 'cpu'})
        booster.save_model(os.path.join(rd, f'booster_{cname}.json'))
        Pv[:, c], Pt[:, c] = booster.predict(dva), booster.predict(dte)
        trees += clf.best_iteration + 1
    np.savez_compressed(os.path.join(rd, 'preds.npz'), val=Pv, test=Pt, val_idx=data.va, test_idx=data.te)
    rep = classification_report(data.Y[data.va], Pv, data.Y[data.te], Pt, seed=seed)
    res = dict(model=name, seed=seed, params=float('nan'), n_trees=int(trees), n_features=int(Fe.shape[1]),
               train_time_s=time.time() - t0, **rep)
    with open(res_path, 'w') as f:
        json.dump(res, f, indent=1)
    lo, hi = rep['macro_auc_ci']
    print(f'[train] {name} seed {seed}: TEST macro-AUC {rep["macro_auc"]:.4f} [{lo:.4f}, {hi:.4f}]')
    return res
