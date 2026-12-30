"""PTB-XL (100 Hz) preparation for the 5-superclass multi-label task.

Preserves demographic and signal-quality metadata columns (age, sex, static_noise,
baseline_drift, burst_noise, electrodes_problems) when present so cohort covariate
balance can be audited directly. Also supports both full and pure (non-overlapping)
MI territory cohorts for sensitivity analyses.
"""
import ast
import json
import os
import shutil

import numpy as np
import pandas as pd

CLASSES = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
FS = 100

# Full PTB-XL localized infarct SCP codes (primary evaluation)
MI_INFERIOR_CODES = {'IMI', 'ILMI', 'IPMI', 'IPLMI', 'INJIN', 'INJIL'}
MI_ANTERIOR_CODES = {'ASMI', 'AMI', 'ALMI', 'INJAS', 'INJAL'}

# Pure non-overlapping MI codes (excluding posterior IPMI/IPLMI and lateral ILMI/ALMI/INJIL/INJAL)
MI_INFERIOR_PURE = {'IMI', 'INJIN'}
MI_ANTERIOR_PURE = {'AMI', 'ASMI', 'INJAS'}
MI_POSTERIOR_LATERAL = {'IPMI', 'IPLMI', 'ILMI', 'ALMI', 'PMI', 'LMI', 'INJIL', 'INJAL', 'INJLA'}

COHORT_MIN_LIKELIHOOD = 50.0

# Weak spatial ground truth: expected lead territories per clinical contrast
TERRITORIES = {
    'MI': dict(target='MI', pos='inferior', neg='anterior',
               pos_leads=['II', 'III', 'aVF'], neg_leads=['V1', 'V2', 'V3', 'V4']),
    'CD': dict(target='CD', pos='RBBB', neg='LBBB',
               pos_leads=['V1', 'V2'], neg_leads=['I', 'aVL', 'V5', 'V6']),
}

METADATA_COVARIATE_COLS = [
    'age', 'sex', 'height', 'weight', 'nurse', 'site', 'device',
    'baseline_drift', 'static_noise', 'burst_noise', 'electrodes_problems',
    'extra_beats', 'pacemaker', 'validated_by_human', 'second_opinion',
]

DATA_FILES = ['X.npy', 'Y.npy', 'meta.csv', 'stats.json', 'DONE']


def parse_scp_codes(s):
    if isinstance(s, dict):
        return {str(k): float(v or 0.0) for k, v in s.items()}
    if not isinstance(s, str) or not s.strip():
        return {}
    try:
        d = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return {}
    if isinstance(d, dict):
        return {str(k): float(v or 0.0) for k, v in d.items()}
    if isinstance(d, (list, tuple, set)):
        return {str(k): 100.0 for k in d}
    return {}


def _labels_from_codes(codes, diag_map):
    y = np.zeros(len(CLASSES), np.float32)
    for c in codes:
        k = diag_map.get(c)
        if k in CLASSES:
            y[CLASSES.index(k)] = 1.0
    return y


def _labels_from_superclass_column(meta):
    for col in ['diagnostic_superclass', 'superclass', 'superdiagnostic', 'labels']:
        if col in meta.columns:
            Y = np.zeros((len(meta), len(CLASSES)), np.float32)
            for i, s in enumerate(meta[col]):
                for k in parse_scp_codes(s):
                    if k in CLASSES:
                        Y[i, CLASSES.index(k)] = 1.0
            return Y, col
    if all(c in meta.columns for c in CLASSES):
        return meta[CLASSES].values.astype(np.float32), 'one-hot columns'
    raise ValueError('Cannot find labels: need `scp_codes` (preferred) or a superclass column.')


def assign_cohorts(codes, min_likelihood=COHORT_MIN_LIKELIHOOD, pure_mi=False):
    """Assign mutually exclusive (MI, CD) territory cohorts from an SCP-code dict."""
    conf = {c for c, v in codes.items() if v >= min_likelihood}
    present = set(codes)
    mi = ''
    if pure_mi:
        if (conf & MI_INFERIOR_PURE) and not (present & (MI_ANTERIOR_CODES | MI_POSTERIOR_LATERAL)):
            mi = 'inferior'
        elif (conf & MI_ANTERIOR_PURE) and not (present & (MI_INFERIOR_CODES | MI_POSTERIOR_LATERAL)):
            mi = 'anterior'
    else:
        if (conf & MI_INFERIOR_CODES) and not (present & MI_ANTERIOR_CODES):
            mi = 'inferior'
        elif (conf & MI_ANTERIOR_CODES) and not (present & MI_INFERIOR_CODES):
            mi = 'anterior'
    cd = ''
    if 'CRBBB' in conf and 'CLBBB' not in present:
        cd = 'RBBB'
    elif 'CLBBB' in conf and 'CRBBB' not in present:
        cd = 'LBBB'
    return mi, cd


def check_lead_order(X, n=300):
    """Advisory lead-order check via Einthoven / Goldberger limb-lead identities."""
    x = np.asarray(X[:n], dtype=np.float64)
    if x.shape[-1] == 12 and x.shape[1] != 12:
        x = x.transpose(0, 2, 1)
    x = x - x.mean(-1, keepdims=True)
    A = np.stack([x[:, 0].ravel(), x[:, 1].ravel()], 1)
    expected = {'III': (2, -1, 1), 'aVR': (3, -1, -1), 'aVL': (4, 1, -1), 'aVF': (5, -1, 1)}
    report, ok = {}, True
    for name, (k, sa, sb) in expected.items():
        y = x[:, k].ravel()
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        r2_pool = 1 - ((y - A @ coef) ** 2).sum() / ((y ** 2).sum() + 1e-12)
        r2_rec = []
        for s in x:
            B = np.stack([s[0], s[1]], 1)
            c = np.linalg.lstsq(B, s[k], rcond=None)[0]
            r2_rec.append(1 - ((s[k] - B @ c) ** 2).sum() / ((s[k] ** 2).sum() + 1e-12))
        r2_rec = float(np.median(r2_rec))
        report[name] = dict(
            r2_pooled=round(float(r2_pool), 3),
            r2_per_record=round(float(r2_rec), 3),
            signs_ok=bool(np.sign(coef[0]) == sa and np.sign(coef[1]) == sb),
        )
        ok = ok and max(r2_pool, r2_rec) > 0.9 and report[name]['signs_ok']
    print('[data] lead-order check (limb leads regressed on I and II):', report)
    print('[data] lead order looks standard' if ok else
          '[data] WARNING: limb-lead identities hold poorly. Check lead order I..V6.')
    return ok, report


def prepare_data(x_npy, meta_csv, scp_csv, out_dir, overwrite=False, chunk=1024):
    """Create the prepared dataset once (~1 GB). Skips if DONE exists."""
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, 'DONE')) and not overwrite:
        print(f'[data] prepared data already in {out_dir}')
        return
    X = np.load(x_npy, mmap_mode='r')
    meta = pd.read_csv(meta_csv)
    print(f'[data] X: {X.shape} {X.dtype} | metadata: {meta.shape}')
    if X.ndim != 3:
        raise ValueError(f'expected a 3-D signal array, got {X.shape}')
    if len(X) != len(meta):
        raise ValueError(f'X has {len(X)} rows but metadata has {len(meta)}')
    if X.shape[2] == 12:
        chan_last = True
    elif X.shape[1] == 12:
        chan_last = False
    else:
        raise ValueError(f'cannot find the 12-lead axis in {X.shape}')
    T = X.shape[1] if chan_last else X.shape[2]
    fold_col = next((c for c in ['strat_fold', 'fold', 'stratified_fold'] if c in meta.columns), None)
    if fold_col is None:
        raise ValueError('metadata needs the official PTB-XL `strat_fold` column')
    scp = pd.read_csv(scp_csv, index_col=0)
    diag_map = scp.loc[scp['diagnostic'] == 1, 'diagnostic_class'].dropna().to_dict()
    if 'scp_codes' in meta.columns:
        codes = [parse_scp_codes(s) for s in meta['scp_codes']]
        Y = np.stack([_labels_from_codes(c, diag_map) for c in codes])
        coh = [assign_cohorts(c, pure_mi=False) for c in codes]
        coh_pure = [assign_cohorts(c, pure_mi=True) for c in codes]
        print('[data] labels derived from scp_codes + scp_statements.diagnostic_class')
    else:
        Y, src = _labels_from_superclass_column(meta)
        coh = [('', '')] * len(meta)
        coh_pure = [('', '')] * len(meta)
        print(f'[data] WARNING: no scp_codes column; labels from {src}; territory cohorts unavailable')
    keep = np.where(Y.sum(1) > 0)[0]
    print(f'[data] keeping {len(keep)}/{len(meta)} records with >= 1 superclass label')
    check_lead_order(X[keep[:300]])
    fold = meta[fold_col].values.astype(int)
    xo = np.lib.format.open_memmap(
        os.path.join(out_dir, 'X.npy'), mode='w+', dtype=np.float32, shape=(len(keep), 12, T)
    )
    s1, s2, cnt = np.zeros(12), np.zeros(12), 0
    for i in range(0, len(keep), chunk):
        idx = keep[i:i + chunk]
        xb = np.asarray(X[idx], dtype=np.float32)
        if chan_last:
            xb = xb.transpose(0, 2, 1)
        xb = np.nan_to_num(xb, nan=0.0, posinf=0.0, neginf=0.0)
        xo[i:i + len(idx)] = xb
        tr = fold[idx] <= 8
        if tr.any():
            xt = xb[tr].astype(np.float64)
            s1 += xt.sum((0, 2))
            s2 += (xt ** 2).sum((0, 2))
            cnt += xt.shape[0] * xt.shape[2]
    xo.flush()
    del xo
    mean = s1 / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-12))
    np.save(os.path.join(out_dir, 'Y.npy'), Y[keep])
    m = pd.DataFrame({
        'row': keep,
        'ecg_id': meta['ecg_id'].values[keep] if 'ecg_id' in meta.columns else keep,
        'patient_id': meta['patient_id'].values[keep] if 'patient_id' in meta.columns else -1,
        'strat_fold': fold[keep],
        'cohort_MI': [coh[k][0] for k in keep],
        'cohort_MI_pure': [coh_pure[k][0] for k in keep],
        'cohort_CD': [coh[k][1] for k in keep],
    })
    for j, c in enumerate(CLASSES):
        m[c] = Y[keep, j].astype(int)
    if 'scp_codes' in meta.columns:
        m['scp_codes'] = meta['scp_codes'].values[keep]
    for col in METADATA_COVARIATE_COLS:
        if col in meta.columns:
            m[col] = meta[col].values[keep]
    m.to_csv(os.path.join(out_dir, 'meta.csv'), index=False)
    with open(os.path.join(out_dir, 'stats.json'), 'w') as f:
        json.dump(dict(mean=mean.tolist(), std=std.tolist(), fs=FS, T=int(T), leads=LEADS,
                       classes=CLASSES), f, indent=1)
    with open(os.path.join(out_dir, 'DONE'), 'w') as f:
        f.write('ok')
    _summary(m)


def _summary(m):
    for split, sel in [('train', m.strat_fold <= 8), ('val', m.strat_fold == 9), ('test', m.strat_fold == 10)]:
        s = m[sel]
        prev = ', '.join(f'{c} {s[c].mean():.1%}' for c in CLASSES)
        print(f'[data] {split:5s} n={len(s):5d} | {prev}')
    t = m[m.strat_fold == 10]
    print('[data] test cohorts MI:', t.cohort_MI.value_counts().to_dict(),
          '| MI_pure:', t.cohort_MI_pure.value_counts().to_dict(),
          '| CD:', t.cohort_CD.value_counts().to_dict())


def copy_local(src, dst):
    """Copy prepared data from Drive to fast local disk (skips unchanged files)."""
    os.makedirs(dst, exist_ok=True)
    for f in DATA_FILES:
        s, d = os.path.join(src, f), os.path.join(dst, f)
        if not os.path.exists(s):
            raise FileNotFoundError(f'{s} missing: run prepare_data first')
        if not os.path.exists(d) or os.path.getsize(s) != os.path.getsize(d):
            shutil.copy2(s, d)
    print(f'[data] local copy ready in {dst}')


class ECGData:
    """Prepared PTB-XL in memory, z-normalised per lead with training-fold statistics."""

    def __init__(self, data_dir, load_signals=True):
        self.dir = data_dir
        self.meta = pd.read_csv(os.path.join(data_dir, 'meta.csv'), keep_default_na=False)
        self.Y = np.load(os.path.join(data_dir, 'Y.npy')).astype(np.float32)
        with open(os.path.join(data_dir, 'stats.json')) as f:
            st = json.load(f)
        self.mean = np.asarray(st['mean'], np.float32)[None, :, None]
        self.std = np.asarray(st['std'], np.float32)[None, :, None]
        fold = self.meta['strat_fold'].values.astype(int)
        self.tr = np.where(fold <= 8)[0]
        self.va = np.where(fold == 9)[0]
        self.te = np.where(fold == 10)[0]
        self.X = None
        if load_signals:
            X = np.load(os.path.join(data_dir, 'X.npy'))
            for i in range(0, len(X), 2048):
                X[i:i + 2048] -= self.mean
                X[i:i + 2048] /= self.std
            self.X = X
        print(f'[data] train {len(self.tr)} | val {len(self.va)} | test {len(self.te)}')
