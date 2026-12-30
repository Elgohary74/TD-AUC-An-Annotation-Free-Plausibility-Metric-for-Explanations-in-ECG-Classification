"""Classification metrics, validation-tuned thresholds, and single/multi-seed bootstrap CIs."""
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score

from .data import CLASSES


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def auc_safe(y, s):
    y = np.asarray(y)
    if len(y) == 0 or y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, s))


def macro_auc(Y, P):
    vals = np.array([auc_safe(Y[:, c], P[:, c]) for c in range(Y.shape[1])])
    return float(np.nanmean(vals)) if np.isfinite(vals).any() else float('nan')


def bootstrap_ci(fn, n_items, n_boot=1000, seed=0):
    """Percentile bootstrap (2.5, 97.5) of a statistic fn(indices)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        v = fn(rng.integers(0, n_items, n_items))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float('nan'), float('nan')
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def multi_seed_bootstrap_ci(Yt, P_list, n_boot=1000, seed=0):
    """Paired-test-set bootstrap CI for the multi-seed mean macro-AUC.

    On each bootstrap resample of test ECGs, evaluates macro-AUC for every seed
    on the same resampled indices and averages across seeds, so the 95% CI is
    guaranteed to match the reported multi-seed mean.
    """
    n_items = len(Yt)

    def _stat(idx):
        return float(np.mean([macro_auc(Yt[idx], P[idx]) for P in P_list]))

    return bootstrap_ci(_stat, n_items, n_boot=n_boot, seed=seed)


def tune_thresholds(Y, P, grid=np.linspace(0.02, 0.98, 49)):
    """Per-class threshold maximising F1 on the validation fold."""
    th = np.full(Y.shape[1], 0.5)
    for c in range(Y.shape[1]):
        f = [f1_score(Y[:, c], P[:, c] >= g, zero_division=0) for g in grid]
        th[c] = grid[int(np.argmax(f))]
    return th


def classification_report(Yv, Pv, Yt, Pt, n_boot=1000, seed=0):
    th = tune_thresholds(Yv, Pv)
    pc_auc = {c: auc_safe(Yt[:, j], Pt[:, j]) for j, c in enumerate(CLASSES)}
    pc_f1 = {c: float(f1_score(Yt[:, j], Pt[:, j] >= th[j], zero_division=0)) for j, c in enumerate(CLASSES)}
    pc_ap = {
        c: (float(average_precision_score(Yt[:, j], Pt[:, j])) if Yt[:, j].any() else float('nan'))
        for j, c in enumerate(CLASSES)
    }
    lo, hi = bootstrap_ci(lambda i: macro_auc(Yt[i], Pt[i]), len(Yt), n_boot, seed)
    return dict(
        macro_auc=macro_auc(Yt, Pt),
        macro_auc_ci=[lo, hi],
        macro_f1=float(np.mean(list(pc_f1.values()))),
        macro_auprc=float(np.nanmean(list(pc_ap.values()))),
        per_class_auc=pc_auc,
        per_class_f1=pc_f1,
        per_class_auprc=pc_ap,
        thresholds=th.tolist(),
        val_macro_auc=macro_auc(Yv, Pv),
    )
