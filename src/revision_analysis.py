"""Comprehensive zero-retraining statistical & sensitivity analyses addressing peer review.

Every function operates on existing saved artifacts in `run_root` (results.json, preds.npz,
xai/*/summary.json, faith2.json, faith_ablation.json, sanity*.json, probs.npy, *.npz)
without requiring model retraining.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon, chi2_contingency

from .data import CLASSES, LEADS, TERRITORIES, assign_cohorts, parse_scp_codes
from .metrics import auc_safe, bootstrap_ci
from .models import DISPLAY_NAMES, DEEPLIFT_FALLBACK_MODELS
from .report import FAMILIES, available_xai_seeds, collect_performance, collect_xai_seeds
from .xai import METHOD_DISPLAY, PERT_METHODS


def _bh_fdr(pvals):
    """Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n)
    out[order] = adj
    q[ok] = out
    return q


def _spearman_with_ci(x, y, n_boot=2000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return dict(n=int(len(x)), rho=np.nan, p=np.nan, ci_lo=np.nan, ci_hi=np.nan)
    rho, p = spearmanr(x, y)
    lo, hi = bootstrap_ci(lambda i: spearmanr(x[i], y[i])[0], len(x), n_boot=n_boot, seed=seed)
    return dict(n=int(len(x)), rho=float(rho), p=float(p), ci_lo=float(lo), ci_hi=float(hi))


def cohort_covariate_balance(meta_df, samples):
    """Compare age, sex, and PTB-XL signal-quality flags between inferior and anterior MI cohorts."""
    idx = np.asarray(samples['idx'], int)
    cohorts = np.asarray(samples['cohort'])
    sub = meta_df.iloc[idx].copy()
    sub['cohort'] = cohorts
    inf = sub[sub['cohort'] == 'inferior']
    ant = sub[sub['cohort'] == 'anterior']
    rows = []
    if 'age' in sub.columns:
        a1 = pd.to_numeric(inf['age'], errors='coerce').dropna()
        a2 = pd.to_numeric(ant['age'], errors='coerce').dropna()
        if len(a1) and len(a2):
            _, p = mannwhitneyu(a1, a2, alternative='two-sided')
            rows.append(dict(
                covariate='age',
                inferior=f'{a1.mean():.1f} ± {a1.std():.1f} (n={len(a1)})',
                anterior=f'{a2.mean():.1f} ± {a2.std():.1f} (n={len(a2)})',
                p_value=float(p),
            ))
    if 'sex' in sub.columns:
        s1 = pd.to_numeric(inf['sex'], errors='coerce').dropna()
        s2 = pd.to_numeric(ant['sex'], errors='coerce').dropna()
        if len(s1) and len(s2):
            tab = [[(s1 == 1).sum(), (s1 == 0).sum()], [(s2 == 1).sum(), (s2 == 0).sum()]]
            _, p, _, _ = chi2_contingency(tab)
            rows.append(dict(
                covariate='sex (code==1 %)',
                inferior=f'{100 * (s1 == 1).mean():.1f}% (n={len(s1)})',
                anterior=f'{100 * (s2 == 1).mean():.1f}% (n={len(s2)})',
                p_value=float(p),
            ))
    for col in ['baseline_drift', 'static_noise', 'burst_noise', 'electrodes_problems', 'validated_by_human']:
        if col in sub.columns:
            b1 = inf[col].astype(str).str.strip().replace({'nan': '', 'None': '', 'False': '', '0': '', '0.0': ''}) != ''
            b2 = ant[col].astype(str).str.strip().replace({'nan': '', 'None': '', 'False': '', '0': '', '0.0': ''}) != ''
            tab = [[int(b1.sum()), int((~b1).sum())], [int(b2.sum()), int((~b2).sum())]]
            p = float(chi2_contingency(tab)[1]) if (tab[0][0] + tab[1][0] > 0 and tab[0][1] + tab[1][1] > 0) else 1.0
            rows.append(dict(
                covariate=col,
                inferior=f'{100 * b1.mean():.1f}% ({int(b1.sum())}/{len(b1)})',
                anterior=f'{100 * b2.mean():.1f}% ({int(b2.sum())}/{len(b2)})',
                p_value=p,
            ))
    return pd.DataFrame(rows)


def accuracy_vs_plausibility_by_family(perf, xai, n_boot=2000):
    """Compute Spearman rho + 95% bootstrap CI between macro-AUC and TD-AUC_MI per method/family,
    both with all models and excluding SA-Transformer-AE (leverage check).
    """
    acc = perf.groupby('model')['macro_auc'].mean()
    ok = xai[xai.status == 'ok']
    groups = {
        'Perturbation (all 10 models)': PERT_METHODS,
        'Pure Gradients (9 deep models)': FAMILIES['Grad'],
        'GradxInput family (9 deep models)': FAMILIES['Inputx'],
        'Saliency only (9 deep models)': ['saliency'],
        'SmoothGrad only (9 deep models)': ['smoothgrad'],
        'Integrated Gradients only (9 deep models)': ['ig'],
        'Occlusion only (10 models)': ['occlusion'],
        'LIME only (10 models)': ['lime'],
        'KernelSHAP only (10 models)': ['kernelshap'],
    }
    rows = []
    for label, ms in groups.items():
        sub = ok[ok.method.isin(ms)].groupby('model')['td_MI'].mean()
        common = acc.index.intersection(sub.index)
        st_all = _spearman_with_ci(acc.loc[common], sub.loc[common], n_boot=n_boot)
        rows.append(dict(group=label, subset='all', **st_all))
        no_sa = [m for m in common if m != 'sa_transformer_ae']
        st_no_sa = _spearman_with_ci(acc.loc[no_sa], sub.loc[no_sa], n_boot=n_boot)
        rows.append(dict(group=label, subset='excl_SA_Transformer', **st_no_sa))
    return pd.DataFrame(rows)


def td_auc_sensitivity(run_root, data, seeds=None, n_boot=1000):
    """Re-evaluate TD-AUC_MI from saved LCPs under:
      1. Full MI cohort (multi-seed paired bootstrap CI)
      2. Pure MI cohort (IMI/INJIN vs AMI/ASMI/INJAS, no posterior/lateral overlap)
      3. Correctly classified MI only (probs[:, MI] >= validation-tuned threshold)
      4. Energy-adjusted TD-AUC (residualizing territory score s on input-energy s_energy)
    """
    seeds = seeds or available_xai_seeds(run_root)
    sp = os.path.join(run_root, 'xai', 'samples.json')
    if not seeds or not os.path.exists(sp):
        return pd.DataFrame()
    with open(sp) as f:
        smp = json.load(f)
    idx = np.asarray(smp['idx'], int)
    cohorts = np.asarray(smp['cohort'])
    mi_idx = np.where(np.isin(cohorts, ['inferior', 'anterior']))[0]
    y_full = (cohorts[mi_idx] == 'inferior').astype(int)

    # Pure MI labels from meta.csv scp_codes
    if 'cohort_MI_pure' in data.meta.columns:
        pure_col = data.meta['cohort_MI_pure'].astype(str).values[idx]
    elif 'scp_codes' in data.meta.columns:
        pure_col = np.array([assign_cohorts(parse_scp_codes(s), pure_mi=True)[0]
                             for s in data.meta['scp_codes'].values[idx]])
    else:
        pure_col = np.full(len(idx), '')
    pure_mask = np.isin(pure_col[mi_idx], ['inferior', 'anterior'])
    y_pure = (pure_col[mi_idx][pure_mask] == 'inferior').astype(int)

    pos = [LEADS.index(l) for l in TERRITORIES['MI']['pos_leads']]
    neg = [LEADS.index(l) for l in TERRITORIES['MI']['neg_leads']]

    # Input-energy territory score for energy-adjusted residualization
    X_mi = data.X[idx[mi_idx]] if data.X is not None else None
    s_energy = None
    if X_mi is not None:
        en = np.abs(X_mi).sum(-1)
        en = en / (en.sum(1, keepdims=True) + 1e-12)
        s_energy = en[:, pos].sum(1) - en[:, neg].sum(1)

    mi_cls = CLASSES.index('MI')
    models = sorted({os.path.basename(d).rsplit('_s', 1)[0]
                     for d in glob.glob(os.path.join(run_root, 'xai', f'*_s{seeds[0]}'))})
    rows = []
    for m in models:
        # Load thresholds & probs per seed
        seed_correct = []
        for s in seeds:
            rp = os.path.join(run_root, f'{m}_s{s}', 'results.json')
            pp = os.path.join(run_root, 'xai', f'{m}_s{s}', 'probs.npy')
            if os.path.exists(rp) and os.path.exists(pp):
                with open(rp) as f:
                    th = json.load(f)['thresholds'][mi_cls]
                pr = np.load(pp)[mi_idx, mi_cls]
                seed_correct.append(pr >= th)
        npz_files = sorted(glob.glob(os.path.join(run_root, 'xai', f'{m}_s{seeds[0]}', '*.npz')))
        methods = [os.path.splitext(os.path.basename(p))[0] for p in npz_files
                   if not os.path.basename(p).startswith(('deletion_', 'faith'))]
        for me in methods:
            s_list = []
            for s in seeds:
                p = os.path.join(run_root, 'xai', f'{m}_s{s}', f'{me}.npz')
                if os.path.exists(p):
                    lcp = np.load(p)['lcp'][mi_idx]
                    s_list.append(lcp[:, pos].sum(1) - lcp[:, neg].sum(1))
            if not s_list:
                continue
            # Full MI + multi-seed paired bootstrap CI
            aucs_full = [auc_safe(y_full, sv) for sv in s_list]
            lo, hi = bootstrap_ci(lambda ii: float(np.mean([auc_safe(y_full[ii], sv[ii]) for sv in s_list])),
                                  len(y_full), n_boot=n_boot, seed=0)
            # Pure MI
            auc_pure = float(np.mean([auc_safe(y_pure, sv[pure_mask]) for sv in s_list])) if pure_mask.sum() >= 10 else np.nan
            # Correctly classified MI only
            if len(seed_correct) == len(s_list):
                aucs_tp = [auc_safe(y_full[cm], sv[cm]) for sv, cm in zip(s_list, seed_correct)]
                auc_tp = float(np.nanmean(aucs_tp))
                n_tp = float(np.mean([cm.sum() for cm in seed_correct]))
            else:
                auc_tp, n_tp = np.nan, np.nan
            # Energy-adjusted (residualized) TD-AUC
            if s_energy is not None:
                aucs_ea = []
                X_e = np.column_stack([np.ones_like(s_energy), s_energy])
                for sv in s_list:
                    beta = np.linalg.lstsq(X_e, sv, rcond=None)[0]
                    resid = sv - X_e @ beta
                    aucs_ea.append(auc_safe(y_full, resid))
                auc_ea = float(np.mean(aucs_ea))
            else:
                auc_ea = np.nan
            rows.append(dict(
                model=m, method=me, n_seeds=len(s_list),
                td_MI_full=float(np.mean(aucs_full)), td_MI_ci_lo=lo, td_MI_ci_hi=hi,
                td_MI_pure=auc_pure, n_pure=int(pure_mask.sum()),
                td_MI_correct_only=auc_tp, n_correct_mean=n_tp,
                td_MI_energy_adj=auc_ea,
            ))
    return pd.DataFrame(rows)


def faithfulness_within_model_and_ablation(xai, n_boot=2000):
    """Within-model Spearman correlations (avoiding non-independent pooling) + anchor-exclusion checks."""
    ok = xai[(xai.status == 'ok') & (xai.method != 'energy')]
    metrics = [c for c in ['ldg', 'ldg_mag', 'ldg_signed_norm', 'ldg_ms', 'ldg_ms_MI', 'sdg']
               if c in ok.columns and ok[c].notna().any()]
    within_rows = []
    for col in metrics:
        per_model = []
        for m, gm in ok.groupby('model'):
            sub = gm.dropna(subset=[col, 'td_MI'])
            if len(sub) >= 4:
                r, _ = spearmanr(sub[col], sub['td_MI'])
                if np.isfinite(r):
                    per_model.append(dict(model=m, rho=float(r), n_methods=len(sub)))
        rhos = np.array([d['rho'] for d in per_model])
        # Pooled excl. single-model methods (TreeSHAP, Attention rollout, Prototype-IG)
        generic = ok[~ok.method.isin(['treeshap', 'attention', 'prototype'])].dropna(subset=[col, 'td_MI'])
        g_rho, g_p = spearmanr(generic[col], generic['td_MI']) if len(generic) >= 4 else (np.nan, np.nan)
        # Cluster bootstrap across models
        if len(rhos) >= 3:
            lo, hi = bootstrap_ci(lambda i: float(np.mean(rhos[i])), len(rhos), n_boot=n_boot, seed=0)
        else:
            lo, hi = np.nan, np.nan
        within_rows.append(dict(
            metric=col,
            within_model_mean_rho=float(np.mean(rhos)) if len(rhos) else np.nan,
            within_model_sd_rho=float(np.std(rhos, ddof=1)) if len(rhos) > 1 else np.nan,
            within_model_ci_lo=lo, within_model_ci_hi=hi,
            n_models=len(rhos),
            pooled_generic_only_rho=float(g_rho),
            pooled_generic_only_p=float(g_p),
        ))
    return pd.DataFrame(within_rows)


def saliency_vs_smoothgrad_test(xai, n_boot=2000):
    """Paired test comparing Saliency vs SmoothGrad TD-AUC_MI across the 9 deep models."""
    ok = xai[(xai.status == 'ok') & xai.method.isin(['saliency', 'smoothgrad'])]
    piv = ok.pivot_table(index='model', columns='method', values='td_MI').dropna()
    if len(piv) < 3 or 'saliency' not in piv or 'smoothgrad' not in piv:
        return {}
    diff = (piv['saliency'] - piv['smoothgrad']).values
    stat, p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
    lo, hi = bootstrap_ci(lambda i: float(np.mean(diff[i])), len(diff), n_boot=n_boot, seed=0)
    return dict(
        n_models=int(len(diff)),
        saliency_mean=float(piv['saliency'].mean()),
        smoothgrad_mean=float(piv['smoothgrad'].mean()),
        mean_diff=float(diff.mean()),
        diff_ci_lo=lo, diff_ci_hi=hi,
        wilcoxon_stat=float(stat), wilcoxon_p=float(p),
    )


def paired_randomization_and_fdr(xai):
    """Compare trained TD-AUC_MI against each pair's own randomized-weight baseline + BH-FDR."""
    ok = xai[(xai.status == 'ok') & (xai.method != 'energy')].copy()
    sub = ok.dropna(subset=['td_MI', 'td_MI_rand']).copy()
    if sub.empty:
        return {}
    diff = (sub['td_MI'] - sub['td_MI_rand']).values
    stat, p = wilcoxon(diff, alternative='greater') if np.any(diff != 0) else (0.0, 1.0)
    # Approximate two-sided z-test per pair vs 0.5 using bootstrap CI width (SE ~ (hi - lo) / 3.92)
    z_rows = ok.dropna(subset=['td_MI', 'td_MI_lo', 'td_MI_hi']).copy()
    if not z_rows.empty:
        from scipy.stats import norm
        se = np.maximum((z_rows['td_MI_hi'] - z_rows['td_MI_lo']) / 3.92, 1e-4)
        p_vs_05 = 1.0 - norm.cdf((z_rows['td_MI'] - 0.5) / se)
        q_vs_05 = _bh_fdr(p_vs_05)
        frac_fdr_05 = float((q_vs_05 < 0.05).mean())
    else:
        frac_fdr_05 = np.nan
    return dict(
        n_pairs_with_rand=int(len(sub)),
        mean_trained=float(sub['td_MI'].mean()),
        mean_random=float(sub['td_MI_rand'].mean()),
        mean_delta=float(diff.mean()),
        frac_trained_gt_rand=float((diff > 0).mean()),
        wilcoxon_greater_p=float(p),
        frac_sig_vs_05_bh_fdr=frac_fdr_05,
    )


def deeplift_fallback_audit(xai):
    """Compare DeepLIFT across all 9 models vs. the 6 native-DeepLIFT CNNs."""
    ok = xai[(xai.status == 'ok') & (xai.method == 'deeplift')]
    native = ok[~ok.model.isin(DEEPLIFT_FALLBACK_MODELS)]
    fallback = ok[ok.model.isin(DEEPLIFT_FALLBACK_MODELS)]
    return dict(
        all_9_mean_td_MI=float(ok.td_MI.mean()) if len(ok) else np.nan,
        native_6_mean_td_MI=float(native.td_MI.mean()) if len(native) else np.nan,
        fallback_3_mean_td_MI=float(fallback.td_MI.mean()) if len(fallback) else np.nan,
        fallback_models=DEEPLIFT_FALLBACK_MODELS,
    )


def common_9_model_summary(xai):
    """Method summary restricted strictly to the 9 deep models (comparable n_m = 9 across families)."""
    ok = xai[(xai.status == 'ok') & (xai.model != 'xgb_features') & (~xai.method.isin(['treeshap', 'attention', 'prototype', 'energy']))]
    cols = [c for c in ['td_MI', 'td_CD', 'ldg', 'ldg_mag', 'ldg_ms', 'sdg', 'rho_rand'] if c in ok.columns]
    return ok.groupby('method')[cols].agg(['mean', 'std', 'count'])


def run_all_zero_retraining_analyses(run_root, data, raw_meta_csv=None, out_dir=None):
    """Run the full zero-retraining reviewer-revision suite and save CSV/JSON/Markdown reports."""
    out = out_dir or os.path.join(run_root, 'revision_analysis')
    os.makedirs(out, exist_ok=True)
    perf = collect_performance(run_root)
    seeds = available_xai_seeds(run_root)
    if not seeds:
        raise RuntimeError(f'No complete XAI seeds found under {run_root}/xai')
    xs, xai = collect_xai_seeds(run_root, seeds)

    # 1. Accuracy vs plausibility across all method families
    acc_df = accuracy_vs_plausibility_by_family(perf, xai)
    acc_df.to_csv(os.path.join(out, 'acc_vs_plaus_by_family.csv'), index=False)

    # 2. Cohort covariate balance
    with open(os.path.join(run_root, 'xai', 'samples.json')) as f:
        smp = json.load(f)
    meta_for_bal = data.meta
    if raw_meta_csv and os.path.exists(raw_meta_csv):
        raw_m = pd.read_csv(raw_meta_csv)
        if 'ecg_id' in data.meta.columns and 'ecg_id' in raw_m.columns:
            extra_cols = [c for c in raw_m.columns if c not in data.meta.columns]
            meta_for_bal = data.meta.merge(raw_m[['ecg_id'] + extra_cols], on='ecg_id', how='left')
    cov_df = cohort_covariate_balance(meta_for_bal, smp)
    cov_df.to_csv(os.path.join(out, 'cohort_covariate_balance.csv'), index=False)

    # 3. TD-AUC sensitivity (full, pure MI, correctly classified, energy-adjusted, multi-seed CI)
    sens_df = td_auc_sensitivity(run_root, data, seeds=seeds)
    sens_df.to_csv(os.path.join(out, 'td_auc_sensitivity.csv'), index=False)

    # 4. Within-model faithfulness correlations & ablation
    faith_df = faithfulness_within_model_and_ablation(xai)
    faith_df.to_csv(os.path.join(out, 'faithfulness_within_model.csv'), index=False)

    # 5. Saliency vs SmoothGrad paired test, randomization + FDR, DeepLIFT fallback audit
    sal_sg = saliency_vs_smoothgrad_test(xai)
    rand_fdr = paired_randomization_and_fdr(xai)
    dl_audit = deeplift_fallback_audit(xai)

    # 6. Common 9-model summary
    c9 = common_9_model_summary(xai)
    c9.to_csv(os.path.join(out, 'common_9_model_summary.csv'))

    summary = dict(
        seeds=seeds,
        saliency_vs_smoothgrad=sal_sg,
        randomization_and_fdr=rand_fdr,
        deeplift_fallback_audit=dl_audit,
    )
    with open(os.path.join(out, 'revision_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'[revision] All zero-retraining analyses saved to {out}')
    return dict(acc_vs_plaus=acc_df, covariates=cov_df, sensitivity=sens_df,
                faithfulness=faith_df, common9=c9, summary=summary)
