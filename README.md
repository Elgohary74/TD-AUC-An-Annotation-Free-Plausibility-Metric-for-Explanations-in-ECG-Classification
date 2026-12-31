# TD-AUC: Plausibility Metric and Faithfulness Analysis for Explanations in ECG Classification

Official code and [Supplementary Material (Tables S1–S18)](docs/supplement.pdf) for **“TD-AUC: An Annotation-Free Plausibility Metric and Faithfulness Analysis for Explanations in ECG Classification”**, including the modular benchmark pipeline and the peer-review revision & sensitivity analysis suite.

## Repository Structure

```text
.
├── src/
│   ├── data.py               # PTB-XL 100 Hz preparation, full & pure MI cohorts, covariate metadata
│   ├── metrics.py            # Macro-AUC, F1 threshold tuning, single & multi-seed paired bootstrap CIs
│   ├── models.py             # 10 ECG classifiers (9 PyTorch deep models + XGBoost) & DeepLIFT fallback registry
│   ├── train.py              # Unified training loop with per-epoch checkpointing & environment logging
│   ├── features_xgb.py       # 388 lead-resolved ECG features + XGBoost boosters
│   ├── xai.py                # 11 attribution methods, LCP, TD-AUC, 2x2 deletion ablation, multi-init sanity, convergence
│   ├── revision_analysis.py  # Zero-retraining statistical & sensitivity analyses addressing peer review
│   └── report.py             # LaTeX table generation with multi-seed CIs and fallback annotations
├── scripts/
│   └── run_revision_suite.py # CLI runner for zero-retraining analyses + optional targeted GPU checks
├── notebooks/
│   ├── ECG_XAI_Revision_All_In_One.ipynb # Single 100% self-contained Colab notebook covering ALL R1 & R2 comments
│   ├── ECG_XAI_Benchmark.ipynb           # Modular Colab notebook backed by src/
│   ├── ECG_XAI_Benchmark_modified.ipynb  # Self-contained benchmark notebook with peer-review Run 5 inline
│   ├── ECG_XAI_Benchmark_original.ipynb  # Original self-contained benchmark notebook
│   ├── ECG_XAI_full_pipeline.ipynb       # Original lead-consistent full pipeline notebook
│   ├── full_piepline_modified.ipynb      # Modified full pipeline notebook with Section 12 peer-review revision suite
│   └── paper_figures_fixed.ipynb         # IEEE print-ready figure regeneration notebook
├── requirements.txt
└── .gitignore
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Benchmark (Colab or Local GPU)
Open [`notebooks/ECG_XAI_Benchmark.ipynb`](notebooks/ECG_XAI_Benchmark.ipynb) in Google Colab (T4 GPU) or Jupyter. Every stage checkpoints to disk and resumes cleanly if interrupted.

### 3. Run the Revision & Sensitivity Suite on Existing Results
If you already have trained checkpoints and saved attributions in `run_root` (no model retraining required):

```bash
# Zero-retraining statistical & sensitivity analyses (CPU, ~1-2 min)
python scripts/run_revision_suite.py \
  --run-root /path/to/lcp_runs \
  --data-dir /path/to/prepared_ptbxl \
  --raw-meta-csv /path/to/ptbxl_processed_metadata.csv

# Include targeted GPU checks (2x2 deletion ablation with 20 random orders,
# 5-init MI-only randomization check, KernelSHAP/LIME sample convergence)
python scripts/run_revision_suite.py \
  --run-root /path/to/lcp_runs \
  --data-dir /path/to/prepared_ptbxl \
  --raw-meta-csv /path/to/ptbxl_processed_metadata.csv \
  --run-gpu-checks
```

## Key Methodological & Statistical Upgrades Included

* **Multi-seed paired bootstrap CIs** ([`src/metrics.py`](src/metrics.py), [`src/report.py`](src/report.py)): Ensures reported 95% CIs correspond to the multi-seed mean rather than seed 0 alone.
* **Per-family accuracy vs. plausibility correlations** ([`src/revision_analysis.py`](src/revision_analysis.py)): Reports Spearman $\rho$ with 95% bootstrap CIs separately for pure gradients, gradient$\times$input, perturbation methods, and individual methods (with and without `SA-Transformer-AE`).
* **Cohort purity, covariate balance & predicted-positive sensitivity** ([`src/data.py`](src/data.py), [`src/revision_analysis.py`](src/revision_analysis.py)): Checks age, sex, and PTB-XL noise flags across cohorts, and re-evaluates TD-AUC on pure `IMI`/`INJIN` vs. `AMI`/`ASMI`/`INJAS`, correctly classified MI cases only, and energy-residualized territory scores.
* **Full 2×2 deletion faithfulness ablation** ([`src/xai.py`](src/xai.py)): Separates `{zero-fill, NORM-replace} × {signed, magnitude}` with 20 random baseline orders, computed both MI-only and pooled, alongside within-model Spearman correlations and `SDG`.
* **Multi-init randomization sanity checks & BH-FDR** ([`src/xai.py`](src/xai.py), [`src/revision_analysis.py`](src/revision_analysis.py)): Evaluates MI-only randomization across multiple random weight initializations, paired trained-vs-random tests, and Benjamini–Hochberg FDR correction.
* **DeepLIFT fallback transparency & perturbation convergence** ([`src/models.py`](src/models.py), [`src/xai.py`](src/xai.py)): Explicitly flags architectures where Captum DeepLIFT falls back to gradients and provides a sample-budget convergence check (`300 / 1000 / 2000`) for KernelSHAP and LIME.
