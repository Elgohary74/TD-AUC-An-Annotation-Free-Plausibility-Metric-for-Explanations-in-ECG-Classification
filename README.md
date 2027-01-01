<div align="center">

# TD-AUC: An Annotation-Free Plausibility Metric and Faithfulness Analysis for Explanations in ECG Classification

**Elgohary Khedr¹ · Osama Abdelwahhab¹ · Mohamed Lagab¹ · Rana Abdelfattah¹† · Mayada Hadhoud¹˒²**

¹ *School of Computational Science and Artificial Intelligence, Zewail City of Science, Technology and Innovation, Giza, Egypt*  
² *Computer Engineering Department, Faculty of Engineering, Cairo University, Cairo, Egypt*

[![IEEE Xplore](https://img.shields.io/badge/Published-IEEE%20Xplore-00629B?logo=ieee&logoColor=white)](#citation)
[![LaTeX](https://img.shields.io/badge/Paper-LaTeX%20Source-008080?logo=latex&logoColor=white)](paper/main.tex)
[![Supplement](https://img.shields.io/badge/Supplement-Tables%20S1--S20%20(PDF)-B31B1B?logo=adobeacrobatreader&logoColor=white)](docs/supplement.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-PTB--XL%20v1.0.3-2E7D32)](https://physionet.org/content/ptb-xl/1.0.3/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)

</div>

---

## Overview

Post-hoc attribution maps for deep-learning 12-lead ECG classifiers are frequently evaluated by inspecting a few illustrative heatmaps, without systematic assessment of **clinical plausibility** or **faithfulness**.

This repository provides the official code, modular Python benchmark, self-contained Google Colab notebooks, and full **[Supplementary Material (Tables S1–S20)](docs/supplement.pdf)** for **TD-AUC (Territory Discrimination AUC)**—a controlled, label-derived metric that evaluates whether explanations for the coarse superclass *myocardial infarction (MI)* automatically distinguish **inferior MI** (`II, III, aVF`) from **anterior MI** (`V1–V4`) without any localization supervision during training and without additional region-level annotations.

<p align="center">
  <img src="docs/figures/fig_method.png" alt="TD-AUC Method Overview" width="100%">
  <br>
  <em><b>Figure 1 — TD-AUC Pipeline on Real PTB-XL Data (TCN, Integrated Gradients, seed 0).</b> (a) Attribution magnitude for class MI on an inferior-MI ECG; (b) 12 × 10 one-second segment magnitudes; (c) Lead Contribution Profile (LCP) comparing inferior (red) and anterior (blue) territories; (d) Territory score distribution across 150 inferior vs. 150 anterior test ECGs yielding TD-AUC = 0.80.</em>
</p>

---

## Key Findings

* **Most models recover anatomical territories without localization supervision:** Across **10 classifier architectures × 3 training seeds × up to 11 attribution methods**, **88.5% (69/78)** of model–method pairs exceed a 1,000-draw label-permutation null (BH-FDR $q < 0.05$) and **92.9% (52/56 tested deep-model pairs)** exceed their own 5-initialization randomized-weight baseline (`0.752` trained vs. `0.507` random), while the input-energy control stays at `0.50`.
* **Plain gradient Saliency leads generic deep methods and passes every sanity & control check:** Plain **Saliency** (`TD-AUC = 0.91`, paired Wilcoxon vs. SmoothGrad `0.87`: $p = 0.039$) passes 5-init parameter randomization ($\rho_{\mathrm{rand}} = 0.12$) and drops to chance on separate single-label `HYP`-only models (`0.50–0.58`) and shuffled-MI controls (`0.57`). Conversely, **gradient×input methods** (`Grad×Input`, `IG`, `DeepLIFT`) remain largely input-dominated ($\rho_{\mathrm{rand}} = 0.60\text{–}0.64$).
* **No consistent accuracy–plausibility relationship could be established:** Across architectures ($n = 9\text{–}10$), macro-AUC is uncorrelated with perturbation TD-AUC ($\rho = -0.01$, 95% CI $[-0.79, 0.76]$; matched 9-model seed-0 sensitivity $\rho = 0.05$ with converged KernelSHAP at 2,000 coalitions), whereas pure gradients show a positive trend ($\rho = +0.62$, $[-0.16, 0.95]$; SmoothGrad $\rho = +0.73$, $p = 0.025$).
* **Deletion faithfulness depends on both the ranking rule and replacement operator—validated by 2×2 ablation & FCN ROAR:** Standard signed zero-filling (`LDG`) favors zero-masking perturbations and correlates *negatively* with TD-AUC (within-model $\rho = -0.36$, MixedLM $p < 0.001$). Switching to magnitude-ranked normal-ECG replacement (`LDG*`) aligns faithfulness with territory concordance (within-model $\rho = +0.47$, generic-only pooled $\rho = +0.64$, MixedLM $p < 0.001$). Under distribution-shift-free **FCN lead-level Remove-and-Retrain (ROAR)**, **Saliency** causes the largest retrained MI AUC drop (`-0.038` at $k=4$, `-0.041` at $k=6$), ahead of `IG` (`-0.008 / -0.036`), `LIME` (`-0.009 / -0.007`), and `Random` (`-0.0002 / -0.0016`).

---

## Visual Results

### 1. Full 10-Architecture × 11-Method Benchmark
<p align="center">
  <img src="docs/figures/fig_heatmap.png" alt="Full 10x11 TD-AUC and LDG Heatmap" width="100%">
  <br>
  <em><b>Figure 2 — Explanation Quality Across Every Model–Method Pair.</b> Left: MI TD-AUC (inferior vs. anterior); Middle: CD amplitude-confounded stress test (RBBB vs. LBBB, input energy = 0.12); Right: Lead-deletion gain (LDG). Rows are sorted by 3-seed test macro-AUC.</em>
</p>

### 2. Accuracy vs. Plausibility, Faithfulness Alignment & 5-Init Sanity Check
<p align="center">
  <img src="docs/figures/fig_summary.png" alt="Summary of Plausibility, Faithfulness, and Sanity Checks" width="100%">
  <br>
  <em><b>Figure 3 (Paper Fig. 4) — Multi-Dimensional Explanation Audit.</b> (a) Macro-AUC vs. TD-AUC for pure gradients (blue, ρ = +0.62) and perturbation methods (red, ρ = −0.01); (b) TD-AUC vs. bias-corrected faithfulness (LDG*) colored by randomization rank correlation ρ<sub>rand</sub> (blue passes sanity, including KernelSHAP = 0.03 and LIME = 0.13); (c) 5-initialization MI-only parameter randomization check.</em>
</p>

### 3. Lead Contribution Profiles: Primary MI Contrast vs. Amplitude-Confounded CD Stress Test
<p align="center">
  <img src="docs/figures/fig_lcp.png" alt="Mean Lead Contribution Profile Differences for TCN" width="52%">
  <br>
  <em><b>Figure 4 (Paper Fig. 3) — Mean LCP Differences for TCN.</b> On MI (top), attributions shift cleanly toward inferior leads (red) and away from anterior leads (blue) while input energy stays flat. On CD (bottom), higher LBBB energy in V1–V3 confounds input-energy (0.12), exposing amplitude-driven attribution methods.</em>
</p>

---

## Summary Benchmark Highlights

| Attribution Method | Family | $n_m$ | TD-AUC (MI) | TD-AUC (CD) | LDG | LDG$_{\text{mag}}$ | LDG$^*$ | SDG | $\rho_{\text{rand}}$ |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Saliency** | Gradient | 9 | **.91 ± .12** | .66 ± .13 | .053 | .054 | .063 | .084 | .12 |
| **SmoothGrad** | Gradient | 9 | .87 ± .13 | .58 ± .13 | .037 | .038 | .065 | .063 | **.02** |
| **Grad×Input** | Grad×In | 9 | .74 ± .13 | .25 ± .14 | .142 | .058 | .062 | .187 | .62 |
| **Integrated Gradients** | Grad×In | 9 | .73 ± .11 | .21 ± .07 | .213 | .068 | .067 | .272 | .64 |
| **DeepLIFT** *(3 fallbacks)* | Grad×In | 9 | .68 ± .17 *(native 6: .65)* | .26 ± .16 | .169 | .065 | .067 | .218 | .60 |
| **LIME** *(300 samples)* | Perturb. | 10 | .70 ± .14 | .55 ± .15 | **.261** | .049 | .063 | **.316** | .13 |
| **Occlusion** | Perturb. | 10 | .67 ± .10 | .39 ± .09 | .187 | .031 | .050 | .252 | .21 |
| **KernelSHAP** *(300 / 2,000)* | Perturb. | 10 / 9 | .59 ± .10 / **.70 ± .15** | .53 ± .09 | .178 | .047 | .039 | .150 | .03 |
| **TreeSHAP** | Tree | 1 | **.93** | **1.00** | .085 | .000 | **.092** | — | — |
| **Attention rollout** | Intrinsic | 1 | .77 | .32 | .017 | .016 | .090 | .096 | .04 |
| **Prototype-IG** | Intrinsic | 1 | .61 | .14 | .175 | **.086** | .060 | .098 | .53 |
| **Input energy (control)** | Control | — | .50 | .12 | .013 | .013 | .014 | .021 | — |

> Full per-model, per-method 95% multi-seed bootstrap CIs, covariate balance, sensitivity checks (Pure MI, correctly-classified-only, energy-residualized, lead sets, score formulas, likelihood thresholds), 2×2 ablation, MixedLM, lead-level ROAR, single-label `HYP`-only controls, and KernelSHAP-2000 tables are available in **[docs/supplement.pdf](docs/supplement.pdf) (Tables S1–S20)**.

---

## Repository Structure

```text
.
├── docs/
│   ├── supplement.pdf                       # Full Supplementary Material (Tables S1–S20)
│   └── figures/                             # High-DPI paper figures rendered in this README
├── paper/
│   ├── main.tex                             # Camera-ready 6-page IEEEtran LaTeX manuscript
│   ├── supplement.tex                       # Supplementary Material LaTeX source (Tables S1–S20)
│   ├── refs.bib                             # BibTeX references
│   └── generated/                           # Vector PDF figures and auto-generated LaTeX macros/tables
├── src/
│   ├── data.py                              # PTB-XL 100 Hz prep, full & pure MI cohorts, covariate metadata
│   ├── metrics.py                           # Macro-AUC, F1 tuning, single & paired multi-seed bootstrap CIs
│   ├── models.py                            # 10 ECG classifiers (9 PyTorch deep models + XGBoost) & DeepLIFT fallback registry
│   ├── train.py                             # Unified resumable training loop & environment logging
│   ├── features_xgb.py                      # 388 lead-resolved ECG features + XGBoost boosters
│   ├── xai.py                               # 11 attribution methods, LCP, TD-AUC, 2×2 deletion ablation, multi-init sanity, convergence
│   ├── revision_analysis.py                 # Zero-retraining statistical & sensitivity analysis suite
│   └── report.py                            # LaTeX table generation with multi-seed CIs & fallback flags
├── scripts/
│   └── run_revision_suite.py                # CLI runner for zero-retraining analyses + optional GPU checks
├── notebooks/
│   ├── ECG_XAI_Revision_All_In_One.ipynb    # Single 100% self-contained Colab notebook (all peer-review analyses + ROAR)
│   ├── ECG_XAI_CameraReady_Addons.ipynb     # Self-contained Colab add-on (KernelSHAP-2000 & single-label HYP-only controls)
│   ├── ECG_XAI_Benchmark.ipynb              # Modular Colab notebook backed by src/
│   ├── ECG_XAI_Benchmark_modified.ipynb     # Self-contained benchmark notebook with revision Run 5 inline
│   ├── ECG_XAI_Benchmark_original.ipynb     # Original self-contained benchmark notebook
│   ├── ECG_XAI_full_pipeline.ipynb          # Original lead-consistent full pipeline notebook
│   ├── full_piepline_modified.ipynb         # Modified full pipeline notebook with Section 12 revision suite
│   └── paper_figures_fixed.ipynb            # IEEE print-ready figure regeneration notebook
├── requirements.txt
└── .gitignore
```

---

## Quick Start

### 1. Local Installation
```bash
git clone https://github.com/Elgohary74/TD-AUC-An-Annotation-Free-Plausibility-Metric-for-Explanations-in-ECG-Classification.git
cd TD-AUC-An-Annotation-Free-Plausibility-Metric-for-Explanations-in-ECG-Classification
pip install -r requirements.txt
```

### 2. Reproduce on Google Colab (T4 GPU)
* **Full benchmark (10 models × 3 seeds × 11 XAI methods):** Open [`notebooks/ECG_XAI_Benchmark_modified.ipynb`](notebooks/ECG_XAI_Benchmark_modified.ipynb) in Colab and click **Run all**.
* **Peer-review statistical, 2×2 ablation, ROAR & convergence suite:** Open [`notebooks/ECG_XAI_Revision_All_In_One.ipynb`](notebooks/ECG_XAI_Revision_All_In_One.ipynb).
* **KernelSHAP-2000 & single-label `HYP`-only controls:** Open [`notebooks/ECG_XAI_CameraReady_Addons.ipynb`](notebooks/ECG_XAI_CameraReady_Addons.ipynb).

### 3. CLI Runner (Existing Checkpoints)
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

---

## Citation

If you use TD-AUC or this benchmark in your research, please cite:

```bibtex
@inproceedings{khedr2026tdauc,
  author    = {Khedr, Elgohary and Abdelwahhab, Osama and Lagab, Mohamed and Abdelfattah, Rana and Hadhoud, Mayada},
  title     = {{TD-AUC}: An Annotation-Free Plausibility Metric and Faithfulness Analysis for Explanations in {ECG} Classification},
  booktitle = {IEEE Xplore},
  year      = {2026}
}
```
