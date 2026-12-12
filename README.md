<h1 align="center">GlucoSpan: Beyond the 24-Hour Window with Multi-Day and Meal-Aware Extensions of the GlucoFM CGM Foundation Model</h1>

<p align="center">
  <a href="https://github.com/adinathdukre/glucospan"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=18&pause=1200&color=2C6FB7&center=true&vCenter=true&width=720&lines=GlucoSpan%3A+GlucoFM+across+days+and+meals;Reproduce+GlucoFM+on+public+CGM+data;Extension+1%3A+a+day-level+Transformer+over+K+days;Extension+2%3A+meals+inside+the+event+stream" alt="Typing SVG" /></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-CBIO7401%20%C2%B7%20MBZUAI-7B3FA0?style=for-the-badge" alt="Course">
  <img src="https://img.shields.io/badge/Data-CGMacros%20%C2%B7%20BIG%20IDEAs%20%C2%B7%20CGM--JEPA-2F9E6E?style=for-the-badge" alt="Data">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License MIT">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=adinathdukre.glucospan" alt="Visitors">
</p>

<p align="center">
  <a href="#-method">Method</a> |
  <a href="#-results">Results</a> |
  <a href="#-quick-start">Quick start</a> |
  <a href="#-reproducing-every-number">Reproduce</a>
</p>

<p align="center">
  <b>Adinath Dukre</b><br>
  Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)<br>
  Final project, CBIO7401 Deep Learning in Biomedical and Personalized Medicine
</p>

---

## 🔥 News

- **Dec 2026.** Code, results tables and figures for the CBIO7401 final report are released.

## Overview

[GlucoFM](https://arxiv.org/abs/2605.30865) encodes each 24-hour continuous glucose monitoring (CGM) day on its own, with a slow **state** stream and a residual **event** stream. **GlucoSpan** keeps the pretrained GlucoFM encoder frozen and extends its span across days and across meals. We first **reproduce GlucoFM** on public data and then test two extensions:

1. **Multi-day.** A day-level Transformer reads *K* consecutive frozen day embeddings, instead of averaging them.
2. **Meals.** Logged meal nutrients enter the **event stream**, hour by hour, through a gated adapter, instead of being added after the encoder.

All pretraining data are public, and the evaluation cohort (CGMacros) is never seen in pretraining.

<p align="center">
  <img src="figures/fig_comparison.png" width="95%" alt="GlucoFM vs GlucoSpan">
</p>
<p align="center"><sub><b>GlucoFM vs GlucoSpan.</b> Across days, GlucoFM averages independent day embeddings; GlucoSpan reads them in order with a day-level Transformer. For meals, GlucoFM adds nutrients after the encoder; GlucoSpan writes hourly nutrients into the event stream before the Transformer. Dashed: frozen; purple: trained.</sub></p>

<p align="center">
  <img src="figures/fig1_overview.png" width="95%" alt="Method overview">
</p>

## 📖 Contents

- [Method](#-method)
- [Results](#-results)
- [Installation](#%EF%B8%8F-installation)
- [Quick start](#-quick-start)
- [Reproducing every number](#-reproducing-every-number)
- [Data access](#-data-access)
- [Repository structure](#%EF%B8%8F-repository-structure)
- [Citation](#-citation)

## 🧠 Method

**Backbone (`glucofm/`, frozen after pretraining).** The GlucoFM architecture and objective as described in the paper: a day on a 5-minute grid with an observation mask, a causal mask-aware Gaussian filter with learned bandwidth (state stream) and its residual (event stream), per-patch embeddings of both streams fused into 24 hourly tokens, circadian encoding, a 3-layer Transformer, and masked latent prediction against an EMA target plus a temporal-dynamics loss. 673,137 trainable parameters.

**Reproduction.** Pretrain on 1,383 public CGM days from 429 people, freeze the encoder, and evaluate it with the paper's linear-probe protocol (App. D.1) on the four CGMacros tasks of the paper's Table 3: 5-fold subject-grouped cross-validation × 10 fold permutations on non-overlapping 24 h windows.

**Extension 1, day-level encoder (42K parameters).** Stack the frozen embeddings of *K* ∈ {1, 3, 5, 7} consecutive days, add a learned day position, apply a 1-layer Transformer (4 heads) with attention pooling. Baseline: mean of the day embeddings and a logistic probe.

**Extension 2, meal-aware event stream (832 adapter parameters).** For a meal at time *t*, take the 24 h before it, sum logged nutrients per hour (*n<sub>p</sub>*) and add the upcoming meal (*n<sub>t</sub>*) to the last hour:

$$E'_p = E_p + \sigma(g)\,\big(W_h n_p + \mathbb{1}[p=24]\,W_u n_t\big), \qquad g_{\text{init}}=-2 .$$

Only the adapter and an MLP head are trained; the GlucoFM Transformer stays frozen. Baselines: late fusion (nutrients added at the head) and a late-fusion control given the same 24 h meal history.

## 🏆 Results

**Reproduction on CGMacros** (45 people, 395 days; mean over folds, ± SD over the 10 fold permutations):

| Task | ROC-AUC paper | ROC-AUC ours | PR-AUC paper | PR-AUC ours |
|---|---:|---:|---:|---:|
| Diabetes (3 classes) | 78.7 | 71.7 ± 3.0 | 65.9 | 57.2 ± 3.3 |
| Insulin resistance | 81.2 | 78.0 ± 2.6 | 91.9 | 87.0 ± 2.4 |
| Hyperlipidaemia | 54.7 | 58.4 ± 3.9 | 36.1 | 37.8 ± 5.8 |
| Obesity | 62.6 | 70.2 ± 2.8 | 64.9 | 69.7 ± 4.9 |

Our encoder is pretrained on about 33,000 CGM hours, roughly a third of the paper's 109,066, without augmentation. It is lower than the paper on the two glycaemic tasks and higher on the two metabolic ones.

<p align="center"><img src="figures/fig_reproduction.png" width="85%" alt="Reproduction"></p>

**Extension 1, multi-day** (HbA1c ≥ 5.7%, 44 people, participant-level AUROC, mean ± SD over 5 seeds):

| K days | CGM summaries | Mean of day embeddings (GlucoFM) | Day-level encoder (GlucoSpan) |
|---|---:|---:|---:|
| 1 | 0.834 ± 0.011 | 0.796 ± 0.014 | 0.817 ± 0.019 |
| 3 | 0.838 ± 0.010 | 0.767 ± 0.021 | 0.752 ± 0.043 |
| 5 | 0.835 ± 0.011 | 0.720 ± 0.035 | 0.758 ± 0.037 |
| 7 | 0.842 ± 0.008 | 0.731 ± 0.036 | 0.771 ± 0.044 |

The day-level encoder is not reliably better than averaging (every paired 95% interval includes zero), and both are below simple CGM summaries. A likely reason is that GlucoFM normalises each day, so its embedding keeps the shape of the day but little of the glucose level that HbA1c reflects.

<p align="center"><img src="figures/fig_aim1.png" width="90%" alt="Extension 1"></p>

**Extension 2, meals** (2-h response to 1,267 meals from 44 people; MAE, mean ± SD over 5 seeds):

| Model | Trained params | Peak rise (mg/dL) | iAUC (mg/dL·h) |
|---|---:|---:|---:|
| Nutrients + pre-meal glucose | 578 | 29.36 ± 0.18 | 36.33 ± 0.16 |
| GlucoFM embedding + pre-meal glucose | 8,450 | 30.86 ± 0.39 | 37.73 ± 0.39 |
| Late fusion (GlucoFM) | 8,770 | 28.05 ± 0.34 | 34.59 ± 0.50 |
| Late fusion + meal history (control) | 16,450 | 29.02 ± 0.77 | 36.83 ± 1.23 |
| **Meal-aware event stream (GlucoSpan)** | 9,602 | **27.33 ± 0.34** | **33.51 ± 0.52** |

Against late fusion, the meal-aware event stream lowers MAE by 0.93 mg/dL for peak rise (95% CI 0.48 to 1.43) and 1.31 mg/dL·h for iAUC (0.76 to 1.92), with 832 extra parameters. Giving late fusion the same meal history does not close the gap.

<p align="center"><img src="figures/fig_aim2.png" width="95%" alt="Extension 2"></p>

## ⛏️ Installation

```bash
git clone https://github.com/adinathdukre/glucospan.git
cd glucospan
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Everything runs on a CPU.

## ⚡ Quick start

```bash
export CBIO7401_DATA=/path/to/data_raw      # see Data access
python scripts/01_prepare_data.py           # day windows, labels, meal examples -> work/
python scripts/02_pretrain.py               # pretrain GlucoFM -> work/glucofm_encoder_public.pt
python scripts/03_reproduce_glucofm_probe.py
```

## 🔁 Reproducing every number

| Step | Script | Output | Time (2 CPU cores) |
|---|---|---|---|
| Data | `01_prepare_data.py` | `work/*.npz`, `work/*.csv` | < 1 min |
| Pretraining | `02_pretrain.py` | `results/pretrain_history.csv` | about 5 min |
| Reproduction | `03_reproduce_glucofm_probe.py` | `results/reproduction_glucofm_cgmacros.csv` | about 1 min |
| Extension 1 | `04_aim1_multiday.py` | `results/aim1_*.csv` | about 12 min |
| Extension 2 | `05_aim2_meal_response.py` | `results/aim2_*.csv` | about 15 min |
| Figures | `06_make_figures.py` | `figures/*.png` | < 1 min |

All seeds are fixed (pretraining seed 0; evaluation seeds 0 to 4; bootstrap seed 7220), so a rerun with the tested package versions reproduces the CSVs in `results/`.

## 🔒 Data access

No data are redistributed here. Download them from their sources and arrange them as

```
data_raw/
├── data_pretrain/
│   ├── cgm_initial_cohort.csv     # public pretraining corpus released with CGM-JEPA
│   └── big_ideas/Dexcom_0XX.csv   # BIG IDEAs Lab Glycemic Variability (PhysioNet)
└── data_cgmacros/
    └── CGMacros/                  # CGMacros (PhysioNet): bio.csv, CGMacros-0XX/
```

## 🗂️ Repository structure

```
glucofm/        GlucoFM encoder, EMA target, predictor and losses (config, model, modules)
src/common.py   paths, day windows on the 5-min grid, CGM summaries, encoder loading
scripts/        01-06, one script per step above
results/        every number in the report, as CSV
figures/        figures of the report
```

## 📝 Citation

```bibtex
@misc{dukre2026glucospan,
  title  = {GlucoSpan: Beyond the 24-Hour Window with Multi-Day and Meal-Aware Extensions of the GlucoFM CGM Foundation Model},
  author = {Dukre, Adinath},
  year   = {2026},
  note   = {CBIO7401 final project, MBZUAI},
  url    = {https://github.com/adinathdukre/glucospan}
}

@article{li2026glucofm,
  title   = {GlucoFM: A Dual-Stream Foundation Model for Continuous Glucose Monitoring},
  author  = {Li, Z. and Natarajan, K. and Zhang, W. and Zhou, M. and Lee, S. A. and Zhang, Y. and Xu, M. A. and Esmaeilpour, Z. and Salim, F. D. and Malhotra, M. and others},
  journal = {arXiv preprint arXiv:2605.30865},
  year    = {2026}
}
```

## 📚 Acknowledgments

GlucoFM (Li et al., 2026) for the model design; CGMacros (Das et al., 2025), BIG IDEAs (Bent et al., 2021) and the CGM-JEPA pretraining corpus (Muhammad et al., 2026) for the data. Course instructor: Prof. Imran Razzak.

## 📨 Contact

Adinath Dukre, adinath.dukre@mbzuai.ac.ae

## 📜 License

MIT, see [LICENSE](LICENSE). The datasets keep their own licences.
