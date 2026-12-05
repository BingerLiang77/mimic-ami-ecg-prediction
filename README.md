# MIMIC-IV-ECG Pre-Event Acute Myocardial Infarction (AMI) Prediction

Reproducible cohort construction, encounter-contamination validation, leakage-free patient-level splitting, `1:10` frequency-matched negative sampling, frozen 12-lead ECG waveform preprocessing, and longitudinal ECG modeling (ResNet-18 baselines, frozen ECGFounder foundation-model representations, and M6 Temporal Top-5 Cross-Attention) for predicting **future Acute Myocardial Infarction (AMI)** from index and historical 12-lead ECGs.

> [!IMPORTANT]
> **Data Privacy & Non-Redistribution Notice**  
> This repository contains **code, configuration templates, methodology documentation, aggregate summary statistics, and SHA-256 integrity checksums only**. It contains **no** MIMIC patient-level records, patient/ECG identifiers, timestamps, clinical measurements, raw/processed ECG waveforms, or model checkpoints. Source clinical tables and ECG waveforms require credentialed access via PhysioNet under the applicable Data Use Agreements.

> [!TIP]
> **Start Here for Future Research:** See [FUTURE_RESEARCH_MODEL_SELECTION.md](FUTURE_RESEARCH_MODEL_SELECTION.md) for the complete inventory of frozen reference models, count-controlled baselines, M6 Temporal Top-5 history manifests, and rules for upcoming **Self-Attention / Multi-Head Self-Attention** and **ECG–EHR Multimodal Fusion** experiments.

---

## 1. Two Independent Research Lines & Selected Reference Models

This repository maintains **two strictly independent research lines** that must **not** be mixed across cohorts, checkpoints, embeddings, or direct numerical comparisons. On both lines, **Held-out Test sets remain completely locked and untouched** during all model development and selection.

### Line 1 — Strict 30d (`[48h, 720h]`, Primary Research Starting Point)

- **Cohorts:** Matched Train `8,163` (`738` pos, `9.04%`), Matched Val `1,746` (`158` pos, `9.05%`), Natural-Prevalence Val `13,834` (`158` pos / `13,676` neg, `1.142%`).
- **Selected Cross-Attention Model (`v1_ecgfounder_m6_top5_64d_r2`):** Frozen ECGFounder (`1024-d`) + M6 Temporal Top-5 (Latest + Hungarian temporal matching at 30/90/180/300d) + shared `64-d` projection + 8-head Cross-Attention (`attn_dropout=0.3`, `wd=1e-4`) + original historical ECG count + Fusion MLP (`248,129` trainable params, Best Epoch `2`).
- **Script:** [scripts/v1_strict30d_phase3_dim_reg_64d_r2.py](scripts/v1_strict30d_phase3_dim_reg_64d_r2.py) | **Full Report:** [docs/v1_strict30d_supplementary_report.md](docs/v1_strict30d_supplementary_report.md)

| Model | Role | Matched Val AUROC / AUPRC | Natural Val AUROC / AUPRC (`1.142%` prev) |
|---|---|---:|---:|
| **F1** — ECGFounder Index-only | Foundation-model baseline | `0.7129` / `0.2095` | `0.7653` / `0.0466` (`4.08x`) |
| **F2** — ECGFounder Index + Count | Essential count-controlled baseline | `0.7293` / `0.2444` | `0.7732` / `0.0549` (`4.80x`) |
| **`64-d R2`** — M6 Top-5 Cross-Attention | **Selected Cross-Attention reference** | **`0.7512`** / **`0.2578`** | **`0.8088`** / **`0.0641`** (`5.61x`) |

> On Natural-Prevalence Val (2,000-replicate paired bootstrap), `64-d R2` significantly outperforms count-controlled **F2** on AUROC (`ΔAUROC = +0.0356`, 95% CI `[+0.0097, +0.0619]`, `P(Δ > 0) = 99.8%`) and outperforms full-dimension `1024-d` Cross-Attention on AUPRC (`ΔAUPRC = +0.0086`, 95% CI `[+0.0004, +0.0253]`, `P(Δ > 0) = 98.1%`).

### Line 2 — v2 Cohort B 90d (`1:10` History-Bucket Matched `0 / 1 / 2 / >=3`, Independent Comparison Line)

- **Cohorts:** Matched Train `15,367` (`1,397` pos, `9.09%`), Matched Val `3,311` (`301` pos, `9.09%`), Natural-Prevalence Val `13,489` (`301` pos / `13,188` neg, `2.231%`).
- **Co-Primary Cross-Attention Models (`128-d R0` & `128-d R3`):** Frozen ECGFounder (`1024-d`) + M6 Temporal Top-5 + shared `128-d` projection + 8-head Cross-Attention + original historical ECG count + Fusion MLP (`395,905` trainable params, Best Epoch `8`). `R0` (`drop=0.1, wd=1e-4`) and `R3` (`drop=0.2, wd=1e-3`) are statistically indistinguishable on Natural-Prevalence Val and retained together as co-primary references.
- **Scripts:** [scripts/v2_1_10_phase1_progressive_dim.py](scripts/v2_1_10_phase1_progressive_dim.py), [scripts/v2_1_10_phase2_regularization.py](scripts/v2_1_10_phase2_regularization.py) | **Reports:** [docs/v2_1_10_progressive_dim_final_selection_report.md](docs/v2_1_10_progressive_dim_final_selection_report.md), [docs/v2_1_10_natural_validation_r0_vs_r3_report.md](docs/v2_1_10_natural_validation_r0_vs_r3_report.md)

| Model | Role | Matched Val AUROC / AUPRC | Natural Val AUROC / AUPRC (`2.231%` prev) |
|---|---|---:|---:|
| **Baseline A** — ECGFounder Index-only | Foundation-model baseline | `0.6550` / `0.1928` | `0.7160` / `0.0794` (`3.56x`) |
| **Baseline B** — ECGFounder Index + Count | Essential count-controlled baseline | `0.6570` / `0.1978` | — |
| **`128-d R0`** (`drop=0.1, wd=1e-4`) | **Co-Primary Cross-Attention Ref 1** | `0.6743` / `0.2125` | **`0.7501`** / `0.1035` (`4.64x`) |
| **`128-d R3`** (`drop=0.2, wd=1e-3`) | **Co-Primary Cross-Attention Ref 2** | **`0.6746`** / **`0.2161`** | `0.7498` / **`0.1044`** (`4.68x`) |

---

## 2. Frozen Dataset Summary (`waveform_preprocessed_v1` — Strict 30d)

Patient-level partitioning into **Train (70%)**, **Validation (15%)**, and **Test (15%)** was executed **before** negative sampling (`0` patient or ECG overlap across splits). Preprocessing excludes `67` ECGs containing any contiguous `NaN` run `>100` samples (`>200 ms` at `500 Hz`) and linearly interpolates short `1–100`-sample `NaN` gaps per lead (with boundary clamping at `t = 0` / `t = 4999`), preserving physical `mV` (`float32`, `(12, 5000)` at `500 Hz`, canonical order `I, II, III, aVR, aVL, aVF, V1–V6`) with **`0` remaining `NaN` or `Inf` values**:

| Split / Evaluation View | HDF5 Archive | Raw Input (`Pos` / `Neg`) | Excluded `>100` Samp | **Retained Total** | **Positive (`Y = 1`)** | **Negative (`Y = 0`)** | **Prevalence** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Train** | `train.h5` | 8,184 (`744` / `7,440`) | 21 (`6` / `15`) | **8,163** | **738** | **7,425** | **9.041%** |
| **Validation** | `validation.h5` | 1,749 (`159` / `1,590`) | 3 (`1` / `2`) | **1,746** | **158** | **1,588** | **9.049%** |
| **Sampled Test (1:10 View)** | `natural_test.h5` *(subset)* | 1,760 (`160` / `1,600`) | 4 (`0` / `4`) | **1,756** | **160** | **1,596** | **9.112%** |
| **Natural-Prevalence Test** | `natural_test.h5` *(full)* | 13,863 (`160` / `13,703`) | 43 (`0` / `43`) | **13,820** | **160** | **13,660** | **1.158%** |
| **Combined 1:10 Dataset** | `train` + `val` + `test 1:10` | 11,693 (`1,063` / `10,630`) | 28 (`7` / `21`) | **11,665** | **1,056** | **10,609** | **9.053%** |
| **Full Frozen Dataset (`v1`)** | **All 3 HDF5 Archives** | **23,796** (`1,063` / `22,733`) | **67** (`7` / `60`) | **23,729** | **1,056** | **22,673** | **4.450%** |

> `Sampled Test (1,756)` (`in_1_10_sampled_cohort == 1`) and `Natural-Prevalence Test (13,820)` are **two evaluation views of the exact same held-out 15% patient split**, sharing the identical `160` held-out positive cases. Model selection and hyperparameter tuning use Validation exclusively.

---

## 3. Repository Structure

```text
mimic-ami-ecg-github/
├── README.md
├── FUTURE_RESEARCH_MODEL_SELECTION.md          # Master guide for Self-Attention & Multimodal Fusion
├── .gitignore
├── requirements.txt
├── configs/
│   ├── baseline_resnet18.yaml                  # v1 ResNet-18 & Exp #3–#9c configs
│   ├── exp3_per_lead_zscore.yaml … exp9c_count_matched_waveform_ablation.yaml
│   ├── v2_c5_1_10_m6_cross_attention.yaml      # Line 2 (v2 90d 1:10) M6 Cross-Attention config
│   └── v2_c5_cohort_*.yaml                     # v2 Cohort A/B & M1–M6 configs
├── models/
│   └── ecgfounder/
│       ├── ecgfounder_model.py                 # Official ECGFounder architecture & loader
│       ├── ecgfounder_checkpoint.py            # Checkpoint SHA-256 verification
│       ├── ecgfounder_preprocessing.py         # 12-lead preprocessing & validation
│       ├── cross_attention_models.py           # Baseline B & 1024-d M6 Cross-Attention
│       ├── progressive_models.py               # Low-dim (512/256/128/64-d) Cross-Attention
│       └── m6_cross_attention_dataset.py       # M6 Temporal Top-5 dataset & count z-scoring
├── src/
│   ├── data/                                   # v1/v2 HDF5 & historical sequence datasets
│   ├── models/                                 # ResNet-1D, index/count MLP, historical models
│   ├── training/                               # Single- & two-stage trainers
│   └── evaluation/                             # AUROC, AUPRC, Brier, ECE & bootstrap metrics
├── scripts/
│   ├── v1_strict30d_phase0_extract_embeddings.py
│   ├── v1_strict30d_phase1_phase2_encoder_history.py
│   ├── v1_strict30d_phase3_dim_reg_64d_r2.py   # Selected Line 1 model (64-d R2)
│   ├── v1_strict30d_phase4_natural_val.py      # Line 1 Natural-Val eval & paired bootstrap
│   ├── v2_1_10_step1_build_cohort.py
│   ├── v2_1_10_step2_extract_and_train_mlp.py
│   ├── v2_1_10_prepare_m6_temporal_top5.py
│   ├── v2_1_10_extract_m6_history_embeddings.py
│   ├── v2_1_10_train_baseline_b_and_exp_c.py
│   ├── v2_1_10_phase1_progressive_dim.py       # Line 2 Co-Primary R0 (128-d)
│   ├── v2_1_10_phase2_regularization.py        # Line 2 Co-Primary R3 (128-d)
│   ├── v2_1_10_natural_val_r0_vs_r3.py         # Line 2 Natural-Val eval & paired bootstrap
│   ├── verify_dataset.py                       # HDF5 & SHA-256 dataset integrity verifier
│   └── ...                                     # Cohort validation, screening & legacy baselines
├── notebooks/
│   └── colab_*.ipynb                           # Google Colab training notebooks
├── docs/
│   ├── v1_strict30d_supplementary_report.md    # Line 1 consolidated final report
│   ├── v2_1_10_progressive_dim_final_selection_report.md
│   ├── v2_1_10_natural_validation_r0_vs_r3_report.md
│   ├── data_freeze.md
│   ├── colab_workflow.md
│   └── ...                                     # Cohort validation & sampling reports
└── manifests/
    ├── SHA256SUMS.txt
    ├── frozen_file_checksums.sha256
    └── ...                                     # Aggregate-only summaries & config JSONs
```

---

## 4. Next-Phase Roadmap

Upcoming experiments build directly on the frozen embeddings, M6 Temporal Top-5 manifests, and count-controlled baselines documented in [FUTURE_RESEARCH_MODEL_SELECTION.md](FUTURE_RESEARCH_MODEL_SELECTION.md):

1. **Longitudinal ECG Unimodal Architectures:** Self-Attention and Multi-Head Self-Attention over `[index_ECG, historical_ECGs]`, benchmarked directly against `F2` (Index+Count) and `64-d R2` (Line 1) / `Baseline B` and `128-d R0/R3` (Line 2).
2. **ECG–EHR Multimodal Mid-Fusion:**
   - Concatenation + Multi-Head Self-Attention over ECG and EHR/clinical modality tokens.
   - ECG Self-Attention followed by Cross-Attention with EHR/other modalities.
   - Alternative mid-fusion architectures under the same leakage-free patient splits.

---

## 5. Dataset Integrity Verification & Colab Workflow

See [docs/data_freeze.md](docs/data_freeze.md) for the frozen `waveform_preprocessed_v1` specification and [docs/colab_workflow.md](docs/colab_workflow.md) for Google Drive staging and Colab execution instructions:

```bash
python scripts/verify_dataset.py \
  --data-dir /path/to/waveform_preprocessed_v1 \
  --manifest manifests/SHA256SUMS.txt
```
