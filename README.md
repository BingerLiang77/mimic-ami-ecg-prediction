# MIMIC-IV-ECG Pre-Event Acute Myocardial Infarction (AMI) Prediction

Reproducible cohort construction, encounter-contamination validation, leakage-free patient-level splitting, `1:10` frequency-matched negative sampling, frozen 12-lead ECG waveform preprocessing (`waveform_preprocessed_v1`), and Google Colab GPU training infrastructure for predicting **future Acute Myocardial Infarction (AMI) occurring 48 hours to 30 days after an index 12-lead ECG**.

> [!IMPORTANT]
> **Data Privacy & Non-Redistribution Notice**  
> This repository contains **code, configuration templates, methodology documentation, aggregate summary statistics, and SHA-256 integrity checksums only**. It contains **no** MIMIC patient-level records, patient/ECG identifiers, timestamps, clinical measurements, raw/processed ECG waveforms, or model checkpoints. Source clinical tables and ECG waveforms require credentialed access via PhysioNet under the applicable Data Use Agreements.

---

## 1. Frozen Dataset Summary (`waveform_preprocessed_v1`)

Patient-level partitioning into **Train (70%)**, **Validation (15%)**, and **Test (15%)** was executed **before** negative sampling (`0` patient or ECG overlap across splits). Preprocessing excludes `67` ECGs containing any contiguous `NaN` run `>100` samples (`>200 ms` at `500 Hz`) and linearly interpolates short `1–100`-sample `NaN` gaps per lead (with boundary clamping at `t = 0` / `t = 4999`), preserving physical `mV` (`float32`, `(12, 5000)` at `500 Hz`, canonical order `I, II, III, aVR, aVL, aVF, V1–V6`) with **`0` remaining `NaN` or `Inf` values**:

| Split / Evaluation View | HDF5 Archive | Raw Input (`Pos` / `Neg`) | Excluded `>100` Samp | **Retained Total** | **Positive (`Y = 1`)** | **Negative (`Y = 0`)** | **Prevalence** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Train** | `train.h5` | 8,184 (`744` / `7,440`) | 21 (`6` / `15`) | **8,163** | **738** | **7,425** | **9.041%** |
| **Validation** | `validation.h5` | 1,749 (`159` / `1,590`) | 3 (`1` / `2`) | **1,746** | **158** | **1,588** | **9.049%** |
| **Sampled Test (1:10 View)** | `natural_test.h5` *(subset)* | 1,760 (`160` / `1,600`) | 4 (`0` / `4`) | **1,756** | **160** | **1,596** | **9.112%** |
| **Natural-Prevalence Test** | `natural_test.h5` *(full)* | 13,863 (`160` / `13,703`) | 43 (`0` / `43`) | **13,820** | **160** | **13,660** | **1.158%** |
| **Combined 1:10 Dataset** | `train` + `val` + `test 1:10` | 11,693 (`1,063` / `10,630`) | 28 (`7` / `21`) | **11,665** | **1,056** | **10,609** | **9.053%** |
| **Full Frozen Dataset (`v1`)** | **All 3 HDF5 Archives** | **23,796** (`1,063` / `22,733`) | **67** (`7` / `60`) | **23,729** | **1,056** | **22,673** | **4.450%** |

> `Sampled Test (1,756)` (`in_1_10_sampled_cohort == 1`) and `Natural-Prevalence Test (13,820)` are **two evaluation views of the exact same held-out 15% patient split**, sharing the identical `160` held-out positive cases. Model selection and hyperparameter tuning use `validation.h5` exclusively.

---

## 2. Repository Structure

```text
mimic-ami-ecg-prediction/
├── README.md
├── .gitignore
├── requirements.txt
├── configs/
│   └── baseline_resnet18.yaml
├── src/
│   ├── data/
│   │   └── dataset.py
│   ├── models/
│   │   └── resnet1d.py
│   ├── training/
│   │   └── trainer.py
│   └── evaluation/
│       └── metrics.py
├── scripts/
│   ├── verify_dataset.py
│   ├── experiment_utils.py
│   ├── train_baseline.py
│   ├── evaluate_baseline.py
│   ├── run_screening.py
│   ├── run_lead_time_analysis.py
│   ├── run_cohort_validation.py
│   ├── run_index_encounter_validation.py
│   ├── run_corrected_encounter_validation.py
│   ├── sample_and_split_cohort.py
│   └── audit_ecg_assets.py
├── notebooks/
│   └── colab_training.ipynb
├── docs/
│   ├── data_freeze.md
│   ├── colab_workflow.md
│   ├── screening_methodology.md
│   ├── lead_time_analysis.md
│   ├── cohort_validation_report.md
│   ├── index_ecg_ami_encounter_validation_report.md
│   ├── corrected_encounter_validation_report.md
│   ├── sampling_report.md
│   └── existing_ecg_asset_audit.md
└── manifests/
    ├── SHA256SUMS.txt
    ├── frozen_file_checksums.sha256
    ├── cohort_summary.csv
    ├── positive_freeze_metadata.json
    ├── sampling_config.json
    ├── sampling_summary.csv
    ├── negative_candidate_summary.csv
    ├── negative_exclusion_summary.csv
    └── troponin_item_mapping.csv
```

---

## 3. Baseline Model & Google Colab Workflow

The first baseline is a from-scratch 1D ResNet-18 (`configs/baseline_resnet18.yaml`, input `(B, 12, 5000)`, output `(B,)` logits) trained with class-balanced `BCEWithLogitsLoss` (`pos_weight = n_neg / n_pos` on `train.h5`), `AdamW`, `CosineAnnealingLR`, and CUDA AMP:

- **Primary checkpoint selection & early-stopping metric:** `val_auprc` (with `val_auroc`, Brier score, and 10-bin ECE tracked as secondary metrics).
- **Pre-training Colab smoke test:** Cell 4 of `notebooks/colab_training.ipynb` runs a one-batch real-data forward/loss/backward/optimizer update check with configured DataLoader workers and GPU memory reporting before full training.
- **Locked held-out test policy:** `natural_test.h5` (`sampled_test` 1:10 view and `natural_test` full view) is excluded from training, early stopping, and threshold selection, and evaluated only using validation-locked thresholds (`val_youden_j`, `val_spec_90`, `default_0_5`).

See [docs/data_freeze.md](docs/data_freeze.md) for the frozen `waveform_preprocessed_v1` specification and [docs/colab_workflow.md](docs/colab_workflow.md) for step-by-step Google Drive staging and Google Colab execution instructions:

```bash
python scripts/verify_dataset.py \
  --data-dir /path/to/waveform_preprocessed_v1 \
  --manifest manifests/SHA256SUMS.txt
```
