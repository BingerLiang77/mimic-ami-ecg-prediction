# Future Research Model Selection & Frozen Starting Points

- **Purpose**: Single authoritative entry point defining the exact frozen baselines, Cross-Attention references, reusable embeddings/manifests, and preserved ablations for upcoming **Self-Attention**, **Multi-Head Self-Attention**, and **ECG–EHR Multimodal Fusion** research.
- **Strict Separation Rule**: **Line 1 (Strict 30d)** and **Line 2 (Cohort B 90d 1:10)** are completely independent research lines with distinct AMI horizons, patient splits, count standardizers, and checkpoints. **Never mix cohorts, manifests, or Validation metrics across lines, and never compare Matched Validation AUPRC directly against Natural-Prevalence Validation AUPRC.**
- **Held-Out Test Lock**: Held-out Test remains **locked and untouched** on both research lines (`sampled_cohort_1_10/natural_prevalence_test_cohort.csv` [only touched once by v1 ResNet18 Baseline #2] and `v2_cohort_c5_90d/shared_natural_test_manifest.csv` [never touched]).
- **Consolidated Tuning Reports**:
  - Line 1 (Strict 30d): [v1_strict30d_supplementary_report.md](file:///Users/bingerliang/antigravity_projects/ami_ecg_screening/v1_supplementary_ecgfounder_branch/v1_strict30d_supplementary_report.md)
  - Line 2 (Cohort B 90d): [final_model_selection_report.md](file:///Users/bingerliang/antigravity_projects/ami_ecg_screening/v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/cross_attention_m6/progressive_dimensionality/final_model_selection_report.md) & [natural_validation_report.md](file:///Users/bingerliang/antigravity_projects/ami_ecg_screening/v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/cross_attention_m6/progressive_dimensionality/regularization/natural_val_eval/natural_validation_report.md)

---

## 1. Side-by-Side Architecture Map for Future Longitudinal Experiments

| Component | Line 1: Strict 30d (**Primary Starting Point**) | Line 2: Cohort B 90d 1:10 (**Independent Line**) |
| --- | --- | --- |
| **Branch Root** | `v1_supplementary_ecgfounder_branch/` | `v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/` |
| **Task Horizon** | Future AMI in `[48h, 720h]` (30d) | Future AMI in `[48h, 2160h]` (90d) |
| **Train / Matched Val** | `8,163` (`738` pos) / `1,746` (`158` pos, `9.05%`) | `15,367` (`1,397` pos) / `3,311` (`301` pos, `9.09%`) |
| **Natural-Prev Val Pool** | `13,834` (`158` pos, `1.142%`) | `13,489` (`301` pos, `2.231%`) |
| **Shared Frozen Encoder** | Official `12_lead_ECGFounder.pth` (`1024-d`, frozen) | Official `12_lead_ECGFounder.pth` (`1024-d`, frozen) |
| **Index-Only Baseline** | **F1** (`f1_index_only_best_model.pt`, Ep 8) | **Baseline A** (`best_model.pt`, Ep 10) |
| **Count Control (Essential)** | **F2** (`f2_index_count_best_model.pt`, Ep 10) | **Baseline B** (`cross_attention_m6/baseline_b_best_model.pt`, Ep 10) |
| **Cross-Attention Reference** | **`v1_ecgfounder_m6_top5_64d_r2`** (`64-d`, 8h, `drop=0.3, wd=1e-4`, Ep 2) | **Co-Primary Candidates: `128-d R0 (D3)`** (`drop=0.1, wd=1e-4`, Ep 8) & **`128-d R3`** (`drop=0.2, wd=1e-3`, Ep 8) |
| **History Strategy & Lookback** | M6 Temporal Top-5 (`Latest, 30, 90, 180, 300d`), 365d | M6 Temporal Top-5 (`Latest, 30, 90, 180, 300d`), 365d |
| **Next Architectures** | Self-Attention → Multi-Head Self-Attention → ECG–EHR Fusion | Self-Attention → Multi-Head Self-Attention → ECG–EHR Fusion |

---

## 2. Priority 1 — Core Future Research Models (Checkpoints, SHA-256 & Verified Metrics)

### 2.1 Shared Frozen ECG Encoder (Both Lines)
- **Path**: `ecgfounder_upstream/checkpoints/12_lead_ECGFounder.pth`
- **SHA-256**: `ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997` (`369,942,585` bytes, `507/507` tensors verified)
- **Spec**: `Net1D` (`use_bn=False`, `use_do=False`), `1024-d` GAP output, permanently frozen in `eval()` mode; preprocessing = `ECGFounderPreprocessor` (canonical 12 leads, short-NaN `<=100` linear interp, 50 Hz notch `Q=30`, 4th-order `0.67–40 Hz` Butterworth, 201-pt median baseline, global `12×5000` Z-score).

---

### 2.2 Line 1: Strict 30d (`v1_supplementary_ecgfounder_branch/`) — Primary Starting Point

| Model | Role | Best Ep | Params | Matched Val (`N=1,746`, `9.05%`) AUROC / AUPRC | Natural Val (`N=13,834`, `1.142%`) AUROC / AUPRC | Checkpoint Path & SHA-256 |
| --- | --- | :---: | ---: | :---: | :---: | --- |
| **Baseline #2** (ResNet18) | Historical Reference | 10 | — | 0.7049 / 0.2120 | *(Test only: `0.7040 / 0.0298`)* | `gdrive:mimic_ami_ecg/experiments/resnet18_scratch_v2_no_pos_weight/` (see `handoff_v1_freeze/FROZEN_CHECKSUMS.csv`) |
| **F1** (ECGFounder Index-only) | Core Foundation Baseline | 8 | 262,657 | 0.7129 / 0.2095 | 0.7653 / 0.0466 (`4.08x`) | `v1_supplementary_ecgfounder_branch/phase1_encoder/f1_index_only_best_model.pt`<br>`3d6e6438bdd316da2c16b56a824d1457f4aa58394ef162d3a86e929d69617e39` |
| **F2** (ECGFounder Index+Count) | **Essential Count Control** | 10 | 262,913 | 0.7293 / 0.2444 | 0.7732 / 0.0549 (`4.80x`) | `v1_supplementary_ecgfounder_branch/phase1_encoder/f2_index_count_best_model.pt`<br>`461647631158b48868caa5a6478ddf3ef2e64ae2992e46eee221da4b42c99540` |
| **`v1_ecgfounder_m6_top5_64d_r2`** | **Primary Cross-Attn Ref** | **2** | **248,129** | **0.7512 / 0.2578** | **0.8088 / 0.0641 (`5.61x`)** | `v1_supplementary_ecgfounder_branch/phase3_dim_reg/r2_drop03_wd1e4_best_model.pt`<br>`1e1bb7c466d4d8f16cee6e348177882b7756c3eaf76e4bc5814baa861c6ddf76` |

- **Exact Architecture of `v1_ecgfounder_m6_top5_64d_r2`**:
  - Frozen `1024-d` ECGFounder encoder (shared for index and history).
  - M6 Temporal Top-5 (`Latest` + Hungarian `[30, 90, 180, 300]d`, 365d lookback, oldest-to-newest, H0 retained).
  - Exact M6 time encoding: `log1p(days_before_index) → Linear(1, 128) → ReLU → Linear(128, 1024)` added to valid historical tokens before projection.
  - Shared `Linear(1024, 64)` projection → 8-head Cross-Attention (`64-d`, `8-d/head`, `attn_dropout = 0.3`, `key_padding_mask`, exact `0.0` H0 bypass).
  - Fusion: `[proj_index (64), context (64), count_z (1)] → Linear(129, 256) → ReLU → Dropout(0.3) → Linear(256, 1)`.
  - Train-only count control: `zscore(log1p(original_qc_historical_count))` (`mean = 1.1583`, `std = 0.8759`, `ddof = 0`).
  - Optimizer/training: `BCEWithLogitsLoss(pos_weight=1.0)`, `AdamW(lr=3e-4, wd=1e-4)`, Ep 1–3 constant + cosine `eta_min=3e-6`, `batch=64`, `patience=7`, `seed=42`, Best Ep `2`.

---

### 2.3 Line 2: Cohort B 90d 1:10 (`v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/`) — Independent Line

> **Factual Clarification on 90d Candidates**: On the 90d line, Phase 1 ran `512-d (D1) → 256-d (D2) → 128-d (D3)`, and Phase 2 ran `R0 (D3 128-d)` vs `R1/R2/R3` at **`128-d`** (**no 64-d run exists on the 90d line**). Because **`128-d R0 (D3)`** and **`128-d R3`** are statistically indistinguishable on both Matched Val (`ΔAUROC = +0.0003`, `ΔAUPRC = +0.0036`, CIs cross zero) and Natural-Prevalence Val (`ΔAUROC = -0.0003`, `ΔAUPRC = +0.0009`, CIs cross zero), **both are retained as co-primary 90d Cross-Attention reference candidates**.

| Model | Role | Best Ep | Params | Matched Val (`N=3,311`, `9.09%`) AUROC / AUPRC | Natural Val (`N=13,489`, `2.231%`) AUROC / AUPRC | Checkpoint Path & SHA-256 |
| --- | --- | :---: | ---: | :---: | :---: | --- |
| **Baseline A** (Index-only) | Core Foundation Baseline | 10 | 262,657 | 0.6550 / 0.1928 | 0.7160 / 0.0794 (`3.56x`) | `.../v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/best_model.pt`<br>`d8ecbb850b3bd9ae816b4465dc7acb38f52681324eb19ad724f624c040d68305` |
| **Baseline B** (Index+Count) | **Essential Count Control** | 10 | 262,913 | 0.6570 / 0.1978 | *(Not yet run on natural Val)* | `.../cross_attention_m6/baseline_b_best_model.pt`<br>`5e9112a4334ff144cb71418316b1ec2a511fd89b53e56d63658b6dbc61d20618` |
| **`128-d R0 (D3)`** (`drop=0.1, wd=1e-4`) | **Co-Primary Cross-Attn Ref** | **8** | **395,905** | **0.6743 / 0.2125** | **0.7501 / 0.1035 (`4.64x`)** | `.../cross_attention_m6/progressive_dimensionality/d3_128d/best_model.pt`<br>`32aa3d362f092630cdcad33d7eed9376013cd7bdb97ca98bf11e036b9e7f185c` |
| **`128-d R3`** (`drop=0.2, wd=1e-3`) | **Co-Primary Cross-Attn Ref** | **8** | **395,905** | **0.6746 / 0.2161** | **0.7498 / 0.1044 (`4.68x`)** | `.../cross_attention_m6/progressive_dimensionality/regularization/r3_drop02_wd1e3/best_model.pt`<br>`071176e5d75fa89e473fd9231ae6405b35fe78445ddca591dbcaf5dcc987fd18` |

- **Exact Architecture of `128-d R0 (D3)` & `128-d R3`**:
  - Frozen `1024-d` ECGFounder encoder + M6 Temporal Top-5 (365d lookback) + exact M6 `1024-d` `log1p(days)` time MLP before projection.
  - Shared `Linear(1024, 128)` projection → 8-head Cross-Attention (`128-d`, `16-d/head`, `attn_dropout = 0.1` [R0] / `0.2` [R3], exact `0.0` H0 bypass).
  - Fusion: `[proj_index (128), context (128), count_z (1)] → Linear(257, 256) → ReLU → Dropout(0.3) → Linear(256, 1)`.
  - Train-only count control: `zscore(log1p(original_historical_count))` (`mean = 1.3179`, `std = 0.8306`, `ddof = 0`).
  - Optimizer/training: `BCEWithLogitsLoss(pos_weight=1.0)`, `AdamW(lr=3e-4, wd=1e-4 [R0] / 1e-3 [R3])`, Ep 1–3 constant + cosine `eta_min=3e-6`, `batch=64`, `patience=7`, `seed=42`, Best Ep `8`.

---

## 3. Reusable Assets for Upcoming Self-Attention & Multi-Head Self-Attention Experiments

Future Self-Attention / Multi-Head Self-Attention experiments on each line **MUST reuse** these exact frozen files (changing only the longitudinal sequence interaction module, e.g., `[h_1, ..., h_k, index]` Self-Attention instead of Index-query Cross-Attention):

### Line 1 (Strict 30d) Reusable Frozen Assets
- **Index Manifest** (`8,163` Train + `1,746` Val): `v1_supplementary_ecgfounder_branch/preflight/v1_tv_index_manifest.parquet` (`sha256: 206ecfda...43d003f8`)
- **M6 Top-5 History Manifest** (`18,198` ECGs): `v1_supplementary_ecgfounder_branch/preflight/v1_h2_m6_top5_history_manifest.parquet` (`sha256: 2ba17d0a...acfa3b7`)
- **Cached 1024-d Embeddings (Train+Val Index & History, `29,460` ECGs)**: `v1_supplementary_ecgfounder_branch/embeddings/v1_tv_and_history_embeddings.npz` (`sha256: 322a3503...f63dd`)
- **Additional Natural-Val Embeddings (`28,621` ECGs)**: `v1_supplementary_ecgfounder_branch/phase4_natural_val/additional_natural_val_embeddings.npz` (`sha256: 466c42c3...1b14e`)
- **Count Standardizer**: `zscore(log1p(original_qc_historical_count))`, `mean = 1.1583`, `std = 0.8759`, `ddof = 0`.

### Line 2 (Cohort B 90d 1:10) Reusable Frozen Assets
- **Cohort Manifest** (`15,367` Train + `3,311` Val): `.../cohort_b_1_10_hist0123p_train_val.csv` (`sha256: 5a8b878d...fec4d`)
- **M6 Top-5 Patient & History Manifests** (`53,760` ECGs):
  - `.../m6_temporal_top5/m6_temporal_top5_patient_manifest.parquet` (`sha256: 766ec7a2...ea40cf`)
  - `.../m6_temporal_top5/m6_temporal_top5_history_manifest.parquet` (`sha256: ffdb8494...06843`)
- **Cached 1024-d Embeddings**:
  - Train Index (`15,367`): `.../embeddings/train_1_10_embeddings.npz` (`sha256: 3e53d87c...a212`)
  - Val Index (`3,311`): `.../embeddings/val_1_10_embeddings.npz` (`sha256: 3b58b949...657fc`)
  - Natural Val Index (`13,489`): `.../embeddings/val_natural_pool_embeddings.npz` (`sha256: ca07223d...178c`)
  - Train History (`44,224`): `.../cross_attention_m6/embeddings/train_m6_history_embeddings.npz` (`sha256: 985efcc2...0618`)
  - Val History (`9,536`): `.../cross_attention_m6/embeddings/val_m6_history_embeddings.npz` (`sha256: 573d9bfb...ca14`)
  - Additional Natural Val History (`9,000`): `.../natural_val_eval/additional_val_history_embeddings.npz` (`sha256: 0606c310...4589`)
- **Count Standardizer**: `zscore(log1p(original_historical_count))`, `mean = 1.3179`, `std = 0.8306`, `ddof = 0`.

---

## 4. Priority 2 — Preserved Ablation Models (Keep Intact, NOT Primary Starting Points)

### Line 1 (Strict 30d) Preserved Ablations
- `F3 (H1 Top-3 1024-d)`: `phase1_encoder/f3_h1_top3_1024d_best_model.pt` (`sha256: a86ee87c...ea9f290`) — Top-3 vs Temporal Top-5 control
- `H2 (1024-d)`: `phase2_history/h2_m6_top5_1024d_best_model.pt` (`sha256: e0959a26...7232bf`) — uncompressed dimensionality baseline
- `256-d`: `phase3_dim_reg/d_256d_best_model.pt` (`sha256: 6eabcfc3...8e7c0`)
- `128-d`: `phase3_dim_reg/d_128d_best_model.pt` (`sha256: dc499176...02204`)
- `64-d R0 (drop=0.1)`: `phase3_dim_reg/d_64d_best_model.pt` (`sha256: 3976061e...25c09`) — regularization baseline (also evaluated on Natural Val: `AUROC 0.8136, AUPRC 0.0604`)
- `64-d R1 / R3 / R4`: preserved in `phase3_dim_reg/` for regularization ablation record (R1/R4 rejected due to late-epoch overfitting).

### Line 2 (Cohort B 90d 1:10) Preserved Ablations
- `Experiment C (1024-d)`: `cross_attention_m6/experiment_c_best_model.pt` (`sha256: cba4ca08...570e0`)
- `D1 (512-d)`: `progressive_dimensionality/d1_512d/best_model.pt` (`sha256: 95ac403c...e1123`)
- `D2 (256-d)`: `progressive_dimensionality/d2_256d/best_model.pt` (`sha256: cf83291e...2309b`)
- `R1 (128-d, 0.2/1e-4)`: `regularization/r1_drop02_wd1e4/best_model.pt` (`sha256: 264af8dc...1c312`)
- `R2 (128-d, 0.3/1e-4)`: `regularization/r2_drop03_wd1e4/best_model.pt` (`sha256: 9771057a...81b9`)

---

## 5. Priority 3 — Historical References (Do NOT Use as Primary Starting Points)

- **v1 ResNet18 Series (`handoff_v1_freeze/PROJECT_HANDOFF.md`)**: Baseline #2, Exp #7, Exp #8A, Exp #8C, Exp #9A, Exp #9B, Exp #9C-A/B — preserved as historical benchmarks only.
- **v2 Cohort B 1:5 Series (`v2_experiments/v2_c5_cohort_b_*`)**: M1–M6 ResNet18 longitudinal study, 1:5 Frozen ECGFounder + MLP (`Val AUROC 0.6481, AUPRC 0.2818`), 1:5 End-to-End Fine-tuning & Diagnostics — independent fallback only.
- **Expanded 90d Broad-Positive Series (`v2_experiments/expanded_90d_ecgfounder_frozen_mlp/` & `expanded_90d_positive_multiplicity_audit/`)**: Unmatched broad-positive screening branch (`11,342` pos, multi-ECG multiplicity audited) — separate study design, do not mix with 1:10 Cohort B.
