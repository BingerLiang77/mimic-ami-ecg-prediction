# v1 Strict 30d — Unified Supplementary Branch: Final Consolidated Report

> **Held-out Test was not accessed or evaluated.** All selection, comparison, and natural-prevalence metrics in this report are strictly **Validation-only** on the frozen v1 strict-30d patient split (`[48h, 720h]` AMI horizon). Original v1 frozen cohorts, manifests, and checkpoints remain 100% untouched.

---

## 1. Selected Best Cross-Attention Model

- **Model ID**: **`v1_ecgfounder_m6_top5_64d_r2`** (`phase3_dim_reg/r2_drop03_wd1e4_best_model.pt`)
- **Encoder**: Official frozen 12-lead ECGFounder (`12_lead_ECGFounder.pth`, `1024-d`, `507/507` tensors verified, SHA-256 `ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997`, locked `eval()` mode, zero weight drift).
- **Historical ECG Selection Strategy**: **H2 — M6 Temporal Top-5** (`Latest` + Hungarian 1-to-1 matching to `[30, 90, 180, 300]` days within the original 365-day lookback, sorted oldest-to-newest, zero-history patients retained).
- **Temporal Encoding**: Exact M6 `log1p(days_before_index) → Linear(1, 128) → ReLU → Linear(128, 1024)` added to valid historical embeddings before the shared projection.
- **Projection & Attention**: Shared `Linear(1024, 64)` projection for Index (Query) and History (Key/Value) → **64-d Multi-Head Cross-Attention** (`8` heads, `8-d/head`, `attn_dropout = 0.3`, explicit `key_padding_mask`, exact `0.0` context bypass for H0).
- **Fusion & History-Count Control**: `[proj_index (64), context (64), zscore(log1p(original_qc_historical_count)) (1)] → Linear(129, 256) → ReLU → Dropout(0.3) → Linear(256, 1)` (count standardizer fitted strictly on Train only: `mean = 1.1583`, `std = 0.8759`, `ddof = 0`).
- **Regularization & Training**: `BCEWithLogitsLoss(pos_weight=1.0)`, `AdamW(lr=3e-4, weight_decay=1e-4)`, Ep 1–3 constant + Ep 4–30 cosine (`eta_min=3e-6`), `batch_size=64`, `patience=7`, `seed=42`, selected by Validation AUPRC.
- **Best Epoch / Parameters / Hash**: **Epoch 2** (early stopped Ep 9, zero overfitting gap `-0.0088`) | **`248,129` trainable parameters** (`19.6x` smaller than 1024-d) | Checkpoint SHA-256: `1e1bb7c466d4d8f16cee6e348177882b7756c3eaf76e4bc5814baa861c6ddf76`.

---

## 2. Selection Evidence Across Phases 1–3 (Matched v1 Validation: `N = 1,746`, `158` Pos, `9.05%` Prev)

### 2.1 Consolidated Matched-Validation Progression

| Phase & Model | Encoder / History / Dim (Drop, WD) | Trainable Params | Best Ep | Val AUROC (95% CI) | Val AUPRC (95% CI) | Brier / ECE(15) |
| --- | --- | ---: | :---: | --- | --- | :---: |
| **v1 Ref: Baseline #2** | ResNet18 / Index-only | — | 10 | 0.7049 `[0.6613, 0.7459]` | 0.2120 `[0.1706, 0.2649]` | 0.0800 / 0.0308 |
| **v1 Ref: Exp #8A** | ResNet18 / H1 Top-3 Cross-Attn | — | 4 | 0.7282 `[0.6882, 0.7689]` | 0.2216 `[0.1795, 0.2773]` | 0.0780 / 0.0208 |
| **v1 Ref: Exp #9C-B** | ResNet18 / H1 Top-3 + Count | — | 3 | 0.7184 `[0.6745, 0.7598]` | 0.2208 `[0.1773, 0.2792]` | 0.0791 / 0.0337 |
| **P1: F1** | ECGFounder / Index-only | 262,657 | 8 | 0.7129 `[0.6729, 0.7528]` | 0.2095 `[0.1703, 0.2668]` | 0.0782 / 0.0259 |
| **P1: F2** | ECGFounder / Index + Count | 262,913 | 10 | 0.7293 `[0.6860, 0.7690]` | 0.2444 `[0.1980, 0.3115]` | 0.0778 / 0.0221 |
| **P1: F3 (H1)** | ECGFounder / H1 Top-3 / 1024-d | 4,855,809 | 5 | 0.7170 `[0.6737, 0.7593]` | 0.2365 `[0.1927, 0.2991]` | 0.0768 / 0.0152 |
| **P2: H2** | ECGFounder / H2 M6 Top-5 / 1024-d | 4,855,809 | 2 | 0.7531 `[0.7149, 0.7871]` | 0.2350 `[0.1939, 0.2943]` | 0.0762 / **0.0106** |
| **P3A: 256-d** | ECGFounder / H2 / 256-d (0.1, 1e-4) | 789,761 | 10 | 0.7272 `[0.6857, 0.7684]` | 0.2526 `[0.2055, 0.3136]` | 0.0783 / 0.0360 |
| **P3A: 128-d** | ECGFounder / H2 / 128-d (0.1, 1e-4) | 395,905 | 2 | 0.7544 `[0.7166, 0.7897]` | 0.2525 `[0.2089, 0.3150]` | 0.0758 / 0.0156 |
| **P3A: 64-d (R0)** | ECGFounder / H2 / 64-d (0.1, 1e-4) | 248,129 | 2 | **0.7566** `[0.7186, 0.7905]` | 0.2522 `[0.2091, 0.3138]` | 0.0756 / 0.0163 |
| **P3B: 64-d R2 (Selected)** | **ECGFounder / H2 / 64-d (0.3, 1e-4)** | **248,129** | **2** | **0.7512** `[0.7130, 0.7867]` | **0.2578** `[0.2131, 0.3204]` | **0.0755** / 0.0157 |

*(Rejected late-epoch overfitted Phase 3B variants: `R1` Ep 10 gap `+0.0426` AUROC `0.7411`, `R4` Ep 16 gap `+0.0871` AUROC collapsed to `0.7105` / ECE `0.0415`; `R3` Ep 2 had lower AUPRC `0.2487`.)*

### 2.2 Decision Rationale (Paired Bootstrap Evidence, 2,000 Replicates)
1. **Phase 1 (Encoder → Frozen ECGFounder)**: `F2` (ECGFounder Index+Count) outperformed ResNet18 `Exp #9C-A` (`ΔAUPRC = +0.0278`, `P>0 = 87.3%`) and `Exp #9B` (`0.2444 vs 0.2190`); `F3` outperformed ResNet18 `Exp #8A` (`+0.0148` AUPRC) and `Exp #9C-B` (`+0.0157` AUPRC) with better Brier/ECE and zero encoder fine-tuning.
2. **Phase 2 (History → H2 M6 Temporal Top-5)**: Replacing v1 Top-3 (`14,031` ECGs, median `21.7d`, P90 `218.5d`) with M6 Temporal Top-5 (`18,198` ECGs, broader temporal span) produced a **statistically significant AUROC gain** (`ΔAUROC = +0.0361`, 95% CI `[+0.0110, +0.0614]`, `P>0 = 99.9%`) and better calibration (`ECE 0.0106 vs 0.0152`).
3. **Phase 3 (Dimensionality & Regularization → 64-d R2)**: Compressing `1024-d → 64-d` reduced parameters by `19.6x` while lifting AUPRC (`0.2350 → 0.2578`, `Δ = +0.0228 [-0.0033, +0.0539]`, `P>0 = 95.6%`). On matched Validation, **64-d R2** significantly beat Index-only `F1` (`ΔAUROC = +0.0383 [+0.0097, +0.0662]`, `ΔAUPRC = +0.0483 [+0.0097, +0.0912]`) and showed strong directional gains over Index+Count `F2` (`ΔAUROC = +0.0219 [-0.0047, +0.0477]`, `P>0 = 95.1%`; `ΔAUPRC = +0.0134 [-0.0241, +0.0500]`, `P>0 = 76.1%`), with zero overfitting (`gap = -0.0088`).

---

## 3. Final Natural-Prevalence Validation Results (`N = 13,834`, `158` Pos, `1.142%` Prev; Validation-Only)

Reused cached embeddings + extracted `28,621` additional natural-Val index & M6 historical ECGs (`28` QC-failed raw Val records excluded; exact `1.45e-08` max-diff reproduction verified on the `1,746` matched Val subset). *(Note: Original v1 ResNet18 Exp #8A `.pt` checkpoint is archived on Google Drive and not present locally, so natural-Val paired bootstraps compare against the four local frozen ECGFounder controls.)*

### 3.1 Overall Metrics & 2,000-Replicate Paired Bootstrap

| Frozen Model (Evaluated on Identical `N = 13,834` Natural v1 Val) | AUROC (95% CI) | AUPRC (95% CI) | AUPRC Lift | Brier / ECE(15) |
| --- | --- | --- | ---: | :---: |
| **Selected: 64-d R2 (M6 Top-5, `drop=0.3`)** | **0.8088** `[0.7773, 0.8404]` | **0.0641** `[0.0474, 0.0987]` | **5.61x** | 0.0158 / 0.0562 |
| **Ref: 64-d R0 (`drop=0.1`)** | **0.8136** `[0.7835, 0.8435]` | 0.0604 `[0.0456, 0.0910]` | 5.29x | **0.0153** / 0.0531 |
| **Ref: 1024-d H2 (Uncompressed)** | 0.8080 `[0.7775, 0.8388]` | 0.0555 `[0.0411, 0.0814]` | 4.86x | 0.0157 / 0.0527 |
| **Control: F2 (Index + Count)** | 0.7732 `[0.7366, 0.8104]` | 0.0549 `[0.0412, 0.0829]` | 4.80x | 0.0217 / 0.0630 |
| **Control: F1 (Index-only)** | 0.7653 `[0.7290, 0.8032]` | 0.0466 `[0.0347, 0.0747]` | 4.08x | 0.0156 / **0.0469** |

| Paired Comparison (`N = 13,834`, 2,000 Replicates) | Δ AUROC (95% CI) | P(Δ>0) | Δ AUPRC (95% CI) | P(Δ>0) |
| --- | --- | ---: | --- | ---: |
| **64-d R2 − F1 (Index-only)** | **+0.0435** **`[+0.0177, +0.0684]`** | **99.9%** | **+0.0175** **`[+0.0003, +0.0427]`** | **97.7%** |
| **64-d R2 − F2 (Index + Count)** | **+0.0356** **`[+0.0097, +0.0619]`** | **99.8%** | +0.0092 `[-0.0079, +0.0309]` | 87.9% |
| **64-d R2 − 1024-d H2 (Uncompressed)** | +0.0008 `[-0.0123, +0.0149]` | 55.0% | **+0.0086** **`[+0.0004, +0.0253]`** | **98.1%** |
| **64-d R2 − 64-d R0 (`drop=0.1`)** | -0.0048 `[-0.0096, +0.0004]` | 3.2% | +0.0037 `[-0.0067, +0.0173]` | 78.2% |

### 3.2 Operating-Point Results for Selected `64-d R2` (`N = 13,834`)

| Threshold Type & Rule | Threshold | Sens | Spec | PPV | NPV | F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Frozen** Matched Val Youden-J | 0.0700 | 0.8165 | 0.6818 | 0.0288 | 0.9969 | 0.0556 | `[[9324, 4352], [29, 129]]` |
| **Frozen** Matched Val Spec≥90% | 0.1675 | 0.3924 | 0.9325 | 0.0629 | 0.9925 | 0.1085 | `[[12753, 923], [96, 62]]` |
| **Frozen** Matched Val Max-F1 | 0.1722 | 0.3861 | 0.9376 | 0.0667 | 0.9925 | 0.1137 | `[[12822, 854], [97, 61]]` |
| *Exploratory* Natural Val Spec≥90% | 0.1457 | 0.4430 | 0.9036 | 0.0504 | 0.9929 | 0.0906 | `[[12358, 1318], [88, 70]]` |
| *Exploratory* Natural Val Spec≥95% | 0.1867 | 0.3354 | 0.9507 | 0.0729 | 0.9920 | 0.1198 | `[[13002, 674], [105, 53]]` |

### 3.3 Exploratory Natural-Validation Subgroups (`64-d R2` vs `F2 Index + Count`)
- `H0` (`6,158` pts, `35` pos): **64-d R2** `AUROC 0.8083 / AUPRC 0.0314` vs **F2** `0.6846 / 0.0236`
- `H1–2` (`4,464` pts, `32` pos): **64-d R2** `AUROC 0.7450 / AUPRC 0.0313` vs **F2** `0.7524 / 0.0247`
- `H3–4` (`1,458` pts, `22` pos): **64-d R2** `AUROC 0.6781 / AUPRC 0.0338` vs **F2** `0.5693 / 0.0186`
- `H5+` (`1,754` pts, `69` pos): **64-d R2** `AUROC 0.7180 / AUPRC 0.1085` vs **F2** `0.7191 / 0.1010`
- `H >= 1` (`7,676` pts, `123` pos): **64-d R2** `AUROC 0.7831 / AUPRC 0.0738` vs **F2** `0.7673 / 0.0639`

Curves saved to `phase4_natural_val/natural_validation_curves.png`.

---

## 4. Limitations

1. **Validation-only evidence**: All model selection and natural-prevalence evaluation occurred on Validation; **Held-out Test was not accessed or evaluated.**
2. **AUPRC uncertainty vs Index + Count**: While `64-d R2` significantly outperforms `F2 (Index + Count)` in natural-Val **AUROC** (`+0.0356 [+0.0097, +0.0619]`, `P>0 = 99.8%`) and `1024-d H2` in **AUPRC** (`+0.0086 [+0.0004, +0.0253]`, `P>0 = 98.1%`), its AUPRC gain over `F2` (`+0.0092 [-0.0079, +0.0309]`) crosses zero due to only `158` Validation positives.
3. **Subgroup & prior-shift caveats**: Part of `64-d R2`'s `H0` advantage over `F2` reflects `F2` overfitting by Ep 10 vs `R2` stopping cleanly at Ep 2 (though `R2` also outperforms `F2` within `H >= 1`). Raw probabilities at `1.142%` prevalence exhibit expected prior-shift (`ECE = 0.0562`, `default 0.50` predicts 0 positives); post-hoc recalibration would be needed before clinical deployment.
4. **Pretraining overlap limitation**: As previously documented, HEEDB vs BIDMC/MIMIC-IV-ECG de-identified cross-hospital patient overlap cannot be cryptographically ruled out.

---

## 5. Reproducibility

- **Branch Directory**: `/Users/bingerliang/antigravity_projects/ami_ecg_screening/v1_supplementary_ecgfounder_branch/`
- **Scripts**: `phase0_and_extract_embeddings.py`, `run_phase1_and_phase2.py`, `run_phase3_dim_and_reg.py`, `run_phase4_natural_val.py`
- **Key Machine-Readable Artifacts**:
  - `preflight/phase0_audit.json`, `preflight/v1_tv_index_manifest.parquet`, `preflight/v1_h1_top3_history_manifest.parquet`, `preflight/v1_h2_m6_top5_history_manifest.parquet`
  - `phase2_history/phase1_and_phase2_summary.json`, `phase3_dim_reg/phase3_summary.json`
  - `phase4_natural_val/natural_validation_summary.json`, `phase4_natural_val/natural_validation_predictions.parquet`, `phase4_natural_val/natural_validation_curves.png`
- **Checksums**: Full SHA-256 inventory recorded in `SHA256SUMS.txt`.
