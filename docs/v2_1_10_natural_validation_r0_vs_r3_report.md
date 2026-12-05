# Natural-Prevalence Validation Evaluation — Frozen R0 vs Frozen R3 (Validation-Only)

> **Validation-Only Notice**: All results in this report are evaluated strictly on the frozen **Validation** split (`N = 13,489`, natural prevalence `2.23%`). **Held-out Test (`shared_natural_test_manifest.csv`) was NOT accessed, loaded, or evaluated.** Neither R0 nor R3 was retrained, fine-tuned, recalibrated, or modified.

---

## 1. Cohort & Pipeline Verification

- **Cohort**: Complete natural-prevalence Validation pool from frozen v2 C5 patient split:
  - **`N = 13,489`** unique patients / index ECGs (`301` positive + `13,188` negative, natural prevalence **`2.23%`**).
  - Verified exact identity of all `301` Validation positive patients and all `3,010` matched 1:10 Validation negatives; `10,178` additional negatives are the previously excluded eligible Validation negatives.
  - Zero overlap with Train or Test patient IDs; unique `subject_id` and `index_study_id` verified.
- **Embeddings & M6 History Reuse**:
  - Reused cached `13,489 × 1024` index embeddings (`val_natural_pool_embeddings.npz`) and `9,536` cached matched-Val M6 historical embeddings (`val_m6_history_embeddings.npz`).
  - Extracted **only** the `9,000` additional M6 Top-5 historical ECGs (total `18,536` selected historical ECGs; `6,199` H0 + `7,290` H≥1) using frozen `12_lead_ECGFounder.pth` (SHA-256 verified).
  - Exact reproduction check on the `3,311` matched Validation subset: `max_abs_prob_diff = 2.87e-08` (R0) and `2.92e-08` (R3) — **PASS**.

---

## 2. Natural-Prevalence Validation Metrics & Paired Bootstrap (R3 vs R0)

### 2.1 Overall Discrimination & Calibration (`N = 13,489`, Prev = `2.23%`)

| Model (Frozen 128-d, 8 Heads) | AUROC (95% CI) | AUPRC (95% CI) | AUPRC Lift vs Prev | Brier Score | ECE (15 bins) |
| --- | --- | --- | ---: | ---: | ---: |
| **R0** (`attn_drop=0.1, wd=1e-4`, D3 Ep 8) | **0.7501** `[0.7223, 0.7797]` | **0.1035** `[0.0817, 0.1373]` | 4.64x | 0.02504 | 0.05057 |
| **R3** (`attn_drop=0.2, wd=1e-3`, Ep 8) | **0.7498** `[0.7211, 0.7795]` | **0.1044** `[0.0816, 0.1383]` | **4.68x** | **0.02498** | **0.04927** |

*(For Validation-only context on the same `13,489` pool: prior index-only 1:10 Baseline A achieved AUROC `0.7160`, AUPRC `0.0794` [`3.56x`], Brier `0.0277`, ECE `0.0593`.)*

### 2.2 2,000-Replicate Patient-Level Paired Bootstrap (Positive Delta Favors R3)

| Metric (Positive = Favors R3) | Point Δ | 95% CI | P(R3 Better / Δ > 0) | Interpretation |
| --- | ---: | --- | ---: | --- |
| **Δ AUROC (`R3 − R0`)** | -0.0003 | `[-0.0037, +0.0031]` | 41.5% | Indistinguishable |
| **Δ AUPRC (`R3 − R0`)** | +0.0009 | `[-0.0052, +0.0069]` | 59.2% | Indistinguishable (tiny directional edge) |
| **Brier Improvement (`R0 − R3`)** | +0.00006 | `[-0.00004, +0.00016]` | 86.2% | Indistinguishable (`raw R3 − R0 = -0.00006`) |
| **ECE Improvement (`R0 − R3`)** | **+0.00129** | **`[+0.00105, +0.00148]`** | **100.0%** | Small but consistent raw calibration edge (`raw R3 − R0 = -0.00129`) |

---

## 3. Threshold & Operating-Point Reporting

### 3.1 Frozen Operating Thresholds (Locked from Matched 1:10 Validation — NOT Re-tuned)

| Model & Frozen Matched-Val Rule | Frozen Threshold | Sensitivity | Specificity | PPV | NPV | F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **R0** — Matched Youden-J | 0.1028 | 0.5847 | 0.8129 | 0.0666 | 0.9885 | 0.1196 | `[[10721, 2467], [125, 176]]` |
| **R0** — Matched Spec≥90% | 0.1920 | 0.2824 | 0.9474 | 0.1091 | 0.9830 | 0.1574 | `[[12494, 694], [216, 85]]` |
| **R0** — Matched Max-F1 | 0.1211 | 0.4983 | 0.8581 | 0.0742 | 0.9868 | 0.1292 | `[[11317, 1871], [151, 150]]` |
| **R0** — Default 0.50 | 0.5000 | 0.0199 | 0.9986 | 0.2500 | 0.9781 | 0.0369 | `[[13170, 18], [295, 6]]` |
| **R3** — Matched Youden-J | 0.0919 | 0.6246 | 0.7843 | 0.0620 | 0.9892 | 0.1128 | `[[10344, 2844], [113, 188]]` |
| **R3** — Matched Spec≥90% | 0.1867 | 0.2924 | 0.9453 | 0.1086 | 0.9832 | 0.1584 | `[[12466, 722], [213, 88]]` |
| **R3** — Matched Max-F1 | 0.1244 | 0.4718 | 0.8721 | 0.0776 | 0.9864 | 0.1333 | `[[11501, 1687], [159, 142]]` |
| **R3** — Default 0.50 | 0.5000 | 0.0266 | 0.9983 | 0.2667 | 0.9782 | 0.0483 | `[[13166, 22], [293, 8]]` |

### 3.2 Exploratory Operating Points Selected on Natural-Prevalence Validation *(Exploratory Only — NOT Independent Estimates)*

| Model & Exploratory Natural-Val Rule | Exploratory Threshold | Sensitivity | Specificity | PPV | NPV | F1 | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **R0** — Exploratory Spec≥90% | 0.1449 | 0.4020 | 0.9001 | 0.0841 | 0.9851 | 0.1392 | `[[11871, 1317], [180, 121]]` |
| **R0** — Exploratory Spec≥95% | 0.1975 | 0.2691 | 0.9501 | 0.1096 | 0.9827 | 0.1558 | `[[12530, 658], [220, 81]]` |
| **R3** — Exploratory Spec≥90% | 0.1421 | 0.3887 | 0.9010 | 0.0822 | 0.9848 | 0.1357 | `[[11882, 1306], [184, 117]]` |
| **R3** — Exploratory Spec≥95% | 0.1948 | 0.2724 | 0.9500 | 0.1107 | 0.9828 | 0.1574 | `[[12529, 659], [219, 82]]` |

---

## 4. Side-by-Side Comparison: Matched 1:10 Validation vs Natural-Prevalence Validation

| Metric | R0 Matched 1:10 (`N=3,311`, `9.09%`) | R0 Natural (`N=13,489`, `2.23%`) | R3 Matched 1:10 (`N=3,311`, `9.09%`) | R3 Natural (`N=13,489`, `2.23%`) |
| --- | ---: | ---: | ---: | ---: |
| **AUROC** | 0.6743 | **0.7501** (`+0.0758`) | 0.6746 | **0.7498** (`+0.0752`) |
| **AUPRC (Lift vs Prev)** | 0.2125 (`2.34x`) | 0.1035 (**`4.64x`**) | 0.2161 (`2.38x`) | 0.1044 (**`4.68x`**) |
| **Brier Score** | 0.0787 | 0.0250 | 0.0788 | 0.0250 |
| **ECE (15 bins)** | 0.0176 | 0.0506 | 0.0154 | 0.0493 |
| **PPV at Frozen Matched Spec≥90% th** | 0.227 | 0.109 (Spec rose to 94.7%) | 0.226 | 0.109 (Spec rose to 94.5%) |

### Key Explanations
1. **Why AUROC increased (`0.674 → 0.750`)**: The matched 1:10 Validation set intentionally controlled for age, sex, and historical ECG frequency (`0/1/2/>=3`), making negatives artificially similar to positives. Adding the `10,178` previously excluded eligible Validation negatives restores the full natural patient spectrum (including younger and zero-history low-risk patients), which widens risk separation and raises AUROC by `+0.075` (and causes the frozen matched-Val Spec≥90% threshold to achieve `~94.6%` specificity on natural Val).
2. **Why raw AUPRC and PPV decreased (`0.216 → 0.104`, PPV `22.6% → 10.9%`)**: This is an expected mathematical consequence of the `4.07x` drop in positive prevalence (`9.09% → 2.23%`) — **NOT** model degradation. Relative to the prevalence baseline, AUPRC lift actually **doubled** (`2.38x → 4.68x`), and Brier score dropped (`0.0788 → 0.0250`) due to lower base rate, while raw ECE increased (`0.0154 → 0.0493`) from expected training-to-natural prior shift (`9.09% → 2.23%`).
3. **Does R3 retain its directional advantage over R0?** On natural-prevalence Validation, **R0 and R3 are statistically indistinguishable in discrimination** (`ΔAUROC = -0.0003`, `ΔAUPRC = +0.0009`, both 95% CIs straddling zero). R3 retains only a very small, consistent raw calibration advantage (`ECE 0.0493 vs 0.0506`, `P = 100%`) and essentially identical operating-point performance (`Frozen Spec≥90%`: R3 `29.2% / 10.9%` vs R0 `28.2% / 10.9%`).
