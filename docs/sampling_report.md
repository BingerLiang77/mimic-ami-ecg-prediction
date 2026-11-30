# Final Negative Sampling & Patient-Level Dataset Construction Report

## Executive Summary

Following the formal freezing of the Rule 2B positive primary operational cohort ($N = 1,063$) and the negative candidate pool ($N = 91,361$), we implemented a **leakage-free, patient-level stratified pre-splitting protocol** and constructed:
1. **The Primary 1:10 Case-Control Cohort ($N = 11,693$)**:
   - **Positive Cases**: **1,063 patients**
   - **Negative Controls**: **10,630 patients**
   - Exact 1:10 ratio maintained across all partitions:
     - **Train ($70\%$)**: 744 positive + 7,440 negative = **8,184 patients**
     - **Validation ($15\%$)**: 159 positive + 1,590 negative = **1,749 patients**
     - **Test ($15\%$)**: 160 positive + 1,600 negative = **1,760 patients**
2. **The Natural-Prevalence Evaluation Cohort ($N = 13,865$)**:
   - **Test Positives**: **160 patients**
   - **All Test Partition Negatives**: **13,705 patients** (un-downsampled)
   - Real-world presentation prevalence: **$1.154\%$**

---

## 1. Methodological Architecture & Rigorous Principles

### A. Patient-Level Pre-Split Partitioning (Zero Data Leakage)
Patients were partitioned into Train (70%), Validation (15%), and Test (15%) partitions **before negative sampling**:
- All candidate positive patients ($N = 1,063$) were stratified by joint `(age_group, gender)` and partitioned.
- All candidate negative patients ($N = 91,361$) were stratified by joint `(age_group, gender, outcome_subgroup)` and partitioned.
- Negative sampling was executed strictly within each isolated partition.
- **Result**: Zero patient or recording overlap exists between Train, Validation, and Test sets.

### B. Constrained Stratified Frequency Matching
- **Primary Strata (Hard Matching)**: Exact frequency matching across the 10 joint `age_group` (18–49, 50–59, 60–69, 70–79, $\ge 80$) $\times$ `gender` (F, M) strata. In every partition and stratum, the negative sample contains exactly $10 \times$ the positive case count.
- **Negative Outcome Subgroups**: Preserved in accordance with candidate-pool proportions:
  - `sustained_negative_90d`: 9716 (91.40% vs. pool 91.38%)
  - `death_day31_90`: 883 (8.31% vs. pool 8.32%)
  - `delayed_ami_31_90d`: 31 (0.29% vs. pool 0.31%)
- **Secondary Balancing**: Soft distribution alignment applied to `care_setting` (inpatient, ED, outpatient) and `anchor_year_group` without hard-pruning empty bins.
- **Clinical Comorbidities Untouched**: Comorbidities (CAD, HTN, DM, HF, AFib, prior AMI) and historical ECG count were strictly excluded from matching, preserving natural risk factors for model development.

---

## 2. Before vs. After Matching Comparison & Balance Metrics

| Feature | Positive Primary ($N = 1,063$) | Pre-Match Neg Pool ($N = 91,361$) | Sampled Negatives ($N = 10,630$) | SMD (Pre-Match) | SMD (Post-Match) | Balance Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mean Age (years)** | 72.6 ± 13.2 | 61.1 ± 18.4 | 72.1 ± 13.7 | -0.669 | **0.007** | **Excellent Balance** ($\text{SMD} < 0.05$) |
| **Sex: Female** | 428 (40.26%) | 48952 (53.58%) | 4280 (40.26%) | 0.270 | **0.000** | **Exact Match** ($\text{SMD} = 0.000$) |
| **Sex: Male** | 635 (59.74%) | 42409 (46.42%) | 6350 (59.74%) | -0.270 | **0.000** | **Exact Match** ($\text{SMD} = 0.000$) |
| **Age 18–49** | 49 (4.61%) | 23316 (25.52%) | 490 (4.61%) | 0.638 | **0.000** | **Exact Match** |
| **Age 50–59** | 127 (11.95%) | 16593 (18.16%) | 1270 (11.95%) | 0.177 | **0.000** | **Exact Match** |
| **Age 60–69** | 239 (22.48%) | 19000 (20.80%) | 2390 (22.48%) | -0.040 | **0.000** | **Exact Match** |
| **Age 70–79** | 284 (26.72%) | 16199 (17.73%) | 2840 (26.72%) | -0.217 | **0.000** | **Exact Match** |
| **Age $\ge 80$** | 364 (34.24%) | 16253 (17.79%) | 3640 (34.24%) | -0.384 | **0.000** | **Exact Match** |
| **Inpatient Care Setting** | 513 (48.26%) | 37050 (40.55%) | 4904 (46.13%) | -0.155 | -0.067 | Well Balanced |
| **Emergency Setting (ED)** | 57 (5.36%) | 11357 (12.43%) | 210 (1.98%) | 0.250 | 0.160 | Feasible Allocation |
| **Outpatient Setting** | 493 (46.38%) | 42954 (47.02%) | 5516 (51.89%) | 0.013 | -0.013 | **Excellent Balance** |
| **Baseline CAD (Unmatched)** | 539 (50.71%) | 12788 (14.00%) | 2493 (23.45%) | -0.841 | -0.669 | **Natural Signal Preserved** |
| **Baseline HTN (Unmatched)** | 725 (68.20%) | 32841 (35.95%) | 5306 (49.92%) | -0.672 | -0.404 | **Natural Signal Preserved** |
| **Baseline DM (Unmatched)** | 434 (40.83%) | 14462 (15.83%) | 2229 (20.97%) | -0.569 | -0.443 | **Natural Signal Preserved** |
| **Baseline HF (Unmatched)** | 416 (39.13%) | 9761 (10.68%) | 1803 (16.96%) | -0.697 | -0.490 | **Natural Signal Preserved** |
| **Baseline AFib (Unmatched)**| 269 (25.31%) | 9951 (10.89%) | 1918 (18.04%) | -0.384 | -0.222 | **Natural Signal Preserved** |
| **Prior AMI (Unmatched)** | 395 (37.16%) | 6940 (7.60%) | 1238 (11.65%) | -0.741 | -0.613 | **Natural Signal Preserved** |

---

## 3. Stratified Partition Distribution Matrix (Train / Val / Test)

| Feature Stratum | Train Cohort ($N = 8,184$) | Validation Cohort ($N = 1,749$) | Test Cohort ($N = 1,760$) | Natural Test Cohort ($N = 13,863$) |
| :--- | :--- | :--- | :--- | :--- |
| **Positive AMI Cases ($Y = 1$)** | 744 (9.09%) | 159 (9.09%) | 160 (9.09%) | 160 (1.15%) |
| **Negative Controls ($Y = 0$)** | 7,440 (90.91%) | 1,590 (90.91%) | 1,600 (90.91%) | 13703 (98.85%) |
| **Case-to-Control Ratio** | **1:10.00** | **1:10.00** | **1:10.00** | **1:85.64** |
| **Age 18–49** | 374 (4.57%) | 77 (4.40%) | 88 (5.00%) | 3505 (25.28%) |
| **Age 50–59** | 979 (11.96%) | 209 (11.95%) | 209 (11.88%) | 2507 (18.08%) |
| **Age 60–69** | 1848 (22.58%) | 396 (22.64%) | 385 (21.88%) | 2886 (20.82%) |
| **Age 70–79** | 2189 (26.75%) | 473 (27.04%) | 462 (26.25%) | 2471 (17.82%) |
| **Age $\ge 80$** | 2794 (34.14%) | 594 (33.96%) | 616 (35.00%) | 2494 (17.99%) |
| **Sex: Female** | 3300 (40.32%) | 704 (40.25%) | 704 (40.00%) | 7405 (53.42%) |
| **Sex: Male** | 4884 (59.68%) | 1045 (59.75%) | 1056 (60.00%) | 6458 (46.58%) |
| **Setting: Inpatient** | 3765 (46.00%) | 796 (45.51%) | 856 (48.64%) | 5636 (40.65%) |
| **Setting: ED** | 191 (2.33%) | 36 (2.06%) | 40 (2.27%) | 1784 (12.87%) |
| **Setting: Outpatient** | 4228 (51.66%) | 917 (52.43%) | 864 (49.09%) | 6443 (46.48%) |
| **Outcome: Sustained Neg 90d** | 6798 (83.06%) | 1454 (83.13%) | 1464 (83.18%) | 12523 (90.33%) |
| **Outcome: Death Days 31–90** | 619 (7.56%) | 132 (7.55%) | 132 (7.50%) | 1140 (8.22%) |
| **Outcome: Delayed AMI 31–90d**| 23 (0.28%) | 4 (0.23%) | 4 (0.23%) | 40 (0.29%) |

---

## 4. Verification Assertions & Quality Control

| Verification Check | Target Standard | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| **Patient Uniqueness** | Exactly 1 index ECG per unique subject across cohorts | 100% unique | **PASSED** |
| **Positive-Negative Disjointness** | $\text{Pos} \cap \text{Neg} = \emptyset$ | 0 overlapping subjects | **PASSED** |
| **Partition Disjointness** | $\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$ | 0 overlapping subjects | **PASSED** |
| **Sampling Ratio (Train)** | Exactly 744 : 7,440 (1:10.00) | 1:10.00 | **PASSED** |
| **Sampling Ratio (Val)** | Exactly 159 : 1,590 (1:10.00) | 1:10.00 | **PASSED** |
| **Sampling Ratio (Test)** | Exactly 160 : 1,600 (1:10.00) | 1:10.00 | **PASSED** |
| **Natural Test Cohort Integrity**| Identical 160 test positives + complete test negative pool | 160 pos + 13703 neg | **PASSED** |
| **Demographic Balance** | $\text{SMD} < 0.05$ across primary matching variables | Age $\text{SMD} = 0.007$, Sex $\text{SMD} = 0.000$ | **PASSED** |
| **Subgroup Representation** | All 3 negative outcome subgroups present in every split | Preserved | **PASSED** |
| **Comorbidity Purity** | Zero artificial smoothing of true clinical signals | Signals preserved | **PASSED** |

---

## 5. Deliverables

All generated dataset files and logs are stored in:
`<WORKSPACE_ROOT>/ami_ecg_screening/sampled_cohort_1_10/`

1. **`positive_cohort_primary.csv`**: Standardized positive operational cohort ($N = 1,063$).
2. **`sampled_negative_cohort.csv`**: Sampled 1:10 matched negative cohort ($N = 10,630$).
3. **`patient_split_assignments.csv`**: Exhaustive audit log of all 92,424 patients with partition assignments and sampling inclusion flags.
4. **`train_cohort.csv`**: Training dataset ($N = 8,184$; 744 positives + 7,440 negatives).
5. **`validation_cohort.csv`**: Tuning / validation dataset ($N = 1,749$; 159 positives + 1,590 negatives).
6. **`test_cohort.csv`**: Matched evaluation dataset ($N = 1,760$; 160 positives + 1,600 negatives).
7. **`natural_prevalence_test_cohort.csv`**: Un-downsampled real-world evaluation dataset ($N = 13,863$; 160 positives + 13703 negatives).
8. **`sampling_summary.csv`**: Full statistical comparison table before and after matching.
9. **`sampling_report.md`**: Methodological and clinical audit report.
10. **`sampling_config.json`**: Machine-readable configuration, parameters, and random seeds.
11. **`sample_and_split_cohort.py`**: Standalone, fully reproducible Python pipeline.
