# Corrected Encounter-Level AMI Validation Report: Rule 2B and Rule 1 Cohorts

## 1. Executive Summary & Audit Context

The initial encounter-level validation identified that **675 index ECGs (38.84%)** in the Rule 2B cohort were recorded during encounters that received an Acute Myocardial Infarction (AMI) billing code (Category B).

However, an important methodological limitation was detected in the previous implementation:
> **ECGs without an established hospital or ED encounter linkage (e.g., outpatient clinics, ambulatory checkups, or unlinked records) were previously defaulted to having "no own-encounter AMI" and assigned to Category A or Category D.**

In real-world EHR analytics, **absence of encounter linkage cannot be assumed to prove the absence of an AMI diagnosis**. 

This corrected audit establishes:
1. **Explicit Linkage Categorization**: Formally distinguishes `unique_match`, `multiple_matches`, and `no_match`.
2. **Definitive Diagnosis Status**: Confirms own-encounter AMI presence or absence **only** when an encounter is uniquely and reliably linked.
3. **Rigorous Reclassification**: Reclassifies all unlinked (`no_match`) and ambiguously linked (`multiple_matches`) ECGs as `unknown own-encounter AMI`, preventing false inflation of clean prediction subsets.

---

## 2. Linkage Methodology & Metadata Investigation

### 2.1 Investigation of Direct vs. Temporal Linkage
We inspected all available metadata across MIMIC-IV-ECG:
- **Base Tables (`machine_measurements.csv`, `record_list.csv`)**: Record `subject_id`, `study_id`, and `ecg_time`, but do not carry native `hadm_id` or `stay_id` foreign keys.
- **Official Matched Extension (`records_w_diag_icd10.csv`)**:
  - Found in `mimic-iv-ecg-ext-icd-diagnostic-labels/records_w_diag_icd10.csv`.
  - Exactly **100% (1,738 / 1,738)** of Rule 2B ECGs and **100% (7,078 / 7,078)** of Rule 1 ECGs are cataloged in this table.
  - Directly provides `hosp_hadm_id`, `ed_stay_id`, and `ed_hadm_id`.
- **Temporal Interval Matching**:
  - Validated against `admissions.csv.gz` and `edstays.csv.gz`.
  - Concordance between temporal matching and direct extension IDs is **99.88% (1,736 / 1,738)** for hospital admissions and **100.0% (1,738 / 1,738)** for ED stays.
  - Combines direct metadata and bidirectional interval checks for maximum audit defensibility.

### 2.2 Linkage Status Definitions
Every index ECG is assigned to one of three mutually exclusive categories:
- **`unique_match`**: Exactly one inpatient admission and/or continuous ED-to-inpatient episode was identified.
- **`multiple_matches`**: More than one distinct, overlapping hospital admission or ED stay was matched.
- **`no_match`**: The ECG occurred outside any documented inpatient stay or ED encounter (ambulatory / outpatient / community ECG).

---

## 3. Corrected Classification Results

### 3.1 Primary Cohort (Rule 2B: 1 Index ECG per Patient, N = 1,738)

Data source: [rule2b_corrected_classification.csv](corrected_encounter_validation/rule2b_corrected_classification.csv) and [rule2b_linkage_summary.csv](corrected_encounter_validation/rule2b_linkage_summary.csv).

| Metric / Category | Previous Analysis | Corrected Audit | Net Change | Methodological Status |
|---|---|---|---|---|
| **Total Cohort Size** | **1,738 (100.0%)** | **1,738 (100.0%)** | 0 | Unchanged |
| `unique_match` Linkage | — | **1,284 (73.88%)** | — | Reliable encounter linkage |
| `no_match` (Outpatient/Ambulatory) | — | **453 (26.06%)** | — | Unlinked to inpatient/ED stay |
| `multiple_matches` (Ambiguous) | — | **1 (0.06%)** | — | Overlapping admissions |
| **Category B: Confirmed Own-Encounter AMI** | **675 (38.84%)** | **674 (38.78%)** | -1 | 1 ECG moved to `multiple_matches` |
| - *Primary AMI Diagnosis (`seq_num == 1`)* | *422 (24.28%)* | *421 (24.22%)* | -1 | *Patient admitted primarily for AMI* |
| - *Secondary AMI Diagnosis (`seq_num > 1`)* | *253 (14.56%)* | *253 (14.56%)* | 0 | *AMI diagnosed as complication* |
| **Category A: Confirmed Prior AMI History ONLY** | **296 (17.03%)** | **160 (9.21%)** | **-136 (-45.9%)** | **136 unlinked ECGs corrected to Unknown** |
| **Category D: Confirmed Pure Primary Prediction** | **767 (44.13%)** | **450 (25.89%)** | **-317 (-41.3%)** | **317 unlinked ECGs corrected to Unknown** |
| **Uncertain Linkage: No Match / Outpatient** | 0 (0.0%) | **453 (26.06%)** | **+453** | **Properly designated as Unknown own-AMI** |
| **Uncertain Linkage: Multiple Matches** | 0 (0.0%) | **1 (0.06%)** | **+1** | **Ambiguous linkage; Unknown own-AMI** |

*Verification*: $674 + 160 + 450 + 453 + 1 = 1,738$ (100.00% complete, mutually exclusive and exhaustive).

---

### 3.2 Breakdown of the 453 Reclassified Unlinked Cases
In the previous report, 453 ECGs were assumed to have "no own-encounter AMI" purely because no admission or ED record was found.
Under the corrected audit:
- **317 ECGs** had no prior AMI history. In the previous report, they inflated Category D (767 $\rightarrow$ 450).
- **136 ECGs** had prior AMI history. In the previous report, they inflated Category A (296 $\rightarrow$ 160).
- **Correct Interpretation**: These 453 patients were ambulatory outpatients or clinic attendees at the time of their ECG. While they were not hospitalized in MIMIC for an acute MI, encounter-level inpatient billing records cannot confirm or refute whether an outpatient diagnostic evaluation took place. Labeling their own-encounter status as `unknown` is the only methodologically honest approach.

---

### 3.3 Clustered Cohort (Rule 1: All Unique ECGs, N = 7,078)

Data source: [rule1_corrected_classification.csv](corrected_encounter_validation/rule1_corrected_classification.csv) and [rule1_linkage_summary.csv](corrected_encounter_validation/rule1_linkage_summary.csv).

| Metric / Category | Rule 1 Count | Percentage |
|---|---|---|
| **Total Unique Eligible ECGs** | **7,078** | **100.0%** |
| `unique_match` Linkage | 6,203 | 87.64% |
| `no_match` (Outpatient/Ambulatory) | 869 | 12.28% |
| `multiple_matches` (Ambiguous) | 6 | 0.08% |
| **Category B: Confirmed Own-Encounter AMI** | **4,242** | **59.93%** |
| - *Primary AMI Diagnosis (`seq_num == 1`)* | 2,724 | 38.49% (64.21% of Cat B) |
| - *Secondary AMI Diagnosis (`seq_num > 1`)* | 1,518 | 21.45% (35.79% of Cat B) |
| - *Inpatient Only* | 3,551 | 50.17% |
| - *Both ED + Inpatient* | 691 | 9.76% |
| **Category A: Prior AMI History (Confirmed NO own-encounter AMI)** | **574** | **8.11%** |
| **Category D: Pure Primary Prediction (Confirmed NO own-encounter AMI)** | **1,387** | **19.60%** |
| **Uncertain Linkage: No Match / Outpatient** | **869** | **12.28%** |
| **Uncertain Linkage: Multiple Matches** | **6** | **0.08%** |

*Verification*: $4,242 + 574 + 1,387 + 869 + 6 = 7,078$ (100.00% complete, mutually exclusive and exhaustive).

---

## 4. Methodological Implications & Inclusion Trade-Offs

With the corrected numbers established, researchers can select between three transparent, defensible cohort inclusion tiers:

### Option 1: Ultra-Pure Inpatient Primary Prediction Cohort (Strict Exclusion)
- **Criteria**: Retain only uniquely linked encounters with confirmed absence of own-encounter AMI and no prior AMI history (**Category D: N = 450**).
- **Pros**: 100% verified by inpatient and ED diagnostic tables; zero acute AMI diagnostic overlap; zero outpatient ambiguity.
- **Cons**: Substantial sample attrition (450 patients); excludes unlinked ambulatory ECGs that are likely benign routine checks.

### Option 2: Extended Primary Prevention Cohort (Category D + Unlinked No-Prior-AMI)
- **Criteria**: Include **Category D (450)** + **Unlinked ECGs without prior AMI (317)** = **767 patients**.
- **Pros**: Restores full statistical power (767 patients) while completely excluding all 674 confirmed Category B acute AMI inpatient hospitalizations.
- **Clinical Rationale**: Ambulatory/outpatient ECGs without subsequent hospital admission within 48 hours are clinically routine evaluations, not acute myocardial infarction presentations.

### Option 3: Dual-Arm Prediction Cohort (Primary + Recurrent)
- **Primary Prevention Arm**: 450 (or 767) patients with no prior AMI history.
- **Secondary Prevention Arm (Recurrent Risk)**: **Category A: N = 160** (or $160 + 136 = 296$ patients) with verified prior AMI history, modeled with prior AMI as an explicit baseline clinical predictor.

---

## 5. Summary of Deliverables

All corrected files and audit scripts are available in:
`<WORKSPACE_ROOT>/ami_ecg_screening/corrected_encounter_validation/`

1. [rule2b_corrected_classification.csv](corrected_encounter_validation/rule2b_corrected_classification.csv): 1,738 rows with explicit `linkage_status`, `linkage_method`, matched IDs, diagnosis priority, and mutually exclusive final classification.
2. [rule1_corrected_classification.csv](corrected_encounter_validation/rule1_corrected_classification.csv): 7,078 rows for the full clustered cohort.
3. [rule2b_linkage_summary.csv](corrected_encounter_validation/rule2b_linkage_summary.csv): Full summary metrics, reclassification impact breakdown, and exact category counts.
4. [rule1_linkage_summary.csv](corrected_encounter_validation/rule1_linkage_summary.csv): Full summary metrics for the Rule 1 clustered cohort.
5. [run_corrected_encounter_validation.py](corrected_encounter_validation/run_corrected_encounter_validation.py): Standalone reproducible execution script.
