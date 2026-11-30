# Validation Report: AMI Diagnosis in the Index ECG's Own Encounter

## 1. Executive Summary & Objective

In our previous validation, we established that in the provisional $\ge 48$-hour cohort, **0.0% of candidate index ECGs overlap with the future target AMI encounter**.

This supplementary analysis addresses the inverse, equally vital methodological concern:
> **Did the candidate index ECG belong to a hospital admission or emergency department (ED) visit that was *itself* diagnosed with Acute Myocardial Infarction (AMI)?**

If an index ECG was acquired while the patient was hospitalized for an ongoing AMI episode, using that ECG to predict a subsequent AMI event would represent **evaluating an already-established AMI episode**, causing catastrophic positive-label leakage.

---

## 2. Methodology & Encounter Linkage Logic

### 2.1 Dataset & Linkage Construction
MIMIC-IV-ECG records timestamps (`ecg_time`) without explicit foreign keys (`hadm_id` or `stay_id`). Therefore, a temporal linkage was established against MIMIC-IV clinical encounters:
1. **Inpatient Hospitalization Linkage**:
   An ECG is linked to an inpatient admission (`admissions.hadm_id`) if:
   $$\text{admissions.edregtime} \text{ (or } \text{admittime)} \le \text{ecg\_time} \le \text{admissions.dischtime}$$
2. **Emergency Department Stay Linkage**:
   An ECG is linked to an ED encounter (`edstays.stay_id`) if:
   $$\text{edstays.intime} \le \text{ecg\_time} \le \text{edstays.outtime}$$
3. **Outpatient / Unlinked Classification**:
   ECGs occurring outside any recorded hospital or ED interval are classified as outpatient visits or unlinked community presentations.
4. **Linkage Quality**:
   - Definite unambiguous linkage: 99.94% of linked encounters.
   - Ambiguous multiple overlapping admissions: only **1 case (0.06%)**, flagged explicitly.

### 2.2 AMI Diagnosis Criteria
Identified from `hosp.diagnoses_icd` and `ed.diagnosis`:
- **ICD-10**: `I21*` and `I22*`
- **ICD-9**: `410*`
- Diagnosis priority extracted from `seq_num` (`seq_num == 1` = Primary admission diagnosis).

---

## 3. Key Findings & Cross-Classification

All statistics are preserved in [index_ecg_ami_encounter_summary.csv](index_ecg_ami_encounter_summary.csv) and [index_ecg_ami_encounter_validation.csv](index_ecg_ami_encounter_validation.csv).

### 3.1 Primary Cohort (Rule 2B: 1 Index ECG per Patient, N = 1,738)

| Metric / Classification Category | Count | Percentage | Methodological Implication |
|---|---|---|---|
| **Total Candidate Index ECGs** | **1,738** | **100.0%** | Provisional $\ge 48\text{h}$ cohort (Rule 2B) |
| Linked to Inpatient Encounter | 1,228 | 70.66% | Occurred during hospital admission |
| Linked to ED Stay | 228 | 13.12% | Occurred during emergency department visit |
| Outpatient / Unlinked to Acute Inpatient Stay | 453 | 26.06% | Outpatient clinics / ambulatory ECGs |
| Ambiguous Overlapping Encounters | 1 | 0.06% | Transparently flagged |
| **Category B: Index ECG Own Encounter Diagnosed with AMI** | **675** | **38.84%** | **CRITICAL: Acquired during an AMI encounter** |
| - *Primary Diagnosis (`seq_num == 1`)* | *422* | *24.28%* | *Chief reason for hospitalization was AMI* |
| - *Secondary Diagnosis (`seq_num > 1`)* | *253* | *14.56%* | *AMI diagnosed as complication / secondary* |
| **ECGs with NO AMI Diagnosis in Own Encounter** | **1,063** | **61.16%** | **Clean from index-encounter AMI** |
| - **Category A: Previous AMI History Only** | **296** | **17.03%** | Prior AMI documented in earlier encounter; current encounter has NO AMI |
| - **Category D: Pure Primary Prediction** | **767** | **44.13%** | **No prior AMI history AND no index AMI diagnosis** |

### 3.2 Intra-Encounter Timing of the 675 AMI-Diagnosed Index ECGs
Among the 675 ECGs whose own encounter received an AMI billing code:
- **During Inpatient Admission (`admittime` to `dischtime`)**: **624 (92.44%)**
  - Patients were actively admitted to cardiology wards/ICUs when the ECG was run.
- **Between ED Registration and Inpatient Admission (`edregtime` to `admittime`)**: **51 (7.56%)**
  - Acquired during emergency triage immediately preceding direct hospital admission for AMI.
- **Before Encounter / Unlinked**: **0 (0.0%)**

### 3.3 Sensitivity Comparison: Rule 1 Clustered Cohort (N = 7,078 Unique ECGs)
When evaluating all eligible ECGs without restricting to 1 per patient:
- **Category B (Own Encounter has AMI)**: **4,248 (60.02%)**
- **Category A (Prior AMI History Only)**: **843 (11.91%)**
- **Category D (Pure Primary Prediction)**: **1,987 (28.07%)**
- **Outpatient / Unlinked**: **869 (12.28%)**

> [!NOTE]
> In the unrestricted cohort (Rule 1), 60% of all pre-event ECGs were recorded during an active AMI hospitalization because hospitalized AMI patients receive serial daily telemetry ECGs. Restricting to Rule 2B significantly attenuates this contamination (down to 38.8%), but does not eliminate it without explicit encounter-level filtering.

---

## 4. Establishing Diagnosis Timing: Possibilities & Limitations

A critical clinical question is:
> *Can we determine whether the ECG was recorded BEFORE the AMI occurred within that same encounter?*

### EHR Reality in MIMIC-IV:
1. **Diagnosis Billing Codes Have No Minute Timestamps**:
   In hospital administrative databases, ICD-9/10 codes are assigned upon patient discharge (`dischtime`) by medical coders summarizing the entire hospital stay. There is no timestamp in `diagnoses_icd` specifying the exact minute an AMI occurred.
2. **Primary Diagnosis (`seq_num == 1`, 422 cases)**:
   By definition, a primary ICD code indicates that AMI was the primary condition responsible for admission. Therefore, the patient was admitted *for* an acute MI; any ECG recorded during that admission was part of the inpatient treatment or monitoring of that acute MI.
3. **Secondary Diagnosis (`seq_num > 1`, 253 cases)**:
   While some secondary AMIs may represent in-hospital Type 2 myocardial infarctions occurring later during a prolonged stay, without reliable intra-encounter clinical notes adjudication, one cannot definitively prove the ECG preceded the onset of myocardial injury.

---

## 5. Three Distinct Clinical Scenarios

```mermaid
flowchart TD
    A["Candidate Index ECG (N=1,738)"] --> B{"Does Index ECG's Own Encounter Have AMI Diagnosis?"}
    
    B -->|YES: 675 (38.84%)| C["Category B: Index Encounter AMI<br>(Ongoing AMI Episode at ECG acquisition)<br>RECOMMEND EXCLUSION"]
    
    B -->|NO: 1,063 (61.16%)| D{"Did Patient Have Prior AMI in An Earlier Encounter?"}
    
    D -->|YES: 296 (17.03%)| E["Category A: Prior AMI History Only<br>(Recurrent AMI Risk Prediction Cohort)<br>RETAIN - DO NOT EXCLUDE"]
    
    D -->|NO: 767 (44.13%)| F["Category D: Pure Primary Prediction<br>(Zero Prior AMI, Zero Index AMI)<br>IDEAL PRIMARY PREVENTION COHORT"]
```

1. **Category A: Previous AMI History Only (N = 296, 17.03%)**:
   - The patient had an AMI in an earlier hospitalization (e.g., 6 months ago), but the index ECG was acquired during a subsequent non-AMI visit (e.g., outpatient checkup, elective surgery, or pneumonia admission).
   - **Do NOT exclude these patients**. They represent genuine secondary prevention prediction.
2. **Category B: AMI in Index ECG's Own Encounter (N = 675, 38.84%)**:
   - The patient was hospitalized for an AMI when this ECG was taken.
   - Using this ECG to predict a subsequent AMI 5 to 25 days later is predicting recurrent/post-discharge infarction from an ECG taken *during the acute index event*.
   - **Recommended for exclusion from primary prediction**.
3. **Category D: Pure Primary Prediction (N = 767, 44.13%)**:
   - No prior AMI anywhere in history, and the index encounter has no AMI diagnosis.
   - The ideal, untainted primary prediction cohort.

---

## 6. Final Recommendation for Primary Cohort Construction

### Core Question:
**Should we exclude all index ECGs whose own encounter receives an AMI diagnosis?**

### Recommendation:
**YES, all Category B index ECGs (N = 675) should be excluded from the primary prospective prediction cohort.**

### Justification:
1. **Methodological Defensibility**:
   Because discharge ICD codes lack intra-encounter timing, retaining Category B ECGs risks training a model on ECGs of patients actively undergoing acute myocardial necrosis, coronary catheterization, or post-PCI telemetry.
2. **Sufficient Remaining Sample Power**:
   Excluding Category B leaves **1,063 unique patients and 1,063 index ECGs**:
   - **Primary Prevention Subgroup (Category D)**: **767 patients** (zero prior AMI, zero index AMI).
   - **Secondary Prevention Subgroup (Category A)**: **296 patients** (prior AMI history retained as a feature, zero index AMI).
3. **Zero Contamination**:
   This produces a 100% clean cohort where:
   - 0% of ECGs overlap with the future AMI target event;
   - 0% of ECGs were recorded during an active AMI diagnostic hospitalization;
   - All historical ECGs represent true outpatient, ambulatory, or non-AMI medical presentations.

---

## 7. Deliverables & Reproducibility

Execute the pipeline:
```bash
cd <WORKSPACE_ROOT>/ami_ecg_screening
python3 run_index_encounter_validation.py
```

Output files:
- [index_ecg_ami_encounter_validation.csv](index_ecg_ami_encounter_validation.csv) (1,738 rows with full encounter linkage, diagnosis priority, and category classifications).
- [index_ecg_ami_encounter_summary.csv](index_ecg_ami_encounter_summary.csv) (Comprehensive metric counts and percentages for Rule 2B and Rule 1).
- [run_index_encounter_validation.py](run_index_encounter_validation.py) (Self-contained, reproducible Python pipeline).
