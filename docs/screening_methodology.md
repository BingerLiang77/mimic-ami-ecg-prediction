# MIMIC-IV AMI Cohort Screening & Retrospective ECG Matching

This directory contains the reproducible codebase, data pipelines, metadata mappings, and analysis outputs for the preliminary feasibility study evaluating 30-day retrospective ECG prediction of Acute Myocardial Infarction (AMI) in the MIMIC-IV database.

---

## 1. Study Overview & Objective

The objective is to estimate the available sample size of patients and historical ECG recordings for predicting incident AMI within 30 days after an index 12-lead ECG using an **event-first, ECG-backward** strategy:

1. Identify candidate AMI episodes from Inpatient (`hosp`) and Emergency Department (`ed`) diagnoses.
2. Retrieve cardiac troponin measurements as supplementary biomarker evidence.
3. Link AMI patients to MIMIC-IV-ECG machine measurements.
4. Identify ECG recordings acquired strictly within $[ \text{event\_start\_time} - 30\text{ days}, \text{event\_start\_time} )$.
5. Evaluate sensitivity to event-time uncertainty and prior AMI comorbidity.

---

## 2. Environment & Database Inventory

- **Database**: MIMIC-IV v2.2 (hosp & ed modules) & MIMIC-IV-ECG v1.0.
- **Engine**: Python 3.12 reproducible pipeline (`run_screening.py`) executing line-by-line streaming across 158.3M lab event records.
- **Input Table Inventory**:
  - `hosp.diagnoses_icd`: Inpatient ICD diagnoses (`diagnoses_icd.csv.gz`)
  - `hosp.admissions`: Inpatient admission timestamps & outcome flags (`admissions.csv.gz`)
  - `hosp.d_icd_diagnoses`: Diagnosis dictionary (`d_icd_diagnoses.csv.gz`)
  - `hosp.labevents`: Laboratory measurements (18.4 GB uncompressed `labevents.csv`)
  - `hosp.d_labitems`: Laboratory item dictionary (`d_labitems.csv.gz`)
  - `ed.diagnosis`: Emergency department ICD diagnoses (`diagnosis.csv.gz`)
  - `ed.edstays`: Emergency department stay timestamps & disposition (`edstays.csv.gz`)
  - `ecg.machine_measurements`: ECG metadata and recording timestamps (`mimic-iv-ecg/machine_measurements.csv`)
  - `ecg.record_list`: Waveform record file paths (`mimic-iv-ecg/record_list.csv`)

---

## 3. Methodological Definitions

### A. AMI Coding Definitions
- **ICD-10**: `I21` (Acute myocardial infarction) and `I22` (Subsequent acute myocardial infarction) categories (23 specific codes in MIMIC dictionary).
- **ICD-9**: `410` category (30 specific codes in MIMIC dictionary).

### B. Episode Deduplication Logic
An ED stay (`stay_id`) and an Inpatient admission (`hadm_id`) for the same patient are merged into a single `both` episode if:
1. `edstays.hadm_id` directly equals `admissions.hadm_id`; OR
2. The ED interval $[ \text{intime}, \text{outtime} ]$ and Inpatient interval $[ \text{admittime}, \text{dischtime} ]$ overlap, or the gap between ED discharge and hospital admission is $\le 24$ hours.
For deduplicated episodes, $\text{event\_start\_time} = \min(\text{intime}, \text{admittime})$.

### C. Cardiac Troponin Biomarker Extraction
Mapped item IDs from `d_labitems`:
- `51002`: Troponin I (Blood, Chemistry)
- `51003`: Troponin T (Blood, Chemistry)
- `52642`: Troponin I (Blood, Chemistry)

### D. Prior AMI Definition
For each candidate index ECG, `prior_ami_before_index = 1` if the patient had an earlier AMI diagnosis in an encounter starting strictly prior to the ECG timestamp (`ecg_time`).

---

## 4. Key Screening Results

| Metric | Count |
|---|---|
| Total Inpatient AMI Encounters | 16,537 |
| Total ED AMI Encounters | 2,291 |
| Unique Inpatient AMI Patients | 13,152 |
| Unique ED AMI Patients | 2,181 |
| **Unique AMI Patients Across Both Sources** | **13,531** |
| Overlapping ED–Inpatient Episodes | 1,775 |
| **Total Deduplicated Candidate AMI Events** | **17,051** |
| AMI Patients with Troponin Measurements | 12,605 (93.1%) |
| AMI Events with Troponin Measurements | 15,620 (91.6%) |
| **AMI Patients with $\ge 1$ ECG in Preceding 30 Days** | **5,375** |
| AMI Patients with $\ge 2$ ECGs in Preceding 30 Days | 2,860 |
| AMI Patients with $\ge 3$ ECGs in Preceding 30 Days | 1,707 |
| **Total Eligible Pre-AMI ECGs (Analysis A)** | **16,501** |
| Candidate Patients with Prior AMI Before Index ECG | 1,320 (24.6%) |
| Candidate Patients Without Documented Prior AMI | 4,055 (75.4%) |
| Proportion of Index ECGs with Prior AMI | 43.67% |

### Sensitivity Analyses
- **Analysis A (Primary Encounter-Start Proxy)**: 16,501 eligible ECGs across 5,375 patients.
- **Analysis B (Earliest Troponin Sampling Time Proxy)**: 16,247 eligible ECGs across 6,556 patients (8,024 events).
- **Analysis C (Inpatient Pre-Troponin ECG Window)**: 2,307 ECGs were acquired *after* admission but *before* the first troponin blood draw across 1,598 patients, confirming that a substantial fraction of diagnostic ECGs occur in the early emergency/inpatient evaluation window before lab confirmation.

---

## 5. Output Deliverables

1. [ami_ecg_cohort_screening_summary.csv](ami_ecg_cohort_screening_summary.csv): Full summary metrics table.
2. [ami_candidate_events.csv](ami_candidate_events.csv): 17,051 deduplicated events with timestamps, troponin summaries, and ECG counts.
3. [ami_pre_event_ecgs.csv](ami_pre_event_ecgs.csv): 16,501 eligible historical ECG records with `days_before_event` and `prior_ami_before_index`.
4. [troponin_item_mapping.csv](troponin_item_mapping.csv): Item IDs, lab labels, fluid types, and inclusion criteria.
5. [run_screening.py](run_screening.py): Full reproducible Python pipeline.

---

## 6. Clinical Interpretation, Limitations & Feasibility Recommendation

### Limitations
1. **Encounter Timestamp Uncertainty**: ICD diagnoses are recorded per hospital/ED encounter. `admittime` and `intime` serve as proxies for encounter initiation and do not represent the exact minute of plaque rupture or symptom onset.
2. **Troponin Supplementation**: Troponin was present in over 91% of events. However, troponin elevation reflects myocardial injury (which may arise from secondary causes such as sepsis, PE, or demand ischemia) and must not be used alone to redefine AMI.

### Final Recommendation
**The proposed 30-day longitudinal ECG prediction cohort is highly FEASIBLE**. 
With **5,375 unique patients** and **16,501 eligible 12-lead ECG recordings** acquired within 30 days prior to candidate AMI onset (and 4,055 patients without prior AMI history for primary prevention modeling), this cohort provides ample statistical power for training deep learning or statistical risk prediction models.
