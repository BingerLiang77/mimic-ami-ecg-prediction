# MIMIC-IV-ECG Pre-Event Acute Myocardial Infarction (AMI) Prediction

Reproducible cohort construction, encounter-contamination validation, leakage-free patient-level splitting, 1:10 frequency-matched negative sampling, and WFDB asset audit codebase for predicting **future Acute Myocardial Infarction (AMI) occurring 48 hours to 30 days after an index 12-lead ECG**.

> [!IMPORTANT]
> **Data Privacy & Non-Redistribution Notice**  
> This repository contains **code, methodology documentation, aggregate summary statistics, and SHA-256 integrity checksums only**. It contains **no** MIMIC patient-level records, patient/ECG identifiers, timestamps, clinical measurements, or raw/processed ECG waveforms. Source clinical tables and ECG waveforms require credentialed access via PhysioNet under the applicable Data Use Agreements.

---

## 1. Research Objective

Predict short-term future AMI occurring within `[48 hours, 30 days]` (`48.0` to `720.0` hours) following an index 12-lead ECG (`1` index ECG per unique patient), while:
- Enforcing a strict **48-hour minimum lead-time buffer** to prevent acute triage or ongoing-AMI diagnostic contamination.
- Validating index-ECG own-encounter diagnoses across inpatient and Emergency Department (ED) stays.
- Retaining clinically realistic baseline cardiovascular comorbidities (`CAD`, `HTN`, `DM`, `HF`, `AFib`, and documented `prior_ami` from completed pre-index encounters only) without artificial comorbidity matching.

---

## 2. Credentialed Data Sources

All source datasets remain strictly local under credentialed PhysioNet access:
- **MIMIC-IV v2.2** (`hosp` and `ed` modules: `admissions`, `diagnoses_icd`, `d_icd_diagnoses`, `labevents`, `d_labitems`, `patients`, `transfers`, `edstays`, `diagnosis`)
- **MIMIC-IV-ECG v1.0** (`800,035` 12-lead 10-second `500 Hz` WFDB recordings across `161,352` unique patients, plus `record_list.csv`, `machine_measurements.csv`, and `waveform_note_links.csv`)
- **MIMIC-IV-ECG Diagnostic Label Extension** (`mimic-iv-ecg-ext-icd-diagnostic-labels/records_w_diag_icd10.csv`)

---

## 3. Frozen Cohort Sizes & Split Strategy

Patient-level partitioning into **Train (70%)**, **Validation (15%)**, and **Test (15%)** was executed **before** negative sampling so that all splits are strictly disjoint at the patient and ECG levels (`0` overlapping patients across Train, Validation, and Test).

| Cohort / Split | Total Patients | Positive (`Y = 1`) | Negative (`Y = 0`) | Positive Prevalence | Notes |
|---|---:|---:|---:|---:|---|
| **Frozen Rule 2B Positive Pool** | 1,738 | 1,738 | 0 | 100.00% | Tier 1 (`450`), Tier 2A (`160`), Tier 2B (`317`), Tier 2C (`136`), Tier 3 (`253`; Extended = `1,316`), Exclusions (`422`) |
| **Primary Operational Positive Cohort** | 1,063 | 1,063 | 0 | 100.00% | Tiers `1 + 2A + 2B + 2C` (`1` index ECG per patient) |
| **Frozen Negative Candidate Pool** | 91,361 | 0 | 91,361 | 0.00% | `sustained_negative_90d` (`83,484`), `death_day31_90` (`7,598`), `delayed_ami_31_90d` (`279`) |
| **Sampled Negative Cohort (1:10)** | 10,630 | 0 | 10,630 | 0.00% | Exact `age_group × sex` constrained frequency match within each split |
| **Combined 1:10 Study Dataset** | **11,693** | **1,063** | **10,630** | **9.09%** | Disjoint union of Train + Validation + Sampled Test |
| **Train Split (1:10)** | 8,184 | 744 | 7,440 | 9.09% | 70% patient-level pre-split partition |
| **Validation Split (1:10)** | 1,749 | 159 | 1,590 | 9.09% | 15% patient-level pre-split partition |
| **Sampled Test Split (1:10)** | 1,760 | 160 | 1,600 | 9.09% | 15% held-out split — **1:10 matched evaluation view** |
| **Natural-Prevalence Test Cohort** | **13,863** | **160** | **13,703** | **1.154%** | 15% held-out split — **real-world prevalence evaluation view** |

> [!NOTE]
> **Relationship Between Sampled Test and Natural-Prevalence Test**  
> `Sampled Test (1,760)` and `Natural-Prevalence Test (13,863)` are **two evaluation views of the exact same held-out 15% patient split**, **not** independent test populations. Both contain the identical `160` held-out positive cases; `Sampled Test` evaluates against the `1,600` age/sex-matched test negatives (`1:10`), whereas `Natural-Prevalence Test` evaluates against all `13,703` un-downsampled eligible test negatives (`1.154%` positive prevalence) for real-world calibration, PPV/NPV, and AUPRC assessment.

---

## 4. Current Project Status

- **Completed:**
  - Candidate AMI episode extraction, ED/inpatient deduplication, and troponin anchor validation (`scripts/run_screening.py`, `scripts/run_lead_time_analysis.py`, `scripts/run_cohort_validation.py`).
  - Index-ECG own-encounter AMI contamination audit and linkage correction (`scripts/run_index_encounter_validation.py`, `scripts/run_corrected_encounter_validation.py`).
  - Formal cohort freeze (`N = 1,063` primary positives; `N = 91,361` negative candidate pool) and pre-split `1:10` stratified sampling (`scripts/sample_and_split_cohort.py`).
  - Read-only raw WFDB asset and cohort-to-waveform linkage audit confirming **100.00% (`23,796 / 23,796`)** local WFDB `.hea` + `.dat` availability across `Train ∪ Validation ∪ Natural-Prevalence Test` (`scripts/audit_ecg_assets.py`, `docs/existing_ecg_asset_audit.md`).
- **Pending (Not Yet Implemented):**
  - Split-isolated WFDB waveform extraction, signal-level quality-control manifest generation, and tensor serialization.
  - Predictive model training, calibration, and held-out evaluation.

---

## 5. Repository Structure & Local Checksum Verification

```text
mimic-ami-ecg-github/
├── README.md
├── .gitignore
├── scripts/
│   ├── run_screening.py
│   ├── run_lead_time_analysis.py
│   ├── run_cohort_validation.py
│   ├── run_index_encounter_validation.py
│   ├── run_corrected_encounter_validation.py
│   ├── sample_and_split_cohort.py
│   └── audit_ecg_assets.py
├── docs/
│   ├── screening_methodology.md
│   ├── lead_time_analysis.md
│   ├── cohort_validation_report.md
│   ├── index_ecg_ami_encounter_validation_report.md
│   ├── corrected_encounter_validation_report.md
│   ├── sampling_report.md
│   └── existing_ecg_asset_audit.md
└── manifests/
    ├── frozen_file_checksums.sha256
    ├── cohort_summary.csv
    ├── positive_freeze_metadata.json
    ├── sampling_config.json
    ├── sampling_summary.csv
    ├── negative_candidate_summary.csv
    ├── negative_exclusion_summary.csv
    └── troponin_item_mapping.csv
```

To verify that local frozen cohort CSVs in your local `ami_ecg_screening/` workspace match the authoritative frozen study cohorts bit-for-bit:

```bash
cd /path/to/ami_ecg_screening
shasum -a 256 -c /path/to/mimic-ami-ecg-github/manifests/frozen_file_checksums.sha256
```

Configure `MIMIC_DATA_DIR` and `AMI_PROJECT_DIR` environment variables when running scripts locally against your credentialed MIMIC directory.
