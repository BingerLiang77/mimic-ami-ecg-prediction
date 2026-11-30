# Existing ECG Data Asset & Waveform Linkage Audit

**Project Root:** `<WORKSPACE_ROOT>/ami_ecg_screening/`  
**Audit Date:** 2026-11-30  
**Inspection Mode:** Strictly read-only (no cohorts rebuilt, no waveforms modified or extracted, no patient or ECG identifiers disclosed)

---

## Executive Answers to the Six Audit Questions

1. **Where are the raw ECG files?**  
   All raw WFDB 12-lead ECG files reside locally at `<WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg/files/`, organized in a 4-level hierarchy (`files/p<4-digit-prefix>/p<subject_id>/s<study_id>/<study_id>.hea` and `<study_id>.dat`). The complete MIMIC-IV-ECG v1.0 release is intact on disk (`800,035` `.hea` files and `800,035` `.dat` files across `161,352` patient directories and `1,000` prefix folders, with `0` zero-byte files).

2. **Which metadata files are available?**  
   Five official ECG metadata/index resources are available locally:
   - `<WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg/record_list.csv` (`800,035` rows; maps `study_id` and `subject_id` to relative WFDB `path` and `ecg_time`)
   - `<WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg/machine_measurements.csv` (`800,035` rows, 33 columns; machine intervals, axes, bandwidth/filtering, and `report_0`–`report_17`) plus `machine_measurements_data_dictionary.csv`
   - `<WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg/waveform_note_links.csv` (`609,272` rows covering `609,265` unique studies)
   - `<WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg/RECORDS` and `SHA256SUMS.txt` (plus `1,000` per-prefix `RECORDS` files)
   - `<WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg-ext-icd-diagnostic-labels/records_w_diag_icd10.csv` (`800,035` rows, 23 columns; companion ED/inpatient encounter and ICD-10 diagnostic linkage table)

3. **Can the frozen cohort ECG identifiers be linked to raw waveform files?**  
   **Yes, unambiguously (1-to-1).** Every cohort manifest stores `index_study_id`, which maps 1-to-1 to `study_id` in `record_list.csv` with `100.00%` `subject_id` concordance and `0` duplicate or ambiguous matches, resolving directly to an existing `<path>.hea` and `<path>.dat` file pair on disk.

4. **What percentage of the required cohort ECGs can be retrieved?**  
   **100.00%** across every cohort and split:
   - **Primary Positive Cohort:** `1,063 / 1,063` (`100.00%`)
   - **Sampled Negative Cohort (1:10):** `10,630 / 10,630` (`100.00%`)
   - **Combined 1:10 Dataset (Train + Validation + Test):** `11,693 / 11,693` (`100.00%`)
   - **Natural-Prevalence Test Cohort:** `13,863 / 13,863` (`100.00%`)
   - **Total Unique Required Study ECGs (Train ∪ Validation ∪ Natural-Prevalence Test):** `23,796 / 23,796` (`100.00%`)
   - **Full Frozen Source Pools:** `1,738 / 1,738` (`100.00%`) Rule 2B positives and `91,361 / 91,361` (`100.00%`) negative candidates

5. **Are there already processed ECG files we can reuse?**  
   **No.** There are **zero** waveform-derived tensor files (`.npy`, `.npz`, `.h5`, `.hdf5`, `.pt`, `.parquet`, `.zarr`) in `mimic_data/` or `ami_ecg_screening/`. Unrelated `.npy` files in a sibling project (`edb_ischemia_project/`) come from the European ST-T Database, and a scalar morphology CSV in another sibling folder (`longitudinal_ecg_model/outputs/features/ecg_features.csv`, `7,435` studies) contains only hand-crafted scalar summary features covering `0.99%` (`116 / 11,693`) of the 1:10 cohort rather than waveform signals.

6. **What is the next missing step?**  
   Build a dedicated, split-preserving **ECG waveform extraction, signal-QC, and tensor storage pipeline** for the `23,796` unique required index ECGs (`8,184` Train + `1,749` Validation + `13,863` Natural-Prevalence Test, which encompasses all `1,760` 1:10 Test ECGs):
   - Generate a master waveform path index joining cohort manifests to `record_list.csv:path`.
   - Decode the raw 16-bit WFDB signals (`12` leads, `500 Hz`, `5,000` samples, `200.0/mV` ADC gain) into calibrated millivolt (`mV`) float arrays, standardizing lead order (noting MIMIC-IV-ECG's native WFDB order places `aVF` before `aVL`).
   - Run read-time waveform quality control (`NaN` / ADC rail / flat-lead / noise flags) logged in a companion QC manifest without altering frozen cohort definitions.
   - Package waveforms into fast, split-isolated storage (e.g., HDF5 or memory-mapped `.npy` / `.npz` shards) ready for model training and evaluation.

---

## 1. Cohort Manifests Inspection

All six target cohort manifests (plus the standalone `positive_cohort_primary.csv` and `sampled_negative_cohort.csv` tables in `sampled_cohort_1_10/`) are present and verified.

### 1.1 File Inventory & Identifier Mapping

| Manifest File (Relative to Project Root) | Rows (Patients) | Columns | Patient ID | ECG ID | Timestamp & Temporal Anchor Columns |
|---|---:|---:|---|---|---|
| `frozen_rule2b_positive_cohort/positive_cohort_manifest.csv` | 1,738 (1,063 primary) | 20 | `subject_id` | `index_study_id` | `index_ecg_time`, `target_event_time`, `lead_time_hours` |
| `frozen_negative_candidate_cohort/negative_candidate_pool.csv` | 91,361 | 27 | `subject_id` | `index_study_id` | `index_ecg_time`, `index_ecg_year`, `anchor_year_group`, `subsequent_activity_end_time`, `subsequent_activity_days`, `delayed_ami_event_time`, `time_to_delayed_ami_days`, `time_to_death_days`, `prior_lookback_days` |
| `sampled_cohort_1_10/train_cohort.csv` | 8,184 (744 pos / 7,440 neg) | 28 | `subject_id` | `index_study_id` | `index_ecg_time`, `index_ecg_year`, `anchor_year_group`, `lead_time_hours`, `time_to_delayed_ami_days`, `time_to_death_days`, `subsequent_activity_days`, `prior_lookback_days` |
| `sampled_cohort_1_10/validation_cohort.csv` | 1,749 (159 pos / 1,590 neg) | 28 | `subject_id` | `index_study_id` | Same 28-column standardized schema as `train_cohort.csv` |
| `sampled_cohort_1_10/test_cohort.csv` | 1,760 (160 pos / 1,600 neg) | 28 | `subject_id` | `index_study_id` | Same 28-column standardized schema as `train_cohort.csv` |
| `sampled_cohort_1_10/natural_prevalence_test_cohort.csv` | 13,863 (160 pos / 13,703 neg) | 28 | `subject_id` | `index_study_id` | Same 28-column standardized schema as `train_cohort.csv` |

### 1.2 Exact Column Schemas

- **`frozen_rule2b_positive_cohort/positive_cohort_manifest.csv` (20 columns):**  
  `subject_id`, `index_study_id`, `index_ecg_time`, `target_event_id`, `target_event_time`, `lead_time_hours`, `prior_ami_flag`, `encounter_linkage_status`, `linked_hadm_id`, `linked_stay_id`, `encounter_ami_status`, `encounter_ami_primary`, `encounter_ami_secondary`, `final_tier`, `in_strict_subgroup`, `in_primary_operational_cohort`, `in_confirmed_no_ami_subgroup`, `in_extended_sensitivity_cohort_1316`, `in_metadata_resolved_variant_1317`, `exclusion_reason`

- **`frozen_negative_candidate_cohort/negative_candidate_pool.csv` (27 columns):**  
  `subject_id`, `index_study_id`, `index_ecg_time`, `index_ecg_year`, `anchor_year_group`, `care_setting`, `matched_hadm_id`, `matched_stay_id`, `gender`, `age_at_ecg`, `subsequent_activity_end_time`, `subsequent_activity_days`, `has_subsequent_activity_90d`, `outcome_subgroup`, `delayed_ami_event_id`, `delayed_ami_event_time`, `time_to_delayed_ami_days`, `time_to_death_days`, `prior_lookback_days`, `historical_ecg_count_12m`, `comorbidity_cad`, `comorbidity_hypertension`, `comorbidity_diabetes`, `comorbidity_heart_failure`, `comorbidity_atrial_fibrillation`, `comorbidity_prior_ami`, `eligible_for_negative_pool`

- **`sampled_cohort_1_10/{train,validation,test,natural_prevalence_test}_cohort.csv` (28 columns):**  
  `subject_id`, `index_study_id`, `index_ecg_time`, `index_ecg_year`, `anchor_year_group`, `care_setting`, `matched_hadm_id`, `matched_stay_id`, `gender`, `age_at_ecg`, `age_group`, `outcome_label`, `outcome_subgroup`, `lead_time_hours`, `time_to_delayed_ami_days`, `time_to_death_days`, `subsequent_activity_days`, `has_subsequent_activity_90d`, `prior_lookback_days`, `historical_ecg_count_12m`, `comorbidity_cad`, `comorbidity_hypertension`, `comorbidity_diabetes`, `comorbidity_heart_failure`, `comorbidity_atrial_fibrillation`, `comorbidity_prior_ami`, `target_event_id`, `split_partition`

---

## 2. Raw ECG Data Directory, Metadata, and Derived Assets

### 2.1 Root Directory & WFDB Hierarchy

- **Primary ECG Root:** `<WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg/`
- **Companion Extension Root:** `<WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg-ext-icd-diagnostic-labels/`
- **Directory Structure:**
  ```text
  <WORKSPACE_ROOT>/mimic_data/mimic-iv-ecg/
  ├── LICENSE.txt
  ├── RECORDS                                  (1,000 prefix directory entries)
  ├── SHA256SUMS.txt
  ├── record_list.csv                          (800,035 records)
  ├── machine_measurements.csv                 (800,035 records, 33 columns)
  ├── machine_measurements_data_dictionary.csv (16 column definitions)
  ├── waveform_note_links.csv                  (609,272 rows; 609,265 unique studies)
  └── files/
      ├── p1000/
      │   ├── RECORDS
      │   └── p<subject_id>/
      │       └── s<study_id>/
      │           ├── <study_id>.hea           (WFDB ASCII header)
      │           └── <study_id>.dat           (WFDB Format 16 binary signal, 120,000 bytes)
      ├── ...
      └── p1999/
  ```

### 2.2 Full-Tree File Counts & Signal Format Audit

A full directory scan across all `1,000` prefix directories (`p1000`–`p1999`) confirmed:
- **Prefix group directories (`pXXXX`):** `1,000`
- **Patient directories (`p<subject_id>`):** `161,352`
- **Study directories (`s<study_id>`):** `800,035`
- **WFDB `.hea` header files:** `800,035` (`0` empty/zero-byte files)
- **WFDB `.dat` signal files:** `800,035` (`0` empty/zero-byte files; `800,035 / 800,035` are exactly `120,000` bytes)
- **Valid paired `.hea` + `.dat` records on disk:** `800,035 / 800,035` (`100.00%`)
- **Other files inside `files/`:** `1,000` per-prefix `RECORDS` files (`0` `.npy`, `.npz`, `.h5`, `.hdf5`, `.pt`, or `.parquet` files)

Header inspection across all `23,796` unique required study ECGs (`Train` ∪ `Validation` ∪ `Natural-Prevalence Test`) confirmed `100.00%` uniform recording specifications:
- **Channels & Sampling:** `12` leads, `500 Hz`, `5,000` samples (`10.0` seconds)
- **Binary Encoding & Gain:** WFDB Format `16` (16-bit signed integer), `200.0(0)/mV` across all 12 leads
- **Native WFDB Lead Order:** `I, II, III, aVR, aVF, aVL, V1, V2, V3, V4, V5, V6` (note `aVF` precedes `aVL` in raw MIMIC-IV-ECG headers)

### 2.3 Search for Existing Waveform-Derived Files

A workspace-wide scan for `.npy`, `.npz`, `.h5`, `.hdf5`, `.pt`, `.pth`, `.parquet`, and `.zarr` files found:
- **`mimic_data/` and `ami_ecg_screening/`:** `0` waveform-derived files.
- **Sibling workspace folders:**
  - `edb_ischemia_project/dataset/`: Contains `.npy` arrays belonging to the external European ST-T Database (not MIMIC-IV-ECG).
  - `longitudinal_ecg_model/outputs/`: Contains model prediction vectors (`outputs/full/preds/*.npy`), pickled tabular feature matrices (`outputs/matrices/*.pkl`), and a scalar feature CSV (`outputs/features/ecg_features.csv`, `7,435` unique studies). Only `116 / 11,693` (`0.99%`) of the 1:10 cohort (`11` positives, `105` negatives) appear in that pilot scalar table, and no waveform arrays were saved.

---

## 3. Cohort-to-Waveform Linkage & Exclusivity Verification

### 3.1 Positive vs. Negative Linkage Rates

Every cohort record was matched via `index_study_id` against `record_list.csv`, `machine_measurements.csv`, `records_w_diag_icd10.csv`, `waveform_note_links.csv`, and physical `<path>.hea` + `<path>.dat` files on disk:

| Cohort / Split Subgroup | Total Patients / ECGs | `record_list.csv` Match | `machine_measurements` Match | `subject_id` Match | Physical `.hea` + `.dat` (>0 B) | Retrieval Rate |
|---|---:|---:|---:|---:|---:|---:|
| **Frozen Rule 2B Positive Pool (All)** | 1,738 | 1,738 | 1,738 | 1,738 | 1,738 | **100.00%** |
| **Primary Operational Positive Cohort** | 1,063 | 1,063 | 1,063 | 1,063 | 1,063 | **100.00%** |
| **Frozen Negative Candidate Pool** | 91,361 | 91,361 | 91,361 | 91,361 | 91,361 | **100.00%** |
| **Sampled Negative Cohort (1:10)** | 10,630 | 10,630 | 10,630 | 10,630 | 10,630 | **100.00%** |
| **Train Split — Positive** | 744 | 744 | 744 | 744 | 744 | **100.00%** |
| **Train Split — Negative** | 7,440 | 7,440 | 7,440 | 7,440 | 7,440 | **100.00%** |
| **Validation Split — Positive** | 159 | 159 | 159 | 159 | 159 | **100.00%** |
| **Validation Split — Negative** | 1,590 | 1,590 | 1,590 | 1,590 | 1,590 | **100.00%** |
| **Test Split (1:10) — Positive** | 160 | 160 | 160 | 160 | 160 | **100.00%** |
| **Test Split (1:10) — Negative** | 1,600 | 1,600 | 1,600 | 1,600 | 1,600 | **100.00%** |
| **Natural-Prevalence Test — Positive** | 160 | 160 | 160 | 160 | 160 | **100.00%** |
| **Natural-Prevalence Test — Negative** | 13,703 | 13,703 | 13,703 | 13,703 | 13,703 | **100.00%** |
| **Unique Required ECGs (Train ∪ Val ∪ NatTest)** | **23,796** | **23,796** | **23,796** | **23,796** | **23,796** | **100.00%** |

*(Note: `records_w_diag_icd10.csv` also matched `100.00%` of records across all cohorts; `waveform_note_links.csv` linked `90.69%` of primary positives and `75.27%` of sampled negatives, which is expected because MIMIC-IV-ECG only includes note links for the subset of ECGs with archived text reports.)*

### 3.2 Missing or Ambiguous Matches Audit

- **Missing metadata matches:** `0`
- **Duplicate or ambiguous `study_id` matches in `record_list.csv` or `machine_measurements.csv`:** `0`
- **`subject_id` mismatches between cohort manifests and ECG metadata:** `0`
- **Missing, orphaned (`.hea`-only or `.dat`-only), or truncated WFDB files:** `0`
- **Metadata timestamp provenance note:** Across all `91,361` negative candidates, `index_ecg_time` matches `record_list.csv:ecg_time` (`100.00%`). Across the `1,063` primary positives, `1,063 / 1,063` (`100.00%`) match `machine_measurements.csv:ecg_time`, while `3` validation-split positive studies reflect MIMIC-IV-ECG v1.0's known upstream date-shift discrepancy between `record_list.csv` and `machine_measurements.csv` (`17,850 / 800,035` studies globally share identical `(subject_id, study_id)` and time-of-day `HH:MM:SS` while differing by integer days between the two upstream tables). Because waveform file resolution keys directly on `(subject_id, index_study_id)` $\to$ `record_list.csv:path`, physical waveform linkage is `100.00%` exact and unambiguous.

### 3.3 Split Mutual Exclusivity & Cohort Integrity Checks

| Exclusivity / Integrity Assertion | Patient (`subject_id`) Overlap | ECG (`index_study_id`) Overlap | Status |
|---|---:|---:|---|
| `Train` ∩ `Validation` | 0 | 0 | **PASSED** |
| `Train` ∩ `Test (1:10)` | 0 | 0 | **PASSED** |
| `Validation` ∩ `Test (1:10)` | 0 | 0 | **PASSED** |
| `Train` ∩ `Natural-Prevalence Test` | 0 | 0 | **PASSED** |
| `Validation` ∩ `Natural-Prevalence Test` | 0 | 0 | **PASSED** |
| `Primary Positive (1,063)` ∩ `Sampled Negative (10,630)` | 0 | 0 | **PASSED** |
| `Frozen Positive (1,738)` ∩ `Frozen Negative Pool (91,361)` | 0 | 0 | **PASSED** |
| `Test (1:10)` ⊂ `Natural-Prevalence Test` | 1,760 / 1,760 exact subset | 1,760 / 1,760 exact subset | **PASSED** |
| `Train` ∪ `Validation` ∪ `Test (1:10)` == `Combined 1:10` | 11,693 unique patients | 11,693 unique ECGs | **PASSED** |

---

## 4. Recommended Next Step (Waveform Library Construction)

Because `100.00%` of raw WFDB files are locally available and verified on disk, yet no preprocessed waveform library exists for this cohort, the next step is to **construct the frozen cohort ECG waveform library** covering the `23,796` unique required index ECGs (`8,184` Train, `1,749` Validation, `13,863` Natural-Prevalence Test, with `Test 1:10` indexed directly as a `1,760`-record view or split subset):

1. **Master Waveform Manifest:** Create a read-only lookup table mapping `subject_id`, `index_study_id`, `split_partition`, `in_1_10_cohort`, `in_natural_prevalence_test`, `outcome_label`, and `wfdb_rel_path`.
2. **WFDB Signal Extraction & Standardization:** Read `<study_id>.hea` and `<study_id>.dat`, scale 16-bit integers by `200.0/mV` into float32 millivolts (`(12, 5000)` at `500 Hz`), and reorder leads to standard clinical order (`I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`) if required by downstream models.
3. **Signal-Level Quality Control Audit:** Record per-ECG signal QC metrics (`NaN`/missing-value count, flat-line leads, extreme amplitude artifacts) in a companion QC table before applying any filtering or imputation.
4. **Split-Isolated Serialization:** Save split-separated waveform containers (e.g., HDF5 or `.npy` memory-mapped files) with SHA-256 checksums so downstream training and natural-prevalence evaluation never touch raw `800,035`-file directory traversal.
