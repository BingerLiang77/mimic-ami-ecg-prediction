# Waveform Preprocessing Freeze Record (`waveform_preprocessed_v1`)

**Dataset Version:** `waveform_preprocessed_v1` (**FROZEN — DO NOT OVERWRITE**)  
**Freeze Date:** `2026-11-30`  
**Checksum Manifest:** `manifests/SHA256SUMS.txt`

---

## 1. Frozen Signal Preprocessing Rules

1. **Long-Gap Exclusion (`>100` Samples / `>200 ms`):**  
   Any ECG containing a contiguous `NaN` run strictly longer than `100` samples (`>200 ms` at `500 Hz`) on any of the 12 canonical leads is excluded (`67` ECGs excluded out of `23,796`).
2. **Internal Short-Gap Linear Interpolation (`1–100` Samples / `2–200 ms`):**  
   Across the `189` remaining `NaN`-containing ECGs, every internal contiguous `NaN` segment (`1,451` segments) is linearly interpolated independently within its own lead across finite flanking samples.
3. **Boundary Clamping (`t = 0` or `t = 4999`, `<=100` Samples):**  
   Short contiguous `NaN` runs touching recording start (`14` segments, `2–180 ms`) or recording end (`2` segments, `58–86 ms`) are filled via nearest-valid-sample constant clamping (`16` boundary segments total), avoiding extrapolation artifacts.
4. **Physical Calibration & Zero Pre-Baked Normalization:**  
   Signals are stored in calibrated physical millivolts (`mV`, `float32`, `500 Hz`, `5,000` samples = `10.0 s`) in canonical lead order `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`. Every originally finite sample is preserved **100% bit-for-bit identical**. No bandpass filtering, resampling, per-lead z-score normalization, or global scaling is baked into the frozen HDF5 files.
5. **Split & Dual Test-View Preservation:**  
   Patient-level splits (`train.h5`, `validation.h5`, `natural_test.h5`) remain strictly disjoint (`0` patient or study overlap). The `1:10` sampled test evaluation cohort (`1,756` records) is retained as an exact boolean index (`in_1_10_sampled_cohort == 1`) inside `natural_test.h5` (`13,820` records) rather than duplicated on disk.

---

## 2. Final Record Counts by Split and Label

| Split / Evaluation View | Raw Input (`Pos` / `Neg`) | Excluded `>100` Samp (`Pos` / `Neg`) | **Retained Total** | **Positive (`Y = 1`)** | **Negative (`Y = 0`)** | **Positive Prevalence** | Untouched (`0 NaN`) | Interpolated (`Pos` / `Neg`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Train (`train.h5`)** | 8,184 (`744` / `7,440`) | 21 (`6` / `15`) | **8,163** | **738** | **7,425** | **9.041%** | 8,089 | 74 (`3` / `71`) |
| **Validation (`validation.h5`)** | 1,749 (`159` / `1,590`) | 3 (`1` / `2`) | **1,746** | **158** | **1,588** | **9.049%** | 1,737 | 9 (`1` / `8`) |
| **Sampled Test 1:10 View** *(in `natural_test.h5`)* | 1,760 (`160` / `1,600`) | 4 (`0` / `4`) | **1,756** | **160** | **1,596** | **9.112%** | 1,740 | 16 (`1` / `15`) |
| **Natural-Prevalence Test (`natural_test.h5`)** | 13,863 (`160` / `13,703`) | 43 (`0` / `43`) | **13,820** | **160** | **13,660** | **1.158%** | 13,714 | 106 (`1` / `105`) |
| **Combined 1:10 Dataset** (`Train + Val + Test 1:10`) | 11,693 (`1,063` / `10,630`) | 28 (`7` / `21`) | **11,665** | **1,056** | **10,609** | **9.053%** | 11,566 | 99 (`5` / `94`) |
| **Full Frozen Dataset (`waveform_preprocessed_v1`)** | **23,796** (`1,063` / `22,733`) | **67** (`7` / `60`) | **23,729** | **1,056** | **22,673** | **4.450%** | **23,540** | **189** (`5` / `184`) |

---

## 3. HDF5 & Metadata Schema (`waveform_preprocessed_v1`)

### HDF5 Files (`train.h5`, `validation.h5`, `natural_test.h5`)
- `waveforms`: `float32`, shape `(N, 12, 5000)`, physical `mV` (`0` `NaN`, `0` `Inf`), chunked `(64, 12, 5000)` with byte-shuffle + `gzip`
- `labels`: `int8`, shape `(N,)` (`1` = future AMI in 48h–30d; `0` = negative control)
- `study_ids`: UTF-8 string, shape `(N,)`
- `in_1_10_sampled_cohort`: `int8`, shape `(N,)` (`1` = included in `1:10` case-control view; `0` = natural-prevalence test-only negative)
- `was_interpolated`: `int8`, shape `(N,)` (`1` = short `<=100`-sample `NaN` run linearly interpolated; `0` = untouched)
- `lead_names`: UTF-8 string, shape `(12,)` (`I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`)
- `fs`: `int64` scalar `500`

### Minimized Package Metadata (`preprocessed_metadata.parquet`, `23,729` rows)
`study_id`, `split_partition`, `h5_file`, `h5_index`, `in_1_10_sampled_cohort`, `in_natural_prevalence_test`, `cohort_class`, `outcome_label`, `outcome_subgroup`, `positive_tier`, `preprocessing_action`, `was_interpolated`, `interpolated_samples_total`, `interpolated_segments_total`, `n_leads`, `fs_hz`, `n_samples_per_lead`, `canonical_lead_order`, `units`.

---

## 4. Authoritative Package Checksums (`manifests/SHA256SUMS.txt`)

| File | Size (MB) | SHA-256 |
|---|---:|---|
| `train.h5` | 704.27 | `9b51c7236a408e6e9f869922dee949755101c4a2dc05de572e28c5d592080a94` |
| `validation.h5` | 150.12 | `efb8876c78c27002d08891a384c6d8c950d2c1a2da96b4745b126710f25160c3` |
| `natural_test.h5` | 1,136.68 | `54fe3dfc249b53be2d8d10b2aa4d2ac7ba0f4a9109ff7798a4ddd1454dc15ae9` |
| `preprocessed_metadata.parquet` | 0.32 | `7ac348953803426df1b3987f629bcb007e9b6e782ca2265871730d65d561c8b9` |
| `preprocessing_qc_manifest.csv` | 3.13 | `9c5f623b5508e5d331824cfb4735210a6ffc0f707232b6f54fc2cb138a186216` |
| `excluded_67_ecgs.csv` | 0.01 | `2643e7683e428c40f4178ed989297df350083ddef2d7690e3a6977bbf3a87e32` |
| `preprocessing_qc_report.md` | 0.01 | `5ec60d8e3a6fac90c34befd434198bc4891e75aebb527b3f26ca06751f33d726` |
| `freeze_metadata.json` | 0.00 | `cfdc4fb2b02c5877986bc517912dcae130e10451e84ffd0610edcc5771c3c064` |
