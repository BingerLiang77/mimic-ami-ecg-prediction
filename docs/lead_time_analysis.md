# Supplementary Analysis: Minimum Prediction Lead Time & Pre-existing AMI Exclusion

## 1. Study Objective & Background

In longitudinal risk prediction, an index ECG must precede the clinical event by a sufficient time margin ("lead time" / "prediction gap") to represent **prospective risk prediction** rather than **near-event detection** or acute diagnostic evaluation.

In retrospective EHR databases like MIMIC-IV:
1. Inpatient `admittime` records when an inpatient bed is formally assigned, often hours after the patient first presented to the emergency department or clinic.
2. In the initial screening (Analysis A, lead time $\ge 0\text{h}$), ECGs performed at emergency triage or ambulance arrival (before formal admission) were captured in the retrospective window ($[ \text{event\_start\_time} - 30\text{d}, \text{event\_start\_time} )$).
3. This supplementary analysis formally investigates and quantifies lead-time separation, same-encounter diagnostic workup contamination, and pre-existing AMI comorbidity across multiple minimum lead-time thresholds:
   - **0 hours** (Original screening cohort)
   - **6 hours**
   - **24 hours**
   - **48 hours**
   - **168 hours (7 days)**

---

## 2. Key Findings & Sensitivity Summary

Data source: [lead_time_sensitivity_summary.csv](lead_time_sensitivity_summary.csv) and [lead_time_distribution.csv](lead_time_distribution.csv).

### Summary Table Across Lead-Time Thresholds

| Minimum Lead Time | Cohort Definition | Unique Patients | Unique Target Events | Unique ECG Studies | ECG-Event Pairs | Patients with $\ge 2$ ECGs | Patients with Prior AMI | Same-Encounter ECGs | Potential Acute Workup ECGs (%) |
|---|---|---|---|---|---|---|---|---|---|
| **$\ge 0$ hours** | All Eligible ECGs | 5,375 | 6,701 | 15,152 | 16,501 | 2,857 | 1,320 | 7,044 | 8,710 (52.8%) |
| | *Excl. Same Encounter* | 2,735 | 3,319 | 8,786 | 9,454 | 1,485 | 1,049 | 0 | 1,663 (17.6%) |
| **$\ge 6$ hours** | All Eligible ECGs | 2,422 | 2,959 | 8,590 | 9,189 | 1,457 | 1,044 | 1,195 | 1,398 (15.2%) |
| | *Excl. Same Encounter* | 1,910 | 2,333 | 7,470 | 7,990 | 1,218 | 979 | 0 | 199 (2.5%) |
| **$\ge 24$ hours** | All Eligible ECGs | 1,782 | 2,177 | 7,242 | 7,738 | 1,197 | 964 | 27 | 27 (0.3%) |
| | *Excl. Same Encounter* | 1,767 | 2,161 | 7,216 | 7,711 | 1,191 | 962 | 0 | 0 (0.0%) |
| **$\ge 48$ hours** | **All Eligible ECGs** | **1,738** | **2,124** | **7,078** | **7,562** | **1,169** | **948** | **0** | **0 (0.0%)** |
| | *Excl. Same Encounter* | 1,738 | 2,124 | 7,078 | 7,562 | 1,169 | 948 | 0 | 0 (0.0%) |
| **$\ge 7$ days (168h)**| All Eligible ECGs | 1,467 | 1,786 | 5,648 | 5,995 | 964 | 801 | 0 | 0 (0.0%) |
| | *Excl. Same Encounter* | 1,467 | 1,786 | 5,648 | 5,995 | 964 | 801 | 0 | 0 (0.0%) |

---

## 3. Detailed Lead Time Distribution & Acute Workup Clustering

As shown in [lead_time_distribution.csv](lead_time_distribution.csv):

- **0 to <1 hour**: 1,648 ECGs (100% acute presentation / triage)
- **1 to <3 hours**: 3,160 ECGs (100% acute triage / initial ED evaluation)
- **3 to <6 hours**: 2,504 ECGs (100% ED holding / pre-admission telemetry)
- **6 to <12 hours**: 1,117 ECGs (100% acute workup)
- **12 to <24 hours**: 334 ECGs (76.0% acute workup)
- **24 to <48 hours**: 176 ECGs (15.3% acute workup, only 27 same-encounter)
- **48 hours to 30 days**: **7,562 ECGs with exactly 0.0% same-encounter or acute workup contamination!**

### Troponin Timing Relative to Index ECG
Across all 16,501 matched records:
- **12,127 ECGs** were acquired *before* the first troponin blood draw of the target event.
- **2,965 ECGs** were acquired *after* the first troponin draw (in cases where troponin was sampled at earlier outpatient or transfer facilities, or in recurrent admissions).
- **1,329 ECGs** were linked to events without recorded troponin.

---

## 4. Methodological Interpretation & Recommendation

### Sample Size Trajectory
1. **0h to 24h Transition**: Imposing a 24-hour lead time eliminates **8,763 near-event recordings** (53.1% of the original pool), almost all of which were acute triage ECGs acquired during the index presentation.
2. **24h to 48h Transition**: Between 24 hours and 48 hours, the sample drop is minimal (from 7,242 to 7,078 unique ECGs, only $-2.3\%$). At 48 hours, **100% of same-encounter ECGs are eliminated**.
3. **48h to 7d Transition**: Between 48 hours and 7 days, 74.7% of the cohort remains intact (5,648 unique ECGs across 1,467 patients).

### Most Defensible Cohort Definition for Model Development

> [!IMPORTANT]
> **Recommended Primary Cohort Definition**:
> **Minimum Lead Time $\ge 48$ Hours (Lookback Window: 2 to 30 Days)**
> 
> **Rationale**:
> 1. **Complete Immunity to Acute Presentation Contamination**: At $\ge 48$ hours, there are **0** same-admission ECGs and **0** same-ED stay ECGs. Every index ECG is definitively separated from the index acute presentation.
> 2. **Substantial Sample Power**: Yields **7,078 unique 12-lead ECG recordings** across **1,738 unique AMI patients** (with 1,169 patients having $\ge 2$ ECGs for longitudinal trajectory modeling).
> 3. **Clean Baseline Stratification**: Contains 790 patients with primary incident AMI (no prior AMI history) and 948 patients with secondary recurrent AMI risk, allowing robust subgroup and primary prevention modeling.
> 4. **Secondary Sensitivity Cohorts**:
>    - **$\ge 24$ hours**: Can serve as a more permissive secondary cohort (7,242 ECGs, 1,782 patients).
>    - **$\ge 7$ days**: Can serve as a conservative outpatient/non-acute benchmark (5,648 ECGs, 1,467 patients).

---

## 5. Output Deliverables

All supplementary outputs are preserved alongside original screening files in `<WORKSPACE_ROOT>/ami_ecg_screening/`:

- [lead_time_sensitivity_summary.csv](lead_time_sensitivity_summary.csv): Full breakdown across all 5 thresholds (both overall and excluding same-encounter).
- [index_ecg_ami_timing_flags.csv](index_ecg_ami_timing_flags.csv): Event-ECG pair level flags (`same_target_hadm`, `same_target_ed_stay`, `ecg_before_first_troponin`, `ecg_after_first_troponin`, `potential_acute_ami_workup`, `lead_time_hours`).
- [lead_time_distribution.csv](lead_time_distribution.csv): Granular binned frequency and contamination distribution.
- [run_lead_time_analysis.py](run_lead_time_analysis.py): Reproducible standalone execution script.
