#!/usr/bin/env python3
"""
Supplementary Analysis: Minimum Prediction Lead Time and Pre-existing AMI Exclusion
Reuses existing screening outputs without re-running full MIMIC extraction.
Implements Sections 1-6 of Supplementary Task Specification.
"""

import os
import sys
import csv
import gzip
from datetime import datetime, timedelta
from collections import defaultdict

BASE_DIR = os.environ.get("MIMIC_DATA_DIR", "./mimic_data")
SCREENING_DIR = os.environ.get("AMI_PROJECT_DIR", ".")

def parse_time(ts_str):
    if not ts_str:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(ts_str, fmt)
        except ValueError:
            pass
    return None

def format_time(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S") if dt else ""

def log(msg):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)

def main():
    log("Starting Supplementary Task: Minimum Prediction Lead Time & Pre-existing AMI Exclusion...")
    
    # 1. Load admissions for same-encounter checks
    log("Loading admissions metadata...")
    admissions = {}
    with gzip.open(os.path.join(BASE_DIR, "admissions.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            admissions[r["hadm_id"]] = {
                "hadm_id": r["hadm_id"],
                "admittime": parse_time(r["admittime"]),
                "dischtime": parse_time(r["dischtime"]),
                "edregtime": parse_time(r["edregtime"]),
                "edouttime": parse_time(r["edouttime"])
            }
            
    # 2. Load edstays metadata
    log("Loading edstays metadata...")
    edstays_by_stay = {}
    edstays_by_hadm = defaultdict(list)
    with gzip.open(os.path.join(BASE_DIR, "edstays.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rec = {
                "stay_id": r["stay_id"],
                "hadm_id": r["hadm_id"],
                "intime": parse_time(r["intime"]),
                "outtime": parse_time(r["outtime"])
            }
            edstays_by_stay[r["stay_id"]] = rec
            if r["hadm_id"]:
                edstays_by_hadm[r["hadm_id"]].append(rec)
                
    # 3. Load candidate AMI events
    log("Loading ami_candidate_events.csv...")
    events = {}
    events_path = os.path.join(SCREENING_DIR, "ami_candidate_events.csv")
    with open(events_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            events[r["event_id"]] = {
                "event_id": r["event_id"],
                "subject_id": r["subject_id"],
                "event_source": r["event_source"],
                "hadm_id": r["hadm_id"],
                "stay_id": r["stay_id"],
                "event_start_time": parse_time(r["event_start_time"]),
                "event_end_time": parse_time(r["event_end_time"]),
                "inpatient_admittime": parse_time(r["inpatient_admittime"]),
                "ed_intime": parse_time(r["ed_intime"]),
                "troponin_available": int(r["troponin_available"]) if r["troponin_available"] else 0,
                "earliest_troponin_charttime": parse_time(r["earliest_troponin_charttime"]),
                "earliest_troponin_storetime": parse_time(r["earliest_troponin_storetime"])
            }
            
    # 4. Load matched ECGs from ami_pre_event_ecgs.csv
    log("Loading ami_pre_event_ecgs.csv...")
    ecgs_path = os.path.join(SCREENING_DIR, "ami_pre_event_ecgs.csv")
    ecg_records = []
    with open(ecgs_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            ecg_records.append({
                "subject_id": r["subject_id"],
                "event_id": r["event_id"],
                "study_id": r["study_id"],
                "ecg_time": parse_time(r["ecg_time"]),
                "event_start_time": parse_time(r["event_start_time"]),
                "days_before_event": float(r["days_before_event"]),
                "event_source": r["event_source"],
                "prior_ami_before_index": int(r["prior_ami_before_index"])
            })
    log(f"Loaded {len(ecg_records)} ECG-event pairs.")
    
    # 5. Compute Lead Times & Timing Flags (Section 1, 2, 3)
    log("Computing lead time hours and encounter/troponin timing flags...")
    flagged_records = []
    
    for r in ecg_records:
        ev_id = r["event_id"]
        ev = events[ev_id]
        t_ecg = r["ecg_time"]
        t_ev_start = r["event_start_time"]
        
        # Lead time in hours
        lead_time_hours = (t_ev_start - t_ecg).total_seconds() / 3600.0
        
        # Flag 1: same_target_hadm
        same_target_hadm = 0
        target_hadm = ev["hadm_id"]
        if target_hadm and target_hadm in admissions:
            adm = admissions[target_hadm]
            t_adm = adm["admittime"]
            t_dis = adm["dischtime"]
            t_edreg = adm["edregtime"]
            # Check inpatient interval or ED registration interval under same admission
            if (t_adm and t_dis and t_adm <= t_ecg <= t_dis) or (t_edreg and t_dis and t_edreg <= t_ecg <= t_dis):
                same_target_hadm = 1
                
        # Flag 2: same_target_ed_stay
        same_target_ed_stay = 0
        target_stay_ids = [s for s in ev["stay_id"].split(";") if s]
        if target_hadm and target_hadm in edstays_by_hadm:
            for s_rec in edstays_by_hadm[target_hadm]:
                target_stay_ids.append(s_rec["stay_id"])
                
        for sid in set(target_stay_ids):
            if sid in edstays_by_stay:
                s_rec = edstays_by_stay[sid]
                t_in = s_rec["intime"]
                t_out = s_rec["outtime"]
                if t_in and t_out and t_in <= t_ecg <= t_out:
                    same_target_ed_stay = 1
                    break
                    
        # Flag 3: prior_ami_diagnosis_before_ecg
        prior_ami = r["prior_ami_before_index"]
        
        # Flag 4 & 5: Troponin timing relative to ECG
        ecg_before_first_trop = 0
        ecg_after_first_trop = 0
        diff_trop_hours = ""
        t_trop = ev["earliest_troponin_charttime"]
        t_trop_store = ev["earliest_troponin_storetime"]
        
        if t_trop:
            # (earliest_troponin_charttime - ecg_time)
            dt_trop = (t_trop - t_ecg).total_seconds() / 3600.0
            diff_trop_hours = round(dt_trop, 4)
            if dt_trop > 0:
                ecg_before_first_trop = 1
            elif dt_trop < 0:
                ecg_after_first_trop = 1
                
        # Flag 6: potential_acute_ami_workup
        # Defined as: acquired during same target hadm, or same target ED stay, or within 12 hours of presentation
        potential_acute_workup = 0
        if same_target_hadm == 1 or same_target_ed_stay == 1 or lead_time_hours <= 12.0:
            potential_acute_workup = 1
            
        flagged_records.append({
            "subject_id": r["subject_id"],
            "event_id": ev_id,
            "study_id": r["study_id"],
            "ecg_time": format_time(t_ecg),
            "event_start_time": format_time(t_ev_start),
            "lead_time_hours": round(lead_time_hours, 4),
            "days_before_event": round(r["days_before_event"], 4),
            "same_target_hadm": same_target_hadm,
            "same_target_ed_stay": same_target_ed_stay,
            "same_target_encounter": 1 if (same_target_hadm == 1 or same_target_ed_stay == 1) else 0,
            "prior_ami_diagnosis_before_ecg": prior_ami,
            "earliest_troponin_charttime": format_time(t_trop),
            "earliest_troponin_storetime": format_time(t_trop_store),
            "ecg_to_first_troponin_hours": diff_trop_hours,
            "ecg_before_first_troponin": ecg_before_first_trop,
            "ecg_after_first_troponin": ecg_after_first_trop,
            "potential_acute_ami_workup": potential_acute_workup
        })
        
    # Write Deliverable 1: index_ecg_ami_timing_flags.csv
    flags_path = os.path.join(SCREENING_DIR, "index_ecg_ami_timing_flags.csv")
    log(f"Writing {flags_path}...")
    fieldnames_flags = [
        "subject_id", "event_id", "study_id", "ecg_time", "event_start_time",
        "lead_time_hours", "days_before_event",
        "same_target_hadm", "same_target_ed_stay", "same_target_encounter",
        "prior_ami_diagnosis_before_ecg",
        "earliest_troponin_charttime", "earliest_troponin_storetime",
        "ecg_to_first_troponin_hours", "ecg_before_first_troponin", "ecg_after_first_troponin",
        "potential_acute_ami_workup"
    ]
    with open(flags_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_flags)
        writer.writeheader()
        for rec in flagged_records:
            writer.writerow(rec)
            
    # 6. Detailed Lead Time Distribution (Deliverable 2: lead_time_distribution.csv)
    log("Computing detailed lead time distribution...")
    dist_bins = [
        ("0 to <1h", 0, 1),
        ("1 to <3h", 1, 3),
        ("3 to <6h", 3, 6),
        ("6 to <12h", 6, 12),
        ("12 to <24h", 12, 24),
        ("24 to <48h (1-2d)", 24, 48),
        ("48 to <72h (2-3d)", 48, 72),
        ("72 to <168h (3-7d)", 72, 168),
        ("168 to <336h (7-14d)", 168, 336),
        ("336 to <504h (14-21d)", 336, 504),
        ("504 to <=720h (21-30d)", 504, 720.0001)
    ]
    dist_rows = []
    for label, low, high in dist_bins:
        bin_recs = [r for r in flagged_records if low <= r["lead_time_hours"] < high]
        bin_pts = set(r["subject_id"] for r in bin_recs)
        bin_ecgs = set(r["study_id"] for r in bin_recs)
        bin_workup = sum(1 for r in bin_recs if r["potential_acute_ami_workup"] == 1)
        bin_same_enc = sum(1 for r in bin_recs if r["same_target_encounter"] == 1)
        dist_rows.append({
            "lead_time_interval": label,
            "min_hours": low,
            "max_hours": high,
            "ecg_event_pairs": len(bin_recs),
            "unique_ecg_studies": len(bin_ecgs),
            "unique_patients": len(bin_pts),
            "same_target_encounter_ecgs": bin_same_enc,
            "potential_acute_workup_ecgs": bin_workup,
            "pct_acute_workup": f"{(bin_workup / len(bin_recs) * 100):.1f}%" if bin_recs else "0.0%"
        })
        
    dist_csv_path = os.path.join(SCREENING_DIR, "lead_time_distribution.csv")
    log(f"Writing {dist_csv_path}...")
    with open(dist_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "lead_time_interval", "min_hours", "max_hours", "ecg_event_pairs",
            "unique_ecg_studies", "unique_patients", "same_target_encounter_ecgs",
            "potential_acute_workup_ecgs", "pct_acute_workup"
        ])
        writer.writeheader()
        for r in dist_rows:
            writer.writerow(r)
            
    # 7. Required Summary Across Minimum Lead Time Thresholds (Deliverable 3: lead_time_sensitivity_summary.csv)
    log("Computing summary metrics across minimum lead-time thresholds (0h, 6h, 24h, 48h, 168h)...")
    thresholds = [0, 6, 24, 48, 168]
    summary_table_rows = []
    
    # We analyze each threshold both:
    # A) All eligible ECGs (overall)
    # B) After excluding same target encounter ECGs
    for exclude_same_enc in [False, True]:
        subset_label = "Excluding Same Encounter" if exclude_same_enc else "All Eligible ECGs"
        for th in thresholds:
            if exclude_same_enc:
                subset = [r for r in flagged_records if r["lead_time_hours"] >= th and r["same_target_encounter"] == 0]
            else:
                subset = [r for r in flagged_records if r["lead_time_hours"] >= th]
                
            pts = set(r["subject_id"] for r in subset)
            evs = set(r["event_id"] for r in subset)
            ecgs = set(r["study_id"] for r in subset)
            pairs_count = len(subset)
            
            # ECG counts per patient in this subset
            pt_ecg_counts = defaultdict(set)
            for r in subset:
                pt_ecg_counts[r["subject_id"]].add(r["study_id"])
                
            pts_ge_1 = len(pts)
            pts_ge_2 = sum(1 for ecg_set in pt_ecg_counts.values() if len(ecg_set) >= 2)
            
            pts_with_prior_ami = len(set(r["subject_id"] for r in subset if r["prior_ami_diagnosis_before_ecg"] == 1))
            
            same_hadm_count = sum(1 for r in subset if r["same_target_hadm"] == 1)
            same_ed_count = sum(1 for r in subset if r["same_target_ed_stay"] == 1)
            acute_workup_count = sum(1 for r in subset if r["potential_acute_ami_workup"] == 1)
            
            summary_table_rows.append({
                "cohort_definition": subset_label,
                "minimum_lead_time_hours": th,
                "minimum_lead_time_days": f"{th/24:.1f}d" if th >= 24 else f"{th}h",
                "unique_patients": pts_ge_1,
                "unique_target_ami_events": len(evs),
                "unique_ecg_study_ids": len(ecgs),
                "ecg_event_pairs": pairs_count,
                "patients_with_ge_1_ecg": pts_ge_1,
                "patients_with_ge_2_ecgs": pts_ge_2,
                "patients_with_prior_ami_history": pts_with_prior_ami,
                "patients_without_prior_ami": pts_ge_1 - pts_with_prior_ami,
                "ecgs_linked_to_same_target_hadm": same_hadm_count,
                "ecgs_linked_to_same_target_ed_stay": same_ed_count,
                "potential_acute_ami_workup_ecgs": acute_workup_count
            })
            
    summary_path = os.path.join(SCREENING_DIR, "lead_time_sensitivity_summary.csv")
    log(f"Writing {summary_path}...")
    fieldnames_sum = [
        "cohort_definition", "minimum_lead_time_hours", "minimum_lead_time_days",
        "unique_patients", "unique_target_ami_events", "unique_ecg_study_ids", "ecg_event_pairs",
        "patients_with_ge_1_ecg", "patients_with_ge_2_ecgs",
        "patients_with_prior_ami_history", "patients_without_prior_ami",
        "ecgs_linked_to_same_target_hadm", "ecgs_linked_to_same_target_ed_stay",
        "potential_acute_ami_workup_ecgs"
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_sum)
        writer.writeheader()
        for r in summary_table_rows:
            writer.writerow(r)
            
    # 8. Troponin Timing Summary
    log("Troponin timing summary across all 16,501 matched records:")
    n_before_trop = sum(1 for r in flagged_records if r["ecg_before_first_troponin"] == 1)
    n_after_trop = sum(1 for r in flagged_records if r["ecg_after_first_troponin"] == 1)
    n_no_trop = sum(1 for r in flagged_records if not r["earliest_troponin_charttime"])
    log(f"  ECGs before first troponin: {n_before_trop}")
    log(f"  ECGs after first troponin: {n_after_trop}")
    log(f"  ECGs with no event troponin: {n_no_trop}")
    
    log("Supplementary analysis script executed successfully!")

if __name__ == "__main__":
    main()
