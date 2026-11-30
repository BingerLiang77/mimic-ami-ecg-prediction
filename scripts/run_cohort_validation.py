#!/usr/bin/env python3
"""
Supplementary Task: Validate the >=48-Hour AMI Prediction Cohort
Performs:
  - Analysis A: Validate the AMI Event Time Anchor
  - Analysis B: Validate ECG Timing Relative to Troponin and Acute AMI Workup
  - Analysis C: Resolve Duplicate ECGs and Multiple AMI Events
Generates:
  - event_time_anchor_validation.csv
  - lead48_troponin_workup_validation.csv
  - lead48_ecg_event_deduplication.csv
  - lead48_patient_cohort_summary.csv
Does not modify or overwrite existing screening files.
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
    log("Starting Cohort Validation for >=48-Hour AMI Prediction Cohort...")

    # -----------------------------------------------------------------------
    # 1. Load admissions metadata
    # -----------------------------------------------------------------------
    log("Loading admissions metadata...")
    admissions = {}
    with gzip.open(os.path.join(BASE_DIR, "admissions.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            admissions[r["hadm_id"]] = {
                "hadm_id": r["hadm_id"],
                "subject_id": r["subject_id"],
                "admittime": parse_time(r["admittime"]),
                "dischtime": parse_time(r["dischtime"]),
                "edregtime": parse_time(r["edregtime"]),
                "edouttime": parse_time(r["edouttime"])
            }

    # -----------------------------------------------------------------------
    # 2. Load edstays metadata
    # -----------------------------------------------------------------------
    log("Loading edstays metadata...")
    edstays_by_stay = {}
    edstays_by_hadm = defaultdict(list)
    with gzip.open(os.path.join(BASE_DIR, "edstays.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rec = {
                "stay_id": r["stay_id"],
                "subject_id": r["subject_id"],
                "hadm_id": r["hadm_id"],
                "intime": parse_time(r["intime"]),
                "outtime": parse_time(r["outtime"])
            }
            edstays_by_stay[r["stay_id"]] = rec
            if r["hadm_id"]:
                edstays_by_hadm[r["hadm_id"]].append(rec)

    # -----------------------------------------------------------------------
    # 3. Load ami_candidate_events.csv
    # -----------------------------------------------------------------------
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
                "earliest_troponin_storetime": parse_time(r["earliest_troponin_storetime"]),
                "troponin_count": int(r["troponin_count"]) if r["troponin_count"] else 0
            }

    # -----------------------------------------------------------------------
    # 4. Analysis A: Validate the AMI Event Time Anchor
    # -----------------------------------------------------------------------
    log("Executing Analysis A: Validating event time anchors...")
    anchor_rows = []
    
    ts_source_counts = defaultdict(int)
    missing_ts_counts = defaultdict(int)
    disagreement_counts = 0
    disagreement_types = defaultdict(int)

    ed_to_admit_diffs = []
    edreg_to_admit_diffs = []
    admit_to_trop_diffs = []
    evstart_to_trop_diffs = []
    trop_chart_to_store_diffs = []

    for ev_id, ev in events.items():
        src = ev["event_source"]
        ev_start = ev["event_start_time"]
        sub_id = ev["subject_id"]
        hadm_id = ev["hadm_id"]
        stay_id = ev["stay_id"]

        # Timestamp source determination
        if src == "inpatient":
            ts_source = "inpatient_admittime"
        elif src == "ed":
            ts_source = "ed_intime"
        elif src == "both":
            if ev["ed_intime"] and ev_start == ev["ed_intime"]:
                ts_source = "ed_intime"
            elif ev["inpatient_admittime"] and ev_start == ev["inpatient_admittime"]:
                ts_source = "inpatient_admittime"
            else:
                ts_source = "min_combined_timestamp"
        else:
            ts_source = "unknown"

        ts_source_counts[ts_source] += 1

        if not ev_start:
            missing_ts_counts["event_start_time"] += 1

        # Look up admission timestamps
        adm_edreg = None
        adm_admittime = ev["inpatient_admittime"]
        if hadm_id and hadm_id in admissions:
            adm = admissions[hadm_id]
            adm_edreg = adm["edregtime"]
            if not adm_admittime:
                adm_admittime = adm["admittime"]

        # Look up ED intime
        ed_intime = ev["ed_intime"]
        if not ed_intime and stay_id:
            sids = [s for s in stay_id.split(";") if s]
            if sids and sids[0] in edstays_by_stay:
                ed_intime = edstays_by_stay[sids[0]]["intime"]
        elif not ed_intime and hadm_id and hadm_id in edstays_by_hadm:
            ed_intime = edstays_by_hadm[hadm_id][0]["intime"]

        t_trop_chart = ev["earliest_troponin_charttime"]
        t_trop_store = ev["earliest_troponin_storetime"]

        # Calculate time differences
        ed_to_admit_h = ""
        if ed_intime and adm_admittime:
            dh = (adm_admittime - ed_intime).total_seconds() / 3600.0
            ed_to_admit_h = round(dh, 4)
            ed_to_admit_diffs.append(dh)

        edreg_to_admit_h = ""
        if adm_edreg and adm_admittime:
            dh = (adm_admittime - adm_edreg).total_seconds() / 3600.0
            edreg_to_admit_h = round(dh, 4)
            edreg_to_admit_diffs.append(dh)

        evstart_to_trop_h = ""
        if ev_start and t_trop_chart:
            dh = (t_trop_chart - ev_start).total_seconds() / 3600.0
            evstart_to_trop_h = round(dh, 4)
            evstart_to_trop_diffs.append(dh)

        chart_to_store_h = ""
        if t_trop_chart and t_trop_store:
            dh = (t_trop_store - t_trop_chart).total_seconds() / 3600.0
            chart_to_store_h = round(dh, 4)
            trop_chart_to_store_diffs.append(dh)

        # Check material disagreement:
        # A material disagreement is defined if:
        # 1. edregtime precedes inpatient admittime by > 6 hours (for inpatient events)
        # 2. ed_intime precedes inpatient admittime by > 6 hours
        # 3. earliest troponin was sampled > 24 hours after or > 6 hours before event_start_time
        material_disagreement = 0
        reasons = []

        if edreg_to_admit_h != "" and edreg_to_admit_h > 6.0:
            material_disagreement = 1
            reasons.append(f"ED reg precedes admit by {edreg_to_admit_h:.1f}h (>6h)")
            disagreement_types["ed_reg_delay_gt_6h"] += 1

        if ed_to_admit_h != "" and ed_to_admit_h > 6.0:
            material_disagreement = 1
            reasons.append(f"ED arrival precedes admit by {ed_to_admit_h:.1f}h (>6h)")
            disagreement_types["ed_intime_delay_gt_6h"] += 1

        if evstart_to_trop_h != "":
            if evstart_to_trop_h < -6.0:
                material_disagreement = 1
                reasons.append(f"Troponin sampled {abs(evstart_to_trop_h):.1f}h before event start")
                disagreement_types["trop_gt_6h_before_event_start"] += 1
            elif evstart_to_trop_h > 24.0:
                material_disagreement = 1
                reasons.append(f"Troponin sampled {evstart_to_trop_h:.1f}h after event start")
                disagreement_types["trop_gt_24h_after_event_start"] += 1

        if material_disagreement:
            disagreement_counts += 1

        anchor_rows.append({
            "subject_id": sub_id,
            "event_id": ev_id,
            "hadm_id": hadm_id,
            "stay_id": stay_id,
            "event_source": src,
            "event_start_time": format_time(ev_start),
            "timestamp_source": ts_source,
            "admissions_edregtime": format_time(adm_edreg),
            "admissions_admittime": format_time(adm_admittime),
            "edstays_intime": format_time(ed_intime),
            "earliest_troponin_charttime": format_time(t_trop_chart),
            "earliest_troponin_storetime": format_time(t_trop_store),
            "ed_arrival_to_inpatient_admit_hours": ed_to_admit_h,
            "ed_reg_to_inpatient_admit_hours": edreg_to_admit_h,
            "event_start_to_first_troponin_chart_hours": evstart_to_trop_h,
            "troponin_chart_to_store_hours": chart_to_store_h,
            "material_disagreement": material_disagreement,
            "disagreement_reasons": "; ".join(reasons)
        })

    # Write Deliverable A: event_time_anchor_validation.csv
    anchor_csv_path = os.path.join(SCREENING_DIR, "event_time_anchor_validation.csv")
    log(f"Writing {anchor_csv_path}...")
    fieldnames_anchor = [
        "subject_id", "event_id", "hadm_id", "stay_id", "event_source",
        "event_start_time", "timestamp_source", "admissions_edregtime",
        "admissions_admittime", "edstays_intime", "earliest_troponin_charttime",
        "earliest_troponin_storetime", "ed_arrival_to_inpatient_admit_hours",
        "ed_reg_to_inpatient_admit_hours", "event_start_to_first_troponin_chart_hours",
        "troponin_chart_to_store_hours", "material_disagreement", "disagreement_reasons"
    ]
    with open(anchor_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_anchor)
        writer.writeheader()
        for r in anchor_rows:
            writer.writerow(r)

    # -----------------------------------------------------------------------
    # 5. Analysis B: Validate ECG Timing Relative to Troponin and Acute AMI Workup (>=48h)
    # -----------------------------------------------------------------------
    log("Executing Analysis B: Validating ECG timing relative to troponin & workup for >=48h cohort...")
    flags_path = os.path.join(SCREENING_DIR, "index_ecg_ami_timing_flags.csv")
    with open(flags_path, "rt", encoding="utf-8") as f:
        all_flags = list(csv.DictReader(f))

    lead48_pairs = [r for r in all_flags if float(r["lead_time_hours"]) >= 48.0]
    log(f"Filtered {len(lead48_pairs)} ECG-event pairs with lead_time_hours >= 48.0.")

    b_rows = []
    b_stats = {
        "total_pairs": len(lead48_pairs),
        "unique_ecgs": len(set(r["study_id"] for r in lead48_pairs)),
        "unique_pts": len(set(r["subject_id"] for r in lead48_pairs)),
        "before_first_trop_sample": 0,
        "after_first_trop_sample": 0,
        "before_first_trop_store": 0,
        "after_first_trop_store": 0,
        "missing_trop": 0,
        "same_target_hadm": 0,
        "same_target_ed": 0,
        "same_target_encounter": 0,
        "potential_acute_workup": 0
    }

    for r in lead48_pairs:
        t_ecg = parse_time(r["ecg_time"])
        t_ev_start = parse_time(r["event_start_time"])
        t_trop_chart = parse_time(r["earliest_troponin_charttime"])
        t_trop_store = parse_time(r["earliest_troponin_storetime"])

        dt_trop_chart_h = ""
        ecg_before_trop_sample = 0
        ecg_after_trop_sample = 0
        if t_trop_chart:
            dh = (t_trop_chart - t_ecg).total_seconds() / 3600.0
            dt_trop_chart_h = round(dh, 4)
            if dh > 0:
                ecg_before_trop_sample = 1
                b_stats["before_first_trop_sample"] += 1
            elif dh < 0:
                ecg_after_trop_sample = 1
                b_stats["after_first_trop_sample"] += 1
        else:
            b_stats["missing_trop"] += 1

        dt_trop_store_h = ""
        ecg_before_trop_store = 0
        ecg_after_trop_store = 0
        if t_trop_store:
            dh = (t_trop_store - t_ecg).total_seconds() / 3600.0
            dt_trop_store_h = round(dh, 4)
            if dh > 0:
                ecg_before_trop_store = 1
                b_stats["before_first_trop_store"] += 1
            elif dh < 0:
                ecg_after_trop_store = 1
                b_stats["after_first_trop_store"] += 1

        same_hadm = int(r["same_target_hadm"])
        same_ed = int(r["same_target_ed_stay"])
        same_enc = int(r["same_target_encounter"])
        potential_workup = int(r["potential_acute_ami_workup"])

        if same_hadm:
            b_stats["same_target_hadm"] += 1
        if same_ed:
            b_stats["same_target_ed"] += 1
        if same_enc:
            b_stats["same_target_encounter"] += 1
        if potential_workup:
            b_stats["potential_acute_workup"] += 1

        b_rows.append({
            "subject_id": r["subject_id"],
            "event_id": r["event_id"],
            "study_id": r["study_id"],
            "ecg_time": r["ecg_time"],
            "event_start_time": r["event_start_time"],
            "lead_time_hours": r["lead_time_hours"],
            "earliest_troponin_charttime": r["earliest_troponin_charttime"],
            "earliest_troponin_storetime": r["earliest_troponin_storetime"],
            "ecg_to_first_troponin_chart_hours": dt_trop_chart_h,
            "ecg_to_first_troponin_store_hours": dt_trop_store_h,
            "ecg_before_first_troponin_sample": ecg_before_trop_sample,
            "ecg_after_first_troponin_sample": ecg_after_trop_sample,
            "ecg_before_first_troponin_result_available": ecg_before_trop_store,
            "ecg_after_first_troponin_result_available": ecg_after_trop_store,
            "same_target_ed_stay": same_ed,
            "same_target_hadm": same_hadm,
            "same_target_encounter": same_enc,
            "potential_acute_ami_workup": potential_workup,
            "troponin_record_status": "available" if t_trop_chart else "missing_in_event"
        })

    # Write Deliverable B: lead48_troponin_workup_validation.csv
    b_csv_path = os.path.join(SCREENING_DIR, "lead48_troponin_workup_validation.csv")
    log(f"Writing {b_csv_path}...")
    fieldnames_b = [
        "subject_id", "event_id", "study_id", "ecg_time", "event_start_time",
        "lead_time_hours", "earliest_troponin_charttime", "earliest_troponin_storetime",
        "ecg_to_first_troponin_chart_hours", "ecg_to_first_troponin_store_hours",
        "ecg_before_first_troponin_sample", "ecg_after_first_troponin_sample",
        "ecg_before_first_troponin_result_available", "ecg_after_first_troponin_result_available",
        "same_target_ed_stay", "same_target_hadm", "same_target_encounter",
        "potential_acute_ami_workup", "troponin_record_status"
    ]
    with open(b_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_b)
        writer.writeheader()
        for r in b_rows:
            writer.writerow(r)

    # -----------------------------------------------------------------------
    # 6. Analysis C: Resolve Duplicate ECGs and Multiple AMI Events
    # -----------------------------------------------------------------------
    log("Executing Analysis C: Duplicate ECGs, multi-events and candidate deduplication rules...")
    
    # Group lead48 pairs by study_id
    ecg_to_pairs = defaultdict(list)
    patient_to_ecgs = defaultdict(set)
    patient_to_events = defaultdict(set)
    event_to_ecgs = defaultdict(set)

    for r in lead48_pairs:
        ecg_to_pairs[r["study_id"]].append(r)
        patient_to_ecgs[r["subject_id"]].add(r["study_id"])
        patient_to_events[r["subject_id"]].add(r["event_id"])
        event_to_ecgs[r["event_id"]].add(r["study_id"])

    # Build unique ECG table (lead48_ecg_event_deduplication.csv)
    c_ecg_rows = []
    for study_id, pairs in ecg_to_pairs.items():
        sub_id = pairs[0]["subject_id"]
        t_ecg = pairs[0]["ecg_time"]
        prior_ami = pairs[0]["prior_ami_diagnosis_before_ecg"]
        
        # Sort linked events by lead_time_hours ascending (earliest event after ECG)
        pairs_sorted = sorted(pairs, key=lambda x: float(x["lead_time_hours"]))
        earliest_pair = pairs_sorted[0]
        
        other_pairs = pairs_sorted[1:]
        other_event_ids = [p["event_id"] for p in other_pairs]
        other_starts = [p["event_start_time"] for p in other_pairs]
        other_leads = [p["lead_time_hours"] for p in other_pairs]

        c_ecg_rows.append({
            "subject_id": sub_id,
            "study_id": study_id,
            "ecg_time": t_ecg,
            "num_linked_ami_events": len(pairs),
            "earliest_event_id": earliest_pair["event_id"],
            "earliest_event_start_time": earliest_pair["event_start_time"],
            "earliest_event_lead_time_hours": earliest_pair["lead_time_hours"],
            "other_linked_event_ids": ";".join(other_event_ids),
            "other_linked_event_start_times": ";".join(other_starts),
            "other_linked_event_lead_times_hours": ";".join(other_leads),
            "prior_ami_before_index": prior_ami
        })

    # Sort c_ecg_rows by subject_id, ecg_time
    c_ecg_rows.sort(key=lambda x: (x["subject_id"], x["ecg_time"]))

    # Write Deliverable C: lead48_ecg_event_deduplication.csv
    c_csv_path = os.path.join(SCREENING_DIR, "lead48_ecg_event_deduplication.csv")
    log(f"Writing {c_csv_path}...")
    fieldnames_c = [
        "subject_id", "study_id", "ecg_time", "num_linked_ami_events",
        "earliest_event_id", "earliest_event_start_time", "earliest_event_lead_time_hours",
        "other_linked_event_ids", "other_linked_event_start_times",
        "other_linked_event_lead_times_hours", "prior_ami_before_index"
    ]
    with open(c_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_c)
        writer.writeheader()
        for r in c_ecg_rows:
            writer.writerow(r)

    # -----------------------------------------------------------------------
    # 7. Evaluate Candidate Index Rules & Summary Table
    # -----------------------------------------------------------------------
    log("Evaluating Candidate Index-Selection Rules (Rule 1, 2A, 2B, 3)...")

    # Rule 1: Earliest qualifying AMI event per ECG (all 7,078 ECGs, 1 pair per ECG)
    r1_pairs = c_ecg_rows
    r1_pts = set(r["subject_id"] for r in r1_pairs)
    r1_evs = set(r["earliest_event_id"] for r in r1_pairs)
    r1_ecgs = set(r["study_id"] for r in r1_pairs)
    r1_prior = sum(1 for r in r1_pairs if int(r["prior_ami_before_index"]) == 1)

    # Rule 2A: One index ECG per patient (Earliest qualifying ECG per patient)
    patient_to_r1 = defaultdict(list)
    for r in r1_pairs:
        patient_to_r1[r["subject_id"]].append(r)

    r2a_pairs = []
    for sub_id, recs in patient_to_r1.items():
        recs_sorted = sorted(recs, key=lambda x: x["ecg_time"])
        r2a_pairs.append(recs_sorted[0])

    r2a_pts = set(r["subject_id"] for r in r2a_pairs)
    r2a_evs = set(r["earliest_event_id"] for r in r2a_pairs)
    r2a_ecgs = set(r["study_id"] for r in r2a_pairs)
    r2a_prior = sum(1 for r in r2a_pairs if int(r["prior_ami_before_index"]) == 1)
    r2a_leads = [float(r["earliest_event_lead_time_hours"]) / 24.0 for r in r2a_pairs]

    # Rule 2B: One index ECG per patient (Latest qualifying ECG before event per patient)
    r2b_pairs = []
    for sub_id, recs in patient_to_r1.items():
        recs_sorted = sorted(recs, key=lambda x: x["ecg_time"], reverse=True)
        r2b_pairs.append(recs_sorted[0])

    r2b_pts = set(r["subject_id"] for r in r2b_pairs)
    r2b_evs = set(r["earliest_event_id"] for r in r2b_pairs)
    r2b_ecgs = set(r["study_id"] for r in r2b_pairs)
    r2b_prior = sum(1 for r in r2b_pairs if int(r["prior_ami_before_index"]) == 1)
    r2b_leads = [float(r["earliest_event_lead_time_hours"]) / 24.0 for r in r2b_pairs]

    # Rule 3: Clustered Multi-ECG (All 7,078 unique ECGs, clustered by subject_id)
    r3_pts = r1_pts
    r3_evs = r1_evs
    r3_ecgs = r1_ecgs
    r3_prior = r1_prior

    # Multi-event and patient stats
    n_pts_total = len(patient_to_ecgs)
    n_pts_1_ecg = sum(1 for ecgs in patient_to_ecgs.values() if len(ecgs) == 1)
    n_pts_multi_ecg = sum(1 for ecgs in patient_to_ecgs.values() if len(ecgs) > 1)
    n_pts_1_evt = sum(1 for evs in patient_to_events.values() if len(evs) == 1)
    n_pts_multi_evt = sum(1 for evs in patient_to_events.values() if len(evs) > 1)
    n_pts_both_multi = sum(1 for sub_id in patient_to_ecgs if len(patient_to_ecgs[sub_id]) > 1 and len(patient_to_events[sub_id]) > 1)

    n_ecg_1_evt = sum(1 for r in c_ecg_rows if r["num_linked_ami_events"] == 1)
    n_ecg_2_evts = sum(1 for r in c_ecg_rows if r["num_linked_ami_events"] == 2)
    n_ecg_3_evts = sum(1 for r in c_ecg_rows if r["num_linked_ami_events"] == 3)
    n_ecg_multi_evts = sum(1 for r in c_ecg_rows if r["num_linked_ami_events"] > 1)

    # Write Deliverable D: lead48_patient_cohort_summary.csv
    summary_csv_path = os.path.join(SCREENING_DIR, "lead48_patient_cohort_summary.csv")
    log(f"Writing {summary_csv_path}...")
    
    summary_rows = [
        {"category": "Cohort Size (Provisional >=48h)", "metric": "total_ecg_event_pairs", "value": len(lead48_pairs)},
        {"category": "Cohort Size (Provisional >=48h)", "metric": "total_unique_ecg_studies", "value": len(ecg_to_pairs)},
        {"category": "Cohort Size (Provisional >=48h)", "metric": "total_unique_patients", "value": n_pts_total},
        {"category": "Cohort Size (Provisional >=48h)", "metric": "total_unique_ami_events", "value": len(event_to_ecgs)},
        
        {"category": "Patient ECG Multiplicity", "metric": "patients_with_exactly_1_ecg", "value": n_pts_1_ecg},
        {"category": "Patient ECG Multiplicity", "metric": "patients_with_multiple_ecgs", "value": n_pts_multi_ecg},
        {"category": "Patient Event Multiplicity", "metric": "patients_with_exactly_1_ami_event", "value": n_pts_1_evt},
        {"category": "Patient Event Multiplicity", "metric": "patients_with_multiple_ami_events", "value": n_pts_multi_evt},
        {"category": "Patient Multiplicity", "metric": "patients_with_both_multi_ecg_and_multi_event", "value": n_pts_both_multi},

        {"category": "ECG Event Multiplicity", "metric": "ecgs_linked_to_1_ami_event", "value": n_ecg_1_evt},
        {"category": "ECG Event Multiplicity", "metric": "ecgs_linked_to_2_ami_events", "value": n_ecg_2_evts},
        {"category": "ECG Event Multiplicity", "metric": "ecgs_linked_to_3_ami_events", "value": n_ecg_3_evts},
        {"category": "ECG Event Multiplicity", "metric": "ecgs_linked_to_multiple_ami_events", "value": n_ecg_multi_evts},

        {"category": "Acute Workup Validation", "metric": "same_target_inpatient_hadm_count", "value": b_stats["same_target_hadm"]},
        {"category": "Acute Workup Validation", "metric": "same_target_ed_stay_count", "value": b_stats["same_target_ed"]},
        {"category": "Acute Workup Validation", "metric": "potential_acute_ami_workup_count", "value": b_stats["potential_acute_workup"]},
        {"category": "Acute Workup Validation", "metric": "ecgs_before_first_troponin_sample", "value": b_stats["before_first_trop_sample"]},
        {"category": "Acute Workup Validation", "metric": "ecgs_after_first_troponin_sample", "value": b_stats["after_first_trop_sample"]},
        {"category": "Acute Workup Validation", "metric": "events_with_missing_troponin", "value": b_stats["missing_trop"]},

        {"category": "Candidate Rule 1: Earliest Event per ECG", "metric": "rule1_retained_pairs", "value": len(r1_pairs)},
        {"category": "Candidate Rule 1: Earliest Event per ECG", "metric": "rule1_unique_patients", "value": len(r1_pts)},
        {"category": "Candidate Rule 1: Earliest Event per ECG", "metric": "rule1_unique_events", "value": len(r1_evs)},
        {"category": "Candidate Rule 1: Earliest Event per ECG", "metric": "rule1_prior_ami_patients", "value": len(set(r["subject_id"] for r in r1_pairs if int(r["prior_ami_before_index"]) == 1))},
        {"category": "Candidate Rule 1: Earliest Event per ECG", "metric": "rule1_primary_ami_patients", "value": len(r1_pts) - len(set(r["subject_id"] for r in r1_pairs if int(r["prior_ami_before_index"]) == 1))},

        {"category": "Candidate Rule 2A: One Index ECG (Earliest)", "metric": "rule2a_retained_ecgs", "value": len(r2a_pairs)},
        {"category": "Candidate Rule 2A: One Index ECG (Earliest)", "metric": "rule2a_unique_patients", "value": len(r2a_pts)},
        {"category": "Candidate Rule 2A: One Index ECG (Earliest)", "metric": "rule2a_prior_ami_patients", "value": r2a_prior},
        {"category": "Candidate Rule 2A: One Index ECG (Earliest)", "metric": "rule2a_primary_ami_patients", "value": len(r2a_pts) - r2a_prior},
        {"category": "Candidate Rule 2A: One Index ECG (Earliest)", "metric": "rule2a_mean_lead_time_days", "value": f"{sum(r2a_leads)/len(r2a_leads):.2f}"},
        {"category": "Candidate Rule 2A: One Index ECG (Earliest)", "metric": "rule2a_median_lead_time_days", "value": f"{sorted(r2a_leads)[len(r2a_leads)//2]:.2f}"},

        {"category": "Candidate Rule 2B: One Index ECG (Latest)", "metric": "rule2b_retained_ecgs", "value": len(r2b_pairs)},
        {"category": "Candidate Rule 2B: One Index ECG (Latest)", "metric": "rule2b_unique_patients", "value": len(r2b_pts)},
        {"category": "Candidate Rule 2B: One Index ECG (Latest)", "metric": "rule2b_prior_ami_patients", "value": r2b_prior},
        {"category": "Candidate Rule 2B: One Index ECG (Latest)", "metric": "rule2b_primary_ami_patients", "value": len(r2b_pts) - r2b_prior},
        {"category": "Candidate Rule 2B: One Index ECG (Latest)", "metric": "rule2b_mean_lead_time_days", "value": f"{sum(r2b_leads)/len(r2b_leads):.2f}"},
        {"category": "Candidate Rule 2B: One Index ECG (Latest)", "metric": "rule2b_median_lead_time_days", "value": f"{sorted(r2b_leads)[len(r2b_leads)//2]:.2f}"},

        {"category": "Candidate Rule 3: Clustered Multi-ECG", "metric": "rule3_retained_ecgs", "value": len(r3_ecgs)},
        {"category": "Candidate Rule 3: Clustered Multi-ECG", "metric": "rule3_unique_patients", "value": len(r3_pts)},
        {"category": "Candidate Rule 3: Clustered Multi-ECG", "metric": "rule3_clustering_variable", "value": "subject_id (mandatory)"}
    ]

    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "metric", "value"])
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(r)
            log(f"  [{r['category']}] {r['metric']}: {r['value']}")

    log("Validation pipeline completed successfully!")

if __name__ == "__main__":
    main()
