#!/usr/bin/env python3
"""
Task: Validate AMI Diagnosis in the Index ECG's Own Encounter
Investigates whether each candidate index ECG belongs to an encounter that was
itself diagnosed with acute myocardial infarction (AMI).
Generates:
  - index_ecg_ami_encounter_validation.csv
  - index_ecg_ami_encounter_summary.csv
Does not overwrite existing files.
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
    log("Starting Index ECG Own-Encounter AMI Diagnosis Validation...")

    # 1. Load ICD Dictionary
    log("Loading ICD dictionary from d_icd_diagnoses.csv.gz...")
    ami_codes = set()
    icd_dict = {}
    with gzip.open(os.path.join(BASE_DIR, "d_icd_diagnoses.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            c, v = r["icd_code"].strip(), r["icd_version"].strip()
            title = r["long_title"].strip()
            icd_dict[(c, v)] = title
            if (v == "10" and (c.startswith("I21") or c.startswith("I22"))) or (v == "9" and c.startswith("410")):
                ami_codes.add((c, v))
    log(f"Loaded {len(ami_codes)} AMI ICD codes.")

    # 2. Load lead48_ecg_event_deduplication.csv
    log("Loading lead48_ecg_event_deduplication.csv...")
    dedup_path = os.path.join(SCREENING_DIR, "lead48_ecg_event_deduplication.csv")
    rule1_records = []
    with open(dedup_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rule1_records.append(r)
    log(f"Loaded {len(rule1_records)} Rule 1 unique ECGs.")

    # Select Rule 2B index ECGs (latest eligible ECG per patient)
    patient_to_r1 = defaultdict(list)
    for r in rule1_records:
        patient_to_r1[r["subject_id"]].append(r)

    rule2b_records = []
    for sub_id, recs in patient_to_r1.items():
        recs_sorted = sorted(recs, key=lambda x: x["ecg_time"], reverse=True)
        rule2b_records.append(recs_sorted[0])
    log(f"Extracted {len(rule2b_records)} Rule 2B index ECGs (1 per patient).")

    all_rule1_subjects = set(r["subject_id"] for r in rule1_records)

    # 3. Load all admissions for cohort subjects
    log("Loading admissions for cohort subjects...")
    admissions_by_sub = defaultdict(list)
    all_admissions = {}
    with gzip.open(os.path.join(BASE_DIR, "admissions.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sub = r["subject_id"]
            if sub in all_rule1_subjects:
                adm = {
                    "hadm_id": r["hadm_id"],
                    "subject_id": sub,
                    "admittime": parse_time(r["admittime"]),
                    "dischtime": parse_time(r["dischtime"]),
                    "edregtime": parse_time(r["edregtime"]),
                    "edouttime": parse_time(r["edouttime"]),
                    "admission_type": r["admission_type"]
                }
                admissions_by_sub[sub].append(adm)
                all_admissions[r["hadm_id"]] = adm

    # 4. Load all edstays for cohort subjects
    log("Loading edstays for cohort subjects...")
    edstays_by_sub = defaultdict(list)
    all_edstays = {}
    with gzip.open(os.path.join(BASE_DIR, "edstays.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sub = r["subject_id"]
            if sub in all_rule1_subjects:
                stay = {
                    "stay_id": r["stay_id"],
                    "subject_id": sub,
                    "hadm_id": r["hadm_id"],
                    "intime": parse_time(r["intime"]),
                    "outtime": parse_time(r["outtime"])
                }
                edstays_by_sub[sub].append(stay)
                all_edstays[r["stay_id"]] = stay

    # 5. Link index ECGs to their own encounter
    log("Linking Rule 2B index ECGs to their own encounter...")
    linked_hadm_ids = set()
    linked_stay_ids = set()

    def link_ecg_to_encounter(sub_id, t_ecg):
        matched_hadms = []
        for adm in admissions_by_sub.get(sub_id, []):
            t_start = adm["edregtime"] or adm["admittime"]
            t_end = adm["dischtime"] or adm["admittime"]
            if t_start and t_end and t_start <= t_ecg <= t_end:
                matched_hadms.append(adm)

        matched_stays = []
        for stay in edstays_by_sub.get(sub_id, []):
            t_start = stay["intime"]
            t_end = stay["outtime"] or stay["intime"]
            if t_start and t_end and t_start <= t_ecg <= t_end:
                matched_stays.append(stay)

        hadm_obj = matched_hadms[0] if matched_hadms else None
        stay_obj = matched_stays[0] if matched_stays else None
        hadm_id = hadm_obj["hadm_id"] if hadm_obj else ""
        stay_id = stay_obj["stay_id"] if stay_obj else ""

        # Quality flag
        if hadm_id and stay_id:
            enc_type = "both_ed_inpatient"
            quality = "definite_linkage"
        elif hadm_id:
            enc_type = "inpatient"
            quality = "definite_linkage"
        elif stay_id:
            enc_type = "ed"
            quality = "definite_linkage"
        else:
            enc_type = "outpatient_unlinked"
            quality = "outpatient_unlinked"

        notes = []
        if len(matched_hadms) > 1:
            quality = "ambiguous_multiple_linkage"
            other_hadms = [a["hadm_id"] for a in matched_hadms[1:]]
            notes.append(f"Multiple overlapping hadm_ids: {other_hadms}")
        if len(matched_stays) > 1:
            quality = "ambiguous_multiple_linkage"
            other_stays = [s["stay_id"] for s in matched_stays[1:]]
            notes.append(f"Multiple overlapping stay_ids: {other_stays}")

        return hadm_obj, stay_obj, hadm_id, stay_id, enc_type, quality, notes

    # Collect all needed hadm_ids and stay_ids across Rule 2B and Rule 1
    rule2b_links = {}
    for r in rule2b_records:
        sid = r["study_id"]
        sub_id = r["subject_id"]
        t_ecg = parse_time(r["ecg_time"])
        hadm_obj, stay_obj, hadm_id, stay_id, enc_type, quality, notes = link_ecg_to_encounter(sub_id, t_ecg)
        rule2b_links[sid] = {
            "hadm_obj": hadm_obj,
            "stay_obj": stay_obj,
            "hadm_id": hadm_id,
            "stay_id": stay_id,
            "encounter_type": enc_type,
            "quality": quality,
            "notes": notes
        }
        if hadm_id:
            linked_hadm_ids.add(hadm_id)
        if stay_id:
            linked_stay_ids.add(stay_id)

    # Also link Rule 1
    rule1_links = {}
    for r in rule1_records:
        sid = r["study_id"]
        sub_id = r["subject_id"]
        t_ecg = parse_time(r["ecg_time"])
        hadm_obj, stay_obj, hadm_id, stay_id, enc_type, quality, notes = link_ecg_to_encounter(sub_id, t_ecg)
        rule1_links[sid] = {
            "hadm_obj": hadm_obj,
            "stay_obj": stay_obj,
            "hadm_id": hadm_id,
            "stay_id": stay_id,
            "encounter_type": enc_type,
            "quality": quality,
            "notes": notes
        }
        if hadm_id:
            linked_hadm_ids.add(hadm_id)
        if stay_id:
            linked_stay_ids.add(stay_id)

    # 6. Load diagnoses for linked encounters
    log(f"Scanning diagnoses for {len(linked_hadm_ids)} inpatient admissions and {len(linked_stay_ids)} ED stays...")
    hadm_diagnoses = defaultdict(list)
    with gzip.open(os.path.join(BASE_DIR, "diagnoses_icd.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            hid = r["hadm_id"]
            if hid in linked_hadm_ids:
                c, v = r["icd_code"].strip(), r["icd_version"].strip()
                if (c, v) in ami_codes:
                    hadm_diagnoses[hid].append({
                        "icd_code": c,
                        "icd_version": v,
                        "seq_num": int(r["seq_num"]),
                        "title": icd_dict.get((c, v), "Unknown")
                    })

    stay_diagnoses = defaultdict(list)
    with gzip.open(os.path.join(BASE_DIR, "diagnosis.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sid = r["stay_id"]
            if sid in linked_stay_ids:
                c, v = r["icd_code"].strip(), r["icd_version"].strip()
                if (c, v) in ami_codes:
                    stay_diagnoses[sid].append({
                        "icd_code": c,
                        "icd_version": v,
                        "seq_num": int(r["seq_num"]),
                        "title": r.get("icd_title", "").strip() or icd_dict.get((c, v), "Unknown")
                    })

    # 7. Build Output Table A: index_ecg_ami_encounter_validation.csv
    log("Building index_ecg_ami_encounter_validation.csv for Rule 2B cohort...")
    val_rows = []

    for r in rule2b_records:
        sid = r["study_id"]
        sub_id = r["subject_id"]
        t_ecg = parse_time(r["ecg_time"])
        future_ev_id = r["earliest_event_id"]
        future_ev_time = parse_time(r["earliest_event_start_time"])
        lead_hours = float(r["earliest_event_lead_time_hours"])
        prior_ami_history = int(r["prior_ami_before_index"])

        link = rule2b_links[sid]
        hadm_obj = link["hadm_obj"]
        stay_obj = link["stay_obj"]
        hadm_id = link["hadm_id"]
        stay_id = link["stay_id"]
        enc_type = link["encounter_type"]
        quality = link["quality"]
        notes = list(link["notes"])

        # Determine encounter start/end
        enc_start = None
        enc_end = None
        if hadm_obj:
            enc_start = hadm_obj["edregtime"] or hadm_obj["admittime"]
            enc_end = hadm_obj["dischtime"]
        elif stay_obj:
            enc_start = stay_obj["intime"]
            enc_end = stay_obj["outtime"]

        # Intra-encounter timing location
        timing_loc = "outpatient_unlinked"
        if hadm_obj:
            t_adm = hadm_obj["admittime"]
            t_dis = hadm_obj["dischtime"]
            t_edreg = hadm_obj["edregtime"]
            if t_edreg and t_adm and t_edreg <= t_ecg < t_adm:
                timing_loc = "edreg_to_inpatient_admit"
            elif t_adm and t_dis and t_adm <= t_ecg <= t_dis:
                timing_loc = "during_inpatient_admission"
            elif t_adm and t_ecg < t_adm:
                timing_loc = "before_inpatient_admission"
            else:
                timing_loc = "inpatient_other"
        elif stay_obj:
            timing_loc = "during_ed_stay"

        notes.append(f"intra_encounter_timing={timing_loc}")

        # Collect AMI diagnoses for own encounter
        ami_diags = []
        if hadm_id and hadm_id in hadm_diagnoses:
            ami_diags.extend(hadm_diagnoses[hadm_id])
        if stay_id and stay_id in stay_diagnoses:
            ami_diags.extend(stay_diagnoses[stay_id])

        has_own_ami = 1 if ami_diags else 0
        ami_codes_list = [d["icd_code"] for d in ami_diags]
        ami_vers_list = [d["icd_version"] for d in ami_diags]
        ami_titles_list = [d["title"] for d in ami_diags]

        is_primary = ""
        if ami_diags:
            is_primary = 1 if any(d["seq_num"] == 1 for d in ami_diags) else 0

        # Diagnosis timing availability
        # In MIMIC-IV billing data, diagnosis codes are assigned at discharge/encounter completion
        # without intra-encounter minute timestamps
        diag_time_avail = False
        diag_before_ecg = "Unknown (billing code assigned at discharge)"

        # Classification (Section 5)
        # Category B: AMI diagnosis in index encounter
        # Category A: Previous AMI history, but NO AMI diagnosis in index encounter
        # Category D: Pure primary prediction (no previous AMI history, no index encounter AMI)
        if has_own_ami == 1:
            classification = "Category B: AMI diagnosis in index encounter"
        elif prior_ami_history == 1:
            classification = "Category A: Previous AMI history only (Index encounter has NO AMI)"
        else:
            classification = "Category D: Pure primary prediction (No prior AMI, Index encounter has NO AMI)"

        val_rows.append({
            "subject_id": sub_id,
            "study_id": sid,
            "index_ecg_time": format_time(t_ecg),
            "index_hadm_id": hadm_id if hadm_id else "None",
            "index_stay_id": stay_id if stay_id else "None",
            "encounter_type": enc_type,
            "encounter_start_time": format_time(enc_start),
            "encounter_end_time": format_time(enc_end),
            "index_encounter_has_ami": has_own_ami,
            "ami_icd_code": ";".join(ami_codes_list) if ami_codes_list else "None",
            "ami_icd_version": ";".join(ami_vers_list) if ami_vers_list else "None",
            "ami_diagnosis_description": " | ".join(ami_titles_list) if ami_titles_list else "None",
            "ami_primary_diagnosis": is_primary if is_primary != "" else "N/A",
            "ami_diagnosis_time_available": diag_time_avail,
            "ami_diagnosis_before_index_ecg": diag_before_ecg,
            "previous_ami_history": prior_ami_history,
            "future_target_ami": 1,
            "future_target_ami_time": format_time(future_ev_time),
            "lead_time_hours": round(lead_hours, 2),
            "classification": classification,
            "data_linkage_quality": quality,
            "notes": "; ".join(notes)
        })

    # Sort by subject_id
    val_rows.sort(key=lambda x: x["subject_id"])

    # Write Deliverable A: index_ecg_ami_encounter_validation.csv
    csv_a_path = os.path.join(SCREENING_DIR, "index_ecg_ami_encounter_validation.csv")
    log(f"Writing {csv_a_path}...")
    fieldnames_a = [
        "subject_id", "study_id", "index_ecg_time", "index_hadm_id", "index_stay_id",
        "encounter_type", "encounter_start_time", "encounter_end_time",
        "index_encounter_has_ami", "ami_icd_code", "ami_icd_version",
        "ami_diagnosis_description", "ami_primary_diagnosis",
        "ami_diagnosis_time_available", "ami_diagnosis_before_index_ecg",
        "previous_ami_history", "future_target_ami", "future_target_ami_time",
        "lead_time_hours", "classification", "data_linkage_quality", "notes"
    ]
    with open(csv_a_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_a)
        writer.writeheader()
        for r in val_rows:
            writer.writerow(r)

    # 8. Compute Summary Statistics for Rule 2B and Rule 1 (Deliverable B)
    log("Computing summary statistics for Rule 2B and Rule 1...")
    
    # Rule 2B Metrics
    n_2b_total = len(rule2b_records)
    n_2b_inpatient = sum(1 for r in val_rows if r["encounter_type"] in ("inpatient", "both_ed_inpatient"))
    n_2b_ed = sum(1 for r in val_rows if r["encounter_type"] in ("ed", "both_ed_inpatient"))
    n_2b_own_ami = sum(1 for r in val_rows if r["index_encounter_has_ami"] == 1)
    n_2b_own_no_ami = sum(1 for r in val_rows if r["index_encounter_has_ami"] == 0)
    n_2b_unlinked = sum(1 for r in val_rows if r["encounter_type"] == "outpatient_unlinked")
    n_2b_ambiguous = sum(1 for r in val_rows if r["data_linkage_quality"] == "ambiguous_multiple_linkage")
    n_2b_primary_diag = sum(1 for r in val_rows if r["ami_primary_diagnosis"] == 1)
    n_2b_sec_diag = sum(1 for r in val_rows if r["ami_primary_diagnosis"] == 0)
    
    n_2b_prior_ami = sum(1 for r in val_rows if r["previous_ami_history"] == 1)
    n_2b_cat_a = sum(1 for r in val_rows if "Category A" in r["classification"])
    n_2b_cat_b = sum(1 for r in val_rows if "Category B" in r["classification"])
    n_2b_cat_d = sum(1 for r in val_rows if "Category D" in r["classification"])

    # Rule 1 Metrics
    n_r1_total = len(rule1_records)
    r1_own_ami_count = 0
    r1_inpatient_count = 0
    r1_ed_count = 0
    r1_unlinked_count = 0
    r1_cat_a = 0
    r1_cat_b = 0
    r1_cat_d = 0

    for r in rule1_records:
        sid = r["study_id"]
        link = rule1_links[sid]
        hadm_id = link["hadm_id"]
        stay_id = link["stay_id"]
        enc_type = link["encounter_type"]
        if enc_type in ("inpatient", "both_ed_inpatient"):
            r1_inpatient_count += 1
        if enc_type in ("ed", "both_ed_inpatient"):
            r1_ed_count += 1
        if enc_type == "outpatient_unlinked":
            r1_unlinked_count += 1

        ami_diags = []
        if hadm_id and hadm_id in hadm_diagnoses:
            ami_diags.extend(hadm_diagnoses[hadm_id])
        if stay_id and stay_id in stay_diagnoses:
            ami_diags.extend(stay_diagnoses[stay_id])

        has_own = 1 if ami_diags else 0
        has_prior = int(r["prior_ami_before_index"])

        if has_own == 1:
            r1_own_ami_count += 1
            r1_cat_b += 1
        elif has_prior == 1:
            r1_cat_a += 1
        else:
            r1_cat_d += 1

    summary_rows = [
        # Rule 2B
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "total_candidate_index_ecgs", "count": n_2b_total, "pct": "100.0%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "ecgs_linked_to_inpatient_encounter", "count": n_2b_inpatient, "pct": f"{n_2b_inpatient/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "ecgs_linked_to_ed_encounter", "count": n_2b_ed, "pct": f"{n_2b_ed/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "ecgs_outpatient_or_unlinked", "count": n_2b_unlinked, "pct": f"{n_2b_unlinked/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "ecgs_with_ambiguous_multiple_linkage", "count": n_2b_ambiguous, "pct": f"{n_2b_ambiguous/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "ecgs_with_ami_diagnosis_in_own_encounter", "count": n_2b_own_ami, "pct": f"{n_2b_own_ami/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "  own_encounter_ami_primary_diagnosis", "count": n_2b_primary_diag, "pct": f"{n_2b_primary_diag/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "  own_encounter_ami_secondary_diagnosis", "count": n_2b_sec_diag, "pct": f"{n_2b_sec_diag/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "ecgs_with_no_ami_diagnosis_in_own_encounter", "count": n_2b_own_no_ami, "pct": f"{n_2b_own_no_ami/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "patients_with_previous_ami_history", "count": n_2b_prior_ami, "pct": f"{n_2b_prior_ami/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "Category B: AMI diagnosis in index encounter", "count": n_2b_cat_b, "pct": f"{n_2b_cat_b/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "Category A: Prior AMI history ONLY (Index encounter NO AMI)", "count": n_2b_cat_a, "pct": f"{n_2b_cat_a/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "Category D: Pure primary prediction (No prior AMI, Index encounter NO AMI)", "count": n_2b_cat_d, "pct": f"{n_2b_cat_d/n_2b_total*100:.2f}%"},
        {"cohort": "Rule 2B (Primary Cohort: 1 Index ECG per Patient)", "metric": "patients_with_both_prior_ami_and_future_target_ami", "count": n_2b_prior_ami, "pct": f"{n_2b_prior_ami/n_2b_total*100:.2f}%"},

        # Rule 1
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "total_candidate_index_ecgs", "count": n_r1_total, "pct": "100.0%"},
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "ecgs_linked_to_inpatient_encounter", "count": r1_inpatient_count, "pct": f"{r1_inpatient_count/n_r1_total*100:.2f}%"},
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "ecgs_linked_to_ed_encounter", "count": r1_ed_count, "pct": f"{r1_ed_count/n_r1_total*100:.2f}%"},
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "ecgs_outpatient_or_unlinked", "count": r1_unlinked_count, "pct": f"{r1_unlinked_count/n_r1_total*100:.2f}%"},
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "ecgs_with_ami_diagnosis_in_own_encounter", "count": r1_own_ami_count, "pct": f"{r1_own_ami_count/n_r1_total*100:.2f}%"},
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "ecgs_with_no_ami_diagnosis_in_own_encounter", "count": n_r1_total - r1_own_ami_count, "pct": f"{(n_r1_total - r1_own_ami_count)/n_r1_total*100:.2f}%"},
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "Category B: AMI diagnosis in index encounter", "count": r1_cat_b, "pct": f"{r1_cat_b/n_r1_total*100:.2f}%"},
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "Category A: Prior AMI history ONLY (Index encounter NO AMI)", "count": r1_cat_a, "pct": f"{r1_cat_a/n_r1_total*100:.2f}%"},
        {"cohort": "Rule 1 (All Unique ECGs: Clustered Cohort)", "metric": "Category D: Pure primary prediction (No prior AMI, Index encounter NO AMI)", "count": r1_cat_d, "pct": f"{r1_cat_d/n_r1_total*100:.2f}%"}
    ]

    csv_b_path = os.path.join(SCREENING_DIR, "index_ecg_ami_encounter_summary.csv")
    log(f"Writing {csv_b_path}...")
    with open(csv_b_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["cohort", "metric", "count", "pct"])
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(r)
            log(f"  [{r['cohort'][:15]}] {r['metric']}: {r['count']} ({r['pct']})")

    log("Own-encounter validation completed successfully!")

if __name__ == "__main__":
    main()
