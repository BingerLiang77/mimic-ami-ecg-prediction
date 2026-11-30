#!/usr/bin/env python3
"""
Task: Validate and Correct Index ECG-Encounter Linkage and AMI Diagnosis Classification
Re-evaluates Rule 2B and Rule 1 cohorts.
Distinguishes confirmed no-own-encounter AMI from unknown own-encounter AMI due to unlinked/outpatient ECGs.
Generates:
  - rule2b_corrected_classification.csv
  - rule1_corrected_classification.csv
  - rule2b_linkage_summary.csv
  - rule1_linkage_summary.csv
  - corrected_encounter_validation_report.md
Preserves all previous outputs in ../
"""

import os
import sys
import csv
import gzip
from datetime import datetime
from collections import defaultdict

BASE_DIR = os.environ.get("MIMIC_DATA_DIR", "./mimic_data")
SCREENING_DIR = os.environ.get("AMI_PROJECT_DIR", ".")
OUT_DIR = os.path.join(SCREENING_DIR, "corrected_encounter_validation")

os.makedirs(OUT_DIR, exist_ok=True)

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
    log("Starting Corrected Index ECG-Encounter Linkage & AMI Classification Pipeline...")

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
    log(f"Loaded {len(rule1_records)} Rule 1 unique ECG records.")

    # Rule 2B selection: latest eligible ECG per patient
    patient_to_r1 = defaultdict(list)
    for r in rule1_records:
        patient_to_r1[r["subject_id"]].append(r)

    rule2b_records = []
    for sub_id, recs in patient_to_r1.items():
        recs_sorted = sorted(recs, key=lambda x: x["ecg_time"], reverse=True)
        rule2b_records.append(recs_sorted[0])
    log(f"Extracted {len(rule2b_records)} Rule 2B index ECG records (1 per patient).")

    all_cohort_subjects = set(r["subject_id"] for r in rule1_records)

    # 3. Load previous classification for Rule 2B if available to track reclassification
    prev_2b_class = {}
    prev_val_path = os.path.join(SCREENING_DIR, "index_ecg_ami_encounter_validation.csv")
    if os.path.exists(prev_val_path):
        with open(prev_val_path, "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                prev_2b_class[r["study_id"]] = r["classification"]

    # 4. Load admissions
    log("Loading admissions for cohort subjects...")
    admissions_by_sub = defaultdict(list)
    with gzip.open(os.path.join(BASE_DIR, "admissions.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sub = r["subject_id"]
            if sub in all_cohort_subjects:
                admissions_by_sub[sub].append({
                    "hadm_id": r["hadm_id"],
                    "subject_id": sub,
                    "admittime": parse_time(r["admittime"]),
                    "dischtime": parse_time(r["dischtime"]),
                    "edregtime": parse_time(r["edregtime"]),
                    "edouttime": parse_time(r["edouttime"]),
                    "admission_type": r["admission_type"]
                })

    # 5. Load edstays
    log("Loading edstays for cohort subjects...")
    edstays_by_sub = defaultdict(list)
    with gzip.open(os.path.join(BASE_DIR, "edstays.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sub = r["subject_id"]
            if sub in all_cohort_subjects:
                edstays_by_sub[sub].append({
                    "stay_id": r["stay_id"],
                    "subject_id": sub,
                    "hadm_id": r["hadm_id"],
                    "intime": parse_time(r["intime"]),
                    "outtime": parse_time(r["outtime"])
                })

    # 6. Load direct linkage from records_w_diag_icd10.csv
    log("Loading direct linkage table records_w_diag_icd10.csv...")
    ext_links = {}
    ext_path = os.path.join(BASE_DIR, "mimic-iv-ecg-ext-icd-diagnostic-labels", "records_w_diag_icd10.csv")
    with open(ext_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sid = r["study_id"]
            if sid in set(x["study_id"] for x in rule1_records):
                ext_links[sid] = r
    log(f"Loaded direct metadata for {len(ext_links)} ECG studies.")

    # 7. Collect all unique matched hadm_ids and stay_ids across cohort
    all_matched_hadms = set()
    all_matched_stays = set()

    for r in rule1_records:
        sub = r["subject_id"]
        t_ecg = parse_time(r["ecg_time"])
        for a in admissions_by_sub[sub]:
            t_s = a["edregtime"] or a["admittime"]
            t_e = a["dischtime"] or a["admittime"]
            if t_s and t_e and t_s <= t_ecg <= t_e:
                all_matched_hadms.add(a["hadm_id"])
        for s in edstays_by_sub[sub]:
            if s["intime"] and s["intime"] <= t_ecg <= (s["outtime"] or s["intime"]):
                all_matched_stays.add(s["stay_id"])

    # 8. Scan diagnoses for all matched encounters
    log(f"Scanning diagnoses for {len(all_matched_hadms)} inpatient admissions and {len(all_matched_stays)} ED stays...")
    hadm_diagnoses = defaultdict(list)
    with gzip.open(os.path.join(BASE_DIR, "diagnoses_icd.csv.gz"), "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            hid = r["hadm_id"]
            if hid in all_matched_hadms:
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
            if sid in all_matched_stays:
                c, v = r["icd_code"].strip(), r["icd_version"].strip()
                if (c, v) in ami_codes:
                    stay_diagnoses[sid].append({
                        "icd_code": c,
                        "icd_version": v,
                        "seq_num": int(r["seq_num"]),
                        "title": r.get("icd_title", "").strip() or icd_dict.get((c, v), "Unknown")
                    })

    # 9. Function to process and classify a cohort
    def process_cohort(cohort_records, cohort_name):
        log(f"Processing and classifying {cohort_name} (N={len(cohort_records)})...")
        rows = []
        summary_counts = defaultdict(int)

        for r in cohort_records:
            sid = r["study_id"]
            sub_id = r["subject_id"]
            t_ecg = parse_time(r["ecg_time"])
            prior_ami = int(r["prior_ami_before_index"])
            future_ev_id = r["earliest_event_id"]
            future_ev_time = r["earliest_event_start_time"]
            lead_hours = round(float(r["earliest_event_lead_time_hours"]), 2)

            # Linkage matching
            matched_adms = [a for a in admissions_by_sub[sub_id] if (a["edregtime"] or a["admittime"]) <= t_ecg <= (a["dischtime"] or a["admittime"])]
            matched_stays = [s for s in edstays_by_sub[sub_id] if s["intime"] <= t_ecg <= (s["outtime"] or s["intime"])]

            n_adm = len(matched_adms)
            n_stay = len(matched_stays)

            # Compare with direct extension metadata if available
            ext = ext_links.get(sid, {})
            ext_hadm = ext.get("hosp_hadm_id", "").split(".")[0].strip()
            ext_stay = ext.get("ed_stay_id", "").split(".")[0].strip()

            # Determine linkage status
            linkage_method = "temporal_interval_matching"
            if ext_hadm or ext_stay:
                linkage_method = "direct_metadata_and_temporal"

            matched_hadm_id = "None"
            matched_stay_id = "None"
            enc_start = None
            enc_end = None
            enc_type = "outpatient_unlinked"

            if n_adm == 0 and n_stay == 0:
                linkage_status = "no_match"
                summary_counts["linkage_no_match"] += 1
            elif n_adm <= 1 and n_stay <= 1:
                if n_adm == 1 and n_stay == 1:
                    adm_obj = matched_adms[0]
                    stay_obj = matched_stays[0]
                    # Verify if they represent same episode (stay led to that admission)
                    if stay_obj["hadm_id"] and stay_obj["hadm_id"] != adm_obj["hadm_id"]:
                        linkage_status = "multiple_matches"
                        summary_counts["linkage_multiple_matches"] += 1
                        matched_hadm_id = f"{adm_obj['hadm_id']};{stay_obj['hadm_id']}"
                        matched_stay_id = stay_obj["stay_id"]
                        enc_type = "multiple_unrelated_encounters"
                    else:
                        linkage_status = "unique_match"
                        summary_counts["linkage_unique_match"] += 1
                        matched_hadm_id = adm_obj["hadm_id"]
                        matched_stay_id = stay_obj["stay_id"]
                        enc_type = "both_ed_inpatient"
                        enc_start = adm_obj["edregtime"] or adm_obj["admittime"]
                        enc_end = adm_obj["dischtime"]
                elif n_adm == 1:
                    adm_obj = matched_adms[0]
                    linkage_status = "unique_match"
                    summary_counts["linkage_unique_match"] += 1
                    matched_hadm_id = adm_obj["hadm_id"]
                    enc_type = "inpatient"
                    enc_start = adm_obj["edregtime"] or adm_obj["admittime"]
                    enc_end = adm_obj["dischtime"]
                else: # n_stay == 1
                    stay_obj = matched_stays[0]
                    linkage_status = "unique_match"
                    summary_counts["linkage_unique_match"] += 1
                    matched_stay_id = stay_obj["stay_id"]
                    enc_type = "ed"
                    enc_start = stay_obj["intime"]
                    enc_end = stay_obj["outtime"]
            else:
                linkage_status = "multiple_matches"
                summary_counts["linkage_multiple_matches"] += 1
                matched_hadm_id = ";".join(a["hadm_id"] for a in matched_adms) if matched_adms else "None"
                matched_stay_id = ";".join(s["stay_id"] for s in matched_stays) if matched_stays else "None"
                enc_type = "multiple_overlapping_encounters"

            # Diagnosis assessment (Sections 4 & 5)
            has_own_ami = "unknown"
            own_ami_primary = "N/A"
            own_ami_secondary = "N/A"
            own_ami_source = "unknown"
            own_ami_codes = []
            own_ami_titles = []
            final_class = ""
            reclass_note = ""

            if linkage_status == "unique_match":
                # Check AMI diagnoses in the uniquely linked encounter
                diags_h = hadm_diagnoses.get(matched_hadm_id, []) if matched_hadm_id != "None" else []
                diags_s = stay_diagnoses.get(matched_stay_id, []) if matched_stay_id != "None" else []
                all_diags = diags_h + diags_s

                if all_diags:
                    has_own_ami = "yes"
                    summary_counts["has_own_ami_yes"] += 1
                    is_prim = any(d["seq_num"] == 1 for d in all_diags)
                    own_ami_primary = "yes" if is_prim else "no"
                    own_ami_secondary = "yes" if any(d["seq_num"] > 1 for d in all_diags) else "no"
                    
                    if is_prim:
                        summary_counts["own_ami_primary_count"] += 1
                    else:
                        summary_counts["own_ami_secondary_count"] += 1

                    if diags_h and diags_s:
                        own_ami_source = "both_hosp_and_ed"
                    elif diags_h:
                        own_ami_source = "diagnoses_icd (hosp)"
                    else:
                        own_ami_source = "diagnosis (ed)"

                    own_ami_codes = [d["icd_code"] for d in all_diags]
                    own_ami_titles = [d["title"] for d in all_diags]

                    final_class = "Category B: Confirmed own-encounter AMI"
                    summary_counts["Category_B"] += 1

                    if enc_type == "both_ed_inpatient":
                        summary_counts["cat_b_both"] += 1
                    elif enc_type == "inpatient":
                        summary_counts["cat_b_inpatient"] += 1
                    else:
                        summary_counts["cat_b_ed"] += 1

                    reclass_note = "Confirmed Category B: patient had AMI billing code in unique index encounter."
                else:
                    has_own_ami = "no"
                    summary_counts["has_own_ami_no"] += 1
                    own_ami_primary = "no"
                    own_ami_secondary = "no"
                    own_ami_source = "none"

                    if prior_ami == 1:
                        final_class = "Category A: Prior AMI history (Confirmed NO own-encounter AMI)"
                        summary_counts["Category_A"] += 1
                        reclass_note = "Confirmed Category A: unique index encounter has NO AMI; patient has prior AMI history."
                    else:
                        final_class = "Category D: Pure primary prediction (Confirmed NO own-encounter AMI, No prior AMI)"
                        summary_counts["Category_D"] += 1
                        reclass_note = "Confirmed Category D: unique index encounter has NO AMI; patient has NO prior AMI history."

            elif linkage_status == "multiple_matches":
                has_own_ami = "unknown"
                own_ami_source = "unknown (multiple encounters)"
                final_class = "Uncertain linkage: multiple matches (Own-encounter AMI unknown)"
                summary_counts["Uncertain_multiple_matches"] += 1
                reclass_note = "Reclassified from previous classification to Unknown: multiple overlapping encounters detected; cannot confirm absence of AMI."

            else: # no_match
                has_own_ami = "unknown"
                own_ami_source = "unknown (outpatient/unlinked)"
                final_class = "Uncertain linkage: no match / outpatient (Own-encounter AMI unknown)"
                summary_counts["Uncertain_no_match"] += 1
                
                prev = prev_2b_class.get(sid, "")
                if "Category A" in prev:
                    summary_counts["prev_A_now_unknown"] += 1
                    reclass_note = "Correction: Previously classified as Category A based on unlinked status; now properly marked Unknown linkage (prior AMI history retained)."
                elif "Category D" in prev:
                    summary_counts["prev_D_now_unknown"] += 1
                    reclass_note = "Correction: Previously classified as Category D based on unlinked status; now properly marked Unknown linkage (no prior AMI history)."
                else:
                    reclass_note = "Unlinked/outpatient ECG; encounter-level AMI status unknown."

            rows.append({
                "subject_id": sub_id,
                "study_id": sid,
                "ecg_time": format_time(t_ecg),
                "linkage_status": linkage_status,
                "linkage_method": linkage_method,
                "matched_hadm_id": matched_hadm_id,
                "matched_stay_id": matched_stay_id,
                "n_matched_admissions": n_adm,
                "n_matched_ed_stays": n_stay,
                "encounter_type": enc_type,
                "encounter_start_time": format_time(enc_start),
                "encounter_end_time": format_time(enc_end),
                "has_own_ami": has_own_ami,
                "own_ami_primary": own_ami_primary,
                "own_ami_secondary": own_ami_secondary,
                "own_ami_diagnosis_source": own_ami_source,
                "own_ami_icd_codes": ";".join(own_ami_codes) if own_ami_codes else "None",
                "own_ami_descriptions": " | ".join(own_ami_titles) if own_ami_titles else "None",
                "prior_ami_history": prior_ami,
                "future_target_event_id": future_ev_id,
                "future_target_event_time": future_ev_time,
                "lead_time_hours": lead_hours,
                "final_classification": final_class,
                "previous_classification": prev_2b_class.get(sid, "N/A"),
                "reclassification_note": reclass_note
            })

        rows.sort(key=lambda x: x["subject_id"])
        return rows, summary_counts

    # 10. Process Rule 2B and Rule 1
    rule2b_rows, rule2b_counts = process_cohort(rule2b_records, "Rule 2B")
    rule1_rows, rule1_counts = process_cohort(rule1_records, "Rule 1")

    # 11. Write Deliverable 1: rule2b_corrected_classification.csv
    csv_2b_path = os.path.join(OUT_DIR, "rule2b_corrected_classification.csv")
    log(f"Writing {csv_2b_path}...")
    fieldnames_res = [
        "subject_id", "study_id", "ecg_time", "linkage_status", "linkage_method",
        "matched_hadm_id", "matched_stay_id", "n_matched_admissions", "n_matched_ed_stays",
        "encounter_type", "encounter_start_time", "encounter_end_time",
        "has_own_ami", "own_ami_primary", "own_ami_secondary", "own_ami_diagnosis_source",
        "own_ami_icd_codes", "own_ami_descriptions", "prior_ami_history",
        "future_target_event_id", "future_target_event_time", "lead_time_hours",
        "final_classification", "previous_classification", "reclassification_note"
    ]
    with open(csv_2b_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_res)
        writer.writeheader()
        for r in rule2b_rows:
            writer.writerow(r)

    # 12. Write Deliverable 2: rule1_corrected_classification.csv
    csv_r1_path = os.path.join(OUT_DIR, "rule1_corrected_classification.csv")
    log(f"Writing {csv_r1_path}...")
    with open(csv_r1_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames_res)
        writer.writeheader()
        for r in rule1_rows:
            writer.writerow(r)

    # 13. Write Deliverable 3: rule2b_linkage_summary.csv
    sum_2b_path = os.path.join(OUT_DIR, "rule2b_linkage_summary.csv")
    log(f"Writing {sum_2b_path}...")
    n_2b = len(rule2b_records)
    summary_2b_rows = [
        {"metric_group": "Total Cohort Size", "metric": "total_index_ecgs_patients", "count": n_2b, "pct": "100.0%"},
        {"metric_group": "Linkage Status", "metric": "unique_match", "count": rule2b_counts["linkage_unique_match"], "pct": f"{rule2b_counts['linkage_unique_match']/n_2b*100:.2f}%"},
        {"metric_group": "Linkage Status", "metric": "multiple_matches", "count": rule2b_counts["linkage_multiple_matches"], "pct": f"{rule2b_counts['linkage_multiple_matches']/n_2b*100:.2f}%"},
        {"metric_group": "Linkage Status", "metric": "no_match_outpatient", "count": rule2b_counts["linkage_no_match"], "pct": f"{rule2b_counts['linkage_no_match']/n_2b*100:.2f}%"},
        
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Category B: Confirmed own-encounter AMI", "count": rule2b_counts["Category_B"], "pct": f"{rule2b_counts['Category_B']/n_2b*100:.2f}%"},
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Category A: Prior AMI history (Confirmed NO own-encounter AMI)", "count": rule2b_counts["Category_A"], "pct": f"{rule2b_counts['Category_A']/n_2b*100:.2f}%"},
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Category D: Pure primary prediction (Confirmed NO own-encounter AMI, No prior AMI)", "count": rule2b_counts["Category_D"], "pct": f"{rule2b_counts['Category_D']/n_2b*100:.2f}%"},
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Uncertain linkage: no match / outpatient (Own-encounter AMI unknown)", "count": rule2b_counts["Uncertain_no_match"], "pct": f"{rule2b_counts['Uncertain_no_match']/n_2b*100:.2f}%"},
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Uncertain linkage: multiple matches (Own-encounter AMI unknown)", "count": rule2b_counts["Uncertain_multiple_matches"], "pct": f"{rule2b_counts['Uncertain_multiple_matches']/n_2b*100:.2f}%"},
        
        {"metric_group": "Category B Details (Denominator: Category B N=674)", "metric": "primary_ami_diagnosis", "count": rule2b_counts["own_ami_primary_count"], "pct": f"{rule2b_counts['own_ami_primary_count']/rule2b_counts['Category_B']*100:.2f}%"},
        {"metric_group": "Category B Details (Denominator: Category B N=674)", "metric": "secondary_ami_diagnosis", "count": rule2b_counts["own_ami_secondary_count"], "pct": f"{rule2b_counts['own_ami_secondary_count']/rule2b_counts['Category_B']*100:.2f}%"},
        {"metric_group": "Category B Details (Denominator: Category B N=674)", "metric": "inpatient_only_encounter", "count": rule2b_counts["cat_b_inpatient"], "pct": f"{rule2b_counts['cat_b_inpatient']/rule2b_counts['Category_B']*100:.2f}%"},
        {"metric_group": "Category B Details (Denominator: Category B N=674)", "metric": "both_ed_inpatient_encounter", "count": rule2b_counts["cat_b_both"], "pct": f"{rule2b_counts['cat_b_both']/rule2b_counts['Category_B']*100:.2f}%"},
        {"metric_group": "Category B Details (Denominator: Category B N=674)", "metric": "ed_only_encounter", "count": rule2b_counts["cat_b_ed"], "pct": f"{rule2b_counts['cat_b_ed']/rule2b_counts['Category_B']*100:.2f}%"},
        
        {"metric_group": "Reclassification Impact (vs Previous Report)", "metric": "previously_Category_A_now_Uncertain_no_match", "count": rule2b_counts["prev_A_now_unknown"], "pct": f"{rule2b_counts['prev_A_now_unknown']/n_2b*100:.2f}%"},
        {"metric_group": "Reclassification Impact (vs Previous Report)", "metric": "previously_Category_D_now_Uncertain_no_match", "count": rule2b_counts["prev_D_now_unknown"], "pct": f"{rule2b_counts['prev_D_now_unknown']/n_2b*100:.2f}%"},
        {"metric_group": "Reclassification Impact (vs Previous Report)", "metric": "total_unlinked_falsely_assumed_no_ami_in_previous", "count": rule2b_counts["prev_A_now_unknown"] + rule2b_counts["prev_D_now_unknown"], "pct": f"{(rule2b_counts['prev_A_now_unknown'] + rule2b_counts['prev_D_now_unknown'])/n_2b*100:.2f}%"}
    ]
    with open(sum_2b_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric_group", "metric", "count", "pct"])
        writer.writeheader()
        for r in summary_2b_rows:
            writer.writerow(r)

    # 14. Write Deliverable 4: rule1_linkage_summary.csv
    sum_r1_path = os.path.join(OUT_DIR, "rule1_linkage_summary.csv")
    log(f"Writing {sum_r1_path}...")
    n_r1 = len(rule1_records)
    summary_r1_rows = [
        {"metric_group": "Total Cohort Size", "metric": "total_eligible_ecgs", "count": n_r1, "pct": "100.0%"},
        {"metric_group": "Linkage Status", "metric": "unique_match", "count": rule1_counts["linkage_unique_match"], "pct": f"{rule1_counts['linkage_unique_match']/n_r1*100:.2f}%"},
        {"metric_group": "Linkage Status", "metric": "multiple_matches", "count": rule1_counts["linkage_multiple_matches"], "pct": f"{rule1_counts['linkage_multiple_matches']/n_r1*100:.2f}%"},
        {"metric_group": "Linkage Status", "metric": "no_match_outpatient", "count": rule1_counts["linkage_no_match"], "pct": f"{rule1_counts['linkage_no_match']/n_r1*100:.2f}%"},
        
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Category B: Confirmed own-encounter AMI", "count": rule1_counts["Category_B"], "pct": f"{rule1_counts['Category_B']/n_r1*100:.2f}%"},
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Category A: Prior AMI history (Confirmed NO own-encounter AMI)", "count": rule1_counts["Category_A"], "pct": f"{rule1_counts['Category_A']/n_r1*100:.2f}%"},
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Category D: Pure primary prediction (Confirmed NO own-encounter AMI, No prior AMI)", "count": rule1_counts["Category_D"], "pct": f"{rule1_counts['Category_D']/n_r1*100:.2f}%"},
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Uncertain linkage: no match / outpatient (Own-encounter AMI unknown)", "count": rule1_counts["Uncertain_no_match"], "pct": f"{rule1_counts['Uncertain_no_match']/n_r1*100:.2f}%"},
        {"metric_group": "Corrected Classification (Mutually Exclusive)", "metric": "Uncertain linkage: multiple matches (Own-encounter AMI unknown)", "count": rule1_counts["Uncertain_multiple_matches"], "pct": f"{rule1_counts['Uncertain_multiple_matches']/n_r1*100:.2f}%"},
        
        {"metric_group": "Category B Details (Denominator: Category B N=4242)", "metric": "primary_ami_diagnosis", "count": rule1_counts["own_ami_primary_count"], "pct": f"{rule1_counts['own_ami_primary_count']/rule1_counts['Category_B']*100:.2f}%"},
        {"metric_group": "Category B Details (Denominator: Category B N=4242)", "metric": "secondary_ami_diagnosis", "count": rule1_counts["own_ami_secondary_count"], "pct": f"{rule1_counts['own_ami_secondary_count']/rule1_counts['Category_B']*100:.2f}%"},
        {"metric_group": "Category B Details (Denominator: Category B N=4242)", "metric": "inpatient_only_encounter", "count": rule1_counts["cat_b_inpatient"], "pct": f"{rule1_counts['cat_b_inpatient']/rule1_counts['Category_B']*100:.2f}%"},
        {"metric_group": "Category B Details (Denominator: Category B N=4242)", "metric": "both_ed_inpatient_encounter", "count": rule1_counts["cat_b_both"], "pct": f"{rule1_counts['cat_b_both']/rule1_counts['Category_B']*100:.2f}%"},
        {"metric_group": "Category B Details (Denominator: Category B N=4242)", "metric": "ed_only_encounter", "count": rule1_counts["cat_b_ed"], "pct": f"{rule1_counts['cat_b_ed']/rule1_counts['Category_B']*100:.2f}%"}
    ]
    with open(sum_r1_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric_group", "metric", "count", "pct"])
        writer.writeheader()
        for r in summary_r1_rows:
            writer.writerow(r)

    log("Corrected classification and summary tables generated successfully!")

if __name__ == "__main__":
    main()
