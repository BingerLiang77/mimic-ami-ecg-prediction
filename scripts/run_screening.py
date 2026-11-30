#!/usr/bin/env python3
"""
MIMIC-IV AMI Cohort Screening and Retrospective ECG Matching Pipeline
Implements the Task Specification Sections 1-12.
"""

import os
import sys
import csv
import gzip
import time
from datetime import datetime, timedelta
from collections import defaultdict

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("MIMIC_DATA_DIR", "./mimic_data")
OUT_DIR = os.environ.get("AMI_PROJECT_DIR", ".")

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

# ---------------------------------------------------------------------------
# Step 1: Dynamic Troponin Item Mapping (Section 6)
# ---------------------------------------------------------------------------
def get_troponin_mapping():
    log("Step 1: Identifying troponin lab items from d_labitems.csv.gz...")
    mapping_path = os.path.join(OUT_DIR, "troponin_item_mapping.csv")
    d_labitems_path = os.path.join(DATA_DIR, "d_labitems.csv.gz")
    
    selected_items = {}
    with gzip.open(d_labitems_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            lbl = r["label"].lower()
            if "troponin" in lbl:
                selected_items[r["itemid"]] = {
                    "itemid": r["itemid"],
                    "label": r["label"],
                    "fluid": r.get("fluid", ""),
                    "category": r.get("category", ""),
                    "reason_for_inclusion": "Specific cardiac biomarker for myocardial injury per SAP Section 6"
                }
    
    log(f"Found {len(selected_items)} troponin item IDs: {list(selected_items.keys())}")
    with open(mapping_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["itemid", "label", "fluid", "category", "reason_for_inclusion"])
        writer.writeheader()
        for item in selected_items.values():
            writer.writerow(item)
            log(f"  Item {item['itemid']}: {item['label']} ({item['fluid']}, {item['category']})")
    
    return selected_items

# ---------------------------------------------------------------------------
# Step 2: Load ICD Dictionary & Define AMI Codes (Section 3 & 4)
# ---------------------------------------------------------------------------
def load_icd_dictionary():
    log("Step 2: Loading ICD dictionary from d_icd_diagnoses.csv.gz...")
    d_icd_path = os.path.join(DATA_DIR, "d_icd_diagnoses.csv.gz")
    icd_dict = {}
    ami_codes = set()
    
    with gzip.open(d_icd_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            code = r["icd_code"].strip()
            ver = r["icd_version"].strip()
            title = r["long_title"].strip()
            key = (code, ver)
            icd_dict[key] = title
            
            # Check AMI definition: ICD-10 I21/I22, ICD-9 410
            if ver == "10" and (code.startswith("I21") or code.startswith("I22")):
                ami_codes.add(key)
            elif ver == "9" and code.startswith("410"):
                ami_codes.add(key)
                
    log(f"Loaded {len(icd_dict)} total ICD definitions; {len(ami_codes)} defined as AMI codes.")
    return icd_dict, ami_codes

# ---------------------------------------------------------------------------
# Step 3: Extract Inpatient AMI Encounters (Section 3)
# ---------------------------------------------------------------------------
def extract_inpatient_ami(ami_codes, icd_dict):
    log("Step 3: Extracting Inpatient AMI candidate encounters...")
    # Load admissions
    adm_path = os.path.join(DATA_DIR, "admissions.csv.gz")
    admissions = {}
    with gzip.open(adm_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            admissions[r["hadm_id"]] = {
                "subject_id": r["subject_id"],
                "hadm_id": r["hadm_id"],
                "admittime": parse_time(r["admittime"]),
                "dischtime": parse_time(r["dischtime"]),
                "admission_type": r["admission_type"],
                "hospital_expire_flag": r["hospital_expire_flag"]
            }
    log(f"Loaded {len(admissions)} total inpatient admissions.")
    
    # Scan diagnoses_icd
    diag_path = os.path.join(DATA_DIR, "diagnoses_icd.csv.gz")
    inpatient_ami_encounters = defaultdict(lambda: {
        "subject_id": "",
        "hadm_id": "",
        "icd_codes": set(),
        "icd_titles": set(),
        "admittime": None,
        "dischtime": None,
        "admission_type": "",
        "hospital_expire_flag": ""
    })
    
    with gzip.open(diag_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            code = r["icd_code"].strip()
            ver = r["icd_version"].strip()
            if (code, ver) in ami_codes:
                hadm_id = r["hadm_id"]
                sub_id = r["subject_id"]
                rec = inpatient_ami_encounters[hadm_id]
                rec["subject_id"] = sub_id
                rec["hadm_id"] = hadm_id
                rec["icd_codes"].add(f"ICD{ver}:{code}")
                title = icd_dict.get((code, ver), "Unknown")
                rec["icd_titles"].add(title)
                
                if hadm_id in admissions:
                    adm = admissions[hadm_id]
                    rec["admittime"] = adm["admittime"]
                    rec["dischtime"] = adm["dischtime"]
                    rec["admission_type"] = adm["admission_type"]
                    rec["hospital_expire_flag"] = adm["hospital_expire_flag"]
                    
    log(f"Identified {len(inpatient_ami_encounters)} Inpatient AMI encounters across {len(set(v['subject_id'] for v in inpatient_ami_encounters.values()))} unique patients.")
    return inpatient_ami_encounters, admissions

# ---------------------------------------------------------------------------
# Step 4: Extract ED AMI Encounters (Section 4)
# ---------------------------------------------------------------------------
def extract_ed_ami(ami_codes, icd_dict):
    log("Step 4: Extracting ED AMI candidate encounters...")
    # Load edstays
    edstays_path = os.path.join(DATA_DIR, "edstays.csv.gz")
    edstays = {}
    with gzip.open(edstays_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            edstays[r["stay_id"]] = {
                "subject_id": r["subject_id"],
                "hadm_id": r["hadm_id"],
                "stay_id": r["stay_id"],
                "intime": parse_time(r["intime"]),
                "outtime": parse_time(r["outtime"]),
                "disposition": r["disposition"]
            }
    log(f"Loaded {len(edstays)} total ED stays.")
    
    # Scan ed diagnosis
    ed_diag_path = os.path.join(DATA_DIR, "diagnosis.csv.gz")
    ed_ami_encounters = defaultdict(lambda: {
        "subject_id": "",
        "stay_id": "",
        "hadm_id": "",
        "icd_codes": set(),
        "icd_titles": set(),
        "intime": None,
        "outtime": None,
        "disposition": ""
    })
    
    with gzip.open(ed_diag_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            code = r["icd_code"].strip()
            ver = r["icd_version"].strip()
            if (code, ver) in ami_codes:
                stay_id = r["stay_id"]
                sub_id = r["subject_id"]
                title = r.get("icd_title", "").strip() or icd_dict.get((code, ver), "Unknown")
                rec = ed_ami_encounters[stay_id]
                rec["subject_id"] = sub_id
                rec["stay_id"] = stay_id
                rec["icd_codes"].add(f"ICD{ver}:{code}")
                rec["icd_titles"].add(title)
                
                if stay_id in edstays:
                    stay = edstays[stay_id]
                    rec["hadm_id"] = stay["hadm_id"]
                    rec["intime"] = stay["intime"]
                    rec["outtime"] = stay["outtime"]
                    rec["disposition"] = stay["disposition"]
                    
    log(f"Identified {len(ed_ami_encounters)} ED AMI encounters across {len(set(v['subject_id'] for v in ed_ami_encounters.values()))} unique patients.")
    return ed_ami_encounters, edstays

# ---------------------------------------------------------------------------
# Step 5: Deduplicate AMI Events (Section 5)
# ---------------------------------------------------------------------------
def deduplicate_ami_events(inpatient_ami, ed_ami):
    log("Step 5: Deduplicating Inpatient and ED AMI candidate events...")
    
    # Build indexing by subject_id
    patient_inpatient = defaultdict(list)
    for hadm_id, rec in inpatient_ami.items():
        patient_inpatient[rec["subject_id"]].append(rec)
        
    patient_ed = defaultdict(list)
    for stay_id, rec in ed_ami.items():
        patient_ed[rec["subject_id"]].append(rec)
        
    all_patients = set(patient_inpatient.keys()) | set(patient_ed.keys())
    
    deduplicated_events = []
    event_counter = 0
    overlapping_episodes_count = 0
    
    for sub_id in all_patients:
        in_recs = patient_inpatient.get(sub_id, [])
        ed_recs = patient_ed.get(sub_id, [])
        
        matched_ed_stays = set()
        matched_in_hadms = set()
        
        # Link by hadm_id or temporal overlap
        for in_rec in in_recs:
            in_hadm = in_rec["hadm_id"]
            adm_time = in_rec["admittime"]
            dis_time = in_rec["dischtime"]
            
            matching_eds = []
            for ed_rec in ed_recs:
                ed_stay = ed_rec["stay_id"]
                if ed_stay in matched_ed_stays:
                    continue
                
                is_match = False
                # 1. Direct hadm_id match
                if ed_rec["hadm_id"] and ed_rec["hadm_id"] == in_hadm:
                    is_match = True
                # 2. Temporal overlap / within 24h
                elif adm_time and ed_rec["intime"] and ed_rec["outtime"]:
                    ed_in = ed_rec["intime"]
                    ed_out = ed_rec["outtime"]
                    if (ed_in <= dis_time if dis_time else True) and (ed_out >= adm_time - timedelta(hours=24)):
                        is_match = True
                        
                if is_match:
                    matching_eds.append(ed_rec)
                    matched_ed_stays.add(ed_stay)
                    
            if matching_eds:
                overlapping_episodes_count += len(matching_eds)
                matched_in_hadms.add(in_hadm)
                event_counter += 1
                
                # Combine times
                start_times = [adm_time] + [e["intime"] for e in matching_eds if e["intime"]]
                end_times = [dis_time] + [e["outtime"] for e in matching_eds if e["outtime"]]
                
                valid_starts = [t for t in start_times if t is not None]
                valid_ends = [t for t in end_times if t is not None]
                
                event_start = min(valid_starts) if valid_starts else adm_time
                event_end = max(valid_ends) if valid_ends else dis_time
                
                all_codes = set(in_rec["icd_codes"])
                all_titles = set(in_rec["icd_titles"])
                ed_stay_ids = [e["stay_id"] for e in matching_eds]
                for e in matching_eds:
                    all_codes.update(e["icd_codes"])
                    all_titles.update(e["icd_titles"])
                    
                deduplicated_events.append({
                    "event_id": f"AMI_EVT_{event_counter:06d}",
                    "subject_id": sub_id,
                    "event_source": "both",
                    "hadm_id": in_hadm,
                    "stay_id": ";".join(ed_stay_ids),
                    "event_start_time": event_start,
                    "event_end_time": event_end,
                    "inpatient_admittime": adm_time,
                    "ed_intime": min([e["intime"] for e in matching_eds if e["intime"]], default=None),
                    "icd_codes": "; ".join(sorted(all_codes)),
                    "icd_titles": " | ".join(sorted(all_titles)),
                    "admission_type": in_rec["admission_type"],
                    "hospital_expire_flag": in_rec["hospital_expire_flag"]
                })
            else:
                # Inpatient only
                event_counter += 1
                matched_in_hadms.add(in_hadm)
                deduplicated_events.append({
                    "event_id": f"AMI_EVT_{event_counter:06d}",
                    "subject_id": sub_id,
                    "event_source": "inpatient",
                    "hadm_id": in_hadm,
                    "stay_id": "",
                    "event_start_time": adm_time,
                    "event_end_time": dis_time,
                    "inpatient_admittime": adm_time,
                    "ed_intime": None,
                    "icd_codes": "; ".join(sorted(in_rec["icd_codes"])),
                    "icd_titles": " | ".join(sorted(in_rec["icd_titles"])),
                    "admission_type": in_rec["admission_type"],
                    "hospital_expire_flag": in_rec["hospital_expire_flag"]
                })
                
        # Remaining ED only
        for ed_rec in ed_recs:
            if ed_rec["stay_id"] not in matched_ed_stays:
                event_counter += 1
                deduplicated_events.append({
                    "event_id": f"AMI_EVT_{event_counter:06d}",
                    "subject_id": sub_id,
                    "event_source": "ed",
                    "hadm_id": ed_rec["hadm_id"],
                    "stay_id": ed_rec["stay_id"],
                    "event_start_time": ed_rec["intime"],
                    "event_end_time": ed_rec["outtime"],
                    "inpatient_admittime": None,
                    "ed_intime": ed_rec["intime"],
                    "icd_codes": "; ".join(sorted(ed_rec["icd_codes"])),
                    "icd_titles": " | ".join(sorted(ed_rec["icd_titles"])),
                    "admission_type": "",
                    "hospital_expire_flag": ""
                })
                
    log(f"Deduplication complete: {len(deduplicated_events)} candidate AMI events identified.")
    log(f"  Overlapping episodes: {overlapping_episodes_count}")
    return deduplicated_events

# ---------------------------------------------------------------------------
# Step 6: Retrieve & Link Troponin Measurements (Section 6)
# ---------------------------------------------------------------------------
def process_troponin_measurements(deduplicated_events, troponin_items):
    log("Step 6: Scanning labevents.csv (18.4GB) for troponin measurements...")
    ami_subjects = set(e["subject_id"] for e in deduplicated_events)
    target_itemids = set(str(k) for k in troponin_items.keys())
    
    lab_path = os.path.join(DATA_DIR, "labevents.csv")
    t0 = time.time()
    
    patient_troponins = defaultdict(list)
    scanned_lines = 0
    matched_lines = 0
    
    with open(lab_path, "rt", encoding="utf-8", buffering=1024*1024*16) as f:
        reader = csv.DictReader(f)
        for r in reader:
            scanned_lines += 1
            if scanned_lines % 20000000 == 0:
                elapsed = time.time() - t0
                log(f"  Scanned {scanned_lines:,} lines ({scanned_lines/elapsed:.0f} lines/sec), found {matched_lines} relevant troponin records...")
                
            itemid = r["itemid"]
            if itemid in target_itemids:
                sub_id = r["subject_id"]
                if sub_id in ami_subjects:
                    matched_lines += 1
                    val_num = None
                    if r["valuenum"]:
                        try:
                            val_num = float(r["valuenum"])
                        except ValueError:
                            pass
                            
                    ref_up = None
                    if r["ref_range_upper"]:
                        try:
                            ref_up = float(r["ref_range_upper"])
                        except ValueError:
                            pass
                            
                    patient_troponins[sub_id].append({
                        "hadm_id": r["hadm_id"],
                        "itemid": itemid,
                        "charttime": parse_time(r["charttime"]),
                        "storetime": parse_time(r["storetime"]),
                        "valuenum": val_num,
                        "valueuom": r.get("valueuom", ""),
                        "ref_range_lower": r.get("ref_range_lower", ""),
                        "ref_range_upper": ref_up,
                        "flag": r.get("flag", ""),
                        "comments": r.get("comments", "")
                    })
                    
    elapsed = time.time() - t0
    log(f"Finished scanning {scanned_lines:,} labevents in {elapsed:.1f}s. Extracted {matched_lines} troponin records for AMI subjects.")
    
    # Link troponin to deduplicated events
    log("Linking troponin measurements to candidate AMI events...")
    for ev in deduplicated_events:
        sub_id = ev["subject_id"]
        ev_start = ev["event_start_time"]
        ev_end = ev["event_end_time"]
        ev_hadm = ev["hadm_id"]
        
        cand_trops = patient_troponins.get(sub_id, [])
        linked = []
        for tr in cand_trops:
            t_chart = tr["charttime"]
            if not t_chart:
                continue
                
            is_match = False
            if ev_hadm and tr["hadm_id"] and tr["hadm_id"] == ev_hadm:
                is_match = True
            elif ev_start and (ev_start - timedelta(hours=24) <= t_chart <= (ev_end + timedelta(hours=24) if ev_end else ev_start + timedelta(days=7))):
                is_match = True
                
            if is_match:
                linked.append(tr)
                
        if linked:
            linked.sort(key=lambda x: x["charttime"])
            ev["troponin_available"] = 1
            ev["troponin_count"] = len(linked)
            ev["earliest_troponin_charttime"] = linked[0]["charttime"]
            ev["latest_troponin_charttime"] = linked[-1]["charttime"]
            ev["earliest_troponin_storetime"] = min([x["storetime"] for x in linked if x["storetime"]], default=None)
            
            valid_vals = [x["valuenum"] for x in linked if x["valuenum"] is not None]
            ev["max_troponin_valuenum"] = max(valid_vals) if valid_vals else ""
            
            exceeds = 0
            for x in linked:
                if x["flag"] and "abnormal" in x["flag"].lower():
                    exceeds = 1
                    break
                if x["valuenum"] is not None and x["ref_range_upper"] is not None and x["valuenum"] > x["ref_range_upper"]:
                    exceeds = 1
                    break
                if x["comments"] and ("suggests acute mi" in x["comments"].lower() or "suggests acute" in x["comments"].lower()):
                    exceeds = 1
                    break
            ev["troponin_exceeds_upper_limit"] = exceeds
            ev["linked_troponins"] = linked
        else:
            ev["troponin_available"] = 0
            ev["troponin_count"] = 0
            ev["earliest_troponin_charttime"] = None
            ev["latest_troponin_charttime"] = None
            ev["earliest_troponin_storetime"] = None
            ev["max_troponin_valuenum"] = ""
            ev["troponin_exceeds_upper_limit"] = 0
            ev["linked_troponins"] = []
            
    return patient_troponins

# ---------------------------------------------------------------------------
# Step 7 & 9: Load ECG Metadata, Link 30-Day ECGs & Check Prior AMI
# ---------------------------------------------------------------------------
def match_ecgs_and_prior_ami(deduplicated_events):
    log("Step 7 & 9: Loading ECG metadata from machine_measurements.csv...")
    ecg_path = os.path.join(DATA_DIR, "mimic-iv-ecg", "machine_measurements.csv")
    
    patient_events = defaultdict(list)
    for ev in deduplicated_events:
        patient_events[ev["subject_id"]].append(ev)
        
    ami_subjects = set(patient_events.keys())
    
    patient_ecgs = defaultdict(list)
    total_ecgs_loaded = 0
    with open(ecg_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            sub_id = r["subject_id"]
            if sub_id in ami_subjects:
                t_ecg = parse_time(r["ecg_time"])
                if t_ecg:
                    patient_ecgs[sub_id].append({
                        "subject_id": sub_id,
                        "study_id": r["study_id"],
                        "ecg_time": t_ecg,
                        "cart_id": r.get("cart_id", "")
                    })
                    total_ecgs_loaded += 1
                    
    log(f"Loaded {total_ecgs_loaded} ECG records for {len(patient_ecgs)} AMI patients.")
    
    log("Performing 30-day retrospective ECG matching (Analysis A)...")
    matched_ecg_rows = []
    
    for ev in deduplicated_events:
        sub_id = ev["subject_id"]
        ev_id = ev["event_id"]
        ev_start = ev["event_start_time"]
        
        if not ev_start:
            ev["ecg_count_30d"] = 0
            ev["time_to_most_recent_ecg_days"] = ""
            continue
            
        window_start = ev_start - timedelta(days=30)
        
        cands = patient_ecgs.get(sub_id, [])
        eligible = []
        for ecg in cands:
            t = ecg["ecg_time"]
            if window_start <= t < ev_start:
                eligible.append(ecg)
                
        ev["ecg_count_30d"] = len(eligible)
        
        if eligible:
            eligible.sort(key=lambda x: x["ecg_time"], reverse=True)
            most_recent = eligible[0]
            dt_days = (ev_start - most_recent["ecg_time"]).total_seconds() / 86400.0
            ev["time_to_most_recent_ecg_days"] = round(dt_days, 4)
            
            for ecg in eligible:
                ecg_t = ecg["ecg_time"]
                days_before = (ev_start - ecg_t).total_seconds() / 86400.0
                
                # Check prior AMI history before THIS index ECG (Section 9)
                has_prior_ami = 0
                for earlier_ev in patient_events[sub_id]:
                    if earlier_ev["event_id"] != ev_id:
                        if earlier_ev["event_start_time"] and earlier_ev["event_start_time"] < ecg_t:
                            has_prior_ami = 1
                            break
                            
                matched_ecg_rows.append({
                    "subject_id": sub_id,
                    "event_id": ev_id,
                    "study_id": ecg["study_id"],
                    "ecg_time": format_time(ecg_t),
                    "event_start_time": format_time(ev_start),
                    "days_before_event": round(days_before, 4),
                    "event_source": ev["event_source"],
                    "prior_ami_before_index": has_prior_ami
                })
        else:
            ev["time_to_most_recent_ecg_days"] = ""
            
    log(f"Matched {len(matched_ecg_rows)} eligible ECG records in preceding 30 days.")
    return matched_ecg_rows, patient_ecgs

# ---------------------------------------------------------------------------
# Step 8: Sensitivity Analyses (Section 8)
# ---------------------------------------------------------------------------
def run_sensitivity_analyses(deduplicated_events, patient_ecgs):
    log("Step 8: Running sensitivity analyses (Analysis B & Analysis C)...")
    
    # Analysis B: Earliest troponin charttime proxy
    analysis_b_ecg_count = 0
    analysis_b_events_with_ecg = 0
    analysis_b_patients_with_ecg = set()
    events_with_troponin = 0
    
    # Analysis C: Inpatient ECGs before first troponin during same encounter
    analysis_c_ecg_count = 0
    analysis_c_events_with_ecg = 0
    analysis_c_patients_with_ecg = set()
    
    for ev in deduplicated_events:
        sub_id = ev["subject_id"]
        cands = patient_ecgs.get(sub_id, [])
        
        t_trop = ev.get("earliest_troponin_charttime")
        if t_trop:
            events_with_troponin += 1
            # Analysis B: [t_trop - 30d, t_trop)
            w_start_b = t_trop - timedelta(days=30)
            eligible_b = [x for x in cands if w_start_b <= x["ecg_time"] < t_trop]
            if eligible_b:
                analysis_b_events_with_ecg += 1
                analysis_b_ecg_count += len(eligible_b)
                analysis_b_patients_with_ecg.add(sub_id)
                
            # Analysis C: Inpatient admission with ECG between admittime and first troponin
            t_adm = ev.get("inpatient_admittime")
            if t_adm and t_adm < t_trop:
                eligible_c = [x for x in cands if t_adm <= x["ecg_time"] < t_trop]
                if eligible_c:
                    analysis_c_events_with_ecg += 1
                    analysis_c_ecg_count += len(eligible_c)
                    analysis_c_patients_with_ecg.add(sub_id)
                    
    log("Sensitivity Analysis Results:")
    log(f"  Analysis B (Earliest Troponin Proxy): {analysis_b_ecg_count} ECGs, {len(analysis_b_patients_with_ecg)} patients across {analysis_b_events_with_ecg} events.")
    log(f"  Analysis C (Pre-Troponin Inpatient ECGs): {analysis_c_ecg_count} ECGs, {len(analysis_c_patients_with_ecg)} patients across {analysis_c_events_with_ecg} events.")
    
    return {
        "analysis_b_ecgs": analysis_b_ecg_count,
        "analysis_b_events": analysis_b_events_with_ecg,
        "analysis_b_patients": len(analysis_b_patients_with_ecg),
        "analysis_c_ecgs": analysis_c_ecg_count,
        "analysis_c_events": analysis_c_events_with_ecg,
        "analysis_c_patients": len(analysis_c_patients_with_ecg),
        "events_with_troponin": events_with_troponin
    }

# ---------------------------------------------------------------------------
# Step 10 & 11: Quality Checks & Serializing Deliverables (Section 10 & 11)
# ---------------------------------------------------------------------------
def run_quality_checks_and_save(deduplicated_events, matched_ecg_rows, sensitivity_res, inpatient_ami, ed_ami):
    log("Step 10 & 11: Performing Quality Checks and Writing Deliverable Files...")
    
    qc_results = {}
    
    # 1. Null subject IDs or timestamps in events
    null_events = sum(1 for e in deduplicated_events if not e["subject_id"] or not e["event_start_time"])
    qc_results["QC1_null_events"] = "PASSED" if null_events == 0 else f"FAILED ({null_events} nulls)"
    
    # 2. Duplicate ECG study IDs within same event
    event_ecg_pairs = set()
    dups = 0
    for r in matched_ecg_rows:
        pair = (r["event_id"], r["study_id"])
        if pair in event_ecg_pairs:
            dups += 1
        event_ecg_pairs.add(pair)
    qc_results["QC2_duplicate_ecg_per_event"] = "PASSED" if dups == 0 else f"FAILED ({dups} duplicates)"
    
    # 3. Matched ECG subject matches event subject
    ev_subj_map = {e["event_id"]: e["subject_id"] for e in deduplicated_events}
    subj_mismatch = sum(1 for r in matched_ecg_rows if ev_subj_map.get(r["event_id"]) != r["subject_id"])
    qc_results["QC3_subject_mismatch"] = "PASSED" if subj_mismatch == 0 else f"FAILED ({subj_mismatch} mismatches)"
    
    # 4. Matched ECG strictly before event start time
    not_before = sum(1 for r in matched_ecg_rows if parse_time(r["ecg_time"]) >= parse_time(r["event_start_time"]))
    qc_results["QC4_ecg_strictly_before_event"] = "PASSED" if not_before == 0 else f"FAILED ({not_before} not before)"
    
    # 5. Interval in [0, 30.0] days
    out_of_range = sum(1 for r in matched_ecg_rows if r["days_before_event"] < 0 or r["days_before_event"] > 30.0)
    qc_results["QC5_interval_within_30d"] = "PASSED" if out_of_range == 0 else f"FAILED ({out_of_range} out of range)"
    
    # 6. Multiple events linked to single ECG
    ecg_to_events = defaultdict(set)
    for r in matched_ecg_rows:
        ecg_to_events[r["study_id"]].add(r["event_id"])
    multi_event_ecgs = sum(1 for evs in ecg_to_events.values() if len(evs) > 1)
    qc_results["QC6_multi_event_linked_ecgs"] = f"INFO: {multi_event_ecgs} ECGs linked to >1 distinct AMI events (due to recurrent AMI episodes)"
    
    for k, v in qc_results.items():
        log(f"  [QUALITY CHECK] {k}: {v}")
        
    # Write Deliverable B: ami_candidate_events.csv
    events_csv_path = os.path.join(OUT_DIR, "ami_candidate_events.csv")
    log(f"Writing {events_csv_path}...")
    event_fields = [
        "event_id", "subject_id", "event_source", "hadm_id", "stay_id",
        "event_start_time", "event_end_time", "inpatient_admittime", "ed_intime",
        "icd_codes", "icd_titles", "admission_type", "hospital_expire_flag",
        "troponin_available", "troponin_count", "earliest_troponin_charttime",
        "latest_troponin_charttime", "earliest_troponin_storetime",
        "max_troponin_valuenum", "troponin_exceeds_upper_limit",
        "ecg_count_30d", "time_to_most_recent_ecg_days"
    ]
    with open(events_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=event_fields)
        writer.writeheader()
        for ev in deduplicated_events:
            row = {k: ev.get(k, "") for k in event_fields}
            row["event_start_time"] = format_time(row["event_start_time"])
            row["event_end_time"] = format_time(row["event_end_time"])
            row["inpatient_admittime"] = format_time(row["inpatient_admittime"])
            row["ed_intime"] = format_time(row["ed_intime"])
            row["earliest_troponin_charttime"] = format_time(row["earliest_troponin_charttime"])
            row["latest_troponin_charttime"] = format_time(row["latest_troponin_charttime"])
            row["earliest_troponin_storetime"] = format_time(row["earliest_troponin_storetime"])
            writer.writerow(row)
            
    # Write Deliverable C: ami_pre_event_ecgs.csv
    ecgs_csv_path = os.path.join(OUT_DIR, "ami_pre_event_ecgs.csv")
    log(f"Writing {ecgs_csv_path}...")
    ecg_fields = [
        "subject_id", "event_id", "study_id", "ecg_time", "event_start_time",
        "days_before_event", "event_source", "prior_ami_before_index"
    ]
    with open(ecgs_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ecg_fields)
        writer.writeheader()
        for r in matched_ecg_rows:
            writer.writerow(r)
            
    # Compute Aggregates for Deliverable A: ami_ecg_cohort_screening_summary.csv
    inpatient_patients = set(v["subject_id"] for v in inpatient_ami.values())
    ed_patients = set(v["subject_id"] for v in ed_ami.values())
    all_unique_patients = inpatient_patients | ed_patients
    
    patient_ecg_counts = defaultdict(int)
    for r in matched_ecg_rows:
        patient_ecg_counts[r["subject_id"]] += 1
        
    pts_ge_1 = len(patient_ecg_counts)
    pts_ge_2 = sum(1 for c in patient_ecg_counts.values() if c >= 2)
    pts_ge_3 = sum(1 for c in patient_ecg_counts.values() if c >= 3)
    
    pts_with_trop = len(set(e["subject_id"] for e in deduplicated_events if e["troponin_available"] == 1))
    
    pts_with_prior_ami = len(set(r["subject_id"] for r in matched_ecg_rows if r["prior_ami_before_index"] == 1))
    pts_without_prior_ami = pts_ge_1 - pts_with_prior_ami
    ecgs_with_prior_ami = sum(1 for r in matched_ecg_rows if r["prior_ami_before_index"] == 1)
    prop_ecgs_prior_ami = ecgs_with_prior_ami / len(matched_ecg_rows) if matched_ecg_rows else 0.0
    
    summary_csv_path = os.path.join(OUT_DIR, "ami_ecg_cohort_screening_summary.csv")
    log(f"Writing {summary_csv_path}...")
    
    summary_rows = [
        {"metric": "total_inpatient_ami_candidate_encounters", "value": len(inpatient_ami)},
        {"metric": "total_ed_ami_candidate_encounters", "value": len(ed_ami)},
        {"metric": "unique_inpatient_ami_patients", "value": len(inpatient_patients)},
        {"metric": "unique_ed_ami_patients", "value": len(ed_patients)},
        {"metric": "unique_ami_patients_across_both_sources", "value": len(all_unique_patients)},
        {"metric": "overlapping_ed_inpatient_episodes", "value": sum(1 for e in deduplicated_events if e["event_source"] == "both")},
        {"metric": "total_deduplicated_candidate_ami_events", "value": len(deduplicated_events)},
        {"metric": "ami_patients_with_troponin_measurements", "value": pts_with_trop},
        {"metric": "ami_events_with_troponin_measurements", "value": sensitivity_res["events_with_troponin"]},
        {"metric": "ami_patients_with_ge_1_ecg_preceding_30d", "value": pts_ge_1},
        {"metric": "ami_patients_with_ge_2_ecg_preceding_30d", "value": pts_ge_2},
        {"metric": "ami_patients_with_ge_3_ecg_preceding_30d", "value": pts_ge_3},
        {"metric": "total_eligible_ecgs_analysis_a", "value": len(matched_ecg_rows)},
        {"metric": "candidate_patients_with_prior_ami_before_index", "value": pts_with_prior_ami},
        {"metric": "candidate_patients_without_prior_ami_before_index", "value": pts_without_prior_ami},
        {"metric": "proportion_of_index_ecgs_with_prior_ami", "value": f"{prop_ecgs_prior_ami:.4f}"},
        {"metric": "sensitivity_analysis_b_eligible_ecgs", "value": sensitivity_res["analysis_b_ecgs"]},
        {"metric": "sensitivity_analysis_b_patients_with_ecg", "value": sensitivity_res["analysis_b_patients"]},
        {"metric": "sensitivity_analysis_b_events_with_ecg", "value": sensitivity_res["analysis_b_events"]},
        {"metric": "sensitivity_analysis_c_pre_troponin_inpatient_ecgs", "value": sensitivity_res["analysis_c_ecgs"]},
        {"metric": "sensitivity_analysis_c_patients_with_ecg", "value": sensitivity_res["analysis_c_patients"]},
        {"metric": "sensitivity_analysis_c_events_with_ecg", "value": sensitivity_res["analysis_c_events"]},
        {"metric": "qc_status_overall", "value": "ALL PASS" if all("PASSED" in v or "INFO" in v for v in qc_results.values()) else "ATTENTION REQUIRED"}
    ]
    
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(r)
            log(f"  [SUMMARY] {r['metric']}: {r['value']}")
            
    log("All deliverable files generated successfully!")

# ---------------------------------------------------------------------------
# Main Routine
# ---------------------------------------------------------------------------
def main():
    log("Starting MIMIC-IV AMI Cohort Identification and Retrospective ECG Matching...")
    start_time = time.time()
    
    troponin_items = get_troponin_mapping()
    icd_dict, ami_codes = load_icd_dictionary()
    
    inpatient_ami, admissions = extract_inpatient_ami(ami_codes, icd_dict)
    ed_ami, edstays = extract_ed_ami(ami_codes, icd_dict)
    
    deduplicated_events = deduplicate_ami_events(inpatient_ami, ed_ami)
    patient_troponins = process_troponin_measurements(deduplicated_events, troponin_items)
    
    matched_ecg_rows, patient_ecgs = match_ecgs_and_prior_ami(deduplicated_events)
    sensitivity_res = run_sensitivity_analyses(deduplicated_events, patient_ecgs)
    
    run_quality_checks_and_save(deduplicated_events, matched_ecg_rows, sensitivity_res, inpatient_ami, ed_ami)
    
    elapsed = time.time() - start_time
    log(f"Full pipeline finished in {elapsed:.1f} seconds ({elapsed/60.0:.2f} minutes).")

if __name__ == "__main__":
    main()
