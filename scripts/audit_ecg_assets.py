#!/usr/bin/env python3
"""
Read-only audit of MIMIC-IV-ECG raw WFDB files, metadata tables,
and cohort-to-waveform linkage for the frozen AMI cohorts.
Strictly prints ONLY aggregate statistics (NEVER prints subject_id or study_id).
"""

import os
import csv
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

MIMIC_DATA = os.environ.get("MIMIC_DATA_DIR", "./mimic_data")
ECG_ROOT = os.path.join(MIMIC_DATA, "mimic-iv-ecg")
ECG_FILES_DIR = os.path.join(ECG_ROOT, "files")
EXT_DIAG_CSV = os.path.join(
    MIMIC_DATA, "mimic-iv-ecg-ext-icd-diagnostic-labels", "records_w_diag_icd10.csv"
)
SCREENING_DIR = os.environ.get("AMI_PROJECT_DIR", ".")
LONG_FEAT_CSV = os.environ.get("LONG_FEAT_CSV", "")


def scan_p_group(p_group_entry):
    """Scan one pXXXX directory and return counts + study_ids with valid .hea and .dat."""
    p_group_path = p_group_entry.path
    n_patient_dirs = 0
    n_study_dirs = 0
    n_hea = 0
    n_dat = 0
    n_empty_hea = 0
    n_empty_dat = 0
    dat_sizes = Counter()
    other_exts = Counter()
    valid_rel_paths = set()  # relative path without extension, e.g. files/p<prefix>/p<subject_id>/s<study_id>/<study_id>

    with os.scandir(p_group_path) as it1:
        for e1 in it1:
            if e1.name == ".DS_Store":
                continue
            if e1.is_dir(follow_symlinks=False):
                n_patient_dirs += 1
                with os.scandir(e1.path) as it2:
                    for e2 in it2:
                        if e2.name == ".DS_Store":
                            continue
                        if e2.is_dir(follow_symlinks=False):
                            n_study_dirs += 1
                            hea_stem = None
                            dat_stem = None
                            hea_ok = False
                            dat_ok = False
                            with os.scandir(e2.path) as it3:
                                for e3 in it3:
                                    if e3.name == ".DS_Store":
                                        continue
                                    if e3.is_file(follow_symlinks=False):
                                        stem, ext = os.path.splitext(e3.name)
                                        sz = e3.stat(follow_symlinks=False).st_size
                                        if ext == ".hea":
                                            n_hea += 1
                                            if sz > 0:
                                                hea_stem = stem
                                                hea_ok = True
                                            else:
                                                n_empty_hea += 1
                                        elif ext == ".dat":
                                            n_dat += 1
                                            dat_sizes[sz] += 1
                                            if sz > 0:
                                                dat_stem = stem
                                                dat_ok = True
                                            else:
                                                n_empty_dat += 1
                                        else:
                                            other_exts[ext or e3.name] += 1
                            if hea_ok and dat_ok and hea_stem == dat_stem:
                                rel_p = f"files/{p_group_entry.name}/{e1.name}/{e2.name}/{hea_stem}"
                                valid_rel_paths.add(rel_p)
                        else:
                            _, ext = os.path.splitext(e2.name)
                            other_exts[ext or e2.name] += 1
            else:
                _, ext = os.path.splitext(e1.name)
                other_exts[ext or e1.name] += 1

    return (
        n_patient_dirs,
        n_study_dirs,
        n_hea,
        n_dat,
        n_empty_hea,
        n_empty_dat,
        dat_sizes,
        other_exts,
        valid_rel_paths,
    )


def main():
    t0 = time.time()
    print("=== 1. SCANNING PHYSICAL WFDB DIRECTORY TREE ===")
    p_groups = []
    top_other = Counter()
    with os.scandir(ECG_FILES_DIR) as it:
        for e in it:
            if e.name == ".DS_Store":
                continue
            if e.is_dir(follow_symlinks=False) and e.name.startswith("p"):
                p_groups.append(e)
            else:
                top_other[e.name] += 1

    p_groups.sort(key=lambda x: x.name)
    print(f"Top-level pXXXX prefix directories: {len(p_groups)} (range: {p_groups[0].name} .. {p_groups[-1].name})")
    if top_other:
        print(f"Other entries in files/: {dict(top_other)}")

    tot_pat_dirs = 0
    tot_study_dirs = 0
    tot_hea = 0
    tot_dat = 0
    tot_empty_hea = 0
    tot_empty_dat = 0
    tot_dat_sizes = Counter()
    tot_other_exts = Counter()
    all_valid_rel_paths = set()

    with ThreadPoolExecutor(max_workers=16) as ex:
        for res in ex.map(scan_p_group, p_groups):
            (
                npd,
                nsd,
                nh,
                nd,
                neh,
                ned,
                dsz,
                oext,
                vrp,
            ) = res
            tot_pat_dirs += npd
            tot_study_dirs += nsd
            tot_hea += nh
            tot_dat += nd
            tot_empty_hea += neh
            tot_empty_dat += ned
            tot_dat_sizes.update(dsz)
            tot_other_exts.update(oext)
            all_valid_rel_paths.update(vrp)

    print(f"Scan finished in {time.time() - t0:.2f}s")
    print(f"Patient directories (pXXXXXXXX): {tot_pat_dirs:,}")
    print(f"Study directories (sYYYYYYYY):   {tot_study_dirs:,}")
    print(f"Total .hea files:                {tot_hea:,} (empty/0-byte: {tot_empty_hea})")
    print(f"Total .dat files:                {tot_dat:,} (empty/0-byte: {tot_empty_dat})")
    print(f"Valid paired (.hea + .dat > 0B): {len(all_valid_rel_paths):,}")
    print(f".dat byte-size distribution:     {dict(tot_dat_sizes.most_common(10))}")
    print(f"Other non-DS_Store files in tree:{dict(tot_other_exts)}")

    print("\n=== 2. LOADING OFFICIAL ECG METADATA TABLES ===")
    t1 = time.time()
    # record_list.csv
    rec_map = {}
    dup_study_record_list = 0
    rec_subjects = set()
    rec_missing_on_disk = 0
    with open(os.path.join(ECG_ROOT, "record_list.csv"), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        print(f"record_list.csv columns: {reader.fieldnames}")
        for r in reader:
            sid = r["study_id"].strip()
            sub = r["subject_id"].strip()
            tm = r["ecg_time"].strip()
            pth = r["path"].strip()
            rec_subjects.add(sub)
            if sid in rec_map:
                dup_study_record_list += 1
            rec_map[sid] = (sub, tm, pth)
            if pth not in all_valid_rel_paths:
                rec_missing_on_disk += 1

    print(f"record_list.csv rows: {len(rec_map) + dup_study_record_list:,} | unique study_id: {len(rec_map):,} | dup study_id: {dup_study_record_list} | unique subject_id: {len(rec_subjects):,}")
    print(f"record_list.csv entries missing valid .hea+.dat on disk: {rec_missing_on_disk}")

    # machine_measurements.csv
    mm_studies = set()
    mm_dup = 0
    with open(os.path.join(ECG_ROOT, "machine_measurements.csv"), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        mm_cols = reader.fieldnames
        for r in reader:
            sid = r["study_id"].strip()
            if sid in mm_studies:
                mm_dup += 1
            mm_studies.add(sid)
    print(f"machine_measurements.csv rows: {len(mm_studies) + mm_dup:,} | unique study_id: {len(mm_studies):,} | dup: {mm_dup} | n_cols: {len(mm_cols)}")

    # waveform_note_links.csv
    wnl_studies = set()
    wnl_rows = 0
    with open(os.path.join(ECG_ROOT, "waveform_note_links.csv"), "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        wnl_cols = reader.fieldnames
        for r in reader:
            wnl_rows += 1
            wnl_studies.add(r["study_id"].strip())
    print(f"waveform_note_links.csv rows: {wnl_rows:,} | unique study_id: {len(wnl_studies):,} | cols: {wnl_cols}")

    # records_w_diag_icd10.csv
    ext_studies = set()
    ext_rows = 0
    with open(EXT_DIAG_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        ext_cols = reader.fieldnames
        for r in reader:
            ext_rows += 1
            ext_studies.add(r["study_id"].strip())
    print(f"records_w_diag_icd10.csv rows: {ext_rows:,} | unique study_id: {len(ext_studies):,} | n_cols: {len(ext_cols)}")

    # longitudinal_ecg_model ecg_features.csv
    long_feat_studies = set()
    if os.path.exists(LONG_FEAT_CSV):
        with open(LONG_FEAT_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                long_feat_studies.add(r["study_id"].strip())
    print(f"longitudinal_ecg_model ecg_features.csv unique study_id: {len(long_feat_studies):,}")
    print(f"Metadata loaded in {time.time() - t1:.2f}s")

    print("\n=== 3. COHORT MANIFEST INSPECTION & LINKAGE AUDIT ===")
    manifests = [
        ("frozen_rule2b_positive_cohort/positive_cohort_manifest.csv", "Frozen Positive Manifest (All Rule 2B)"),
        ("sampled_cohort_1_10/positive_cohort_primary.csv", "Primary Operational Positive Cohort"),
        ("frozen_negative_candidate_cohort/negative_candidate_pool.csv", "Frozen Negative Candidate Pool"),
        ("sampled_cohort_1_10/sampled_negative_cohort.csv", "Sampled Negative Cohort (1:10)"),
        ("sampled_cohort_1_10/train_cohort.csv", "Train Split Cohort (1:10)"),
        ("sampled_cohort_1_10/validation_cohort.csv", "Validation Split Cohort (1:10)"),
        ("sampled_cohort_1_10/test_cohort.csv", "Test Split Cohort (1:10)"),
        ("sampled_cohort_1_10/natural_prevalence_test_cohort.csv", "Natural-Prevalence Test Cohort"),
    ]

    split_data = {}

    for rel_file, label in manifests:
        fpath = os.path.join(SCREENING_DIR, rel_file)
        with open(fpath, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames
            rows = list(reader)

        n_rows = len(rows)
        subj_set = set()
        study_set = set()
        n_meta_match = 0
        n_subj_match = 0
        n_time_match = 0
        n_mm_match = 0
        n_ext_match = 0
        n_wnl_match = 0
        n_wfdb_both = 0
        n_hea_only = 0
        n_dat_only = 0
        n_wfdb_missing = 0
        n_long_feat_overlap = 0

        # Separate pos vs neg tracking if outcome_label is present
        by_cls = defaultdict(lambda: Counter())

        for r in rows:
            sub = r["subject_id"].strip()
            sid = r["index_study_id"].strip()
            tm = r["index_ecg_time"].strip()
            subj_set.add(sub)
            study_set.add(sid)

            if "outcome_label" in r:
                cls_key = "pos" if r["outcome_label"].strip() == "1" else "neg"
            elif "in_primary_operational_cohort" in r:
                cls_key = "primary_pos" if r["in_primary_operational_cohort"].strip() == "1" else "other_rule2b"
            else:
                cls_key = "neg_pool"

            by_cls[cls_key]["total"] += 1

            if sid in rec_map:
                n_meta_match += 1
                by_cls[cls_key]["meta_match"] += 1
                m_sub, m_tm, m_pth = rec_map[sid]
                if m_sub == sub:
                    n_subj_match += 1
                    by_cls[cls_key]["subj_match"] += 1
                if m_tm == tm:
                    n_time_match += 1
                    by_cls[cls_key]["time_match"] += 1

                if m_pth in all_valid_rel_paths:
                    n_wfdb_both += 1
                    by_cls[cls_key]["wfdb_ok"] += 1
                else:
                    full_stem = os.path.join(ECG_ROOT, m_pth)
                    h_ok = os.path.exists(full_stem + ".hea") and os.path.getsize(full_stem + ".hea") > 0
                    d_ok = os.path.exists(full_stem + ".dat") and os.path.getsize(full_stem + ".dat") > 0
                    if h_ok and not d_ok:
                        n_hea_only += 1
                    elif d_ok and not h_ok:
                        n_dat_only += 1
                    else:
                        n_wfdb_missing += 1
            else:
                n_wfdb_missing += 1

            if sid in mm_studies:
                n_mm_match += 1
            if sid in ext_studies:
                n_ext_match += 1
            if sid in wnl_studies:
                n_wnl_match += 1
            if sid in long_feat_studies:
                n_long_feat_overlap += 1

        split_data[rel_file] = (subj_set, study_set, rows)

        print(f"\n--- {label} ({rel_file}) ---")
        print(f"  Columns ({len(cols)}): {cols}")
        print(f"  Total rows: {n_rows:,} | Unique subject_id: {len(subj_set):,} | Unique index_study_id: {len(study_set):,}")
        print(f"  record_list.csv match:   {n_meta_match:,}/{n_rows:,} ({n_meta_match/n_rows*100:.4f}%)")
        print(f"  subject_id concordance:  {n_subj_match:,}/{n_rows:,} ({n_subj_match/n_rows*100:.4f}%)")
        print(f"  ecg_time concordance:    {n_time_match:,}/{n_rows:,} ({n_time_match/n_rows*100:.4f}%)")
        print(f"  machine_measurements:    {n_mm_match:,}/{n_rows:,} ({n_mm_match/n_rows*100:.4f}%)")
        print(f"  records_w_diag_icd10:    {n_ext_match:,}/{n_rows:,} ({n_ext_match/n_rows*100:.4f}%)")
        print(f"  waveform_note_links:     {n_wnl_match:,}/{n_rows:,} ({n_wnl_match/n_rows*100:.4f}%)")
        print(f"  WFDB (.hea + .dat > 0B): {n_wfdb_both:,}/{n_rows:,} ({n_wfdb_both/n_rows*100:.4f}%) | hea_only={n_hea_only}, dat_only={n_dat_only}, missing={n_wfdb_missing}")
        print(f"  Overlap w/ old pilot ecg_features.csv: {n_long_feat_overlap:,}/{n_rows:,} ({n_long_feat_overlap/n_rows*100:.2f}%)")
        for ck, cnts in sorted(by_cls.items()):
            tot_c = cnts["total"]
            print(f"    Subgroup [{ck}]: total={tot_c:,}, meta={cnts['meta_match']:,} ({cnts['meta_match']/tot_c*100:.2f}%), wfdb_ok={cnts['wfdb_ok']:,} ({cnts['wfdb_ok']/tot_c*100:.2f}%)")

    print("\n=== 4. MUTUAL EXCLUSIVITY & INTEGRITY CHECKS ===")
    tr_sub, tr_std, _ = split_data["sampled_cohort_1_10/train_cohort.csv"]
    va_sub, va_std, _ = split_data["sampled_cohort_1_10/validation_cohort.csv"]
    te_sub, te_std, _ = split_data["sampled_cohort_1_10/test_cohort.csv"]
    nt_sub, nt_std, nt_rows = split_data["sampled_cohort_1_10/natural_prevalence_test_cohort.csv"]
    pos_sub, pos_std, _ = split_data["sampled_cohort_1_10/positive_cohort_primary.csv"]
    neg_sub, neg_std, _ = split_data["sampled_cohort_1_10/sampled_negative_cohort.csv"]
    fpos_sub, _, fpos_rows = split_data["frozen_rule2b_positive_cohort/positive_cohort_manifest.csv"]
    fneg_sub, _, _ = split_data["frozen_negative_candidate_cohort/negative_candidate_pool.csv"]

    print(f"Train ∩ Val subjects:  {len(tr_sub & va_sub)} | studies: {len(tr_std & va_std)}")
    print(f"Train ∩ Test subjects: {len(tr_sub & te_sub)} | studies: {len(tr_std & te_std)}")
    print(f"Val ∩ Test subjects:   {len(va_sub & te_sub)} | studies: {len(va_std & te_std)}")
    print(f"Train ∩ NatTest subjs: {len(tr_sub & nt_sub)} | studies: {len(tr_std & nt_std)}")
    print(f"Val ∩ NatTest subjs:   {len(va_sub & nt_sub)} | studies: {len(va_std & nt_std)}")
    print(f"Test ⊆ NatTest subjs:  {te_sub.issubset(nt_sub)} ({len(te_sub & nt_sub):,}/{len(te_sub):,}) | studies: {te_std.issubset(nt_std)} ({len(te_std & nt_std):,}/{len(te_std):,})")
    print(f"(Train ∪ Val ∪ Test) == (PosPrimary ∪ SampledNeg) subjects: {(tr_sub | va_sub | te_sub) == (pos_sub | neg_sub)} (total={len(tr_sub | va_sub | te_sub):,})")
    print(f"PosPrimary ∩ SampledNeg subjects: {len(pos_sub & neg_sub)} | studies: {len(pos_std & neg_std)}")
    print(f"FrozenPos(1738) ∩ FrozenNegPool(91361) subjects: {len(fpos_sub & fneg_sub)}")

    # Verify primary positive subset inside frozen positive manifest matches positive_cohort_primary.csv
    fpos_prim_sub = {r["subject_id"].strip() for r in fpos_rows if r["in_primary_operational_cohort"].strip() == "1"}
    fpos_prim_std = {r["index_study_id"].strip() for r in fpos_rows if r["in_primary_operational_cohort"].strip() == "1"}
    print(f"FrozenPos[in_primary_operational_cohort==1] == positive_cohort_primary.csv: subjs={fpos_prim_sub == pos_sub} ({len(fpos_prim_sub):,}), studies={fpos_prim_std == pos_std} ({len(fpos_prim_std):,})")

    # Sample WFDB header properties across a random sample of 200 cohort ECGs (read-only header parse)
    print("\n=== 5. WFDB HEADER SPECIFICATION SAMPLE CHECK (11,693 1:10 COHORT) ===")
    all_1_10_studies = sorted(pos_std | neg_std)
    hdr_specs = Counter()
    lead_orders = Counter()
    gains = Counter()
    for sid in all_1_10_studies[:500]:  # check 500 headers quickly
        _, _, pth = rec_map[sid]
        hea_path = os.path.join(ECG_ROOT, pth + ".hea")
        with open(hea_path, "r", encoding="utf-8") as hf:
            lines = [ln.strip() for ln in hf if ln.strip() and not ln.startswith("#")]
        first_parts = lines[0].split()
        # format: <study_id> <n_sig> <fs> <n_samp> ...
        n_sig, fs, n_samp = first_parts[1], first_parts[2], first_parts[3]
        hdr_specs[(n_sig, fs, n_samp)] += 1
        leads = tuple(ln.split()[-1] for ln in lines[1:1 + int(n_sig)])
        lead_orders[leads] += 1
        sig_gains = tuple(set(ln.split()[2] for ln in lines[1:1 + int(n_sig)]))
        gains[sig_gains] += 1

    print(f"Checked 500 cohort .hea headers:")
    print(f"  (n_leads, fs_hz, n_samples): {dict(hdr_specs)}")
    print(f"  Lead orderings: {dict(lead_orders)}")
    print(f"  ADC gain/unit specs: {dict(gains)}")


if __name__ == "__main__":
    main()
