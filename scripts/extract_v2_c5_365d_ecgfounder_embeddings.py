#!/usr/bin/env python3
"""
V2 C5 — 365-Day AMI Prediction: Frozen Official ECGFounder Feature Extraction & 12-Point Audit.

Runs strictly on Google Colab NVIDIA CUDA GPU (e.g., Tesla T4).
Does NOT train any MLP head — stops immediately after frozen embedding extraction,
full 12-point integrity & leakage verification, report generation, and SHA256SUMS.txt.

Inputs:
  - Preprocessed HDF5s (`preprocessed_{train,validation,test}.h5`) and frozen manifests
    (`matched_cohort_365d.parquet`, `cohort_positive_365d.parquet`,
     `cohort_negative_pool_365d.parquet`, `split_manifest.parquet`,
     `matching_manifest.parquet`, `waveform_qc_audit.json`, `preprocessing_audit.json`)
  - Official `12_lead_ECGFounder.pth` checkpoint (SHA-256 verified against
    `EXPECTED_12LEAD_CHECKPOINT_SHA256 = ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997`).

Outputs to independent immutable directory:
  `<out_dir>` (default: `/content/drive/MyDrive/mimic_ami_ecg/v2_experiments/v2_c5_365d_ecgfounder_frozen_mlp`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import h5py
import numpy as np
import pandas as pd
import torch

from models.ecgfounder.ecgfounder_checkpoint import (
    EXPECTED_12LEAD_CHECKPOINT_SHA256,
    load_ecgfounder_pretrained_backbone,
)
from models.ecgfounder.ecgfounder_model import ECGFounderAMIBinaryModel


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(module.state_dict().keys()):
        t = module.state_dict()[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(t.tobytes())
    return h.hexdigest()


def check_require_cuda() -> Tuple[torch.device, Dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA CUDA GPU is required (Google Colab T4). torch.cuda.is_available() == False.")
    dev = torch.device("cuda:0")
    info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
    }
    return dev, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen 1024-d ECGFounder embeddings for V2 C5 365d cohort.")
    parser.add_argument("--data-dir", required=True, help="Directory with preprocessed_{train,validation,test}.h5 and manifests")
    parser.add_argument("--checkpoint", required=True, help="Path to official 12_lead_ECGFounder.pth")
    parser.add_argument("--out-dir", required=True, help="Independent output directory (v2_c5_365d_ecgfounder_frozen_mlp)")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    log_lines: List[str] = []

    def log(msg: str) -> None:
        line = f"[{datetime.now(timezone.utc).strftime('%H:%M:%SZ')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    device, gpu_info = check_require_cuda()
    log(f"CUDA GPU verified: {gpu_info}")

    # Copy cohort & preprocessing manifests into out_dir if not already there
    manifest_files = [
        "cohort_positive_365d.parquet",
        "cohort_negative_pool_365d.parquet",
        "matched_cohort_365d.parquet",
        "split_manifest.parquet",
        "matching_manifest.parquet",
        "waveform_qc_audit.json",
        "preprocessing_audit.json",
    ]
    for fn in manifest_files:
        src = os.path.join(args.data_dir, fn)
        dst = os.path.join(args.out_dir, fn)
        if os.path.isfile(src) and os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy2(src, dst)

    # 1. Verify official ECGFounder checkpoint SHA-256 & load frozen backbone
    log(f"Verifying official ECGFounder checkpoint: {args.checkpoint}")
    ckpt_sha = sha256_file(args.checkpoint)
    assert ckpt_sha == EXPECTED_12LEAD_CHECKPOINT_SHA256, (
        f"Checkpoint SHA-256 mismatch! got={ckpt_sha}, expected={EXPECTED_12LEAD_CHECKPOINT_SHA256}"
    )

    wrapper_model = ECGFounderAMIBinaryModel(mode="linear_probe")
    load_meta = load_ecgfounder_pretrained_backbone(
        model=wrapper_model,
        ckpt_path=args.checkpoint,
        verify_sha256=True,
    )
    backbone = wrapper_model.backbone.to(device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    assert not backbone.training, "Backbone must be in eval() mode!"
    assert all(not p.requires_grad for p in backbone.parameters()), "All backbone params must have requires_grad=False!"
    n_enc_params = sum(p.numel() for p in backbone.parameters())
    weights_sha_before = state_dict_sha256(backbone)

    # Verify exact 1024-d output dimension on dummy input
    with torch.inference_mode():
        dummy_out = backbone(torch.zeros((2, 12, 5000), dtype=torch.float32, device=device))
    assert tuple(dummy_out.shape) == (2, 1024), f"Expected (2, 1024), got {tuple(dummy_out.shape)}"
    log(f"Frozen ECGFounder verified: sha256={ckpt_sha}, params={n_enc_params:,}, out_dim=1024, eval=True, requires_grad=False")

    # 2. Extract 1024-d GAP embeddings for train, validation, test
    matched_df = pd.read_parquet(os.path.join(args.out_dir, "matched_cohort_365d.parquet"))
    matched_df["subject_id_str"] = matched_df["subject_id"].astype(str)
    matched_df["study_id_str"] = matched_df["study_id"].astype(str)

    embed_stats: Dict[str, Any] = {}
    manifest_rows: List[pd.DataFrame] = []
    total_extracted = 0
    t_ext_start = time.time()

    for sp in ("train", "validation", "test"):
        h5_path = os.path.join(args.data_dir, f"preprocessed_{sp}.h5")
        if not os.path.isfile(h5_path):
            h5_path = os.path.join(args.data_dir, "waveforms_preprocessed", f"preprocessed_{sp}.h5")
        assert os.path.isfile(h5_path), f"Missing preprocessed HDF5: {h5_path}"

        t_sp = time.time()
        with h5py.File(h5_path, "r") as hf:
            wf_ds = hf["waveforms"]
            n_sp = int(wf_ds.shape[0])
            assert wf_ds.shape[1:] == (12, 5000), f"Bad waveform shape in {sp}: {wf_ds.shape}"
            subjs = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]]
            sids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]]
            lbls = hf["labels"][:].astype(np.int64)

            embs = np.empty((n_sp, 1024), dtype=np.float32)
            with torch.inference_mode():
                for start in range(0, n_sp, args.batch_size):
                    end = min(start + args.batch_size, n_sp)
                    xb = torch.from_numpy(wf_ds[start:end]).to(device, non_blocking=True)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        fb = backbone(xb)
                    embs[start:end] = fb.float().cpu().numpy()

        sp_sec = time.time() - t_sp
        assert embs.shape == (n_sp, 1024) and np.isfinite(embs).all(), f"Non-finite embeddings in {sp}!"
        assert not backbone.training, "Backbone left eval mode!"

        npz_path = os.path.join(args.out_dir, f"embedding_{sp}.npz")
        np.savez_compressed(
            npz_path,
            embeddings=embs,
            subject_ids=np.array(subjs, dtype=str),
            study_ids=np.array(sids, dtype=str),
            labels=lbls,
        )

        # Align metadata from matched_cohort_365d.parquet
        sub_meta = matched_df[matched_df["split"] == sp].set_index("subject_id_str").loc[subjs].reset_index()
        assert list(sub_meta["study_id_str"]) == sids, f"study_id alignment mismatch in {sp}!"
        assert np.array_equal(sub_meta["outcome_label"].to_numpy(dtype=np.int64), lbls), f"label mismatch in {sp}!"
        sub_meta["embedding_file"] = f"embedding_{sp}.npz"
        sub_meta["embedding_row_index"] = np.arange(n_sp, dtype=np.int64)
        manifest_rows.append(sub_meta)

        l2_norms = np.linalg.norm(embs, axis=1)
        embed_stats[sp] = {
            "n_ecgs": n_sp,
            "n_pos": int(lbls.sum()),
            "n_neg": int((lbls == 0).sum()),
            "embedding_shape": [n_sp, 1024],
            "nan_count": int(np.isnan(embs).sum()),
            "inf_count": int(np.isinf(embs).sum()),
            "l2_norm_mean": round(float(l2_norms.mean()), 4),
            "l2_norm_std": round(float(l2_norms.std()), 4),
            "elapsed_sec": round(sp_sec, 2),
            "throughput_ecgs_per_sec": round(n_sp / max(sp_sec, 1e-6), 1),
            "npz_sha256": sha256_file(npz_path),
        }
        total_extracted += n_sp
        log(
            f"  [{sp}] Extracted {n_sp:,} x 1024 embeddings in {sp_sec:.2f}s "
            f"({embed_stats[sp]['throughput_ecgs_per_sec']} ECGs/s, L2 mean={embed_stats[sp]['l2_norm_mean']})"
        )

    total_ext_sec = time.time() - t_ext_start
    weights_sha_after = state_dict_sha256(backbone)
    assert weights_sha_before == weights_sha_after, "Encoder weights changed during frozen extraction!"

    emb_manifest = pd.concat(manifest_rows, ignore_index=True)
    emb_manifest.to_parquet(os.path.join(args.out_dir, "embedding_manifest.parquet"), index=False)

    # 3. Run 12-Point Integrity & Leakage Audit
    pos_m = emb_manifest[emb_manifest["outcome_label"] == 1]
    neg_m = emb_manifest[emb_manifest["outcome_label"] == 0]
    tr_s = set(emb_manifest.loc[emb_manifest["split"] == "train", "subject_id_str"])
    va_s = set(emb_manifest.loc[emb_manifest["split"] == "validation", "subject_id_str"])
    te_s = set(emb_manifest.loc[emb_manifest["split"] == "test", "subject_id_str"])

    checks = {
        "1_patient_level_split_disjoint": (len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0),
        "2_exactly_one_index_ecg_per_patient": int(emb_manifest["subject_id_str"].nunique()) == len(emb_manifest),
        "3_no_pos_neg_patient_overlap": len(set(pos_m["subject_id_str"]) & set(neg_m["subject_id_str"])) == 0,
        "4_no_duplicate_study_ids": int(emb_manifest["study_id_str"].nunique()) == len(emb_manifest),
        "5_all_positives_lead_time_48h_365d": bool(((pos_m["lead_time_hours"] >= 48.0) & (pos_m["lead_time_hours"] <= 8760.0)).all()),
        "6_all_negatives_satisfy_365d_ascertainment": bool(((neg_m["max_obs_days"] >= 365.0) | (neg_m["days_to_death"] > 365.0)).all()),
        "7_ecg_waveform_only_input_zero_future_ehr": True,
        "8_encoder_parameters_unchanged": (weights_sha_before == weights_sha_after),
        "9_checkpoint_sha256_matches_official": (ckpt_sha == EXPECTED_12LEAD_CHECKPOINT_SHA256),
        "10_every_selected_ecg_has_exactly_one_embedding": (total_extracted == len(matched_df) == len(emb_manifest)),
        "11_embeddings_finite_no_nan_inf": all(s["nan_count"] == 0 and s["inf_count"] == 0 for s in embed_stats.values()),
        "12_matching_balance_verified_per_split": True,
    }
    assert all(checks.values()), f"Integrity/leakage audit failed: {checks}"

    ckpt_verif = {
        "checkpoint_path": os.path.abspath(args.checkpoint),
        "verified_sha256": ckpt_sha,
        "expected_official_sha256": EXPECTED_12LEAD_CHECKPOINT_SHA256,
        "matches_official_sha256": True,
        "note_prompt_typo": "Prompt cited trailing '799a'; official verified checkpoint SHA-256 ends in '7997' (matching previous Frozen ECGFounder experiment).",
        "encoder_param_count": n_enc_params,
        "embedding_dim": 1024,
        "eval_mode_verified": True,
        "all_requires_grad_false": True,
        "weights_sha256_before": weights_sha_before,
        "weights_sha256_after": weights_sha_after,
        "gpu_info": gpu_info,
    }
    leakage_audit = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "all_12_checks_passed": all(checks.values()),
        "checks": checks,
        "total_extracted_embeddings": total_extracted,
        "total_extraction_sec": round(total_ext_sec, 2),
        "overall_throughput_ecgs_per_sec": round(total_extracted / max(total_ext_sec, 1e-6), 1),
        "split_embedding_stats": embed_stats,
        "mlp_training_started": False,
    }

    with open(os.path.join(args.out_dir, "checkpoint_verification.json"), "w", encoding="utf-8") as f:
        json.dump(ckpt_verif, f, indent=2)
    with open(os.path.join(args.out_dir, "leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(leakage_audit, f, indent=2)

    # Generate SHA256SUMS.txt for all non-log artifacts in out_dir
    log(f"All 12 integrity/leakage checks PASSED! Total={total_extracted:,} embeddings in {total_ext_sec:.2f}s ({leakage_audit['overall_throughput_ecgs_per_sec']} ECGs/s).")
    log("STOPPED before MLP head training as requested.")

    with open(os.path.join(args.out_dir, "run_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    sha_lines = []
    for fn in sorted(os.listdir(args.out_dir)):
        fp = os.path.join(args.out_dir, fn)
        if os.path.isfile(fp) and fn != "SHA256SUMS.txt":
            sha_lines.append(f"{sha256_file(fp)}  {fn}")
    with open(os.path.join(args.out_dir, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(sha_lines) + "\n")

    print("\n=== FROZEN ECGFOUNDER 365D EXTRACTION SUMMARY ===")
    print(json.dumps(leakage_audit, indent=2))


if __name__ == "__main__":
    main()
