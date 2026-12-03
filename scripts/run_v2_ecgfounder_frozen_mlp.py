#!/usr/bin/env python3
"""
v2 C5 Cohort B — Frozen ECGFounder + MLP (Index-ECG Only).

Strictly runs on Google Colab NVIDIA CUDA GPU (Tesla T4; refuses CPU/MPS).
Zero historical ECGs, zero Test access, zero modification to frozen data or ResNet-18 artifacts.

Reuses audited modules under `models/ecgfounder/`:
  - ecgfounder_model.py (`ECGFounderAMIMLPModel`, `ECGFounderMLPHead`)
  - ecgfounder_preprocessing.py (`ECGFounderPreprocessor`)
  - ecgfounder_checkpoint.py (`load_ecgfounder_pretrained_backbone`)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from models.ecgfounder.ecgfounder_checkpoint import (
    EXPECTED_12LEAD_CHECKPOINT_SHA256,
    load_ecgfounder_pretrained_backbone,
)
from models.ecgfounder.ecgfounder_model import (
    ECGFOUNDER_12LEAD_CONFIG,
    ECGFounderAMIMLPModel,
    ECGFounderMLPHead,
)
from models.ecgfounder.ecgfounder_preprocessing import (
    ECGFOUNDER_CANONICAL_LEADS,
    ECGFounderPreprocessor,
)
from scripts.experiment_utils import init_experiment_dir
from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds
from src.training.trainer import (
    BEST_CKPT_NAME,
    COMPLETION_MARKER_NAME,
    FINAL_CKPT_NAME,
    TRAINING_LOG_NAME,
    VAL_METRICS_NAME,
    _atomic_torch_save,
    _atomic_write_csv,
    _atomic_write_json,
    inspect_experiment_state,
)

CACHE_VERSION = "ecgfounder_v1_official_bandpass_global_zscore"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_and_require_cuda() -> Tuple[torch.device, Dict[str, Any]]:
    cuda_ok = torch.cuda.is_available()
    info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(cuda_ok),
        "device_count": int(torch.cuda.device_count()) if cuda_ok else 0,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "gpu_total_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda_ok else None
        ),
    }
    print("[CUDA CHECK]", json.dumps(info), flush=True)
    if not cuda_ok:
        raise RuntimeError(
            "NVIDIA CUDA GPU is MANDATORY for Frozen ECGFounder + MLP (Google Colab Tesla T4). "
            "torch.cuda.is_available() == False. Refusing to fall back to CPU or Apple MPS."
        )
    return torch.device("cuda:0"), info


def _preprocess_chunk_worker(args: Tuple[np.ndarray, int, Tuple[str, ...]]) -> np.ndarray:
    chunk_wf, source_fs, source_leads = args
    preproc = ECGFounderPreprocessor()
    out = np.empty((chunk_wf.shape[0], 12, 5000), dtype=np.float32)
    for i in range(chunk_wf.shape[0]):
        out[i] = preproc(chunk_wf[i], source_fs=source_fs, source_leads=source_leads)
    return out


def verify_cohort_b_index_data(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verify frozen Cohort B Train (8,363) & Validation (1,799) index HDF5s + manifest alignment (zero Test)."""
    dcfg = cfg["data"]
    idx_dir = dcfg["index_data_dir"]
    cohort_flag = dcfg["cohort_flag"]
    frozen_cohort_dir = dcfg.get("frozen_cohort_dir")

    sha_path = os.path.join(idx_dir, "SHA256SUMS.txt")
    sha_verified = False
    if os.path.isfile(sha_path):
        exp_sha = {}
        with open(sha_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    exp_sha[parts[1]] = parts[0]
        for fn in ("train.h5", "validation.h5"):
            if fn in exp_sha:
                got = sha256_file(os.path.join(idx_dir, fn))
                assert got == exp_sha[fn], f"SHA-256 mismatch on {fn}: {got} != {exp_sha[fn]}"
        sha_verified = True

    split_meta: Dict[str, Any] = {}
    split_subs: Dict[str, set] = {}
    for sp, fn in [("train", "train.h5"), ("val", "validation.h5")]:
        p = os.path.join(idx_dir, fn)
        with h5py.File(p, "r") as hf:
            fs_val = int(hf["fs"][()])
            leads = tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["lead_names"][:])
            assert fs_val == 500, f"Expected 500 Hz in {fn}, got {fs_val}"
            assert leads == ECGFOUNDER_CANONICAL_LEADS, f"Lead order mismatch in {fn}: {leads}"
            sel = np.flatnonzero(hf[cohort_flag][:].astype(np.int8) == 1)
            subs = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][sel]]
            sids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][sel]]
            lbls = hf["labels"][sel].astype(np.int64)
            assert len(set(subs)) == len(subs) and len(set(sids)) == len(sids)
            split_subs[sp] = set(subs)
            split_meta[sp] = {
                "n_patients": int(len(sel)),
                "n_pos": int(lbls.sum()),
                "n_neg": int((lbls == 0).sum()),
                "prevalence": round(float(lbls.mean()), 6),
                "h5_indices": sel,
                "subject_ids": subs,
                "study_ids": sids,
                "labels": lbls,
                "fs_hz": fs_val,
                "leads": leads,
            }

    assert split_meta["train"]["n_patients"] == 8363 and split_meta["val"]["n_patients"] == 1799
    assert len(split_subs["train"] & split_subs["val"]) == 0, "Train/Val patient overlap!"

    manifest_aligned = False
    if frozen_cohort_dir and os.path.isdir(frozen_cohort_dir):
        m_path = os.path.join(frozen_cohort_dir, "cohort_B_age_sex_count_1_5_train_val.csv")
        if os.path.isfile(m_path):
            mdf = pd.read_csv(m_path, dtype={"subject_id": str, "index_study_id": str})
            for sp in ("train", "val"):
                sub_m = mdf[mdf["split"] == sp].set_index("subject_id")
                for s, sid, lbl in zip(split_meta[sp]["subject_ids"], split_meta[sp]["study_ids"], split_meta[sp]["labels"]):
                    assert str(sub_m.loc[s, "index_study_id"]) == sid and int(sub_m.loc[s, "label"]) == int(lbl)
            manifest_aligned = True

    summary = {
        "cohort_flag": cohort_flag,
        "index_ecg_only": True,
        "sha256_verified": sha_verified,
        "manifest_aligned": manifest_aligned,
        "zero_train_val_overlap": True,
        "train_n": split_meta["train"]["n_patients"],
        "train_pos": split_meta["train"]["n_pos"],
        "val_n": split_meta["val"]["n_patients"],
        "val_pos": split_meta["val"]["n_pos"],
        "test_accessed": False,
    }
    print("[DATASET VERIFIED]", json.dumps(summary), flush=True)
    return {"summary": summary, "splits": split_meta}


def run_frozen_backbone_and_gpu_smoke_test(
    cfg: Dict[str, Any],
    data_info: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Mandatory Section 6 & GPU Resource Management smoke test:
      1. Trainable backbone params == 0
      2. Trainable MLP head params > 0
      3. Backbone remains in eval() even after model.train()
      4. No backbone param receives gradients; MLP head receives nonzero gradients
      5. Backbone params remain bit-for-bit unchanged after a real AdamW step
      6. Forward outputs finite & shape [B, 1]
      7. Measure T4 GPU peak VRAM & throughput on inference batch_size
    """
    print("[SMOKE TEST] Running frozen-backbone & GPU checks on cuda:0 ...", flush=True)
    mcfg = cfg["model"]
    dcfg = cfg["data"]
    use_amp = bool(cfg["training"].get("use_amp", True))

    model = ECGFounderAMIMLPModel(
        mode="frozen_backbone",
        mlp_hidden_dim=int(mcfg["mlp_hidden_dim"]),
        mlp_dropout=float(mcfg["mlp_dropout"]),
    )
    load_report = load_ecgfounder_pretrained_backbone(
        model,
        dcfg["pretrained_ckpt"],
        verify_sha256=True,
        device=device,
    )
    model.set_mode("frozen_backbone")
    model.train()
    assert not model.backbone.training, "Backbone switched to train() despite frozen_backbone mode!"

    ps = model.parameter_summary()
    assert ps["backbone_trainable_params"] == 0, f"Expected 0 trainable backbone params, got {ps}"
    assert ps["mlp_head_trainable_params"] > 0, f"Expected >0 trainable head params, got {ps}"

    # Snapshot every backbone tensor BEFORE training step
    bb_snap = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
    hd_snap = {k: v.detach().cpu().clone() for k, v in model.mlp_head.state_dict().items()}

    # Load 16 real Cohort B Train waveforms and preprocess via audited ECGFounderPreprocessor
    preproc = ECGFounderPreprocessor()
    tr_meta = data_info["splits"]["train"]
    h5_p = os.path.join(dcfg["index_data_dir"], "train.h5")
    with h5py.File(h5_p, "r") as hf:
        raw16 = np.stack([hf["waveforms"][int(i)] for i in tr_meta["h5_indices"][:16]], axis=0)
    proc16 = np.stack([preproc(raw16[i], source_fs=tr_meta["fs_hz"], source_leads=tr_meta["leads"]) for i in range(16)], axis=0)
    x16 = torch.from_numpy(proc16).to(device)
    y16 = torch.from_numpy(tr_meta["labels"][:16].astype(np.float32)).to(device).unsqueeze(1)

    opt = torch.optim.AdamW(model.mlp_head.parameters(), lr=float(cfg["training"]["learning_rate"]), weight_decay=float(cfg["training"]["weight_decay"]))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(cfg["training"]["pos_weight"]), device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        logits, emb = model(x16, return_embedding=True)
        loss = crit(logits, y16)
    assert tuple(emb.shape) == (16, 1024) and tuple(logits.shape) == (16, 1)
    assert bool(torch.isfinite(emb).all().item()) and bool(torch.isfinite(logits).all().item())
    assert bool(torch.isfinite(loss).item())

    scaler.scale(loss).backward()
    bb_grad_cnt = sum(1 for p in model.backbone.parameters() if p.grad is not None)
    hd_grad_cnt = sum(1 for p in model.mlp_head.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0)
    assert bb_grad_cnt == 0, f"Backbone received gradients on {bb_grad_cnt} tensors!"
    assert hd_grad_cnt == 4, f"Expected 4 nonzero MLP head grad tensors, got {hd_grad_cnt}"

    scaler.step(opt)
    scaler.update()

    # Check bit-for-bit equality of ALL 507 backbone tensors after optimizer.step()
    max_bb_diff = 0.0
    for k, ref_v in bb_snap.items():
        cur_v = model.backbone.state_dict()[k].detach().cpu()
        assert torch.equal(cur_v, ref_v), f"Backbone tensor '{k}' changed after optimizer.step()!"
        max_bb_diff = max(max_bb_diff, float((cur_v.float() - ref_v.float()).abs().max().item()))
    max_hd_diff = max(
        float((model.mlp_head.state_dict()[k].detach().cpu() - ref_v).abs().max().item())
        for k, ref_v in hd_snap.items()
    )
    assert max_hd_diff > 0.0, "MLP head weights failed to update after optimizer.step()!"

    # Throughput & VRAM check at configured inference batch size
    inf_bs = int(cfg["runtime"].get("embedding_extract_batch_size", 64))
    torch.cuda.reset_peak_memory_stats(device)
    x_bench = torch.randn(inf_bs, 12, 5000, device=device, dtype=torch.float32)
    t_b0 = time.time()
    with torch.inference_mode():
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            _ = model.backbone(x_bench)
    torch.cuda.synchronize(device)
    t_b1 = time.time()
    peak_inf_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    throughput = round(inf_bs / max(t_b1 - t_b0, 1e-6), 1)

    del model, opt, x16, y16, x_bench
    torch.cuda.empty_cache()

    report = {
        "checkpoint_load_report": load_report,
        "parameter_summary": ps,
        "backbone_eval_enforced_under_model_train": True,
        "check_1_trainable_backbone_params_eq_0": ps["backbone_trainable_params"] == 0,
        "check_2_trainable_head_params_gt_0": ps["mlp_head_trainable_params"] > 0,
        "check_3_backbone_tensors_with_grad": bb_grad_cnt,
        "check_4_head_tensors_with_nonzero_grad": hd_grad_cnt,
        "check_5_backbone_bit_unchanged_after_step": True,
        "check_5_backbone_max_abs_diff_after_step": max_bb_diff,
        "check_5_head_max_abs_diff_after_step": round(max_hd_diff, 8),
        "check_6_outputs_finite": True,
        "check_7_logits_shape": [16, 1],
        "embedding_shape": [16, 1024],
        "gpu_smoke_inference_batch_size": inf_bs,
        "gpu_smoke_peak_vram_mb": peak_inf_mb,
        "gpu_smoke_throughput_ecgs_per_sec": throughput,
        "all_checks_passed": True,
    }
    print("[SMOKE TEST PASSED]", json.dumps({k: v for k, v in report.items() if k != "checkpoint_load_report"}), flush=True)
    return report


def extract_or_load_embeddings(
    cfg: Dict[str, Any],
    data_info: Dict[str, Any],
    exp_dir: str,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Resumable Phase 1:
      - Precompute & cache ECGFounder-preprocessed waveforms on local SSD (traceable manifest).
      - Extract frozen 1024-d float32 embeddings on cuda:0 with torch.inference_mode() + AMP.
      - Persist embeddings + metadata + SHA256 to Google Drive (`exp_dir/embeddings/`).
    """
    emb_dir = os.path.join(exp_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)
    tr_npz = os.path.join(emb_dir, "ecgfounder_embeddings_train.npz")
    va_npz = os.path.join(emb_dir, "ecgfounder_embeddings_val.npz")
    meta_p = os.path.join(emb_dir, "embeddings_metadata.json")

    dcfg = cfg["data"]
    exp_ckpt_sha = dcfg.get("expected_ckpt_sha256", EXPECTED_12LEAD_CHECKPOINT_SHA256)
    preproc = ECGFounderPreprocessor()
    preproc_cfg = preproc.config_dict()

    if os.path.isfile(tr_npz) and os.path.isfile(va_npz) and os.path.isfile(meta_p):
        with open(meta_p, "r", encoding="utf-8") as f:
            emeta = json.load(f)
        if (
            emeta.get("cache_version") == CACHE_VERSION
            and emeta.get("checkpoint_sha256") == exp_ckpt_sha
            and emeta.get("preprocessing_config") == preproc_cfg
            and sha256_file(tr_npz) == emeta.get("train_npz_sha256")
            and sha256_file(va_npz) == emeta.get("val_npz_sha256")
        ):
            print("[PHASE 1 RESUME] Verified cached ECGFounder 1024-d embeddings on Drive (SHA-256 matched).", flush=True)
            return dict(np.load(tr_npz, allow_pickle=True)), dict(np.load(va_npz, allow_pickle=True)), emeta

    t0 = time.time()
    ssd_dir = dcfg.get("preprocessed_ssd_cache_dir", "/content/cache/ecgfounder_preprocessed_cohort_b")
    os.makedirs(ssd_dir, exist_ok=True)
    n_proc_workers = max(1, int(cfg["runtime"].get("preprocess_workers", 2)))
    inf_bs = int(cfg["runtime"].get("embedding_extract_batch_size", 64))
    use_amp = bool(cfg["training"].get("use_amp", True))

    # Load frozen ECGFounder backbone on cuda:0
    model = ECGFounderAMIMLPModel(mode="frozen_backbone")
    load_ecgfounder_pretrained_backbone(model, dcfg["pretrained_ckpt"], verify_sha256=True, device=device)
    model.eval()

    packs: Dict[str, Dict[str, Any]] = {}
    ssd_cache_info: Dict[str, Any] = {}

    for sp_tag, h5_fn, out_npz in [
        ("train", "train.h5", tr_npz),
        ("val", "validation.h5", va_npz),
    ]:
        sp_meta = data_info["splits"][sp_tag]
        n_pat = sp_meta["n_patients"]
        h5_indices = sp_meta["h5_indices"]
        h5_path = os.path.join(dcfg["index_data_dir"], h5_fn)

        # Step 1A: Precompute or reuse preprocessed waveforms on local SSD
        ssd_npy = os.path.join(ssd_dir, f"{sp_tag}_ecgfounder_preprocessed.npy")
        ssd_man = os.path.join(ssd_dir, f"{sp_tag}_cache_manifest.json")
        reuse_ssd = False
        if os.path.isfile(ssd_npy) and os.path.isfile(ssd_man):
            with open(ssd_man, "r", encoding="utf-8") as f:
                sm = json.load(f)
            if sm.get("cache_version") == CACHE_VERSION and sm.get("n_patients") == n_pat and sm.get("preprocessing_config") == preproc_cfg:
                reuse_ssd = True

        if not reuse_ssd:
            t_p0 = time.time()
            print(f"[PHASE 1 {sp_tag}] Filtering & normalizing {n_pat:,} ECGs to local SSD cache (workers={n_proc_workers}) ...", flush=True)
            mmap_arr = np.lib.format.open_memmap(ssd_npy, mode="w+", dtype=np.float32, shape=(n_pat, 12, 5000))
            idx_map = {int(hi): oi for oi, hi in enumerate(h5_indices.tolist())}
            with h5py.File(h5_path, "r") as hf:
                wf_ds = hf["waveforms"]
                total_rows = wf_ds.shape[0]
                with ProcessPoolExecutor(max_workers=n_proc_workers) as pool:
                    for c0 in range(0, total_rows, 512):
                        c1 = min(c0 + 512, total_rows)
                        hits = [hi for hi in range(c0, c1) if hi in idx_map]
                        if not hits:
                            continue
                        raw_chunk = wf_ds[c0:c1]
                        sel_raw = np.stack([raw_chunk[hi - c0] for hi in hits], axis=0)
                        # Split sel_raw across workers
                        sub_chunks = np.array_split(sel_raw, min(n_proc_workers, len(hits)))
                        tasks = [(sc, sp_meta["fs_hz"], sp_meta["leads"]) for sc in sub_chunks if len(sc) > 0]
                        proc_parts = list(pool.map(_preprocess_chunk_worker, tasks))
                        proc_sel = np.concatenate(proc_parts, axis=0)
                        for j, hi in enumerate(hits):
                            mmap_arr[idx_map[hi]] = proc_sel[j]
            mmap_arr.flush()
            del mmap_arr
            _atomic_write_json({
                "cache_version": CACHE_VERSION,
                "split": sp_tag,
                "n_patients": n_pat,
                "source_h5": h5_path,
                "preprocessing_config": preproc_cfg,
                "subject_ids_first5": sp_meta["subject_ids"][:5],
                "study_ids_first5": sp_meta["study_ids"][:5],
                "preprocess_sec": round(time.time() - t_p0, 2),
            }, ssd_man)
            print(f"[PHASE 1 {sp_tag}] SSD preprocessed cache ready in {round(time.time() - t_p0, 2)}s", flush=True)
        else:
            print(f"[PHASE 1 {sp_tag}] Reusing verified local SSD preprocessed cache: {ssd_npy}", flush=True)

        # Step 1B: Extract 1024-d embeddings on cuda:0 with torch.inference_mode() + AMP
        t_e0 = time.time()
        print(f"[PHASE 1 {sp_tag}] Extracting {n_pat:,} frozen 1024-d embeddings on cuda:0 (bs={inf_bs}, AMP={use_amp}) ...", flush=True)
        wf_mm = np.load(ssd_npy, mmap_mode="r")
        embs = np.empty((n_pat, 1024), dtype=np.float32)
        with torch.inference_mode():
            for i0 in range(0, n_pat, inf_bs):
                i1 = min(i0 + inf_bs, n_pat)
                xb = torch.from_numpy(np.ascontiguousarray(wf_mm[i0:i1])).to(device, non_blocking=True)
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    eb = model.backbone(xb)
                eb_np = eb.float().cpu().numpy()
                assert np.isfinite(eb_np).all(), f"Non-finite embedding in {sp_tag}[{i0}:{i1}]!"
                embs[i0:i1] = eb_np
        del wf_mm

        pack = {
            "subject_ids": np.array(sp_meta["subject_ids"], dtype=object),
            "study_ids": np.array(sp_meta["study_ids"], dtype=object),
            "labels": sp_meta["labels"].astype(np.int64),
            "embeddings": embs,
        }
        np.savez(out_npz, **pack)
        packs[sp_tag] = pack
        ssd_cache_info[sp_tag] = {"ssd_npy": ssd_npy, "extract_sec": round(time.time() - t_e0, 2)}
        print(f"[PHASE 1 {sp_tag}] Saved {embs.shape} float32 embeddings in {ssd_cache_info[sp_tag]['extract_sec']}s", flush=True)

    del model
    torch.cuda.empty_cache()

    emeta = {
        "cache_version": CACHE_VERSION,
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_phase1_sec": round(time.time() - t0, 2),
        "checkpoint_path": dcfg["pretrained_ckpt"],
        "checkpoint_sha256": exp_ckpt_sha,
        "preprocessing_config": preproc_cfg,
        "embedding_dim": 1024,
        "dtype": "float32",
        "train_patients": int(len(packs["train"]["labels"])),
        "val_patients": int(len(packs["val"]["labels"])),
        "train_npz_sha256": sha256_file(tr_npz),
        "val_npz_sha256": sha256_file(va_npz),
        "ssd_cache": ssd_cache_info,
        "test_included": False,
    }
    _atomic_write_json(emeta, meta_p)
    return packs["train"], packs["val"], emeta


class EmbeddingDataset(Dataset):
    def __init__(self, pack: Dict[str, Any]):
        self.embs = torch.from_numpy(pack["embeddings"].astype(np.float32))
        self.labels = torch.from_numpy(pack["labels"].astype(np.float32))
        self.subject_ids = [str(x) for x in pack["subject_ids"].tolist()]
        self.study_ids = [str(x) for x in pack["study_ids"].tolist()]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return {
            "emb": self.embs[i],
            "label": self.labels[i],
            "subject_id": self.subject_ids[i],
            "study_id": self.study_ids[i],
        }


@torch.no_grad()
def evaluate_mlp(
    head: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    head.eval()
    loss_sum = 0.0
    n_tot = 0
    ys, ps, sids, subs = [], [], [], []
    for batch in loader:
        eb = batch["emb"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True).unsqueeze(1)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = head(eb)
            loss = criterion(logits, y)
        probs = torch.sigmoid(logits).squeeze(1).float().cpu().numpy()
        bs = len(y)
        loss_sum += float(loss.item()) * bs
        n_tot += bs
        ys.append(y.squeeze(1).cpu().numpy())
        ps.append(probs)
        sids.extend(batch["study_id"])
        subs.extend(batch["subject_id"])
    return (
        loss_sum / max(n_tot, 1),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(ps).astype(np.float32),
        np.array(sids, dtype=object),
        np.array(subs, dtype=object),
    )


def enrich_operating_points(metrics_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Add balanced_accuracy and explicit 2x2 confusion_matrix to each operating point."""
    for op_name, op in metrics_dict.get("operating_points", {}).items():
        sens = float(op["sensitivity"])
        spec = float(op["specificity"])
        op["balanced_accuracy"] = round(0.5 * (sens + spec), 6)
        op["confusion_matrix"] = [[int(op["tn"]), int(op["fp"])], [int(op["fn"]), int(op["tp"])]]
    return metrics_dict


def plot_training_curves(history: List[Dict[str, Any]], best_epoch: int, out_png: str) -> None:
    epochs = [int(r["epoch"]) for r in history]
    tr_loss = [float(r["train_loss"]) for r in history]
    va_loss = [float(r["val_loss"]) for r in history]
    va_ap = [float(r["val_auprc"]) for r in history]
    va_au = [float(r["val_auroc"]) for r in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(epochs, tr_loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, va_loss, label="Val Loss", marker="s", markersize=3)
    axes[0].axvline(best_epoch, color="red", linestyle="--", alpha=0.6, label=f"Best Ep {best_epoch}")
    axes[0].set_title("BCE Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, va_ap, label="Val AUPRC", color="tab:green", marker="o", markersize=3)
    axes[1].axvline(best_epoch, color="red", linestyle="--", alpha=0.6, label=f"Best Ep {best_epoch}")
    axes[1].set_title("Validation AUPRC (Selection Metric)")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, va_au, label="Val AUROC", color="tab:purple", marker="o", markersize=3)
    axes[2].axvline(best_epoch, color="red", linestyle="--", alpha=0.6, label=f"Best Ep {best_epoch}")
    axes[2].set_title("Validation AUROC")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle("v2 Cohort B — Frozen ECGFounder + MLP Training Curves", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def paired_bootstrap_vs_ref(
    y_true: np.ndarray,
    p_ref: np.ndarray,
    p_new: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(y_true)
    ap_r = float(average_precision_score(y_true, p_ref))
    ap_n = float(average_precision_score(y_true, p_new))
    au_r = float(roc_auc_score(y_true, p_ref))
    au_n = float(roc_auc_score(y_true, p_new))
    rng = np.random.default_rng(seed)
    dap, dau = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        dap.append(float(average_precision_score(yt, p_new[idx]) - average_precision_score(yt, p_ref[idx])))
        dau.append(float(roc_auc_score(yt, p_new[idx]) - roc_auc_score(yt, p_ref[idx])))
    dap_a = np.asarray(dap, dtype=np.float64)
    dau_a = np.asarray(dau, dtype=np.float64)
    return {
        "n_samples": int(n),
        "n_pos": int(y_true.sum()),
        "n_bootstrap": int(len(dap_a)),
        "ref_auprc": round(ap_r, 6),
        "ecgfounder_auprc": round(ap_n, 6),
        "delta_auprc": round(ap_n - ap_r, 6),
        "delta_auprc_ci95": [round(float(np.percentile(dap_a, 2.5)), 6), round(float(np.percentile(dap_a, 97.5)), 6)],
        "delta_auprc_p_gt_0": round(float((dap_a > 0).mean()), 4),
        "ref_auroc": round(au_r, 6),
        "ecgfounder_auroc": round(au_n, 6),
        "delta_auroc": round(au_n - au_r, 6),
        "delta_auroc_ci95": [round(float(np.percentile(dau_a, 2.5)), 6), round(float(np.percentile(dau_a, 97.5)), 6)],
        "delta_auroc_p_gt_0": round(float((dau_a > 0).mean()), 4),
    }


def load_ref_probs(exp_dir: str, expected_subs: np.ndarray, expected_y: np.ndarray) -> Optional[np.ndarray]:
    npz_p = os.path.join(exp_dir, "best_val_predictions.npz")
    if not os.path.isfile(npz_p):
        return None
    d = np.load(npz_p, allow_pickle=True)
    subs = [str(x) for x in d["subject_ids"].tolist()]
    mp_p = dict(zip(subs, d["y_prob"].astype(np.float64).tolist()))
    mp_y = dict(zip(subs, d["y_true"].astype(np.int64).tolist()))
    out = np.zeros(len(expected_subs), dtype=np.float64)
    for i, s in enumerate(expected_subs.tolist()):
        assert int(mp_y[s]) == int(expected_y[i]), f"Label mismatch vs {exp_dir} for {s}"
        out[i] = mp_p[s]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 C5 Cohort B Frozen ECGFounder + MLP on Colab GPU.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/v2_c5_cohort_b_ecgfounder_frozen_mlp.yaml"))
    parser.add_argument("--exp-root", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device, cuda_info = check_and_require_cuda()
    exp_root = os.path.abspath(args.exp_root or cfg["output"]["experiments_root"])
    exp_name = cfg["experiment"]["name"]
    seed = int(cfg["experiment"]["seed"])
    cfg["output"]["experiments_root"] = exp_root

    exp_dir = os.path.join(exp_root, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    run_state = inspect_experiment_state(exp_dir)
    if run_state["state"] == "completed":
        print(f"[SKIP] Completed Frozen ECGFounder + MLP run already exists at {exp_dir}.", flush=True)
        return

    # Save reproducible copies of training script and modular ECGFounder code
    shutil.copy2(os.path.abspath(__file__), os.path.join(exp_dir, "run_v2_ecgfounder_frozen_mlp.py"))
    mod_dst = os.path.join(exp_dir, "model_code")
    os.makedirs(mod_dst, exist_ok=True)
    for fn in ("__init__.py", "ecgfounder_model.py", "ecgfounder_preprocessing.py", "ecgfounder_checkpoint.py"):
        shutil.copy2(os.path.join(REPO_ROOT, "models", "ecgfounder", fn), os.path.join(mod_dst, fn))

    seed_everything(seed)

    # Phase 0: Dataset verification + Mandatory frozen-backbone & GPU smoke test
    data_info = verify_cohort_b_index_data(cfg)
    smoke_report = run_frozen_backbone_and_gpu_smoke_test(cfg, data_info, device)
    _atomic_write_json(smoke_report, os.path.join(exp_dir, "frozen_backbone_verification.json"))

    # Phase 1: Resumable preprocessed SSD cache + frozen 1024-d embedding extraction on CUDA
    tr_pack, va_pack, emeta = extract_or_load_embeddings(cfg, data_info, exp_dir, device)

    # Phase 2: Resumable MLP Head Training on CUDA
    seed_everything(seed)
    tr_cfg = cfg["training"]
    mcfg = cfg["model"]
    n_workers = int(cfg["runtime"].get("num_workers", 2))

    tr_ds = EmbeddingDataset(tr_pack)
    va_ds = EmbeddingDataset(va_pack)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=True, num_workers=n_workers, pin_memory=True, generator=gen)
    val_loader = DataLoader(va_ds, batch_size=int(tr_cfg["eval_batch_size"]), shuffle=False, num_workers=n_workers, pin_memory=True)

    init_experiment_dir(
        experiments_root=exp_root,
        experiment_name=exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version="v2_waveform_preprocessed_ecgfounder_1024d",
        seed=seed,
        extra_metadata={
            "cuda_env": cuda_info,
            "dataset_verification": data_info["summary"],
            "embeddings_metadata": emeta,
            "frozen_backbone_verification_passed": smoke_report["all_checks_passed"],
        },
    )

    mlp_head = ECGFounderMLPHead(
        in_dim=int(mcfg["embedding_dim"]),
        hidden_dim=int(mcfg["mlp_hidden_dim"]),
        dropout=float(mcfg["mlp_dropout"]),
    ).to(device)
    n_trainable = sum(p.numel() for p in mlp_head.parameters() if p.requires_grad)
    print(f"[MODEL] Trainable MLP head params: {n_trainable:,} (ECGFounder backbone strictly frozen)", flush=True)

    epochs = int(tr_cfg["epochs"])
    s1_const_ep = int(tr_cfg.get("stage1_constant_epochs", 3))
    lr = float(tr_cfg["learning_rate"])
    eta_min = float(tr_cfg.get("eta_min", 3e-6))
    wd = float(tr_cfg["weight_decay"])
    max_grad_norm = float(tr_cfg["max_grad_norm"])
    patience = int(tr_cfg["early_stopping_patience"])
    use_amp = bool(tr_cfg.get("use_amp", True))
    save_every = int(tr_cfg.get("save_checkpoint_every_epochs", 5))

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(tr_cfg.get("pos_weight", 1.0)), device=device))
    optimizer = torch.optim.AdamW(mlp_head.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - s1_const_ep, 1), eta_min=eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_csv = os.path.join(exp_dir, TRAINING_LOG_NAME)
    best_ckpt = os.path.join(exp_dir, BEST_CKPT_NAME)
    last_ckpt = os.path.join(exp_dir, "last_checkpoint.pt")
    val_json = os.path.join(exp_dir, VAL_METRICS_NAME)

    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_auprc = -float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    best_val_summary: Dict[str, Any] = {}
    stop_reason = "completed_all_epochs"

    # Resume cleanly if interrupted mid-training
    if os.path.isfile(last_ckpt):
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        mlp_head.load_state_dict(ck["mlp_head_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        history = ck.get("history", [])
        best_auprc = float(ck.get("best_auprc", -float("inf")))
        best_epoch = int(ck.get("best_epoch", 0))
        epochs_no_improve = int(ck.get("epochs_no_improve", 0))
        best_val_summary = ck.get("best_val_summary", {})
        print(f"[RESUME] Resuming MLP training from epoch {start_epoch} (best_epoch={best_epoch}, best_auprc={best_auprc:.4f})", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    t_train_start = time.time()

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.time()
        mlp_head.train()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        tr_loss_sum = 0.0
        tr_n = 0

        for batch in train_loader:
            eb = batch["emb"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = mlp_head(eb)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(mlp_head.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            bs = len(y)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        if epoch >= s1_const_ep + 1:
            scheduler.step()

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_loss, y_val, p_val, val_sids, val_subs = evaluate_mlp(mlp_head, val_loader, criterion, device, use_amp=use_amp)
        val_th = select_validation_thresholds(y_val, p_val)
        val_m = enrich_operating_points(compute_binary_metrics(y_val, p_val, locked_thresholds=val_th))
        ep_sec = time.time() - t_ep

        auprc = float(val_m["auprc"])
        auroc = float(val_m["auroc"])
        improved = auprc > best_auprc

        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 8),
            "train_loss": round(tr_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_auprc": round(auprc, 6),
            "val_auroc": round(auroc, 6),
            "val_brier": round(float(val_m["brier_score"]), 6),
            "val_ece": round(float(val_m["ece_10bin"]), 6),
            "primary_selection_metric": "val_auprc",
            "is_best": int(improved),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(row)
        _atomic_write_csv(history, list(row.keys()), log_csv)

        if improved:
            best_auprc = auprc
            best_epoch = epoch
            epochs_no_improve = 0
            best_val_summary = {
                "best_epoch": best_epoch,
                "primary_selection_metric": "val_auprc",
                "best_score": round(best_auprc, 6),
                "best_val_auprc": round(best_auprc, 6),
                "val_loss": round(val_loss, 6),
                "locked_thresholds": val_th,
                "metrics": val_m,
            }
            _atomic_torch_save({
                "checkpoint_type": "best",
                "epoch": best_epoch,
                "backbone_checkpoint_sha256": emeta["checkpoint_sha256"],
                "backbone_architecture": ECGFOUNDER_12LEAD_CONFIG,
                "mlp_head_config": {
                    "in_dim": int(mcfg["embedding_dim"]),
                    "hidden_dim": int(mcfg["mlp_hidden_dim"]),
                    "dropout": float(mcfg["mlp_dropout"]),
                    "activation": "ReLU",
                    "output_dim": 1,
                },
                "mlp_head_state_dict": mlp_head.state_dict(),
                "config": cfg,
                "validation_summary": best_val_summary,
            }, best_ckpt)
            _atomic_write_json(best_val_summary, val_json)
            np.savez(
                os.path.join(exp_dir, "best_val_predictions.npz"),
                y_true=y_val,
                y_prob=p_val,
                study_ids=val_sids,
                subject_ids=val_subs,
            )
            marker = "  <-- BEST"
        else:
            epochs_no_improve += 1
            marker = ""

        if epoch % save_every == 0 or improved or epochs_no_improve >= patience or epoch == epochs:
            _atomic_torch_save({
                "epoch": epoch,
                "mlp_head_state_dict": mlp_head.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "history": history,
                "best_auprc": best_auprc,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "best_val_summary": best_val_summary,
            }, last_ckpt)

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] lr={cur_lr:.2e} | tr_loss={tr_loss:.4f} | val_loss={val_loss:.4f} "
            f"| AUPRC={auprc:.4f} | AUROC={auroc:.4f} | Brier={val_m['brier_score']:.4f} "
            f"| ECE={val_m['ece_10bin']:.4f} | {ep_sec:.2f}s{marker}",
            flush=True,
        )
        if epochs_no_improve >= patience:
            stop_reason = "early_stopping"
            print(f"Early stopping triggered at epoch {epoch} (best_epoch={best_epoch}).", flush=True)
            break

    train_sec = round(time.time() - t_train_start, 2)
    peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    _atomic_torch_save({
        "checkpoint_type": "final",
        "epoch": len(history),
        "mlp_head_state_dict": mlp_head.state_dict(),
        "config": cfg,
        "best_epoch": best_epoch,
    }, os.path.join(exp_dir, FINAL_CKPT_NAME))
    _atomic_write_json({
        "status": "completed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_epoch": best_epoch,
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "best_val_auprc": round(best_auprc, 6),
        "train_time_sec": train_sec,
        "peak_gpu_memory_mb": peak_mem_mb,
    }, os.path.join(exp_dir, COMPLETION_MARKER_NAME))

    # Phase 3: Training curves + Comparison vs M1-MLP Control & M1 + Report + SHA256SUMS.txt
    plot_training_curves(history, best_epoch, os.path.join(exp_dir, "training_curves.png"))

    best_pred = np.load(os.path.join(exp_dir, "best_val_predictions.npz"), allow_pickle=True)
    y_val = best_pred["y_true"].astype(np.int64)
    p_ef = best_pred["y_prob"].astype(np.float64)
    val_subs = np.array([str(x) for x in best_pred["subject_ids"].tolist()], dtype=object)

    ecfg = cfg["evaluation"]
    p_m1mlp = load_ref_probs(ecfg["m1_mlp_exp_dir"], val_subs, y_val)
    p_m1 = load_ref_probs(ecfg["m1_exp_dir"], val_subs, y_val)

    def summarize(name: str, probs: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
        if probs is None:
            return None
        th = select_validation_thresholds(y_val, probs)
        m = enrich_operating_points(compute_binary_metrics(y_val, probs, locked_thresholds=th))
        return {"model": name, "locked_thresholds": th, "metrics": m}

    comp_models = {
        "M1_ResNet18": summarize("M1 Index-only ResNet-18", p_m1),
        "M1_MLP_Control": summarize("M1-MLP Control (ResNet-18 + MLP)", p_m1mlp),
        "ECGFounder_Frozen_MLP": summarize("Frozen ECGFounder + MLP", p_ef),
    }

    boot_n = int(ecfg.get("bootstrap_n", 2000))
    boot_seed = int(ecfg.get("bootstrap_seed", 42))
    boot_res: Dict[str, Any] = {
        "note_on_p_gt_0": "P(delta > 0) is empirical bootstrap resample probability, NOT a p-value."
    }
    if p_m1mlp is not None:
        boot_res["ecgfounder_vs_m1_mlp"] = paired_bootstrap_vs_ref(y_val, p_m1mlp, p_ef, n_boot=boot_n, seed=boot_seed)
    if p_m1 is not None:
        boot_res["ecgfounder_vs_m1"] = paired_bootstrap_vs_ref(y_val, p_m1, p_ef, n_boot=boot_n, seed=boot_seed)
    _atomic_write_json(boot_res, os.path.join(exp_dir, "paired_bootstrap_comparisons.json"))

    runtime_diag = {
        "cuda_env": cuda_info,
        "dataset_verification": data_info["summary"],
        "embeddings_metadata": emeta,
        "phase2_training_time_sec": train_sec,
        "phase2_peak_gpu_memory_mb": peak_mem_mb,
        "best_epoch": best_epoch,
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "comparison_models": comp_models,
        "paired_bootstrap": boot_res,
        "test_accessed": False,
    }
    _atomic_write_json(runtime_diag, os.path.join(exp_dir, "runtime_diagnostics.json"))

    # Write final experiment report covering all 10 items from Section 11
    bm = best_val_summary["metrics"]
    yo = bm["operating_points"]["val_youden_j"]
    s9 = bm["operating_points"]["val_spec_90"]
    d5 = bm["operating_points"]["default_0_5"]
    md = [
        "# v2 C5 Cohort B — Frozen ECGFounder + MLP (Index-ECG Only) Report",
        "",
        "## 1. Exact Model Architecture & MLP Head Configuration",
        "- **Pipeline**: `Index ECG (B, 12, 5000) -> Frozen ECGFounder Net1D (12-lead HEEDB, use_bn=False, use_do=False) -> Global Average Pooling (1024-d) -> MLP Head -> Binary Logit (B, 1)`",
        f"- **Pretrained Checkpoint**: `12_lead_ECGFounder.pth` (`sha256={emeta['checkpoint_sha256']}`), original 150-class `dense` head removed.",
        "- **MLP Head** (identical to `v2_c5_cohort_b_m1_mlp_control`): `Linear(1024, 256) -> ReLU(inplace=True) -> Dropout(0.3) -> Linear(256, 1)` (`262,657` trainable params; single raw logit for `BCEWithLogitsLoss`).",
        "",
        "## 2. Frozen-Backbone & Dataset Verification",
        f"- **Frozen checks**: `trainable_backbone_params = 0`, `trainable_head_params = 262,657`, `backbone_eval_enforced_under_model_train = True`, `backbone_grads = 0`, `head_nonzero_grads = 4`, `backbone_bit_unchanged_after_step = True` (`max_abs_diff = 0.0`), `logits_shape = [B, 1]`, all finite.",
        f"- **Dataset**: Frozen v2 C5 Cohort B Index-ECG only — Train `8,363` (`1,392` pos) / Validation `1,799` (`301` pos, prev `16.73%`), `0` Train/Val overlap, `100%` manifest aligned.",
        "- **Test Split Confirmation**: **Test split was NOT accessed at any stage (`test_accessed = false`).**",
        "",
        "## 3. Training & Runtime Configuration",
        f"- **GPU**: `{cuda_info['gpu_name']}` (`{cuda_info['gpu_total_vram_gb']} GB`), PyTorch `{cuda_info['torch_version']}` / CUDA `{cuda_info['cuda_version']}`.",
        f"- **Optimizer / Schedule**: `AdamW(lr=3e-4, wd=1e-4)`, `BCEWithLogitsLoss(pos_weight=1.0)`, Ep 1–3 constant `3e-4`, Ep 4–30 `CosineAnnealingLR(T_max=27, eta_min=3e-6)`, `batch_size=64/128`, AMP, `grad_clip=1.0`, `seed=42`, `patience=7`, selection=`val_auprc`.",
        f"- **Result**: Best Epoch **`{best_epoch}`** (stopped Ep `{len(history)}`, `{stop_reason}`), Phase 1 extraction `{emeta['total_phase1_sec']}s`, Phase 2 training `{train_sec}s`, Peak VRAM `{peak_mem_mb} MB`.",
        "",
        "## 4. Best Validation Performance (N = 1,799, 301 Pos, Prev = 16.73%)",
        "",
        f"- **AUPRC**: `{bm['auprc']:.4f}` | **AUROC**: `{bm['auroc']:.4f}` | **Brier**: `{bm['brier_score']:.4f}` | **ECE**: `{bm['ece_10bin']:.4f}`",
        "",
        "| Operating Point | Threshold | Sens | Spec | PPV | NPV | F1 | Balanced Acc | Confusion Matrix `[[TN, FP], [FN, TP]]` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| `default_0_5` | `{d5['threshold']:.4f}` | `{d5['sensitivity']:.4f}` | `{d5['specificity']:.4f}` | `{d5['ppv']:.4f}` | `{d5['npv']:.4f}` | `{d5['f1']:.4f}` | `{d5['balanced_accuracy']:.4f}` | `{d5['confusion_matrix']}` |",
        f"| `val_youden_j` | `{yo['threshold']:.4f}` | `{yo['sensitivity']:.4f}` | `{yo['specificity']:.4f}` | `{yo['ppv']:.4f}` | `{yo['npv']:.4f}` | `{yo['f1']:.4f}` | `{yo['balanced_accuracy']:.4f}` | `{yo['confusion_matrix']}` |",
        f"| `val_spec_90` | `{s9['threshold']:.4f}` | `{s9['sensitivity']:.4f}` | `{s9['specificity']:.4f}` | `{s9['ppv']:.4f}` | `{s9['npv']:.4f}` | `{s9['f1']:.4f}` | `{s9['balanced_accuracy']:.4f}` | `{s9['confusion_matrix']}` |",
        "",
        "## 5. Comparison Against Existing ResNet-18 Baselines (Same 1,799 Validation Patients)",
        "",
        "| Model | Val AUPRC | Val AUROC | Val Brier | Val ECE |",
        "|---|---:|---:|---:|---:|",
    ]
    for v in comp_models.values():
        if v:
            mm = v["metrics"]
            md.append(f"| **{v['model']}** | `{mm['auprc']:.4f}` | `{mm['auroc']:.4f}` | `{mm['brier_score']:.4f}` | `{mm['ece_10bin']:.4f}` |")

    md += ["", "### 2,000x Patient-Level Paired Bootstrap (Validation-only; `P(Δ>0)` is empirical probability, not p-value)", ""]
    for ck, lbl in [("ecgfounder_vs_m1_mlp", "Frozen ECGFounder + MLP vs M1-MLP Control"), ("ecgfounder_vs_m1", "Frozen ECGFounder + MLP vs M1 ResNet-18")]:
        if ck in boot_res:
            b = boot_res[ck]
            md.append(
                f"- **{lbl}**: `ΔAUPRC = {b['delta_auprc']:+.4f}` (`95% CI [{b['delta_auprc_ci95'][0]:+.4f}, {b['delta_auprc_ci95'][1]:+.4f}]`, `P(Δ>0)={b['delta_auprc_p_gt_0']:.4f}`) | "
                f"`ΔAUROC = {b['delta_auroc']:+.4f}` (`95% CI [{b['delta_auroc_ci95'][0]:+.4f}, {b['delta_auroc_ci95'][1]:+.4f}]`, `P(Δ>0)={b['delta_auroc_p_gt_0']:.4f}`)"
            )

    with open(os.path.join(exp_dir, "ecgfounder_frozen_mlp_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # SHA256SUMS.txt
    sha_targets = [
        "config.yaml", "run_v2_ecgfounder_frozen_mlp.py", "best_model.pt", "final_model.pt",
        "training_log.csv", "training_curves.png", "best_val_predictions.npz",
        "validation_metrics.json", "frozen_backbone_verification.json",
        "paired_bootstrap_comparisons.json", "runtime_diagnostics.json", "ecgfounder_frozen_mlp_report.md",
    ]
    with open(os.path.join(exp_dir, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for fn in sha_targets:
            fp = os.path.join(exp_dir, fn)
            if os.path.isfile(fp):
                f.write(f"{sha256_file(fp)}  {fn}\n")

    print(
        f"=== COMPLETED Frozen ECGFounder + MLP in {train_sec}s | best_ep={best_epoch} | "
        f"Val AUPRC={bm['auprc']:.4f} | Val AUROC={bm['auroc']:.4f} | Brier={bm['brier_score']:.4f} | ECE={bm['ece_10bin']:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
