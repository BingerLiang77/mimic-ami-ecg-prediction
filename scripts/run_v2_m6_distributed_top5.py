#!/usr/bin/env python3
"""
v2 C5 Cohort B — M6 Temporally Distributed Top-5 Historical ECG Cross-Attention.

Strictly runs on Google Colab NVIDIA CUDA GPU (Tesla T4; refuses CPU/MPS).
Zero Test access; does not modify M6 dataset, Cohort B manifests, or M1/M4-R1/M5 artifacts.

Phases:
  Phase 0: Full pre-training integrity verification & end-to-end waveform smoke test:
           - Verify M1 Ep5 encoder SHA-256 & tensor-by-tensor equality with M4-R1's M1 ckpt
           - Verify encoder has zero gradients, zero weight update, zero BN stat drift
           - Verify Cross-Attention handles k = 0, 1, 2, 3, 4, 5 historical ECGs
           - Verify padding mask strictly ignores padded slots & H0 context is exact 0.0
           - Verify M6 waveform HDF5 <-> M6 manifests <-> index HDF5 100% alignment,
             zero Train/Val overlap, zero future/duplicate/index ECG leakage
  Phase 1: Exact deterministic frozen M1 Ep5 CUDA AMP embedding extraction from M6 HDF5s
           (mathematically identical to running frozen eval() encoder each epoch)
  Phase 2: Train fusion head (time MLP + 4-head Cross-Attention + classifier) with M4-R1
           training config (Stage 1 Ep 1-3 constant 3e-4, Ep 4-30 CosineAnnealingLR to 3e-6;
           encoder frozen throughout; AdamW wd=1e-4; pos_weight=1.0; batch 64/128; AMP;
           grad clip 1.0; workers=2; patience=7; max 30 ep; seed=42; val_auprc selection)
  Phase 3: 5-way Validation evaluation (M1, M1-MLP, M4-R1, M5, M6), operating points
           (Youden + Spec>=90%), 2,000x paired bootstrap (M6 vs M4-R1, M6 vs M1-MLP, M6 vs M5),
           9-bucket stratified diagnostics by ORIGINAL 365d QC-usable count, report + SHA256SUMS.txt.
"""

from __future__ import annotations

import argparse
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
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.experiment_utils import init_experiment_dir
from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds
from src.models.m5_unlimited_model import build_m5_unlimited_model
from src.models.resnet1d import resnet18_1d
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

BUCKETS_9 = ["H0", "H1", "H2", "H3", "H4-5", "H6-10", "H11-20", "H21-50", "H>50"]


def assign_bucket_9(c: int) -> str:
    if c == 0:
        return "H0"
    if c == 1:
        return "H1"
    if c == 2:
        return "H2"
    if c == 3:
        return "H3"
    if c <= 5:
        return "H4-5"
    if c <= 10:
        return "H6-10"
    if c <= 20:
        return "H11-20"
    if c <= 50:
        return "H21-50"
    return "H>50"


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
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for M6. Refusing to fall back to CPU/MPS.")
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": True,
        "device_count": torch.cuda.device_count(),
        "gpu_name": props.name,
        "gpu_total_vram_gb": round(props.total_memory / (1024 ** 3), 2),
    }
    print("[CUDA CHECK]", json.dumps(info), flush=True)
    return dev, info


def load_frozen_m1_encoder(
    ckpt_path: str,
    expected_epoch: int,
    expected_sha256: Optional[str],
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any], Dict[str, torch.Tensor]]:
    """Load Cohort B M1 Epoch 5 ResNet-18 encoder, verify SHA-256 & tensor match, freeze strictly."""
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"M1 checkpoint not found: {ckpt_path}")
    ckpt_sha = sha256_file(ckpt_path)
    if expected_sha256 and ckpt_sha != expected_sha256:
        raise RuntimeError(f"M1 checkpoint SHA-256 mismatch: {ckpt_sha} != {expected_sha256}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ep = int(ckpt.get("epoch", -1))
    if ep != expected_epoch:
        raise RuntimeError(f"Expected M1 best epoch {expected_epoch}, got {ep}")

    m1_sd = ckpt["model_state_dict"]
    enc = resnet18_1d(in_channels=12, base_filters=64, kernel_size=7, num_classes=1)
    enc_sd = enc.state_dict()
    enc_keys = [k for k in enc_sd.keys() if not k.startswith("fc.")]
    load_dict = {k: m1_sd[k].clone() for k in enc_keys}
    missing, unexpected = enc.load_state_dict(load_dict, strict=False)
    if [k for k in missing if not k.startswith("fc.")] or unexpected:
        raise RuntimeError(f"M1 encoder mismatch: missing={missing}, unexpected={unexpected}")

    # Verify tensor-by-tensor bit-for-bit equality
    for k in enc_keys:
        if not torch.equal(enc.state_dict()[k], m1_sd[k]):
            raise RuntimeError(f"Bit-for-bit tensor verification failed on {k}")

    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()
    enc.to(device)

    ref_state = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items() if not k.startswith("fc.")}
    meta = {
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_epoch": ep,
        "n_verified_tensors": len(enc_keys),
        "bit_for_bit_verified": True,
        "frozen_eval_bn": True,
    }
    print(f"[M1 ENCODER] Loaded & bit-verified Ep {ep} ({len(enc_keys)} tensors, sha256={ckpt_sha[:16]}...)", flush=True)
    return enc, meta, ref_state


def run_pretraining_smoke_test(
    enc: nn.Module,
    enc_ref_state: Dict[str, torch.Tensor],
    model_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """
    Mandatory end-to-end smoke test on cuda:0:
    1. Encoder + M6 fusion handles k = 0, 1, 2, 3, 4, 5 historical ECGs
    2. H0 skips attention & produces exact 0.0 context vector
    3. Padding mask strictly ignores padded slots (perturbing padded values -> 0.0 output diff)
    4. After backward + AdamW step: encoder has zero grads, zero weight drift, zero BN stat drift
    """
    print("[SMOKE TEST] Running mandatory pre-training checks on cuda:0 ...", flush=True)
    fusion = build_m5_unlimited_model(model_cfg).to(device)
    fusion.eval()

    # Test 1: H0 bypass check (exact 0.0 context + attention skipped when batch is all H0)
    hook_state = {"attn_called": False, "ctx_max_abs": None}
    h1 = fusion.cross_attn.register_forward_hook(lambda m, i, o: hook_state.__setitem__("attn_called", True))
    h2 = fusion.classifier.register_forward_pre_hook(lambda m, i: hook_state.__setitem__("ctx_max_abs", float(i[0][:, 512:].abs().max().item())))
    with torch.no_grad():
        _ = fusion(
            torch.randn(2, 512, device=device),
            torch.zeros(2, 0, 512, device=device),
            torch.zeros(2, 0, device=device),
            torch.zeros(2, 0, dtype=torch.bool, device=device),
        )
    h1.remove()
    h2.remove()
    assert not hook_state["attn_called"] and hook_state["ctx_max_abs"] == 0.0, f"H0 bypass failed: {hook_state}"

    # Test 2: Mixed batch with k = 0, 1, 2, 3, 4, 5 historical ECGs (real 12x5000 waveforms through frozen encoder)
    ks = [0, 1, 2, 3, 4, 5]
    bsz = len(ks)
    max_k = 5
    idx_wf = torch.randn(bsz, 12, 5000, device=device)
    hist_wf_a = torch.randn(bsz, max_k, 12, 5000, device=device)
    hist_wf_b = hist_wf_a.clone()
    hist_days_a = torch.zeros(bsz, max_k, device=device)
    hist_days_b = torch.zeros(bsz, max_k, device=device)
    hist_mask = torch.zeros(bsz, max_k, dtype=torch.bool, device=device)

    for b, k in enumerate(ks):
        if k > 0:
            hist_mask[b, :k] = True
            # Strictly old-to-new days
            hist_days_a[b, :k] = torch.linspace(250.0, 5.0, k, device=device)
            hist_days_b[b, :k] = hist_days_a[b, :k]
        # Perturb padded slots wildly in B to prove padding mask completely blocks them
        if k < max_k:
            hist_wf_b[b, k:] = torch.randn(max_k - k, 12, 5000, device=device) * 50.0
            hist_days_b[b, k:] = 999.0

    def encode_wf(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = enc.stem(x)
            h = enc.layer1(h)
            h = enc.layer2(h)
            h = enc.layer3(h)
            h = enc.layer4(h)
            return enc.avgpool(h).flatten(1)

    with torch.no_grad():
        ie = encode_wf(idx_wf)
        he_a = encode_wf(hist_wf_a.view(bsz * max_k, 12, 5000)).view(bsz, max_k, 512)
        he_b = encode_wf(hist_wf_b.view(bsz * max_k, 12, 5000)).view(bsz, max_k, 512)

        # Capture H0 context inside mixed batch (row 0 has k=0!)
        mixed_h0_ctx = {}
        h_mix = fusion.classifier.register_forward_pre_hook(
            lambda m, i: mixed_h0_ctx.__setitem__("h0_row_ctx_max_abs", float(i[0][0, 512:].abs().max().item()))
        )
        out_a = fusion(ie, he_a, hist_days_a, hist_mask)
        out_b = fusion(ie, he_b, hist_days_b, hist_mask)
        h_mix.remove()

    pad_diff = float((out_a - out_b).abs().max().item())
    assert pad_diff == 0.0, f"Padding mask leak! max diff={pad_diff}"
    assert mixed_h0_ctx["h0_row_ctx_max_abs"] == 0.0, f"Mixed batch H0 context non-zero: {mixed_h0_ctx}"
    assert torch.isfinite(out_a).all(), "Non-finite logits in smoke test!"

    # Test 3: Backward + AdamW step -> encoder zero grad, zero weight drift, zero BN stat drift
    fusion.train()
    enc.eval()
    opt = torch.optim.AdamW(fusion.parameters(), lr=3e-4, weight_decay=1e-4)
    opt.zero_grad(set_to_none=True)
    # Run forward WITHOUT no_grad on encoder to prove requires_grad=False + eval() protects encoder completely
    with torch.amp.autocast(device_type="cuda", enabled=True):
        h = enc.stem(idx_wf)
        h = enc.layer1(h)
        h = enc.layer2(h)
        h = enc.layer3(h)
        h = enc.layer4(h)
        ie_tr = enc.avgpool(h).flatten(1)
        logits = fusion(ie_tr, he_a, hist_days_a, hist_mask)
        loss = nn.BCEWithLogitsLoss()(logits, torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], device=device))
    loss.backward()

    enc_any_grad = any(p.grad is not None for p in enc.parameters())
    assert not enc_any_grad, "Frozen encoder received non-None gradients!"
    opt.step()

    max_w_diff = 0.0
    max_bn_diff = 0.0
    for k, ref_v in enc_ref_state.items():
        cur_v = enc.state_dict()[k].detach().cpu()
        diff = float((cur_v.float() - ref_v.float()).abs().max().item())
        if "running_" in k or "num_batches_tracked" in k:
            max_bn_diff = max(max_bn_diff, diff)
        else:
            max_w_diff = max(max_w_diff, diff)
    assert max_w_diff == 0.0 and max_bn_diff == 0.0, f"Encoder drifted! w={max_w_diff}, bn={max_bn_diff}"

    del fusion, opt
    torch.cuda.empty_cache()

    report = {
        "k_values_tested": ks,
        "h0_all_zero_batch_attn_skipped": not hook_state["attn_called"],
        "h0_all_zero_batch_ctx_max_abs": hook_state["ctx_max_abs"],
        "h0_mixed_batch_ctx_max_abs": mixed_h0_ctx["h0_row_ctx_max_abs"],
        "padding_mask_invariance_max_abs_diff": pad_diff,
        "encoder_any_grad_after_backward": enc_any_grad,
        "encoder_weight_max_abs_diff_after_step": max_w_diff,
        "encoder_bn_stats_max_abs_diff_after_step": max_bn_diff,
        "smoke_test_passed": True,
    }
    print("[SMOKE TEST PASSED]", json.dumps(report), flush=True)
    return report


def verify_m6_data_integrity(cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Verify M6 manifests, M6 HDF5s, index HDF5s, and audit counts are 100% consistent (zero Test)."""
    dcfg = cfg["data"]
    m6_dir = dcfg["m6_data_dir"]
    idx_dir = dcfg["index_data_dir"]

    pat_df = pd.read_parquet(os.path.join(m6_dir, "m6_patient_manifest.parquet"))
    hist_df = pd.read_parquet(os.path.join(m6_dir, "m6_history_manifest.parquet"))
    aud_df = pd.read_csv(dcfg["audit_counts_csv"], dtype={"subject_id": str})

    pat_df["subject_id"] = pat_df["subject_id"].astype(str)
    pat_df["index_study_id"] = pat_df["index_study_id"].astype(str)
    hist_df["subject_id"] = hist_df["subject_id"].astype(str)
    hist_df["index_study_id"] = hist_df["index_study_id"].astype(str)
    hist_df["historical_study_id"] = hist_df["historical_study_id"].astype(str)

    # 1. Exact patient counts & zero Train/Val overlap
    assert set(pat_df["split"].unique()) == {"train", "val"}
    tr_pat = pat_df[pat_df["split"] == "train"]
    va_pat = pat_df[pat_df["split"] == "val"]
    assert len(tr_pat) == 8363 and len(va_pat) == 1799
    assert len(set(tr_pat["subject_id"]) & set(va_pat["subject_id"])) == 0

    # 2. Exact match with unlimited_history_audit original counts
    aud_map = dict(zip(aud_df["subject_id"], aud_df["n_qc_usable_365d"].astype(int)))
    for r in pat_df.itertuples(index=False):
        assert aud_map[r.subject_id] == int(r.original_historical_count)

    # 3. Historical manifest rules: no future ECG, no duplicates, no index ECG, max 5, old-to-new
    assert hist_df["historical_study_id"].nunique() == len(hist_df)
    assert (hist_df["historical_study_id"] != hist_df["index_study_id"]).all()
    assert ((hist_df["days_before_index"] > 0.0) & (hist_df["days_before_index"] <= 365.0)).all()
    assert (pat_df["selected_history_count"] <= 5).all()
    assert (pat_df["selected_history_count"] == np.minimum(pat_df["original_historical_count"], 5)).all()

    # 4. Cross-check HDF5 metadata against manifests for both Train & Validation
    for sp, h5_fn, idx_fn in [
        ("train", "m6_historical_waveforms_train.h5", "train.h5"),
        ("val", "m6_historical_waveforms_validation.h5", "validation.h5"),
    ]:
        h_sp = hist_df[hist_df["split"] == sp].reset_index(drop=True)
        with h5py.File(os.path.join(m6_dir, h5_fn), "r") as hf:
            assert hf["waveforms"].shape == (len(h_sp), 12, 5000)
            hf_sub = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]]
            hf_hsid = [x.decode() if isinstance(x, bytes) else str(x) for x in hf["historical_study_ids"][:]]
            hf_lbl = hf["labels"][:].astype(np.int64)
            assert hf_sub == h_sp["subject_id"].tolist(), f"{sp} HDF5 subject_id mismatch!"
            assert hf_hsid == h_sp["historical_study_id"].tolist(), f"{sp} HDF5 historical_study_id mismatch!"
            assert np.array_equal(hf_lbl, h_sp["label"].to_numpy(dtype=np.int64)), f"{sp} HDF5 label mismatch!"

        p_sp = pat_df[pat_df["split"] == sp]
        with h5py.File(os.path.join(idx_dir, idx_fn), "r") as ixf:
            sel = np.flatnonzero(ixf["in_cohort_B"][:].astype(np.int8) == 1)
            ix_subs = set(x.decode() if isinstance(x, bytes) else str(x) for x in ixf["subject_ids"][sel])
            assert ix_subs == set(p_sp["subject_id"]), f"{sp} index HDF5 Cohort B patient mismatch!"

    info = {
        "train_patients": 8363,
        "val_patients": 1799,
        "train_h0_patients": int((tr_pat["selected_history_count"] == 0).sum()),
        "val_h0_patients": int((va_pat["selected_history_count"] == 0).sum()),
        "train_m6_hist_ecgs": int((hist_df["split"] == "train").sum()),
        "val_m6_hist_ecgs": int((hist_df["split"] == "val").sum()),
        "zero_train_val_overlap": True,
        "zero_duplicate_or_future_or_index_ecgs": True,
        "manifest_hdf5_100pct_matched": True,
        "test_accessed": False,
    }
    print("[DATA INTEGRITY PASSED]", json.dumps(info), flush=True)
    return pat_df, hist_df, info


@torch.no_grad()
def encode_h5_subset_cuda(
    enc: nn.Module,
    h5_path: str,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Encode selected rows sequentially in chunks on cuda:0 with AMP, returning raw float32 (N, 512)."""
    n = len(indices)
    out = np.empty((n, 512), dtype=np.float32)
    if n == 0:
        return out
    with h5py.File(h5_path, "r") as hf:
        ds = hf["waveforms"]
        idx_map = {int(h_i): out_i for out_i, h_i in enumerate(indices.tolist())}
        total_h5 = ds.shape[0]
        buf_x: List[np.ndarray] = []
        buf_oi: List[int] = []

        def flush():
            if not buf_x:
                return
            x_t = torch.from_numpy(np.stack(buf_x, axis=0)).to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=True):
                h = enc.stem(x_t)
                h = enc.layer1(h)
                h = enc.layer2(h)
                h = enc.layer3(h)
                h = enc.layer4(h)
                emb = enc.avgpool(h).flatten(1)
            emb_np = emb.detach().float().cpu().numpy()
            assert np.isfinite(emb_np).all(), "Non-finite embedding produced!"
            for j, oi in enumerate(buf_oi):
                out[oi] = emb_np[j]
            buf_x.clear()
            buf_oi.clear()

        for c0 in range(0, total_h5, 512):
            c1 = min(c0 + 512, total_h5)
            hits = [hi for hi in range(c0, c1) if hi in idx_map]
            if not hits:
                continue
            chunk = ds[c0:c1]
            for hi in hits:
                buf_x.append(chunk[hi - c0])
                buf_oi.append(idx_map[hi])
                if len(buf_x) >= batch_size:
                    flush()
        flush()
    return out


def extract_or_load_m6_embeddings(
    cfg: Dict[str, Any],
    enc: nn.Module,
    pat_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    exp_dir: str,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Resumable Phase 1: extract frozen M1 Ep5 512-d float32 embeddings from M6 HDF5s on cuda:0."""
    emb_dir = os.path.join(exp_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)
    tr_npz = os.path.join(emb_dir, "m6_embeddings_train.npz")
    va_npz = os.path.join(emb_dir, "m6_embeddings_val.npz")
    meta_p = os.path.join(emb_dir, "m6_embeddings_metadata.json")

    if os.path.isfile(tr_npz) and os.path.isfile(va_npz) and os.path.isfile(meta_p):
        with open(meta_p, "r", encoding="utf-8") as f:
            emeta = json.load(f)
        if (
            sha256_file(tr_npz) == emeta["train_npz_sha256"]
            and sha256_file(va_npz) == emeta["val_npz_sha256"]
        ):
            print("[PHASE 1 RESUME] Verified cached M6 embeddings (SHA-256 matched).", flush=True)
            tr_d = dict(np.load(tr_npz, allow_pickle=True))
            va_d = dict(np.load(va_npz, allow_pickle=True))
            return tr_d, va_d, emeta

    t0 = time.time()
    dcfg = cfg["data"]
    ebatch = int(cfg["runtime"].get("embedding_extract_batch_size", 256))
    packs: Dict[str, Dict[str, Any]] = {}

    for sp_tag, idx_fn, m6_fn, out_p in [
        ("train", "train.h5", "m6_historical_waveforms_train.h5", tr_npz),
        ("val", "validation.h5", "m6_historical_waveforms_validation.h5", va_npz),
    ]:
        idx_h5_p = os.path.join(dcfg["index_data_dir"], idx_fn)
        m6_h5_p = os.path.join(dcfg["m6_data_dir"], m6_fn)

        # Follow exact Cohort B row order from index HDF5 (same canonical order as M1/M4-R1/M5)
        with h5py.File(idx_h5_p, "r") as hf:
            sel = np.flatnonzero(hf["in_cohort_B"][:].astype(np.int8) == 1).astype(np.int64)
            subs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]], dtype=object)[sel]
            sids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]], dtype=object)[sel]
            lbls = hf["labels"][:].astype(np.int64)[sel]

        print(f"[PHASE 1 {sp_tag}] Extracting {len(sel):,} index embeddings on cuda:0 ...", flush=True)
        idx_embs = encode_h5_subset_cuda(enc, idx_h5_p, sel, device, batch_size=ebatch)

        h_sp = hist_df[hist_df["split"] == sp_tag].reset_index(drop=True)
        m6_indices = h_sp["m6_h5_index"].to_numpy(dtype=np.int64)
        print(f"[PHASE 1 {sp_tag}] Extracting {len(m6_indices):,} M6 historical embeddings on cuda:0 ...", flush=True)
        h_embs = encode_h5_subset_cuda(enc, m6_h5_p, m6_indices, device, batch_size=ebatch)

        # Pack into fixed (N, 5, 512) + days (N, 5) + mask (N, 5) strictly old-to-new!
        p_sp = pat_df[pat_df["split"] == sp_tag].set_index("subject_id")
        per_sub: Dict[str, List[Tuple[int, float, np.ndarray]]] = {}
        for i, r in enumerate(h_sp.itertuples(index=False)):
            per_sub.setdefault(r.subject_id, []).append((int(r.history_rank), float(r.days_before_index), h_embs[i]))

        n_pat = len(subs)
        hist_tensor = np.zeros((n_pat, 5, 512), dtype=np.float32)
        days_tensor = np.zeros((n_pat, 5), dtype=np.float32)
        mask_tensor = np.zeros((n_pat, 5), dtype=np.bool_)
        sel_counts = np.zeros(n_pat, dtype=np.int64)
        orig_counts = np.zeros(n_pat, dtype=np.int64)

        for pi, sub in enumerate(subs.tolist()):
            prow = p_sp.loc[sub]
            assert int(prow["label"]) == int(lbls[pi])
            orig_counts[pi] = int(prow["original_historical_count"])
            items = sorted(per_sub.get(sub, []), key=lambda z: z[0])  # history_rank 1..k (strictly old-to-new)
            k = len(items)
            assert k == int(prow["selected_history_count"]) and k <= 5
            sel_counts[pi] = k
            prev_d = float("inf")
            for j, (rk, dv, ev) in enumerate(items):
                assert rk == j + 1 and 0.0 < dv <= 365.0 and dv <= prev_d + 1e-6
                prev_d = dv
                hist_tensor[pi, j] = ev
                days_tensor[pi, j] = dv
                mask_tensor[pi, j] = True

        pack = {
            "subject_ids": subs,
            "study_ids": sids,
            "labels": lbls,
            "index_embs": idx_embs,
            "hist_embs": hist_tensor,
            "hist_days": days_tensor,
            "hist_mask": mask_tensor,
            "selected_history_count": sel_counts,
            "original_historical_count": orig_counts,
        }
        np.savez(out_p, **pack)
        packs[sp_tag] = pack

    emeta = {
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "extraction_time_sec": round(time.time() - t0, 2),
        "train_patients": int(len(packs["train"]["labels"])),
        "train_m6_hist_ecgs": int(packs["train"]["selected_history_count"].sum()),
        "val_patients": int(len(packs["val"]["labels"])),
        "val_m6_hist_ecgs": int(packs["val"]["selected_history_count"].sum()),
        "train_npz_sha256": sha256_file(tr_npz),
        "val_npz_sha256": sha256_file(va_npz),
    }
    _atomic_write_json(emeta, meta_p)
    print(f"[PHASE 1 DONE] Extracted M6 embeddings in {emeta['extraction_time_sec']}s", flush=True)
    return packs["train"], packs["val"], emeta


class M6EmbeddingDataset(Dataset):
    def __init__(self, pack: Dict[str, Any]):
        self.index_embs = torch.from_numpy(pack["index_embs"].astype(np.float32))
        self.hist_embs = torch.from_numpy(pack["hist_embs"].astype(np.float32))
        self.hist_days = torch.from_numpy(pack["hist_days"].astype(np.float32))
        self.hist_mask = torch.from_numpy(pack["hist_mask"].astype(np.bool_))
        self.labels = torch.from_numpy(pack["labels"].astype(np.float32))
        self.subject_ids = [str(x) for x in pack["subject_ids"].tolist()]
        self.study_ids = [str(x) for x in pack["study_ids"].tolist()]
        self.sel_counts = pack["selected_history_count"].astype(np.int64)
        self.orig_counts = pack["original_historical_count"].astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        return {
            "index_emb": self.index_embs[i],
            "hist_embs": self.hist_embs[i],
            "hist_days": self.hist_days[i],
            "hist_mask": self.hist_mask[i],
            "label": self.labels[i],
            "subject_id": self.subject_ids[i],
            "study_id": self.study_ids[i],
            "selected_history_count": int(self.sel_counts[i]),
            "original_historical_count": int(self.orig_counts[i]),
        }


@torch.no_grad()
def evaluate_m6(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    loss_sum = 0.0
    n_tot = 0
    ys, ps, sids, subs, scnts, ocnts = [], [], [], [], [], []
    for batch in loader:
        ie = batch["index_emb"].to(device, non_blocking=True)
        he = batch["hist_embs"].to(device, non_blocking=True)
        hd = batch["hist_days"].to(device, non_blocking=True)
        hm = batch["hist_mask"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(ie, he, hd, hm)
            loss = criterion(logits, y)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        bs = len(y)
        loss_sum += float(loss.item()) * bs
        n_tot += bs
        ys.append(y.cpu().numpy())
        ps.append(probs)
        sids.extend(batch["study_id"])
        subs.extend(batch["subject_id"])
        scnts.append(batch["selected_history_count"].numpy())
        ocnts.append(batch["original_historical_count"].numpy())
    return (
        loss_sum / max(n_tot, 1),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(ps).astype(np.float32),
        np.array(sids, dtype=object),
        np.array(subs, dtype=object),
        np.concatenate(scnts).astype(np.int64),
        np.concatenate(ocnts).astype(np.int64),
    )


def paired_bootstrap_subset(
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
        "m6_auprc": round(ap_n, 6),
        "delta_auprc": round(ap_n - ap_r, 6),
        "delta_auprc_ci95": [round(float(np.percentile(dap_a, 2.5)), 6), round(float(np.percentile(dap_a, 97.5)), 6)],
        "delta_auprc_p_gt_0": round(float((dap_a > 0).mean()), 4),
        "ref_auroc": round(au_r, 6),
        "m6_auroc": round(au_n, 6),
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
    parser = argparse.ArgumentParser(description="Run v2 C5 Cohort B M6 Temporally Distributed Top-5 Cross-Attention.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/v2_c5_cohort_b_m6_distributed_top5.yaml"))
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
        print(f"[SKIP] Completed M6 run already exists at {exp_dir}.", flush=True)
        return

    # Save exact copy of training script into experiment output directory
    shutil.copy2(os.path.abspath(__file__), os.path.join(exp_dir, "run_v2_m6_distributed_top5.py"))

    seed_everything(seed)

    # Phase 0: Data integrity + Frozen M1 Ep5 encoder + Mandatory end-to-end smoke test
    pat_df, hist_df, data_integrity = verify_m6_data_integrity(cfg)
    enc, enc_meta, enc_ref_state = load_frozen_m1_encoder(
        cfg["data"]["m1_ckpt"],
        expected_epoch=int(cfg["data"]["expected_m1_best_epoch"]),
        expected_sha256=cfg["data"].get("expected_m1_ckpt_sha256"),
        device=device,
    )
    smoke_report = run_pretraining_smoke_test(enc, enc_ref_state, cfg["model"], device)

    # Phase 1: Extract (or load cached) exact frozen M1 Ep5 embeddings from M6 HDF5s
    tr_pack, va_pack, emeta = extract_or_load_m6_embeddings(cfg, enc, pat_df, hist_df, exp_dir, device)
    del enc
    torch.cuda.empty_cache()

    # Phase 2: Train M6 Cross-Attention fusion head (encoder frozen throughout)
    seed_everything(seed)
    tr_cfg = cfg["training"]
    n_workers = int(cfg["runtime"].get("num_workers", 2))
    tr_ds = M6EmbeddingDataset(tr_pack)
    va_ds = M6EmbeddingDataset(va_pack)
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        tr_ds,
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        num_workers=n_workers,
        pin_memory=True,
        generator=gen,
    )
    val_loader = DataLoader(
        va_ds,
        batch_size=int(tr_cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=n_workers,
        pin_memory=True,
    )

    init_experiment_dir(
        experiments_root=exp_root,
        experiment_name=exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version="v2_c5_cohort_b_m6_temporally_distributed_top5",
        seed=seed,
        extra_metadata={
            "cuda_env": cuda_info,
            "m1_encoder_init": enc_meta,
            "smoke_test": smoke_report,
            "data_integrity": data_integrity,
            "embeddings_metadata": emeta,
        },
    )

    model = build_m5_unlimited_model(cfg["model"]).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] M6 Cross-Attention fusion head trainable params: {n_trainable:,} (encoder frozen)", flush=True)

    epochs = int(tr_cfg["epochs"])
    s1_const_ep = int(tr_cfg.get("stage1_constant_epochs", 3))
    lr = float(tr_cfg["learning_rate"])
    eta_min = float(tr_cfg.get("eta_min", 3e-6))
    wd = float(tr_cfg["weight_decay"])
    max_grad_norm = float(tr_cfg["max_grad_norm"])
    patience = int(tr_cfg["early_stopping_patience"])
    use_amp = bool(tr_cfg.get("use_amp", True))

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(tr_cfg.get("pos_weight", 1.0)), device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    # Match M4-R1: constant lr=3e-4 for Stage 1 (Ep 1..3), then CosineAnnealingLR over remaining epochs (Ep 4..30)
    cos_len = max(epochs - s1_const_ep, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cos_len, eta_min=eta_min)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_csv = os.path.join(exp_dir, TRAINING_LOG_NAME)
    best_ckpt = os.path.join(exp_dir, BEST_CKPT_NAME)
    val_json = os.path.join(exp_dir, VAL_METRICS_NAME)

    history: List[Dict[str, Any]] = []
    best_auprc = -float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    best_val_summary: Dict[str, Any] = {}
    stop_reason = "completed_all_epochs"

    torch.cuda.reset_peak_memory_stats(device)
    t_train_start = time.time()

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        tr_loss_sum = 0.0
        tr_n = 0

        for batch in train_loader:
            ie = batch["index_emb"].to(device, non_blocking=True)
            he = batch["hist_embs"].to(device, non_blocking=True)
            hd = batch["hist_days"].to(device, non_blocking=True)
            hm = batch["hist_mask"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(ie, he, hd, hm)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = len(y)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        # Step CosineAnnealingLR starting after Stage 1 (epoch >= s1_const_ep + 1)
        if epoch >= s1_const_ep + 1:
            scheduler.step()

        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_loss, y_val, p_val, val_sids, val_subs, val_scnts, val_ocnts = evaluate_m6(
            model, val_loader, criterion, device, use_amp=use_amp
        )
        val_th = select_validation_thresholds(y_val, p_val)
        val_m = compute_binary_metrics(y_val, p_val, locked_thresholds=val_th)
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
        _atomic_write_csv(history, log_csv, fieldnames=list(row.keys()))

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
                "model_state_dict": model.state_dict(),
                "config": cfg,
                "validation_summary": best_val_summary,
                "m1_encoder_init": enc_meta,
            }, best_ckpt)
            _atomic_write_json(best_val_summary, val_json)
            np.savez(
                os.path.join(exp_dir, "best_val_predictions.npz"),
                y_true=y_val,
                y_prob=p_val,
                selected_history_count=val_scnts,
                original_historical_count=val_ocnts,
                study_ids=val_sids,
                subject_ids=val_subs,
            )
            marker = "  <-- BEST"
        else:
            epochs_no_improve += 1
            marker = ""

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
        "model_state_dict": model.state_dict(),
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

    # =========================================================================
    # Phase 3: 5-Way Comparison + 2,000x Paired Bootstrap + 9-Bucket Diagnostics
    # =========================================================================
    best_pred = np.load(os.path.join(exp_dir, "best_val_predictions.npz"), allow_pickle=True)
    y_val = best_pred["y_true"].astype(np.int64)
    p_m6 = best_pred["y_prob"].astype(np.float64)
    val_subs = np.array([str(x) for x in best_pred["subject_ids"].tolist()], dtype=object)
    val_ocnts = best_pred["original_historical_count"].astype(np.int64)

    ecfg = cfg["evaluation"]
    p_m1 = load_ref_probs(ecfg["m1_exp_dir"], val_subs, y_val)
    p_m1mlp = load_ref_probs(ecfg["m1_mlp_exp_dir"], val_subs, y_val)
    p_m4r1 = load_ref_probs(ecfg["m4_r1_exp_dir"], val_subs, y_val)
    p_m5 = load_ref_probs(ecfg["m5_exp_dir"], val_subs, y_val)

    def summarize_model(name: str, probs: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
        if probs is None:
            return None
        th = select_validation_thresholds(y_val, probs)
        m = compute_binary_metrics(y_val, probs, locked_thresholds=th)
        return {
            "model": name,
            "n_total": int(len(y_val)),
            "n_pos": int(y_val.sum()),
            "prevalence": round(float(y_val.mean()), 6),
            "auprc": round(float(m["auprc"]), 6),
            "auroc": round(float(m["auroc"]), 6),
            "brier_score": round(float(m["brier_score"]), 6),
            "ece_10bin": round(float(m["ece_10bin"]), 6),
            "youden_op": m["operating_points"]["val_youden_j"],
            "spec90_op": m["operating_points"]["val_spec_90"],
        }

    overall_5way = {
        "M1_ResNet18": summarize_model("M1 Index-only", p_m1),
        "M1_MLP_Control": summarize_model("M1-MLP", p_m1mlp),
        "M4_R1_Top3": summarize_model("M4-R1 Recent Top-3", p_m4r1),
        "M5_Unlimited": summarize_model("M5 Unlimited", p_m5),
        "M6_DistTop5": summarize_model("M6 Distributed Top-5", p_m6),
    }

    # 2,000x paired patient-level bootstrap
    boot_n = int(ecfg.get("bootstrap_n", 2000))
    boot_seed = int(ecfg.get("bootstrap_seed", 42))
    boot_subsets = {
        "overall": np.ones(len(y_val), dtype=bool),
        "H0": val_ocnts == 0,
        "H1_3": (val_ocnts >= 1) & (val_ocnts <= 3),
        "H4_5": (val_ocnts >= 4) & (val_ocnts <= 5),
        "H4_plus": val_ocnts >= 4,
        "H6_plus": val_ocnts >= 6,
        "H_ge1": val_ocnts >= 1,
    }
    boot_out: Dict[str, Any] = {
        "note_on_p_gt_0": "P(delta > 0) is the empirical bootstrap proportion of resamples with delta > 0, NOT a p-value."
    }
    for key_name, ref_p in [("m6_vs_m4_r1", p_m4r1), ("m6_vs_m1_mlp", p_m1mlp), ("m6_vs_m5", p_m5)]:
        if ref_p is not None:
            boot_out[key_name] = {
                s_name: paired_bootstrap_subset(y_val[mask], ref_p[mask], p_m6[mask], n_boot=boot_n, seed=boot_seed)
                for s_name, mask in boot_subsets.items()
            }
    _atomic_write_json(boot_out, os.path.join(exp_dir, "paired_bootstrap_comparisons.json"))

    # 9-bucket stratified diagnostics by ORIGINAL 365d QC-usable historical count
    buckets = np.array([assign_bucket_9(int(c)) for c in val_ocnts])
    strat_specs: List[Tuple[str, str, np.ndarray]] = [(b, "mutually_exclusive", buckets == b) for b in BUCKETS_9]
    strat_specs += [
        ("H1-3", "aggregate", (val_ocnts >= 1) & (val_ocnts <= 3)),
        ("H4+", "aggregate", val_ocnts >= 4),
        ("H6+", "aggregate", val_ocnts >= 6),
        ("H>=1", "aggregate", val_ocnts >= 1),
        ("Overall", "aggregate", np.ones(len(y_val), dtype=bool)),
    ]

    def safe_m(yt, yp):
        if yp is None or len(yt) == 0 or yt.sum() == 0 or yt.sum() == len(yt):
            return None, None
        return round(float(average_precision_score(yt, yp)), 6), round(float(roc_auc_score(yt, yp)), 6)

    strat_rows = []
    for g_name, g_type, mask in strat_specs:
        yt = y_val[mask]
        ap1, au1 = safe_m(yt, p_m1mlp[mask] if p_m1mlp is not None else None)
        ap4, au4 = safe_m(yt, p_m4r1[mask] if p_m4r1 is not None else None)
        ap5, au5 = safe_m(yt, p_m5[mask] if p_m5 is not None else None)
        ap6, au6 = safe_m(yt, p_m6[mask])
        strat_rows.append({
            "group": g_name,
            "group_type": g_type,
            "n_patients": int(mask.sum()),
            "n_pos": int(yt.sum()),
            "prevalence_pct": round(100.0 * float(yt.mean()), 2) if len(yt) else 0.0,
            "m1_mlp_auprc": ap1, "m1_mlp_auroc": au1,
            "m4_r1_auprc": ap4, "m4_r1_auroc": au4,
            "m5_auprc": ap5, "m5_auroc": au5,
            "m6_auprc": ap6, "m6_auroc": au6,
            "delta_auprc_m6_minus_m4r1": round(ap6 - ap4, 6) if (ap6 is not None and ap4 is not None) else None,
            "delta_auroc_m6_minus_m4r1": round(au6 - au4, 6) if (au6 is not None and au4 is not None) else None,
            "delta_auprc_m6_minus_m1mlp": round(ap6 - ap1, 6) if (ap6 is not None and ap1 is not None) else None,
            "delta_auroc_m6_minus_m1mlp": round(au6 - au1, 6) if (au6 is not None and au1 is not None) else None,
        })
    pd.DataFrame(strat_rows).to_csv(os.path.join(exp_dir, "history_count_stratified_metrics.csv"), index=False)

    runtime_diag = {
        "cuda_env": cuda_info,
        "m1_encoder_init": enc_meta,
        "smoke_test": smoke_report,
        "data_integrity": data_integrity,
        "embeddings_metadata": emeta,
        "phase2_training_time_sec": train_sec,
        "phase2_peak_gpu_memory_mb": peak_mem_mb,
        "best_epoch": best_epoch,
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "overall_5way": overall_5way,
        "paired_bootstrap": boot_out,
        "stratified_9bucket": strat_rows,
    }
    _atomic_write_json(runtime_diag, os.path.join(exp_dir, "runtime_diagnostics.json"))

    # Write concise Markdown experiment report
    md = [
        "# v2 C5 Cohort B — M6 Temporally Distributed Top-5 Cross-Attention Report",
        "",
        f"- **GPU**: `{cuda_info['gpu_name']}` (`{cuda_info['gpu_total_vram_gb']} GB`), PyTorch `{cuda_info['torch_version']}` / CUDA `{cuda_info['cuda_version']}`",
        f"- **Encoder**: Frozen M1 Epoch 5 (`sha256={enc_meta['checkpoint_sha256'][:16]}...`, 120 tensors bit-verified, BN frozen in `eval()`)",
        f"- **Best Epoch**: `{best_epoch}` (stop Ep `{len(history)}`, `{stop_reason}`), Training time: `{train_sec}s`, Peak VRAM: `{peak_mem_mb} MB`",
        "",
        "## 1. 5-Way Overall Validation Comparison (N = 1,799, 301 Pos, Prev = 16.73%)",
        "",
        "| Model | AUPRC | AUROC | Brier | ECE | Youden (Th / Sens / Spec / PPV / NPV) | Spec>=90% (Th / Sens / Spec / PPV / NPV) |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for v in overall_5way.values():
        if not v:
            continue
        yo = v["youden_op"]
        s9 = v["spec90_op"]
        md.append(
            f"| **{v['model']}** | `{v['auprc']:.4f}` | `{v['auroc']:.4f}` | `{v['brier_score']:.4f}` | `{v['ece_10bin']:.4f}` "
            f"| `{yo['threshold']:.3f}` / `{yo['sensitivity']:.3f}` / `{yo['specificity']:.3f}` / `{yo['ppv']:.3f}` / `{yo['npv']:.3f}` "
            f"| `{s9['threshold']:.3f}` / `{s9['sensitivity']:.3f}` / `{s9['specificity']:.3f}` / `{s9['ppv']:.3f}` / `{s9['npv']:.3f}` |"
        )

    md += [
        "",
        "## 2. 2,000x Patient-Level Paired Bootstrap (P(Δ>0) = empirical probability, not p-value)",
        "",
        "| Comparison | Subset | N (Pos) | ΔAUPRC [95% CI] | P(ΔAUPRC>0) | ΔAUROC [95% CI] | P(ΔAUROC>0) |",
        "|---|---|---:|---|---:|---|---:|",
    ]
    for cname, label in [("m6_vs_m4_r1", "M6 vs M4-R1"), ("m6_vs_m1_mlp", "M6 vs M1-MLP"), ("m6_vs_m5", "M6 vs M5")]:
        if cname in boot_out:
            for s_name in ["overall", "H0", "H4_5", "H6_plus"]:
                b = boot_out[cname][s_name]
                md.append(
                    f"| {label} | `{s_name}` | {b['n_samples']} ({b['n_pos']}) | "
                    f"`{b['delta_auprc']:+.4f}` [`{b['delta_auprc_ci95'][0]:+.4f}`, `{b['delta_auprc_ci95'][1]:+.4f}`] | `{b['delta_auprc_p_gt_0']:.4f}` | "
                    f"`{b['delta_auroc']:+.4f}` [`{b['delta_auroc_ci95'][0]:+.4f}`, `{b['delta_auroc_ci95'][1]:+.4f}`] | `{b['delta_auroc_p_gt_0']:.4f}` |"
                )

    md += [
        "",
        "## 3. 9-Bucket Stratified Comparison (by Original 365d QC-Usable Count)",
        "",
        "| Group | N (Pos, Prev) | M1-MLP AUPRC / AUROC | M4-R1 AUPRC / AUROC | M5 AUPRC / AUROC | M6 AUPRC / AUROC | M6 − M4-R1 ΔAUPRC / ΔAUROC |",
        "|---|---:|---|---|---|---|---|",
    ]
    for r in strat_rows:
        md.append(
            f"| `{r['group']}` | {r['n_patients']} ({r['n_pos']}, {r['prevalence_pct']}%) | "
            f"`{r['m1_mlp_auprc']}` / `{r['m1_mlp_auroc']}` | `{r['m4_r1_auprc']}` / `{r['m4_r1_auroc']}` | "
            f"`{r['m5_auprc']}` / `{r['m5_auroc']}` | **`{r['m6_auprc']}` / `{r['m6_auroc']}`** | "
            f"`{r['delta_auprc_m6_minus_m4r1']}` / `{r['delta_auroc_m6_minus_m4r1']}` |"
        )

    with open(os.path.join(exp_dir, "m6_experiment_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    # SHA256SUMS.txt
    sha_files = [
        "config.yaml", "run_v2_m6_distributed_top5.py", "best_model.pt", "final_model.pt",
        "training_log.csv", "best_val_predictions.npz", "validation_metrics.json",
        "paired_bootstrap_comparisons.json", "history_count_stratified_metrics.csv",
        "runtime_diagnostics.json", "m6_experiment_report.md",
    ]
    with open(os.path.join(exp_dir, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for fn in sha_files:
            fp = os.path.join(exp_dir, fn)
            if os.path.isfile(fp):
                f.write(f"{sha256_file(fp)}  {fn}\n")

    print(
        f"=== COMPLETED M6 Distributed Top-5 in {train_sec}s | peak_vram={peak_mem_mb} MB | "
        f"best_ep={best_epoch} | AUPRC={best_val_summary['metrics']['auprc']:.4f} | "
        f"AUROC={best_val_summary['metrics']['auroc']:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
