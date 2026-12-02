#!/usr/bin/env python3
"""
v2 C5 Cohort B — M5 Unlimited Historical ECG Cross-Attention (Frozen M1 Epoch 5 Encoder).

Executes cleanly in 3 phases on Google Colab NVIDIA CUDA GPU (Tesla T4; refuses CPU/MPS):
  Phase 1: Resumable CUDA AMP 512-d float32 embedding extraction (no normalization) using frozen
           Cohort B M1 Epoch 5 encoder (`eval()`, including BN) over all 10,162 index ECGs and
           all 49,925 QC-usable 365-day historical ECGs (top-3 + rank-4+), verified 1:1 against
           `unlimited_history_patient_counts.csv` with SHA-256 checksums.
  Phase 2: Train ONLY `time_mlp`, `cross_attn`, and `classifier` (`lr=3e-4`, AdamW `wd=1e-4`,
           `pos_weight=1.0`, batch `64/128`, AMP, grad clip `1.0`, patience `7`, max `30` ep,
           seed `42`, `val_auprc` selection) using dynamic per-batch padding (never global pad=80).
  Phase 3: Complete Validation-only evaluation (zero Test access):
           - 4-way comparison: M1, M1-MLP Control, M4-R1 Top-3, M5 Unlimited
           - 2,000x paired patient-level bootstrap (M5 vs M4-R1, M5 vs M1-MLP, M5 vs M1)
           - 9-bucket stratified comparison (0, 1, 2, 3, 4-5, 6-10, 11-20, 21-50, >50)
           - Complete Markdown report + SHA256SUMS.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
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
    LOG_FIELDNAMES,
    TRAINING_LOG_NAME,
    VAL_METRICS_NAME,
    _atomic_torch_save,
    _atomic_write_csv,
    _atomic_write_json,
    inspect_experiment_state,
)

BUCKETS_9 = ["0", "1", "2", "3", "4-5", "6-10", "11-20", "21-50", ">50"]


def assign_bucket_9(c: int) -> str:
    if c == 0: return "0"
    if c == 1: return "1"
    if c == 2: return "2"
    if c == 3: return "3"
    if c <= 5: return "4-5"
    if c <= 10: return "6-10"
    if c <= 20: return "11-20"
    if c <= 50: return "21-50"
    return ">50"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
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
        "gpu_total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda_ok else None,
    }
    print(f"[CUDA CHECK] {json.dumps(info)}", flush=True)
    if not cuda_ok:
        raise RuntimeError("NVIDIA CUDA GPU (Tesla T4) is REQUIRED for M5. Refusing CPU/MPS fallback.")
    return torch.device("cuda:0"), info


def load_frozen_m1_encoder(m1_ckpt_path: str, expected_epoch: int, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    m1_ckpt_path = os.path.abspath(m1_ckpt_path)
    ckpt_sha = sha256_file(m1_ckpt_path)
    ckpt = torch.load(m1_ckpt_path, map_location="cpu", weights_only=False)
    ep = int(ckpt.get("epoch", -1))
    assert ep == expected_epoch, f"Expected M1 epoch {expected_epoch}, got {ep}"

    enc = resnet18_1d(in_channels=12, base_filters=64, kernel_size=7, dropout=0.0, num_classes=1, pool_type="avg")
    enc.head = nn.Identity()
    src_state = {k: v for k, v in ckpt["model_state_dict"].items() if not k.startswith("head.")}
    res = enc.load_state_dict(src_state, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    for k, v in enc.state_dict().items():
        assert torch.equal(v.cpu(), src_state[k].cpu()), f"Bit-for-bit mismatch on {k}"
    for p in enc.parameters():
        p.requires_grad = False
    enc.eval()
    enc = enc.to(device)
    info = {"checkpoint_path": m1_ckpt_path, "checkpoint_sha256": ckpt_sha, "checkpoint_epoch": ep, "n_tensors": len(src_state), "frozen_eval": True}
    print(f"[M1 ENCODER] Loaded & verified {len(src_state)} frozen tensors (ep={ep}, sha256={ckpt_sha[:12]}...) on cuda:0", flush=True)
    return enc, info


@torch.no_grad()
def encode_h5_subset_cuda(
    enc: nn.Module,
    h5_path: str,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Encode selected rows from an HDF5 waveforms dataset on cuda:0 with AMP, returning raw float32 (N, 512)."""
    n = len(indices)
    out = np.empty((n, 512), dtype=np.float32)
    if n == 0:
        return out
    with h5py.File(h5_path, "r") as hf:
        ds = hf["waveforms"]
        # Read sequentially in chunks to avoid random gzip overhead!
        idx_map = {int(h_i): out_i for out_i, h_i in enumerate(indices.tolist())}
        total_h5 = ds.shape[0]
        buf_x: List[np.ndarray] = []
        buf_out_i: List[int] = []

        def flush_buf():
            if not buf_x:
                return
            x_np = np.stack(buf_x, axis=0)
            x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", enabled=True):
                h = enc.stem(x_t)
                h = enc.layer1(h)
                h = enc.layer2(h)
                h = enc.layer3(h)
                h = enc.layer4(h)
                emb = enc.avgpool(h).flatten(1)
            emb_np = emb.detach().float().cpu().numpy()
            assert np.isfinite(emb_np).all(), "Non-finite embedding produced!"
            for j, oi in enumerate(buf_out_i):
                out[oi] = emb_np[j]
            buf_x.clear()
            buf_out_i.clear()

        for c0 in range(0, total_h5, 512):
            c1 = min(c0 + 512, total_h5)
            # Only read chunk if at least one index falls inside [c0, c1)
            hits = [h_i for h_i in range(c0, c1) if h_i in idx_map]
            if not hits:
                continue
            chunk = ds[c0:c1]
            for h_i in hits:
                buf_x.append(chunk[h_i - c0])
                buf_out_i.append(idx_map[h_i])
                if len(buf_x) >= batch_size:
                    flush_buf()
        flush_buf()
    return out


def extract_or_load_embeddings(
    cfg: Dict[str, Any],
    exp_dir: str,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Resumable Phase 1: extract (or verify & load) frozen M1 Epoch 5 512-d float32 embeddings."""
    emb_dir = os.path.join(exp_dir, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)
    tr_npz = os.path.join(emb_dir, "embeddings_train.npz")
    va_npz = os.path.join(emb_dir, "embeddings_val.npz")
    sha_txt = os.path.join(emb_dir, "embeddings_SHA256SUMS.txt")
    meta_json = os.path.join(emb_dir, "embeddings_metadata.json")

    if all(os.path.isfile(p) for p in (tr_npz, va_npz, sha_txt, meta_json)):
        ok = True
        with open(sha_txt, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2 and sha256_file(os.path.join(emb_dir, parts[1])) != parts[0]:
                    ok = False
        if ok:
            print("[PHASE 1 RESUME] Verified existing embeddings SHA-256; loading cached 512-d embeddings.", flush=True)
            with open(meta_json, "r", encoding="utf-8") as f:
                emeta = json.load(f)
            return dict(np.load(tr_npz, allow_pickle=True)), dict(np.load(va_npz, allow_pickle=True)), emeta

    t0 = time.time()
    dcfg = cfg["data"]
    enc, m1_info = load_frozen_m1_encoder(dcfg["m1_ckpt"], int(dcfg["expected_m1_best_epoch"]), device)
    ebatch = int(cfg["runtime"].get("embedding_extract_batch_size", 256))

    audit_df = pd.read_csv(dcfg["audit_counts_csv"], dtype={"subject_id": str})
    audit_map = dict(zip(audit_df["subject_id"], audit_df["n_qc_usable_365d"].astype(int)))

    top3_m = pd.read_parquet(os.path.join(dcfg["top3_hist_data_dir"], "historical_ecg_manifest.parquet"))
    top3_m = top3_m[(top3_m["in_cohort_B"] == 1) & (top3_m["split"].isin(["train", "val"]))].copy()
    top3_m["subject_id"] = top3_m["subject_id"].astype(str)
    top3_m["historical_study_id"] = top3_m["historical_study_id"].astype(str)

    r4_m = pd.read_parquet(os.path.join(dcfg["rank4plus_hist_data_dir"], "rank4plus_manifest.parquet"))
    r4_m["subject_id"] = r4_m["subject_id"].astype(str)
    r4_m["historical_study_id"] = r4_m["historical_study_id"].astype(str)

    split_packs: Dict[str, Dict[str, Any]] = {}
    for sp_tag, idx_h5_fn, t3_h5_fn, r4_h5_fn, out_npz in [
        ("train", "train.h5", "train.h5", "train_rank4plus.h5", tr_npz),
        ("val", "validation.h5", "validation.h5", "validation_rank4plus.h5", va_npz),
    ]:
        t_sp = time.time()
        idx_h5_p = os.path.join(dcfg["index_data_dir"], idx_h5_fn)
        t3_h5_p = os.path.join(dcfg["top3_hist_data_dir"], t3_h5_fn)
        r4_h5_p = os.path.join(dcfg["rank4plus_hist_data_dir"], r4_h5_fn)

        with h5py.File(idx_h5_p, "r") as hf:
            sel = np.flatnonzero(hf["in_cohort_B"][:].astype(np.int8) == 1).astype(np.int64)
            subs = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]], dtype=object)[sel]
            sids = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]], dtype=object)[sel]
            lbls = hf["labels"][:].astype(np.int64)[sel]

        print(f"[PHASE 1 {sp_tag}] Extracting {len(sel):,} index embeddings on cuda:0 ...", flush=True)
        idx_embs = encode_h5_subset_cuda(enc, idx_h5_p, sel, device, batch_size=ebatch)

        # Top-3 historical embeddings for Cohort B in this split
        t3_sub = top3_m[top3_m["split"] == sp_tag].reset_index(drop=True)
        t3_h5_idx = t3_sub["h5_index"].to_numpy(dtype=np.int64)
        print(f"[PHASE 1 {sp_tag}] Extracting {len(t3_h5_idx):,} top-3 historical embeddings on cuda:0 ...", flush=True)
        t3_embs = encode_h5_subset_cuda(enc, t3_h5_p, t3_h5_idx, device, batch_size=ebatch)

        # Rank 4+ historical embeddings for Cohort B in this split
        r4_sub = r4_m[r4_m["split"] == sp_tag].reset_index(drop=True)
        r4_h5_idx = r4_sub["h5_index"].to_numpy(dtype=np.int64)
        print(f"[PHASE 1 {sp_tag}] Extracting {len(r4_h5_idx):,} rank-4+ historical embeddings on cuda:0 ...", flush=True)
        r4_embs = encode_h5_subset_cuda(enc, r4_h5_p, r4_h5_idx, device, batch_size=ebatch)

        # Combine into CSR-like ragged array per patient, strictly old-to-new!
        per_sub_items: Dict[str, List[Tuple[float, int, np.ndarray]]] = {}
        for i, row in enumerate(t3_sub.itertuples(index=False)):
            per_sub_items.setdefault(row.subject_id, []).append((float(row.days_before_index), int(row.historical_study_id), t3_embs[i]))
        for i, row in enumerate(r4_sub.itertuples(index=False)):
            per_sub_items.setdefault(row.subject_id, []).append((float(row.days_before_index), int(row.historical_study_id), r4_embs[i]))

        flat_embs: List[np.ndarray] = []
        flat_days: List[float] = []
        offsets = [0]
        n_hist_arr = np.zeros(len(subs), dtype=np.int64)

        for pi, sub in enumerate(subs.tolist()):
            items = per_sub_items.get(sub, [])
            # Verify exact match with unlimited_history_audit QC-usable count!
            assert len(items) == audit_map[sub], f"Count mismatch for {sub}: extracted {len(items)} != audit {audit_map[sub]}"
            # Sort strictly OLD-TO-NEW: largest days_before_index first, tie-break by study_id asc
            items.sort(key=lambda z: (-z[0], z[1]))
            prev_d = float("inf")
            for d_val, _, emb_vec in items:
                assert 0.0 < d_val <= 365.0 and d_val <= prev_d + 1e-6
                prev_d = d_val
                flat_embs.append(emb_vec)
                flat_days.append(d_val)
            n_hist_arr[pi] = len(items)
            offsets.append(len(flat_embs))

        hist_embs_arr = np.stack(flat_embs, axis=0).astype(np.float32) if flat_embs else np.zeros((0, 512), dtype=np.float32)
        hist_days_arr = np.array(flat_days, dtype=np.float32)
        offsets_arr = np.array(offsets, dtype=np.int64)

        pack = {
            "subject_ids": subs,
            "study_ids": sids,
            "labels": lbls.astype(np.int8),
            "index_embs": idx_embs.astype(np.float32),
            "hist_embs": hist_embs_arr,
            "hist_days": hist_days_arr,
            "hist_offsets": offsets_arr,
            "n_history": n_hist_arr,
        }
        np.savez(out_npz, **pack)
        split_packs[sp_tag] = pack
        print(
            f"[PHASE 1 {sp_tag}] Saved {os.path.basename(out_npz)} in {time.time()-t_sp:.1f}s | "
            f"patients={len(subs):,}, hist_embs={len(hist_embs_arr):,} (100% matched audit)",
            flush=True,
        )

    tot_hist = len(split_packs["train"]["hist_embs"]) + len(split_packs["val"]["hist_embs"])
    assert tot_hist == 49925, f"Expected 49,925 total QC-usable historical ECGs, got {tot_hist}"

    emeta = {
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "extraction_time_sec": round(time.time() - t0, 2),
        "m1_encoder_init": m1_info,
        "train_patients": int(len(split_packs["train"]["subject_ids"])),
        "train_hist_embs": int(len(split_packs["train"]["hist_embs"])),
        "val_patients": int(len(split_packs["val"]["subject_ids"])),
        "val_hist_embs": int(len(split_packs["val"]["hist_embs"])),
        "total_hist_embs": int(tot_hist),
        "embedding_dim": 512,
        "dtype": "float32",
        "normalization": "none",
        "audit_count_100pct_matched": True,
    }
    _atomic_write_json(emeta, meta_json)
    with open(sha_txt, "w", encoding="utf-8") as f:
        for fn in ("embeddings_train.npz", "embeddings_val.npz", "embeddings_metadata.json"):
            f.write(f"{sha256_file(os.path.join(emb_dir, fn))}  {fn}\n")
    del enc
    torch.cuda.empty_cache()
    return split_packs["train"], split_packs["val"], emeta


class RaggedEmbeddingDataset(Dataset):
    def __init__(self, pack: Dict[str, Any]) -> None:
        self.subject_ids = pack["subject_ids"]
        self.study_ids = pack["study_ids"]
        self.labels = pack["labels"].astype(np.float32)
        self.index_embs = pack["index_embs"].astype(np.float32)
        self.hist_embs = pack["hist_embs"].astype(np.float32)
        self.hist_days = pack["hist_days"].astype(np.float32)
        self.offsets = pack["hist_offsets"].astype(np.int64)
        self.n_history = pack["n_history"].astype(np.int64)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s0, s1 = int(self.offsets[idx]), int(self.offsets[idx + 1])
        return {
            "index_emb": self.index_embs[idx],
            "hist_embs": self.hist_embs[s0:s1],
            "hist_days": self.hist_days[s0:s1],
            "n_history": int(self.n_history[idx]),
            "label": float(self.labels[idx]),
            "subject_id": str(self.subject_ids[idx]),
            "study_id": str(self.study_ids[idx]),
        }


def collate_dynamic_padding(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Dynamic per-batch padding: pads ONLY to max_len within this batch (never global max=80)."""
    bsz = len(batch)
    max_len = max(b["n_history"] for b in batch)
    idx_emb = torch.from_numpy(np.stack([b["index_emb"] for b in batch], axis=0))
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
    n_hist = torch.tensor([b["n_history"] for b in batch], dtype=torch.int64)

    if max_len == 0:
        hist_embs = torch.zeros((bsz, 0, 512), dtype=torch.float32)
        hist_days = torch.zeros((bsz, 0), dtype=torch.float32)
        hist_mask = torch.zeros((bsz, 0), dtype=torch.bool)
    else:
        hist_embs = torch.zeros((bsz, max_len, 512), dtype=torch.float32)
        hist_days = torch.zeros((bsz, max_len), dtype=torch.float32)
        hist_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        for i, b in enumerate(batch):
            k = b["n_history"]
            if k > 0:
                hist_embs[i, :k] = torch.from_numpy(b["hist_embs"])
                hist_days[i, :k] = torch.from_numpy(b["hist_days"])
                hist_mask[i, :k] = True

    return {
        "index_emb": idx_emb,
        "hist_embs": hist_embs,
        "hist_days": hist_days,
        "hist_mask": hist_mask,
        "n_history": n_hist,
        "label": labels,
        "subject_id": [b["subject_id"] for b in batch],
        "study_id": [b["study_id"] for b in batch],
    }


@torch.no_grad()
def evaluate_m5(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, use_amp: bool):
    model.eval()
    tot_loss, tot_n = 0.0, 0
    ps, ys, sids, subs, nh = [], [], [], [], []
    for batch in loader:
        ie = batch["index_emb"].to(device, non_blocking=True)
        he = batch["hist_embs"].to(device, non_blocking=True)
        hd = batch["hist_days"].to(device, non_blocking=True)
        hm = batch["hist_mask"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(ie, he, hd, hm)
            loss = criterion(logits, y)
        bs = int(y.shape[0])
        tot_loss += float(loss.item()) * bs
        tot_n += bs
        ps.append(torch.sigmoid(logits).detach().float().cpu().numpy())
        ys.append(y.detach().float().cpu().numpy())
        sids.extend(batch["study_id"])
        subs.extend(batch["subject_id"])
        nh.append(batch["n_history"].numpy())
    return tot_loss / max(tot_n, 1), np.concatenate(ys), np.concatenate(ps), sids, subs, np.concatenate(nh)


def load_aligned_preds(npz_path: str, ref_subs: List[str], ref_y: np.ndarray) -> Optional[np.ndarray]:
    if not os.path.isfile(npz_path):
        return None
    d = np.load(npz_path, allow_pickle=True)
    pmap = {str(s): (float(y), float(p)) for s, y, p in zip(d["subject_ids"].tolist(), d["y_true"], d["y_prob"])}
    assert set(ref_subs) == set(pmap.keys()), f"Subject mismatch in {npz_path}"
    out = []
    for s, yr in zip(ref_subs, ref_y):
        y0, p0 = pmap[s]
        assert int(round(y0)) == int(round(float(yr)))
        out.append(p0)
    return np.array(out, dtype=np.float64)


def run_bootstrap(y: np.ndarray, p_ref: np.ndarray, p_new: np.ndarray, mask: np.ndarray, n_boot: int, seed: int) -> Dict[str, Any]:
    yt, pr, pn = y[mask], p_ref[mask], p_new[mask]
    ap_r, ap_n = float(average_precision_score(yt, pr)), float(average_precision_score(yt, pn))
    au_r, au_n = float(roc_auc_score(yt, pr)), float(roc_auc_score(yt, pn))
    rng = np.random.default_rng(seed)
    n = len(yt)
    dap, dau = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = yt[idx]
        if yb.min() == yb.max():
            continue
        dap.append(float(average_precision_score(yb, pn[idx]) - average_precision_score(yb, pr[idx])))
        dau.append(float(roc_auc_score(yb, pn[idx]) - roc_auc_score(yb, pr[idx])))
    dap_a, dau_a = np.array(dap), np.array(dau)
    return {
        "n_samples": int(n),
        "n_pos": int(yt.sum()),
        "n_bootstrap": int(len(dap_a)),
        "ref_auprc": round(ap_r, 6),
        "m5_auprc": round(ap_n, 6),
        "delta_auprc": round(ap_n - ap_r, 6),
        "delta_auprc_ci95": [round(float(np.percentile(dap_a, 2.5)), 6), round(float(np.percentile(dap_a, 97.5)), 6)],
        "delta_auprc_p_gt_0": round(float((dap_a > 0).mean()), 4),
        "ref_auroc": round(au_r, 6),
        "m5_auroc": round(au_n, 6),
        "delta_auroc": round(au_n - au_r, 6),
        "delta_auroc_ci95": [round(float(np.percentile(dau_a, 2.5)), 6), round(float(np.percentile(dau_a, 97.5)), 6)],
        "delta_auroc_p_gt_0": round(float((dau_a > 0).mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 C5 Cohort B M5 Unlimited Historical ECG Cross-Attention on Tesla T4 CUDA.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/v2_c5_cohort_b_m5_unlimited_history.yaml"))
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
        print(f"[SKIP] Completed run already exists at {exp_dir}.", flush=True)
        return

    seed_everything(seed)
    # Phase 1: Extract or resume 512-d embeddings on cuda:0
    tr_pack, va_pack, emeta = extract_or_load_embeddings(cfg, exp_dir, device)

    # Verify zero Train/Val patient overlap
    tr_subs = set(str(x) for x in tr_pack["subject_ids"].tolist())
    va_subs = set(str(x) for x in va_pack["subject_ids"].tolist())
    assert len(tr_subs & va_subs) == 0, "Train/Val patient overlap!"

    tr_ds = RaggedEmbeddingDataset(tr_pack)
    va_ds = RaggedEmbeddingDataset(va_pack)
    tr_cfg = cfg["training"]
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=True, collate_fn=collate_dynamic_padding, generator=gen, num_workers=0)
    val_loader = DataLoader(va_ds, batch_size=int(tr_cfg["eval_batch_size"]), shuffle=False, collate_fn=collate_dynamic_padding, num_workers=0)

    # Verify History=0 skips attention & produces exact 0.0 context + 1-batch CUDA smoke test
    use_amp = bool(tr_cfg.get("use_amp", True))
    model_chk = build_m5_unlimited_model(cfg["model"]).to(device)
    model_chk.eval()
    hook_state = {"attn_called": False, "ctx_max_abs": None}
    h1 = model_chk.cross_attn.register_forward_hook(lambda m, i, o: hook_state.__setitem__("attn_called", True))
    h2 = model_chk.classifier.register_forward_pre_hook(lambda m, i: hook_state.__setitem__("ctx_max_abs", float(i[0][:, 512:].abs().max().item())))
    with torch.no_grad():
        _ = model_chk(torch.randn(2, 512, device=device), torch.zeros(2, 0, 512, device=device), torch.zeros(2, 0, device=device), torch.zeros(2, 0, dtype=torch.bool, device=device))
    h1.remove()
    h2.remove()
    assert not hook_state["attn_called"] and hook_state["ctx_max_abs"] == 0.0, f"History=0 bypass failed: {hook_state}"
    del model_chk

    # Init experiment metadata
    init_experiment_dir(
        experiments_root=exp_root,
        experiment_name=exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version="v2_cohort_b_unlimited_365d_m1_ep5_embeddings",
        seed=seed,
        extra_metadata={"cuda_env": cuda_info, "embeddings_metadata": emeta, "zero_history_bypass": hook_state},
        preserve_existing=True,
    )

    # Phase 2: Train M5 Unlimited Cross-Attention Head (encoder strictly frozen)
    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats(device)
    model = build_m5_unlimited_model(cfg["model"]).to(device)
    assert next(model.parameters()).device == torch.device("cuda:0")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[PHASE 2] Training M5 Unlimited Cross-Attention Head ({n_params:,} trainable params) on cuda:0 ...", flush=True)

    epochs = int(tr_cfg["epochs"])
    lr = float(tr_cfg["learning_rate"])
    wd = float(tr_cfg["weight_decay"])
    max_grad_norm = float(tr_cfg["max_grad_norm"])
    patience = int(tr_cfg["early_stopping_patience"])

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_csv = os.path.join(exp_dir, TRAINING_LOG_NAME)
    best_ckpt_path = os.path.join(exp_dir, BEST_CKPT_NAME)
    val_json_path = os.path.join(exp_dir, VAL_METRICS_NAME)

    history: List[Dict[str, Any]] = []
    best_auprc = -float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    best_val_summary: Dict[str, Any] = {}
    stop_reason = "completed_all_epochs"

    t_train = time.time()
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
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

            bs = int(y.shape[0])
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        train_loss = tr_loss_sum / max(tr_n, 1)
        val_loss, y_val, p_val, val_sids, val_subs, val_nh = evaluate_m5(model, val_loader, criterion, device, use_amp=use_amp)
        val_thrs = select_validation_thresholds(y_val, p_val)
        val_metrics = compute_binary_metrics(y_val, p_val, locked_thresholds=val_thrs)
        ep_sec = time.time() - t_ep

        auprc, auroc = float(val_metrics["auprc"]), float(val_metrics["auroc"])
        improved = auprc > best_auprc
        row = {
            "epoch": epoch,
            "lr": round(lr, 8),
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_auprc": val_metrics["auprc"],
            "val_auroc": val_metrics["auroc"],
            "val_brier": val_metrics["brier_score"],
            "val_ece": val_metrics["ece_10bin"],
            "primary_selection_metric": "val_auprc",
            "is_best": int(improved),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(row)
        _atomic_write_csv(history, LOG_FIELDNAMES, log_csv)
        tag = " *BEST*" if improved else ""
        print(f"Epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | AUPRC={auprc:.4f} | AUROC={auroc:.4f} | {ep_sec:.2f}s{tag}", flush=True)

        if improved:
            best_auprc, best_epoch, epochs_no_improve = auprc, epoch, 0
            best_val_summary = {
                "best_epoch": epoch,
                "primary_selection_metric": "val_auprc",
                "best_score": auprc,
                "best_val_auprc": auprc,
                "val_loss": round(val_loss, 6),
                "locked_thresholds": val_thrs,
                "metrics": val_metrics,
            }
            _atomic_torch_save({"checkpoint_type": "best_model", "epoch": epoch, "model_state_dict": model.state_dict(), "config": cfg, "validation_summary": best_val_summary}, best_ckpt_path)
            _atomic_write_json(best_val_summary, val_json_path)
            np.savez_compressed(
                os.path.join(exp_dir, "best_val_predictions.npz"),
                y_true=y_val.astype(np.float32),
                y_prob=p_val.astype(np.float32),
                n_history_365d=val_nh.astype(np.int64),
                study_ids=np.array(val_sids, dtype=object),
                subject_ids=np.array(val_subs, dtype=object),
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                stop_reason = "early_stopping"
                print(f"Early stopping triggered at epoch {epoch} (best_val_auprc={best_auprc:.4f} at epoch {best_epoch}).", flush=True)
                break

    train_sec = round(time.time() - t_train, 2)
    peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    _atomic_torch_save({"checkpoint_type": "final_model", "epoch": len(history), "model_state_dict": model.state_dict(), "config": cfg}, os.path.join(exp_dir, FINAL_CKPT_NAME))
    _atomic_write_json(
        {"status": "completed", "completed_at_utc": datetime.now(timezone.utc).isoformat(), "final_epoch": len(history), "planned_epochs": epochs, "stop_reason": stop_reason, "best_epoch": best_epoch, "best_val_auprc": best_auprc, "best_val_auroc": float(best_val_summary["metrics"]["auroc"])},
        os.path.join(exp_dir, COMPLETION_MARKER_NAME),
    )

    # Phase 3: Full 4-way comparison + 2,000x Paired Bootstrap + 9-Bucket Subgroup Evaluation
    bnpz = np.load(os.path.join(exp_dir, "best_val_predictions.npz"), allow_pickle=True)
    y_val_f = bnpz["y_true"].astype(np.float64)
    p_m5 = bnpz["y_prob"].astype(np.float64)
    nh_val = bnpz["n_history_365d"].astype(np.int64)
    subs_val = [str(x) for x in bnpz["subject_ids"].tolist()]

    ecfg = cfg["evaluation"]
    p_m1 = load_aligned_preds(os.path.join(ecfg["m1_exp_dir"], "best_val_predictions.npz"), subs_val, y_val_f)
    p_mlp = load_aligned_preds(os.path.join(ecfg["m1_mlp_exp_dir"], "best_val_predictions.npz"), subs_val, y_val_f)
    p_m4r1 = load_aligned_preds(os.path.join(ecfg["m4_r1_exp_dir"], "best_val_predictions.npz"), subs_val, y_val_f)

    def eval_overall(name: str, probs: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
        if probs is None:
            return None
        th = select_validation_thresholds(y_val_f, probs)
        m = compute_binary_metrics(y_val_f, probs, locked_thresholds=th)
        return {"model": name, "auprc": m["auprc"], "auroc": m["auroc"], "brier_score": m["brier_score"], "ece_10bin": m["ece_10bin"], "prevalence": m["prevalence"], "operating_points": m["operating_points"]}

    overall_4way = {
        "M1_ResNet18": eval_overall("M1 ResNet-18", p_m1),
        "M1_MLP_Control": eval_overall("M1-MLP Control", p_mlp),
        "M4_R1_Top3": eval_overall("M4-R1 Top-3", p_m4r1),
        "M5_Unlimited": eval_overall("M5 Unlimited", p_m5),
    }

    n_boot = int(ecfg.get("bootstrap_n", 2000))
    b_seed = int(ecfg.get("bootstrap_seed", 42))
    m_all = np.ones(len(y_val_f), dtype=bool)
    m_ge1 = nh_val >= 1
    m_ge4 = nh_val >= 4
    m_0 = nh_val == 0

    boot_res: Dict[str, Any] = {}
    for label, p_ref in [("m5_vs_m4_r1", p_m4r1), ("m5_vs_m1_mlp", p_mlp), ("m5_vs_m1", p_m1)]:
        if p_ref is not None:
            boot_res[label] = {
                "overall": run_bootstrap(y_val_f, p_ref, p_m5, m_all, n_boot, b_seed),
                "history_ge1": run_bootstrap(y_val_f, p_ref, p_m5, m_ge1, n_boot, b_seed + 1),
                "history_ge4": run_bootstrap(y_val_f, p_ref, p_m5, m_ge4, n_boot, b_seed + 2),
                "history_0": run_bootstrap(y_val_f, p_ref, p_m5, m_0, n_boot, b_seed + 3),
            }
            ov = boot_res[label]["overall"]
            print(f"[BOOTSTRAP {label}] Overall: ΔAUPRC={ov['delta_auprc']:+.4f} {ov['delta_auprc_ci95']} (P>0={ov['delta_auprc_p_gt_0']*100:.1f}%) | ΔAUROC={ov['delta_auroc']:+.4f} {ov['delta_auroc_ci95']} (P>0={ov['delta_auroc_p_gt_0']*100:.1f}%)", flush=True)

    # 9-bucket subgroup metrics for M5, M1-MLP, M4-R1, M1
    buckets_arr = np.array([assign_bucket_9(int(c)) for c in nh_val])
    sub_rows: List[Dict[str, Any]] = []
    for b in BUCKETS_9:
        mb = buckets_arr == b
        yb = y_val_f[mb]
        n_b, n_p = int(mb.sum()), int(yb.sum())
        prev_b = round(100.0 * n_p / n_b, 2) if n_b else 0.0
        has_both = (n_b > 0 and yb.min() != yb.max())
        row_b: Dict[str, Any] = {"bucket": b, "n_total": n_b, "n_pos": n_p, "prevalence_pct": prev_b}
        for tag, pr in [("m1", p_m1), ("m1_mlp", p_mlp), ("m4_r1", p_m4r1), ("m5", p_m5)]:
            if pr is not None and has_both:
                row_b[f"{tag}_auprc"] = round(float(average_precision_score(yb, pr[mb])), 4)
                row_b[f"{tag}_auroc"] = round(float(roc_auc_score(yb, pr[mb])), 4)
            else:
                row_b[f"{tag}_auprc"] = None
                row_b[f"{tag}_auroc"] = None
        sub_rows.append(row_b)

    pd.DataFrame(sub_rows).to_csv(os.path.join(exp_dir, "subgroup_9bucket_comparison.csv"), index=False)
    _atomic_write_json(boot_res, os.path.join(exp_dir, "paired_bootstrap_comparisons.json"))
    _atomic_write_json({"overall_4way": overall_4way, "subgroup_9bucket": sub_rows}, os.path.join(exp_dir, "comparative_evaluation.json"))

    runtime_diag = {
        "cuda_env": cuda_info,
        "embeddings_metadata": emeta,
        "phase2_training_time_sec": train_sec,
        "phase2_peak_gpu_memory_mb": peak_mem_mb,
        "best_epoch": best_epoch,
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "overall_4way": overall_4way,
        "paired_bootstrap": boot_res,
        "subgroup_9bucket": sub_rows,
    }
    _atomic_write_json(runtime_diag, os.path.join(exp_dir, "runtime_diagnostics.json"))

    # Write concise Markdown report + SHA256SUMS.txt
    md_lines = [
        "# v2 C5 Cohort B — M5 Unlimited Historical ECG Cross-Attention Report",
        "",
        f"- **GPU**: `{cuda_info['gpu_name']}` (`{cuda_info['gpu_total_vram_gb']} GB`), PyTorch `{cuda_info['torch_version']}` / CUDA `{cuda_info['cuda_version']}`",
        f"- **Best Epoch**: `{best_epoch}` (early stop Ep `{len(history)}`), Phase 2 training time: `{train_sec}s`, Peak VRAM: `{peak_mem_mb} MB`",
        f"- **Embeddings**: Frozen M1 Ep5 (`10,162` index + `49,925` historical, 100% matched audit)",
        "",
        "## Overall Validation Comparison (N = 1,799, 301 Pos, Prev = 16.73%)",
        "",
        "| Model | Val AUPRC | Val AUROC | Val Brier | Val ECE |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in overall_4way.items():
        if v:
            md_lines.append(f"| **{v['model']}** | `{v['auprc']:.4f}` | `{v['auroc']:.4f}` | `{v['brier_score']:.4f}` | `{v['ece_10bin']:.4f}` |")
    md_lines += ["", "## 9-Bucket Stratified Comparison (M5 vs M1-MLP Control)", "", "| Bucket | N | Pos (Prev) | M1-MLP AUPRC / AUROC | M4-R1 AUPRC / AUROC | M5 AUPRC / AUROC |", "|---|---:|---:|---|---|---|"]
    for r in sub_rows:
        md_lines.append(
            f"| `{r['bucket']}` | `{r['n_total']}` | `{r['n_pos']}` ({r['prevalence_pct']}%) | "
            f"`{r['m1_mlp_auprc']}` / `{r['m1_mlp_auroc']}` | `{r['m4_r1_auprc']}` / `{r['m4_r1_auroc']}` | **`{r['m5_auprc']}` / `{r['m5_auroc']}`** |"
        )
    with open(os.path.join(exp_dir, "m5_experiment_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # SHA256SUMS.txt
    sha_targets = [
        "config.yaml", "best_model.pt", "training_log.csv", "validation_metrics.json",
        "best_val_predictions.npz", "runtime_diagnostics.json", "paired_bootstrap_comparisons.json",
        "comparative_evaluation.json", "subgroup_9bucket_comparison.csv", "m5_experiment_report.md",
    ]
    with open(os.path.join(exp_dir, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for fn in sha_targets:
            fp = os.path.join(exp_dir, fn)
            if os.path.isfile(fp):
                f.write(f"{sha256_file(fp)}  {fn}\n")

    print(f"=== COMPLETED M5 Unlimited in {train_sec}s | peak_vram={peak_mem_mb} MB | best_ep={best_epoch} | AUPRC={best_val_summary['metrics']['auprc']:.4f} | AUROC={best_val_summary['metrics']['auroc']:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
