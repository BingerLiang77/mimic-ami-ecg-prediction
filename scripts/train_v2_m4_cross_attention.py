#!/usr/bin/env python3
"""
Train & Evaluate v2 C5 Cohort B — M4 Historical ECG Cross-Attention (Exp #8A Architecture + Two-Stage).

HARD RUNTIME POLICY:
  - Full training MUST run on an NVIDIA CUDA GPU (Google Colab).
  - If `torch.cuda.is_available()` is False, immediately aborts with RuntimeError (NO CPU/MPS fallback).
  - `--verify-data-only` allows local non-training verification of dataset alignment, old-to-new order,
    time features, padding masks, and strict History=0 zero-context bypass.

Strictly matches v1 Exp #8A architecture & two-stage warmup (from scratch, NO M1/M2/M3 weight loading):
  - Shared 1D ResNet-18 encoder (512-d Query for index; 512-d K/V for <=3 old-to-new historical ECGs)
  - Relative time embedding: log1p(days_before_index) -> Linear(1,128)->ReLU->Linear(128,512) added to K/V
  - Multi-head Cross-Attention: 4 heads, dropout 0.1, batch_first=True, key_padding_mask
  - History=0 strictly bypasses attention -> 512-d exact zero vector
  - Concat(index_emb, hist_context) -> 1024-d -> Linear(1024,256)->ReLU->Dropout(0.3)->Linear(256,1)
  - Stage 1 (Ep 1-3): freeze encoder (requires_grad=False + encoder.eval()), train fusion @ 3e-4
  - Stage 2 (Ep 4-30): unfreeze encoder (enc 3e-5, fusion 1e-4), CosineAnnealingLR over Stage 2
  - pos_weight=1.0, AdamW wd=1e-4, batch 64/128, workers=2, AMP, grad clip 1.0, patience 7, seed 42.
  - Reports History=0/1/2/3 stratified AUPRC/AUROC and descriptive comparison with M1, M2, M3.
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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.experiment_utils import init_experiment_dir
from src.data.v2_m3_concat_dataset import build_v2_cohort_b_m3_dataloaders
from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds
from src.models.historical_model import build_historical_model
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
from src.training.two_stage_historical_trainer import (
    TWO_STAGE_LOG_FIELDNAMES,
    build_stage1_optimizer,
    build_stage2_optimizer,
)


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
        "gpu_total_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            if cuda_ok
            else None
        ),
    }
    print(f"[CUDA CHECK] {json.dumps(info)}", flush=True)
    if not cuda_ok:
        raise RuntimeError(
            "NVIDIA CUDA GPU is REQUIRED for v2 C5 Cohort B M4 Cross-Attention training (Google Colab GPU). "
            "torch.cuda.is_available() == False. Refusing to fall back to CPU or Apple MPS."
        )
    return torch.device("cuda:0"), info


def verify_sha_subset(data_dir: str, filenames: Tuple[str, ...]) -> None:
    sha_path = os.path.join(data_dir, "SHA256SUMS.txt")
    if not os.path.isfile(sha_path):
        return
    expected = {}
    with open(sha_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                expected[parts[1]] = parts[0]
    for fn in filenames:
        if fn in expected:
            got = sha256_file(os.path.join(data_dir, fn))
            if got != expected[fn]:
                raise RuntimeError(f"SHA-256 mismatch for {data_dir}/{fn}!")


def verify_zero_history_bypass(model_cfg: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Explicitly verify that History=0 skips cross-attention and feeds exact 512-d zero context."""
    m = build_historical_model(model_cfg).to(device)
    m.eval()
    captured: Dict[str, Any] = {"attn_called": False, "fusion_hist_max_abs": None}

    def attn_hook(mod, inp, out):
        captured["attn_called"] = True

    def cls_pre_hook(mod, inp):
        fusion = inp[0]  # (B, 1024)
        hist_ctx = fusion[:, 512:]
        captured["fusion_hist_max_abs"] = float(hist_ctx.abs().max().item())

    h1 = m.cross_attn.register_forward_hook(attn_hook)
    h2 = m.classifier.register_forward_pre_hook(cls_pre_hook)
    with torch.no_grad():
        ix = torch.randn(2, 12, 5000, device=device)
        hx = torch.zeros(2, 3, 12, 5000, device=device)
        hd = torch.zeros(2, 3, device=device)
        hm = torch.zeros(2, 3, dtype=torch.bool, device=device)
        _ = m(ix, hx, hd, hm)
    h1.remove()
    h2.remove()
    assert not captured["attn_called"], "Cross-Attention was called for History=0 batch!"
    assert captured["fusion_hist_max_abs"] == 0.0, f"History=0 context not strictly zero: {captured['fusion_hist_max_abs']}"
    del m
    return {"zero_history_attn_skipped": True, "zero_history_context_max_abs": 0.0}


def verify_m4_integrity(
    index_data_dir: str,
    hist_data_dir: str,
    train_loader,
    val_loader,
    frozen_cohort_dir: Optional[str],
    model_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    print("[INTEGRITY] Verifying v2 Cohort B M4 data, dates, old-to-new order, masks, and History=0 bypass ...", flush=True)
    verify_sha_subset(index_data_dir, ("train.h5", "validation.h5", "preprocessed_metadata.parquet"))
    verify_sha_subset(hist_data_dir, ("train.h5", "validation.h5", "historical_ecg_manifest.parquet", "historical_patient_manifest.parquet"))
    print("  OK  SHA-256 verified for index & historical Train/Val HDF5s and manifests", flush=True)

    tr_ds = train_loader.dataset
    va_ds = val_loader.dataset
    tr_subs = set(tr_ds.subject_ids.tolist())
    va_subs = set(va_ds.subject_ids.tolist())
    assert len(tr_subs) == len(tr_ds) and len(va_subs) == len(va_ds)
    assert len(tr_subs & va_subs) == 0, "Train/Val patient overlap detected!"

    if frozen_cohort_dir and os.path.isdir(frozen_cohort_dir):
        m_path = os.path.join(frozen_cohort_dir, "cohort_B_age_sex_count_1_5_train_val.csv")
        if os.path.isfile(m_path):
            mdf = pd.read_csv(m_path, dtype={"subject_id": str, "index_study_id": str})
            m_tr = mdf[mdf["split"] == "train"].set_index("subject_id")
            m_va = mdf[mdf["split"] == "val"].set_index("subject_id")
            assert tr_subs.issubset(set(m_tr.index)) and va_subs.issubset(set(m_va.index))
            for sub, sid, lbl in zip(tr_ds.subject_ids, tr_ds.study_ids, tr_ds.labels):
                assert int(m_tr.loc[sub, "label"]) == int(lbl) and str(m_tr.loc[sub, "index_study_id"]) == str(sid)
            for sub, sid, lbl in zip(va_ds.subject_ids, va_ds.study_ids, va_ds.labels):
                assert int(m_va.loc[sub, "label"]) == int(lbl) and str(m_va.loc[sub, "index_study_id"]) == str(sid)
            print("  OK  100% subject_id, study_id, and label alignment verified against frozen Cohort B manifest", flush=True)

    # Spot-check k=0, 1, 2, 3 ordering, masks, and log1p(days_before_index)
    sample_checks = {}
    for k in (0, 1, 2, 3):
        idxs = np.flatnonzero(tr_ds.n_history_per_patient == k)
        assert len(idxs) > 0
        item = tr_ds[int(idxs[0])]
        mask = item["hist_mask"].numpy()
        days = item["hist_days"].numpy()
        valid_days = [round(float(days[s]), 3) for s in range(3) if mask[s] > 0.5]
        pad_days = [float(days[s]) for s in range(3) if mask[s] <= 0.5]
        assert all(d == 0.0 for d in pad_days), f"Non-zero padded days at k={k}: {pad_days}"
        assert all(0.0 < d <= 365.0 for d in valid_days), f"Invalid days at k={k}: {valid_days}"
        assert valid_days == sorted(valid_days, reverse=True), f"Not old-to-new at k={k}: {valid_days}"
        sample_checks[f"k={k}"] = {
            "subject_id": item["subject_id"],
            "mask": mask.tolist(),
            "valid_days_old_to_new": valid_days,
            "log1p_days": [round(float(np.log1p(d)), 4) for d in valid_days],
        }

    zero_hist_check = verify_zero_history_bypass(model_cfg, device)
    print(f"  OK  History=0 bypass verified: {zero_hist_check}", flush=True)
    print(f"  OK  Old-to-new & time features verified for k=0,1,2,3: {json.dumps(sample_checks)}", flush=True)

    return {
        "cohort_flag": "in_cohort_B",
        "train_total": len(tr_ds),
        "train_pos": tr_ds.positive_count,
        "train_neg": tr_ds.negative_count,
        "val_total": len(va_ds),
        "val_pos": va_ds.positive_count,
        "val_neg": va_ds.negative_count,
        "zero_train_val_overlap": True,
        "zero_history_bypass": zero_hist_check,
        "sample_checks": sample_checks,
        "status": "PASSED",
    }


def run_cuda_smoke_test(model_cfg: Dict[str, Any], train_loader, device: torch.device, use_amp: bool) -> Dict[str, Any]:
    print(f"[SMOKE TEST] Running 1-batch Stage 1 & Stage 2 forward/backward check on {device} (AMP={use_amp}) ...", flush=True)
    tmp_model = build_historical_model(model_cfg).to(device)
    assert next(tmp_model.parameters()).device == torch.device("cuda:0")

    batch = next(iter(train_loader))
    ix = batch["index_waveform"].to(device, non_blocking=True)
    hx = batch["hist_waveforms"].to(device, non_blocking=True)
    hd = batch["hist_days"].to(device, non_blocking=True)
    hm = (batch["hist_mask"] > 0.5).to(device, non_blocking=True)
    y = batch["label"].to(device, non_blocking=True)
    assert ix.device == torch.device("cuda:0") and hx.device == torch.device("cuda:0")

    crit = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Check Stage 1 (encoder frozen + eval)
    opt_s1 = build_stage1_optimizer(tmp_model, stage1_lr=3e-4, weight_decay=1e-4)
    tmp_model.train()
    tmp_model.encoder.eval()
    opt_s1.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        logits_s1 = tmp_model(ix, hx, hd, hm)
        loss_s1 = crit(logits_s1, y)
    assert torch.isfinite(loss_s1)
    scaler.scale(loss_s1).backward()
    assert all(p.grad is None for p in tmp_model.encoder.parameters()), "Frozen encoder received gradients in Stage 1!"
    s1_fus_grads = [float(p.grad.detach().norm().item()) for p in tmp_model.parameters() if p.grad is not None]
    assert len(s1_fus_grads) > 0 and all(np.isfinite(g) for g in s1_fus_grads)
    scaler.unscale_(opt_s1)
    nn.utils.clip_grad_norm_(tmp_model.parameters(), 1.0)
    scaler.step(opt_s1)
    scaler.update()

    # Check Stage 2 (unfrozen encoder + differential LR)
    opt_s2 = build_stage2_optimizer(tmp_model, encoder_lr=3e-5, fusion_lr=1e-4, weight_decay=1e-4)
    tmp_model.train()
    torch.cuda.synchronize()
    t0 = time.time()
    opt_s2.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        logits_s2 = tmp_model(ix, hx, hd, hm)
        loss_s2 = crit(logits_s2, y)
    assert torch.isfinite(loss_s2)
    scaler.scale(loss_s2).backward()
    scaler.unscale_(opt_s2)
    enc_grads = [float(p.grad.detach().norm().item()) for p in tmp_model.encoder.parameters() if p.grad is not None]
    assert len(enc_grads) > 0 and all(np.isfinite(g) for g in enc_grads)
    grad_norm_s2 = float(nn.utils.clip_grad_norm_(tmp_model.parameters(), 1.0).item())
    scaler.step(opt_s2)
    scaler.update()
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    info = {
        "model_device": "cuda:0",
        "s1_loss": round(float(loss_s1.item()), 6),
        "s1_encoder_frozen_verified": True,
        "s2_loss": round(float(loss_s2.item()), 6),
        "s2_grad_norm_pre_clip": round(grad_norm_s2, 6),
        "s2_step_time_sec": round(elapsed, 4),
        "valid_hist_in_batch": int(hm.sum().item()),
        "zero_hist_in_batch": int((~hm.any(dim=1)).sum().item()),
        "status": "PASSED",
    }
    print(f"  OK  Smoke test PASSED on cuda:0: s1_loss={info['s1_loss']}, s2_loss={info['s2_loss']}, s2_grad={info['s2_grad_norm_pre_clip']}, step={info['s2_step_time_sec']}s", flush=True)
    del tmp_model, opt_s1, opt_s2, scaler, ix, hx, hd, hm, y
    torch.cuda.empty_cache()
    return info


@torch.no_grad()
def evaluate_m4(model: nn.Module, loader, criterion: nn.Module, device: torch.device, use_amp: bool):
    model.eval()
    total_loss = 0.0
    total_count = 0
    probs_list, labels_list, sids_list, subs_list, nhist_list = [], [], [], [], []
    for batch in loader:
        ix = batch["index_waveform"].to(device, non_blocking=True)
        hx = batch["hist_waveforms"].to(device, non_blocking=True)
        hd = batch["hist_days"].to(device, non_blocking=True)
        hm = (batch["hist_mask"] > 0.5).to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(ix, hx, hd, hm)
            loss = criterion(logits, y)
        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        total_count += bs
        probs_list.append(torch.sigmoid(logits).detach().float().cpu().numpy())
        labels_list.append(y.detach().float().cpu().numpy())
        sids_list.extend(batch["study_id"])
        subs_list.extend(batch["subject_id"])
        nhist_list.append(batch["n_history"].numpy())
    return (
        total_loss / max(total_count, 1),
        np.concatenate(labels_list),
        np.concatenate(probs_list),
        sids_list,
        subs_list,
        np.concatenate(nhist_list),
    )


def compute_history_stratified_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_hist: np.ndarray) -> Dict[str, Any]:
    out = {}
    for k in (0, 1, 2, 3):
        m = n_hist == k
        yt = y_true[m]
        yp = y_prob[m]
        out[f"history_{k}"] = {
            "n_total": int(m.sum()),
            "n_pos": int(yt.sum()),
            "n_neg": int((yt == 0).sum()),
            "prevalence_pct": round(100.0 * float(yt.mean()), 2) if len(yt) else 0.0,
            "auprc": round(float(average_precision_score(yt, yp)), 6) if yt.min() != yt.max() else None,
            "auroc": round(float(roc_auc_score(yt, yp)), 6) if yt.min() != yt.max() else None,
        }
    m_ge1 = n_hist >= 1
    out["history_ge1"] = {
        "n_total": int(m_ge1.sum()),
        "n_pos": int(y_true[m_ge1].sum()),
        "n_neg": int((y_true[m_ge1] == 0).sum()),
        "prevalence_pct": round(100.0 * float(y_true[m_ge1].mean()), 2),
        "auprc": round(float(average_precision_score(y_true[m_ge1], y_prob[m_ge1])), 6),
        "auroc": round(float(roc_auc_score(y_true[m_ge1], y_prob[m_ge1])), 6),
    }
    return out


def build_four_way_comparison(m4_val_summary: Dict[str, Any], eval_cfg: Dict[str, Any]) -> Dict[str, Any]:
    def load_one(name: str, exp_dir: Optional[str]):
        if not exp_dir:
            return None
        vp = os.path.join(exp_dir, VAL_METRICS_NAME)
        if not os.path.isfile(vp):
            return None
        with open(vp, "r", encoding="utf-8") as f:
            d = json.load(f)
        m = d.get("metrics", {})
        return {
            "model": name,
            "best_epoch": d.get("best_epoch"),
            "n_val": m.get("n_total"),
            "n_pos": m.get("n_positive"),
            "auprc": m.get("auprc"),
            "auroc": m.get("auroc"),
            "brier_score": m.get("brier_score"),
            "ece_10bin": m.get("ece_10bin"),
            "youden": m.get("operating_points", {}).get("val_youden_j"),
            "spec_90": m.get("operating_points", {}).get("val_spec_90"),
        }

    m4_m = m4_val_summary["metrics"]
    comp = {
        "M1_index_only": load_one("Cohort B M1 (Index-only ResNet-18)", eval_cfg.get("m1_exp_dir")),
        "M2_index_count": load_one("Cohort B M2 (Index + Count MLP)", eval_cfg.get("m2_exp_dir")),
        "M3_naive_concat": load_one("Cohort B M3 (Naive Concat 2048-d MLP)", eval_cfg.get("m3_exp_dir")),
        "M4_cross_attention": {
            "model": "Cohort B M4 (Cross-Attention Two-Stage)",
            "best_epoch": m4_val_summary["best_epoch"],
            "n_val": m4_m["n_total"],
            "n_pos": m4_m["n_positive"],
            "auprc": m4_m["auprc"],
            "auroc": m4_m["auroc"],
            "brier_score": m4_m["brier_score"],
            "ece_10bin": m4_m["ece_10bin"],
            "youden": m4_m["operating_points"]["val_youden_j"],
            "spec_90": m4_m["operating_points"]["val_spec_90"],
        },
    }
    print("\n=== Descriptive Validation Comparison (Cohort B, N=1,799) ===", flush=True)
    for k, v in comp.items():
        if v is None:
            print(f"  {k:20s}: (not available)", flush=True)
        else:
            print(
                f"  {k:20s}: Ep={v['best_epoch']} | AUPRC={v['auprc']:.4f} | AUROC={v['auroc']:.4f} | "
                f"Brier={v['brier_score']:.4f} | ECE={v['ece_10bin']:.4f}",
                flush=True,
            )
    return comp


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2 C5 Cohort B M4 Cross-Attention (Two-Stage) on NVIDIA CUDA GPU.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/v2_c5_cohort_b_m4_cross_attention.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--hist-data-dir", default=None)
    parser.add_argument("--frozen-cohort-dir", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--verify-data-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    index_data_dir = os.path.abspath(args.index_data_dir or cfg["data"]["index_data_dir"])
    hist_data_dir = os.path.abspath(args.hist_data_dir or cfg["data"]["hist_data_dir"])
    frozen_cohort_dir = args.frozen_cohort_dir or cfg["data"].get("frozen_cohort_dir")
    exp_root = os.path.abspath(args.exp_root or cfg["output"]["experiments_root"])
    exp_name = cfg["experiment"]["name"]
    seed = int(cfg["experiment"]["seed"])

    cfg["data"]["index_data_dir"] = index_data_dir
    cfg["data"]["hist_data_dir"] = hist_data_dir
    cfg["output"]["experiments_root"] = exp_root

    if args.verify_data_only:
        dl_cfg = cfg["dataloader"]
        train_loader, val_loader = build_v2_cohort_b_m3_dataloaders(
            index_data_dir=index_data_dir,
            hist_data_dir=hist_data_dir,
            batch_size=int(dl_cfg["batch_size"]),
            eval_batch_size=int(dl_cfg["eval_batch_size"]),
            num_workers=0,
            pin_memory=False,
            seed=seed,
            in_memory=False,
        )
        verify_m4_integrity(index_data_dir, hist_data_dir, train_loader, val_loader, frozen_cohort_dir, cfg["model"], torch.device("cpu"))
        print("[VERIFY-DATA-ONLY] Passed cleanly. Full training requires NVIDIA CUDA GPU (Google Colab).", flush=True)
        return

    device, cuda_info = check_and_require_cuda()

    target_exp_dir = os.path.join(exp_root, exp_name)
    run_state = inspect_experiment_state(target_exp_dir)
    if run_state["state"] == "completed":
        print(f"[SKIP] Completed run already exists at {target_exp_dir}.", flush=True)
        return
    if run_state["state"] == "conflict":
        raise FileExistsError(f"Conflict in {target_exp_dir}: {run_state['existing_files']}")

    seed_everything(seed)
    dl_cfg = cfg["dataloader"]
    in_mem = bool(dl_cfg.get("in_memory", False))
    print(f"[DATA] Building Cohort B M4 DataLoaders (in_memory={in_mem}, workers={dl_cfg['num_workers']}) ...", flush=True)
    train_loader, val_loader = build_v2_cohort_b_m3_dataloaders(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
        batch_size=int(dl_cfg["batch_size"]),
        eval_batch_size=int(dl_cfg["eval_batch_size"]),
        num_workers=int(dl_cfg["num_workers"]),
        pin_memory=True,
        seed=seed,
        in_memory=in_mem,
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
    )

    ver_summary = verify_m4_integrity(index_data_dir, hist_data_dir, train_loader, val_loader, frozen_cohort_dir, cfg["model"], device)
    use_amp = bool(cfg["training"].get("use_amp", True))
    smoke_info = run_cuda_smoke_test(cfg["model"], train_loader, device, use_amp=use_amp)

    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats(device)

    exp_dir = init_experiment_dir(
        experiments_root=exp_root,
        experiment_name=exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version=cfg["data"]["dataset_version"],
        seed=seed,
        extra_metadata={"cuda_env": cuda_info, "dataset_verification": ver_summary, "smoke_test": smoke_info},
        preserve_existing=True,
    )
    _atomic_write_json({"cuda_env": cuda_info, "integrity": ver_summary, "smoke_test": smoke_info}, os.path.join(exp_dir, "integrity_and_smoke_report.json"))

    # Build fresh M4 model from scratch (NO M1/M2/M3 checkpoint loading)
    model = build_historical_model(cfg["model"]).to(device)
    assert next(model.parameters()).device == torch.device("cuda:0")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized M4 HistoricalCrossAttentionECGModel on cuda:0 | total_params={total_params:,} (from scratch)", flush=True)

    tr_cfg = cfg["training"]
    epochs = int(tr_cfg["epochs"])
    s1_epochs = int(tr_cfg["stage1_epochs"])
    s1_lr = float(tr_cfg["stage1_lr"])
    s2_enc_lr = float(tr_cfg["stage2_encoder_lr"])
    s2_fus_lr = float(tr_cfg["stage2_fusion_lr"])
    wd = float(tr_cfg["weight_decay"])
    max_grad_norm = float(tr_cfg["max_grad_norm"])
    patience = int(tr_cfg["early_stopping_patience"])

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Start in Stage 1 (Ep 1..3): freeze encoder + encoder.eval()
    optimizer = build_stage1_optimizer(model, stage1_lr=s1_lr, weight_decay=wd)
    scheduler = None
    cur_stage = 1

    log_csv = os.path.join(exp_dir, TRAINING_LOG_NAME)
    best_ckpt_path = os.path.join(exp_dir, BEST_CKPT_NAME)
    val_json_path = os.path.join(exp_dir, VAL_METRICS_NAME)

    history: List[Dict[str, Any]] = []
    best_auprc = -float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    best_val_summary: Dict[str, Any] = {}
    stop_reason = "completed_all_epochs"

    t_train_start = time.time()
    for epoch in range(1, epochs + 1):
        # Transition to Stage 2 at epoch == stage1_epochs + 1
        if epoch == s1_epochs + 1 and cur_stage == 1:
            cur_stage = 2
            optimizer = build_stage2_optimizer(model, encoder_lr=s2_enc_lr, fusion_lr=s2_fus_lr, weight_decay=wd)
            s2_len = max(epochs - s1_epochs, 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=s2_len, eta_min=s2_enc_lr * 0.1)
            print(f"--- Entering Stage 2 at Epoch {epoch}: encoder unfrozen (enc_lr={s2_enc_lr:.1e}, fusion_lr={s2_fus_lr:.1e}) ---", flush=True)

        t_ep = time.time()
        model.train()
        if cur_stage == 1:
            model.encoder.eval()  # Keep encoder BN stats strictly frozen in Stage 1
            enc_lr_now = 0.0
            fus_lr_now = float(optimizer.param_groups[0]["lr"])
        else:
            enc_lr_now = float(optimizer.param_groups[0]["lr"])
            fus_lr_now = float(optimizer.param_groups[1]["lr"])

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tr_loss_sum = 0.0
        tr_n = 0

        for step_i, batch in enumerate(train_loader):
            ix = batch["index_waveform"].to(device, non_blocking=True)
            hx = batch["hist_waveforms"].to(device, non_blocking=True)
            hd = batch["hist_days"].to(device, non_blocking=True)
            hm = (batch["hist_mask"] > 0.5).to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            if epoch == 1 and step_i == 0:
                assert ix.device == torch.device("cuda:0") and hx.device == torch.device("cuda:0")

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(ix, hx, hd, hm)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = int(y.shape[0])
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        if scheduler is not None:
            scheduler.step()
        train_loss = tr_loss_sum / max(tr_n, 1)

        val_loss, y_val, p_val, val_sids, val_subs, val_nhist = evaluate_m4(model, val_loader, criterion, device, use_amp=use_amp)
        val_thresholds = select_validation_thresholds(y_val, p_val)
        val_metrics = compute_binary_metrics(y_val, p_val, locked_thresholds=val_thresholds)
        ep_sec = time.time() - t_ep

        auprc = float(val_metrics["auprc"])
        auroc = float(val_metrics["auroc"])
        improved = auprc > best_auprc

        row = {
            "epoch": epoch,
            "stage": cur_stage,
            "trainable_params": n_trainable,
            "encoder_lr": round(enc_lr_now, 8),
            "fusion_lr": round(fus_lr_now, 8),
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
        _atomic_write_csv(history, TWO_STAGE_LOG_FIELDNAMES, log_csv)

        tag = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} [S{cur_stage}] | enc_lr={enc_lr_now:.1e} fus_lr={fus_lr_now:.1e} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | AUPRC={auprc:.4f} | AUROC={auroc:.4f} | {ep_sec:.1f}s{tag}",
            flush=True,
        )

        if improved:
            best_auprc = auprc
            best_epoch = epoch
            epochs_no_improve = 0
            strat_metrics = compute_history_stratified_metrics(y_val, p_val, val_nhist)
            best_val_summary = {
                "best_epoch": epoch,
                "best_stage": cur_stage,
                "primary_selection_metric": "val_auprc",
                "best_score": auprc,
                "best_val_auprc": auprc,
                "val_loss": round(val_loss, 6),
                "locked_thresholds": val_thresholds,
                "metrics": val_metrics,
                "stratified_by_history": strat_metrics,
            }
            _atomic_torch_save(
                {
                    "checkpoint_type": "best_model",
                    "epoch": epoch,
                    "stage": cur_stage,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "validation_summary": best_val_summary,
                },
                best_ckpt_path,
            )
            _atomic_write_json(best_val_summary, val_json_path)
            _atomic_write_json(strat_metrics, os.path.join(exp_dir, "stratified_history_metrics.json"))
            np.savez_compressed(
                os.path.join(exp_dir, "best_val_predictions.npz"),
                y_true=y_val.astype(np.float32),
                y_prob=p_val.astype(np.float32),
                n_history=val_nhist.astype(np.int64),
                study_ids=np.array(val_sids, dtype=object),
                subject_ids=np.array(val_subs, dtype=object),
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                stop_reason = "early_stopping"
                print(f"Early stopping triggered at epoch {epoch} (best_val_auprc={best_auprc:.4f} at epoch {best_epoch}).", flush=True)
                break

    total_train_sec = round(time.time() - t_train_start, 2)
    peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)

    _atomic_torch_save({"checkpoint_type": "final_model", "epoch": len(history), "model_state_dict": model.state_dict(), "config": cfg}, os.path.join(exp_dir, FINAL_CKPT_NAME))
    _atomic_write_json(
        {
            "status": "completed",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "final_epoch": len(history),
            "planned_epochs": epochs,
            "stop_reason": stop_reason,
            "best_epoch": best_epoch,
            "best_val_auprc": best_auprc,
            "best_val_auroc": float(best_val_summary["metrics"]["auroc"]),
        },
        os.path.join(exp_dir, COMPLETION_MARKER_NAME),
    )

    comp = build_four_way_comparison(best_val_summary, cfg["evaluation"])
    _atomic_write_json(comp, os.path.join(exp_dir, "m1_m2_m3_m4_descriptive_comparison.json"))

    print("\n=== M4 Stratified Validation Metrics by History Count ===", flush=True)
    for k, v in best_val_summary["stratified_by_history"].items():
        print(f"  {k:12s}: N={v['n_total']:4d} (pos={v['n_pos']:3d}, prev={v['prevalence_pct']:5.2f}%) | AUPRC={v['auprc']:.4f} | AUROC={v['auroc']:.4f}", flush=True)

    runtime_diag = {
        "cuda_env": cuda_info,
        "total_training_time_sec": total_train_sec,
        "peak_gpu_memory_mb": peak_mem_mb,
        "best_epoch": best_epoch,
        "best_stage": best_val_summary.get("best_stage"),
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "val_metrics": best_val_summary["metrics"],
        "stratified_by_history": best_val_summary["stratified_by_history"],
        "descriptive_comparison": comp,
    }
    _atomic_write_json(runtime_diag, os.path.join(exp_dir, "runtime_diagnostics.json"))
    print(
        f"=== COMPLETED {exp_name} in {total_train_sec:.1f}s | GPU={cuda_info['gpu_name']} | "
        f"peak_vram={peak_mem_mb:.1f} MB | best_ep={best_epoch} [S{best_val_summary.get('best_stage')}] | "
        f"AUPRC={best_val_summary['metrics']['auprc']:.4f} | AUROC={best_val_summary['metrics']['auroc']:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
