#!/usr/bin/env python3
"""
Train & Evaluate v2 C5 Cohort B — M2 (Index ECG + Standardized log1p(historical_ecg_count_12m)).

HARD RUNTIME POLICY:
  - Full training MUST run on an NVIDIA CUDA GPU (Google Colab).
  - If `torch.cuda.is_available()` is False, the script immediately aborts with RuntimeError
    and NEVER falls back to CPU or Apple MPS.
  - `--verify-data-only` allows local non-training dataset/count integrity verification without CUDA.

Model & Training Policy (Exact M1 Match):
  - Same 1D ResNet-18 encoder from scratch (`resnet18_1d`, 512-d GAP embedding; no M1 checkpoint loaded)
  - Concatenates 512-d embedding + 1-d standardized `log1p(historical_ecg_count_12m)` (Train-only mean/SD)
  - Classifier: `Linear(513, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)`
  - `pos_weight = 1.0`, AdamW (`lr=3e-4`, `wd=1e-4`), `CosineAnnealingLR(T_max=30, eta_min=3e-6)`,
    batch `64/128`, workers `2`, AMP enabled, grad clip `1.0`, patience `7`, primary `val_auprc`, seed `42`.
  - Held-out Test is strictly locked (never loaded or evaluated).
  - Automatically runs 2,000x paired bootstrap vs Cohort B M1 on exact identical Validation samples.
"""

from __future__ import annotations

import argparse
import csv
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
from src.data.v2_count_dataset import build_v2_cohort_b_count_dataloaders
from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds
from src.models.index_count_mlp_model import build_index_count_mlp_model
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
    info: Dict[str, Any] = {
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
            "NVIDIA CUDA GPU is REQUIRED for v2 C5 Cohort B M2 training (Google Colab GPU). "
            "torch.cuda.is_available() == False. Refusing to fall back to CPU or Apple MPS."
        )
    return torch.device("cuda:0"), info


def verify_cohort_b_integrity(
    data_dir: str,
    train_loader,
    val_loader,
    count_stats: Dict[str, Any],
    frozen_cohort_dir: Optional[str],
) -> Dict[str, Any]:
    print(f"[INTEGRITY] Verifying v2 Cohort B dataset & count features in {data_dir} ...", flush=True)
    sha_path = os.path.join(data_dir, "SHA256SUMS.txt")
    if os.path.isfile(sha_path):
        expected = {}
        with open(sha_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    expected[parts[1]] = parts[0]
        for fn in ("train.h5", "validation.h5", "preprocessed_metadata.parquet"):
            if fn in expected:
                got = sha256_file(os.path.join(data_dir, fn))
                if got != expected[fn]:
                    raise RuntimeError(f"SHA-256 mismatch for {fn}!")
        print("  OK  SHA-256 verified for train.h5, validation.h5, preprocessed_metadata.parquet", flush=True)

    tr_ds = train_loader.dataset
    va_ds = val_loader.dataset
    tr_subs = set(tr_ds.subject_ids.tolist())
    va_subs = set(va_ds.subject_ids.tolist())
    assert len(tr_subs) == len(tr_ds), "Duplicate subjects in Train!"
    assert len(va_subs) == len(va_ds), "Duplicate subjects in Val!"
    assert len(tr_subs & va_subs) == 0, "Train/Val patient overlap detected!"

    manifest_verified = False
    if frozen_cohort_dir and os.path.isdir(frozen_cohort_dir):
        m_path = os.path.join(frozen_cohort_dir, "cohort_B_age_sex_count_1_5_train_val.csv")
        if os.path.isfile(m_path):
            mdf = pd.read_csv(m_path, dtype={"subject_id": str, "index_study_id": str})
            m_tr = mdf[mdf["split"] == "train"].set_index("subject_id")
            m_va = mdf[mdf["split"] == "val"].set_index("subject_id")
            assert tr_subs.issubset(set(m_tr.index)), "Train contains subjects not in frozen Cohort B manifest!"
            assert va_subs.issubset(set(m_va.index)), "Val contains subjects not in frozen Cohort B manifest!"
            for sub, sid, lbl, cnt in zip(tr_ds.subject_ids, tr_ds.study_ids, tr_ds.labels, tr_ds.raw_counts):
                assert int(m_tr.loc[sub, "label"]) == int(lbl), f"Train label mismatch for {sub}"
                assert str(m_tr.loc[sub, "index_study_id"]) == str(sid), f"Train study_id mismatch for {sub}"
                assert int(m_tr.loc[sub, "historical_ecg_count_12m"]) == int(cnt), f"Train count mismatch for {sub}"
            for sub, sid, lbl, cnt in zip(va_ds.subject_ids, va_ds.study_ids, va_ds.labels, va_ds.raw_counts):
                assert int(m_va.loc[sub, "label"]) == int(lbl), f"Val label mismatch for {sub}"
                assert str(m_va.loc[sub, "index_study_id"]) == str(sid), f"Val study_id mismatch for {sub}"
                assert int(m_va.loc[sub, "historical_ecg_count_12m"]) == int(cnt), f"Val count mismatch for {sub}"
            manifest_verified = True
            print("  OK  100% subject_id, study_id, label, and raw count alignment verified against frozen Cohort B manifest", flush=True)

    summary = {
        "cohort_flag": "in_cohort_B",
        "train_total": len(tr_ds),
        "train_pos": tr_ds.positive_count,
        "train_neg": tr_ds.negative_count,
        "train_prevalence_pct": round(100.0 * tr_ds.positive_count / len(tr_ds), 3),
        "val_total": len(va_ds),
        "val_pos": va_ds.positive_count,
        "val_neg": va_ds.negative_count,
        "val_prevalence_pct": round(100.0 * va_ds.positive_count / len(va_ds), 3),
        "zero_train_val_overlap": True,
        "frozen_manifest_verified": manifest_verified,
        "count_standardization": count_stats,
        "status": "PASSED",
    }
    print(
        f"  OK  Train={summary['train_total']:,} ({summary['train_pos']} pos / {summary['train_neg']} neg, prev={summary['train_prevalence_pct']}%) | "
        f"Val={summary['val_total']:,} ({summary['val_pos']} pos / {summary['val_neg']} neg, prev={summary['val_prevalence_pct']}%)",
        flush=True,
    )
    print(
        f"  OK  Count log1p Train stats: mean={count_stats['train_log1p_mean']:.6f}, std={count_stats['train_log1p_std_ddof0']:.6f} "
        f"(Val std mean={count_stats['val_std_mean_using_train_stats']:.4f}, sd={count_stats['val_std_sd_using_train_stats']:.4f})",
        flush=True,
    )
    return summary


def run_cuda_smoke_test(model_cfg: Dict[str, Any], train_loader, device: torch.device, use_amp: bool) -> Dict[str, Any]:
    print(f"[SMOKE TEST] Running 1-batch forward/backward check on {device} (AMP={use_amp}) ...", flush=True)
    tmp_model = build_index_count_mlp_model(model_cfg).to(device)
    model_dev = next(tmp_model.parameters()).device
    assert model_dev == torch.device("cuda:0"), f"Model not on cuda:0: {model_dev}"

    tmp_model.train()
    opt = torch.optim.AdamW(tmp_model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    batch = next(iter(train_loader))
    x = batch["waveform"].to(device, non_blocking=True)
    c = batch["count_feature"].to(device, non_blocking=True)
    y = batch["label"].to(device, non_blocking=True)

    assert x.device == torch.device("cuda:0") and c.device == torch.device("cuda:0") and y.device == torch.device("cuda:0")
    assert tuple(x.shape[1:]) == (12, 5000), f"Bad waveform shape: {tuple(x.shape)}"
    assert torch.isfinite(x).all() and torch.isfinite(c).all()

    torch.cuda.synchronize()
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        logits = tmp_model(x, c)
        loss = crit(logits, y)
    assert torch.isfinite(loss), f"Non-finite smoke-test loss: {loss.item()}"
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    grad_norms = [float(p.grad.detach().norm().item()) for p in tmp_model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms), "Invalid gradients!"
    grad_norm = float(nn.utils.clip_grad_norm_(tmp_model.parameters(), 1.0).item())
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize()
    elapsed = time.time() - t0

    info = {
        "model_device": str(model_dev),
        "batch_device": str(x.device),
        "batch_shape": list(x.shape),
        "loss": round(float(loss.item()), 6),
        "grad_norm_pre_clip": round(grad_norm, 6),
        "n_grad_tensors": len(grad_norms),
        "step_time_sec": round(elapsed, 4),
        "status": "PASSED",
    }
    print(f"  OK  Smoke test PASSED on cuda:0: loss={info['loss']}, grad_norm={info['grad_norm_pre_clip']}, step={info['step_time_sec']}s", flush=True)
    del tmp_model, opt, scaler, x, c, y, logits, loss
    torch.cuda.empty_cache()
    return info


@torch.no_grad()
def evaluate_m2(model: nn.Module, loader, criterion: nn.Module, device: torch.device, use_amp: bool):
    model.eval()
    total_loss = 0.0
    total_count = 0
    probs_list, labels_list, sids_list, subs_list = [], [], [], []
    for batch in loader:
        x = batch["waveform"].to(device, non_blocking=True)
        c = batch["count_feature"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(x, c)
            loss = criterion(logits, y)
        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        total_count += bs
        probs_list.append(torch.sigmoid(logits).detach().float().cpu().numpy())
        labels_list.append(y.detach().float().cpu().numpy())
        sids_list.extend(batch["study_id"])
        subs_list.extend(batch["subject_id"])
    return (
        total_loss / max(total_count, 1),
        np.concatenate(labels_list),
        np.concatenate(probs_list),
        sids_list,
        subs_list,
    )


def run_paired_bootstrap_vs_m1(
    m2_y: np.ndarray,
    m2_p: np.ndarray,
    m2_subs: List[str],
    m2_sids: List[str],
    m1_pred_path: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    if not m1_pred_path or not os.path.isfile(m1_pred_path):
        print(f"[BOOTSTRAP] M1 predictions not found at {m1_pred_path}; skipping paired bootstrap.", flush=True)
        return None

    m1 = np.load(m1_pred_path, allow_pickle=True)
    m1_y = m1["y_true"].astype(np.float64)
    m1_p = m1["y_prob"].astype(np.float64)
    m1_subs = [str(x) for x in m1["subject_ids"].tolist()]
    m1_sids = [str(x) for x in m1["study_ids"].tolist()]

    # Align strictly by subject_id in case ordering differs
    m1_map = {sub: (y, p, sid) for sub, y, p, sid in zip(m1_subs, m1_y, m1_p, m1_sids)}
    assert set(m2_subs) == set(m1_subs), "Validation subject set mismatch between M2 and M1!"
    aligned_m1_y, aligned_m1_p = [], []
    for sub, y2, sid2 in zip(m2_subs, m2_y, m2_sids):
        y1, p1, sid1 = m1_map[sub]
        assert int(round(y1)) == int(round(float(y2))), f"Label mismatch for {sub}!"
        assert sid1 == sid2, f"Study ID mismatch for {sub}!"
        aligned_m1_y.append(y1)
        aligned_m1_p.append(p1)
    y_true = np.asarray(m2_y, dtype=np.float64)
    p1 = np.asarray(aligned_m1_p, dtype=np.float64)
    p2 = np.asarray(m2_p, dtype=np.float64)

    point_auprc_1 = float(average_precision_score(y_true, p1))
    point_auprc_2 = float(average_precision_score(y_true, p2))
    point_auroc_1 = float(roc_auc_score(y_true, p1))
    point_auroc_2 = float(roc_auc_score(y_true, p2))

    rng = np.random.default_rng(seed)
    n = len(y_true)
    d_auprc, d_auroc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if yb.min() == yb.max():
            continue
        d_auprc.append(float(average_precision_score(yb, p2[idx]) - average_precision_score(yb, p1[idx])))
        d_auroc.append(float(roc_auc_score(yb, p2[idx]) - roc_auc_score(yb, p1[idx])))

    d_auprc_arr = np.array(d_auprc)
    d_auroc_arr = np.array(d_auroc)
    res = {
        "n_val_samples": int(n),
        "n_val_pos": int(y_true.sum()),
        "n_bootstrap": int(len(d_auprc_arr)),
        "seed": int(seed),
        "m1_predictions_path": os.path.abspath(m1_pred_path),
        "m1_val_auprc": round(point_auprc_1, 6),
        "m2_val_auprc": round(point_auprc_2, 6),
        "delta_auprc": round(point_auprc_2 - point_auprc_1, 6),
        "delta_auprc_ci95": [round(float(np.percentile(d_auprc_arr, 2.5)), 6), round(float(np.percentile(d_auprc_arr, 97.5)), 6)],
        "delta_auprc_p_gt_0": round(float((d_auprc_arr > 0).mean()), 4),
        "m1_val_auroc": round(point_auroc_1, 6),
        "m2_val_auroc": round(point_auroc_2, 6),
        "delta_auroc": round(point_auroc_2 - point_auroc_1, 6),
        "delta_auroc_ci95": [round(float(np.percentile(d_auroc_arr, 2.5)), 6), round(float(np.percentile(d_auroc_arr, 97.5)), 6)],
        "delta_auroc_p_gt_0": round(float((d_auroc_arr > 0).mean()), 4),
    }
    print(
        f"[PAIRED BOOTSTRAP ({res['n_bootstrap']}x, N={n})] "
        f"ΔAUPRC = {res['delta_auprc']:+.4f} {res['delta_auprc_ci95']} (P>0={res['delta_auprc_p_gt_0']*100:.1f}%) | "
        f"ΔAUROC = {res['delta_auroc']:+.4f} {res['delta_auroc_ci95']} (P>0={res['delta_auroc_p_gt_0']*100:.1f}%)",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2 C5 Cohort B M2 (Index ECG + Count) on NVIDIA CUDA GPU.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/v2_c5_cohort_b_m2_index_count.yaml"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--frozen-cohort-dir", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--m1-val-preds", default=None)
    parser.add_argument("--verify-data-only", action="store_true", help="Verify data & count standardization only (no training).")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = os.path.abspath(args.data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["data_dir"])
    frozen_cohort_dir = args.frozen_cohort_dir or os.environ.get("ECG_FROZEN_COHORT_DIR") or cfg["data"].get("frozen_cohort_dir")
    exp_root = os.path.abspath(args.exp_root or os.environ.get("ECG_EXP_ROOT") or cfg["output"]["experiments_root"])
    exp_name = cfg["experiment"]["name"]
    seed = int(cfg["experiment"]["seed"])
    m1_val_preds = args.m1_val_preds or cfg["evaluation"].get("m1_val_predictions_path")

    cfg["data"]["data_dir"] = data_dir
    cfg["output"]["experiments_root"] = exp_root

    # 1. Hard CUDA check BEFORE loading/training (unless --verify-data-only)
    if args.verify_data_only:
        dl_cfg = cfg["dataloader"]
        train_loader, val_loader, count_stats = build_v2_cohort_b_count_dataloaders(
            data_dir=data_dir,
            batch_size=int(dl_cfg["batch_size"]),
            eval_batch_size=int(dl_cfg["eval_batch_size"]),
            num_workers=0,
            pin_memory=False,
            seed=seed,
            in_memory=True,
        )
        verify_cohort_b_integrity(data_dir, train_loader, val_loader, count_stats, frozen_cohort_dir)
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
    train_loader, val_loader, count_stats = build_v2_cohort_b_count_dataloaders(
        data_dir=data_dir,
        batch_size=int(dl_cfg["batch_size"]),
        eval_batch_size=int(dl_cfg["eval_batch_size"]),
        num_workers=int(dl_cfg["num_workers"]),
        pin_memory=True,
        seed=seed,
        in_memory=bool(dl_cfg.get("in_memory", True)),
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
    )

    ver_summary = verify_cohort_b_integrity(data_dir, train_loader, val_loader, count_stats, frozen_cohort_dir)
    use_amp = bool(cfg["training"].get("use_amp", True))
    smoke_info = run_cuda_smoke_test(cfg["model"], train_loader, device, use_amp=use_amp)

    # Re-seed cleanly after smoke test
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
    _atomic_write_json(count_stats, os.path.join(exp_dir, "count_standardization.json"))
    _atomic_write_json({"cuda_env": cuda_info, "integrity": ver_summary, "smoke_test": smoke_info}, os.path.join(exp_dir, "integrity_and_smoke_report.json"))

    # Build fresh M2 model from scratch (NO M1 checkpoint loading)
    model = build_index_count_mlp_model(cfg["model"]).to(device)
    assert next(model.parameters()).device == torch.device("cuda:0")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_enc_params = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    print(f"Initialized M2 IndexCountMLPResNet18 on cuda:0 | total_params={n_params:,} (encoder={n_enc_params:,})", flush=True)

    tr_cfg = cfg["training"]
    epochs = int(tr_cfg["epochs"])
    lr = float(tr_cfg["learning_rate"])
    wd = float(tr_cfg["weight_decay"])
    max_grad_norm = float(tr_cfg["max_grad_norm"])
    patience = int(tr_cfg["early_stopping_patience"])

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.01)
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

    t_train_start = time.time()
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for step_i, batch in enumerate(train_loader):
            x = batch["waveform"].to(device, non_blocking=True)
            c = batch["count_feature"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            if epoch == 1 and step_i == 0:
                assert x.device == torch.device("cuda:0") and c.device == torch.device("cuda:0")

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x, c)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = int(y.shape[0])
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        train_loss = tr_loss_sum / max(tr_n, 1)

        val_loss, y_val, p_val, val_sids, val_subs = evaluate_m2(model, val_loader, criterion, device, use_amp=use_amp)
        val_thresholds = select_validation_thresholds(y_val, p_val)
        val_metrics = compute_binary_metrics(y_val, p_val, locked_thresholds=val_thresholds)
        ep_sec = time.time() - t_ep

        auprc = float(val_metrics["auprc"])
        auroc = float(val_metrics["auroc"])
        improved = auprc > best_auprc

        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 8),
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
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | lr={cur_lr:.2e} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | AUPRC={auprc:.4f} | AUROC={auroc:.4f} | {ep_sec:.1f}s{tag}",
            flush=True,
        )

        if improved:
            best_auprc = auprc
            best_epoch = epoch
            epochs_no_improve = 0
            best_val_summary = {
                "best_epoch": epoch,
                "primary_selection_metric": "val_auprc",
                "best_score": auprc,
                "best_val_auprc": auprc,
                "val_loss": round(val_loss, 6),
                "locked_thresholds": val_thresholds,
                "metrics": val_metrics,
            }
            _atomic_torch_save(
                {
                    "checkpoint_type": "best_model",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "count_standardization": count_stats,
                    "validation_summary": best_val_summary,
                },
                best_ckpt_path,
            )
            _atomic_write_json(best_val_summary, val_json_path)
            np.savez_compressed(
                os.path.join(exp_dir, "best_val_predictions.npz"),
                y_true=y_val.astype(np.float32),
                y_prob=p_val.astype(np.float32),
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

    # Save final checkpoint & completion marker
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

    # Reload best_val_predictions.npz & run paired bootstrap vs Cohort B M1
    best_npz = np.load(os.path.join(exp_dir, "best_val_predictions.npz"), allow_pickle=True)
    boot_res = run_paired_bootstrap_vs_m1(
        m2_y=best_npz["y_true"],
        m2_p=best_npz["y_prob"],
        m2_subs=[str(x) for x in best_npz["subject_ids"].tolist()],
        m2_sids=[str(x) for x in best_npz["study_ids"].tolist()],
        m1_pred_path=m1_val_preds,
        n_boot=int(cfg["evaluation"].get("bootstrap_n", 2000)),
        seed=int(cfg["evaluation"].get("bootstrap_seed", 42)),
    )
    if boot_res is not None:
        _atomic_write_json(boot_res, os.path.join(exp_dir, "m2_vs_m1_paired_bootstrap.json"))

    runtime_diag = {
        "cuda_env": cuda_info,
        "total_training_time_sec": total_train_sec,
        "peak_gpu_memory_mb": peak_mem_mb,
        "best_epoch": best_epoch,
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "val_metrics": best_val_summary["metrics"],
        "paired_bootstrap_vs_m1": boot_res,
    }
    _atomic_write_json(runtime_diag, os.path.join(exp_dir, "runtime_diagnostics.json"))
    print(
        f"=== COMPLETED {exp_name} in {total_train_sec:.1f}s | GPU={cuda_info['gpu_name']} | "
        f"peak_vram={peak_mem_mb:.1f} MB | best_ep={best_epoch} | "
        f"AUPRC={best_val_summary['metrics']['auprc']:.4f} | AUROC={best_val_summary['metrics']['auroc']:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
