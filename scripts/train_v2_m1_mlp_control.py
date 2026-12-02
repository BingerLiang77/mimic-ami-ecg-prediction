#!/usr/bin/env python3
"""
Train & Evaluate v2 C5 Cohort B — M1-MLP Control (Index-Only Pretrained M1 Encoder + 2-Layer MLP).

Fair Control for M4-R1:
  - Initializes ResNet-18 encoder from Cohort B M1 `best_model.pt` (Epoch 5) with bit-for-bit verification.
  - Strictly Index ECG ONLY (`(12, 5000)`, raw mV) — NO historical waveforms, NO count, NO time, NO attention.
  - Classifier: `Linear(512, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)`.
  - Exact M4-R1 Two-Stage schedule:
      * Stage 1 (Ep 1-3): freeze encoder (requires_grad=False + encoder.eval()), train MLP @ 3e-4
      * Stage 2 (Ep 4-30): unfreeze encoder (enc 3e-5, mlp 1e-4), CosineAnnealingLR(T_max=27, eta_min=3e-6)
  - Hard NVIDIA CUDA gate (Google Colab GPU required; refuses CPU/MPS fallback).
  - Runs 2,000x paired patient-level bootstrap:
      1. M1-MLP Control vs M1
      2. M4-R1 vs M1-MLP Control (using existing M4-R1 predictions; overall + History>=1 + History=0)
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
from scripts.train_v2_m4_r1_corrected import load_and_verify_m1_encoder, max_encoder_diff_vs_ref
from src.data.v2_dataset import build_v2_dev_dataloaders
from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds
from src.models.index_mlp_model import build_index_mlp_model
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
from src.training.two_stage_historical_trainer import TWO_STAGE_LOG_FIELDNAMES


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
            "NVIDIA CUDA GPU is REQUIRED for v2 C5 Cohort B M1-MLP Control (Google Colab GPU). "
            "torch.cuda.is_available() == False. Refusing to fall back to CPU or Apple MPS."
        )
    return torch.device("cuda:0"), info


def build_s1_opt(model: nn.Module, lr: float, wd: float) -> torch.optim.Optimizer:
    for p in model.encoder.parameters():
        p.requires_grad = False
    for p in model.mlp_head.parameters():
        p.requires_grad = True
    return torch.optim.AdamW([{"name": "mlp_head", "params": list(model.mlp_head.parameters()), "lr": lr}], weight_decay=wd)


def build_s2_opt(model: nn.Module, enc_lr: float, mlp_lr: float, wd: float) -> torch.optim.Optimizer:
    for p in model.encoder.parameters():
        p.requires_grad = True
    for p in model.mlp_head.parameters():
        p.requires_grad = True
    return torch.optim.AdamW(
        [
            {"name": "encoder", "params": list(model.encoder.parameters()), "lr": enc_lr},
            {"name": "mlp_head", "params": list(model.mlp_head.parameters()), "lr": mlp_lr},
        ],
        weight_decay=wd,
    )


def verify_index_only_integrity(data_dir: str, train_loader, val_loader, frozen_cohort_dir: Optional[str]) -> Dict[str, Any]:
    print(f"[INTEGRITY] Verifying v2 Cohort B index-only dataset in {data_dir} ...", flush=True)
    sha_path = os.path.join(data_dir, "SHA256SUMS.txt")
    if os.path.isfile(sha_path):
        exp = {}
        with open(sha_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    exp[parts[1]] = parts[0]
        for fn in ("train.h5", "validation.h5"):
            if fn in exp:
                assert sha256_file(os.path.join(data_dir, fn)) == exp[fn], f"SHA mismatch {fn}"
        print("  OK  SHA-256 verified for index train.h5 and validation.h5", flush=True)

    tr_ds, va_ds = train_loader.dataset, val_loader.dataset
    tr_subs, va_subs = set(tr_ds.subject_ids.tolist()), set(va_ds.subject_ids.tolist())
    assert len(tr_subs) == len(tr_ds) and len(va_subs) == len(va_ds) and len(tr_subs & va_subs) == 0

    if frozen_cohort_dir and os.path.isdir(frozen_cohort_dir):
        m_path = os.path.join(frozen_cohort_dir, "cohort_B_age_sex_count_1_5_train_val.csv")
        if os.path.isfile(m_path):
            mdf = pd.read_csv(m_path, dtype={"subject_id": str, "index_study_id": str})
            m_tr = mdf[mdf["split"] == "train"].set_index("subject_id")
            m_va = mdf[mdf["split"] == "val"].set_index("subject_id")
            for sub, sid, lbl in zip(tr_ds.subject_ids, tr_ds.study_ids, tr_ds.labels):
                assert int(m_tr.loc[sub, "label"]) == int(lbl) and str(m_tr.loc[sub, "index_study_id"]) == str(sid)
            for sub, sid, lbl in zip(va_ds.subject_ids, va_ds.study_ids, va_ds.labels):
                assert int(m_va.loc[sub, "label"]) == int(lbl) and str(m_va.loc[sub, "index_study_id"]) == str(sid)
            print("  OK  100% alignment verified against frozen Cohort B manifest (index ECG only)", flush=True)

    return {
        "cohort_flag": "in_cohort_B",
        "index_ecg_only": True,
        "train_total": len(tr_ds),
        "train_pos": tr_ds.positive_count,
        "train_neg": tr_ds.negative_count,
        "val_total": len(va_ds),
        "val_pos": va_ds.positive_count,
        "val_neg": va_ds.negative_count,
        "zero_train_val_overlap": True,
        "status": "PASSED",
    }


def run_smoke_test(model_cfg: Dict[str, Any], m1_ckpt: str, expected_ep: int, train_loader, device: torch.device, use_amp: bool) -> Dict[str, Any]:
    print(f"[SMOKE TEST] Running Stage 1 & Stage 2 check on {device} (AMP={use_amp}) ...", flush=True)
    tmp = build_index_mlp_model(model_cfg)
    _, m1_ref = load_and_verify_m1_encoder(tmp, m1_ckpt, expected_epoch=expected_ep)
    tmp = tmp.to(device)
    assert next(tmp.parameters()).device == torch.device("cuda:0")

    batch = next(iter(train_loader))
    assert "waveform" in batch and "hist_waveforms" not in batch and "count_feature" not in batch
    x = batch["waveform"].to(device, non_blocking=True)
    y = batch["label"].to(device, non_blocking=True)
    crit = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Stage 1: encoder frozen + eval
    opt1 = build_s1_opt(tmp, lr=3e-4, wd=1e-4)
    tmp.train()
    tmp.encoder.eval()
    opt1.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        loss1 = crit(tmp(x), y)
    assert torch.isfinite(loss1)
    scaler.scale(loss1).backward()
    assert all(p.grad is None for p in tmp.encoder.parameters())
    scaler.unscale_(opt1)
    nn.utils.clip_grad_norm_(tmp.parameters(), 1.0)
    scaler.step(opt1)
    scaler.update()
    s1_diff = max_encoder_diff_vs_ref(tmp, m1_ref)
    assert s1_diff == 0.0, f"Encoder changed in Stage 1: {s1_diff}"

    # Stage 2: encoder unfrozen
    opt2 = build_s2_opt(tmp, enc_lr=3e-5, mlp_lr=1e-4, wd=1e-4)
    tmp.train()
    torch.cuda.synchronize()
    t0 = time.time()
    opt2.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        loss2 = crit(tmp(x), y)
    assert torch.isfinite(loss2)
    scaler.scale(loss2).backward()
    scaler.unscale_(opt2)
    enc_grads = [float(p.grad.detach().norm().item()) for p in tmp.encoder.parameters() if p.grad is not None]
    assert len(enc_grads) > 0 and max(enc_grads) > 0.0 and all(np.isfinite(g) for g in enc_grads)
    gn2 = float(nn.utils.clip_grad_norm_(tmp.parameters(), 1.0).item())
    scaler.step(opt2)
    scaler.update()
    torch.cuda.synchronize()
    dt = time.time() - t0
    s2_diff = max_encoder_diff_vs_ref(tmp, m1_ref)
    assert s2_diff > 0.0

    info = {
        "model_device": "cuda:0",
        "s1_loss": round(float(loss1.item()), 6),
        "s1_encoder_max_diff": s1_diff,
        "s2_loss": round(float(loss2.item()), 6),
        "s2_grad_norm": round(gn2, 6),
        "s2_encoder_max_diff": round(s2_diff, 8),
        "s2_step_sec": round(dt, 4),
        "status": "PASSED",
    }
    print(f"  OK  Smoke test PASSED: s1_loss={info['s1_loss']} (enc_diff={s1_diff}), s2_loss={info['s2_loss']} (enc_diff={info['s2_encoder_max_diff']})", flush=True)
    del tmp, opt1, opt2, scaler, x, y
    torch.cuda.empty_cache()
    return info


@torch.no_grad()
def evaluate_index_mlp(model: nn.Module, loader, criterion: nn.Module, device: torch.device, use_amp: bool):
    model.eval()
    tot_loss = 0.0
    tot_n = 0
    ps, ys, sids, subs = [], [], [], []
    for batch in loader:
        x = batch["waveform"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        bs = int(y.shape[0])
        tot_loss += float(loss.item()) * bs
        tot_n += bs
        ps.append(torch.sigmoid(logits).detach().float().cpu().numpy())
        ys.append(y.detach().float().cpu().numpy())
        sids.extend(batch["study_id"])
        subs.extend(batch["subject_id"])
    return tot_loss / max(tot_n, 1), np.concatenate(ys), np.concatenate(ps), sids, subs


def paired_bootstrap_compare(
    name_a: str,
    npz_a_path: str,
    name_b: str,
    npz_b_path: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Compute paired patient-level bootstrap for (B - A) on exact aligned Validation samples."""
    if not (os.path.isfile(npz_a_path) and os.path.isfile(npz_b_path)):
        print(f"[BOOTSTRAP] Missing npz for {name_b} vs {name_a}", flush=True)
        return None
    da = np.load(npz_a_path, allow_pickle=True)
    db = np.load(npz_b_path, allow_pickle=True)

    subs_a = [str(x) for x in da["subject_ids"].tolist()]
    subs_b = [str(x) for x in db["subject_ids"].tolist()]
    assert set(subs_a) == set(subs_b), f"Subject mismatch between {name_a} and {name_b}!"

    map_a = {s: (float(y), float(p), str(sid)) for s, y, p, sid in zip(subs_a, da["y_true"], da["y_prob"], da["study_ids"])}
    y_all, pa_all, pb_all = [], [], []
    nhist = db["n_history"].astype(np.int64) if "n_history" in db.files else (da["n_history"].astype(np.int64) if "n_history" in da.files else None)
    for s, yb, pb, sidb in zip(subs_b, db["y_true"], db["y_prob"], db["study_ids"]):
        ya, pa, sida = map_a[s]
        assert int(round(ya)) == int(round(float(yb))) and sida == str(sidb)
        y_all.append(float(yb))
        pa_all.append(pa)
        pb_all.append(float(pb))
    y_all = np.array(y_all, dtype=np.float64)
    pa_all = np.array(pa_all, dtype=np.float64)
    pb_all = np.array(pb_all, dtype=np.float64)

    def run_mask(mask: np.ndarray, s_seed: int):
        yt, pa, pb = y_all[mask], pa_all[mask], pb_all[mask]
        ap_a, ap_b = float(average_precision_score(yt, pa)), float(average_precision_score(yt, pb))
        au_a, au_b = float(roc_auc_score(yt, pa)), float(roc_auc_score(yt, pb))
        rng = np.random.default_rng(s_seed)
        n = len(yt)
        dap, dau = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = yt[idx]
            if yb.min() == yb.max():
                continue
            dap.append(float(average_precision_score(yb, pb[idx]) - average_precision_score(yb, pa[idx])))
            dau.append(float(roc_auc_score(yb, pb[idx]) - roc_auc_score(yb, pa[idx])))
        dap_a, dau_a = np.array(dap), np.array(dau)
        return {
            "n_samples": int(n),
            "n_pos": int(yt.sum()),
            "n_bootstrap": int(len(dap_a)),
            f"{name_a}_auprc": round(ap_a, 6),
            f"{name_b}_auprc": round(ap_b, 6),
            "delta_auprc": round(ap_b - ap_a, 6),
            "delta_auprc_ci95": [round(float(np.percentile(dap_a, 2.5)), 6), round(float(np.percentile(dap_a, 97.5)), 6)],
            "delta_auprc_p_gt_0": round(float((dap_a > 0).mean()), 4),
            f"{name_a}_auroc": round(au_a, 6),
            f"{name_b}_auroc": round(au_b, 6),
            "delta_auroc": round(au_b - au_a, 6),
            "delta_auroc_ci95": [round(float(np.percentile(dau_a, 2.5)), 6), round(float(np.percentile(dau_a, 97.5)), 6)],
            "delta_auroc_p_gt_0": round(float((dau_a > 0).mean()), 4),
        }

    out = {"comparison": f"{name_b} - {name_a}", "overall": run_mask(np.ones(len(y_all), dtype=bool), seed)}
    if nhist is not None:
        out["history_ge1"] = run_mask(nhist >= 1, seed + 1)
        out["history_0"] = run_mask(nhist == 0, seed + 2)
    ov = out["overall"]
    print(
        f"[BOOTSTRAP {name_b} - {name_a} ({ov['n_bootstrap']}x)] "
        f"ΔAUPRC={ov['delta_auprc']:+.4f} {ov['delta_auprc_ci95']} (P>0={ov['delta_auprc_p_gt_0']*100:.1f}%) | "
        f"ΔAUROC={ov['delta_auroc']:+.4f} {ov['delta_auroc_ci95']} (P>0={ov['delta_auroc_p_gt_0']*100:.1f}%)",
        flush=True,
    )
    if "history_ge1" in out:
        h1 = out["history_ge1"]
        print(
            f"   [History>=1, N={h1['n_samples']}] "
            f"ΔAUPRC={h1['delta_auprc']:+.4f} {h1['delta_auprc_ci95']} (P>0={h1['delta_auprc_p_gt_0']*100:.1f}%) | "
            f"ΔAUROC={h1['delta_auroc']:+.4f} {h1['delta_auroc_ci95']} (P>0={h1['delta_auroc_p_gt_0']*100:.1f}%)",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2 C5 Cohort B M1-MLP Control on NVIDIA CUDA GPU.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/v2_c5_cohort_b_m1_mlp_control.yaml"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--frozen-cohort-dir", default=None)
    parser.add_argument("--m1-ckpt", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--verify-m1-load-only", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = os.path.abspath(args.data_dir or cfg["data"]["data_dir"])
    frozen_cohort_dir = args.frozen_cohort_dir or cfg["data"].get("frozen_cohort_dir")
    m1_ckpt = os.path.abspath(args.m1_ckpt or cfg["model"]["init_encoder_from_m1_ckpt"])
    expected_ep = int(cfg["model"].get("expected_m1_best_epoch", 5))
    exp_root = os.path.abspath(args.exp_root or cfg["output"]["experiments_root"])
    exp_name = cfg["experiment"]["name"]
    seed = int(cfg["experiment"]["seed"])

    cfg["data"]["data_dir"] = data_dir
    cfg["model"]["init_encoder_from_m1_ckpt"] = m1_ckpt
    cfg["output"]["experiments_root"] = exp_root

    if args.verify_m1_load_only:
        seed_everything(seed)
        m = build_index_mlp_model(cfg["model"])
        info, _ = load_and_verify_m1_encoder(m, m1_ckpt, expected_epoch=expected_ep)
        print("[VERIFY-M1-LOAD-ONLY] PASSED:", json.dumps(info, indent=2), flush=True)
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
    train_loader, val_loader = build_v2_dev_dataloaders(
        data_dir=data_dir,
        cohort_flag="in_cohort_B",
        batch_size=int(dl_cfg["batch_size"]),
        eval_batch_size=int(dl_cfg["eval_batch_size"]),
        num_workers=int(dl_cfg["num_workers"]),
        pin_memory=True,
        normalize="none",
        seed=seed,
        in_memory=bool(dl_cfg.get("in_memory", True)),
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
    )

    ver_summary = verify_index_only_integrity(data_dir, train_loader, val_loader, frozen_cohort_dir)
    use_amp = bool(cfg["training"].get("use_amp", True))
    smoke_info = run_smoke_test(cfg["model"], m1_ckpt, expected_ep, train_loader, device, use_amp=use_amp)

    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats(device)
    model = build_index_mlp_model(cfg["model"])
    m1_load_info, m1_ref = load_and_verify_m1_encoder(model, m1_ckpt, expected_epoch=expected_ep)
    model = model.to(device)
    assert next(model.parameters()).device == torch.device("cuda:0")

    exp_dir = init_experiment_dir(
        experiments_root=exp_root,
        experiment_name=exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version=cfg["data"]["dataset_version"],
        seed=seed,
        extra_metadata={"cuda_env": cuda_info, "m1_encoder_init": m1_load_info, "dataset_verification": ver_summary, "smoke_test": smoke_info},
        preserve_existing=True,
    )
    _atomic_write_json({"cuda_env": cuda_info, "m1_encoder_init": m1_load_info, "integrity": ver_summary, "smoke_test": smoke_info}, os.path.join(exp_dir, "integrity_and_smoke_report.json"))

    tr_cfg = cfg["training"]
    epochs = int(tr_cfg["epochs"])
    s1_epochs = int(tr_cfg["stage1_epochs"])
    s1_lr = float(tr_cfg["stage1_lr"])
    s2_enc_lr = float(tr_cfg["stage2_encoder_lr"])
    s2_mlp_lr = float(tr_cfg["stage2_mlp_lr"])
    wd = float(tr_cfg["weight_decay"])
    max_grad_norm = float(tr_cfg["max_grad_norm"])
    patience = int(tr_cfg["early_stopping_patience"])

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer = build_s1_opt(model, lr=s1_lr, wd=wd)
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
    stage_ver: Dict[str, Any] = {}

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        if epoch == s1_epochs + 1 and cur_stage == 1:
            s1_end_diff = max_encoder_diff_vs_ref(model, m1_ref)
            assert s1_end_diff == 0.0, f"Encoder drifted during Stage 1: {s1_end_diff}"
            stage_ver["end_of_stage1_encoder_diff_vs_m1"] = s1_end_diff
            print(f"[STAGE 1 VERIFIED] End of Ep {s1_epochs}: encoder max_abs_diff vs M1 = {s1_end_diff}", flush=True)

            cur_stage = 2
            optimizer = build_s2_opt(model, enc_lr=s2_enc_lr, mlp_lr=s2_mlp_lr, wd=wd)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs - s1_epochs, 1), eta_min=s2_enc_lr * 0.1)
            print(f"--- Entering Stage 2 at Epoch {epoch}: encoder unfrozen (enc_lr={s2_enc_lr:.1e}, mlp_lr={s2_mlp_lr:.1e}) ---", flush=True)

        t_ep = time.time()
        model.train()
        if cur_stage == 1:
            model.encoder.eval()
            enc_lr_now, fus_lr_now = 0.0, float(optimizer.param_groups[0]["lr"])
        else:
            enc_lr_now, fus_lr_now = float(optimizer.param_groups[0]["lr"]), float(optimizer.param_groups[1]["lr"])

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tr_loss_sum, tr_n = 0.0, 0
        for batch in train_loader:
            x = batch["waveform"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            bs = int(y.shape[0])
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        if epoch == s1_epochs + 1:
            s2_diff = max_encoder_diff_vs_ref(model, m1_ref)
            assert s2_diff > 0.0
            stage_ver["first_stage2_epoch_encoder_diff_vs_m1"] = round(s2_diff, 8)
            print(f"[STAGE 2 VERIFIED] End of Ep {epoch}: encoder updated (max_abs_diff={s2_diff:.6f})", flush=True)

        if scheduler is not None:
            scheduler.step()
        train_loss = tr_loss_sum / max(tr_n, 1)

        val_loss, y_val, p_val, val_sids, val_subs = evaluate_index_mlp(model, val_loader, criterion, device, use_amp=use_amp)
        val_thresholds = select_validation_thresholds(y_val, p_val)
        val_metrics = compute_binary_metrics(y_val, p_val, locked_thresholds=val_thresholds)
        ep_sec = time.time() - t_ep

        auprc, auroc = float(val_metrics["auprc"]), float(val_metrics["auroc"])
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
            f"Epoch {epoch:02d}/{epochs:02d} [S{cur_stage}] | enc_lr={enc_lr_now:.1e} mlp_lr={fus_lr_now:.1e} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | AUPRC={auprc:.4f} | AUROC={auroc:.4f} | {ep_sec:.1f}s{tag}",
            flush=True,
        )

        if improved:
            best_auprc, best_epoch, epochs_no_improve = auprc, epoch, 0
            best_val_summary = {
                "best_epoch": epoch,
                "best_stage": cur_stage,
                "primary_selection_metric": "val_auprc",
                "best_score": auprc,
                "best_val_auprc": auprc,
                "val_loss": round(val_loss, 6),
                "locked_thresholds": val_thresholds,
                "metrics": val_metrics,
            }
            _atomic_torch_save(
                {"checkpoint_type": "best_model", "epoch": epoch, "stage": cur_stage, "model_state_dict": model.state_dict(), "config": cfg, "validation_summary": best_val_summary},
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

    total_sec = round(time.time() - t0, 2)
    peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    _atomic_torch_save({"checkpoint_type": "final_model", "epoch": len(history), "model_state_dict": model.state_dict(), "config": cfg}, os.path.join(exp_dir, FINAL_CKPT_NAME))
    _atomic_write_json(
        {"status": "completed", "completed_at_utc": datetime.now(timezone.utc).isoformat(), "final_epoch": len(history), "planned_epochs": epochs, "stop_reason": stop_reason, "best_epoch": best_epoch, "best_stage": best_val_summary.get("best_stage"), "best_val_auprc": best_auprc, "best_val_auroc": float(best_val_summary["metrics"]["auroc"])},
        os.path.join(exp_dir, COMPLETION_MARKER_NAME),
    )

    # 2,000x Paired Bootstrap: (1) M1-MLP Control vs M1; (2) M4-R1 vs M1-MLP Control
    cur_npz = os.path.join(exp_dir, "best_val_predictions.npz")
    m1_npz = os.path.join(cfg["evaluation"]["m1_exp_dir"], "best_val_predictions.npz")
    m4_r1_npz = os.path.join(cfg["evaluation"]["m4_r1_exp_dir"], "best_val_predictions.npz")
    n_boot = int(cfg["evaluation"].get("bootstrap_n", 2000))
    b_seed = int(cfg["evaluation"].get("bootstrap_seed", 42))

    boot_mlp_vs_m1 = paired_bootstrap_compare("M1", m1_npz, "M1_MLP_Control", cur_npz, n_boot=n_boot, seed=b_seed)
    boot_m4r1_vs_mlp = paired_bootstrap_compare("M1_MLP_Control", cur_npz, "M4_R1", m4_r1_npz, n_boot=n_boot, seed=b_seed)
    boot_all = {"m1_mlp_vs_m1": boot_mlp_vs_m1, "m4_r1_vs_m1_mlp": boot_m4r1_vs_mlp}
    _atomic_write_json(boot_all, os.path.join(exp_dir, "paired_bootstrap_comparisons.json"))

    runtime_diag = {
        "cuda_env": cuda_info,
        "m1_encoder_init": m1_load_info,
        "stage_verification": stage_ver,
        "total_training_time_sec": total_sec,
        "peak_gpu_memory_mb": peak_mem_mb,
        "best_epoch": best_epoch,
        "best_stage": best_val_summary.get("best_stage"),
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "val_metrics": best_val_summary["metrics"],
        "paired_bootstrap": boot_all,
    }
    _atomic_write_json(runtime_diag, os.path.join(exp_dir, "runtime_diagnostics.json"))
    print(
        f"=== COMPLETED {exp_name} in {total_sec:.1f}s | GPU={cuda_info['gpu_name']} | "
        f"peak_vram={peak_mem_mb:.1f} MB | best_ep={best_epoch} [S{best_val_summary.get('best_stage')}] | "
        f"AUPRC={best_val_summary['metrics']['auprc']:.4f} | AUROC={best_val_summary['metrics']['auroc']:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
