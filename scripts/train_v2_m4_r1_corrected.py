#!/usr/bin/env python3
"""
Train & Evaluate v2 C5 Cohort B — M4-R1 Corrected Historical ECG Cross-Attention.

Critical Correction over M4:
  - Initializes `model.encoder` (1D ResNet-18) from Cohort B M1 `best_model.pt` (Best Epoch 5),
    with strict=True key match and bit-for-bit parameter/buffer equality verification.
  - Initializes `time_mlp`, `cross_attn`, and `classifier` randomly (seed 42).
  - Verifies Stage 1 keeps encoder parameters & BN buffers bit-for-bit identical to M1,
    and Stage 2 unfreezes encoder with finite non-zero gradients and verified weight updates.
  - Runs 2,000x paired patient-level bootstrap for M4-R1 vs M1 and M4-R1 vs previous M4.

HARD RUNTIME POLICY:
  - Full training MUST run on NVIDIA CUDA GPU (Google Colab). Refuses CPU/MPS fallback.
  - Strictly Validation only; never loads or infers on held-out Test.
"""

from __future__ import annotations

import argparse
import copy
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
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.experiment_utils import init_experiment_dir
from scripts.train_v2_m4_cross_attention import (
    check_and_require_cuda,
    compute_history_stratified_metrics,
    evaluate_m4,
    seed_everything,
    verify_m4_integrity,
)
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


def load_and_verify_m1_encoder(
    model: nn.Module,
    m1_ckpt_path: str,
    expected_epoch: int = 5,
) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """Load M1 encoder weights and verify bit-for-bit equality against M1 checkpoint."""
    m1_ckpt_path = os.path.abspath(m1_ckpt_path)
    load_info = model.load_baseline_encoder_weights(m1_ckpt_path)
    if expected_epoch is not None and int(load_info["checkpoint_epoch"]) != int(expected_epoch):
        raise RuntimeError(
            f"Expected M1 best checkpoint epoch={expected_epoch}, got {load_info['checkpoint_epoch']}!"
        )

    # Independent bit-for-bit verification of EVERY encoder tensor (params + BN buffers)
    ckpt = torch.load(m1_ckpt_path, map_location="cpu", weights_only=False)
    m1_enc_state = {k: v.detach().cpu().clone() for k, v in ckpt["model_state_dict"].items() if not k.startswith("head.")}
    cur_enc_state = {k: v.detach().cpu() for k, v in model.encoder.state_dict().items()}
    assert set(m1_enc_state.keys()) == set(cur_enc_state.keys()), "Encoder state_dict key mismatch!"

    n_exact = 0
    for k in m1_enc_state:
        assert torch.equal(m1_enc_state[k], cur_enc_state[k]), f"Bit-for-bit mismatch on encoder tensor '{k}'!"
        n_exact += 1

    load_info["bit_for_bit_verified_tensors"] = n_exact
    load_info["bit_for_bit_equal_to_m1"] = True
    print(
        f"[M1 INIT] Loaded & bit-for-bit verified {n_exact} encoder tensors from {m1_ckpt_path} "
        f"(epoch={load_info['checkpoint_epoch']}, sha256={load_info['checkpoint_sha256'][:12]}...)",
        flush=True,
    )
    return load_info, m1_enc_state


def max_encoder_diff_vs_ref(model: nn.Module, ref_enc_state: Dict[str, torch.Tensor]) -> float:
    max_diff = 0.0
    for k, v in model.encoder.state_dict().items():
        if v.is_floating_point():
            d = float((v.detach().cpu() - ref_enc_state[k]).abs().max().item())
            if d > max_diff:
                max_diff = d
    return max_diff


def run_m4_r1_cuda_smoke_test(
    model_cfg: Dict[str, Any],
    m1_ckpt_path: str,
    expected_m1_epoch: int,
    train_loader,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Any]:
    """Verify M1 load, Stage 1 zero encoder change, Stage 2 non-zero encoder grads & weight update on cuda:0."""
    print(f"[SMOKE TEST] Running M4-R1 Stage 1 & Stage 2 verification on {device} (AMP={use_amp}) ...", flush=True)
    tmp_model = build_historical_model(model_cfg)
    _, m1_ref = load_and_verify_m1_encoder(tmp_model, m1_ckpt_path, expected_epoch=expected_m1_epoch)
    tmp_model = tmp_model.to(device)
    assert next(tmp_model.parameters()).device == torch.device("cuda:0")

    batch = next(iter(train_loader))
    ix = batch["index_waveform"].to(device, non_blocking=True)
    hx = batch["hist_waveforms"].to(device, non_blocking=True)
    hd = batch["hist_days"].to(device, non_blocking=True)
    hm = (batch["hist_mask"] > 0.5).to(device, non_blocking=True)
    y = batch["label"].to(device, non_blocking=True)

    crit = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Stage 1 step: encoder MUST remain bit-for-bit identical (params + BN running stats)
    opt_s1 = build_stage1_optimizer(tmp_model, stage1_lr=3e-4, weight_decay=1e-4)
    tmp_model.train()
    tmp_model.encoder.eval()
    opt_s1.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        loss_s1 = crit(tmp_model(ix, hx, hd, hm), y)
    assert torch.isfinite(loss_s1)
    scaler.scale(loss_s1).backward()
    assert all(p.grad is None for p in tmp_model.encoder.parameters()), "Frozen encoder got grads in Stage 1!"
    scaler.unscale_(opt_s1)
    nn.utils.clip_grad_norm_(tmp_model.parameters(), 1.0)
    scaler.step(opt_s1)
    scaler.update()
    s1_enc_diff = max_encoder_diff_vs_ref(tmp_model, m1_ref)
    assert s1_enc_diff == 0.0, f"Encoder changed during Stage 1! max_diff={s1_enc_diff}"

    # Stage 2 step: encoder MUST receive finite non-zero gradients and update weights
    opt_s2 = build_stage2_optimizer(tmp_model, encoder_lr=3e-5, fusion_lr=1e-4, weight_decay=1e-4)
    tmp_model.train()
    torch.cuda.synchronize()
    t0 = time.time()
    opt_s2.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        loss_s2 = crit(tmp_model(ix, hx, hd, hm), y)
    assert torch.isfinite(loss_s2)
    scaler.scale(loss_s2).backward()
    scaler.unscale_(opt_s2)
    enc_grads = [float(p.grad.detach().norm().item()) for p in tmp_model.encoder.parameters() if p.grad is not None]
    assert len(enc_grads) > 0 and all(np.isfinite(g) for g in enc_grads) and max(enc_grads) > 0.0
    grad_norm_s2 = float(nn.utils.clip_grad_norm_(tmp_model.parameters(), 1.0).item())
    scaler.step(opt_s2)
    scaler.update()
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    s2_enc_diff = max_encoder_diff_vs_ref(tmp_model, m1_ref)
    assert s2_enc_diff > 0.0, "Encoder weights did not update in Stage 2!"

    info = {
        "model_device": "cuda:0",
        "s1_loss": round(float(loss_s1.item()), 6),
        "s1_encoder_max_diff_vs_m1": s1_enc_diff,
        "s2_loss": round(float(loss_s2.item()), 6),
        "s2_grad_norm_pre_clip": round(grad_norm_s2, 6),
        "s2_encoder_max_diff_vs_m1": round(s2_enc_diff, 8),
        "s2_step_time_sec": round(elapsed, 4),
        "status": "PASSED",
    }
    print(
        f"  OK  M4-R1 Smoke test PASSED: s1_loss={info['s1_loss']} (enc_diff={s1_enc_diff}), "
        f"s2_loss={info['s2_loss']} (enc_diff={info['s2_encoder_max_diff_vs_m1']}, grad={info['s2_grad_norm_pre_clip']})",
        flush=True,
    )
    del tmp_model, opt_s1, opt_s2, scaler, ix, hx, hd, hm, y
    torch.cuda.empty_cache()
    return info


def run_paired_bootstrap(
    cur_y: np.ndarray,
    cur_p: np.ndarray,
    cur_subs: List[str],
    cur_sids: List[str],
    cur_nhist: np.ndarray,
    ref_npz_path: str,
    ref_label: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    if not ref_npz_path or not os.path.isfile(ref_npz_path):
        print(f"[BOOTSTRAP] Reference predictions not found for {ref_label}: {ref_npz_path}", flush=True)
        return None

    ref = np.load(ref_npz_path, allow_pickle=True)
    r_y = ref["y_true"].astype(np.float64)
    r_p = ref["y_prob"].astype(np.float64)
    r_subs = [str(x) for x in ref["subject_ids"].tolist()]
    r_sids = [str(x) for x in ref["study_ids"].tolist()]
    rmap = {sub: (y, p, sid) for sub, y, p, sid in zip(r_subs, r_y, r_p, r_sids)}
    assert set(cur_subs) == set(r_subs), f"Validation subject set mismatch vs {ref_label}!"

    p_ref = []
    for sub, yc, sidc in zip(cur_subs, cur_y, cur_sids):
        yr, pr, sidr = rmap[sub]
        assert int(round(yr)) == int(round(float(yc))) and sidr == sidc
        p_ref.append(pr)

    y_all = np.asarray(cur_y, dtype=np.float64)
    p1_all = np.asarray(p_ref, dtype=np.float64)
    p2_all = np.asarray(cur_p, dtype=np.float64)

    def boot_subset(mask: np.ndarray, sub_seed: int) -> Dict[str, Any]:
        yt, p1, p2 = y_all[mask], p1_all[mask], p2_all[mask]
        ap1, ap2 = float(average_precision_score(yt, p1)), float(average_precision_score(yt, p2))
        au1, au2 = float(roc_auc_score(yt, p1)), float(roc_auc_score(yt, p2))
        rng = np.random.default_rng(sub_seed)
        n = len(yt)
        dap, dau = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = yt[idx]
            if yb.min() == yb.max():
                continue
            dap.append(float(average_precision_score(yb, p2[idx]) - average_precision_score(yb, p1[idx])))
            dau.append(float(roc_auc_score(yb, p2[idx]) - roc_auc_score(yb, p1[idx])))
        dap_a, dau_a = np.array(dap), np.array(dau)
        return {
            "n_samples": int(n),
            "n_pos": int(yt.sum()),
            "n_bootstrap": int(len(dap_a)),
            "ref_auprc": round(ap1, 6),
            "m4_r1_auprc": round(ap2, 6),
            "delta_auprc": round(ap2 - ap1, 6),
            "delta_auprc_ci95": [round(float(np.percentile(dap_a, 2.5)), 6), round(float(np.percentile(dap_a, 97.5)), 6)],
            "delta_auprc_p_gt_0": round(float((dap_a > 0).mean()), 4),
            "ref_auroc": round(au1, 6),
            "m4_r1_auroc": round(au2, 6),
            "delta_auroc": round(au2 - au1, 6),
            "delta_auroc_ci95": [round(float(np.percentile(dau_a, 2.5)), 6), round(float(np.percentile(dau_a, 97.5)), 6)],
            "delta_auroc_p_gt_0": round(float((dau_a > 0).mean()), 4),
        }

    overall = boot_subset(np.ones(len(y_all), dtype=bool), seed)
    hist_ge1 = boot_subset(cur_nhist >= 1, seed + 1)
    hist_0 = boot_subset(cur_nhist == 0, seed + 2)
    print(
        f"[BOOTSTRAP M4-R1 vs {ref_label} (2000x)] "
        f"Overall: ΔAUPRC={overall['delta_auprc']:+.4f} {overall['delta_auprc_ci95']} (P>0={overall['delta_auprc_p_gt_0']*100:.1f}%), "
        f"ΔAUROC={overall['delta_auroc']:+.4f} {overall['delta_auroc_ci95']} (P>0={overall['delta_auroc_p_gt_0']*100:.1f}%) | "
        f"Hist>=1: ΔAUPRC={hist_ge1['delta_auprc']:+.4f} {hist_ge1['delta_auprc_ci95']}, "
        f"ΔAUROC={hist_ge1['delta_auroc']:+.4f} {hist_ge1['delta_auroc_ci95']}",
        flush=True,
    )
    return {"reference": ref_label, "overall": overall, "history_ge1": hist_ge1, "history_0": hist_0}


def build_five_way_comparison(m4_r1_val_summary: Dict[str, Any], eval_cfg: Dict[str, Any]) -> Dict[str, Any]:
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
            "auprc": m.get("auprc"),
            "auroc": m.get("auroc"),
            "brier_score": m.get("brier_score"),
            "ece_10bin": m.get("ece_10bin"),
            "youden": m.get("operating_points", {}).get("val_youden_j"),
            "spec_90": m.get("operating_points", {}).get("val_spec_90"),
        }

    m = m4_r1_val_summary["metrics"]
    comp = {
        "M1_index_only": load_one("M1 (Index-only ResNet-18)", eval_cfg.get("m1_exp_dir")),
        "M2_index_count": load_one("M2 (Index + Count MLP)", eval_cfg.get("m2_exp_dir")),
        "M3_naive_concat": load_one("M3 (Naive Concat 2048-d)", eval_cfg.get("m3_exp_dir")),
        "M4_scratch": load_one("M4 (Cross-Attn Scratch)", eval_cfg.get("m4_prev_exp_dir")),
        "M4_R1_m1_init": {
            "model": "M4-R1 (Cross-Attn M1-Init)",
            "best_epoch": m4_r1_val_summary["best_epoch"],
            "auprc": m["auprc"],
            "auroc": m["auroc"],
            "brier_score": m["brier_score"],
            "ece_10bin": m["ece_10bin"],
            "youden": m["operating_points"]["val_youden_j"],
            "spec_90": m["operating_points"]["val_spec_90"],
        },
    }
    print("\n=== Five-Way Descriptive Validation Comparison (Cohort B, N=1,799) ===", flush=True)
    for k, v in comp.items():
        if v is None:
            print(f"  {k:18s}: (not available)", flush=True)
        else:
            print(
                f"  {k:18s}: Ep={v['best_epoch']} | AUPRC={v['auprc']:.4f} | AUROC={v['auroc']:.4f} | "
                f"Brier={v['brier_score']:.4f} | ECE={v['ece_10bin']:.4f}",
                flush=True,
            )
    return comp


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2 C5 Cohort B M4-R1 (M1-initialized Cross-Attention) on NVIDIA CUDA GPU.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/v2_c5_cohort_b_m4_r1_corrected.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--hist-data-dir", default=None)
    parser.add_argument("--frozen-cohort-dir", default=None)
    parser.add_argument("--m1-ckpt", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--verify-m1-load-only", action="store_true", help="Verify M1 encoder loading locally without training.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    index_data_dir = os.path.abspath(args.index_data_dir or cfg["data"]["index_data_dir"])
    hist_data_dir = os.path.abspath(args.hist_data_dir or cfg["data"]["hist_data_dir"])
    frozen_cohort_dir = args.frozen_cohort_dir or cfg["data"].get("frozen_cohort_dir")
    m1_ckpt_path = os.path.abspath(args.m1_ckpt or cfg["model"]["init_encoder_from_m1_ckpt"])
    expected_m1_ep = int(cfg["model"].get("expected_m1_best_epoch", 5))
    exp_root = os.path.abspath(args.exp_root or cfg["output"]["experiments_root"])
    exp_name = cfg["experiment"]["name"]
    seed = int(cfg["experiment"]["seed"])

    cfg["data"]["index_data_dir"] = index_data_dir
    cfg["data"]["hist_data_dir"] = hist_data_dir
    cfg["model"]["init_encoder_from_m1_ckpt"] = m1_ckpt_path
    cfg["output"]["experiments_root"] = exp_root

    if args.verify_m1_load_only:
        seed_everything(seed)
        m = build_historical_model(cfg["model"])
        info, _ = load_and_verify_m1_encoder(m, m1_ckpt_path, expected_epoch=expected_m1_ep)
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
    in_mem = bool(dl_cfg.get("in_memory", False))
    print(f"[DATA] Building Cohort B M4-R1 DataLoaders (in_memory={in_mem}, workers={dl_cfg['num_workers']}) ...", flush=True)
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
    smoke_info = run_m4_r1_cuda_smoke_test(cfg["model"], m1_ckpt_path, expected_m1_ep, train_loader, device, use_amp=use_amp)

    # Re-seed cleanly and build final M4-R1 model with verified M1 encoder weights
    seed_everything(seed)
    torch.cuda.reset_peak_memory_stats(device)
    model = build_historical_model(cfg["model"])
    m1_load_info, m1_ref_state = load_and_verify_m1_encoder(model, m1_ckpt_path, expected_epoch=expected_m1_ep)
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
    _atomic_write_json(
        {"cuda_env": cuda_info, "m1_encoder_init": m1_load_info, "integrity": ver_summary, "smoke_test": smoke_info},
        os.path.join(exp_dir, "integrity_and_smoke_report.json"),
    )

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
    stage_verification: Dict[str, Any] = {}

    t_train_start = time.time()
    for epoch in range(1, epochs + 1):
        if epoch == s1_epochs + 1 and cur_stage == 1:
            # Verify encoder remained bit-for-bit identical through ALL of Stage 1
            s1_end_diff = max_encoder_diff_vs_ref(model, m1_ref_state)
            assert s1_end_diff == 0.0, f"Encoder drifted during Stage 1! max_diff={s1_end_diff}"
            stage_verification["end_of_stage1_encoder_diff_vs_m1"] = s1_end_diff
            print(f"[STAGE 1 VERIFIED] End of Ep {s1_epochs}: encoder max_abs_diff vs M1 = {s1_end_diff} (bit-for-bit unchanged)", flush=True)

            cur_stage = 2
            optimizer = build_stage2_optimizer(model, encoder_lr=s2_enc_lr, fusion_lr=s2_fus_lr, weight_decay=wd)
            s2_len = max(epochs - s1_epochs, 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=s2_len, eta_min=s2_enc_lr * 0.1)
            print(f"--- Entering Stage 2 at Epoch {epoch}: encoder unfrozen (enc_lr={s2_enc_lr:.1e}, fusion_lr={s2_fus_lr:.1e}) ---", flush=True)

        t_ep = time.time()
        model.train()
        if cur_stage == 1:
            model.encoder.eval()
            enc_lr_now = 0.0
            fus_lr_now = float(optimizer.param_groups[0]["lr"])
        else:
            enc_lr_now = float(optimizer.param_groups[0]["lr"])
            fus_lr_now = float(optimizer.param_groups[1]["lr"])

        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tr_loss_sum = 0.0
        tr_n = 0

        for batch in train_loader:
            ix = batch["index_waveform"].to(device, non_blocking=True)
            hx = batch["hist_waveforms"].to(device, non_blocking=True)
            hd = batch["hist_days"].to(device, non_blocking=True)
            hm = (batch["hist_mask"] > 0.5).to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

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

        if epoch == s1_epochs + 1:
            s2_ep1_diff = max_encoder_diff_vs_ref(model, m1_ref_state)
            assert s2_ep1_diff > 0.0, "Encoder failed to update during first Stage 2 epoch!"
            stage_verification["first_stage2_epoch_encoder_diff_vs_m1"] = round(s2_ep1_diff, 8)
            print(f"[STAGE 2 VERIFIED] End of Ep {epoch}: encoder updated (max_abs_diff vs M1 = {s2_ep1_diff:.6f})", flush=True)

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
                    "m1_encoder_init": m1_load_info,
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
            "best_stage": best_val_summary.get("best_stage"),
            "best_val_auprc": best_auprc,
            "best_val_auroc": float(best_val_summary["metrics"]["auroc"]),
        },
        os.path.join(exp_dir, COMPLETION_MARKER_NAME),
    )

    # 2,000x Paired Bootstrap: M4-R1 vs M1 and M4-R1 vs previous M4
    best_npz = np.load(os.path.join(exp_dir, "best_val_predictions.npz"), allow_pickle=True)
    n_boot = int(cfg["evaluation"].get("bootstrap_n", 2000))
    b_seed = int(cfg["evaluation"].get("bootstrap_seed", 42))

    boot_vs_m1 = run_paired_bootstrap(
        best_npz["y_true"], best_npz["y_prob"],
        [str(x) for x in best_npz["subject_ids"].tolist()],
        [str(x) for x in best_npz["study_ids"].tolist()],
        best_npz["n_history"],
        os.path.join(cfg["evaluation"]["m1_exp_dir"], "best_val_predictions.npz"),
        "M1", n_boot=n_boot, seed=b_seed,
    )
    boot_vs_m4 = run_paired_bootstrap(
        best_npz["y_true"], best_npz["y_prob"],
        [str(x) for x in best_npz["subject_ids"].tolist()],
        [str(x) for x in best_npz["study_ids"].tolist()],
        best_npz["n_history"],
        os.path.join(cfg["evaluation"]["m4_prev_exp_dir"], "best_val_predictions.npz"),
        "M4_scratch", n_boot=n_boot, seed=b_seed,
    )
    boot_all = {"m4_r1_vs_m1": boot_vs_m1, "m4_r1_vs_m4_scratch": boot_vs_m4}
    _atomic_write_json(boot_all, os.path.join(exp_dir, "paired_bootstrap_comparisons.json"))

    comp = build_five_way_comparison(best_val_summary, cfg["evaluation"])
    _atomic_write_json(comp, os.path.join(exp_dir, "five_way_descriptive_comparison.json"))

    print("\n=== M4-R1 Stratified Validation Metrics by History Count ===", flush=True)
    for k, v in best_val_summary["stratified_by_history"].items():
        print(f"  {k:12s}: N={v['n_total']:4d} (pos={v['n_pos']:3d}, prev={v['prevalence_pct']:5.2f}%) | AUPRC={v['auprc']:.4f} | AUROC={v['auroc']:.4f}", flush=True)

    runtime_diag = {
        "cuda_env": cuda_info,
        "m1_encoder_init": m1_load_info,
        "stage_verification": stage_verification,
        "total_training_time_sec": total_train_sec,
        "peak_gpu_memory_mb": peak_mem_mb,
        "best_epoch": best_epoch,
        "best_stage": best_val_summary.get("best_stage"),
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "val_metrics": best_val_summary["metrics"],
        "stratified_by_history": best_val_summary["stratified_by_history"],
        "paired_bootstrap": boot_all,
        "five_way_comparison": comp,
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
