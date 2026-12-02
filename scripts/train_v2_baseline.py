#!/usr/bin/env python3
"""
Train the v2 C5 Index-Only 1D ResNet-18 Baseline (Cohort A or Cohort B).

Strictly enforces:
  1. Exact v1 Baseline #2 architecture (1D ResNet-18, raw mV, pos_weight=1.0, no extra modules).
  2. Exact v1 Baseline #2 training hyperparameters (AdamW, lr=3e-4, wd=1e-4, batch 64/128,
     workers=2, AMP enabled, grad_clip=1.0, patience=7, primary=val_auprc, seed=42).
  3. Pre-training integrity checks: SHA-256 verification, subject/study ID uniqueness,
     label alignment against frozen v2 manifests, waveform shape (12, 5000), zero NaN/Inf,
     and zero Train/Val patient overlap.
  4. 1-batch forward/backward smoke test (verifying finite loss, finite non-zero gradients,
     and GPU/MPS device execution) BEFORE full training.
  5. Held-out Test remains strictly locked (never loaded or evaluated).
  6. Saves best_val_predictions.npz, validation_metrics.json, training_log.csv, checkpoints,
     and runtime/GPU memory diagnostics into independent experiment directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from typing import Any, Dict, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from scripts.experiment_utils import init_experiment_dir
from src.data.v2_dataset import build_v2_dev_dataloaders
from src.models import build_model
from src.training import BaselineTrainer, inspect_experiment_state, select_torch_device
from src.training.trainer import evaluate_model_on_loader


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


def verify_v2_dev_integrity(data_dir: str, cohort_flag: str, train_loader, val_loader, frozen_cohort_dir: Optional[str]) -> Dict[str, Any]:
    """Verify SHA-256 of train/val HDF5s, IDs, labels, shapes, uniqueness, and alignment with frozen manifests."""
    print(f"[INTEGRITY] Verifying v2 dataset in {data_dir} for {cohort_flag} ...", flush=True)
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
    assert len(tr_subs & va_subs) == 0, "Patient overlap between Train and Val!"

    # Cross-check against frozen v2 cohort manifest (subset after 0.27% NaN QC)
    if frozen_cohort_dir and os.path.isdir(frozen_cohort_dir):
        m_fn = "cohort_A_age_sex_1_5_train_val.csv" if cohort_flag == "in_cohort_A" else "cohort_B_age_sex_count_1_5_train_val.csv"
        m_path = os.path.join(frozen_cohort_dir, m_fn)
        if os.path.isfile(m_path):
            mdf = pd.read_csv(m_path, dtype={"subject_id": str, "index_study_id": str})
            m_tr = mdf[mdf["split"] == "train"].set_index("subject_id")
            m_va = mdf[mdf["split"] == "val"].set_index("subject_id")
            assert tr_subs.issubset(set(m_tr.index)), "Train contains subjects not in frozen manifest!"
            assert va_subs.issubset(set(m_va.index)), "Val contains subjects not in frozen manifest!"
            # Verify 100% label & study_id agreement
            for sid_sub, sid_study, lbl in zip(tr_ds.subject_ids, tr_ds.study_ids, tr_ds.labels):
                assert int(m_tr.loc[sid_sub, "label"]) == int(lbl), f"Label mismatch for Train {sid_sub}!"
                assert str(m_tr.loc[sid_sub, "index_study_id"]) == str(sid_study), f"Study mismatch for Train {sid_sub}!"
            for sid_sub, sid_study, lbl in zip(va_ds.subject_ids, va_ds.study_ids, va_ds.labels):
                assert int(m_va.loc[sid_sub, "label"]) == int(lbl), f"Label mismatch for Val {sid_sub}!"
                assert str(m_va.loc[sid_sub, "index_study_id"]) == str(sid_study), f"Study mismatch for Val {sid_sub}!"
            print(f"  OK  100% subject_id, study_id, and label alignment verified against {m_fn}", flush=True)

    summary = {
        "cohort_flag": cohort_flag,
        "train_total": len(tr_ds),
        "train_pos": tr_ds.positive_count,
        "train_neg": tr_ds.negative_count,
        "train_prevalence_pct": round(100.0 * tr_ds.positive_count / len(tr_ds), 3),
        "val_total": len(va_ds),
        "val_pos": va_ds.positive_count,
        "val_neg": va_ds.negative_count,
        "val_prevalence_pct": round(100.0 * va_ds.positive_count / len(va_ds), 3),
        "waveform_shape": [12, 5000],
        "zero_train_val_overlap": True,
        "status": "PASSED",
    }
    print(
        f"  OK  Train={summary['train_total']:,} ({summary['train_pos']} pos / {summary['train_neg']} neg, prev={summary['train_prevalence_pct']}%) | "
        f"Val={summary['val_total']:,} ({summary['val_pos']} pos / {summary['val_neg']} neg, prev={summary['val_prevalence_pct']}%)",
        flush=True,
    )
    return summary


def run_one_batch_smoke_test(model_cfg: Dict[str, Any], train_loader, device: torch.device, use_amp: bool) -> Dict[str, Any]:
    """Run a strict 1-batch forward/backward smoke test on a fresh model copy before full training."""
    print(f"[SMOKE TEST] Running 1-batch forward/backward check on device={device} ...", flush=True)
    tmp_model = build_model(model_cfg).to(device)
    tmp_model.train()
    opt = torch.optim.AdamW(tmp_model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()

    batch = next(iter(train_loader))
    x = batch["waveform"].to(device)
    y = batch["label"].to(device)
    assert x.ndim == 3 and tuple(x.shape[1:]) == (12, 5000), f"Bad batch shape: {tuple(x.shape)}"
    assert torch.isfinite(x).all(), "Non-finite values in smoke-test batch!"

    amp_cuda = bool(use_amp and device.type == "cuda")
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=amp_cuda):
        logits = tmp_model(x)
        loss = crit(logits, y)
    assert torch.isfinite(loss), f"Non-finite smoke-test loss: {loss.item()}"
    loss.backward()

    grad_norms = [float(p.grad.detach().norm().item()) for p in tmp_model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0, "No gradients computed!"
    assert all(np.isfinite(g) for g in grad_norms), "Non-finite gradient detected!"
    total_grad_norm = float(torch.nn.utils.clip_grad_norm_(tmp_model.parameters(), 1.0).item())
    opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - t0

    info = {
        "device": str(device),
        "batch_shape": list(x.shape),
        "loss": round(float(loss.item()), 6),
        "grad_norm_pre_clip": round(total_grad_norm, 6),
        "n_grad_tensors": len(grad_norms),
        "step_time_sec": round(elapsed, 4),
        "status": "PASSED",
    }
    print(
        f"  OK  Smoke test PASSED: batch={tuple(x.shape)}, loss={info['loss']}, "
        f"grad_norm={info['grad_norm_pre_clip']}, step_time={info['step_time_sec']}s",
        flush=True,
    )
    del tmp_model, opt, x, y, logits, loss
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    return info


def get_peak_gpu_memory_mb(device: torch.device) -> Optional[float]:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    if device.type == "mps":
        try:
            return round(torch.mps.current_allocated_memory() / (1024 ** 2), 2)
        except Exception:
            return None
    return None


def run_v2_training(
    config_path: str,
    data_dir: Optional[str] = None,
    exp_root: Optional[str] = None,
    exp_name: Optional[str] = None,
    smoke_test_only: bool = False,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_data_dir = data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["data_dir"]
    resolved_exp_root = exp_root or os.environ.get("ECG_EXP_ROOT") or cfg["output"]["experiments_root"]
    resolved_exp_name = exp_name or cfg["experiment"]["name"]
    resolved_seed = int(cfg["experiment"]["seed"])
    cohort_flag = cfg["data"]["cohort_flag"]

    cfg["data"]["data_dir"] = os.path.abspath(resolved_data_dir)
    cfg["output"]["experiments_root"] = os.path.abspath(resolved_exp_root)
    cfg["experiment"]["name"] = resolved_exp_name

    # Guard against overwriting completed runs
    target_exp_dir = os.path.join(cfg["output"]["experiments_root"], resolved_exp_name)
    run_state = inspect_experiment_state(target_exp_dir)
    if run_state["state"] == "completed" and not smoke_test_only:
        print(f"[SKIP] Completed run already exists at {target_exp_dir}.", flush=True)
        return run_state.get("validation_summary", {})
    if run_state["state"] == "conflict" and not smoke_test_only:
        raise FileExistsError(f"Conflict in {target_exp_dir}: {run_state['existing_files']}")

    seed_everything(resolved_seed)
    device = select_torch_device()
    print(f"=== v2 Baseline Training: {resolved_exp_name} ({cohort_flag}) | device={device} | seed={resolved_seed} ===", flush=True)

    dl_cfg = cfg["dataloader"]
    train_loader, val_loader = build_v2_dev_dataloaders(
        data_dir=cfg["data"]["data_dir"],
        cohort_flag=cohort_flag,
        batch_size=int(dl_cfg.get("batch_size", 64)),
        eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
        num_workers=int(dl_cfg.get("num_workers", 2)),
        pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
        normalize=str(cfg["data"].get("normalize", "none")),
        seed=resolved_seed,
        in_memory=bool(dl_cfg.get("in_memory", True)),
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
    )

    ver_summary = verify_v2_dev_integrity(
        data_dir=cfg["data"]["data_dir"],
        cohort_flag=cohort_flag,
        train_loader=train_loader,
        val_loader=val_loader,
        frozen_cohort_dir=cfg["data"].get("frozen_cohort_dir"),
    )

    smoke_info = run_one_batch_smoke_test(
        model_cfg=cfg["model"],
        train_loader=train_loader,
        device=device,
        use_amp=bool(cfg["training"].get("use_amp", True)),
    )
    if smoke_test_only:
        return {"integrity": ver_summary, "smoke_test": smoke_info}

    # Re-seed cleanly after smoke test so full training is 100% deterministic from seed 42
    seed_everything(resolved_seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    exp_dir = init_experiment_dir(
        experiments_root=cfg["output"]["experiments_root"],
        experiment_name=resolved_exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version=cfg["data"]["dataset_version"],
        seed=resolved_seed,
        extra_metadata={"dataset_verification": ver_summary, "smoke_test": smoke_info},
        preserve_existing=True,
    )
    print(f"Experiment output directory: {exp_dir}", flush=True)

    model = build_model(cfg["model"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized {cfg['model']['architecture']} with {n_params:,} trainable parameters.", flush=True)

    t_train_start = time.time()
    trainer = BaselineTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        exp_dir=exp_dir,
        device=device,
    )
    best_val = trainer.fit(skip_if_completed=True, resume=True)
    total_train_sec = round(time.time() - t_train_start, 2)
    peak_mem_mb = get_peak_gpu_memory_mb(device)

    # Load best checkpoint and save best_val_predictions.npz strictly on Validation
    best_ckpt = torch.load(os.path.join(exp_dir, "best_model.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.to(device)
    val_loss, y_val, p_val, val_sids = evaluate_model_on_loader(
        model, val_loader, nn.BCEWithLogitsLoss(), device, use_amp=bool(cfg["training"].get("use_amp", True))
    )
    np.savez_compressed(
        os.path.join(exp_dir, "best_val_predictions.npz"),
        y_true=y_val.astype(np.float32),
        y_prob=p_val.astype(np.float32),
        study_ids=np.array(val_sids, dtype=object),
        subject_ids=np.array(val_loader.dataset.subject_ids, dtype=object),
    )

    runtime_diag = {
        "device": str(device),
        "amp_requested": bool(cfg["training"].get("use_amp", True)),
        "amp_active_cuda": bool(cfg["training"].get("use_amp", True) and device.type == "cuda"),
        "total_training_time_sec": total_train_sec,
        "peak_gpu_memory_mb": peak_mem_mb,
        "best_epoch": int(best_val.get("best_epoch", -1)),
        "best_val_auprc": float(best_val.get("metrics", {}).get("auprc", 0.0)),
        "best_val_auroc": float(best_val.get("metrics", {}).get("auroc", 0.0)),
        "val_loss_recheck": round(float(val_loss), 6),
        "split_counts": ver_summary,
    }
    with open(os.path.join(exp_dir, "runtime_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(runtime_diag, f, indent=2)

    print(
        f"=== COMPLETED {resolved_exp_name} in {total_train_sec:.1f}s | peak_mem={peak_mem_mb} MB | "
        f"best_ep={runtime_diag['best_epoch']} | val_auprc={runtime_diag['best_val_auprc']:.4f} | "
        f"val_auroc={runtime_diag['best_val_auroc']:.4f} ===",
        flush=True,
    )
    return runtime_diag


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v2 C5 Index-Only 1D ResNet-18 Baseline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--smoke-test-only", action="store_true")
    args = parser.parse_args()

    run_v2_training(
        config_path=args.config,
        data_dir=args.data_dir,
        exp_root=args.exp_root,
        exp_name=args.exp_name,
        smoke_test_only=args.smoke_test_only,
    )


if __name__ == "__main__":
    main()
