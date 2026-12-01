#!/usr/bin/env python3
"""
Train Exp #9B: Index-Only MLP + Historical ECG Count Control (Two-Stage Differential-LR).

Inputs:
  - Preprocessed index ECG waveform (`waveform_preprocessed_v1/{train,validation}.h5`).
  - Standardized `log1p(historical_ecg_count_12m)` joined strictly by `subject_id` from the
    frozen patient manifest (`historical_patient_manifest.parquet`).

Strictly does NOT load historical ECG waveforms or held-out Test data.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from typing import Any, Dict, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import yaml

from scripts.experiment_utils import init_experiment_dir
from scripts.verify_dataset import parse_sha256sums
from src.data.index_count_dataset import build_index_count_dev_dataloaders
from src.models.index_count_mlp_model import build_index_count_mlp_model
from src.training import inspect_experiment_state, select_torch_device
from src.training.two_stage_index_count_trainer import TwoStageIndexCountTrainer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_checksum_manifest(data_dir: str) -> Dict[str, str]:
    sha_path = os.path.join(data_dir, "SHA256SUMS.txt")
    return parse_sha256sums(sha_path) if os.path.isfile(sha_path) else {}


def run_exp9b_training(
    config_path: str = "configs/exp9b_index_mlp_history_count.yaml",
    index_data_dir: Optional[str] = None,
    patient_manifest_path: Optional[str] = None,
    init_checkpoint: Optional[str] = None,
    exp_root: Optional[str] = None,
    exp_name: Optional[str] = None,
    seed: Optional[int] = None,
    skip_if_completed: bool = True,
    resume: bool = True,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_index_dir = os.path.abspath(
        index_data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["index_data_dir"]
    )
    resolved_manifest = os.path.abspath(
        patient_manifest_path or os.environ.get("ECG_PATIENT_MANIFEST") or cfg["data"]["patient_manifest_path"]
    )
    resolved_init_ckpt = os.path.abspath(
        init_checkpoint or os.environ.get("ECG_INIT_CKPT") or cfg["model"]["init_encoder_checkpoint"]
    )
    resolved_exp_root = os.path.abspath(
        exp_root or os.environ.get("ECG_EXP_ROOT") or cfg["output"]["experiments_root"]
    )
    resolved_exp_name = exp_name or os.environ.get("ECG_EXP_NAME") or cfg["experiment"]["name"]
    resolved_seed = int(seed if seed is not None else os.environ.get("ECG_SEED", cfg["experiment"]["seed"]))

    cfg["data"]["index_data_dir"] = resolved_index_dir
    cfg["data"]["patient_manifest_path"] = resolved_manifest
    cfg["model"]["init_encoder_checkpoint"] = resolved_init_ckpt
    cfg["output"]["experiments_root"] = resolved_exp_root
    cfg["experiment"]["name"] = resolved_exp_name
    cfg["experiment"]["seed"] = resolved_seed

    target_exp_dir = os.path.join(resolved_exp_root, resolved_exp_name)
    run_state = inspect_experiment_state(target_exp_dir)
    if run_state["state"] == "completed":
        if skip_if_completed:
            comp = run_state["completion_info"]
            val_summary = dict(run_state.get("validation_summary", {}))
            val_summary["run_status"] = "skipped_completed"
            val_summary["completion_info"] = comp
            print(
                f"[SKIP] Completed Exp #9B run exists at {target_exp_dir} "
                f"(best_{comp.get('primary_selection_metric')}={comp.get('best_score')} "
                f"at epoch {comp.get('best_epoch')})."
            )
            return val_summary
        raise FileExistsError(f"Completed experiment already exists at {target_exp_dir}.")
    if run_state["state"] == "conflict":
        raise FileExistsError(
            f"Existing experiment files found at {target_exp_dir} ({run_state['existing_files']}) "
            "without completion marker or resumable checkpoint."
        )

    seed_everything(resolved_seed)
    device = select_torch_device()
    print(f"Using compute device: {device}")

    model = build_index_count_mlp_model(cfg["model"])
    init_info = model.load_baseline_encoder_weights(resolved_init_ckpt)
    n_total = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_mlp = n_total - n_enc

    print(
        f"Initialized IndexCountMLPResNet18 (INDEX ECG + log1p(count_12m) ONLY): total={n_total:,} "
        f"(encoder={n_enc:,}, mlp_head={n_mlp:,})"
    )
    print(
        f"Loaded Baseline #2 encoder weights: epoch={init_info['checkpoint_epoch']}, "
        f"sha256={init_info['checkpoint_sha256'][:16]}..., tensors={init_info['loaded_tensor_count']}"
    )

    dl_cfg = cfg["dataloader"]
    train_loader, val_loader, feature_stats = build_index_count_dev_dataloaders(
        index_data_dir=resolved_index_dir,
        patient_manifest_path=resolved_manifest,
        batch_size=int(dl_cfg.get("batch_size", 64)),
        eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
        num_workers=int(dl_cfg.get("num_workers", 2)),
        pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
        seed=resolved_seed,
        in_memory=bool(dl_cfg.get("in_memory", True)),
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
    )
    print(
        f"Feature stats (train-only standardization): log1p_mean={feature_stats['train_log1p_mean']:.6f}, "
        f"log1p_std={feature_stats['train_log1p_std']:.6f}, "
        f"train_raw_max={feature_stats['train_raw_count_max']}, val_raw_max={feature_stats['val_raw_count_max']}"
    )

    extra_meta = {
        "training_paradigm": "index_plus_history_count_mlp_two_stage_differential_lr",
        "uses_historical_waveforms": False,
        "uses_historical_count_12m": True,
        "test_data_accessed": False,
        "index_dataset_checksums": _read_checksum_manifest(resolved_index_dir),
        "init_checkpoint_info": init_info,
        "feature_stats": feature_stats,
        "dataset_sizes": {
            "train": len(train_loader.dataset),
            "validation": len(val_loader.dataset),
        },
        "parameter_counts": {
            "total": n_total,
            "encoder": n_enc,
            "mlp_head": n_mlp,
        },
    }
    exp_dir = init_experiment_dir(
        experiments_root=resolved_exp_root,
        experiment_name=resolved_exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version=str(cfg["data"].get("dataset_version", "waveform_preprocessed_v1")),
        seed=resolved_seed,
        extra_metadata=extra_meta,
        preserve_existing=True,
    )
    print(f"Experiment output directory: {exp_dir}")

    trainer = TwoStageIndexCountTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        exp_dir=exp_dir,
        device=device,
        init_checkpoint_info=init_info,
        feature_stats=feature_stats,
    )
    best_val = trainer.fit(skip_if_completed=skip_if_completed, resume=resume)
    m = best_val.get("metrics", {})
    print(
        f"Training finished ({best_val.get('run_status')}). "
        f"Best {best_val.get('primary_selection_metric')}={best_val.get('best_score'):.4f} "
        f"(val_auprc={m.get('auprc')}, val_auroc={m.get('auroc')}, "
        f"brier={m.get('brier_score')}, ece={m.get('ece_10bin')}) "
        f"at epoch {best_val.get('best_epoch')} [S{best_val.get('best_stage')}]."
    )
    return best_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Exp #9B Index-Only MLP + History Count Control.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/exp9b_index_mlp_history_count.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--patient-manifest", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    run_exp9b_training(
        config_path=args.config,
        index_data_dir=args.index_data_dir,
        patient_manifest_path=args.patient_manifest,
        init_checkpoint=args.init_checkpoint,
        exp_root=args.exp_root,
        exp_name=args.exp_name,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
