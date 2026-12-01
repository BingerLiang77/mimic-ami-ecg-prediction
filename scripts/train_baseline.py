#!/usr/bin/env python3
"""
Train the 1D ResNet-18 baseline on frozen `waveform_preprocessed_v1` (`train.h5` + `validation.h5`).

Works identically on Google Colab GPU and local machines.
Saves checkpoints (`best_model.pt`, `final_model.pt`), `training_log.csv`,
`validation_metrics.json`, `config.yaml`, `environment.txt`, and `run_metadata.json`
to `$ECG_EXP_ROOT/<experiment_name>/` (e.g., Google Drive).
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
from scripts.verify_dataset import verify_dataset_package
from src.data import build_dev_dataloaders, build_train_transform
from src.models import build_model
from src.training import BaselineTrainer, inspect_experiment_state, select_torch_device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training(
    config_path: str = "configs/baseline_resnet18.yaml",
    data_dir: Optional[str] = None,
    exp_root: Optional[str] = None,
    exp_name: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    seed: Optional[int] = None,
    skip_waveform_scan: bool = True,
    skip_if_completed: bool = True,
    resume: bool = True,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_data_dir = data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["data_dir"]
    resolved_exp_root = exp_root or os.environ.get("ECG_EXP_ROOT") or cfg["output"]["experiments_root"]
    resolved_exp_name = exp_name or os.environ.get("ECG_EXP_NAME") or cfg["experiment"]["name"]
    resolved_seed = int(seed if seed is not None else os.environ.get("ECG_SEED", cfg["experiment"]["seed"]))

    cfg["data"]["data_dir"] = os.path.abspath(resolved_data_dir)
    cfg["output"]["experiments_root"] = os.path.abspath(resolved_exp_root)
    cfg["experiment"]["name"] = resolved_exp_name
    cfg["experiment"]["seed"] = resolved_seed
    if epochs is not None:
        cfg["training"]["epochs"] = int(epochs)
    if batch_size is not None:
        cfg["dataloader"]["batch_size"] = int(batch_size)

    target_exp_dir = os.path.join(cfg["output"]["experiments_root"], resolved_exp_name)
    run_state = inspect_experiment_state(target_exp_dir)
    if run_state["state"] == "completed":
        if skip_if_completed:
            comp = run_state["completion_info"]
            val_summary = dict(run_state.get("validation_summary", {}))
            val_summary["run_status"] = "skipped_completed"
            val_summary["completion_info"] = comp
            print(
                f"[SKIP] Completed run already exists at {target_exp_dir} "
                f"(final_epoch={comp.get('final_epoch')}/{comp.get('planned_epochs')}, "
                f"stop_reason={comp.get('stop_reason')}). Loading existing results."
            )
            print(
                f"Existing best {val_summary.get('primary_selection_metric', comp.get('primary_selection_metric'))}"
                f"={val_summary.get('best_score', comp.get('best_score'))} "
                f"(val_auprc={val_summary.get('metrics', {}).get('auprc', comp.get('best_val_auprc'))}, "
                f"val_auroc={val_summary.get('metrics', {}).get('auroc', comp.get('best_val_auroc'))}) "
                f"at epoch {val_summary.get('best_epoch', comp.get('best_epoch'))}."
            )
            return val_summary
        raise FileExistsError(
            f"Completed experiment already exists at {target_exp_dir}. "
            "Refusing to overwrite existing results; choose a new experiment name."
        )
    if run_state["state"] == "conflict":
        raise FileExistsError(
            f"Existing experiment files found at {target_exp_dir} ({run_state['existing_files']}) "
            "without completion marker or resumable checkpoint. "
            "Refusing to silently overwrite existing results; choose a new experiment name."
        )
    if run_state["state"] == "resumable":
        print(f"[RESUME] Incomplete run detected at {target_exp_dir}; will resume from last_checkpoint.pt.")

    seed_everything(resolved_seed)
    device = select_torch_device()
    print(f"Using compute device: {device}")

    manifest_rel = cfg["data"].get("checksum_manifest", "manifests/SHA256SUMS.txt")
    manifest_path = manifest_rel if os.path.isabs(manifest_rel) else os.path.join(REPO_ROOT, manifest_rel)
    ver_summary = verify_dataset_package(
        data_dir=cfg["data"]["data_dir"],
        manifest_path=manifest_path,
        scan_waveforms=not skip_waveform_scan,
    )

    exp_dir = init_experiment_dir(
        experiments_root=cfg["output"]["experiments_root"],
        experiment_name=resolved_exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version=cfg["data"]["dataset_version"],
        seed=resolved_seed,
        extra_metadata={"dataset_verification": ver_summary},
        preserve_existing=True,
    )
    print(f"Experiment output directory: {exp_dir}")

    train_transform = build_train_transform(
        cfg.get("augmentation"),
        seed=resolved_seed,
        fs_hz=float(cfg["data"].get("fs_hz", 500)),
    )
    if train_transform is not None:
        print(
            f"Train-only augmentation ENABLED: scale_p={train_transform.scale_prob} {train_transform.scale_range}, "
            f"noise_p={train_transform.noise_prob} {train_transform.noise_sigma_range} mV, "
            f"wander_p={train_transform.wander_prob} {train_transform.wander_freq_range} Hz / "
            f"{train_transform.wander_amp_range} mV (Validation/Test unaugmented)."
        )

    dl_cfg = cfg["dataloader"]
    train_loader, val_loader = build_dev_dataloaders(
        data_dir=cfg["data"]["data_dir"],
        batch_size=int(dl_cfg.get("batch_size", 64)),
        eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
        num_workers=int(dl_cfg.get("num_workers", 2)),
        pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
        normalize=str(cfg["data"].get("normalize", "none")),
        seed=resolved_seed,
        in_memory=bool(dl_cfg.get("in_memory", False)),
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
        train_transform=train_transform,
    )

    model = build_model(cfg["model"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Initialized {cfg['model']['architecture']} with {n_params:,} trainable parameters.")

    trainer = BaselineTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        exp_dir=exp_dir,
        device=device,
    )
    best_val = trainer.fit(skip_if_completed=skip_if_completed, resume=resume)
    print(
        f"Training finished ({best_val.get('run_status')}). "
        f"Best {best_val.get('primary_selection_metric')}={best_val.get('best_score'):.4f} "
        f"(val_auprc={best_val.get('metrics', {}).get('auprc')}, "
        f"val_auroc={best_val.get('metrics', {}).get('auroc')}) at epoch {best_val.get('best_epoch')}."
    )
    return best_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 1D ResNet-18 baseline on waveform_preprocessed_v1.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/baseline_resnet18.yaml"))
    parser.add_argument("--data-dir", default=None, help="Path to waveform_preprocessed_v1 directory.")
    parser.add_argument("--exp-root", default=None, help="Root directory for experiment outputs (e.g., Google Drive).")
    parser.add_argument("--exp-name", default=None, help="Experiment subdirectory name.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--full-waveform-scan", action="store_true", help="Also scan all HDF5 chunks before training.")
    args = parser.parse_args()

    run_training(
        config_path=args.config,
        data_dir=args.data_dir,
        exp_root=args.exp_root,
        exp_name=args.exp_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        skip_waveform_scan=not args.full_waveform_scan,
    )


if __name__ == "__main__":
    main()
