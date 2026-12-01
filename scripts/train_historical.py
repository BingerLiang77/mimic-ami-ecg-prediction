#!/usr/bin/env python3
"""
Train the Historical ECG Model (Shared ResNet-18 + Relative-Time Embedding + Index-Conditioned Cross-Attention)
on frozen `waveform_preprocessed_v1` + `historical_waveforms_top3`.

Initializes the shared ResNet-18 encoder from Baseline #2 (`resnet18_scratch_v2_no_pos_weight/best_model.pt`)
and performs end-to-end fine-tuning with all layers trainable.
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
from scripts.verify_dataset import parse_sha256sums, sha256_file
from src.data import build_historical_dev_dataloaders
from src.models import build_historical_model
from src.training import inspect_experiment_state, select_torch_device
from src.training.historical_trainer import HistoricalTrainer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_checksum_manifest(data_dir: str) -> Dict[str, str]:
    sha_path = os.path.join(data_dir, "SHA256SUMS.txt")
    return parse_sha256sums(sha_path) if os.path.isfile(sha_path) else {}


def run_historical_training(
    config_path: str = "configs/exp7_historical_cross_attention.yaml",
    index_data_dir: Optional[str] = None,
    hist_data_dir: Optional[str] = None,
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
    resolved_hist_dir = os.path.abspath(
        hist_data_dir or os.environ.get("ECG_HIST_DATA_DIR") or cfg["data"]["historical_data_dir"]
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
    cfg["data"]["historical_data_dir"] = resolved_hist_dir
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
                f"[SKIP] Completed run exists at {target_exp_dir} "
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

    model = build_historical_model(cfg["model"])
    init_info = model.load_baseline_encoder_weights(resolved_init_ckpt)
    n_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_enc_params = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)
    n_time_params = sum(p.numel() for p in model.time_mlp.parameters() if p.requires_grad)
    n_attn_params = sum(p.numel() for p in model.cross_attn.parameters() if p.requires_grad)
    n_cls_params = sum(p.numel() for p in model.classifier.parameters() if p.requires_grad)

    print(
        f"Initialized HistoricalCrossAttentionECGModel: total={n_total_params:,} params "
        f"(encoder={n_enc_params:,}, time_mlp={n_time_params:,}, cross_attn={n_attn_params:,}, classifier={n_cls_params:,})"
    )
    print(
        f"Loaded Baseline #2 encoder weights from {init_info['checkpoint_path']} "
        f"(epoch={init_info['checkpoint_epoch']}, sha256={init_info['checkpoint_sha256'][:16]}..., "
        f"tensors={init_info['loaded_tensor_count']}, excluded={init_info['excluded_head_keys']})"
    )

    exp_dir = init_experiment_dir(
        experiments_root=resolved_exp_root,
        experiment_name=resolved_exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version=cfg["data"]["dataset_version"],
        seed=resolved_seed,
        extra_metadata={
            "historical_dataset_version": cfg["data"]["historical_dataset_version"],
            "init_checkpoint": init_info,
            "index_dataset_checksums": _read_checksum_manifest(resolved_index_dir),
            "historical_dataset_checksums": _read_checksum_manifest(resolved_hist_dir),
            "model_parameters": {
                "total_trainable": n_total_params,
                "encoder": n_enc_params,
                "time_mlp": n_time_params,
                "cross_attn": n_attn_params,
                "classifier": n_cls_params,
            },
        },
        preserve_existing=True,
    )
    print(f"Experiment output directory: {exp_dir}")

    dl_cfg = cfg["dataloader"]
    train_loader, val_loader = build_historical_dev_dataloaders(
        index_data_dir=resolved_index_dir,
        hist_data_dir=resolved_hist_dir,
        batch_size=int(dl_cfg.get("batch_size", 64)),
        eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
        num_workers=int(dl_cfg.get("num_workers", 2)),
        pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
        seed=resolved_seed,
        in_memory=bool(dl_cfg.get("in_memory", True)),
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
    )

    trainer = HistoricalTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg,
        exp_dir=exp_dir,
        device=device,
        init_checkpoint_info=init_info,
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
    parser = argparse.ArgumentParser(description="Train Historical Cross-Attention ResNet-18 ECG model.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/exp7_historical_cross_attention.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--hist-data-dir", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    run_historical_training(
        config_path=args.config,
        index_data_dir=args.index_data_dir,
        hist_data_dir=args.hist_data_dir,
        init_checkpoint=args.init_checkpoint,
        exp_root=args.exp_root,
        exp_name=args.exp_name,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
