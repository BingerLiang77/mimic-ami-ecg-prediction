#!/usr/bin/env python3
"""
Train Exp #9C: Count-Matched Historical Waveform Ablation (Model A & Model B).

Runs Model A (Count-Matched Zero-Context Control) and Model B (Full Historical Waveform)
completely independently from Baseline #2 Epoch 10 encoder weights with identical seed,
identical patient-level Train/Validation splits, identical Train-only standardized
`log1p(historical_ecg_count_12m)` joined by `subject_id`, and identical two-stage
differential-LR training protocol.

Outputs under:
  <exp_root>/exp9c_count_matched_waveform_ablation/
    ├── model_a_count_matched_control/
    └── model_b_full_historical_waveform/
"""

from __future__ import annotations

import argparse
import copy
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
from src.data.exp9c_dataset import (
    build_exp9c_model_a_dataloaders,
    build_exp9c_model_b_dataloaders,
)
from src.models.exp9c_models import build_exp9c_model
from src.training import inspect_experiment_state, select_torch_device
from src.training.exp9c_trainer import TwoStageExp9CTrainer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_checksum_manifest(data_dir: str) -> Dict[str, str]:
    sha_path = os.path.join(data_dir, "SHA256SUMS.txt")
    return parse_sha256sums(sha_path) if os.path.isfile(sha_path) else {}


def run_single_variant(
    variant: str,
    base_cfg: Dict[str, Any],
    index_data_dir: str,
    hist_data_dir: str,
    patient_manifest_path: str,
    init_checkpoint: str,
    ablation_root: str,
    seed: int,
    skip_if_completed: bool = True,
    resume: bool = True,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    sub_name = (
        "model_a_count_matched_control"
        if variant == "model_a"
        else "model_b_full_historical_waveform"
    )
    cfg["experiment"]["name"] = f"exp9c_{sub_name}"
    cfg["experiment"]["variant"] = variant
    cfg["experiment"]["seed"] = seed
    cfg["data"]["index_data_dir"] = index_data_dir
    cfg["data"]["patient_manifest_path"] = patient_manifest_path
    if variant == "model_b":
        cfg["data"]["historical_data_dir"] = hist_data_dir
    else:
        cfg["data"]["historical_data_dir"] = None
    cfg["model"]["init_encoder_checkpoint"] = init_checkpoint
    cfg["output"]["experiments_root"] = ablation_root

    target_exp_dir = os.path.join(ablation_root, sub_name)
    run_state = inspect_experiment_state(target_exp_dir)
    if run_state["state"] == "completed":
        if skip_if_completed:
            comp = run_state["completion_info"]
            val_summary = dict(run_state.get("validation_summary", {}))
            val_summary["run_status"] = "skipped_completed"
            val_summary["completion_info"] = comp
            print(
                f"[SKIP] Completed Exp #9C ({variant}) exists at {target_exp_dir} "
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

    # Fresh independent seed for each variant
    seed_everything(seed)
    device = select_torch_device()
    print(f"\n================ EXP #9C: {variant.upper()} ({sub_name}) | device={device} ================")

    model = build_exp9c_model(variant, cfg["model"])
    init_info = model.load_baseline_encoder_weights(init_checkpoint)
    n_total = sum(p.numel() for p in model.parameters())
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_new = n_total - n_enc
    print(
        f"[{variant.upper()}] Params: total={n_total:,} (encoder={n_enc:,}, new_modules={n_new:,}) | "
        f"Baseline #2 init ep={init_info['checkpoint_epoch']}, tensors={init_info['loaded_tensor_count']}"
    )

    dl_cfg = cfg["dataloader"]
    if variant == "model_a":
        train_loader, val_loader, feature_stats = build_exp9c_model_a_dataloaders(
            index_data_dir=index_data_dir,
            patient_manifest_path=patient_manifest_path,
            batch_size=int(dl_cfg.get("batch_size", 64)),
            eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
            num_workers=int(dl_cfg.get("num_workers", 2)),
            pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
            seed=seed,
            in_memory=bool(dl_cfg.get("in_memory", True)),
            persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
            prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
        )
    else:
        train_loader, val_loader, feature_stats = build_exp9c_model_b_dataloaders(
            index_data_dir=index_data_dir,
            hist_data_dir=hist_data_dir,
            patient_manifest_path=patient_manifest_path,
            batch_size=int(dl_cfg.get("batch_size", 64)),
            eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
            num_workers=int(dl_cfg.get("num_workers", 2)),
            pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
            seed=seed,
            in_memory=bool(dl_cfg.get("in_memory", True)),
            persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
            prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
        )

    print(
        f"[{variant.upper()}] Count feature stats: train_log1p_mean={feature_stats['train_log1p_mean']:.6f}, "
        f"train_log1p_std={feature_stats['train_log1p_std']:.6f}, "
        f"historical_waveforms_loaded={feature_stats['historical_waveforms_loaded']}"
    )

    extra_meta = {
        "training_paradigm": f"exp9c_{variant}_two_stage_differential_lr",
        "variant": variant,
        "uses_historical_waveforms": variant == "model_b",
        "uses_historical_count_12m": True,
        "test_data_accessed": False,
        "index_dataset_checksums": _read_checksum_manifest(index_data_dir),
        "historical_dataset_checksums": _read_checksum_manifest(hist_data_dir) if variant == "model_b" else {},
        "init_checkpoint_info": init_info,
        "feature_stats": feature_stats,
        "dataset_sizes": {"train": len(train_loader.dataset), "validation": len(val_loader.dataset)},
        "parameter_counts": {"total": n_total, "encoder": n_enc, "new_modules": n_new},
    }
    exp_dir = init_experiment_dir(
        experiments_root=ablation_root,
        experiment_name=sub_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version=str(cfg["data"].get("dataset_version", "waveform_preprocessed_v1")),
        seed=seed,
        extra_metadata=extra_meta,
        preserve_existing=True,
    )

    trainer = TwoStageExp9CTrainer(
        variant=variant,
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
        f"[{variant.upper()}] Finished ({best_val.get('run_status')}): "
        f"Best {best_val.get('primary_selection_metric')}={best_val.get('best_score'):.4f} "
        f"(val_auprc={m.get('auprc')}, val_auroc={m.get('auroc')}, "
        f"brier={m.get('brier_score')}, ece={m.get('ece_10bin')}) "
        f"at epoch {best_val.get('best_epoch')} [S{best_val.get('best_stage')}]."
    )
    return best_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Exp #9C Count-Matched Historical Waveform Ablation.")
    parser.add_argument(
        "--config",
        default=os.path.join(REPO_ROOT, "configs/exp9c_count_matched_waveform_ablation.yaml"),
    )
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--hist-data-dir", default=None)
    parser.add_argument("--patient-manifest", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--only", choices=["both", "model_a", "model_b"], default="both")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    idx_dir = os.path.abspath(args.index_data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["index_data_dir"])
    hist_dir = os.path.abspath(args.hist_data_dir or os.environ.get("ECG_HIST_DATA_DIR") or cfg["data"]["historical_data_dir"])
    man_path = os.path.abspath(
        args.patient_manifest or os.environ.get("ECG_PATIENT_MANIFEST") or cfg["data"]["patient_manifest_path"]
    )
    init_ckpt = os.path.abspath(args.init_checkpoint or os.environ.get("ECG_INIT_CKPT") or cfg["model"]["init_encoder_checkpoint"])
    exp_root = os.path.abspath(args.exp_root or os.environ.get("ECG_EXP_ROOT") or cfg["output"]["experiments_root"])
    ablation_root = os.path.join(exp_root, cfg["experiment"]["name"])
    os.makedirs(ablation_root, exist_ok=True)
    seed = int(args.seed if args.seed is not None else cfg["experiment"].get("seed", 42))

    variants = ["model_a", "model_b"] if args.only == "both" else [args.only]
    for v in variants:
        run_single_variant(
            variant=v,
            base_cfg=cfg,
            index_data_dir=idx_dir,
            hist_data_dir=hist_dir,
            patient_manifest_path=man_path,
            init_checkpoint=init_ckpt,
            ablation_root=ablation_root,
            seed=seed,
        )


if __name__ == "__main__":
    main()
