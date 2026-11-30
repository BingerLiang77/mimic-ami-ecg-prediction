#!/usr/bin/env python3
"""
Locked Dual-View Held-Out Test Evaluation for `waveform_preprocessed_v1`.

Loads a locked `best_model.pt` checkpoint and its validation-derived operating thresholds,
evaluates once on BOTH views of `natural_test.h5` (`sampled_test` N=1,756 and `natural_test` N=13,820),
and writes `test_metrics.json` to the experiment output directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import torch.nn as nn

from src.data import build_test_dataloaders
from src.evaluation.metrics import compute_binary_metrics
from src.models import build_model
from src.training import evaluate_model_on_loader, select_torch_device


def run_locked_test_evaluation(
    exp_dir: str,
    data_dir: Optional[str] = None,
    checkpoint_name: str = "best_model.pt",
) -> Dict[str, Any]:
    exp_dir = os.path.abspath(exp_dir)
    ckpt_path = os.path.join(exp_dir, checkpoint_name)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = select_torch_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    resolved_data_dir = data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["data_dir"]
    dl_cfg = cfg.get("dataloader", {})

    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_summary = ckpt.get("validation_summary", {})
    locked_thresholds = val_summary.get("locked_thresholds", {"default_0_5": 0.5})

    test_loaders = build_test_dataloaders(
        data_dir=resolved_data_dir,
        eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
        num_workers=int(dl_cfg.get("num_workers", 2)),
        pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
        normalize=str(cfg["data"].get("normalize", "none")),
    )

    criterion = nn.BCEWithLogitsLoss()
    use_amp = bool(cfg.get("training", {}).get("use_amp", True)) and (device.type == "cuda")

    results: Dict[str, Any] = {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": checkpoint_name,
        "checkpoint_epoch": ckpt.get("epoch"),
        "dataset_version": ckpt.get("dataset_version", "waveform_preprocessed_v1"),
        "locked_validation_thresholds": locked_thresholds,
        "views": {},
    }

    for view_name, loader in test_loaders.items():
        loss_val, y_true, y_prob, _ = evaluate_model_on_loader(
            model, loader, criterion, device, use_amp=use_amp
        )
        metrics = compute_binary_metrics(y_true, y_prob, locked_thresholds=locked_thresholds)
        metrics["bce_loss_unweighted"] = round(loss_val, 6)
        results["views"][view_name] = metrics
        print(
            f"[{view_name}] N={metrics['n_total']:,} (pos={metrics['n_positive']:,}, prev={metrics['prevalence']*100:.3f}%) | "
            f"AUROC={metrics['auroc']:.4f} | AUPRC={metrics['auprc']:.4f} | Brier={metrics['brier_score']:.4f}"
        )

    out_json = os.path.join(exp_dir, "test_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved locked dual-view test evaluation to {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate locked checkpoint on sampled_test and natural_test.")
    parser.add_argument("--exp-dir", required=True, help="Experiment directory containing best_model.pt.")
    parser.add_argument("--data-dir", default=None, help="Path to waveform_preprocessed_v1 directory.")
    parser.add_argument("--checkpoint", default="best_model.pt", help="Checkpoint filename inside --exp-dir.")
    args = parser.parse_args()

    run_locked_test_evaluation(
        exp_dir=args.exp_dir,
        data_dir=args.data_dir,
        checkpoint_name=args.checkpoint,
    )


if __name__ == "__main__":
    main()
