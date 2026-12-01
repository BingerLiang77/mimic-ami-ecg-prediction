"""
Training and validation engine for the 1D ResNet-18 ECG baseline.

Supports CUDA GPU (Google Colab, with optional AMP), Apple MPS, and CPU.
Writes checkpoints (`best_model.pt`, `final_model.pt`), `training_log.csv`,
and `validation_metrics.json` directly to the experiment output directory (e.g., Google Drive).
"""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds


def select_torch_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate_model_on_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray, List[str]]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_study_ids: List[str] = []

    amp_enabled = use_amp and (device.type == "cuda")

    for batch in loader:
        x = batch["waveform"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
            logits = model(x)
            loss = criterion(logits, y)

        probs = torch.sigmoid(logits.float()).cpu().numpy()
        bs = int(y.shape[0])
        total_loss += float(loss.item()) * bs
        total_count += bs

        all_probs.append(probs)
        all_labels.append(y.cpu().numpy())
        all_study_ids.extend(batch["study_id"])

    mean_loss = total_loss / max(total_count, 1)
    y_true_arr = np.concatenate(all_labels, axis=0)
    y_prob_arr = np.concatenate(all_probs, axis=0)
    return mean_loss, y_true_arr, y_prob_arr, all_study_ids


class BaselineTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        exp_dir: str,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.exp_dir = os.path.abspath(exp_dir)
        self.device = device
        os.makedirs(self.exp_dir, exist_ok=True)

        t_cfg = config.get("training", {})
        self.epochs = int(t_cfg.get("epochs", 30))
        self.lr = float(t_cfg.get("learning_rate", 3e-4))
        self.weight_decay = float(t_cfg.get("weight_decay", 1e-4))
        self.max_grad_norm = float(t_cfg.get("max_grad_norm", 1.0))
        self.use_amp = bool(t_cfg.get("use_amp", True)) and (device.type == "cuda")
        self.primary_metric = str(t_cfg.get("primary_selection_metric", "val_auprc"))
        self.patience = int(t_cfg.get("early_stopping_patience", 7))

        pos_mode = t_cfg.get("pos_weight_mode", "balanced")
        if pos_mode == "balanced":
            n_pos = max(train_loader.dataset.positive_count, 1)
            n_neg = train_loader.dataset.negative_count
            pw = float(n_neg / n_pos)
        elif pos_mode in ("none", None):
            pw = 1.0
        else:
            pw = float(pos_mode)

        self.pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)
        self.eval_criterion = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(self.epochs, 1), eta_min=self.lr * 0.01
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _train_one_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        total_count = 0

        for batch in self.train_loader:
            x = batch["waveform"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            if self.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = int(y.shape[0])
            total_loss += float(loss.item()) * bs
            total_count += bs

        return total_loss / max(total_count, 1)

    def fit(self) -> Dict[str, Any]:
        log_csv = os.path.join(self.exp_dir, "training_log.csv")
        best_ckpt_path = os.path.join(self.exp_dir, "best_model.pt")
        final_ckpt_path = os.path.join(self.exp_dir, "final_model.pt")
        val_json_path = os.path.join(self.exp_dir, "validation_metrics.json")

        best_score = -float("inf")
        best_epoch = 0
        best_val_summary: Dict[str, Any] = {}
        epochs_no_improve = 0

        fieldnames = [
            "epoch", "lr", "train_loss", "val_loss",
            "val_auprc", "val_auroc", "val_brier", "val_ece",
            "primary_selection_metric", "is_best", "epoch_time_sec",
        ]
        with open(log_csv, "w", newline="", encoding="utf-8") as lf:
            writer = csv.DictWriter(lf, fieldnames=fieldnames)
            writer.writeheader()

        for epoch in range(1, self.epochs + 1):
            t_ep = time.time()
            cur_lr = float(self.optimizer.param_groups[0]["lr"])
            train_loss = self._train_one_epoch()
            self.scheduler.step()

            val_loss, y_val, p_val, _ = evaluate_model_on_loader(
                self.model, self.val_loader, self.eval_criterion, self.device, use_amp=self.use_amp
            )
            val_thresholds = select_validation_thresholds(y_val, p_val)
            val_metrics = compute_binary_metrics(y_val, p_val, locked_thresholds=val_thresholds)
            ep_sec = time.time() - t_ep

            metric_lookup = {
                "val_auprc": val_metrics["auprc"],
                "val_auroc": val_metrics["auroc"],
                "neg_val_loss": -val_loss,
            }
            if self.primary_metric not in metric_lookup:
                raise ValueError(
                    f"Unsupported primary_selection_metric '{self.primary_metric}'. "
                    f"Expected one of {list(metric_lookup.keys())}."
                )
            score = float(metric_lookup[self.primary_metric])

            improved = score > best_score
            row = {
                "epoch": epoch,
                "lr": round(cur_lr, 8),
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_auprc": val_metrics["auprc"],
                "val_auroc": val_metrics["auroc"],
                "val_brier": val_metrics["brier_score"],
                "val_ece": val_metrics["ece_10bin"],
                "primary_selection_metric": self.primary_metric,
                "is_best": int(improved),
                "epoch_time_sec": round(ep_sec, 2),
            }
            with open(log_csv, "a", newline="", encoding="utf-8") as lf:
                csv.DictWriter(lf, fieldnames=fieldnames).writerow(row)

            if improved:
                best_score = score
                best_epoch = epoch
                epochs_no_improve = 0
                best_val_summary = {
                    "best_epoch": epoch,
                    "primary_selection_metric": self.primary_metric,
                    "secondary_metrics": ["val_auroc", "val_brier", "val_ece"],
                    "best_score": score,
                    "val_loss": round(val_loss, 6),
                    "locked_thresholds": val_thresholds,
                    "metrics": val_metrics,
                }
                torch.save(
                    {
                        "epoch": epoch,
                        "primary_selection_metric": self.primary_metric,
                        "best_score": score,
                        "model_state_dict": self.model.state_dict(),
                        "config": self.config,
                        "dataset_version": self.config.get("data", {}).get("dataset_version", "waveform_preprocessed_v1"),
                        "validation_summary": best_val_summary,
                    },
                    best_ckpt_path,
                )
                with open(val_json_path, "w", encoding="utf-8") as vf:
                    json.dump(best_val_summary, vf, indent=2)
            else:
                epochs_no_improve += 1

            mark = " *BEST*" if improved else ""
            print(
                f"Epoch {epoch:02d}/{self.epochs:02d} | lr={cur_lr:.2e} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"AUPRC={val_metrics['auprc']:.4f} | AUROC={val_metrics['auroc']:.4f} | "
                f"{ep_sec:.1f}s{mark}",
                flush=True,
            )

            if self.patience > 0 and epochs_no_improve >= self.patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(primary={self.primary_metric}, best={best_score:.4f} at epoch {best_epoch}).",
                    flush=True,
                )
                break

        torch.save(
            {
                "epoch": epoch,
                "best_epoch": best_epoch,
                "primary_selection_metric": self.primary_metric,
                "best_score": best_score,
                "model_state_dict": self.model.state_dict(),
                "config": self.config,
                "dataset_version": self.config.get("data", {}).get("dataset_version", "waveform_preprocessed_v1"),
            },
            final_ckpt_path,
        )
        return best_val_summary
