"""
Exp #8C Trainer: Gated Residual Cross-Attention Historical ECG Model.

Single-stage end-to-end training from Epoch 1 with differential learning rates:
  - Group 0 ('pretrained_base'): shared ResNet-18 encoder + original Baseline #2 head @ LR=3e-5
  - Group 1 ('history_branch'):  time_mlp + cross_attn + history_head @ LR=1e-4
  - Group 2 ('gate_alpha'):      learnable scalar gate `alpha` (init=0.0) @ LR=1e-4, weight_decay=0.0

Preserves Exp #7 loss (pos_weight=1.0), AMP, gradient clipping (1.0), CosineAnnealingLR,
early stopping (patience=7), primary selection metric (val_auprc), and Drive-safe atomic saves.
"""

from __future__ import annotations

import csv
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds
from src.training.trainer import (
    BEST_CKPT_NAME,
    COMPLETION_MARKER_NAME,
    RESUME_CKPT_NAME,
    TRAINING_LOG_NAME,
    VAL_METRICS_NAME,
    _atomic_torch_save,
    _atomic_write_json,
    inspect_experiment_state,
)


GATED_LOG_FIELDNAMES = [
    "epoch",
    "trainable_params",
    "encoder_lr",
    "history_lr",
    "gate_lr",
    "alpha_value",
    "train_loss",
    "val_loss",
    "val_auprc",
    "val_auroc",
    "val_brier",
    "val_ece",
    "primary_selection_metric",
    "is_best",
    "epoch_time_sec",
]


def get_gated_param_groups(
    model: nn.Module,
) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[nn.Parameter]]:
    """
    Partition all model parameters into 3 disjoint, exhaustive lists:
      1. pretrained_base: model.encoder (backbone + original Baseline #2 head)
      2. history_branch:  model.time_mlp + model.cross_attn + model.history_head
      3. gate_alpha:      [model.alpha]
    """
    base_params = list(model.encoder.parameters())
    history_params = (
        list(model.time_mlp.parameters())
        + list(model.cross_attn.parameters())
        + list(model.history_head.parameters())
    )
    gate_params = [model.alpha]

    base_ids = [id(p) for p in base_params]
    hist_ids = [id(p) for p in history_params]
    gate_ids = [id(p) for p in gate_params]
    all_ids = [id(p) for p in model.parameters()]

    combined = base_ids + hist_ids + gate_ids
    if len(combined) != len(set(combined)):
        raise RuntimeError("Duplicate parameter detected across Exp #8C parameter groups!")
    if set(combined) != set(all_ids):
        missing = set(all_ids) - set(combined)
        extra = set(combined) - set(all_ids)
        raise RuntimeError(
            f"Parameter group mismatch in Exp #8C: missing={len(missing)}, extra={len(extra)}"
        )

    return base_params, history_params, gate_params


def build_gated_optimizer(
    model: nn.Module,
    encoder_lr: float,
    history_lr: float,
    gate_lr: float,
    weight_decay: float,
    gate_weight_decay: float = 0.0,
) -> torch.optim.AdamW:
    base_params, history_params, gate_params = get_gated_param_groups(model)
    for p in base_params + history_params + gate_params:
        p.requires_grad = True

    return torch.optim.AdamW(
        [
            {
                "name": "pretrained_base",
                "params": base_params,
                "lr": float(encoder_lr),
                "weight_decay": float(weight_decay),
            },
            {
                "name": "history_branch",
                "params": history_params,
                "lr": float(history_lr),
                "weight_decay": float(weight_decay),
            },
            {
                "name": "gate_alpha",
                "params": gate_params,
                "lr": float(gate_lr),
                "weight_decay": float(gate_weight_decay),
            },
        ]
    )


class GatedHistoricalTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict[str, Any],
        exp_dir: str,
        device: torch.device,
        init_checkpoint_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.exp_dir = exp_dir
        self.device = device
        self.init_checkpoint_info = init_checkpoint_info or {}

        t_cfg = config["training"]
        self.epochs = int(t_cfg.get("epochs", 30))
        self.encoder_lr = float(t_cfg.get("encoder_lr", 3e-5))
        self.history_lr = float(t_cfg.get("history_lr", 1e-4))
        self.gate_lr = float(t_cfg.get("gate_lr", 1e-4))
        self.weight_decay = float(t_cfg.get("weight_decay", 1e-4))
        self.gate_weight_decay = float(t_cfg.get("gate_weight_decay", 0.0))
        self.grad_clip_norm = float(t_cfg.get("grad_clip_norm", 1.0))
        self.patience = int(t_cfg.get("early_stopping_patience", 7))
        self.use_amp = bool(t_cfg.get("use_amp", True)) and (device.type == "cuda")
        self.min_lr = float(t_cfg.get("min_lr", 1e-6))

        self.primary_metric = str(t_cfg.get("primary_selection_metric", "val_auprc"))
        if self.primary_metric not in ("val_auprc", "val_auroc"):
            raise ValueError(f"Unsupported primary_selection_metric: {self.primary_metric}")

        pos_weight_val = t_cfg.get("pos_weight", 1.0)
        if pos_weight_val is None or str(pos_weight_val).lower() == "none":
            self.pos_weight_val = 1.0
        else:
            self.pos_weight_val = float(pos_weight_val)
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(self.pos_weight_val, dtype=torch.float32, device=device)
        )

        self.optimizer = build_gated_optimizer(
            self.model,
            encoder_lr=self.encoder_lr,
            history_lr=self.history_lr,
            gate_lr=self.gate_lr,
            weight_decay=self.weight_decay,
            gate_weight_decay=self.gate_weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.epochs, eta_min=self.min_lr
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.log_csv_path = os.path.join(exp_dir, TRAINING_LOG_NAME)
        self.best_ckpt_path = os.path.join(exp_dir, BEST_CKPT_NAME)
        self.last_ckpt_path = os.path.join(exp_dir, RESUME_CKPT_NAME)
        self.val_metrics_path = os.path.join(exp_dir, VAL_METRICS_NAME)
        self.val_preds_path = os.path.join(exp_dir, "best_val_predictions.npz")
        self.completed_marker_path = os.path.join(exp_dir, COMPLETION_MARKER_NAME)

        self.start_epoch = 1
        self.best_score = -float("inf")
        self.best_epoch = -1
        self.no_improve = 0
        self.best_val_summary: Dict[str, Any] = {}

    def _get_group_lrs(self) -> Tuple[float, float, float]:
        lrs = {g.get("name", str(i)): float(g["lr"]) for i, g in enumerate(self.optimizer.param_groups)}
        return (
            lrs.get("pretrained_base", 0.0),
            lrs.get("history_branch", 0.0),
            lrs.get("gate_alpha", 0.0),
        )

    def _current_alpha(self) -> float:
        return float(self.model.alpha.detach().cpu().item())

    def _train_one_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        total_n = 0

        for batch in self.train_loader:
            x_idx = batch["index_waveform"].to(self.device, non_blocking=True)
            x_hist = batch["hist_waveforms"].to(self.device, non_blocking=True)
            h_days = batch["hist_days"].to(self.device, non_blocking=True)
            h_mask = batch["hist_mask"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)
            bsz = int(y.shape[0])

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x_idx, x_hist, h_days, h_mask)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            if self.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.item()) * bsz
            total_n += bsz

        return total_loss / max(total_n, 1)

    @torch.no_grad()
    def _evaluate_val(self) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.model.eval()
        total_loss = 0.0
        total_n = 0
        all_logits: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        all_study_ids: List[np.ndarray] = []
        all_subject_ids: List[np.ndarray] = []
        all_hist_counts: List[np.ndarray] = []

        for batch in self.val_loader:
            x_idx = batch["index_waveform"].to(self.device, non_blocking=True)
            x_hist = batch["hist_waveforms"].to(self.device, non_blocking=True)
            h_days = batch["hist_days"].to(self.device, non_blocking=True)
            h_mask = batch["hist_mask"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)
            bsz = int(y.shape[0])

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x_idx, x_hist, h_days, h_mask)
                loss = self.criterion(logits, y)

            total_loss += float(loss.item()) * bsz
            total_n += bsz
            all_logits.append(logits.detach().float().cpu().numpy())
            all_labels.append(y.detach().float().cpu().numpy())
            all_study_ids.append(np.asarray(batch["study_id"], dtype=str))
            all_subject_ids.append(np.asarray(batch["subject_id"], dtype=str))
            all_hist_counts.append(batch["hist_mask"].sum(dim=1).numpy())

        logits_np = np.concatenate(all_logits, axis=0)
        labels_np = np.concatenate(all_labels, axis=0).astype(np.int64)
        study_ids_np = np.concatenate(all_study_ids, axis=0)
        subject_ids_np = np.concatenate(all_subject_ids, axis=0)
        hist_counts_np = np.concatenate(all_hist_counts, axis=0)
        probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -40.0, 40.0)))
        return total_loss / max(total_n, 1), labels_np, probs_np, study_ids_np, subject_ids_np, hist_counts_np

    def _init_csv_log(self) -> None:
        if not os.path.exists(self.log_csv_path):
            with open(self.log_csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=GATED_LOG_FIELDNAMES).writeheader()

    def _append_csv_log(self, row: Dict[str, Any]) -> None:
        with open(self.log_csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=GATED_LOG_FIELDNAMES).writerow(row)

    def _truncate_csv_log_after_epoch(self, max_epoch: int) -> None:
        if not os.path.exists(self.log_csv_path):
            return
        kept: List[Dict[str, Any]] = []
        with open(self.log_csv_path, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    if int(row["epoch"]) <= max_epoch:
                        kept.append(row)
                except (KeyError, ValueError):
                    continue
        tmp_path = self.log_csv_path + ".tmp"
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=GATED_LOG_FIELDNAMES)
            writer.writeheader()
            writer.writerows(kept)
        os.replace(tmp_path, self.log_csv_path)

    def _save_last_checkpoint(self, epoch: int) -> None:
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "no_improve": self.no_improve,
            "best_val_summary": self.best_val_summary,
            "alpha_value": self._current_alpha(),
            "primary_selection_metric": self.primary_metric,
            "config": self.config,
            "init_checkpoint_info": self.init_checkpoint_info,
        }
        _atomic_torch_save(state, self.last_ckpt_path)

    def _load_resume_checkpoint(self) -> int:
        ckpt = torch.load(self.last_ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and ckpt["scaler_state_dict"]:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.best_score = float(ckpt.get("best_score", -float("inf")))
        self.best_epoch = int(ckpt.get("best_epoch", -1))
        self.no_improve = int(ckpt.get("no_improve", 0))
        self.best_val_summary = dict(ckpt.get("best_val_summary", {}))
        last_epoch = int(ckpt["epoch"])
        self.start_epoch = last_epoch + 1
        self._truncate_csv_log_after_epoch(last_epoch)
        return last_epoch

    def fit(self, skip_if_completed: bool = True, resume: bool = True) -> Dict[str, Any]:
        state = inspect_experiment_state(self.exp_dir)
        if state["state"] == "completed":
            if skip_if_completed:
                comp = state["completion_info"]
                summary = dict(state.get("validation_summary", {}))
                summary["run_status"] = "skipped_completed"
                summary["completion_info"] = comp
                print(
                    f"[SKIP] Completed Exp #8C run exists in {self.exp_dir} "
                    f"(best_{comp.get('primary_selection_metric')}={comp.get('best_score')} "
                    f"at epoch {comp.get('best_epoch')})."
                )
                return summary
            raise FileExistsError(f"Completed experiment already exists at {self.exp_dir}.")

        resumed_from_epoch: Optional[int] = None
        if state["state"] == "resumable":
            if not resume:
                raise FileExistsError(f"Resumable checkpoint exists at {self.last_ckpt_path} with resume=False.")
            resumed_from_epoch = self._load_resume_checkpoint()
            print(
                f"[RESUME] Resuming Exp #8C from epoch {resumed_from_epoch} -> next epoch {self.start_epoch}/{self.epochs} "
                f"(best_{self.primary_metric}={self.best_score:.4f} at epoch {self.best_epoch}, "
                f"alpha={self._current_alpha():.4f})."
            )
        elif state["state"] == "conflict":
            raise FileExistsError(
                f"Existing files found in {self.exp_dir} ({state['existing_files']}) "
                "without completion marker or last_checkpoint.pt."
            )
        else:
            print(
                f"[FRESH] Starting Exp #8C Gated Residual Cross-Attention training in {self.exp_dir} "
                f"(epochs={self.epochs}, encoder_lr={self.encoder_lr:.1e}, history_lr={self.history_lr:.1e}, "
                f"gate_lr={self.gate_lr:.1e}, alpha_init={self._current_alpha():.4f}, "
                f"primary={self.primary_metric}, patience={self.patience})."
            )

        self._init_csv_log()
        stopped_early = False
        last_completed_epoch = resumed_from_epoch or 0

        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            enc_lr, hist_lr, g_lr = self._get_group_lrs()

            train_loss = self._train_one_epoch()
            val_loss, y_val, p_val, val_sids, val_subjs, val_hcnts = self._evaluate_val()
            self.scheduler.step()

            alpha_val = self._current_alpha()
            val_metrics = compute_binary_metrics(y_val, p_val)
            score = float(val_metrics["auprc"] if self.primary_metric == "val_auprc" else val_metrics["auroc"])
            is_best = score > self.best_score

            if is_best:
                self.best_score = score
                self.best_epoch = epoch
                self.no_improve = 0
                val_thresholds = select_validation_thresholds(y_val, p_val)
                val_metrics = compute_binary_metrics(y_val, p_val, locked_thresholds=val_thresholds)
                self.best_val_summary = {
                    "experiment": self.config["experiment"]["name"],
                    "architecture": self.config["model"]["architecture"],
                    "best_epoch": epoch,
                    "primary_selection_metric": self.primary_metric,
                    "best_score": score,
                    "val_loss": float(val_loss),
                    "alpha_value": alpha_val,
                    "pos_weight_used": self.pos_weight_val,
                    "init_checkpoint_info": self.init_checkpoint_info,
                    "metrics": val_metrics,
                    "thresholds": val_thresholds,
                }
                _atomic_torch_save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "config": self.config,
                        "val_metrics": val_metrics,
                        "val_thresholds": val_thresholds,
                        "val_loss": val_loss,
                        "alpha_value": alpha_val,
                        "primary_selection_metric": self.primary_metric,
                        "best_score": score,
                        "init_checkpoint_info": self.init_checkpoint_info,
                    },
                    self.best_ckpt_path,
                )
                _atomic_write_json(self.best_val_summary, self.val_metrics_path)
                np.savez_compressed(
                    self.val_preds_path,
                    study_id=val_sids,
                    subject_id=val_subjs,
                    history_count=val_hcnts,
                    y_true=y_val,
                    y_prob=p_val,
                )
            else:
                self.no_improve += 1

            elapsed = time.time() - t0
            self._append_csv_log(
                {
                    "epoch": epoch,
                    "trainable_params": trainable_params,
                    "encoder_lr": f"{enc_lr:.6e}",
                    "history_lr": f"{hist_lr:.6e}",
                    "gate_lr": f"{g_lr:.6e}",
                    "alpha_value": f"{alpha_val:.6f}",
                    "train_loss": f"{train_loss:.6f}",
                    "val_loss": f"{val_loss:.6f}",
                    "val_auprc": f"{val_metrics['auprc']:.6f}",
                    "val_auroc": f"{val_metrics['auroc']:.6f}",
                    "val_brier": f"{val_metrics['brier_score']:.6f}",
                    "val_ece": f"{val_metrics['ece_10bin']:.6f}",
                    "primary_selection_metric": self.primary_metric,
                    "is_best": int(is_best),
                    "epoch_time_sec": f"{elapsed:.2f}",
                }
            )
            self._save_last_checkpoint(epoch)
            last_completed_epoch = epoch

            best_tag = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{self.epochs:02d} | params={trainable_params:,} | "
                f"enc_lr={enc_lr:.1e} | hist_lr={hist_lr:.1e} | alpha={alpha_val:+.4f} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"AUPRC={val_metrics['auprc']:.4f} | AUROC={val_metrics['auroc']:.4f} | "
                f"{elapsed:.1f}s{best_tag}",
                flush=True,
            )

            if self.no_improve >= self.patience:
                stopped_early = True
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(primary={self.primary_metric}, best={self.best_score:.4f} at epoch {self.best_epoch}).",
                    flush=True,
                )
                break

        completion_info = {
            "status": "completed",
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "experiment": self.config["experiment"]["name"],
            "architecture": self.config["model"]["architecture"],
            "primary_selection_metric": self.primary_metric,
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "best_alpha": self.best_val_summary.get("alpha_value"),
            "final_alpha": self._current_alpha(),
            "last_epoch": last_completed_epoch,
            "stopped_early": stopped_early,
            "resumed_from_epoch": resumed_from_epoch,
            "init_checkpoint_info": self.init_checkpoint_info,
        }
        _atomic_write_json(completion_info, self.completed_marker_path)

        result = dict(self.best_val_summary)
        result["run_status"] = "resumed_completed" if resumed_from_epoch is not None else "fresh_completed"
        result["completion_info"] = completion_info
        return result
