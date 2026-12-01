"""
Two-Stage Differential Learning-Rate Trainer for Exp #9A (`IndexOnlyMLPResNet18`).

Reproduces Exp #8A's two-stage training strategy identically on index-only ECG input:
  - Stage 1 (epochs 1..3):  Freeze `model.encoder` (requires_grad=False + encoder.eval()
                            so BN running stats stay frozen); train `mlp_head` only @ LR=3e-4.
  - Stage 2 (epochs 4..30): Unfreeze `model.encoder`; 2-group AdamW with disjoint full-coverage
                            groups: `encoder` @ 3e-5, `mlp_head` @ 1e-4 + CosineAnnealingLR.
  - pos_weight=1.0, AMP, grad clip=1.0, early stopping patience=7, primary metric=val_auprc.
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


EXP9A_LOG_FIELDNAMES = [
    "epoch",
    "stage",
    "trainable_params",
    "encoder_lr",
    "mlp_lr",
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


def get_index_encoder_and_head_params(
    model: nn.Module,
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Return disjoint, exhaustive `(encoder_params, mlp_head_params)` lists."""
    enc_params = list(model.encoder.parameters())
    head_params = list(model.mlp_head.parameters())

    enc_ids = [id(p) for p in enc_params]
    head_ids = [id(p) for p in head_params]
    all_ids = [id(p) for p in model.parameters()]

    combined = enc_ids + head_ids
    if len(combined) != len(set(combined)):
        raise RuntimeError("Duplicate parameter detected between encoder and mlp_head!")
    if set(combined) != set(all_ids):
        missing = set(all_ids) - set(combined)
        extra = set(combined) - set(all_ids)
        raise RuntimeError(f"Parameter group coverage mismatch: missing={len(missing)}, extra={len(extra)}")

    return enc_params, head_params


def build_index_stage1_optimizer(
    model: nn.Module,
    stage1_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    enc_params, head_params = get_index_encoder_and_head_params(model)
    for p in enc_params:
        p.requires_grad = False
    for p in head_params:
        p.requires_grad = True
    return torch.optim.AdamW(
        [
            {
                "name": "mlp_head",
                "params": head_params,
                "lr": float(stage1_lr),
                "weight_decay": float(weight_decay),
            }
        ]
    )


def build_index_stage2_optimizer(
    model: nn.Module,
    encoder_lr: float,
    mlp_lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    enc_params, head_params = get_index_encoder_and_head_params(model)
    for p in enc_params + head_params:
        p.requires_grad = True
    return torch.optim.AdamW(
        [
            {
                "name": "encoder",
                "params": enc_params,
                "lr": float(encoder_lr),
                "weight_decay": float(weight_decay),
            },
            {
                "name": "mlp_head",
                "params": head_params,
                "lr": float(mlp_lr),
                "weight_decay": float(weight_decay),
            },
        ]
    )


class TwoStageIndexTrainer:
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
        self.stage1_epochs = int(t_cfg.get("stage1_epochs", 3))
        self.stage1_lr = float(t_cfg.get("stage1_lr", 3e-4))
        self.stage2_encoder_lr = float(t_cfg.get("stage2_encoder_lr", 3e-5))
        self.stage2_mlp_lr = float(t_cfg.get("stage2_mlp_lr", 1e-4))
        self.weight_decay = float(t_cfg.get("weight_decay", 1e-4))
        self.min_lr = float(t_cfg.get("min_lr", 1e-6))
        self.grad_clip_norm = float(t_cfg.get("grad_clip_norm", 1.0))
        self.patience = int(t_cfg.get("early_stopping_patience", 7))
        self.use_amp = bool(t_cfg.get("use_amp", True)) and (device.type == "cuda")

        self.primary_metric = str(t_cfg.get("primary_selection_metric", "val_auprc"))
        if self.primary_metric not in ("val_auprc", "val_auroc"):
            raise ValueError(f"Unsupported primary_selection_metric: {self.primary_metric}")

        pos_weight_val = t_cfg.get("pos_weight", 1.0)
        self.pos_weight_val = 1.0 if (pos_weight_val is None or str(pos_weight_val).lower() == "none") else float(pos_weight_val)
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(self.pos_weight_val, dtype=torch.float32, device=device)
        )

        self.stage = 1
        self.optimizer: Optional[torch.optim.AdamW] = None
        self.scheduler: Optional[torch.optim.lr_scheduler.CosineAnnealingLR] = None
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
        self.best_stage = -1
        self.no_improve = 0
        self.best_val_summary: Dict[str, Any] = {}

    def _enter_stage1(self) -> None:
        self.stage = 1
        self.optimizer = build_index_stage1_optimizer(
            self.model, stage1_lr=self.stage1_lr, weight_decay=self.weight_decay
        )
        self.scheduler = None
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(
            f"[STAGE 1] Frozen encoder (requires_grad=False, eval mode) | "
            f"trainable_params={n_train:,} | mlp_lr={self.stage1_lr:.2e} for epochs 1..{self.stage1_epochs}",
            flush=True,
        )

    def _enter_stage2(self) -> None:
        self.stage = 2
        self.optimizer = build_index_stage2_optimizer(
            self.model,
            encoder_lr=self.stage2_encoder_lr,
            mlp_lr=self.stage2_mlp_lr,
            weight_decay=self.weight_decay,
        )
        stage2_epochs = max(self.epochs - self.stage1_epochs, 1)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=stage2_epochs, eta_min=self.min_lr
        )
        n_train = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(
            f"[STAGE 2] Unfroze encoder (end-to-end) | trainable_params={n_train:,} | "
            f"encoder_lr={self.stage2_encoder_lr:.2e}, mlp_lr={self.stage2_mlp_lr:.2e} "
            f"(CosineAnnealingLR T_max={stage2_epochs})",
            flush=True,
        )

    def _get_group_lrs(self) -> Tuple[float, float]:
        assert self.optimizer is not None
        lrs = {g.get("name", str(i)): float(g["lr"]) for i, g in enumerate(self.optimizer.param_groups)}
        return lrs.get("encoder", 0.0), lrs.get("mlp_head", 0.0)

    def _train_one_epoch(self) -> float:
        assert self.optimizer is not None
        self.model.train()
        if self.stage == 1:
            # Keep encoder BatchNorm running stats frozen during Stage 1
            self.model.encoder.eval()

        total_loss = 0.0
        total_n = 0

        for batch in self.train_loader:
            x = batch["waveform"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)
            bsz = int(y.shape[0])

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            if self.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                trainable = [p for p in self.model.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(trainable, self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.item()) * bsz
            total_n += bsz

        return total_loss / max(total_n, 1)

    @torch.no_grad()
    def _evaluate_val(self) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self.model.eval()
        total_loss = 0.0
        total_n = 0
        all_logits: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []
        all_study_ids: List[np.ndarray] = []

        for batch in self.val_loader:
            x = batch["waveform"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)
            bsz = int(y.shape[0])

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x)
                loss = self.criterion(logits, y)

            total_loss += float(loss.item()) * bsz
            total_n += bsz
            all_logits.append(logits.detach().float().cpu().numpy())
            all_labels.append(y.detach().float().cpu().numpy())
            all_study_ids.append(np.asarray(batch["study_id"], dtype=str))

        logits_np = np.concatenate(all_logits, axis=0)
        labels_np = np.concatenate(all_labels, axis=0).astype(np.int64)
        study_ids_np = np.concatenate(all_study_ids, axis=0)
        probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -40.0, 40.0)))
        return total_loss / max(total_n, 1), labels_np, logits_np, probs_np, study_ids_np

    def _init_csv_log(self) -> None:
        if not os.path.exists(self.log_csv_path):
            with open(self.log_csv_path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=EXP9A_LOG_FIELDNAMES).writeheader()

    def _append_csv_log(self, row: Dict[str, Any]) -> None:
        with open(self.log_csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=EXP9A_LOG_FIELDNAMES).writerow(row)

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
            writer = csv.DictWriter(f, fieldnames=EXP9A_LOG_FIELDNAMES)
            writer.writeheader()
            writer.writerows(kept)
        os.replace(tmp_path, self.log_csv_path)

    def _save_last_checkpoint(self, epoch: int) -> None:
        assert self.optimizer is not None
        state = {
            "epoch": epoch,
            "stage": self.stage,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state_dict": self.scaler.state_dict(),
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "best_stage": self.best_stage,
            "no_improve": self.no_improve,
            "best_val_summary": self.best_val_summary,
            "primary_selection_metric": self.primary_metric,
            "config": self.config,
            "init_checkpoint_info": self.init_checkpoint_info,
        }
        _atomic_torch_save(state, self.last_ckpt_path)

    def _load_resume_checkpoint(self) -> int:
        ckpt = torch.load(self.last_ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        saved_stage = int(ckpt.get("stage", 1))
        if saved_stage == 1:
            self._enter_stage1()
        else:
            self._enter_stage2()
        assert self.optimizer is not None
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler is not None and ckpt.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict"):
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.best_score = float(ckpt.get("best_score", -float("inf")))
        self.best_epoch = int(ckpt.get("best_epoch", -1))
        self.best_stage = int(ckpt.get("best_stage", -1))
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
                    f"[SKIP] Completed Exp #9A run exists in {self.exp_dir} "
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
                f"[RESUME] Resuming Exp #9A from epoch {resumed_from_epoch} -> next epoch {self.start_epoch}/{self.epochs} "
                f"(best_{self.primary_metric}={self.best_score:.4f} at epoch {self.best_epoch})."
            )
        elif state["state"] == "conflict":
            raise FileExistsError(
                f"Existing files found in {self.exp_dir} ({state['existing_files']}) "
                "without completion marker or last_checkpoint.pt."
            )
        else:
            print(
                f"[FRESH] Starting Exp #9A Index-Only MLP Two-Stage training in {self.exp_dir} "
                f"(epochs={self.epochs}, stage1={self.stage1_epochs}, primary={self.primary_metric}, patience={self.patience})."
            )
            self._enter_stage1()

        self._init_csv_log()
        stopped_early = False
        last_completed_epoch = resumed_from_epoch or 0

        for epoch in range(self.start_epoch, self.epochs + 1):
            if epoch == self.stage1_epochs + 1 and self.stage == 1:
                self._enter_stage2()

            t0 = time.time()
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            enc_lr, mlp_lr = self._get_group_lrs()

            train_loss = self._train_one_epoch()
            val_loss, y_val, logits_val, p_val, val_sids = self._evaluate_val()
            if self.scheduler is not None:
                self.scheduler.step()

            val_metrics = compute_binary_metrics(y_val, p_val)
            score = float(val_metrics["auprc"] if self.primary_metric == "val_auprc" else val_metrics["auroc"])
            is_best = score > self.best_score

            if is_best:
                self.best_score = score
                self.best_epoch = epoch
                self.best_stage = self.stage
                self.no_improve = 0
                val_thresholds = select_validation_thresholds(y_val, p_val)
                val_metrics = compute_binary_metrics(y_val, p_val, locked_thresholds=val_thresholds)
                self.best_val_summary = {
                    "experiment": self.config["experiment"]["name"],
                    "architecture": self.config["model"]["architecture"],
                    "best_epoch": epoch,
                    "best_stage": self.stage,
                    "primary_selection_metric": self.primary_metric,
                    "best_score": score,
                    "best_val_auprc": float(val_metrics["auprc"]),
                    "val_loss": float(val_loss),
                    "pos_weight_used": self.pos_weight_val,
                    "locked_thresholds": val_thresholds,
                    "init_checkpoint_info": self.init_checkpoint_info,
                    "metrics": val_metrics,
                }
                _atomic_torch_save(
                    {
                        "epoch": epoch,
                        "stage": self.stage,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict() if self.optimizer is not None else None,
                        "config": self.config,
                        "val_metrics": val_metrics,
                        "val_thresholds": val_thresholds,
                        "val_loss": val_loss,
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
                    y_true=y_val,
                    y_logit=logits_val,
                    y_prob=p_val,
                )
            else:
                self.no_improve += 1

            elapsed = time.time() - t0
            self._append_csv_log(
                {
                    "epoch": epoch,
                    "stage": self.stage,
                    "trainable_params": trainable_params,
                    "encoder_lr": f"{enc_lr:.6e}",
                    "mlp_lr": f"{mlp_lr:.6e}",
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
                f"Epoch {epoch:02d}/{self.epochs:02d} [S{self.stage}] | params={trainable_params:,} | "
                f"enc_lr={enc_lr:.1e} | mlp_lr={mlp_lr:.1e} | train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | AUPRC={val_metrics['auprc']:.4f} | "
                f"AUROC={val_metrics['auroc']:.4f} | {elapsed:.1f}s{best_tag}",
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
            "best_stage": self.best_stage,
            "best_score": self.best_score,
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
