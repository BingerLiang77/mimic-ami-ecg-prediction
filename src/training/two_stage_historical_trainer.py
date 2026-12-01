"""
Two-Stage Differential Learning-Rate Trainer for Exp #8A (`HistoricalCrossAttentionECGModel`).

Stage 1 (epochs 1..stage1_epochs):
  - Freeze `model.encoder` (requires_grad=False and encoder.eval() so BN stats stay frozen).
  - Train ONLY `time_mlp`, `cross_attn`, and `classifier` at `stage1_lr` (default 3e-4).

Stage 2 (epochs stage1_epochs+1..epochs):
  - Unfreeze `model.encoder` (all 10,116,993 parameters trainable).
  - Use explicit two-group AdamW optimizer with verified disjoint full-coverage parameter groups:
      * group 'encoder'     : `stage2_encoder_lr` (default 3e-5)
      * group 'fusion_head' : `stage2_fusion_lr`  (default 1e-4)
  - CosineAnnealingLR over Stage 2 epochs.

Preserves atomic checkpointing, resumable-state saving, completed-run skip, Drive FUSE safety,
pos_weight=1.0, AMP, gradient clipping, and val_auprc checkpoint selection / early stopping.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds
from src.training.historical_trainer import evaluate_historical_model_on_loader
from src.training.trainer import (
    BEST_CKPT_NAME,
    COMPLETION_MARKER_NAME,
    FINAL_CKPT_NAME,
    RESUME_CKPT_NAME,
    TRAINING_LOG_NAME,
    VAL_METRICS_NAME,
    _atomic_torch_save,
    _atomic_write_csv,
    _atomic_write_json,
    _capture_rng_states,
    _deduplicate_history,
    _restore_rng_states,
    inspect_experiment_state,
)

TWO_STAGE_LOG_FIELDNAMES: List[str] = [
    "epoch",
    "stage",
    "trainable_params",
    "encoder_lr",
    "fusion_lr",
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


def get_encoder_and_fusion_params(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """
    Partition ALL model parameters into two strictly disjoint, exhaustive lists:
      - encoder_params: `model.encoder.parameters()`
      - fusion_params : `time_mlp`, `cross_attn`, and `classifier` parameters
    """
    encoder_params = list(model.encoder.parameters())
    fusion_params = (
        list(model.time_mlp.parameters())
        + list(model.cross_attn.parameters())
        + list(model.classifier.parameters())
    )

    enc_ids = {id(p) for p in encoder_params}
    fus_ids = {id(p) for p in fusion_params}
    all_ids = {id(p) for p in model.parameters()}

    overlap = enc_ids & fus_ids
    if overlap:
        raise RuntimeError(f"Duplicate parameters across encoder and fusion groups: {len(overlap)}")
    missing = all_ids - (enc_ids | fus_ids)
    extra = (enc_ids | fus_ids) - all_ids
    if missing or extra:
        raise RuntimeError(f"Parameter partition mismatch: missing={len(missing)}, extra={len(extra)}")

    return encoder_params, fusion_params


def build_stage1_optimizer(
    model: nn.Module,
    stage1_lr: float = 3e-4,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Freeze encoder and build Stage 1 AdamW over fusion modules only."""
    encoder_params, fusion_params = get_encoder_and_fusion_params(model)
    for p in encoder_params:
        p.requires_grad = False
    for p in fusion_params:
        p.requires_grad = True
    return torch.optim.AdamW(
        [{"name": "fusion_head", "params": fusion_params, "lr": float(stage1_lr)}],
        weight_decay=float(weight_decay),
    )


def build_stage2_optimizer(
    model: nn.Module,
    encoder_lr: float = 3e-5,
    fusion_lr: float = 1e-4,
    weight_decay: float = 1e-4,
) -> torch.optim.Optimizer:
    """Unfreeze encoder and build Stage 2 differential-LR AdamW with 2 disjoint parameter groups."""
    encoder_params, fusion_params = get_encoder_and_fusion_params(model)
    for p in encoder_params:
        p.requires_grad = True
    for p in fusion_params:
        p.requires_grad = True
    return torch.optim.AdamW(
        [
            {"name": "encoder", "params": encoder_params, "lr": float(encoder_lr)},
            {"name": "fusion_head", "params": fusion_params, "lr": float(fusion_lr)},
        ],
        weight_decay=float(weight_decay),
    )


class TwoStageHistoricalTrainer:
    """Two-stage differential-LR trainer for HistoricalCrossAttentionECGModel."""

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
        self.exp_dir = os.path.abspath(exp_dir)
        self.device = device
        self.init_checkpoint_info = init_checkpoint_info or {}
        os.makedirs(self.exp_dir, exist_ok=True)

        t_cfg = config.get("training", {})
        self.epochs = int(t_cfg.get("epochs", 30))
        self.stage1_epochs = int(t_cfg.get("stage1_epochs", 3))
        self.stage1_lr = float(t_cfg.get("stage1_lr", 3e-4))
        self.stage2_encoder_lr = float(t_cfg.get("stage2_encoder_lr", 3e-5))
        self.stage2_fusion_lr = float(t_cfg.get("stage2_fusion_lr", 1e-4))
        self.weight_decay = float(t_cfg.get("weight_decay", 1e-4))
        self.max_grad_norm = float(t_cfg.get("max_grad_norm", 1.0))
        self.use_amp = bool(t_cfg.get("use_amp", True)) and (device.type == "cuda")
        self.primary_metric = str(t_cfg.get("primary_selection_metric", "val_auprc"))
        self.patience = int(t_cfg.get("early_stopping_patience", 7))

        pos_mode = t_cfg.get("pos_weight_mode", "none")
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
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.current_stage: int = 0
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None

    def _enter_stage1(self) -> None:
        self.current_stage = 1
        self.optimizer = build_stage1_optimizer(
            self.model, stage1_lr=self.stage1_lr, weight_decay=self.weight_decay
        )
        self.scheduler = None
        n_tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(
            f"[STAGE 1] Frozen encoder (requires_grad=False, eval mode) | "
            f"trainable_params={n_tr:,} | fusion_lr={self.stage1_lr:.2e} "
            f"for epochs 1..{self.stage1_epochs}",
            flush=True,
        )

    def _enter_stage2(self) -> None:
        self.current_stage = 2
        self.optimizer = build_stage2_optimizer(
            self.model,
            encoder_lr=self.stage2_encoder_lr,
            fusion_lr=self.stage2_fusion_lr,
            weight_decay=self.weight_decay,
        )
        stage2_len = max(self.epochs - self.stage1_epochs, 1)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=stage2_len, eta_min=1e-6
        )
        n_tr = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(
            f"[STAGE 2] Unfroze encoder (end-to-end) | trainable_params={n_tr:,} | "
            f"encoder_lr={self.stage2_encoder_lr:.2e}, fusion_lr={self.stage2_fusion_lr:.2e} "
            f"(CosineAnnealingLR T_max={stage2_len})",
            flush=True,
        )

    def _get_current_lrs(self) -> Tuple[float, float]:
        assert self.optimizer is not None
        if self.current_stage == 1:
            return 0.0, float(self.optimizer.param_groups[0]["lr"])
        lr_map = {g.get("name", str(i)): float(g["lr"]) for i, g in enumerate(self.optimizer.param_groups)}
        return lr_map["encoder"], lr_map["fusion_head"]

    def _train_one_epoch(self) -> float:
        assert self.optimizer is not None
        self.model.train()
        if self.current_stage == 1:
            # Keep pretrained encoder BN running stats frozen during Stage 1 warmup
            self.model.encoder.eval()

        total_loss = 0.0
        total_count = 0
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        for batch in self.train_loader:
            x_idx = batch["index_waveform"].to(self.device, non_blocking=True)
            x_hist = batch["hist_waveforms"].to(self.device, non_blocking=True)
            h_days = batch["hist_days"].to(self.device, non_blocking=True)
            h_mask = batch["hist_mask"].to(self.device, non_blocking=True)
            y = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=self.use_amp):
                logits = self.model(x_idx, x_hist, h_days, h_mask)
                loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            if self.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(trainable_params, self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            bs = int(y.shape[0])
            total_loss += float(loss.item()) * bs
            total_count += bs

        return total_loss / max(total_count, 1)

    def _load_resumable_checkpoint(self, resume_ckpt_path: str) -> Dict[str, Any]:
        ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        saved_stage = int(ckpt["stage"])
        if saved_stage == 1:
            self._enter_stage1()
        else:
            self._enter_stage2()

        self.model.load_state_dict(ckpt["model_state_dict"])
        assert self.optimizer is not None
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        _restore_rng_states(ckpt.get("rng_states"))
        return ckpt

    def fit(self, skip_if_completed: bool = True, resume: bool = True) -> Dict[str, Any]:
        log_csv = os.path.join(self.exp_dir, TRAINING_LOG_NAME)
        best_ckpt_path = os.path.join(self.exp_dir, BEST_CKPT_NAME)
        final_ckpt_path = os.path.join(self.exp_dir, FINAL_CKPT_NAME)
        resume_ckpt_path = os.path.join(self.exp_dir, RESUME_CKPT_NAME)
        val_json_path = os.path.join(self.exp_dir, VAL_METRICS_NAME)
        completion_marker_path = os.path.join(self.exp_dir, COMPLETION_MARKER_NAME)
        dataset_version = self.config.get("data", {}).get("dataset_version", "waveform_preprocessed_v1")
        hist_version = self.config.get("data", {}).get("historical_dataset_version", "historical_waveforms_top3")

        run_state = inspect_experiment_state(self.exp_dir)
        state = run_state["state"]

        if state == "completed":
            if skip_if_completed:
                comp = run_state["completion_info"]
                val_summary = dict(run_state.get("validation_summary", {}))
                val_summary["run_status"] = "skipped_completed"
                val_summary["completion_info"] = comp
                print(
                    f"[SKIP] Completed run exists at {self.exp_dir} "
                    f"(best_{comp.get('primary_selection_metric')}={comp.get('best_score')} "
                    f"at epoch {comp.get('best_epoch')}).",
                    flush=True,
                )
                return val_summary
            raise FileExistsError(f"Completed experiment already exists at {self.exp_dir}.")

        if state == "conflict":
            raise FileExistsError(
                f"Existing experiment files found at {self.exp_dir} ({run_state['existing_files']}) "
                "without completion marker or resumable checkpoint."
            )

        resumed_from_epoch: Optional[int] = None
        if state == "resumable":
            if not resume:
                raise FileExistsError(f"Incomplete run exists at {self.exp_dir} and resume=False.")
            ckpt = self._load_resumable_checkpoint(resume_ckpt_path)
            resumed_from_epoch = int(ckpt["epoch"])
            start_epoch = resumed_from_epoch + 1
            best_score = float(ckpt["best_score"])
            best_val_auprc = float(ckpt.get("best_val_auprc", best_score))
            best_epoch = int(ckpt["best_epoch"])
            epochs_no_improve = int(ckpt["epochs_no_improve"])
            best_val_summary = dict(ckpt.get("best_val_summary", {}))
            history = _deduplicate_history(list(ckpt.get("history", [])), max_epoch=resumed_from_epoch)
            _atomic_write_csv(history, TWO_STAGE_LOG_FIELDNAMES, log_csv)
            print(
                f"[RESUME] Loaded {RESUME_CKPT_NAME} at epoch {resumed_from_epoch}/{self.epochs} "
                f"(stage={self.current_stage}, best_{self.primary_metric}={best_score:.4f} at epoch {best_epoch}).",
                flush=True,
            )
        else:
            start_epoch = 1
            best_score = -float("inf")
            best_val_auprc = -float("inf")
            best_epoch = 0
            epochs_no_improve = 0
            best_val_summary = {}
            history = []
            _atomic_write_csv(history, TWO_STAGE_LOG_FIELDNAMES, log_csv)
            print(
                f"[FRESH] Starting Exp #8A Two-Stage Differential-LR training in {self.exp_dir} "
                f"(epochs={self.epochs}, stage1={self.stage1_epochs}, primary={self.primary_metric}, patience={self.patience}).",
                flush=True,
            )

        last_completed_epoch = resumed_from_epoch or 0
        stop_reason = "completed_all_epochs"

        if self.patience > 0 and epochs_no_improve >= self.patience:
            stop_reason = "early_stopping"
        else:
            for epoch in range(start_epoch, self.epochs + 1):
                target_stage = 1 if epoch <= self.stage1_epochs else 2
                if target_stage == 1 and self.current_stage != 1:
                    self._enter_stage1()
                elif target_stage == 2 and self.current_stage != 2:
                    self._enter_stage2()

                t_ep = time.time()
                enc_lr, fus_lr = self._get_current_lrs()
                n_trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

                train_loss = self._train_one_epoch()
                if self.scheduler is not None:
                    self.scheduler.step()

                val_loss, y_val, p_val, _ = evaluate_historical_model_on_loader(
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
                    raise ValueError(f"Unsupported primary_selection_metric '{self.primary_metric}'.")
                score = float(metric_lookup[self.primary_metric])
                val_auprc_val = float(val_metrics["auprc"])
                if val_auprc_val > best_val_auprc:
                    best_val_auprc = val_auprc_val

                improved = score > best_score
                row = {
                    "epoch": epoch,
                    "stage": self.current_stage,
                    "trainable_params": n_trainable,
                    "encoder_lr": round(enc_lr, 8),
                    "fusion_lr": round(fus_lr, 8),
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
                history = _deduplicate_history(history + [row], max_epoch=epoch)
                _atomic_write_csv(history, TWO_STAGE_LOG_FIELDNAMES, log_csv)

                if improved:
                    best_score = score
                    best_epoch = epoch
                    epochs_no_improve = 0
                    best_val_summary = {
                        "best_epoch": epoch,
                        "best_stage": self.current_stage,
                        "primary_selection_metric": self.primary_metric,
                        "secondary_metrics": ["val_auroc", "val_brier", "val_ece"],
                        "best_score": score,
                        "best_val_auprc": best_val_auprc,
                        "val_loss": round(val_loss, 6),
                        "locked_thresholds": val_thresholds,
                        "metrics": val_metrics,
                    }
                    _atomic_torch_save(
                        {
                            "checkpoint_type": "best_model",
                            "epoch": epoch,
                            "stage": self.current_stage,
                            "primary_selection_metric": self.primary_metric,
                            "best_score": score,
                            "best_val_auprc": best_val_auprc,
                            "model_state_dict": self.model.state_dict(),
                            "config": self.config,
                            "dataset_version": dataset_version,
                            "historical_dataset_version": hist_version,
                            "init_checkpoint_info": self.init_checkpoint_info,
                            "validation_summary": best_val_summary,
                        },
                        best_ckpt_path,
                    )
                    _atomic_write_json(best_val_summary, val_json_path)
                else:
                    epochs_no_improve += 1

                last_completed_epoch = epoch
                assert self.optimizer is not None
                _atomic_torch_save(
                    {
                        "checkpoint_type": "resumable_latest",
                        "epoch": epoch,
                        "stage": self.current_stage,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
                        "scaler_state_dict": self.scaler.state_dict(),
                        "primary_selection_metric": self.primary_metric,
                        "best_score": best_score,
                        "best_val_auprc": best_val_auprc,
                        "best_epoch": best_epoch,
                        "epochs_no_improve": epochs_no_improve,
                        "rng_states": _capture_rng_states(),
                        "history": history,
                        "best_val_summary": best_val_summary,
                        "config": self.config,
                        "dataset_version": dataset_version,
                        "historical_dataset_version": hist_version,
                    },
                    resume_ckpt_path,
                )

                mark = " *BEST*" if improved else ""
                print(
                    f"Epoch {epoch:02d}/{self.epochs:02d} [S{self.current_stage}] | "
                    f"params={n_trainable:,} | enc_lr={enc_lr:.1e} | fus_lr={fus_lr:.1e} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                    f"AUPRC={val_metrics['auprc']:.4f} | AUROC={val_metrics['auroc']:.4f} | "
                    f"{ep_sec:.1f}s{mark}",
                    flush=True,
                )

                if self.patience > 0 and epochs_no_improve >= self.patience:
                    stop_reason = "early_stopping"
                    print(
                        f"Early stopping triggered at epoch {epoch} "
                        f"(primary={self.primary_metric}, best={best_score:.4f} at epoch {best_epoch}).",
                        flush=True,
                    )
                    break

        _atomic_torch_save(
            {
                "checkpoint_type": "final_model",
                "epoch": last_completed_epoch,
                "stage": self.current_stage,
                "best_epoch": best_epoch,
                "primary_selection_metric": self.primary_metric,
                "best_score": best_score,
                "best_val_auprc": best_val_auprc,
                "model_state_dict": self.model.state_dict(),
                "config": self.config,
                "dataset_version": dataset_version,
                "historical_dataset_version": hist_version,
            },
            final_ckpt_path,
        )

        completion_info = {
            "status": "completed",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "stop_reason": stop_reason,
            "final_epoch": last_completed_epoch,
            "final_stage": self.current_stage,
            "planned_epochs": self.epochs,
            "stage1_epochs": self.stage1_epochs,
            "primary_selection_metric": self.primary_metric,
            "best_epoch": best_epoch,
            "best_score": best_score,
            "best_val_auprc": best_val_auprc,
            "best_val_auroc": best_val_summary.get("metrics", {}).get("auroc"),
            "best_checkpoint": BEST_CKPT_NAME,
            "final_checkpoint": FINAL_CKPT_NAME,
            "resumable_checkpoint": RESUME_CKPT_NAME,
            "resumed_from_epoch": resumed_from_epoch,
            "dataset_version": dataset_version,
            "historical_dataset_version": hist_version,
            "init_checkpoint_info": self.init_checkpoint_info,
        }
        _atomic_write_json(completion_info, completion_marker_path)

        result = dict(best_val_summary)
        result["run_status"] = "resumed_completed" if resumed_from_epoch is not None else "fresh_completed"
        result["completion_info"] = completion_info
        return result
