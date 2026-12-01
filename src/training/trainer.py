"""
Training and validation engine for the 1D ResNet-18 ECG baseline.

Supports CUDA GPU (Google Colab, with optional AMP), Apple MPS, and CPU.
Writes atomic checkpoints (`last_checkpoint.pt`, `best_model.pt`, `final_model.pt`),
`training_log.csv`, `validation_metrics.json`, and `training_completed.json`
directly to the experiment output directory (e.g., Google Drive).

Resumable / skip behavior:
  - Completed run (`training_completed.json` present): skip training by default, load & report existing results.
  - Incomplete run (`last_checkpoint.pt` present): automatically resume from the last completed epoch.
  - Conflict (existing results without completion marker or resumable checkpoint): raise FileExistsError (never silently overwrite).
  - Fresh directory: start a new run from epoch 1.
"""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import tempfile
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds

BEST_CKPT_NAME = "best_model.pt"
FINAL_CKPT_NAME = "final_model.pt"
RESUME_CKPT_NAME = "last_checkpoint.pt"
COMPLETION_MARKER_NAME = "training_completed.json"
TRAINING_LOG_NAME = "training_log.csv"
VAL_METRICS_NAME = "validation_metrics.json"

LOG_FIELDNAMES: List[str] = [
    "epoch",
    "lr",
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


def select_torch_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _is_google_drive_fuse(path: str) -> bool:
    return os.path.abspath(path).startswith("/content/drive/")


def _safe_atomic_replace(tmp_path: str, target_path: str, retries: int = 4) -> None:
    """Replace target_path with tmp_path, retrying transient Google Drive FUSE ENOENT/OSError."""
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            os.replace(tmp_path, target_path)
            return
        except OSError as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(0.5 * (2 ** attempt))
    if last_err is not None:
        raise last_err


def _atomic_torch_save(payload: Dict[str, Any], target_path: str) -> None:
    """
    Atomically save a PyTorch checkpoint.
    On Google Drive FUSE (`/content/drive/...`), serializes to fast local temp storage first
    and retries rename/copy to avoid Drive FUSE `fsync` + `os.replace` ENOENT races.
    """
    target_path = os.path.abspath(target_path)
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)

    if _is_google_drive_fuse(target_path):
        fd, local_tmp = tempfile.mkstemp(prefix="ecg_ckpt_", suffix=".pt")
        os.close(fd)
        drive_tmp = os.path.join(target_dir, f".{os.path.basename(target_path)}.tmp.{os.getpid()}")
        try:
            torch.save(payload, local_tmp)
            try:
                shutil.copyfile(local_tmp, drive_tmp)
                _safe_atomic_replace(drive_tmp, target_path)
            except OSError:
                # Fallback if Drive FUSE transiently drops hidden/tmp rename
                shutil.copyfile(local_tmp, target_path)
        finally:
            for p in (local_tmp, drive_tmp):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
        return

    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_json(payload: Dict[str, Any], target_path: str) -> None:
    """Atomically write JSON (with Google Drive FUSE-safe fallback)."""
    target_path = os.path.abspath(target_path)
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)
    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            if not _is_google_drive_fuse(target_path):
                os.fsync(f.fileno())
        _safe_atomic_replace(tmp_path, target_path)
    except OSError:
        if _is_google_drive_fuse(target_path):
            with open(target_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
        else:
            raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _atomic_write_csv(rows: List[Dict[str, Any]], fieldnames: List[str], target_path: str) -> None:
    """Atomically write deduplicated training log CSV (with Google Drive FUSE-safe fallback)."""
    target_path = os.path.abspath(target_path)
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)
    tmp_path = f"{target_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            f.flush()
            if not _is_google_drive_fuse(target_path):
                os.fsync(f.fileno())
        _safe_atomic_replace(tmp_path, target_path)
    except OSError:
        if _is_google_drive_fuse(target_path):
            with open(target_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)
                f.flush()
        else:
            raise
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _capture_rng_states() -> Dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and (if available) PyTorch CUDA RNG states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu().clone(),
        "torch_cuda": (
            [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }


def _restore_rng_states(rng_states: Optional[Dict[str, Any]]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states saved in a resumable checkpoint."""
    if not rng_states:
        return
    if rng_states.get("python") is not None:
        random.setstate(rng_states["python"])
    if rng_states.get("numpy") is not None:
        np.random.set_state(rng_states["numpy"])
    if rng_states.get("torch_cpu") is not None:
        cpu_state = rng_states["torch_cpu"]
        if not isinstance(cpu_state, torch.Tensor):
            cpu_state = torch.tensor(cpu_state, dtype=torch.uint8)
        torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
    if torch.cuda.is_available() and rng_states.get("torch_cuda") is not None:
        saved_cuda = rng_states["torch_cuda"]
        if len(saved_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in saved_cuda])


def _deduplicate_history(history: List[Dict[str, Any]], max_epoch: int) -> List[Dict[str, Any]]:
    """Keep one entry per completed epoch <= max_epoch, ordered strictly by epoch."""
    by_epoch: Dict[int, Dict[str, Any]] = {}
    for row in history:
        ep = int(row["epoch"])
        if 1 <= ep <= max_epoch:
            by_epoch[ep] = row
    return [by_epoch[ep] for ep in sorted(by_epoch.keys())]


def inspect_experiment_state(exp_dir: str) -> Dict[str, Any]:
    """
    Inspect an experiment directory to determine whether a run is:
      - 'completed': completion marker `training_completed.json` exists with status == 'completed'
      - 'resumable': incomplete run with `last_checkpoint.pt` present
      - 'conflict':  existing result artifacts present without completion marker or resumable checkpoint
      - 'fresh':     no prior checkpoints or training outputs exist
    """
    exp_dir = os.path.abspath(exp_dir)
    marker_path = os.path.join(exp_dir, COMPLETION_MARKER_NAME)
    resume_path = os.path.join(exp_dir, RESUME_CKPT_NAME)
    val_json_path = os.path.join(exp_dir, VAL_METRICS_NAME)
    best_ckpt_path = os.path.join(exp_dir, BEST_CKPT_NAME)

    if os.path.isfile(marker_path):
        with open(marker_path, "r", encoding="utf-8") as f:
            completion_info = json.load(f)
        if completion_info.get("status") == "completed":
            val_summary: Dict[str, Any] = {}
            if os.path.isfile(val_json_path):
                with open(val_json_path, "r", encoding="utf-8") as vf:
                    val_summary = json.load(vf)
            elif os.path.isfile(best_ckpt_path):
                ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                val_summary = ckpt.get("validation_summary", {})
            return {
                "state": "completed",
                "exp_dir": exp_dir,
                "completion_info": completion_info,
                "validation_summary": val_summary,
            }

    if os.path.isfile(resume_path):
        return {
            "state": "resumable",
            "exp_dir": exp_dir,
            "resume_ckpt_path": resume_path,
        }

    protected_artifacts = [
        BEST_CKPT_NAME,
        FINAL_CKPT_NAME,
        VAL_METRICS_NAME,
        TRAINING_LOG_NAME,
    ]
    existing_files = [
        name for name in protected_artifacts if os.path.isfile(os.path.join(exp_dir, name))
    ]
    if existing_files:
        return {
            "state": "conflict",
            "exp_dir": exp_dir,
            "existing_files": existing_files,
        }

    return {"state": "fresh", "exp_dir": exp_dir}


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

    def _load_resumable_checkpoint(self, resume_ckpt_path: str) -> Dict[str, Any]:
        ckpt = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        required_keys = (
            "epoch",
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "scaler_state_dict",
            "best_score",
            "best_epoch",
            "epochs_no_improve",
            "history",
        )
        missing = [k for k in required_keys if k not in ckpt]
        if missing:
            raise ValueError(
                f"Invalid resumable checkpoint {resume_ckpt_path}: missing keys {missing}. "
                f"Do not resume from {BEST_CKPT_NAME}."
            )

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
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

        run_state = inspect_experiment_state(self.exp_dir)
        state = run_state["state"]

        if state == "completed":
            if skip_if_completed:
                comp = run_state["completion_info"]
                val_summary = dict(run_state.get("validation_summary", {}))
                val_summary["run_status"] = "skipped_completed"
                val_summary["completion_info"] = comp
                print(
                    f"[SKIP] Completed run detected at {self.exp_dir} "
                    f"(final_epoch={comp.get('final_epoch')}/{comp.get('planned_epochs')}, "
                    f"stop_reason={comp.get('stop_reason')}, "
                    f"best_{comp.get('primary_selection_metric')}={comp.get('best_score')} "
                    f"at epoch {comp.get('best_epoch')}). Skipping training.",
                    flush=True,
                )
                return val_summary
            raise FileExistsError(
                f"Completed experiment already exists at {self.exp_dir}. "
                "Refusing to overwrite existing results; choose a new experiment name."
            )

        if state == "conflict":
            raise FileExistsError(
                f"Existing experiment files found at {self.exp_dir} ({run_state['existing_files']}) "
                f"without {COMPLETION_MARKER_NAME} or {RESUME_CKPT_NAME}. "
                "Refusing to silently overwrite existing results; choose a new experiment name."
            )

        resumed_from_epoch: Optional[int] = None
        if state == "resumable":
            if not resume:
                raise FileExistsError(
                    f"Incomplete run with {RESUME_CKPT_NAME} exists at {self.exp_dir} and resume=False. "
                    "Refusing to silently overwrite existing checkpoint."
                )
            ckpt = self._load_resumable_checkpoint(resume_ckpt_path)
            resumed_from_epoch = int(ckpt["epoch"])
            start_epoch = resumed_from_epoch + 1
            best_score = float(ckpt["best_score"])
            best_val_auprc = float(ckpt.get("best_val_auprc", best_score))
            best_epoch = int(ckpt["best_epoch"])
            epochs_no_improve = int(ckpt["epochs_no_improve"])
            best_val_summary = dict(ckpt.get("best_val_summary", {}))
            history = _deduplicate_history(list(ckpt.get("history", [])), max_epoch=resumed_from_epoch)
            # Rewrite CSV atomically from checkpointed history to eliminate any duplicate/stale rows
            _atomic_write_csv(history, LOG_FIELDNAMES, log_csv)
            print(
                f"[RESUME] Loaded {RESUME_CKPT_NAME} at epoch {resumed_from_epoch}/{self.epochs} "
                f"(best_{self.primary_metric}={best_score:.4f} at epoch {best_epoch}, "
                f"early_stopping_counter={epochs_no_improve}/{self.patience}). "
                f"Resuming from epoch {start_epoch}.",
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
            _atomic_write_csv(history, LOG_FIELDNAMES, log_csv)
            print(
                f"[FRESH] Starting new training run in {self.exp_dir} "
                f"(epochs={self.epochs}, primary={self.primary_metric}, patience={self.patience}).",
                flush=True,
            )

        last_completed_epoch = resumed_from_epoch or 0
        stop_reason = "completed_all_epochs"

        if self.patience > 0 and epochs_no_improve >= self.patience:
            stop_reason = "early_stopping"
        else:
            for epoch in range(start_epoch, self.epochs + 1):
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
                val_auprc_val = float(val_metrics["auprc"])
                if val_auprc_val > best_val_auprc:
                    best_val_auprc = val_auprc_val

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
                history = _deduplicate_history(history + [row], max_epoch=epoch)
                _atomic_write_csv(history, LOG_FIELDNAMES, log_csv)

                if improved:
                    best_score = score
                    best_epoch = epoch
                    epochs_no_improve = 0
                    best_val_summary = {
                        "best_epoch": epoch,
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
                            "primary_selection_metric": self.primary_metric,
                            "best_score": score,
                            "best_val_auprc": best_val_auprc,
                            "model_state_dict": self.model.state_dict(),
                            "config": self.config,
                            "dataset_version": dataset_version,
                            "validation_summary": best_val_summary,
                        },
                        best_ckpt_path,
                    )
                    _atomic_write_json(best_val_summary, val_json_path)
                else:
                    epochs_no_improve += 1

                last_completed_epoch = epoch

                # Save atomic resumable checkpoint after EVERY completed epoch (separate from best_model.pt)
                _atomic_torch_save(
                    {
                        "checkpoint_type": "resumable_latest",
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "scheduler_state_dict": self.scheduler.state_dict(),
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
                    },
                    resume_ckpt_path,
                )

                mark = " *BEST*" if improved else ""
                print(
                    f"Epoch {epoch:02d}/{self.epochs:02d} | lr={cur_lr:.2e} | "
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
                "best_epoch": best_epoch,
                "primary_selection_metric": self.primary_metric,
                "best_score": best_score,
                "best_val_auprc": best_val_auprc,
                "model_state_dict": self.model.state_dict(),
                "config": self.config,
                "dataset_version": dataset_version,
            },
            final_ckpt_path,
        )

        completion_info = {
            "status": "completed",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "stop_reason": stop_reason,
            "final_epoch": last_completed_epoch,
            "planned_epochs": self.epochs,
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
        }
        _atomic_write_json(completion_info, completion_marker_path)

        result = dict(best_val_summary)
        result["run_status"] = "resumed_completed" if resumed_from_epoch is not None else "fresh_completed"
        result["completion_info"] = completion_info
        return result
