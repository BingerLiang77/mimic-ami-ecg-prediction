#!/usr/bin/env python3
"""
v2 C5 Cohort B — End-to-End Fine-Tuning of Pretrained ECGFounder + MLP (Index-ECG Only).

Strictly runs on Google Colab NVIDIA CUDA GPU (Tesla T4; refuses CPU/MPS).
- Backbone initialized from official 12_lead_ECGFounder.pth (SHA-256 verified).
- MLP head warm-started from completed Frozen ECGFounder + MLP best_model.pt (SHA-256 & arch verified).
- Unfreezes all 30,598,896 active backbone params (excludes 66,368 unused BN params because use_bn=False).
- Separate AdamW param groups: backbone lr=1e-5->1e-7, MLP head lr=3e-4->3e-6 (constant Ep 1-3, cosine Ep 4-30).
- Recomputes embeddings every forward pass from preprocessed [B, 12, 5000] waveforms (NEVER uses frozen embedding cache).
- Zero historical ECGs, zero Test access, zero modification to Frozen experiment or cohort artifacts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from models.ecgfounder.ecgfounder_checkpoint import (
    EXPECTED_12LEAD_CHECKPOINT_SHA256,
    load_ecgfounder_pretrained_backbone,
)
from models.ecgfounder.ecgfounder_model import (
    ECGFOUNDER_12LEAD_CONFIG,
    ECGFounderAMIMLPModel,
)
from models.ecgfounder.ecgfounder_preprocessing import (
    ECGFOUNDER_CANONICAL_LEADS,
    ECGFounderPreprocessor,
)
from scripts.experiment_utils import init_experiment_dir
from src.evaluation.metrics import compute_binary_metrics, select_validation_thresholds
from src.training.trainer import (
    BEST_CKPT_NAME,
    COMPLETION_MARKER_NAME,
    FINAL_CKPT_NAME,
    TRAINING_LOG_NAME,
    VAL_METRICS_NAME,
    _atomic_torch_save,
    _atomic_write_csv,
    _atomic_write_json,
    inspect_experiment_state,
)

CACHE_VERSION = "ecgfounder_v1_official_bandpass_global_zscore"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_and_require_cuda() -> Tuple[torch.device, Dict[str, Any]]:
    cuda_ok = torch.cuda.is_available()
    info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(cuda_ok),
        "device_count": int(torch.cuda.device_count()) if cuda_ok else 0,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "gpu_total_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if cuda_ok else None
        ),
    }
    print("[CUDA CHECK]", json.dumps(info), flush=True)
    if not cuda_ok:
        raise RuntimeError(
            "NVIDIA CUDA GPU is MANDATORY for ECGFounder End-to-End Fine-Tuning (Google Colab Tesla T4). "
            "torch.cuda.is_available() == False. Refusing to fall back to CPU or Apple MPS."
        )
    return torch.device("cuda:0"), info


def _preprocess_chunk_worker(args: Tuple[np.ndarray, int, Tuple[str, ...]]) -> np.ndarray:
    chunk_wf, source_fs, source_leads = args
    preproc = ECGFounderPreprocessor()
    out = np.empty((chunk_wf.shape[0], 12, 5000), dtype=np.float32)
    for i in range(chunk_wf.shape[0]):
        out[i] = preproc(chunk_wf[i], source_fs=source_fs, source_leads=source_leads)
    return out


def verify_cohort_b_index_data(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verify frozen Cohort B Train (8,363) & Validation (1,799) index HDF5s + manifest alignment (zero Test)."""
    dcfg = cfg["data"]
    idx_dir = dcfg["index_data_dir"]
    cohort_flag = dcfg["cohort_flag"]
    frozen_cohort_dir = dcfg.get("frozen_cohort_dir")

    sha_path = os.path.join(idx_dir, "SHA256SUMS.txt")
    sha_verified = False
    if os.path.isfile(sha_path):
        exp_sha = {}
        with open(sha_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    exp_sha[parts[1]] = parts[0]
        for fn in ("train.h5", "validation.h5"):
            if fn in exp_sha:
                got = sha256_file(os.path.join(idx_dir, fn))
                assert got == exp_sha[fn], f"SHA-256 mismatch on {fn}"
        sha_verified = True

    split_meta: Dict[str, Any] = {}
    split_subs: Dict[str, set] = {}
    for sp, fn in [("train", "train.h5"), ("val", "validation.h5")]:
        p = os.path.join(idx_dir, fn)
        with h5py.File(p, "r") as hf:
            fs_val = int(hf["fs"][()])
            leads = tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["lead_names"][:])
            assert fs_val == 500 and leads == ECGFOUNDER_CANONICAL_LEADS
            sel = np.flatnonzero(hf[cohort_flag][:].astype(np.int8) == 1)
            subs = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][sel]]
            sids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][sel]]
            lbls = hf["labels"][sel].astype(np.int64)
            assert len(set(subs)) == len(subs) and len(set(sids)) == len(sids)
            split_subs[sp] = set(subs)
            split_meta[sp] = {
                "n_patients": int(len(sel)),
                "n_pos": int(lbls.sum()),
                "n_neg": int((lbls == 0).sum()),
                "prevalence": round(float(lbls.mean()), 6),
                "h5_indices": sel,
                "subject_ids": subs,
                "study_ids": sids,
                "labels": lbls,
                "fs_hz": fs_val,
                "leads": leads,
            }

    assert split_meta["train"]["n_patients"] == 8363 and split_meta["val"]["n_patients"] == 1799
    assert len(split_subs["train"] & split_subs["val"]) == 0, "Train/Val patient overlap!"

    manifest_aligned = False
    if frozen_cohort_dir and os.path.isdir(frozen_cohort_dir):
        m_path = os.path.join(frozen_cohort_dir, "cohort_B_age_sex_count_1_5_train_val.csv")
        if os.path.isfile(m_path):
            mdf = pd.read_csv(m_path, dtype={"subject_id": str, "index_study_id": str})
            for sp in ("train", "val"):
                sub_m = mdf[mdf["split"] == sp].set_index("subject_id")
                for s, sid, lbl in zip(split_meta[sp]["subject_ids"], split_meta[sp]["study_ids"], split_meta[sp]["labels"]):
                    assert str(sub_m.loc[s, "index_study_id"]) == sid and int(sub_m.loc[s, "label"]) == int(lbl)
            manifest_aligned = True

    summary = {
        "cohort_flag": cohort_flag,
        "index_ecg_only": True,
        "sha256_verified": sha_verified,
        "manifest_aligned": manifest_aligned,
        "zero_train_val_overlap": True,
        "train_n": split_meta["train"]["n_patients"],
        "train_pos": split_meta["train"]["n_pos"],
        "val_n": split_meta["val"]["n_patients"],
        "val_pos": split_meta["val"]["n_pos"],
        "test_accessed": False,
    }
    print("[DATASET VERIFIED]", json.dumps(summary), flush=True)
    return {"summary": summary, "splits": split_meta}


def prepare_preprocessed_ssd_waveforms(
    cfg: Dict[str, Any],
    data_info: Dict[str, Any],
) -> Dict[str, str]:
    """
    Precompute or reuse ECGFounder-preprocessed waveforms ([N, 12, 5000], float32) on local Colab SSD.
    NEVER caches or reuses frozen embeddings — every forward pass runs the live backbone on waveforms.
    """
    dcfg = cfg["data"]
    ssd_dir = dcfg.get("preprocessed_ssd_cache_dir", "/content/cache/ecgfounder_preprocessed_cohort_b")
    os.makedirs(ssd_dir, exist_ok=True)
    preproc_cfg = ECGFounderPreprocessor().config_dict()
    n_proc_workers = max(1, int(cfg["runtime"].get("preprocess_workers", 2)))

    out_paths: Dict[str, str] = {}
    for sp_tag, h5_fn in [("train", "train.h5"), ("val", "validation.h5")]:
        sp_meta = data_info["splits"][sp_tag]
        n_pat = sp_meta["n_patients"]
        h5_indices = sp_meta["h5_indices"]
        h5_path = os.path.join(dcfg["index_data_dir"], h5_fn)

        ssd_npy = os.path.join(ssd_dir, f"{sp_tag}_ecgfounder_preprocessed.npy")
        ssd_man = os.path.join(ssd_dir, f"{sp_tag}_cache_manifest.json")
        reuse_ssd = False
        if os.path.isfile(ssd_npy) and os.path.isfile(ssd_man):
            with open(ssd_man, "r", encoding="utf-8") as f:
                sm = json.load(f)
            if sm.get("cache_version") == CACHE_VERSION and sm.get("n_patients") == n_pat and sm.get("preprocessing_config") == preproc_cfg:
                reuse_ssd = True

        if not reuse_ssd:
            t0 = time.time()
            print(f"[PREPROC {sp_tag}] Filtering & normalizing {n_pat:,} ECGs to local SSD cache (workers={n_proc_workers}) ...", flush=True)
            mmap_arr = np.lib.format.open_memmap(ssd_npy, mode="w+", dtype=np.float32, shape=(n_pat, 12, 5000))
            idx_map = {int(hi): oi for oi, hi in enumerate(h5_indices.tolist())}
            with h5py.File(h5_path, "r") as hf:
                wf_ds = hf["waveforms"]
                total_rows = wf_ds.shape[0]
                with ProcessPoolExecutor(max_workers=n_proc_workers) as pool:
                    for c0 in range(0, total_rows, 512):
                        c1 = min(c0 + 512, total_rows)
                        hits = [hi for hi in range(c0, c1) if hi in idx_map]
                        if not hits:
                            continue
                        raw_chunk = wf_ds[c0:c1]
                        sel_raw = np.stack([raw_chunk[hi - c0] for hi in hits], axis=0)
                        sub_chunks = np.array_split(sel_raw, min(n_proc_workers, len(hits)))
                        tasks = [(sc, sp_meta["fs_hz"], sp_meta["leads"]) for sc in sub_chunks if len(sc) > 0]
                        proc_sel = np.concatenate(list(pool.map(_preprocess_chunk_worker, tasks)), axis=0)
                        for j, hi in enumerate(hits):
                            mmap_arr[idx_map[hi]] = proc_sel[j]
            mmap_arr.flush()
            del mmap_arr
            _atomic_write_json({
                "cache_version": CACHE_VERSION,
                "split": sp_tag,
                "n_patients": n_pat,
                "source_h5": h5_path,
                "preprocessing_config": preproc_cfg,
                "preprocess_sec": round(time.time() - t0, 2),
            }, ssd_man)
            print(f"[PREPROC {sp_tag}] SSD preprocessed waveform cache ready in {round(time.time() - t0, 2)}s", flush=True)
        else:
            print(f"[PREPROC {sp_tag}] Reusing verified local SSD preprocessed waveform cache: {ssd_npy}", flush=True)

        out_paths[sp_tag] = ssd_npy
    return out_paths


def build_and_initialize_finetune_model(
    cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[ECGFounderAMIMLPModel, Dict[str, Any]]:
    """
    Build ECGFounderAMIMLPModel(mode='full_finetune'), load:
      1. Backbone strictly from original 12_lead_ECGFounder.pth (SHA-256 verified).
      2. MLP head strictly from completed Frozen ECGFounder + MLP best_model.pt (SHA-256 & arch verified).
    """
    mcfg = cfg["model"]
    dcfg = cfg["data"]
    model = ECGFounderAMIMLPModel(
        mode="full_finetune",
        mlp_hidden_dim=int(mcfg["mlp_hidden_dim"]),
        mlp_dropout=float(mcfg["mlp_dropout"]),
    )
    assert model.backbone.use_bn is False and model.backbone.use_do is False, "use_bn / use_do must remain False!"

    # 1. Load official pretrained backbone (strict + bit-verified)
    bb_report = load_ecgfounder_pretrained_backbone(
        model,
        dcfg["pretrained_ckpt"],
        verify_sha256=True,
        device=device,
    )

    # 2. Load trained MLP head from Frozen ECGFounder + MLP best checkpoint
    frozen_ckpt_path = dcfg["frozen_mlp_init_ckpt"]
    if not os.path.isfile(frozen_ckpt_path):
        raise FileNotFoundError(f"Frozen ECGFounder MLP best checkpoint not found: {frozen_ckpt_path}")
    frozen_sha = sha256_file(frozen_ckpt_path)
    exp_frozen_sha = dcfg.get("expected_frozen_mlp_ckpt_sha256")
    if exp_frozen_sha and frozen_sha != exp_frozen_sha:
        raise RuntimeError(f"Frozen MLP checkpoint SHA-256 mismatch: {frozen_sha} != {exp_frozen_sha}")

    f_ck = torch.load(frozen_ckpt_path, map_location="cpu", weights_only=False)
    head_cfg = f_ck.get("mlp_head_config", {})
    assert head_cfg.get("in_dim") == 1024 and head_cfg.get("hidden_dim") == int(mcfg["mlp_hidden_dim"])
    assert abs(float(head_cfg.get("dropout", -1)) - float(mcfg["mlp_dropout"])) < 1e-6
    assert head_cfg.get("activation") == "ReLU" and head_cfg.get("output_dim") == 1
    assert "mlp_head_state_dict" in f_ck, "Missing mlp_head_state_dict in frozen checkpoint!"

    head_sd = f_ck["mlp_head_state_dict"]
    model.mlp_head.load_state_dict(head_sd, strict=True)
    for k, v in head_sd.items():
        assert torch.equal(model.mlp_head.state_dict()[k].detach().cpu(), v.cpu()), f"Head tensor mismatch: {k}"

    model.set_mode("full_finetune")
    model.to(device)
    ps = model.parameter_summary()
    assert ps["backbone_trainable_params"] == 30598896, f"Expected 30,598,896 trainable backbone params, got {ps}"
    assert ps["backbone_unused_bn_params"] == 66368, f"Expected 66,368 unused BN params, got {ps}"
    assert ps["mlp_head_trainable_params"] == 262657, f"Expected 262,657 trainable MLP params, got {ps}"

    init_report = {
        "pretrained_backbone_report": bb_report,
        "frozen_mlp_init_checkpoint": {
            "path": frozen_ckpt_path,
            "sha256": frozen_sha,
            "source_epoch": int(f_ck.get("epoch", -1)),
            "mlp_head_config": head_cfg,
            "strict_load_and_bit_verified": True,
        },
        "backbone_use_bn": model.backbone.use_bn,
        "backbone_use_do": model.backbone.use_do,
        "parameter_summary": ps,
    }
    return model, init_report


def build_finetune_optimizer_and_scheduler(
    model: ECGFounderAMIMLPModel,
    tr_cfg: Dict[str, Any],
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    """
    Separate AdamW parameter groups:
      - Group 0 (`backbone`): active backbone params only (`requires_grad=True`), lr=1e-5 -> 1e-7
      - Group 1 (`mlp_head`): MLP head params, lr=3e-4 -> 3e-6
    Schedule:
      - Epochs 1..3: constant initial LRs
      - Epochs 4..30: cosine annealing (T_max=27) down to 1% of initial LR (1e-7 and 3e-6)
    """
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    hd_params = [p for p in model.mlp_head.parameters() if p.requires_grad]
    assert sum(p.numel() for p in bb_params) == 30598896
    assert sum(p.numel() for p in hd_params) == 262657

    bb_lr = float(tr_cfg["backbone_lr"])
    bb_min = float(tr_cfg["backbone_eta_min"])
    hd_lr = float(tr_cfg["head_lr"])
    hd_min = float(tr_cfg["head_eta_min"])
    wd = float(tr_cfg["weight_decay"])
    const_ep = int(tr_cfg.get("constant_lr_epochs", 3))
    t_max = max(int(tr_cfg["epochs"]) - const_ep, 1)

    optimizer = torch.optim.AdamW(
        [
            {"name": "backbone", "params": bb_params, "lr": bb_lr, "weight_decay": wd},
            {"name": "mlp_head", "params": hd_params, "lr": hd_lr, "weight_decay": wd},
        ]
    )

    def make_lr_lambda(init_lr: float, min_lr: float):
        min_ratio = min_lr / init_lr

        def lr_fn(step_idx: int) -> float:
            # step_idx = 0,1,2 correspond to epochs 1,2,3 (constant)
            if step_idx < const_ep:
                return 1.0
            # step_idx = 3..29 -> t = 0..26 (or 1..27 on completion); use t = min(step_idx - const_ep + 1, t_max)
            t = min(step_idx - const_ep + 1, t_max)
            cos_val = 0.5 * (1.0 + math.cos(math.pi * t / t_max))
            return min_ratio + (1.0 - min_ratio) * cos_val

        return lr_fn

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[make_lr_lambda(bb_lr, bb_min), make_lr_lambda(hd_lr, hd_min)],
    )
    return optimizer, scheduler


def run_gpu_memory_and_gradient_smoke_test(
    cfg: Dict[str, Any],
    ssd_paths: Dict[str, str],
    data_info: Dict[str, Any],
    device: torch.device,
) -> Tuple[int, int, Dict[str, Any]]:
    """
    Mandatory Section 7 & 10 pre-training smoke test on cuda:0:
      - Tests candidate batch sizes [16, 32] (full forward + backward + optimizer.step() under AMP).
      - Selects largest safe batch size with peak VRAM <= max_safe_vram_gb (11.5 GB on 14.56 GB T4).
      - Verifies active backbone & MLP gradients are nonzero & finite, unused BN grads == 0,
        both backbone & MLP weights actually change after optimizer.step(), output shape [B, 1].
      - Also verifies eval_batch_size (128, falling back to 64 if needed).
    """
    print("[SMOKE TEST] Running end-to-end GPU memory & gradient verification on cuda:0 ...", flush=True)
    tr_cfg = cfg["training"]
    rt_cfg = cfg["runtime"]
    use_amp = bool(tr_cfg.get("use_amp", True))
    max_safe_gb = float(rt_cfg.get("max_safe_vram_gb", 11.5))
    candidates = [int(b) for b in rt_cfg.get("candidate_train_batch_sizes", [16, 32])]

    wf_mm = np.load(ssd_paths["train"], mmap_mode="r")
    lbls = data_info["splits"]["train"]["labels"]

    bs_benchmarks: List[Dict[str, Any]] = []
    chosen_bs = candidates[0]
    chosen_grad_report: Dict[str, Any] = {}

    for bs in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            tmp_model, _ = build_and_initialize_finetune_model(cfg, device)
            tmp_model.train()
            assert tmp_model.backbone.training and tmp_model.mlp_head.training

            bb_snap = {k: v.detach().cpu().clone() for k, v in tmp_model.backbone.state_dict().items()}
            hd_snap = {k: v.detach().cpu().clone() for k, v in tmp_model.mlp_head.state_dict().items()}

            opt, _ = build_finetune_optimizer_and_scheduler(tmp_model, tr_cfg)
            crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(tr_cfg["pos_weight"]), device=device))
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            xb = torch.from_numpy(np.ascontiguousarray(wf_mm[:bs])).to(device)
            yb = torch.from_numpy(lbls[:bs].astype(np.float32)).to(device).unsqueeze(1)

            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits, emb = tmp_model(xb, return_embedding=True)
                loss = crit(logits, yb)
            assert tuple(logits.shape) == (bs, 1) and tuple(emb.shape) == (bs, 1024)
            assert bool(torch.isfinite(logits).all().item()) and bool(torch.isfinite(loss).item())

            scaler.scale(loss).backward()
            scaler.unscale_(opt)

            bb_grad_cnt = 0
            bb_nonzero_cnt = 0
            bb_unused_bn_grad_cnt = 0
            all_grads_finite = True
            for name, p in tmp_model.backbone.named_parameters():
                if p.grad is not None:
                    bb_grad_cnt += 1
                    if not bool(torch.isfinite(p.grad).all().item()):
                        all_grads_finite = False
                    if float(p.grad.abs().max().item()) > 0.0:
                        bb_nonzero_cnt += 1
                    if tmp_model._is_unused_bn_param(name, tmp_model.backbone.use_bn):
                        bb_unused_bn_grad_cnt += 1

            hd_nonzero_cnt = 0
            for p in tmp_model.mlp_head.parameters():
                assert p.grad is not None
                if not bool(torch.isfinite(p.grad).all().item()):
                    all_grads_finite = False
                if float(p.grad.abs().max().item()) > 0.0:
                    hd_nonzero_cnt += 1

            assert all_grads_finite, "Non-finite gradients detected!"
            assert bb_nonzero_cnt == 202 and bb_unused_bn_grad_cnt == 0 and hd_nonzero_cnt == 4

            nn.utils.clip_grad_norm_(tmp_model.parameters(), float(tr_cfg["max_grad_norm"]))
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize(device)
            step_sec = time.time() - t0
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

            # Verify active backbone & head weights changed; unused BN unchanged
            bb_active_diff = 0.0
            bb_unused_bn_diff = 0.0
            for k, ref_v in bb_snap.items():
                cur_v = tmp_model.backbone.state_dict()[k].detach().cpu()
                d = float((cur_v.float() - ref_v.float()).abs().max().item())
                if tmp_model._is_unused_bn_param(k, tmp_model.backbone.use_bn) or "running_" in k or "num_batches_tracked" in k:
                    bb_unused_bn_diff = max(bb_unused_bn_diff, d)
                else:
                    bb_active_diff = max(bb_active_diff, d)
            hd_diff = max(
                float((tmp_model.mlp_head.state_dict()[k].detach().cpu() - ref_v).abs().max().item())
                for k, ref_v in hd_snap.items()
            )
            assert bb_active_diff > 0.0 and hd_diff > 0.0 and bb_unused_bn_diff == 0.0

            rec = {
                "batch_size": bs,
                "status": "OK",
                "peak_vram_gb": round(peak_gb, 3),
                "step_sec": round(step_sec, 3),
                "throughput_ecgs_per_sec": round(bs / max(step_sec, 1e-6), 1),
                "safe_under_limit": peak_gb <= max_safe_gb,
            }
            bs_benchmarks.append(rec)
            print(f"  [BS={bs}] peak_vram={peak_gb:.2f} GB | {step_sec:.2f}s/step ({rec['throughput_ecgs_per_sec']} ECG/s) | safe={rec['safe_under_limit']}", flush=True)

            if peak_gb <= max_safe_gb:
                chosen_bs = bs
                chosen_grad_report = {
                    "batch_size": bs,
                    "logits_shape": [bs, 1],
                    "embedding_shape": [bs, 1024],
                    "outputs_and_loss_finite": True,
                    "all_gradients_finite": True,
                    "active_backbone_tensors_with_nonzero_grad": bb_nonzero_cnt,
                    "unused_bn_tensors_with_grad": bb_unused_bn_grad_cnt,
                    "mlp_head_tensors_with_nonzero_grad": hd_nonzero_cnt,
                    "active_backbone_max_weight_diff_after_step": round(bb_active_diff, 8),
                    "unused_bn_max_weight_diff_after_step": bb_unused_bn_diff,
                    "mlp_head_max_weight_diff_after_step": round(hd_diff, 8),
                    "backbone_training_mode_verified": True,
                    "peak_vram_gb": round(peak_gb, 3),
                }
            del tmp_model, opt, xb, yb
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            bs_benchmarks.append({"batch_size": bs, "status": "OOM", "safe_under_limit": False})
            print(f"  [BS={bs}] OOM -> keeping bs={chosen_bs}", flush=True)
            torch.cuda.empty_cache()
            break

    # Test eval batch size (128 -> fallback 64)
    eval_bs = int(rt_cfg.get("eval_batch_size", 128))
    tmp_eval, _ = build_and_initialize_finetune_model(cfg, device)
    tmp_eval.eval()
    eval_peak_gb = None
    for cand_ebs in [eval_bs, 64]:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                xe = torch.from_numpy(np.ascontiguousarray(wf_mm[:cand_ebs])).to(device)
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    _ = tmp_eval(xe)
            eval_peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
            eval_bs = cand_ebs
            del xe
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    del tmp_eval, wf_mm
    torch.cuda.empty_cache()

    smoke_report = {
        "batch_size_benchmarks": bs_benchmarks,
        "selected_train_batch_size": chosen_bs,
        "selected_eval_batch_size": eval_bs,
        "eval_peak_vram_gb": eval_peak_gb,
        "gradient_and_update_verification": chosen_grad_report,
        "all_smoke_checks_passed": bool(chosen_grad_report),
    }
    assert smoke_report["all_smoke_checks_passed"], "No candidate batch size passed GPU smoke test!"
    print(f"[SMOKE TEST PASSED] Selected train_batch_size={chosen_bs}, eval_batch_size={eval_bs}", flush=True)
    return chosen_bs, eval_bs, smoke_report


class PreprocessedWaveformDataset(Dataset):
    def __init__(self, npy_path: str, sp_meta: Dict[str, Any]):
        self.npy_path = npy_path
        self._mm: Optional[np.ndarray] = None
        self.labels = sp_meta["labels"].astype(np.float32)
        self.subject_ids = sp_meta["subject_ids"]
        self.study_ids = sp_meta["study_ids"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        if self._mm is None:
            self._mm = np.load(self.npy_path, mmap_mode="r")
        wf = np.array(self._mm[i], dtype=np.float32, copy=True)
        return {
            "waveform": torch.from_numpy(wf),
            "label": torch.tensor(self.labels[i], dtype=torch.float32),
            "subject_id": self.subject_ids[i],
            "study_id": self.study_ids[i],
        }


@torch.no_grad()
def evaluate_model(
    model: ECGFounderAMIMLPModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    loss_sum = 0.0
    n_tot = 0
    ys, ps, sids, subs = [], [], [], []
    for batch in loader:
        xb = batch["waveform"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True).unsqueeze(1)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(xb)
            loss = criterion(logits, y)
        probs = torch.sigmoid(logits).squeeze(1).float().cpu().numpy()
        bs = len(y)
        loss_sum += float(loss.item()) * bs
        n_tot += bs
        ys.append(y.squeeze(1).cpu().numpy())
        ps.append(probs)
        sids.extend(batch["study_id"])
        subs.extend(batch["subject_id"])
    return (
        loss_sum / max(n_tot, 1),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(ps).astype(np.float32),
        np.array(sids, dtype=object),
        np.array(subs, dtype=object),
    )


def enrich_operating_points(metrics_dict: Dict[str, Any]) -> Dict[str, Any]:
    for op in metrics_dict.get("operating_points", {}).values():
        op["balanced_accuracy"] = round(0.5 * (float(op["sensitivity"]) + float(op["specificity"])), 6)
        op["confusion_matrix"] = [[int(op["tn"]), int(op["fp"])], [int(op["fn"]), int(op["tp"])]]
    return metrics_dict


def plot_training_curves(history: List[Dict[str, Any]], best_epoch: int, out_png: str) -> None:
    epochs = [int(r["epoch"]) for r in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(epochs, [float(r["train_loss"]) for r in history], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, [float(r["val_loss"]) for r in history], label="Val Loss", marker="s", markersize=3)
    axes[0].axvline(best_epoch, color="red", linestyle="--", alpha=0.6, label=f"Best Ep {best_epoch}")
    axes[0].set_title("BCE Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [float(r["val_auprc"]) for r in history], label="Val AUPRC", color="tab:green", marker="o", markersize=3)
    axes[1].axvline(best_epoch, color="red", linestyle="--", alpha=0.6, label=f"Best Ep {best_epoch}")
    axes[1].set_title("Validation AUPRC (Selection Metric)"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [float(r["val_auroc"]) for r in history], label="Val AUROC", color="tab:purple", marker="o", markersize=3)
    axes[2].axvline(best_epoch, color="red", linestyle="--", alpha=0.6, label=f"Best Ep {best_epoch}")
    axes[2].set_title("Validation AUROC"); axes[2].set_xlabel("Epoch"); axes[2].legend(); axes[2].grid(alpha=0.3)

    fig.suptitle("v2 Cohort B — End-to-End Fine-Tuned ECGFounder + MLP Training Curves", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def paired_bootstrap_vs_ref(
    y_true: np.ndarray,
    p_ref: np.ndarray,
    p_new: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(y_true)
    ap_r, ap_n = float(average_precision_score(y_true, p_ref)), float(average_precision_score(y_true, p_new))
    au_r, au_n = float(roc_auc_score(y_true, p_ref)), float(roc_auc_score(y_true, p_new))
    rng = np.random.default_rng(seed)
    dap, dau = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == n:
            continue
        dap.append(float(average_precision_score(yt, p_new[idx]) - average_precision_score(yt, p_ref[idx])))
        dau.append(float(roc_auc_score(yt, p_new[idx]) - roc_auc_score(yt, p_ref[idx])))
    dap_a, dau_a = np.asarray(dap, dtype=np.float64), np.asarray(dau, dtype=np.float64)
    return {
        "n_samples": int(n),
        "n_pos": int(y_true.sum()),
        "n_bootstrap": int(len(dap_a)),
        "ref_auprc": round(ap_r, 6),
        "finetune_auprc": round(ap_n, 6),
        "delta_auprc": round(ap_n - ap_r, 6),
        "delta_auprc_ci95": [round(float(np.percentile(dap_a, 2.5)), 6), round(float(np.percentile(dap_a, 97.5)), 6)],
        "delta_auprc_p_gt_0": round(float((dap_a > 0).mean()), 4),
        "ref_auroc": round(au_r, 6),
        "finetune_auroc": round(au_n, 6),
        "delta_auroc": round(au_n - au_r, 6),
        "delta_auroc_ci95": [round(float(np.percentile(dau_a, 2.5)), 6), round(float(np.percentile(dau_a, 97.5)), 6)],
        "delta_auroc_p_gt_0": round(float((dau_a > 0).mean()), 4),
    }


def load_ref_probs(exp_dir: str, expected_subs: np.ndarray, expected_y: np.ndarray) -> Optional[np.ndarray]:
    npz_p = os.path.join(exp_dir, "best_val_predictions.npz")
    if not os.path.isfile(npz_p):
        return None
    d = np.load(npz_p, allow_pickle=True)
    subs = [str(x) for x in d["subject_ids"].tolist()]
    mp_p = dict(zip(subs, d["y_prob"].astype(np.float64).tolist()))
    mp_y = dict(zip(subs, d["y_true"].astype(np.int64).tolist()))
    out = np.zeros(len(expected_subs), dtype=np.float64)
    for i, s in enumerate(expected_subs.tolist()):
        assert int(mp_y[s]) == int(expected_y[i]), f"Label mismatch vs {exp_dir} for {s}"
        out[i] = mp_p[s]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 C5 Cohort B End-to-End Fine-Tuned ECGFounder + MLP.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/v2_c5_cohort_b_ecgfounder_finetune_mlp.yaml"))
    parser.add_argument("--exp-root", default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device, cuda_info = check_and_require_cuda()
    exp_root = os.path.abspath(args.exp_root or cfg["output"]["experiments_root"])
    exp_name = cfg["experiment"]["name"]
    seed = int(cfg["experiment"]["seed"])
    cfg["output"]["experiments_root"] = exp_root

    exp_dir = os.path.join(exp_root, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    run_state = inspect_experiment_state(exp_dir)
    if run_state["state"] == "completed":
        print(f"[SKIP] Completed End-to-End Fine-Tuned ECGFounder run already exists at {exp_dir}.", flush=True)
        return

    # Save reproducible copies of training script & modular ECGFounder code
    shutil.copy2(os.path.abspath(__file__), os.path.join(exp_dir, "run_v2_ecgfounder_finetune_mlp.py"))
    mod_dst = os.path.join(exp_dir, "model_code")
    os.makedirs(mod_dst, exist_ok=True)
    for fn in ("__init__.py", "ecgfounder_model.py", "ecgfounder_preprocessing.py", "ecgfounder_checkpoint.py"):
        shutil.copy2(os.path.join(REPO_ROOT, "models", "ecgfounder", fn), os.path.join(mod_dst, fn))

    seed_everything(seed)

    # Phase 0: Dataset verification + SSD preprocessed waveforms + GPU memory/gradient smoke test
    data_info = verify_cohort_b_index_data(cfg)
    ssd_paths = prepare_preprocessed_ssd_waveforms(cfg, data_info)
    train_bs, eval_bs, smoke_report = run_gpu_memory_and_gradient_smoke_test(cfg, ssd_paths, data_info, device)
    _atomic_write_json(smoke_report, os.path.join(exp_dir, "gradient_and_gpu_smoke_verification.json"))

    # Phase 1: Build clean fine-tuning model (original pretrained backbone + warm-started Frozen MLP head)
    seed_everything(seed)
    model, init_report = build_and_initialize_finetune_model(cfg, device)
    tr_cfg = cfg["training"]
    n_workers = int(cfg["runtime"].get("num_workers", 2))

    tr_ds = PreprocessedWaveformDataset(ssd_paths["train"], data_info["splits"]["train"])
    va_ds = PreprocessedWaveformDataset(ssd_paths["val"], data_info["splits"]["val"])
    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=train_bs, shuffle=True, num_workers=n_workers, pin_memory=True, generator=gen)
    val_loader = DataLoader(va_ds, batch_size=eval_bs, shuffle=False, num_workers=n_workers, pin_memory=True)

    init_experiment_dir(
        experiments_root=exp_root,
        experiment_name=exp_name,
        config=cfg,
        repo_dir=REPO_ROOT,
        dataset_version="v2_waveform_preprocessed_ecgfounder_end_to_end",
        seed=seed,
        extra_metadata={
            "cuda_env": cuda_info,
            "dataset_verification": data_info["summary"],
            "initialization": init_report,
            "preprocessing_config": ECGFounderPreprocessor().config_dict(),
            "selected_train_batch_size": train_bs,
            "selected_eval_batch_size": eval_bs,
        },
    )

    epochs = int(tr_cfg["epochs"])
    max_grad_norm = float(tr_cfg["max_grad_norm"])
    patience = int(tr_cfg["early_stopping_patience"])
    use_amp = bool(tr_cfg.get("use_amp", True))
    save_every = int(tr_cfg.get("save_checkpoint_every_epochs", 3))

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(tr_cfg["pos_weight"]), device=device))
    optimizer, scheduler = build_finetune_optimizer_and_scheduler(model, tr_cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log_csv = os.path.join(exp_dir, TRAINING_LOG_NAME)
    best_ckpt = os.path.join(exp_dir, BEST_CKPT_NAME)
    last_ckpt = os.path.join(exp_dir, "last_checkpoint.pt")
    val_json = os.path.join(exp_dir, VAL_METRICS_NAME)

    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_auprc = -float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    best_val_summary: Dict[str, Any] = {}
    stop_reason = "completed_all_epochs"

    # Resume cleanly if Colab interrupted mid-training
    if os.path.isfile(last_ckpt):
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        if "scaler_state_dict" in ck:
            scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        history = ck.get("history", [])
        best_auprc = float(ck.get("best_auprc", -float("inf")))
        best_epoch = int(ck.get("best_epoch", 0))
        epochs_no_improve = int(ck.get("epochs_no_improve", 0))
        best_val_summary = ck.get("best_val_summary", {})
        print(f"[RESUME] Resuming end-to-end fine-tuning from epoch {start_epoch} (best_epoch={best_epoch}, best_auprc={best_auprc:.4f})", flush=True)

    torch.cuda.reset_peak_memory_stats(device)
    t_train_start = time.time()

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.time()
        model.train()
        bb_lr_now = float(optimizer.param_groups[0]["lr"])
        hd_lr_now = float(optimizer.param_groups[1]["lr"])
        tr_loss_sum = 0.0
        tr_n = 0

        for batch in train_loader:
            xb = batch["waveform"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True).unsqueeze(1)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, y)
            if not bool(torch.isfinite(loss).item()):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}!")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            bs = len(y)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_n, 1)
        val_loss, y_val, p_val, val_sids, val_subs = evaluate_model(model, val_loader, criterion, device, use_amp=use_amp)
        val_th = select_validation_thresholds(y_val, p_val)
        val_m = enrich_operating_points(compute_binary_metrics(y_val, p_val, locked_thresholds=val_th))
        ep_sec = time.time() - t_ep

        auprc = float(val_m["auprc"])
        auroc = float(val_m["auroc"])
        improved = auprc > best_auprc

        row = {
            "epoch": epoch,
            "backbone_lr": round(bb_lr_now, 9),
            "head_lr": round(hd_lr_now, 8),
            "train_loss": round(tr_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_auprc": round(auprc, 6),
            "val_auroc": round(auroc, 6),
            "val_brier": round(float(val_m["brier_score"]), 6),
            "val_ece": round(float(val_m["ece_10bin"]), 6),
            "primary_selection_metric": "val_auprc",
            "is_best": int(improved),
            "epoch_time_sec": round(ep_sec, 2),
        }
        history.append(row)
        _atomic_write_csv(history, list(row.keys()), log_csv)

        if improved:
            best_auprc = auprc
            best_epoch = epoch
            epochs_no_improve = 0
            best_val_summary = {
                "best_epoch": best_epoch,
                "primary_selection_metric": "val_auprc",
                "best_score": round(best_auprc, 6),
                "best_val_auprc": round(best_auprc, 6),
                "val_loss": round(val_loss, 6),
                "locked_thresholds": val_th,
                "metrics": val_m,
            }
            _atomic_torch_save({
                "checkpoint_type": "best",
                "epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "pretrained_backbone_sha256": EXPECTED_12LEAD_CHECKPOINT_SHA256,
                "frozen_mlp_init_sha256": init_report["frozen_mlp_init_checkpoint"]["sha256"],
                "config": cfg,
                "validation_summary": best_val_summary,
            }, best_ckpt)
            _atomic_write_json(best_val_summary, val_json)
            np.savez(
                os.path.join(exp_dir, "best_val_predictions.npz"),
                y_true=y_val,
                y_prob=p_val,
                study_ids=val_sids,
                subject_ids=val_subs,
            )
            marker = "  <-- BEST"
        else:
            epochs_no_improve += 1
            marker = ""

        if epoch % save_every == 0 or improved or epochs_no_improve >= patience or epoch == epochs:
            _atomic_torch_save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "history": history,
                "best_auprc": best_auprc,
                "best_epoch": best_epoch,
                "epochs_no_improve": epochs_no_improve,
                "best_val_summary": best_val_summary,
            }, last_ckpt)

        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] bb_lr={bb_lr_now:.2e} hd_lr={hd_lr_now:.2e} | tr={tr_loss:.4f} val={val_loss:.4f} "
            f"| AUPRC={auprc:.4f} | AUROC={auroc:.4f} | Brier={val_m['brier_score']:.4f} "
            f"| ECE={val_m['ece_10bin']:.4f} | {ep_sec:.1f}s{marker}",
            flush=True,
        )
        if epochs_no_improve >= patience:
            stop_reason = "early_stopping"
            print(f"Early stopping triggered at epoch {epoch} (best_epoch={best_epoch}).", flush=True)
            break

    train_sec = round(time.time() - t_train_start, 2)
    peak_mem_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)

    _atomic_torch_save({
        "checkpoint_type": "final",
        "epoch": len(history),
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "best_epoch": best_epoch,
    }, os.path.join(exp_dir, FINAL_CKPT_NAME))
    _atomic_write_json({
        "status": "completed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_epoch": best_epoch,
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "best_val_auprc": round(best_auprc, 6),
        "train_time_sec": train_sec,
        "peak_gpu_memory_gb": peak_mem_gb,
        "selected_train_batch_size": train_bs,
        "selected_eval_batch_size": eval_bs,
    }, os.path.join(exp_dir, COMPLETION_MARKER_NAME))

    # Phase 2: Curves + 3-Way Comparison (ResNet18+MLP vs Frozen ECGFounder+MLP vs Fine-tuned ECGFounder+MLP)
    plot_training_curves(history, best_epoch, os.path.join(exp_dir, "training_curves.png"))

    best_pred = np.load(os.path.join(exp_dir, "best_val_predictions.npz"), allow_pickle=True)
    y_val = best_pred["y_true"].astype(np.int64)
    p_ft = best_pred["y_prob"].astype(np.float64)
    val_subs = np.array([str(x) for x in best_pred["subject_ids"].tolist()], dtype=object)

    ecfg = cfg["evaluation"]
    p_m1mlp = load_ref_probs(ecfg["m1_mlp_exp_dir"], val_subs, y_val)
    p_froz = load_ref_probs(ecfg["frozen_ef_exp_dir"], val_subs, y_val)

    def summarize(name: str, probs: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
        if probs is None:
            return None
        th = select_validation_thresholds(y_val, probs)
        m = enrich_operating_points(compute_binary_metrics(y_val, probs, locked_thresholds=th))
        return {"model": name, "locked_thresholds": th, "metrics": m}

    comp_3way = {
        "ResNet18_MLP": summarize("ResNet18 + MLP (M1-MLP Control)", p_m1mlp),
        "Frozen_ECGFounder_MLP": summarize("Frozen ECGFounder + MLP", p_froz),
        "Finetuned_ECGFounder_MLP": summarize("Fine-tuned ECGFounder + MLP", p_ft),
    }

    boot_n = int(ecfg.get("bootstrap_n", 2000))
    boot_seed = int(ecfg.get("bootstrap_seed", 42))
    boot_res: Dict[str, Any] = {
        "note_on_p_gt_0": "P(delta > 0) is empirical bootstrap resample probability, NOT a p-value."
    }
    if p_froz is not None:
        boot_res["finetuned_vs_frozen"] = paired_bootstrap_vs_ref(y_val, p_froz, p_ft, n_boot=boot_n, seed=boot_seed)
        boot_res["finetuned_vs_frozen"]["delta_brier"] = round(
            float(comp_3way["Finetuned_ECGFounder_MLP"]["metrics"]["brier_score"] - comp_3way["Frozen_ECGFounder_MLP"]["metrics"]["brier_score"]), 6
        )
    if p_m1mlp is not None:
        boot_res["finetuned_vs_m1_mlp"] = paired_bootstrap_vs_ref(y_val, p_m1mlp, p_ft, n_boot=boot_n, seed=boot_seed)
        boot_res["finetuned_vs_m1_mlp"]["delta_brier"] = round(
            float(comp_3way["Finetuned_ECGFounder_MLP"]["metrics"]["brier_score"] - comp_3way["ResNet18_MLP"]["metrics"]["brier_score"]), 6
        )
    _atomic_write_json(boot_res, os.path.join(exp_dir, "paired_bootstrap_comparisons.json"))

    runtime_diag = {
        "cuda_env": cuda_info,
        "dataset_verification": data_info["summary"],
        "initialization": init_report,
        "selected_train_batch_size": train_bs,
        "selected_eval_batch_size": eval_bs,
        "train_time_sec": train_sec,
        "peak_gpu_memory_gb": peak_mem_gb,
        "best_epoch": best_epoch,
        "final_epoch": len(history),
        "stop_reason": stop_reason,
        "comparison_3way": comp_3way,
        "paired_bootstrap": boot_res,
        "test_accessed": False,
    }
    _atomic_write_json(runtime_diag, os.path.join(exp_dir, "runtime_diagnostics.json"))

    # Final Report (Section 12)
    bm = best_val_summary["metrics"]
    yo = bm["operating_points"]["val_youden_j"]
    s9 = bm["operating_points"]["val_spec_90"]
    d5 = bm["operating_points"]["default_0_5"]
    md = [
        "# v2 C5 Cohort B — End-to-End Fine-Tuned ECGFounder + MLP Report",
        "",
        "## 1. Initialization & Architecture",
        "- **Pipeline**: `Index ECG (B, 12, 5000) -> ECGFounder Net1D (unfrozen active params, use_bn=False, use_do=False) -> GAP (1024-d) -> MLP (1024->256->1, ReLU, Dropout 0.3)`",
        f"- **Pretrained Backbone**: `12_lead_ECGFounder.pth` (`sha256={EXPECTED_12LEAD_CHECKPOINT_SHA256}`), `30,598,896` active trainable params (`66,368` unused BN params excluded).",
        f"- **Warm-Started MLP Head**: `v2_c5_cohort_b_ecgfounder_frozen_mlp/best_model.pt` (`sha256={init_report['frozen_mlp_init_checkpoint']['sha256']}`, Ep `{init_report['frozen_mlp_init_checkpoint']['source_epoch']}`), `262,657` trainable params.",
        "",
        "## 2. Training & GPU Runtime",
        f"- **GPU**: `{cuda_info['gpu_name']}` (`{cuda_info['gpu_total_vram_gb']} GB`), PyTorch `{cuda_info['torch_version']}` / CUDA `{cuda_info['cuda_version']}`.",
        f"- **Batch Size (smoke-selected)**: train=`{train_bs}`, eval=`{eval_bs}` | Peak VRAM: `{peak_mem_gb} GB` | Training time: `{train_sec}s`.",
        f"- **LR Schedule**: AdamW (`wd=1e-4`), Ep 1–3 constant (`backbone=1e-5`, `head=3e-4`), Ep 4–30 cosine (`T_max=27`, `backbone_min=1e-7`, `head_min=3e-6`), AMP, `grad_clip=1.0`, `pos_weight=1.0`, `seed=42`.",
        f"- **Best Epoch**: **`{best_epoch}`** (stopped Ep `{len(history)}`, `{stop_reason}`).",
        "- **Test Split Confirmation**: **Test split was NOT accessed (`test_accessed = false`).**",
        "",
        "## 3. Three-Way Validation Comparison (N = 1,799, 301 Pos, Prev = 16.73%)",
        "",
        "| Model | Val AUPRC | Val AUROC | Val Brier | Val ECE |",
        "|---|---:|---:|---:|---:|",
    ]
    for v in comp_3way.values():
        if v:
            mm = v["metrics"]
            md.append(f"| **{v['model']}** | `{mm['auprc']:.4f}` | `{mm['auroc']:.4f}` | `{mm['brier_score']:.4f}` | `{mm['ece_10bin']:.4f}` |")

    md += ["", "### Absolute Metric Differences & 2,000x Paired Bootstrap (Validation-only)", ""]
    for ck, lbl in [("finetuned_vs_frozen", "Fine-tuned vs Frozen ECGFounder + MLP"), ("finetuned_vs_m1_mlp", "Fine-tuned ECGFounder + MLP vs ResNet18 + MLP")]:
        if ck in boot_res:
            b = boot_res[ck]
            md.append(
                f"- **{lbl}**: `ΔAUPRC = {b['delta_auprc']:+.4f}` (`95% CI [{b['delta_auprc_ci95'][0]:+.4f}, {b['delta_auprc_ci95'][1]:+.4f}]`, `P(Δ>0)={b['delta_auprc_p_gt_0']:.4f}`) | "
                f"`ΔAUROC = {b['delta_auroc']:+.4f}` (`95% CI [{b['delta_auroc_ci95'][0]:+.4f}, {b['delta_auroc_ci95'][1]:+.4f}]`, `P(Δ>0)={b['delta_auroc_p_gt_0']:.4f}`) | "
                f"`ΔBrier = {b['delta_brier']:+.4f}`"
            )

    md += [
        "",
        "## 4. Operating Points (Fine-tuned ECGFounder + MLP, Best Epoch)",
        "",
        "| Operating Point | Threshold | Sens | Spec | PPV | NPV | F1 | Balanced Acc | Confusion Matrix `[[TN, FP], [FN, TP]]` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        f"| `default_0_5` | `{d5['threshold']:.4f}` | `{d5['sensitivity']:.4f}` | `{d5['specificity']:.4f}` | `{d5['ppv']:.4f}` | `{d5['npv']:.4f}` | `{d5['f1']:.4f}` | `{d5['balanced_accuracy']:.4f}` | `{d5['confusion_matrix']}` |",
        f"| `val_youden_j` | `{yo['threshold']:.4f}` | `{yo['sensitivity']:.4f}` | `{yo['specificity']:.4f}` | `{yo['ppv']:.4f}` | `{yo['npv']:.4f}` | `{yo['f1']:.4f}` | `{yo['balanced_accuracy']:.4f}` | `{yo['confusion_matrix']}` |",
        f"| `val_spec_90` | `{s9['threshold']:.4f}` | `{s9['sensitivity']:.4f}` | `{s9['specificity']:.4f}` | `{s9['ppv']:.4f}` | `{s9['npv']:.4f}` | `{s9['f1']:.4f}` | `{s9['balanced_accuracy']:.4f}` | `{s9['confusion_matrix']}` |",
    ]
    with open(os.path.join(exp_dir, "ecgfounder_finetune_mlp_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    sha_targets = [
        "config.yaml", "run_v2_ecgfounder_finetune_mlp.py", "best_model.pt", "final_model.pt",
        "training_log.csv", "training_curves.png", "best_val_predictions.npz",
        "validation_metrics.json", "gradient_and_gpu_smoke_verification.json",
        "paired_bootstrap_comparisons.json", "runtime_diagnostics.json", "ecgfounder_finetune_mlp_report.md",
    ]
    with open(os.path.join(exp_dir, "SHA256SUMS.txt"), "w", encoding="utf-8") as f:
        for fn in sha_targets:
            fp = os.path.join(exp_dir, fn)
            if os.path.isfile(fp):
                f.write(f"{sha256_file(fp)}  {fn}\n")

    print(
        f"=== COMPLETED End-to-End Fine-Tuned ECGFounder + MLP in {train_sec}s | bs={train_bs} | peak_vram={peak_mem_gb} GB | "
        f"best_ep={best_epoch} | Val AUPRC={bm['auprc']:.4f} | Val AUROC={bm['auroc']:.4f} | Brier={bm['brier_score']:.4f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
