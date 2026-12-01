#!/usr/bin/env python3
"""
Colab & local workflow utilities for staging data to fast local storage,
detecting GPU/software environment, and initializing isolated experiment directories.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:
    yaml = None

REQUIRED_STAGE_FILES: List[str] = [
    "train.h5",
    "validation.h5",
    "natural_test.h5",
    "preprocessed_metadata.parquet",
    "preprocessing_qc_manifest.csv",
    "excluded_67_ecgs.csv",
    "preprocessing_qc_report.md",
    "freeze_metadata.json",
    "SHA256SUMS.txt",
]


def get_git_info(repo_dir: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {"commit_hash": "unknown", "branch": "unknown", "is_dirty": None}
    try:
        info["commit_hash"] = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True
        ).strip()
        info["branch"] = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "--abbrev-ref", "HEAD"], text=True
        ).strip()
        status_out = subprocess.check_output(
            ["git", "-C", repo_dir, "status", "--porcelain"], text=True
        ).strip()
        info["is_dirty"] = bool(status_out)
    except Exception:
        pass
    return info


def detect_compute_environment() -> Dict[str, Any]:
    env_info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_available": False,
        "device": "cpu",
        "gpu_count": 0,
        "gpu_name": None,
        "gpu_total_memory_gb": None,
        "torch_version": None,
        "cuda_version": None,
        "cudnn_version": None,
    }
    try:
        import torch
        env_info["torch_version"] = torch.__version__
        env_info["cuda_version"] = torch.version.cuda
        env_info["cudnn_version"] = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        if torch.cuda.is_available():
            env_info["cuda_available"] = True
            env_info["device"] = "cuda"
            env_info["gpu_count"] = torch.cuda.device_count()
            props = torch.cuda.get_device_properties(0)
            env_info["gpu_name"] = props.name
            env_info["gpu_total_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            env_info["device"] = "mps"
    except ImportError:
        pass

    for pkg in ("numpy", "pandas", "pyarrow", "h5py", "scipy", "sklearn"):
        try:
            mod = __import__(pkg)
            env_info[f"{pkg}_version"] = getattr(mod, "__version__", "installed")
        except ImportError:
            env_info[f"{pkg}_version"] = None

    return env_info


def stage_dataset_to_local_disk(
    drive_data_dir: str,
    local_data_dir: str = "/content/data/waveform_preprocessed_v1",
    files: Optional[List[str]] = None,
) -> str:
    """
    Copy HDF5 and metadata files from Google Drive to fast Colab local SSD (`/content/...`).
    Restart-safe: skips copying files that already exist locally with identical byte size.
    """
    drive_data_dir = os.path.abspath(drive_data_dir)
    local_data_dir = os.path.abspath(local_data_dir)
    os.makedirs(local_data_dir, exist_ok=True)

    target_files = files or REQUIRED_STAGE_FILES
    t0 = time.time()
    copied_bytes = 0

    for fname in target_files:
        src = os.path.join(drive_data_dir, fname)
        dst = os.path.join(local_data_dir, fname)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Missing expected file in Drive package: {src}")

        src_sz = os.path.getsize(src)
        if os.path.isfile(dst) and os.path.getsize(dst) == src_sz:
            print(f"  [cached] {fname} ({src_sz / (1024**2):.2f} MB)")
            continue

        t_f = time.time()
        shutil.copy2(src, dst)
        copied_bytes += src_sz
        print(f"  [copied] {fname} ({src_sz / (1024**2):.2f} MB in {time.time() - t_f:.1f}s)")

    print(f"Local staging ready at {local_data_dir} ({copied_bytes / (1024**2):.2f} MB copied in {time.time() - t0:.1f}s)")
    return local_data_dir


def init_experiment_dir(
    experiments_root: str,
    experiment_name: str,
    config: Dict[str, Any],
    repo_dir: str,
    dataset_version: str = "waveform_preprocessed_v1",
    seed: int = 42,
    extra_metadata: Optional[Dict[str, Any]] = None,
    preserve_existing: bool = True,
) -> str:
    """
    Create `$experiments_root/<experiment_name>/` and persist `config.yaml`,
    `environment.txt`, and `run_metadata.json`.
    When `preserve_existing=True`, existing metadata files are never overwritten.
    """
    exp_dir = os.path.join(os.path.abspath(experiments_root), experiment_name)
    os.makedirs(exp_dir, exist_ok=True)

    # 1. Save config.yaml
    cfg_path = os.path.join(exp_dir, "config.yaml")
    if not (preserve_existing and os.path.isfile(cfg_path)):
        with open(cfg_path, "w", encoding="utf-8") as f:
            if yaml is not None:
                yaml.safe_dump(config, f, sort_keys=False)
            else:
                json.dump(config, f, indent=2)

    # 2. Gather compute + git provenance
    comp_env = detect_compute_environment()
    git_info = get_git_info(repo_dir)

    # 3. Save human-readable environment.txt
    env_txt_path = os.path.join(exp_dir, "environment.txt")
    if not (preserve_existing and os.path.isfile(env_txt_path)):
        with open(env_txt_path, "w", encoding="utf-8") as f:
            for k, v in comp_env.items():
                f.write(f"{k}: {v}\n")
            for k, v in git_info.items():
                f.write(f"git_{k}: {v}\n")

    # 4. Save structured run_metadata.json
    meta_path = os.path.join(exp_dir, "run_metadata.json")
    if not (preserve_existing and os.path.isfile(meta_path)):
        run_meta = {
            "experiment_name": experiment_name,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_version": dataset_version,
            "random_seed": seed,
            "git": git_info,
            "compute_environment": comp_env,
            "config": config,
        }
        if extra_metadata:
            run_meta.update(extra_metadata)

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(run_meta, f, indent=2)

    return exp_dir
