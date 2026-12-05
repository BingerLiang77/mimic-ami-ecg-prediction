#!/usr/bin/env python3
"""
Extract Frozen 12-Lead ECGFounder 1024-d Embeddings for All 53,760 M6 Temporal Top-5
Selected Historical ECGs (Train: 44,224, Validation: 9,536).

- Strictly frozen official 12_lead_ECGFounder.pth (SHA-256 & 507/507 tensors verified).
- Exact same ECGFounderPreprocessor + short-NaN interpolation as index ECG embeddings.
- Zero Test access.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List

warnings.filterwarnings("ignore", category=DeprecationWarning)

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

REPO_ROOT = "/Users/bingerliang/antigravity_projects/mimic-ami-ecg-github"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
import torch
import wfdb
import yaml

from cross_attention_models import ECGFounderSharedFrozenEncoder  # noqa: E402
from dataset import interpolate_short_nans  # noqa: E402
from models.ecgfounder.ecgfounder_preprocessing import ECGFounderPreprocessor  # noqa: E402

_WORKER_PREPROC: ECGFounderPreprocessor | None = None
_WFDB_ROOT: str = ""


def _init_worker(wfdb_root: str) -> None:
    global _WORKER_PREPROC, _WFDB_ROOT
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    _WORKER_PREPROC = ECGFounderPreprocessor()
    _WFDB_ROOT = wfdb_root


def _decode_batch(rel_paths: List[str]) -> np.ndarray:
    assert _WORKER_PREPROC is not None
    out = np.empty((len(rel_paths), 12, 5000), dtype=np.float32)
    for i, rp in enumerate(rel_paths):
        rec = wfdb.rdrecord(os.path.join(_WFDB_ROOT, rp), physical=True)
        sig = interpolate_short_nans(np.asarray(rec.p_signal, dtype=np.float32).T)
        out[i] = _WORKER_PREPROC(sig, source_fs=int(rec.fs), source_leads=rec.sig_name)
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t_all = time.perf_counter()
    with open(os.path.join(CUR_DIR, "config.yaml"), "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device} (torch {torch.__version__})", flush=True)

    ckpt_path = cfg["encoder"]["checkpoint_path"]
    ckpt_sha = sha256_file(ckpt_path)
    assert ckpt_sha == cfg["encoder"]["expected_sha256"]

    encoder = ECGFounderSharedFrozenEncoder(ckpt_path, device=device, verify_sha256=True)
    enc_ref = {k: v.detach().cpu().clone() for k, v in encoder.backbone.state_dict().items()}
    print(f"[ENCODER] Verified 12_lead_ECGFounder.pth ({encoder.load_report['backbone_tensors_loaded']} tensors, sha={ckpt_sha[:16]}...)", flush=True)

    hist_df = pd.read_parquet(cfg["data"]["m6_history_manifest"])
    assert set(hist_df["split"].unique()) == {"train", "val"}
    assert len(hist_df) == 53760
    assert hist_df["historical_study_id"].astype(str).nunique() == 53760, "Expected 1:1 unique historical_study_id"

    emb_dir = os.path.join(CUR_DIR, "embeddings")
    os.makedirs(emb_dir, exist_ok=True)

    workers = 8
    chunk_size = 2048
    infer_bs = 128
    splits_meta: Dict[str, Any] = {}

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg["data"]["wfdb_root"],)) as pool:
        for sp in ("train", "val"):
            sub = hist_df[hist_df["split"] == sp].sort_values(["index_study_id", "history_rank"]).reset_index(drop=True)
            n_total = len(sub)
            rel_paths = sub["wfdb_rel_path"].astype(str).tolist()
            embs = np.empty((n_total, 1024), dtype=np.float32)

            t0 = time.perf_counter()
            for c0 in range(0, n_total, chunk_size):
                c1 = min(c0 + chunk_size, n_total)
                chunk_paths = rel_paths[c0:c1]
                batches = [chunk_paths[i::workers] for i in range(workers)]
                parts = list(pool.map(_decode_batch, [b for b in batches if b]))
                wf_chunk = np.empty((len(chunk_paths), 12, 5000), dtype=np.float32)
                for bi, part in enumerate(parts):
                    wf_chunk[bi::workers] = part
                with torch.inference_mode():
                    for i0 in range(0, len(chunk_paths), infer_bs):
                        i1 = min(i0 + infer_bs, len(chunk_paths))
                        xb = torch.from_numpy(wf_chunk[i0:i1]).to(device)
                        eb = encoder(xb).float().cpu().numpy()
                        assert np.isfinite(eb).all(), f"Non-finite embedding in {sp}!"
                        embs[c0 + i0 : c0 + i1] = eb
                rate = c1 / max(time.perf_counter() - t0, 1e-6)
                print(f"  [{sp}_hist] {c1:,}/{n_total:,} ({rate:.0f} ECG/s)", flush=True)

            out_npz = os.path.join(emb_dir, f"{sp}_m6_history_embeddings.npz")
            np.savez(
                out_npz,
                embeddings=embs,
                subject_ids=sub["subject_id"].astype(str).to_numpy(dtype=object),
                index_study_ids=sub["index_study_id"].astype(str).to_numpy(dtype=object),
                historical_study_ids=sub["historical_study_id"].astype(str).to_numpy(dtype=object),
                days_before_index=sub["days_before_index"].to_numpy(dtype=np.float32),
                history_ranks=sub["history_rank"].to_numpy(dtype=np.int8),
                labels=sub["label"].to_numpy(dtype=np.int8),
            )
            elapsed = round(time.perf_counter() - t0, 2)
            sha = sha256_file(out_npz)
            print(f"[{sp}_hist DONE] {embs.shape} -> {out_npz} ({elapsed}s, sha={sha[:16]}...)", flush=True)
            splits_meta[sp] = {
                "n_ecgs": int(n_total),
                "embed_dim": 1024,
                "npz_path": out_npz,
                "sha256": sha,
                "extract_sec": elapsed,
                "all_finite": True,
            }

    # Verify zero encoder drift after all 53,760 encodings
    drifted = any(not torch.equal(enc_ref[k], v.detach().cpu()) for k, v in encoder.backbone.state_dict().items())
    assert not drifted, "Encoder weights drifted during extraction!"

    meta = {
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "torch_version": torch.__version__,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": ckpt_sha,
        "backbone_tensors_loaded": encoder.load_report["backbone_tensors_loaded"],
        "encoder_zero_drift_verified": True,
        "preprocessing": cfg["encoder"]["preprocessing"],
        "total_historical_ecgs": 53760,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "test_accessed": False,
        "splits": splits_meta,
    }
    meta_path = os.path.join(emb_dir, "history_embeddings_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"=== ALL 53,760 HISTORICAL EMBEDDINGS EXTRACTED IN {meta['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
