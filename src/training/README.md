# `src/training/` — Reproducible Training & Checkpointing Pipeline

Planned module location for training loops, loss functions, early stopping, and experiment logging.

## Standardized Experiment Output Directory Contract

Every training run writes exclusively to an isolated directory outside GitHub (e.g., on Google Drive at `$ECG_EXP_ROOT/<experiment_name>/`):

```text
experiments/
└── resnet18_scratch_v1/
    ├── config.yaml              # Frozen resolved configuration for the run
    ├── environment.txt          # Python, PyTorch, CUDA, GPU, and package versions
    ├── training_log.csv         # Per-epoch train/validation loss and metrics
    ├── best_model.pt            # Best checkpoint selected strictly on validation split
    ├── final_model.pt           # Final epoch checkpoint
    ├── validation_metrics.json  # Validation AUROC, AUPRC, calibration, and thresholds
    ├── test_metrics.json        # Populated ONLY during final locked test evaluation
    └── run_metadata.json        # Git commit hash, dataset_version, seed, GPU, timestamps
```

Model checkpoints (`.pt`) must never be committed to GitHub.
