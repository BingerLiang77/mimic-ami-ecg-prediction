# GitHub – Google Drive – Google Colab Workflow Guide

This guide defines the reproducible three-tier workflow separating **public/versioned code (GitHub)**, **restricted frozen datasets & experiment artifacts (private Google Drive)**, and **ephemeral GPU compute (Google Colab)**.

---

## 1. Recommended Google Drive Folder Structure

Upload the locally staged `waveform_preprocessed_v1/` folder (`1.948 GiB`, `9` files) to a **private, access-restricted Google Drive account** compliant with your PhysioNet Data Use Agreement:

```text
MyDrive/
└── mimic_ami_ecg/
    ├── datasets/
    │   └── waveform_preprocessed_v1/          # <-- Read-only frozen v1 dataset (DO NOT MODIFY)
    │       ├── train.h5                       # 704.27 MB
    │       ├── validation.h5                  # 150.12 MB
    │       ├── natural_test.h5                # 1,136.68 MB
    │       ├── preprocessed_metadata.parquet  # 0.32 MB
    │       ├── preprocessing_qc_manifest.csv  # 3.13 MB
    │       ├── excluded_67_ecgs.csv           # 0.01 MB
    │       ├── preprocessing_qc_report.md
    │       ├── freeze_metadata.json
    │       └── SHA256SUMS.txt
    │
    └── experiments/                           # <-- Dedicated per-run outputs written from Colab
        └── resnet18_scratch_v1/
            ├── config.yaml
            ├── environment.txt
            ├── training_log.csv
            ├── best_model.pt
            ├── final_model.pt
            ├── validation_metrics.json
            ├── test_metrics.json
            └── run_metadata.json
```

> **Data Governance Guardrails:**
> - Never enable public link-sharing ("Anyone with the link") on `MyDrive/mimic_ami_ecg/`.
> - Never overwrite files inside `datasets/waveform_preprocessed_v1/`. Any future preprocessing change must create a new versioned directory (e.g., `waveform_preprocessed_v2/`) with a new checksum manifest.
> - Never commit `.h5`, `.parquet`, `.pt`, or patient-level `.csv` files back to GitHub.

---

## 2. Step-by-Step First Launch in Google Colab

1. **Upload the Frozen Dataset Package Once:**  
   Upload the local folder `google_drive_upload/waveform_preprocessed_v1/` to `MyDrive/mimic_ami_ecg/datasets/waveform_preprocessed_v1/`.
2. **Open the Notebook in Colab:**  
   In Google Colab, select **File → Open notebook → GitHub**, enter `https://github.com/BingerLiang77/mimic-ami-ecg-prediction`, and open `notebooks/colab_training.ipynb`.
3. **Select a GPU Runtime:**  
   Click **Runtime → Change runtime type → Hardware accelerator: GPU** (any available GPU: T4, L4, or A100 — the code auto-detects hardware via `torch.cuda.is_available()`).
4. **Run the Notebook Top-to-Bottom (Restartable Design):**
   - **Cell 1 (Repo Sync & Dependencies):** Clones the repo into `/content/mimic-ami-ecg-prediction` (or pulls latest commit if restarted) and installs `requirements.txt`.
   - **Cell 2 (Drive Mount & Path Config):** Mounts Google Drive at `/content/drive` and reads configurable paths (`ECG_DRIVE_DATA_DIR`, `ECG_DATA_DIR`, `ECG_EXP_ROOT`).
   - **Cell 3 (Compute & Seed Initialization):** Detects GPU/CPU hardware and sets deterministic seeds (`42`).
   - **Cell 4 (Local NVMe Staging & Checksum Verification):** Copies `train.h5`, `validation.h5`, `natural_test.h5`, and metadata from `/content/drive/...` to `/content/data/waveform_preprocessed_v1` (~15–30 seconds once per Colab VM) to eliminate slow network-mounted Drive I/O during training epochs, then runs `scripts/verify_dataset.py` against `manifests/SHA256SUMS.txt`.
   - **Cell 5 (PyTorch DataLoader Smoke Check):** Instantiates `AMIWaveformDataset` and `build_dev_dataloaders` (`train` + `validation`), verifying batch tensor shapes `(64, 12, 5000)`, `float32`, and finite values while keeping `natural_test.h5` untouched.
   - **Cell 6 (Experiment Provenance Logging):** Creates `MyDrive/mimic_ami_ecg/experiments/<experiment_name>/` and writes `config.yaml`, `environment.txt`, and `run_metadata.json` (recording exact Git commit hash, `waveform_preprocessed_v1` version, random seed, GPU model, and package versions).

---

## 3. Running Verification Locally

You can run the exact same checksum and HDF5 integrity check locally without Colab:

```bash
python scripts/verify_dataset.py \
  --data-dir /path/to/waveform_preprocessed_v1 \
  --manifest manifests/SHA256SUMS.txt
```
