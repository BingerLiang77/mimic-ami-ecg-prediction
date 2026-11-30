# `src/models/` — ECG Predictive Model Architectures

Planned module location for 12-lead ECG neural network and hybrid clinical-ECG architectures (e.g., 1D ResNet-18 baseline, multi-scale 1D ConvNet / Transformer backbones).

All models consume canonical 12-lead physical `mV` tensors of shape `(batch_size, 12, 5000)` at `500 Hz` (`I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`) loaded via `src.data.AMIWaveformDataset`.
