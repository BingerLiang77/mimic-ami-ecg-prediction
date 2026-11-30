# `src/evaluation/` — Locked Dual-View Held-Out Evaluation

Planned module location for Discrimination (AUROC, AUPRC), Calibration (Brier score, calibration slope/intercept, reliability curves), and Subgroup / Sensitivity evaluation.

## Separation of Validation Tuning vs. Held-Out Test Views

1. **Hyperparameter & Threshold Selection:** Performed strictly on `validation.h5` (`N = 1,746`: `158` positive / `1,588` negative).
2. **Locked Final Test Evaluation (`natural_test.h5`):** Evaluated only on locked model checkpoints across both views of the same held-out 15% patient split:
   - **`sampled_test` (`N = 1,756`: `160` positive / `1,596` negative, `9.11%` prevalence):** Age- and sex-matched `1:10` case-control view (`in_1_10_sampled_cohort == 1`).
   - **`natural_test` (`N = 13,820`: `160` positive / `13,660` negative, `1.158%` prevalence):** Full un-downsampled held-out clinical presentation view for real-world AUPRC, PPV/NPV, and calibration assessment.
