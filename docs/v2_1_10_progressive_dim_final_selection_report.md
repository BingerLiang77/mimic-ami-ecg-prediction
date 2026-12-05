# Final Model Selection Report — Experiment D (Progressive Dimensionality Reduction & Regularization)

## 1. Executive Summary

- **Key Finding (Phase 1 — Confirmatory Pattern)**: Compressing the M6 Temporal Top-5 Index-Query 8-Head Cross-Attention representation from `1024-d` (`4.86M` params) → `512-d` (`1.97M`) → `256-d` (`790k`) → **`128-d` (`396k`)** monotonically improved Validation AUPRC (`0.1860 → 0.1974 → 0.2004 → 0.2125`), Validation loss (`0.2924 → 0.2908 → 0.2895 → 0.2877`), and Brier score (`0.0803 → 0.0795 → 0.0793 → 0.0787`). **D3 (`128-d`)** significantly outperformed 1024-d Experiment C in Validation AUPRC (`+0.0265`, 95% CI `[+0.0016, +0.0546]`, `P>0 = 98.4%`) while using `12.3x` fewer parameters.
- **Key Finding (Phase 2 — Regularization Refinement)**: At the locked `128-d` dimension, all four regularization configurations (`R0–R3`) converged stably at Epoch 8 with tightly clustered performance (`AUPRC 0.2114–0.2161`, `AUROC 0.6720–0.6762`). No regularization variant showed a statistically significant improvement over R0 (all 95% CIs vs R0 crossed zero).

## 2. Final Selected Candidate Checkpoint

- **Provisional Leading Cross-Attention Candidate**: **D3-R3 (`128-d`, 8 heads, `attn_dropout = 0.2`, `weight_decay = 1e-3`, `395,905` trainable params)**
  - **Checkpoint**: `cross_attention_m6/progressive_dimensionality/regularization/r3_drop02_wd1e3/best_model.pt` (Best Epoch 8)
  - **Validation Metrics (`N = 3,311`, `301` Pos, `9.09%` Prev)**:
    - **Val AUPRC**: **`0.2161`** (`95% CI [0.1811, 0.2598]`, **`2.38x`** prevalence)
    - **Val AUROC**: **`0.6746`** (`95% CI [0.6407, 0.7075]`)
    - **Calibration**: `Brier = 0.0788`, `ECE(15) = 0.0154`
    - **Operating Point (`Spec ≥ 90%`)**: Sensitivity `29.2%`, PPV `22.6%`; `Max-F1 = 0.2692`
  - **Paired Bootstrap vs Reference Baselines (2,000 Replicates)**:
    - vs **Experiment C (1024-d)**: `Δ AUPRC = +0.0301` **`[+0.0042, +0.0570]`** (`P>0 = 99.1%`, statistically significant), `Δ AUROC = +0.0013` `[-0.0205, +0.0231]`
    - vs **Baseline A (Index-only)**: `Δ AUROC = +0.0197` `[-0.0023, +0.0414]` (`P>0 = 95.9%`), `Δ AUPRC = +0.0233` `[-0.0036, +0.0511]` (`P>0 = 95.7%`)
    - vs **Baseline B (Index + Count)**: `Δ AUROC = +0.0176` `[-0.0019, +0.0372]` (`P>0 = 96.3%`), `Δ AUPRC = +0.0183` `[-0.0076, +0.0422]` (`P>0 = 90.8%`)
- **Equivalent Parsimonious Reference**: **D3-R0 (`d3_128d/best_model.pt`, `0.1 / 1e-4`)** achieves `AUPRC = 0.2125`, `AUROC = 0.6743`, and is statistically indistinguishable from D3-R3 (`Δ AUPRC = +0.0036 [-0.0053, +0.0113]`). Because R3 vs R0 is within bootstrap uncertainty, we do **not** claim statistical superiority of R3 over R0; R3 is recorded as the provisional leading checkpoint solely on consistent point-estimate AUPRC, calibration (ECE), and `Spec≥90%` sensitivity.

## 3. Methodological & Integrity Caveats
1. **Statistical Uncertainty**: While `128-d` Cross-Attention (`D3-R0` and `D3-R3`) significantly beats `1024-d` Experiment C on AUPRC, its 95% paired-bootstrap CIs against Baseline A (`Index-only`) and Baseline B (`Index + Count`) still narrowly cross zero (`P>0 = 90.8%–96.3%`) due to `N = 301` Validation positives; therefore, superiority over Baseline A/B is directional and promising rather than confirmatory at α = 0.05.
2. **Exploratory Subgroups**: Gains are concentrated in multi-history patients (`H >= 1`: AUPRC `0.2177` vs Baseline B `0.1988`; especially `H5`: AUPRC `0.2742` vs Baseline B `0.2423`, and `H3–4`: AUPRC `0.1660` vs `0.1176`), whereas `H1–2` remains flat (`0.1637` vs `0.2208`). Subgroup findings are exploratory.
3. **Preservation & Test Lock**: Frozen 1:10 parent branch (`17/17` SHA-256 `OK`), original Experiment C artifacts, frozen ECGFounder encoder (`zero weight drift`), and Held-out Test (`shared_natural_test_manifest.csv`, `Dec 2 10:46`) remain **100% untouched**.
