# Offline Model Explanations & Shift Robustness

Descriptive post-hoc analysis of the already-locked `lgbm-physics-v1` model using `train.csv` and `val.csv` only (`test.csv` untouched; no retraining, threshold, or calibration changes).

## Dataset Splits Used & Sanity Check

- **Training reference**: `train.csv` (`6000` rows) — used strictly for quantile monitoring bin edges and input proportions.
- **Validation evaluation**: `val.csv` (`2000` rows, `45` failures, base rate `2.2500%`) — used for permutation importance, mean `|TreeSHAP|`, prediction reference distribution, and covariate shift checks.
- **Test set touched**: `False` (`test.csv` never read).
- **TreeSHAP additivity & sigmoid parity check (`1000` validation rows, tolerance `1.0e-06`)**:
  - Max `|sum(contributions) + bias - raw_score|`: `2.665e-14`
  - Max `|sigmoid(raw_score) - predict_proba|`: `0.000e+00`

## Global Importance (`val.csv`)

### 1. Grouped Raw-Input Permutation Importance (PR-AUC Drop, 20 repeats, seed=0)

Raw columns were permuted **before** physics feature computation so derived features (`power_w`, `temp_diff_k`, `wear_x_torque`) moved jointly with their source inputs.

Unshifted validation PR-AUC baseline: `0.8128`.

| Raw input | Column | Mean PR-AUC drop | Std |
| --- | --- | ---: | ---: |
| Torque [Nm] | `torque_nm` | 0.7722 | 0.0089 |
| Tool wear [min] | `tool_wear_min` | 0.3926 | 0.0394 |
| Rotational speed [rpm] | `rotational_speed_rpm` | 0.3159 | 0.0307 |
| Air temperature [K] | `air_temperature_k` | 0.0721 | 0.0329 |
| Process temperature [K] | `process_temperature_k` | 0.0594 | 0.0265 |
| Machine type (L/M/H) | `type` | 0.0207 | 0.0148 |

### 2. Mean Absolute LightGBM TreeSHAP Contribution (`val.csv`, log-odds)

| Model feature | Feature key | Mean |TreeSHAP| (log-odds) | Mean signed (log-odds) |
| --- | --- | ---: | ---: |
| Torque [Nm] | `torque_nm` | 0.6884 | +0.0313 |
| Rotational speed [rpm] | `rotational_speed_rpm` | 0.6528 | +0.0525 |
| Temp gradient (ΔT) [K] | `temp_diff_k` | 0.6112 | -0.1049 |
| Tool wear [min] | `tool_wear_min` | 0.5759 | -0.0308 |
| Process temperature [K] | `process_temperature_k` | 0.4715 | +0.3371 |
| Mechanical power [W] | `power_w` | 0.4534 | -0.0793 |
| Air temperature [K] | `air_temperature_k` | 0.4278 | -0.2586 |
| Wear × Torque [min·Nm] | `wear_x_torque` | 0.3897 | -0.0701 |
| Machine type L | `type_L` | 0.2565 | -0.0048 |
| Machine type M | `type_M` | 0.0798 | +0.0014 |
| Machine type H | `type_H` | 0.0222 | -0.0012 |

## Validation Reference Distribution (Threshold `0.3305`)

- **Validation alert rate**: `1.8500%`
- **Validation mean probability**: `0.0196`

## Covariate Shift Robustness (`val.csv`, `n=2000`, `45` failures)

Fixed shifts were applied to raw validation columns before physics feature derivation; threshold stayed frozen at `0.330490`.

| Scenario | PR-AUC | Recall | Precision | Alert rate | TP / FP / FN / TN |
| --- | ---: | ---: | ---: | ---: | --- |
| Unshifted validation baseline | 0.8128 (+0.0000) | 0.7556 (+0.0000) | 0.9189 (+0.0000) | 1.8500% | 34 / 3 / 11 / 1952 |
| Air temperature +2 K | 0.4111 (-0.4018) | 0.7556 (+0.0000) | 0.1667 (-0.7523) | 10.2000% | 34 / 170 / 11 / 1785 |
| Process temperature +2 K | 0.7797 (-0.0332) | 0.7556 (+0.0000) | 0.8718 (-0.0471) | 1.9500% | 34 / 5 / 11 / 1950 |
| Torque +10% | 0.5063 (-0.3066) | 0.6889 (-0.0667) | 0.2480 (-0.6709) | 6.2500% | 31 / 94 / 14 / 1861 |
| Torque -10% | 0.2220 (-0.5908) | 0.2667 (-0.4889) | 0.4000 (-0.5189) | 1.5000% | 12 / 18 / 33 / 1937 |
| Rotational speed +10% | 0.5522 (-0.2606) | 0.6667 (-0.0889) | 0.3125 (-0.6064) | 4.8000% | 30 / 66 / 15 / 1889 |
| Tool wear +20% | 0.5950 (-0.2178) | 0.8889 (+0.1333) | 0.2299 (-0.6890) | 8.7000% | 40 / 134 / 5 / 1821 |
| Combined small shifts | 0.3833 (-0.4295) | 0.8000 (+0.0444) | 0.0807 (-0.8382) | 22.3000% | 36 / 410 / 9 / 1545 |

## Honest Caveats

- **Correlated inputs share permutation credit**: Even after permuting raw inputs prior to physics feature creation, correlated physical variables (for example, `air_temperature_k` and `process_temperature_k`, or `torque_nm` and `rotational_speed_rpm`) share importance across trees, and permuting one column can create physically implausible combinations.
- **Log-odds, not probability additivity**: LightGBM `pred_contrib=True` decomposes the raw log-odds margin before the logistic sigmoid (`sigma`), so feature contributions do not add linearly on the probability scale.
- **Model behavior, not causal physics**: Both permutation drops and TreeSHAP values describe how the trained LightGBM trees use features to approximate the synthetic decision rules—not physical root causes of mechanical failure.
- **Synthetic dataset & small validation failure sample**: AI4I 2020 is synthetic, and `val.csv` contains only `45` failure events out of `2,000` rows, making precision/recall differences under single-step shifts noisy (each single failure changes recall by ~`0.0222`).
- **Locked test set remains untouched**: None of these analyses read or evaluate `data/processed/test.csv`.
