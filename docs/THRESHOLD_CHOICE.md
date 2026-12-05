# Validation Threshold & Calibration Choice

- **Selected model**: `lgbm` on `PHYSICS` (fit on `train.csv`, 6000 rows)
- **Validation set**: `val.csv` (2000 rows, 45 failures)
- **Calibration rule**: Adopt Platt scaling (sigmoid) ONLY if 5-fold CV on `val.csv` yields lower Brier score than the uncalibrated model.
- **Calibration decision**: **REJECTED** (`cv_brier=0.007319 >= uncal_brier=0.007042`)
- **Adopted deployment version**: `uncalibrated`
- **Primary operating threshold (10:1 FN:FP demo cost)**: `0.330490`

## Platt Calibration 5-Fold CV Check (Validation Only)
| Version | Brier Score | ECE (10 bins) | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Uncalibrated (`val`) | 0.007042 | 0.006092 | 0.8128 | 0.9556 |
| Platt 5-fold CV (`val` OOF) | 0.007319 | 0.003068 | - | - |
| Platt full-`val` fit | 0.007213 | 0.002673 | 0.8128 | 0.9556 |

Fitted full-`val` Platt sigmoid parameters (on raw classifier margin): `a = -0.629110`, `b = 0.532139` (`p_cal = sigmoid(-(a * f(x) + b))`).

### Per-Fold Validation Calibration Brier Scores
| Fold | Val Rows | Failures | Uncalibrated Brier | Platt Calibrated Brier |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 400 | 9 | 0.012579 | 0.012065 |
| 2 | 400 | 9 | 0.007780 | 0.008237 |
| 3 | 400 | 9 | 0.000733 | 0.001658 |
| 4 | 400 | 9 | 0.005814 | 0.006799 |
| 5 | 400 | 9 | 0.008303 | 0.007836 |

## Cost-Sensitivity Thresholds on Validation — Uncalibrated
Demo assumptions (`cost_FN = ratio * cost_FP`, `cost_FP = 1`; not real plant costs):

| Cost Ratio (FN:FP) | Threshold | Total Cost | Expected Cost / Run | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5:1 | 0.330490 | 58 | 0.0290 | 34 | 3 | 11 | 0.9189 | 0.7556 |
| 10:1 | 0.330490 | 113 | 0.0565 | 34 | 3 | 11 | 0.9189 | 0.7556 |
| 20:1 | 0.009807 | 181 | 0.0905 | 40 | 81 | 5 | 0.3306 | 0.8889 |

## Cost-Sensitivity Thresholds on Validation — Platt-Calibrated (full val fit)
Demo assumptions (`cost_FN = ratio * cost_FP`, `cost_FP = 1`; not real plant costs):

| Cost Ratio (FN:FP) | Threshold | Total Cost | Expected Cost / Run | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5:1 | 0.273632 | 58 | 0.0290 | 34 | 3 | 11 | 0.9189 | 0.7556 |
| 10:1 | 0.273632 | 113 | 0.0565 | 34 | 3 | 11 | 0.9189 | 0.7556 |
| 20:1 | 0.031209 | 181 | 0.0905 | 40 | 81 | 5 | 0.3306 | 0.8889 |

## Summary
Platt scaling rejected on validation 5-fold CV (Brier 0.007319 vs 0.007042; ECE 0.003068 vs 0.006092). Deployment uses the `uncalibrated` predictions with primary 10:1 threshold `0.330490`. Both uncalibrated and Platt-calibrated versions will be evaluated once on `test.csv` per `docs/TEST_PROTOCOL.md`.
