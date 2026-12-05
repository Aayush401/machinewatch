# Stage 5 Locked Test Evaluation Results

- **Selected model**: `lgbm` on `PHYSICS` (fit on `train.csv` ONLY, 6000 rows; no refit)
- **Test set**: `test.csv` (2000 rows, `UDI` 8001–10000, 39 failures, base rate 1.9500%)
- **Lock file**: `ml\locks\test.lock`
- **Validation calibration decision**: Platt scaling **REJECTED** on `val.csv` 5-fold CV -> deployed version: **`uncalibrated`** (primary 10:1 threshold `0.330490`)
- **Bootstrap CIs**: Moving-block bootstrap (`block_length=50`, `n_resamples=2000`, `seed=0`, 95% percentile CI)

## Model Comparison on Test (95% Block-Bootstrap CIs)
| Model | Thresh | PR-AUC (95% CI) | ROC-AUC (95% CI) | Brier (95% CI) | ECE | Recall (95% CI) | Precision (95% CI) | TP | FP | FN | TN | Total Cost (10:1) | Exp. Cost / Run |
| --- | ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected LGBM PHYSICS (uncalibrated) [Adopted] | 0.3305 | 0.7349 (0.6036–0.8603) | 0.9393 (0.8708–0.9783) | 0.0091 (0.0051–0.0119) | 0.0090 | 0.7179 (0.5641–0.8500) | 0.7000 (0.6098–0.8800) | 28 | 12 | 11 | 1949 | 122 | 0.0610 |
| Selected LGBM PHYSICS (Platt-calibrated) | 0.2736 | 0.7349 (0.6036–0.8603) | 0.9393 (0.8708–0.9783) | 0.0081 (0.0045–0.0109) | 0.0040 | 0.7179 (0.5641–0.8500) | 0.7000 (0.6098–0.8800) | 28 | 12 | 11 | 1949 | 122 | 0.0610 |
| Dummy (prior, Stage 2) | 0.5000 | 0.0195 (0.0130–0.0270) | 0.5000 (0.5000–0.5000) | 0.0196 (0.0137–0.0265) | 0.0230 | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) | 0 | 0 | 39 | 1961 | 390 | 0.1950 |
| LogReg RAW (Stage 2) | 0.5000 | 0.3847 (0.2626–0.5602) | 0.8848 (0.8119–0.9411) | 0.0308 (0.0238–0.0368) | 0.0773 | 0.5641 (0.4390–0.7097) | 0.3235 (0.2206–0.4923) | 22 | 46 | 17 | 1915 | 216 | 0.1080 |
| LogReg PHYSICS (Stage 4 best) | 0.5000 | 0.3563 (0.2347–0.4947) | 0.9053 (0.8532–0.9485) | 0.0391 (0.0318–0.0448) | 0.0874 | 0.6154 (0.4483–0.7609) | 0.2222 (0.1379–0.3333) | 24 | 84 | 15 | 1877 | 234 | 0.1170 |

## Cost Sensitivity on Test (Validation-Chosen Thresholds)
Demo assumptions (`cost_FN = ratio * cost_FP`, `cost_FP = 1`; illustrative only, not real money):

| Version | Cost Ratio (FN:FP) | Val Threshold | Test Total Cost | Exp. Cost / Run | TP | FP | FN | TN | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated | 5:1 | 0.330490 | 67 | 0.0335 | 28 | 12 | 11 | 1949 | 0.7000 | 0.7179 |
| Uncalibrated | 10:1 | 0.330490 | 122 | 0.0610 | 28 | 12 | 11 | 1949 | 0.7000 | 0.7179 |
| Uncalibrated | 20:1 | 0.009807 | 281 | 0.1405 | 28 | 61 | 11 | 1900 | 0.3146 | 0.7179 |
| Platt-Calibrated | 5:1 | 0.273632 | 67 | 0.0335 | 28 | 12 | 11 | 1949 | 0.7000 | 0.7179 |
| Platt-Calibrated | 10:1 | 0.273632 | 122 | 0.0610 | 28 | 12 | 11 | 1949 | 0.7000 | 0.7179 |
| Platt-Calibrated | 20:1 | 0.031209 | 281 | 0.1405 | 28 | 61 | 11 | 1900 | 0.3146 | 0.7179 |

## Reliability Table on Test — Uncalibrated (Adopted) (ECE = 0.008981)
| Bin | Count | Mean Pred | Empirical Pos Rate | |Diff| |
| --- | ---: | ---: | ---: | ---: |
| `[0.0, 0.1)` | 1952 | 0.0011 | 0.0056 | 0.0045 |
| `[0.1, 0.2)` | 3 | 0.1280 | 0.0000 | 0.1280 |
| `[0.2, 0.3)` | 5 | 0.2248 | 0.0000 | 0.2248 |
| `[0.3, 0.4)` | 1 | 0.3830 | 0.0000 | 0.3830 |
| `[0.4, 0.5)` | 0 | - | - | - |
| `[0.5, 0.6)` | 3 | 0.5499 | 0.0000 | 0.5499 |
| `[0.6, 0.7)` | 3 | 0.6775 | 0.3333 | 0.3441 |
| `[0.7, 0.8)` | 2 | 0.7610 | 0.5000 | 0.2610 |
| `[0.8, 0.9)` | 4 | 0.8434 | 0.2500 | 0.5934 |
| `[0.9, 1.0]` | 27 | 0.9885 | 0.9259 | 0.0626 |

## Reliability Table on Test — Platt-Calibrated (Val Fit) (ECE = 0.003992)
| Bin | Count | Mean Pred | Empirical Pos Rate | |Diff| |
| --- | ---: | ---: | ---: | ---: |
| `[0.0, 0.1)` | 1950 | 0.0045 | 0.0056 | 0.0011 |
| `[0.1, 0.2)` | 5 | 0.1332 | 0.0000 | 0.1332 |
| `[0.2, 0.3)` | 5 | 0.2123 | 0.0000 | 0.2123 |
| `[0.3, 0.4)` | 2 | 0.3441 | 0.0000 | 0.3441 |
| `[0.4, 0.5)` | 5 | 0.4533 | 0.2000 | 0.2533 |
| `[0.5, 0.6)` | 4 | 0.5719 | 0.5000 | 0.0719 |
| `[0.6, 0.7)` | 2 | 0.6696 | 0.0000 | 0.6696 |
| `[0.7, 0.8)` | 3 | 0.7236 | 0.6667 | 0.0569 |
| `[0.8, 0.9)` | 0 | - | - | - |
| `[0.9, 1.0]` | 24 | 0.9716 | 0.9583 | 0.0133 |

## Error Analysis on Test (`uncalibrated` at `0.330490`; Analysis Only, Never Features)

### By Machine Type
| Type | Rows | Failures | Failure Rate | Pred Pos | TP | FP | FN | Recall | Precision | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L | 1184 | 32 | 2.70% | 27 | 22 | 5 | 10 | 0.6875 | 0.8148 | 0.7496 | 0.0113 |
| M | 595 | 7 | 1.18% | 10 | 6 | 4 | 1 | 0.8571 | 0.6000 | 0.8019 | 0.0063 |
| H | 221 | 0 | 0.00% | 3 | 0 | 3 | 0 | - | 0.0000 | - | 0.0044 |

### By Tool Wear Tertile (Train Cut Points: `72.0` min, `146.0` min)
| Wear Tertile | Rows | Failures | Failure Rate | Pred Pos | TP | FP | FN | Recall | Precision | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low (<= 72.0) | 697 | 3 | 0.43% | 4 | 3 | 1 | 0 | 1.0000 | 0.7500 | 1.0000 | 0.0002 |
| Mid (72.0–146.0] | 674 | 3 | 0.45% | 4 | 3 | 1 | 0 | 1.0000 | 0.7500 | 0.9167 | 0.0011 |
| High (> 146.0) | 629 | 33 | 5.25% | 32 | 22 | 10 | 11 | 0.6667 | 0.6875 | 0.7056 | 0.0274 |

### By Failure Mode Flag
| Failure Mode | Flagged Rows | Actual Failures (`Machine failure=1`) | Detected | Missed | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| TWF | 10 | 10 | 1 | 9 | 0.1000 |
| HDF | 0 | 0 | 0 | 0 | - |
| PWF | 10 | 10 | 10 | 0 | 1.0000 |
| OSF | 21 | 21 | 21 | 0 | 1.0000 |
| RNF | 0 | 0 | 0 | 0 | - |
| No Flag | 2 | 2 | 0 | 2 | 0.0000 |

### Stability Across 4 Consecutive 500-Row Blocks
| Block | Rows | Failures | Failure Rate | Pred Pos | TP | FP | FN | Recall | Precision | PR-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block 1 (UDI 8001–8500) | 500 | 10 | 2.00% | 12 | 7 | 5 | 3 | 0.7000 | 0.5833 | 0.7263 | 0.0119 |
| Block 2 (UDI 8501–9000) | 500 | 7 | 1.40% | 6 | 4 | 2 | 3 | 0.5714 | 0.6667 | 0.6478 | 0.0082 |
| Block 3 (UDI 9001–9500) | 500 | 9 | 1.80% | 8 | 6 | 2 | 3 | 0.6667 | 0.7500 | 0.7126 | 0.0084 |
| Block 4 (UDI 9501–10000) | 500 | 13 | 2.60% | 14 | 11 | 3 | 2 | 0.8462 | 0.7857 | 0.8537 | 0.0078 |

## Figures
- Reliability diagram: `docs/figures/reliability_curve.png`
- Precision-Recall curve: `docs/figures/pr_curve.png`
- Recall by failure mode: `docs/figures/recall_by_failure_mode.png`

## Honest Reading
On the locked 2,000-row test set (39 failures), the adopted `uncalibrated` LightGBM model on `PHYSICS` achieves PR-AUC 0.7349 (95% CI 0.6036–0.8603) and ROC-AUC 0.9393 (95% CI 0.8708–0.9783), substantially outperforming untuned Stage 2 LogReg RAW (0.3847) and Stage 4 LogReg PHYSICS (0.3563). At the validation-chosen 10:1 operating threshold (`0.3305`), it catches 28 of 39 failures (recall 0.7179, precision 0.7000, 12 false positive(s), 11 false negative(s)) for a 10:1 demo expected cost of 0.0610 per run. Across failure modes, the model misses 11 failure(s) concentrated in TWF (9/10 missed), No Flag (2/2 missed), reflecting the impossibility of predicting random/unflagged failures and sparse wear-only cases from instantaneous sensor readings alone. Performance across the four consecutive 500-row chronological blocks shows recall ranging from 0.5714 to 0.8462 (wide confidence intervals reflect only 39 total test positives, roughly 8–12 per block), while ECE remains low at 0.0090 (Brier 0.0091). Crucially, AI4I 2020 is a synthetic dataset generated by known deterministic physical thresholds plus random noise, so strong test discrimination reflects recovery of synthetic data-generating rules rather than guaranteed generalization to real industrial machinery under unmodeled sensor drift.
