# Stage 4 One-Time Validation Confirmation

- **Selected model**: `lgbm` on `PHYSICS`
- **Fit policy**: Trained on `train.csv` ONLY (6000 rows; no refit on train+val).
- **Validation set**: `val.csv` (2000 rows, 45 failures).
- **Model artifact**: `models\selected_model.joblib` (0.436 MB, gitignored).
- **Lock file**: `ml\locks\val_confirmation.lock`
- **Gate vs Stage 2 LogReg RAW (0.3688 PR-AUC)**: **PASSED**

## Validation Metrics
| Metric | Value |
| --- | ---: |
| PR-AUC | 0.8128 |
| ROC-AUC | 0.9556 |
| Brier score | 0.0070 |
| Recall @ Precision >= 0.5 | 0.8000 |
| Recall @ 0.5 | 0.7333 |
| Precision @ 0.5 | 0.9429 |

## Demo Cost-Sensitivity Thresholds on Validation
Demo assumptions (missed failure cost = ratio x false alarm cost; 1 false alarm = 1 unit):

| Cost Ratio (FN:FP) | Chosen Threshold | Total Cost | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5:1 | 0.3305 | 58 | 34 | 3 | 11 | 0.9189 | 0.7556 |
| 10:1 | 0.3305 | 113 | 34 | 3 | 11 | 0.9189 | 0.7556 |
| 20:1 | 0.0098 | 181 | 40 | 81 | 5 | 0.3306 | 0.8889 |

## Honest Reading
With the 10:1 demo cost ratio, the validation-optimal threshold is `0.3305` (recall `0.7556`, precision `0.9189`). Because `val.csv` contains only 45 failures, differences of a few percentage points or a couple of misclassified rows reflect small-sample noise.
