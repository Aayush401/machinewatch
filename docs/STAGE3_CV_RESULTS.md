# Stage 3 Time-Ordered Cross-Validation Results (Train Only)

- **Dataset**: `data/processed/train.csv` (6000 rows, 255 failures)
- **Validation & Test splits**: untouched (`val.csv` and `test.csv` guarded).
- **CV scheme**: 5 equal chronological blocks (`k=1..4` expanding window, >= 15 val failures/fold).
- **MLflow**: experiment `mw-stage3-cv` at `sqlite:///mlflow.db`
- **Stage 2 reference**: untuned `LogReg (RAW, balanced)` val PR-AUC = `0.3688`

| Model | Feature Set | Seeds | Folds x Seeds | PR-AUC (mean +/- std) | ROC-AUC (mean +/- std) | Brier (mean +/- std) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dummy` | `RAW` | 1 | 4 | 0.0462 +/- 0.0443 | 0.5000 +/- 0.0000 | 0.0447 +/- 0.0421 |
| `logreg` | `RAW` | 1 | 4 | 0.4412 +/- 0.0857 | 0.8529 +/- 0.0936 | 0.1501 +/- 0.0513 |
| `logreg` | `PHYSICS` | 1 | 4 | 0.4341 +/- 0.0585 | 0.8771 +/- 0.0704 | 0.1369 +/- 0.0340 |
| `rf` | `RAW` | 5 | 20 | 0.4789 +/- 0.1227 | 0.9044 +/- 0.0621 | 0.0387 +/- 0.0347 |
| `rf` | `PHYSICS` | 5 | 20 | 0.6831 +/- 0.1506 | 0.9290 +/- 0.0582 | 0.0312 +/- 0.0362 |
| `xgb` | `RAW` | 5 | 20 | 0.5398 +/- 0.1517 | 0.8687 +/- 0.1502 | 0.0553 +/- 0.0388 |
| `xgb` | `PHYSICS` | 5 | 20 | 0.6869 +/- 0.1948 | 0.8999 +/- 0.1076 | 0.0373 +/- 0.0338 |
| `lgbm` | `RAW` | 5 | 20 | 0.5107 +/- 0.1087 | 0.8706 +/- 0.1409 | 0.0544 +/- 0.0358 |
| `lgbm` | `PHYSICS` | 5 | 20 | 0.6804 +/- 0.1660 | 0.9088 +/- 0.0696 | 0.0382 +/- 0.0319 |

## Honest Reading
Across expanding-window folds on train, the dummy prior baseline averages PR-AUC 0.0462 +/- 0.0443, while 6 of 8 model/feature configurations beat the Stage 2 logistic validation baseline (0.3688) by more than one fold-to-fold standard deviation: logreg (PHYSICS: 0.4341 +/- 0.0585), rf (PHYSICS: 0.6831 +/- 0.1506), xgb (RAW: 0.5398 +/- 0.1517), xgb (PHYSICS: 0.6869 +/- 0.1948), lgbm (RAW: 0.5107 +/- 0.1087), lgbm (PHYSICS: 0.6804 +/- 0.1660). Configurations that do not exceed 0.3688 by more than their spread are: logreg (RAW: 0.4412 +/- 0.0857), rf (RAW: 0.4789 +/- 0.1227), reflecting either linear capacity limits or large fold-to-fold variance across chronological blocks. No winner is declared in Stage 3; hyperparameter tuning and model selection against `val.csv` are deferred to Stage 4.
