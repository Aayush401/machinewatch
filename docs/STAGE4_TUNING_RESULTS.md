# Stage 4 Tuning & Selection Results (Train CV Only)

- **Feature set**: `PHYSICS` only (`RAW` dropped per `docs/SELECTION_RULE.md`)
- **MLflow**: experiment `mw-stage4-tuning` at `sqlite:///mlflow.db`
- **Sampler**: `ParameterSampler` (`random_state=0`, 20 trials for trees, 10 for `logreg`)
- **Finalist verification**: best trial per model re-run across seeds `0..4` (5 seeds x 4 folds = 20 evals)

| Model | Best Trial | PR-AUC (5-seed mean +/- std) | ROC-AUC (mean +/- std) | Brier (mean +/- std) | Size (MB) | Best Hyperparameters |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `lgbm` | 5 | 0.7184 +/- 0.1415 | 0.9411 +/- 0.0443 | 0.0343 +/- 0.0346 | 0.436 | `colsample_bytree=0.6745, learning_rate=0.1091, max_depth=6, min_child_samples=39, n_estimators=228, reg_lambda=0.1879, subsample=0.8471` |
| `xgb` | 0 | 0.6750 +/- 0.1671 | 0.9094 +/- 0.0919 | 0.0405 +/- 0.0313 | 0.174 | `colsample_bytree=0.8195, learning_rate=0.1038, max_depth=5, min_child_weight=8, n_estimators=109, reg_lambda=6.236, subsample=0.7538` |
| `rf` | 4 | 0.6686 +/- 0.1678 | 0.9061 +/- 0.1007 | 0.0316 +/- 0.0344 | 2.224 | `max_depth=16, max_features=sqrt, min_samples_leaf=2, n_estimators=139` |
| `logreg` | 6 | 0.4416 +/- 0.0560 | 0.8728 +/- 0.0657 | 0.1363 +/- 0.0304 | 0.004 | `C=0.5628` |

## Selected Model
- **Winner**: `lgbm` on `PHYSICS`
- **Why**: Selected `lgbm` with highest mean CV PR-AUC (0.7184), beating runner-up `xgb` (0.6750) by 0.0434 (> 0.02).
