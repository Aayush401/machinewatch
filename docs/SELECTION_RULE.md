# Stage 4 Pre-Registered Model Selection Rule

## 1. Candidate Models & Feature Set
- **Feature set**: `PHYSICS` only (`RAW` is dropped because Stage 3 expanding-window CV mean PR-AUC on `RAW` was lower by more than `0.10` for every tree family: `rf` `0.4789` vs `0.6831`, `xgb` `0.5398` vs `0.6869`, `lgbm` `0.5107` vs `0.6804`; see [STAGE3_CV_RESULTS.md](STAGE3_CV_RESULTS.md)).
- **Candidate models**: `logreg`, `lgbm`, `xgb`, `rf` (all run with `n_jobs=1`).

## 2. Hyperparameter Tuning Budget & Protocol
- **Sampler**: `sklearn.model_selection.ParameterSampler` with `random_state=0`.
- **Budget**: `20` trials for each of `lgbm`, `xgb`, `rf`; `10` trials for `logreg`.
- **CV scheme**: Same Stage 3 expanding-window time CV on `data/processed/train.csv` (`5` equal chronological blocks, folds `k=1..4`, minimum `15` validation failures per fold). `val.csv` and `test.csv` are never read during tuning.
- **Model seed during tuning**: `seed=0` (one model seed per trial).
- **Fixed Search Spaces**:
  - **`lgbm` & `xgb`**:
    - `n_estimators`: integer uniform `100..400`
    - `max_depth`: integer uniform `2..6`
    - `learning_rate`: `loguniform(0.02, 0.2)`
    - `subsample`: uniform `0.6..1.0`
    - `colsample_bytree`: uniform `0.6..1.0`
    - `min_child_weight` (`xgb`) / `min_child_samples` (`lgbm`): integer uniform `5..40`
    - `reg_lambda`: uniform `0.0..10.0`
    - Fixed imbalance handling: `scale_pos_weight = neg / pos` computed on each training fold (`xgb` uses `tree_method="hist"`, `lgbm` uses `verbose=-1`).
  - **`rf`**:
    - `n_estimators`: integer uniform `100..300`
    - `max_depth`: discrete choice from `[4, 5, ..., 16, None]`
    - `min_samples_leaf`: integer uniform `1..10`
    - `max_features`: choice from `["sqrt", 0.5]`
    - Fixed `class_weight="balanced_subsample"`.
  - **`logreg`**:
    - `C`: `loguniform(0.01, 100.0)`
    - Fixed `class_weight="balanced"`, `max_iter=1000`.

## 3. Finalist Re-Run & Tie-Breaking Selection Rule
- Take each candidate model's best trial (highest mean CV PR-AUC) and re-run expanding-window CV across seeds `0, 1, 2, 3, 4`.
- **Primary selection criterion**: highest mean CV PR-AUC across all folds and seeds from the 5-seed re-run.
- **Simplicity tie-breaker**: if the top two finalists are within `0.02` mean CV PR-AUC of each other, choose the simpler/smaller model according to the strict preference order:
  `logreg < lgbm < xgb < rf`.
- Record the serialized model size in MB (`joblib.dump`) for every finalist trained on full `train.csv`.

## 4. One-Time Validation Confirmation
- Fit the single selected configuration on `data/processed/train.csv` ONLY (never refit on `train + val`, so the Stage 5 locked test evaluates the exact deployed model).
- Score `data/processed/val.csv` **once** using a lock file (`ml/locks/val_confirmation.lock`); refuse to re-run if the lock file already exists.
- Report validation **PR-AUC**, **ROC-AUC**, and **Brier score**.
- **Pass/fail gate**: if validation PR-AUC is below the Stage 2 `LogReg (RAW, balanced)` validation PR-AUC (`0.3688`), declare the selected model **failed** and document it; no re-selection is permitted without a written deviation record.

## 5. Cost Assumptions for Stage 5 Decision Threshold
- Demo cost ratio (illustrative, not real plant costs): **cost of a missed failure = 10 × cost of a false alarm**.
- Report threshold sensitivity on validation predictions across cost ratios **`5:1`**, **`10:1`**, and **`20:1`**.
- The operating probability threshold is chosen on validation predictions only (never on `test.csv`).

## 6. Honest Validation Caveat
- `data/processed/val.csv` contains only `45` positive failures (`2.25%` of `2000` rows), so validation metric differences of a few percentage points are within sampling noise and should not be over-interpreted.
