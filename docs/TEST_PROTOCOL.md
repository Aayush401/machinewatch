# Stage 5 Locked Test Protocol — MachineWatch

This protocol is frozen and committed **before** reading `data/processed/test.csv`. No model choice, hyperparameter, feature set, calibration rule, or decision threshold may be modified after inspecting test predictions.

## 1. Model & Fit Policy
- **Selected configuration**: `ml/models/selected_config.json` (`lgbm` on `PHYSICS`, `seed=0`, Stage 4 Trial 5 hyperparameters: `colsample_bytree=0.674532937330704`, `learning_rate=0.10913100954910915`, `max_depth=6`, `min_child_samples=39`, `n_estimators=228`, `reg_lambda=0.18789800436355142`, `subsample=0.8470541988303508`, with `scale_pos_weight = neg / pos` from `train.csv`).
- **Fit policy**: Fit on `data/processed/train.csv` (`UDI` 1–6000, 6,000 rows) **only**. Do **not** refit on `train + val`.
- **Validation gate verified**: `docs/VAL_CONFIRMATION.md` confirms validation PR-AUC = `0.8128` (`>= 0.3688` Stage 2 LogReg RAW baseline).

## 2. One-Time Test Evaluation & Lock Discipline
- **Test set**: `data/processed/test.csv` (`UDI` 8001–10000, 2,000 rows, 39 failures per `ml/splits/split_manifest.json`).
- **Single-access guard**: `test.csv` may be read **only** by `ml/src/mw_ml/final_test.py`, **once**.
- **Lock file**: `ml/locks/test.lock`. `final_test.py` checks for this lock file before reading `test.csv` and refuses to run if it already exists.
- **Metadata alignment for error analysis**: Because `data/processed/test.csv` dropped leakage columns (`UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`), `final_test.py` reads the `UDI > 8000` slice of `data/raw/ai4i2020.csv` (verifying its SHA-256 against `ml/splits/split_manifest.json` and verifying exact row-by-row equality on `Type`, all 5 numeric sensor columns, and `Machine failure` against `test.csv`) strictly for post-prediction error analysis—never as model features.

## 3. Evaluation Metrics
Computed on `test.csv` for all models and operating points:
- **PR-AUC** (`average_precision_score`)
- **ROC-AUC** (`roc_auc_score`)
- **Brier score** (`brier_score_loss`)
- **Expected Calibration Error (ECE)** using **10 equal-width bins** over `[0.0, 1.0]` (`[0.0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]`):
  $$\text{ECE} = \sum_{b=1}^{10} \frac{n_b}{N} \left|\text{frac\_pos}_b - \text{mean\_pred}_b\right|$$
  Also report the full **10-bin reliability table** (`bin`, `count`, `mean_pred`, `frac_pos`, `abs_diff`).
- **Recall and precision** at the validation-chosen threshold (`y_prob >= threshold`).
- **Confusion matrix** (`TP`, `FP`, `FN`, `TN`) at the chosen threshold.
- **Total cost and expected cost per run**:
  $$\text{total\_cost} = \text{cost\_FN} \times \text{FN} + \text{cost\_FP} \times \text{FP}, \qquad \text{expected\_cost\_per\_run} = \frac{\text{total\_cost}}{N}$$

## 4. Confidence Intervals (Moving-Block Bootstrap)
- **Method**: Moving-block bootstrap on `test.csv` rows in ascending `UDI` order (`8001..10000`).
- **Parameters**:
  - Block length: `50`
  - Resamples: `2000`
  - Random seed: `0` (`np.random.default_rng(0)`)
  - Interval: `95%` percentile CI (`2.5`th and `97.5`th percentiles)
- **Metrics with CIs**: `PR-AUC`, `ROC-AUC`, `Brier`, `recall` (at chosen threshold), and `precision` (at chosen threshold).

## 5. Reference Models (Evaluated in the Same Single Run, Never Tuned)
All reference models are fit on `train.csv` only and evaluated on `test.csv` in the same run alongside the selected model (`lgbm` on `PHYSICS`, both uncalibrated and Platt-calibrated):
1. **Dummy (prior)**: `DummyClassifier(strategy="prior", random_state=42)` on `RAW` features.
2. **LogReg RAW (Stage 2)**: `StandardScaler` + `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)` on `RAW` features.
3. **LogReg PHYSICS (Stage 4 best)**: `StandardScaler` + `LogisticRegression(class_weight="balanced", max_iter=1000, C=0.5627932047415171, random_state=0)` on `PHYSICS` features.

## 6. Decision Threshold Selection (Validation Only)
- Chosen strictly on `val.csv` (`UDI` 6001–8000) predictions by `ml/src/mw_ml/choose_threshold.py` and saved to `ml/models/threshold.json` and `docs/THRESHOLD_CHOICE.md` **before** running `final_test.py`.
- **Objective**: Minimize `cost_FN * FN + cost_FP * FP` with `cost_FP = 1` unit.
- **Primary ratio**: `cost_FN : cost_FP = 10 : 1`.
- **Sensitivity grid**: `5:1`, `10:1`, `20:1` — thresholds chosen on `val.csv` for each ratio, and all three evaluated on `test.csv`.
- **Caveat**: Cost weights (`5:1`, `10:1`, `20:1`) are illustrative demo assumptions, not real plant financial costs.

## 7. Probability Calibration Rule (Validation Only)
- Fit **Platt scaling (sigmoid calibration)** (`CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid")`) on `val.csv` predictions of the train-fit selected model.
- Evaluate out-of-sample calibration performance using **5-fold stratified CV on `val.csv`** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`): fit sigmoid calibration on each 4/5 validation fold and evaluate out-of-fold predictions on all 2,000 validation rows.
- **Adoption rule**: Adopt Platt scaling for deployment **ONLY if** 5-fold CV Brier score on `val.csv` is strictly lower than the uncalibrated model's `val.csv` Brier score.
- **Test evaluation**: Decide adoption on `val.csv` before touching `test.csv`; evaluate **both** uncalibrated and Platt-calibrated versions on `test.csv` and report both in `docs/TEST_RESULTS.md`.

## 8. Post-Prediction Error Analysis on Test (Analysis Only, Never Features)
Evaluate the adopted operating model on `test.csv` across four slices:
1. **By `Type`**: `L`, `M`, `H`.
2. **By `Tool wear [min]` tertile**: cut points computed from `train.csv` (`33.33%` and `66.67%` quantiles) only and applied to `test.csv`.
3. **By failure mode flags**: recall per `TWF`, `HDF`, `PWF`, `OSF`, `RNF`, and for failures with **no flag set** (`Machine failure == 1` and `TWF == HDF == PWF == OSF == RNF == 0`).
4. **By 4 consecutive blocks of 500 rows**: stability over time (`UDI` 8001–8500, 8501–9000, 9001–9500, 9501–10000).

## 9. Governance & Reporting
- No modifications to model, features, hyperparameters, calibration decision, or thresholds after `test.csv` is evaluated.
- Results—including failures missed and synthetic-data limitations—must be reported honestly.
- Any deviation from this protocol must be documented as an explicit, labelled deviation.
