# Evaluation Protocol — MachineWatch

## Scope & Data Discipline
- **Target**: `Machine failure` (binary classification: `0` = normal, `1` = failure).
- **Allowed splits in Stage 2–4**: `data/processed/train.csv` (`UDI` 1–6000) and `data/processed/val.csv` (`UDI` 6001–8000) ONLY.
- **Locked test set**: `data/processed/test.csv` (`UDI` 8001–10000) MUST NOT be read or used in any check, baseline, feature selection, or tuning decision until the locked Stage 5 evaluation.
- **Decisions**: All model comparisons, diagnostics, and iterations during development use validation (`val.csv`) and training CV only. Model selection and probability threshold rules will be written before Stage 4/5 runs.

## Metrics
- **Primary metric**: **PR-AUC** (`average_precision_score`) on `val`.
- **Secondary metrics**:
  - **ROC-AUC** (`roc_auc_score`)
  - **Brier score** (`brier_score_loss`)
  - **Recall at Precision >= 0.5** (maximum recall achieved across decision thresholds where precision is at least `0.5`)
  - **Recall and Precision at threshold `0.5`** (`y_prob >= 0.5`)

## Feature Sets
No identifier or failure-mode leakage columns (`UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`) may appear in any feature set.

- **`RAW`**:
  - `Type` one-hot encoded (`type_H`, `type_L`, `type_M`)
  - `Air temperature [K]`
  - `Process temperature [K]`
  - `Rotational speed [rpm]`
  - `Torque [Nm]`
  - `Tool wear [min]`
- **`PHYSICS`**:
  - All `RAW` features, plus:
  - `power` = `Torque [Nm] * Rotational speed [rpm] * (2 * pi / 60)` (mechanical power in Watts)
  - `temp_diff` = `Process temperature [K] - Air temperature [K]`
  - `wear_x_torque` = `Tool wear [min] * Torque [Nm]`

## Baseline Policy
- Baseline models are fixed reference points with `random_state=42` and are **never tuned**.
