# Split Design — AI4I 2020 Predictive Maintenance

## Honest Dataset Note
- The AI4I 2020 Predictive Maintenance dataset is **synthetic**, generated from simulated process physics with **rule-based failure labels** (`TWF`, `HDF`, `PWF`, `OSF`) plus random noise (`RNF`).
- Because of the synthetic generation process, split behavior and autocorrelation observed in inspection must be interpreted carefully rather than treated as real factory telemetry.

## Time-Aware Split Strategy
Data is ordered strictly by `UDI` (1 to 10000) and partitioned into three contiguous, non-overlapping chronological blocks:
- **Train (60%)**: `UDI` 1–6000 (6,000 rows)
- **Validation (20%)**: `UDI` 6001–8000 (2,000 rows)
- **Test (20%)**: `UDI` 8001–10000 (2,000 rows)

## Target & Feature Selection
- **Target column**: `Machine failure`
- **Dropped columns (identifiers & target leakage)**:
  - `UDI` (row sequence identifier)
  - `Product ID` (unit identifier)
  - `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (component failure-mode flags that directly leak or compose `Machine failure`)
- **Retained feature columns**:
  - `Type`
  - `Air temperature [K]`
  - `Process temperature [K]`
  - `Rotational speed [rpm]`
  - `Torque [Nm]`
  - `Tool wear [min]`

## Split Guardrails
`make_split.py` enforces all of the following before writing outputs:
1. **Contiguous blocks**: Each split forms a single contiguous `UDI` interval with no gaps or duplicates.
2. **No overlap**: `train`, `val`, and `test` `UDI` sets are strictly disjoint.
3. **Chronological ordering**: `max(train UDI) < min(val UDI)` and `max(val UDI) < min(test UDI)` (`train < val < test`).
4. **Total row conservation**: `len(train) + len(val) + len(test) == 10000`.
5. **Minimum positive class support**: At least **30** failures (`Machine failure == 1`) in each of `train`, `val`, and `test`.

## Evaluation & Cross-Validation Policy
- **Locked test set**: The `test` block (`UDI` 8001–10000) MUST NOT be inspected for model selection, feature engineering, or threshold tuning; it is reserved exclusively for the final locked evaluation in Stage 5.
- **Cross-validation on `train`**: Any cross-validation inside `train` (`UDI` 1–6000) will use **expanding-window time folds** respecting `UDI` order (no random k-fold shuffling across time).
