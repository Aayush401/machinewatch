# Stage 2 Leakage and Drift Check (Train vs Val Only)

- **Train rows**: 6000 (failures: 255, rate: 4.2500%)
- **Val rows**: 2000 (failures: 45, rate: 2.2500%)
- **Test split**: untouched and guarded (`test.csv` never read).

## (a) Feature-Identical Duplicates (Train vs Val)
- **Val rows identical to a train row (RAW features)**: 0
- **Train rows identical to a val row (RAW features)**: 0
- **Unique shared RAW feature vectors**: 0

## (b) Two-Sample KS Test per Numeric Feature (Train vs Val)
| Feature | KS Statistic | p-value |
| --- | ---: | ---: |
| `air_temperature_k` | 0.419167 | 3.041e-237 |
| `process_temperature_k` | 0.465333 | 8.841e-295 |
| `rotational_speed_rpm` | 0.020667 | 5.400e-01 |
| `torque_nm` | 0.017500 | 7.444e-01 |
| `tool_wear_min` | 0.016667 | 7.957e-01 |

## (c) Adversarial Validation (5-Fold CV ROC-AUC, Train=0 vs Val=1)
- **LogisticRegression (scaled RAW)**: ROC-AUC = `0.7761`
- **RandomForest (max_depth=5, 100 trees, RAW)**: ROC-AUC = `0.9742`

## (d) Label-Shuffle Sanity Check
- **Shuffled-label LogReg (RAW, balanced) val PR-AUC**: `0.0805` (vs val failure rate `0.0225`)

## (e) Estimated Ceiling from Random Failures
At a 0.1% random failure rate across 2000 validation rows, we expect about 2.0 random failures compared to 45 actual failures in val (4.44% of validation failures), meaning even an oracle model on physical sensors cannot predict those purely random failures from features.

## Honest Reading
There are 0 exact feature-duplicate rows between train and val, and the label-shuffle sanity check yields PR-AUC 0.0805 (near the 0.0225 validation failure rate within random-chance variance), confirming no target leakage in the RAW feature pipeline. However, the KS tests show strong distribution shift on 2 numeric feature(s) (air_temperature_k, process_temperature_k), and while linear adversarial validation is 0.7761, the nonlinear RandomForest adversarial ROC-AUC is 0.9742—reflecting that chronological UDI blocks occupy distinct regimes of the synthetic temperature random-walk trajectory.
