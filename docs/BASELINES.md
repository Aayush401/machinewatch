# Stage 2 Baselines (Validation Only)

- **Train rows**: 6000 | **Val rows**: 2000 (val failures: 45)
- **Random state**: `42` (baselines are untuned)

| Model | PR-AUC | ROC-AUC | Brier | Recall @ P>=0.5 | Recall @ 0.5 | Precision @ 0.5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (prior) | 0.0225 | 0.5000 | 0.0224 | 0.0000 | 0.0000 | 0.0000 |
| LogReg (RAW, balanced) | 0.3688 | 0.8938 | 0.0754 | 0.3778 | 0.6889 | 0.1435 |
| LogReg (PHYSICS, balanced) | 0.2949 | 0.9112 | 0.0754 | 0.2444 | 0.7778 | 0.1620 |
| DecisionTree depth=3 (RAW) | 0.3662 | 0.7847 | 0.0174 | 0.3111 | 0.3111 | 0.9333 |

## Honest Reading
On validation, LogReg (RAW, balanced) leads the untuned baselines with PR-AUC 0.3688 and ROC-AUC 0.8938, compared to the prior dummy PR-AUC of 0.0225. Adding the three domain interactions lowers balanced LogisticRegression PR-AUC from 0.3688 (RAW) to 0.2949 (PHYSICS) (ROC-AUC 0.8938 vs 0.9112), while class balancing drives poor calibration (Brier 0.0754) and low precision (0.1620) at the uncalibrated 0.5 cutoff. No baseline exceeds 0.99 PR-AUC on RAW or linear PHYSICS features, leaving clear headroom for nonlinear models capable of capturing the dataset's piecewise failure thresholds without touching test.csv.
