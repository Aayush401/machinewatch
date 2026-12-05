# Architecture & Design Decisions

Record key technical and product decisions here.

## Template

### YYYY-MM-DD — Short Title
- **Date**: YYYY-MM-DD
- **Status**: Proposed | Accepted | Superseded
- **Context**:
- **Decision**:
- **Consequences**:

### ADR-001 — Drop RAW Feature Set in Favor of PHYSICS
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: In Stage 3 expanding-window CV on `train.csv` (`docs/STAGE3_CV_RESULTS.md`), `PHYSICS` outperformed `RAW` by more than `0.10` mean PR-AUC across every tree family (`rf`: `0.6831` vs `0.4789`; `xgb`: `0.6869` vs `0.5398`; `lgbm`: `0.6804` vs `0.5107`).
- **Decision**: Drop `RAW` for Stage 4 tuning and evaluate all candidate models (`logreg`, `lgbm`, `xgb`, `rf`) on `PHYSICS` features only.
- **Consequences**: Halves tuning compute and focuses capacity on physically meaningful interactions (`power_w`, `temp_diff_k`, `wear_x_torque`).

### ADR-002 — Pre-Register Stage 4 Selection Rule Before Tuning
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Running hyperparameter search and post-hoc model selection on validation risks overfitting and selection bias.
- **Decision**: Commit the exact search spaces, `ParameterSampler` budget (`20` trials; `10` for `logreg`, `seed=0`), 5-seed finalist CV re-run, `0.02` PR-AUC simplicity tie-breaker (`logreg < lgbm < xgb < rf`), train-only fit policy, and demo cost ratios (`5:1`, `10:1`, `20:1`) in `docs/SELECTION_RULE.md` prior to running any tuning.
- **Consequences**: Enforces an auditable, single-shot validation confirmation via `ml/locks/val_confirmation.lock`.

### ADR-003 — Validation Set Size Caution
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: `data/processed/val.csv` (`UDI` 6001–8000) contains only `45` failures out of `2000` rows.
- **Decision**: Use `val.csv` strictly as a one-time confirmation gate against the Stage 2 baseline (`0.3688` PR-AUC) and for Stage 5 threshold calibration, rather than for iterative tuning.
- **Consequences**: Small validation differences (a few percentage points) are treated as sampling noise rather than grounds for re-selection.

### ADR-004 — Commit Fitted Deployment Model Artifact (`ml/artifacts/model.joblib`)
- **Date**: 2026-12-05
- **Status**: Accepted
- **Context**: Deviation from the no-weights rule: 0.4 MB model committed deliberately for deployment; integrity protected by sha256 in manifest.
- **Decision**: Copy the train-only fitted pipeline (`models/selected_model.joblib`) to `ml/artifacts/model.joblib` with a targeted `.gitignore` exception (`!ml/artifacts/model.joblib`, keeping all other `*.joblib` files ignored) and record its SHA-256 digest and metadata in `ml/artifacts/model_manifest.json`.
- **Consequences**: Enables reproducible, self-contained inference and integrity verification before deserializing `joblib` without retraining or exposing `val.csv`/`test.csv`.
