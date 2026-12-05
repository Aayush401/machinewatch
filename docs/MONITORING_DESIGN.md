# Monitoring & Drift Design (`GET /api/v1/monitoring/summary` & `/monitoring`)

## Goals
1. Measure input covariate shift and prediction score distribution changes strictly in Postgres SQL (`O(1)` query count) against frozen offline reference distributions (`ml/artifacts/reference_stats.json`, verified by SHA-256 against `model_manifest.json` at API startup).
2. Keep telemetry private per authenticated account (`user_id`), surfacing clear sample-size safeguards rather than noisy drift alarms on tiny windows.
3. State honestly what is **not** monitored because no ground-truth failure outcome labels arrive after scoring.

## Population Stability Index (PSI) & Limits
For each of the 6 raw inputs (`type`, `air_temperature_k`, `process_temperature_k`, `rotational_speed_rpm`, `torque_nm`, `tool_wear_min`), we compare recent bin proportions $q_i$ (across caller runs in the last `days` UTC calendar days) against frozen `train.csv` quantile proportions $p_i$ (`type` uses fixed `["L", "M", "H"]` category proportions):

$$\text{PSI} = \sum_{i} (q_i - p_i) \ln\left(\frac{q_i}{p_i}\right)$$

Empty/zero bins are clamped with $\epsilon = 10^{-6}$ before renormalizing so identical distributions still yield `0.0` while avoiding division-by-zero or $\ln(0)$.

Rule-of-thumb status thresholds returned alongside `psi_thresholds_note`:
- `< 0.10`: `"stable"`
- `0.10` to `0.25`: `"moderate shift"`
- `> 0.25`: `"large shift"`

**Limitations of PSI**:
- These cutoffs are empirical rules of thumb, not calibrated $p$-values or hypothesis tests.
- Univariate per-feature PSI cannot detect joint correlation shifts across features (for example, `air_temperature_k` moving cleanly with `process_temperature_k` while `temp_diff_k` stays fixed or flips).
- Because the AI4I 2020 training split uses 10 quantiles, quantile bin widths mirror `train.csv` density rather than uniform engineering tolerance bands.

## Minimum Sample Rule (`>= 30` Runs)
When `run_count < 30` in the selected UTC window (`7`, `30`, or `90` days):
- `GET /api/v1/monitoring/summary` returns `insufficient_data: true`, `psi: null`, and `status: null` for all 6 inputs while still returning sample and alert counts.
- `/monitoring` renders only counts and `"Not enough runs for drift statistics (need 30)"` so users do not act on noisy `5–20` sample fluctuations.

## Why Per-User Isolation
- Every prediction row and batch upload is owned by a single `user_id`. Aggregating globally across visitors would leak one demo user's synthetic `"Load demo data"` uploads (or intentional stress tests) into another user's monitoring screen.
- Because `ix_predictions_user_created_desc` indexes `(user_id, created_at DESC)`, both `GET /api/v1/monitoring/summary` (executing `2` SQL queries total) and `/dashboard/summary` scan only the caller's rows in the active UTC window.

## What Is NOT Monitored
- **No label / concept / accuracy drift**: MachineWatch has **no ground-truth feedback loop** collecting actual post-run mechanical failures, so live precision, recall, F1, or calibration error in deployment cannot be measured or monitored.
- **No physical root-cause verification**: Shifts in prediction proportions (`prediction_distribution` vs `val.csv`) or alert rates reflect model output behavior on user-submitted telemetry, not confirmed equipment degradation.
- **Demo data triggers intentional drift**: Rows created by the Dashboard `"Load demo data"` button are skewed toward high-stress synthetic operating points and will register as input/score drift under `/monitoring`.
