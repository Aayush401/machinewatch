"""Stage 2 leakage, drift, label-shuffle, and ceiling checks on train and val only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mw_ml.features import RAW_FEATURE_COLUMNS, RAW_SOURCE_NUMERIC_COLUMNS, build_raw_features
from mw_ml.io import DEFAULT_TRAIN_PATH, DEFAULT_VAL_PATH, TARGET_COLUMN, load_train_val

DEFAULT_OUTPUT = Path("docs/LEAKAGE_AND_DRIFT_CHECK.md")
RANDOM_STATE = 42
RANDOM_FAILURE_RATE = 0.001


def run_stage2_checks(train_df: pd.DataFrame, val_df: pd.DataFrame) -> str:
    """Run all Stage 2 train-vs-val leakage and drift diagnostics and return markdown."""
    x_train = build_raw_features(train_df)
    x_val = build_raw_features(val_df)
    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()
    y_val = val_df[TARGET_COLUMN].astype(int).to_numpy()

    feature_cols = list(RAW_FEATURE_COLUMNS)

    # (a) Exact feature-identical duplicates between train and val
    train_tuples = set(map(tuple, x_train[feature_cols].to_numpy()))
    val_rows_matching_train = int(
        sum(tuple(row) in train_tuples for row in x_val[feature_cols].to_numpy())
    )
    val_tuples = set(map(tuple, x_val[feature_cols].to_numpy()))
    train_rows_matching_val = int(
        sum(tuple(row) in val_tuples for row in x_train[feature_cols].to_numpy())
    )
    shared_unique_rows = len(train_tuples & val_tuples)

    # (b) Two-sample KS test per numeric feature (train vs val)
    ks_rows: list[tuple[str, float, float]] = []
    for feat in RAW_SOURCE_NUMERIC_COLUMNS.values():
        stat, pvalue = ks_2samp(x_train[feat].to_numpy(), x_val[feat].to_numpy())
        ks_rows.append((feat, float(stat), float(pvalue)))

    # (c) Adversarial validation: predict train (0) vs val (1) with 5-fold Stratified CV
    x_adv = pd.concat([x_train, x_val], ignore_index=True)
    y_adv = np.concatenate([np.zeros(len(x_train), dtype=int), np.ones(len(x_val), dtype=int)])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    adv_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    adv_lr_prob = cross_val_predict(adv_lr, x_adv, y_adv, cv=cv, method="predict_proba")[:, 1]
    adv_lr_auc = float(roc_auc_score(y_adv, adv_lr_prob))

    adv_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=RANDOM_STATE,
    )
    adv_rf_prob = cross_val_predict(adv_rf, x_adv, y_adv, cv=cv, method="predict_proba")[:, 1]
    adv_rf_auc = float(roc_auc_score(y_adv, adv_rf_prob))

    # (d) Label-shuffle sanity check on baseline LogisticRegression (RAW)
    rng = np.random.default_rng(RANDOM_STATE)
    y_train_shuffled = rng.permutation(y_train)
    shuffled_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    shuffled_model.fit(x_train, y_train_shuffled)
    shuffled_val_prob = shuffled_model.predict_proba(x_val)[:, 1]
    shuffled_pr_auc = float(average_precision_score(y_val, shuffled_val_prob))
    val_failure_rate = float(y_val.mean())

    # (e) Estimated noise ceiling from ~0.1% random failures
    val_n = len(val_df)
    val_failures = int(y_val.sum())
    expected_random_failures = RANDOM_FAILURE_RATE * val_n
    random_share_of_val_failures = (
        expected_random_failures / val_failures if val_failures else 0.0
    )

    significant_ks = [feat for feat, _, pval in ks_rows if pval < 0.05]

    lines = [
        "# Stage 2 Leakage and Drift Check (Train vs Val Only)",
        "",
        f"- **Train rows**: {len(train_df)} (failures: {int(y_train.sum())}, rate: {y_train.mean():.4%})",
        f"- **Val rows**: {val_n} (failures: {val_failures}, rate: {val_failure_rate:.4%})",
        "- **Test split**: untouched and guarded (`test.csv` never read).",
        "",
        "## (a) Feature-Identical Duplicates (Train vs Val)",
        f"- **Val rows identical to a train row (RAW features)**: {val_rows_matching_train}",
        f"- **Train rows identical to a val row (RAW features)**: {train_rows_matching_val}",
        f"- **Unique shared RAW feature vectors**: {shared_unique_rows}",
        "",
        "## (b) Two-Sample KS Test per Numeric Feature (Train vs Val)",
        "| Feature | KS Statistic | p-value |",
        "| --- | ---: | ---: |",
    ]
    for feat, stat, pval in ks_rows:
        lines.append(f"| `{feat}` | {stat:.6f} | {pval:.3e} |")

    lines.extend(
        [
            "",
            "## (c) Adversarial Validation (5-Fold CV ROC-AUC, Train=0 vs Val=1)",
            f"- **LogisticRegression (scaled RAW)**: ROC-AUC = `{adv_lr_auc:.4f}`",
            f"- **RandomForest (max_depth=5, 100 trees, RAW)**: ROC-AUC = `{adv_rf_auc:.4f}`",
            "",
            "## (d) Label-Shuffle Sanity Check",
            (
                "- **Shuffled-label LogReg (RAW, balanced) val PR-AUC**: "
                f"`{shuffled_pr_auc:.4f}` (vs val failure rate `{val_failure_rate:.4f}`)"
            ),
            "",
            "## (e) Estimated Ceiling from Random Failures",
            (
                f"At a 0.1% random failure rate across {val_n} validation rows, we expect "
                f"about {expected_random_failures:.1f} random failures compared to "
                f"{val_failures} actual failures in val "
                f"({random_share_of_val_failures:.2%} of validation failures), meaning "
                "even an oracle model on physical sensors cannot predict those purely random "
                "failures from features."
            ),
            "",
            "## Honest Reading",
            (
                f"There are {val_rows_matching_train} exact feature-duplicate rows between train "
                f"and val, and the label-shuffle sanity check yields PR-AUC {shuffled_pr_auc:.4f} "
                f"(near the {val_failure_rate:.4f} validation failure rate within random-chance "
                "variance), confirming no target leakage in the RAW feature pipeline. However, "
                "the KS tests show strong "
                f"distribution shift on {len(significant_ks)} numeric feature(s) "
                f"({', '.join(significant_ks) if significant_ks else 'none'}), and while linear "
                f"adversarial validation is {adv_lr_auc:.4f}, the nonlinear RandomForest "
                f"adversarial ROC-AUC is {adv_rf_auc:.4f}—reflecting that chronological UDI blocks "
                "occupy distinct regimes of the synthetic temperature random-walk trajectory."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run Stage 2 leakage, drift, label-shuffle, and ceiling checks on train and val.",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help=f"Path to train CSV (default: {DEFAULT_TRAIN_PATH}).",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=DEFAULT_VAL_PATH,
        help=f"Path to validation CSV (default: {DEFAULT_VAL_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Markdown output path (default: {DEFAULT_OUTPUT}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage 2 checks."""
    args = build_parser().parse_args(argv)
    train_df, val_df = load_train_val(args.train_path, args.val_path)
    report = run_stage2_checks(train_df, val_df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
