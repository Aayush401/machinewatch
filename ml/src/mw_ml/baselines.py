"""Untuned Stage 2 baseline models trained on train.csv and evaluated on val.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from mw_ml.features import build_physics_features, build_raw_features
from mw_ml.io import DEFAULT_TRAIN_PATH, DEFAULT_VAL_PATH, TARGET_COLUMN, load_train_val
from mw_ml.metrics import compute_binary_metrics

DEFAULT_OUTPUT = Path("docs/BASELINES.md")
RANDOM_STATE = 42


def evaluate_baselines(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> list[dict[str, float | str]]:
    """Train all fixed baselines on train and evaluate them on val."""
    x_train_raw = build_raw_features(train_df)
    x_val_raw = build_raw_features(val_df)
    x_train_phys = build_physics_features(train_df)
    x_val_phys = build_physics_features(val_df)

    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()
    y_val = val_df[TARGET_COLUMN].astype(int).to_numpy()

    specs = [
        (
            "Dummy (prior)",
            DummyClassifier(strategy="prior", random_state=RANDOM_STATE),
            x_train_raw,
            x_val_raw,
        ),
        (
            "LogReg (RAW, balanced)",
            Pipeline(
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
            ),
            x_train_raw,
            x_val_raw,
        ),
        (
            "LogReg (PHYSICS, balanced)",
            Pipeline(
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
            ),
            x_train_phys,
            x_val_phys,
        ),
        (
            "DecisionTree depth=3 (RAW)",
            DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
            x_train_raw,
            x_val_raw,
        ),
    ]

    results: list[dict[str, float | str]] = []
    for name, estimator, x_tr, x_va in specs:
        estimator.fit(x_tr, y_train)
        y_prob = estimator.predict_proba(x_va)[:, 1]
        metrics = compute_binary_metrics(y_val, y_prob)
        results.append({"model": name, **metrics})
    return results


def format_baselines_markdown(
    results: list[dict[str, float | str]],
    *,
    n_train: int,
    n_val: int,
    val_failures: int,
) -> str:
    """Format baseline results table and 3 honest interpretation sentences."""
    lines = [
        "# Stage 2 Baselines (Validation Only)",
        "",
        f"- **Train rows**: {n_train} | **Val rows**: {n_val} (val failures: {val_failures})",
        f"- **Random state**: `{RANDOM_STATE}` (baselines are untuned)",
        "",
        "| Model | PR-AUC | ROC-AUC | Brier | Recall @ P>=0.5 | Recall @ 0.5 | Precision @ 0.5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results:
        lines.append(
            f"| {row['model']} | {row['pr_auc']:.4f} | {row['roc_auc']:.4f} | "
            f"{row['brier']:.4f} | {row['recall_at_precision_0_5']:.4f} | "
            f"{row['recall_at_0_5']:.4f} | {row['precision_at_0_5']:.4f} |"
        )

    best_non_dummy = max(
        (r for r in results if str(r["model"]) != "Dummy (prior)"),
        key=lambda r: float(r["pr_auc"]),
    )
    lr_raw = next(r for r in results if str(r["model"]) == "LogReg (RAW, balanced)")
    lr_phys = next(r for r in results if str(r["model"]) == "LogReg (PHYSICS, balanced)")
    any_above_99 = any(float(r["pr_auc"]) > 0.99 for r in results)

    sentence_1 = (
        f"On validation, {best_non_dummy['model']} leads the untuned baselines with "
        f"PR-AUC {best_non_dummy['pr_auc']:.4f} and ROC-AUC {best_non_dummy['roc_auc']:.4f}, "
        f"compared to the prior dummy PR-AUC of {results[0]['pr_auc']:.4f}."
    )
    direction = "lifts" if float(lr_phys["pr_auc"]) >= float(lr_raw["pr_auc"]) else "lowers"
    sentence_2 = (
        f"Adding the three domain interactions {direction} balanced LogisticRegression PR-AUC "
        f"from {lr_raw['pr_auc']:.4f} (RAW) to {lr_phys['pr_auc']:.4f} (PHYSICS) "
        f"(ROC-AUC {lr_raw['roc_auc']:.4f} vs {lr_phys['roc_auc']:.4f}), while class "
        f"balancing drives poor calibration (Brier {lr_phys['brier']:.4f}) and low precision "
        f"({lr_phys['precision_at_0_5']:.4f}) at the uncalibrated 0.5 cutoff."
    )
    if any_above_99:
        sentence_3 = (
            "WARNING: At least one baseline scored above 0.99 PR-AUC, which is a warning sign "
            "of rule-derived labels rather than a realistic real-world generalization result."
        )
    else:
        sentence_3 = (
            "No baseline exceeds 0.99 PR-AUC on RAW or linear PHYSICS features, leaving clear "
            "headroom for nonlinear models capable of capturing the dataset's piecewise "
            "failure thresholds without touching test.csv."
        )

    lines.extend(["", "## Honest Reading", f"{sentence_1} {sentence_2} {sentence_3}", ""])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Train untuned Stage 2 baseline models on train and evaluate on val.",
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
    """CLI entrypoint for baseline evaluation."""
    args = build_parser().parse_args(argv)
    train_df, val_df = load_train_val(args.train_path, args.val_path)
    results = evaluate_baselines(train_df, val_df)
    report = format_baselines_markdown(
        results,
        n_train=len(train_df),
        n_val=len(val_df),
        val_failures=int(val_df[TARGET_COLUMN].sum()),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
