"""Run Stage 3 expanding-window CV across models, feature sets, and seeds with MLflow."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from mw_ml.cv import DEFAULT_MIN_FOLD_FAILURES, DEFAULT_N_BLOCKS, evaluate_expanding_cv
from mw_ml.features import VALID_FEATURE_SETS
from mw_ml.io import DEFAULT_TRAIN_PATH, TARGET_COLUMN, load_train_only
from mw_ml.pipelines import DETERMINISTIC_MODELS, build_pipeline

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "mw-stage3-cv"
DEFAULT_OUTPUT = Path("docs/STAGE3_CV_RESULTS.md")
DEFAULT_SEEDS = (0, 1, 2, 3, 4)
EVALUATED_MODELS = ("logreg", "rf", "xgb", "lgbm")
STAGE2_LOGREG_VAL_PR_AUC = 0.3688


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def _extract_hyperparams(model_name: str, feature_set: str, seed: int) -> dict[str, Any]:
    sample = build_pipeline(model_name, feature_set, seed)
    clf = sample.named_steps["clf"]
    raw_params = clf.get_params()
    cleaned: dict[str, Any] = {}
    for key, val in raw_params.items():
        if key == "scale_pos_weight" and model_name in {"xgb", "lgbm"}:
            cleaned[f"hp_{key}"] = "neg_over_pos_per_fold"
        elif isinstance(val, str | int | float | bool) or val is None:
            cleaned[f"hp_{key}"] = val
        else:
            cleaned[f"hp_{key}"] = str(val)
    return cleaned


def run_cv_experiment(
    train_df: pd.DataFrame,
    *,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    n_blocks: int = DEFAULT_N_BLOCKS,
    min_val_failures: int = DEFAULT_MIN_FOLD_FAILURES,
) -> list[dict[str, Any]]:
    """Run expanding-window CV for dummy + all (model, feature_set, seed) and log to MLflow."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    git_commit = _get_git_commit()

    run_specs: list[tuple[str, str, int]] = [("dummy", "RAW", seeds[0])]
    for model_name in EVALUATED_MODELS:
        model_seeds = (seeds[0],) if model_name in DETERMINISTIC_MODELS else seeds
        for feature_set in VALID_FEATURE_SETS:
            for seed in model_seeds:
                run_specs.append((model_name, feature_set, seed))

    records: list[dict[str, Any]] = []
    for model_name, feature_set, seed in run_specs:
        fold_rows = evaluate_expanding_cv(
            train_df,
            feature_set=feature_set,
            pipeline_factory=lambda spw, m=model_name, fs=feature_set, s=seed: build_pipeline(
                m, fs, s, scale_pos_weight=spw
            ),
            n_blocks=n_blocks,
            min_val_failures=min_val_failures,
        )

        pr_aucs = [float(r["pr_auc"]) for r in fold_rows]
        roc_aucs = [float(r["roc_auc"]) for r in fold_rows]
        briers = [float(r["brier"]) for r in fold_rows]

        mean_pr, std_pr = _mean_std(pr_aucs)
        mean_roc, std_roc = _mean_std(roc_aucs)
        mean_brier, std_brier = _mean_std(briers)

        run_name = f"{model_name}-{feature_set}-seed{seed}"
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("git_commit", git_commit)
            mlflow.log_params(
                {
                    "model": model_name,
                    "feature_set": feature_set,
                    "seed": seed,
                    "n_blocks": n_blocks,
                    "min_val_failures": min_val_failures,
                    **_extract_hyperparams(model_name, feature_set, seed),
                }
            )
            metrics_to_log: dict[str, float] = {
                "mean_pr_auc": mean_pr,
                "std_pr_auc": std_pr,
                "mean_roc_auc": mean_roc,
                "std_roc_auc": std_roc,
                "mean_brier": mean_brier,
                "std_brier": std_brier,
            }
            for r in fold_rows:
                k = int(r["fold"])
                metrics_to_log[f"fold_{k}_pr_auc"] = float(r["pr_auc"])
                metrics_to_log[f"fold_{k}_roc_auc"] = float(r["roc_auc"])
                metrics_to_log[f"fold_{k}_brier"] = float(r["brier"])
            mlflow.log_metrics(metrics_to_log)

        records.append(
            {
                "model": model_name,
                "feature_set": feature_set,
                "seed": seed,
                "fold_rows": fold_rows,
            }
        )

    return records


def summarize_and_format_markdown(
    records: list[dict[str, Any]],
    *,
    n_train: int,
    train_failures: int,
    tracking_uri: str,
    experiment_name: str,
) -> str:
    """Aggregate fold scores across folds and seeds and write docs/STAGE3_CV_RESULTS.md."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec["model"]), str(rec["feature_set"]))
        grouped.setdefault(key, []).extend(rec["fold_rows"])

    summary_rows: list[dict[str, Any]] = []
    for (model_name, feature_set), fold_rows in grouped.items():
        pr_mean, pr_std = _mean_std([float(r["pr_auc"]) for r in fold_rows])
        roc_mean, roc_std = _mean_std([float(r["roc_auc"]) for r in fold_rows])
        brier_mean, brier_std = _mean_std([float(r["brier"]) for r in fold_rows])
        n_seeds = sum(
            1
            for rec in records
            if rec["model"] == model_name and rec["feature_set"] == feature_set
        )
        summary_rows.append(
            {
                "model": model_name,
                "feature_set": feature_set,
                "n_seeds": n_seeds,
                "n_evals": len(fold_rows),
                "pr_mean": pr_mean,
                "pr_std": pr_std,
                "roc_mean": roc_mean,
                "roc_std": roc_std,
                "brier_mean": brier_mean,
                "brier_std": brier_std,
            }
        )

    lines = [
        "# Stage 3 Time-Ordered Cross-Validation Results (Train Only)",
        "",
        f"- **Dataset**: `data/processed/train.csv` ({n_train} rows, {train_failures} failures)",
        "- **Validation & Test splits**: untouched (`val.csv` and `test.csv` guarded).",
        "- **CV scheme**: 5 equal chronological blocks (`k=1..4` expanding window, >= 15 val failures/fold).",
        f"- **MLflow**: experiment `{experiment_name}` at `{tracking_uri}`",
        (
            f"- **Stage 2 reference**: untuned `LogReg (RAW, balanced)` val PR-AUC = "
            f"`{STAGE2_LOGREG_VAL_PR_AUC:.4f}`"
        ),
        "",
        "| Model | Feature Set | Seeds | Folds x Seeds | PR-AUC (mean +/- std) | ROC-AUC (mean +/- std) | Brier (mean +/- std) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| `{row['model']}` | `{row['feature_set']}` | {row['n_seeds']} | "
            f"{row['n_evals']} | {row['pr_mean']:.4f} +/- {row['pr_std']:.4f} | "
            f"{row['roc_mean']:.4f} +/- {row['roc_std']:.4f} | "
            f"{row['brier_mean']:.4f} +/- {row['brier_std']:.4f} |"
        )

    non_dummy = [r for r in summary_rows if r["model"] != "dummy"]
    beats_by_spread = [
        f"{r['model']} ({r['feature_set']}: {r['pr_mean']:.4f} +/- {r['pr_std']:.4f})"
        for r in non_dummy
        if (r["pr_mean"] - STAGE2_LOGREG_VAL_PR_AUC) > r["pr_std"]
    ]
    does_not_beat = [
        f"{r['model']} ({r['feature_set']}: {r['pr_mean']:.4f} +/- {r['pr_std']:.4f})"
        for r in non_dummy
        if (r["pr_mean"] - STAGE2_LOGREG_VAL_PR_AUC) <= r["pr_std"]
    ]

    dummy_row = next(r for r in summary_rows if r["model"] == "dummy")
    sentence_1 = (
        f"Across expanding-window folds on train, the dummy prior baseline averages "
        f"PR-AUC {dummy_row['pr_mean']:.4f} +/- {dummy_row['pr_std']:.4f}, while "
        f"{len(beats_by_spread)} of {len(non_dummy)} model/feature configurations beat "
        f"the Stage 2 logistic validation baseline ({STAGE2_LOGREG_VAL_PR_AUC:.4f}) by "
        f"more than one fold-to-fold standard deviation: "
        f"{', '.join(beats_by_spread) if beats_by_spread else 'none'}."
    )
    sentence_2 = (
        f"Configurations that do not exceed {STAGE2_LOGREG_VAL_PR_AUC:.4f} by more than "
        f"their spread are: {', '.join(does_not_beat) if does_not_beat else 'none'}, "
        "reflecting either linear capacity limits or large fold-to-fold variance across "
        "chronological blocks."
    )
    sentence_3 = (
        "No winner is declared in Stage 3; hyperparameter tuning and model selection "
        "against `val.csv` are deferred to Stage 4."
    )

    lines.extend(["", "## Honest Reading", f"{sentence_1} {sentence_2} {sentence_3}", ""])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run Stage 3 expanding-window CV on train.csv and log runs to MLflow.",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help=f"Path to train CSV (default: {DEFAULT_TRAIN_PATH}).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=DEFAULT_TRACKING_URI,
        help=f"MLflow tracking URI (default: {DEFAULT_TRACKING_URI}).",
    )
    parser.add_argument(
        "--experiment",
        default=DEFAULT_EXPERIMENT,
        help=f"MLflow experiment name (default: {DEFAULT_EXPERIMENT}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Markdown results output path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Random seeds for stochastic models (default: 0 1 2 3 4).",
    )
    parser.add_argument(
        "--n-blocks",
        type=int,
        default=DEFAULT_N_BLOCKS,
        help=f"Number of equal chronological blocks (default: {DEFAULT_N_BLOCKS}).",
    )
    parser.add_argument(
        "--min-val-failures",
        type=int,
        default=DEFAULT_MIN_FOLD_FAILURES,
        help=f"Minimum validation failures per fold (default: {DEFAULT_MIN_FOLD_FAILURES}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage 3 CV."""
    args = build_parser().parse_args(argv)
    train_df = load_train_only(args.train_path)
    records = run_cv_experiment(
        train_df,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
        seeds=tuple(args.seeds),
        n_blocks=args.n_blocks,
        min_val_failures=args.min_val_failures,
    )
    report = summarize_and_format_markdown(
        records,
        n_train=len(train_df),
        train_failures=int(train_df[TARGET_COLUMN].sum()),
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
