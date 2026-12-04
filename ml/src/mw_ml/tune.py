"""Budgeted Stage 4 hyperparameter tuning on train.csv with MLflow logging."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import ParameterSampler

from mw_ml.cv import DEFAULT_MIN_FOLD_FAILURES, DEFAULT_N_BLOCKS, evaluate_expanding_cv
from mw_ml.features import build_model_input_frame
from mw_ml.io import DEFAULT_TRAIN_PATH, TARGET_COLUMN, load_train_only
from mw_ml.pipelines import build_pipeline

FEATURE_SET = "PHYSICS"
CANDIDATE_MODELS = ("logreg", "lgbm", "xgb", "rf")
SIMPLICITY_ORDER = {"logreg": 0, "lgbm": 1, "xgb": 2, "rf": 3}
DEFAULT_TRIAL_BUDGETS = {"logreg": 10, "lgbm": 20, "xgb": 20, "rf": 20}
DEFAULT_SAMPLER_SEED = 0
DEFAULT_FINALIST_SEEDS = (0, 1, 2, 3, 4)
TIE_MARGIN_PR_AUC = 0.02

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT = "mw-stage4-tuning"
DEFAULT_RESULTS_PATH = Path("docs/STAGE4_TUNING_RESULTS.md")
DEFAULT_SELECTED_CONFIG_PATH = Path("ml/models/selected_config.json")


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _normalize_param_value(val: Any) -> Any:
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    return val


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def get_search_space(model_name: str) -> dict[str, Any]:
    """Return the fixed pre-registered hyperparameter search space for a model."""
    if model_name == "logreg":
        return {"C": loguniform(0.01, 100.0)}
    if model_name == "lgbm":
        return {
            "n_estimators": randint(100, 401),
            "max_depth": randint(2, 7),
            "learning_rate": loguniform(0.02, 0.2),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
            "min_child_samples": randint(5, 41),
            "reg_lambda": uniform(0.0, 10.0),
        }
    if model_name == "xgb":
        return {
            "n_estimators": randint(100, 401),
            "max_depth": randint(2, 7),
            "learning_rate": loguniform(0.02, 0.2),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
            "min_child_weight": randint(5, 41),
            "reg_lambda": uniform(0.0, 10.0),
        }
    if model_name == "rf":
        return {
            "n_estimators": randint(100, 301),
            "max_depth": [*range(4, 17), None],
            "min_samples_leaf": randint(1, 11),
            "max_features": ["sqrt", 0.5],
        }
    raise ValueError(f"Unsupported tuning model: {model_name!r}")


def sample_param_configs(
    model_name: str,
    *,
    n_iter: int | None = None,
    sampler_seed: int = DEFAULT_SAMPLER_SEED,
) -> list[dict[str, Any]]:
    """Sample deterministic hyperparameter configurations via sklearn ParameterSampler."""
    budget = DEFAULT_TRIAL_BUDGETS[model_name] if n_iter is None else n_iter
    space = get_search_space(model_name)
    sampler = ParameterSampler(space, n_iter=budget, random_state=sampler_seed)
    return [{k: _normalize_param_value(v) for k, v in cfg.items()} for cfg in sampler]


def select_best_model(
    finalists: list[dict[str, Any]],
    *,
    tie_margin: float = TIE_MARGIN_PR_AUC,
) -> tuple[dict[str, Any], str]:
    """Select winning model by highest mean CV PR-AUC with 0.02 simplicity tie-breaker."""
    if not finalists:
        raise ValueError("No finalists provided for selection.")

    ranked = sorted(
        finalists,
        key=lambda row: (-float(row["mean_pr_auc"]), SIMPLICITY_ORDER[str(row["model"])]),
    )
    if len(ranked) == 1:
        top = ranked[0]
        return top, f"Selected sole candidate {top['model']} (PR-AUC {top['mean_pr_auc']:.4f})."

    top, second = ranked[0], ranked[1]
    diff = float(top["mean_pr_auc"]) - float(second["mean_pr_auc"])
    if diff <= tie_margin:
        chosen = (
            top
            if SIMPLICITY_ORDER[str(top["model"])] <= SIMPLICITY_ORDER[str(second["model"])]
            else second
        )
        other = second if chosen is top else top
        reason = (
            f"Top two models ({top['model']}={top['mean_pr_auc']:.4f} and "
            f"{second['model']}={second['mean_pr_auc']:.4f}) are within {tie_margin:.2f} "
            f"PR-AUC (diff={diff:.4f}); selected simpler model `{chosen['model']}` over "
            f"`{other['model']}` under logreg < lgbm < xgb < rf."
        )
        return chosen, reason

    reason = (
        f"Selected `{top['model']}` with highest mean CV PR-AUC ({top['mean_pr_auc']:.4f}), "
        f"beating runner-up `{second['model']}` ({second['mean_pr_auc']:.4f}) by "
        f"{diff:.4f} (> {tie_margin:.2f})."
    )
    return top, reason


def _measure_serialized_size_mb(
    train_df: pd.DataFrame,
    model_name: str,
    params: dict[str, Any],
    seed: int = 0,
) -> float:
    x_train = build_model_input_frame(train_df, feature_set=FEATURE_SET)
    y_train = train_df[TARGET_COLUMN].astype(int).to_numpy()
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    spw = float(neg / pos) if pos > 0 else 1.0

    pipe = build_pipeline(
        model_name,
        FEATURE_SET,
        seed=seed,
        scale_pos_weight=spw,
        model_params=params,
    )
    pipe.fit(x_train, y_train)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = Path(tmpdir) / f"{model_name}.joblib"
        joblib.dump(pipe, out_file)
        return out_file.stat().st_size / (1024.0 * 1024.0)


def _log_mlflow_run(
    *,
    run_name: str,
    git_commit: str,
    params: dict[str, Any],
    fold_rows: list[dict[str, float | int]],
) -> tuple[float, float, float, float, float, float]:
    pr_aucs = [float(r["pr_auc"]) for r in fold_rows]
    roc_aucs = [float(r["roc_auc"]) for r in fold_rows]
    briers = [float(r["brier"]) for r in fold_rows]

    mean_pr, std_pr = _mean_std(pr_aucs)
    mean_roc, std_roc = _mean_std(roc_aucs)
    mean_brier, std_brier = _mean_std(briers)

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("git_commit", git_commit)
        mlflow.log_params(
            {
                k: ("None" if v is None else v)
                for k, v in params.items()
            }
        )
        metrics: dict[str, float] = {
            "mean_pr_auc": mean_pr,
            "std_pr_auc": std_pr,
            "mean_roc_auc": mean_roc,
            "std_roc_auc": std_roc,
            "mean_brier": mean_brier,
            "std_brier": std_brier,
        }
        for r in fold_rows:
            k = int(r["fold"])
            metrics[f"fold_{k}_pr_auc"] = float(r["pr_auc"])
            metrics[f"fold_{k}_roc_auc"] = float(r["roc_auc"])
            metrics[f"fold_{k}_brier"] = float(r["brier"])
        mlflow.log_metrics(metrics)

    return mean_pr, std_pr, mean_roc, std_roc, mean_brier, std_brier


def run_tuning(
    train_df: pd.DataFrame,
    *,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT,
    sampler_seed: int = DEFAULT_SAMPLER_SEED,
    finalist_seeds: tuple[int, ...] = DEFAULT_FINALIST_SEEDS,
    n_blocks: int = DEFAULT_N_BLOCKS,
    min_val_failures: int = DEFAULT_MIN_FOLD_FAILURES,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Run budgeted ParameterSampler tuning, 5-seed finalist re-runs, and selection."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    git_commit = _get_git_commit()

    finalists: list[dict[str, Any]] = []
    for model_name in CANDIDATE_MODELS:
        configs = sample_param_configs(model_name, sampler_seed=sampler_seed)
        best_trial: dict[str, Any] | None = None

        for trial_idx, cfg in enumerate(configs):
            fold_rows = evaluate_expanding_cv(
                train_df,
                feature_set=FEATURE_SET,
                pipeline_factory=lambda spw, m=model_name, c=cfg: build_pipeline(
                    m,
                    FEATURE_SET,
                    seed=0,
                    scale_pos_weight=spw,
                    model_params=c,
                ),
                n_blocks=n_blocks,
                min_val_failures=min_val_failures,
            )
            mean_pr, std_pr, *_ = _log_mlflow_run(
                run_name=f"tune-{model_name}-trial{trial_idx:02d}",
                git_commit=git_commit,
                params={
                    "phase": "tuning",
                    "model": model_name,
                    "feature_set": FEATURE_SET,
                    "trial": trial_idx,
                    "seed": 0,
                    **{f"hp_{k}": v for k, v in cfg.items()},
                },
                fold_rows=fold_rows,
            )
            if best_trial is None or mean_pr > float(best_trial["mean_pr_auc"]):
                best_trial = {
                    "trial": trial_idx,
                    "params": cfg,
                    "mean_pr_auc": mean_pr,
                    "std_pr_auc": std_pr,
                }

        assert best_trial is not None
        best_params = dict(best_trial["params"])

        all_fold_rows: list[dict[str, float | int]] = []
        for seed in finalist_seeds:
            fold_rows = evaluate_expanding_cv(
                train_df,
                feature_set=FEATURE_SET,
                pipeline_factory=lambda spw, m=model_name, c=best_params, s=seed: build_pipeline(
                    m,
                    FEATURE_SET,
                    seed=s,
                    scale_pos_weight=spw,
                    model_params=c,
                ),
                n_blocks=n_blocks,
                min_val_failures=min_val_failures,
            )
            _log_mlflow_run(
                run_name=f"finalist-{model_name}-seed{seed}",
                git_commit=git_commit,
                params={
                    "phase": "finalist_5seed",
                    "model": model_name,
                    "feature_set": FEATURE_SET,
                    "best_trial": best_trial["trial"],
                    "seed": seed,
                    **{f"hp_{k}": v for k, v in best_params.items()},
                },
                fold_rows=fold_rows,
            )
            all_fold_rows.extend(fold_rows)

        mean_pr, std_pr = _mean_std([float(r["pr_auc"]) for r in all_fold_rows])
        mean_roc, std_roc = _mean_std([float(r["roc_auc"]) for r in all_fold_rows])
        mean_brier, std_brier = _mean_std([float(r["brier"]) for r in all_fold_rows])
        size_mb = _measure_serialized_size_mb(train_df, model_name, best_params, seed=0)

        finalists.append(
            {
                "model": model_name,
                "feature_set": FEATURE_SET,
                "best_trial": best_trial["trial"],
                "params": best_params,
                "tuning_pr_auc": best_trial["mean_pr_auc"],
                "mean_pr_auc": mean_pr,
                "std_pr_auc": std_pr,
                "mean_roc_auc": mean_roc,
                "std_roc_auc": std_roc,
                "mean_brier": mean_brier,
                "std_brier": std_brier,
                "model_size_mb": size_mb,
                "n_evals": len(all_fold_rows),
            }
        )

    selected, reason = select_best_model(finalists)
    return finalists, selected, reason


def format_tuning_markdown(
    finalists: list[dict[str, Any]],
    selected: dict[str, Any],
    reason: str,
    *,
    tracking_uri: str,
    experiment_name: str,
) -> str:
    """Format Stage 4 tuning results and selection decision as markdown."""
    lines = [
        "# Stage 4 Tuning & Selection Results (Train CV Only)",
        "",
        f"- **Feature set**: `{FEATURE_SET}` only (`RAW` dropped per `docs/SELECTION_RULE.md`)",
        f"- **MLflow**: experiment `{experiment_name}` at `{tracking_uri}`",
        "- **Sampler**: `ParameterSampler` (`random_state=0`, 20 trials for trees, 10 for `logreg`)",
        "- **Finalist verification**: best trial per model re-run across seeds `0..4` (5 seeds x 4 folds = 20 evals)",
        "",
        "| Model | Best Trial | PR-AUC (5-seed mean +/- std) | ROC-AUC (mean +/- std) | Brier (mean +/- std) | Size (MB) | Best Hyperparameters |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in sorted(finalists, key=lambda r: -float(r["mean_pr_auc"])):
        params_str = ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in row["params"].items()
        )
        lines.append(
            f"| `{row['model']}` | {row['best_trial']} | "
            f"{row['mean_pr_auc']:.4f} +/- {row['std_pr_auc']:.4f} | "
            f"{row['mean_roc_auc']:.4f} +/- {row['std_roc_auc']:.4f} | "
            f"{row['mean_brier']:.4f} +/- {row['std_brier']:.4f} | "
            f"{row['model_size_mb']:.3f} | `{params_str}` |"
        )

    lines.extend(
        [
            "",
            "## Selected Model",
            f"- **Winner**: `{selected['model']}` on `{selected['feature_set']}`",
            f"- **Why**: {reason}",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run Stage 4 budgeted hyperparameter tuning on train.csv only.",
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
        default=DEFAULT_RESULTS_PATH,
        help=f"Markdown results output path (default: {DEFAULT_RESULTS_PATH}).",
    )
    parser.add_argument(
        "--selected-config",
        type=Path,
        default=DEFAULT_SELECTED_CONFIG_PATH,
        help=f"Selected config JSON output path (default: {DEFAULT_SELECTED_CONFIG_PATH}).",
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
    """CLI entrypoint for Stage 4 tuning."""
    args = build_parser().parse_args(argv)
    train_df = load_train_only(args.train_path)
    finalists, selected, reason = run_tuning(
        train_df,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
        n_blocks=args.n_blocks,
        min_val_failures=args.min_val_failures,
    )

    report = format_tuning_markdown(
        finalists,
        selected,
        reason,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")

    selected_payload = {
        "model": selected["model"],
        "feature_set": selected["feature_set"],
        "seed": 0,
        "params": selected["params"],
        "cv_mean_pr_auc": selected["mean_pr_auc"],
        "cv_std_pr_auc": selected["std_pr_auc"],
        "model_size_mb": selected["model_size_mb"],
        "selection_reason": reason,
    }
    args.selected_config.parent.mkdir(parents=True, exist_ok=True)
    args.selected_config.write_text(
        json.dumps(selected_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
