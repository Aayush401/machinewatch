"""Read-only, integrity-verified inference wrapper for MachineWatch."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from mw_ml.features import build_model_input_frame
from mw_ml.schema import (
    MAX_BATCH_ROWS,
    DerivedFeatures,
    PredictionResult,
    RunBatch,
    RunInput,
    collect_range_warnings,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("ml/artifacts/model.joblib")
DEFAULT_MANIFEST_PATH = Path("ml/artifacts/model_manifest.json")
STRICT_MAJOR_MINOR_LIBS = ("lightgbm", "scikit-learn")
ALL_CHECKED_LIBS = ("scikit-learn", "lightgbm", "numpy", "pandas", "joblib", "pydantic")


class IntegrityError(RuntimeError):
    """Raised when model artifact SHA-256 verification fails."""


class VersionCompatibilityError(RuntimeError):
    """Raised when major.minor of lightgbm or scikit-learn mismatches the manifest."""


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _major_minor(version_str: str) -> tuple[str, ...]:
    parts = version_str.split(".")
    return tuple(parts[:2])


def _get_runtime_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for dist_name in ALL_CHECKED_LIBS:
        versions[dist_name] = importlib.metadata.version(dist_name)
    return versions


def _verify_library_versions(manifest_versions: dict[str, str]) -> None:
    runtime_versions = _get_runtime_versions()
    for lib in STRICT_MAJOR_MINOR_LIBS:
        expected = manifest_versions.get(lib)
        actual = runtime_versions.get(lib)
        if expected is None or actual is None:
            continue
        if _major_minor(expected) != _major_minor(actual):
            raise VersionCompatibilityError(
                f"Incompatible {lib} version: manifest requires {expected} "
                f"(major.minor {'.'.join(_major_minor(expected))}), "
                f"found {actual}."
            )
        if expected != actual:
            LOGGER.warning(
                "Library patch version mismatch for %s: manifest=%s, runtime=%s",
                lib,
                expected,
                actual,
            )

    for lib, expected in manifest_versions.items():
        if lib in STRICT_MAJOR_MINOR_LIBS:
            continue
        actual = runtime_versions.get(lib)
        if actual is not None and actual != expected:
            LOGGER.warning(
                "Library version mismatch for %s: manifest=%s, runtime=%s",
                lib,
                expected,
                actual,
            )


def _compute_risk_band(probability: float, threshold: float) -> Literal["low", "medium", "high"]:
    """Map predicted probability to risk band:

    - ``low``: ``probability < threshold / 2``
    - ``medium``: ``threshold / 2 <= probability < threshold``
    - ``high``: ``probability >= threshold``
    """
    if probability < threshold / 2.0:
        return "low"
    if probability < threshold:
        return "medium"
    return "high"


class Predictor:
    """Thread-safe, read-only predictor backed by a manifest-verified joblib pipeline.

    Risk band rule:
    - ``low`` when ``failure_probability < threshold / 2``
    - ``medium`` when ``threshold / 2 <= failure_probability < threshold``
    - ``high`` when ``failure_probability >= threshold``
    """

    def __init__(
        self,
        pipeline: Pipeline,
        manifest: dict[str, Any],
    ) -> None:
        self._pipeline = pipeline
        self._manifest = manifest
        self._lock = threading.RLock()
        self.model_version = str(manifest["model_version"])
        self.feature_set = str(manifest.get("feature_set", "PHYSICS"))
        self.threshold_used = float(manifest["thresholds"]["primary_threshold"])
        self.train_stats = dict(manifest.get("train_stats", {}))

    @classmethod
    def load(
        cls,
        path: Path | str = DEFAULT_MODEL_PATH,
        *,
        manifest_path: Path | str | None = None,
        verify: bool = True,
    ) -> Predictor:
        """Load the serialized pipeline after SHA-256 and library-version checks.

        If ``verify`` is True, recomputes SHA-256 of ``path`` and compares it to
        the manifest before invoking ``joblib.load``, raising ``IntegrityError``
        on mismatch. Raises ``VersionCompatibilityError`` if ``lightgbm`` or
        ``scikit-learn`` major.minor differs from the manifest, and logs warnings
        for other version differences.
        """
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {model_path}")

        if manifest_path is not None:
            resolved_manifest = Path(manifest_path)
        else:
            sibling_manifest = model_path.parent / "model_manifest.json"
            resolved_manifest = (
                sibling_manifest if sibling_manifest.exists() else DEFAULT_MANIFEST_PATH
            )

        if not resolved_manifest.exists():
            raise FileNotFoundError(f"Model manifest not found: {resolved_manifest}")

        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))

        if verify:
            expected_sha = str(manifest["sha256"])
            actual_sha = _compute_sha256(model_path)
            if actual_sha != expected_sha:
                raise IntegrityError(
                    f"SHA-256 mismatch for '{model_path}': "
                    f"expected {expected_sha}, got {actual_sha}."
                )

        _verify_library_versions(dict(manifest.get("library_versions", {})))
        pipeline = joblib.load(model_path)
        return cls(pipeline=pipeline, manifest=manifest)

    def predict_one(self, run: RunInput | dict[str, Any]) -> PredictionResult:
        """Score a single validated RunInput and return probability, alert, risk band, and warnings."""
        validated = run if isinstance(run, RunInput) else RunInput.model_validate(run)
        return self.predict_batch([validated])[0]

    def predict_batch(
        self,
        runs: RunBatch | Sequence[RunInput | dict[str, Any]],
    ) -> list[PredictionResult]:
        """Score a batch of up to 1000 runs deterministically using PHYSICS features.

        Risk band rule:
        - ``low``: ``failure_probability < threshold_used / 2``
        - ``medium``: ``threshold_used / 2 <= failure_probability < threshold_used``
        - ``high``: ``failure_probability >= threshold_used``
        """
        if isinstance(runs, RunBatch):
            validated_runs = runs.rows
        else:
            if len(runs) > MAX_BATCH_ROWS:
                raise ValueError(
                    f"Batch contains {len(runs)} rows, exceeding max {MAX_BATCH_ROWS}."
                )
            validated_runs = [
                r if isinstance(r, RunInput) else RunInput.model_validate(r) for r in runs
            ]

        if not validated_runs:
            return []

        raw_df = pd.DataFrame([r.to_training_row() for r in validated_runs])
        features_df = build_model_input_frame(raw_df, feature_set=self.feature_set)
        physics_df = (
            features_df
            if self.feature_set == "PHYSICS"
            else build_model_input_frame(raw_df, feature_set="PHYSICS")
        )

        with self._lock:
            probs = self._pipeline.predict_proba(features_df)[:, 1]

        results: list[PredictionResult] = []
        for idx, (run, prob_raw) in enumerate(zip(validated_runs, probs)):
            prob = float(prob_raw)
            alert = bool(prob >= self.threshold_used)
            risk_band = _compute_risk_band(prob, self.threshold_used)
            warnings = collect_range_warnings(run, self.train_stats)
            derived = DerivedFeatures(
                power_w=float(physics_df.iloc[idx]["power_w"]),
                temp_diff_k=float(physics_df.iloc[idx]["temp_diff_k"]),
                wear_x_torque=float(physics_df.iloc[idx]["wear_x_torque"]),
            )
            results.append(
                PredictionResult(
                    failure_probability=prob,
                    alert=alert,
                    risk_band=risk_band,
                    threshold_used=self.threshold_used,
                    model_version=self.model_version,
                    warnings=warnings,
                    derived_features=derived,
                )
            )
        return results
