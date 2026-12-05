import io
import json
import logging
import math
import shutil
from pathlib import Path

import joblib
import pandas as pd
import pytest
from pydantic import ValidationError

from mw_ml.features import build_model_input_frame
from mw_ml.inference import (
    IntegrityError,
    Predictor,
    VersionCompatibilityError,
    _verify_library_versions,
)
from mw_ml.predict_cli import main as predict_cli_main
from mw_ml.schema import RunBatch, RunInput


def _valid_payload(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "type": "L",
        "air_temperature_k": 298.1,
        "process_temperature_k": 308.6,
        "rotational_speed_rpm": 1551.0,
        "torque_nm": 42.8,
        "tool_wear_min": 20.0,
    }
    base.update(overrides)
    return base


def test_schema_accepts_valid_run_and_aliases() -> None:
    run = RunInput.model_validate(_valid_payload())
    assert run.type == "L"
    assert run.to_training_row()["Air temperature [K]"] == 298.1

    aliased = RunInput.model_validate(
        {
            "Type": "H",
            "Air temperature [K]": 297.0,
            "Process temperature [K]": 307.5,
            "Rotational speed [rpm]": 2200.0,
            "Torque [Nm]": 18.0,
            "Tool wear [min]": 50.0,
        }
    )
    assert aliased.type == "H"
    assert aliased.torque_nm == 18.0


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"type": "X"},
        {"air_temperature_k": 249.9},
        {"air_temperature_k": 350.1},
        {"process_temperature_k": 249.9},
        {"process_temperature_k": 370.1},
        {"rotational_speed_rpm": -1.0},
        {"rotational_speed_rpm": 10000.1},
        {"torque_nm": -0.1},
        {"torque_nm": 200.1},
        {"tool_wear_min": -1.0},
        {"tool_wear_min": 1000.1},
        {"air_temperature_k": 300.0, "process_temperature_k": 294.9},
        {"torque_nm": math.nan},
        {"rotational_speed_rpm": math.inf},
        {"air_temperature_k": -math.inf},
        {"unexpected_sensor": 1.0},
    ],
)
def test_schema_rejects_hard_violations_nan_inf_extra_and_bad_type(
    bad_overrides: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        RunInput.model_validate(_valid_payload(**bad_overrides))


def test_run_batch_max_rows() -> None:
    row = RunInput.model_validate(_valid_payload())
    batch_ok = RunBatch(rows=[row] * 1000)
    assert len(batch_ok.rows) == 1000

    with pytest.raises(ValidationError):
        RunBatch(rows=[row] * 1001)


def test_soft_warnings_outside_train_range() -> None:
    predictor = Predictor.load()
    # Values within physical hard limits, but outside train.csv min/max.
    res = predictor.predict_one(
        _valid_payload(
            air_temperature_k=280.0,
            process_temperature_k=320.0,
            rotational_speed_rpm=3500.0,
            torque_nm=100.0,
            tool_wear_min=300.0,
        )
    )
    assert 0.0 <= res.failure_probability <= 1.0
    assert set(res.warnings.keys()) == {
        "air_temperature_k",
        "process_temperature_k",
        "rotational_speed_rpm",
        "torque_nm",
        "tool_wear_min",
    }

    # In-range nominal run produces no warnings.
    nominal = predictor.predict_one(_valid_payload())
    assert nominal.warnings == {}


def test_integrity_check_raises_on_modified_model(tmp_path: Path) -> None:
    src_model = Path("ml/artifacts/model.joblib")
    src_manifest = Path("ml/artifacts/model_manifest.json")
    dst_model = tmp_path / "model.joblib"
    dst_manifest = tmp_path / "model_manifest.json"

    shutil.copy2(src_model, dst_model)
    shutil.copy2(src_manifest, dst_manifest)

    data = bytearray(dst_model.read_bytes())
    data[len(data) // 2] ^= 0x01
    dst_model.write_bytes(bytes(data))

    with pytest.raises(IntegrityError, match="SHA-256 mismatch"):
        Predictor.load(dst_model, manifest_path=dst_manifest, verify=True)


def test_version_check_behavior(caplog: pytest.LogCaptureFixture) -> None:
    manifest = json.loads(Path("ml/artifacts/model_manifest.json").read_text(encoding="utf-8"))
    versions_bad_minor = dict(manifest["library_versions"])
    versions_bad_minor["lightgbm"] = "99.0.0"

    with pytest.raises(VersionCompatibilityError, match="Incompatible lightgbm version"):
        _verify_library_versions(versions_bad_minor)

    versions_patch_diff = dict(manifest["library_versions"])
    lgbm_parts = versions_patch_diff["lightgbm"].split(".")
    versions_patch_diff["lightgbm"] = f"{lgbm_parts[0]}.{lgbm_parts[1]}.999"

    inf_logger = logging.getLogger("mw_ml.inference")
    orig_handlers = inf_logger.handlers[:]
    orig_level = inf_logger.level
    orig_disabled = inf_logger.disabled
    orig_propagate = inf_logger.propagate
    stream = io.StringIO()
    test_handler = logging.StreamHandler(stream)
    inf_logger.addHandler(test_handler)
    inf_logger.setLevel(logging.WARNING)
    inf_logger.disabled = False
    inf_logger.propagate = True
    try:
        with caplog.at_level(logging.WARNING, logger="mw_ml.inference"):
            _verify_library_versions(versions_patch_diff)
        assert "patch version mismatch" in caplog.text
        assert "patch version mismatch" in stream.getvalue()
    finally:
        inf_logger.removeHandler(test_handler)
        inf_logger.handlers = orig_handlers
        inf_logger.setLevel(orig_level)
        inf_logger.disabled = orig_disabled
        inf_logger.propagate = orig_propagate


def test_parity_with_raw_pipeline() -> None:
    predictor = Predictor.load()
    pipeline = joblib.load("ml/artifacts/model.joblib")

    payload = _valid_payload(
        type="M",
        air_temperature_k=301.2,
        process_temperature_k=310.8,
        rotational_speed_rpm=1340.0,
        torque_nm=61.5,
        tool_wear_min=195.0,
    )
    run = RunInput.model_validate(payload)
    pred = predictor.predict_one(run)

    raw_df = pd.DataFrame([run.to_training_row()])
    x_phys = build_model_input_frame(raw_df, feature_set="PHYSICS")
    expected_prob = float(pipeline.predict_proba(x_phys)[0, 1])

    assert pred.failure_probability == pytest.approx(expected_prob, abs=1e-9)


def test_golden_five_runs_and_batch_equals_one_by_one() -> None:
    predictor = Predictor.load()
    golden = [
        (
            _valid_payload(),
            0.000154985946230391,
            "low",
            False,
        ),
        (
            _valid_payload(
                type="M",
                air_temperature_k=300.0,
                process_temperature_k=310.0,
                rotational_speed_rpm=1400.0,
                torque_nm=55.0,
                tool_wear_min=180.0,
            ),
            9.56413959143977e-05,
            "low",
            False,
        ),
        (
            _valid_payload(
                type="L",
                air_temperature_k=301.5,
                process_temperature_k=311.0,
                rotational_speed_rpm=1280.0,
                torque_nm=72.0,
                tool_wear_min=210.0,
            ),
            0.9999961346208865,
            "high",
            True,
        ),
        (
            _valid_payload(
                type="H",
                air_temperature_k=297.0,
                process_temperature_k=307.5,
                rotational_speed_rpm=2200.0,
                torque_nm=18.0,
                tool_wear_min=50.0,
            ),
            0.0013913759468157923,
            "low",
            False,
        ),
        (
            _valid_payload(
                type="M",
                air_temperature_k=312.0,
                process_temperature_k=320.0,
                rotational_speed_rpm=1450.0,
                torque_nm=45.0,
                tool_wear_min=120.0,
            ),
            0.23694875162162118,
            "medium",
            False,
        ),
    ]

    runs = [item[0] for item in golden]
    batch_results = predictor.predict_batch(runs)
    single_results = [predictor.predict_one(item) for item in runs]
    assert batch_results == single_results

    for res, (_, expected_prob, expected_band, expected_alert) in zip(batch_results, golden):
        assert res.failure_probability == pytest.approx(expected_prob, abs=1e-6)
        assert res.risk_band == expected_band
        assert res.alert is expected_alert
        assert res.model_version == "lgbm-physics-v1"


def test_predict_cli_json_and_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = _valid_payload()
    rc_str = predict_cli_main([json.dumps(payload)])
    assert rc_str == 0
    out_str = json.loads(capsys.readouterr().out)
    assert out_str["risk_band"] == "low"
    assert out_str["alert"] is False

    json_file = tmp_path / "run.json"
    json_file.write_text(
        json.dumps(
            _valid_payload(
                type="L",
                air_temperature_k=301.5,
                process_temperature_k=311.0,
                rotational_speed_rpm=1280.0,
                torque_nm=72.0,
                tool_wear_min=210.0,
            )
        ),
        encoding="utf-8",
    )
    rc_file = predict_cli_main(["--file", str(json_file)])
    assert rc_file == 0
    out_file = json.loads(capsys.readouterr().out)
    assert out_file["risk_band"] == "high"
    assert out_file["alert"] is True
