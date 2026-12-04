import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mw_ml.features import VALID_FEATURE_SETS
from mw_ml.pipelines import VALID_MODELS, build_pipeline


def _synthetic_train_df(n_rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for idx in range(n_rows):
        failed = int(idx % 4 == 0)
        rows.append(
            {
                "Type": ("H", "L", "M")[idx % 3],
                "Air temperature [K]": 298.0 + failed * 2.0 + float(rng.normal(0, 0.3)),
                "Process temperature [K]": 308.5 + float(rng.normal(0, 0.3)),
                "Rotational speed [rpm]": 1500 - failed * 120,
                "Torque [Nm]": 40.0 + failed * 10.0,
                "Tool wear [min]": (idx * 5) % 200,
                "Machine failure": failed,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("model_name", VALID_MODELS)
@pytest.mark.parametrize("feature_set", VALID_FEATURE_SETS)
def test_build_pipeline_transformer_and_fit(model_name: str, feature_set: str) -> None:
    pipe = build_pipeline(model_name, feature_set, seed=0, scale_pos_weight=3.0)
    preprocessor = pipe.named_steps["preprocess"]
    transformers = {name: trans for name, trans, _cols in preprocessor.transformers}

    assert isinstance(transformers["type"], OneHotEncoder)
    if model_name == "logreg":
        assert isinstance(transformers["num"], StandardScaler)
    else:
        assert transformers["num"] == "passthrough"

    df = _synthetic_train_df()
    from mw_ml.features import build_model_input_frame

    x = build_model_input_frame(df, feature_set=feature_set)
    y = df["Machine failure"].to_numpy()
    pipe.fit(x, y)
    probs = pipe.predict_proba(x)

    assert probs.shape == (len(df), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_build_pipeline_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Unknown model_name"):
        build_pipeline("svm", "RAW", seed=0)

    with pytest.raises(ValueError, match="Unknown feature_set"):
        build_pipeline("logreg", "INVALID", seed=0)
