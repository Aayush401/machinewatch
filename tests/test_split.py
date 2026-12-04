import pandas as pd
import pytest

from mw_ml.data.make_split import (
    DROP_COLUMNS,
    SplitGuardrailError,
    build_splits,
    validate_split_guardrails,
)


def _make_synthetic_df(
    n_rows: int = 100,
    failure_indices: set[int] | None = None,
) -> pd.DataFrame:
    """Build a tiny synthetic AI4I-shaped DataFrame for unit tests."""
    if failure_indices is None:
        # Ensure failures exist across train (1..60), val (61..80), and test (81..100).
        failure_indices = {5, 10, 65, 70, 85, 90}

    rows = []
    for udi in range(1, n_rows + 1):
        failed = int(udi in failure_indices)
        rows.append(
            {
                "UDI": udi,
                "Product ID": f"M{14860 + udi}",
                "Type": "M",
                "Air temperature [K]": 298.0 + (udi % 5) * 0.1,
                "Process temperature [K]": 308.5 + (udi % 5) * 0.1,
                "Rotational speed [rpm]": 1500 + (udi % 20),
                "Torque [Nm]": 40.0 + (udi % 10),
                "Tool wear [min]": udi % 200,
                "Machine failure": failed,
                "TWF": failed,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        )
    return pd.DataFrame(rows)


def test_build_splits_happy_path() -> None:
    # Shuffle input order to verify build_splits orders strictly by UDI.
    df = _make_synthetic_df(100).sample(frac=1.0, random_state=42).reset_index(drop=True)
    splits, manifest = build_splits(
        df,
        train_end=60,
        val_end=80,
        expected_total_rows=100,
        min_failures=2,
        raw_csv_sha256="abc123",
    )

    assert list(splits.keys()) == ["train", "val", "test"]
    assert len(splits["train"]) == 60
    assert len(splits["val"]) == 20
    assert len(splits["test"]) == 20

    for split_df in splits.values():
        for dropped in DROP_COLUMNS:
            assert dropped not in split_df.columns
        assert "Machine failure" in split_df.columns

    assert manifest["raw_csv_sha256"] == "abc123"
    assert manifest["udi_ranges"] == {
        "train": {"min": 1, "max": 60},
        "val": {"min": 61, "max": 80},
        "test": {"min": 81, "max": 100},
    }
    assert manifest["row_counts"] == {"train": 60, "val": 20, "test": 20, "total": 100}
    assert manifest["failure_counts"] == {"train": 2, "val": 2, "test": 2, "total": 6}


def test_guardrail_non_contiguous_block() -> None:
    df = _make_synthetic_df(100)
    # Remove UDI 10 so train block 1..60 has a gap.
    df_gap = df[df["UDI"] != 10].copy()
    train_df = df_gap[df_gap["UDI"] <= 60]
    val_df = df_gap[(df_gap["UDI"] > 60) & (df_gap["UDI"] <= 80)]
    test_df = df_gap[df_gap["UDI"] > 80]

    with pytest.raises(SplitGuardrailError, match="contiguous"):
        validate_split_guardrails(
            train_df,
            val_df,
            test_df,
            expected_total_rows=99,
            min_failures=1,
        )


def test_guardrail_overlap_between_splits() -> None:
    df = _make_synthetic_df(100)
    train_df = df[df["UDI"] <= 61]
    val_df = df[(df["UDI"] >= 61) & (df["UDI"] <= 80)]
    test_df = df[df["UDI"] > 80]

    with pytest.raises(SplitGuardrailError, match="overlap"):
        validate_split_guardrails(
            train_df,
            val_df,
            test_df,
            expected_total_rows=101,
            min_failures=2,
        )


def test_guardrail_ordering_train_lt_val_lt_test() -> None:
    df = _make_synthetic_df(100)
    train_df = df[df["UDI"] <= 60]
    val_df = df[(df["UDI"] > 60) & (df["UDI"] <= 80)]
    test_df = df[df["UDI"] > 80]

    # Swap val and test so train < val < test is violated.
    with pytest.raises(SplitGuardrailError, match="ordering"):
        validate_split_guardrails(
            train_df,
            test_df,
            val_df,
            expected_total_rows=100,
            min_failures=2,
        )


def test_guardrail_total_row_count_mismatch() -> None:
    df = _make_synthetic_df(100)
    with pytest.raises(SplitGuardrailError, match="sum to 100, expected 10000"):
        build_splits(
            df,
            train_end=60,
            val_end=80,
            expected_total_rows=10000,
            min_failures=2,
        )


@pytest.mark.parametrize(
    ("missing_split_name", "failure_indices"),
    [
        ("train", {65, 70, 85, 90}),
        ("val", {5, 10, 85, 90}),
        ("test", {5, 10, 65, 70}),
    ],
)
def test_guardrail_minimum_failures_per_split(
    missing_split_name: str,
    failure_indices: set[int],
) -> None:
    df = _make_synthetic_df(100, failure_indices=failure_indices)
    with pytest.raises(SplitGuardrailError, match=f"{missing_split_name} split has 0 failure"):
        build_splits(
            df,
            train_end=60,
            val_end=80,
            expected_total_rows=100,
            min_failures=2,
        )
