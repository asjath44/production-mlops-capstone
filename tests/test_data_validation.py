import numpy as np
import pandas as pd
import pytest

from mlops_capstone.data import dataset_manifest, generate_dataset
from mlops_capstone.features import FeatureStore, build_feature_vector, build_features
from mlops_capstone.validation import (
    DataValidationError,
    assert_valid,
    validate_dataframe,
    validate_record,
)


def test_dataset_shape_and_months(df):
    assert df["month"].nunique() == 12
    assert len(df) == 12 * 600


def test_dataset_deterministic():
    a = generate_dataset(n_per_month=100)
    b = generate_dataset(n_per_month=100)
    pd.testing.assert_frame_equal(a, b)


def test_manifest_hash_stable(df):
    assert dataset_manifest(df)["sha256"] == dataset_manifest(df.copy())["sha256"]
    assert dataset_manifest(df)["synthetic"] is True


def test_drift_increases_churn(df):
    early = df[df["month"] <= 5]["churned"].mean()
    late = df[df["month"] >= 10]["churned"].mean()
    assert late > early + 0.08


def test_labels_delayed(df):
    assert (df["label_available_month"] == df["month"] + 1).all()


def test_validation_passes_clean(df):
    report = validate_dataframe(df)
    assert report["passed"], report["failed"]


def test_validation_catches_missing_column(df):
    report = validate_dataframe(df.drop(columns=["usage_hours"]))
    assert not report["passed"]


def test_validation_catches_out_of_range(df):
    bad = df.copy(); bad.loc[bad.index[0], "feature_adoption"] = 5.0
    assert not validate_dataframe(bad)["passed"]


def test_validation_catches_unknown_category(df):
    bad = df.copy(); bad.loc[bad.index[0], "region"] = "central"
    assert not validate_dataframe(bad)["passed"]


def test_validation_catches_duplicates(df):
    bad = pd.concat([df, df.head(5)], ignore_index=True)
    assert not validate_dataframe(bad)["passed"]


def test_assert_valid_raises(df):
    with pytest.raises(DataValidationError):
        assert_valid(df.drop(columns=["region"]))


def test_validate_record_ok(record):
    assert validate_record(record) == []


def test_validate_record_errors(record):
    bad = dict(record); bad["usage_hours"] = -3; bad["region"] = "moon"
    errors = validate_record(bad)
    assert any("range:usage_hours" in e for e in errors)
    assert any("category:region" in e for e in errors)


def test_feature_parity_offline_online(df):
    result = FeatureStore(df).parity_check(df[df["month"] == 6], sample=50)
    assert result["parity"] and result["max_abs_diff"] == 0.0


def test_feature_vector_matches_batch(df):
    row = df.iloc[[7]]
    diff = np.abs(build_features(row).values
                  - build_feature_vector(row.iloc[0].to_dict())).max()
    assert diff == 0.0


def test_point_in_time_no_future(df):
    store = FeatureStore(df)
    ids = df[df["month"] == 3]["customer_id"].head(5).tolist()
    feats = store.point_in_time(ids, as_of_month=3)
    assert len(feats) == 5
    with pytest.raises(KeyError):
        store.point_in_time(ids, as_of_month=2)
