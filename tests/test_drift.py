import numpy as np

from mlops_capstone.config import NUMERIC_FEATURES
from mlops_capstone.drift import drift_report, ks_statistic, psi
from mlops_capstone.monitoring import evaluate_alerts, monthly_snapshot, retraining_triggered


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=2000)
    assert psi(x, x.copy()) < 1e-9


def test_psi_shifted_is_large():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(0, 1, 4000), rng.normal(1.5, 1, 4000)) > 0.5


def test_psi_hand_checked():
    # Reference split 50/50 across the median bin edge construction:
    # two-point distributions with known proportions.
    ref = np.array([0.0] * 500 + [10.0] * 500)
    cur = np.array([0.0] * 250 + [10.0] * 750)
    value = psi(ref, cur, bins=2)
    expected = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)
    assert abs(value - expected) < 0.02


def test_ks_identical_zero_and_separated_one():
    x = np.arange(100, dtype=float)
    assert ks_statistic(x, x.copy()) == 0.0
    assert ks_statistic(x, x + 1000) == 1.0


def test_ks_hand_checked():
    # ECDFs of [0,1] and [0,2]: max gap 0.5 at x=1
    assert ks_statistic(np.array([0., 1.]), np.array([0., 2.])) == 0.5


def test_drift_report_flags_drifted_month(df):
    report = drift_report(df[df["month"] <= 5], df[df["month"] == 11],
                          NUMERIC_FEATURES)
    assert report["max_psi"] > 0.2
    assert report["alert_features"]


def test_drift_report_stable_month(df):
    report = drift_report(df[df["month"] <= 5], df[df["month"] == 6],
                          NUMERIC_FEATURES)
    assert report["max_psi"] < 0.1


def test_monthly_snapshot_alerts_on_drift(df, champion):
    from mlops_capstone.features import build_features
    ref = df[df["month"] <= 5]
    ref_pred = champion.predict_proba(build_features(ref))[:, 1]
    snap = monthly_snapshot(champion, ref, df[df["month"] == 11], ref_pred)
    snap["alerts"] = evaluate_alerts(snap, baseline_auc=0.75)
    assert snap["alerts"] and retraining_triggered(snap)
    assert snap["auc"] < 0.72


def test_no_alert_on_stable_snapshot():
    snap = {"max_psi": 0.03, "worst_feature": "x", "prediction_psi": 0.01,
            "auc": 0.74}
    assert evaluate_alerts(snap, baseline_auc=0.75) == []
