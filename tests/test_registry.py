import pytest

from mlops_capstone.registry import ModelRegistry, PromotionRejected, check_gates
from mlops_capstone.training import ExperimentTracker, evaluate, train_model

GOOD = {"auc": 0.75, "slice_auc_gap": 0.03}
LAT = {"p95_ms": 2.0}
QUALITY = {"passed": True}


def _registry(tmp_path, champion):
    reg = ModelRegistry(tmp_path / "registry")
    v1 = reg.register(champion, "v-one", GOOD, {}, "hash1")
    return reg, v1


def test_register_and_load(tmp_path, champion, df):
    reg, v1 = _registry(tmp_path, champion)
    loaded = reg.load(v1)
    assert evaluate(loaded, df[df["month"] == 6])["auc"] > 0.65


def test_promote_with_passing_gates(tmp_path, champion):
    reg, v1 = _registry(tmp_path, champion)
    reg.promote(v1, check_gates(GOOD, LAT, QUALITY, None))
    assert reg.by_stage("production")["version"] == v1


def test_promotion_rejected_on_low_auc(tmp_path, champion):
    reg, v1 = _registry(tmp_path, champion)
    bad = {"auc": 0.51, "slice_auc_gap": 0.03}
    with pytest.raises(PromotionRejected):
        reg.promote(v1, check_gates(bad, LAT, QUALITY, GOOD))
    assert reg.by_stage("production") is None


def test_gates_cover_fairness_latency_data_and_champion():
    result = check_gates({"auc": 0.75, "slice_auc_gap": 0.30},
                         {"p95_ms": 500.0}, {"passed": False},
                         {"auc": 0.80})
    failed = {g for g, v in result["gates"].items() if not v["passed"]}
    assert failed == {"slice_fairness", "p95_latency_ms", "data_quality",
                      "vs_champion_auc_gain"}
    assert not result["passed"]


def test_single_production_version(tmp_path, champion):
    reg, v1 = _registry(tmp_path, champion)
    v2 = reg.register(champion, "v-two", GOOD, {}, "hash2")
    reg.promote(v1, check_gates(GOOD, LAT, QUALITY, None))
    reg.promote(v2, check_gates(GOOD, LAT, QUALITY, GOOD))
    assert reg.by_stage("production")["version"] == v2
    assert reg.get(v1)["stage"] == "archived"


def test_rollback_restores_previous(tmp_path, champion):
    reg, v1 = _registry(tmp_path, champion)
    v2 = reg.register(champion, "v-two", GOOD, {}, "hash2")
    reg.promote(v1, check_gates(GOOD, LAT, QUALITY, None))
    reg.promote(v2, check_gates(GOOD, LAT, QUALITY, GOOD))
    rolled = reg.rollback()
    assert rolled["version"] == v1
    assert reg.by_stage("production")["version"] == v1


def test_rollback_without_archive_fails(tmp_path, champion):
    reg, _ = _registry(tmp_path, champion)
    with pytest.raises(PromotionRejected):
        reg.rollback()


def test_registry_persists(tmp_path, champion):
    reg, v1 = _registry(tmp_path, champion)
    reg.promote(v1, check_gates(GOOD, LAT, QUALITY, None))
    reopened = ModelRegistry(tmp_path / "registry")
    assert reopened.by_stage("production")["version"] == v1
    assert reopened.index["events"]


def test_experiment_tracker_compare(tmp_path):
    tracker = ExperimentTracker(tmp_path / "runs.jsonl")
    tracker.log_run("a", {"model": "logistic"}, {"auc": 0.70}, "h1")
    tracker.log_run("b", {"model": "gbm"}, {"auc": 0.74}, "h1")
    ranked = tracker.compare("auc")
    assert ranked[0]["name"] == "b"
    assert len(tracker.runs()) == 2


def test_shuffled_label_model_is_bad(df):
    bad = train_model("gradient_boosting", df[df["month"].isin([9, 10])],
                      shuffle_labels=True)
    assert evaluate(bad, df[df["month"] == 11])["auc"] < 0.60
