from mlops_capstone.pipeline import run_lifecycle


def test_full_lifecycle(tmp_path):
    results = run_lifecycle(n_per_month=1200, storage=tmp_path / "storage",
                            run_load=False, export_bundle=False)
    # Drift was detected and retraining promoted at least one new version
    assert any(s["alerts"] for s in results["monthly_monitoring"])
    promoted = [e for e in results["retrain_events"] if e["outcome"] == "promoted"]
    assert promoted
    # Bad model rejected, rollback drill recorded
    assert results["bad_model_demo"]["outcome"].startswith("rejected")
    assert results["rollback_drill"]["rolled_back_to"] >= 1
    # Final production beats the never-retrained champion on late months
    final = results["final_comparison"]
    assert final["final_production"]["auc"] > final["original_champion"]["auc"]
    # Serving simulation routed canary traffic and shadow-scored the rest
    sim = results["serving_simulation"]
    assert 0 < sim["canary_routed"] < sim["requests"]
    assert sim["shadow_scored"] > 0
    # Registry audit trail exists
    assert len(results["registry"]["versions"]) >= 4
    assert results["feature_parity"]["parity"] is True
    assert results["data_quality"]["passed"] is True


def test_lifecycle_decay_story(tmp_path):
    results = run_lifecycle(n_per_month=1200, storage=tmp_path / "storage",
                            run_load=False, export_bundle=False)
    months = {s["month"]: s for s in results["monthly_monitoring"]}
    assert months[11]["original_champion_auc"] < months[6]["auc"] - 0.03
    assert months[11]["max_psi"] > 0.2
