"""End-to-end lifecycle simulation: train -> register -> promote -> serve ->
monitor drift -> retrain -> gate -> promote/reject -> rollback drill.

This is a local simulation of a production loop on synthetic data. Months are
the clock; labels arrive one month late, exactly as configured.
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import CONFIG, Config
from .data import dataset_manifest, generate_dataset
from .features import FeatureStore, build_features
from .monitoring import monthly_snapshot, retraining_triggered
from .registry import ModelRegistry, PromotionRejected, check_gates
from .serving import PredictionService
from .training import ExperimentTracker, evaluate, measure_latency_ms, train_model
from .validation import assert_valid


def _months(df: pd.DataFrame, months) -> pd.DataFrame:
    return df[df["month"].isin(list(months))]


def load_benchmark(service: PredictionService, records: list[dict],
                   concurrencies=(1, 4, 8, 16), cfg: Config = CONFIG) -> list[dict]:
    """Measured online latency/throughput vs concurrency (in-process)."""
    rows = []
    for workers in concurrencies:
        batch = records[: max(64, workers * 16)]
        service.cache.clear()
        start = time.perf_counter()
        if workers == 1:
            latencies = []
            for record in batch:
                t0 = time.perf_counter()
                service.predict(record, cfg.api_key)
                latencies.append((time.perf_counter() - t0) * 1000)
        else:
            def timed(record):
                t0 = time.perf_counter()
                service.predict(record, cfg.api_key)
                return (time.perf_counter() - t0) * 1000
            with ThreadPoolExecutor(max_workers=workers) as pool:
                latencies = list(pool.map(timed, batch))
        elapsed = time.perf_counter() - start
        arr = np.array(latencies)
        rows.append({
            "concurrency": workers, "requests": len(batch),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "throughput_rps": round(len(batch) / elapsed, 1),
        })
    return rows


def run_lifecycle(cfg: Config = CONFIG, n_per_month: int | None = None,
                  storage: Path | None = None, run_load: bool = True,
                  verbose: bool = False, export_bundle: bool = True) -> dict:
    storage = Path(storage) if storage else cfg.storage_dir
    if storage.exists():  # fresh, reproducible run
        shutil.rmtree(storage)
    storage.mkdir(parents=True)
    (storage / ".gitkeep").touch()
    registry = ModelRegistry(storage / "registry")
    tracker = ExperimentTracker(storage / "experiments.jsonl")

    def log(msg: str) -> None:
        if verbose:
            print(msg)

    # 1. Data pipeline ----------------------------------------------------
    df = generate_dataset(cfg, n_per_month=n_per_month)
    quality = assert_valid(df)
    manifest = dataset_manifest(df)
    parity = FeatureStore(df).parity_check(_months(df, [0]))
    train_df = _months(df, cfg.train_months)
    val_df = _months(df, [cfg.validation_month])
    reference = train_df
    log(f"[data] {manifest['rows']} rows, churn={manifest['churn_rate']:.3f}, "
        f"quality passed, parity={parity['parity']}")

    # 2. Initial champion (logistic) vs challenger (gradient boosting) ----
    candidates = {}
    for kind, name in [("logistic", "champion-logistic"),
                       ("gradient_boosting", "challenger-gb")]:
        model = train_model(kind, train_df, cfg)
        metrics = evaluate(model, val_df)
        latency = measure_latency_ms(model, val_df)
        tracker.log_run(name, {"model": kind, "train_months": list(cfg.train_months),
                               "seed": cfg.seed}, metrics, manifest["sha256"])
        version = registry.register(model, name, metrics,
                                    {"model": kind}, manifest["sha256"])
        candidates[kind] = {"model": model, "metrics": metrics,
                            "latency": latency, "version": version}
        log(f"[train] {name} v{version} val AUC={metrics['auc']:.4f}")

    champion = candidates["logistic"]
    gates = check_gates(champion["metrics"], champion["latency"], quality, None, cfg)
    registry.promote(champion["version"], gates)
    registry.transition(candidates["gradient_boosting"]["version"], "staging",
                        "canary/shadow challenger")
    baseline_auc = champion["metrics"]["auc"]
    production_version = champion["version"]
    production_model = champion["model"]
    original_champion_model = champion["model"]
    log(f"[registry] v{production_version} promoted to production")

    # 3. Serving simulation: canary + shadow on month-6 traffic ----------
    service = PredictionService(
        champion=production_model, challenger=candidates["gradient_boosting"]["model"],
        champion_version=f"v{production_version}",
        challenger_version=f"v{candidates['gradient_boosting']['version']}", cfg=cfg)
    traffic = val_df.head(600).to_dict("records")
    for record in traffic:
        service.predict(record, cfg.api_key)
    shadow_diffs = [s["abs_diff"] for s in service.shadow_log]
    serving_sim = {
        "requests": len(traffic),
        "canary_routed": service.counters.get("route_challenger", 0),
        "canary_pct_configured": cfg.canary_pct,
        "shadow_scored": service.counters.get("shadow_predictions", 0),
        "shadow_mean_abs_diff": round(float(np.mean(shadow_diffs)), 4) if shadow_diffs else None,
        "cache_hits": service.counters.get("cache_hits", 0),
    }
    log(f"[serve] canary {serving_sim['canary_routed']}/{len(traffic)}, "
        f"shadow mean |diff|={serving_sim['shadow_mean_abs_diff']}")

    # 4. Monthly monitoring + retraining loop -----------------------------
    ref_predictions = original_champion_model.predict_proba(
        build_features(reference))[:, 1]
    snapshots, retrain_events = [], []
    last_retrain_month = -10
    for month in range(cfg.validation_month, cfg.n_months):
        current = _months(df, [month])
        snapshot = monthly_snapshot(production_model, reference, current,
                                    ref_predictions, cfg, labels_available=True)
        # AUC-drop alert is judged against the production model's own baseline
        from .monitoring import evaluate_alerts
        snapshot["alerts"] = evaluate_alerts(snapshot, cfg, baseline_auc)
        snapshot["production_version"] = production_version
        # Counterfactual: original champion on the same month (decay curve)
        snapshot["original_champion_auc"] = evaluate(original_champion_model, current)["auc"]
        snapshots.append(snapshot)
        log(f"[monitor] month {month}: maxPSI={snapshot['max_psi']:.3f} "
            f"({snapshot['worst_feature']}) AUC={snapshot['auc']:.4f} "
            f"alerts={snapshot['alerts']}")

        # Retrain decision at end of `month`: labels usable are <= month-1,
        # validation is the most recent labelled month (month-1).
        if (month >= cfg.drift_start_month and retraining_triggered(snapshot)
                and month - last_retrain_month >= 2 and month + 1 < cfg.n_months):
            last_retrain_month = month
            val_m = month - 1
            retrain_months = list(range(max(0, val_m - 5), val_m))
            retrain_df = _months(df, retrain_months)
            retrain_val = _months(df, [val_m])
            challenger_model = train_model("logistic", retrain_df, cfg)
            chal_metrics = evaluate(challenger_model, retrain_val)
            champ_metrics = evaluate(production_model, retrain_val)
            latency = measure_latency_ms(challenger_model, retrain_val)
            tracker.log_run(f"retrain-month{month}",
                            {"model": "logistic",
                             "train_months": retrain_months, "seed": cfg.seed},
                            chal_metrics, manifest["sha256"])
            version = registry.register(
                challenger_model, f"retrain-month{month}", chal_metrics,
                {"model": "logistic", "train_months": retrain_months},
                manifest["sha256"])
            registry.transition(version, "staging", "retrain challenger")
            gate_result = check_gates(chal_metrics, latency, quality,
                                      champ_metrics, cfg)
            event = {"trigger_month": month, "train_months": retrain_months,
                     "validation_month": val_m, "version": version,
                     "challenger_auc": chal_metrics["auc"],
                     "champion_auc_same_month": champ_metrics["auc"],
                     "gates_passed": gate_result["passed"],
                     "gate_detail": gate_result["gates"]}
            try:
                registry.promote(version, gate_result)
                event["outcome"] = "promoted"
                production_version, production_model = version, challenger_model
                baseline_auc = chal_metrics["auc"]
                log(f"[retrain] v{version} promoted (val month {val_m} "
                    f"AUC {chal_metrics['auc']:.4f} vs champion {champ_metrics['auc']:.4f})")
            except PromotionRejected as exc:
                event["outcome"] = f"rejected: {exc}"
                log(f"[retrain] v{version} rejected by gates")
            retrain_events.append(event)

    # 5. Bad-model rejection demo -----------------------------------------
    recent = _months(df, [9, 10])
    bad_model = train_model("gradient_boosting", recent, cfg, shuffle_labels=True)
    bad_metrics = evaluate(bad_model, _months(df, [11]))
    bad_version = registry.register(bad_model, "bad-shuffled-labels", bad_metrics,
                                    {"model": "gradient_boosting",
                                     "shuffle_labels": True}, manifest["sha256"])
    bad_gates = check_gates(bad_metrics, measure_latency_ms(bad_model, recent),
                            quality, evaluate(production_model, _months(df, [11])), cfg)
    try:
        registry.promote(bad_version, bad_gates)
        bad_outcome = "promoted (unexpected)"
    except PromotionRejected as exc:
        bad_outcome = f"rejected: {exc}"
    log(f"[gates] bad model v{bad_version} AUC={bad_metrics['auc']:.4f} -> {bad_outcome}")

    # 6. Rollback drill -----------------------------------------------------
    final_version = production_version
    rolled = registry.rollback()
    rollback_event = {"rolled_back_to": rolled["version"],
                      "from": final_version}
    registry.transition(final_version, "production",
                        "re-promoted after rollback drill")
    log(f"[rollback] drill restored v{rolled['version']}, "
        f"then re-promoted v{final_version}")

    # 7. Final comparison + load test --------------------------------------
    final_months = _months(df, [10, 11])
    final_comparison = {
        "months": [10, 11],
        "original_champion": evaluate(original_champion_model, final_months),
        "final_production": evaluate(production_model, final_months),
        "final_version": final_version,
    }
    final_service = PredictionService(
        champion=production_model,
        challenger=candidates["gradient_boosting"]["model"],
        champion_version=f"v{final_version}",
        challenger_version=f"v{candidates['gradient_boosting']['version']}", cfg=cfg)
    load_rows = []
    if run_load:
        records = _months(df, [11]).head(300).to_dict("records")
        # unique customers so cache does not hide scoring cost
        for i, r in enumerate(records):
            r["customer_id"] = f"load-{i}"
        load_rows = load_benchmark(final_service, records, cfg=cfg)
        log(f"[load] {load_rows}")

    results = {
        "synthetic": True,
        "dataset": manifest,
        "data_quality": {"passed": quality["passed"],
                         "checks": len(quality["checks"]),
                         "failed": quality["failed"]},
        "feature_parity": parity,
        "initial_candidates": {
            kind: {"version": c["version"], "metrics": c["metrics"],
                   "latency": c["latency"]} for kind, c in candidates.items()},
        "serving_simulation": serving_sim,
        "monthly_monitoring": snapshots,
        "retrain_events": retrain_events,
        "bad_model_demo": {"version": bad_version, "metrics": bad_metrics,
                           "outcome": bad_outcome, "gates": bad_gates["gates"]},
        "rollback_drill": rollback_event,
        "final_comparison": final_comparison,
        "load_benchmark": load_rows,
        "registry": {"versions": registry.index["versions"],
                     "events": registry.index["events"]},
        "experiments": tracker.compare("auc"),
    }
    # Export committed bundle: production + challenger + registry snapshot
    if export_bundle:
        cfg.models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "production_model": production_model,
            "production_version": final_version,
            "challenger_model": candidates["gradient_boosting"]["model"],
            "challenger_version": candidates["gradient_boosting"]["version"],
            "metrics": final_comparison["final_production"],
        }, cfg.models_dir / "model.joblib", compress=3)
        (cfg.models_dir / "registry.json").write_text(
            json.dumps(registry.index, indent=2, default=str))
    (storage / "lifecycle_results.json").write_text(
        json.dumps(results, indent=2, default=str))
    return results


def write_eval_files(results: dict, eval_dir: Path) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    rows = [{k: s[k] for k in ("month", "production_version", "max_psi",
                               "worst_feature", "prediction_psi",
                               "mean_prediction", "auc", "original_champion_auc",
                               "churn_rate")}
            | {"alerts": ";".join(s["alerts"])}
            for s in results["monthly_monitoring"]]
    pd.DataFrame(rows).to_csv(eval_dir / "results.csv", index=False)
