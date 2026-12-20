"""Monitoring: monthly drift/performance snapshots, alert rules, triggers."""
from __future__ import annotations

import pandas as pd

from .config import CONFIG, NUMERIC_FEATURES, Config
from .drift import drift_report, psi
from .training import evaluate


def monthly_snapshot(model, reference: pd.DataFrame, current: pd.DataFrame,
                     reference_predictions, cfg: Config = CONFIG,
                     labels_available: bool = True) -> dict:
    """One month of monitoring: feature drift, prediction drift, performance
    (only once delayed labels have arrived), and alert evaluation."""
    from .features import build_features
    drift = drift_report(reference, current, NUMERIC_FEATURES,
                         cfg.psi_alert, cfg.psi_warn)
    predictions = model.predict_proba(build_features(current))[:, 1]
    snapshot = {
        "month": int(current["month"].iloc[0]),
        "rows": int(len(current)),
        "max_psi": drift["max_psi"],
        "worst_feature": drift["worst_feature"],
        "alert_features": drift["alert_features"],
        "warn_features": drift["warn_features"],
        "per_feature_psi": {c: v["psi"] for c, v in drift["per_feature"].items()},
        "per_feature_ks": {c: v["ks"] for c, v in drift["per_feature"].items()},
        "prediction_psi": round(psi(reference_predictions, predictions), 4),
        "mean_prediction": round(float(predictions.mean()), 4),
        "labels_available": labels_available,
    }
    if labels_available:
        metrics = evaluate(model, current)
        snapshot.update({"auc": metrics["auc"], "pr_auc": metrics["pr_auc"],
                         "churn_rate": metrics["churn_rate"],
                         "slice_auc_gap": metrics["slice_auc_gap"]})
    snapshot["alerts"] = evaluate_alerts(snapshot, cfg)
    return snapshot


def evaluate_alerts(snapshot: dict, cfg: Config = CONFIG,
                    baseline_auc: float | None = None) -> list[str]:
    alerts = []
    if snapshot["max_psi"] >= cfg.psi_alert:
        alerts.append(f"feature_drift_psi:{snapshot['worst_feature']}="
                      f"{snapshot['max_psi']:.3f}>={cfg.psi_alert}")
    if snapshot.get("prediction_psi", 0) >= cfg.psi_alert:
        alerts.append(f"prediction_drift_psi={snapshot['prediction_psi']:.3f}")
    if baseline_auc is not None and "auc" in snapshot:
        drop = baseline_auc - snapshot["auc"]
        if drop >= cfg.auc_drop_alert:
            alerts.append(f"auc_drop:{drop:.3f}>={cfg.auc_drop_alert}")
    return alerts


def retraining_triggered(snapshot: dict) -> bool:
    """Retrain when drift or performance alerts fire (not on warnings)."""
    return len(snapshot.get("alerts", [])) > 0
