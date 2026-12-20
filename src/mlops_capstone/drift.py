"""Drift detection from scratch: Population Stability Index + KS statistic."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI with reference-quantile bins. <0.1 stable, 0.1-0.2 warn, >0.2 alert."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant reference
        return 0.0 if np.allclose(reference.mean(), current.mean()) else 1.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_pct = np.histogram(current, bins=edges)[0] / len(current)
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov D statistic (max ECDF gap)."""
    reference = np.sort(np.asarray(reference, dtype=float))
    current = np.sort(np.asarray(current, dtype=float))
    grid = np.concatenate([reference, current])
    cdf_ref = np.searchsorted(reference, grid, side="right") / len(reference)
    cdf_cur = np.searchsorted(current, grid, side="right") / len(current)
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def drift_report(reference: pd.DataFrame, current: pd.DataFrame,
                 columns: list[str], psi_alert: float = 0.20,
                 psi_warn: float = 0.10) -> dict:
    per_feature = {}
    for col in columns:
        p = psi(reference[col].values, current[col].values)
        per_feature[col] = {
            "psi": round(p, 4),
            "ks": round(ks_statistic(reference[col].values, current[col].values), 4),
            "status": "alert" if p >= psi_alert else "warn" if p >= psi_warn else "stable",
            "reference_mean": round(float(reference[col].mean()), 3),
            "current_mean": round(float(current[col].mean()), 3),
        }
    worst = max(per_feature.items(), key=lambda kv: kv[1]["psi"])
    return {
        "per_feature": per_feature,
        "max_psi": worst[1]["psi"],
        "worst_feature": worst[0],
        "alert_features": [c for c, v in per_feature.items() if v["status"] == "alert"],
        "warn_features": [c for c, v in per_feature.items() if v["status"] == "warn"],
    }
