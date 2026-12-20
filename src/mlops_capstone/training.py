"""Reproducible training + experiment tracking (from scratch, file-backed)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import CONFIG, SLICE_COLUMN, TARGET, Config
from .features import FEATURE_COLUMNS, build_feature_vector, build_features


def make_model(kind: str, cfg: Config = CONFIG):
    if kind == "logistic":
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000, C=1.0,
                                                    random_state=cfg.seed))])
    if kind == "gradient_boosting":
        # Classic GBM: HistGradientBoosting single-row predict latency was
        # ~70ms p95 here (thread-pool overhead); this serves in <1ms.
        return GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.06, max_depth=3,
            subsample=0.9, random_state=cfg.seed)
    if kind == "broken":  # deliberately bad model for gate/rollback demos
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000, C=1e-6,
                                                    random_state=cfg.seed))])
    raise ValueError(f"unknown model kind: {kind}")


def evaluate(model, df: pd.DataFrame) -> dict:
    X, y = build_features(df), df[TARGET].astype(int).values
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "auc": round(float(roc_auc_score(y, proba)), 4),
        "pr_auc": round(float(average_precision_score(y, proba)), 4),
        "log_loss": round(float(log_loss(y, np.clip(proba, 1e-6, 1 - 1e-6))), 4),
        "brier": round(float(brier_score_loss(y, proba)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "recall_at_0.5": round(float(recall_score(y, pred, zero_division=0)), 4),
        "churn_rate": round(float(y.mean()), 4),
        "mean_prediction": round(float(proba.mean()), 4),
        "n": int(len(df)),
    }
    # Slice (fairness) analysis: AUC per region + worst gap
    slices = {}
    for value, group in df.groupby(SLICE_COLUMN):
        if group[TARGET].nunique() == 2 and len(group) >= 50:
            slices[str(value)] = round(float(roc_auc_score(
                group[TARGET], model.predict_proba(build_features(group))[:, 1])), 4)
    metrics["slice_auc"] = slices
    metrics["slice_auc_gap"] = round(max(slices.values()) - min(slices.values()), 4) if slices else 0.0
    return metrics


def measure_latency_ms(model, df: pd.DataFrame, repeats: int = 60) -> dict:
    """Single-row online prediction latency (the serving path shape)."""
    records = df.head(max(repeats, 1)).to_dict("records")
    times = []
    for i in range(repeats):
        start = time.perf_counter()
        model.predict_proba(build_feature_vector(records[i % len(records)]))
        times.append((time.perf_counter() - start) * 1000)
    arr = np.array(times)
    return {"p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3)}


def train_model(kind: str, train_df: pd.DataFrame, cfg: Config = CONFIG,
                shuffle_labels: bool = False):
    X, y = build_features(train_df), train_df[TARGET].astype(int).values.copy()
    if shuffle_labels:  # sabotage switch for the rejected-model demo
        rng = np.random.default_rng(cfg.seed)
        y = rng.permutation(y)
    model = make_model(kind, cfg)
    model.fit(X, y)
    return model


class ExperimentTracker:
    """Append-only JSONL run store: params, metrics, dataset hash, artifact."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_run(self, name: str, params: dict, metrics: dict,
                dataset_hash: str, artifact: str = "") -> dict:
        run_id = hashlib.sha256(json.dumps(
            {"name": name, "params": params, "dataset": dataset_hash,
             "metrics": metrics}, sort_keys=True, default=str).encode()).hexdigest()[:12]
        record = {"run_id": run_id, "name": name, "params": params,
                  "metrics": metrics, "dataset_sha256": dataset_hash,
                  "artifact": artifact}
        with self.path.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        return record

    def runs(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    def compare(self, metric: str = "auc") -> list[dict]:
        rows = [{"run_id": r["run_id"], "name": r["name"],
                 metric: r["metrics"].get(metric)} for r in self.runs()]
        return sorted(rows, key=lambda r: (r[metric] is None, -(r[metric] or 0)))


FEATURES_USED = FEATURE_COLUMNS
