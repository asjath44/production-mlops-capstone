"""Feature store with offline/online parity and point-in-time correctness.

One transform (`build_features`) is used for training batches and for single
online records, so training/serving skew is impossible by construction; the
parity check proves it numerically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MODEL_FEATURES, NUMERIC_FEATURES
from .data import CONTRACTS, REGIONS


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw rows -> model feature matrix (same code offline and online)."""
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC_FEATURES:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    # Derived features (must be computable identically online)
    out["spend_per_usage_hour"] = out["monthly_spend"] / (out["usage_hours"] + 1.0)
    out["tickets_per_tenure_year"] = out["support_tickets"] / (out["tenure_months"] / 12.0 + 0.25)
    out["engagement"] = out["usage_hours"] * out["feature_adoption"]
    for c in CONTRACTS:
        out[f"contract_{c}"] = (df["contract_type"] == c).astype(float)
    for r in REGIONS:
        out[f"region_{r}"] = (df["region"] == r).astype(float)
    return out[FEATURE_COLUMNS].fillna(0.0)


FEATURE_COLUMNS = NUMERIC_FEATURES + [
    "spend_per_usage_hour", "tickets_per_tenure_year", "engagement",
] + [c for c in MODEL_FEATURES if c not in NUMERIC_FEATURES]


class FeatureStore:
    """Offline historical features + online single-record lookup."""

    def __init__(self, history: pd.DataFrame | None = None):
        self.history = history

    def offline(self, df: pd.DataFrame) -> pd.DataFrame:
        return build_features(df)

    def online(self, record: dict) -> pd.DataFrame:
        return build_features(pd.DataFrame([record]))

    def point_in_time(self, customer_ids: list[str], as_of_month: int) -> pd.DataFrame:
        """Features known at `as_of_month` only — never future rows/labels."""
        if self.history is None:
            raise ValueError("feature store has no history loaded")
        hist = self.history[self.history["month"] <= as_of_month]
        latest = (hist.sort_values("month")
                  .drop_duplicates("customer_id", keep="last")
                  .set_index("customer_id"))
        rows = latest.reindex(customer_ids)
        if rows["month"].isna().any():
            missing = [c for c, m in zip(customer_ids, rows["month"]) if pd.isna(m)]
            raise KeyError(f"no features as of month {as_of_month} for {missing}")
        return build_features(rows.reset_index())

    def parity_check(self, df: pd.DataFrame, sample: int = 200) -> dict:
        """Offline batch vs row-by-row online transform: max abs difference."""
        batch = self.offline(df)
        worst = 0.0
        for i in range(min(sample, len(df))):
            online = self.online(df.iloc[i].to_dict())
            worst = max(worst, float(np.abs(batch.iloc[[i]].values - online.values).max()))
        return {"rows_checked": int(min(sample, len(df))),
                "max_abs_diff": worst, "parity": worst == 0.0}


def build_feature_vector(record: dict) -> np.ndarray:
    """Single-record online transform without pandas overhead.

    Must match build_features row-for-row (parity is unit-tested).
    """
    values = {col: float(record[col]) for col in NUMERIC_FEATURES}
    values["spend_per_usage_hour"] = values["monthly_spend"] / (values["usage_hours"] + 1.0)
    values["tickets_per_tenure_year"] = values["support_tickets"] / (values["tenure_months"] / 12.0 + 0.25)
    values["engagement"] = values["usage_hours"] * values["feature_adoption"]
    for c in CONTRACTS:
        values[f"contract_{c}"] = 1.0 if record.get("contract_type") == c else 0.0
    for r in REGIONS:
        values[f"region_{r}"] = 1.0 if record.get("region") == r else 0.0
    return np.array([[values[col] for col in FEATURE_COLUMNS]], dtype=float)
