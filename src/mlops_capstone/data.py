"""Synthetic monthly churn data with covariate + concept drift, delayed labels.

Labelled synthetic everywhere. Generative process (documented so results are
interpretable, not magic):

- Months 0-6: stable regime. Churn logit depends on low usage, support
  tickets, late payments, month-to-month contract, low tenure, inactivity.
- Month 7+: covariate drift — usage drops, tickets and prices rise
  (a competitor launch + price increase). P(X) changes.
- Month 8+: concept drift — price sensitivity roughly doubles and the
  protective effect of tenure weakens. P(y | X) changes, so a model trained
  only on months 0-5 decays even if features are measured perfectly.
- Labels are delayed by one month: month m labels are usable from m+1.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG, Config

CONTRACTS = ["month_to_month", "one_year", "two_year"]
REGIONS = ["north", "south", "east", "west"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def generate_month(month: int, n: int, rng: np.random.Generator,
                   cfg: Config = CONFIG) -> pd.DataFrame:
    drift = min(3, max(0, month - cfg.drift_start_month + 1))  # capped covariate shift
    concept = month >= cfg.concept_drift_month
    tenure = rng.gamma(2.2, 11.0, n).clip(0, 84)
    contract = rng.choice(CONTRACTS, n, p=[0.52, 0.31, 0.17])
    region = rng.choice(REGIONS, n, p=[0.30, 0.28, 0.22, 0.20])
    spend = rng.normal(62, 24, n).clip(9, 180) * (1 + 0.02 * drift)
    usage = rng.normal(38 - 2.6 * drift, 15, n).clip(0, 110)
    tickets = rng.poisson(0.7 + 0.22 * drift, n).clip(0, 12)
    late = rng.poisson(0.35, n).clip(0, 8)
    price_inc = rng.normal(1.5 + 0.55 * drift, 2.2, n).clip(-5, 25)
    discount = rng.choice([0, 5, 10, 20], n, p=[0.62, 0.18, 0.13, 0.07])
    inactive = rng.gamma(1.6, 5.0, n).clip(0, 90) * (1 + 0.08 * drift)
    adoption = rng.beta(2.4, 2.0, n)

    price_coef = 0.15 if concept else 0.06
    tenure_coef = -0.004 if concept else -0.026
    usage_coef = -0.014 if concept else -0.038
    ticket_coef = 0.16 if concept else 0.34
    logit = (
        (-1.30 if concept else -0.75)
        + tenure_coef * tenure
        + usage_coef * usage
        + ticket_coef * tickets
        + 0.42 * late
        + price_coef * price_inc
        - 0.045 * discount
        + 0.030 * inactive
        - 1.15 * adoption
        + np.where(contract == "month_to_month", 0.85,
                   np.where(contract == "one_year", 0.10, -0.55))
        + np.where(region == "south", 0.12, 0.0)
        + rng.normal(0, 0.55, n)
    )
    churned = (rng.random(n) < _sigmoid(logit)).astype(int)
    return pd.DataFrame({
        "customer_id": [f"c{month:02d}-{i:05d}" for i in range(n)],
        "month": month,
        "tenure_months": tenure.round(1),
        "monthly_spend": spend.round(2),
        "usage_hours": usage.round(1),
        "support_tickets": tickets.astype(int),
        "late_payments": late.astype(int),
        "price_increase_pct": price_inc.round(2),
        "discount_pct": discount.astype(float),
        "days_since_login": inactive.round(1),
        "feature_adoption": adoption.round(3),
        "contract_type": contract,
        "region": region,
        "churned": churned,
        "label_available_month": month + cfg.label_delay_months,
    })


def generate_dataset(cfg: Config = CONFIG, n_per_month: int | None = None,
                     n_months: int | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    frames = [generate_month(m, n_per_month or cfg.n_per_month, rng, cfg)
              for m in range(n_months or cfg.n_months)]
    return pd.concat(frames, ignore_index=True)


def dataset_manifest(df: pd.DataFrame) -> dict:
    """Versioned-dataset manifest: content hash + shape + label summary."""
    payload = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "months": sorted(int(m) for m in df["month"].unique()),
        "churn_rate": round(float(df["churned"].mean()), 4),
        "synthetic": True,
    }


def save_dataset(df: pd.DataFrame, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    manifest = dataset_manifest(df)
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
