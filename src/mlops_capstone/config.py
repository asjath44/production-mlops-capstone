"""Central configuration for the Production MLOps Capstone.

Everything is deterministic and offline: synthetic churn data, CPU training,
local file-backed tracking/registry. No cloud account or API key is required
(the serving API key below is a local demo credential, overridable by env).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

NUMERIC_FEATURES = [
    "tenure_months", "monthly_spend", "usage_hours", "support_tickets",
    "late_payments", "price_increase_pct", "discount_pct",
    "days_since_login", "feature_adoption",
]
CATEGORICAL_FEATURES = ["contract_type", "region"]
# One-hot columns produced by the shared feature builder (offline == online).
MODEL_FEATURES = NUMERIC_FEATURES + [
    "contract_month_to_month", "contract_one_year", "contract_two_year",
    "region_north", "region_south", "region_east", "region_west",
]
TARGET = "churned"
SLICE_COLUMN = "region"          # fairness / slice analysis dimension
SEED = 42


@dataclass(frozen=True)
class Config:
    seed: int = SEED
    n_per_month: int = 3000
    n_months: int = 12           # months 0..11
    train_months: tuple = (0, 1, 2, 3, 4, 5)
    validation_month: int = 6
    drift_start_month: int = 7   # covariate drift begins
    concept_drift_month: int = 8  # P(churn | X) changes
    label_delay_months: int = 1  # labels arrive one month late
    # Promotion gates (all must pass to reach production)
    min_auc: float = 0.68
    min_auc_gain_vs_champion: float = -0.005   # challenger may tie champion
    max_slice_auc_gap: float = 0.12
    max_p95_latency_ms: float = 50.0
    # Monitoring / retraining triggers
    psi_alert: float = 0.20
    psi_warn: float = 0.10
    auc_drop_alert: float = 0.05
    # Serving
    api_key: str = field(default_factory=lambda: os.environ.get("MLOPS_API_KEY", "demo-key"))
    canary_pct: float = 10.0     # % of traffic routed to challenger
    rate_limit_per_minute: int = 600
    cache_size: int = 1024
    storage_dir: Path = ROOT / "storage"
    models_dir: Path = ROOT / "models"


CONFIG = Config()
