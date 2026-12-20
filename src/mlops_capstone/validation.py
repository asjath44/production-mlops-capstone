"""Schema validation + data-quality checks (pandera-style, from scratch)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CONTRACTS, REGIONS

# column -> (kind, min, max, allowed values or None, max null rate)
SCHEMA: dict[str, tuple] = {
    "customer_id": ("str", None, None, None, 0.0),
    "month": ("int", 0, 60, None, 0.0),
    "tenure_months": ("float", 0, 120, None, 0.01),
    "monthly_spend": ("float", 0, 500, None, 0.01),
    "usage_hours": ("float", 0, 200, None, 0.01),
    "support_tickets": ("int", 0, 30, None, 0.01),
    "late_payments": ("int", 0, 20, None, 0.01),
    "price_increase_pct": ("float", -20, 50, None, 0.01),
    "discount_pct": ("float", 0, 60, None, 0.01),
    "days_since_login": ("float", 0, 365, None, 0.01),
    "feature_adoption": ("float", 0, 1, None, 0.01),
    "contract_type": ("str", None, None, CONTRACTS, 0.0),
    "region": ("str", None, None, REGIONS, 0.0),
    "churned": ("int", 0, 1, None, 0.0),
}


class DataValidationError(ValueError):
    pass


def validate_dataframe(df: pd.DataFrame, require_label: bool = True) -> dict:
    """Return a quality report; `passed` False if any hard check fails."""
    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    schema = dict(SCHEMA)
    if not require_label:
        schema.pop("churned", None)
    missing = [c for c in schema if c not in df.columns]
    add("required_columns", not missing, f"missing={missing}")
    if missing:
        return {"passed": False, "checks": checks, "rows": int(len(df)),
                "failed": ["required_columns"]}

    add("non_empty", len(df) > 0, f"rows={len(df)}")
    dup = int(df.duplicated(subset=["customer_id"]).sum()) if "customer_id" in df else 0
    add("unique_customer_id", dup == 0, f"duplicates={dup}")

    for col, (kind, lo, hi, allowed, max_null) in schema.items():
        s = df[col]
        null_rate = float(s.isna().mean()) if len(s) else 1.0
        add(f"{col}:null_rate", null_rate <= max_null, f"{null_rate:.4f} <= {max_null}")
        if kind in ("int", "float"):
            numeric = pd.to_numeric(s, errors="coerce")
            bad_type = int(numeric.isna().sum() - s.isna().sum())
            add(f"{col}:numeric", bad_type == 0, f"non_numeric={bad_type}")
            if lo is not None and len(numeric.dropna()):
                out = int(((numeric < lo) | (numeric > hi)).sum())
                add(f"{col}:range", out == 0, f"out_of_[{lo},{hi}]={out}")
        if allowed is not None:
            bad = sorted(set(s.dropna().unique()) - set(allowed))
            add(f"{col}:categories", not bad, f"unknown={bad}")

    if require_label and len(df):
        rate = float(df["churned"].mean())
        add("label_rate_sane", 0.01 <= rate <= 0.80, f"churn_rate={rate:.3f}")
    passed = all(c["passed"] for c in checks)
    return {"passed": passed, "checks": checks, "rows": int(len(df)),
            "failed": [c["check"] for c in checks if not c["passed"]]}


def assert_valid(df: pd.DataFrame, require_label: bool = True) -> dict:
    report = validate_dataframe(df, require_label=require_label)
    if not report["passed"]:
        raise DataValidationError(f"data validation failed: {report['failed']}")
    return report


def validate_record(record: dict) -> list[str]:
    """Online single-record validation; returns list of error strings."""
    errors: list[str] = []
    for col, (kind, lo, hi, allowed, _null) in SCHEMA.items():
        if col in ("customer_id", "month", "churned"):
            continue
        if col not in record or record[col] is None:
            errors.append(f"missing:{col}")
            continue
        value = record[col]
        if kind in ("int", "float"):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                errors.append(f"type:{col}")
            elif lo is not None and not (lo <= float(value) <= hi):
                errors.append(f"range:{col}={value} not in [{lo},{hi}]")
        if allowed is not None and value not in allowed:
            errors.append(f"category:{col}={value}")
    return errors
