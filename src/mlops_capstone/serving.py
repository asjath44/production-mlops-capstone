"""Serving layer: auth, rate limiting, cache, canary, shadow, fallback,
structured logging, Prometheus metrics. Framework-free core; FastAPI wraps it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import OrderedDict, defaultdict, deque

from .config import CONFIG, Config
from .features import build_feature_vector
from .validation import validate_record

logger = logging.getLogger("mlops_capstone.serving")


class AuthError(PermissionError):
    pass


class RateLimitError(RuntimeError):
    pass


class ValidationFailed(ValueError):
    pass


def _fallback_score(record: dict) -> float:
    """Rule-based fallback if the model artifact is unavailable/corrupt."""
    score = 0.15
    score += 0.10 * min(record.get("support_tickets", 0), 5)
    score += 0.08 * min(record.get("late_payments", 0), 5)
    score += 0.20 if record.get("contract_type") == "month_to_month" else 0.0
    score += 0.15 if record.get("usage_hours", 99) < 10 else 0.0
    return float(min(max(score, 0.01), 0.95))


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        window = self.hits[key]
        while window and window[0] <= now - 60:
            window.popleft()
        if len(window) >= self.per_minute:
            raise RateLimitError(f"rate limit exceeded for key {key!r}")
        window.append(now)


class PredictionService:
    """Champion (production) + optional challenger for canary/shadow."""

    def __init__(self, champion=None, challenger=None,
                 champion_version: str = "unknown",
                 challenger_version: str = "none",
                 cfg: Config = CONFIG, canary_pct: float | None = None,
                 shadow: bool = True):
        self.champion = champion
        self.challenger = challenger
        self.champion_version = champion_version
        self.challenger_version = challenger_version
        self.cfg = cfg
        self.canary_pct = cfg.canary_pct if canary_pct is None else canary_pct
        self.shadow = shadow
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.limiter = RateLimiter(cfg.rate_limit_per_minute)
        self.counters: dict[str, int] = defaultdict(int)
        self.latencies_ms: list[float] = []
        self.shadow_log: list[dict] = []
        self.prediction_log: list[dict] = []

    # -- routing ---------------------------------------------------------
    def _canary_bucket(self, customer_id: str) -> float:
        digest = hashlib.sha256(customer_id.encode()).hexdigest()
        return int(digest[:8], 16) % 10000 / 100.0  # deterministic 0..100

    def route(self, customer_id: str) -> str:
        if self.challenger is not None and self._canary_bucket(customer_id) < self.canary_pct:
            return "challenger"
        return "champion"

    # -- prediction ------------------------------------------------------
    def _score(self, model, record: dict) -> float:
        if model is None:
            return _fallback_score(record)
        return float(model.predict_proba(build_feature_vector(record))[0, 1])

    def predict(self, record: dict, api_key: str | None,
                request_id: str | None = None) -> dict:
        if api_key != self.cfg.api_key:
            self.counters["auth_failures"] += 1
            raise AuthError("invalid or missing API key")
        self.limiter.check(api_key)
        errors = validate_record(record)
        if errors:
            self.counters["validation_failures"] += 1
            raise ValidationFailed("; ".join(errors))
        request_id = request_id or uuid.uuid4().hex[:16]
        cache_key = hashlib.sha256(json.dumps(
            {k: record[k] for k in sorted(record) if k != "customer_id"},
            default=str).encode()).hexdigest()
        customer_id = str(record.get("customer_id", "anonymous"))
        route = self.route(customer_id)
        if cache_key in self.cache and self.cache[cache_key]["route"] == route:
            self.cache.move_to_end(cache_key)
            self.counters["cache_hits"] += 1
            return {**self.cache[cache_key], "request_id": request_id, "cached": True}

        start = time.perf_counter()
        try:
            if route == "challenger":
                proba, version = self._score(self.challenger, record), self.challenger_version
            else:
                proba, version = self._score(self.champion, record), self.champion_version
            fallback = self.champion is None and route == "champion"
        except Exception:  # never 500 on a scoring error: degrade to rules
            proba, version, fallback = _fallback_score(record), "fallback-rules", True
            self.counters["fallback_predictions"] += 1
        latency_ms = (time.perf_counter() - start) * 1000
        self.latencies_ms.append(latency_ms)
        self.counters["predictions"] += 1
        self.counters[f"route_{route}"] += 1

        if self.shadow and self.challenger is not None and route == "champion":
            try:
                shadow_proba = self._score(self.challenger, record)
                self.shadow_log.append({
                    "customer_id": customer_id, "champion": round(proba, 4),
                    "challenger": round(shadow_proba, 4),
                    "abs_diff": round(abs(proba - shadow_proba), 4)})
                self.counters["shadow_predictions"] += 1
            except Exception:
                self.counters["shadow_failures"] += 1

        result = {
            "customer_id": customer_id,
            "churn_probability": round(proba, 4),
            "risk_band": "high" if proba >= 0.6 else "medium" if proba >= 0.35 else "low",
            "model_version": version, "route": route,
            "fallback": fallback, "cached": False,
            "latency_ms": round(latency_ms, 3), "request_id": request_id,
        }
        self.cache[cache_key] = result
        if len(self.cache) > self.cfg.cache_size:
            self.cache.popitem(last=False)
        self.prediction_log.append({**result, "month": record.get("month")})
        logger.info(json.dumps({"event": "prediction", **result}))
        return result

    def predict_batch(self, records: list[dict], api_key: str | None) -> list[dict]:
        return [self.predict(r, api_key) for r in records]

    # -- observability ---------------------------------------------------
    def metrics_prometheus(self) -> str:
        lines = ["# HELP mlops_predictions_total Predictions by counter",
                 "# TYPE mlops_predictions_total counter"]
        for name, value in sorted(self.counters.items()):
            lines.append(f'mlops_counter_total{{name="{name}"}} {value}')
        if self.latencies_ms:
            import numpy as np
            arr = np.array(self.latencies_ms)
            lines += ["# HELP mlops_latency_ms Prediction latency",
                      "# TYPE mlops_latency_ms gauge",
                      f"mlops_latency_p50_ms {np.percentile(arr, 50):.3f}",
                      f"mlops_latency_p95_ms {np.percentile(arr, 95):.3f}",
                      f"mlops_latency_p99_ms {np.percentile(arr, 99):.3f}"]
        lines.append(f"mlops_cache_size {len(self.cache)}")
        return "\n".join(lines) + "\n"

    def health(self) -> dict:
        return {"status": "ok", "champion_version": self.champion_version,
                "challenger_version": self.challenger_version,
                "canary_pct": self.canary_pct,
                "fallback_active": self.champion is None}
