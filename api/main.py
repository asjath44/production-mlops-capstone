"""FastAPI serving app. Run: uvicorn api.main:app --port 8000
Auth: header X-API-Key (env MLOPS_API_KEY, default local demo key 'demo-key').
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from mlops_capstone.config import CONFIG
from mlops_capstone.serving import AuthError, PredictionService, RateLimitError, ValidationFailed


def load_service() -> PredictionService:
    bundle_path = CONFIG.models_dir / "model.joblib"
    if bundle_path.exists():
        bundle = joblib.load(bundle_path)
        return PredictionService(
            champion=bundle["production_model"],
            challenger=bundle.get("challenger_model"),
            champion_version=f"v{bundle['production_version']}",
            challenger_version=f"v{bundle.get('challenger_version', 'none')}")
    return PredictionService(champion=None, champion_version="fallback-rules")


service = load_service()
app = FastAPI(title="Churn Scoring Service (MLOps Capstone)", version="1.0.0")


class CustomerRecord(BaseModel):
    customer_id: str = "anonymous"
    tenure_months: float = Field(ge=0, le=120)
    monthly_spend: float = Field(ge=0, le=500)
    usage_hours: float = Field(ge=0, le=200)
    support_tickets: int = Field(ge=0, le=30)
    late_payments: int = Field(ge=0, le=20)
    price_increase_pct: float = Field(ge=-20, le=50)
    discount_pct: float = Field(ge=0, le=60)
    days_since_login: float = Field(ge=0, le=365)
    feature_adoption: float = Field(ge=0, le=1)
    contract_type: str
    region: str
    month: int | None = None


class BatchRequest(BaseModel):
    records: list[CustomerRecord]


def _guard(fn):
    try:
        return fn()
    except AuthError as exc:
        raise HTTPException(401, str(exc)) from exc
    except RateLimitError as exc:
        raise HTTPException(429, str(exc)) from exc
    except ValidationFailed as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/health")
def health():
    return service.health()


@app.get("/ready")
def ready():
    return {"ready": True, **service.health()}


@app.get("/model/info")
def model_info():
    registry_path = CONFIG.models_dir / "registry.json"
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
    production = [v for v in registry.get("versions", []) if v["stage"] == "production"]
    return {"serving": service.health(),
            "production": production[-1] if production else None,
            "versions_registered": len(registry.get("versions", []))}


@app.post("/predict")
def predict(record: CustomerRecord, request: Request,
            x_api_key: str | None = Header(default=None)):
    return _guard(lambda: service.predict(
        record.model_dump(), x_api_key,
        request_id=request.headers.get("x-request-id")))


@app.post("/predict/batch")
def predict_batch(batch: BatchRequest,
                  x_api_key: str | None = Header(default=None)):
    return _guard(lambda: {"predictions": service.predict_batch(
        [r.model_dump() for r in batch.records], x_api_key)})


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return service.metrics_prometheus()
