import pytest
from fastapi.testclient import TestClient

from mlops_capstone.config import CONFIG, Config
from mlops_capstone.serving import AuthError, PredictionService, RateLimitError, ValidationFailed


def _service(champion, **kwargs):
    return PredictionService(champion=champion, champion_version="v1", **kwargs)


def test_predict_happy_path(champion, record, api_key):
    result = _service(champion).predict(record, api_key)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["model_version"] == "v1"
    assert result["request_id"]


def test_predict_requires_auth(champion, record):
    with pytest.raises(AuthError):
        _service(champion).predict(record, "wrong-key")
    with pytest.raises(AuthError):
        _service(champion).predict(record, None)


def test_predict_validation(champion, record, api_key):
    bad = dict(record); bad["contract_type"] = "weekly"
    with pytest.raises(ValidationFailed):
        _service(champion).predict(bad, api_key)


def test_rate_limit(champion, record, api_key):
    cfg = Config(rate_limit_per_minute=3)
    service = PredictionService(champion=champion, cfg=cfg)
    for i in range(3):
        service.predict(dict(record, customer_id=f"c{i}", usage_hours=10 + i),
                        api_key)
    with pytest.raises(RateLimitError):
        service.predict(dict(record, customer_id="c9", usage_hours=99), api_key)


def test_cache_hit(champion, record, api_key):
    service = _service(champion)
    first = service.predict(record, api_key)
    second = service.predict(record, api_key)
    assert not first["cached"] and second["cached"]
    assert first["churn_probability"] == second["churn_probability"]


def test_canary_routing_deterministic(champion, record, api_key):
    service = PredictionService(champion=champion, challenger=champion,
                                champion_version="v1", challenger_version="v2",
                                canary_pct=50.0)
    routes = {service.route(f"customer-{i}") for i in range(50)}
    assert routes == {"champion", "challenger"}
    assert service.route("customer-1") == service.route("customer-1")


def test_canary_zero_and_hundred(champion):
    none = PredictionService(champion=champion, challenger=champion, canary_pct=0)
    all_ = PredictionService(champion=champion, challenger=champion, canary_pct=100)
    assert all(none.route(f"c{i}") == "champion" for i in range(20))
    assert all(all_.route(f"c{i}") == "challenger" for i in range(20))


def test_shadow_scoring_logged(champion, record, api_key):
    service = PredictionService(champion=champion, challenger=champion,
                                canary_pct=0, shadow=True)
    service.predict(record, api_key)
    assert len(service.shadow_log) == 1
    assert service.shadow_log[0]["abs_diff"] == 0.0


def test_fallback_when_no_model(record, api_key):
    service = PredictionService(champion=None)
    result = service.predict(record, api_key)
    assert result["fallback"] is True
    assert 0.0 < result["churn_probability"] < 1.0
    assert service.health()["fallback_active"] is True


def test_batch_and_metrics(champion, record, api_key):
    service = _service(champion)
    results = service.predict_batch([record, dict(record, customer_id="x2")],
                                    api_key)
    assert len(results) == 2
    metrics = service.metrics_prometheus()
    assert "mlops_counter_total" in metrics
    assert "mlops_latency_p95_ms" in metrics


def test_api_endpoints(record):
    from api.main import app
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").json()["ready"] is True
    payload = {k: record[k] for k in (
        "customer_id", "tenure_months", "monthly_spend", "usage_hours",
        "support_tickets", "late_payments", "price_increase_pct",
        "discount_pct", "days_since_login", "feature_adoption",
        "contract_type", "region")}
    assert client.post("/predict", json=payload).status_code == 401
    ok = client.post("/predict", json=payload,
                     headers={"X-API-Key": CONFIG.api_key})
    assert ok.status_code == 200
    assert "churn_probability" in ok.json()
    batch = client.post("/predict/batch", json={"records": [payload]},
                        headers={"X-API-Key": CONFIG.api_key})
    assert batch.status_code == 200
    assert "mlops_" in client.get("/metrics").text
    assert client.get("/model/info").status_code == 200
