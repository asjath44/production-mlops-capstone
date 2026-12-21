# Production MLOps Capstone — Churn Scoring Lifecycle

An end-to-end production ML system, simulated locally: data pipeline with
drift, feature store, experiment tracking, model registry with promotion
gates, canary/shadow serving, drift monitoring, retraining loop and rollback
— around a customer-churn scoring model.

> **Honest scope:** data is **synthetic** with injected drift on a known
> schedule; registry/tracking/feature store are file-backed local
> implementations of the production concepts; Kubernetes and Terraform files
> are **example manifests that were never applied**. Everything runs offline
> on CPU, no API key or cloud account required.

## Try the lifecycle demo

```bash
pip install -r requirements-dev.txt
python scripts/lifecycle_demo.py
```

Look for a deliberately bad model being rejected and a rollback restoring the previous version. The [results below](#results-at-a-glance-measured-full-lifecycle-run) come from a local simulation with synthetic data, not a live deployment. The [runbook](#runbook) explains how to check which model is serving.

![Architecture](reports/figures/architecture.png)

## Regional real-world use cases

Designed for regulated, always-on ML services in **Singapore, Japan and the
Middle East** (and similar settings in India), for example:

- **Singapore / Japan:** banks and telecoms running churn or risk models
  that must pass promotion gates, canary release and rollback drills before
  reaching all customers.
- **Middle East:** telecom and banking teams whose customer behaviour shifts
  around Ramadan/Eid and salary cycles — exactly the drift this lifecycle
  detects and retrains through.
- **India / Sri Lanka:** growing fintech and telecom teams moving from
  notebook models to monitored production services with an audit trail.

**Adaptation notes:** the churn data and drift schedule here are synthetic
and the registry/feature store are local file-backed implementations. A real
deployment would use the organisation's own labelled data, managed registry
and monitoring services, local-language customer features where relevant,
and local data-protection and data-residency checks before any customer
data is used. No real regional data was used in this project.

## Results at a glance (measured, full lifecycle run)

| Stage | Result |
|---|---|
| Initial champion (logistic, val month 6) | AUC **0.746**, PR-AUC 0.281, slice gap 0.069 |
| Challenger (gradient boosting, val month 6) | AUC 0.738 → staging for canary/shadow |
| Concept drift (month 8) | AUC decays to **0.663**, max PSI 0.261 → alerts fire |
| Retraining loop | v3 promoted month 8, v4 promoted month 10, both through gates |
| Final production v4 (months 10–11) | AUC **0.690** vs 0.671 never-retrained; log loss 0.577 vs 0.618 |
| Bad model (shuffled labels, AUC 0.504) | **Rejected** by promotion gates |
| Rollback drill | Restored v3, then re-promoted v4 (audited in registry) |
| Serving load (in-process, incl. shadow) | p50 ≈ 1.0 ms, p95 ≤ 2.4 ms, ~800–1,000 req/s |
| Tests | **48 passed** |

![Performance decay and recovery](reports/figures/performance_decay.png)

![Feature drift PSI](reports/figures/drift_psi.png)

## The lifecycle

1. **Data** — 36,000 synthetic monthly customer snapshots (months 0–11).
   Covariate drift from month 7 (usage drops, tickets/prices rise), concept
   drift from month 8 (price sensitivity up, tenure/usage/ticket effects
   weaken), labels delayed one month. Schema + data-quality validation,
   content-hashed dataset manifest, sample CSV in `data/`.
2. **Feature store** — one transform for offline training and online
   scoring (parity verified, max diff 0.0), point-in-time lookup that
   refuses future rows.
3. **Training + tracking** — seeded, reproducible; every run logged with
   params, metrics and dataset hash; runs comparable by metric.
4. **Registry + gates** — development → staging → production → archived.
   Promotion requires **all** gates: AUC ≥ 0.68, region slice-AUC gap
   ≤ 0.12, p95 latency ≤ 50 ms, data quality passed, AUC gain vs champion
   ≥ −0.005. Exactly one production version; rollback restores the last
   archived version.
5. **Serving** — FastAPI `/predict`, `/predict/batch`, `/health`, `/ready`,
   `/model/info`, Prometheus `/metrics`. API-key auth, per-key rate
   limiting, response cache, deterministic-hash canary (10% to challenger),
   shadow scoring of the challenger on champion traffic, rule-based
   fallback if the artifact is missing, request IDs, structured JSON logs.
6. **Monitoring** — monthly per-feature PSI/KS vs the training reference,
   prediction drift, delayed-label AUC, alert rules (PSI ≥ 0.20,
   AUC drop ≥ 0.05).
7. **Retraining loop** — alerts trigger retraining on the recent labelled
   window (respecting the label delay), validation on the most recent
   labelled month, promotion only through gates, 2-month cooldown.
8. **CI/CD + infra** — GitHub Actions CI (lint, generate data, train-smoke,
   tests, Docker build), CD example workflow, Dockerfile, docker-compose
   (API + worker + Postgres stand-in), Makefile, pre-commit, Kubernetes
   deployment/service/HPA and Terraform skeleton (examples, not applied).

![Champion/challenger](reports/figures/champion_challenger.png)

![Monitoring dashboard](reports/figures/monitoring_dashboard.png)

![Promotion gates](reports/figures/promotion_gates.png)

![Latency under load](reports/figures/latency_load.png)

## Quick start

```bash
pip install -r requirements-dev.txt
python scripts/generate_data.py     # synthetic data + manifest + sample
python scripts/train.py             # full lifecycle -> eval/, models/
python scripts/lifecycle_demo.py    # narrated smaller demo
python scripts/monitor.py           # monthly drift/AUC table
python scripts/load_test.py         # latency/throughput + batch sizes
python -m pytest tests -q           # 48 tests
uvicorn api.main:app --port 8000    # serving API
streamlit run app/streamlit_app.py  # ops dashboard
```

Predict (local demo key; override with `MLOPS_API_KEY`):

```bash
curl -X POST localhost:8000/predict -H 'X-API-Key: demo-key' \
  -H 'Content-Type: application/json' -d '{
  "customer_id": "c-123", "tenure_months": 8, "monthly_spend": 74.0,
  "usage_hours": 12.0, "support_tickets": 3, "late_payments": 1,
  "price_increase_pct": 4.0, "discount_pct": 0, "days_since_login": 21,
  "feature_adoption": 0.3, "contract_type": "month_to_month",
  "region": "south"}'
```

## Runbook

**Deploy a new model version**
1. Train/register a challenger (`scripts/train.py` or the pipeline API);
   it lands in `development`, then move to `staging`.
2. Check gate results in `models/registry.json` — never bypass gates.
3. Promote through `ModelRegistry.promote()` (audited); the previous
   production version is archived automatically.
4. Ship the new `models/model.joblib` bundle with the container image;
   verify `/health`, `/model/info` and `/metrics` after rollout.
5. Watch canary/shadow diffs and the first monitoring snapshot before
   raising canary traffic.

**Roll back**
1. `ModelRegistry.rollback()` restores the most recently archived version.
2. Redeploy the previous bundle/image tag; confirm `/model/info` shows the
   restored version.
3. Record the reason in the registry event detail; open an incident note.

**Incident: drift alert fires**
1. Check which feature alerted (`scripts/monitor.py`) and whether AUC
   (delayed labels) also dropped — drift alone may be benign.
2. If AUC dropped ≥ 0.05, let the retraining loop run; verify the
   challenger beats the champion on the most recent labelled month.
3. If gates reject the challenger, do **not** force promotion: inspect
   data quality and label delay first, then widen the training window.
4. If serving errors spike, the rule-based fallback keeps `/predict`
   answering; check `mlops_counter_total{name="fallback_predictions"}`.

**On-call checks**: `/health` and `/ready` green; p95 latency < 50 ms in
`/metrics`; auth-failure and rate-limit counters not spiking; monthly
monitoring snapshot produced; registry has exactly one production version.

## Repository layout

```
src/mlops_capstone/  config, data, validation, features, drift, training,
                     registry, serving, monitoring, pipeline
api/  app/           FastAPI service, Streamlit ops dashboard
scripts/             generate_data, train, lifecycle_demo, monitor, load_test
infra/               k8s.yaml, terraform/main.tf (examples, not applied)
models/              model.joblib bundle, registry.json, model_card.json
eval/                results.json / results.csv from the lifecycle run
reports/             REPORT.md, PDF report, 7 figures (PNG+SVG)
tests/               48 tests: data, drift (hand-checked PSI/KS), registry
                     gates/rollback, serving canary/shadow/auth/rate-limit,
                     full lifecycle
```

## Limitations

Synthetic data with scheduled drift makes detection cleaner than reality;
file-backed stores are single-node; load numbers are in-process on shared
CPU; prediction-drift PSI remains high after retraining because the
reference is the original champion — the retrained model's higher mean
prediction is correct calibration for the new regime, which is why alerts
combine drift with delayed-label AUC. Full detail in
[reports/REPORT.md](reports/REPORT.md).

## Interview summary

*"I built the full production lifecycle around a churn model: validated
data pipeline and feature store with offline/online parity, experiment
tracking, a model registry with promotion gates including fairness and
latency, canary/shadow serving with auth and rate limiting, PSI/KS drift
monitoring with delayed-label performance tracking, and a retraining loop
that detected concept drift, promoted retrained models through gates,
rejected a shuffled-label model, and demonstrated rollback."*
