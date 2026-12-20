# Project 10 — Production MLOps Capstone: Technical Report

End-to-end production ML lifecycle for a churn-scoring service, simulated locally on **synthetic** monthly data (36,000 rows, 12 months). Kubernetes/Terraform files are example manifests, not applied anywhere. No cloud account or API key is required.

## What was built

- **Data pipeline**: synthetic monthly snapshots with covariate drift (month 7+), concept drift (month 8+), one-month delayed labels, schema/data-quality validation, content-hashed dataset manifest, feature store with offline/online parity (max diff 0.0) and point-in-time lookup.
- **Training + tracking**: reproducible seeded training, append-only experiment tracker (params/metrics/dataset hash per run).
- **Model registry**: development/staging/production/archived stages, promotion gates (min AUC, slice-fairness gap, p95 latency, data quality, gain vs champion), champion/challenger, rollback.
- **Serving**: FastAPI with API-key auth, rate limiting, response cache, deterministic-hash canary routing, shadow scoring, rule-based fallback, request IDs, structured logs, Prometheus /metrics, /health and /ready.
- **Monitoring**: per-feature PSI/KS, prediction drift, delayed-label AUC, alert rules, retraining trigger with cooldown.
- **CI/CD + infra**: GitHub Actions CI (lint, data, train-smoke, tests, Docker build), CD example workflow, Dockerfile, docker-compose, Makefile, pre-commit, k8s + Terraform examples.

## Initial champion vs challenger (validation month 6)

| Model | AUC | PR-AUC | Log loss | Slice AUC gap | p95 latency |
|---|---|---|---|---|---|
| Logistic regression (champion) | 0.7462 | 0.2805 | 0.3081 | 0.0690 | 0.53 ms |
| Gradient boosting (challenger) | 0.7379 | 0.2712 | 0.3113 | 0.0649 | 0.42 ms |

Serving simulation on 600 month-6 requests: canary routed 50 (10% configured), shadow-scored 550, mean |champion-challenger| = 0.0186.

## Monthly monitoring, drift and retraining

| Month | Production | Max PSI | Worst feature | AUC | Original champion AUC | Alerts |
|---|---|---|---|---|---|---|
| 6 | v1 | 0.005 | days_since_login | 0.7462 | 0.7462 | — |
| 7 | v1 | 0.069 | price_increase_pct | 0.7341 | 0.7341 | — |
| 8 | v1 | 0.261 | price_increase_pct | 0.6627 | 0.6627 | feature_drift_psi:price_increase_pct=0.261>=0.2; auc_drop:0.084>=0.05 |
| 9 | v3 | 0.560 | price_increase_pct | 0.6813 | 0.6809 | feature_drift_psi:price_increase_pct=0.560>=0.2; prediction_drift_psi=0.321; auc_drop:0.054>=0.05 |
| 10 | v3 | 0.545 | price_increase_pct | 0.6725 | 0.6707 | feature_drift_psi:price_increase_pct=0.545>=0.2; prediction_drift_psi=0.353; auc_drop:0.063>=0.05 |
| 11 | v4 | 0.574 | price_increase_pct | 0.6909 | 0.6715 | feature_drift_psi:price_increase_pct=0.574>=0.2; prediction_drift_psi=0.776 |

Retraining events:

- Month 8 trigger → v3 trained on months [2, 3, 4, 5, 6], validated on month 7: challenger AUC 0.7351 vs champion 0.7341 → **promoted**
- Month 10 trigger → v4 trained on months [4, 5, 6, 7, 8], validated on month 9: challenger AUC 0.6906 vs champion 0.6813 → **promoted**

Bad-model demo: shuffled-label model v5 (AUC 0.5043) → **rejected: v5 rejected by gates: ['min_auc', 'vs_champion_auc_gain']**. Rollback drill restored v3 from v4, then re-promoted v4.

## Final comparison (months 10-11)

| Model | AUC | PR-AUC | Log loss | Mean prediction | Churn rate |
|---|---|---|---|---|---|
| Original champion (never retrained) | 0.6712 | 0.4629 | 0.6180 | 0.1899 | 0.2950 |
| Final production v4 | 0.6895 | 0.4798 | 0.5773 | 0.2270 | 0.2950 |

## Load test (in-process, includes shadow scoring)

| Concurrency | Requests | p50 ms | p95 ms | p99 ms | Throughput req/s |
|---|---|---|---|---|---|
| 1 | 64 | 0.92 | 1.14 | 1.51 | 1110.8 |
| 4 | 64 | 1.13 | 1.52 | 1.83 | 849.3 |
| 8 | 128 | 1.12 | 1.67 | 2.79 | 853.0 |
| 16 | 256 | 0.94 | 1.31 | 1.68 | 993.0 |

## Honest limitations

- Synthetic data with a documented generative process; drift is injected on a known schedule, so detection looks cleaner than in production where drift is gradual and labels are messier.
- Registry/tracking/feature store are file-backed local implementations of the concepts (MLflow/SageMaker/Feast equivalents), not distributed systems; no real traffic, no real cloud deployment.
- Kubernetes and Terraform files are examples that were never applied.
- Load numbers are in-process on shared CPU, not network benchmarks.
- Prediction-drift PSI stays high after retraining because the reference distribution is the original champion on training data; the retrained model's higher mean prediction is correct calibration for the new regime, which is why alerts combine drift with AUC.

## Interview summary

"I built the full production lifecycle around a churn model: validated data pipeline and feature store with offline/online parity, experiment tracking, a model registry with promotion gates including fairness and latency, canary/shadow serving with auth and rate limiting, PSI/KS drift monitoring with delayed-label performance tracking, and a retraining loop that detected concept drift, promoted retrained models through gates, rejected a shuffled-label model, and demonstrated rollback."
