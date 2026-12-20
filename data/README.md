# Data card — synthetic churn snapshots

**Synthetic data, generated locally. No real customers.**

- 36,000 rows: 12 monthly snapshots (months 0–11) × 3,000 customers.
- Features: tenure, monthly spend, usage hours, support tickets, late
  payments, price increase %, discount %, days since login, feature
  adoption, contract type, region. Target: `churned` (overall rate 17.6%).
- **Covariate drift** from month 7: usage drops, support tickets and prices
  rise (competitor launch + price increase story).
- **Concept drift** from month 8: price sensitivity roughly doubles;
  protective effects of tenure, usage and tickets weaken — so a model
  trained on months 0–5 decays even with perfect feature measurement.
- **Delayed labels**: month *m* labels are usable from month *m+1*
  (`label_available_month`), and the retraining loop respects that.
- Churn rate rises from ~12% (months 0–6) to ~30% (months 9–11).
- `sample_customers.csv` contains 25 rows per month (300 rows) for
  inspection; the full dataset is regenerated deterministically by
  `scripts/generate_data.py` (seed 42) into `storage/` (gitignored) with a
  SHA-256 manifest for dataset versioning.
- Region is used as the fairness/slice dimension for promotion gates.
