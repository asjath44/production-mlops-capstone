"""Build reports/REPORT.md, the PDF report and models/model_card.json
from eval/results.json. Run after scripts/train.py and make_figures.py."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"


def build_markdown(r: dict) -> str:
    init, final = r["initial_candidates"], r["final_comparison"]
    months = r["monthly_monitoring"]
    lines = [
        "# Project 10 — Production MLOps Capstone: Technical Report",
        "",
        "End-to-end production ML lifecycle for a churn-scoring service, "
        "simulated locally on **synthetic** monthly data (36,000 rows, "
        "12 months). Kubernetes/Terraform files are example manifests, "
        "not applied anywhere. No cloud account or API key is required.",
        "",
        "## What was built",
        "",
        "- **Data pipeline**: synthetic monthly snapshots with covariate drift "
        "(month 7+), concept drift (month 8+), one-month delayed labels, "
        "schema/data-quality validation, content-hashed dataset manifest, "
        "feature store with offline/online parity (max diff "
        f"{r['feature_parity']['max_abs_diff']}) and point-in-time lookup.",
        "- **Training + tracking**: reproducible seeded training, append-only "
        "experiment tracker (params/metrics/dataset hash per run).",
        "- **Model registry**: development/staging/production/archived stages, "
        "promotion gates (min AUC, slice-fairness gap, p95 latency, data "
        "quality, gain vs champion), champion/challenger, rollback.",
        "- **Serving**: FastAPI with API-key auth, rate limiting, response "
        "cache, deterministic-hash canary routing, shadow scoring, "
        "rule-based fallback, request IDs, structured logs, Prometheus "
        "/metrics, /health and /ready.",
        "- **Monitoring**: per-feature PSI/KS, prediction drift, delayed-label "
        "AUC, alert rules, retraining trigger with cooldown.",
        "- **CI/CD + infra**: GitHub Actions CI (lint, data, train-smoke, "
        "tests, Docker build), CD example workflow, Dockerfile, "
        "docker-compose, Makefile, pre-commit, k8s + Terraform examples.",
        "",
        "## Initial champion vs challenger (validation month 6)",
        "",
        "| Model | AUC | PR-AUC | Log loss | Slice AUC gap | p95 latency |",
        "|---|---|---|---|---|---|",
    ]
    for name, key in [("Logistic regression (champion)", "logistic"),
                      ("Gradient boosting (challenger)", "gradient_boosting")]:
        c = init[key]
        lines.append(f"| {name} | {c['metrics']['auc']:.4f} | "
                     f"{c['metrics']['pr_auc']:.4f} | {c['metrics']['log_loss']:.4f} | "
                     f"{c['metrics']['slice_auc_gap']:.4f} | {c['latency']['p95_ms']:.2f} ms |")
    sim = r["serving_simulation"]
    lines += [
        "",
        f"Serving simulation on 600 month-6 requests: canary routed "
        f"{sim['canary_routed']} ({sim['canary_pct_configured']:.0f}% configured), "
        f"shadow-scored {sim['shadow_scored']}, mean |champion-challenger| "
        f"= {sim['shadow_mean_abs_diff']}.",
        "",
        "## Monthly monitoring, drift and retraining",
        "",
        "| Month | Production | Max PSI | Worst feature | AUC | Original champion AUC | Alerts |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in months:
        lines.append(f"| {s['month']} | v{s['production_version']} | "
                     f"{s['max_psi']:.3f} | {s['worst_feature']} | {s['auc']:.4f} | "
                     f"{s['original_champion_auc']:.4f} | "
                     f"{'; '.join(s['alerts']) or '—'} |")
    lines += ["", "Retraining events:", ""]
    for e in r["retrain_events"]:
        lines.append(f"- Month {e['trigger_month']} trigger → v{e['version']} "
                     f"trained on months {e['train_months']}, validated on month "
                     f"{e['validation_month']}: challenger AUC "
                     f"{e['challenger_auc']:.4f} vs champion "
                     f"{e['champion_auc_same_month']:.4f} → **{e['outcome']}**")
    bad = r["bad_model_demo"]
    lines += [
        "",
        f"Bad-model demo: shuffled-label model v{bad['version']} "
        f"(AUC {bad['metrics']['auc']:.4f}) → **{bad['outcome']}**. "
        f"Rollback drill restored v{r['rollback_drill']['rolled_back_to']} "
        f"from v{r['rollback_drill']['from']}, then re-promoted "
        f"v{r['rollback_drill']['from']}.",
        "",
        "## Final comparison (months 10-11)",
        "",
        "| Model | AUC | PR-AUC | Log loss | Mean prediction | Churn rate |",
        "|---|---|---|---|---|---|",
    ]
    for name, key in [("Original champion (never retrained)", "original_champion"),
                      (f"Final production v{final['final_version']}", "final_production")]:
        mtr = final[key]
        lines.append(f"| {name} | {mtr['auc']:.4f} | {mtr['pr_auc']:.4f} | "
                     f"{mtr['log_loss']:.4f} | {mtr['mean_prediction']:.4f} | "
                     f"{mtr['churn_rate']:.4f} |")
    lines += ["", "## Load test (in-process, includes shadow scoring)", "",
              "| Concurrency | Requests | p50 ms | p95 ms | p99 ms | Throughput req/s |",
              "|---|---|---|---|---|---|"]
    for row in r["load_benchmark"]:
        lines.append(f"| {row['concurrency']} | {row['requests']} | {row['p50_ms']} | "
                     f"{row['p95_ms']} | {row['p99_ms']} | {row['throughput_rps']} |")
    lines += [
        "",
        "## Honest limitations",
        "",
        "- Synthetic data with a documented generative process; drift is "
        "injected on a known schedule, so detection looks cleaner than in "
        "production where drift is gradual and labels are messier.",
        "- Registry/tracking/feature store are file-backed local "
        "implementations of the concepts (MLflow/SageMaker/Feast equivalents), "
        "not distributed systems; no real traffic, no real cloud deployment.",
        "- Kubernetes and Terraform files are examples that were never applied.",
        "- Load numbers are in-process on shared CPU, not network benchmarks.",
        "- Prediction-drift PSI stays high after retraining because the "
        "reference distribution is the original champion on training data; "
        "the retrained model's higher mean prediction is correct calibration "
        "for the new regime, which is why alerts combine drift with AUC.",
        "",
        "## Interview summary",
        "",
        "\"I built the full production lifecycle around a churn model: "
        "validated data pipeline and feature store with offline/online "
        "parity, experiment tracking, a model registry with promotion gates "
        "including fairness and latency, canary/shadow serving with auth and "
        "rate limiting, PSI/KS drift monitoring with delayed-label "
        "performance tracking, and a retraining loop that detected concept "
        "drift, promoted retrained models through gates, rejected a "
        "shuffled-label model, and demonstrated rollback.\"",
        "",
    ]
    return "\n".join(lines)


def build_pdf(r: dict, markdown: str) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    out = ROOT / "reports" / "Project_10_MLOps_Capstone_Report.pdf"
    styles = getSampleStyleSheet()
    story = [Paragraph("Project 10 — Production MLOps Capstone", styles["Title"]),
             Paragraph("Churn scoring lifecycle: drift, registry, canary/shadow "
                       "serving, monitoring, retraining, rollback. Synthetic "
                       "data, local simulation; k8s/Terraform are examples, "
                       "not applied.", styles["Normal"]), Spacer(1, 12)]
    for name, caption in [
            ("architecture", "Lifecycle architecture"),
            ("drift_psi", "Feature drift (PSI) over time"),
            ("performance_decay", "AUC decay and retraining recovery"),
            ("champion_challenger", "Champion/challenger comparison"),
            ("monitoring_dashboard", "Calibration drift monitoring"),
            ("promotion_gates", "Promotion gates rejecting a bad model"),
            ("latency_load", "Serving latency under load")]:
        path = FIG / f"{name}.png"
        if path.exists():
            story += [Paragraph(caption, styles["Heading2"]),
                      Image(str(path), width=16 * cm, height=9 * cm),
                      Spacer(1, 10)]
    story.append(PageBreak())
    story.append(Paragraph("Monthly monitoring", styles["Heading2"]))
    data = [["Month", "Prod", "Max PSI", "AUC", "Orig AUC", "Alerts"]]
    for s in r["monthly_monitoring"]:
        data.append([s["month"], f"v{s['production_version']}",
                     f"{s['max_psi']:.3f}", f"{s['auc']:.4f}",
                     f"{s['original_champion_auc']:.4f}", len(s["alerts"])])
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563eb")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    story += [table, Spacer(1, 12)]
    for line in markdown.splitlines():
        if line.startswith("## "):
            story.append(Paragraph(line[3:], styles["Heading2"]))
        elif line.startswith("- ") or (line and not line.startswith(("#", "|"))):
            text = line.lstrip("- ").replace("**", "").replace("`", "")
            story.append(Paragraph(text, styles["Normal"]))
            story.append(Spacer(1, 4))
    SimpleDocTemplate(str(out), pagesize=A4).build(story)
    return out


def main():
    results = json.loads((ROOT / "eval" / "results.json").read_text())
    markdown = build_markdown(results)
    (ROOT / "reports" / "REPORT.md").write_text(markdown)
    pdf = build_pdf(results, markdown)
    final = results["final_comparison"]
    card = {
        "model_name": "churn-scoring-production",
        "production_version": final["final_version"],
        "algorithm": "Logistic regression (retrained on recent months); "
                     "gradient-boosting challenger for canary/shadow",
        "training_data": "Synthetic monthly churn snapshots, 36,000 rows, "
                         "months 0-11, covariate drift month 7+, concept "
                         "drift month 8+, labels delayed one month",
        "dataset_sha256": results["dataset"]["sha256"],
        "metrics_months_10_11": final["final_production"],
        "original_champion_metrics_months_10_11": final["original_champion"],
        "promotion_gates": ["min AUC 0.68", "region slice AUC gap <= 0.12",
                            "p95 latency <= 50 ms", "data quality passed",
                            "AUC gain vs champion >= -0.005"],
        "intended_use": "Portfolio demonstration of a production MLOps "
                        "lifecycle; not for real customer decisions",
        "limitations": "Synthetic data, injected drift, file-backed "
                       "registry/tracking, local simulation only",
        "synthetic": True,
    }
    (ROOT / "models" / "model_card.json").write_text(json.dumps(card, indent=2))
    print("wrote REPORT.md,", pdf.name, "and models/model_card.json")


if __name__ == "__main__":
    main()
