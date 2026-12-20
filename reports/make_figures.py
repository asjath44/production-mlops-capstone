"""Generate all report figures (PNG+SVG) from eval/results.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, RED, GREY = "#2563eb", "#f59e0b", "#16a34a", "#dc2626", "#6b7280"


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def architecture():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
    boxes = [
        (0.2, 3.4, 2.0, 1.2, "Monthly data\n(synthetic, drift)", BLUE),
        (2.6, 3.4, 2.0, 1.2, "Validation +\nfeature store", BLUE),
        (5.0, 3.4, 2.0, 1.2, "Training +\nexperiment tracking", GREEN),
        (7.4, 3.4, 2.0, 1.2, "Model registry\n+ promotion gates", GREEN),
        (7.4, 1.2, 2.0, 1.2, "Serving API\ncanary / shadow", ORANGE),
        (5.0, 1.2, 2.0, 1.2, "Monitoring\nPSI / KS / AUC", RED),
        (2.6, 1.2, 2.0, 1.2, "Retraining trigger\n+ rollback", RED),
        (0.2, 1.2, 2.0, 1.2, "CI/CD + Docker\nk8s / Terraform*", GREY),
    ]
    for x, y, w, h, label, colour in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                                    facecolor=colour, alpha=0.16,
                                    edgecolor=colour, linewidth=1.6))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10)
    arrows = [((2.2, 4.0), (2.6, 4.0)), ((4.6, 4.0), (5.0, 4.0)),
              ((7.0, 4.0), (7.4, 4.0)), ((8.4, 3.4), (8.4, 2.4)),
              ((7.4, 1.8), (7.0, 1.8)), ((5.0, 1.8), (4.6, 1.8)),
              ((3.6, 2.4), (5.6, 3.4)), ((1.2, 2.4), (1.2, 3.4))]
    for (x1, y1), (x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#374151", lw=1.5))
    ax.set_title("Production MLOps lifecycle (local simulation, synthetic data)\n"
                 "* k8s/Terraform are example manifests, not applied", fontsize=12)
    save(fig, "architecture")


def main():
    results = json.loads((ROOT / "eval" / "results.json").read_text())
    months = results["monthly_monitoring"]
    m = [s["month"] for s in months]
    architecture()

    # Drift PSI over time (top features)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for feature in ["price_increase_pct", "usage_hours", "support_tickets",
                    "days_since_login"]:
        ax.plot(m, [s["per_feature_psi"][feature] for s in months],
                marker="o", label=feature)
    ax.axhline(0.10, color=ORANGE, ls="--", label="warn 0.10")
    ax.axhline(0.20, color=RED, ls="--", label="alert 0.20")
    ax.axvline(7.5, color=GREY, ls=":")
    ax.text(7.55, ax.get_ylim()[1] * 0.92, "concept\ndrift", color=GREY)
    ax.set_xlabel("Month"); ax.set_ylabel("PSI vs training reference")
    ax.set_title("Feature drift over time (PSI)"); ax.legend(fontsize=8)
    save(fig, "drift_psi")

    # Performance decay + retrain recovery
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(m, [s["original_champion_auc"] for s in months], marker="o",
            color=RED, label="Original champion (never retrained)")
    ax.plot(m, [s["auc"] for s in months], marker="s", color=GREEN,
            label="Production (with retraining loop)")
    for event in results["retrain_events"]:
        if event["outcome"] == "promoted":
            ax.axvline(event["trigger_month"] + 0.5, color=BLUE, ls=":")
            ax.text(event["trigger_month"] + 0.55, 0.655,
                    f"v{event['version']} promoted", color=BLUE, fontsize=8)
    ax.set_xlabel("Month"); ax.set_ylabel("AUC (delayed labels)")
    ax.set_title("Performance decay under drift and recovery after retraining")
    ax.legend(fontsize=8)
    save(fig, "performance_decay")

    # Champion vs challenger (initial + final)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    init = results["initial_candidates"]
    final = results["final_comparison"]
    labels = ["Champion\nlogistic (val m6)", "Challenger\nGBM (val m6)",
              "Original champion\n(months 10-11)", "Final production\n(months 10-11)"]
    values = [init["logistic"]["metrics"]["auc"],
              init["gradient_boosting"]["metrics"]["auc"],
              final["original_champion"]["auc"],
              final["final_production"]["auc"]]
    bars = ax.bar(labels, values, color=[BLUE, GREY, RED, GREEN])
    ax.set_ylim(0.6, 0.78); ax.set_ylabel("AUC")
    ax.set_title("Champion / challenger and final production comparison")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}",
                ha="center")
    save(fig, "champion_challenger")

    # Latency under load
    load = results["load_benchmark"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = [r["concurrency"] for r in load]
    for key, colour in [("p50_ms", GREEN), ("p95_ms", ORANGE), ("p99_ms", RED)]:
        ax.plot(x, [r[key] for r in load], marker="o", color=colour, label=key)
    ax.set_xlabel("Concurrency (threads)"); ax.set_ylabel("Latency (ms)")
    ax.set_title("Serving latency under load (in-process, incl. shadow scoring)")
    ax2 = ax.twinx()
    ax2.bar(x, [r["throughput_rps"] for r in load], width=1.6, alpha=0.18,
            color=BLUE)
    ax2.set_ylabel("Throughput (req/s)")
    ax.legend(fontsize=8)
    save(fig, "latency_load")

    # Promotion gates for the rejected bad model + final retrain
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bad = results["bad_model_demo"]
    gate_names = list(bad["gates"].keys())
    passed = [1 if bad["gates"][g]["passed"] else 0 for g in gate_names]
    colours = [GREEN if p else RED for p in passed]
    ax.barh(gate_names, [1] * len(gate_names), color=colours, alpha=0.75)
    for i, g in enumerate(gate_names):
        gate = bad["gates"][g]
        ax.text(0.02, i, f"{'PASS' if gate['passed'] else 'FAIL'}  "
                f"value={gate['value']}  threshold={gate['threshold']}",
                va="center", fontsize=9)
    ax.set_xlim(0, 1); ax.set_xticks([])
    ax.set_title(f"Promotion gates: shuffled-label model v{bad['version']} "
                 f"(AUC {bad['metrics']['auc']:.3f}) — rejected")
    save(fig, "promotion_gates")

    # Monitoring dashboard: churn rate, mean prediction, alerts
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(m, [s["churn_rate"] for s in months], marker="o", color=RED,
            label="Actual churn rate")
    ax.plot(m, [s["mean_prediction"] for s in months], marker="s", color=BLUE,
            label="Mean predicted probability")
    for s in months:
        if s["alerts"]:
            ax.axvspan(s["month"] - 0.4, s["month"] + 0.4, color=RED, alpha=0.07)
    ax.set_xlabel("Month"); ax.set_ylabel("Rate")
    ax.set_title("Monitoring: calibration drift (red bands = alert months)")
    ax.legend(fontsize=8)
    save(fig, "monitoring_dashboard")


if __name__ == "__main__":
    main()
