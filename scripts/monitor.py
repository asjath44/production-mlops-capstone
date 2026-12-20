"""Print the monthly monitoring table from the last lifecycle run."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "eval" / "results.json"
    results = json.loads(path.read_text())
    print(f"{'month':>5} {'prod':>5} {'maxPSI':>7} {'worst':>18} {'AUC':>7} {'origAUC':>8}  alerts")
    for s in results["monthly_monitoring"]:
        print(f"{s['month']:>5} v{s['production_version']:<4} {s['max_psi']:>7.3f} "
              f"{s['worst_feature']:>18} {s['auc']:>7.4f} {s['original_champion_auc']:>8.4f}  "
              f"{'; '.join(s['alerts']) or '-'}")
