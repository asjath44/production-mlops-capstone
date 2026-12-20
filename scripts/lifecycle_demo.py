"""Narrated demo of the full lifecycle (train->promote->serve->drift->
retrain->reject bad model->rollback). Uses a smaller dataset for speed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlops_capstone.pipeline import run_lifecycle

if __name__ == "__main__":
    results = run_lifecycle(n_per_month=1200, verbose=True, export_bundle=False)
    print("\n=== Lifecycle summary ===")
    for event in results["retrain_events"]:
        print(f"month {event['trigger_month']}: retrain v{event['version']} "
              f"-> {event['outcome']} (challenger AUC {event['challenger_auc']:.4f} "
              f"vs champion {event['champion_auc_same_month']:.4f})")
    print("bad model:", results["bad_model_demo"]["outcome"])
    print("rollback drill:", results["rollback_drill"])
    final = results["final_comparison"]
    print(f"final production v{final['final_version']} AUC {final['final_production']['auc']:.4f} "
          f"vs original {final['original_champion']['auc']:.4f}")
