"""Run the full lifecycle and write eval/results.{json,csv} + model bundle.
Usage: python scripts/train.py [n_per_month]   (small value = CI smoke run)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlops_capstone.pipeline import run_lifecycle, write_eval_files

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    results = run_lifecycle(n_per_month=n, verbose=True)
    write_eval_files(results, Path(__file__).resolve().parents[1] / "eval")
    final = results["final_comparison"]
    print(f"production v{final['final_version']} AUC={final['final_production']['auc']:.4f} "
          f"vs original champion {final['original_champion']['auc']:.4f} (months 10-11)")
