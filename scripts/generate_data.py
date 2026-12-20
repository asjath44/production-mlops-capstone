"""Generate synthetic monthly churn data + manifest + sample CSV."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlops_capstone.config import CONFIG
from mlops_capstone.data import generate_dataset, save_dataset
from mlops_capstone.validation import assert_valid

if __name__ == "__main__":
    df = generate_dataset()
    assert_valid(df)
    manifest = save_dataset(df, CONFIG.storage_dir / "customers.csv")
    sample = df.groupby("month").head(25)
    sample.to_csv(Path(__file__).resolve().parents[1] / "data" / "sample_customers.csv", index=False)
    print(f"{manifest['rows']} rows, months {manifest['months']}, "
          f"churn {manifest['churn_rate']:.3f}, sha256 {manifest['sha256'][:16]}...")
