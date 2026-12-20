"""Load test the serving layer at several concurrencies + batch sizes."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib

from mlops_capstone.config import CONFIG, Config
from mlops_capstone.data import generate_dataset
from mlops_capstone.pipeline import load_benchmark
from mlops_capstone.serving import PredictionService

if __name__ == "__main__":
    bundle = joblib.load(CONFIG.models_dir / "model.joblib")
    # Load testing uses a raised rate limit (production default is 600/min)
    service = PredictionService(
        champion=bundle["production_model"], challenger=bundle.get("challenger_model"),
        champion_version=f"v{bundle['production_version']}",
        challenger_version=f"v{bundle.get('challenger_version', 'none')}",
        cfg=Config(rate_limit_per_minute=100_000))
    df = generate_dataset(n_per_month=400)
    records = df[df["month"] == 11].head(300).to_dict("records")
    for i, r in enumerate(records):
        r["customer_id"] = f"load-{i}"
    print("online (single-record) load:")
    for row in load_benchmark(service, records):
        print(f"  concurrency={row['concurrency']:>2} p50={row['p50_ms']}ms "
              f"p95={row['p95_ms']}ms p99={row['p99_ms']}ms {row['throughput_rps']} req/s")
    for size in (10, 100, 300):
        service.cache.clear()
        start = time.perf_counter()
        service.predict_batch(records[:size], CONFIG.api_key)
        elapsed = (time.perf_counter() - start) * 1000
        print(f"batch size={size:>3}: {elapsed:.1f}ms total, {elapsed/size:.2f}ms/record")
