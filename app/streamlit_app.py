"""Streamlit ops dashboard (compile-checked; run: streamlit run app/streamlit_app.py)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="MLOps Capstone — Ops Dashboard", layout="wide")
st.title("Production MLOps Capstone — churn scoring operations")
st.caption("Synthetic data, local simulation. Drift, registry and serving state "
           "from the last lifecycle run.")

results_path = ROOT / "eval" / "results.json"
if results_path.exists():
    results = json.loads(results_path.read_text())
    final = results["final_comparison"]
    col1, col2, col3 = st.columns(3)
    col1.metric("Production version", f"v{final['final_version']}")
    col2.metric("Final AUC (months 10-11)", final["final_production"]["auc"])
    col3.metric("Original champion AUC", final["original_champion"]["auc"])
    st.subheader("Monthly drift (max PSI) and AUC")
    months = results["monthly_monitoring"]
    st.line_chart({"max_psi": [m["max_psi"] for m in months],
                   "auc": [m["auc"] for m in months]})
    st.subheader("Retraining events")
    st.json(results["retrain_events"])
    st.subheader("Registry")
    st.json(results["registry"]["versions"])
else:
    st.warning("Run `python scripts/train.py` first to generate eval/results.json.")
