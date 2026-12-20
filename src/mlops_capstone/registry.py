"""Model registry: stages, promotion gates, champion/challenger, rollback.

File-backed (registry.json + artifacts/v<n>.joblib) so the whole lifecycle
runs locally and is inspectable — the same concepts as MLflow Model Registry
or SageMaker Model Registry, without the cloud bill.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib

from .config import CONFIG, Config

STAGES = ("development", "staging", "production", "archived")


class PromotionRejected(RuntimeError):
    pass


def check_gates(metrics: dict, latency: dict, data_report: dict,
                champion_metrics: dict | None, cfg: Config = CONFIG) -> dict:
    """All gates must pass. Returns per-gate detail for the audit trail."""
    gates = {
        "min_auc": {"value": metrics["auc"], "threshold": cfg.min_auc,
                    "passed": metrics["auc"] >= cfg.min_auc},
        "slice_fairness": {"value": metrics.get("slice_auc_gap", 0.0),
                           "threshold": cfg.max_slice_auc_gap,
                           "passed": metrics.get("slice_auc_gap", 0.0) <= cfg.max_slice_auc_gap},
        "p95_latency_ms": {"value": latency["p95_ms"],
                           "threshold": cfg.max_p95_latency_ms,
                           "passed": latency["p95_ms"] <= cfg.max_p95_latency_ms},
        "data_quality": {"value": data_report["passed"], "threshold": True,
                         "passed": bool(data_report["passed"])},
    }
    if champion_metrics is not None:
        gain = round(metrics["auc"] - champion_metrics["auc"], 4)
        gates["vs_champion_auc_gain"] = {
            "value": gain, "threshold": cfg.min_auc_gain_vs_champion,
            "passed": gain >= cfg.min_auc_gain_vs_champion}
    return {"passed": all(g["passed"] for g in gates.values()), "gates": gates}


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.artifacts = self.root / "artifacts"
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "registry.json"
        self.index: dict = (json.loads(self.index_path.read_text())
                            if self.index_path.exists()
                            else {"versions": [], "events": []})

    def _save(self) -> None:
        self.index_path.write_text(json.dumps(self.index, indent=2, default=str))

    def _event(self, event: str, version: int, detail: str = "") -> None:
        self.index["events"].append(
            {"event": event, "version": version, "detail": detail})

    def register(self, model, name: str, metrics: dict, params: dict,
                 dataset_hash: str) -> int:
        version = len(self.index["versions"]) + 1
        artifact = self.artifacts / f"v{version}.joblib"
        joblib.dump(model, artifact, compress=3)
        self.index["versions"].append({
            "version": version, "name": name, "stage": "development",
            "metrics": metrics, "params": params,
            "dataset_sha256": dataset_hash, "artifact": str(artifact.name),
        })
        self._event("registered", version, name)
        self._save()
        return version

    def get(self, version: int) -> dict:
        for v in self.index["versions"]:
            if v["version"] == version:
                return v
        raise KeyError(f"model version {version} not found")

    def by_stage(self, stage: str) -> dict | None:
        found = [v for v in self.index["versions"] if v["stage"] == stage]
        return found[-1] if found else None

    def load(self, version: int):
        return joblib.load(self.artifacts / self.get(version)["artifact"])

    def transition(self, version: int, stage: str, detail: str = "") -> dict:
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage}")
        if stage == "production":  # exactly one production version
            current = self.by_stage("production")
            if current and current["version"] != version:
                current["stage"] = "archived"
                self._event("archived", current["version"],
                            f"superseded by v{version}")
        entry = self.get(version)
        entry["stage"] = stage
        self._event(f"to_{stage}", version, detail)
        self._save()
        return entry

    def promote(self, version: int, gate_result: dict) -> dict:
        """Promote to production only if every gate passed (audited either way)."""
        self.get(version)["gate_result"] = gate_result
        if not gate_result["passed"]:
            failed = [g for g, v in gate_result["gates"].items() if not v["passed"]]
            self._event("promotion_rejected", version, f"failed gates: {failed}")
            self._save()
            raise PromotionRejected(f"v{version} rejected by gates: {failed}")
        return self.transition(version, "production", "all gates passed")

    def rollback(self) -> dict:
        """Restore the most recently archived version to production."""
        archived = [v for v in self.index["versions"] if v["stage"] == "archived"]
        if not archived:
            raise PromotionRejected("no archived version to roll back to")
        current = self.by_stage("production")
        target = archived[-1]
        if current:
            current["stage"] = "staging"
            self._event("rolled_back_from", current["version"],
                        f"restoring v{target['version']}")
        target["stage"] = "production"
        self._event("rollback", target["version"], "manual rollback")
        self._save()
        return target
