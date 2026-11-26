"""Versioned local model store with a controlled promotion gate.

Layout:
    model_store/
        registry.json              champion pointer + status of every version
        versions/v0001/model.joblib  model bundle (calibrated model + base model + metadata)
        versions/v0001/metadata.json human-readable metadata (also inside the bundle)

Life cycle of a version:
    candidate  -> just trained, not yet assessed
    approved   -> passed the acceptance gate (absolute thresholds + champion comparison)
    rejected   -> failed the gate; kept for audit, can never be promoted
    champion   -> the approved version currently served by the API (exactly one)
    retired    -> a former champion

The API serves from this store rather than from MLflow, so serving does not depend
on a tracking server being available. MLflow mirrors every version (see tracking.py).
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from networksecurity.utils.main_utils.utils import load_object, save_object

STATUSES = ("candidate", "approved", "rejected", "champion", "retired")


class PromotionError(RuntimeError):
    pass


@dataclass
class GateDecision:
    approved: bool
    checks: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"approved": self.approved, "checks": self.checks}

    @property
    def failed_checks(self) -> list[str]:
        return [c["name"] for c in self.checks if not c["passed"]]


def assess_candidate(
    test_metrics: dict[str, float],
    cv_f1: float,
    acceptance: dict[str, float],
    champion_test_metrics: dict[str, float] | None = None,
) -> GateDecision:
    """Acceptance gate. Every check is recorded, so a rejection explains itself."""
    checks = []

    def add(name: str, value: float, limit: float, passed: bool, rule: str) -> None:
        checks.append({"name": name, "value": round(float(value), 4),
                       "limit": round(float(limit), 4), "rule": rule, "passed": bool(passed)})

    add("f1", test_metrics["f1"], acceptance["min_f1"],
        test_metrics["f1"] >= acceptance["min_f1"], ">= min_f1")
    add("recall", test_metrics["recall"], acceptance["min_recall"],
        test_metrics["recall"] >= acceptance["min_recall"], ">= min_recall")
    add("roc_auc", test_metrics["roc_auc"], acceptance["min_roc_auc"],
        test_metrics["roc_auc"] >= acceptance["min_roc_auc"], ">= min_roc_auc")
    add("false_positive_rate", test_metrics["false_positive_rate"],
        acceptance["max_false_positive_rate"],
        test_metrics["false_positive_rate"] <= acceptance["max_false_positive_rate"],
        "<= max_false_positive_rate")
    gap = abs(cv_f1 - test_metrics["f1"])
    add("cv_test_f1_gap", gap, acceptance["max_cv_test_f1_gap"],
        gap <= acceptance["max_cv_test_f1_gap"], "|cv_f1 - test_f1| <= max gap")
    if champion_test_metrics is not None:
        floor = champion_test_metrics["f1"] - acceptance["max_f1_drop_vs_champion"]
        add("f1_vs_champion", test_metrics["f1"], floor, test_metrics["f1"] >= floor,
            ">= champion_f1 - max_f1_drop_vs_champion (same test data)")
    return GateDecision(all(c["passed"] for c in checks), checks)


class ModelStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.registry_path = self.root / "registry.json"

    # ---------------------------------------------------------------- registry file
    def _read(self) -> dict[str, Any]:
        if not self.registry_path.exists():
            return {"champion": None, "versions": {}, "events": []}
        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _write(self, registry: dict[str, Any]) -> None:
        """Atomic write: never leaves a half-written registry behind."""
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2)
        os.replace(tmp, self.registry_path)

    @staticmethod
    def _event(registry: dict[str, Any], action: str, version: str, detail: str = "") -> None:
        registry["events"].append({"at": datetime.now(timezone.utc).isoformat(),
                                   "action": action, "version": version, "detail": detail})

    # ---------------------------------------------------------------- versions
    def list_versions(self) -> dict[str, dict[str, Any]]:
        return self._read()["versions"]

    def events(self) -> list[dict[str, Any]]:
        return self._read()["events"]

    def version_dir(self, version: str) -> Path:
        return self.root / "versions" / version

    def _next_version(self, registry: dict[str, Any]) -> str:
        numbers = [int(v[1:]) for v in registry["versions"]] or [0]
        return f"v{max(numbers) + 1:04d}"

    def save_candidate(self, bundle: dict[str, Any], summary: dict[str, Any]) -> str:
        registry = self._read()
        version = self._next_version(registry)
        bundle["metadata"]["version"] = version
        directory = self.version_dir(version)
        save_object(directory / "model.joblib", bundle)
        (directory / "metadata.json").write_text(
            json.dumps(bundle["metadata"], indent=2, default=str), encoding="utf-8")
        registry["versions"][version] = {
            "status": "candidate",
            "created_at": datetime.now(timezone.utc).isoformat(),
            **summary,
        }
        self._event(registry, "registered", version)
        self._write(registry)
        return version

    def record_decision(self, version: str, decision: GateDecision) -> None:
        registry = self._read()
        entry = registry["versions"][version]
        entry["status"] = "approved" if decision.approved else "rejected"
        entry["gate"] = decision.as_dict()
        detail = "passed all checks" if decision.approved else (
            "failed: " + ", ".join(decision.failed_checks))
        self._event(registry, entry["status"], version, detail)
        self._write(registry)

    def promote(self, version: str, reason: str = "") -> None:
        """Make an APPROVED version the champion. Rejected or unassessed versions cannot
        be promoted: there is deliberately no way to skip validation."""
        registry = self._read()
        entry = registry["versions"].get(version)
        if entry is None:
            raise PromotionError(f"Unknown version '{version}'")
        if entry["status"] not in {"approved", "retired"}:
            raise PromotionError(
                f"Version {version} has status '{entry['status']}'; only approved versions "
                "(or retired former champions, for rollback) can be promoted")
        previous = registry["champion"]
        if previous == version:
            return
        if previous:
            registry["versions"][previous]["status"] = "retired"
        entry["status"] = "champion"
        entry["promoted_at"] = datetime.now(timezone.utc).isoformat()
        registry["champion"] = version
        self._event(registry, "promoted", version,
                    f"replaced {previous}" + (f"; {reason}" if reason else "") if previous else reason)
        self._write(registry)

    def champion_version(self) -> str | None:
        return self._read()["champion"]

    def load_bundle(self, version: str | None = None) -> dict[str, Any]:
        version = version or self.champion_version()
        if version is None:
            raise FileNotFoundError(f"No champion model in {self.root}. Train a model first.")
        return load_object(self.version_dir(version) / "model.joblib")
