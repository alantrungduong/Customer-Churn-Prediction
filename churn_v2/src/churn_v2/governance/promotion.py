"""Model promotion gate (champion / challenger) with an append-only audit trail.

A challenger is promoted only if **all** blocking criteria pass. Evaluation is
done on the validation split (selection data) - the locked test split is not
used as a repeated tuning gate. A failed gate raises/returns ``approved=False``
and the caller must not register or alias the model.

Approval states: ``rejected`` -> ``pending_human_approval`` -> ``approved``.
The automated gate can at most reach ``pending_human_approval``; moving to
``approved`` requires an explicit, recorded reviewer decision.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class GatePolicy:
    min_roc_auc: float = 0.70
    max_ece: float = 0.05
    max_brier: float | None = None
    max_score_psi_vs_reference: float = 0.25
    require_data_validation_pass: bool = True
    min_auc_improvement_over_champion: float = 0.0
    require_significant_improvement: bool = False


@dataclass
class GateDecision:
    candidate: str
    state: str
    checks: list[dict] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    @property
    def approved_for_review(self) -> bool:
        return self.state == "pending_human_approval"

    def to_dict(self):
        return asdict(self)


def evaluate_gate(
    candidate_name: str,
    candidate_metrics: dict,
    policy: GatePolicy,
    data_validation_passed: bool,
    score_psi: float | None = None,
    champion_metrics: dict | None = None,
    paired_comparison: dict | None = None,
) -> GateDecision:
    checks: list[dict] = []

    def add(name, passed, value, limit):
        checks.append({"check": name, "passed": bool(passed), "value": value, "limit": limit})

    add("roc_auc >= min", candidate_metrics["roc_auc"] >= policy.min_roc_auc, candidate_metrics["roc_auc"], policy.min_roc_auc)
    add("ece <= max", candidate_metrics["ece"] <= policy.max_ece, candidate_metrics["ece"], policy.max_ece)
    if policy.max_brier is not None:
        add("brier <= max", candidate_metrics["brier"] <= policy.max_brier, candidate_metrics["brier"], policy.max_brier)
    if policy.require_data_validation_pass:
        add("data validation passed", data_validation_passed, data_validation_passed, True)
    if score_psi is not None:
        add("score PSI <= max", score_psi <= policy.max_score_psi_vs_reference, score_psi, policy.max_score_psi_vs_reference)
    if champion_metrics is not None:
        gain = candidate_metrics["roc_auc"] - champion_metrics["roc_auc"]
        add("auc gain over champion >= min", gain >= policy.min_auc_improvement_over_champion, gain, policy.min_auc_improvement_over_champion)
        if policy.require_significant_improvement:
            sig = bool(paired_comparison and paired_comparison.get("significant") and paired_comparison.get("diff", 0) > 0)
            add("paired bootstrap improvement significant", sig, paired_comparison, True)
    state = "pending_human_approval" if all(c["passed"] for c in checks) else "rejected"
    return GateDecision(candidate_name, state, checks)


class AuditTrail:
    """Append-only JSONL log of gate decisions, approvals, promotions, rollbacks."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: str, **payload) -> dict:
        entry = {"ts": time.time(), "event": event, **payload}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
        return entry

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text().splitlines() if l.strip()]


class LocalModelRegistry:
    """Minimal file-based registry with aliases, approvals and rollback.

    Mirrors the MLflow alias semantics (``champion``/``challenger``) so the
    workflow can be tested without a tracking server; the MLflow adapter in
    :mod:`churn_v2.governance.mlflow_adapter` applies the same rules.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "registry.json"
        self.audit = AuditTrail(self.root / "audit_trail.jsonl")
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"versions": {}, "aliases": {}, "history": []}

    def _save(self):
        self.state_path.write_text(json.dumps(self.state, indent=2, default=str))

    def register(self, name: str, artifact_path: str, metadata: dict, decision: GateDecision) -> str | None:
        self.audit.record("gate_decision", candidate=name, decision=decision.to_dict())
        if not decision.approved_for_review:
            self.audit.record("registration_blocked", candidate=name)
            return None
        version = str(len(self.state["versions"]) + 1)
        self.state["versions"][version] = {"name": name, "artifact": artifact_path, "metadata": metadata, "state": "pending_human_approval"}
        self.state["aliases"]["challenger"] = version
        self._save()
        self.audit.record("registered", version=version, candidate=name)
        return version

    def approve(self, version: str, reviewer: str, note: str = "") -> None:
        v = self.state["versions"][version]
        if v["state"] != "pending_human_approval":
            raise ValueError(f"version {version} is in state {v['state']}")
        v["state"] = "approved"
        self._save()
        self.audit.record("approved", version=version, reviewer=reviewer, note=note)

    def promote(self, version: str) -> None:
        v = self.state["versions"][version]
        if v["state"] != "approved":
            raise PermissionError("only approved versions can become champion")
        prev = self.state["aliases"].get("champion")
        self.state["aliases"]["champion"] = version
        self.state["history"].append({"champion": version, "previous": prev, "ts": time.time()})
        self._save()
        self.audit.record("promoted", version=version, previous=prev)

    def rollback(self) -> str:
        if not self.state["history"]:
            raise RuntimeError("no promotion history")
        last = self.state["history"].pop()
        if last["previous"] is None:
            raise RuntimeError("no previous champion to roll back to")
        self.state["aliases"]["champion"] = last["previous"]
        self._save()
        self.audit.record("rolled_back", to=last["previous"], from_=last["champion"])
        return last["previous"]

    def revoke_champion(self, reason: str, new_state: str = "approval_revoked") -> str | None:
        """Remove the champion alias without deleting any history (e.g. when a
        stricter policy finds the approval or evidence insufficient)."""
        v = self.state["aliases"].pop("champion", None)
        if v is None:
            return None
        self.state["versions"][v]["state"] = new_state
        self.state["history"].append({"champion": None, "previous": v, "ts": time.time(), "revoked": True})
        self._save()
        self.audit.record("champion_revoked", version=v, reason=reason, new_state=new_state)
        return v

    def champion(self) -> dict | None:
        v = self.state["aliases"].get("champion")
        return {"version": v, **self.state["versions"][v]} if v else None
