"""PhysioTrust Scientific Evidence-to-Decision Gateway.

Executable integration contract connecting:
- eye-free four-modality physiological prediction (Engine);
- empirical pre-query reliability intervals, scores, and caution thresholds;
- aggregate HABS evidence registry (evidence.json) bound strictly to the effective configuration;
- fitted-instance provenance (evaluated method vs synthetic demo vs caller-fitted instance);
- deterministic research-use verdicts: RETAIN, FLAG_CAUTION, EXPLORATORY, or REFUSE.

No natural-language confidence statements are used as substitutes for applicability checks. Unsupported research
actions (such as uncertainty-guided calibration acquisition, which failed pre-registered testing on C2 and H100) are
refused with stable machine-readable codes and evidence citations.
"""
from __future__ import annotations

import copy

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import engine as E

HERE = Path(__file__).resolve().parent
DECISION_SCHEMA = "physiotrust.decision/1"
VERDICTS = ("RETAIN", "FLAG_CAUTION", "EXPLORATORY", "REFUSE")
# Target-level acquisition statuses (engine assurance contract) -> the least severe verdict they allow.
TARGET_STATUS_VERDICT = {
    "supported": "RETAIN",                              # gain-invariant on the tested range
    "supported_under_declared_stability": "RETAIN",     # caller declared stable acquisition
    "assumes_stable_acquisition": "RETAIN",             # ordinary operating assumption, stated in the passport
    "envelope_applied": "RETAIN",                       # declared gain range, E13 H2 route (budget-5 fallback)
    "envelope_untested_route": "EXPLORATORY",           # envelope outside the route E13 H2 tested
    "absolute_level_not_identifiable": "EXPLORATORY",   # acquisition declared unknown: level not identifiable
    "unsupported_no_known_gain_law": "EXPLORATORY",     # declared range, but no measured law for this target
}
NOT_IDENTIFIABLE = frozenset(("absolute_level_not_identifiable", "unsupported_no_known_gain_law"))


def _worse(a: str, b: str) -> str:
    return a if VERDICTS.index(a) >= VERDICTS.index(b) else b


def target_decisions(session_verdict: str, applicability: dict, refuse_unidentifiable: bool) -> dict:
    """Per target: the session verdict, made stricter by what the acquisition contract allows for that target."""
    out = {}
    for t, a in sorted(applicability.items()):
        floor = TARGET_STATUS_VERDICT.get(a["status"], "EXPLORATORY")
        if refuse_unidentifiable and a["status"] in NOT_IDENTIFIABLE:
            floor = "REFUSE"
        out[t] = {"verdict": _worse(session_verdict, floor), "acquisition_status": a["status"],
                  "information": a["information"]}
    return out
SUPPORTED_ACTIONS = frozenset(("predict_and_decide", "selective_retention"))
UNSUPPORTED_ACTIONS = {
    "guided_acquisition": (
        "UNSUPPORTED_RESEARCH_ACTION",
        "Uncertainty-guided calibration acquisition is unsupported: pre-registered rule A1 failed on both local C2 and "
        "H100 (knowing a session is hard does not identify where more calibration clips help).",
        ["NEG-GUIDED-ACQUISITION", "REL-H100-DECISION"],
    ),
    "emotion_prediction": (
        "OUT_OF_SCOPE_APPLICATION",
        "PhysioTrust predicts normalized physiological coordinates, not subjective valence or arousal.",
        [],
    ),
    "attention_scoring": (
        "OUT_OF_SCOPE_APPLICATION",
        "PhysioTrust does not predict attention or cognitive-load scores.",
        [],
    ),
    "memory_scoring": (
        "OUT_OF_SCOPE_APPLICATION",
        "PhysioTrust does not predict memory or recall outcomes.",
        [],
    ),
    "ad_optimization": (
        "OUT_OF_SCOPE_APPLICATION",
        "PhysioTrust is not validated for arbitrary videos or advertisement optimization.",
        [],
    ),
    "clinical_decision": (
        "OUT_OF_SCOPE_APPLICATION",
        "PhysioTrust outputs research physiological coordinates only and is not a clinical or medical system.",
        [],
    ),
}


@dataclass(frozen=True)
class Policy:
    """Explicit research-use decision policy evaluated against every prediction and its Reliability Passport."""

    action: str = "predict_and_decide"
    max_calibration_percentile: float = 75.0
    require_frozen_config: bool = True
    require_healthy_calibration: bool = True
    require_resolved_intervals: bool = False
    require_flag_support: bool = False
    allow_synthetic: bool = True
    reject_unseen_stimulus: bool = False
    reject_missing_rest: bool = False
    reject_missing_support: bool = False
    reject_caution: bool = False
    refuse_unidentifiable_targets: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


POLICY_FIELDS = frozenset(Policy().as_dict())


def parse_policy(policy: dict | Policy | None) -> Policy:
    if policy is None:
        return Policy()
    if isinstance(policy, Policy):
        raw = policy.as_dict()
    elif isinstance(policy, dict):
        unknown = sorted(set(policy) - POLICY_FIELDS)
        if unknown:
            raise E.EngineError("INVALID_POLICY", "policy contains unknown keys", {"fields": unknown})
        raw = Policy().as_dict() | policy
    else:
        raise E.EngineError("INVALID_POLICY", "policy must be a Policy object, dict, or null")
    action = raw["action"]
    if not isinstance(action, str) or not action.strip():
        raise E.EngineError("INVALID_POLICY", "policy.action must be a non-empty string")
    if action in UNSUPPORTED_ACTIONS:
        code, msg, cites = UNSUPPORTED_ACTIONS[action]
        raise E.EngineError(code, msg, {"action": action, "evidence_ids": cites})
    if action not in SUPPORTED_ACTIONS:
        raise E.EngineError("INVALID_POLICY", f"unsupported policy.action {action!r}",
                            {"supported_actions": sorted(SUPPORTED_ACTIONS)})
    pct = raw["max_calibration_percentile"]
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not np.isfinite(float(pct)) or not (0 < float(pct) <= 100):
        raise E.EngineError("INVALID_POLICY", "max_calibration_percentile must be a finite number in (0, 100]")
    for key in ("require_frozen_config", "require_healthy_calibration", "require_resolved_intervals",
                "require_flag_support", "allow_synthetic", "reject_unseen_stimulus", "reject_missing_rest",
                "reject_missing_support", "reject_caution", "refuse_unidentifiable_targets"):
        if type(raw[key]) is not bool:
            raise E.EngineError("INVALID_POLICY", f"policy.{key} must be a boolean")
    return Policy(**{**raw, "max_calibration_percentile": float(pct)})


def load_evidence_index(path: Path | None = None) -> dict[str, dict]:
    src = path or (HERE / "evidence.json")
    doc = json.loads(src.read_text(encoding="utf-8"))
    return {c["id"]: c for c in doc.get("claims", [])}


def _bound_evidence(evidence_ids: list[str], index: dict[str, dict]) -> list[dict]:
    out = []
    for cid in evidence_ids:
        claim = index.get(cid)
        if claim is None:
            continue
        out.append({
            "id": claim["id"],
            "category": claim.get("category"),
            "status": claim.get("status"),
            "wording": claim.get("wording"),
            "source_file": (claim.get("source") or {}).get("file"),
            "source_sha256": (claim.get("source") or {}).get("sha256"),
        })
    return out


class EvidenceGateway:
    """Contract-driven research-use gateway around a fitted PhysioTrust Engine."""

    def __init__(self, engine: E.Engine, evidence_path: Path | None = None):
        self.engine = engine
        self.evidence_index = load_evidence_index(evidence_path)

    def _refusal_envelope(self, err: E.EngineError, pol: Policy | None) -> dict:
        live_overrides = sorted(
            set(getattr(self.engine, "_fit_cfg_overrides", {}) or {})
            | set(E.config_overrides(self.engine.cfg))
        )
        cited_ids = list((err.details or {}).get("evidence_ids") or [])
        return {
            "schema": DECISION_SCHEMA,
            "verdict": "REFUSE",
            "reasons": [err.code],
            "refusal": err.as_dict(),
            "policy": pol.as_dict() if pol is not None else None,
            "applicability": {"request_valid": False},
            "applicable_evidence": _bound_evidence(cited_ids, self.evidence_index),
            "provenance": {
                "engine_code_sha256": E.code_fingerprint(),
                "config_matches_frozen": len(live_overrides) == 0,
                "config_overrides": live_overrides,
                "instance_origin": getattr(self.engine, "_instance_origin", None),
                "trained_on_habs": False,
            },
            "prediction": None,
        }

    def decide(self, request: dict, policy: dict | Policy | None = None) -> dict:
        try:
            pol = parse_policy(policy)
        except E.EngineError as err:
            return self._refusal_envelope(err, None)
        try:
            pred = self.engine.predict(request)
        except E.EngineError as err:
            return self._refusal_envelope(err, pol)

        passp = pred["passport"]
        ev_status = passp["evidence_status"]
        prov = pred["provenance"]
        rel_block = pred["reliability"]
        budget = pred["budget"]
        warnings = pred["warnings"]

        cfg_frozen = bool(prov["config_matches_frozen"])
        cal_healthy = (ev_status.get("intervals") != "degraded_calibration"
                       and ev_status.get("session_ranking") != "degraded_calibration")
        intervals_resolved = ev_status.get("intervals") == "measured_eyefree_h100"
        flag_supported = bool(rel_block.get("available")) and ev_status.get("session_ranking") == "measured_eyefree_h100"
        is_synthetic = passp["instance"]["origin"] == "synthetic_demonstration"
        unseen_stimulus = "unseen_stimulus" in ev_status
        rest_present = len(pred["rest"]["features_given"]) > 0
        usable_support_present = (
            budget["nominal_slots"] == 0
            or (budget["usable_support_clips"] > 0 and sum(budget["observations_by_target"].values()) > 0)
        )

        caution_triggered = False
        if rel_block.get("available"):
            pct = rel_block.get("calibration_percentile")
            if pct is not None:
                caution_triggered = bool(pct > pol.max_calibration_percentile)
            else:
                caution_triggered = rel_block.get("flag") == "caution"

        applicability = {
            "request_valid": True,
            "protocol_day2": True,
            "cohort_in_training": True,
            "config_matches_frozen": cfg_frozen,
            "calibration_healthy": cal_healthy,
            "intervals_resolved_eyefree_h100": intervals_resolved,
            "flag_supported_eyefree_h100": flag_supported,
            "instance_is_synthetic": is_synthetic,
            "trained_on_habs": False,
            "stimuli_seen_in_training": not unseen_stimulus,
            "rest_present": rest_present,
            "usable_support_present": usable_support_present,
            "caution_triggered": caution_triggered,
        }

        # Policy-enforced refusals (strict scientific gates).
        refusals: list[tuple[str, str]] = []
        if pol.require_frozen_config and not cfg_frozen:
            refusals.append(("UNVERIFIED_CONFIGURATION",
                             "Policy requires the frozen evaluated configuration; overrides were detected."))
        if pol.require_healthy_calibration and not cal_healthy:
            refusals.append(("DEGRADED_CALIBRATION",
                             "Policy requires healthy calibration; this fitted instance has degraded calibration."))
        if not pol.allow_synthetic and is_synthetic:
            refusals.append(("SYNTHETIC_INSTANCE_DISALLOWED",
                             "Policy forbids outputs from a synthetic demonstration instance."))
        if pol.require_resolved_intervals and not intervals_resolved:
            refusals.append(("UNRESOLVED_INTERVAL_EVIDENCE",
                             f"Intervals at budget {budget['nominal_slots']} do not have resolved eye-free H100 status."))
        if pol.require_flag_support and not flag_supported:
            refusals.append(("UNSUPPORTED_RELIABILITY_FLAG",
                             f"Reliability ranking/flag is not supported with eye-free H100 evidence at budget {budget['nominal_slots']}."))
        if pol.reject_unseen_stimulus and unseen_stimulus:
            refusals.append(("UNSEEN_STIMULUS_DISALLOWED",
                             "Policy forbids query videos or themes not present in the training pool."))
        if pol.reject_missing_rest and not rest_present:
            refusals.append(("MISSING_REST_DISALLOWED", "Policy requires at least one finite resting-state feature."))
        if pol.reject_missing_support and not usable_support_present:
            refusals.append(("MISSING_SUPPORT_DISALLOWED",
                             f"Policy requires at least one usable support clip within nominal slots 1..{budget['nominal_slots']}."))
        if pol.reject_caution and caution_triggered:
            refusals.append(("CAUTION_SESSION_REJECTED",
                             f"Session reliability percentile exceeded policy limit ({pol.max_calibration_percentile})."))

        bound = _bound_evidence(passp["evidence_ids"], self.evidence_index)

        if refusals:
            code, msg = refusals[0]
            return {
                "schema": DECISION_SCHEMA,
                "verdict": "REFUSE",
                "target_decisions": target_decisions("REFUSE", pred["assurance"]["target_applicability"], False),
                "reasons": [c for c, _ in refusals],
                "refusal": {"error": code, "message": msg, "all_policy_violations": [c for c, _ in refusals]},
                "policy": pol.as_dict(),
                "applicability": applicability,
                "applicable_evidence": bound,
                "provenance": {
                    "point_predictor": prov["point_predictor"],
                    "engine_code_sha256": prov["engine_code_sha256"],
                    "config_matches_frozen": cfg_frozen,
                    "config_overrides": prov["config_overrides"],
                    "instance_origin": passp["instance"]["origin"],
                    "instance_status": passp["instance"]["status"],
                    "trained_on_habs": False,
                },
                "prediction": None,
            }

        exploratory_reasons: list[str] = []
        caution_reasons: list[str] = []

        if not cfg_frozen:
            exploratory_reasons.append("non_frozen_configuration")
        if not cal_healthy:
            exploratory_reasons.append("degraded_calibration")
        if is_synthetic:
            exploratory_reasons.append("synthetic_demonstration_instance")
        if not intervals_resolved:
            exploratory_reasons.append(f"intervals_{ev_status.get('intervals', 'unsupported')}_at_budget_{budget['nominal_slots']}")
        if not flag_supported:
            exploratory_reasons.append(f"reliability_flag_not_supported_at_budget_{budget['nominal_slots']}")

        if caution_triggered:
            caution_reasons.append("reliability_score_above_caution_threshold")
        if unseen_stimulus:
            caution_reasons.append("unseen_stimulus_in_queries")
        if not rest_present:
            caution_reasons.append("no_resting_features_given")
        if not usable_support_present:
            caution_reasons.append("no_usable_support_clips_in_budget")

        if exploratory_reasons:
            verdict = "EXPLORATORY"
            reasons = exploratory_reasons + caution_reasons
        elif caution_reasons:
            verdict = "FLAG_CAUTION"
            reasons = caution_reasons
        else:
            verdict = "RETAIN"
            reasons = ["all_applicability_and_reliability_checks_passed"]

        targets = target_decisions(verdict, pred["assurance"]["target_applicability"], pol.refuse_unidentifiable_targets)
        if any(d["acquisition_status"] in NOT_IDENTIFIABLE for d in targets.values()):
            reasons = reasons + ["some_target_levels_not_identifiable_under_declared_acquisition"]
        if any(d["acquisition_status"] == "assumes_stable_acquisition" for d in targets.values()):
            reasons = reasons + ["acquisition_stability_assumed_not_declared"]
        refused = sorted(t for t, d in targets.items() if d["verdict"] == "REFUSE")
        if refused:  # target decisions are binding: refused coordinates are withheld from the returned prediction
            pred = copy.deepcopy(pred)
            for q in pred["queries"]:
                for t in refused:
                    q["coordinates"][t] = {"modality": q["coordinates"][t]["modality"], "withheld": "REFUSE"}
        return {
            "schema": DECISION_SCHEMA,
            "verdict": verdict,
            "target_decisions": targets,
            "reasons": reasons,
            "refusal": None,
            "policy": pol.as_dict(),
            "applicability": applicability,
            "applicable_evidence": bound,
            "provenance": {
                "point_predictor": prov["point_predictor"],
                "engine_code_sha256": prov["engine_code_sha256"],
                "config_matches_frozen": cfg_frozen,
                "config_overrides": prov["config_overrides"],
                "instance_origin": passp["instance"]["origin"],
                "instance_status": passp["instance"]["status"],
                "trained_on_habs": False,
                "training_summary_sha256": passp["instance"].get("training_summary_sha256"),
            },
            "warnings": warnings,
            "prediction": pred,
        }

    def select_batch(self, requests: list[dict], *, retention_rate: float = 0.5,
                     policy: dict | Policy | None = None) -> dict:
        """Apply a fixed-budget selective-retention policy across a batch of session requests.

        Ranks eligible sessions from lowest (most reliable) to highest reliability score, mirroring the H100
        selective-prediction evaluation (REL-H100-B5). Refused or unscorable requests are never silently retained.
        """
        if not isinstance(requests, list) or not requests:
            raise E.EngineError("INVALID_BATCH", "requests must be a non-empty list")
        if isinstance(retention_rate, bool) or not isinstance(retention_rate, (int, float)) or not (0 < float(retention_rate) <= 1):
            raise E.EngineError("INVALID_POLICY", "retention_rate must be a finite number in (0, 1]")
        pol = parse_policy(policy if policy is not None else {"action": "selective_retention"})
        decisions = [self.decide(req, pol) for req in requests]
        scorable: list[tuple[int, float]] = []
        for idx, dec in enumerate(decisions):
            pred = dec.get("prediction")
            if dec["verdict"] != "REFUSE" and pred is not None and pred["reliability"].get("available"):
                s = pred["reliability"].get("score")
                if s is not None and np.isfinite(s):
                    scorable.append((idx, float(s)))
        scorable.sort(key=lambda pair: (pair[1], pair[0]))
        k_keep = max(1, int(np.floor(float(retention_rate) * len(scorable)))) if scorable else 0
        kept_indices = {idx for idx, _ in scorable[:k_keep]}
        cutoff_score = scorable[k_keep - 1][1] if k_keep > 0 else None
        items = []
        for idx, dec in enumerate(decisions):
            pred = dec.get("prediction")
            score = pred["reliability"].get("score") if (pred and pred["reliability"].get("available")) else None
            if dec["verdict"] == "REFUSE":
                batch_action = "REFUSED"
            elif score is None:
                batch_action = "UNSCORABLE_EXCLUDED"
            elif idx in kept_indices:
                batch_action = "SELECTED_FOR_RETENTION"
            else:
                batch_action = "DEFERRED_BY_BUDGET"
            items.append({
                "index": idx,
                "gateway_verdict": dec["verdict"],
                "batch_action": batch_action,
                "reliability_score": score,
                "reasons": dec["reasons"],
            })
        return {
            "schema": "physiotrust.batch_selection/1",
            "retention_rate": float(retention_rate),
            "total_requests": len(requests),
            "scorable_requests": len(scorable),
            "selected_count": len(kept_indices),
            "cutoff_reliability_score": cutoff_score,
            "note": ("Selective retention trades coverage for lower subset error (REL-H100-B5); it is not a "
                     "whole-population accuracy improvement and does not guide additional calibration acquisition."),
            "items": items,
        }
