"""PhysioTrust Nexus experiment-designer API (evidence-safe wrapper, contract ``nexus_designer/1``).

Separate from the frozen E25-B manifest file ``experiment_designer_api.py`` (left byte-identical).

Trust model
-----------
* A caller sends a JSON request. It may NOT send evidence dictionaries: any key such as
  ``verified_scoring_receipt`` is rejected as an unknown field.
* Measured states are reachable only through ``evidence_id``: an identifier that the SERVER resolves in
  its own ``EvidenceRegistry`` (configured at start-up, never from the request) to on-disk receipt,
  external provenance and SHA256SUMS files. The server re-scores them with ``score_e25b.score`` in
  organizer-mount mode (fixtures refused) and binds the result to campaign, protocol, code manifest,
  scorer revision and the receipt's byte digest.
* A verified E25-B promotion is an INTERVAL-WIDTH (assurance-efficiency) result. It yields
  ``MEASURED_ASSURANCE_IMPROVEMENT`` and never ``VERIFIED_ACQUISITION_IMPROVEMENT``.
  ``VERIFIED_ACQUISITION_IMPROVEMENT`` needs an acquisition / decision-burden evaluation class for which
  no scorer is registered in this release, so it is unreachable by construction.
* The theorem bound conditions on F_all (feasible bags among calibration AND test). A design-time request
  only knows a calibration count F_cal, so the bound computed from it is returned as a labelled
  diagnostic, never as a guarantee.
* ``pac_certified`` is never set from a group count. It needs an independent zero-failure evaluation
  receipt; no such evidence class is registered, so it is always False here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import campaign_e25b as C25B
from . import receipt_contract as RC
from . import score_e25b as S25B

CONTRACT = "nexus_designer/1"
J = int(C25B.J)
MODALITIES = tuple(C25B.MODALITIES)

STATES = (
    "HISTORICAL_ASSURANCE",
    "HYPOTHETICAL_DESIGN_FEASIBILITY",
    "SENSOR_AVAILABILITY_GATED",
    "INSUFFICIENT_CALIBRATION",
    "UNSUPPORTED_REQUEST",
    "MEASURED_ASSURANCE_IMPROVEMENT",
    "ACQUISITION_RECOMMENDATION_UNPROVEN",
    "VERIFIED_ACQUISITION_IMPROVEMENT",
)

PLAIN = {
    "HISTORICAL_ASSURANCE": "What the frozen E19 method achieved on the organizers' data (aggregate numbers only).",
    "HYPOTHETICAL_DESIGN_FEASIBILITY": "Arithmetic check of a planned design. Nothing has been measured for it.",
    "SENSOR_AVAILABILITY_GATED": "A requested sensor is missing or its scale is unusable, so no interval is issued for it.",
    "INSUFFICIENT_CALIBRATION": "Too few calibration people (or none feasible) to back the requested assurance.",
    "UNSUPPORTED_REQUEST": "The request is malformed or asks for something the method cannot promise.",
    "MEASURED_ASSURANCE_IMPROVEMENT": "Narrower intervals at preserved assurance, verified from an organizer-run receipt.",
    "ACQUISITION_RECOMMENDATION_UNPROVEN": "A suggested data-collection plan. Its benefit has not been measured.",
    "VERIFIED_ACQUISITION_IMPROVEMENT": "A measured gain in data collection. Requires an acquisition evaluation; none exists yet.",
}

REQUEST_KINDS = frozenset({"historical_benchmark", "design_feasibility", "sensor_check", "assurance_claim",
                           "acquisition_plan", "acquisition_claim"})
ALLOWED_FIELDS = frozenset({
    "contract", "request_kind", "target_assurance", "within_session_coverage", "budget_W", "caps_b", "omega",
    "m_eff", "feasible_bags_F_cal", "personal_support_k", "requested_modalities", "available_modalities",
    "valid_measurement_scales", "missing_policy", "evidence_id", "requires_unconditional_per_person_guarantee",
})
MISSING_POLICIES = ("observed_subset_explicit", "strict_complete_required")
OMEGA_TOL = 1e-9


class RequestError(ValueError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code, self.detail = code, detail


@dataclass(frozen=True)
class EvidenceEntry:
    """Server-side registration of one organizer-run receipt; never constructed from a request."""
    campaign: str
    receipt_path: Path
    provenance_path: Path
    sha256sums_path: Path
    evidence_class: str = "E25B_INTERVAL_WIDTH"


@dataclass
class EvidenceRegistry:
    entries: dict[str, EvidenceEntry] = field(default_factory=dict)
    root: Path | None = None

    @classmethod
    def from_config(cls, path: str | Path) -> EvidenceRegistry:
        """Load ``{"root": ..., "entries": {id: {campaign, receipt, provenance, sha256sums}}}``; paths must stay under root."""
        cfg = RC.strict_load_json(path)
        root = Path(cfg["root"]).resolve(strict=True)
        out: dict[str, EvidenceEntry] = {}
        for eid, e in cfg.get("entries", {}).items():
            paths = [(root / e[k]).resolve(strict=True) for k in ("receipt", "provenance", "sha256sums")]
            if any(not p.is_relative_to(root) for p in paths):
                raise ValueError(f"evidence path escapes root: {eid}")
            out[str(eid)] = EvidenceEntry(str(e["campaign"]), *paths)
        return cls(out, root)


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def parse_request(raw: Any) -> dict[str, Any]:
    """Strict request validation. Raises RequestError with a stable code."""
    if not isinstance(raw, dict):
        raise RequestError("request_not_object")
    unknown = sorted(set(raw) - ALLOWED_FIELDS)
    if unknown:
        raise RequestError("unknown_fields", ",".join(unknown))
    if raw.get("contract", CONTRACT) != CONTRACT:
        raise RequestError("contract_mismatch", str(raw.get("contract")))
    r: dict[str, Any] = {
        "request_kind": raw.get("request_kind", "design_feasibility"),
        "target_assurance": raw.get("target_assurance", 0.90),
        "within_session_coverage": raw.get("within_session_coverage", 0.80),
        "budget_W": raw.get("budget_W"),
        "caps_b": raw.get("caps_b"),
        "omega": raw.get("omega"),
        "m_eff": raw.get("m_eff"),
        "feasible_bags_F_cal": raw.get("feasible_bags_F_cal"),
        "personal_support_k": raw.get("personal_support_k", 5),
        "requested_modalities": raw.get("requested_modalities", list(MODALITIES)),
        "available_modalities": raw.get("available_modalities", list(MODALITIES)),
        "valid_measurement_scales": raw.get("valid_measurement_scales", True),
        "missing_policy": raw.get("missing_policy", "observed_subset_explicit"),
        "evidence_id": raw.get("evidence_id"),
        "requires_unconditional_per_person_guarantee": raw.get("requires_unconditional_per_person_guarantee", False),
    }
    if r["request_kind"] not in REQUEST_KINDS:
        raise RequestError("unknown_request_kind", str(r["request_kind"]))
    for k in ("target_assurance", "within_session_coverage"):
        if not _num(r[k]) or not 0.0 < float(r[k]) < 1.0:
            raise RequestError(f"invalid_{k}")
    for k in ("requested_modalities", "available_modalities"):
        v = r[k]
        if not isinstance(v, list) or not all(isinstance(m, str) for m in v):
            raise RequestError(f"invalid_{k}")
        bad = sorted(set(v) - set(MODALITIES))
        if bad:
            raise RequestError("unknown_modality", ",".join(bad))
        if len(set(v)) != len(v):
            raise RequestError(f"duplicate_{k}")
    if not r["requested_modalities"]:
        raise RequestError("empty_requested_modalities")
    if not isinstance(r["valid_measurement_scales"], bool) or not isinstance(r["requires_unconditional_per_person_guarantee"], bool):
        raise RequestError("invalid_boolean_field")
    if r["missing_policy"] not in MISSING_POLICIES:
        raise RequestError("invalid_missing_policy")
    for k in ("m_eff", "feasible_bags_F_cal"):
        if r[k] is not None and (not _int(r[k]) or r[k] < 0):
            raise RequestError(f"invalid_{k}")
    if r["m_eff"] is not None and r["feasible_bags_F_cal"] is not None and r["feasible_bags_F_cal"] > r["m_eff"]:
        raise RequestError("feasible_bags_exceed_m_eff")
    if not _int(r["personal_support_k"]) or r["personal_support_k"] < 0:
        raise RequestError("invalid_personal_support_k")
    if r["budget_W"] is not None and (not _num(r["budget_W"]) or float(r["budget_W"]) < 0.0):
        raise RequestError("invalid_budget_W")
    if r["caps_b"] is not None:
        c = r["caps_b"]
        if not isinstance(c, list) or len(c) != J or not all(_num(x) and float(x) >= 0.0 for x in c):
            raise RequestError("invalid_caps_b", f"need {J} finite non-negative values")
        if r["budget_W"] is None:
            raise RequestError("caps_without_budget_W")
    if r["omega"] is not None:
        w = r["omega"]
        if not isinstance(w, list) or len(w) != J or not all(_num(x) and float(x) >= 0.0 for x in w):
            raise RequestError("invalid_omega", f"need {J} finite non-negative values")
        if abs(sum(float(x) for x in w) - 1.0) > OMEGA_TOL:
            raise RequestError("omega_not_normalized")
    if r["evidence_id"] is not None and not isinstance(r["evidence_id"], str):
        raise RequestError("invalid_evidence_id")
    return r


def _decision(state: str, status: str, reasons: list[str], details: dict[str, Any] | None = None,
              evidence: dict[str, Any] | None = None, warnings: list[str] | None = None) -> dict[str, Any]:
    assert state in STATES
    return {
        "contract": CONTRACT, "state": state, "status": status, "plain_language": PLAIN[state],
        "measured": state in ("HISTORICAL_ASSURANCE", "MEASURED_ASSURANCE_IMPROVEMENT", "VERIFIED_ACQUISITION_IMPROVEMENT"),
        "unconditional_per_person_guarantee": False, "pac_certified": False,
        "reasons": reasons, "warnings": warnings or [], "details": details or {}, "evidence": evidence,
    }


def verify_evidence(entry: EvidenceEntry) -> dict[str, Any]:
    """Server-side re-scoring of a registered organizer-run E25-B receipt."""
    if entry.campaign != "E25B" or entry.evidence_class != "E25B_INTERVAL_WIDTH":
        return {"verified": False, "problems": ["unsupported_evidence_class"]}
    try:
        receipt_bytes = entry.receipt_path.read_bytes()  # hash once, before scoring
        receipt = RC.strict_load_json(entry.receipt_path)
    except (OSError, ValueError, TypeError) as err:
        return {"verified": False, "problems": [f"unreadable_receipt:{type(err).__name__}"]}
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
    try:
        res = S25B.score(receipt, allow_fixture=False, provenance_path=entry.provenance_path,
                         receipt_path=entry.receipt_path, sha256sums_path=entry.sha256sums_path)
    except Exception as err:  # noqa: BLE001 - any scorer failure is a refusal, never a pass
        return {"verified": False, "problems": [f"scorer_exception:{type(err).__name__}"]}
    try:
        unchanged = hashlib.sha256(entry.receipt_path.read_bytes()).hexdigest() == receipt_sha
    except OSError:
        unchanged = False
    if not unchanged:
        return {"verified": False, "problems": ["receipt_changed_during_scoring"]}
    ok = (res.get("status") == "scored" and res.get("mode") == "organizer_mount" and res.get("problems") == []
          and res.get("decision") == "PROMOTE_TO_CHAMPION" and res.get("scorer_revision") == S25B.SCORER_REVISION)
    return {
        "verified": bool(ok), "problems": list(res.get("problems") or ([] if ok else [f"decision:{res.get('decision')}"])),
        "binding": {
            "campaign": "E25B", "evidence_class": entry.evidence_class,
            "receipt_sha256": receipt_sha,
            "protocol_lf_sha256": res.get("protocol_lf_sha256"), "code_manifest_sha256": res.get("code_manifest_sha256"),
            "scorer_revision": res.get("scorer_revision"), "selected_arm": res.get("selected_arm"),
        } if ok else None,
    }


class NexusDesigner:
    def __init__(self, registry: EvidenceRegistry | None = None) -> None:
        self.registry = registry or EvidenceRegistry()

    def evaluate(self, raw: Any) -> dict[str, Any]:
        try:
            r = parse_request(raw)
        except RequestError as e:
            return _decision("UNSUPPORTED_REQUEST", "refused", [e.code], {"detail": e.detail})
        if r["requires_unconditional_per_person_guarantee"]:
            return _decision("UNSUPPORTED_REQUEST", "refused", ["unconditional_per_person_guarantee_impossible"],
                             warnings=["Assurance is a property of sessions on average, never of a fixed person."])
        kind = r["request_kind"]

        if kind == "historical_benchmark":
            ref = C25B.MOUNTED_E19_REFERENCE
            return _decision("HISTORICAL_ASSURANCE", "accepted", ["mounted_e19_aggregate"], {
                k: ref[k] for k in ("workflow_run_id", "sessions", "queries", "session_fraction_ge80_rate",
                                    "useful_and_covered_rate_participant_balanced", "worst_modality_cov", "wid", "isc")
            }, warnings=["Historical aggregate of the frozen E19 method; not a new result and not a per-person promise."])

        if kind == "assurance_claim":
            eid = r["evidence_id"]
            entry = self.registry.entries.get(eid) if eid is not None else None
            if entry is None:
                return _decision("UNSUPPORTED_REQUEST", "refused", ["unknown_or_missing_evidence_id"],
                                 warnings=["Measured claims are only accepted for receipts registered on the server."])
            v = verify_evidence(entry)
            if not v["verified"]:
                return _decision("UNSUPPORTED_REQUEST", "refused", ["evidence_not_verified", *v["problems"]])
            return _decision("MEASURED_ASSURANCE_IMPROVEMENT", "accepted", ["server_verified_organizer_receipt"],
                             evidence=v["binding"],
                             warnings=["Interval-width efficiency at preserved assurance; not an acquisition or decision gain."])

        if kind == "acquisition_claim":
            return _decision("UNSUPPORTED_REQUEST", "refused", ["no_acquisition_evaluation_scorer_registered"],
                             warnings=["An interval-width promotion does not establish an acquisition improvement."])

        # Sensor availability is decided before calibration arithmetic: it is known at prediction time.
        missing = sorted(set(r["requested_modalities"]) - set(r["available_modalities"]))
        if kind == "sensor_check" or missing or not r["valid_measurement_scales"]:
            reasons = (["missing_requested_modalities"] if missing else []) + ([] if r["valid_measurement_scales"] else ["invalid_measurement_scale"])
            strict = r["missing_policy"] == "strict_complete_required"
            status = "refused" if (strict and reasons) else ("gated" if reasons else "accepted")
            return _decision("SENSOR_AVAILABILITY_GATED", status, reasons or ["all_requested_sensors_available"], {
                "missing_modalities": missing, "missing_policy": r["missing_policy"],
                "certificate_issued": not reasons,
            }, warnings=["No certificate is issued for a request with a missing or invalid requested sensor."] if reasons else [])

        m, f_cal = r["m_eff"], r["feasible_bags_F_cal"]
        if m is None or f_cal is None:
            return _decision("UNSUPPORTED_REQUEST", "refused", ["m_eff_and_feasible_bags_F_cal_required"])
        k_rank = math.ceil((m + 1) * float(r["target_assurance"]))
        if m == 0 or k_rank > m:
            a = float(r["target_assurance"])
            need = max(1, math.floor(a / (1.0 - a)) - 1)  # start just below a/(1-a); confirm with the exact k_rank arithmetic
            while math.ceil((need + 1) * a) > need:
                need += 1
            return _decision("INSUFFICIENT_CALIBRATION", "refused", ["k_rank_exceeds_m_eff"],
                             {"m_eff": m, "k_rank": k_rank, "min_m_eff_for_target": need})
        if f_cal == 0:
            return _decision("INSUFFICIENT_CALIBRATION", "refused", ["no_feasible_calibration_bags"], {"m_eff": m, "k_rank": k_rank})

        budget: dict[str, Any] = {}
        if r["caps_b"] is not None:
            import numpy as np
            omega = np.asarray(r["omega"] if r["omega"] is not None else [1.0 / J] * J, dtype=float)
            ok, width = C25B.validate_caps_budget(np.asarray(r["caps_b"], float), omega, float(r["budget_W"]))
            budget = {"declared_caps_width": width, "budget_W": float(r["budget_W"]), "within_budget": bool(ok)}
            if not ok:
                return _decision("UNSUPPORTED_REQUEST", "refused", ["caps_exceed_budget_W"], budget)

        details = {
            "m_eff": m, "k_rank": k_rank, "feasible_bags_F_cal": f_cal,
            "cal_state_if_observed": "FINITE_RANK_Q" if f_cal >= k_rank else "SATURATED_AT_CMAX",
            "diagnostic_calibration_plugin_bound": C25B.exact_conditional_bound(m, k_rank, f_cal),
            "diagnostic_label": "computed from F_cal; the theorem conditions on F_all, so this is not a guarantee",
            "personal_support_k": r["personal_support_k"], **budget,
        }
        if kind == "acquisition_plan":
            return _decision("ACQUISITION_RECOMMENDATION_UNPROVEN", "advisory_unproven", ["no_measured_acquisition_evidence"], details)
        return _decision("HYPOTHETICAL_DESIGN_FEASIBILITY", "accepted", ["design_arithmetic_only"], details,
                         warnings=["Feasibility arithmetic, not a measured result."])


def schema() -> dict[str, Any]:
    return {"contract": CONTRACT, "states": {s: PLAIN[s] for s in STATES}, "request_kinds": sorted(REQUEST_KINDS),
            "fields": sorted(ALLOWED_FIELDS), "modalities": list(MODALITIES), "coordinates": J,
            "omega_rule": f"{J} non-negative values summing to 1 within {OMEGA_TOL}",
            "evidence_rule": "evidence_id resolves only in the server registry; request-supplied receipts are rejected"}


def demo() -> dict[str, Any]:
    d = NexusDesigner()
    cases = {
        "historical": {"request_kind": "historical_benchmark"},
        "design_ok": {"request_kind": "design_feasibility", "m_eff": 26, "feasible_bags_F_cal": 26, "budget_W": 20.0, "caps_b": [1.0] * J},
        "sensor_missing": {"request_kind": "design_feasibility", "m_eff": 26, "feasible_bags_F_cal": 26,
                           "requested_modalities": ["EEG", "EDA"], "available_modalities": ["EEG"]},
        "insufficient_cal": {"request_kind": "design_feasibility", "m_eff": 8, "feasible_bags_F_cal": 8},
        "unknown_modality": {"request_kind": "design_feasibility", "requested_modalities": ["EMG"]},
        "omega_not_normalized": {"request_kind": "design_feasibility", "m_eff": 26, "feasible_bags_F_cal": 26, "omega": [0.2] * J},
        "injected_receipt_rejected": {"request_kind": "assurance_claim", "verified_scoring_receipt": {"status": "scored"}},
        "unregistered_evidence": {"request_kind": "assurance_claim", "evidence_id": "e25b-mounted"},
        "acquisition_plan": {"request_kind": "acquisition_plan", "m_eff": 26, "feasible_bags_F_cal": 26, "personal_support_k": 7},
        "acquisition_claim": {"request_kind": "acquisition_claim"},
    }
    return {"contract": CONTRACT, "registry_entries": sorted(d.registry.entries), "cases": {k: {"request": v, "decision": d.evaluate(v)} for k, v in cases.items()}}


def main() -> None:
    p = argparse.ArgumentParser(description="Nexus experiment-designer API (nexus_designer/1)")
    p.add_argument("--request", help="JSON request file")
    p.add_argument("--registry", help="server-side evidence registry config (JSON)")
    p.add_argument("--schema", action="store_true")
    p.add_argument("--demo", action="store_true")
    a = p.parse_args()
    if a.schema:
        out = schema()
    elif a.request:
        reg = EvidenceRegistry.from_config(a.registry) if a.registry else EvidenceRegistry()
        out = NexusDesigner(reg).evaluate(json.loads(Path(a.request).read_text(encoding="utf-8")))
    else:
        out = demo()
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
