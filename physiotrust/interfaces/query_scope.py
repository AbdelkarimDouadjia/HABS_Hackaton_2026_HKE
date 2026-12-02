"""MERIDIAN II: opt-in query-scoped decisions around the unchanged request-scoped gateway (research use).

`EvidenceGateway.decide` is request-scoped. An unseen stimulus in *any* query adds caution to every query or, under
`reject_unseen_stimulus`, refuses all of them (ECLIPSE finding, `test_information_time.py`). This module leaves
`decide` and the production code fingerprint untouched: it lives outside the fingerprinted paths
(`engine.code_fingerprint` hashes `physiotrust/*.py`, `method/*` and `capabilities.json`).

Contract (`physiotrust.decision.query_scoped/1`):

1. The whole request is decided first. A refusal for any reason other than the stimulus gate is **global**: every
   query is refused. Such reasons include invalid schema or chronology across the batch, configuration,
   calibration, rest, support and session caution.
2. Otherwise each query is decided as `decide` on the request restricted to that query, so its decision equals the
   single-query decision and cannot depend on the other queries.
3. A query whose served prediction contains a non-finite value is refused individually.
4. `batch_verdict` is the worst query verdict.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from ..gateway import EvidenceGateway, Policy, _worse

QUERY_SCOPED_SCHEMA = "physiotrust.decision.query_scoped/2"  # /2 adds explicit coordinate states (ATLAS)
STIMULUS_ONLY = frozenset(("UNSEEN_STIMULUS_DISALLOWED",))


COORDINATE_STATES = ("finite_prediction", "unbounded_interval", "interval_withheld_by_engine", "missing_coordinate",
                     "invalid_numeric", "withheld_refused")


def _real(x) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, (bool, np.bool_))


def _finite(x) -> bool:
    return _real(x) and math.isfinite(float(x))


def coordinate_state(c) -> str:
    """Explicit state of one served coordinate (ATLAS).

    - `withheld_refused`: a scientific refusal withheld the target.
    - `missing_coordinate`: the coordinate is absent.
    - `invalid_numeric`: the prediction is None, NaN or ±inf, or an interval bound is NaN, or lower > upper.
    - `unbounded_interval`: a finite prediction with an infinite interval bound (a valid conformal statement that
      is not a usable finite interval).
    - `interval_withheld_by_engine`: the engine nulled an interval. It does not distinguish unbounded from invalid,
      so this state says exactly that.
    - `finite_prediction`: everything is finite."""
    if c is None:
        return "missing_coordinate"
    if not isinstance(c, dict):
        return "invalid_numeric"
    if "prediction" not in c and not c.get("withheld"):
        return "missing_coordinate"
    if c.get("withheld"):
        return "withheld_refused"
    if not _finite(c.get("prediction")):
        return "invalid_numeric"
    withheld = unbounded = False
    for k, v in c.items():
        if not k.startswith("interval"):
            continue
        if v is None:
            withheld = True
            continue
        if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(_real(b) for b in v):
            return "invalid_numeric"
        lo, hi = float(v[0]), float(v[1])
        if math.isnan(lo) or math.isnan(hi) or lo > hi or lo == math.inf or hi == -math.inf:
            return "invalid_numeric"  # includes [inf, inf] and [-inf, -inf]
        if not (math.isfinite(lo) and math.isfinite(hi)):
            unbounded = True
    if unbounded:
        return "unbounded_interval"  # takes precedence over an engine-withheld sibling interval
    return "interval_withheld_by_engine" if withheld else "finite_prediction"


def interval_fields_present(c) -> bool:
    return isinstance(c, dict) and any(k.startswith("interval") for k in c)


def strict(obj):
    """Recursively replace non-finite floats (and numpy scalars) by JSON-safe values; non-finite becomes None."""
    if isinstance(obj, dict):
        return {str(k): strict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [strict(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, numbers.Real):
        return float(obj) if math.isfinite(float(obj)) else None
    return obj


def _json_safe(c: dict) -> dict:
    """Strict-JSON copy: infinite interval bounds become null; the state field carries the meaning."""
    out = {}
    for k, v in c.items():
        if k.startswith("interval") and isinstance(v, (list, tuple)):
            out[k] = [float(b) if _finite(b) else None for b in v]
        elif k == "prediction":
            out[k] = float(v) if _finite(v) else None
        else:
            out[k] = v
    return out


def _nonfinite_targets(pq: dict) -> list[str]:
    return [t for t, c in pq["coordinates"].items() if coordinate_state(c) == "invalid_numeric"]


def decide_queries(gw: EvidenceGateway, request: dict, policy: dict | Policy | None = None) -> dict:
    base = gw.decide(request, policy)
    global_refusal = base["verdict"] == "REFUSE" and (
        not base["applicability"].get("request_valid", False)
        or not set(base["reasons"]) <= STIMULUS_ONLY)
    out = {"schema": QUERY_SCOPED_SCHEMA, "scope": "query", "request_decision": base["verdict"],
           "global_refusal": bool(global_refusal), "policy": base["policy"], "queries": []}
    if global_refusal:
        queries = request.get("queries") if isinstance(request, dict) and isinstance(request.get("queries"), list) else []
        for q in queries:
            out["queries"].append({"order": q.get("order") if isinstance(q, dict) else None, "verdict": "REFUSE",
                                   "reasons": ["GLOBAL_REFUSAL", *base["reasons"]], "target_decisions": None,
                                   "prediction": None})
        out |= {"batch_verdict": "REFUSE", "refusal": base["refusal"]}
        return out
    for q in request["queries"]:
        d = gw.decide(dict(request, queries=[q]), policy)
        pq = ((d["prediction"] or {}).get("queries") or [None])[0]
        verdict, reasons = d["verdict"], list(d["reasons"])
        coords = pq.get("coordinates") if isinstance(pq, dict) and isinstance(pq.get("coordinates"), dict) else ({} if pq is None else None)
        if coords is None:  # malformed prediction object: numerical failure, not a scientific refusal
            verdict, reasons, pq, coords = "REFUSE", ["MALFORMED_OUTPUT", *reasons], None, {}
        states = {t: coordinate_state(c) for t, c in coords.items()}
        if pq is not None and any(v == "invalid_numeric" for v in states.values()):
            verdict, reasons = "REFUSE", ["NONFINITE_OUTPUT", *reasons]
        elif any(v == "unbounded_interval" for v in states.values()):
            reasons = [*reasons, "unbounded_interval_coordinates"]
        served = None
        if verdict != "REFUSE" and pq is not None:
            served = dict(pq, coordinates={t: (_json_safe(c) if isinstance(c, dict) else None) for t, c in coords.items()})
        td = d["target_decisions"]
        if verdict == "REFUSE" and isinstance(td, dict):  # a refused query cannot carry non-refused target decisions
            td = {t: dict(v, verdict="REFUSE") for t, v in td.items()}
        out["queries"].append(strict({"order": q.get("order"), "video": q.get("video"), "verdict": verdict,
                                      "reasons": reasons, "coordinate_states": states,
                                      "interval_fields_present": {t: interval_fields_present(c) for t, c in coords.items()},
                                      "target_decisions": td, "prediction": served}))
    worst = "RETAIN"
    for q in out["queries"]:
        worst = _worse(worst, q["verdict"])
    out |= {"batch_verdict": worst, "refusal": None}
    return out
