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

from ..gateway import EvidenceGateway, Policy, _worse

QUERY_SCOPED_SCHEMA = "physiotrust.decision.query_scoped/1"
STIMULUS_ONLY = frozenset(("UNSEEN_STIMULUS_DISALLOWED",))


def _nonfinite_targets(pq: dict) -> list[str]:
    bad = []
    for t, c in pq["coordinates"].items():
        if "withheld" in c:
            continue
        if c.get("prediction") is None or any(k.startswith("interval") and c[k] is None for k in c):
            bad.append(t)
    return bad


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
        if pq is not None and _nonfinite_targets(pq):
            verdict, reasons = "REFUSE", ["NONFINITE_OUTPUT", *reasons]
        out["queries"].append({"order": q.get("order"), "video": q.get("video"), "verdict": verdict,
                               "reasons": reasons, "target_decisions": d["target_decisions"],
                               "prediction": None if verdict == "REFUSE" else pq})
    worst = "RETAIN"
    for q in out["queries"]:
        worst = _worse(worst, q["verdict"])
    out |= {"batch_verdict": worst, "refusal": None}
    return out
