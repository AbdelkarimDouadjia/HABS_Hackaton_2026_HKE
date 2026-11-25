"""Evaluation code shared by the local study (C2) and the eye-free cloud package (FREEZE_E3_E5.md).

Everything here consumes an eye-free feature table (the output of physiotrust/raw, or a legacy table passed through
engine.strip_eye) and returns aggregate statistics only. Functions:

- `held(frame)`: outer session folds as in the published reliability stage; per fold the engine is fitted on the other
  folds (population model plus its 3-fold reliability calibration) and evaluated on the held sessions.
- `parity_node(...)`: the held records summarized exactly as the published H100 reliability stage summarizes its own
  (errors at budgets 0/3/5/10, budget-5 scales). Comparable key by key with the historical receipt.
- `budget_nodes(...)`: the frozen E2 summary at every budget 0/1/3/5/10 on budget-matched queries, with the flag
  endpoint and the frozen rules (run_local.py logic, moved here unchanged).
- `one_slot_contrast(...)`: the pre-registered primary E4 contrast (point-error equivalence at one slot within a
  margin, and the personal-versus-global interval gain at one slot).
- `loco(frame, cohort)`: leave-one-cohort-out: the engine is fitted and calibrated on the other cohorts only, then
  evaluated on the held cohort's Day-2 sessions with that person's own chronological support.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import engine as E
from . import reliability as rel
from .method import reliability_intervals as ri
from .method import session_models as sm

OUTER_FOLDS = 4
NONINFERIORITY_MARGIN = 0.01  # normalized-MAE units; frozen in FREEZE_E3_E5.md before any cloud evaluation
MIN_HELD_COHORT_IDS = 8
HIST_BUDGETS = (0, 3, 5, 10)


def held(frame: pd.DataFrame, seed: int | None = None):
    """Held-ID evaluation records and per-fold calibrations (the engine's own fit path, nothing else)."""
    cfg = E.config()
    assert cfg["outer_folds"] == OUTER_FOLDS
    outer = sm.folds(frame, OUTER_FOLDS, "session-outer", cfg["seed"] if seed is None else seed)
    records, calib = [], {}
    for f in sorted(outer.unique()):
        eng = E.Engine()
        eng.fit(frame[outer != f])
        recs = E.evaluation_records(eng.population, frame[outer == f])
        for r in recs:
            r["fold"] = int(f)
        records += recs
        calib[int(f)] = eng.calibration
    return records, calib


def parity_node(records, calib, frame):
    """Summarize as the published stage does (err at 0/3/5/10, budget-5 scales and multipliers)."""
    view = []
    for f in sorted(calib):
        rs = [r for r in records if r["fold"] == f]
        c = calib[f][ri.DECISION_BUDGET]
        sig = [rel.scales(r["loo"][5], r["raw"][5], c["tau"], c["tau_raw"]) for r in rs]
        perm = ri.derange(len(rs))
        mult = dict(c["mult"])
        for lv in rel.LEVELS:  # as the published calibrate(): the wrong-person arm uses the personal multiplier
            mult[("shuffled", lv)] = mult[("personal", lv)]
        for i, r in enumerate(rs):
            view.append({"pid": r["pid"], "index": r["index"], "err": {k: r["err"][k] for k in HIST_BUDGETS},
                         "mult": mult, "fold": f, "sigma": dict(sig[i], shuffled=sig[perm[i]]["personal"])})
    ids = ri.id_table(view)
    caps = sum(int(calib[f][ri.DECISION_BUDGET]["caps"]) for f in calib)
    node = ri._finite(ri.summarize(ids, frame, caps, []))
    node.pop("folds", None)
    return node


def budget_view(records, calib, k):
    """Records shaped for the frozen summarizer, with the budget-k errors in the decision slot (as run_local.py)."""
    view = []
    for f in sorted({r["fold"] for r in records}):
        rs = [r for r in records if r["fold"] == f]
        c = calib[f][k]
        sig = [rel.scales(r["loo"][k], r["raw"][k], c["tau"], c["tau_raw"]) for r in rs]
        perm = ri.derange(len(rs))
        mult = dict(c["mult"])
        for lv in rel.LEVELS:
            mult[("shuffled", lv)] = mult[("personal", lv)]
        thr = float(np.quantile(c["calibration_scores"], E.CAUTION_QUANTILE))
        for i, r in enumerate(rs):
            mask = np.ones_like(r["err"][0], dtype=bool)
            for kk in rel.BUDGETS:
                mask &= np.isfinite(r["err"][kk])
            errm = {kk: np.where(mask, r["err"][kk], np.nan) for kk in rel.BUDGETS}
            err = {0: errm[0], 3: errm[3], 5: errm[k], 10: errm[10]}
            view.append({"pid": r["pid"], "index": r["index"], "err": err, "mult": mult, "fold": f,
                         "sigma": dict(sig[i], shuffled=sig[perm[i]]["personal"]), "threshold": thr,
                         "removed": int((~mask & np.isfinite(r["err"][k])).sum()),
                         "usable_support": r["usable_support"][k]})
    return view


def flag_endpoint(view, ids):
    thr = {r["pid"]: r["threshold"] for r in view}
    pids = sorted(ids)
    flagged = np.array([ids[p][("score", "personal")] > thr[p] for p in pids])
    loss = np.array([ids[p]["L5"] for p in pids])

    def diff(ix):
        f, l = flagged[ix], loss[ix]
        return (l[f].mean() - l[~f].mean()) if f.any() and (~f).any() else np.nan

    full = diff(np.arange(len(pids)))
    sample = np.random.default_rng(ri.SEED).integers(0, len(pids), (ri.DRAWS, len(pids)))
    boot = np.array([diff(ix) for ix in sample])
    ok = np.isfinite(boot)
    return {"share_flagged": float(flagged.mean()), "ids_flagged": int(flagged.sum()),
            "mae_flagged": float(loss[flagged].mean()) if flagged.any() else None,
            "mae_unflagged": float(loss[~flagged].mean()) if (~flagged).any() else None,
            "flagged-unflagged": float(full) if np.isfinite(full) else None,
            "id_ci95": np.quantile(boot[ok], [.025, .975]).tolist() if ok.any() else None,
            "skipped_draws": int((~ok).sum())}


def rules(node, flag, k):
    iv = node["intervals"]

    def pos(g):
        return g["gain"] is not None and g["id_ci95"] is not None and g["gain"] > 0 and g["id_ci95"][0] > 0

    c = all(iv[lv]["global"]["coverage"] >= int(lv) / 100 - .05 for lv in ("80", "90"))
    p = all(iv[lv]["personal"]["coverage"] >= int(lv) / 100 - .05 and pos(iv[lv]["global-personal"]) for lv in ("80", "90"))
    s = node["selective"]["random-personal_aurc"]
    f = pos(s) and flag["flagged-unflagged"] is not None and flag["id_ci95"] is not None and \
        flag["flagged-unflagged"] > 0 and flag["id_ci95"][0] > 0
    return {"C_calibrated": bool(c), "P_personal": bool(p) if k else False, "F_flag": bool(f) if k else False}


def budget_nodes(records, calib, frame):
    """The frozen E2 summary at every budget (identical to run_local.py, which produced RESULTS_E1_E2.json)."""
    out = {}
    for k in rel.BUDGETS:
        view = budget_view(records, calib, k)
        ids = ri.id_table(view)
        node = ri._finite(ri.summarize(ids, frame, sum(calib[f][k]["caps"] for f in calib), []))
        node.pop("acquisition", None)
        node.pop("folds", None)
        flag = ri._finite(flag_endpoint(view, ids))
        out[str(k)] = {"node": node, "flag": flag, "rules": rules(node, flag, k),
                       "values_removed_by_budget_matching": int(sum(r["removed"] for r in view)),
                       "mean_usable_support_clips": float(np.mean([r["usable_support"] for r in view])),
                       "calibration_ids_per_fold": [int(calib[f][k]["calibration_ids"]) for f in sorted(calib)],
                       "scale_fallbacks": int(sum(calib[f][k]["fallbacks"] for f in calib))}
    return out


def usable_support(records):
    """Actual usable support observations behind each nominal budget (sessions, not slots)."""
    out = {}
    for k in rel.BUDGETS:
        counts = np.array([r["usable_support"][k] for r in records])
        out[str(k)] = {"sessions": int(len(counts)), "mean": float(counts.mean()) if len(counts) else None,
                       "sessions_with_zero": int((counts == 0).sum()),
                       "sessions_below_nominal": int((counts < k).sum()),
                       "histogram": {str(int(v)): int((counts == v).sum()) for v in np.unique(counts)}}
    return out


def one_slot_contrast(records, calib, margin=NONINFERIORITY_MARGIN):
    """Primary E4 contrast on budget-matched queries.

    accuracy: d = MAE(1 slot) - MAE(0 slots), mean of per-ID means; 90% ID-bootstrap interval (two one-sided 5% tests);
              equivalence holds when the whole interval lies inside (-margin, +margin).
    reliability: global-minus-personal 90% interval score at 1 slot, with its 95% ID-bootstrap interval.
    """
    view = budget_view(records, calib, 1)
    ids = ri.id_table(view)
    pids = sorted(ids)
    d = np.array([ids[p]["L5"] - ids[p]["L0"] for p in pids])
    g = np.array([ids[p][("isc", "global", .90)] - ids[p][("isc", "personal", .90)] for p in pids])
    sample = np.random.default_rng(ri.SEED).integers(0, len(pids), (ri.DRAWS, len(pids)))
    d_boot = np.array([d[ix].mean() for ix in sample])
    g_boot = np.array([g[ix].mean() for ix in sample])
    d90 = np.quantile(d_boot, [.05, .95]).tolist()
    g95 = np.quantile(g_boot, [.025, .975]).tolist()
    equivalent = bool(-margin < d90[0] and d90[1] < margin)
    interval_gain = bool(g.mean() > 0 and g95[0] > 0)
    return {"ids": len(pids), "margin": margin,
            "accuracy": {"mae_0": float(np.mean([ids[p]["L0"] for p in pids])),
                         "mae_1": float(np.mean([ids[p]["L5"] for p in pids])),
                         "difference_1_minus_0": float(d.mean()), "id_ci90": d90, "equivalent_within_margin": equivalent},
            "reliability": {"global_minus_personal_isc90": float(g.mean()), "id_ci95": g95, "positive": interval_gain},
            "reliability_before_accuracy": bool(equivalent and interval_gain)}


def loco(frame: pd.DataFrame, cohort: str, budgets=(0, 1, 5, 10)):
    """Hold out one cohort entirely: population model, normalization, penalty selection and the reliability calibration
    see only the other cohorts. The held person contributes only their own chronological support (order <= 10)."""
    cohorts = frame.cohort.astype(str)
    train, test = frame[cohorts != cohort], frame[cohorts == cohort]
    eng = E.Engine()
    try:
        eng.fit(train)
    except E.EngineError as err:
        return {"status": "training_refused", "code": err.code}
    recs = E.evaluation_records(eng.population, test)
    ids_held = len({r["pid"] for r in recs})
    seen = set(train.video)
    q_index = np.concatenate([r["index"] for r in recs]) if recs else np.array([], dtype=int)
    base = {"held_ids": ids_held, "held_sessions": len(recs), "training_ids": int(train.participant_id.nunique()),
            "training_cohorts": sorted(set(cohorts[cohorts != cohort])),
            "query_video_seen_in_training_share": (float(test.loc[q_index, "video"].isin(seen).mean())
                                                   if len(q_index) else None),
            "conformal_cap_hits": {str(k): int(eng.calibration[k]["caps"]) for k in rel.BUDGETS}}
    if ids_held < MIN_HELD_COHORT_IDS:
        return base | {"status": "insufficient_held_ids", "minimum": MIN_HELD_COHORT_IDS}
    for r in recs:
        r["fold"] = 0
    calib = {0: eng.calibration}
    nodes = {}
    for k in budgets:
        view = budget_view(recs, calib, k)
        ids = ri.id_table(view)
        node = ri._finite(ri.summarize(ids, test, int(eng.calibration[k]["caps"]), []))
        node.pop("acquisition", None)
        node.pop("folds", None)
        flag = ri._finite(flag_endpoint(view, ids))
        nodes[str(k)] = {"node": node, "flag": flag, "rules": rules(node, flag, k),
                         "mean_usable_support_clips": float(np.mean([r["usable_support"] for r in view]))}
    evaluable = {k: int(v["node"]["ids"]) for k, v in nodes.items()}
    if min(evaluable.values()) < MIN_HELD_COHORT_IDS:  # IDs with finite budget-matched queries, at every budget
        return base | {"status": "insufficient_held_ids", "minimum": MIN_HELD_COHORT_IDS, "evaluable_ids": evaluable}
    return base | {"status": "scored", "budgets": nodes}
