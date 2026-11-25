"""Aggregate the frozen paired comparisons. No individual errors leave this process."""
import numpy as np
import pandas as pd

from . import calibration as cal
from .ratings import grid_digest, session_count
from .session_models import ARMS, evaluate_folds, protocol
from .session_bootstrap import BootstrapDevice, crossed

CONTRASTS = [("M0","M1"), ("M0","M2"), ("M1","M3"), ("M3","M4"), ("M0","full"), ("full","M1"),
             ("M3","M5"), ("M1","M6"), ("M6","M5"), ("M1","M5"),
             ("M5","M7"), ("M3","M7"), ("M1","M8"), ("M0","M9"),
             ("M7","M10"), ("M3","M10"), ("M5","M10"), ("M9","M11"), ("M8","M12"),
             ("M10","M13"), ("M7","M13"), ("M3","M13"), ("M10","M14"), ("M7","M14"), ("M13","M14"), ("M11","M13"),
             ("M17","M13"), ("M17","M15"), ("M15","M13"), ("M17","M16"), ("M16","M13"),
             ("M13","M18"), ("M10","M18")]
# Cross-visit rest node (CROSS_DAY_REST_FREEZE.md): only these pairs, to bound bootstrap cost.
CROSS_DAY_PAIRS = [("M17","M13"), ("M17","M15"), ("M15","M13"), ("M17","M16"), ("M16","M13"), ("M11","M13"), ("M10","M13")]
NO_EYE = {g: v for g, v in cal.TARGETS.items() if g != "Pupil"}


def score(meta, loss, cfg, device, cross, pairs=None):
    good = np.isfinite(loss[:,0])
    if not (np.isfinite(loss) == good[:,None]).all():
        raise ValueError("unmatched_coordinates")
    m = meta.iloc[np.flatnonzero(good)]
    out = {"ids": m.participant_id.nunique(), "sessions": session_count(m), "queries":len(m),
           "clips": m.video.nunique(), "themes": m.theme.nunique(), "cohort_sessions": m.drop_duplicates(["participant_id","day"]).cohort.value_counts().to_dict(),
           "seen_stimulus_queries":int(m.seen.sum()), "rest_correctable_queries":int(m.rest_used.sum()),
           "query_key_sha256":grid_digest(m), "rest_available_sessions":session_count(m[m.rest_present])}
    if out["ids"] < 5:
        return out | {"status":"insufficient_ids"}
    arms = ARMS[:loss.shape[1]]
    t = m[["participant_id","video","theme"]].reset_index(drop=True).join(pd.DataFrame(loss[good], columns=arms))
    # Retain a single theme only if the actual scored ID/clip cell has unambiguous labeling.
    groups = t.groupby(["participant_id","video"], sort=True)
    cells = groups[list(arms)].mean().join(groups.theme.first()).reset_index()
    agree = t.groupby("video").theme.nunique().le(1).all() and t.theme.ne("").all()
    ids = cells.groupby("participant_id")[list(arms)].mean()
    rng = np.random.default_rng(cfg["seed"])
    sample = rng.integers(0,len(ids),(cfg["bootstrap_draws"],len(ids)))
    out["mae"] = ids.mean().to_dict()
    pairs = {}
    for a,b in [(a, b) for a, b in (pairs or CONTRASTS) if a in arms and b in arms]:
        g = (ids[a]-ids[b]).to_numpy()
        avg = float(g.mean())
        loo = (g.sum()-g)/(len(g)-1)
        paired = {"gain":avg, "percent":100*avg/out["mae"][a] if out["mae"][a] > 0 else None,
                  "id_ci95":np.quantile(g[sample].mean(axis=1),[.025,.975]).tolist(),
                  "improved":int((g>1e-12).sum()), "worsened":int((g< -1e-12).sum()),
                  "tied":int((abs(g)<=1e-12).sum()), "loo_range":[float(loo.min()),float(loo.max())]}
        if cross:
            diffs = (cells[a]-cells[b]).to_numpy()
            paired["id_clip"] = crossed(cells,"video",diffs,cfg,device)
            paired["id_theme"] = crossed(cells,"theme",diffs,cfg,device) if agree else {"status":"ambiguous_or_missing_theme"}
        pairs[f"{a}-{b}"] = paired
    return out | {"status":"scored","comparisons":pairs}


def average(x, axis):
    n = np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis),n,out=np.full(n.shape,np.nan),where=n>0)


def summarize(batches, cfg, device, available):
    result = {}
    for k, parts in batches.items():
        if not parts:
            continue
        m = pd.concat([p[0] for p in parts],verify_integrity=True)
        e = np.concatenate([p[1] for p in parts])
        domains = {"overall":cal.TARGETS}
        if k == cfg["primary_budget"]:
            domains |= {"levels":cal.LEVELS,"changes":cal.CHANGES,"without_respiration":{g:v for g,v in cal.TARGETS.items() if g!="Respiration"},
                        "no_eye":NO_EYE}
            domains |= {g:{g:v} for g,v in cal.TARGETS.items()}
        item = {"finite_scored_coordinates":dict(zip(cal.OUTCOMES,np.isfinite(e[:,0,:]).sum(axis=0).tolist())),
                "modalities_present":[m for m,cc in cal.TARGETS.items()
                                      if np.isfinite(e[:,0,[cal.OUTCOMES.index(c) for c in cc]]).any()]}
        for name, groups in domains.items():
            modal = [average(e[:,:,[cal.OUTCOMES.index(c) for c in cols]],2) for cols in groups.values()]
            loss = average(np.stack(modal,axis=2),2)
            item[name] = score(m,loss,cfg,device,name in ("overall","no_eye"))
            if name == "no_eye":
                item["no_eye_cohorts"] = {f"cohort_{c}":score(m.loc[m.cohort.eq(c)],loss[np.asarray(m.cohort.eq(c))],cfg,device,True)
                                          for c in sorted(m.cohort.unique())}
                keep = np.asarray(m.cohort.astype(str).ne("2"))
                item["no_eye_cohorts"]["excluding_design_cohort"] = score(m.loc[keep],loss[keep],cfg,device,True)
            if name == "overall" and k == cfg["primary_budget"]:
                strata = {f"cohort_{c}":m.cohort.eq(c) for c in sorted(m.cohort.unique())}
                if m.day.nunique() > 1:
                    strata |= {f"day_{d}": m.day.eq(d) for d in sorted(m.day.unique())}
                strata |= {"rest_missing":~m.rest_present,"rest_available":m.rest_present,
                           "excluding_design_cohort":m.cohort.astype(str).ne("2")}
                if available:
                    strata |= {"complete_intersection":m.complete,"partial_only":~m.complete}
                    for modality,cols in cal.TARGETS.items():
                        idx = [cal.OUTCOMES.index(c) for c in cols]
                        strata["missing_"+modality] = ~np.isfinite(e[:,0,idx]).all(axis=1)
                item["strata"] = {s:score(m.loc[mask],loss[np.asarray(mask)],cfg,device,s.startswith("cohort_") or s=="excluding_design_cohort")
                                  for s,mask in strata.items()}
        # Cross-visit rest node: scored after every pre-existing node, so no existing value can change.
        if "prior_day_rest" in m.columns and m.prior_day_rest.any() and e.shape[1] >= len(ARMS):
            keep = np.asarray(m.prior_day_rest, dtype=bool)
            cross_domains = {"overall": cal.TARGETS}
            if k in (0, cfg["primary_budget"]):
                cross_domains |= {"levels": cal.LEVELS, "no_eye": NO_EYE,
                                  **{g: {g: cal.TARGETS[g]} for g in ("EEG", "ECG", "Respiration")}}
            for name, groups in cross_domains.items():
                modal = [average(e[:,:,[cal.OUTCOMES.index(c) for c in cols]],2) for cols in groups.values()]
                loss = average(np.stack(modal,axis=2),2)
                node = score(m.loc[keep], loss[keep], cfg, device,
                             name == "overall" and k in (0, cfg["primary_budget"]), CROSS_DAY_PAIRS)
                if name == "overall":
                    item["cross_day"] = node
                else:
                    item.setdefault("cross_day_domains", {})[name] = node
        result[str(k)] = item
    return result


def evaluate(frame, cfg, task, design, available, use_cuda=False):
    cfg = cfg | protocol()
    device = BootstrapDevice(use_cuda,cfg)
    device.start_sampling()
    try:
        batches, fits, train_union = evaluate_folds(frame,cfg,design,task,available)
        budgets = summarize(batches,cfg,device,available)
    finally:
        device.stop_sampling()
    primary = budgets.get(str(cfg["primary_budget"]),{}).get("overall",{})
    if len({b["overall"]["query_key_sha256"] for b in budgets.values()}) > 1:
        raise ValueError("support_budget_query_drift")
    return {"study":"grouped_exposed_development", "task":task, "design":design,
            "population":"available" if available else "strict","fits":fits,
            "train_id_union_across_folds":train_union, "budgets":budgets, "device":device.receipt,
            "evaluated_sessions":primary.get("sessions",0) if primary.get("status")=="scored" else 0,
            "all_folds_scored":len(fits)==cfg["outer_folds"] and all(f["status"]=="scored" for f in fits),
            "rest_fitted_all_folds":bool(fits) and all(f.get("rest_fit") for f in fits) and primary.get("rest_correctable_queries",0)>0,
            "sage_tuned_all_folds":bool(fits) and all(f.get("tuning_ids",0)>0 for f in fits)}
