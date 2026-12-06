"""NEXUS decision-value study (frozen in FREEZE_NEXUS_DECISION.md). One run; aggregates only.

    F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe -B decision_study.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent / "physio_dynamics"))
sys.path.insert(0, str(HERE.parent / "omega_predict"))
from physiotrust import engine as E  # noqa: E402
from physiotrust import campaign_e13 as C13, campaign_e16 as C16, campaign_e6_e7 as C67  # noqa: E402
from physiotrust.method import session_models as sm  # noqa: E402

import run_dynamics as D  # noqa: E402  (pinned cache loader only)

OUT = HERE / "NEXUS_DECISION_RESULTS.json"
K, SEED, J = C16.K, 20261206, len(E.TARGETS)
R_STAR, A_STAR = 0.10, 0.30
GRID = np.concatenate([[0.0], np.geomspace(1e-3, 50, 600)])
MOD_IDX = C13.MOD_IDX
MOD_OF = np.empty(J, dtype=object)
for _m, _ix in MOD_IDX.items():
    MOD_OF[_ix] = _m
SIMPLE = ("GLOBAL", "EQ_COORD", "EQ_MOD")
POLICIES = ("REVIEW", "POINT", "GLOBAL", "EQ_COORD", "EQ_MOD", "E19", "NEXUS", "NEXUS_SHUF")


def drecs(pop, test):
    """Signed M18 residual forecasts at budget 5 for each held session (same session and query logic as C13.records)."""
    residual, _ = pop.residualize(test)
    stim = pd.Series(True, index=test.index)
    out = []
    for support, q in C67.day_sessions(test, stim, stim, True, target_day=C13.TARGET_DAY):
        q = q[residual.loc[q.index].notna().any(axis=1)]
        if q.empty:
            continue
        _, shift, diag = E._session_core(pop, support, q, residual, (0, K))
        y = residual.loc[q.index].to_numpy(dtype=float)
        p = np.broadcast_to(np.asarray(shift[K], dtype=float), y.shape).copy()
        out.append({"pid": str(q.participant_id.iloc[0]), "y": y, "p": p,
                    "loo": {K: diag[K][0]}, "raw": {K: diag[K][1]}})
    return out


def shapes(recs, tau, tau_raw, c, rng):
    eq_mod = np.empty(J)
    for m, ix in MOD_IDX.items():
        eq_mod[ix] = np.mean(tau[ix])
    sig = [np.asarray(C16.sigma(r, tau, tau_raw), float) for r in recs]
    perm = rng.permutation(len(recs))
    return [{"GLOBAL": np.ones(J), "EQ_COORD": np.asarray(tau, float), "EQ_MOD": eq_mod,
             "E19": sig[i] * np.asarray(c, float), "NEXUS": sig[i], "NEXUS_SHUF": sig[perm[i]]}
            for i in range(len(recs))]


def counts(rec, h, cols=None):
    """(eligible, acted, wrong, half-width sum) for one session at half-widths h (J,) on columns cols."""
    y, p = rec["y"], rec["p"]
    if cols is not None:
        y, p, h = y[:, cols], p[:, cols], h[cols]
    ok = np.isfinite(y) & np.isfinite(p)
    act = ok & (np.abs(p) > h)
    wrong = act & ~(np.sign(p) == np.sign(y)) | (act & (y == 0))
    hw = np.broadcast_to(h, y.shape)
    return int(ok.sum()), int(act.sum()), int(wrong.sum()), float(np.where(ok, hw, 0).sum())


def rates(rows):
    """Participant-balanced action rate, risk and mean half-width from per-participant (n, acted, wrong, hw)."""
    a = np.array(rows, float)
    a = a[a[:, 0] > 0]
    act = np.mean(a[:, 1] / a[:, 0])
    wr = np.mean(a[:, 2] / a[:, 0])
    return {"action": float(act), "risk": float(wr / act) if act > 0 else 0.0, "review": float(1 - act),
            "half_width": float(np.mean(a[:, 3] / a[:, 0]))}


def choose(recs, shp, pol, cols, target, kind):
    """Multiplier on GRID chosen on CAL (matched risk: smallest m with risk <= R*; matched action: largest m with
    action >= A*)."""
    best = None
    for m in GRID:
        r = rates([counts(rec, m * s[pol], cols) for rec, s in zip(recs, shp)])
        if kind == "risk" and r["risk"] <= target:
            return float(m)
        if kind == "action" and r["action"] >= target:
            best = float(m)
    return best if best is not None else (float(GRID[-1]) if kind == "risk" else 0.0)


def multipliers(cal_r, cal_s, kind):
    target = R_STAR if kind == "risk" else A_STAR
    out = {}
    for pol in ("GLOBAL", "EQ_COORD", "EQ_MOD", "E19"):
        out[pol] = np.full(J, choose(cal_r, cal_s, pol, None, target, kind))
    for pol in ("NEXUS", "NEXUS_SHUF"):
        v = np.empty(J)
        for m, ix in MOD_IDX.items():
            v[ix] = choose(cal_r, cal_s, pol, ix, target, kind)
        out[pol] = v
    return out


def fold(args):
    f, frame, outer = args
    warnings.simplefilter("ignore")
    t = time.perf_counter()
    cfg = E.config()
    train, held = frame[outer != f], frame[outer == f]
    split = sm.folds(train, 3, "e16-split", cfg["seed"])
    fit, cal_ = train[split != 0], train[split == 0]
    pop_s = C67.DayPopulation(fit, cfg, C16.DAY)
    tau, tau_raw, c = C16.fit_score_function(fit, cfg)
    cal_r, held_r = drecs(pop_s, cal_), drecs(pop_s, held)
    rng = np.random.default_rng(SEED + int(f))
    cal_s, held_s = shapes(cal_r, tau, tau_raw, c, rng), shapes(held_r, tau, tau_raw, c, rng)
    res = {}
    for kind in ("risk", "action"):
        mult = multipliers(cal_r, cal_s, kind)
        cal_rates = {p: rates([counts(r, mult[p] * s[p]) for r, s in zip(cal_r, cal_s)]) for p in mult}
        rows = {p: [counts(r, mult[p] * s[p]) for r, s in zip(held_r, held_s)] for p in mult}
        rows["POINT"] = [counts(r, np.zeros(J)) for r in held_r]
        rows["REVIEW"] = [counts(r, np.full(J, np.inf))[:3] + (0.0,) for r in held_r]
        res[kind] = {"mult": {p: v.tolist() for p, v in mult.items()}, "cal": cal_rates, "rows": rows}
    return {"fold": int(f), "pids": [r["pid"] for r in held_r], "cal_pids": len({r["pid"] for r in cal_r}),
            "res": res, "seconds": round(time.perf_counter() - t, 1)}


def boot(rows_by_pol, a, b, key, reps=2000):
    """Participant bootstrap of rates(a)[key] - rates(b)[key]; rows are aligned by participant."""
    ra, rb = np.array(rows_by_pol[a], float), np.array(rows_by_pol[b], float)
    rng = np.random.default_rng(SEED)
    n = len(ra)
    d = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        d.append(rates(ra[i])[key] - rates(rb[i])[key])
    est = rates(ra)[key] - rates(rb)[key]
    return {"diff": est, "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}


def main():
    t0 = time.perf_counter()
    frame, _, sha = D.load()
    outer = sm.folds(frame, 4, "session-outer", E.config()["seed"])
    with get_context("spawn").Pool(4) as pool:
        parts = pool.map(fold, [(f, frame, outer) for f in sorted(outer.unique())])
    pids = [p for part in parts for p in part["pids"]]
    assert len(pids) == len(set(pids)), "each participant held once"
    doc = {"freeze": "FREEZE_NEXUS_DECISION.md",
           "freeze_sha256": hashlib.sha256((HERE / "FREEZE_NEXUS_DECISION.md").read_bytes()).hexdigest(),
           "code_sha256": hashlib.sha256((HERE / "decision_study.py").read_bytes()).hexdigest(),
           "cache_sha256": sha, "data_role": "exposed development evidence (local Day-1, already used)",
           "participants": len(pids), "R_star": R_STAR, "A_star": A_STAR,
           "fold_seconds": [p["seconds"] for p in parts]}
    for kind in ("risk", "action"):
        rows = {p: [r for part in parts for r in part["res"][kind]["rows"][p]] for p in POLICIES}
        held = {p: rates(rows[p]) for p in POLICIES}
        cal_action = {p: float(np.mean([part["res"][kind]["cal"][p]["action"] for part in parts])) for p in SIMPLE}
        ref = max(SIMPLE, key=lambda p: cal_action[p])
        doc[kind] = {"held": held, "reference": ref, "reference_choice_cal_action": cal_action,
                     "multipliers_by_fold": [part["res"][kind]["mult"] for part in parts],
                     "nexus_vs_ref": {k: boot(rows, "NEXUS", ref, k) for k in ("review", "risk", "half_width")},
                     "nexus_vs_shuf": {k: boot(rows, "NEXUS", "NEXUS_SHUF", k) for k in ("action", "risk")},
                     "vs_ref": {p: {k: boot(rows, p, ref, k) for k in ("review", "risk")} for p in POLICIES if p != ref}}
    r = doc["risk"]
    ref_review = r["held"][r["reference"]]["review"]
    gain = (r["held"]["NEXUS"]["review"] <= 0.80 * ref_review
            and r["nexus_vs_ref"]["review"]["ci95"][1] < 0
            and r["held"]["NEXUS"]["risk"] <= R_STAR + 0.02
            and r["nexus_vs_shuf"]["action"]["ci95"][0] > 0)
    doc["decision"] = "nexus_decision_gain" if gain else "no_decision_gain"
    doc["seconds_total"] = round(time.perf_counter() - t0, 1)
    OUT.write_bytes((json.dumps(D.finite(doc), indent=1, allow_nan=False) + "\n").encode("utf-8"))
    print(json.dumps({"decision": doc["decision"], "risk": r["held"], "reference": r["reference"]}, indent=1))
    print("sha256", hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
