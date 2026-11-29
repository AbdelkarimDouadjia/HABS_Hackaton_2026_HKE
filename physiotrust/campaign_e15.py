"""Campaign E15: what remains of individual physiological response after stimulus, session and acquisition.

FREEZE_E15.md. Cross-fitted stimulus residuals (R) and a retrospective variant conditional on the trial's own ratings
(R+); within-session (early vs late) and cross-day persistence with cohort x day centering, participant-cluster
bootstrap and within-cohort wrong-donor permutation; acquisition dependence by E13 gain class; and a covariance-
preserving null for discrete person-level structure. Runs on the HABS organizer mount only after explicit owner
approval. Outputs aggregates only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import campaign_e6_e7 as C67
from . import cloud
from . import engine as E
from .method import reliability_intervals as ri
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e15_study.json"
COVERAGE = "PHYSIOTRUST_E15_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8
TARGETS = list(E.TARGETS)
INVARIANT = ("heart_rate_change", "rr_mad", "resp_late_amp_ratio")
EXPOSED = tuple(t for t in TARGETS if t not in INVARIANT)
FOLDS, SHRINK, MIN_TRIALS, MIN_PEOPLE = 5, 5.0, 8, 40
BOOT, PERM, SEED = 2000, 2000, 15
ALPHA = 0.005  # Bonferroni over 10 targets
WS_MIN = 0.1
GMM_K, GMM_INIT, NULL_SIMS, ARI_MIN = 4, 10, 200, 0.5
POWER_SIMS = 50  # A1
MIN_FINITE = 0.95  # A2: H2 is also 'unstable' if fewer than 95% of joint resamples give a finite delta
UNSTABLE_SHARE = 0.05  # A1: H2 is 'unstable' if a target's bootstrap rho_ws <= 0.1 in more than 5% of resamples


def code_manifest() -> dict:
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E15.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


# ================================================================= residuals (cross-fitted by participant)
def _stimulus_mean(train: pd.DataFrame, rows: pd.DataFrame, t: str) -> np.ndarray:
    ok = train[t].notna()
    tr = train[ok]
    glob = float(tr[t].mean()) if len(tr) else 0.0
    vid = tr.groupby("video")[t].agg(["mean", "count"])
    theme = tr.groupby("theme")[t].mean()
    th = rows.theme.map(theme).fillna(glob).to_numpy(float)
    vm = rows.video.map(vid["mean"]).to_numpy(float)
    n = rows.video.map(vid["count"]).fillna(0).to_numpy(float)
    w = n / (n + SHRINK)
    return np.where(np.isfinite(vm), w * vm + (1 - w) * th, th)


def residuals(f: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(R, R+) normalized residual tables aligned with f.index."""
    scale = dict(zip(TARGETS, sm.scale_for(f)))
    folds = sm.folds(f, FOLDS, "e15-residual", cfg["seed"])
    R = pd.DataFrame(np.nan, index=f.index, columns=TARGETS)
    RP = pd.DataFrame(np.nan, index=f.index, columns=TARGETS)
    rat = f[X.RATINGS].astype(float)
    valid = rat.notna().all(axis=1) & rat.ge(1).all(axis=1) & rat.le(9).all(axis=1)
    for k in sorted(folds.unique()):
        tr, te = f[folds != k], f[folds == k]
        for t in TARGETS:
            r_te = (te[t].to_numpy(float) - _stimulus_mean(tr, te, t)) / scale[t]
            R.loc[te.index, t] = r_te
            r_tr = (tr[t].to_numpy(float) - _stimulus_mean(tr, tr, t)) / scale[t]
            m = np.isfinite(r_tr) & valid.loc[tr.index].to_numpy()
            if m.sum() < 30:
                continue
            Xtr = np.column_stack([np.ones(m.sum()), rat.loc[tr.index].to_numpy(float)[m]])
            beta, *_ = np.linalg.lstsq(Xtr, r_tr[m], rcond=None)
            vt = valid.loc[te.index].to_numpy()
            Xte = np.column_stack([np.ones(len(te)), np.nan_to_num(rat.loc[te.index].to_numpy(float))])
            RP.loc[te.index, t] = np.where(vt, r_te - Xte @ beta, np.nan)
    return R, RP


# ================================================================= session tables
def session_table(f: pd.DataFrame, res: pd.Series) -> pd.DataFrame:
    """Per session with >= MIN_TRIALS finite residuals: early/late/odd/even/all means (internal only)."""
    d = pd.DataFrame({"pid": f.participant_id.astype(str), "day": f.day.astype(int), "cohort": f.cohort.astype(str),
                      "order": f.order.astype(float), "r": res.to_numpy(float)}).dropna(subset=["r"])
    out = []
    for (pid, day), g in d.groupby(["pid", "day"], sort=True):
        if len(g) < MIN_TRIALS:
            continue
        g = g.sort_values("order")
        h = len(g) // 2
        v = g.r.to_numpy()
        out.append({"pid": pid, "day": day, "cohort": g.cohort.iloc[0], "early": v[:h].mean(), "late": v[h:].mean(),
                    "odd": v[0::2].mean(), "even": v[1::2].mean(), "all": v.mean(), "sd": v.std(ddof=1)})
    return pd.DataFrame(out, columns=["pid", "day", "cohort", "early", "late", "odd", "even", "all", "sd"])


def _center(s: pd.DataFrame, cols) -> pd.DataFrame:
    s = s.copy()
    for c in cols:
        s[c] = s[c] - s.groupby(["cohort", "day"])[c].transform("mean")
    return s


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def _sb(r: float) -> float:
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan


class Sessions:
    """Array view of a session table for fast participant-cluster resampling (identical estimands to the spec)."""

    def __init__(self, s: pd.DataFrame):
        self.n = len(s)
        self.v = {c: s[c].to_numpy(float) for c in ("early", "late", "odd", "even", "all")}
        self.group = pd.factorize(s.cohort.astype(str) + "|" + s.day.astype(str))[0]
        self.day = s.day.to_numpy(int)
        pids, self.pcode = np.unique(s.pid.to_numpy(), return_inverse=True)
        self.np = len(pids)
        self.rows = [np.flatnonzero(self.pcode == i) for i in range(self.np)]
        self.pids = pids
        self.d1 = np.full(self.np, -1)
        self.d2 = np.full(self.np, -1)
        self.d3 = np.full(self.np, -1)
        for i, r in enumerate(self.rows):
            for k in r:
                if self.day[k] == 1:
                    self.d1[i] = k
                elif self.day[k] == 2:
                    self.d2[i] = k
                elif self.day[k] == 3:
                    self.d3[i] = k
        self.cohort_of_person = np.array([s.cohort.astype(str).to_numpy()[r[0]] for r in self.rows]) if self.np else np.array([])

    def stats(self, pick=None, center=True) -> dict:
        pick = np.arange(self.np) if pick is None else pick
        idx = np.concatenate([self.rows[i] for i in pick]) if len(pick) else np.array([], int)
        val = {}
        for c, x in self.v.items():
            y = x[idx]
            if center and len(idx):
                g = self.group[idx]
                m = np.bincount(g, weights=y, minlength=g.max() + 1) / np.maximum(np.bincount(g, minlength=g.max() + 1), 1)
                y = y - m[g]
            val[c] = y
        ws, oe = _sb(_corr(val["early"], val["late"])), _sb(_corr(val["odd"], val["even"]))
        offsets = np.cumsum([0] + [len(self.rows[i]) for i in pick])
        a, b = [], []
        for j, i in enumerate(pick):
            if self.d1[i] >= 0 and self.d2[i] >= 0:
                r = self.rows[i]
                a.append(val["all"][offsets[j] + int(np.flatnonzero(r == self.d1[i])[0])])
                b.append(val["all"][offsets[j] + int(np.flatnonzero(r == self.d2[i])[0])])
        cd = _corr(a, b) if len(a) >= 3 else np.nan
        cov = float(np.cov(a, b)[0, 1]) if len(a) >= 3 else np.nan
        # matched within-session reliability: Day-1/Day-2 sessions of the paired people only (A1, descriptive)
        me, ml, c2, c3 = [], [], [], []
        for j, i in enumerate(pick):
            r = self.rows[i]
            for d in (self.d1[i], self.d2[i]):
                if self.d1[i] >= 0 and self.d2[i] >= 0:
                    k = offsets[j] + int(np.flatnonzero(r == d)[0])
                    me.append(val["early"][k])
                    ml.append(val["late"][k])
            if self.d2[i] >= 0 and self.d3[i] >= 0:
                c2.append(val["all"][offsets[j] + int(np.flatnonzero(r == self.d2[i])[0])])
                c3.append(val["all"][offsets[j] + int(np.flatnonzero(r == self.d3[i])[0])])
        return {"ws": ws, "oe": oe, "cd": cd, "cov": cov, "people_both_days": int(len(a)), "sessions": int(len(idx)),
                "ws_matched": _sb(_corr(me, ml)), "cd_day2_day3": _corr(c2, c3) if len(c2) >= 3 else np.nan,
                "people_day2_day3": int(len(c2)), "_a": np.asarray(a), "_b": np.asarray(b)}


def stats(s: pd.DataFrame, center: bool = True) -> dict:
    """rho_ws (early/late, Spearman-Brown), rho_ws odd/even, rho_cd (Day 1 vs Day 2), cov_cd."""
    out = Sessions(s).stats(center=center)
    return {k: v for k, v in out.items() if not k.startswith("_")}


def _q(v) -> list:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if len(v) else [None, None]


def analyse_target(s: pd.DataFrame, rng_seed: int, picks=None, people=None, full: bool = True) -> dict:
    """Point statistics; with `picks` (BOOT x people global indices) the joint participant bootstrap (A1)."""
    rng = np.random.default_rng(rng_seed)
    S_ = Sessions(s)
    point = S_.stats()
    raw = S_.stats(center=False)
    res = {"rho_ws": point["ws"], "rho_ws_odd_even": point["oe"], "rho_ws_matched": point["ws_matched"],
           "rho_cd": point["cd"], "rho_cd_uncentered": raw["cd"], "cov_cd": point["cov"],
           "rho_cd_day2_day3": point["cd_day2_day3"], "people_day2_day3": point["people_day2_day3"],
           "people_both_days": point["people_both_days"], "sessions": point["sessions"]}
    res["session_specific_share"] = ((1 - point["cd"] / point["ws"]) if (np.isfinite(point["ws"]) and point["ws"] > WS_MIN
                                                                        and np.isfinite(point["cd"])) else None)
    if not full or S_.np == 0:
        return res
    local = {pid: i for i, pid in enumerate(S_.pids)}
    to_local = np.array([local.get(pid, -1) for pid in people])
    boot = []
    for row in picks:
        lp = to_local[row]
        boot.append(S_.stats(lp[lp >= 0]))
    bws = np.array([b["ws"] for b in boot], float)
    bcd = np.array([b["cd"] for b in boot], float)
    a, b = point["_a"], point["_b"]
    p = None
    if np.isfinite(point["cd"]):
        both = np.flatnonzero((S_.d1 >= 0) & (S_.d2 >= 0))
        coh = S_.cohort_of_person[both]
        perm = np.empty(PERM)
        for i in range(PERM):
            bb = b.copy()
            for k in np.unique(coh):
                ix = np.flatnonzero(coh == k)
                bb[ix] = bb[rng.permutation(ix)]
            perm[i] = _corr(a, bb)
        p = float((1 + np.sum(perm >= point["cd"])) / (1 + np.isfinite(perm).sum()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bS = np.where(bws > WS_MIN, 1 - bcd / bws, np.nan)
    res |= {"rho_ws_ci95": _q(bws), "rho_cd_ci95": _q(bcd), "rho_cd_perm_p": p,
            "session_specific_share_ci95": _q(bS), "ws_at_or_below_min_share": float(np.mean(~(bws > WS_MIN))),
            "_boot_S": bS}
    return res


def _profiles(tabs: dict, targets: list, day=None) -> np.ndarray:
    cols = []
    for t in targets:
        c = _center(tabs[t], ["all"])
        if day is None:
            m = c[c.day.isin([1, 2])].pivot_table(index="pid", columns="day", values="all")
            m = m.dropna()
            cols.append(m.mean(axis=1).rename(t))
        else:
            cols.append(c[c.day == day].set_index("pid")["all"].rename(t))
    P = pd.concat(cols, axis=1).dropna()
    return ((P - P.mean()) / P.std(ddof=0).replace(0, 1)).to_numpy(float)


def _best_gmm(Z):
    from sklearn.mixture import GaussianMixture
    fits = [GaussianMixture(k, covariance_type="full", n_init=GMM_INIT, random_state=SEED).fit(Z)
            for k in range(1, GMM_K + 1)]
    bic = [g.bic(Z) for g in fits]
    kb = int(np.argmin(bic)) + 1
    return kb, bic[0] - min(bic[1:]), fits[kb - 1]


def structure(tabs: dict, targets: list) -> dict:
    from sklearn.metrics import adjusted_rand_score
    Z = _profiles(tabs, targets)
    if len(Z) < 3 * GMM_K * len(targets):
        return {"status": "insufficient_people", "people": int(len(Z))}
    kb, gain, fit = _best_gmm(Z)
    rng = np.random.default_rng(SEED)
    mu, cov = Z.mean(axis=0), np.cov(Z, rowvar=False)
    null = [_best_gmm(rng.multivariate_normal(mu, cov, size=len(Z)))[1] for _ in range(NULL_SIMS)]
    thr = float(np.quantile(null, .95))
    # A1 power check: two equal clusters 2 SD apart on the first axis, same n and d
    hits = 0
    for _ in range(POWER_SIMS):
        X2 = rng.standard_normal((len(Z), Z.shape[1]))
        X2[: len(Z) // 2, 0] += 2.0
        hits += int(_best_gmm(X2)[1] > thr)
    common = _common_people(tabs, targets)
    ari = None
    if kb > 1 and len(common) >= 3 * kb:
        z1c, z2c = _profiles_for(tabs, targets, 1, common), _profiles_for(tabs, targets, 2, common)
        from sklearn.mixture import GaussianMixture
        a = GaussianMixture(kb, covariance_type="full", n_init=GMM_INIT, random_state=SEED).fit(z1c).predict(z1c)
        b = GaussianMixture(kb, covariance_type="full", n_init=GMM_INIT, random_state=SEED).fit(z2c).predict(z2c)
        ari = float(adjusted_rand_score(a, b))
    sizes = None
    if kb > 1:
        sizes = [int(c) if c >= 5 else "<5" for c in sorted(np.bincount(fit.predict(Z)).tolist(), reverse=True)]
    return {"status": "computed", "people": int(len(Z)), "dimensions": int(Z.shape[1]), "best_k": kb,
            "bic_gain_best_vs_1": float(gain), "null_bic_gain_p95": thr, "day_split_ari": ari,
            "day_split_people": int(len(common)), "power_two_clusters_2sd": hits / POWER_SIMS, "cluster_sizes": sizes}


def _common_people(tabs, targets):
    ids = None
    for t in targets:
        c = tabs[t]
        both = set(c[c.day == 1].pid) & set(c[c.day == 2].pid)
        ids = both if ids is None else ids & both
    return sorted(ids or [])


def _profiles_for(tabs, targets, day, people):
    cols = []
    for t in targets:
        c = _center(tabs[t], ["all"])
        cols.append(c[c.day == day].set_index("pid")["all"].reindex(people).rename(t))
    P = pd.concat(cols, axis=1)
    return ((P - P.mean()) / P.std(ddof=0).replace(0, 1)).fillna(0).to_numpy(float)


class Refused(ValueError):
    """A frozen fail-closed condition; its message carries no data values."""


def analyse(frame: pd.DataFrame) -> dict:
    cfg = E.config()
    f = frame[frame.exposure.eq(1)].copy()
    if not f.groupby("participant_id").cohort.nunique().le(1).all():
        raise Refused(f"alias: {int((f.groupby('participant_id').cohort.nunique() > 1).sum())} recorded ID(s) in "
                      f"more than one cohort")
    if f.duplicated(["participant_id", "day", "order"]).any():
        raise Refused(f"duplicate_order: {int(f.duplicated(['participant_id', 'day', 'order']).sum())} repeated "
                      f"(participant, day, order) rows")
    R, RP = residuals(f, cfg)
    people = np.array(sorted(f.participant_id.astype(str).unique()))
    picks = np.random.default_rng(SEED).integers(0, len(people), size=(BOOT, len(people)))  # one joint draw (A1)
    scale = dict(zip(TARGETS, sm.scale_for(f)))
    out = {"trials": int(len(f)), "recorded_ids": int(f.participant_id.nunique()),
           "sessions_by_day": {str(k): int(v) for k, v in f.groupby("day").participant_id.nunique().items()},
           "valid_rating_share": float(f[X.RATINGS].notna().all(axis=1).mean()),
           "day1_videos_also_on_day2_share": _shared_videos(f), "targets": {}}
    tabs, boots = {}, {}
    out["seed_derivation"] = "joint bootstrap picks seed 15; permutations seed 15 + 100 * target index + len(variant)"
    for j, t in enumerate(TARGETS):
        node = {"R_plus_trial_coverage": float(RP[t].notna().sum() / max(int(R[t].notna().sum()), 1))}
        variants = (("R", R[t]), ("R_plus", RP[t]), ("R_on_R_plus_trials", R[t].where(RP[t].notna())),
                    ("raw", (f[t] - f[t].mean()) / scale[t]))
        for name, res in variants:
            s = session_table(f, res)
            full = name in ("R", "R_plus")
            a = analyse_target(s, SEED + 100 * j + len(name), picks if full else None, people, full=full)
            if name == "R":
                tabs[t] = s
                boots[t] = a
            node[name] = {k: v for k, v in a.items() if not k.startswith("_")}
        rr_, rp_ = node["R"]["rho_cd"], node["R_plus"]["rho_cd"]
        ratio = lambda num, den: (float(num / den) if num is not None and den is not None and np.isfinite(num)
                                  and np.isfinite(den) and abs(den) > 1e-12 else None)
        node["H3_retained_fraction"] = ratio(rp_, rr_)
        node["H3_retained_fraction_matched"] = ratio(rp_, node["R_on_R_plus_trials"]["rho_cd"])
        sR = node["R"]
        node["persistent_sd_target_units"] = (float(np.sqrt(max(0.0, sR["cov_cd"])) * scale[t])
                                              if sR["cov_cd"] is not None and np.isfinite(sR["cov_cd"]) else None)
        within = tabs[t]["sd"].mean() if len(tabs[t]) else np.nan
        between = _center(tabs[t], ["all"])["all"].std() if len(tabs[t]) else np.nan
        node["between_session_sd_over_within_trial_sd"] = float(between / within) if within and np.isfinite(within) else None
        node["gain_class"] = "invariant" if t in INVARIANT else "exposed"
        out["targets"][t] = node
    out["H2_delta"] = _h2(out["targets"], boots)
    people_min = min(out["targets"][t]["R"]["people_both_days"] for t in TARGETS)
    passing = [t for t in TARGETS if _h1_pass(out["targets"][t]["R"])] if people_min >= MIN_PEOPLE else []
    out["H4"] = structure(tabs, passing) if len(passing) >= 3 else {"status": "not_evaluated"}
    return out


def _shared_videos(f) -> float | None:
    v1, v2 = set(f[f.day == 1].video), set(f[f.day == 2].video)
    return float(len(v1 & v2) / len(v1)) if v1 else None


def _h1_pass(n: dict) -> bool:
    return (n["rho_cd_perm_p"] is not None and n["rho_cd_perm_p"] < ALPHA and n["rho_cd_ci95"][0] is not None
            and n["rho_cd_ci95"][0] > 0)


def _h2(targets: dict, boots: dict) -> dict:
    ok = lambda t: targets[t]["R"]["session_specific_share"] is not None
    ex, inv = [t for t in EXPOSED if ok(t)], [t for t in INVARIANT if ok(t)]
    if not ex or not inv:
        return {"status": "insufficient", "exposed": ex, "invariant": inv}
    unstable = sorted(t for t in ex + inv if targets[t]["R"]["ws_at_or_below_min_share"] > UNSTABLE_SHARE)
    point = np.mean([targets[t]["R"]["session_specific_share"] for t in ex]) - \
        np.mean([targets[t]["R"]["session_specific_share"] for t in inv])
    ex_b = np.stack([boots[t]["_boot_S"] for t in ex])
    inv_b = np.stack([boots[t]["_boot_S"] for t in inv])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.where(np.isfinite(ex_b).all(axis=0) & np.isfinite(inv_b).all(axis=0),
                     ex_b.mean(axis=0) - inv_b.mean(axis=0), np.nan)
    finite = float(np.isfinite(d).mean())
    return {"status": "unstable" if (unstable or finite < MIN_FINITE) else "computed", "exposed": ex, "invariant": inv,
            "unstable_targets": unstable, "delta": float(point), "delta_ci95": _q(d),
            "finite_resample_share": finite}


# ================================================================= labels
def _lo(ci):
    return ci[0] if isinstance(ci, list) and ci and ci[0] is not None else None


def decide(a: dict) -> dict:
    tg = a["targets"]
    people = min(tg[t]["R"]["people_both_days"] for t in TARGETS)
    if people < MIN_PEOPLE:
        h1, passing = "insufficient", []
    else:
        passing = [t for t in TARGETS if _h1_pass(tg[t]["R"])]
        h1 = f"person_stable_signal:{','.join(passing)}" if passing else "no_person_stable_signal_detected"
    h2n = a["H2_delta"]
    lo, hi = (h2n.get("delta_ci95") or [None, None])[:2]
    if h2n.get("status") == "unstable":
        h2 = "unstable"
    elif h2n.get("status") != "computed" or lo is None or hi is None:
        h2 = "insufficient"
    elif lo > 0:
        h2 = "exposed_targets_more_session_specific"
    elif hi < 0:
        h2 = "invariant_targets_more_session_specific"
    else:
        h2 = "no_difference_detected"
    if not passing:
        h3 = "not_evaluated"
    else:
        keep = [t for t in passing if (_lo(tg[t]["R_plus"].get("rho_cd_ci95")) or 0) > 0]
        h3 = f"persists_beyond_reported_experience:{','.join(keep)}" if keep else "not_beyond_reported_experience"
    h4n = a["H4"]
    if h4n.get("status") != "computed":
        h4 = "not_evaluated"
    else:
        discrete = (h4n["best_k"] > 1 and h4n["bic_gain_best_vs_1"] > h4n["null_bic_gain_p95"]
                    and h4n["day_split_ari"] is not None and h4n["day_split_ari"] >= ARI_MIN)
        h4 = "discrete_structure" if discrete else "no_discrete_structure_detected"
    return {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "h1_passing_targets": passing,
            "h1_passing_by_class": {c: [t for t in passing if (t in INVARIANT) == (c == "invariant")]
                                    for c in ("invariant", "exposed")}}


def stage_analysis(frame: pd.DataFrame, path: str) -> None:
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = {"status": "computed", **analyse(frame)}
        except Refused as err:  # recorded with its reason, so a fail-closed stop is explained in the receipt
            out = {"status": "refused", "reason": str(err)}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


# ================================================================= orchestration
def run(data_dir, out_dir, *, mounted: bool, workers: int = WORKERS) -> dict:
    started = time.monotonic()
    deadline = started + PLAN["wall_seconds"]
    root, out = Path(data_dir).resolve(strict=True), Path(out_dir).resolve()
    if mounted != (root == cloud.MOUNT):
        raise ValueError("the organizer mount is read only in mounted mode, and mounted mode reads only the mount")
    if out.is_relative_to(root):
        raise ValueError("output must lie outside the input tree")
    out.mkdir(parents=True, exist_ok=True)
    if (out / REPORT).exists():
        raise FileExistsError("use a fresh output directory")
    cfg = cloud.config()
    manifest = code_manifest()
    receipt = {"study": "PhysioTrust Campaign E15 (individual response after stimulus, session and acquisition)",
               "mode": "organizer_mount" if mounted else "synthetic_fixture",
               "protocol_sha256": manifest["files"]["FREEZE_E15.md"], "code_sha256": manifest["sha256"],
               "code_files": manifest["files"], "job_status": "started", "device": "cpu",
               "versions": cloud._versions(),
               "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()}
    cloud._write(out / REPORT, receipt)
    excluded, cohort_evidence = C.mounted_exclusions(root) if mounted else (frozenset(), {"fixture": True})
    recordings, released, _ = X.inventory(root, excluded, prospective=True)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
        raise ValueError("Protected or ambiguous cohort entered the extraction plan")
    if mounted:
        for name in list(released):
            if name.startswith("reserved_"):
                released["metadata_excluded_" + name.removeprefix("reserved_")] = released.pop(name)
        released["masked_recorded_ids"] = cohort_evidence["masked_recorded_codes_excluded"]
    tasks = sorted(recordings, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    receipt |= {"job_status": "extraction_started", "cohort_exclusion": cohort_evidence, "inventory": released,
                "declared_streams": F.channels(tasks)}
    cloud._write(out / REPORT, receipt)
    stop = min(started + PLAN["extraction_seconds"], deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])

    def checkpoint(counts, attempted, pending, rows):
        cloud._write(out / COVERAGE, {"status": "extracting", "attempted": attempted, "pending": pending, "rows": rows,
                                      "eye_access_violations": int(counts.get("eye_access_violations", 0))})

    t = time.monotonic()
    results, counts, runtimes, unresolved = F.run_extraction(tasks, cfg, workers, stop, cloud.measure, checkpoint)
    counts = dict(counts)
    counts.setdefault("eye_access_violations", 0)
    receipt["extraction"] = {"counts": counts, "recordings_planned": len(tasks), "workers": workers,
                             "wall_seconds": round(time.monotonic() - t, 3),
                             "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
                             "unresolved_recording_manifest_sha256": unresolved,
                             "eye_access_violations": int(counts["eye_access_violations"])}
    if not results:
        receipt["job_status"] = "no_rows"
        cloud._write(out / REPORT, receipt)
        return receipt
    frame = X.frame_from(results)
    receipt["population"] = cloud.population(frame)
    receipt["coverage_audit"] = C67.coverage_audit(frame)
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({"E15_individuality": (stage_analysis, frame)}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    if stages["E15_individuality"][1]["status"] == "computed" and stages["E15_individuality"][0].get("status") == "refused":
        receipt["E15"] = {"status": "refused", "reason": stages["E15_individuality"][0]["reason"]}
        receipt["job_status"] = "refused:" + stages["E15_individuality"][0]["reason"].split(":")[0]
    elif stages["E15_individuality"][1]["status"] == "computed":
        a = stages["E15_individuality"][0]
        try:
            receipt["E15"] = {"status": "computed", "analysis": a, "decisions": decide(a)}
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001 - recorded, never partial
            receipt["E15"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E15"] = None
        receipt["job_status"] = "partial_stages"
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(out / COVERAGE, {"status": "final", "inventory": released, "extraction": receipt["extraction"],
                                  "population": receipt["population"], "coverage_audit": receipt["coverage_audit"]})
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
    (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    return receipt


def process(data_dir, out_dir):
    """HABS dispatch enters here only for the organizer mount after explicit owner approval."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":
        raise RuntimeError(f"campaign E15 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
