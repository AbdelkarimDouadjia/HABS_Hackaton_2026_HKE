"""Campaign E18: is individual physiological reactivity reproducible, beyond stable person levels? (FREEZE_E18.md)

Within each session, a person's reactivity is the slope of a normalized target on an external stimulus property (the
video's arousal as rated by other participants, cross-fitted). Additive person and session offsets cancel in the
slope. Day 1 and Day 2 use different videos. Reactivity persistence is compared with level persistence on identical
sessions, in two processing pathways (PREPROCESSED and organizer-labelled CURATED), and classified by the E13
measurement model. Runs on the HABS organizer mount only after explicit owner approval. Outputs aggregates only.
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

from . import campaign_e17 as C17
from . import cloud
from . import engine as E
from .method import reliability_intervals as ri
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e18_study.json"
COVERAGE = "PHYSIOTRUST_E18_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8
TARGETS = list(E.TARGETS)
CLASS = {"heart_rate_change": "invariant", "rr_mad": "invariant", "resp_late_amp_ratio": "invariant",
         "resp_log_amplitude": "log_additive"}  # E13 classes; all others gain-sensitive
MIN_TRIALS, MIN_HALF, MIN_PEOPLE = 12, 6, 40
BOOT, PERM, SHUFFLES, SEED, ALPHA = 2000, 2000, 200, 18, 0.005
FOLDS = 5
TRUE_MIN = 0.10  # A1
MIN_TRIALS_THEME = 8  # A2: sensitivity variant without themes shared across days


def code_manifest() -> dict:
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E18.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


# ================================================================= stimulus property (external, cross-fitted)
def eligible(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.exposure.eq(1) & frame.theme.astype(str).ne("testsubject")].copy()


def stimulus_property(f: pd.DataFrame, column: str, seed: int) -> pd.Series:
    """Per trial: the z-scored mean `column` rating of its video among participants in other folds."""
    folds = sm.folds(f, FOLDS, "e18-stimulus", seed)
    out = pd.Series(np.nan, index=f.index)
    rating = f[column].astype(float).where(f[column].astype(float).between(1, 9))
    for k in sorted(folds.unique()):
        other = f[(folds != k) & rating.notna()]
        vm = rating.loc[other.index].groupby(other.video).mean()
        if len(vm) < 3 or vm.std() == 0:
            continue
        z = (vm - vm.mean()) / vm.std()
        idx = f.index[folds == k]
        out.loc[idx] = f.loc[idx, "video"].map(z).to_numpy(float)
    return out


# ================================================================= per-session reactivity and level
def _slope(r, a):
    a0, r0 = a - a.mean(), r - r.mean()
    va = (a0 ** 2).sum()
    if va <= 0:
        return np.nan, np.nan, np.nan
    b = (a0 * r0).sum() / va
    n = len(r)
    resid = r0 - b * a0
    sd = np.sqrt((resid ** 2).sum() / max(n - 2, 1))
    se = sd / np.sqrt(va)
    return float(b), float(se), float(sd)


def session_arrays(f: pd.DataFrame, A: pd.Series, t: str, scale: float) -> list:
    """Qualifying sessions as (pid, day, cohort, r, a), trials in presentation order."""
    d = pd.DataFrame({"pid": f.participant_id.astype(str), "day": f.day.astype(int), "cohort": f.cohort.astype(str),
                      "order": f.order.astype(float), "r": f[t].astype(float) / scale, "a": A.astype(float),
                      "theme": f.theme.astype(str)})
    d = d.dropna(subset=["r", "a"])
    out = []
    for (pid, day), g in d.groupby(["pid", "day"], sort=True):
        if len(g) >= MIN_TRIALS_THEME:
            g = g.sort_values("order")
            out.append((pid, int(day), g.cohort.iloc[0], g.r.to_numpy(), g.a.to_numpy(), g.theme.to_numpy()))
    return out


def theme_sets(f: pd.DataFrame) -> dict:
    """A3: per person and day (Days 1-2), the themes of all eligible trials, independent of target validity."""
    g = f[f.day.isin([1, 2])]
    out = {}
    for (pid, day), th in g.groupby([g.participant_id.astype(str), g.day.astype(int)]).theme:
        out.setdefault(pid, {})[int(day)] = set(th.astype(str))
    return out


def without_shared_themes(arrays: list, themes: dict) -> list:
    """A2 sensitivity: drop trials whose theme also appears on the same person's other day (different videos)."""
    out = []
    for pid, day, coh, r, a, th in arrays:
        days = themes.get(pid, {})
        other = set().union(*[v for d, v in days.items() if d != day]) if day in (1, 2) else set()
        keep = np.array([x not in other for x in th])
        out.append((pid, day, coh, r[keep], a[keep], th[keep]))
    return out


def table_from(arrays: list, rng=None, min_trials: int = MIN_TRIALS) -> pd.DataFrame:
    """Per-session reactivity, level and split-half slopes; with `rng`, the stimulus property is shuffled within
    each session (the stimulus-shuffle null)."""
    rows = []
    for pid, day, coh, r, a, _ in arrays:
        if len(r) < min_trials:
            continue
        if rng is not None:
            a = rng.permutation(a)
        b, se, sd = _slope(r, a)
        if not np.isfinite(b):
            continue
        odd, even = np.arange(len(r)) % 2 == 0, np.arange(len(r)) % 2 == 1
        bo = _slope(r[odd], a[odd])[0] if odd.sum() >= MIN_HALF else np.nan  # noqa: E501
        be = _slope(r[even], a[even])[0] if even.sum() >= MIN_HALF else np.nan
        ao = np.argsort(np.arange(len(a)))  # trials are in presentation order
        rows.append({"pid": pid, "day": day, "cohort": coh, "b": b, "se": se, "m": float(r.mean()),
                     "bz": b / sd if sd > 0 else np.nan, "bo": bo, "be": be, "n": len(r),
                     "a_order_r": _corr(a, ao), "a_lag1_r": _corr(a[:-1], a[1:]) if len(a) > 3 else np.nan})
    cols = ["pid", "day", "cohort", "b", "se", "m", "bz", "bo", "be", "n", "a_order_r", "a_lag1_r"]
    return pd.DataFrame(rows, columns=cols)


def session_table(f: pd.DataFrame, A: pd.Series, t: str, scale: float) -> pd.DataFrame:
    return table_from(session_arrays(f, A, t, scale))


# ================================================================= persistence statistics
def _corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.std() < 1e-12 or y.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


class Paired:
    """People with valid Day-1 and Day-2 sessions for one target; values centered within cohort x day per resample."""

    def __init__(self, T: pd.DataFrame):
        d1 = T[T.day == 1].set_index("pid")
        d2 = T[T.day == 2].set_index("pid")
        both = sorted(set(d1.index) & set(d2.index))
        self.people = np.array(both)
        self.coh = d1.loc[both, "cohort"].to_numpy() if both else np.array([])
        g = pd.factorize(self.coh)[0] if both else np.array([], int)
        self.g = g
        keys = [k for k in ("b", "m", "se", "bz", "bo", "be") if k in T.columns]
        self.v = {k: (d1.loc[both, k].to_numpy(float), d2.loc[both, k].to_numpy(float)) for k in keys} if both else {}

    def _c(self, x, idx):
        y, g = x[idx], self.g[idx]
        ok = np.isfinite(y)  # A3: NaN-aware cohort x day means
        k = g.max() + 1 if len(g) else 1
        m = np.bincount(g[ok], weights=y[ok], minlength=k) / np.maximum(np.bincount(g[ok], minlength=k), 1)
        return y - m[g]

    def stats(self, idx=None) -> dict:
        idx = np.arange(len(self.people)) if idx is None else idx
        if len(idx) < 3:
            return {"react": np.nan, "level": np.nan, "react_true": np.nan, "react_std": np.nan,
                    "within_half_r": np.nan, "cross_half_r": np.nan, "react_given_level": np.nan,
                    "corr_b_m_day1": np.nan, "corr_b_m_day2": np.nan}
        b1, b2 = self._c(self.v["b"][0], idx), self._c(self.v["b"][1], idx)
        m1, m2 = self._c(self.v["m"][0], idx), self._c(self.v["m"][1], idx)
        s1, s2 = self.v["se"][0][idx], self.v["se"][1][idx]
        v1, v2 = b1.var() - np.mean(s1 ** 2), b2.var() - np.mean(s2 ** 2)
        ok = v1 > TRUE_MIN * b1.var() and v2 > TRUE_MIN * b2.var()  # A1: corrected value only with clear true variance
        true = float(np.mean(b1 * b2) / np.sqrt(v1 * v2)) if ok else np.nan
        out = {"react": _corr(b1, b2), "level": _corr(m1, m2), "react_true": true}
        if "bz" in self.v:  # A2: standardized slope b / residual SD, gain-free if noise variance is not person-persistent
            out["react_std"] = _corr(self._c(self.v["bz"][0], idx), self._c(self.v["bz"][1], idx))
        if "bo" in self.v:  # A2: matched within-session halves and length-matched cross-day halves
            o1, e1 = self._c(self.v["bo"][0], idx), self._c(self.v["be"][0], idx)
            o2, e2 = self._c(self.v["bo"][1], idx), self._c(self.v["be"][1], idx)
            out["within_half_r"] = _corr(np.r_[o1, o2], np.r_[e1, e2])
            out["cross_half_r"] = _corr(np.r_[o1, e1], np.r_[e2, o2])
        res = []  # A2: slope residualized on level within day
        for b_, m_ in ((b1, m1), (b2, m2)):
            ok = np.isfinite(b_) & np.isfinite(m_)
            beta = (np.sum(b_[ok] * m_[ok]) / np.sum(m_[ok] ** 2)) if ok.sum() > 2 and np.sum(m_[ok] ** 2) > 0 else 0.0
            res.append(b_ - beta * m_)
        out["react_given_level"] = _corr(res[0], res[1])
        out["corr_b_m_day1"], out["corr_b_m_day2"] = _corr(b1, m1), _corr(b2, m2)
        return out


def _q(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if len(v) else [None, None]


def analyse_pathway(f: pd.DataFrame, A: pd.Series, picks, people, rng, shuffle: bool) -> dict:
    scale = dict(zip(TARGETS, sm.scale_for(f)))
    themes = theme_sets(f)
    out, boots = {}, {}
    for t in TARGETS:
        arrays = session_arrays(f, A, t, scale[t])
        T = table_from(arrays)
        P = Paired(T)
        pt = P.stats()
        Tn = table_from(without_shared_themes(arrays, themes), min_trials=MIN_TRIALS_THEME)
        Pn = Paired(Tn)
        node = {"sessions": int(len(T)), "people_both_days": int(len(P.people)),
                "rho_react": pt["react"], "rho_level": pt["level"], "rho_react_true": pt["react_true"],
                "rho_react_standardized": pt["react_std"], "rho_react_given_level": pt["react_given_level"],
                "corr_slope_level": [pt["corr_b_m_day1"], pt["corr_b_m_day2"]],
                "within_session_half_r_matched": pt["within_half_r"], "cross_day_half_r": pt["cross_half_r"],
                "rho_react_without_shared_themes": Pn.stats()["react"],
                "people_without_shared_themes": int(len(Pn.people)),
                "median_corr_A_order": float(T.a_order_r.median()) if len(T) else None,
                "median_lag1_autocorr_A": float(T.a_lag1_r.median()) if len(T) else None,
                "population_reactivity_units_per_sd": (float(T.groupby("pid").b.mean().mean() * scale[t])
                                                       if len(T) else None),
                "population_reactivity_ci95": None, "rho_react_ci95": [None, None], "rho_level_ci95": [None, None],
                "rho_react_perm_p": None}
        if len(P.people) >= 3:
            loc = {p: i for i, p in enumerate(P.people)}
            mp = np.array([loc.get(p, -1) for p in people])
            bs = [P.stats(mp[row][mp[row] >= 0]) for row in picks]
            br, bl = np.array([b["react"] for b in bs]), np.array([b["level"] for b in bs])
            node["rho_react_ci95"], node["rho_level_ci95"] = _q(br), _q(bl)
            node["rho_react_standardized_ci95"] = _q([b["react_std"] for b in bs])
            node["half_gap_within_minus_cross_ci95"] = _q([b["within_half_r"] - b["cross_half_r"] for b in bs])
            if len(Pn.people) >= 3:  # A3: same picks, so the reduced estimate and the difference are paired
                locn = {q: i for i, q in enumerate(Pn.people)}
                mpn = np.array([locn.get(q, -1) for q in people])
                bn = np.array([Pn.stats(mpn[row][mpn[row] >= 0])["react"] for row in picks])
                node["rho_react_without_shared_themes_ci95"] = _q(bn)
                node["delta_full_minus_without_shared_themes_ci95"] = _q(br - bn)
            node["rho_react_given_level_ci95"] = _q([b["react_given_level"] for b in bs])
            boots[t] = (br, bl)
            a = P._c(P.v["b"][0], np.arange(len(P.people)))
            b = P._c(P.v["b"][1], np.arange(len(P.people)))
            perm = np.empty(PERM)
            for i in range(PERM):
                bb = b.copy()
                for k in np.unique(P.g):
                    ix = np.flatnonzero(P.g == k)
                    bb[ix] = bb[rng.permutation(ix)]
                perm[i] = _corr(a, bb)
            node["rho_react_perm_p"] = float((1 + np.sum(perm >= pt["react"])) / (1 + np.isfinite(perm).sum())) \
                if np.isfinite(pt["react"]) else None
            per_person = T.groupby("pid").b.mean()
            ploc = {p: i for i, p in enumerate(per_person.index)}
            pm = np.array([ploc.get(p, -1) for p in people])
            vals = per_person.to_numpy(float)
            pop = [vals[pm[row][pm[row] >= 0]].mean() * scale[t] for row in picks]  # people resampled with multiplicity
            node["population_reactivity_ci95"] = _q(pop)
            if shuffle:
                sh = [Paired(table_from(arrays, rng)).stats()["react"] for _ in range(SHUFFLES)]
                node["shuffle_null_rho_react_quantiles"] = {"0.5": float(np.nanmedian(sh)), "0.95": float(np.nanquantile(sh, .95))}
        node["h1_pass"] = _h1(node)
        out[t] = node
    return out, boots


def _h1(node: dict) -> bool:
    return bool(node.get("people_both_days", 0) >= MIN_PEOPLE and node.get("rho_react_perm_p") is not None
                and node["rho_react_perm_p"] < ALPHA and node.get("rho_react_ci95", [None])[0] is not None
                and node["rho_react_ci95"][0] > 0)


def analyse(payload) -> dict:
    P_frame, C_frame = payload
    cfg = E.config()
    fP = eligible(P_frame)
    A = stimulus_property(fP, "rating_arousal", cfg["seed"])
    people = np.array(sorted(fP.participant_id.astype(str).unique()))
    seed_picks, seed_rng = np.random.SeedSequence(SEED).spawn(2)  # A2: independent bitstreams
    picks = np.random.default_rng(seed_picks).integers(0, len(people), size=(BOOT, len(people)))
    rng = np.random.default_rng(seed_rng)
    resP, bootsP = analyse_pathway(fP, A, picks, people, rng, shuffle=True)
    res = {"trials": int(len(fP)), "recorded_ids": int(fP.participant_id.nunique()),
           "stimulus_property_coverage": float(A.notna().mean()), "P": resP}
    usable = [t for t in TARGETS if t in bootsP]
    if usable:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d = np.nanmean(np.stack([bootsP[t][1] - bootsP[t][0] for t in usable]), axis=0)
        pt = float(np.nanmean([resP[t]["rho_level"] - resP[t]["rho_react"] for t in usable]))
        res["H2_delta"] = {"targets": usable, "delta": pt, "delta_ci95": _q(d)}
    else:
        res["H2_delta"] = {"targets": [], "delta": None, "delta_ci95": [None, None]}
    if C_frame is not None and len(C_frame):
        fC = eligible(C_frame)
        AC = pd.Series(np.nan, index=fC.index)
        key = lambda fr: fr.participant_id.astype(str) + "|" + fr.day.astype(str) + "|" + fr.marker.astype(str)
        amap = dict(zip(key(fP), A.to_numpy()))
        AC[:] = key(fC).map(amap).to_numpy(float)  # the same external property on the same trials
        resC, bootsC = analyse_pathway(fC, AC, picks, people, rng, shuffle=False)
        agree = {}
        scP, scC = dict(zip(TARGETS, sm.scale_for(fP))), dict(zip(TARGETS, sm.scale_for(fC)))
        for t in TARGETS:
            a = session_table(fP, A, t, scP[t]).set_index(["pid", "day"]).b
            b = session_table(fC, AC, t, scC[t]).set_index(["pid", "day"]).b
            common = a.index.intersection(b.index)
            agree[t] = {"sessions": int(len(common)), "r_slope_P_vs_C": _corr(a.loc[common], b.loc[common])}
            if t in bootsP and t in bootsC:  # A2: aligned picks, descriptive difference in reproducibility
                agree[t]["delta_rho_react_C_minus_P"] = (resC[t]["rho_react"] - resP[t]["rho_react"]
                                                         if resC[t]["rho_react"] is not None else None)
                agree[t]["delta_rho_react_ci95"] = _q(bootsC[t][0] - bootsP[t][0])
        res["C"] = resC
        res["cross_pathway"] = agree
    else:
        res["C"] = None
        res["cross_pathway"] = None
    return res


def decide(a: dict) -> dict:
    P = a["P"]
    evaluable = [t for t in TARGETS if P[t]["people_both_days"] >= MIN_PEOPLE]  # A2: per-target gate
    if not evaluable:
        h1, passing = "insufficient", []
    else:
        passing = [t for t in evaluable if _h1(P[t])]  # recomputed from the stored p and interval
        h1 = f"slope_reproducible:{','.join(passing)}" if passing else "no_reproducible_slope_detected"
    lo, hi = a["H2_delta"]["delta_ci95"]
    h2 = "insufficient" if lo is None else ("levels_more_persistent" if lo > 0 else
                                            "reactivity_more_persistent" if hi < 0 else "no_difference")
    h3 = {t: ("reactivity_not_explained_by_channel_gain" if CLASS.get(t) in ("invariant", "log_additive")
              else "reactivity_or_gain_not_separable") for t in passing}
    if a.get("C") is None:
        h4 = "insufficient_no_curated"
    else:
        both = [t for t in evaluable if a["C"][t]["people_both_days"] >= MIN_PEOPLE]  # A3
        diff = [t for t in both if _h1(a["C"][t]) != _h1(P[t])]
        h4 = "conclusion_pathway_robust" if not diff else f"conclusion_pathway_dependent:{','.join(diff)}"
    return {"H1": h1, "H2": h2, "H3": h3, "H4": h4, "h1_passing": passing,
            "h1_not_evaluable": [t for t in TARGETS if t not in evaluable]}


def stage_analysis(payload, path: str) -> None:
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = {"status": "computed", **analyse(payload)}
        except Exception as err:  # noqa: BLE001 - recorded so a failure is diagnosable
            out = {"status": "failed", "error": type(err).__name__}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


# ================================================================= orchestration (two pathways, as E17)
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
    receipt = {"study": "PhysioTrust Campaign E18 (individual reactivity reproducibility)",
               "mode": "organizer_mount" if mounted else "synthetic_fixture",
               "protocol_sha256": manifest["files"]["FREEZE_E18.md"], "code_sha256": manifest["sha256"],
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
    tasks_c = [c for c in (C17.curated(r, root) for r in tasks) if c is not None]
    receipt |= {"job_status": "extraction_started", "cohort_exclusion": cohort_evidence, "inventory": released,
                "curated_complete_recordings": len(tasks_c)}
    cloud._write(out / REPORT, receipt)
    frames, extraction = {}, {}
    for tier, tk in (("PREPROCESSED", tasks), ("CURATED", tasks_c)):
        stop = min(time.monotonic() + PLAN["extraction_seconds"] / 2,
                   deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])
        t = time.monotonic()
        results, counts, _, _ = F.run_extraction(tk, cfg, workers, stop, cloud.measure, lambda *a: None)
        counts = dict(counts)
        counts.setdefault("eye_access_violations", 0)
        extraction[tier] = {"counts": counts, "recordings_planned": len(tk), "wall_seconds": round(time.monotonic() - t, 3),
                            "eye_access_violations": int(counts["eye_access_violations"])}
        frames[tier] = X.frame_from(results) if results else None
    receipt["extraction"] = extraction | {"eye_access_violations": sum(v["eye_access_violations"] for v in extraction.values()),
                                          "incomplete_recordings": {t: int(v["counts"].get("timed_out_recordings", 0)
                                                                           + v["counts"].get("unattempted_recordings", 0))
                                                                    for t, v in extraction.items()}}
    if frames["PREPROCESSED"] is None:
        receipt["job_status"] = "no_rows"
        cloud._write(out / REPORT, receipt)
        return receipt
    receipt["population"] = {t: (cloud.population(f) if f is not None and len(f) else None) for t, f in frames.items()}
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({"E18_reactivity": (stage_analysis, (frames["PREPROCESSED"], frames["CURATED"]))}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    out_s = stages["E18_reactivity"][0]
    if stages["E18_reactivity"][1]["status"] == "computed" and out_s.get("status") == "computed":
        try:
            receipt["E18"] = {"status": "computed", "analysis": out_s, "decisions": decide(out_s)}
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001 - recorded, never partial
            receipt["E18"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E18"] = None
        receipt["job_status"] = ("analysis_failed:" + out_s["error"]) if out_s and out_s.get("status") == "failed" \
            else "partial_stages"
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(out / COVERAGE, {"status": "final", "inventory": released, "extraction": receipt["extraction"],
                                  "population": receipt["population"]})
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
    (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    return receipt


def process(data_dir, out_dir):
    """HABS dispatch enters here only for the organizer mount after explicit owner approval."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":
        raise RuntimeError(f"campaign E18 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
