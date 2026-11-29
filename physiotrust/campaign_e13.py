"""Campaign E13: what is identifiable under sensor gain, and assurance calibrated to the information supplied.

FREEZE_E13.md. Part A re-extracts a frozen sample of real recordings with one stream scaled by a gain (a reader wrapper
active only inside its own stage process) and classifies how every target responds. Part B compares interval arms,
including a modality-aware fallback and a declared-range gain envelope, under synthetic calibration-input degradation.
Runs on the HABS organizer mount only after explicit owner approval. Aggregates only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import campaign_e10 as C10
from . import campaign_e6_e7 as C67
from . import cloud
from . import engine as E
from . import reliability as rel
from . import study
from .method import calibration as cal
from .method import reliability_intervals as ri
from .method import robust_rest_eb as rr
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F
from .raw import guard as G
from .raw import session_rest as R

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e13_study.json"
COVERAGE = "PHYSIOTRUST_E13_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
TARGET_DAY, K, EARLY = 2, 5, 10
SEED = ri.SEED
GAINS = (0.5, 0.71, 1.41, 2.0)
ENV_GAIN = 2.0  # declared range [1/2, 2]
MODALITIES = ("EEG", "ECG", "EDA", "Respiration")
STREAMS = {"EEG": "eeg", "ECG": "ecg", "EDA": "gsr", "Respiration": "resp"}
SCENARIOS = ("NATURAL", "DROP_EEG", "DROP_ECG", "DROP_EDA", "DROP_RESP", *(f"GAIN_{g}" for g in GAINS))
ARMS = ("BASE", "GLOBAL", "RAW", "MAF", "MAF_ENV")
N_GAIN_RECORDINGS = 20
J = len(E.TARGETS)
RESP_J = E.TARGETS.index("resp_log_amplitude")
MOD_OF = {t: m for m, ts in cal.TARGETS.items() for t in ts}
MOD_IDX = {m: [E.TARGETS.index(t) for t in cal.TARGETS[m]] for m in MODALITIES}
DERIVED = {"clean_0_1_relative": "invariant", "clean_2_2_relative": "invariant", "clean_1_3_relative": "invariant",
           "clean_2_2_change": "invariant", "heart_rate_change": "invariant", "rr_mad": "invariant",
           "eda_rise": "gain_sensitive", "eda_late_change": "gain_sensitive",
           "resp_log_amplitude": "log_additive", "resp_late_amp_ratio": "invariant"}
INV_TOL, AVAIL_TOL = 0.05, 0.01
MIN_ROWS = 30  # A1.3
REST_RESP = ("rest_resp_log_amplitude", "rest_amplitude")
SCALED_READS = {"n": 0}  # A1.3: proof that the gain patch took effect inside a Part A stage
STAGE_NAMES = ("E13_assurance", *(f"E13_gain_{m}" for m in MODALITIES))


def code_manifest() -> dict:
    """Platform-independent (POSIX-sorted) sha256 manifest for the E13 campaign package."""
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E13.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


# ================================================================= Part A: gain transformation on real recordings
class GainReader(G.GuardedReader):
    """The guarded reader with every channel of one allowed stream multiplied by a gain (Part A only)."""

    def __init__(self, path, streams, *, gain: float, stream: str, **kwargs):
        super().__init__(path, streams, **kwargs)
        self._scaled = set(G.channel_indices(streams[stream])) if stream in streams else set()
        self._gain = float(gain)

    def readSignal(self, k, *args, **kwargs):  # noqa: N802 (pyedflib API)
        v = super().readSignal(k, *args, **kwargs)
        if int(k) in self._scaled:
            SCALED_READS["n"] += 1
            return v * self._gain
        return v


def _extract_at(tasks, cfg, stream: str | None, gain: float):
    """Re-extract the tasks with the production extractor; the reader patch exists only inside this call.

    Returns the trial frame (indexed by session and marker) and the summed eye-access violations of every call
    (cloud.measure resets the guard counter per recording)."""
    orig = (X.open_reader, R.open_reader)
    violations = 0
    SCALED_READS["n"] = 0
    try:
        if stream is not None:
            opener = partial(GainReader, gain=gain, stream=stream)
            X.open_reader = R.open_reader = lambda path, streams, **kw: opener(path, streams, **kw)
        rows = []
        for rec in tasks:
            r, counts, _ = cloud.measure(rec, cfg)
            violations += int(counts.get("eye_access_violations", 0))
            rows += r
    finally:
        X.open_reader, R.open_reader = orig
    if not rows:
        return pd.DataFrame(), violations, int(SCALED_READS["n"])
    return X.frame_from(rows).set_index([*X.SESSION, "marker"]), violations, int(SCALED_READS["n"])


def _compare(a: np.ndarray, b: np.ndarray, sc: float, gain: float, log_target: bool) -> dict:
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    d = (b[both] - a[both]) / sc
    node = {"rows_both": int(both.sum()),
            "availability_change": float((fa != fb).mean()) if len(a) else None,
            "median_abs": float(np.median(np.abs(d))) if d.size else None,
            "p95_abs": float(np.quantile(np.abs(d), 0.95)) if d.size else None}
    if log_target and d.size:
        exact = (np.log1p(gain * np.expm1(a[both])) - a[both]) / sc
        node["p95_abs_minus_exact"] = float(np.quantile(np.abs(d - exact), 0.95))
        node["p95_abs_minus_log_gain"] = float(np.quantile(np.abs(d - np.log(gain) / sc), 0.95))
    return node


def gain_response(base: pd.DataFrame, scaled: pd.DataFrame, gain: float, scale: np.ndarray) -> dict:
    """Per target on the baseline rows (a row lost in the scaled extraction counts as an availability change):
    normalized |change| quantiles on rows finite in both, availability change, exact and approximate log residuals."""
    s2 = scaled.reindex(base.index) if not scaled.empty else pd.DataFrame(index=base.index)
    out = {"rows": int(len(base))}
    for j, t in enumerate(E.TARGETS):
        a = base[t].to_numpy(float) if t in base else np.full(len(base), np.nan)
        b = s2[t].to_numpy(float) if t in s2 else np.full(len(base), np.nan)
        out[t] = _compare(a, b, scale[j], gain, t == "resp_log_amplitude")
    out["rest"] = {}
    for rc in REST_RESP:
        a = base[rc].to_numpy(float) if rc in base else np.full(len(base), np.nan)
        b = s2[rc].to_numpy(float) if rc in s2 else np.full(len(base), np.nan)
        out["rest"][rc] = _compare(a, b, scale[RESP_J], gain, True)
    return out


def stage_gain(frame: pd.DataFrame, path: str, *, modality: str, tasks: list, scale: list) -> None:
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = cloud.config()
        sc = np.asarray(scale, float)
        base, viol, _ = _extract_at(tasks, cfg, None, 1.0)
        out = {"modality": modality, "stream": STREAMS[modality], "recordings": len(tasks),
               "baseline_rows": int(len(base)),
               "baseline_sessions": int(base.index.droplevel(-1).nunique()) if not base.empty else 0, "gains": {}}
        if not base.empty:
            for g in GAINS:
                scaled, v, n_scaled = _extract_at(tasks, cfg, STREAMS[modality], g)
                viol += v
                out["gains"][str(g)] = gain_response(base, scaled, g, sc) | {"scaled_reads": n_scaled}
        out["eye_access_violations"] = int(viol)
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


def classify(part_a: dict) -> dict:
    """Frozen classification of each target under its own modality's gain; cross-talk under other modalities."""
    out = {}
    for t in E.TARGETS:
        node = part_a.get(MOD_OF[t]) or {}
        gains = node.get("gains") or {}
        if set(gains) != {str(g) for g in GAINS}:
            out[t] = {"class": "insufficient_data", "reason": "stage_missing_or_incomplete"}
            continue
        if any(int(gains[str(g)].get("scaled_reads", 0)) <= 0 for g in GAINS):
            out[t] = {"class": "insufficient_data", "reason": "gain_patch_not_effective"}
            continue
        rows = [gains[str(g)][t]["rows_both"] for g in GAINS]
        p95 = [gains[str(g)][t]["p95_abs"] for g in GAINS]
        avail = [gains[str(g)][t]["availability_change"] for g in GAINS]
        if min(rows) < MIN_ROWS or any(v is None for v in p95 + avail):
            out[t] = {"class": "insufficient_data", "reason": f"fewer_than_{MIN_ROWS}_rows"}
            continue
        ok_avail = max(avail) <= AVAIL_TOL
        if max(p95) <= INV_TOL and ok_avail:
            cls = "invariant"
        elif (t == "resp_log_amplitude" and ok_avail
              and max(gains[str(g)][t].get("p95_abs_minus_exact", np.inf) for g in GAINS) <= INV_TOL):
            cls = "log_additive"
        else:
            cls = "gain_sensitive"
        cross = []
        for m in MODALITIES:
            if m == MOD_OF[t] or not (part_a.get(m) or {}).get("gains"):
                continue
            nodes = [part_a[m]["gains"][str(g)][t] for g in GAINS]
            worst = max((n["p95_abs"] or 0.0) for n in nodes)
            moved = max((n["availability_change"] or 0.0) for n in nodes)
            if worst > 1e-9 or moved > 0:
                cross.append(m)
        out[t] = {"class": cls, "derived": DERIVED[t], "max_p95_abs": max(p95), "max_availability_change": max(avail),
                  "cross_talk": cross}
    return out


def label_h3(classes: dict) -> str:
    if any(classes[t]["class"] == "insufficient_data" for t in E.TARGETS):
        return "insufficient_data"
    bad = [t for t in E.TARGETS if classes[t]["class"] != DERIVED[t]]
    return "derivation_confirmed" if not bad else "derivation_refuted:" + ",".join(bad)


# ================================================================= Part B: modality-aware assurance
def gain_perturb(held: pd.DataFrame, g: float) -> pd.DataFrame:
    """Respiration gain g during calibration only: exact log1p transform of early-block amplitude and rest amplitude."""
    out = held.copy()
    early = out.order.le(EARLY)
    v = out.loc[early, "resp_log_amplitude"].astype(float)
    out.loc[early, "resp_log_amplitude"] = np.log1p(g * np.expm1(v))
    for rc in C10.RESP_REST:
        if rc in out.columns:
            out[rc] = np.log1p(g * np.expm1(out[rc].astype(float)))
    return out


def perturb(held: pd.DataFrame, scenario: str, scale: np.ndarray) -> pd.DataFrame:
    if scenario.startswith("GAIN_"):
        return gain_perturb(held, float(scenario.split("_", 1)[1]))
    return C10.perturb(held, scenario, scale)


def records(pop, test: pd.DataFrame) -> list[dict]:
    """Held Day-2 sessions with errors at budgets 0 and 5, pre-query diagnostics, |residual|, support and rest status."""
    residual, _ = pop.residualize(test)
    stim = pd.Series(True, index=test.index)
    out = []
    for support, q in C67.day_sessions(test, stim, stim, True, target_day=TARGET_DAY):
        q = q[residual.loc[q.index].notna().any(axis=1)]
        if q.empty:
            continue
        _, shift, diag = E._session_core(pop, support, q, residual, (0, K))
        base = residual.loc[q.index].to_numpy(dtype=float)
        sup = support[support.order.le(K)]
        out.append({
            "pid": str(q.participant_id.iloc[0]), "cohort": str(q.cohort.iloc[0]), "index": q.index.to_numpy(),
            "err": {k: np.abs(base - shift[k]) for k in (0, K)},
            "loo": {k: diag[k][0] for k in (0, K)}, "raw": {k: diag[k][1] for k in (0, K)},
            "err_pop": np.abs(base),
            "sup_obs": {m: int(sup[cal.TARGETS[m]].notna().any(axis=1).sum()) for m in MODALITIES},
            "rest_spec": [t in rr.FULL_REST_SPECS for t in E.TARGETS],
            "rest_ok": [bool(np.isfinite(rr.rest_value_from(q, rr.FULL_REST_SPECS[t]))) if t in rr.FULL_REST_SPECS
                        else True for t in E.TARGETS],
        })
    return out


def fit_fold(train: pd.DataFrame, cfg: dict):
    """C67.fit_day_fold, keeping the calibration records so population multipliers can be formed (natural data only)."""
    pop = C67.DayPopulation(train, cfg, TARGET_DAY)
    folds = sm.folds(train, E.CALIBRATION_FOLDS, "reliability-cal", cfg["seed"])
    cal_recs = []
    for f in sorted(folds.unique()):
        tr, te = train[folds != f], train[folds == f]
        if len(tr) < 30 or tr.participant_id.nunique() < 2:
            continue
        cal_recs += records(C67.DayPopulation(tr, cfg, TARGET_DAY), te)
    if len({r["pid"] for r in cal_recs}) < 5:
        raise E.EngineError("INSUFFICIENT_CALIBRATION", "fewer than 5 calibration participants")
    calib = {k: rel.calibrate(cal_recs, k) for k in (0, K)}
    mult_pop, caps = {}, 0
    for level in ri.LEVELS:
        m = np.full(J, np.nan)
        for j in range(J):
            m[j], cap = ri.cluster_quantile([r["err_pop"][:, j] for r in cal_recs], level)
            caps += int(cap)
        mult_pop[level] = m
    return pop, calib, mult_pop, caps


def halves(rec: dict, calib: dict, mult_pop: dict, level: float, scale: np.ndarray):
    """Half-widths per arm for one session, and the MAF level used per coordinate (0 base, 1 budget 0, 2 population)."""
    c5, c0 = calib[K], calib[0]
    s5 = rel.scales(rec["loo"][K], rec["raw"][K], c5["tau"], c5["tau_raw"])
    s0 = rel.scales(rec["loo"][0], rec["raw"][0], c0["tau"], c0["tau_raw"])
    h = {"BASE": c5["mult"][("personal", level)] * s5["personal"],
         "GLOBAL": c5["mult"][("global", level)] * s5["global"],
         "RAW": c5["mult"][("raw", level)] * s5["raw"]}
    maf, used = h["BASE"].copy(), np.zeros(J, dtype=int)
    for j, t in enumerate(E.TARGETS):
        if rec["sup_obs"][MOD_OF[t]] > 0:
            continue
        if (not rec["rest_spec"][j]) or rec["rest_ok"][j]:
            maf[j], used[j] = c0["mult"][("personal", level)][j] * s0["personal"][j], 1
        else:
            maf[j], used[j] = mult_pop[level][j], 2
    env = maf.copy()
    env[RESP_J] += np.log(ENV_GAIN) / scale[RESP_J]
    h["MAF"], h["MAF_ENV"] = maf, env
    return h, used


def _q_mean(x: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.nanmean(x) if np.isfinite(x).any() else np.nan
    return float(v)


def session_metrics(rec: dict, h: dict, level: float) -> dict:
    e = rec["err"][K]
    alpha = 1.0 - level
    out = {}
    evaluated = np.isfinite(e).any(axis=0)
    for arm, half in h.items():
        w = np.broadcast_to(half, e.shape)
        ok = np.isfinite(e) & np.isfinite(w)
        cov = np.where(ok, (e <= w).astype(float), np.nan)
        isc = np.where(ok, 2 * w + (2 / alpha) * np.maximum(0.0, e - w), np.nan)
        wid = np.where(ok, 2 * w, np.nan)
        node = {"cov": _q_mean(ri.per_query(cov)), "isc": _q_mean(ri.per_query(isc)), "wid": _q_mean(ri.per_query(wid)),
                "resp_amp_cov": _q_mean(cov[:, RESP_J]), "resp_amp_isc": _q_mean(isc[:, RESP_J]),
                "resp_amp_wid": _q_mean(wid[:, RESP_J])}
        for m, idx in MOD_IDX.items():
            node[f"cov_{m}"] = _q_mean(np.nanmean(cov[:, idx], axis=1) if np.isfinite(cov[:, idx]).any() else cov[:, idx[0]])
            node[f"isc_{m}"] = _q_mean(np.nanmean(isc[:, idx], axis=1) if np.isfinite(isc[:, idx]).any() else isc[:, idx[0]])
        node["nonfinite_half_widths"] = int((~np.isfinite(np.asarray(half)) & evaluated).sum())
        out[arm] = node
    return out


def _mean(vals) -> float | None:
    a = np.array([np.nan if v is None else v for v in vals], dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else None


def summarize_b(per: dict, used: dict, cohorts: dict, fell_back: dict | None = None) -> dict:
    """per[scenario][level][arm] = list of per-session metric dicts (one session per ID on Day 2)."""
    out = {}
    for s, by_level in per.items():
        node = {}
        for lv, by_arm in by_level.items():
            node[lv] = {arm: {k: (int(sum(m[k] for m in ms)) if k == "nonfinite_half_widths" else _mean([m[k] for m in ms]))
                              for k in ms[0]} for arm, ms in by_arm.items()}
        u = np.array(used[s])
        node["maf_level_share"] = {"base": float((u == 0).mean()), "budget0": float((u == 1).mean()),
                                   "population": float((u == 2).mean())} if u.size else None
        out[s] = node
    nat = per["NATURAL"]["90"]
    out["natural_by_cohort_cov90"] = {
        c: {arm: _mean([m["cov"] for m, cc in zip(nat[arm], cohorts["NATURAL"]) if cc == c]) for arm in ("BASE", "MAF")}
        | {"ids": int(sum(cc == c for cc in cohorts["NATURAL"]))}
        for c in sorted(set(cohorts["NATURAL"]))}
    paired = {}
    for arm in ("MAF", "MAF_ENV"):
        d = np.array([a["isc"] - b["isc"] for a, b in zip(nat[arm], nat["BASE"])], dtype=float)
        paired[f"{arm}_minus_BASE_isc90"] = C67._boot_mean_and_p(d, SEED)
    out["natural_paired"] = paired
    fb = (fell_back or {}).get("NATURAL") or []
    idx = [i for i, f in enumerate(fb) if f]
    out["natural_fallback_sessions_session_level"] = {
        "sessions": len(idx),
        "isc90_BASE": _mean([nat["BASE"][i]["isc"] for i in idx]) if idx else None,
        "isc90_MAF": _mean([nat["MAF"][i]["isc"] for i in idx]) if idx else None,
        "cov90_BASE": _mean([nat["BASE"][i]["cov"] for i in idx]) if idx else None,
        "cov90_MAF": _mean([nat["MAF"][i]["cov"] for i in idx]) if idx else None}
    def diff(key):
        a, b = _mean([m[key] for m in nat["MAF_ENV"]]), _mean([m[key] for m in nat["MAF"]])
        return None if a is None or b is None else a - b

    out["H2_natural_cost_resp_amp"] = {"width90_MAF_ENV_minus_MAF": diff("resp_amp_wid"),
                                       "isc90_MAF_ENV_minus_MAF": diff("resp_amp_isc")}
    fc = (fell_back or {}).get("NATURAL_coords") or []
    out["natural_fallback_coordinates"] = {
        "coordinate_sessions": len(fc),
        **{f"{k}90_{arm}": _mean([x[f"{k}_{arm}"] for x in fc]) if fc else None
           for k in ("isc", "cov") for arm in ("BASE", "MAF")}}
    return out


def label_h1(b: dict) -> str:
    drops = {"DROP_EEG": "EEG", "DROP_ECG": "ECG", "DROP_EDA": "EDA", "DROP_RESP": "Respiration"}
    covs = [b[s]["90"]["MAF"][f"cov_{m}"] for s, m in drops.items()]
    nat_cov, nat_maf, nat_base = b["NATURAL"]["90"]["MAF"]["cov"], b["NATURAL"]["90"]["MAF"]["isc"], b["NATURAL"]["90"]["BASE"]["isc"]
    if any(v is None for v in covs + [nat_cov, nat_maf, nat_base]):
        return "insufficient_data"
    if min(covs) < 0.85:
        return "fallback_insufficient"
    if nat_cov < 0.85 or nat_maf > 1.01 * nat_base:
        return "natural_cost_too_high"
    return "modality_aware_intervals_restore_coverage"


def label_h2(b: dict) -> str:
    covs = [b[f"GAIN_{g}"]["90"]["MAF_ENV"]["resp_amp_cov"] for g in GAINS]
    if any(v is None for v in covs):
        return "insufficient_data"
    return "envelope_holds_within_declared_range" if min(covs) >= 0.85 else "envelope_fails"


def analyse_b(frame: pd.DataFrame) -> dict:
    cfg = E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])
    per = {s: {lv: {a: [] for a in ARMS} for lv in ("80", "90")} for s in SCENARIOS}
    used = {s: [] for s in SCENARIOS}
    fell_back = {s: [] for s in SCENARIOS} | {"NATURAL_coords": []}
    cohorts = {s: [] for s in SCENARIOS}
    rest_slopes = []
    keys = {s: [] for s in SCENARIOS}
    caps = 0
    for f in sorted(outer.unique()):
        pop, calib, mult_pop, c = fit_fold(frame[outer != f], cfg)
        caps += c + sum(int(calib[k]["caps"]) for k in calib)
        m = pop.rest_m.get(RESP_J) if isinstance(pop.rest_m, dict) else None
        if m is not None:  # (c, sp, b0, b1, feature): raw target units per raw rest unit inside the clip range
            rest_slopes.append(float(m[3] * pop.scale[RESP_J] / m[1]))
        held = frame[outer == f]
        for s in SCENARIOS:
            for rec in records(pop, perturb(held, s, pop.scale)):
                keys[s] += [f"{hashlib.sha256(rec['pid'].encode()).hexdigest()[:16]}:{int(i)}" for i in rec["index"]]
                cohorts[s].append(rec["cohort"])
                for level in ri.LEVELS:
                    h, u = halves(rec, calib, mult_pop, level, pop.scale)
                    lv = str(int(round(level * 100)))
                    for arm, m in session_metrics(rec, h, level).items():
                        per[s][lv][arm].append(m)
                    if lv == "90":
                        ev = np.isfinite(rec["err"][K]).any(axis=0)
                        used[s] += list(u[ev])
                        fell_back[s].append(bool((u[ev] > 0).any()))
                        if s == "NATURAL":  # per fallback coordinate (A1.1): MAF vs BASE on that coordinate only
                            e = rec["err"][K]
                            for j in np.flatnonzero(ev & (u > 0)):
                                fin = np.isfinite(e[:, j])
                                row = {}
                                for arm in ("BASE", "MAF"):
                                    w = h[arm][j]
                                    row[f"cov_{arm}"] = float((e[fin, j] <= w).mean())
                                    row[f"isc_{arm}"] = float(np.mean(2 * w + (2 / (1 - level))
                                                                      * np.maximum(0.0, e[fin, j] - w)))
                                fell_back["NATURAL_coords"].append(row)
    digests = {s: hashlib.sha256("\n".join(sorted(v)).encode()).hexdigest() for s, v in keys.items()}
    if len(set(digests.values())) != 1:
        raise RuntimeError("perturbation changed the query set")
    b = summarize_b(per, used, cohorts, fell_back)
    b["resp_rest_prior_slope_raw_by_fold"] = rest_slopes
    b["sessions"] = len(per["NATURAL"]["90"]["BASE"])
    b["queries"] = len(keys["NATURAL"])
    b["query_key_sha256"] = digests["NATURAL"]
    b["conformal_cap_hits"] = int(caps)
    return b


def stage_b(frame: pd.DataFrame, path: str) -> None:
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {"status": "computed", **analyse_b(frame)}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


def decide(part_a: dict, part_b: dict) -> dict:
    classes = classify(part_a)
    return {"H1_modality_aware": {"label": label_h1(part_b), "role": "primary"},
            "H2_gain_envelope": {"label": label_h2(part_b),
                                 "maf_env_resp_amp_cov90": {str(g): part_b[f"GAIN_{g}"]["90"]["MAF_ENV"]["resp_amp_cov"]
                                                            for g in GAINS},
                                 "base_resp_amp_cov90": {str(g): part_b[f"GAIN_{g}"]["90"]["BASE"]["resp_amp_cov"]
                                                         for g in GAINS}},
            "H3_identifiability": {"label": label_h3(classes), "classes": classes}}


# ================================================================= job
def run(data_dir, out_dir, *, mounted: bool, workers: int = 4) -> dict:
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
    receipt = {
        "study": "PhysioTrust Campaign E13 (gain identifiability and modality-aware assurance)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_sha256": manifest["files"]["FREEZE_E13.md"],
        "code_sha256": manifest["sha256"],
        "code_files": manifest["files"],
        "job_status": "started",
        "device": "cpu",
        "versions": cloud._versions(),
        "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    }
    cloud._write(out / REPORT, receipt)
    if mounted:
        excluded, cohort_evidence = C.mounted_exclusions(root)
    else:
        excluded, cohort_evidence = frozenset(), {"fixture": True}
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
    receipt["extraction"] = {
        "counts": counts,
        "recordings_planned": len(tasks),
        "workers": workers,
        "wall_seconds": round(time.monotonic() - t, 3),
        "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
        "unresolved_recording_manifest_sha256": unresolved,
        "eye_access_violations": int(counts["eye_access_violations"]),
        "recordings_without_violation_report": int(counts.get("timed_out_recordings", 0)
                                                   + counts.get("unattempted_recordings", 0)),
    }
    if not results:
        receipt["job_status"] = "no_rows"
        cloud._write(out / REPORT, receipt)
        return receipt
    frame = X.frame_from(results)
    receipt["population"] = cloud.population(frame)
    receipt["coverage_audit"] = C67.coverage_audit(frame)
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)
    scale = [float(x) for x in sm.scale_for(frame)]
    sample = tasks[:N_GAIN_RECORDINGS]
    plan = {"E13_assurance": (stage_b, frame)}
    for m in MODALITIES:
        plan[f"E13_gain_{m}"] = (partial(stage_gain, modality=m, tasks=sample, scale=scale), frame)
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded(plan, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    if stages["E13_assurance"][1]["status"] == "computed":  # A1.2: Part B alone defines completion
        part_b = stages["E13_assurance"][0]
        part_a = {m: (stages[f"E13_gain_{m}"][0] if stages[f"E13_gain_{m}"][1]["status"] == "computed"
                      else {"status": stages[f"E13_gain_{m}"][1]["status"]}) for m in MODALITIES}
        violations = sum(int(part_a[m].get("eye_access_violations", 0)) for m in MODALITIES if "gains" in part_a[m])
        receipt["extraction"]["eye_access_violations"] += violations
        receipt["extraction"]["part_a_stages_with_unknown_eye_access"] = [
            m for m in MODALITIES if "gains" not in part_a[m]]
        try:
            receipt["E13"] = {"status": "computed", "part_a": part_a, "part_b": part_b,
                              "decisions": decide(part_a, part_b), "gain_sample_recordings": len(sample)}
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001 - recorded, never partial
            receipt["E13"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E13"] = None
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
        raise RuntimeError(f"campaign E13 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
