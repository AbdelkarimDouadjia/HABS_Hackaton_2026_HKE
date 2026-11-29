"""Campaign E16: a split-conformal construction with a finite-sample guarantee, and joint multimodal coverage.

FREEZE_E16.md. Inside each E13 outer training set: the incumbent cross-fitted intervals (CF = E13 BASE) against a
proper participant split (FIT model and score function, CAL quantile, one query per CAL ID), its pooled variant,
Bonferroni and a max-score joint interval. Held IDs are scored on matched query keys. Runs on the HABS organizer mount
only after explicit owner approval. Outputs aggregates only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import campaign_e13 as C13
from . import campaign_e6_e7 as C67
from . import cloud
from . import engine as E
from . import reliability as rel
from . import study
from .method import reliability_intervals as ri
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e16_study.json"
COVERAGE = "PHYSIOTRUST_E16_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8
K, DAY, SEED = C13.K, C13.TARGET_DAY, 16
J = len(E.TARGETS)
LEVELS = (0.90, 0.80)
ARMS = ("CF", "SPLIT_SUB", "SPLIT_POOLED", "BONFERRONI", "MAX_SCORE")
SEEDS_SENS, BOOT = 20, 2000
MOD_IDX = C13.MOD_IDX


def code_manifest() -> dict:
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E16.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


# ================================================================= split-conformal pieces
def sigma(rec, tau, tau_raw):
    return rel.scales(rec["loo"][K], rec["raw"][K], tau, tau_raw)["personal"]


def fit_score_function(fit: pd.DataFrame, cfg: dict):
    """tau, tau_raw and per-coordinate normalizers c_j from a 2-fold cross-fit inside FIT only."""
    f2 = sm.folds(fit, 2, "e16-tau", cfg["seed"])
    recs = []
    for k in (0, 1):
        tr, te = fit[f2 != k], fit[f2 == k]
        if len(tr) >= 30 and tr.participant_id.nunique() >= 2:
            recs += C13.records(C67.DayPopulation(tr, cfg, DAY), te)
    if len({r["pid"] for r in recs}) < 3:
        raise E.EngineError("INSUFFICIENT_CALIBRATION", "too few FIT participants for the score function")
    tau, tau_raw, _ = rel.priors(recs, K)
    per_id = [np.nanmedian(r["err"][K] / sigma(r, tau, tau_raw), axis=0) for r in recs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c = np.nanmedian(np.vstack(per_id), axis=0)
    return tau, tau_raw, np.where(np.isfinite(c) & (c > 0), c, 1.0)


def conformal_rank(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal threshold: the ceil((n+1)(1-alpha))-th smallest of n exchangeable scores (inf if > n)."""
    s = np.sort(scores[np.isfinite(scores)])
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(s[k - 1]) if 1 <= k <= n else np.inf


def one_per_id(cal_scores: list, rng) -> np.ndarray:
    """Per coordinate: one score per CAL ID, from a query drawn uniformly among that ID's finite queries."""
    width = cal_scores[0].shape[1] if cal_scores else J
    out = np.full((len(cal_scores), width), np.nan)
    for i, s in enumerate(cal_scores):
        for j in range(width):
            fin = np.flatnonzero(np.isfinite(s[:, j]))
            if len(fin):
                out[i, j] = s[rng.choice(fin), j]
    return out


def one_max_per_id(cal_max: list, rng) -> np.ndarray:
    out = np.full(len(cal_max), np.nan)
    for i, s in enumerate(cal_max):
        fin = np.flatnonzero(np.isfinite(s))
        if len(fin):
            out[i] = s[rng.choice(fin)]
    return out


def max_score(err, sig, c) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z = err / (sig * c)
        return np.where(np.isfinite(z).any(axis=1), np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=1), np.nan)


def split_thresholds(cal_scores, cal_max, alpha, seed):
    rng = np.random.default_rng(seed)
    sub = one_per_id(cal_scores, rng)
    q_sub = np.array([conformal_rank(sub[:, j], alpha) for j in range(J)])
    q_bon = np.array([conformal_rank(sub[:, j], alpha / J) for j in range(J)])
    q_max = conformal_rank(one_max_per_id(cal_max, rng), alpha)
    q_pool = np.array([ri.cluster_quantile([s[:, j] for s in cal_scores], 1 - alpha)[0] for j in range(J)])
    return q_sub, q_bon, q_max, q_pool


# ================================================================= held metrics
def session_row(rec, half: np.ndarray, level: float, units=None) -> dict:
    """Per-session metrics in common units (A1: SPLIT errors and widths are rescaled into CF units).

    An infinite half-width (rank above n) counts as covered and is excluded from width and interval score; its share
    is reported."""
    u = np.ones(J) if units is None else np.asarray(units, float)
    e = rec["err"][K] * u
    alpha = 1 - level
    w = np.broadcast_to(np.asarray(half, float) * u, e.shape)
    fin_e = np.isfinite(e)
    inf_w = np.isinf(w)
    covd = np.where(fin_e, np.where(inf_w, 1.0, (e <= w).astype(float)), np.nan)
    okw = fin_e & np.isfinite(w)
    isc = np.where(okw, 2 * w + (2 / alpha) * np.maximum(0.0, e - w), np.nan)
    wid = np.where(okw, 2 * w, np.nan)
    anyq = fin_e.any(axis=1)
    joint = np.where(anyq, np.all(np.where(fin_e, np.where(inf_w, True, e <= w), True), axis=1).astype(float), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        row = {"cov": float(np.nanmean(covd)), "isc": float(np.nanmean(isc)) if np.isfinite(isc).any() else np.nan,
               "wid": float(np.nanmean(wid)) if np.isfinite(wid).any() else np.nan,
               "joint": float(np.nanmean(joint)), "mae": float(np.nanmean(e)),
               "inf_share": float((inf_w & fin_e).sum() / max(int(fin_e.sum()), 1)),
               "cov_j": np.nanmean(covd, axis=0), "wid_j": np.nanmean(wid, axis=0), "isc_j": np.nanmean(isc, axis=0)}
        for m, idx in MOD_IDX.items():
            row[f"cov_{m}"] = float(np.nanmean(covd[:, idx])) if np.isfinite(covd[:, idx]).any() else np.nan
    return row


def _mean(rows, key):
    v = np.array([r[key] for r in rows], float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else None


def _vec(rows, key):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.nanmean(np.vstack([r[key] for r in rows]), axis=0)
    return [float(x) if np.isfinite(x) else None for x in v]


def _boot_ratio(a, b, rng):
    """ID bootstrap of mean(a)/mean(b) - 1 on paired sessions (None if nothing is finite)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 2 or b.mean() == 0:
        return None, [None, None]
    vals = []
    for _ in range(BOOT):
        i = rng.integers(0, len(a), len(a))
        vals.append(a[i].mean() / b[i].mean() - 1)
    return float(a.mean() / b.mean() - 1), [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]


def _boot_mean(a, rng):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return None, [None, None]
    vals = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(BOOT)]
    return float(a.mean()), [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]


def _key(pid, i):
    return f"{hashlib.sha256(pid.encode()).hexdigest()[:16]}:{int(i)}"  # E13 key format


def analyse(frame: pd.DataFrame) -> dict:
    cfg = E.config()
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])
    rows = {lv: {a: [] for a in ARMS} for lv in LEVELS}
    cohorts, keys = [], []
    sens_cov = {lv: [[] for _ in range(SEEDS_SENS)] for lv in LEVELS}
    info = {"cal_ids_by_fold": [], "fit_ids_by_fold": [], "bonferroni_infinite_coordinates": {str(int(lv * 100)): 0 for lv in LEVELS},
            "split_sub_infinite_coordinates": {str(int(lv * 100)): 0 for lv in LEVELS}}
    for f in sorted(outer.unique()):
        train, held = frame[outer != f], frame[outer == f]
        pop, calib, mult_pop, _ = C13.fit_fold(train, cfg)
        test_cf = C13.records(pop, held)
        split = sm.folds(train, 3, "e16-split", cfg["seed"])
        fit, cal_ = train[split != 0], train[split == 0]
        info["fit_ids_by_fold"].append(int(fit.participant_id.nunique()))
        info["cal_ids_by_fold"].append(int(cal_.participant_id.nunique()))
        pop_s = C67.DayPopulation(fit, cfg, DAY)
        units = np.asarray(pop_s.scale, float) / np.asarray(pop.scale, float)  # A1: SPLIT into CF units
        tau, tau_raw, c = fit_score_function(fit, cfg)
        cal_recs = C13.records(pop_s, cal_)
        cal_scores = [r["err"][K] / sigma(r, tau, tau_raw) for r in cal_recs]
        cal_max = [max_score(r["err"][K], sigma(r, tau, tau_raw), c) for r in cal_recs]
        test_sp = C13.records(pop_s, held)
        kc = sorted(_key(r["pid"], i) for r in test_cf for i in r["index"])
        ks = sorted(_key(r["pid"], i) for r in test_sp for i in r["index"])
        if kc != ks:
            raise RuntimeError(f"fold {f}: split and cross-fitted constructions do not share the query set")
        keys += kc
        by_pid = {r["pid"]: r for r in test_sp}
        for lv in LEVELS:
            q_sub, q_bon, q_max, q_pool = split_thresholds(cal_scores, cal_max, 1 - lv, [SEED, int(f), int(lv * 100)])
            info["bonferroni_infinite_coordinates"][str(int(lv * 100))] += int(np.isinf(q_bon).sum())
            info["split_sub_infinite_coordinates"][str(int(lv * 100))] += int(np.isinf(q_sub).sum())
            alt = [split_thresholds(cal_scores, cal_max, 1 - lv, [SEED + 1 + s_, int(f), int(lv * 100)])[0]
                   for s_ in range(SEEDS_SENS)]
            for rc in test_cf:
                rs = by_pid[rc["pid"]]
                sg = sigma(rs, tau, tau_raw)
                halves = {"SPLIT_SUB": q_sub * sg, "SPLIT_POOLED": q_pool * sg, "BONFERRONI": q_bon * sg,
                          "MAX_SCORE": q_max * sg * c}
                rows[lv]["CF"].append(session_row(rc, C13.halves(rc, calib, mult_pop, lv, pop.scale)[0]["BASE"], lv))
                for a, h in halves.items():
                    rows[lv][a].append(session_row(rs, h, lv, units))
                for s_, qa in enumerate(alt):
                    sens_cov[lv][s_].append(session_row(rs, qa * sg, lv, units)["cov"])
                if lv == LEVELS[0]:
                    cohorts.append(rc["cohort"])
    rng = np.random.default_rng(SEED)
    out = {"sessions": len(cohorts), "queries": len(keys),
           "query_key_sha256": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest(), "split": info,
           "units": "SPLIT errors and widths rescaled into CF normalized units per fold (A1)", "levels": {}}
    coh = np.array(cohorts)
    for lv in LEVELS:
        node = {}
        for a in ARMS:
            rr = rows[lv][a]
            n = {k: _mean(rr, k) for k in ("cov", "isc", "wid", "joint", "mae", "inf_share")}
            n |= {f"cov_{m}": _mean(rr, f"cov_{m}") for m in MOD_IDX}
            mods = [v for k, v in n.items() if k.startswith("cov_") and v is not None]
            n["worst_modality_cov"] = min(mods) if mods else None
            n["cov_by_coordinate"] = dict(zip(E.TARGETS, _vec(rr, "cov_j")))
            n["width_by_coordinate"] = dict(zip(E.TARGETS, _vec(rr, "wid_j")))
            n["isc_by_coordinate"] = dict(zip(E.TARGETS, _vec(rr, "isc_j")))
            cj = [v for v in n["cov_by_coordinate"].values() if v is not None]
            n["min_coordinate_cov"] = min(cj) if cj else None
            n["cov_by_cohort"] = {str(k): _mean([r for r, cc in zip(rr, coh) if cc == k], "cov") for k in sorted(set(coh))}
            n["joint_by_cohort"] = {str(k): _mean([r for r, cc in zip(rr, coh) if cc == k], "joint") for k in sorted(set(coh))}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                per_id = np.array([np.nanmean(r["cov_j"]) for r in rr], float)
            fin = np.isfinite(per_id)
            n["ids_more_than_10_under_share"] = float(np.mean(per_id[fin] < lv - 0.10)) if fin.any() else None
            n["ids_evaluated"] = int(fin.sum())
            n["joint_ci95"] = _boot_mean([r["joint"] for r in rr], rng)[1]
            n["cov_ci95"] = _boot_mean([r["cov"] for r in rr], rng)[1]
            node[a] = n
        sub, cf = rows[lv]["SPLIT_SUB"], rows[lv]["CF"]
        node["isc_rel_change_sub_vs_cf"] = _boot_ratio([r["isc"] for r in sub], [r["isc"] for r in cf], rng)
        node["mae_rel_change_split_vs_cf"] = _boot_ratio([r["mae"] for r in sub], [r["mae"] for r in cf], rng)
        node["width_ratio_max_vs_bonferroni"] = _boot_ratio([r["wid"] for r in rows[lv]["MAX_SCORE"]],
                                                            [r["wid"] for r in rows[lv]["BONFERRONI"]], rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cov_s = np.array([np.nanmean(v) for v in sens_cov[lv]], float)
        node["split_sub_seed_sensitivity_cov"] = {"min": float(np.nanmin(cov_s)), "max": float(np.nanmax(cov_s)),
                                                  "mean": float(np.nanmean(cov_s))}
        out["levels"][str(int(lv * 100))] = node
    return out


def decide(a: dict) -> dict:
    n = a["levels"]["90"]
    _, (lo, hi) = n["isc_rel_change_sub_vs_cf"]
    if a["split"]["split_sub_infinite_coordinates"]["90"] > 0:
        h1 = "split_sub_infinite"  # A2: an infinite coordinate would drop out of SPLIT_SUB's interval score only
    elif lo is None or hi is None:
        h1 = "insufficient"
    else:
        h1 = "validity_is_cheap" if hi < 0.05 else ("validity_is_costly" if lo > 0.05 else "inconclusive")
    jsub = n["SPLIT_SUB"]["joint_ci95"]
    h2a = ("insufficient" if jsub[1] is None else
           "marginal_intervals_not_jointly_valid" if jsub[1] < 0.85 else "marginal_joint_not_shown_low")
    jmax = n["MAX_SCORE"]["joint_ci95"]
    h2b = "insufficient" if jmax[0] is None else ("joint_target_met" if jmax[0] >= 0.87 else "joint_target_not_met")
    if a["split"]["bonferroni_infinite_coordinates"]["90"] > 0:
        h2c = "bonferroni_infeasible"  # A1: alpha/J needs n_CAL >= 99 at 90%
    else:
        _, (rlo, rhi) = n["width_ratio_max_vs_bonferroni"]
        h2c = ("insufficient" if rlo is None else "max_score_narrower" if rhi < 0 else
               "bonferroni_narrower" if rlo > 0 else "no_difference")
    return {"H1": h1, "H2a": h2a, "H2b": h2b, "H2c": h2c}


def stage_analysis(frame: pd.DataFrame, path: str) -> None:
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = {"status": "computed", **analyse(frame)}
        except Exception as err:  # noqa: BLE001 - the type is recorded so a failure is diagnosable
            out = {"status": "failed", "error": type(err).__name__}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


# ================================================================= orchestration (as E15)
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
    receipt = {"study": "PhysioTrust Campaign E16 (split-conformal validity and joint coverage)",
               "mode": "organizer_mount" if mounted else "synthetic_fixture",
               "protocol_sha256": manifest["files"]["FREEZE_E16.md"], "code_sha256": manifest["sha256"],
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
    stages = cloud._bounded({"E16_split": (stage_analysis, frame)}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    if stages["E16_split"][1]["status"] == "computed" and stages["E16_split"][0].get("status") == "failed":
        receipt["E16"] = None
        receipt["job_status"] = "analysis_failed:" + stages["E16_split"][0]["error"]
    elif stages["E16_split"][1]["status"] == "computed":
        a = stages["E16_split"][0]
        try:
            receipt["E16"] = {"status": "computed", "analysis": a, "decisions": decide(a)}
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001 - recorded, never partial
            receipt["E16"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E16"] = None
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
        raise RuntimeError(f"campaign E16 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
