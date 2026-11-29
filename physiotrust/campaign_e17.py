"""Campaign E17: information-time validity — does the result depend on the organizer's preprocessing? (FREEZE_E17.md)

Part A inventories CURATED coverage and PREPROCESSED documentation (names, hashes, keyword flags only). Part B zeroes every
emotion-video sample after the calibration window and checks that calibration-period features are bit-identical (our
pipeline's prefix containment), on both tiers. Part C extracts the eligible recordings from CURATED and PREPROCESSED and
runs the frozen E13 Day-2 budget-5 machinery on each, on matched trial keys. Runs on the HABS organizer mount only after
explicit owner approval. Outputs aggregates only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import campaign_e13 as C13
from . import campaign_e6_e7 as C67
from . import cloud
from . import engine as E
from . import study
from .method import reliability_intervals as ri
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F
from .raw import guard as G

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e17_study.json"
COVERAGE = "PHYSIOTRUST_E17_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1700, "analysis_seconds": 1400, "finalize_seconds": 90}
WORKERS = 8
N_PREFIX, FIRST_QUERY_ORDER, K, SEED, BOOT = 20, 11, C13.K, 17, 2000
SUPPORT_BOUNDARY = K + 1  # A1: also test the budget-5 support boundary (descriptive)
KEYWORDS = {"filter": r"filter", "zero_phase": r"zero.?phase|filtfilt", "ica": r"\bica\b|independent component",
            "interpolation": r"interpolat", "rereference": r"re-?referenc", "causal": r"causal",
            "normalization": r"normali[sz]"}
TIERS = ("CURATED", "PREPROCESSED")


def code_manifest() -> dict:
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E17.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


# ================================================================= Part A
def curated(rec: X.Recording, root: Path) -> X.Recording | None:
    """The CURATED recording of the same name (own metadata and record map), or None if incomplete."""
    pid = rec.bdf.parent.name
    folder = root / "CURATED" / pid
    bdf, meta = folder / rec.bdf.name, folder / rec.metadata.name
    if bdf.is_file() and bdf.with_suffix(".record_map").is_file() and meta.is_file():
        return replace(rec, bdf=bdf, metadata=meta)
    return None


DOC_CAP = 5_000_000
DOC_MAX_FILES, DOC_MAX_TOTAL = 200, 50_000_000  # A2
MIN_MATCHED_IDS = 10  # A2
PARTICIPANT_LIKE = re.compile(r"(?i)\bP[0-9]+|sub-")  # A2: never scan participant-like folders or files


def documentation(root: Path) -> list:
    """A1: non-participant files at the PREPROCESSED root and one level of non-participant subfolders."""
    out = []
    tree = root / "PREPROCESSED"
    if not tree.is_dir():
        return out
    candidates = [p for p in tree.iterdir() if p.is_file()]
    for d in tree.iterdir():
        if d.is_dir() and not PARTICIPANT_LIKE.search(d.name):
            candidates += [p for p in d.iterdir() if p.is_file()]
    total = 0
    for p in sorted(candidates):
        if p.suffix.lower() in {".bdf", ".record_map"} or PARTICIPANT_LIKE.search(p.name):
            continue
        if len(out) >= DOC_MAX_FILES or total >= DOC_MAX_TOTAL:
            break
        with open(p, "rb") as fh:
            text = fh.read(DOC_CAP)
        total += len(text)
        low = text.decode("utf-8", "ignore").lower()
        name = p.relative_to(tree).as_posix()
        if re.search(r"\bP[0-9]+\b", name):
            name = "hashed:" + hashlib.sha256(name.encode()).hexdigest()[:16]
        out.append({"name": name, "extension": p.suffix.lower(), "sha256": hashlib.sha256(text).hexdigest(),
                    "bytes_read": len(text), "truncated": p.stat().st_size > DOC_CAP,
                    "keywords": {k: bool(re.search(v, low)) for k, v in KEYWORDS.items()}})
    return out


# ================================================================= Part B
class ZeroAfterReader(G.GuardedReader):
    """The guarded reader with every sample at or after `cutoff_s` set to zero (emotion-video file only)."""

    def __init__(self, path, streams, *, cutoff_s: float, **kwargs):
        super().__init__(path, streams, **kwargs)
        self._cutoff = float(cutoff_s)

    def readSignal(self, k, *args, **kwargs):  # noqa: N802 (pyedflib API)
        v = np.array(super().readSignal(k, *args, **kwargs), dtype=float, copy=True)
        start = int(args[0]) if args else int(kwargs.get("start", 0))
        cut = round(self._cutoff * float(self.getSampleFrequency(k)))
        idx = start + np.arange(len(v))
        v[idx >= cut] = 0.0
        return v


def _measure(rec, cfg, opener=None):
    orig = X.open_reader
    try:
        if opener is not None:
            X.open_reader = opener
        rows, counts, _ = cloud.measure(rec, cfg)
    finally:
        X.open_reader = orig
    return rows, counts


def _same(a, b) -> bool:
    a = float(a) if a is not None else np.nan
    b = float(b) if b is not None else np.nan
    return (np.isnan(a) and np.isnan(b)) or a == b


def _prefix_one(ref, pert, boundary: int, cols):
    by = {int(r["marker"]): r for r in pert}
    compared = violated = query = changed = 0
    for r in ref:
        p = by.get(int(r["marker"]))
        same = p is not None and all(_same(r.get(c), p.get(c)) for c in cols)
        if int(r["order"]) < boundary:
            compared += 1
            violated += int(not same)
        elif any(np.isfinite(float(r.get(c))) for c in X.FEATURES if r.get(c) is not None):
            query += 1  # A1: only rows with a finite reference feature can demonstrate the perturbation
            changed += int(not same)
    return compared, violated, query, changed


def prefix_test(tasks: list, cfg: dict) -> dict:
    cols = X.FEATURES + X.QUALITY
    acc = {b: dict(compared=0, violated=0, query=0, changed=0, recs=0, failed=0) for b in (FIRST_QUERY_ORDER, SUPPORT_BOUNDARY)}
    viol = 0
    for rec in tasks:
        ref, c1 = _measure(rec, cfg)  # A2: one reference pass per recording
        viol += int(c1.get("eye_access_violations", 0))
        for boundary, a in acc.items():
            starts = [float(r["start_s"]) for r in ref if int(r["order"]) >= boundary]
            if not ref or not starts:
                continue
            cutoff = min(starts)
            pert, c2 = _measure(rec, cfg, lambda path, streams, **kw: ZeroAfterReader(path, streams, cutoff_s=cutoff, **kw))
            viol += int(c2.get("eye_access_violations", 0))
            if not pert or c2.get("failed_recordings"):
                a["failed"] += 1  # A1: a failed perturbed pass is excluded, never counted as a violation
                continue
            a["recs"] += 1
            x = _prefix_one(ref, pert, boundary, cols)
            a["compared"] += x[0]
            a["violated"] += x[1]
            a["query"] += x[2]
            a["changed"] += x[3]
    out = {}
    for boundary, a in acc.items():
        share = a["changed"] / a["query"] if a["query"] else None
        if a["recs"] < 10 or a["compared"] < 100 or share is None or share < 0.99:
            label = "insufficient"
        else:
            label = "prefix_contained" if a["violated"] == 0 else f"prefix_violated:{a['violated']}"
        out[boundary] = {"recordings": a["recs"], "perturbed_failed": a["failed"],
                         "calibration_rows_compared": a["compared"], "calibration_rows_differing": a["violated"],
                         "query_rows_with_finite_reference": a["query"], "query_rows_changed_share": share,
                         "label": label}
    return {**out[FIRST_QUERY_ORDER], "support_boundary": out[SUPPORT_BOUNDARY], "eye_access_violations": viol}


def stage_prefix(payload, path: str) -> None:
    tasks_by_tier, cfg = payload
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {"status": "computed", **{t: prefix_test(tasks_by_tier[t], cfg) for t in TIERS}}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


# ================================================================= Part C
def _keyed(frame: pd.DataFrame) -> pd.Series:
    return frame.participant_id.astype(str) + "|" + frame.day.astype(str) + "|" + frame.marker.astype(str)


def agreement(P: pd.DataFrame, Cf: pd.DataFrame) -> dict:
    kp, kc = _keyed(P), _keyed(Cf)
    common = sorted(set(kp) & set(kc))
    a = P.set_index(kp).loc[common]
    b = Cf.set_index(kc).loc[common]
    scale = dict(zip(E.TARGETS, sm.scale_for(P)))
    out = {"trials_P": int(len(P)), "trials_C": int(len(Cf)), "trials_common": len(common), "targets": {}}
    for t in E.TARGETS:
        x, y = a[t].to_numpy(float), b[t].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y)
        out["targets"][t] = {"finite_P": float(np.isfinite(x).mean()) if len(x) else None,
                             "finite_C": float(np.isfinite(y).mean()) if len(y) else None,
                             "pearson_r": float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 2 else None,
                             "median_abs_diff_norm": float(np.median(np.abs(x[m] - y[m])) / scale[t]) if m.any() else None}
    return out, common


def pathway(frame: pd.DataFrame, keep: set, cfg: dict) -> dict:
    """Per query key: participant, errors at budgets 0 and K, the BASE 90% half-widths, and cohort."""
    f = frame[_keyed(frame).isin(keep)]
    outer = sm.folds(f, study.OUTER_FOLDS, "session-outer", cfg["seed"])
    keyed = _keyed(f)
    out = {}
    for fo in sorted(outer.unique()):
        pop, calib, mult_pop, _ = C13.fit_fold(f[outer != fo], cfg)
        for rec in C13.records(pop, f[outer == fo]):
            h = C13.halves(rec, calib, mult_pop, 0.90, pop.scale)[0]["BASE"]
            for row, i in enumerate(rec["index"]):
                out[keyed.loc[i]] = (rec["pid"], rec["err"][0][row], rec["err"][K][row], h, rec["cohort"])
    return out


def _query_stats(e0, e5, h, mask):
    """Per-query means over the jointly finite cells (A1)."""
    if not mask.any():
        return None
    m = mask
    return {"mae0": float(e0[m].mean()), "mae5": float(e5[m].mean()), "cov": float((e5[m] <= h[m]).mean()),
            "isc": float((2 * h[m] + 20 * np.maximum(0.0, e5[m] - h[m])).mean())}


def compare(PP: dict, CC: dict) -> dict:
    keys = sorted(set(PP) & set(CC))
    per = {"P": {}, "C": {}}
    cells = {"P": 0}
    per_target = np.zeros(len(E.TARGETS), dtype=int)
    for k in keys:
        p_, c_ = PP[k], CC[k]
        mask = (np.isfinite(p_[1]) & np.isfinite(p_[2]) & np.isfinite(p_[3])
                & np.isfinite(c_[1]) & np.isfinite(c_[2]) & np.isfinite(c_[3]))  # A1: same cells in both pathways
        qs = {name: _query_stats(src[1], src[2], src[3], mask) for name, src in (("P", p_), ("C", c_))}
        if qs["P"] is None:
            continue
        cells["P"] += int(mask.sum())
        per_target += mask.astype(int)
        for name in ("P", "C"):
            per[name].setdefault(p_[0], []).append(qs[name])
    pids = sorted(per["P"])
    for name in ("P", "C"):
        per[name] = {p: {m: float(np.mean([q[m] for q in per[name][p]])) for m in ("mae0", "mae5", "cov", "isc")}
                     for p in pids}
    arr = {name: {m: np.array([per[name][p][m] for p in pids], float) for m in ("mae0", "mae5", "cov", "isc")}
           for name in per}

    def gain(a, idx):
        return 1 - np.nanmean(a["mae5"][idx]) / np.nanmean(a["mae0"][idx])

    rng = np.random.default_rng(SEED)
    allidx = np.arange(len(pids))
    bs = {"GP": [], "GC": [], "D": [], "covC": [], "covP": []}
    for _ in range(BOOT):
        i = rng.integers(0, len(pids), len(pids))
        gp, gc = gain(arr["P"], i), gain(arr["C"], i)
        bs["GP"].append(gp)
        bs["GC"].append(gc)
        bs["D"].append(gc - gp)
        bs["covC"].append(np.nanmean(arr["C"]["cov"][i]))
        bs["covP"].append(np.nanmean(arr["P"]["cov"][i]))
    q = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]
    cohorts = sorted({PP[k][4] for k in keys})
    if len(pids) < 2:
        return {"matched_queries": len(keys), "matched_ids": len(pids), "matched_cells": cells["P"], "P": None, "C": None}
    return {"matched_queries": len(keys), "matched_ids": len(pids), "matched_cells": cells["P"],
            "matched_cells_by_target": dict(zip(E.TARGETS, per_target.tolist())),
            "aggregation": "jointly finite cells; per-query mean, then per-participant mean, then mean over participants",
            "query_key_sha256": hashlib.sha256("\n".join(hashlib.sha256(k.encode()).hexdigest()[:16] for k in keys).encode()).hexdigest(),
            "P": {"cov90": float(np.nanmean(arr["P"]["cov"])), "cov90_ci95": q(bs["covP"]), "isc90": float(np.nanmean(arr["P"]["isc"])),
                  "mae0": float(np.nanmean(arr["P"]["mae0"])), "mae5": float(np.nanmean(arr["P"]["mae5"])),
                  "gain": float(gain(arr["P"], allidx)), "gain_ci95": q(bs["GP"])},
            "C": {"cov90": float(np.nanmean(arr["C"]["cov"])), "cov90_ci95": q(bs["covC"]), "isc90": float(np.nanmean(arr["C"]["isc"])),
                  "mae0": float(np.nanmean(arr["C"]["mae0"])), "mae5": float(np.nanmean(arr["C"]["mae5"])),
                  "gain": float(gain(arr["C"], allidx)), "gain_ci95": q(bs["GC"])},
            "gain_delta_C_minus_P": float(gain(arr["C"], allidx) - gain(arr["P"], allidx)), "gain_delta_ci95": q(bs["D"]),
            "cohorts": cohorts}


def stage_replication(payload, path: str) -> None:
    P, Cf = payload
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cfg = E.config()
            if len(Cf) == 0:
                out = {"status": "computed", "agreement": None, "evaluation": None, "curated_rows": 0}
            else:
                agree, common = agreement(P, Cf)
                keep = set(common)
                try:  # A2: a partly readable CURATED pathway is scored as insufficient, never crashes the job
                    ev = compare(pathway(P, keep, cfg), pathway(Cf, keep, cfg))
                except E.EngineError as err:
                    ev = {"curated_pathway_error": err.code}
                out = {"status": "computed", "agreement": agree, "evaluation": ev}
        except Exception as err:  # noqa: BLE001 - recorded so a failure is diagnosable
            out = {"status": "failed", "error": type(err).__name__}
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


def decide(prefix: dict | None, rep: dict) -> dict:
    ev = rep["evaluation"]
    pb = {t: (prefix or {}).get(t, {}).get("label", "insufficient") for t in TIERS}
    if ev is None:
        return {"H1": "insufficient_no_curated_rows", "H2": "insufficient_no_curated_rows", "prefix": pb}
    if ("curated_pathway_error" in ev or (ev.get("matched_ids") or 0) < MIN_MATCHED_IDS or ev.get("C") is None
            or ev["C"].get("cov90") is None or ev["C"].get("gain_ci95", [None])[0] is None
            or None in (ev.get("gain_delta_ci95") or [None])):
        return {"H1": "insufficient_curated_pathway", "H2": "insufficient_curated_pathway", "prefix": pb}
    h1 = "raw_intervals_calibrated" if abs(ev["C"]["cov90"] - 0.90) <= 0.02 else "raw_intervals_miscalibrated"
    lo, hi = ev["gain_delta_ci95"]
    if ev["C"]["gain_ci95"][0] > 0 and lo >= -0.03 and hi <= 0.03:
        h2 = "gain_reproduced_on_raw"
    elif hi < 0:
        h2 = "raw_gain_smaller"
    elif lo > 0:
        h2 = "raw_gain_larger"
    else:
        h2 = "inconclusive"
    return {"H1": h1, "H2": h2, "prefix": pb}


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
    receipt = {"study": "PhysioTrust Campaign E17 (information-time validity, raw pathway)",
               "mode": "organizer_mount" if mounted else "synthetic_fixture",
               "protocol_sha256": manifest["files"]["FREEZE_E17.md"], "code_sha256": manifest["sha256"],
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
    tasks_c = [c for c in (curated(r, root) for r in tasks) if c is not None]
    receipt |= {"job_status": "extraction_started", "cohort_exclusion": cohort_evidence, "inventory": released,
                "part_a": {"eligible_recordings": len(tasks), "curated_complete_recordings": len(tasks_c),
                           "preprocessed_documentation": documentation(root)}}
    cloud._write(out / REPORT, receipt)
    frames, extraction = {}, {}
    for tier, tk in (("PREPROCESSED", tasks), ("CURATED", tasks_c)):
        stop = min(time.monotonic() + PLAN["extraction_seconds"] / 2,
                   deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])
        t = time.monotonic()
        results, counts, runtimes, unresolved = F.run_extraction(tk, cfg, workers, stop, cloud.measure, lambda *a: None)
        counts = dict(counts)
        counts.setdefault("eye_access_violations", 0)
        extraction[tier] = {"counts": counts, "recordings_planned": len(tk), "wall_seconds": round(time.monotonic() - t, 3),
                            "eye_access_violations": int(counts["eye_access_violations"])}
        frames[tier] = X.frame_from(results) if results else None
    receipt["extraction"] = extraction | {"eye_access_violations": sum(v["eye_access_violations"] for v in extraction.values())}
    if frames["PREPROCESSED"] is None:
        receipt["job_status"] = "no_rows"
        cloud._write(out / REPORT, receipt)
        return receipt
    if frames["CURATED"] is None:  # A1: fail-soft; Part A and the PREPROCESSED prefix test still report
        frames["CURATED"] = frames["PREPROCESSED"].iloc[0:0]
    receipt["population"] = {t: (cloud.population(f) if len(f) else None) for t, f in frames.items()}
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)
    prefix_tasks = {"PREPROCESSED": tasks[:N_PREFIX], "CURATED": tasks_c[:N_PREFIX]}
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({"E17_prefix": (stage_prefix, (prefix_tasks, cfg)),
                             "E17_replication": (stage_replication, (frames["PREPROCESSED"], frames["CURATED"]))}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    rep_out = stages["E17_replication"][0]
    if stages["E17_replication"][1]["status"] == "computed" and rep_out.get("status") == "computed":
        prefix = stages["E17_prefix"][0] if stages["E17_prefix"][1]["status"] == "computed" else None
        if prefix:
            receipt["extraction"]["eye_access_violations"] += sum(int(prefix[t]["eye_access_violations"]) for t in TIERS)
        try:
            receipt["E17"] = {"status": "computed", "prefix": prefix, "replication": rep_out,
                              "decisions": decide(prefix, rep_out)}
            receipt["job_status"] = "completed"
        except Exception as err:  # noqa: BLE001 - recorded, never partial
            receipt["E17"] = None
            receipt["job_status"] = f"aggregation_failed:{type(err).__name__}"
    else:
        receipt["E17"] = None
        receipt["job_status"] = ("analysis_failed:" + rep_out["error"]) if rep_out and rep_out.get("status") == "failed" \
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
        raise RuntimeError(f"campaign E17 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
