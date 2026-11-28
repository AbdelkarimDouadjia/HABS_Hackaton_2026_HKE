"""Campaign E10: does PhysioTrust notice when its calibration inputs are degraded? (FREEZE_E10.md)

Every perturbation is synthetic and touches only pre-query inputs of held sessions: target values of the early block
(order <= 10, which contains the support clips) and the session's rest features. Query clips, the population model and
the conformal calibration are never perturbed. Runs on the HABS organizer mount only after explicit owner approval
(process.py routes /data here). Aggregates only: recorded codes stay in memory (and seed the noise generator).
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
from . import study
from .method import calibration as cal
from .method import reliability_intervals as ri
from .method import robust_rest_eb as rr
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e10_study.json"
COVERAGE = "PHYSIOTRUST_E10_COVERAGE.json"
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
TARGET_DAY, K, EARLY = 2, 5, 10
SEED = ri.SEED  # 301126
MODALITIES = ("EEG", "ECG", "EDA", "Respiration")
SCENARIOS = ("NATURAL", "NOISE_ALL", "NOISE_ECG", "RESP_GAIN", "DROP_EEG", "DROP_ECG", "DROP_EDA", "DROP_RESP")
DROP = {"DROP_EEG": "EEG", "DROP_ECG": "ECG", "DROP_EDA": "EDA", "DROP_RESP": "Respiration"}
RESP_TARGET, GAIN = "resp_log_amplitude", float(np.log(2.0))
# rest_value_from falls back to rest_amplitude (the same rest log respiration amplitude) when the primary column is
# missing, so both columns are perturbed (FREEZE_E10 A1.1)
RESP_REST = ("rest_resp_log_amplitude", "rest_amplitude")
MODALITY_REST = {m: sorted({rr.FULL_REST_SPECS[t] for t in cal.TARGETS[m] if t in rr.FULL_REST_SPECS}
                           | (set(RESP_REST) if m == "Respiration" else set())) for m in MODALITIES}
STAGE_NAMES = ("E10",)


def code_manifest() -> dict:
    """Platform-independent (POSIX-sorted) sha256 manifest for the E10 campaign package."""
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E10.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


# ---------------------------------------------------------------- synthetic perturbations (pre-query inputs only)
def _rng(pid, scenario: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(f"{pid}|{scenario}|{SEED}".encode()).hexdigest()[:16], 16))


def perturb(held: pd.DataFrame, scenario: str, scale: np.ndarray) -> pd.DataFrame:
    """Copy of the held rows with the frozen synthetic perturbation applied to the early block and rest features."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}")
    out = held.copy()
    if scenario == "NATURAL":
        return out
    early = out.order.le(EARLY)
    if scenario in ("NOISE_ALL", "NOISE_ECG"):
        cols = list(E.TARGETS) if scenario == "NOISE_ALL" else list(cal.TARGETS["ECG"])
        idx = [E.TARGETS.index(c) for c in cols]
        for pid, rows in out[early].groupby("participant_id"):
            z = _rng(pid, scenario).standard_normal((len(rows), len(cols))) * scale[idx]
            vals = rows[cols].to_numpy(dtype=float)
            out.loc[rows.index, cols] = np.where(np.isfinite(vals), vals + z, vals)
    elif scenario == "RESP_GAIN":
        out.loc[early, RESP_TARGET] = out.loc[early, RESP_TARGET].astype(float) + GAIN
        for rc in RESP_REST:
            if rc in out.columns:
                out[rc] = out[rc].astype(float) + GAIN
    else:
        m = DROP[scenario]
        out.loc[early, list(cal.TARGETS[m])] = np.nan
        for rc in MODALITY_REST[m]:
            if rc in out.columns:
                out[rc] = np.nan
    return out


# ---------------------------------------------------------------- frozen analysis
def _resp_mae(records: list[dict]) -> float | None:
    idx = ri.NE_GROUPS["Respiration"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_id = {}
        for r in records:
            per_id.setdefault(r["pid"], []).append(np.nanmean(r["err"][K][:, idx], axis=1))
        vals = [float(np.nanmean(np.concatenate(v))) for v in per_id.values()]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def _missing_support(records: list[dict]) -> dict:
    """Per ID: missing support observations at budget 5 (support clips x modalities without any finite value)."""
    out = {}
    for r in records:
        obs = r["usable_support_by_modality"][K]
        clips = r["usable_support"][K]
        out[r["pid"]] = int(clips * len(MODALITIES) - sum(obs.values())) if clips else int(len(MODALITIES) * K)
    return out


def _paired(a: dict, b: dict, seed: int) -> dict:
    """Paired change b - a over shared IDs: bootstrap mean and detection rate (share rising; ties count one half)."""
    pids = sorted(set(a) & set(b))
    d = np.array([b[p] - a[p] for p in pids], dtype=float)
    out = C67._boot_mean_and_p(d, seed)
    fin = d[np.isfinite(d)]
    out["detection_rate"] = float(((fin > 0).sum() + 0.5 * (fin == 0).sum()) / fin.size) if fin.size else None
    return out


def _node(records: list[dict], calib: dict, frame: pd.DataFrame):
    view = study.budget_view(records, calib, K)
    ids = ri.id_table(view)
    node = ri._finite(ri.summarize(ids, frame, sum(int(calib[f][K]["caps"]) for f in calib), []))
    node.pop("acquisition", None)
    node.pop("folds", None)
    flag = ri._finite(study.flag_endpoint(view, ids))
    return node, flag, ids


def label_h1(cov90_personal: float | None, cov90_global: float | None, isc_gain: dict) -> str:
    """FREEZE_E10 A1.2: interval-score contrast (global - personal) with coverage bounds on both arms."""
    if cov90_personal is None or cov90_global is None or isc_gain.get("mean") is None:
        return "insufficient_data"
    if cov90_personal < 0.85:
        return "personal_intervals_under_cover"
    if cov90_personal > 0.95:
        return "personal_intervals_over_wide"
    if isc_gain["id_ci95"][0] > 0 and cov90_global < 0.85:
        return "personal_intervals_adapt_to_noisy_calibration"
    return "not_resolved"


def label_calibrated(cov80: float | None, cov90: float | None) -> str:
    if cov80 is None or cov90 is None:
        return "insufficient_data"
    return "calibrated" if cov80 >= 0.75 and cov90 >= 0.85 else "under_covers"


def analyse(frame: pd.DataFrame) -> dict:
    cfg = E.config()
    if len(frame) < 30 or frame.participant_id.nunique() < E.MIN_TRAINING_IDS:
        return {"status": "insufficient_data"}
    outer = sm.folds(frame, study.OUTER_FOLDS, "session-outer", cfg["seed"])
    records = {s: [] for s in SCENARIOS}
    calib = {}
    for f in sorted(outer.unique()):
        pop, cal_map = C67.fit_day_fold(frame[outer != f], TARGET_DAY, cfg)  # natural calibration only
        calib[int(f)] = cal_map
        held = frame[outer == f]
        for s in SCENARIOS:
            recs = C67.day_evaluation_records(pop, perturb(held, s, pop.scale), TARGET_DAY)
            for r in recs:
                r["fold"] = int(f)
            records[s] += recs
    keys = {s: hashlib.sha256("\n".join(sorted(f"{hashlib.sha256(r['pid'].encode()).hexdigest()[:16]}:{int(i)}"
                                               for r in records[s] for i in r["index"])).encode()).hexdigest()
            for s in SCENARIOS}
    if len(set(keys.values())) != 1:
        raise RuntimeError("perturbation changed the query set")
    out, ids_of, nodes = {}, {}, {}
    for s in SCENARIOS:
        node, flag, ids = _node(records[s], calib, frame)
        nodes[s], ids_of[s] = node, ids
        iv = node["intervals"]
        out[s] = {"ids": node["ids"], "queries": node["queries"], "mae": node["mae_no_eye_by_budget"]["5"],
                  "respiration_mae": _resp_mae(records[s]),
                  "intervals": {lv: {arm: {"coverage": iv[lv][arm]["coverage"], "interval_score": iv[lv][arm]["interval_score"],
                                           "width": iv[lv][arm]["width"]} for arm in ("personal", "global", "raw")}
                                for lv in ("80", "90")},
                  "modality_coverage_personal": {lv: iv[lv]["personal"]["modality_coverage"] for lv in ("80", "90")},
                  "aurc": node["selective"]["aurc"],
                  "caution_share": flag["share_flagged"], "flag": flag,
                  "conformal_cap_hits": node.get("conformal_cap_hits")}
    nat = ids_of["NATURAL"]
    miss_nat = {p: v for p, v in _missing_support(records["NATURAL"]).items() if p in nat}
    for i, s in enumerate(SCENARIOS[1:], start=1):
        ids = ids_of[s]
        det = {}
        for arm in ("personal", "raw"):
            det[f"{arm}_score"] = _paired({p: nat[p][("score", arm)] for p in nat},
                                          {p: ids[p][("score", arm)] for p in ids}, SEED + i)
        det["missing_support_count"] = _paired(miss_nat, {p: v for p, v in _missing_support(records[s]).items()
                                                          if p in ids}, SEED + 100 + i)
        out[s]["detection_vs_natural"] = det
    ids = ids_of["NOISE_ALL"]
    isc_gain = C67._boot_mean_and_p(np.array([ids[p][("isc", "global", .9)] - ids[p][("isc", "personal", .9)]
                                              for p in sorted(ids)], dtype=float), SEED)
    gap = C67._boot_mean_and_p(np.array([ids[p][("cov", "personal", .9)] - ids[p][("cov", "global", .9)]
                                         for p in sorted(ids)], dtype=float), SEED)
    cov90 = out["NOISE_ALL"]["intervals"]["90"]["personal"]["coverage"]
    cov90_g = out["NOISE_ALL"]["intervals"]["90"]["global"]["coverage"]
    h2 = {s: {"label": label_calibrated(out[s]["intervals"]["80"]["personal"]["coverage"],
                                        out[s]["intervals"]["90"]["personal"]["coverage"]),
              "coverage80": out[s]["intervals"]["80"]["personal"]["coverage"],
              "coverage90": out[s]["intervals"]["90"]["personal"]["coverage"]}
          for s in ("NOISE_ECG", "DROP_EEG", "DROP_ECG", "DROP_EDA", "DROP_RESP")}
    resp_cov = out["RESP_GAIN"]["modality_coverage_personal"]["90"]["Respiration"]
    rn, rg = out["NATURAL"]["respiration_mae"], out["RESP_GAIN"]["respiration_mae"]
    decisions = {
        "H1_noise_all": {"label": label_h1(cov90, cov90_g, isc_gain), "personal_coverage90": cov90,
                         "global_coverage90": cov90_g, "global_minus_personal_isc90": isc_gain,
                         "personal_minus_global_coverage90_descriptive": gap, "role": "primary"},
        "H2_calibrated_under_degradation": h2,
        "H3_resp_gain": {"label": "calibrated" if resp_cov is not None and resp_cov >= 0.85 else
                         ("insufficient_data" if resp_cov is None else "under_covers"),
                         "respiration_personal_coverage90": resp_cov,
                         "respiration_mae_change": (rg - rn) if rn is not None and rg is not None else None},
    }
    return {"status": "computed", "target_day": TARGET_DAY, "budget": K, "query_key_sha256": keys["NATURAL"],
            "scenarios": out, "decisions": decisions,
            "calibration_ids_per_fold": [int(calib[f][K]["calibration_ids"]) for f in sorted(calib)]}


def stage_e10(frame: pd.DataFrame, path: str) -> None:
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = analyse(frame)
    Path(path).write_text(json.dumps(ri._finite(out), allow_nan=False), encoding="utf-8")


# ---------------------------------------------------------------- job (same guarded extraction as E6-E8)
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
        "study": "PhysioTrust Campaign E10 (reliability under synthetic degradation of calibration inputs)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_sha256": manifest["files"]["FREEZE_E10.md"],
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
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({"E10": (stage_e10, frame)}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    receipt["E10"] = stages["E10"][0] or None
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    receipt["job_status"] = "completed" if all(p["status"] == "computed" for _, p in stages.values()) else "partial_stages"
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
        raise RuntimeError(f"campaign E10 incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
