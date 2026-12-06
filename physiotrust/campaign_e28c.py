"""Campaign E28C: nested evidence-use policy on the E27C same-horizon predictions (FREEZE_E28C.md).

Stage 0, cohort exclusion, eye-free extraction (the E27C extractor, unchanged) and receipts follow E27C. The only
decision function is `e28c_evidence_use.decide`. The analysis is a small CPU workload (E27C ridge-logistic builds,
repeated once per outer fold for the inner out-of-fold predictions, plus weighted ridge value models); CUDA is
neither used nor needed, and the receipt records which device was visible. The receipt holds aggregates only: no
per-query prediction or choice leaves the mount.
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
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from . import cloud
from . import e20_temporal as E20T
from . import e27c_samehorizon as E27C
from . import e28c_evidence_use as E28C
from . import receipt_contract as RC
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e28c_study.json"
COVERAGE = "PHYSIOTRUST_E28C_COVERAGE.json"
SUMS = "SHA256SUMS.txt"
BUNDLE = (REPORT, COVERAGE)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8
MIN_PARTICIPANTS_MOUNTED = 150
MIN_VIDEOS_MOUNTED = 200
STAGE = "E28C_evidence_use"


def code_manifest() -> dict:
    """Platform-independent (POSIX-sorted) LF SHA-256 manifest (E28C run)."""
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E20.md", HERE / "FREEZE_E22.md", HERE / "FREEZE_E23C.md", HERE / "FREEZE_E24C.md",
             HERE / "FREEZE_E26C.md", HERE / "FREEZE_E27C.md", HERE / "FREEZE_E28C.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


def device_probe() -> dict[str, Any]:
    """What accelerator was visible. The E28C computation itself always runs on CPU."""
    out: dict[str, Any] = {"compute_device": "cpu", "cuda_visible": False, "gpu_name": None, "torch": None}
    try:
        import torch  # noqa: PLC0415
        out["torch"] = torch.__version__
        out["cuda_visible"] = bool(torch.cuda.is_available())
        if out["cuda_visible"]:
            out["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001  (absence of torch is a valid environment)
        pass
    return out


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def stage_analysis(payload: tuple[Any, dict[str, Any]], path: str) -> None:
    """Top-level multiprocessing worker running the bounded E28C analysis."""
    trials_extracted, stage0_report = payload
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            t = time.perf_counter()
            analysis = E28C.evaluate_e28c(trials_extracted, seed=20261204)
            analysis["stage0"] = stage0_report
            analysis["analysis_wall_seconds"] = round(time.perf_counter() - t, 3)
            out_d = {"status": "computed", "analysis": analysis, "decisions": E28C.decide(analysis)}
        except Exception as err:  # noqa: BLE001
            out_d = {"status": "failed", "error": type(err).__name__}
    Path(path).write_text(json.dumps(_json_safe(out_d), allow_nan=False), encoding="utf-8")


def _seal(out: Path) -> None:
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in BUNDLE)
    (out / SUMS).write_text(sums, encoding="utf-8")


def _finish(out: Path, receipt: dict, coverage: dict, started: float) -> dict:
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(out / COVERAGE, coverage)
    _seal(out)
    return receipt


def run(data_dir, out_dir, *, mounted: bool, workers: int = WORKERS, min_participants: int | None = None,
        min_videos: int | None = None) -> dict[str, Any]:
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
    min_p = MIN_PARTICIPANTS_MOUNTED if min_participants is None else int(min_participants)
    min_v = MIN_VIDEOS_MOUNTED if min_videos is None else int(min_videos)
    if mounted and (min_p < MIN_PARTICIPANTS_MOUNTED or min_v < MIN_VIDEOS_MOUNTED):
        raise ValueError("Mounted E28C forbids lowering Stage-0 thresholds")
    if not mounted and min_participants is None:
        min_p, min_v = 8, 8

    cfg = cloud.config()
    manifest = code_manifest()
    receipt: dict[str, Any] = {
        "contract_version": RC.CONTRACT_VERSION,
        "study": "PhysioTrust Campaign E28C (nested evidence-use policy on E27C same-horizon predictions)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_lf_sha256": manifest["files"]["FREEZE_E28C.md"],
        "code_sha256": manifest["sha256"], "code_files": manifest["files"], "job_status": "started",
        "device": "cpu", "device_probe": device_probe(), "versions": cloud._versions(),
        "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    }
    cloud._write(out / REPORT, receipt)

    excluded, cohort_evidence = C.mounted_exclusions(root) if mounted else (frozenset(), {"fixture": True})
    recordings_meta, released_meta, _ = E20T.inventory_metadata_only(root, excluded)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings_meta):
        raise ValueError("Protected or ambiguous cohort entered E28C Stage 0")
    tasks_meta = sorted(recordings_meta, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    stage0_report, eligible_meta = E20T.stage0_metadata_audit(tasks_meta, cfg, min_participants=min_p, min_videos=min_v)
    receipt["stage0"] = stage0_report
    receipt |= {"cohort_exclusion": cohort_evidence, "inventory": released_meta,
                "declared_streams": F.channels(eligible_meta)}
    if not stage0_report["stage0_passed"]:
        receipt["E28C"] = {"status": "rejected_before_outcomes", "analysis": {"stage0": stage0_report},
                           "decisions": E28C.decide({"stage0": stage0_report})}
        receipt["job_status"] = "stage0_rejected"
        return _finish(out, receipt, {"status": "stage0_rejected", "stage0": stage0_report, "inventory": released_meta},
                       started)

    recordings, released, _ = X.inventory(root, excluded, prospective=False)   # ratings parsed only after Stage 0
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
        raise ValueError("Protected or ambiguous cohort entered E28C extraction")
    eligible_keys = {(str(r.trials[0]["participant_id"]), int(r.trials[0]["day"])) for r in eligible_meta}
    eligible_tasks = sorted([r for r in recordings
                             if (str(r.trials[0]["participant_id"]), int(r.trials[0]["day"])) in eligible_keys],
                            key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    receipt["inventory"] = released
    receipt["outcome_availability_post_stage0"] = {
        "metadata_eligible_recordings": int(len(eligible_meta)), "rated_eligible_recordings": int(len(eligible_tasks)),
        "metadata_label_rows": int(released_meta.get("eligible_label_rows", 0)),
        "valid_rated_rows": int(released.get("eligible_label_rows", 0)),
        "invalid_or_missing_rating_rows": int(released.get("invalid_labels_or_day_marker", 0)),
        "stage0_thresholds_lowered_after_outcomes": False}
    receipt["job_status"] = "extraction_started"
    cloud._write(out / REPORT, receipt)

    stop = min(started + PLAN["extraction_seconds"], deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])

    def checkpoint(counts, attempted, pending, rows):
        cloud._write(out / COVERAGE, {"status": "extracting", "attempted": attempted, "pending": pending, "rows": rows,
                                      "eye_access_violations": int(counts.get("eye_access_violations", 0))})

    t = time.monotonic()
    trials_extracted, counts, runtimes, unresolved = F.run_extraction(
        eligible_tasks, cfg, workers, stop, E27C.extract_recording_e27c, checkpoint)
    counts = dict(counts)
    counts.setdefault("eye_access_violations", 0)
    receipt["extraction"] = {
        "counts": counts, "recordings_planned": len(eligible_tasks), "workers": workers,
        "wall_seconds": round(time.monotonic() - t, 3),
        "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
        "unresolved_recording_manifest_sha256": unresolved,
        "eye_access_violations": int(counts["eye_access_violations"]),
        "recordings_without_violation_report": int(counts.get("timed_out_recordings", 0)
                                                   + counts.get("unattempted_recordings", 0))}
    extraction_complete = bool(eligible_tasks and unresolved == EMPTY_SHA256
                               and int(counts.get("timed_out_recordings", 0)) == 0
                               and int(counts.get("unattempted_recordings", 0)) == 0
                               and int(counts.get("attempted_recordings", 0)) == len(eligible_tasks))
    receipt["extraction"]["complete"] = extraction_complete
    cov = {"status": "final", "stage0": stage0_report, "inventory": released, "extraction": receipt["extraction"]}
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    if budget <= 0 or not trials_extracted or not extraction_complete:
        receipt["stages"] = {STAGE: {"status": "time_budget_exceeded" if budget <= 0 else "skipped_incomplete_extraction"}}
        receipt["E28C"] = None
        receipt["job_status"] = ("analysis_time_budget_exceeded" if budget <= 0
                                 else "no_rows" if not trials_extracted else "incomplete_extraction")
        return _finish(out, receipt, cov | {"status": receipt["job_status"]}, started)

    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)
    stages = cloud._bounded({STAGE: (stage_analysis, (trials_extracted, stage0_report))}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    st_val, st_phase = stages[STAGE]
    if st_phase["status"] == "computed" and isinstance(st_val, dict) and st_val.get("status") == "computed":
        receipt["E28C"] = st_val
        an = st_val.get("analysis") or {}
        full = ((an.get("populations") or {}).get("full") or {}).get("design") or {}
        receipt["dataset_coverage_accounting"] = {
            "authorized_candidate_recordings": int(len(recordings_meta)),
            "stage0_mapped_recordings": int(len(eligible_meta)), "rated_planned_recordings": int(len(eligible_tasks)),
            "valid_e20_trials": int(counts.get("valid_e20_trials", 0)),
            "exclusion_counts": dict(stage0_report.get("exclusion_counts") or {}),
            "distinct_participants_scored": int(full.get("n_participants", 0)),
            "distinct_videos_scored": int(full.get("n_videos", 0)),
            "distinct_themes_scored": int(full.get("n_themes", 0)),
            "untied_pairs_scored": int(full.get("untied_pairs", 0)),
            "endpoint_information_time_contract": (
                "E27C crop and predictions unchanged; USE policy inputs p_T, p_P, conf, decision case, u_pair (after "
                "recording); ACQUIRE inputs p_T and session history only; outcomes never enter a policy input; "
                "inner out-of-fold value models per outer participant fold")}
        receipt["job_status"] = "completed"
    elif st_phase["status"] == "time_budget_exceeded":
        receipt["E28C"] = None
        receipt["job_status"] = "analysis_time_budget_exceeded"
    else:
        receipt["E28C"] = None
        receipt["job_status"] = f"analysis_failed:{st_val.get('error') if isinstance(st_val, dict) else st_phase['status']}"
    return _finish(out, receipt, cov, started)


def process(data_dir, out_dir) -> None:
    """HABS dispatch entry point (organizer mount only after explicit owner approval)."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":
        raise RuntimeError(f"campaign E28C incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
    raise SystemExit(0 if r["job_status"] == "completed" else 1)
