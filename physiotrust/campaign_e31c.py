"""Campaign E31C: ambiguity-aware personal calibration by training-only minimax regret (FREEZE_E31C.md).

Cohort exclusion, inventory and eye-free extraction are those of campaign E19, unchanged. The only analysis is
`e31c_ambiguity.evaluate_e31c` and the only decision function `e31c_ambiguity.labels`. CPU only (the receipt records
which device was visible). The receipt holds aggregates only: no per-session or per-query value leaves the mount.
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

from . import campaign_e6_e7 as C67
from . import cloud
from . import e31c_ambiguity as R
from . import receipt_contract as RC
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e31c_study.json"
COVERAGE = "PHYSIOTRUST_E31C_COVERAGE.json"
SUMS = "SHA256SUMS.txt"
BUNDLE = (REPORT, COVERAGE)
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8
STAGE = "E31C_ambiguity_calibration"


def code_manifest() -> dict:
    """Platform-independent (POSIX-sorted) LF SHA-256 manifest (E31C run)."""
    files = [*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"),
             HERE / "FREEZE_E19.md", HERE / "FREEZE_E31C.md", HERE / "capabilities.json"]
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


def device_probe() -> dict[str, Any]:
    out: dict[str, Any] = {"compute_device": "cpu", "cuda_visible": False, "gpu_name": None, "torch": None}
    try:
        import torch  # noqa: PLC0415
        out["torch"] = torch.__version__
        out["cuda_visible"] = bool(torch.cuda.is_available())
        if out["cuda_visible"]:
            out["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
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


def stage_analysis(frame, path: str) -> None:
    """Top-level multiprocessing worker running the bounded E31C analysis."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            t = time.perf_counter()
            analysis = R.evaluate_e31c(frame)
            analysis["analysis_wall_seconds"] = round(time.perf_counter() - t, 3)
            out_d = {"status": "computed", "analysis": analysis, "decisions": R.labels(analysis)}
        except Exception as err:  # noqa: BLE001
            out_d = {"status": "failed", "error": type(err).__name__}
    Path(path).write_text(json.dumps(_json_safe(out_d), allow_nan=False), encoding="utf-8")


def _seal(out: Path) -> None:
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in BUNDLE)
    (out / SUMS).write_text(sums, encoding="utf-8")


def run(data_dir, out_dir, *, mounted: bool, workers: int = WORKERS) -> dict[str, Any]:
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
    receipt: dict[str, Any] = {
        "contract_version": RC.CONTRACT_VERSION,
        "study": "PhysioTrust Campaign E31C (ambiguity-aware calibration, training-only minimax regret)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_lf_sha256": manifest["files"]["FREEZE_E31C.md"],
        "code_sha256": manifest["sha256"], "code_files": manifest["files"], "job_status": "started",
        "device": "cpu", "device_probe": device_probe(), "versions": cloud._versions(),
        "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    }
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
    complete = bool(tasks and unresolved == EMPTY_SHA256 and int(counts.get("timed_out_recordings", 0)) == 0
                    and int(counts.get("unattempted_recordings", 0)) == 0
                    and int(counts.get("attempted_recordings", 0)) == len(tasks))
    receipt["extraction"] = {
        "counts": counts, "recordings_planned": len(tasks), "workers": workers,
        "wall_seconds": round(time.monotonic() - t, 3),
        "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
        "unresolved_recording_manifest_sha256": unresolved,
        "eye_access_violations": int(counts["eye_access_violations"]),
        "recordings_without_violation_report": int(counts.get("timed_out_recordings", 0)
                                                   + counts.get("unattempted_recordings", 0)),
        "complete": complete}
    if not results or not complete:
        receipt["job_status"] = "no_rows" if not results else "incomplete_extraction"
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        cloud._write(out / REPORT, receipt)
        cloud._write(out / COVERAGE, {"status": receipt["job_status"], "inventory": released,
                                      "extraction": receipt["extraction"]})
        _seal(out)
        return receipt

    frame = X.frame_from(results)
    receipt["population"] = cloud.population(frame)
    receipt["coverage_audit"] = C67.coverage_audit(frame)
    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)

    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = cloud._bounded({STAGE: (stage_analysis, frame)}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    val, phase = stages[STAGE]
    if phase["status"] == "computed" and val.get("status") == "computed":
        receipt["E31C"] = val
        receipt["job_status"] = "completed"
    elif phase["status"] == "computed":
        receipt["E31C"] = None
        receipt["job_status"] = "analysis_failed:" + str(val.get("error"))
    else:
        receipt["E31C"] = None
        receipt["job_status"] = "partial_stages"

    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(out / COVERAGE, {"status": "final", "inventory": released, "extraction": receipt["extraction"],
                                  "population": receipt["population"], "coverage_audit": receipt["coverage_audit"]})
    _seal(out)
    return receipt


def process(data_dir, out_dir) -> None:
    """HABS dispatch entry point (organizer mount only, after explicit owner approval)."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":
        raise RuntimeError(f"campaign E31C incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
    raise SystemExit(0 if r["job_status"] == "completed" else 1)
