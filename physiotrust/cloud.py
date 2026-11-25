"""Eye-free cloud study (FREEZE_E3_E5.md): raw recordings -> four-modality features -> E3 parity, E4, E5.

    python -m physiotrust.cloud --data <synthetic release> --out <fresh dir>      # fixture mode (tests, timing)

On the organizer mount the job enters through process.py -> `process("/data", out)`; this repository never dispatches
it (owner approval required). The whole path uses physiotrust/raw (generated eye-free fork plus guard.py) and the
engine: no module of research/h100 is imported, no eye-tracking stream is read, and every recording reports its
guard-violation count. Output is aggregate only; a final check refuses to write any text that contains a
participant-code pattern. CPU only by design: no CUDA use is attempted or claimed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import tempfile
import time
import warnings
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import engine as E
from . import reliability as rel
from . import study
from .method import session_models as sm
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F
from .raw import guard
from .raw import session_rest as R

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_eyefree_study.json"
COVERAGE = "PHYSIOTRUST_EYEFREE_COVERAGE.json"
MOUNT = Path("/data")
ERRORS = (ValueError, OSError, RuntimeError, KeyError, IndexError, TypeError, AssertionError)  # as research/h100 runner
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 900, "finalize_seconds": 90}
CODE_PATTERN = re.compile(r"\bP[0-9]+\b")


def config() -> dict:
    cfg = json.loads((HERE / "method" / "protocol.json").read_text(encoding="utf-8"))
    return cfg | {"session_experiment": sm.protocol()}


def code_manifest() -> dict:
    files = sorted([*HERE.glob("*.py"), *HERE.glob("method/*"), *HERE.glob("raw/*"), HERE / "FREEZE_E3_E5.md",
                    HERE / "capabilities.json"])
    digest = {p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in files if p.is_file() and p.suffix in {".py", ".json", ".md"}}
    # sorted on the POSIX path string: identical on Windows and Linux (Path ordering is case-insensitive on Windows)
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


def measure(rec, cfg):
    """One recording, as research/h100/runner.measure, through the eye-free fork; reports guard violations."""
    started = time.perf_counter()
    guard.reset_violations()
    with threadpool_limits(limits=1):
        try:
            rows, counts, _ = X.extract(rec, cfg)
            amp, reason = R.amplitude(rec, cfg["session_experiment"])
            counts["rest_" + reason + "_sessions"] = 1
            try:
                mrest, mcounts = R.multimodal(rec, cfg["session_experiment"])
            except Exception:  # as upstream: missing rest values, the recording is kept
                mrest = dict.fromkeys(R.MULTIMODAL_KEYS, float("nan"))
                mcounts = {"rest_multimodal_exception_sessions": 1}
            counts.update(mcounts)
            for row in rows:
                row["rest_amplitude"] = amp
                row.update(mrest)
            counts["successful_recordings"] = int(bool(rows))
            counts["zero_aligned_recordings"] = int(not rows)
        except ERRORS as e:  # messages can contain restricted paths: only the type is kept
            rows, counts = [], {"failed_recordings": 1, "error_" + type(e).__name__: 1}
    counts["eye_access_violations"] = guard.violations()
    return rows, counts, time.perf_counter() - started


def _versions() -> dict:
    import pyedflib
    import scipy
    import sklearn
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "pyedflib": pyedflib.__version__}


def _write(path: Path, value) -> None:
    text = json.dumps(value, indent=2, allow_nan=False, default=_plain)
    if CODE_PATTERN.search(text):
        raise RuntimeError("refusing to write output that contains a participant-code pattern")
    path.write_text(text, encoding="utf-8")


def _plain(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Counter):
        return dict(value)
    raise TypeError(f"not serializable: {type(value).__name__}")


def stage_held(frame: pd.DataFrame, path: str) -> None:
    """E3 parity node and E4 (one process, bounded by the caller)."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        records, calib = study.held(frame)
        out = {"parity": study.parity_node(records, calib, frame),
               "usable_support": study.usable_support(records),
               "one_slot_contrast": study.one_slot_contrast(records, calib),
               "budgets": study.budget_nodes(records, calib, frame),
               "conformal_cap_hits": {str(k): sum(int(calib[f][k]["caps"]) for f in calib) for k in rel.BUDGETS}}
    Path(path).write_text(json.dumps(study.ri._finite(out), allow_nan=False), encoding="utf-8")


def stage_loco(frame: pd.DataFrame, path: str) -> None:
    """E5: every cohort held out in turn (one process, bounded by the caller)."""
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {c: study.loco(frame, c) for c in sorted(frame.cohort.astype(str).unique())}
    Path(path).write_text(json.dumps(study.ri._finite(out), allow_nan=False), encoding="utf-8")


def _bounded(stages, seconds):
    """Run stages concurrently in spawned processes; a stage past its time is killed and reported, never partial."""
    ctx = get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="physiotrust-") as work:
        procs = {}
        for name, (fn, frame) in stages.items():
            path = str(Path(work) / f"{name}.json")
            proc = ctx.Process(target=fn, args=(frame, path))
            proc.start()
            procs[name] = (proc, path, time.monotonic())
        out = {}
        deadline = time.monotonic() + seconds
        for name, (proc, path, started) in procs.items():
            proc.join(max(0, deadline - time.monotonic()))
            wall = round(time.monotonic() - started, 3)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                out[name] = (None, {"status": "time_budget_exceeded", "wall_seconds": wall})
            elif proc.exitcode:
                out[name] = (None, {"status": "failed", "exit_code": proc.exitcode, "wall_seconds": wall})
            else:
                out[name] = (json.loads(Path(path).read_text(encoding="utf-8")), {"status": "computed", "wall_seconds": wall})
            proc.close()
        return out


def population(frame: pd.DataFrame) -> dict:
    day2 = frame[frame.day.eq(2)]
    return {"rows": int(len(frame)), "recorded_ids": int(frame.participant_id.nunique()),
            "sessions_by_day": {str(int(d)): int(n) for d, n in
                                frame[["participant_id", "day"]].drop_duplicates().day.value_counts().sort_index().items()},
            "day2_ids_by_cohort": {str(c): int(n) for c, n in
                                   day2.groupby(day2.cohort.astype(str)).participant_id.nunique().items()},
            "finite_target_share": {t: float(frame[t].notna().mean()) for t in E.TARGETS},
            "rest_feature_share": {r: float(frame[r].notna().mean()) for r in E.REST if r in frame}}


def run(data_dir, out_dir, *, mounted: bool, workers: int = 4) -> dict:
    started = time.monotonic()
    deadline = started + PLAN["wall_seconds"]
    root, out = Path(data_dir).resolve(strict=True), Path(out_dir).resolve()
    if mounted != (root == MOUNT):
        raise ValueError("the organizer mount is read only in mounted mode, and mounted mode reads only the mount")
    if out.is_relative_to(root):
        raise ValueError("output must lie outside the input tree")
    out.mkdir(parents=True, exist_ok=True)
    if (out / REPORT).exists():
        raise FileExistsError("use a fresh output directory")
    cfg = config()
    manifest = code_manifest()
    receipt = {"study": "PhysioTrust eye-free raw study (E3-E5)", "mode": "organizer_mount" if mounted else "synthetic_fixture",
               "protocol_sha256": manifest["files"]["FREEZE_E3_E5.md"], "code_sha256": manifest["sha256"],
               "code_files": manifest["files"], "job_status": "started", "device": "cpu",
               "versions": _versions(),
               "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()}
    _write(out / REPORT, receipt)
    if mounted:
        excluded, cohort_evidence = C.mounted_exclusions(root)
    else:
        excluded, cohort_evidence = frozenset(), {"fixture": True}
    recordings, released, _ = X.inventory(root, excluded, prospective=True)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
        raise ValueError("Protected or ambiguous cohort entered the extraction plan")
    if mounted:  # as research/h100 runner: the inventory helper names the metadata exclusion "reserved"
        for name in list(released):
            if name.startswith("reserved_"):
                released["metadata_excluded_" + name.removeprefix("reserved_")] = released.pop(name)
        released["masked_recorded_ids"] = cohort_evidence["masked_recorded_codes_excluded"]
    tasks = sorted(recordings, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    receipt |= {"job_status": "extraction_started", "cohort_exclusion": cohort_evidence, "inventory": released,
                "declared_streams": F.channels(tasks)}
    _write(out / REPORT, receipt)
    stop = min(started + PLAN["extraction_seconds"], deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])

    def checkpoint(counts, attempted, pending, rows):
        _write(out / COVERAGE, {"status": "extracting", "attempted": attempted, "pending": pending, "rows": rows,
                                "eye_access_violations": int(counts.get("eye_access_violations", 0))})

    t = time.monotonic()
    results, counts, runtimes, unresolved = F.run_extraction(tasks, cfg, workers, stop, measure, checkpoint)
    counts = dict(counts)
    counts.setdefault("eye_access_violations", 0)
    receipt["extraction"] = {"counts": counts, "recordings_planned": len(tasks), "workers": workers,
                             "wall_seconds": round(time.monotonic() - t, 3),
                             "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
                             "unresolved_recording_manifest_sha256": unresolved,
                             "eye_access_violations": int(counts["eye_access_violations"]),
                             # a killed (timed-out) or unattempted recording returns no rows and no violation count
                             "recordings_without_violation_report": int(counts.get("timed_out_recordings", 0)
                                                                        + counts.get("unattempted_recordings", 0))}
    if not results:
        receipt["job_status"] = "no_rows"
        _write(out / REPORT, receipt)
        return receipt
    frame = X.frame_from(results)
    receipt["population"] = population(frame)
    receipt["job_status"] = "analysis_started"
    _write(out / REPORT, receipt)
    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    stages = _bounded({"E3_E4": (stage_held, frame), "E5": (stage_loco, frame)}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    receipt["E3_E4"], receipt["E5"] = stages["E3_E4"][0], stages["E5"][0]
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    receipt["job_status"] = "completed" if all(p["status"] == "computed" for _, p in stages.values()) else "partial_stages"
    _write(out / REPORT, receipt)
    _write(out / COVERAGE, {"status": "final", "inventory": released, "extraction": receipt["extraction"],
                            "population": receipt["population"]})
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
    (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    return receipt


def process(data_dir, out_dir):
    """HABS dispatch enters here only for the organizer mount (process.py)."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":  # the scorer refuses anything else; so does the job
        raise RuntimeError(f"study incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
