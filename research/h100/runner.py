"""Run both research tracks from the mounted export and emit aggregate receipts."""
from collections import Counter, defaultdict, deque
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from multiprocessing import get_context
from tempfile import TemporaryDirectory
import platform
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

from . import calibration, cohort_filter, full_data, ratings, session_rest, session_models, session_study
from . import reliability_intervals
from .extract import FEATURES, Recording, digest, extract, frame_from, inventory

REPORT = "team30_full_data_research.json"
LOCAL_TRACK_BUDGET = {"calibration_seconds": 840, "rating_seconds": 720}
RELIABILITY_STAGES = ("reliability/pre_video/held_id/available", "reliability/pre_video/held_theme/available")
RELIABILITY_STAGE_SECONDS = 900
ERRORS = (ValueError, OSError, RuntimeError, KeyError, IndexError, TypeError, AssertionError)


def protocol():
    return json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def stratified(recordings, seed, amount):
    strata = defaultdict(list)
    for rec in recordings:
        row = rec.trials[0]
        strata[(row["cohort"], row["day"])].append(rec)
    queues = [deque(sorted(items, key=lambda r: ratings.fraction(r.trials[0]["participant_id"], seed, str(key))))
              for key, items in sorted(strata.items())]
    n = len(recordings) if amount is None else amount
    output = []
    while len(output) < n and any(queues):
        for queue in queues:
            if queue and len(output) < n:
                output.append(queue.popleft())
    return output


def clean_write(path, value):
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    dest = path.with_suffix(path.suffix + ".tmp")
    dest.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=convert) + "\n",
                    encoding="utf-8")
    dest.replace(path)


def measure(rec: Recording, cfg):
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        try:
            frame, counts, _ = extract(rec, cfg)
            if cfg.get("session_experiment"):
                amp, reason = session_rest.amplitude(rec, cfg["session_experiment"])
                counts["rest_" + reason + "_sessions"] = 1
                try:
                    mrest, mcounts = session_rest.multimodal(rec, cfg["session_experiment"])
                except Exception:  # M13/M14 inputs only: fall back to missing rest values, keep the recording.
                    mrest = dict.fromkeys(session_rest.MULTIMODAL_KEYS, float("nan"))
                    mcounts = {"rest_multimodal_exception_sessions": 1}
                counts.update(mcounts)
                for row in frame:
                    row["rest_amplitude"] = amp
                    row.update(mrest)
            counts["successful_recordings"] = int(bool(frame))
            counts["zero_aligned_recordings"] = int(not frame)
            return frame, counts, time.perf_counter() - started
        except ERRORS as e:
            # Exception messages can include restricted paths. Console and outputs contain counts only.
            return [], {"failed_recordings": 1, "error_" + type(e).__name__: 1}, time.perf_counter() - started


def paired_prefix(recordings, seed, limit):
    """Prioritize two-day pairs across cohorts using release metadata and stable hashing."""
    ordered = stratified(recordings, seed, None)
    by_id = defaultdict(dict)
    for record in ordered:
        row = record.trials[0]
        by_id[row["participant_id"]][row["day"]] = record
    pairs = []
    for record in ordered:
        row = record.trials[0]
        group = by_id[row["participant_id"]]
        if (row["day"] == 2 and 1 in group and
                group[1].trials[0]["cohort"] == group[2].trials[0]["cohort"] and len(pairs) + 2 <= limit * 2 / 3):
            pairs.extend([group[2], group[1]])
    included = {r.bdf for r in pairs}
    return (pairs + [r for r in ordered if r.bdf not in included])[:limit]


def measure_all(tasks, cfg, workers, max_seconds, *, pool_factory=None, clock=time.monotonic,
                pause=time.sleep):
    """Keep at most one task per worker in flight and stop waiting at a hard deadline."""
    factory = pool_factory or get_context("spawn").Pool
    stop = clock() + max_seconds
    data, counts, runtimes = [], Counter(), []
    source = iter(tasks)
    pending = []
    attempted = 0
    pool = factory(workers)
    try:
        while clock() < stop:
            while len(pending) < workers and clock() < stop:
                rec = next(source, None)
                if rec is None:
                    break
                pending.append(pool.apply_async(measure, (rec, cfg)))
                attempted += 1
            complete = [job for job in pending if job.ready()]
            for job in complete:
                rows, counter, secs = job.get()
                data.extend(rows)
                counts.update(counter)
                runtimes.append(secs)
                pending.remove(job)
            if not pending and attempted == len(tasks):
                break
            if not complete:
                pause(min(.2, max(0, stop - clock())))
        counts["attempted_recordings"] = attempted
        counts["timed_out_recordings"] = len(pending)
        counts["unattempted_recordings"] = len(tasks) - attempted
    finally:
        if pending:
            pool.terminate()
        else:
            pool.close()
        pool.join()
    return data, counts, runtimes


def write_track(name, frame, cfg, destination):
    with threadpool_limits(limits=1):
        if name.startswith("reliability/"):
            _, task, design, _population = name.split("/")
            report = {"reliability": reliability_intervals.evaluate(frame, cfg, design, task, True)}
        elif name.startswith("session/"):
            _, task, design, population = name.split("/")
            report = {"matched": session_study.evaluate(frame, cfg, task, design, population == "available",
                                                         use_cuda=cfg.get("science_cuda", False))}
        elif name == "prior_rating":
            report = ratings.prior_study(frame, cfg)
        elif name == "pre_video":
            report = calibration.evaluate(frame, cfg, pre_video=True)
        elif name in {"track_b", "conditional", "calibration_sensitivities"}:
            report = calibration.evaluate(frame, cfg | {"calibration_mode": name})
        else:
            report = ratings.evaluate(frame, cfg)
        clean_write(destination, report)


def run_track(name, frame, cfg, seconds):
    """A separately bounded analysis cannot consume the other track's budget."""
    with TemporaryDirectory(prefix="habs-research-") as work:
        path = Path(work) / "result.json"
        proc = get_context("spawn").Process(target=write_track, args=(name, frame, cfg, path))
        started = time.monotonic()
        proc.start()
        try:
            proc.join(seconds)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
                return None, {"status": "time_budget_exceeded", "wall_seconds": round(time.monotonic() - started, 3)}
            if proc.exitcode:
                return None, {"status": "failed", "exit_code": proc.exitcode,
                              "wall_seconds": round(time.monotonic() - started, 3)}
            return json.loads(path.read_text(encoding="utf-8")), {
                "status": "computed", "wall_seconds": round(time.monotonic() - started, 3)}
        finally:
            proc.close()


def extraction_coverage(counts, selected, available, all_labeled):
    row = {key: int(counts.get(key, 0)) for key in
           ("attempted_recordings", "successful_recordings", "failed_recordings",
            "zero_aligned_recordings", "timed_out_recordings", "unattempted_recordings")}
    assert row["attempted_recordings"] == sum(row[key] for key in
           ("successful_recordings", "failed_recordings", "zero_aligned_recordings", "timed_out_recordings"))
    assert selected == row["attempted_recordings"] + row["unattempted_recordings"]
    assert 0 <= selected <= available <= all_labeled
    return row | {
        "selected_recordings": selected, "available_labeled_sessions": available, "eligible_labeled_sessions": all_labeled,
        "all_selected_tasks_resolved": not (row["timed_out_recordings"] or row["unattempted_recordings"]),
        "all_selected_recordings_successful": row["successful_recordings"] == selected,
        "all_eligible_sessions_successful": row["successful_recordings"] == all_labeled,
    }


def source_digest(root, tasks):
    h = sha256()
    for path in [root / "labels_train.csv", root / "markers.csv"]:
        h.update(f"{path.name}\t{digest(path)}\n".encode())
    for record in sorted(tasks, key=lambda x: x.bdf):
        h.update((f"{record.bdf.relative_to(root).as_posix()}\t{record.bdf.stat().st_size}\t"
                  f"{digest(record.metadata)}\t{digest(record.bdf.with_suffix('.record_map'))}\n").encode())
    return h.hexdigest()


def capacity(root, out, require_mount):
    fs = os.statvfs(root) if hasattr(os, "statvfs") else None
    readonly = bool(fs.f_flag & os.ST_RDONLY) if fs is not None and hasattr(os, "ST_RDONLY") else None
    if require_mount and (root != Path("/data") or readonly is not True):
        raise ValueError("Expected the organizer's read-only /data mount")
    if out.is_relative_to(root):
        raise ValueError("Output must be outside the input tree")
    out.mkdir(parents=True, exist_ok=True)
    if not os.access(out, os.W_OK):
        raise ValueError("Output directory is not writable")
    memory = None
    for file in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        if file.is_file():
            value = file.read_text().strip()
            if value.isdigit() and int(value) < 2**60:
                memory = int(value)
                break
    cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    cpu_quota = None
    if Path("/sys/fs/cgroup/cpu.max").is_file():
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().strip().split()
        if quota.isdigit():
            cpu_quota = float(quota) / float(period)
            cpu = min(cpu, max(1, int(cpu_quota)))
    return {"python": sys.version.split()[0], "os": platform.system(), "effective_cpu_count": cpu,
            "reported_cgroup_cpu_quota": cpu_quota, "cgroup_memory_limit_bytes": memory,
            "output_free_bytes": shutil.disk_usage(out).free, "input_mount_readonly": readonly,
            "cloud_mount_verified": require_mount}


def run(data_dir, out_dir, *, workers=4, limit=None, max_seconds=3600, require_mount=False,
        private_cache=None, role_file=None, full_local=False):
    started = time.monotonic()
    root, out = Path(data_dir).resolve(strict=True), Path(out_dir).resolve()
    if max_seconds <= 0 or workers < 1 or (limit is not None and limit < 1):
        raise ValueError("Nonpositive resource limit")
    resources = capacity(root, out, require_mount)
    if require_mount and private_cache is not None:
        raise ValueError("Cloud output cannot include private features")
    cache = Path(private_cache).resolve() if private_cache is not None else None
    if cache is not None and (cache.is_relative_to(out) or cache.is_relative_to(root) or cache.exists()):
        raise ValueError("Private cache must be a fresh local path outside the input and report trees")
    cfg = protocol()
    full_study = require_mount or full_local
    if full_study and (limit is not None or cache is not None):
        raise ValueError("The full protocol uses all eligible recordings and aggregate-only output")
    cohort_evidence = None
    if require_mount:
        if role_file is not None:
            raise ValueError("The mounted protocol uses the audited cohort exclusion")
        clean_write(out / REPORT, {"study": "Team 30 non-C1 research validation",
                                  "job_status": "cohort_metadata_audit_started", "resources": resources})
        excluded, cohort_evidence = cohort_filter.mounted_exclusions(root)
    else:
        if full_local and role_file is None:
            raise ValueError("The full local protocol requires the exact private reserve role file")
        excluded = full_data.load_roles(Path(role_file)) if role_file is not None else frozenset()
    if full_study:
        cfg.update(run_nonlinear=False, full_data_protocol=True)
        clean_write(out / REPORT, {"study": "Team 30 full-data research validation",
                                  "job_status": "inventory_started", "resources": resources})
    if require_mount:
        cfg["session_experiment"] = session_models.protocol()
        cfg["science_cuda"] = True
    recordings, released, _ = inventory(root, excluded, prospective=require_mount)
    if require_mount:
        # The inventory helper names the legacy private fixed-ID audit separately.
        for name in list(released):
            if name.startswith("reserved_"):
                released["metadata_excluded_" + name.removeprefix("reserved_")] = released.pop(name)
        released.update(cohort_evidence)
        released["masked_recorded_ids"] = cohort_evidence["masked_recorded_codes_excluded"]
        if any(cohort_filter.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
            raise ValueError("Protected or ambiguous cohort entered the extraction plan")
    if full_study:
        tasks = paired_prefix(recordings, cfg["seed"], len(recordings))
        released.update(full_data.channels(tasks))
        if require_mount:
            released.update(session_rest.metadata_inventory(root, tasks))
        clean_write(out / "H100_DATASET_COVERAGE.json", {"inventory": released, "status": "inventory_complete"})
        if require_mount:
            try:
                answer = subprocess.run([sys.executable, "-B", "-m", "research.h100.gpu"],
                                        capture_output=True, text=True, timeout=full_data.PLAN["gpu_seconds"], check=True)
                gpu = json.loads(answer.stdout.strip().splitlines()[-1]) if answer.stdout.strip() else {"status": "empty_diagnostic_reply"}
            except (subprocess.SubprocessError, OSError, ValueError) as error:
                gpu = {"status": "synthetic_diagnostic_failed", "error_type": type(error).__name__,
                       "h100_detected": None, "cuda_initialization_succeeded": None}
        else:
            gpu = {"status": "not_attempted_local_cpu", "h100_detected": False}
        clean_write(out / "H100_GPU_DIAGNOSTICS.json", gpu)
    else:
        tasks = stratified(recordings, cfg["seed"], limit)
    if not tasks:
        raise ValueError("No labeled PREPROCESSED recordings meet the release manifest")
    workers = min(workers, 4, len(tasks), resources["effective_cpu_count"] or 1)
    if resources["cgroup_memory_limit_bytes"] is not None:
        worker_budget = (1250 if full_study else 700) * 1024**2
        parent_budget = 512 * 1024**2 if full_study else 0
        possible = (resources["cgroup_memory_limit_bytes"] - parent_budget) // worker_budget
        if full_study and possible < 1:
            raise ValueError("Worker memory allocation is below the conservative extraction budget")
        workers = min(workers, max(1, possible))
    label_digest = source_digest(root, tasks)
    if require_mount:
        label_digest = sha256(json.dumps({"video_manifest":label_digest,
            "rest_manifest":released["rest_path_size_and_map_sha256"],
            "official_tables":(cohort_evidence or {}).get("source_metadata_sha256",{})},
            sort_keys=True).encode()).hexdigest()
    revision = os.environ.get("GITHUB_SHA", "")
    if not re.fullmatch("[0-9a-f]{40}", revision):
        revision = None
    code = {p.name: digest(p) for p in sorted(Path(__file__).parent.iterdir()) if p.suffix in {".py", ".json", ".txt"}}
    package_versions = {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "mne", "pyedflib")}
    scope = ("full_eligible_non_c1_mounted_research" if require_mount else "full_protocol_local_cpu" if full_local else
             "limited_local_preflight" if limit is not None else "all_available_local_recordings")
    receipt = {
        "study": "Team 30 full-data research validation", "job_status": "extraction_started",
        "full_eligible_dataset_evaluated": False,
        "cohort_proof_sha256": digest(Path(__file__).with_name("cohort_exclusion_proof.json")),
        "scope": scope, "resources": resources, "package_versions": package_versions,
        "workflow_revision_if_available": revision, "inventory": released, "measured_coverage": None,
        "selected_recordings_at_start": len(tasks), "workers_at_start": workers, "config": cfg, "code_sha256": code,
        "selected_input_manifest_sha256": label_digest,
        "session_validation_primary": cfg.get("session_experiment"), "official_score": False,
        "feature_definitions": FEATURES, "track_a": None, "track_b": None, "analysis_stages": {},
        "mounted_plan": full_data.PLAN if full_study else None,
        "protected_role_digest": full_data.ROLE_SHA256 if role_file is not None else None,
        "mounted_cohort_exclusion": cohort_evidence,
        "primary_contrasts": {
            "conditional_physiology": "strict overall full minus frozen adaptive at ten assigned early slots",
            "pre_video_physiology": "strict overall common minus full at five assigned early slots",
            "ratings": "context plus quality minus context plus quality plus all physiology on crossed held IDs/themes",
        } if full_study else None,
    }
    clean_write(out / REPORT, receipt)
    start = time.perf_counter()
    deadline = started + full_data.PLAN["wall_seconds"]
    if full_study:
        stop = min(deadline - full_data.PLAN["analysis_headroom_seconds"], time.monotonic() + max_seconds)
        def checkpoint(counts, attempted, pending, rows):
            receipt["extraction_progress"] = {"attempted": attempted, "in_flight": pending,
                "unattempted": len(tasks) - attempted, "aligned_trials": rows, "resolved_counts": dict(counts)}
            clean_write(out / REPORT, receipt)
        data, counts, runtimes, remaining = full_data.run_extraction(tasks, cfg, workers, stop, measure, checkpoint)
        receipt["unresolved_recording_manifest_sha256"] = remaining
    else:
        data, counts, runtimes = measure_all(tasks, cfg, workers, max_seconds)
    elapsed = time.perf_counter() - start
    frame = frame_from(data) if data else None
    coverage = extraction_coverage(counts, len(tasks), len(recordings), released["eligible_label_sessions"])
    measured = coverage | {
        "selected_bdf_bytes": sum(r.bdf.stat().st_size for r in tasks),
        "selected_records_by_day": dict(Counter(r.trials[0]["day"] for r in tasks)),
        "counts": dict(counts), "worker_count": workers, "measurement_wall_seconds": round(elapsed, 3),
        "median_resolved_session_seconds": float(np.median(runtimes)) if runtimes else None,
        "aligned_recorded_ids": frame.participant_id.nunique() if frame is not None else 0,
        "aligned_sessions": ratings.session_count(frame) if frame is not None else 0,
        "aligned_labeled_trials": len(frame) if frame is not None else 0,
    }
    if full_study:
        measured["successful_pct_of_eligible_label_sessions"] = 100 * coverage["successful_recordings"] / coverage["eligible_labeled_sessions"]
        measured["successful_pct_of_available_sessions"] = 100 * coverage["successful_recordings"] / coverage["available_labeled_sessions"]
        clean_write(out / "H100_DATASET_COVERAGE.json", {"inventory": released, "measured_coverage": measured,
                                                         "status": "extraction_finished"})
    receipt.pop("extraction_progress", None)
    receipt.update(job_status="extraction_finished", measured_coverage=measured)
    clean_write(out / REPORT, receipt)
    if frame is None:
        receipt["job_status"] = "no_aligned_windows"
    else:
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            # A deliberate local-only cache, outside inputs and report output.
            frame.to_csv(cache, index=False, mode="x", compression="infer")
        if full_study:
            phases = (("conditional", full_data.PLAN["conditional_seconds"]), ("pre_video", full_data.PLAN["pre_video_seconds"]),
                      ("track_a", full_data.PLAN["rating_seconds"]), ("calibration_sensitivities", 270))
        else:
            phases = (("track_b", LOCAL_TRACK_BUDGET["calibration_seconds"]), ("track_a", LOCAL_TRACK_BUDGET["rating_seconds"]))
        if require_mount:
            main_phases = [(f"session/{task}/{design}/{population}", 260)
                           for population in ("strict", "available")
                           for design in ("held_id", "all_days_held_id", "held_clip", "held_theme")
                           for task in ("pre_video", "observed_context_and_quality")]
            phases = main_phases + [p for p in phases if p[0] != "track_a"] + [("prior_rating", 90), ("track_a", 340)]
            # Reliability intervals (RELIABILITY_INTERVALS_FREEZE.md): appended after every existing stage and kept out of the
            # completion gates below, so no earlier stage, budget or status can change.
            phases = phases + [(name, RELIABILITY_STAGE_SECONDS) for name in RELIABILITY_STAGES]
        for track, budget in phases:
            if full_study:
                budget = min(budget, deadline - time.monotonic() - full_data.PLAN["finalize_seconds"])
            if budget < 30:
                report, phase = None, {"status": "skipped_for_finalization_budget"}
            else:
                prospective = track.startswith(("session/pre_video/", "reliability/pre_video/"))
                analysis_frame = frame if prospective or not require_mount else frame.dropna(subset=ratings.RATINGS)
                report, phase = run_track(track, analysis_frame, cfg, budget)
            if track.startswith("session/") and report:
                gpu.setdefault("scientific_operations", {})[track] = report["matched"]["device"]
                clean_write(out / "H100_GPU_DIAGNOSTICS.json", gpu)
            receipt[track] = report
            receipt["analysis_stages"][track] = phase
            phase["evaluated_sessions_by_design"] = {
                name: result["evaluated_sessions"] for name, result in report.items()} if report is not None else {}
            clean_write(out / REPORT, receipt)
        analyses = receipt["analysis_stages"].values()
        any_evaluation = any(any(value > 0 for value in phase["evaluated_sessions_by_design"].values()) for phase in analyses)
        all_evaluations = all(phase["status"] == "computed" for phase in analyses)
        if full_study:
            all_evaluations = all_evaluations and all(
                phase["evaluated_sessions_by_design"] and all(phase["evaluated_sessions_by_design"].values())
                for phase in analyses)
            receipt["full_eligible_dataset_evaluated"] = bool(
                all_evaluations and coverage["all_eligible_sessions_successful"] and len(tasks) == len(recordings))
        if require_mount:
            required = [track for track, _ in phases if track not in ("track_a", "prior_rating", *RELIABILITY_STAGES)]
            all_evaluations = all(receipt["analysis_stages"][track]["status"] == "computed" and
                                  all(receipt["analysis_stages"][track]["evaluated_sessions_by_design"].values())
                                  for track in required)
            for track, _ in main_phases:
                study = (receipt.get(track) or {}).get("matched", {})
                all_evaluations &= all(study.get(key, False) for key in
                                       ("all_folds_scored", "rest_fitted_all_folds", "sage_tuned_all_folds"))
            receipt["full_eligible_dataset_evaluated"] = bool(all_evaluations and coverage["all_eligible_sessions_successful"])
        if any_evaluation:
            receipt["job_status"] = ("analyses_completed_selected_recordings" if
                                     all_evaluations and coverage["all_eligible_sessions_successful"] and
                                     len(tasks) == len(recordings) else "partial_coverage_results")
        else:
            receipt["job_status"] = "no_evaluated_sessions"
    try:
        import resource
        resources["peak_parent_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        resources["largest_child_peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    except ImportError:
        pass
    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    clean_write(out / REPORT, receipt)
    return receipt


def process(data_dir, out_dir):
    """HABS branch dispatch enters here only for the organizer mount."""
    receipt = run(data_dir, out_dir, require_mount=True)
    # A scientifically labeled bounded/partial result is a kept artifact.
    if receipt["job_status"] not in {"analyses_completed_selected_recordings", "partial_coverage_results"}:
        raise RuntimeError(f"Research run incomplete: {receipt['job_status']}")
