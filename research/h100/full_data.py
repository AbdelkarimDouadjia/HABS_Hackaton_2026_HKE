"""Mounted-run safeguards and metadata-only accounting."""
from collections import Counter
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import re
import time

from .extract import gaze_channel_names, indices

ROLE_SHA256 = "fe6ecaf55688df7c322f7de9f8ac2166bd5b1a4ab48d4abe46069a2533ed8985"
RESERVED_CANDIDATES = 36
PLAN = {
    "wall_seconds": 3300, "analysis_headroom_seconds": 960,
    "record_seconds": 120, "progress_seconds": 45, "gpu_seconds": 45,
    "conditional_seconds": 270, "pre_video_seconds": 210, "rating_seconds": 340, "finalize_seconds": 90,
}


def load_roles(path, *, expected_sha=ROLE_SHA256, expected_count=RESERVED_CANDIDATES):
    if not path.is_file():
        raise ValueError("The organizer-authorized private reserve role file is unavailable")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected_sha:
        raise ValueError("Private reserve role file does not match the archived digest")
    roles = json.loads(payload.decode("utf-8-sig"))
    candidates = roles.get("candidate_ids")
    if (not isinstance(candidates, list) or len(candidates) != expected_count
            or not all(isinstance(x, str) and re.fullmatch(r"P[0-9]+", x) for x in candidates)
            or len(set(candidates)) != expected_count):
        raise ValueError("The frozen reserve membership is invalid")
    return frozenset(candidates)


def channels(recordings):
    """Count declared metadata availability before opening BDFs."""
    streams_seen = Counter()
    eeg_counts = Counter()
    for record in recordings:
        try:
            with record.bdf.with_suffix(".record_map").open(encoding="utf-8-sig") as handle:
                groups = json.load(handle)["stream_map"]
            available = {key.casefold(): desc for group in groups.values() for key, desc in group.items()}
            for name, stream in {"EEG": "eeg", "ECG": "ecg", "EDA": "gsr", "Respiration": "resp"}.items():
                streams_seen[name] += int(stream in available)
            if "eeg" in available:
                eeg_counts[len(indices(available["eeg"]))] += 1
            gaze = gaze_channel_names(available["gaze"]) if "gaze" in available else {}
            streams_seen["Pupil"] += int({"pupildiameter_left", "pupildiameter_right"} <= gaze.keys())
            streams_seen["Gaze"] += int({"gaze_x", "gaze_y"} <= gaze.keys())
        except (ValueError, KeyError, AttributeError, TypeError, OSError):
            streams_seen["invalid_or_unreadable_record_maps"] += 1
    return {"sessions_with_declared_stream": dict(streams_seen),
            "eeg_channel_count_histogram": dict(eeg_counts)}


def run_extraction(tasks, cfg, workers, stop, measure, checkpoint, *,
                   pool_factory=None, clock=time.monotonic, pause=time.sleep):
    """Reuse isolated one-worker pools and kill only the worker that times out."""
    factory = pool_factory or get_context("spawn").Pool
    pending = {}
    pools = {}
    results, counts, runtimes = [], Counter(), []
    finished = set()
    attempted = 0
    next_progress = clock() + PLAN["progress_seconds"]

    def retire(slot):
        pool = pools.pop(slot)
        pool.terminate()
        pool.join()

    try:
        while clock() < stop and (pending or attempted < len(tasks)):
            for slot in range(workers):
                if slot not in pending and attempted < len(tasks) and clock() < stop:
                    if slot not in pools:
                        pools[slot] = factory(1)
                    job = pools[slot].apply_async(measure, (tasks[attempted], cfg))
                    pending[slot] = (job, attempted, min(stop, clock() + PLAN["record_seconds"]))
                    attempted += 1
            for slot, (job, index, due) in list(pending.items()):
                if job.ready():
                    rows, status, seconds = job.get()
                    results.extend(rows)
                    counts.update(status)
                    runtimes.append(seconds)
                    finished.add(index)
                    pending.pop(slot)
                elif clock() >= due:
                    counts["timed_out_recordings"] += 1
                    pending.pop(slot)
                    retire(slot)
            if clock() >= next_progress:
                checkpoint(counts, attempted, len(pending), len(results))
                next_progress = clock() + PLAN["progress_seconds"]
            if pending:
                pause(max(0, min(.2, stop - clock())))
        counts["timed_out_recordings"] += len(pending)
        counts["attempted_recordings"] = attempted
        counts["unattempted_recordings"] = len(tasks) - attempted
    finally:
        for slot in list(pools):
            retire(slot)

    # Report exact set commitments, while keeping recorded codes out of aggregate output.
    remaining_sha = sha256()
    for index, rec in enumerate(tasks):
        if index not in finished:
            remaining_sha.update((rec.bdf.relative_to(rec.dataset).as_posix() + "\n").encode())
    return results, counts, runtimes, remaining_sha.hexdigest()
