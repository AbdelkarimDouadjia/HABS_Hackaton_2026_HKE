"""Verified within-session resting respiration, using the archived measurement."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyedflib

from .definitions import RESP_COLS
from .duration_physiology import respiration
from .extract import digest, indices


def paths(record):
    bdf = record.bdf.with_name(record.bdf.name.replace("_task-emotion-video_", "_task-resting-state_"))
    return bdf, bdf.with_suffix(".record_map")


def metadata_inventory(root, recordings):
    counts = Counter()
    for tier in ("CURATED", "PREPROCESSED"):
        for task in ("emotion-video", "resting-state", "artefact"):
            counts[f"{tier}_{task}_bdfs"] = sum(1 for _ in (root / tier).glob(f"*/*_task-{task}_multimodal.bdf"))
    manifest = sha256()
    for rec in sorted(recordings, key=lambda r: r.bdf):
        bdf, mapping = paths(rec)
        counts["eligible_video_sessions_with_rest_pair"] += int(bdf.is_file() and mapping.is_file())
        counts["eligible_video_sessions_without_rest_pair"] += int(not (bdf.is_file() and mapping.is_file()))
        for path in (bdf, mapping):
            value = ("absent" if not path.is_file() else
                     str(path.stat().st_size) if path == bdf else digest(path))
            manifest.update(f"{path.relative_to(root).as_posix()}\t{value}\n".encode())
    return dict(counts) | {"rest_path_size_and_map_sha256": manifest.hexdigest()}


def amplitude(rec, cfg):
    row = rec.trials[0]
    bdf, mapping = paths(rec)
    if not (bdf.is_file() and mapping.is_file()):
        return np.nan, "missing_pair"
    try:
        metadata = json.loads(rec.metadata.read_text(encoding="utf-8-sig"))
        export = metadata["dataset_export"]
        segments = export["segments"]
        rest, video = segments["resting-state"], segments["emotion-video"]
        if (export["participant_id"] != row["participant_id"] or export["day"] != f"day{row['day']}"
                or Path(rest["file"]).name != bdf.name or Path(rest["record_map"]).name != mapping.name):
            return np.nan, "identity_mismatch"
        start, duration, video_start = map(float, (rest["metadata_time_origin_s"], rest["duration_s"],
                                                   video["metadata_time_origin_s"]))
        onsets = [float(x["onset_s"]) for x in metadata["events"] if x["trial_type"] == "emotion_video"]
        if (not onsets or not np.isfinite([start, duration, video_start, *onsets]).all() or duration <= 0
                or start + duration > min(video_start, min(onsets))):
            return np.nan, "chronology_invalid"
        groups = json.loads(mapping.read_text(encoding="utf-8-sig"))["stream_map"]
        streams = [v for group in groups.values() for k, v in group.items() if k.casefold() == "resp"]
        if len(streams) != 1:
            return np.nan, "absent_or_ambiguous_stream"
        channel, = indices(streams[0])
        with pyedflib.EdfReader(str(bdf), annotations_mode=0) as reader:
            header_seconds = float(reader.getFileDuration())
            if abs(header_seconds - duration) > 1.01:
                return np.nan, "header_duration_mismatch"
            if (not 0 <= channel < reader.signals_in_file or reader.getLabel(channel).strip().casefold() != "resp"
                    or reader.getPhysicalDimension(channel) != "AU"):
                return np.nan, "unit_or_channel_invalid"
            rate = float(reader.getSampleFrequency(channel))
            if not np.isfinite(rate) or rate < 20:
                return np.nan, "rate_invalid"
            lo, hi = cfg["rest_window_seconds"]
            first = round(lo * rate)
            last = min(round(min(hi, duration, header_seconds) * rate), int(reader.getNSamples()[channel]))
            if (last - first) / rate < cfg["minimum_rest_seconds"]:
                return np.nan, "insufficient_duration"
            signal = reader.readSignal(channel, first, last - first)
            values, quality = respiration(signal, rate, len(signal) / rate)
            value = values[RESP_COLS.index("resp_log_amplitude")]
            if quality > 0 and np.isfinite(value):
                return float(value), "usable"
            return np.nan, "failed_signal_quality"
    except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError, OverflowError, AttributeError):
        return np.nan, "invalid_rest_metadata_or_signal"
