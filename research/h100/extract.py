"""Discover labeled releases and extract session-wise features from verified clocks."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import mne
import numpy as np
import pandas as pd
import pyedflib

from . import definitions as d
from . import duration_physiology as sig

RATINGS = ["rating_arousal", "rating_valence"]
MODALITIES = {
    "EEG": d.E_COLS + [f"baseline_delta_{r}_{band}" for r in range(3) for band in range(5)],
    "ECG": d.ECG_COLS, "EDA": d.G_COLS, "Respiration": d.RESP_COLS,
    "Pupil": d.PUPIL_COLS, "Gaze": d.EYE_COLS,
}
QUALITY = [f"q_{name}" for name in MODALITIES]
FEATURES = sum(MODALITIES.values(), [])
SESSION = ["participant_id", "day"]


@dataclass
class Recording:
    dataset: Path
    bdf: Path
    metadata: Path
    trials: list


def digest(file):
    with file.open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def canonical(value):
    return value.replace("\\", "/").rsplit("/", 1)[-1].casefold()


def release_rows(root, excluded_ids=frozenset(), *, prospective=False):
    counts = Counter()
    with (root / "markers.csv").open(encoding="utf-8-sig", newline="") as handle:
        marker_categories = {(int(x["Start Marker"]), int(x["End Marker"])): x["Emotion or task"].strip().casefold()
                             for x in csv.DictReader(handle)}
    rows = []
    masked, reserved = set(), set()
    with (root / "labels_train.csv").open(encoding="utf-8-sig", newline="") as handle:
        for x in csv.DictReader(handle):
            counts["all_label_rows"] += 1
            pid = x["participant_id"].strip()
            if pid in excluded_ids:
                counts["reserved_label_rows_excluded"] += 1
                try:
                    day = float(x["day"])
                    if day.is_integer() and day > 0:
                        reserved.add((pid, int(day)))
                except ValueError:
                    pass
                continue
            if any(x[k].strip().upper() == "TESTSUBJECT" for k in RATINGS + ["cohort", "final_emotion_label"]):
                masked.add(x["participant_id"].strip())
                counts["excluded_masked_rows"] += 1
                continue
            try:
                day_number = float(x["day"])
                start = int(x["start_marker"])
                end = int(x["end_marker"])

            except (TypeError, ValueError):
                counts["invalid_labels_or_day_marker"] += 1
                continue
            try:
                ratings = {name: float(x[name]) for name in RATINGS}
                if not all(1 <= y <= 9 for y in ratings.values()):
                    raise ValueError
            except (TypeError, ValueError):
                if not prospective:
                    counts["invalid_labels_or_day_marker"] += 1
                    continue
                counts["prospective_rows_without_valid_ratings"] += 1
                ratings = dict.fromkeys(RATINGS, np.nan)
            video = canonical(x["video"])
            theme = x["video_theme"].strip().casefold()
            if not re.fullmatch(r"P[0-9]+", pid) or not day_number.is_integer() or day_number < 1 or not video:
                counts["invalid_labels_or_day_marker"] += 1
                continue
            category = marker_categories.get((start, end))
            if category is None:
                counts["unknown_marker_category"] += 1
                continue
            rows.append({"category": category, "participant_id": pid, "day": int(day_number), "marker": start,
                         "end_marker": end, "video": video, "theme": theme,
                         "cohort": x["cohort"].strip(), **ratings})
    retained = [row for row in rows if row["participant_id"] not in masked]
    counts["excluded_mixed_masked_id_rows"] = len(rows) - len(retained)
    if excluded_ids:
        counts["reserved_codes_expected"] = len(excluded_ids)
        counts["reserved_codes_present_in_labels"] = len({pid for pid, _ in reserved})
        counts["reserved_sessions_present_in_labels"] = len(reserved)
        counts["reserved_mounted_triplets_excluded"] = sum(
            all(path.is_file() for path in recording_paths(root, pid, day)) for pid, day in reserved)
        counts["masked_recorded_ids"] = len(masked)
    return retained, counts


def recording_paths(root, pid, day):
    folder = root / "PREPROCESSED" / pid
    prefix = f"{pid}_day-{day}"
    bdf = folder / (prefix + "_task-emotion-video_multimodal.bdf")
    return bdf, bdf.with_suffix(".record_map"), folder / (prefix + "_metadata.json")


def inventory(root, excluded_ids=frozenset(), *, prospective=False):
    rows, counts = release_rows(root, excluded_ids, prospective=prospective)
    groups = defaultdict(list)
    markers = set()
    for x in rows:
        key = (x["participant_id"], x["day"])
        marker = (*key, x["marker"])
        if marker in markers:
            raise ValueError("Duplicate trial key in labeled release")
        markers.add(marker)
        groups[key].append(x)
    recordings = []
    counts["eligible_label_rows"] = len(rows)
    counts["eligible_label_ids"] = len({x["participant_id"] for x in rows})
    counts["eligible_label_sessions"] = len(groups)
    counts["eligible_videos"] = len({x["video"] for x in rows})
    counts["eligible_themes"] = len({x["theme"] for x in rows if x["theme"]})
    counts["eligible_cohorts"] = len({x["cohort"] for x in rows})
    counts["labeled_sessions_by_day"] = dict(Counter(day for _, day in groups))
    counts["labeled_rows_by_cohort"] = dict(Counter(x["cohort"] for x in rows))
    for (pid, day), trials in sorted(groups.items()):
        bdf, record_map, metadata = recording_paths(root, pid, day)
        if not all(path.is_file() for path in (bdf, record_map, metadata)):
            counts["missing_preprocessed_triplet_sessions"] += 1
            continue
        if len({x["cohort"] for x in trials}) != 1:
            counts["ambiguous_cohort_session"] += 1
            continue
        counts["available_recordings_by_day"] = counts.get("available_recordings_by_day", Counter())
        counts["available_recordings_by_day"][day] += 1
        recordings.append(Recording(root, bdf, metadata, trials))
    counts["available_recordings"] = len(recordings)
    counts["available_ids"] = len({x.trials[0]["participant_id"] for x in recordings})
    counts["available_bytes"] = sum(x.bdf.stat().st_size for x in recordings)
    if excluded_ids:
        counts["available_sessions_by_cohort"] = dict(Counter(r.trials[0]["cohort"] for r in recordings))
        folders = [p for p in (root / "PREPROCESSED").iterdir()
                   if p.is_dir() and re.fullmatch(r"P[0-9]+", p.name)]
        all_sessions = Counter()
        present_codes = set()
        for folder in folders:
            for path in folder.glob("*_task-emotion-video_multimodal.bdf"):
                match = re.fullmatch(r"(P[0-9]+)_day-([0-9]+)_task-emotion-video_multimodal.bdf", path.name)
                if match is None or match[1] != folder.name:
                    counts["misnamed_preprocessed_session_paths"] += 1
                    continue
                present_codes.add(match[1])
                all_sessions[(match[1], int(match[2]))] += 1
        counts["preprocessed_folders"] = len(folders)
        counts["mounted_emotion_video_recorded_ids"] = len(present_codes)
        counts["mounted_emotion_video_sessions"] = len(all_sessions)
        counts["mounted_session_keys_by_day"] = dict(Counter(day for _, day in all_sessions))
        counts["duplicate_mounted_session_keys"] = sum(v > 1 for v in all_sessions.values())
        assert all(r.trials[0]["participant_id"] not in excluded_ids for r in recordings)
    return recordings, dict(counts), rows


def indices(info):
    if "channel_indices" in info:
        return list(info["channel_indices"])
    first, last = info["channel_ranges"]
    return list(range(first, last + 1))


def metadata_events(meta, pid, day, cfg):
    export = meta["dataset_export"]
    if export["participant_id"] != pid or export["day"] != f"day{day}":
        raise ValueError("Mismatched source recording identity")
    segment = export["segments"]["emotion-video"]
    origin = float(segment["metadata_time_origin_s"])
    events = [x for x in meta["events"] if x["trial_type"] == "emotion_video"]
    event_order = sorted(events, key=lambda x: float(x["onset_s"]))
    rows = {}
    exposures = Counter()
    for order, x in enumerate(event_order, 1):
        marker = int(x["marker_id"])
        if marker in rows:
            raise ValueError("Ambiguous metadata trial marker")
        video = canonical(x["media_file"])
        exposures[video] += 1
        rows[marker] = (video, float(x["onset_s"]) - origin, order, exposures[video])
    return rows


def placements(reader, ends):
    time_values, _, codes = reader.readAnnotations()
    result = {}
    for a, b, c, e in zip(time_values[:-1], time_values[1:], codes[:-1], codes[1:]):
        if c.isdigit() and e.isdigit() and ends.get(int(c)) == int(e) and b > a:
            if int(c) in result:
                raise ValueError("Ambiguous BDF marker pair")
            result[int(c)] = (float(a), float(b))
    return result


def segment_window(onset, end, reported, fs, samples, cfg):
    if not all(np.isfinite([onset, end, reported])) or abs(onset - reported) > cfg["timing_tolerance_seconds"]:
        return None, "annotation_timing_mismatch"
    first = round(onset * fs)
    last = min(first + round(cfg["window_seconds"] * fs), int(np.floor((end - .05) * fs + 1e-8)), samples)
    if first < 0 or last - first < round(cfg["minimum_window_seconds"] * fs):
        return None, "short_or_outside_recording"
    return (first, last), "aligned_windows"


def gaze_channel_names(info):
    names = [x["name"] for x in info["correction"]["Channels"]]
    return dict(zip(names, indices(info), strict=True))


def gaze_signals(reader, streams, master_samples, fs):
    if "gaze" not in streams:
        return None, "absent"
    info = streams["gaze"]
    lookup = gaze_channel_names(info)
    pupils = ["pupildiameter_left", "pupildiameter_right"]
    directions = [f"opticalaxis{axis}_{eye}" for eye in ("left", "right") for axis in "xyz"]
    if any(k not in lookup or reader.getPhysicalDimension(lookup[k]) != "mm" for k in pupils):
        return None, "unverified_pupil_units"
    have = min(reader.getNSamples()[lookup[k]] for k in pupils)
    correction = info["correction"]
    t, filler, stop = d.packed_pupil_times(master_samples, fs, float(correction["EffectiveSamplingFrequency"]),
                                           float(correction.get("OnsetSeconds", 0)), int(have))
    def read(name):
        k = lookup[name]
        n = int(reader.getNSamples()[k])
        if stop > n or stop <= filler:
            raise ValueError("Invalid packed data length")
        return reader.readSignal(k, filler, stop - filler)

    p = np.stack([read(key) for key in pupils])
    eye = None
    more = [*directions, "gaze_x", "gaze_y"]
    if all(k in lookup and reader.getNSamples()[lookup[k]] >= stop for k in more):
        eye = (np.stack([read("gaze_x"), read("gaze_y")]),
               np.stack([read(key) for key in directions]).reshape(2, 3, len(t)).transpose(0, 2, 1))
    return (t, p, eye), "mapped"


def extract(recording, cfg):
    begin = time.perf_counter()
    counters = Counter()
    results = []
    trials = recording.trials
    pid, day = trials[0]["participant_id"], trials[0]["day"]
    events = metadata_events(json.loads(recording.metadata.read_text(encoding="utf-8-sig")), pid, day, cfg)
    maps = json.loads(recording.bdf.with_suffix(".record_map").read_text(encoding="utf-8-sig"))
    streams = {k.casefold(): v for group in maps["stream_map"].values() for k, v in group.items()}
    with pyedflib.EdfReader(str(recording.bdf)) as reader:
        labels = reader.getSignalLabels()
        eeg = indices(streams["eeg"]) if "eeg" in streams else []
        if not eeg:
            raise ValueError("Missing verified master clock")
        fs = float(reader.getSampleFrequency(eeg[0]))
        n = int(reader.getNSamples()[eeg[0]])
        if not (fs > 100 and n > 0 and all(reader.getSampleFrequency(k) == fs
                                            and reader.getPhysicalDimension(k) in {"uV", "µV", "μV"} for k in eeg)):
            raise ValueError("Unverified EEG units or clock")
        names = [labels[k] for k in eeg]
        signals = {}
        for key, label, units in [("ECG","ECG",{"mV","uV","µV","μV"}),
                                  ("EDA","GSR",{"uV","µV","μV"}), ("Respiration","Resp",{"AU"})]:
            stream_name = label.casefold()
            if stream_name not in streams:
                counters[f"{key}_missing_sessions"] += 1
                continue
            channel, = indices(streams[stream_name])
            unit = reader.getPhysicalDimension(channel)
            if labels[channel].casefold() != stream_name or unit not in units:
                counters[f"{key}_unit_or_channel_unverified_sessions"] += 1
                continue
            rate = float(reader.getSampleFrequency(channel))
            signals[key] = (channel, rate, min(int(reader.getNSamples()[channel]), round(n / fs * rate)),
                            1000. if key == "ECG" and unit == "mV" else 1.)
        def window(key, start, duration):
            channel, rate, count, factor = signals[key]
            first, length = round(start * rate), round(duration * rate)
            values = (reader.readSignal(channel, first, length) * factor if first >= 0 and first + length <= count
                      else np.empty(0))
            return values, rate
        try:
            gaze, state = gaze_signals(reader, streams, n, fs)
        except (KeyError, ValueError, IndexError, OSError, RuntimeError):
            gaze, state = None, "clock_or_sidecar_invalid"
        counters[f"pupil_{state}_sessions"] += 1
        ends = {x["marker"]: x["end_marker"] for x in trials}
        windows = placements(reader, ends)
        all_annotation_onsets, _, all_annotation_codes = reader.readAnnotations()
        # Refuse a pre-onset baseline if any annotation occurred during the candidate gap.
        # Only use the baseline when the last measured labeled video also ended before that gap.
        all_onsets = np.asarray(all_annotation_onsets)[np.array([str(x).isdigit() for x in all_annotation_codes])]
        with mne.io.read_raw_bdf(recording.bdf, preload=False, include=names, verbose="ERROR") as raw:
            if raw.info["sfreq"] != fs or raw.n_times < n:
                raise ValueError("MNE and BDF master clock disagree")
            if not np.allclose(raw.get_data(picks=names[:1], start=0, stop=100, units="uV")[0],
                               reader.readSignal(eeg[0], 0, 100), atol=1e-7, rtol=1e-7):
                raise ValueError("MNE and BDF numerical units disagree")
            known_ends = sorted(w[1] for w in windows.values())
            for trial in trials:
                marker = trial["marker"]
                if marker not in windows or marker not in events:
                    counters["missing_marker_or_metadata_event"] += 1
                    continue
                onset, end = windows[marker]
                clip, expected, order, exposure = events[marker]
                if clip != trial["video"]:
                    counters["video_join_mismatch"] += 1
                    continue
                bounds, state = segment_window(onset, end, expected, fs, n, cfg)
                counters[state] += 1
                if bounds is None:
                    continue
                first, last = bounds
                start = first / fs
                duration = (last - first) / fs
                yy, q = sig.eeg(raw.get_data(picks=names, start=first, stop=last, units="uV"), names, fs, duration)
                trial_data = {**trial, "start_s": onset, "end_s": end, "duration": end - onset,
                              "order": order, "exposure": exposure,
                              "q_EEG": q, **dict(zip(d.E_COLS, yy, strict=True))}
                base_start = first - round(4 * fs)
                previous_end = max((value for value in known_ends if value <= onset), default=-1)
                if base_start >= 0 and previous_end <= base_start / fs and not ((all_onsets >= base_start / fs) & (all_onsets < onset)).any():
                    baseline, coverage = sig.eeg(raw.get_data(picks=names, start=base_start, stop=first, units="uV"), names, fs, 4)
                    if coverage > 0:
                        trial_data.update({f"baseline_delta_{r}_{b}": yy[(r * 5 + b) * 3 + 1] - baseline[(r * 5 + b) * 3 + 1]
                                           for r in range(3) for b in range(5)})
                def add(modality, feature_names, result):
                    values, quality = result
                    trial_data[f"q_{modality}"] = quality
                    trial_data.update(zip(feature_names, values, strict=True))
                if "ECG" in signals:
                    y, rate = window("ECG", start, duration)
                    add("ECG", d.ECG_COLS, sig.ecg(y, rate, duration))
                if "EDA" in signals:
                    y, rate = window("EDA", start - 2, duration + 2)
                    add("EDA", d.G_COLS, sig.eda(y, rate, duration))
                if "Respiration" in signals:
                    y, rate = window("Respiration", start, duration)
                    add("Respiration", d.RESP_COLS, sig.respiration(y, rate, duration))
                if gaze is not None:
                    t, p, eye = gaze
                    a, b = np.searchsorted(t, [start, start + duration])
                    add("Pupil", d.PUPIL_COLS, sig.pupil(t[a:b], p[:, a:b], start, duration))
                    if eye is not None:
                        coords, directions = eye
                        add("Gaze", d.EYE_COLS, sig.eye(t[a:b], coords[:, a:b], p[:, a:b], directions[:, a:b], start, duration))
                results.append(trial_data)
    for row in results:
        for name, cols in MODALITIES.items():
            counters[f"valid_{name}_windows"] += int(float(row.get(f"q_{name}", 0)) > 0 and
                                                     any(np.isfinite(row.get(col, np.nan)) for col in cols))
    return results, dict(counters), time.perf_counter() - begin


def frame_from(results):
    if not results:
        raise ValueError("No eligible verified physiological trials")
    frame = pd.DataFrame(results).sort_values([*SESSION, "start_s"]).reset_index(drop=True)
    if frame.duplicated([*SESSION, "marker"]).any():
        raise ValueError("Duplicate aligned trial keys")
    values = frame.reindex(columns=FEATURES).replace([np.inf, -np.inf], np.nan)
    quality = frame.reindex(columns=QUALITY).clip(0, 1).fillna(0)
    return pd.concat([frame.drop(columns=FEATURES + QUALITY, errors="ignore"), values, quality], axis=1)
