"""Synthetic raw release in the HABS on-disk layout, for testing the eye-free raw pathway end to end.

`write_release(root, ...)` writes labels_train.csv, markers.csv and, per synthetic person, a Day-2 emotion-video BDF+
recording, a resting-state BDF+ recording, their record maps and the session metadata, in the layout the published
extractor reads (PREPROCESSED/<code>/<code>_day-2_...). Signals are invented: EEG noise with an alpha rhythm, an ECG
with R waves, a skin-conductance trace inside the release's calibration range, and a breathing sinusoid, with
person-level and clip-level effects so that a model has something to learn. With `eye=True` the recordings also carry
pupil-diameter, gaze and optical-axis channels (filled with arbitrary values) and a gaze stream in the record map, so a
test can prove that the eye-free extractor never reads them. No HABS data or parameters are used.

Codes are P9001, P9002, ... because the extractor requires the release's code format; they identify no one.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pyedflib

FS = 128
EYE_FS = 64
EEG = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz", "FC1", "FC2", "C3", "C4", "Cz", "CP1", "CP2",
       "P3", "P4", "Pz", "P7", "P8", "O1", "O2", "Oz"]
EYE = ["pupildiameter_left", "pupildiameter_right", "gaze_x", "gaze_y",
       *[f"opticalaxis{a}_{e}" for e in ("left", "right") for a in "xyz"]]
CLIP_S, GAP_S, LEAD_S = 12.0, 6.0, 8.0
VIDEO_ORIGIN, REST_S = 100.0, 70
CATEGORIES = ("joy", "sadness", "fear", "neutral", "anger", "calm")


def _videos(n):
    return [{"video": f"clip_{v:02d}.mp4", "theme": f"theme_{v % 6}", "start": 11 + v, "end": 111 + v,
             "category": CATEGORIES[v % 6]} for v in range(n)]


def _header(label, unit, fs, lo, hi):
    return {"label": label, "dimension": unit, "sample_frequency": fs, "physical_min": lo, "physical_max": hi,
            "digital_min": -8388608, "digital_max": 8388607, "transducer": "", "prefilter": ""}


def _signals(rng, seconds, person, events, eye_rng):
    n = int(seconds * FS)
    t = np.arange(n) / FS
    out, headers = [], []
    alpha = person["alpha"] * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 6.3))
    for _ in EEG:
        out.append(rng.normal(0, person["eeg_noise"], n) + alpha * rng.uniform(.6, 1.4))
        headers.append(_header(_, "uV", FS, -3000, 3000))
    hr = np.full(n, person["hr"])
    eda = np.full(n, person["eda"])
    for onset, effect in events:
        win = (t >= onset) & (t < onset + CLIP_S)
        hr[win] += effect * 6
        eda[win] += effect * 2.5e4 * np.clip((t[win] - onset) / 4, 0, 1)
    phase = np.cumsum(hr / 60 / FS)
    ecg = rng.normal(0, .02, n) + np.exp(-((phase % 1) - .5) ** 2 / (2 * .008 ** 2)) * person["qrs"]
    out.append(ecg)
    headers.append(_header("ECG", "mV", FS, -10, 10))
    out.append(eda + np.cumsum(rng.normal(0, 30, n)) + rng.normal(0, 200, n))
    headers.append(_header("GSR", "uV", FS, -2.5e6, 2.5e6))
    out.append(person["resp"] * np.sin(2 * np.pi * .25 * t) + rng.normal(0, .05, n))
    headers.append(_header("Resp", "AU", FS, -100, 100))
    if eye_rng is not None:  # separate generator: the non-eye signals are identical with and without eye channels
        m = int(seconds * EYE_FS)
        for name in EYE:
            out.append(eye_rng.uniform(3, 5, m) if name.startswith("pupil") else eye_rng.uniform(-.9, .9, m))
            headers.append(_header(name[:16], "mm" if name.startswith("pupil") else "AU", EYE_FS, -10, 10))
    return out, headers


def _write_bdf(path, signals, headers, annotations=()):
    writer = pyedflib.EdfWriter(str(path), len(signals), file_type=pyedflib.FILETYPE_BDFPLUS)
    try:
        writer.setSignalHeaders(headers)
        writer.writeSamples(signals)
        for onset, code in annotations:
            writer.writeAnnotation(onset, -1, code)
    finally:
        writer.close()


def _record_map(eye, n_eeg):
    physio = {"EEG": {"channel_ranges": [0, n_eeg - 1]}, "ECG": {"channel_indices": [n_eeg]},
              "GSR": {"channel_indices": [n_eeg + 1]}, "Resp": {"channel_indices": [n_eeg + 2]}}
    groups = {"physiology": physio}
    if eye:
        groups["eyetracking"] = {"Gaze": {"channel_ranges": [n_eeg + 3, n_eeg + 2 + len(EYE)],
                                          "correction": {"Channels": [{"name": e} for e in EYE],
                                                         "EffectiveSamplingFrequency": EYE_FS, "OnsetSeconds": 0}}}
    return {"stream_map": groups}


def write_release(root, n_people=4, seed=7, *, eye=True, clips=16, n_videos=24, cohorts=("2", "3")) -> Path:
    root = Path(root)
    (root / "PREPROCESSED").mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    videos = _videos(n_videos)
    effects = rng.normal(0, 1, n_videos)
    eye_rng = np.random.default_rng([seed, 99]) if eye else None
    with (root / "markers.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        w.writerow(["Start Marker", "End Marker", "Emotion or task"])
        for v in videos:
            w.writerow([v["start"], v["end"], v["category"]])
            w.writerow([v["start"] + 30, v["end"] + 30, v["category"]])  # marker pair of a repeated showing
    labels = []
    for i in range(n_people):
        code = f"P{9001 + i}"
        cohort = cohorts[i % len(cohorts)]
        person = {"alpha": rng.uniform(3, 9), "eeg_noise": rng.uniform(5, 10), "hr": rng.uniform(60, 85),
                  "eda": rng.uniform(1.0e5, 4.0e5), "qrs": rng.uniform(.8, 1.6), "resp": rng.uniform(2, 6),
                  "react": rng.uniform(.5, 1.5)}
        chosen = list(rng.choice(n_videos, clips - 1, replace=False))
        chosen.insert(int(rng.integers(11, clips)), chosen[int(rng.integers(0, 4))])  # one repeated exposure
        folder = root / "PREPROCESSED" / code
        folder.mkdir()
        events, annotations, meta_events, seen, trials = [], [], [], set(), []
        for order, v in enumerate(chosen):
            onset = LEAD_S + order * (CLIP_S + GAP_S)
            shift = 30 if v in seen else 0  # a repeated showing carries its own marker pair, as in the release
            seen.add(v)
            start, end = videos[v]["start"] + shift, videos[v]["end"] + shift
            trials.append((v, start, end))
            events.append((onset, effects[v] * person["react"]))
            annotations += [(onset, str(start)), (onset + CLIP_S, str(end))]
            meta_events.append({"trial_type": "emotion_video", "onset_s": VIDEO_ORIGIN + onset,
                                "marker_id": start, "media_file": f"stimuli\\{videos[v]['video']}"})
        seconds = int(LEAD_S + clips * (CLIP_S + GAP_S) + 4)
        stem = f"{code}_day-2"
        sig, head = _signals(rng, seconds, person, events, eye_rng)
        _write_bdf(folder / f"{stem}_task-emotion-video_multimodal.bdf", sig, head, annotations)
        rest_sig, rest_head = _signals(rng, REST_S, person, [], eye_rng)
        _write_bdf(folder / f"{stem}_task-resting-state_multimodal.bdf", rest_sig, rest_head)
        for task in ("emotion-video", "resting-state"):
            (folder / f"{stem}_task-{task}_multimodal.record_map").write_text(
                json.dumps(_record_map(eye, len(EEG))), encoding="utf-8")
        metadata = {"dataset_export": {"participant_id": code, "day": "day2", "segments": {
            "emotion-video": {"metadata_time_origin_s": VIDEO_ORIGIN},
            "resting-state": {"metadata_time_origin_s": 0.0, "duration_s": float(REST_S),
                              "file": f"{stem}_task-resting-state_multimodal.bdf",
                              "record_map": f"{stem}_task-resting-state_multimodal.record_map"}}},
            "events": meta_events}
        (folder / f"{stem}_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        for v, start, end in trials:
            labels.append({"participant_id": code, "day": 2, "start_marker": start,
                           "end_marker": end, "video": f"stimuli/{videos[v]['video']}",
                           "video_theme": videos[v]["theme"], "cohort": cohort,
                           "rating_arousal": int(rng.integers(1, 10)), "rating_valence": int(rng.integers(1, 10)),
                           "final_emotion_label": videos[v]["category"]})
    with (root / "labels_train.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(labels[0]))
        w.writeheader()
        w.writerows(labels)
    return root
