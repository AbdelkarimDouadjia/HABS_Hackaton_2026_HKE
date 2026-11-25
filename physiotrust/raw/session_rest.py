# Generated from research/h100/session_rest.py at 56bb131de33c by physiotrust/tools/vendor_raw.py (eye-free raw fork).
# Do not edit by hand: change the generator and regenerate.
"""Verified within-session resting respiration, using the archived measurement."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from .guard import ALLOWED_STREAMS, allowed_streams, eeg_block, open_reader

from .definitions import E_COLS, ECG_COLS, G_COLS, RESP_COLS
from .duration_physiology import ecg, eda, eeg, respiration
from .extract import digest, indices

UV_UNITS = {"uV", "µV", "μV"}
MULTIMODAL_KEYS = (
    "rest_clean_0_1_relative",
    "rest_clean_2_2_relative",
    "rest_clean_1_3_relative",
    "rest_rr_mad",
    "rest_resp_log_amplitude",
    "rest_eda_std",
)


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
        with open_reader(bdf, allowed_streams(groups), annotations_mode=0) as reader:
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


def multimodal(rec, cfg):
    """Extract verified pre-video [5, 65]s operator-matched EEG, ECG, Resp, and EDA resting features.

    Eye-free fork: only the EEG, ECG, EDA and respiration streams are visible to this code.
    Uses the exact same identity, chronology, stream-ambiguity, header duration, and unit safeguards
    as `amplitude()`.
    """
    out = dict.fromkeys(MULTIMODAL_KEYS, np.nan)
    counts = Counter()
    row = rec.trials[0]
    bdf, mapping = paths(rec)
    if not (bdf.is_file() and mapping.is_file()):
        counts["rest_multimodal_missing_pair_sessions"] += 1
        return out, dict(counts)
    try:
        metadata = json.loads(rec.metadata.read_text(encoding="utf-8-sig"))
        export = metadata["dataset_export"]
        segments = export["segments"]
        rest, video = segments["resting-state"], segments["emotion-video"]
        if (export["participant_id"] != row["participant_id"] or export["day"] != f"day{row['day']}"
                or Path(rest["file"]).name != bdf.name or Path(rest["record_map"]).name != mapping.name):
            counts["rest_multimodal_identity_mismatch_sessions"] += 1
            return out, dict(counts)
        start, duration, video_start = map(float, (rest["metadata_time_origin_s"], rest["duration_s"],
                                                   video["metadata_time_origin_s"]))
        onsets = [float(x["onset_s"]) for x in metadata["events"] if x["trial_type"] == "emotion_video"]
        if (not onsets or not np.isfinite([start, duration, video_start, *onsets]).all() or duration <= 0
                or start + duration > min(video_start, min(onsets))):
            counts["rest_multimodal_chronology_invalid_sessions"] += 1
            return out, dict(counts)
        groups = json.loads(mapping.read_text(encoding="utf-8-sig"))["stream_map"]
        by_name = defaultdict(list)
        for group in groups.values():
            for k, v in group.items():
                by_name[k.casefold()].append(v)
        by_name = defaultdict(list, {k: v for k, v in by_name.items() if k in ALLOWED_STREAMS})
        lo, hi = cfg["rest_window_seconds"]
        min_sec = cfg["minimum_rest_seconds"]
        with open_reader(bdf, allowed_streams(groups), annotations_mode=0) as reader:
            header_seconds = float(reader.getFileDuration())
            if abs(header_seconds - duration) > 1.01:
                counts["rest_multimodal_header_duration_mismatch_sessions"] += 1
                return out, dict(counts)
            stop = min(hi, duration, header_seconds)
            labels = reader.getSignalLabels()
            nsamples = reader.getNSamples()

            # 1. Respiration (exact operator match to duration_physiology.respiration)
            if len(by_name.get("resp", ())) == 1:
                try:
                    resp_chs = indices(by_name["resp"][0])
                    if len(resp_chs) == 1:
                        ch = resp_chs[0]
                        if (0 <= ch < reader.signals_in_file and labels[ch].strip().casefold() == "resp"
                                and reader.getPhysicalDimension(ch) == "AU"):
                            fs = float(reader.getSampleFrequency(ch))
                            if np.isfinite(fs) and fs >= 20:
                                a, b = round(lo * fs), min(round(stop * fs), int(nsamples[ch]))
                                if (b - a) / fs >= min_sec:
                                    vals, q = respiration(reader.readSignal(ch, a, b - a), fs, (b - a) / fs)
                                    val = vals[RESP_COLS.index("resp_log_amplitude")]
                                    if q > 0 and np.isfinite(val):
                                        out["rest_resp_log_amplitude"] = float(val)
                                        counts["rest_multimodal_resp_usable_sessions"] += 1
                except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError, OverflowError, AttributeError, ZeroDivisionError):
                    pass

            # 2. ECG (exact operator match to duration_physiology.ecg)
            if len(by_name.get("ecg", ())) == 1:
                try:
                    ecg_chs = indices(by_name["ecg"][0])
                    if len(ecg_chs) == 1:
                        ch = ecg_chs[0]
                        unit = reader.getPhysicalDimension(ch) if 0 <= ch < reader.signals_in_file else ""
                        if 0 <= ch < reader.signals_in_file and labels[ch].strip().casefold() == "ecg" and unit in (UV_UNITS | {"mV"}):
                            fs = float(reader.getSampleFrequency(ch))
                            if np.isfinite(fs) and fs >= 100:
                                a, b = round(lo * fs), min(round(stop * fs), int(nsamples[ch]))
                                if (b - a) / fs >= min_sec:
                                    sig_ecg = reader.readSignal(ch, a, b - a) * (1000.0 if unit == "mV" else 1.0)
                                    vals, q = ecg(sig_ecg, fs, (b - a) / fs)
                                    val = vals[ECG_COLS.index("rr_mad")]
                                    if q > 0 and np.isfinite(val):
                                        out["rest_rr_mad"] = float(val)
                                        counts["rest_multimodal_ecg_usable_sessions"] += 1
                except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError, OverflowError, AttributeError, ZeroDivisionError):
                    pass

            # 3. EEG (exact operator match to duration_physiology.eeg)
            if len(by_name.get("eeg", ())) == 1:
                try:
                    eeg_chs = indices(by_name["eeg"][0])
                    if eeg_chs and all(0 <= k < reader.signals_in_file for k in eeg_chs):
                        fs = float(reader.getSampleFrequency(eeg_chs[0]))
                        if (np.isfinite(fs) and fs >= 100
                                and all(float(reader.getSampleFrequency(k)) == fs
                                        and reader.getPhysicalDimension(k) in UV_UNITS for k in eeg_chs)):
                            a = round(lo * fs)
                            b = min(round(stop * fs), min(int(nsamples[k]) for k in eeg_chs))
                            dur_eff = (b - a) / fs
                            if dur_eff >= min_sec:
                                names = [labels[k] for k in eeg_chs]
                                arr = np.stack([reader.readSignal(k, a, b - a) for k in eeg_chs], axis=0)
                                vals, q = eeg(arr, names, fs, dur_eff)
                                if q > 0:
                                    ok = False
                                    for col in ("clean_0_1_relative", "clean_2_2_relative", "clean_1_3_relative"):
                                        val = vals[E_COLS.index(col)]
                                        if np.isfinite(val):
                                            out[f"rest_{col}"] = float(val)
                                            ok = True
                                    if ok:
                                        counts["rest_multimodal_eeg_usable_sessions"] += 1
                except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError, OverflowError, AttributeError, ZeroDivisionError):
                    pass

            # 4. EDA / GSR (exact operator match to duration_physiology.eda: eda_std)
            if len(by_name.get("gsr", ())) == 1:
                try:
                    gsr_chs = indices(by_name["gsr"][0])
                    if len(gsr_chs) == 1:
                        ch = gsr_chs[0]
                        unit = reader.getPhysicalDimension(ch) if 0 <= ch < reader.signals_in_file else ""
                        if 0 <= ch < reader.signals_in_file and labels[ch].strip().casefold() == "gsr" and unit in UV_UNITS:
                            fs = float(reader.getSampleFrequency(ch))
                            if np.isfinite(fs) and fs >= 20:
                                a0 = round(lo * fs)
                                b = min(round(stop * fs), int(nsamples[ch]))
                                dur_eff = (b - a0) / fs
                                n_total = round((dur_eff + 2.0) * fs)
                                a2 = b - n_total
                                if a2 >= 0 and n_total > 0 and a2 + n_total <= int(nsamples[ch]) and dur_eff >= min_sec:
                                    sig_eda = reader.readSignal(ch, a2, n_total)
                                    vals, q = eda(sig_eda, fs, dur_eff)
                                    val = vals[G_COLS.index("eda_std")]
                                    if q > 0 and np.isfinite(val):
                                        out["rest_eda_std"] = float(val)
                                        counts["rest_multimodal_eda_usable_sessions"] += 1
                except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError, OverflowError, AttributeError, ZeroDivisionError):
                    pass
        return out, dict(counts)
    except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError, OverflowError, AttributeError, ZeroDivisionError):
        counts["rest_multimodal_invalid_sessions"] += 1
        return out, dict(counts)
