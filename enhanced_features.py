"""Fixed, label-free EEG/GSR features for the second-stage arousal study."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import welch

from process import EEG_COLS, GSR_COLS, REGIONS, eeg_features, gsr_features, paired_intervals, to_250hz

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
REGION_NAMES = ["frontal", "central", "posterior"]
EEG_EXTRA = [f"spectral_{r}_{b}_{kind}" for r in REGION_NAMES for b in range(5)
             for kind in ("absolute", "relative", "change")]
EEG_EXTRA += [f"asymmetry_{pair}_{b}" for pair in ("F3_F4", "P3_P4") for b in range(5)]
EEG_EXTRA += [f"hjorth_{r}_{kind}" for r in REGION_NAMES for kind in ("mobility", "complexity")]
GSR_EXTRA = ["gsrx_early", "gsrx_late", "gsrx_change", "gsrx_positive_derivative",
             "gsrx_negative_derivative", "gsrx_baseline_variability", "gsrx_response_variability",
             "gsrx_relative_rise"]


def spectral(eeg):
    freq, power = welch(eeg, fs=250, nperseg=500, axis=1)
    total = np.trapezoid(power[:, (freq >= 1) & (freq <= 40)], freq[(freq >= 1) & (freq <= 40)], axis=1)
    bands = np.stack([np.trapezoid(power[:, (freq >= a) & (freq < b)], freq[(freq >= a) & (freq < b)], axis=1)
                      for a, b in BANDS], axis=1)
    return np.log10(np.maximum(bands, 1e-12)), np.log10(np.maximum(bands / np.maximum(total[:, None], 1e-12), 1e-12))


def expanded_eeg(window, names):
    """Two-second prestimulus baseline plus ten-second response, at 250 Hz."""
    missing = np.full(len(EEG_EXTRA), np.nan)
    if window.shape[1] != 3000:
        return missing
    valid = np.isfinite(window).all(axis=1) & (window.std(axis=1) >= .1) & (window.std(axis=1) <= 1000)
    if valid.mean() < .5:
        return missing
    x, names = window[valid], np.asarray(names)[valid]
    x = x - x.mean(axis=0, keepdims=True)
    baseline, _ = spectral(x[:, :500])
    absolute, relative = spectral(x[:, 500:])
    change = absolute - baseline
    values = []
    for region in REGIONS:
        use = np.array([name in region for name in names])
        for band in range(5):
            values.extend([float(np.median(v[use, band])) if use.any() else np.nan
                           for v in (absolute, relative, change)])
    for left, right in [("F3", "F4"), ("P3", "P4")]:
        if left in names and right in names:
            values.extend((absolute[np.flatnonzero(names == right)[0]] - absolute[np.flatnonzero(names == left)[0]]).tolist())
        else:
            values.extend([np.nan] * 5)
    response = x[:, 500:]
    var = np.var(response, axis=1)
    dvar = np.var(np.diff(response, axis=1), axis=1)
    ddvar = np.var(np.diff(response, n=2, axis=1), axis=1)
    mobility = np.sqrt(dvar / np.maximum(var, 1e-12))
    complexity = np.sqrt(ddvar / np.maximum(dvar, 1e-12)) / np.maximum(mobility, 1e-12)
    for region in REGIONS:
        use = np.array([name in region for name in names])
        values.extend([float(np.median(v[use])) if use.any() else np.nan for v in (mobility, complexity)])
    return np.array(values)


def expanded_gsr(window, fs):
    if gsr_features(window, fs)[1] == 0:
        return np.full(len(GSR_EXTRA), np.nan)
    # 250-Hz anti-aliasing keeps derivative summaries comparable across header rates.
    x = to_250hz(window, fs)
    base, response = x[:500], x[500:3000]
    if len(response) < 2500:
        return np.full(len(GSR_EXTRA), np.nan)
    response = response - np.median(base)
    # One-second differences reduce quantization sensitivity; no short-window HRV claims.
    derivative = response[250:] - response[:-250]
    early, late = np.mean(response[500:1250]), np.mean(response[1250:])
    values = np.array([early, late, late - early, np.mean(np.maximum(derivative, 0)),
                       np.mean(np.maximum(-derivative, 0)), np.std(base), np.std(response),
                       np.mean(response) / max(np.std(base), 1e-6)])
    return np.sign(values) * np.log1p(np.abs(values))


def extract(data_dir, participants, cache_dir):
    """Cache per participant; caches bind to feature source and BDF size/mtime."""
    import hashlib
    source = hashlib.sha256(Path(__file__).read_bytes() + Path(__file__).with_name("process.py").read_bytes()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    markers = pd.read_csv(data_dir / "markers.csv")
    markers = markers.loc[markers["Start Marker"] >= 10100]
    ends = dict(zip(markers["Start Marker"], markers["End Marker"]))
    all_rows = []
    for person in participants:
        bdf = data_dir / "PREPROCESSED" / person / f"{person}_day-1_task-emotion-video_multimodal.bdf"
        signature = {"source": source, "size": bdf.stat().st_size, "mtime_ns": bdf.stat().st_mtime_ns}
        cache, stamp = cache_dir / f"{person}.csv", cache_dir / f"{person}.json"
        if cache.exists() and stamp.exists() and json.loads(stamp.read_text()) == signature:
            all_rows.append(pd.read_csv(cache))
            continue
        mapping = json.loads(bdf.with_suffix(".record_map").read_text(encoding="utf-8"))["stream_map"]["0"]["eeg"]
        indices = mapping.get("channel_indices")
        if indices is None:
            first, last = mapping["channel_ranges"]
            indices = list(range(first, last + 1))
        rows = []
        with pyedflib.EdfReader(str(bdf)) as reader:
            names = reader.getSignalLabels()
            fs = reader.getSampleFrequency(indices[0])
            if any(reader.getSampleFrequency(i) != fs for i in indices):
                raise ValueError("Inconsistent EEG header rates")
            units = {"uV": 1, "µV": 1, "mV": 1000, "V": 1e6}
            eeg = np.vstack([to_250hz(reader.readSignal(i) * units[reader.getPhysicalDimension(i)], fs) for i in indices])
            eeg_names = [names[i] for i in indices]
            gi = names.index("GSR")
            gsr, gfs = reader.readSignal(gi), reader.getSampleFrequency(gi)
            onsets, _, codes = reader.readAnnotations()
            for start, end, marker in paired_intervals(onsets, codes, ends):
                if start < 2 or end - start < 9.9 or start + 10 > min(len(gsr) / gfs, eeg.shape[1] / 250):
                    continue
                response = eeg[:, round(start * 250):round(start * 250) + 2500]
                window = eeg[:, round(start * 250) - 500:round(start * 250) + 2500]
                gwindow = gsr[round((start - 2) * gfs):round((start + 10) * gfs)]
                ef, eq = eeg_features(response, eeg_names)
                gf, gq = gsr_features(gwindow, gfs)
                rows.append({"participant_id": person, "day": 1, "start_marker": marker, "start_s": start, "end_s": end,
                             "eeg_quality": eq, "gsr_quality": gq,
                             **dict(zip(EEG_COLS + GSR_COLS + EEG_EXTRA + GSR_EXTRA,
                                        np.r_[ef, gf, expanded_eeg(window, eeg_names), expanded_gsr(gwindow, gfs)]))})
        table = pd.DataFrame(rows)
        table.to_csv(cache, index=False)
        stamp.write_text(json.dumps(signature), encoding="utf-8")
        all_rows.append(table)
        print(f"Expanded features: {person}, {len(rows)} windows, {fs:g} Hz", flush=True)
    return pd.concat(all_rows, ignore_index=True)
