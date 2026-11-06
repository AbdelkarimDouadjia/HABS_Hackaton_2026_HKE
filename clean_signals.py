"""Trial-local EEG artifact handling and organizer-calibrated skin conductance."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, welch

from process import EEG_COLS, GSR_COLS, REGIONS, eeg_features, gsr_features, paired_intervals
from enhanced_features import EEG_EXTRA, GSR_EXTRA, expanded_eeg, expanded_gsr

CALIBRATION_V = np.array([-2.14, -1.99755, -1.59528, .0167, 1.70074, 2.00199])
CALIBRATION_KOHM = np.array([1000, 500, 250, 125, 50, 25])
# Exact table/interpolation from organizer commit bb32443c2b68641b2e894cbfacf8b345c05ab6ab.
def conductance(voltage_uv):
    return 1000 / np.interp(np.asarray(voltage_uv) / 1e6, CALIBRATION_V, CALIBRATION_KOHM)


BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
ELECTRODES = "Fp1 Fp2 F3 F4 F7 F8 FC1 FC2 C3 C4 P3 P4 O1 O2 P7 P8".split()
E_COLS = [f"clean_{r}_{b}_{kind}" for r in range(3) for b in range(5)
          for kind in ("power", "relative", "change")]
E_COLS += [f"clean_channel_{c}_{b}" for c in ELECTRODES for b in (2, 3)]
G_COLS = ["eda_level", "eda_rise", "eda_peak", "eda_late_change", "eda_slope", "eda_std",
          "eda_positive_variation", "eda_negative_variation", "eda_residual_std", "eda_positive_count",
          "eda_negative_count", "eda_positive_prominence", "eda_negative_prominence", "eda_latency",
          "eda_shape_rise", "eda_shape_late", "eda_shape_residual", "eda_noise"]
CAL_COLS = ["cal_rise", "cal_peak", "cal_slope", "cal_variability"]


def epoch(signal, start_s, fs, seconds=10):
    first = round(start_s * fs)
    return signal[..., first:first + round(seconds * fs)]


def eeg_trial(signal, names, fs):
    ratio = Fraction(250 / fs).limit_denominator(10000)
    x = resample_poly(signal, ratio.numerator, ratio.denominator, axis=1)[:, :2500]
    if x.shape[1] < 2500 or not np.isfinite(x).all():
        return np.full(len(E_COLS), np.nan), 0.
    x = sosfiltfilt(butter(4, (1, 40), fs=250, btype="bandpass", output="sos"), x, axis=1)
    blocks = np.stack([x[:, s * 250:(s + 1) * 250] for s in range(1, 9)])
    std = blocks.std(axis=2)
    median = np.median(std, axis=1, keepdims=True)
    good = (std >= .5) & (std <= 80) & (np.ptp(blocks, axis=2) <= 150)
    good &= (std >= .1 * median) & (std <= 10 * median)
    good[good.mean(axis=1) < .5] = False
    quality = float(good.mean())
    if np.sum(good.any(axis=1)) < 4:
        return np.full(len(E_COLS), np.nan), quality
    reference = np.stack([np.median(b[g], axis=0) if g.any() else np.zeros(250) for b, g in zip(blocks, good)])
    blocks = blocks - reference[:, None, :]
    freq, power = welch(blocks, fs=250, nperseg=250, axis=2)
    total_mask = (freq >= 1) & (freq <= 40)
    total = np.trapezoid(power[:, :, total_mask], freq[total_mask], axis=2)
    bp = np.stack([np.trapezoid(power[:, :, (freq >= lo) & (freq < hi)], freq[(freq >= lo) & (freq < hi)], axis=2)
                   for lo, hi in BANDS], axis=2)
    absolute = np.log10(np.maximum(bp, 1e-12))
    relative = np.log10(np.maximum(bp / np.maximum(total[:, :, None], 1e-12), 1e-12))
    absolute[~good] = np.nan
    relative[~good] = np.nan
    def median_finite(a):
        v = np.asarray(a).ravel()
        return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else np.nan
    values = []
    for region in REGIONS:
        mask = np.array([n in region for n in names])
        for band in range(5):
            a, r = absolute[:, mask, band], relative[:, mask, band]
            values.extend([median_finite(a), median_finite(r), median_finite(a[4:]) - median_finite(a[:4])])
    for name in ELECTRODES:
        for band in (2, 3):
            mask = np.array([n == name for n in names])
            values.append(median_finite(relative[:, mask, band]))
    return np.array(values), quality


def eda_trial(window_uv, fs):
    """Returns calibrated prebaseline control, video-only dynamics, quality and audit."""
    voltage = np.asarray(window_uv, dtype=float)
    video = voltage[round(2 * fs):]
    outside = (~np.isfinite(video) | (video / 1e6 < CALIBRATION_V[0]) | (video / 1e6 > CALIBRATION_V[-1])).mean()
    repeated = float(np.mean(np.diff(video) == 0))
    audit = {"eda_outside_fraction": float(outside), "eda_repeated_fraction": repeated}
    if not np.isfinite(voltage).all() or len(voltage) < round(12 * fs) or outside > .01 or repeated > .5:
        return np.full(4, np.nan), np.full(len(G_COLS), np.nan), 0., audit
    calibrated = conductance(voltage)
    old, quality = gsr_features(calibrated, fs)
    if np.ptp(conductance(video)) < 1e-6:
        return old, np.full(len(G_COLS), np.nan), 0., audit
    if np.mean((voltage / 1e6 < CALIBRATION_V[0]) | (voltage / 1e6 > CALIBRATION_V[-1])) > .01:
        old = np.full(4, np.nan)
    fraction = Fraction(20 / fs).limit_denominator(10000)
    c = resample_poly(calibrated, fraction.numerator, fraction.denominator)
    # Filter only the video itself; no preceding rating interval in new dynamics.
    c = c[40:240]
    if len(c) != 200:
        return old, np.full(len(G_COLS), np.nan), 0., audit
    c = sosfiltfilt(butter(2, 2, fs=20, output="sos"), c)
    t = np.arange(200) / 20
    early = np.median(c[:40])
    response = c - early
    slope = np.polyfit(t, c, 1)
    residual = c - np.polyval(slope, t)
    noise = max(float(1.4826 * np.median(abs(np.diff(c) - np.median(np.diff(c))))), 1e-6)
    positive, pp = find_peaks(residual, distance=20, prominence=3 * noise)
    negative, pn = find_peaks(-residual, distance=20, prominence=3 * noise)
    scale = max(float(np.quantile(c, .95) - np.quantile(c, .05)), 1e-6)
    late = float(np.mean(c[100:180]) - np.mean(c[40:100]))
    values = [early, np.mean(response[40:180]), np.max(response[40:180]), late, slope[0], np.std(c),
              np.maximum(np.diff(c), 0).sum(), np.maximum(-np.diff(c), 0).sum(), np.std(residual),
              len(positive), len(negative), np.max(pp["prominences"], initial=0),
              np.max(pn["prominences"], initial=0), np.argmax(response[40:180]) / 140,
              np.mean(response[40:180]) / scale, late / scale, np.std(residual) / scale, noise]
    return old, np.sign(values) * np.log1p(np.abs(values)), 1., audit


def extract_clean(data_dir, persons, out):
    out.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in
                                      ["clean_signals.py", "process.py", "enhanced_features.py"])).hexdigest()
    markers = pd.read_csv(data_dir / "markers.csv")
    markers = markers.loc[markers["Start Marker"] >= 10100]
    ends = dict(zip(markers["Start Marker"], markers["End Marker"]))
    tables = []
    for person in persons:
        path = data_dir / "PREPROCESSED" / person / f"{person}_day-1_task-emotion-video_multimodal.bdf"
        stamp = {"source_hash": signature, "size": path.stat().st_size, "mtime": path.stat().st_mtime_ns}
        cache, meta = out / f"{person}.csv", out / f"{person}.json"
        if cache.exists() and meta.exists() and json.loads(meta.read_text()) == stamp:
            tables.append(pd.read_csv(cache)); continue
        mapping = json.loads(path.with_suffix(".record_map").read_text(encoding="utf-8"))["stream_map"]["0"]["eeg"]
        idx = mapping.get("channel_indices")
        if idx is None:
            a, b = mapping["channel_ranges"]; idx = list(range(a, b + 1))
        with pyedflib.EdfReader(str(path)) as r:
            labels = r.getSignalLabels()
            eeg_names = [labels[i] for i in idx]
            fs = r.getSampleFrequency(idx[0])
            if any(r.getSampleFrequency(i) != fs for i in idx): raise ValueError("EEG rates disagree")
            raw = mne.io.read_raw_bdf(path, preload=False, exclude=[n for n in labels if n not in eeg_names], verbose="ERROR")
            if raw.info["sfreq"] != fs: raise ValueError("MNE/EDF rates disagree")
            eeg = raw.get_data(picks=eeg_names, units="uV")
            factor = {"uV": 1, "µV": 1, "mV": 1000, "V": 1e6}[r.getPhysicalDimension(idx[0])]
            np.testing.assert_allclose(eeg[0, :100], r.readSignal(idx[0], 0, 100) * factor, atol=1e-7)
            raw.close()
            ratio = Fraction(250 / fs).limit_denominator(10000)
            legacy_eeg = resample_poly(eeg, ratio.numerator, ratio.denominator, axis=1)
            gi = labels.index("GSR")
            if r.getPhysicalDimension(gi) not in ("uV", "µV"): raise ValueError("Unexpected GSR voltage unit")
            gsr, gf = r.readSignal(gi), r.getSampleFrequency(gi)
            onsets, _, codes = r.readAnnotations()
            rows = []
            for start, end, marker in paired_intervals(onsets, codes, ends):
                if start < 2 or end - start < 9.9 or start + 10 > min(eeg.shape[1] / fs, len(gsr) / gf): continue
                segment = epoch(eeg, start, fs)
                ef, eq = eeg_trial(segment, eeg_names, fs)
                gw = gsr[round((start - 2) * gf):round((start + 10) * gf)]
                cal, eda, gq, audit = eda_trial(gw, gf)
                old_e, old_eq = eeg_features(epoch(legacy_eeg, start, 250), eeg_names)
                old_g, old_gq = gsr_features(gw, gf)
                old_x = expanded_eeg(legacy_eeg[:, round(start * 250) - 500:round(start * 250) + 2500], eeg_names)
                old_gx = expanded_gsr(gw, gf)
                rows.append({"participant_id": person, "day": 1, "start_marker": marker, "start_s": start, "end_s": end,
                             "clean_eeg_quality": eq, "clean_gsr_quality": gq, **audit,
                             "eeg_quality": old_eq, "gsr_quality": old_gq,
                             **dict(zip(EEG_COLS + GSR_COLS + EEG_EXTRA + GSR_EXTRA, np.r_[old_e, old_g, old_x, old_gx])),
                             **dict(zip(E_COLS + CAL_COLS + G_COLS, np.r_[ef, cal, eda]))})
        table = pd.DataFrame(rows)
        table.to_csv(cache, index=False)
        meta.write_text(json.dumps(stamp), encoding="utf-8")
        tables.append(table)
        print(f"Clean features {person}: {len(table)} trials; EEG usable {table.clean_eeg_quality.mean():.2f}; GSR {table.clean_gsr_quality.mean():.2f}", flush=True)
    return pd.concat(tables, ignore_index=True)
