"""Quiet-rest reference levels in the same units as the existing video features."""
import numpy as np
import duration_physiology as old

EEG = [name for name in old.old_eeg.E_COLS if not name.endswith('_change')]
ECG = [name for name in old.old_cardio.ECG_COLS if name != 'heart_rate_change']
LEVELS = EEG + ['eda_level'] + ECG + ['pupil_level']
QUALITY = ['rest_eeg_quality', 'rest_gsr_quality', 'rest_ecg_quality', 'rest_pupil_quality']
assert len(EEG) == 62 and len(LEVELS) == 69


def eda_level(signal, fs):
    signal = np.asarray(signal, dtype=float)
    if len(signal) < 4 * fs or not np.isfinite(signal).all():
        return np.nan, 0.
    valid = (signal / 1e6 >= old.old_eeg.CALIBRATION_V[0]) & (signal / 1e6 <= old.old_eeg.CALIBRATION_V[-1])
    if valid.mean() < .99 or np.mean(np.diff(signal) == 0) > .5:
        return np.nan, 0.
    level = float(np.median(old.old_eeg.conductance(signal[valid])))
    return float(np.sign(level) * np.log1p(abs(level))), float(valid.mean())


def pupil_level(times, eyes, start, duration):
    n = int(np.floor(duration * 20))
    medians, coverage = [], []
    for eye in eyes:
        keep = (times >= start) & (times < start + duration)
        t, v = times[keep] - start, np.asarray(eye)[keep]
        good = np.isfinite(v) & (v >= 1) & (v <= 9)
        bins = np.full(n, np.nan)
        for index in range(n):
            values = v[good & (t >= index / 20) & (t < (index + 1) / 20)]
            if len(values) >= 2:
                bins[index] = np.median(values)
        for jump in np.flatnonzero(abs(np.diff(bins)) * 20 > 10):
            bins[max(0, jump - 1):min(n, jump + 3)] = np.nan
        quality = float(np.isfinite(bins).mean())
        coverage.append(quality if quality >= .6 else 0.)
        if quality >= .6:
            # A stable, valid pupil level is a useful resting reference.
            medians.append(float(np.nanmedian(bins)))
    return (float(np.median(medians)), float(np.mean(coverage))) if medians else (np.nan, 0.)


def aggregate(rows):
    values = np.asarray([[row[name] for name in LEVELS] for row in rows], dtype=float)
    result = {name: float(np.median(values[np.isfinite(values[:, index]), index]))
        if np.isfinite(values[:, index]).any() else np.nan for index, name in enumerate(LEVELS)}
    result.update({name: float(np.mean([row[name] for row in rows])) for name in QUALITY})
    return result
