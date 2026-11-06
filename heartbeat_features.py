"""Short-video QRS-locked EEG descriptors, with cardiac and shifted-anchor controls.

These descriptors are exploratory: few beats/video and organizer ICA do not
permit interpreting their amplitudes as a validated heartbeat-evoked potential.
"""
from fractions import Fraction
import numpy as np
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt
from process import REGIONS

FS = 250
TIMES = np.arange(-50, 126) / FS
WINDOWS = [(0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5)]
EEG_COLUMNS = {kind: [f'hb_{kind}_r{r}_w{w}' for r in range(3) for w in range(4)]
               for kind in ['raw', 'clean', 'shift', 'difference']}
ECG_COLUMNS = [f'hb_ecg_w{w}' for w in range(4)] + ['hb_ecg_qrs_min', 'hb_ecg_qrs_max']
QUALITY = ['hb_detected_beats', 'hb_matched_beats', 'hb_rr_valid_fraction', 'hb_rr_median',
           'hb_rr_mad'] + [f'hb_good_channels_r{r}' for r in range(3)]
FEATURES = sum(EEG_COLUMNS.values(), []) + ECG_COLUMNS + QUALITY


def detect_qrs(ecg):
    """Return absolute dominant QRS extrema; polarity invariance is intentional."""
    filtered = sosfiltfilt(butter(3, (5, 20), fs=FS, btype='bandpass', output='sos'), ecg)
    envelope = np.convolve(filtered ** 2, np.ones(25) / 25, mode='same')
    peaks, _ = find_peaks(envelope, distance=round(.33 * FS),
                          prominence=.5 * np.std(envelope[125:-125]))
    peaks = peaks[(peaks >= 62) & (peaks < len(ecg) - 62)]
    peaks = np.unique([p - 20 + np.argmax(abs(filtered[p - 20:p + 21])) for p in peaks])
    return np.asarray(peaks, dtype=int)


def regress_cardiac_field(eeg, ecg):
    """Remove a label-free local ECG projection; this cannot guarantee no CFA."""
    lags = [-5, -2, 0, 2, 5]  # +/-20 ms at 250 Hz, never a delayed HEP template.
    padded = np.pad(ecg, 5, mode='edge')
    design = np.column_stack([padded[5 + lag:5 + lag + len(ecg)] for lag in lags])
    design -= design.mean(axis=0)
    design /= np.maximum(design.std(axis=0), 1e-12)
    coefficient = np.linalg.solve(design.T @ design + np.eye(len(lags)), design.T @ eeg.T)
    return eeg - (design @ coefficient).T


def extract(eeg_uv, ecg_mv, names, fs, duration):
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('Positive finite shared EEG/ECG rate required')
    result = dict.fromkeys(FEATURES, np.nan)
    result.update(dict.fromkeys(QUALITY, 0.))
    waveform = np.full((3, 3, len(TIMES)), np.nan)  # raw, clean, shifted-clean
    n = round(duration * fs)
    if duration < 6 or duration > 10 or eeg_uv.ndim != 2 or len(names) != len(eeg_uv):
        return result, waveform, np.full(len(TIMES), np.nan)
    if eeg_uv.shape[1] < n or len(ecg_mv) < n:
        return result, waveform, np.full(len(TIMES), np.nan)
    x = np.asarray(eeg_uv[:, :n], dtype=float).copy()
    c = np.asarray(ecg_mv[:n], dtype=float).copy()
    finite = np.isfinite(x).all(axis=1)
    x[~finite] = 0.
    x -= np.median(x, axis=1, keepdims=True)
    if not np.isfinite(c).all() or np.std(c) < 1e-8:
        return result, waveform, np.full(len(TIMES), np.nan)
    c -= np.median(c)
    ratio = Fraction(FS / fs).limit_denominator(10000)
    x = resample_poly(x, ratio.numerator, ratio.denominator, axis=1, padtype='line')[:, :round(duration * FS)]
    c = resample_poly(c, ratio.numerator, ratio.denominator, padtype='line')[:x.shape[1]]
    peaks = detect_qrs(c)
    rr = np.diff(peaks) / FS
    plausible = (rr >= .55) & (rr <= 1.8)
    result['hb_detected_beats'] = float(len(peaks))
    result['hb_rr_valid_fraction'] = float(plausible.mean()) if len(rr) else 0.
    if len(rr) < 4 or plausible.mean() < .8:
        return result, waveform, np.full(len(TIMES), np.nan)
    median_rr = float(np.median(rr[plausible]))
    result['hb_rr_median'] = median_rr
    result['hb_rr_mad'] = float(np.median(abs(rr[plausible] - median_rr)))
    # Real/half-cycle controls use exactly the same eligible beats and channels.
    centres = peaks[1:-1][plausible[:-1] & plausible[1:]]
    shifted = centres + round(.5 * median_rr * FS)
    keep = (centres >= FS) & (shifted < len(c) - FS)
    centres, shifted = centres[keep], shifted[keep]
    result['hb_matched_beats'] = float(len(centres))
    if len(centres) < 3:
        return result, waveform, np.full(len(TIMES), np.nan)
    good = finite & (x.std(axis=1) >= .1) & (x.std(axis=1) <= 80) & (np.ptp(x, axis=1) <= 250)
    if good.sum() < 2:
        return result, waveform, np.full(len(TIMES), np.nan)
    x -= np.median(x[good], axis=0)
    x = sosfiltfilt(butter(3, (1, 30), fs=FS, btype='bandpass', output='sos'), x, axis=1)
    c = sosfiltfilt(butter(3, (1, 35), fs=FS, btype='bandpass', output='sos'), c)
    cleaned = regress_cardiac_field(x, c)
    offsets = np.arange(-50, 126)
    baseline = (TIMES >= -.2) & (TIMES < -.05)
    ecg_epochs = c[centres[:, None] + offsets]
    ecg_epochs -= ecg_epochs[:, baseline].mean(axis=1, keepdims=True)
    ecg_waveform = np.median(ecg_epochs, axis=0)
    for w, (low, high) in enumerate(WINDOWS):
        result[f'hb_ecg_w{w}'] = float(ecg_waveform[(TIMES >= low) & (TIMES < high)].mean())
    qrs = ecg_waveform[(TIMES >= -.04) & (TIMES <= .04)]
    result['hb_ecg_qrs_min'], result['hb_ecg_qrs_max'] = float(qrs.min()), float(qrs.max())
    raw_epochs = x[:, centres[:, None] + offsets]
    clean_epochs = cleaned[:, centres[:, None] + offsets]
    shift_epochs = cleaned[:, shifted[:, None] + offsets]
    for r, region in enumerate(REGIONS):
        selected = np.array([name in region for name in names]) & good
        result[f'hb_good_channels_r{r}'] = float(selected.sum())
        if selected.sum() < 2:
            continue
        raw, clean, shifted_eeg = [epochs[selected].copy() for epochs in [raw_epochs, clean_epochs, shift_epochs]]
        # Paired epoch rejection keeps control/candidate availability identical.
        valid = (np.ptp(raw, axis=2) <= 150) & (np.ptp(clean, axis=2) <= 150) & (np.ptp(shifted_eeg, axis=2) <= 150)
        usable = valid.sum(axis=1) >= 3
        if usable.sum() < 2:
            continue
        for k, epochs in enumerate([raw, clean, shifted_eeg]):
            epochs -= epochs[:, :, baseline].mean(axis=2, keepdims=True)
            channel_mean = np.stack([channel[mask].mean(axis=0) for channel, mask in zip(epochs[usable], valid[usable])])
            waveform[k, r] = np.median(channel_mean, axis=0)
        for w, (low, high) in enumerate(WINDOWS):
            mask = (TIMES >= low) & (TIMES < high)
            values = waveform[:, r, mask].mean(axis=1)
            for kind, value in zip(['raw', 'clean', 'shift'], values):
                result[f'hb_{kind}_r{r}_w{w}'] = float(value)
            result[f'hb_difference_r{r}_w{w}'] = float(values[1] - values[2])
    return result, waveform, ecg_waveform
