"""Label-free regional spectra, periodic/aperiodic fits and fold-local alpha bands."""
from fractions import Fraction
import warnings
import numpy as np
from scipy.signal import resample_poly, welch
from process import REGIONS

FREQUENCIES = np.arange(2., 40.01, .5)
PARAMETERS = ['offset', 'exponent', 'theta_cf', 'theta_power', 'theta_bw',
    'alpha_cf', 'alpha_power', 'alpha_bw', 'beta_cf', 'beta_power', 'beta_bw', 'high_slope']
FIT_QUALITY = ['fit_r2', 'fit_error', 'n_peaks']
ALPHA_FEATURES = ['fixed_alpha_power', 'fixed_alpha_excess', 'individual_alpha_power', 'individual_alpha_excess']


def regional_spectra(signal_uv, names, fs, duration):
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('Positive finite EEG sample rate required')
    missing = np.full((len(REGIONS), len(FREQUENCIES)), np.nan)
    quality = np.zeros(len(REGIONS))
    n = round(duration * fs)
    if duration < 6 or duration > 10 or signal_uv.ndim != 2 or signal_uv.shape[0] != len(names) or signal_uv.shape[1] < n:
        return missing, quality
    x = np.asarray(signal_uv[:, :n], dtype=float).copy()
    finite = np.isfinite(x).all(axis=1)
    x[~finite] = 0.
    x -= np.median(x, axis=1, keepdims=True)
    ratio = Fraction(250 / fs).limit_denominator(10000)
    x = resample_poly(x, ratio.numerator, ratio.denominator, axis=1, padtype='line')[:, :round(duration * 250)]
    starts = range(1, int(np.floor(duration - 2.5)) + 1)
    blocks = np.stack([x[:, s * 250:(s + 2) * 250] for s in starts])
    std = blocks.std(axis=2)
    good = finite[None, :] & (std >= .1) & (std <= 80) & (np.ptp(blocks, axis=2) <= 250)
    reference = np.stack([np.median(block[g], axis=0) if g.sum() >= 2 else np.zeros(500) for block, g in zip(blocks, good)])
    blocks -= reference[:, None, :]
    frequencies, power = welch(blocks, fs=250, nperseg=500, noverlap=0, detrend='constant', axis=2)
    keep = (frequencies >= 2) & (frequencies <= 40)
    np.testing.assert_array_equal(frequencies[keep], FREQUENCIES)
    power = power[:, :, keep]
    names = np.asarray(names)
    for r, region in enumerate(REGIONS):
        selected = np.array([name in region for name in names])
        if selected.sum() < 2:
            continue
        mask = good[:, selected].copy()
        quality[r] = float(mask.mean())
        enough = mask.sum(axis=1) >= 2
        mask[~enough] = False
        if enough.mean() < .5 or mask.sum() < len(blocks):
            continue
        values = power[:, selected, :][mask]
        spectrum = np.median(values, axis=0)
        if np.isfinite(spectrum).all() and (spectrum > 0).all():
            missing[r] = spectrum
    return missing, quality


def parameterize(power):
    values = np.full(len(PARAMETERS), np.nan)
    quality = np.full(len(FIT_QUALITY), np.nan)
    power = np.asarray(power, dtype=float)
    if power.shape != FREQUENCIES.shape or not np.isfinite(power).all() or not (power > 0).all():
        return values, quality
    # Keep the package's import-time warning filter local to this optional experiment.
    with warnings.catch_warnings():
        from fooof import FOOOF
        from fooof.core.errors import DataError, FitError
    model = FOOOF(peak_width_limits=[1, 8], max_n_peaks=4, min_peak_height=.1,
        peak_threshold=2, aperiodic_mode='fixed', verbose=False)
    try:
        model.fit(FREQUENCIES, power, [2, 40])
    except (DataError, FitError):
        return values, quality
    background = np.asarray(model.aperiodic_params_)
    if background.shape != (2,) or not np.isfinite(background).all():
        return values, quality
    values[:2] = background
    peaks = np.asarray(model.peak_params_)
    for start, low, high in [(2, 4, 7), (5, 7, 13), (8, 13, 30)]:
        use = peaks[(peaks[:, 0] >= low) & (peaks[:, 0] < high)] if len(peaks) else np.empty((0, 3))
        if len(use):
            values[start:start + 3] = use[np.argmax(use[:, 1])]
        else:
            values[start + 1] = 0.
    high = FREQUENCIES >= 30
    values[-1] = np.polyfit(np.log10(FREQUENCIES[high]), np.log10(power[high]), 1)[0]
    quality[:] = [model.r_squared_, model.error_, model.n_peaks_]
    return values, quality


def individual_alpha(powers):
    """Pass only this fold's retained, unlabeled rows for the current participant."""
    powers = np.asarray(powers, dtype=float)
    assert powers.ndim == 3 and powers.shape[1:] == (len(REGIONS), len(FREQUENCIES))
    centres = np.full(len(REGIONS), 10.)
    found = np.zeros(len(REGIONS), dtype=bool)
    for r in range(len(REGIONS)):
        good = np.isfinite(powers[:, r]).all(axis=1) & (powers[:, r] > 0).all(axis=1)
        if good.any():
            parameters, _ = parameterize(np.median(powers[good, r], axis=0))
            if np.isfinite(parameters[5]) and 7 <= parameters[5] < 13:
                centres[r] = parameters[5]
                found[r] = True
    return centres, found


def alpha_features(powers, parameters, centres):
    powers = np.asarray(powers, dtype=float)
    parameters = np.asarray(parameters, dtype=float)
    assert powers.ndim == 3 and powers.shape[1:] == (len(REGIONS), len(FREQUENCIES))
    assert parameters.shape == (len(powers), len(REGIONS), len(PARAMETERS))
    assert np.asarray(centres).shape == (len(REGIONS),)
    output = np.full((len(powers), len(REGIONS), len(ALPHA_FEATURES)), np.nan)
    for r, centre in enumerate(centres):
        for i in range(len(powers)):
            spectrum = powers[i, r]
            offset, exponent = parameters[i, r, :2]
            if not np.isfinite(spectrum).all() or not np.isfinite([offset, exponent]).all():
                continue
            background = 10 ** (offset - exponent * np.log10(FREQUENCIES))
            for start, value in [(0, 10.), (2, centre)]:
                keep = (FREQUENCIES >= value - 2) & (FREQUENCIES <= value + 2)
                total = np.trapezoid(spectrum[keep], FREQUENCIES[keep])
                base = np.trapezoid(background[keep], FREQUENCIES[keep])
                excess = np.trapezoid(np.maximum(spectrum[keep] - background[keep], 0), FREQUENCIES[keep])
                output[i, r, start:start + 2] = [np.log10(max(float(total), 1e-20)), np.log1p(excess / max(float(base), 1e-20))]
    return output
