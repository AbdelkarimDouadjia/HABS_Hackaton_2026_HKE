"""Measured-window EDA changes and a fixed Bateman nonnegative ridge decomposition.

Motivated by Greco et al. doi:10.1109/TBME.2015.2474131; this short-window
linear-tonic/NNLS approximation is not the published cvxEDA algorithm.
"""
from fractions import Fraction
import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import nnls
from scipy.signal import butter, resample_poly, sosfiltfilt
from clean_signals import conductance, CALIBRATION_V

PRE = ['scr_pre_level', 'scr_pre_std', 'scr_pre_slope']
RELATIVE = ['scr_relative_mean', 'scr_relative_max', 'scr_relative_area', 'scr_relative_late',
    'scr_relative_slope', 'scr_relative_positive_area', 'scr_relative_noise']
PHASIC = ['scr_phasic_mean', 'scr_phasic_peak', 'scr_phasic_area', 'scr_driver_area',
    'scr_driver_peak', 'scr_driver_late', 'scr_driver_latency', 'scr_tonic_slope', 'scr_fit_error']
FEATURES = PRE + RELATIVE + PHASIC
QUALITY = ['scr_quality', 'scr_baseline_quality']


def decompose(signal, fs=5):
    y = np.asarray(signal, dtype=float)
    assert y.ndim == 1 and len(y) >= 30 and np.isfinite(y).all()
    t = np.arange(len(y)) / fs
    tonic_design = np.column_stack([np.ones(len(y)), t - t.mean()])
    q, _ = np.linalg.qr(tonic_design, mode='reduced')
    kernel = np.exp(-t / 2.) - np.exp(-t / .7)
    kernel /= kernel.max()
    h = toeplitz(kernel, np.r_[kernel[0], np.zeros(len(y) - 1)])
    projected = h - q @ (q.T @ h)
    residual = y - q @ (q.T @ y)
    # Fixed ridge penalty stabilizes short, overlapping responses without using ratings.
    driver, _ = nnls(np.vstack([projected, np.sqrt(.1) * np.eye(len(y))]), np.r_[residual, np.zeros(len(y))])
    phasic = h @ driver
    tonic = tonic_design @ np.linalg.lstsq(tonic_design, y - phasic, rcond=None)[0]
    return phasic, driver, tonic


def features(signal_uv, fs, start, duration):
    values = {c: np.nan for c in FEATURES}
    values.update(dict.fromkeys(QUALITY, 0.))
    first = round(start * fs)
    stop = first + round(duration * fs)
    if duration < 6 or first < 0 or stop > len(signal_uv):
        return values
    video = np.asarray(signal_uv[first:stop], dtype=float)
    valid = np.isfinite(video) & (video / 1e6 >= CALIBRATION_V[0]) & (video / 1e6 <= CALIBRATION_V[-1])
    if not valid.all() or np.mean(np.diff(video) == 0) > .5 or np.ptp(conductance(video)) < 1e-6:
        return values
    ratio = Fraction(5 / fs).limit_denominator(10000)
    y = resample_poly(conductance(video), ratio.numerator, ratio.denominator, padtype='line')[:round(duration * 5)]
    y = sosfiltfilt(butter(2, 1., fs=5, output='sos'), y)
    t = np.arange(len(y)) / 5
    response = (t >= 1) & (t < duration - .5)
    pre_first = first - round(2 * fs)
    if pre_first >= 0:
        pre = np.asarray(signal_uv[pre_first:first], dtype=float)
        good = np.isfinite(pre) & (pre / 1e6 >= CALIBRATION_V[0]) & (pre / 1e6 <= CALIBRATION_V[-1])
        if good.all():
            baseline = conductance(pre)
            baseline_level = float(np.median(baseline))
            previous = [baseline_level, float(np.std(baseline)), float(np.polyfit(np.arange(len(pre)) / fs, baseline, 1)[0])]
            delta = y - baseline_level
            early = response & (t < 4)
            late = response & (t >= 4)
            relative = [delta[response].mean(), delta[response].max(), np.trapezoid(delta[response], t[response]),
                delta[late].mean() - delta[early].mean(), np.polyfit(t[response], y[response], 1)[0],
                np.trapezoid(np.maximum(delta[response], 0), t[response]), np.median(abs(np.diff(baseline))) * 1.4826]
            values.update(zip(PRE, previous))
            values.update(zip(RELATIVE, relative))
            values['scr_baseline_quality'] = 1.
    phasic, driver, tonic = decompose(y)
    p = phasic[response]
    d = driver[response]
    early = response & (t < 4)
    late = response & (t >= 4)
    driver_area = d.sum()
    phasic_values = [p.mean(), p.max(), np.trapezoid(p, t[response]), driver_area, d.max(),
        driver[late].mean() - driver[early].mean(),
        float(np.sum(t[response] * d) / driver_area / duration) if driver_area > 1e-12 else 0.,
        (tonic[-1] - tonic[0]) / (t[-1] - t[0]), np.sqrt(np.mean((y - phasic - tonic) ** 2))]
    values.update(zip(PHASIC, phasic_values))
    values['scr_quality'] = 1.
    for c in FEATURES:
        values[c] = float(np.sign(values[c]) * np.log1p(abs(values[c])))
    return values
