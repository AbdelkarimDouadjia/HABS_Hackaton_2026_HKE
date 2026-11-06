"""Short-range temporal covariance on top of a semantic-matched personal prior."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

import matched_residual_prior as static


def hashes():
    return {**static.hashes(), 'temporal_calibration.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def kernel(frame, length):
    time = frame.start_s.to_numpy(dtype=float)
    gaps = np.diff(np.unique(time))
    if not np.isfinite(time).all() or len(gaps) == 0 or length <= 0:
        raise ValueError('Finite session timing and a positive fixed length required')
    unit = max(float(np.median(gaps)), 1.)
    return np.exp(-abs(time[:, None] - time[None, :]) / (unit * length))


def components(prior, frame):
    design = static.hierarchy.category_design(frame, prior['levels'])
    covariance = design @ prior['covariance'] @ design.T
    profile = frame.intended_emotion.map(dict(zip(prior['levels'], prior['profile']))).fillna(1.).to_numpy(dtype=float)
    return covariance, profile


def fit(train):
    residual, inner = static.crossfit_residuals(train, 'combined')
    prior = static.fit_prior(train, residual, .1, True)
    centered = residual - static.mean_values(prior, train)
    groups = []
    for pid, noise in zip(sorted(train.participant_id.unique()), prior['noise']):
        take = np.flatnonzero(train.participant_id.eq(pid))
        frame = train.iloc[take]
        covariance, profile = components(prior, frame)
        groups.append((frame, covariance + noise * np.diag(profile), centered[take]))
    amplitudes = {}
    for length in [2., 8.]:
        prepared = [(covariance, kernel(frame, length), values) for frame, covariance, values in groups]

        def objective(amplitude):
            losses = []
            for covariance, temporal, values in prepared:
                matrix = covariance + amplitude * temporal
                sign, logdet = np.linalg.slogdet(matrix)
                assert sign > 0
                losses.append((logdet + values @ np.linalg.solve(matrix, values)) / len(values))
            return float(np.mean(losses))

        optimum = minimize_scalar(objective, bounds=(0., 16.), method='bounded', options={'xatol': 1e-5})
        assert optimum.success and np.isfinite(optimum.fun)
        candidates = [(0., objective(0.)), (float(optimum.x), float(optimum.fun)), (16., objective(16.))]
        amplitude, loss = min(candidates, key=lambda pair: pair[1])
        amplitudes[length] = amplitude
    diagnostic = {'inner_folds': inner, 'residual_sha256': static.array_sha(residual),
        'amplitudes': {str(k): v for k, v in amplitudes.items()},
        'fit': 'Training-only equal-person normalized Gaussian marginal likelihood; fixed temporal lengths2/8 typical trial gaps, amplitude0..16. No held outcomes.'}
    return prior, amplitudes, diagnostic


def condition(prior, frame, residual, covariance):
    if residual.shape != (10,) or not np.isfinite(residual).all():
        raise ValueError('Exactly ten finite calibration residuals required')
    _, profile = components(prior, frame)
    log = np.log(prior['noise'])
    spread, center = max(float(log.std()), .35), float(log.mean())
    grid = np.linspace(center - 2.5 * spread, center + 2.5 * spread, 21)
    variances = np.clip(np.exp(grid), .05, 32.)
    means, deviations, evidence = [], [], []
    cross = covariance[10:, :10]
    for noise, lp in zip(variances, -.5 * ((grid - center) / spread) ** 2):
        matrix = covariance[:10, :10] + noise * np.diag(profile[:10])
        sign, logdet = np.linalg.slogdet(matrix)
        assert sign > 0
        alpha = np.linalg.solve(matrix, residual)
        means.append(cross @ alpha)
        variance = np.diag(covariance)[10:] - np.sum(cross * np.linalg.solve(matrix, cross.T).T, axis=1) + noise * profile[10:]
        deviations.append(np.sqrt(np.maximum(variance, .01)))
        evidence.append(lp - .5 * (logdet + residual @ alpha))
    weights = np.exp(np.asarray(evidence) - max(evidence))
    weights /= weights.sum()
    means, deviations = np.asarray(means), np.asarray(deviations)
    low, high = np.full(len(frame) - 10, -16.), np.full(len(frame) - 10, 16.)
    for _ in range(40):
        middle = (low + high) / 2
        cdf = np.sum(weights[:, None] * ndtr((middle[None, :] - means) / deviations), axis=0)
        low, high = np.where(cdf < .5, middle, low), np.where(cdf >= .5, middle, high)
    return (low + high) / 2


def predict(train, ordered, bank):
    prior, amplitudes = bank
    raw = static.semantic_prediction(train, ordered, 'combined') + static.mean_values(prior, ordered)
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float) - raw[:10]
    covariance, _ = components(prior, ordered)
    predictions = {'static_matched': raw[10:] + condition(prior, ordered, known, covariance)}
    for length, amplitude in amplitudes.items():
        temporal = amplitude * kernel(ordered, length)
        predictions[f'temporal_l{length:g}'] = raw[10:] + condition(prior, ordered, known, covariance + temporal)
        # Equal marginal variance without cross-trial dependence controls noise/shrinkage changes.
        predictions[f'diagonal_l{length:g}'] = raw[10:] + condition(prior, ordered, known, covariance + np.diag(np.diag(temporal)))
    return {name: np.clip(values, 1, 9) for name, values in predictions.items()}


def is_candidate(name):
    return name.split('__')[-1].startswith('temporal_')
