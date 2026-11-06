"""Metadata-only design using the same personal prior as the prediction model."""
import hashlib
from pathlib import Path

import numpy as np

import calibration_policy as original
import matched_residual_prior as model


def hashes():
    return {**model.hashes(), 'calibration_policy.py': hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest(),
        'matched_calibration_policy.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def noise_prior(prior):
    values = np.log(prior['noise'])
    spread, center = max(float(values.std()), .35), float(values.mean())
    grid = np.linspace(center - 2.5 * spread, center + 2.5 * spread, 21)
    temperature = np.clip(np.exp(grid), .05, 32.)
    weights = np.exp(-.5 * ((grid - center) / spread) ** 2)
    return temperature, weights / weights.sum()


def gains(covariances, design, query_design, temperature, weights, profile, query_profile, criterion):
    """Average Gaussian variance or absolute-error proxy decrease on fixed queries."""
    if criterion not in ['mse', 'mae']:
        raise ValueError('Criterion must be mse or mae')
    cross = np.einsum('tij,nj->tni', covariances, design)
    denominator = np.einsum('ni,tni->tn', design, cross) + temperature[:, None] * profile[None, :]
    before = np.einsum('qi,tij,qj->tq', query_design, covariances, query_design)
    before += temperature[:, None] * query_profile[None, :]
    query_cross = np.einsum('qi,tni->tnq', query_design, cross)
    after = np.maximum(before[:, None, :] - query_cross ** 2 / denominator[:, :, None], 1e-12)
    if criterion == 'mae':
        # For one Gaussian, expected absolute error at its median is proportional to SD.
        reduction = np.sqrt(before[:, None, :]) - np.sqrt(after)
    else:
        reduction = before[:, None, :] - after
    result = np.einsum('t,tnq->n', weights, reduction) / len(query_design)
    assert np.isfinite(result).all() and np.all(result >= -1e-10)
    return np.maximum(result, 0.)


def select(metadata, prior, allowed, query, criterion):
    allowed, query = np.asarray(allowed, dtype=int), np.asarray(query, dtype=int)
    if allowed.ndim != 1 or query.ndim != 1 or len(query) == 0 or len(allowed) < 10:
        raise ValueError('A nonempty fixed query set and ten-label candidate pool required')
    if min(allowed.min(), query.min()) < 0 or max(allowed.max(), query.max()) >= len(metadata):
        raise ValueError('Position outside metadata batch')
    video = original.video_keys(metadata.video)
    if len(set(video[allowed])) < 10 or set(video[allowed]) & set(video[query]):
        raise ValueError('Ten distinct available video identities must be disjoint from queries')
    design = model.hierarchy.category_design(metadata, prior['levels'])
    profiles = metadata.intended_emotion.map(dict(zip(prior['levels'], prior['profile']))).fillna(1.).to_numpy(dtype=float)
    covariance = np.asarray(prior['covariance'], dtype=float)
    if not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min() <= 0 or not np.all(profiles > 0):
        raise ValueError('Positive finite personal prior required')
    temperature, weights = noise_prior(prior)
    states = np.repeat(covariance[None, :, :], len(temperature), axis=0)
    permitted = np.zeros(len(metadata), dtype=bool)
    permitted[allowed] = True
    chosen = []
    for _ in range(10):
        utility = gains(states, design, design[query], temperature, weights, profiles, profiles[query], criterion)
        utility[~permitted | np.isin(video, video[chosen])] = -np.inf
        index = int(np.argmax(utility))
        if not np.isfinite(utility[index]):
            raise ValueError('Calibration pool exhausted')
        chosen.append(index)
        states = np.stack([original.posterior_update(c, design[index], t * profiles[index])
            for c, t in zip(states, temperature)])
    return np.asarray(chosen)
