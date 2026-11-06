"""Sequential ten-label Bayes MSE design for a finite Gaussian noise mixture."""
import hashlib
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp

import crossed_calibration_policy as static

NODES = 64


def hashes():
    return {**static.hashes(), 'adaptive_calibration_policy.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def initialize(prior):
    temperatures, weights = static.original.noise_prior(prior['reference'])
    covariance = np.asarray(prior['covariance'], dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1] or not np.isfinite(covariance).all():
        raise ValueError('Finite square latent covariance required')
    if not np.allclose(covariance, covariance.T) or np.linalg.eigvalsh(covariance).min() < -1e-10:
        raise ValueError('Symmetric positive semidefinite latent covariance required')
    return {'temperatures': temperatures.copy(), 'log_weights': np.log(weights),
        'means': np.zeros((len(temperatures), len(covariance))),
        'covariances': np.repeat(covariance[None, :, :], len(temperatures), axis=0)}


def observation(state, row, profile):
    row = np.asarray(row, dtype=float)
    if row.shape != (state['means'].shape[1],) or not np.isfinite(row).all():
        raise ValueError('Finite matching observation design required')
    if not np.isfinite(profile) or profile <= 0:
        raise ValueError('Positive finite observation-noise profile required')
    cross = np.einsum('tij,j->ti', state['covariances'], row)
    variance = cross @ row + state['temperatures'] * profile
    mean = state['means'] @ row
    assert np.all(variance > 0) and np.isfinite(variance).all()
    return mean, variance, cross


def update(state, row, residual, profile):
    if not np.isfinite(residual):
        raise ValueError('Finite revealed residual required')
    mean, variance, cross = observation(state, row, profile)
    innovation = residual - mean
    logs = state['log_weights'] - .5 * (np.log(2 * np.pi * variance) + innovation ** 2 / variance)
    means = state['means'] + cross * (innovation / variance)[:, None]
    covariances = state['covariances'] - np.einsum('ti,tj->tij', cross, cross) / variance[:, None, None]
    covariances = (covariances + covariances.transpose(0, 2, 1)) / 2
    return {'temperatures': state['temperatures'].copy(), 'log_weights': logs - logsumexp(logs),
        'means': means, 'covariances': covariances}


def expected_mse_gain(state, row, queries, profile, nodes=NODES):
    """Expected variance of the updated query mean, integrated over the next rating.

    This is model-based squared-error risk for an unbounded Gaussian mixture,
    not exact MAE risk for the clipped mixture-median production predictor.
    """
    queries = np.asarray(queries, dtype=float)
    if queries.ndim != 2 or len(queries) == 0 or queries.shape[1] != state['means'].shape[1] or not np.isfinite(queries).all():
        raise ValueError('Nonempty finite matching query design required')
    mean, variance, cross = observation(state, row, profile)
    weights = np.exp(state['log_weights'])
    current = state['means'] @ queries.T
    average = weights @ current
    slope = cross @ queries.T / variance[:, None]
    offset = current - slope * mean[:, None]
    abscissa, mass = hermgauss(nodes)
    fantasy = (mean[:, None] + np.sqrt(2 * variance[:, None]) * abscissa).ravel()
    probability_mass = (weights[:, None] * mass[None, :] / np.sqrt(np.pi)).ravel()
    logs = state['log_weights'][None, :] - .5 * (np.log(2 * np.pi * variance)[None, :]
        + (fantasy[:, None] - mean[None, :]) ** 2 / variance[None, :])
    responsibility = np.exp(logs - logsumexp(logs, axis=1)[:, None])
    predicted = responsibility @ offset + fantasy[:, None] * (responsibility @ slope)
    gain = float(probability_mass @ ((predicted - average[None, :]) ** 2).mean(axis=1))
    assert np.isfinite(gain) and gain >= 0
    return gain


def select(metadata, prior, raw_mean, allowed, query, reveal, nodes=NODES):
    """The reveal callback is the only route to a held-person rating."""
    allowed, query = np.asarray(allowed, dtype=int), np.asarray(query, dtype=int)
    if allowed.ndim != 1 or query.ndim != 1 or len(query) == 0 or len(allowed) < 10:
        raise ValueError('Nonempty fixed queries and ten-label candidate pool required')
    if min(allowed.min(), query.min()) < 0 or max(allowed.max(), query.max()) >= len(metadata):
        raise ValueError('Position outside metadata batch')
    raw_mean = np.asarray(raw_mean, dtype=float)
    if raw_mean.shape != (len(metadata),) or not np.isfinite(raw_mean).all():
        raise ValueError('Finite outcome-blind semantic/reference mean required')
    video = static.original.original.video_keys(metadata.video)
    if len(set(video[allowed])) < 10 or set(video[allowed]) & set(video[query]):
        raise ValueError('Ten distinct calibration videos must be disjoint from queries')
    state = initialize(prior)
    design = static.model.design(prior, metadata)
    profile = static.model.profile_values(prior['reference'], metadata)
    selected, trace = [], []
    for step in range(10):
        available = allowed[~np.isin(video[allowed], video[selected])]
        utility = [expected_mse_gain(state, design[index], design[query], profile[index], nodes) for index in available]
        index = int(available[int(np.argmax(utility))])
        # Select first, then reveal exactly one original arousal value.
        rating = float(reveal(index))
        if not np.isfinite(rating) or not 1 <= rating <= 9:
            raise ValueError('Revealed original arousal must be finite and in 1..9')
        state = update(state, design[index], rating - raw_mean[index], profile[index])
        selected.append(index)
        trace.append({'step': step + 1, 'selected_position': index, 'expected_mse_gain': float(max(utility)),
            'posterior_noise_mean': float(np.exp(state['log_weights']) @ state['temperatures']),
            'posterior_sha256': static.model.old.array_sha(np.r_[state['means'].ravel(), state['covariances'].ravel(), state['log_weights']])})
    return np.asarray(selected), trace
