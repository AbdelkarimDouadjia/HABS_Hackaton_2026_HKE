"""Ten-label risk design using the joint intended/default personal covariance."""
import hashlib
from pathlib import Path

import numpy as np

import crossed_response_prior as model
import matched_calibration_policy as original


def hashes():
    return {**model.hashes(), **original.hashes(),
        'crossed_calibration_policy.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def select(metadata, prior, allowed, query, criterion):
    allowed, query = np.asarray(allowed, dtype=int), np.asarray(query, dtype=int)
    if allowed.ndim != 1 or query.ndim != 1 or len(query) == 0 or len(allowed) < 10:
        raise ValueError('Nonempty fixed queries and ten-label candidate pool required')
    if min(allowed.min(), query.min()) < 0 or max(allowed.max(), query.max()) >= len(metadata):
        raise ValueError('Position outside metadata batch')
    video = original.original.video_keys(metadata.video)
    if len(set(video[allowed])) < 10 or set(video[allowed]) & set(video[query]):
        raise ValueError('Ten distinct available video identities must be disjoint from queries')
    design = model.design(prior, metadata)
    covariance = np.asarray(prior['covariance'], dtype=float)
    if covariance.shape != (design.shape[1], design.shape[1]) or not np.isfinite(covariance).all():
        raise ValueError('Finite matching covariance required')
    if not np.allclose(covariance, covariance.T) or np.linalg.eigvalsh(covariance).min() < -1e-10:
        raise ValueError('Positive semidefinite symmetric covariance required')
    reference = prior['reference']
    profile = model.profile_values(reference, metadata)
    temperatures, weights = original.noise_prior(reference)
    states = np.repeat(covariance[None, :, :], len(temperatures), axis=0)
    permitted = np.zeros(len(metadata), dtype=bool)
    permitted[allowed] = True
    chosen = []
    for _ in range(10):
        utility = original.gains(states, design, design[query], temperatures, weights,
            profile, profile[query], criterion)
        utility[~permitted | np.isin(video, video[chosen])] = -np.inf
        index = int(np.argmax(utility))
        if not np.isfinite(utility[index]):
            raise ValueError('Calibration pool exhausted')
        chosen.append(index)
        states = np.stack([original.original.posterior_update(c, design[index], t * profile[index])
            for c, t in zip(states, temperatures)])
    return np.asarray(chosen)
