"""Within-person theme-correlated residual variation, fitted on training IDs only."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

import matched_calibration_policy as allocation

model = allocation.model
SHARES = [0., .25, .5, .75]


def hashes():
    return {**allocation.hashes(), 'personal_theme_covariance.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def theme_kernel(frame):
    # Missing themes are separate unknown trials, never one shared "missing" theme.
    theme = frame.pre_theme.astype('string').str.strip().str.lower()
    present = (theme.notna() & theme.ne('')).to_numpy(dtype=bool)
    values = theme.fillna('').to_numpy(dtype=str)
    kernel = (values[:, None] == values[None, :]) & present[:, None] & present[None, :]
    np.fill_diagonal(kernel, True)
    return kernel.astype(float)


def matrices(prior, frame, share):
    if share not in SHARES:
        raise ValueError('Prespecified theme noise share required')
    design = model.hierarchy.category_design(frame, prior['levels'])
    category = design @ prior['covariance'] @ design.T
    profile = frame.intended_emotion.map(dict(zip(prior['levels'], prior['profile']))).fillna(1.).to_numpy(dtype=float)
    root = np.sqrt(profile)
    noise = share * theme_kernel(frame) * np.outer(root, root)
    noise += (1 - share) * np.diag(profile)
    assert np.linalg.eigvalsh(noise).min() > 0
    return category, noise


def fit_share(train, residual, prior):
    residual = np.asarray(residual, dtype=float) - model.mean_values(prior, train)
    if residual.shape != (len(train),) or not np.isfinite(residual).all():
        raise ValueError('Finite aligned training residuals required')
    people = sorted(train.participant_id.unique())
    if len(people) != len(prior['noise']):
        raise ValueError('Training ID/noise ordering must agree')
    scores = {share: 0. for share in SHARES}
    for pid, temperature in zip(people, prior['noise']):
        positions = np.flatnonzero(train.participant_id.to_numpy() == pid)
        frame, y = train.iloc[positions], residual[positions]
        for share in SHARES:
            category, noise = matrices(prior, frame, share)
            covariance = category + temperature * noise
            sign, determinant = np.linalg.slogdet(covariance)
            assert sign > 0
            scores[share] += float((determinant + y @ np.linalg.solve(covariance, y)) / len(y)) / len(people)
    selected = min(SHARES, key=lambda share: scores[share])
    return selected, {'share': selected, 'training_macro_nll_without_constant': {str(k): v for k, v in scores.items()}}


def conditional_adjustment(prior, metadata, residual, share):
    residual = np.asarray(residual, dtype=float)
    if residual.shape != (10,) or not np.isfinite(residual).all():
        raise ValueError('Exactly ten finite calibration residuals required')
    category, noise = matrices(prior, metadata, share)
    temperatures, prior_weights = allocation.noise_prior(prior)
    means, deviations, evidence = [], [], []
    for temperature, weight in zip(temperatures, prior_weights):
        covariance = category + temperature * noise
        a, cross = covariance[:10, :10], covariance[10:, :10]
        sign, logdet = np.linalg.slogdet(a)
        assert sign > 0
        alpha = np.linalg.solve(a, residual)
        means.append(cross @ alpha)
        variance = np.diag(covariance)[10:] - np.sum(cross * np.linalg.solve(a, cross.T).T, axis=1)
        deviations.append(np.sqrt(np.maximum(variance, .01)))
        evidence.append(np.log(weight) - .5 * (logdet + residual @ alpha))
    weights = np.exp(np.asarray(evidence) - max(evidence))
    weights /= weights.sum()
    means, deviations = np.asarray(means), np.asarray(deviations)
    low, high = np.full(len(metadata) - 10, -16.), np.full(len(metadata) - 10, 16.)
    for _ in range(40):
        middle = (low + high) / 2
        cdf = np.sum(weights[:, None] * ndtr((middle[None, :] - means) / deviations), axis=0)
        low, high = np.where(cdf < .5, middle, low), np.where(cdf >= .5, middle, high)
    return (low + high) / 2
