"""Offline ten-label allocation from category/video metadata, never held ratings."""
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

BUDGET = 10


def video_keys(values):
    return pd.Series(values).map(lambda v: Path(str(v).replace('\\', '/')).name.casefold()).to_numpy()


def posterior_update(covariance, row, noise):
    covariance, row = np.asarray(covariance, dtype=float), np.asarray(row, dtype=float)
    if covariance.shape != (len(row), len(row)) or not np.isfinite(covariance).all() or not np.isfinite(row).all():
        raise ValueError('Finite compatible covariance and design required')
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError('Positive observation variance required')
    cross = covariance @ row
    denominator = noise + row @ cross
    if denominator <= 0:
        raise ValueError('Invalid posterior variance')
    result = covariance - np.outer(cross, cross) / denominator
    return (result + result.T) / 2


def select(metadata, prior, budget=BUDGET):
    """Return positions in the supplied chronological batch; no outcomes accessed.

    A-optimal is a greedy, training-prior variance proxy, not an optimum-MAE
    guarantee. Its fixed target weighting is the whole unlabeled session.
    """
    if budget != BUDGET or len(metadata) <= budget:
        raise ValueError('Ten-label allocation requires more than ten trials')
    video = video_keys(metadata.video)
    if len(np.unique(video)) < budget:
        raise ValueError('Fewer than ten distinct available videos')
    categories = metadata.intended_emotion.fillna('__missing__').astype(str).to_numpy()
    design = np.column_stack([categories == category for category in prior['levels']]).astype(float)
    covariance = np.asarray(prior['covariance'], dtype=float).copy()
    noise = float(prior['population_noise'])
    if not np.isfinite(covariance).all() or not np.allclose(covariance, covariance.T) or np.linalg.eigvalsh(covariance).min() <= 0:
        raise ValueError('A positive-definite category prior is required')
    if not np.isfinite(noise) or noise <= 0:
        raise ValueError('A positive training-estimated variance is required')
    weight = design.T @ design / len(metadata)
    coverage, optimal = [], []
    counts, population = Counter(), Counter(categories)
    for _ in range(budget):
        used = set(video[coverage])
        available = [i for i in range(len(metadata)) if video[i] not in used]
        index = min(available, key=lambda i: (counts[categories[i]], -population[categories[i]], i))
        coverage.append(index)
        counts[categories[index]] += 1
    for _ in range(budget):
        cross = design @ covariance
        denominator = noise + np.einsum('ni,ni->n', design, cross)
        gain = np.einsum('ni,ij,nj->n', cross, weight, cross) / denominator
        gain[np.isin(video, video[optimal])] = -np.inf
        index = int(np.argmax(gain))
        if not np.isfinite(gain[index]):
            raise ValueError('No available allocation candidate')
        optimal.append(index)
        covariance = posterior_update(covariance, design[index], noise)
    return {'chronological': np.arange(budget), 'coverage': np.asarray(coverage), 'a_optimal': np.asarray(optimal)}


def common_query(metadata, allocations):
    video = video_keys(metadata.video)
    selected = np.concatenate(list(allocations.values()))
    if any(len(a) != BUDGET or len(np.unique(a)) != BUDGET for a in allocations.values()):
        raise ValueError('Every policy must use exactly ten distinct trial positions')
    if selected.min() < 0 or selected.max() >= len(metadata):
        raise ValueError('Calibration position outside batch')
    result = np.flatnonzero(~np.isin(video, video[selected]))
    if len(result) == 0:
        raise ValueError('No common video-disjoint queries remain')
    return result


def ordered(metadata, selected):
    """Selected calibration first, then chronological remainder, with original keys."""
    remainder = np.flatnonzero(~np.isin(np.arange(len(metadata)), selected))
    positions = np.r_[selected, remainder]
    return metadata.iloc[positions].reset_index(drop=True), positions
