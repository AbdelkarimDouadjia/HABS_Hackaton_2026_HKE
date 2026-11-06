"""Training-only empirical-Bayes signal covariance for ten-rating personalization."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp, ndtr
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fast_alignment import normalize

STRENGTHS = [0., .25, 1., 4.]


def features(train, valid, train_people, valid_people):
    """Fold-filtered, unlabeled arrays only; no outcome/identity-valued predictors."""
    x = normalize(np.asarray(train, dtype=float), train_people)
    z = normalize(np.asarray(valid, dtype=float), valid_people)
    a, b = np.isfinite(x).any(axis=1), np.isfinite(z).any(axis=1)
    if a.sum() < 30 or len(np.unique(np.asarray(train_people)[a])) < 3:
        return np.zeros((len(x), 1)), np.zeros((len(z), 1)), a, b
    pipeline = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(),
        PCA(n_components=min(8, int(a.sum()) - 1, x.shape[1]), svd_solver='randomized', random_state=20261110))
    pipeline.fit(x[a])
    tx, vz = pipeline.transform(x), pipeline.transform(z)
    tx[~a], vz[~b] = 0., 0.
    return tx, vz, a, b


def width(training, people, available):
    distances = []
    for pid in np.unique(people):
        values = training[(people == pid) & available]
        i, j = np.triu_indices(len(values), 1)
        distances.extend(np.sum((values[i] - values[j]) ** 2, axis=1).tolist())
    positive = np.asarray(distances)
    positive = positive[np.isfinite(positive) & (positive > 1e-8)]
    return float(np.median(positive)) if len(positive) else 1.


def kernel(values, available, kind, scale=1.):
    values, available = np.asarray(values, dtype=float), np.asarray(available, dtype=bool)
    if not np.isfinite(values).all() or values.ndim != 2 or available.shape != (len(values),):
        raise ValueError('Finite aligned latent values and availability required')
    if kind == 'linear':
        norm = np.linalg.norm(values, axis=1)
        vectors = np.divide(values, norm[:, None], out=np.zeros_like(values), where=norm[:, None] > 1e-8)
        result = vectors @ vectors.T
    elif kind == 'rbf':
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Training-only positive kernel width required')
        distance = np.sum((values[:, None] - values[None, :]) ** 2, axis=2)
        result = np.exp(-distance / (2 * scale))
    else:
        raise ValueError(kind)
    result[~available, :], result[:, ~available] = 0., 0.
    return (result + result.T) / 2


def log_evidence(covariance, residual, profile, noise, weights):
    """Gaussian-mixture evidence with the same training-only noise prior as the baseline."""
    covariance, residual, profile = np.asarray(covariance), np.asarray(residual), np.asarray(profile)
    terms = []
    for sigma, probability in zip(noise, weights):
        factor, low = cho_factor(covariance + sigma * np.diag(profile), lower=True)
        logdet = 2 * np.log(np.diag(factor)).sum()
        terms.append(np.log(probability) - .5 * (logdet + residual @ cho_solve((factor, low), residual)))
    return float(logsumexp(terms) - .5 * len(residual) * np.log(2 * np.pi))


def fit_strength(cases):
    """Equal-person mean per-trial evidence; cases contain allowed training outcomes only."""
    if len(cases) < 3:
        raise ValueError('At least three allowed training people required')
    scores = []
    for strength in STRENGTHS:
        scores.append(float(np.mean([log_evidence(case['base'] + strength * case['kernel'], case['residual'],
            case['profile'], case['noise'], case['weights']) / len(case['residual']) for case in cases])))
    assert np.isfinite(scores).all()
    choice = int(np.argmax(scores))
    return STRENGTHS[choice], scores


def adjustment(covariance, residual, profile, noise, weights):
    """Posterior mixture median using exactly ten supplied calibration residuals."""
    covariance, residual, profile = np.asarray(covariance), np.asarray(residual), np.asarray(profile)
    n = len(covariance)
    if residual.shape != (10,) or n <= 10 or profile.shape != (n,) or not np.isfinite(residual).all():
        raise ValueError('Exactly ten finite calibration residuals and aligned covariance required')
    means, deviations, evidence = [], [], []
    cross = covariance[10:, :10]
    for sigma, probability in zip(noise, weights):
        factor, low = cho_factor(covariance[:10, :10] + sigma * np.diag(profile[:10]), lower=True)
        alpha = cho_solve((factor, low), residual)
        means.append(cross @ alpha)
        variance = np.diag(covariance)[10:] - np.sum(cross * cho_solve((factor, low), cross.T).T, axis=1) + sigma * profile[10:]
        deviations.append(np.sqrt(np.maximum(variance, .01)))
        evidence.append(np.log(probability) - .5 * (2 * np.log(np.diag(factor)).sum() + residual @ alpha))
    posterior = np.exp(evidence - logsumexp(evidence))
    means, deviations = np.asarray(means), np.asarray(deviations)
    lo, hi = np.full(n - 10, -16.), np.full(n - 10, 16.)
    for _ in range(40):
        mid = (lo + hi) / 2
        cdf = np.sum(posterior[:, None] * ndtr((mid[None] - means) / deviations), axis=0)
        lo, hi = np.where(cdf < .5, mid, lo), np.where(cdf >= .5, mid, hi)
    return (lo + hi) / 2


def predict(ordered, mean, base_covariance, quality_covariance, signal_covariance,
        quality_strength, signal_strength, profile, noise, weights, reference, available):
    """Reference is the matching calibrated semantic prediction, including missing-default rules."""
    mean, reference = np.asarray(mean), np.asarray(reference)
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape != (10,) or not np.isfinite(known).all():
        raise ValueError('Exactly ten finite allowed ratings required')
    if quality_strength == 0:
        quality = reference.copy()
    else:
        covariance = base_covariance + quality_strength * quality_covariance
        quality = np.clip(mean[10:] + adjustment(covariance, known - mean[:10], profile, noise, weights), 1, 9)
    if signal_strength == 0:
        return quality, quality.copy()
    covariance = base_covariance + quality_strength * quality_covariance + signal_strength * signal_covariance
    result = np.clip(mean[10:] + adjustment(covariance, known - mean[:10], profile, noise, weights), 1, 9)
    missing = ~np.asarray(available, dtype=bool)[10:]
    result[missing] = quality[missing]
    return quality, result
