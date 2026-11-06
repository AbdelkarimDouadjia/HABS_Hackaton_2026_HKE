"""Joint personal intended/default-category response effects on nested residuals."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

import matched_residual_prior as old
from matched_calibration_policy import noise_prior

BASES = {'assignment': ['pre_default', 'pre_expected', 'pre_source'],
    'combined': list(old.context.FIELDS.values()), 'theme': ['pre_theme']}


def hashes():
    root = Path(__file__).resolve().parent
    return {**old.hashes(), **{name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ['crossed_response_prior.py', 'matched_calibration_policy.py', 'calibration_policy.py']}}


def defaults(frame):
    return frame.pre_default.astype('string').str.strip().str.lower().replace('', pd.NA)


def semantic_prediction(train, valid, base):
    if base != 'assignment':
        return old.semantic_prediction(train, valid, base)
    fields = BASES[base]
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    x = encoder.fit_transform(train[fields].fillna('__missing__').astype(str))
    z = encoder.transform(valid[fields].fillna('__missing__').astype(str))
    residual = train.rating_arousal.to_numpy() - old.context.context.median_prior(train, train, 'intended_emotion')
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    estimator = Ridge(alpha=20, fit_intercept=False).fit(x, residual, sample_weight=weights)
    delta = estimator.predict(z)
    present = valid[fields].notna().any(axis=1).to_numpy() & np.any(z != 0, axis=1)
    delta[~present] = 0.
    return old.context.context.median_prior(train, valid, 'intended_emotion') + delta


def crossfit_residuals(train, base):
    if base != 'assignment':
        return old.crossfit_residuals(train, base)
    residual = np.full(len(train), np.nan)
    records = []
    for pid in sorted(train.participant_id.unique()):
        positions = np.flatnonzero(train.participant_id.to_numpy() == pid)
        valid = train.iloc[positions]
        inner = old.context.context.strict_training(train, valid)
        inner = inner.loc[~np.isin(old.video_keys(inner.video), old.video_keys(valid.video))]
        assert set(inner.participant_id).isdisjoint(valid.participant_id)
        assert set(old.video_keys(inner.video)).isdisjoint(old.video_keys(valid.video))
        if len(inner) < 30 or inner.participant_id.nunique() < 3:
            raise ValueError('Insufficient nested held-ID/video-disjoint nuisance data')
        residual[positions] = valid.rating_arousal.to_numpy() - semantic_prediction(inner, valid, base)
        records.append({'participant_id': str(pid), 'inner_train_rows': len(inner),
            'inner_train_ids': int(inner.participant_id.nunique()),
            'inner_training_keys_sha256': hashlib.sha256(inner[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest()})
    assert np.isfinite(residual).all()
    return residual, records


def design(prior, frame):
    intended = old.hierarchy.category_design(frame, prior['reference']['levels'])
    values = defaults(frame)
    extra = np.column_stack([values.eq(level).fillna(False).to_numpy(dtype=bool)
        for level in prior['default_levels']]) if prior['default_levels'] else np.empty((len(frame), 0))
    return np.column_stack([intended, extra]).astype(float)


def profile_values(reference, frame):
    return frame.intended_emotion.map(dict(zip(reference['levels'], reference['profile']))).fillna(1.).to_numpy(dtype=float)


def fit_prior(train, residual, reference, shrink):
    if shrink not in [.1, .5]:
        raise ValueError('Prespecified covariance shrinkage required')
    residual = np.asarray(residual, dtype=float)
    if residual.shape != (len(train),) or not np.isfinite(residual).all():
        raise ValueError('Finite aligned training residuals required')
    people = sorted(train.participant_id.unique())
    if len(people) != len(reference['noise']):
        raise ValueError('Reference must be fitted on these training IDs')
    levels = sorted(defaults(train).dropna().unique())
    prior = {'reference': reference, 'default_levels': levels}
    count, extra = len(reference['levels']), len(levels)
    if extra == 0:
        return {**prior, 'covariance': reference['covariance'].copy()}, {'iterations': 0, 'default_levels': [], 'all_missing_exact_reference': True}
    covariance = np.zeros((count + extra, count + extra))
    covariance[:count, :count] = reference['covariance']
    covariance[count:, count:] = np.eye(extra) * max(float(np.median(np.diag(reference['covariance']))) / 2, .05)
    x = design(prior, train)
    y = residual - old.mean_values(reference, train)
    profile = profile_values(reference, train)
    groups = []
    for pid, sigma in zip(people, reference['noise']):
        positions = np.flatnonzero(train.participant_id.to_numpy() == pid)
        z, weight = x[positions], 1 / (sigma * profile[positions])
        groups.append((z.T @ (weight[:, None] * z), z.T @ (weight * y[positions])))
    trace = []
    for _ in range(40):
        precision = np.linalg.inv(covariance)
        second = []
        for gram, total in groups:
            v = np.linalg.inv(precision + gram)
            mean = v @ total
            second.append(v + np.outer(mean, mean))
        updated = np.mean(second, axis=0)
        updated = (1 - shrink) * updated + shrink * np.diag(np.diag(updated)) + .001 * np.eye(len(covariance))
        change = float(np.max(abs(updated - covariance)))
        covariance = (updated + updated.T) / 2
        trace.append(change)
        if change < 1e-5:
            break
    assert np.linalg.eigvalsh(covariance).min() > 0
    return {**prior, 'covariance': covariance}, {'iterations': len(trace), 'last_change': trace[-1],
        'default_levels': [str(level) for level in levels], 'default_present_training_rows': int(defaults(train).notna().sum()),
        'covariance_sha256': old.array_sha(covariance), 'shrink': shrink}


def conditional_adjustment(prior, metadata, residual):
    residual = np.asarray(residual, dtype=float)
    if residual.shape != (10,) or not np.isfinite(residual).all():
        raise ValueError('Exactly ten finite calibration residuals required')
    x = design(prior, metadata)
    covariance = x @ prior['covariance'] @ x.T
    reference = prior['reference']
    profile = profile_values(reference, metadata)
    temperatures, prior_weights = noise_prior(reference)
    cross = covariance[10:, :10]
    means, deviations, evidence = [], [], []
    for sigma, weight in zip(temperatures, prior_weights):
        a = covariance[:10, :10] + sigma * np.diag(profile[:10])
        sign, logdet = np.linalg.slogdet(a)
        assert sign > 0
        alpha = np.linalg.solve(a, residual)
        means.append(cross @ alpha)
        variance = np.diag(covariance)[10:] - np.sum(cross * np.linalg.solve(a, cross.T).T, axis=1) + sigma * profile[10:]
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


def predict(ordered, raw, prior):
    reference = prior['reference']
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape != (10,) or not np.isfinite(known).all():
        raise ValueError('Exactly ten allowed arousal ratings required')
    mean = np.asarray(raw) + old.mean_values(reference, ordered)
    residual = known - mean[:10]
    baseline = np.clip(mean[10:] + old.conditional_adjustment(reference, ordered, residual), 1, 9)
    available = defaults(ordered).isin(prior['default_levels']).to_numpy()[10:]
    if not available.any():
        return baseline
    candidate = np.clip(mean[10:] + conditional_adjustment(prior, ordered[['intended_emotion', 'pre_default']], residual), 1, 9)
    candidate[~available] = baseline[~available]
    return candidate
