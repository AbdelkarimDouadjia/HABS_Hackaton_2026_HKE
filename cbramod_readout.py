"""Fixed, fold-local EEG means with personal priors matched to each full mean."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import crossed_response_prior as personal
from calibration_policy import video_keys
from fast_alignment import normalize

MEANS = {'semantic': None, 'quality': None,
    'scalar_raw': ('scalar', False), 'scalar_within': ('scalar', True),
    'global_raw': ('global', False), 'global_within': ('global', True),
    'regional_raw': ('regional', False), 'regional_within': ('regional', True)}
STYLES = ['population', 'half', 'intended', 'joint']


def guard_windows(features, quality, safe):
    features, quality = np.asarray(features).copy(), np.asarray(quality).copy()
    safe = np.asarray(safe)
    if safe.dtype != bool or safe.shape != (len(features),) or len(quality) != len(features):
        raise ValueError('An explicit measured-video eligibility bit is required per window')
    features[~safe], quality[~safe] = np.nan, 0.
    return features, quality


def key_sha(frame):
    return hashlib.sha256(frame[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest()


def strict_training(frame, held):
    result = frame.loc[~frame.participant_id.isin(held.participant_id)]
    result = result.loc[~np.isin(video_keys(result.video), video_keys(held.video))].copy()
    assert set(result.participant_id).isdisjoint(held.participant_id)
    assert set(video_keys(result.video)).isdisjoint(video_keys(held.video))
    if len(result) < 30 or result.participant_id.nunique() < 3:
        raise ValueError('At least 30 trials and three training IDs required after both exclusions')
    return result


def ridge_predictions(x, z, target, people, available=None):
    x, z = np.asarray(x, dtype=float), np.asarray(z, dtype=float)
    present = np.ones(len(x), dtype=bool) if available is None else np.asarray(available, dtype=bool)
    if present.sum() < 30 or len(np.unique(people[present])) < 3:
        return np.zeros(len(x)), np.zeros(len(z))
    weights = 1 / pd.Series(people[present]).map(pd.Series(people[present]).value_counts()).to_numpy()
    weights /= weights.mean()
    estimator = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
        StandardScaler(), Ridge(alpha=1000, fit_intercept=False, solver='lsqr', tol=1e-6))
    estimator.fit(x[present], np.asarray(target)[present], ridge__sample_weight=weights)
    prediction = estimator.predict(np.concatenate([x, z]))
    return prediction[:len(x)], prediction[len(x):]


def feature_values(frame, arrays, group, within):
    values = np.asarray(arrays[group][frame.feature_row.to_numpy(dtype=int)], dtype=float)
    return normalize(values, frame.participant_id.to_numpy()) if within else values


def fit_means(train, hidden, arrays):
    """Only train.rating_arousal is read; hidden outcomes are never accessed."""
    people = train.participant_id.to_numpy()
    tx, vx = train.feature_row.to_numpy(dtype=int), hidden.feature_row.to_numpy(dtype=int)
    sem_train = personal.semantic_prediction(train, train, 'combined')
    sem_valid = personal.semantic_prediction(train, hidden, 'combined')
    q_train, q_valid = ridge_predictions(arrays['quality'][tx], arrays['quality'][vx],
        train.rating_arousal.to_numpy(dtype=float) - sem_train, people)
    fitted = {'semantic': sem_train, 'quality': sem_train + q_train}
    predicted = {'semantic': sem_valid, 'quality': sem_valid + q_valid}
    available = {'semantic': np.ones(len(hidden), dtype=bool), 'quality': np.ones(len(hidden), dtype=bool)}
    target = train.rating_arousal.to_numpy(dtype=float) - fitted['quality']
    for name, spec in MEANS.items():
        if spec is None:
            continue
        group, within = spec
        x = feature_values(train, arrays, group, within)
        z = feature_values(hidden, arrays, group, within)
        a, b = np.isfinite(x).any(axis=1), np.isfinite(z).any(axis=1)
        fit, pred = ridge_predictions(x, z, target, people, a)
        fit[~a], pred[~b] = 0., 0.
        fitted[name], predicted[name] = fitted['quality'] + fit, predicted['quality'] + pred
        available[name] = b
    assert set(predicted) == set(MEANS) and all(np.isfinite(v).all() for v in predicted.values())
    return predicted, available


def crossfit_residuals(train, arrays):
    residuals = {name: np.full(len(train), np.nan) for name in MEANS}
    records = []
    for pid in sorted(train.participant_id.unique()):
        positions = np.flatnonzero(train.participant_id.to_numpy() == pid)
        held = train.iloc[positions]
        inner = strict_training(train, held)
        hidden = held.drop(columns='rating_arousal')
        means, _ = fit_means(inner, hidden, arrays)
        for name in MEANS:
            residuals[name][positions] = held.rating_arousal.to_numpy(dtype=float) - means[name]
        records.append({'participant_id': str(pid), 'train_rows': len(inner),
            'train_ids': int(inner.participant_id.nunique()), 'training_keys_sha256': key_sha(inner)})
    assert all(np.isfinite(r).all() for r in residuals.values())
    return residuals, records


def fit_bank(train, hidden, arrays):
    residuals, inner = crossfit_residuals(train, arrays)
    means, availability = fit_means(train, hidden, arrays)
    bank, diagnostics = {}, {'inner_folds': inner, 'models': {}, 'training_keys_sha256': key_sha(train)}
    for name in MEANS:
        residual = residuals[name]
        reference = personal.old.fit_prior(train, residual, .1, True)
        joint, _ = personal.fit_prior(train, residual, reference, .1)
        bank[name] = {'raw': means[name], 'available': availability[name], 'reference': reference, 'joint': joint}
        diagnostics['models'][name] = {'residual_sha256': personal.old.array_sha(residual),
            'raw_sha256': personal.old.array_sha(means[name]), 'available_rows': int(availability[name].sum()),
            'reference_sha256': personal.old.array_sha(np.r_[reference['mean'], reference['covariance'].ravel(), reference['profile'], reference['noise']]),
            'joint_covariance_sha256': personal.old.array_sha(joint['covariance'])}
    return bank, diagnostics


def predictions(ordered, positions, bank):
    """Read exactly own first ten ratings; apply missing-input fallback after calibration."""
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape != (10,) or not np.isfinite(known).all():
        raise ValueError('Exactly ten finite allowed ratings required')
    result = {}
    for name, entry in bank.items():
        raw = entry['raw'][positions]
        reference = entry['reference']
        mean = raw + personal.old.mean_values(reference, ordered)
        residual = known - mean[:10]
        values = {'population': mean[10:], 'half': mean[10:] + .5 * np.median(residual),
            'intended': mean[10:] + personal.old.conditional_adjustment(reference, ordered, residual),
            'joint': personal.predict(ordered, raw, entry['joint'])}
        for style, value in values.items():
            result[name + '__' + style] = np.clip(value, 1, 9)
    for name, entry in bank.items():
        if MEANS[name] is not None:
            missing = ~entry['available'][positions][10:]
            for style in STYLES:
                result[name + '__' + style][missing] = result['quality__' + style][missing]
    assert len(result) == 32 and all(np.isfinite(v).all() for v in result.values())
    return result
