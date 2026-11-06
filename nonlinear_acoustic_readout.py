"""Fold-local nonlinear sound residuals with a separate prior for each full mean."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist
from sklearn.ensemble import HistGradientBoostingRegressor

from absolute_loss import ZeroTieAbsoluteError
import acoustic_mean_readout as old

personal, previous, key_sha, video_keys = old.personal, old.previous, old.key_sha, old.video_keys
STYLES = old.STYLES
BLENDS = [.25, 1.]
SPECS = {**{f'rbf_{view}_a{alpha:g}': ('rbf', view, alpha)
    for view in ['mean', 'dynamics'] for alpha in [1., 20.]},
    'hgb_l1': ('hgb', 'dynamics', 'l1'), 'hgb_l2': ('hgb', 'dynamics', 'l2')}
MEANS = {'semantic': None, 'constant_mean': None, 'constant_median': None,
    **{name + f'_b{blend:g}': (name, blend) for name in SPECS for blend in BLENDS}}


def feature_views(arrays):
    return {'mean': arrays['mean'], 'dynamics': np.c_[arrays['mean'][:, -8:],
        arrays['sequence'].reshape(-1, 5, 136)[:, :, -8:].reshape(-1, 40)]}


def weights(people):
    _, inverse, count = np.unique(people, return_inverse=True, return_counts=True)
    result = 1. / count[inverse]
    return result / result.mean()


def weighted_median(y, weight):
    order = np.argsort(y, kind='stable')
    return float(y[order][np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)])


def nonlinear_residuals(features, tx, vx, y, people):
    """Only selected training rows fit scalers, widths, bins, trees and residual centers."""
    y, people = np.asarray(y, dtype=float), np.asarray(people)
    tx, vx = np.asarray(tx, dtype=int), np.asarray(vx, dtype=int)
    if y.shape != tx.shape or len(people) != len(tx) or not np.isfinite(y).all():
        raise ValueError('Aligned finite training residuals required')
    weight = weights(people)
    center_y = float(np.average(y, weights=weight))
    median_y = weighted_median(y, weight)
    result = {'constant_mean': np.full(len(vx), center_y),
        'constant_median': np.full(len(vx), median_y)}
    unique, inverse = np.unique(tx, return_inverse=True)
    grouped_weight = np.bincount(inverse, weights=weight)
    grouped_y = np.bincount(inverse, weights=weight * (y - center_y)) / grouped_weight
    for view, values in features.items():
        values = np.asarray(values, dtype=float)
        selected = values[tx]
        if not np.isfinite(selected).all() or not np.isfinite(values[vx]).all():
            raise ValueError('Selected sound features must be finite')
        center, scale = selected.mean(axis=0), selected.std(axis=0)
        scale = np.where(scale > 1e-10, scale, 1.)
        x, z = (values[unique] - center) / scale, (values[vx] - center) / scale
        distances = pdist(x, metric='sqeuclidean')
        positive = distances[distances > 1e-12]
        width = float(np.median(positive)) if len(positive) else 1.
        gram = np.exp(-cdist(x, x, 'sqeuclidean') / (2 * width))
        cross = np.exp(-cdist(z, x, 'sqeuclidean') / (2 * width))
        root = np.sqrt(grouped_weight)
        for alpha in [1., 20.]:
            system = gram * np.outer(root, root) + alpha * np.eye(len(unique))
            coef = root * cho_solve(cho_factor(system, lower=True), grouped_y * root)
            result[f'rbf_{view}_a{alpha:g}'] = center_y + cross @ coef
        if view == 'dynamics':
            for loss in ['l1', 'l2']:
                objective = ZeroTieAbsoluteError(sample_weight=weight) if loss == 'l1' else 'squared_error'
                estimator = HistGradientBoostingRegressor(loss=objective, learning_rate=.05,
                    max_iter=80, max_leaf_nodes=7, min_samples_leaf=40, l2_regularization=10.,
                    max_bins=63, early_stopping=False, random_state=20261111)
                estimator.fit(selected, y, sample_weight=weight)
                result['hgb_' + loss] = estimator.predict(values[vx])
    assert set(result) == set(SPECS) | {'constant_mean', 'constant_median'}
    assert all(np.isfinite(value).all() for value in result.values())
    return result


def fit_means(train, hidden, arrays):
    sem_train = personal.semantic_prediction(train, train, 'combined')
    sem_valid = personal.semantic_prediction(train, hidden, 'combined')
    tx, vx = train.audio_row.to_numpy(dtype=int), hidden.audio_row.to_numpy(dtype=int)
    a = np.flatnonzero(arrays['available'][tx]); b = np.flatnonzero(arrays['available'][vx])
    sufficient = len(a) >= 30 and train.iloc[a].participant_id.nunique() >= 3
    fitted = nonlinear_residuals(feature_views(arrays), tx[a], vx[b],
        train.rating_arousal.to_numpy(dtype=float)[a] - sem_train[a],
        train.participant_id.to_numpy()[a]) if sufficient and len(b) else None
    raw = {'semantic': sem_valid}
    available = {'semantic': np.ones(len(hidden), dtype=bool)}
    for name, spec in MEANS.items():
        if name == 'semantic':
            continue
        value, present = sem_valid.copy(), np.zeros(len(hidden), dtype=bool)
        if fitted is not None:
            key, blend = (name, 1.) if spec is None else spec
            value[b] += blend * fitted[key]
            present[b] = True
        raw[name], available[name] = value, present
    return raw, available


def fit_bank(train, hidden, arrays):
    residuals = {name: np.full(len(train), np.nan) for name in MEANS}
    inner = []
    for pid in sorted(train.participant_id.unique()):
        ix = np.flatnonzero(train.participant_id.to_numpy() == pid)
        held = train.iloc[ix]
        fit = previous.strict_training(train, held)
        values, _ = fit_means(fit, held.drop(columns='rating_arousal'), arrays)
        for name in MEANS:
            residuals[name][ix] = held.rating_arousal.to_numpy(dtype=float) - values[name]
        inner.append({'participant_id': str(pid), 'train_rows': len(fit),
            'train_ids': int(fit.participant_id.nunique()), 'training_keys_sha256': key_sha(fit)})
    raw, available = fit_means(train, hidden, arrays)
    bank, diagnostics = {}, {'inner_folds': inner, 'models': {}, 'training_keys_sha256': key_sha(train)}
    for name in MEANS:
        assert np.isfinite(residuals[name]).all()
        reference = personal.old.fit_prior(train, residuals[name], .1, True)
        joint, _ = personal.fit_prior(train, residuals[name], reference, .1)
        bank[name] = {'raw': raw[name], 'available': available[name], 'reference': reference, 'joint': joint}
        diagnostics['models'][name] = {'residual_sha256': personal.old.array_sha(residuals[name]),
            'raw_sha256': personal.old.array_sha(raw[name]), 'available_rows': int(available[name].sum()),
            'reference_sha256': personal.old.array_sha(np.r_[reference['mean'], reference['covariance'].ravel(), reference['profile'], reference['noise']]),
            'joint_covariance_sha256': personal.old.array_sha(joint['covariance'])}
    return bank, diagnostics


def predictions(ordered, positions, bank):
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape != (10,) or not np.isfinite(known).all():
        raise ValueError('Exactly ten finite own calibration ratings required')
    result = {}
    for name, entry in bank.items():
        raw, reference = entry['raw'][positions], entry['reference']
        mean = raw + personal.old.mean_values(reference, ordered)
        residual = known - mean[:10]
        values = {'population': mean[10:], 'half': mean[10:] + .5 * np.median(residual),
            'intended': mean[10:] + personal.old.conditional_adjustment(reference, ordered, residual),
            'joint': personal.predict(ordered, raw, entry['joint'])}
        for style, value in values.items():
            result[name + '__' + style] = np.clip(value, 1, 9)
    for name, entry in bank.items():
        if name != 'semantic':
            missing = ~entry['available'][positions][10:]
            for style in STYLES:
                result[name + '__' + style][missing] = result['semantic__' + style][missing]
    assert len(result) == 60 and all(np.isfinite(v).all() for v in result.values())
    return result
