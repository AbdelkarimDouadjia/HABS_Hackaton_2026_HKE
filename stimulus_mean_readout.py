"""Fold-local pixel-content Ridge means and matching nested personal priors."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

import cbramod_readout as previous

personal = previous.personal
key_sha, video_keys = previous.key_sha, previous.video_keys
STYLES = previous.STYLES
MEANS = {'semantic': None, 'quality': None,
    **{f'vision_{base}_{view}_a{alpha:g}': (base, view, alpha)
       for base in ['pixels', 'context'] for view in ['mean', 'sequence'] for alpha in [.1, 1., 10.]}}


def content_ridge(features, train_rows, valid_rows, targets, people, alphas):
    """Exact trial-weighted Ridge; compress repeated embeddings only after exclusions.

    The compression changes no prediction: a clip's weighted target and total
    weight are sufficient for quadratic loss on identical fixed feature rows.
    Clip indices only locate pixel embeddings; there are no identity covariates.
    """
    features = np.asarray(features, dtype=float)
    train_rows, valid_rows = np.asarray(train_rows, dtype=int), np.asarray(valid_rows, dtype=int)
    targets, people = np.asarray(targets, dtype=float), np.asarray(people)
    assert targets.ndim == 2 and len(targets) == len(people) == len(train_rows)
    assert np.isfinite(features).all() and np.isfinite(targets).all()
    unique, inverse = np.unique(train_rows, return_inverse=True)
    x, z = features[unique].copy(), features[valid_rows].copy()
    # Preserve ordinary training-trial centering exactly, before person weighting.
    center = features[train_rows].mean(axis=0)
    x -= center; z -= center
    sx, sz = np.linalg.norm(x, axis=1), np.linalg.norm(z, axis=1)
    x /= np.maximum(sx, 1e-10)[:, None]
    z /= np.maximum(sz, 1e-10)[:, None]
    x[sx <= 1e-10] = 0.; z[sz <= 1e-10] = 0.
    _, person_index, count = np.unique(people, return_inverse=True, return_counts=True)
    weight = 1 / count[person_index]
    weight /= weight.mean()
    group_weight = np.bincount(inverse, weights=weight, minlength=len(unique))
    group_target = np.zeros((len(unique), targets.shape[1]))
    np.add.at(group_target, inverse, targets * weight[:, None])
    group_target /= group_weight[:, None]
    scale = np.sqrt(group_weight)
    kernel, cross = x @ x.T, z @ x.T
    result = {}
    for alpha in alphas:
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('Positive finite Ridge alpha required')
        system = kernel * np.outer(scale, scale) + alpha * np.eye(len(unique))
        coefficient = scale[:, None] * cho_solve(cho_factor(system, lower=True), group_target * scale[:, None])
        result[alpha] = ((kernel @ coefficient)[inverse], cross @ coefficient)
    return result


def fit_means(train, hidden, arrays):
    people = train.participant_id.to_numpy()
    tx, vx = train.feature_row.to_numpy(dtype=int), hidden.feature_row.to_numpy(dtype=int)
    sem_train = personal.semantic_prediction(train, train, 'combined')
    sem_valid = personal.semantic_prediction(train, hidden, 'combined')
    target = train.rating_arousal.to_numpy(dtype=float)
    q_train, q_valid = previous.ridge_predictions(arrays['quality'][tx], arrays['quality'][vx], target - sem_train, people)
    raw = {'semantic': sem_valid, 'quality': sem_valid + q_valid}
    availability = {name: np.ones(len(hidden), dtype=bool) for name in raw}
    point = float(np.median(target))
    residual = np.c_[target - point, target - sem_train - q_train]
    train_rows = train.visual_row.to_numpy(dtype=int)
    valid_rows = hidden.visual_row.to_numpy(dtype=int)
    for view in ['mean', 'sequence']:
        values = content_ridge(arrays[view], train_rows, valid_rows, residual, people, [.1, 1., 10.])
        for alpha, (_, prediction) in values.items():
            for k, base in enumerate(['pixels', 'context']):
                name = f'vision_{base}_{view}_a{alpha:g}'
                raw[name] = (point if base == 'pixels' else raw['quality']) + prediction[:, k]
                availability[name] = np.ones(len(hidden), dtype=bool)
    assert set(raw) == set(MEANS) and all(np.isfinite(value).all() for value in raw.values())
    return raw, availability


def crossfit_residuals(train, arrays):
    residuals = {name: np.full(len(train), np.nan) for name in MEANS}
    records = []
    for pid in sorted(train.participant_id.unique()):
        positions = np.flatnonzero(train.participant_id.to_numpy() == pid)
        held = train.iloc[positions]
        inner = previous.strict_training(train, held)
        means, _ = fit_means(inner, held.drop(columns='rating_arousal'), arrays)
        for name in MEANS:
            residuals[name][positions] = held.rating_arousal.to_numpy(dtype=float) - means[name]
        records.append({'participant_id': str(pid), 'train_rows': len(inner),
            'train_ids': int(inner.participant_id.nunique()), 'training_keys_sha256': key_sha(inner)})
    assert all(np.isfinite(r).all() for r in residuals.values())
    return residuals, records


def fit_bank(train, hidden, arrays):
    residuals, inner = crossfit_residuals(train, arrays)
    raw, availability = fit_means(train, hidden, arrays)
    bank, diagnostics = {}, {'inner_folds': inner, 'models': {}, 'training_keys_sha256': key_sha(train)}
    for name in MEANS:
        reference = personal.old.fit_prior(train, residuals[name], .1, True)
        joint, _ = personal.fit_prior(train, residuals[name], reference, .1)
        bank[name] = {'raw': raw[name], 'available': availability[name], 'reference': reference, 'joint': joint}
        diagnostics['models'][name] = {'residual_sha256': personal.old.array_sha(residuals[name]),
            'raw_sha256': personal.old.array_sha(raw[name]), 'available_rows': int(availability[name].sum()),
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
    assert len(result) == 56 and all(np.isfinite(v).all() for v in result.values())
    return result
