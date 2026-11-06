"""Training-fold acoustic regression, preserving level, with matched personal priors."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

import cbramod_readout as previous

personal = previous.personal
key_sha, video_keys = previous.key_sha, previous.video_keys
STYLES = previous.STYLES
ALPHAS = [20., 100., 1000.]
MEANS = {'semantic': None, **{f'acoustic_{base}_{view}_a{alpha:g}': (base, view, alpha)
    for base in ['population', 'context'] for view in ['mean', 'sequence'] for alpha in ALPHAS}}


def standardized_ridge(features, train_rows, valid_rows, targets, people, alphas=ALPHAS):
    """Exact weighted trial Ridge, compressing identical clip rows after exclusions."""
    features, targets = np.asarray(features, dtype=float), np.asarray(targets, dtype=float)
    train_rows, valid_rows, people = np.asarray(train_rows, dtype=int), np.asarray(valid_rows, dtype=int), np.asarray(people)
    trial_values = features[train_rows]
    if targets.ndim != 2 or len(targets) != len(people) or len(people) != len(train_rows):
        raise ValueError('Aligned training targets and IDs required')
    if not np.isfinite(trial_values).all() or not np.isfinite(features[valid_rows]).all() or not np.isfinite(targets).all():
        raise ValueError('Selected acoustic training and validation rows must be finite')
    unique, inverse = np.unique(train_rows, return_inverse=True)
    center, scale = trial_values.mean(axis=0), trial_values.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.)
    # Column scaling keeps continuous sound level; row normalization would discard it.
    x, z = (features[unique] - center) / scale, (features[valid_rows] - center) / scale
    _, person_index, count = np.unique(people, return_inverse=True, return_counts=True)
    weight = 1 / count[person_index];weight /= weight.mean()
    group_weight = np.bincount(inverse, weights=weight, minlength=len(unique))
    group_target = np.zeros((len(unique), targets.shape[1]))
    np.add.at(group_target, inverse, targets * weight[:, None])
    group_target /= group_weight[:, None]
    root = np.sqrt(group_weight)
    gram, cross = x @ x.T, z @ x.T
    result = {}
    for alpha in alphas:
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('Positive finite Ridge penalty required')
        system = gram * np.outer(root, root) + alpha * np.eye(len(unique))
        coefficient = root[:, None] * cho_solve(cho_factor(system, lower=True), group_target * root[:, None])
        result[alpha] = ((gram @ coefficient)[inverse], cross @ coefficient)
    return result


def fit_means(train, hidden, arrays):
    people = train.participant_id.to_numpy()
    tx, vx = train.audio_row.to_numpy(dtype=int), hidden.audio_row.to_numpy(dtype=int)
    sem_train = personal.semantic_prediction(train, train, 'combined')
    sem_valid = personal.semantic_prediction(train, hidden, 'combined')
    target = train.rating_arousal.to_numpy(dtype=float)
    point = float(np.median(target))
    residual = np.c_[target - point, target - sem_train]
    a = np.flatnonzero(arrays['available'][tx]);b = np.flatnonzero(arrays['available'][vx])
    sufficient = len(a) >= 30 and train.iloc[a].participant_id.nunique() >= 3
    result = {'semantic': sem_valid}
    availability = {'semantic': np.ones(len(hidden), dtype=bool)}
    for view in ['mean', 'sequence']:
        fitted = standardized_ridge(arrays[view], tx[a], vx[b], residual[a], people[a]) if sufficient and len(b) else None
        for alpha in ALPHAS:
            for k, base in enumerate(['population', 'context']):
                name = f'acoustic_{base}_{view}_a{alpha:g}'
                value, present = sem_valid.copy(), np.zeros(len(hidden), dtype=bool)
                if fitted is not None:
                    value[b] = (point if base == 'population' else sem_valid[b]) + fitted[alpha][1][:, k]
                    present[b] = True
                result[name], availability[name] = value, present
    assert set(result) == set(MEANS) and all(np.isfinite(v).all() for v in result.values())
    return result, availability


def crossfit_residuals(train, arrays):
    residuals = {name: np.full(len(train), np.nan) for name in MEANS}
    records = []
    for pid in sorted(train.participant_id.unique()):
        ix = np.flatnonzero(train.participant_id.to_numpy() == pid)
        held = train.iloc[ix]
        inner = previous.strict_training(train, held)
        raw, _ = fit_means(inner, held.drop(columns='rating_arousal'), arrays)
        for name in MEANS:
            residuals[name][ix] = held.rating_arousal.to_numpy(dtype=float) - raw[name]
        records.append({'participant_id': str(pid), 'train_rows': len(inner),
            'train_ids': int(inner.participant_id.nunique()), 'training_keys_sha256': key_sha(inner)})
    assert all(np.isfinite(v).all() for v in residuals.values())
    return residuals, records


def fit_bank(train, hidden, arrays):
    residuals, inner = crossfit_residuals(train, arrays)
    raw, available = fit_means(train, hidden, arrays)
    bank, diagnostics = {}, {'inner_folds': inner, 'models': {}, 'training_keys_sha256': key_sha(train)}
    for name in MEANS:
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
        if MEANS[name] is not None:
            missing = ~entry['available'][positions][10:]
            for style in STYLES:
                result[name + '__' + style][missing] = result['semantic__' + style][missing]
    assert len(result) == 52 and all(np.isfinite(v).all() for v in result.values())
    return result
