"""Full-token population means with fold-local kernels and matching personal priors."""
import numpy as np

import cbramod_readout as previous
import token_kernel

PERSONAL = previous.personal
personal = PERSONAL
key_sha = previous.key_sha
video_keys = previous.video_keys
MEANS = {'semantic': None, 'quality': None,
    **{f'token_{alignment}_a{alpha:g}': (alignment, alpha)
        for alignment in ['raw', 'within'] for alpha in [.1, 1., 10.]}}
STYLES = previous.STYLES


def fit_means(train, hidden, arrays):
    people = train.participant_id.to_numpy()
    tx, vx = train.feature_row.to_numpy(dtype=int), hidden.feature_row.to_numpy(dtype=int)
    sem_train = PERSONAL.semantic_prediction(train, train, 'combined')
    sem_valid = PERSONAL.semantic_prediction(train, hidden, 'combined')
    q_train, q_valid = previous.ridge_predictions(arrays['quality'][tx], arrays['quality'][vx],
        train.rating_arousal.to_numpy(dtype=float) - sem_train, people)
    result = {'semantic': sem_valid, 'quality': sem_valid + q_valid}
    availability = {name: np.ones(len(hidden), dtype=bool) for name in result}
    target = train.rating_arousal.to_numpy(dtype=float) - sem_train - q_train
    a, b = np.flatnonzero(arrays['available'][tx]), np.flatnonzero(arrays['available'][vx])
    sufficient = len(a) >= 30 and train.iloc[a].participant_id.nunique() >= 3
    for alignment in ['raw', 'within']:
        prepared = None
        if sufficient and len(b):
            prepared = token_kernel.prepare(arrays['gram'], train.gram_row.iloc[a].to_numpy(dtype=int),
                hidden.gram_row.iloc[b].to_numpy(dtype=int), arrays['gram_people'], within=alignment == 'within')
        for alpha in [.1, 1., 10.]:
            name = f'token_{alignment}_a{alpha:g}'
            value = result['quality'].copy()
            available = np.zeros(len(hidden), dtype=bool)
            if prepared is not None:
                _, delta = token_kernel.ridge(*prepared, target[a], people[a], alpha)
                value[b] += delta
                available[b] = True
            result[name], availability[name] = value, available
    assert set(result) == set(MEANS) and all(np.isfinite(v).all() for v in result.values())
    return result, availability


def crossfit_residuals(train, arrays):
    residual = {name: np.full(len(train), np.nan) for name in MEANS}
    records = []
    for pid in sorted(train.participant_id.unique()):
        positions = np.flatnonzero(train.participant_id.to_numpy() == pid)
        held = train.iloc[positions]
        inner = previous.strict_training(train, held)
        values, _ = fit_means(inner, held.drop(columns='rating_arousal'), arrays)
        for name in MEANS:
            residual[name][positions] = held.rating_arousal.to_numpy(dtype=float) - values[name]
        records.append({'participant_id': str(pid), 'train_rows': len(inner),
            'train_ids': int(inner.participant_id.nunique()), 'training_keys_sha256': previous.key_sha(inner)})
    assert all(np.isfinite(r).all() for r in residual.values())
    return residual, records


def fit_bank(train, hidden, arrays):
    residuals, inner = crossfit_residuals(train, arrays)
    raw, availability = fit_means(train, hidden, arrays)
    bank, diagnostics = {}, {'inner_folds': inner, 'models': {}, 'training_keys_sha256': previous.key_sha(train)}
    for name in MEANS:
        reference = PERSONAL.old.fit_prior(train, residuals[name], .1, True)
        joint, _ = PERSONAL.fit_prior(train, residuals[name], reference, .1)
        bank[name] = {'raw': raw[name], 'available': availability[name], 'reference': reference, 'joint': joint}
        diagnostics['models'][name] = {'residual_sha256': PERSONAL.old.array_sha(residuals[name]),
            'raw_sha256': PERSONAL.old.array_sha(raw[name]), 'available_rows': int(availability[name].sum()),
            'reference_sha256': PERSONAL.old.array_sha(np.r_[reference['mean'], reference['covariance'].ravel(), reference['profile'], reference['noise']]),
            'joint_covariance_sha256': PERSONAL.old.array_sha(joint['covariance'])}
    return bank, diagnostics


def predictions(ordered, positions, bank):
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape != (10,) or not np.isfinite(known).all():
        raise ValueError('Exactly ten finite own calibration ratings required')
    result = {}
    for name, entry in bank.items():
        raw = entry['raw'][positions]
        reference = entry['reference']
        mean = raw + PERSONAL.old.mean_values(reference, ordered)
        residual = known - mean[:10]
        values = {'population': mean[10:], 'half': mean[10:] + .5 * np.median(residual),
            'intended': mean[10:] + PERSONAL.old.conditional_adjustment(reference, ordered, residual),
            'joint': PERSONAL.predict(ordered, raw, entry['joint'])}
        for style, value in values.items():
            result[name + '__' + style] = np.clip(value, 1, 9)
    for name, entry in bank.items():
        if MEANS[name] is not None:
            missing = ~entry['available'][positions][10:]
            for style in STYLES:
                result[name + '__' + style][missing] = result['quality__' + style][missing]
    assert len(result) == 32 and all(np.isfinite(v).all() for v in result.values())
    return result
