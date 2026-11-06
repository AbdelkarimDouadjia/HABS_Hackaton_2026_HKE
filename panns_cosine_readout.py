"""Bounded centered sound geometry; no per-coordinate variance amplification."""
import numpy as np

import acoustic_mean_readout as reference
from stimulus_mean_readout import content_ridge

personal, previous = reference.personal, reference.previous
key_sha, video_keys, STYLES = reference.key_sha, reference.video_keys, reference.STYLES
ALPHAS = [.1, 1., 10.]
MEANS = {'semantic': None, **{f'audio_cos_{base}_{view}_a{alpha:g}': (base, view, alpha)
    for base in ['population', 'context'] for view in ['embedding', 'tags'] for alpha in ALPHAS}}
LEGACY = {}
for name, spec in reference.MEANS.items():
    if spec is None:
        LEGACY[name] = 'semantic'
    else:
        base, view, alpha = spec
        view = 'embedding' if view == 'mean' else 'tags'
        LEGACY[name] = f'audio_cos_{base}_{view}_a{ALPHAS[reference.ALPHAS.index(alpha)]:g}'
INVERSE = {new: old for old, new in LEGACY.items()}
assert set(INVERSE) == set(MEANS)


def bounded_ridge(features, train_rows, valid_rows, targets, people):
    """Reuse the verified centered/unit-row Ridge on selected finite features only."""
    train_rows, valid_rows = np.asarray(train_rows, dtype=int), np.asarray(valid_rows, dtype=int)
    selected = np.unique(np.r_[train_rows, valid_rows])
    # Unavailable or unrelated feature rows cannot enter a training transform or validity check.
    values = np.asarray(features)[selected]
    return content_ridge(values, np.searchsorted(selected, train_rows),
        np.searchsorted(selected, valid_rows), targets, people, ALPHAS)


def fit_means(train, hidden, arrays):
    sem_train = personal.semantic_prediction(train, train, 'combined')
    sem_valid = personal.semantic_prediction(train, hidden, 'combined')
    target = train.rating_arousal.to_numpy(dtype=float)
    point = float(np.median(target))
    residual = np.c_[target - point, target - sem_train]
    tx, vx = train.audio_row.to_numpy(dtype=int), hidden.audio_row.to_numpy(dtype=int)
    a, b = np.flatnonzero(arrays['available'][tx]), np.flatnonzero(arrays['available'][vx])
    sufficient = len(a) >= 30 and train.iloc[a].participant_id.nunique() >= 3
    raw, available = {'semantic': sem_valid}, {'semantic': np.ones(len(hidden), dtype=bool)}
    for view in ['embedding', 'tags']:
        fitted = bounded_ridge(arrays[view], tx[a], vx[b], residual[a], train.participant_id.to_numpy()[a]) if sufficient and len(b) else None
        for alpha in ALPHAS:
            for k, base in enumerate(['population', 'context']):
                name = f'audio_cos_{base}_{view}_a{alpha:g}'
                value, present = sem_valid.copy(), np.zeros(len(hidden), dtype=bool)
                if fitted is not None:
                    value[b] = (point if base == 'population' else sem_valid[b]) + fitted[alpha][1][:, k]
                    present[b] = True
                raw[name], available[name] = value, present
    assert set(raw) == set(MEANS) and all(np.isfinite(v).all() for v in raw.values())
    return raw, available


def fit_bank(train, hidden, arrays):
    residuals = {name: np.full(len(train), np.nan) for name in MEANS}
    inner = []
    for pid in sorted(train.participant_id.unique()):
        positions = np.flatnonzero(train.participant_id.to_numpy() == pid)
        held = train.iloc[positions]
        fit = previous.strict_training(train, held)
        raw, _ = fit_means(fit, held.drop(columns='rating_arousal'), arrays)
        for name in MEANS:
            residuals[name][positions] = held.rating_arousal.to_numpy(dtype=float) - raw[name]
        inner.append({'participant_id': str(pid), 'train_rows': len(fit),
            'train_ids': int(fit.participant_id.nunique()), 'training_keys_sha256': key_sha(fit)})
    raw, available = fit_means(train, hidden, arrays)
    bank, diagnostic = {}, {'inner_folds': inner, 'models': {}, 'training_keys_sha256': key_sha(train)}
    for name in MEANS:
        assert np.isfinite(residuals[name]).all()
        prior = personal.old.fit_prior(train, residuals[name], .1, True)
        joint, _ = personal.fit_prior(train, residuals[name], prior, .1)
        bank[name] = {'raw': raw[name], 'available': available[name], 'reference': prior, 'joint': joint}
        diagnostic['models'][name] = {'residual_sha256': personal.old.array_sha(residuals[name]),
            'raw_sha256': personal.old.array_sha(raw[name]), 'available_rows': int(available[name].sum()),
            'reference_sha256': personal.old.array_sha(np.r_[prior['mean'], prior['covariance'].ravel(), prior['profile'], prior['noise']]),
            'joint_covariance_sha256': personal.old.array_sha(joint['covariance'])}
    return bank, diagnostic


def predictions(ordered, positions, bank):
    # Only names are adapted: the frozen four-style calibration and fallback arithmetic is unchanged.
    legacy = {INVERSE[name]: value for name, value in bank.items()}
    values = reference.predictions(ordered, positions, legacy)
    return {LEGACY[head.rsplit('__', 1)[0]] + '__' + head.rsplit('__', 1)[1]: value for head, value in values.items()}
