"""Pre-task context interactions with physiological values, with matched controls."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from absolute_loss import ZeroTieAbsoluteError
from fast_alignment import normalize
import spectral_readouts as nuisance

context = nuisance.context
scalar = nuisance.scalar
FIELDS = list(context.FIELDS.values()) + ['pre_mismatch']
QUALITY = list(dict.fromkeys(scalar.GROUPS['metadata'] + ['used_duration_s']))
PHYSICAL = [name for name in scalar.data.FEATURES if name not in set(QUALITY) | scalar.QUALITY]
GROUPS = {'eeg_eda': [name for name in PHYSICAL if name in scalar.GROUPS['eeg'] + scalar.GROUPS['eda']],
    'cardio_pupil': [name for name in PHYSICAL if name in scalar.GROUPS['cardio_pupil']], 'fusion': PHYSICAL}
assert all(GROUPS.values())


def hashes():
    return {**nuisance.hashes(), 'conditional_physiology.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def attributes(frame):
    values = frame[list(context.FIELDS.values())].fillna('__missing__').astype(str).copy()
    known = frame[['pre_default', 'pre_expected']].notna().all(axis=1).to_numpy()
    same = values.pre_default.eq(values.pre_expected).to_numpy()
    values['pre_mismatch'] = np.where(known, np.where(same, 'same', 'different'), 'unknown')
    return values


def interaction(values, onehot):
    values = np.where(np.isfinite(values), values, 0.)
    return (values[:, None, :] * onehot[:, :, None]).reshape(len(values), -1)


def fit_ridge(x, z, target, weights, alpha):
    estimator = make_pipeline(SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True),
        StandardScaler(), Ridge(alpha=alpha, fit_intercept=False))
    estimator.fit(x, target, ridge__sample_weight=weights)
    return estimator.predict(z)


def fit_tree(x, z, target, weights, categorical):
    estimator = HistGradientBoostingRegressor(loss=ZeroTieAbsoluteError(sample_weight=weights),
        learning_rate=.05, max_iter=150, max_leaf_nodes=7, max_bins=255, min_samples_leaf=40,
        l2_regularization=10, categorical_features=categorical, early_stopping=False, random_state=20261110)
    estimator.fit(x, target, sample_weight=weights)
    return estimator.predict(z)


def numeric(frame):
    physical = frame[PHYSICAL].to_numpy(dtype=float)
    quality = frame[QUALITY].to_numpy(dtype=float)
    aligned = normalize(physical, frame.participant_id.to_numpy())
    # Every signal-value missingness bit is also available to quality-only controls.
    q = np.c_[np.where(np.isfinite(quality), quality, np.nan), ~np.isfinite(quality), ~np.isfinite(physical)]
    available = {name: np.isfinite(frame[columns].to_numpy(dtype=float)).any(axis=1) for name, columns in GROUPS.items()}
    return aligned, q, available


def raw_predictions(train, valid):
    assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
    target, inner = nuisance.crossfit_residuals(train)
    x, qx, _ = numeric(train)
    z, qz, available = numeric(valid)
    ax, az = attributes(train), attributes(valid)
    onehot = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    ox, oz = onehot.fit_transform(ax), onehot.transform(az)
    ordinal = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan)
    cx, cz = ordinal.fit_transform(ax), ordinal.transform(az)
    assert all(len(levels) <= 255 for levels in ordinal.categories_)
    slices = {}
    offset = 0
    for name, levels in zip(FIELDS, onehot.categories_):
        slices[name] = slice(offset, offset + len(levels))
        offset += len(levels)
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    effects, fallback, availability = {'base_semantic': np.zeros(len(valid))}, {}, {}
    for alpha in [100, 1000]:
        sq = f'semantic_quality_ridge{alpha}'
        designs = {'context': (ox, oz), 'semantic_quality': (np.c_[ox, qx], np.c_[oz, qz]),
            'additive': (np.c_[qx, x], np.c_[qz, z]), 'combined': (np.c_[ox, qx, x], np.c_[oz, qz, z])}
        for kind, (a, b) in designs.items():
            name = f'{kind}_ridge{alpha}'
            effects[name] = fit_ridge(a, b, target, weights, alpha)
            if kind in ['additive', 'combined']:
                fallback[name], availability[name] = sq, available['fusion']
        for kind, field in [('expected', 'pre_expected'), ('default', 'pre_default'), ('mismatch', 'pre_mismatch')]:
            a = np.c_[ox, qx, x, interaction(x, ox[:, slices[field]])]
            b = np.c_[oz, qz, z, interaction(z, oz[:, slices[field]])]
            name = f'interaction_{kind}_ridge{alpha}'
            effects[name] = fit_ridge(a, b, target, weights, alpha)
            fallback[name], availability[name] = sq, available['fusion']
    for kind, (a, b) in {'context': (cx, cz), 'semantic_quality': (np.c_[cx, qx], np.c_[cz, qz])}.items():
        name = kind + '_hgb'
        effects[name] = fit_tree(a, b, target, weights, [True] * len(FIELDS) + [False] * (a.shape[1] - len(FIELDS)))
    for group, columns in GROUPS.items():
        indices = [PHYSICAL.index(name) for name in columns]
        for conditional in [False, True]:
            a, b = np.c_[qx, x[:, indices]], np.c_[qz, z[:, indices]]
            categorical = [False] * a.shape[1]
            if conditional:
                a, b = np.c_[cx, a], np.c_[cz, b]
                categorical = [True] * len(FIELDS) + categorical
            name = ('conditioned_' if conditional else 'additive_') + group + '_hgb'
            effects[name] = fit_tree(a, b, target, weights, categorical)
            fallback[name], availability[name] = 'semantic_quality_hgb', available[group]
    assert len(effects) == 23
    for name, control in fallback.items():
        effects[name][~availability[name]] = effects[control][~availability[name]]
    diagnostics = {'nuisance_target_sha256': hashlib.sha256(np.ascontiguousarray(target).tobytes()).hexdigest(),
        'inner_folds': inner, 'physical_features': len(PHYSICAL), 'quality_and_missingness_features': qx.shape[1],
        'available_validation_rows': {group: int(mask.sum()) for group, mask in available.items()},
        'training_category_counts': {field: len(levels) for field, levels in zip(FIELDS, ordinal.categories_)}}
    return effects, fallback, availability, diagnostics


def calibrate(train, ordered, effects, fallback, availability):
    hierarchy = context.context.distribution.previous.hierarchy
    base = nuisance.prestimulus_prediction(train, ordered)
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if not np.isfinite(known).all():
        raise ValueError('Only ten finite allowed calibration ratings required')
    mask = hierarchy.style.query_mask(ordered, 10)
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    result = {}
    for name, delta in effects.items():
        for blend in ([1.] if name == 'base_semantic' else [.25, 1.]):
            raw = base + blend * delta
            key = f'{name}_b{blend:g}'
            result[key + '_half_offset'] = np.clip(raw[10:] + .5 * np.median(known - raw[:10]), 1, 9)[mask]
            result[key + '_hierarchical'] = np.clip(raw[10:] + hierarchy.conditional_adjustment(prior, ordered, known - raw[:10], True), 1, 9)[mask]
    for name, control in fallback.items():
        present = availability[name][10:][mask]
        for blend in [.25, 1.]:
            for method in ['half_offset', 'hierarchical']:
                result[f'{name}_b{blend:g}_{method}'][~present] = result[f'{control}_b{blend:g}_{method}'][~present]
    assert len(result) == 90
    return result


def predict(train, ordered):
    effects, fallback, available, diagnostics = raw_predictions(train, ordered)
    return calibrate(train, ordered, effects, fallback, available), diagnostics


def is_candidate(name):
    return name.startswith(('interaction_', 'conditioned_'))
