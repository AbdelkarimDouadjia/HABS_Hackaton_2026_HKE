"""Held-ID/video residual readouts for QRS-locked EEG and matched controls."""
import hashlib
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from absolute_loss import ZeroTieAbsoluteError
from cardio_pupil import ECG_COLS
from fast_alignment import normalize
import cohort4_heartbeat_data as data
import heartbeat_features as features
import spectral_readouts as nuisance

ROOT = Path(__file__).resolve().parent
context = nuisance.context
QUALITY = features.QUALITY + nuisance.scalar.GROUPS['metadata']
ECG = features.ECG_COLUMNS + ECG_COLS
GROUPS = {f'heartbeat_{kind}': columns for kind, columns in features.EEG_COLUMNS.items()}
GROUPS.update(heartbeat_fusion=features.EEG_COLUMNS['clean'] + nuisance.scalar.data.FEATURES,
              heartbeat_ecg=ECG, heartbeat_quality=QUALITY)


def hashes():
    return {**data.hashes(), **nuisance.hashes(),
            'heartbeat_readouts.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def predict(train, valid):
    assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
    target, diagnostics = nuisance.crossfit_residuals(train)
    result = context.predict(train, valid)
    base = nuisance.prestimulus_prediction(train, valid)
    np.testing.assert_allclose(np.clip(base, 1, 9), result['zero']['pre_combined_response_b1'], rtol=0, atol=1e-12)
    hierarchy = context.context.distribution.previous.hierarchy
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    known = valid.rating_arousal.iloc[:10].to_numpy()
    mask = hierarchy.style.query_mask(valid, 10)
    for group, core in GROUPS.items():
        quality_only = group == 'heartbeat_quality'
        columns = list(dict.fromkeys(core + ([] if quality_only else ECG) + QUALITY))
        x, z = train[columns].to_numpy(dtype=float), valid[columns].to_numpy(dtype=float)
        if quality_only:
            a, b = np.ones(len(train), dtype=bool), np.ones(len(valid), dtype=bool)
        else:
            # Shared ECG columns must not make absent EEG count as available EEG.
            signal = [name for name in core if name not in QUALITY and name not in nuisance.scalar.QUALITY]
            a = train[signal].notna().any(axis=1).to_numpy()
            b = valid[signal].notna().any(axis=1).to_numpy()
            x = normalize(x, train.participant_id.to_numpy())
            z = normalize(z, valid.participant_id.to_numpy())
        for kind in ['ridge', 'hgb']:
            delta = np.zeros(len(valid))
            if a.sum() >= 30 and train.loc[a, 'participant_id'].nunique() >= 3:
                weights = 1 / train.loc[a, 'participant_id'].map(train.loc[a, 'participant_id'].value_counts()).to_numpy()
                weights /= weights.mean()
                estimator = Ridge(alpha=100, fit_intercept=False) if kind == 'ridge' else HistGradientBoostingRegressor(
                    loss=ZeroTieAbsoluteError(sample_weight=weights), learning_rate=.05, max_iter=150,
                    max_leaf_nodes=7, max_bins=32, min_samples_leaf=40, l2_regularization=10,
                    early_stopping=False, random_state=20261110)
                fitted = make_pipeline(SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True,
                    add_indicator=True), StandardScaler(), estimator)
                name = 'ridge' if kind == 'ridge' else 'histgradientboostingregressor'
                fitted.fit(x[a], target[a], **{name + '__sample_weight': weights})
                delta = fitted.predict(z)
                delta[~b] = 0.
            for blend in [.25, 1.]:
                key = f'{group}_{kind}_b{blend:g}'
                p = base + blend * delta
                result['zero'][key] = np.clip(p, 1, 9)
                half = np.clip(p[10:] + .5 * np.median(known - p[:10]), 1, 9)[mask]
                conditional = np.clip(p[10:] + hierarchy.conditional_adjustment(prior, valid, known - p[:10], True), 1, 9)[mask]
                if not quality_only:
                    half[~b[10:][mask]] = result['ten_ratings']['pre_combined_response_b1_half_offset'][~b[10:][mask]]
                    conditional[~b[10:][mask]] = result['ten_ratings']['pre_combined_response_b1_hierarchical'][~b[10:][mask]]
                result['ten_ratings'][key + '_half_offset'] = half
                result['ten_ratings'][key + '_hierarchical'] = conditional
    return result, {'nuisance_target_sha256': hashlib.sha256(np.ascontiguousarray(target).tobytes()).hexdigest(),
                    'inner_training': diagnostics}
