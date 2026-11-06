"""Fold-local spectral features and physiological residuals beyond semantic priors."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from absolute_loss import ZeroTieAbsoluteError
from fast_alignment import normalize
import cohort4_spectral_data as data
import cohort4_prestimulus_study as context
import cohort4_signal_study as scalar
import spectral_features as spectral

ROOT = Path(__file__).resolve().parent
BANDS = [(2, 4), (4, 8), (8, 13), (13, 30), (30, 40)]
BAND_COLUMNS = [f'spec_r{r}_band{b}_{kind}' for r in range(3) for b in range(5) for kind in ['power', 'relative']]
ALPHA_COLUMNS = [f'spec_r{r}_{name}' for r in range(3) for name in spectral.ALPHA_FEATURES]
APERIODIC = [f'spec_r{r}_{name}' for r in range(3) for name in ['offset', 'exponent', 'high_slope']]
PERIODIC = [c for c in data.PARAMETER_COLUMNS if c not in APERIODIC] + [f'spec_r{r}_n_peaks' for r in range(3)]
QUALITY = [c for c in data.FIT_COLUMNS if not c.endswith('_n_peaks')] + data.EEG_QUALITY_COLUMNS + scalar.GROUPS['metadata']
FIXED = APERIODIC + PERIODIC + [c for c in ALPHA_COLUMNS if '_fixed_' in c]
INDIVIDUAL = APERIODIC + PERIODIC + [c for c in ALPHA_COLUMNS if '_individual_' in c]
GROUPS = {'spectral_bands': BAND_COLUMNS, 'spectral_aperiodic': APERIODIC, 'spectral_periodic': PERIODIC,
    'spectral_fixed': FIXED, 'spectral_individual': INDIVIDUAL,
    'spectral_fusion': INDIVIDUAL + scalar.data.FEATURES, 'spectral_quality': QUALITY}


def hashes():
    return {**data.hashes(), 'spectral_readouts.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def band_features(powers):
    output = np.full((len(powers), 3, len(BANDS), 2), np.nan)
    for r in range(3):
        good = np.isfinite(powers[:, r]).all(axis=1) & (powers[:, r] > 0).all(axis=1)
        if not good.any():
            continue
        spectrum = powers[good, r]
        total = np.trapezoid(spectrum, spectral.FREQUENCIES, axis=1)
        for b, (low, high) in enumerate(BANDS):
            keep = (spectral.FREQUENCIES >= low) & (spectral.FREQUENCIES <= high)
            value = np.trapezoid(spectrum[:, keep], spectral.FREQUENCIES[keep], axis=1)
            output[good, r, b, 0] = np.log10(value)
            output[good, r, b, 1] = np.log10(value / total)
    return output.reshape(len(powers), -1)


def feature_frame(frame, powers):
    selected = powers[frame.spectral_index.to_numpy(dtype=int)]
    parameters = frame[data.PARAMETER_COLUMNS].to_numpy(dtype=float).reshape(len(frame), 3, len(spectral.PARAMETERS))
    aligned = np.full((len(frame), 3, len(spectral.ALPHA_FEATURES)), np.nan)
    diagnostics = []
    people = frame.participant_id.to_numpy()
    for person in np.unique(people):
        indices = np.flatnonzero(people == person)
        centres, found = spectral.individual_alpha(selected[indices])
        aligned[indices] = spectral.alpha_features(selected[indices], parameters[indices], centres)
        for r in range(3):
            diagnostics.append({'participant_id': person, 'region': r, 'retained_trials': len(indices),
                'alpha_frequency': float(centres[r]), 'peak_found': bool(found[r])})
    numeric = np.column_stack([band_features(selected), aligned.reshape(len(frame), -1)])
    extra = pd.DataFrame(numeric, columns=BAND_COLUMNS + ALPHA_COLUMNS, index=frame.index)
    return pd.concat([frame.copy(), extra], axis=1), pd.DataFrame(diagnostics)


def prestimulus_prediction(train, valid):
    fields = list(context.FIELDS.values())
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    x = encoder.fit_transform(train[fields].fillna('__missing__').astype(str))
    z = encoder.transform(valid[fields].fillna('__missing__').astype(str))
    residual = train.rating_arousal.to_numpy() - context.context.median_prior(train, train, 'intended_emotion')
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    model = Ridge(alpha=20, fit_intercept=False).fit(x, residual, sample_weight=weights)
    delta = model.predict(z)
    present = valid[fields].notna().any(axis=1).to_numpy() & np.any(z != 0, axis=1)
    delta[~present] = 0
    return context.context.median_prior(train, valid, 'intended_emotion') + delta


def crossfit_residuals(train):
    residual = np.full(len(train), np.nan)
    diagnostics = []
    people = train.participant_id.to_numpy()
    for person in np.unique(people):
        indices = np.flatnonzero(people == person)
        valid = train.iloc[indices]
        inner = context.context.strict_training(train, valid)
        assert set(inner.participant_id).isdisjoint(valid.participant_id) and set(inner.video).isdisjoint(valid.video)
        if len(inner) < 30 or inner.participant_id.nunique() < 3:
            raise ValueError('Insufficient inner ID/video-disjoint data for the nuisance model')
        residual[indices] = valid.rating_arousal.to_numpy() - prestimulus_prediction(inner, valid)
        diagnostics.append({'participant_id': person, 'inner_train_rows': len(inner), 'inner_train_ids': inner.participant_id.nunique()})
    assert np.isfinite(residual).all()
    centered = residual - pd.Series(residual).groupby(people).transform('median').to_numpy()
    return centered, diagnostics


def predict(train, valid, powers):
    assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
    training, train_alpha = feature_frame(train, powers)
    validation, valid_alpha = feature_frame(valid, powers)
    target, inner_diagnostics = crossfit_residuals(train)
    result = context.predict(train, valid)
    base = prestimulus_prediction(train, valid)
    np.testing.assert_allclose(np.clip(base, 1, 9), result['zero']['pre_combined_response_b1'], rtol=0, atol=1e-12)
    hierarchy = context.context.distribution.previous.hierarchy
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    known = valid.rating_arousal.iloc[:10].to_numpy()
    mask = hierarchy.style.query_mask(valid, 10)
    signal_quality = set(QUALITY) | scalar.QUALITY
    for group, columns in GROUPS.items():
        columns = list(dict.fromkeys(columns + QUALITY))
        x = training[columns].to_numpy(dtype=float)
        z = validation[columns].to_numpy(dtype=float)
        if group == 'spectral_quality':
            available_train = np.ones(len(train), dtype=bool)
            available_valid = np.ones(len(valid), dtype=bool)
        else:
            signal = [c for c in columns if c not in signal_quality]
            available_train = np.isfinite(training[signal].to_numpy()).any(axis=1)
            available_valid = np.isfinite(validation[signal].to_numpy()).any(axis=1)
            x = normalize(x, train.participant_id.to_numpy())
            z = normalize(z, valid.participant_id.to_numpy())
        for kind in ['ridge', 'hgb']:
            delta = np.zeros(len(valid))
            if available_train.sum() >= 30 and train.loc[available_train, 'participant_id'].nunique() >= 3:
                weights = 1 / train.loc[available_train, 'participant_id'].map(train.loc[available_train, 'participant_id'].value_counts()).to_numpy()
                weights /= weights.mean()
                estimator = Ridge(alpha=100, fit_intercept=False) if kind == 'ridge' else HistGradientBoostingRegressor(
                    loss=ZeroTieAbsoluteError(sample_weight=weights), learning_rate=.05, max_iter=150, max_leaf_nodes=7,
                    max_bins=32, min_samples_leaf=40, l2_regularization=10, early_stopping=False, random_state=20261110)
                model = make_pipeline(SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True, add_indicator=True), StandardScaler(), estimator)
                name = 'ridge' if kind == 'ridge' else 'histgradientboostingregressor'
                model.fit(x[available_train], target[available_train], **{name + '__sample_weight': weights})
                delta = model.predict(z)
                delta[~available_valid] = 0
            for blend in [.25, 1.]:
                key = f'{group}_{kind}_b{blend:g}'
                p = base + blend * delta
                result['zero'][key] = np.clip(p, 1, 9)
                half = np.clip(p[10:] + .5 * np.median(known - p[:10]), 1, 9)[mask]
                h = np.clip(p[10:] + hierarchy.conditional_adjustment(prior, valid, known - p[:10], True), 1, 9)[mask]
                if group != 'spectral_quality':
                    present = available_valid[10:][mask]
                    half[~present] = result['ten_ratings']['pre_combined_response_b1_half_offset'][~present]
                    h[~present] = result['ten_ratings']['pre_combined_response_b1_hierarchical'][~present]
                result['ten_ratings'][key + '_half_offset'] = half
                result['ten_ratings'][key + '_hierarchical'] = h
    alpha = pd.concat([train_alpha.assign(role='training'), valid_alpha.assign(role='validation')], ignore_index=True)
    payload = {'alpha': alpha, 'nuisance_target_sha256': hashlib.sha256(np.ascontiguousarray(target).tobytes()).hexdigest(),
        'inner_training': inner_diagnostics}
    return result, payload
