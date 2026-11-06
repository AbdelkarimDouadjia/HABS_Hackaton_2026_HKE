"""Test pre-video EDA changes and phasic dynamics against matched controls."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort4_scr_data as data
import cohort4_signal_study as scalar
from fast_alignment import normalize

ROOT = Path(__file__).resolve().parent
OUT = data.OUT / 'study'
GROUPS = {'baseline': data.scr.PRE + data.scr.QUALITY,
    'scr_relative': data.scr.RELATIVE + data.scr.QUALITY,
    'scr_phasic': data.scr.PHASIC + data.scr.QUALITY,
    'scr_fusion': data.scr.RELATIVE + data.scr.PHASIC + data.duration.fixed.FEATURES + data.scr.QUALITY,
    'metadata': scalar.GROUPS['metadata'] + data.scr.QUALITY}
QUALITY = scalar.QUALITY | set(data.scr.QUALITY)


def hashes():
    return {**data.hashes(), **scalar.hashes(), 'cohort4_scr_study.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES = hashes()


def adjustments(train, valid):
    context = data.duration.fixed.context
    residual = train.rating_arousal.to_numpy() - context.median_prior(train, train, 'intended_emotion')
    target = residual - pd.Series(residual, index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    deltas, availability = {}, {}
    for group, columns in GROUPS.items():
        x = train[columns].to_numpy(dtype=float)
        z = valid[columns].to_numpy(dtype=float)
        if group == 'metadata':
            a, b = np.ones(len(train), dtype=bool), np.ones(len(valid), dtype=bool)
        else:
            signal = [c for c in columns if c not in QUALITY]
            a = np.isfinite(train[signal].to_numpy()).any(axis=1)
            b = np.isfinite(valid[signal].to_numpy()).any(axis=1)
            x = normalize(x, train.participant_id.to_numpy())
            z = normalize(z, valid.participant_id.to_numpy())
        for kind in ['ridge', 'hgb']:
            name = group + '_' + kind
            availability[name] = b
            if a.sum() < 30 or train.loc[a, 'participant_id'].nunique() < 3:
                deltas[name] = np.zeros(len(valid))
                continue
            weights = 1 / train.loc[a, 'participant_id'].map(train.loc[a, 'participant_id'].value_counts()).to_numpy()
            weights /= weights.mean()
            estimator = scalar.Ridge(alpha=100, fit_intercept=False) if kind == 'ridge' else scalar.HistGradientBoostingRegressor(
                loss='absolute_error', learning_rate=.05, max_iter=150, max_leaf_nodes=7, max_bins=32,
                min_samples_leaf=40, l2_regularization=10, early_stopping=False, random_state=20261109)
            model = scalar.make_pipeline(scalar.SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True, add_indicator=True),
                scalar.StandardScaler(), estimator)
            key = 'ridge' if kind == 'ridge' else 'histgradientboostingregressor'
            model.fit(x[a], target[a], **{key + '__sample_weight': weights})
            p = model.predict(z)
            p[~b] = 0
            deltas[name] = p
    return deltas, availability


def predict(train, valid):
    context = data.duration.fixed.context
    hierarchy = context.distribution.previous.hierarchy
    base = context.median_prior(train, valid, 'intended_emotion')
    known = valid.rating_arousal.iloc[:10].to_numpy()
    mask = hierarchy.style.query_mask(valid, 10)
    cal = context.predict(train, valid)
    zero = {'intended_median': base, 'population_median': np.full(len(valid), float(train.rating_arousal.median()))}
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    deltas, availability = adjustments(train, valid)
    for name, delta in deltas.items():
        present = availability[name][10:][mask]
        for blend in [.25, 1.]:
            key = f'{name}_b{blend:g}'
            p = base + blend * delta
            zero[key] = np.clip(p, 1, 9)
            half = np.clip(p[10:] + .5 * np.median(known - p[:10]), 1, 9)[mask]
            h = np.clip(p[10:] + hierarchy.conditional_adjustment(prior, valid, known - p[:10], True), 1, 9)[mask]
            if not name.startswith('metadata_'):
                half[~present] = cal['offset_0.5'][~present]
                h[~present] = cal['hierarchical_style'][~present]
            cal[key + '_half_offset'] = half
            cal[key + '_hierarchical'] = h
    return {'zero': zero, 'ten_ratings': cal}


def development():
    frame, verified = data.load_data()
    assert hashes() == LOADED_HASHES
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'development_features.csv', index=False)
    config = {'source_hashes': hashes(), 'feature_verification': verified, 'development_ids': 32, 'development_trials': len(frame),
        'sets': GROUPS, 'scope': 'Cohort4 only; same1427 complete primary rows, strict ID/video exclusions, ten chronological arousal ratings',
        'features': 'Three pre-only controls; seven true-prebaseline-relative features; nine video-only phasic/tonic features; original139-feature fusion',
        'decomposition': '5Hz conductance,1Hz lowpass; fixed unit-peak Bateman tau0=2,tau1=.7; linear-tonic projection and nonnegative ridge penalty.1. A short-window approximation, not cvxEDA.',
        'preprocessing': 'Within-ID offline label-free median/IQR alignment; training-only imputation/scaling; exclude unavailable signals from signal fitting',
        'models': 'Unchanged fixed Ridge100 / absolute-error HGB150, participant balancing, blends.25/1 and half-offset/hierarchical calibration',
        'controls': 'Context, pre-only EDA and timing/quality; audit additionally compares strongest verified fixed10/duration scalar models on identical queries',
        'input_boundary': 'Measured video offset minus50ms capped10s; optional preceding2s; first-video prebaseline stays missing; no post-video samples',
        'fallback': 'All primary targets retained; unavailable query groups exactly return corresponding context-only controls',
        'fresh_test_opened': False, 'fresh_gate': {'minimum_absolute_gain': .01, 'minimum_fraction_improved_ids': .6, 'require_descriptive_ci_above_zero': True},
        'large_gain_target_relative': .2}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    records, rows = [], []
    context = data.duration.fixed.context
    for pid in sorted(frame.participant_id.unique()):
        assert hashes() == LOADED_HASHES
        valid = context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = context.strict_training(frame, valid)
        assert train.cohort.eq(4).all()
        query = valid.iloc[10:].loc[context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        for setting, models in predict(train, valid).items():
            table = valid if setting == 'zero' else query
            for name, pred in models.items():
                rows.append({'participant_id': pid, 'setting': setting, 'model': name,
                    'mae': float(np.mean(abs(table.rating_arousal.to_numpy() - pred))), 'train_rows': len(train), 'query_rows': len(table)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('SCR development', pid, flush=True)
    assert hashes() == LOADED_HASHES
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    pd.DataFrame(records).to_csv(OUT / 'development_predictions.csv', index=False)
    summary = scores.groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(8).to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        development()
