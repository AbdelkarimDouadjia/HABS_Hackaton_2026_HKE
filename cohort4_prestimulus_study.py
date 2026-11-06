"""Pre-stimulus semantic context, without post-video reports or video IDs as inputs."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits
import cohort4_context_study as context

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/prestimulus'
FIELDS = {'default_emotion_label': 'pre_default', 'expected_emotion_label': 'pre_expected',
    'expected_emotion_source': 'pre_source', 'video_theme': 'pre_theme'}
GROUPS = {'assignment': ['pre_default', 'pre_expected', 'pre_source'], 'theme': ['pre_theme'],
    'combined': list(FIELDS.values())}


def hashes():
    return {**context.hashes(), 'cohort4_prestimulus_study.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES = hashes()


def load_data():
    frame, plan = context.load_data()
    keys = ['participant_id', 'day', 'start_marker']
    columns = keys + ['video'] + list(FIELDS)
    labels = pd.read_csv(ROOT / 'sample/labels_train.csv', usecols=columns, na_values=['TESTSUBJECT'])
    labels = labels.loc[labels.participant_id.isin(plan['development_ids']) & labels.day.eq(1)].copy()
    labels = labels.rename(columns={**FIELDS, 'video': 'pre_video_check'})
    frame = frame.merge(labels, on=keys, validate='one_to_one')
    assert len(frame) == 1427 and frame.participant_id.nunique() == 32
    assert frame.video.eq(frame.pre_video_check).all()
    for name in FIELDS.values():
        frame[name] = frame[name].astype('string').str.strip().str.lower().replace('', pd.NA)
    assert set(frame.participant_id).isdisjoint(plan['reserved_test_ids'])
    return frame, plan


def adjustments(train, valid):
    residual = train.rating_arousal.to_numpy() - context.median_prior(train, train, 'intended_emotion')
    centered = residual - pd.Series(residual, index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    result, availability = {}, {}
    for group, fields in GROUPS.items():
        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        x = encoder.fit_transform(train[fields].fillna('__missing__').astype(str))
        z = encoder.transform(valid[fields].fillna('__missing__').astype(str))
        present = valid[fields].notna().any(axis=1).to_numpy() & np.any(z != 0, axis=1)
        for target_name, target in [('state', centered), ('response', residual)]:
            model = Ridge(alpha=20, fit_intercept=False)
            model.fit(x, target, sample_weight=weights)
            delta = model.predict(z)
            delta[~present] = 0
            name = f'pre_{group}_{target_name}'
            result[name] = delta
            availability[name] = present
    return result, availability


def predict(train, valid):
    hierarchy = context.distribution.previous.hierarchy
    base = context.median_prior(train, valid, 'intended_emotion')
    known = valid.rating_arousal.iloc[:10].to_numpy()
    mask = hierarchy.style.query_mask(valid, 10)
    cal = context.predict(train, valid)
    zero = {'intended_median': base, 'population_median': np.full(len(valid), float(train.rating_arousal.median()))}
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    deltas, available = adjustments(train, valid)
    for name, delta in deltas.items():
        present = available[name][10:][mask]
        for blend in [.25, 1.]:
            key = f'{name}_b{blend:g}'
            p = base + blend * delta
            zero[key] = np.clip(p, 1, 9)
            half = np.clip(p[10:] + .5 * np.median(known - p[:10]), 1, 9)[mask]
            h = np.clip(p[10:] + hierarchy.conditional_adjustment(prior, valid, known - p[:10], True), 1, 9)[mask]
            half[~present] = cal['offset_0.5'][~present]
            h[~present] = cal['hierarchical_style'][~present]
            cal[key + '_half_offset'] = half
            cal[key + '_hierarchical'] = h
    return {'zero': zero, 'ten_ratings': cal}


def development():
    frame, plan = load_data()
    assert hashes() == LOADED_HASHES
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'development_trials.csv', index=False)
    config = {'source_hashes': hashes(), 'development_ids': 32, 'development_trials': len(frame),
        'sets': GROUPS, 'scope': 'Same cohort4 primary targets/queries, strict held-ID and every held-video exclusion; no other-cohort data',
        'provenance': 'Dataset manuscript defines expected emotion as pre-recording personalized assignment (emotinder) or default fallback; video_theme is organizer stimulus content category',
        'excluded_inputs': 'No video identity, participant identity, numeric markers, repetitions, demographics, post-video final/self-reported emotions, query V/A/D, response times or outcome-derived flags',
        'models': 'Train-only one-hot semantic groups; participant-balanced Ridge20 on category/person-centered state or category-only response residuals; blends.25/1; half-offset/hierarchical calibration',
        'unknown_features': 'Unseen categories encode as zero; a completely unavailable/unknown group uses exact corresponding context fallback',
        'calibration': 'First10 chronological arousal ratings only; remove subsequent repeats of calibration videos',
        'interpretation': 'Pre-stimulus contextual prediction, not physiological decoding; some themes contain different variants of videos. Not a claim of generalization to unseen themes.',
        'fresh_test_opened': False, 'fresh_gate': {'minimum_absolute_gain': .01, 'minimum_fraction_improved_ids': .6, 'require_descriptive_ci_above_zero': True},
        'large_gain_target_relative': .2}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    scores, records, coverage = [], [], []
    for pid in sorted(plan['development_ids']):
        assert hashes() == LOADED_HASHES
        valid = context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = context.strict_training(frame, valid)
        assert set(train.video).isdisjoint(valid.video) and set(train.participant_id).isdisjoint(valid.participant_id)
        query = valid.iloc[10:].loc[context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        coverage.append({'participant_id': pid, 'query_rows': len(query), 'seen_theme_queries': int(query.pre_theme.isin(train.pre_theme.dropna()).sum())})
        for setting, models in predict(train, valid).items():
            table = valid if setting == 'zero' else query
            for name, pred in models.items():
                scores.append({'participant_id': pid, 'setting': setting, 'model': name,
                    'mae': float(np.mean(abs(table.rating_arousal.to_numpy() - pred))), 'train_rows': len(train), 'query_rows': len(table)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Pre-stimulus context development', pid, flush=True)
    assert hashes() == LOADED_HASHES
    scores = pd.DataFrame(scores)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    pd.DataFrame(records).to_csv(OUT / 'development_predictions.csv', index=False)
    pd.DataFrame(coverage).to_csv(OUT / 'theme_coverage.csv', index=False)
    summary = scores.groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(8).to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        development()
