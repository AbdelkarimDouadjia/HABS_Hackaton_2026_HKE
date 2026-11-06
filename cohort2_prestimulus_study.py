"""Transfer the frozen pre-stimulus procedure to complete cohort-2 development trials."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import expanded_context_study as expanded
import hierarchical_style_study as hierarchy
import multiday_context_study as multiday
import cohort4_prestimulus_study as source

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/prestimulus_cohort2'
predict = source.predict


def hashes():
    return {**expanded.hashes(), **source.hashes(),
        'cohort2_prestimulus_study.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


LOADED_HASHES = hashes()


def load_data():
    frame, plan = expanded.load_data()
    keys = ['participant_id', 'day', 'start_marker']
    labels = pd.read_csv(ROOT / 'sample/labels_train.csv', usecols=keys + ['video'] + list(source.FIELDS), na_values=['TESTSUBJECT'])
    labels = labels.loc[labels.participant_id.isin(plan['development_ids']) & labels.day.eq(1)]
    labels = labels.rename(columns={**source.FIELDS, 'video': 'pre_video_check'})
    frame = frame.merge(labels, on=keys, validate='one_to_one')
    assert len(frame) == 3507 and frame.participant_id.nunique() == 68 and frame.cohort.eq(2).all()
    np.testing.assert_array_equal(multiday.video_key(frame.video), multiday.video_key(frame.pre_video_check))
    for field in source.FIELDS.values():
        frame[field] = frame[field].astype('string').str.strip().str.lower().replace('', pd.NA)
    assert set(frame.participant_id).isdisjoint(plan['reserved_test_ids'])
    return frame, plan


def historical_controls(scores, saved):
    extra = []
    for label, study in [('previous_hierarchy', hierarchy), ('previous_multiday', multiday)]:
        config = json.loads((study.OUT / 'development_config.json').read_text())
        verified = json.loads((study.OUT / 'verification.json').read_text())
        assert config['source_hashes'] == study.hashes() and verified['passed']
        old = pd.read_csv(study.OUT / 'development_cv.csv')
        predictions = pd.read_csv(study.OUT / 'development_predictions.csv')
        best = old.groupby('model').mae.mean().idxmin()
        selected = old.loc[old.model.eq(best)].copy()
        targets = predictions.loc[predictions.model.eq(best), ['participant_id', 'start_marker', 'target']]
        reference = saved.loc[saved.setting.eq('ten_ratings') & saved.model.eq('offset_0.5'), ['participant_id', 'start_marker', 'target']]
        matched = reference.merge(targets, on=['participant_id', 'start_marker'], validate='one_to_one', suffixes=('_new', '_old'))
        assert len(matched) == len(reference) == len(targets)
        np.testing.assert_array_equal(matched.target_new, matched.target_old)
        own = scores.loc[scores.setting.eq('ten_ratings') & scores.model.eq('offset_0.5')]
        counts = own.merge(selected, on='participant_id', validate='one_to_one', suffixes=('_new', '_old'))
        assert len(counts) == len(own) == len(selected) == 68
        np.testing.assert_array_equal(counts.query_rows_new, counts.query_rows_old)
        if label == 'previous_hierarchy':
            np.testing.assert_array_equal(counts.train_rows_new, counts.train_rows_old)
        selected['setting'] = 'ten_ratings'
        selected['model'] = label + '__' + best
        extra.append(selected)
    return pd.concat([scores, *extra], ignore_index=True)


def development():
    frame, plan = load_data()
    assert hashes() == LOADED_HASHES
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'development_trials.csv', index=False)
    config = {'source_hashes': hashes(), 'development_ids': 68, 'development_trials': len(frame),
        'scope': 'Same3507 complete cohort2 day1 development trials; no cohort4 rows/weights pooled; no numeric cohort2 outcomes used to change the transferred procedure',
        'methods': 'Exactly cohort4_prestimulus_study.predict: three semantic groups, fixed Ridge20 state/response heads, blends.25/1, half-offset/hierarchical calibration and17context controls',
        'inputs': 'Organizer pre-stimulus default/expected emotion, assignment source and content theme. Post-video reports, V/D, flags, video/ID identifiers and response timing excluded.',
        'exclusions': 'Strict held-ID and every held-video exclusion; first10 chronological arousal calibration only; later repeats of calibration videos excluded',
        'history_controls': 'Best verified complete-trial hierarchical and multiday procedures on identical query keys and targets; multiday has additional training ratings, preserved as a stronger competitor',
        'interpretation': 'Development transfer only; existing68 IDs already used for development. Cross-cohort human overlap unknown; no new-person, unseen-theme or physiological decoding claim.',
        'fresh_test_opened': False, 'fresh_gate': {'minimum_absolute_gain': .01, 'minimum_fraction_improved_ids': .6, 'require_descriptive_ci_above_zero': True},
        'large_gain_target_relative': .2}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    rows, records, coverage = [], [], []
    for pid in sorted(frame.participant_id.unique()):
        assert hashes() == LOADED_HASHES
        valid = expanded.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = expanded.strict_training(frame, valid)
        assert train.cohort.eq(2).all() and set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
        query = valid.iloc[10:].loc[source.context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        coverage.append({'participant_id': pid, 'query_rows': len(query), 'seen_theme_queries': int(query.pre_theme.isin(train.pre_theme.dropna()).sum())})
        for setting, models in predict(train, valid).items():
            table = valid if setting == 'zero' else query
            for name, pred in models.items():
                rows.append({'participant_id': pid, 'setting': setting, 'model': name,
                    'mae': float(np.mean(abs(table.rating_arousal.to_numpy() - pred))), 'train_rows': len(train), 'query_rows': len(table)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Cohort2 pre-stimulus development', pid, flush=True)
    assert hashes() == LOADED_HASHES
    scores = pd.DataFrame(rows)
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
