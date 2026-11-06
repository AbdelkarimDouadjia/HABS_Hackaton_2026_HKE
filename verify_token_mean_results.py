"""Independent official-target, nested keys, query/budget, score and selection checks."""
import json

import numpy as np
import pandas as pd

import cohort4_token_mean_study as run


def main():
    out = run.OUT
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame, _, manifest, transfer = run.load()
    records = json.loads((out / 'development_diagnostics.json').read_text())
    inherited = json.loads((run.data_source.OUT / 'development_diagnostics.json').read_text())
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == 1081908 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id)
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    checked = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(checked) == len(predictions)
    np.testing.assert_array_equal(checked.target, checked.rating_arousal)
    video_keys = run.model.video_keys
    for pid, person in frame.groupby('participant_id'):
        record, allocation = records[pid], manifest[pid]
        assert record['allocation'] == allocation
        train = frame.loc[~frame.participant_id.eq(pid)]
        train = train.loc[~np.isin(video_keys(train.video), video_keys(person.video))]
        assert run.model.key_sha(train) == record['training_keys_sha256'] == allocation['training_keys_sha256']
        assert {row['participant_id'] for row in record['inner_folds']} == set(train.participant_id)
        for item in record['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            inner = train.loc[~train.participant_id.eq(item['participant_id'])]
            inner = inner.loc[~np.isin(video_keys(inner.video), video_keys(held.video))]
            assert len(inner) == item['train_rows'] and inner.participant_id.nunique() == item['train_ids']
            assert run.model.key_sha(inner) == item['training_keys_sha256']
        assert set(record['models']) == set(run.model.MEANS)
        for unchanged in ['semantic', 'quality']:
            assert record['models'][unchanged] == inherited[pid]['models'][unchanged]
        ordered = person.sort_values(['start_s', 'start_marker']).reset_index(drop=True)
        video = video_keys(ordered.video)
        full = set(ordered.start_marker.iloc[np.arange(10, len(ordered))[~np.isin(video[10:], video[:10])]])
        common = set(allocation['query_markers'])
        person_predictions = predictions.loc[predictions.participant_id.eq(pid)]
        for (setting, name), head in person_predictions.groupby(['setting', 'model']):
            query = full if setting == run.FULL else common
            assert len(head) == len(query) and set(head.start_marker) == query
            if not name.startswith(run.PREFIX):
                continue
            strategy, mean, style = name[len(run.PREFIX):].split('__')
            chosen = transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy] == chosen and len(chosen) == len(set(chosen)) == 10
            lookup = ordered.set_index('start_marker')
            assert set(video_keys(lookup.loc[chosen, 'video'])).isdisjoint(video_keys(lookup.loc[list(query), 'video']))
            if run.model.MEANS[mean] is not None:
                expected_missing=set(person.loc[~person.eligible,'start_marker'])
                if record['models'][mean]['available_rows']==0:
                    expected_missing.update(query)
                bad=query & expected_missing
                if bad:
                    control_name=run.PREFIX+strategy+'__quality__'+style
                    reference=person_predictions.loc[person_predictions.setting.eq(setting)&person_predictions.model.eq(control_name)].set_index('start_marker')
                    candidate=head.set_index('start_marker')
                    np.testing.assert_array_equal(candidate.loc[sorted(bad),'prediction'],reference.loc[sorted(bad),'prediction'])
    cached = run.controls()
    retained = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    match = retained.merge(cached, on=run.KEYS, validate='one_to_one', suffixes=('_actual', '_control'))
    assert len(match) == len(retained) == len(cached) == 992692
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(match[col + '_actual'], match[col + '_control'], rtol=0, atol=1e-12)
    predictions['absolute_error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).absolute_error.mean().rename(columns={'absolute_error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    match = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == len(saved) == 36256
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-12)
    selected = json.loads((out / 'development_selection.json').read_text())
    for setting, group in scores.groupby('setting'):
        means = group.groupby('model').mae.mean()
        candidate = means.index.map(run.candidate)
        best, reference = means.loc[candidate].idxmin(), means.loc[~candidate].idxmin()
        actual = selected[setting]
        assert actual['model'] in means.index[candidate] and actual['baseline'] in means.index[~candidate]
        assert means[actual['model']] <= means[candidate].min()+1e-12
        assert means[actual['baseline']] <= means[~candidate].min()+1e-12
        best,reference=actual['model'],actual['baseline']
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        delta = (wide[reference] - wide[best]).to_numpy()
        boot = np.random.default_rng(20261112).integers(0, 32, size=(10000, 32))
        low, high = np.quantile(delta[boot].mean(axis=1), [.025, .975])
        numbers = [means[best], means[reference], delta.mean(), delta.mean() / means[reference], low, high]
        np.testing.assert_allclose(numbers, [actual[name] for name in
            ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert actual['ids'] == 32 and actual['improved_ids'] == improved
        assert actual['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 32 >= .6 and low > 0)
        assert actual['large_development_gain'] == bool(delta.mean() / means[reference] >= .2)
        assert not actual['fresh_test_opened']
    result = {'passed': True, 'official_targets_verified': len(checked), 'scores_recomputed': len(scores),
        'all_outer_and_inner_ID_everyvideo_training_keys_verified': True,
        'all_queries_and_each_own10_video_budget_verified': True,
        'all_missing_EEG_query_calibrated_fallbacks_exact': True,
        'all992692_previous_control_predictions_unchanged': True,
        'selected_means_intervals_and_gates_recomputed': True,
        'closed_or_reserved_ids_scored': False, 'source_hashes_unchanged': config['source_hashes'] == run.hashes()}
    assert result['source_hashes_unchanged']
    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
