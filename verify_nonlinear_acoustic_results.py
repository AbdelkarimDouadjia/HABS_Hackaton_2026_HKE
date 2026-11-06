"""Independent target, split, calibration-budget and matched-score verification."""
import json
import numpy as np
import pandas as pd

import cohort4_nonlinear_acoustic_study as run


def main():
    out = run.OUT
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame, _, manifest, transfer = run.parent.load()
    diagnostics = json.loads((out / 'development_diagnostics.json').read_text())
    historic = json.loads((run.parent.OUT / 'development_diagnostics.json').read_text())
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == run.NEW_ROWS and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id) and len(diagnostics) == 32
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    targets = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(targets) == len(predictions)
    np.testing.assert_allclose(targets.target, targets.rating_arousal, rtol=0, atol=1e-12)
    vk = run.model.video_keys
    for pid, person in frame.groupby('participant_id'):
        record, allocation = diagnostics[pid], manifest[pid]
        assert record['allocation'] == allocation
        train = frame.loc[~frame.participant_id.eq(pid) & ~np.isin(vk(frame.video), vk(person.video))]
        assert run.model.key_sha(train) == record['training_keys_sha256'] == allocation['training_keys_sha256']
        assert {item['participant_id'] for item in record['inner_folds']} == set(train.participant_id)
        for item in record['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            inner = train.loc[~train.participant_id.eq(item['participant_id']) & ~np.isin(vk(train.video), vk(held.video))]
            assert len(inner) == item['train_rows'] and inner.participant_id.nunique() == item['train_ids']
            assert run.model.key_sha(inner) == item['training_keys_sha256']
        assert set(record['models']) == set(run.model.MEANS)
        sufficient = train.audio_available.sum() >= 30 and train.loc[train.audio_available].participant_id.nunique() >= 3
        for name in run.model.MEANS:
            expected = len(person) if name == 'semantic' else int(person.audio_available.sum()) if sufficient else 0
            assert record['models'][name]['available_rows'] == expected
        for key in ['residual_sha256', 'raw_sha256', 'reference_sha256', 'joint_covariance_sha256']:
            assert record['models']['semantic'][key] == historic[pid]['models']['semantic'][key]
        ordered = person.sort_values(['start_s', 'start_marker']).reset_index(drop=True)
        video = vk(ordered.video)
        full = set(ordered.start_marker.iloc[np.arange(10, len(ordered))[~np.isin(video[10:], video[:10])]])
        common = set(allocation['query_markers'])
        group = predictions.loc[predictions.participant_id.eq(pid)]
        for (setting, name), head in group.groupby(['setting', 'model']):
            query = full if setting == run.FULL else common
            assert setting in [run.FULL, run.SHARED] and set(head.start_marker) == query and len(head) == len(query)
            assert name.startswith(run.PREFIX)
            strategy, mean, style = name[len(run.PREFIX):].split('__')
            assert mean in run.model.MEANS and style in run.model.STYLES
            assert strategy in ['chronological', 'mse'] and (strategy == 'chronological' or setting == run.SHARED)
            chosen = transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy] == chosen and len(chosen) == len(set(chosen)) == 10
            lookup = ordered.set_index('start_marker')
            assert set(vk(lookup.loc[chosen, 'video'])).isdisjoint(vk(lookup.loc[list(query), 'video']))
            missing = query & set(person.loc[~person.audio_available, 'start_marker'])
            if record['models'][mean]['available_rows'] == 0:
                missing = query
            if mean != 'semantic' and missing:
                reference_name = run.PREFIX + strategy + '__semantic__' + style
                reference = group.loc[group.setting.eq(setting) & group.model.eq(reference_name)].set_index('start_marker')
                np.testing.assert_array_equal(head.set_index('start_marker').loc[sorted(missing), 'prediction'],
                    reference.loc[sorted(missing), 'prediction'])
    # Parent CSV references are toleranced only for serialization, never model fallbacks.
    semantic = predictions.loc[predictions.model.str.contains('__semantic__')].copy()
    semantic['model'] = semantic.model.str.replace(run.PREFIX, run.parent.PREFIX, regex=False)
    prior_chunks = [chunk.loc[chunk.model.str.startswith(run.parent.PREFIX) & chunk.model.str.contains('__semantic__')]
        for chunk in pd.read_csv(run.parent.OUT / 'development_predictions.csv', chunksize=100000)]
    reference = pd.concat(prior_chunks, ignore_index=True)
    checked = semantic.merge(reference, on=run.KEYS, validate='one_to_one', suffixes=('_new', '_parent'))
    assert len(checked) == len(semantic) == len(reference) == 11152
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(checked[field + '_new'], checked[field + '_parent'], rtol=0, atol=1e-12)
    errors = predictions.assign(error=abs(predictions.target - predictions.prediction))
    scores = errors.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    match = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_new', '_saved'))
    assert len(match) == len(saved) == len(scores) == run.SCORE_ROWS
    np.testing.assert_allclose(match.mae_new, match.mae_saved, rtol=0, atol=1e-12)
    all_scores = pd.concat([run.controls(), scores], ignore_index=True)
    assert len(all_scores) == 54688 and not all_scores.duplicated(run.KEYS[:-1]).any()
    selections = json.loads((out / 'development_selection.json').read_text())
    for setting, group in all_scores.groupby('setting'):
        means = group.groupby('model').mae.mean()
        candidate = means.index.map(run.candidate)
        choice = selections[setting]
        best, baseline = choice['model'], choice['baseline']
        assert best in means.index[candidate] and baseline in means.index[~candidate]
        assert means[best] <= means[candidate].min() + 1e-12 and means[baseline] <= means[~candidate].min() + 1e-12
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        assert len(wide) == 32 and wide.notna().all().all()
        delta = (wide[baseline] - wide[best]).to_numpy()
        indices = np.random.default_rng(20261112).integers(0, 32, size=(10000, 32))
        low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        values = [means[best], means[baseline], delta.mean(), delta.mean() / means[baseline], low, high]
        np.testing.assert_allclose(values, [choice[name] for name in
            ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert choice['improved_ids'] == improved and choice['ids'] == 32
        assert choice['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 32 >= .6 and low > 0)
        assert choice['large_development_gain'] == bool(delta.mean() / means[baseline] >= .2)
        assert not choice['fresh_test_opened']
    assert config['source_hashes'] == run.hashes()
    result = {'passed': True, 'official_targets_verified': len(targets), 'new_scores_recomputed': len(scores),
        'historic_control_scores_by_unchanged_reference': 48928,
        'all_outer_inner_ID_everyvideo_training_keys_verified': True,
        'all_queries_and_own10_video_budgets_verified': True, 'all1427trials_retained': True,
        'all_availability_counts_and_exact_missing_fallbacks_verified': True,
        'semantic_control_predictions_and_prior_hashes_match_parent': True,
        'selected_models_intervals_and_unrounded_gates_recomputed': True,
        'source_hashes_unchanged': True, 'closed_or_reserved_ids_scored': False}
    with (out / 'independent_verification.json').open('x') as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
