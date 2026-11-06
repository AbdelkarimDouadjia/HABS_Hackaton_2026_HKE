"""Independent targets/query/read-budget/score audit of adaptive acquisition."""
import json

import numpy as np
import pandas as pd

import cohort4_adaptive_acquisition_study as run


def main():
    out = run.OUT
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    assert json.loads((run.previous.OUT / 'independent_verification.json').read_text())['passed']
    frame, manifest, _ = run.METHOD.load()
    records = json.loads((out / 'development_diagnostics.json').read_text())
    parent = json.loads((run.previous.OUT / 'development_diagnostics.json').read_text())
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == 418818 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id)
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    targets = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(targets) == len(predictions)
    np.testing.assert_array_equal(targets.target, targets.rating_arousal)
    video_keys = run.policy.static.original.original.video_keys
    for pid, person in frame.groupby('participant_id'):
        record, allocation = records[pid], manifest[pid]
        assert record['allocation'] == allocation == parent[pid]['allocation']
        for base in ['assignment', 'combined', 'theme']:
            assert record[base] == parent[pid][base]
        key = person.set_index('start_marker')
        ordered = person.sort_values(['start_s', 'start_marker']).reset_index(drop=True)
        markers = np.concatenate(list(allocation['selected_markers'].values()))
        allowed_video = set(video_keys(key.loc[markers, 'video']))
        allowed = set(person.loc[np.isin(video_keys(person.video), list(allowed_video)), 'start_marker'])
        assert set(record['allowed_markers']) == allowed
        query = allocation['query_markers']
        query_video = set(video_keys(key.loc[query, 'video']))
        assert set(record['policies']) == {'adaptive', 'virtual'}
        for name, policy in record['policies'].items():
            chosen = policy['selected_markers']
            assert len(chosen) == len(set(chosen)) == 10 and set(chosen).issubset(allowed)
            selected_video = set(video_keys(key.loc[chosen, 'video']))
            assert len(selected_video) == 10 and selected_video.isdisjoint(query_video)
            assert policy['selection_oracle_read_markers'] == (chosen if name == 'adaptive' else [])
            assert len(policy['trace']) == 10
            for step, event in enumerate(policy['trace']):
                assert event['step'] == step + 1
                assert ordered.start_marker.iloc[event['selected_position']] == chosen[step]
                assert np.isfinite(event['expected_mse_gain']) and event['expected_mse_gain'] >= 0
                assert np.isfinite(event['posterior_noise_mean']) and event['posterior_noise_mean'] > 0
                assert len(event['posterior_sha256']) == 64
        for _, head in predictions.loc[predictions.participant_id.eq(pid)].groupby('model'):
            assert len(head) == len(query) and set(head.start_marker) == set(query)
    cached = run.controls()
    retained = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    merged = retained.merge(cached, on=run.KEYS, validate='one_to_one', suffixes=('_actual', '_control'))
    assert len(merged) == len(retained) == len(cached) == 401998
    for name in ['target', 'prediction']:
        np.testing.assert_allclose(merged[name + '_actual'], merged[name + '_control'], rtol=0, atol=1e-12)
    predictions['error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    merged = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == len(saved) == 15936
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-12)
    means = scores.groupby('model').mae.mean()
    candidate = means.index.map(lambda name: name.startswith(run.PREFIX + 'adaptive__') and '__joint_' in name)
    best, reference = means.loc[candidate].idxmin(), means.loc[~candidate].idxmin()
    selected = json.loads((out / 'development_selection.json').read_text())
    assert best == selected['model'] and reference == selected['baseline']
    wide = scores.pivot(index='participant_id', columns='model', values='mae')
    delta = (wide[reference] - wide[best]).to_numpy()
    draws = np.random.default_rng(20261112).integers(0, 32, size=(10000, 32))
    low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    actual = [means[best], means[reference], delta.mean(), delta.mean() / means[reference], low, high]
    np.testing.assert_allclose(actual, [selected[name] for name in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
    improved = int((delta > 1e-12).sum())
    assert selected['improved_ids'] == improved and selected['ids'] == 32
    assert selected['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 32 >= .6 and low > 0)
    assert selected['large_development_gain'] == bool(delta.mean() / means[reference] >= .2)
    assert not selected['fresh_test_opened']
    result = {'passed': True, 'official_targets_checked': len(targets), 'scores_recomputed': len(scores),
        'all_three_nuisance_prior_banks_match_verified_parent': True, 'all_queries_and_permitted_video_budgets': True,
        'adaptive_selection_log_reads_only_own10_and_virtual_log_reads_zero': True,
        'all_sequential_trace_positions_match_selected_markers': True, 'retained_controls_within_1e_minus12_absolute': True,
        'selected_means_intervals_and_gates_recomputed': True, 'closed_or_reserved_ids_scored': False,
        'source_hashes_unchanged': config['source_hashes'] == run.hashes()}
    assert result['source_hashes_unchanged']
    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
