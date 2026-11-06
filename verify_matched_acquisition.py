"""Independent key, budget, official-target and macro-score verification."""
import hashlib
import json

import numpy as np
import pandas as pd

import cohort3_matched_acquisition_study as run


def main():
    out = run.OUT
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame, _ = run.load_development()
    predictions = pd.read_csv(out / 'development_predictions.csv')
    diagnostics = json.loads((out / 'development_diagnostics.json').read_text())
    manifest = json.loads((run.DATA.OUT / 'allocations.json').read_text())['folds']
    assert len(predictions) == 85696 and not predictions.duplicated(run.KEYS).any()
    assert predictions.model.nunique() == 416 and predictions.participant_id.nunique() == 18
    targets = frame[['participant_id', 'start_marker', 'rating_arousal']]
    joined = predictions.merge(targets, on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(joined) == len(predictions)
    np.testing.assert_array_equal(joined.target, joined.rating_arousal)
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    for pid, person in frame.groupby('participant_id'):
        key = person.set_index('start_marker')
        record = diagnostics[pid]
        query = manifest[pid]['query_markers']
        assert record['allocation'] == manifest[pid]
        query_videos = set(run.policy.original.video_keys(key.loc[query, 'video']))
        old_markers = np.concatenate(list(manifest[pid]['selected_markers'].values()))
        old_videos = set(run.policy.original.video_keys(key.loc[old_markers, 'video']))
        allowed = set(person.loc[np.isin(run.policy.original.video_keys(person.video), list(old_videos)), 'start_marker'])
        assert set(record['allowed_markers']) == allowed
        for criterion, chosen in record['selected_markers'].items():
            assert criterion in ['mse', 'mae'] and len(chosen) == len(set(chosen)) == 10
            assert set(chosen).issubset(allowed)
            videos = set(run.policy.original.video_keys(key.loc[chosen, 'video']))
            assert len(videos) == 10 and videos.isdisjoint(query_videos)
        expected_train = frame.loc[~frame.participant_id.eq(pid)].copy()
        expected_train = expected_train.loc[~np.isin(run.policy.original.video_keys(expected_train.video), run.policy.original.video_keys(person.video))]
        assert len(expected_train) == manifest[pid]['train_rows']
        outer_hash = hashlib.sha256(expected_train[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest()
        assert outer_hash == manifest[pid]['training_keys_sha256']
        assert {x['participant_id'] for x in record['inner_folds']} == set(expected_train.participant_id)
        for inner in record['inner_folds']:
            held = expected_train.loc[expected_train.participant_id.eq(inner['participant_id'])]
            train = expected_train.loc[~expected_train.participant_id.eq(inner['participant_id'])]
            train = train.loc[~np.isin(run.policy.original.video_keys(train.video), run.policy.original.video_keys(held.video))]
            assert len(train) == inner['inner_train_rows'] and train.participant_id.nunique() == inner['inner_train_ids']
            assert hashlib.sha256(train[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest() == inner['inner_training_keys_sha256']
        for _, values in predictions.loc[predictions.participant_id.eq(pid)].groupby('model'):
            assert len(values) == len(query) and set(values.start_marker) == set(query)
    historical = run.controls()
    old = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    merged = old.merge(historical, on=run.KEYS, validate='one_to_one', suffixes=('_old', '_control'))
    assert len(merged) == len(old) == len(historical) == 85284
    for field in ['target', 'prediction']:
        # The extra CSV write/read can move a binary float by one ULP.
        np.testing.assert_allclose(merged[field + '_old'], merged[field + '_control'], rtol=0, atol=1e-12)
    predictions['error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    merged = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == len(saved) == 7488
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-12)
    means = scores.groupby('model').mae.mean()
    old_best = means.loc[~means.index.str.startswith(run.PREFIX)].idxmin()
    best = means.loc[means.index.str.startswith(run.PREFIX)].idxmin()
    choice = json.loads((out / 'development_selection.json').read_text())
    assert best == choice['model'] and old_best == choice['baseline']
    wide = scores.pivot(index='participant_id', columns='model', values='mae')
    delta = (wide[old_best] - wide[best]).to_numpy()
    draws = np.random.default_rng(20261112).integers(0, 18, size=(10000, 18))
    low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    expected = [means[best], means[old_best], delta.mean(), delta.mean() / means[old_best], low, high]
    np.testing.assert_allclose(expected, [choice[k] for k in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
    improved = int((delta > 1e-12).sum())
    assert improved == choice['improved_ids'] and choice['ids'] == 18
    assert choice['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 18 >= .6 and low > 0)
    assert choice['large_development_gain'] == bool(delta.mean() / means[old_best] >= .2)
    assert not choice['fresh_test_opened']
    result = {'passed': True, 'official_targets_checked': len(joined), 'scores_recomputed': len(scores),
        'all_fixed_query_sets_and_own_ten_video_budgets': True, 'all_outer_and_inner_training_key_hashes': True,
        'cached_controls_match_within_1e12_absolute_tolerance': True, 'selected_means_interval_and_gates_recomputed': True,
        'source_hashes_unchanged': config['source_hashes'] == run.hashes(), 'closed_or_reserved_ids_scored': False}
    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
