"""Verify transfer outputs without calling their prediction/scoring functions."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

import matched_acquisition_transfer as run


def verify(pool):
    out = run.BASE / pool
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes(pool)
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame = run.load(pool)
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == config['all_prediction_rows'] and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id)
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    checked = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(checked) == len(predictions)
    np.testing.assert_array_equal(checked.target, checked.rating_arousal)
    records = json.loads((out / 'development_diagnostics.json').read_text())
    manifest = json.loads((run.old.BASE / pool / 'allocations.json').read_text())['folds']
    for pid, person in frame.groupby('participant_id'):
        record, allocation = records[pid], manifest[pid]
        assert record['allocation'] == allocation
        key = person.set_index('start_marker')
        query = allocation['query_markers']
        query_videos = set(run.old.policy.video_keys(key.loc[query, 'video']))
        old_markers = np.concatenate(list(allocation['selected_markers'].values()))
        old_videos = set(run.old.policy.video_keys(key.loc[old_markers, 'video']))
        for strategy, markers in record['selected_markers'].items():
            assert len(markers) == len(set(markers)) == 10
            video = set(run.old.policy.video_keys(key.loc[markers, 'video']))
            assert video.isdisjoint(query_videos)
            if strategy in ['mse', 'mae']:
                assert len(video) == 10 and video.issubset(old_videos)
            else:
                assert markers == allocation['selected_markers'][strategy]
        expected = frame.loc[~frame.participant_id.eq(pid)].copy()
        expected = expected.loc[~np.isin(run.old.policy.video_keys(expected.video), run.old.policy.video_keys(person.video))]
        assert len(expected) == allocation['train_rows'] and expected.participant_id.nunique() == allocation['train_ids']
        assert hashlib.sha256(expected[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest() == allocation['training_keys_sha256']
        assert {inner['participant_id'] for inner in record['inner_folds']} == set(expected.participant_id)
        for inner in record['inner_folds']:
            held = expected.loc[expected.participant_id.eq(inner['participant_id'])]
            train = expected.loc[~expected.participant_id.eq(inner['participant_id'])]
            train = train.loc[~np.isin(run.old.policy.video_keys(train.video), run.old.policy.video_keys(held.video))]
            assert len(train) == inner['inner_train_rows'] and train.participant_id.nunique() == inner['inner_train_ids']
            assert hashlib.sha256(train[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest() == inner['inner_training_keys_sha256']
        for _, head in predictions.loc[predictions.participant_id.eq(pid)].groupby('model'):
            assert len(head) == len(query) and set(head.start_marker) == set(query)
    cached = run.controls(pool)
    retained = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    matched = retained.merge(cached, on=run.KEYS, validate='one_to_one', suffixes=('_actual', '_control'))
    assert len(matched) == len(cached) == len(retained)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(matched[field + '_actual'], matched[field + '_control'], rtol=0, atol=1e-12)
    predictions['error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    matched = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(matched) == len(scores) == len(saved) == config['score_rows']
    np.testing.assert_allclose(matched.mae_actual, matched.mae_saved, rtol=0, atol=1e-12)
    means = scores.groupby('model').mae.mean()
    candidates = [run.PREFIX + 'mse', run.PREFIX + 'mae']
    best, reference = means.loc[candidates].idxmin(), means.drop(candidates).idxmin()
    selected = json.loads((out / 'development_selection.json').read_text())
    assert best == selected['model'] and reference == selected['baseline']
    wide = scores.pivot(index='participant_id', columns='model', values='mae')
    delta = (wide[reference] - wide[best]).to_numpy()
    draws = np.random.default_rng(20261112).integers(0, len(wide), size=(10000, len(wide)))
    low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    expected = [means[best], means[reference], delta.mean(), delta.mean() / means[reference], low, high]
    np.testing.assert_allclose(expected, [selected[name] for name in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
    improved = int((delta > 1e-12).sum())
    assert selected['improved_ids'] == improved and selected['ids'] == len(wide)
    assert selected['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / len(wide) >= .6 and low > 0)
    assert selected['large_development_gain'] == bool(delta.mean() / means[reference] >= .2)
    assert not selected['fresh_test_opened']
    result = {'passed': True, 'pool': pool, 'official_targets_checked': len(checked), 'scores_recomputed': len(scores),
        'all_query_keys_own_ten_and_new_selector_video_budgets': True, 'all_outer_and_inner_training_keys': True,
        'cached_control_predictions_within_1e_minus12_absolute': True,
        'selected_means_intervals_and_gates_recomputed': True, 'closed_or_reserved_ids_scored': False,
        'source_hashes_unchanged': config['source_hashes'] == run.hashes(pool)}
    assert result['source_hashes_unchanged']
    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', choices=list(run.SETTING), required=True)
    verify(parser.parse_args().pool)
