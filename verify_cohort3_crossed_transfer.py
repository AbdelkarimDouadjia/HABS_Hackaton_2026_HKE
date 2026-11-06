"""Independent official-target/key/score checks for the fixed C3 transfer."""
import hashlib
import json

import numpy as np
import pandas as pd

import cohort3_crossed_response_transfer as run


def main():
    out = run.OUT
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame, _, allocations, matched = run.load()
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == 153417 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id)
    assert predictions.prediction.between(1, 9).all() and np.isfinite(predictions.prediction).all()
    checked = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(checked) == len(predictions)
    np.testing.assert_array_equal(checked.target, checked.rating_arousal)
    records = json.loads((out / 'development_diagnostics.json').read_text())
    video_keys = run.source.old.policy.original.video_keys
    for pid, person in frame.groupby('participant_id'):
        record, allocation = records[pid], allocations[pid]
        assert record['allocation'] == allocation == matched[pid]['allocation']
        selected = {**allocation['selected_markers'], **{'matched_' + name: markers
            for name, markers in matched[pid]['selected_markers'].items()}}
        assert record['selected_markers'] == selected
        train = frame.loc[~frame.participant_id.eq(pid)].copy()
        train = train.loc[~np.isin(video_keys(train.video), video_keys(person.video))]
        assert len(train) == allocation['train_rows']
        assert hashlib.sha256(train[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest() == allocation['training_keys_sha256']
        for base in ['assignment', 'combined', 'theme']:
            folds = record[base]['inner_folds']
            assert {item['participant_id'] for item in folds} == set(train.participant_id)
            for item in folds:
                held = train.loc[train.participant_id.eq(item['participant_id'])]
                inner = train.loc[~train.participant_id.eq(item['participant_id'])]
                inner = inner.loc[~np.isin(video_keys(inner.video), video_keys(held.video))]
                assert len(inner) == item['inner_train_rows'] and inner.participant_id.nunique() == item['inner_train_ids']
                assert hashlib.sha256(inner[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest() == item['inner_training_keys_sha256']
            if base != 'theme':
                for shrink in [.1, .5]:
                    fit = record[base]['joint'][str(shrink)]
                    assert 1 <= fit['iterations'] <= 40 and np.isfinite(fit['last_change']) and fit['last_change'] >= 0
                    assert fit['shrink'] == shrink
                    assert fit['default_levels'] == sorted(run.method.model.defaults(train).dropna().unique())
                    assert fit['default_present_training_rows'] == int(run.method.model.defaults(train).notna().sum())
        assert record['theme']['residual_sha256'] == matched[pid]['residual_sha256']
        assert record['theme']['inner_folds'] == matched[pid]['inner_folds']
        assert record['theme']['reference_sha256']['0.1'] == matched[pid]['prior_sha256']
        key = person.set_index('start_marker')
        calibration_videos = video_keys(key.loc[selected['chronological'], 'video'])
        full_query = person.loc[~np.isin(video_keys(person.video), calibration_videos), 'start_marker'].tolist()
        for setting, table in predictions.loc[predictions.participant_id.eq(pid)].groupby('setting'):
            query = allocation['query_markers'] if setting == run.SHARED else full_query
            query_videos = set(video_keys(key.loc[query, 'video']))
            for name, head in table.groupby('model'):
                assert len(head) == len(query) and set(head.start_marker) == set(query)
                if name.startswith(run.PREFIX):
                    policy = name.removeprefix(run.PREFIX).split('__')[0]
                    markers = selected[policy]
                    assert len(markers) == len(set(markers)) == 10
                    assert set(video_keys(key.loc[markers, 'video'])).isdisjoint(query_videos)
    cached = run.controls()
    retained = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    compared = retained.merge(cached, on=run.KEYS, validate='one_to_one', suffixes=('_actual', '_control'))
    assert len(compared) == len(retained) == len(cached) == 136727
    for name in ['target', 'prediction']:
        np.testing.assert_allclose(compared[name + '_actual'], compared[name + '_control'], rtol=0, atol=1e-12)
    predictions['error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    compared = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(compared) == len(scores) == len(saved) == 10926
    np.testing.assert_allclose(compared.mae_actual, compared.mae_saved, rtol=0, atol=1e-12)
    selections = json.loads((out / 'development_selection.json').read_text())
    for setting, table in scores.groupby('setting'):
        means = table.groupby('model').mae.mean()
        candidate = means.index.map(lambda name: name.startswith(run.PREFIX) and '__joint_' in name)
        best, reference = means.loc[candidate].idxmin(), means.loc[~candidate].idxmin()
        selected = selections[setting]
        assert best == selected['model'] and reference == selected['baseline']
        wide = table.pivot(index='participant_id', columns='model', values='mae')
        delta = (wide[reference] - wide[best]).to_numpy()
        draws = np.random.default_rng(20261112).integers(0, 18, size=(10000, 18))
        low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        actual = [means[best], means[reference], delta.mean(), delta.mean() / means[reference], low, high]
        np.testing.assert_allclose(actual, [selected[name] for name in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert selected['improved_ids'] == improved and selected['ids'] == 18
        assert selected['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 18 >= .6 and low > 0)
        assert selected['large_development_gain'] == bool(delta.mean() / means[reference] >= .2)
        assert not selected['fresh_test_opened']
    result = {'passed': True, 'official_targets_checked': len(checked), 'scores_recomputed': len(scores),
        'all_outer_and_three_nuisance_inner_training_keys': True, 'all_fixed_query_sets_and_own_ten_video_exclusions': True,
        'all_default_levels_from_training_only': True, 'theme_signatures_match_previous': True,
        'retained_controls_within_1e_minus12_absolute': True, 'both_selected_means_intervals_and_gates_recomputed': True,
        'closed_or_reserved_ids_scored': False, 'source_hashes_unchanged': config['source_hashes'] == run.hashes()}
    assert result['source_hashes_unchanged']
    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
