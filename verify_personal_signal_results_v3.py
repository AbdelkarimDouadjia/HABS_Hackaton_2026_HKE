"""Independent personal-kernel budgets, evidence choices, fallbacks and score audit."""
import json
import hashlib

import numpy as np
import pandas as pd

import cohort4_personal_signal_study_v2 as run


def selected_minima(means, candidate, selected):
    best, baseline = selected['model'], selected['baseline']
    assert best in means.index[candidate] and baseline in means.index[~candidate]
    # Names need not match idxmin when several models have exactly the same error.
    assert means[best] == means[candidate].min()
    assert means[baseline] == means[~candidate].min()
    return best, baseline


def main():
    out = run.OUT
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame, arrays, manifest, transfer = run.previous.load()
    records = json.loads((out / 'development_diagnostics.json').read_text())
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == 992692 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id)
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    checked = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(checked) == len(predictions)
    np.testing.assert_array_equal(checked.target, checked.rating_arousal)
    videos = run.previous.model.video_keys
    parent = json.loads((run.previous.OUT / 'development_diagnostics.json').read_text())
    for pid, person in frame.groupby('participant_id'):
        record, allocation = records[pid], manifest[pid]
        assert record['allocation'] == allocation
        train = frame.loc[~frame.participant_id.eq(pid)]
        train = train.loc[~np.isin(videos(train.video), videos(person.video))]
        assert run.previous.model.key_sha(train) == record['training_keys_sha256'] == allocation['training_keys_sha256']
        for key in ['residual_sha256', 'raw_sha256', 'reference_sha256', 'joint_covariance_sha256']:
            assert record[key] == parent[pid]['models']['semantic'][key]
        assert {item['participant_id'] for item in record['inner_folds']} == set(train.participant_id)
        for item in record['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            inner = train.loc[~train.participant_id.eq(item['participant_id'])]
            inner = inner.loc[~np.isin(videos(inner.video), videos(held.video))]
            assert len(inner) == item['inner_train_rows'] and inner.participant_id.nunique() == item['inner_train_ids']
            import hashlib
            assert hashlib.sha256(inner[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest() == item['inner_training_keys_sha256']
        assert record['quality_strength'] == run.signal.STRENGTHS[int(np.argmax(record['quality_evidence']))]
        for name, item in record['signals'].items():
            assert item['strength'] == run.signal.STRENGTHS[int(np.argmax(item['evidence']))]
            assert np.isfinite(item['evidence']).all() and item['training_width'] > 0
        ordered = person.sort_values(['start_s', 'start_marker']).reset_index(drop=True)
        keys = ordered.set_index('start_marker')
        v = videos(ordered.video)
        full = set(ordered.start_marker.iloc[np.arange(10, len(ordered))[~np.isin(v[10:], v[:10])]])
        common = set(allocation['query_markers'])
        subset = predictions.loc[predictions.participant_id.eq(pid)]
        for (setting, name), head in subset.groupby(['setting', 'model']):
            query = full if setting == run.FULL else common
            assert len(head) == len(query) and set(head.start_marker) == query
            if not name.startswith(run.PREFIX):
                continue
            strategy, model = name[len(run.PREFIX):].split('__')
            chosen = transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy] == chosen and len(chosen) == len(set(chosen)) == 10
            assert set(videos(keys.loc[chosen, 'video'])).isdisjoint(videos(keys.loc[list(query), 'video']))
            if model not in record['signals']:
                continue
            control = subset.loc[subset.setting.eq(setting) & subset.model.eq(run.PREFIX + strategy + '__quality_linear')].set_index('start_marker')
            value = head.set_index('start_marker')
            group = model.rsplit('_', 1)[0]
            ix = person.feature_row.to_numpy(dtype=int)
            missing = set() if group == 'constant' else set(person.start_marker.iloc[np.flatnonzero(~np.isfinite(arrays[group][ix]).any(axis=1))])
            if record['signals'][model]['strength'] == 0:
                missing.update(query)
            bad = query & missing
            if bad:
                np.testing.assert_array_equal(value.loc[sorted(bad), 'prediction'], control.loc[sorted(bad), 'prediction'])
        for strategy in ['chronological', 'mse']:
            for setting in ([run.FULL, run.SHARED] if strategy == 'chronological' else [run.SHARED]):
                current = subset.loc[subset.setting.eq(setting) & subset.model.eq(run.PREFIX + strategy + '__reference_joint')].set_index('start_marker')
                original = subset.loc[subset.setting.eq(setting) & subset.model.eq(run.previous.PREFIX + strategy + '__semantic__joint')].set_index('start_marker')
                np.testing.assert_allclose(current.prediction, original.loc[current.index, 'prediction'], rtol=0, atol=1e-12)
    original = run.controls()
    retained = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    match = retained.merge(original, on=run.KEYS, validate='one_to_one', suffixes=('_actual', '_original'))
    assert len(match) == len(retained) == len(original) == 964812
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(match[col + '_actual'], match[col + '_original'], rtol=0, atol=1e-12)
    predictions['error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    match = scores.merge(pd.read_csv(out / 'development_cv.csv'), on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == 33184
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-12)
    selections = json.loads((out / 'development_selection.json').read_text())
    for setting, group in scores.groupby('setting'):
        means = group.groupby('model').mae.mean()
        candidate = means.index.map(run.candidate)
        best, baseline = means.loc[candidate].idxmin(), means.loc[~candidate].idxmin()
        selected = selections[setting]
        best, baseline = selected_minima(means, candidate, selected)
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        delta = (wide[baseline] - wide[best]).to_numpy()
        draws = np.random.default_rng(20261112).integers(0, 32, size=(10000, 32))
        low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        expected = [means[best], means[baseline], delta.mean(), delta.mean() / means[baseline], low, high]
        np.testing.assert_allclose(expected, [selected[k] for k in
            ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert selected['ids'] == 32 and selected['improved_ids'] == improved
        assert selected['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 32 >= .6 and low > 0)
        assert selected['large_development_gain'] == bool(delta.mean() / means[baseline] >= .2)
        assert not selected['fresh_test_opened']
    result = {'passed': True, 'official_targets_verified': len(checked), 'scores_recomputed': len(scores),
        'all_outer_and_inner_ID_video_exclusions_verified': True, 'all32_semantic_prior_signatures_match_verified_parent': True,
        'all_empirical_Bayes_grid_choices_match_logged_evidence_argmax': True,
        'all_queries_and_each_own10_video_budget_verified': True, 'all_missing_signal_and_zero_strength_fallbacks_exact': True,
        'all964812_previous_control_predictions_unchanged': True, 'all_reference_joint_predictions_match_parent': True,
        'selected_means_intervals_and_gates_recomputed': True, 'closed_or_reserved_ids_scored': False,
        'source_hashes_unchanged': config['source_hashes'] == run.hashes()}
    result.update(verifier_version=3, exact_equal_error_names_allowed=True,
        verifier_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),
        original_frozen_verifier_sha256=hashlib.sha256((run.ROOT/'verify_personal_signal_results_v2.py').read_bytes()).hexdigest(),
        experiment_predictions_and_selection_unchanged=True)
    assert result['source_hashes_unchanged']
    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
