"""Independent targets, exclusions, visual geometry, EB choices and score checks."""
import json

import numpy as np
import pandas as pd

import cohort4_personal_visual_study as run


def assert_saved_parent_equal(actual, reference):
    """Implement the frozen1e-12absolute CSV-roundtrip policy for parent controls only."""
    actual, reference = np.asarray(actual, dtype=float), np.asarray(reference, dtype=float)
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise AssertionError('Aligned finite saved parent predictions required')
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)
    return float(np.max(abs(actual - reference))) if actual.size else 0.


def visual_oracle(train, valid, arrays, view):
    # Independently form retained-trial centering and normalized pixel coordinates.
    raw = arrays[view]
    x = raw[train.visual_row.to_numpy(dtype=int)].astype(float)
    z = raw[valid.visual_row.to_numpy(dtype=int)].astype(float)
    center = np.sum(x, axis=0) / len(x)
    xx, zz = x - center, z - center
    sx, sz = np.sqrt(np.sum(xx * xx, axis=1)), np.sqrt(np.sum(zz * zz, axis=1))
    a, b = sx > 1e-10, sz > 1e-10
    xx /= np.maximum(sx, 1e-10)[:, None];zz /= np.maximum(sz, 1e-10)[:, None]
    xx[~a] = 0.;zz[~b] = 0.
    actual = run.model.coordinates(raw, train.visual_row, valid.visual_row)
    np.testing.assert_allclose(actual[0], xx, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[1], zz, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actual[2], a);np.testing.assert_array_equal(actual[3], b)
    positive = []
    for pid in sorted(train.participant_id.unique()):
        values = xx[(train.participant_id.to_numpy() == pid) & a]
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                distance = float(np.dot(values[i] - values[j], values[i] - values[j]))
                if np.isfinite(distance) and distance > 1e-8:
                    positive.append(distance)
    width = float(np.median(positive)) if positive else 1.
    fitted_width = run.model.signal.width(actual[0], train.participant_id.to_numpy(), actual[2])
    np.testing.assert_allclose(fitted_width, width, rtol=0, atol=1e-12)
    return actual[1], actual[3], fitted_width


def main():
    out = run.OUT
    if (out / 'independent_verification.json').exists():
        raise FileExistsError('Preserve the completed independent verification report')
    protected = ['study_plan.json', 'development_predictions.csv', 'development_cv.csv',
        'development_diagnostics.json', 'development_selection.json', 'verification.json']
    before = {name: run.sha(out / name) for name in protected}
    maximum_parent_roundtrip_difference = 0.
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame, arrays, manifest, transfer = run.load()
    records = json.loads((out / 'development_diagnostics.json').read_text())
    parent = json.loads((run.previous.OUT / 'development_diagnostics.json').read_text())
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == 1304948 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id)
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    checked = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(checked) == len(predictions)
    np.testing.assert_array_equal(checked.target, checked.rating_arousal)
    video_keys = run.model.content.video_keys
    for pid, person in frame.groupby('participant_id'):
        record, allocation = records[pid], manifest[pid]
        assert record['allocation'] == allocation
        train = frame.loc[~frame.participant_id.eq(pid)]
        train = train.loc[~np.isin(video_keys(train.video), video_keys(person.video))]
        assert run.model.content.key_sha(train) == record['training_keys_sha256'] == allocation['training_keys_sha256']
        assert {row['participant_id'] for row in record['inner_folds']} == set(train.participant_id)
        for item in record['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            inner = train.loc[~train.participant_id.eq(item['participant_id'])]
            inner = inner.loc[~np.isin(video_keys(inner.video), video_keys(held.video))]
            assert len(inner) == item['train_rows'] and inner.participant_id.nunique() == item['train_ids']
            assert run.model.content.key_sha(inner) == item['training_keys_sha256']
        assert set(record['bases']) == set(run.model.BASES)
        ordered = person.sort_values(['start_s', 'start_marker']).reset_index(drop=True)
        geometries = {view: visual_oracle(train, ordered, arrays, view) for view in ['mean', 'sequence']}
        supported = run.model.personal.defaults(ordered).isin(run.model.personal.defaults(train).dropna().unique()).to_numpy()
        for base, details in record['bases'].items():
            for key in ['residual_sha256', 'raw_sha256', 'reference_sha256', 'joint_covariance_sha256']:
                assert details[key] == parent[pid]['models'][base][key]
            qscore = np.asarray(details['quality_evidence'])
            assert qscore.shape == (4,) and np.isfinite(qscore).all()
            assert details['quality_strength'] == run.model.signal.STRENGTHS[int(np.argmax(qscore))]
            assert set(details['signals']) == set(run.VISUAL) | {'constant_offset', 'quality_rbf'}
            for name, item in details['signals'].items():
                evidence = np.asarray(item['evidence'])
                assert evidence.shape == (4,) and np.isfinite(evidence).all()
                assert item['strength'] == run.model.signal.STRENGTHS[int(np.argmax(evidence))]
                if name in run.VISUAL:
                    view, kind = name.split('_')
                    z, available, width = geometries[view]
                    np.testing.assert_allclose(item['training_width'], width, rtol=0, atol=1e-12)
                    covariance = run.model.signal.kernel(z, available, kind, width)
                    assert item['validation_covariance_sha256'] == run.model.personal.old.array_sha(covariance)
                    assert item['available_rows'] == int(available.sum())
        video = video_keys(ordered.video)
        full = set(ordered.start_marker.iloc[np.arange(10, len(ordered))[~np.isin(video[10:], video[:10])]])
        common = set(allocation['query_markers'])
        person_predictions = predictions.loc[predictions.participant_id.eq(pid)]
        for (setting, name), head in person_predictions.groupby(['setting', 'model']):
            query = full if setting == run.FULL else common
            assert len(head) == len(query) and set(head.start_marker) == query
            if not name.startswith(run.PREFIX):
                continue
            strategy, base, suffix = name[len(run.PREFIX):].split('__')
            assert base in run.model.BASES and (strategy == 'chronological' or setting == run.SHARED)
            chosen = transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy] == chosen and len(chosen) == len(set(chosen)) == 10
            lookup = ordered.set_index('start_marker')
            assert set(video_keys(lookup.loc[chosen, 'video'])).isdisjoint(video_keys(lookup.loc[list(query), 'video']))
            prefix = run.PREFIX + strategy + '__' + base + '__'
            values = head.set_index('start_marker')
            def selected(label):
                return person_predictions.loc[person_predictions.setting.eq(setting)
                    & person_predictions.model.eq(label)].set_index('start_marker')
            joint, quality = selected(prefix + 'joint'), selected(prefix + 'quality_linear')
            if suffix == 'joint':
                reference = selected(run.parent_name(strategy, base))
                maximum_parent_roundtrip_difference = max(maximum_parent_roundtrip_difference, assert_saved_parent_equal(values.loc[sorted(query), 'prediction'], reference.loc[sorted(query), 'prediction']))
            elif suffix == 'quality_linear' and record['bases'][base]['quality_strength'] == 0:
                np.testing.assert_array_equal(values.loc[sorted(query), 'prediction'], joint.loc[sorted(query), 'prediction'])
            elif suffix in record['bases'][base]['signals']:
                details = record['bases'][base]['signals'][suffix]
                if details['strength'] == 0:
                    np.testing.assert_array_equal(values.loc[sorted(query), 'prediction'], quality.loc[sorted(query), 'prediction'])
                if suffix in run.VISUAL:
                    view, _ = suffix.split('_')
                    unavailable = set(ordered.start_marker.iloc[np.flatnonzero(~geometries[view][1])]) & query
                    if unavailable:
                        np.testing.assert_array_equal(values.loc[sorted(unavailable), 'prediction'], quality.loc[sorted(unavailable), 'prediction'])
            unsupported = set(ordered.start_marker.iloc[np.flatnonzero(~supported)]) & query
            if unsupported:
                np.testing.assert_array_equal(values.loc[sorted(unsupported), 'prediction'], joint.loc[sorted(unsupported), 'prediction'])
    cached = run.controls()
    retained = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    match = retained.merge(cached, on=run.KEYS, validate='one_to_one', suffixes=('_actual', '_control'))
    assert len(match) == len(retained) == len(cached) == 1238036
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(match[col + '_actual'], match[col + '_control'], rtol=0, atol=1e-12)
    predictions['absolute_error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).absolute_error.mean().rename(columns={'absolute_error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    match = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == len(saved) == 43936
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-12)
    selected = json.loads((out / 'development_selection.json').read_text())
    for setting, group in scores.groupby('setting'):
        means = group.groupby('model').mae.mean()
        candidates = means.index.map(run.candidate)
        actual = selected[setting]
        assert actual['model'] in means.index[candidates] and actual['baseline'] in means.index[~candidates]
        assert means[actual['model']] <= means[candidates].min() + 1e-12
        assert means[actual['baseline']] <= means[~candidates].min() + 1e-12
        best, reference = actual['model'], actual['baseline']
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        delta = (wide[reference] - wide[best]).to_numpy()
        boot = np.random.default_rng(20261112).integers(0, 32, size=(10000, 32))
        low, high = np.quantile(delta[boot].mean(axis=1), [.025, .975])
        np.testing.assert_allclose([means[best], means[reference], delta.mean(), delta.mean()/means[reference], low, high],
            [actual[key] for key in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert actual['ids'] == 32 and actual['improved_ids'] == improved
        assert actual['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved/32 >= .6 and low > 0)
        assert actual['large_development_gain'] == bool(delta.mean()/means[reference] >= .2)
        assert not actual['fresh_test_opened']
    result = {'passed': True, 'official_targets_verified': len(checked), 'scores_recomputed': len(scores),
        'all_outer_and_inner_ID_everyvideo_training_keys_verified': True,
        'all_queries_and_each_own10_video_budget_verified': True, 'all_matched_parent_means_and_priors_exact': True,
        'all_visual_coordinates_train_centering_and_widths_independently_recomputed': True,
        'all_training_EB_strength_choices_verified': True, 'all_zero_strength_missing_and_unknown_default_fallbacks_exact': True,
        'all1238036_previous_control_predictions_unchanged': True, 'selected_means_intervals_and_gates_recomputed': True,
        'closed_or_reserved_ids_scored': False, 'source_hashes_unchanged': config['source_hashes'] == run.hashes()}
    assert result['source_hashes_unchanged']
    assert {name: run.sha(out / name) for name in protected} == before
    result.update(verifier_version=2, verifier_sha256=run.sha(run.ROOT / 'verify_personal_visual_results_v2.py'),
        original_frozen_verifier_sha256=run.sha(run.ROOT / 'verify_personal_visual_results.py'),
        failed_original_verifier_log_sha256=run.sha(out / 'independent_verification.log'),
        numeric_policy='Only saved parent-control comparison uses predeclared rtol0,atol1e-12; all within-new-study zero/missing/default fallbacks remain exact.',
        maximum_parent_CSV_roundtrip_difference=maximum_parent_roundtrip_difference,
        immutable_study_artifact_sha256=before, predictions_selection_and_scored_protocol_unchanged=True)
    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
