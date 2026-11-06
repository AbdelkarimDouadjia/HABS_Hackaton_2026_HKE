"""Independent saved-result checks for the personal theme covariance study."""
import json

import numpy as np
import pandas as pd

import cohort3_personal_theme_study as run


def main():
    out = run.OUT
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame, _ = run.old.load_development()
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == 136727 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id)
    assert predictions.prediction.between(1, 9).all() and np.isfinite(predictions.prediction).all()
    checked = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(checked) == len(predictions)
    np.testing.assert_array_equal(checked.target, checked.rating_arousal)
    diagnostic = json.loads((out / 'development_diagnostics.json').read_text())
    old_diagnostic = json.loads((run.old.OUT / 'development_diagnostics.json').read_text())
    manifest = json.loads((run.old.DATA.OUT / 'allocations.json').read_text())['folds']
    for pid, person in frame.groupby('participant_id'):
        record = diagnostic[pid]
        for name in ['inner_folds', 'residual_sha256', 'prior_sha256', 'allocation']:
            assert record[name] == old_diagnostic[pid][name]
        losses = record['training_macro_nll_without_constant']
        assert set(losses) == {str(share) for share in run.model.SHARES}
        assert np.isfinite(list(losses.values())).all()
        assert record['share'] == min(run.model.SHARES, key=lambda share: losses[str(share)])
        key = person.set_index('start_marker')
        old = manifest[pid]
        selected = {**old['selected_markers'], **{'matched_' + name: markers
            for name, markers in old_diagnostic[pid]['selected_markers'].items()}}
        old_video = run.old.policy.original.video_keys(key.loc[old['selected_markers']['chronological'], 'video'])
        chronological = run.old.DATA.model.context.context.chronological(person)
        all_video = run.old.policy.original.video_keys(chronological.video)
        full_query = chronological.loc[~np.isin(all_video, old_video), 'start_marker'].tolist()
        for setting, table in predictions.loc[predictions.participant_id.eq(pid)].groupby('setting'):
            query = old['query_markers'] if setting == run.SHARED else full_query
            query_video = set(run.old.policy.original.video_keys(key.loc[query, 'video']))
            for name, head in table.groupby('model'):
                assert len(head) == len(query) and set(head.start_marker) == set(query)
                if name.startswith(run.PREFIX):
                    strategy = name.removeprefix(run.PREFIX)
                    markers = selected[strategy]
                    assert len(markers) == len(set(markers)) == 10
                    assert set(run.old.policy.original.video_keys(key.loc[markers, 'video'])).isdisjoint(query_video)
    cached = run.controls()
    retained = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    merged = retained.merge(cached, on=run.KEYS, validate='one_to_one', suffixes=('_actual', '_control'))
    assert len(merged) == len(retained) == len(cached) == 135058
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_actual'], merged[field + '_control'], rtol=0, atol=1e-12)
    predictions['error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    merged = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(saved) == len(scores) == 9666
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-12)
    selections = json.loads((out / 'development_selection.json').read_text())
    for setting, table in scores.groupby('setting'):
        means = table.groupby('model').mae.mean()
        new = means.index.str.startswith(run.PREFIX)
        best, reference = means.loc[new].idxmin(), means.loc[~new].idxmin()
        selected = selections[setting]
        assert best == selected['model'] and reference == selected['baseline']
        wide = table.pivot(index='participant_id', columns='model', values='mae')
        delta = (wide[reference] - wide[best]).to_numpy()
        draws = np.random.default_rng(20261112).integers(0, 18, size=(10000, 18))
        low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        values = [means[best], means[reference], delta.mean(), delta.mean() / means[reference], low, high]
        np.testing.assert_allclose(values, [selected[name] for name in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert improved == selected['improved_ids'] and selected['ids'] == 18
        assert selected['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 18 >= .6 and low > 0)
        assert selected['large_development_gain'] == bool(delta.mean() / means[reference] >= .2)
        assert not selected['fresh_test_opened']
    result = {'passed': True, 'official_targets_checked': len(checked), 'scores_recomputed': len(scores),
        'unchanged_query_sets_and_own_ten_budgets': True, 'all_prior_and_nuisance_signatures_match_previous': True,
        'shares_selected_from_recorded_training_loss_only': True, 'cached_controls_within_1e_minus12_absolute': True,
        'both_selected_means_intervals_and_gates_recomputed': True,
        'source_hashes_unchanged': config['source_hashes'] == run.hashes(), 'closed_or_reserved_ids_scored': False}
    assert result['source_hashes_unchanged']
    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
