"""Read-only replay of all original C2 control checks; old artifacts are untouched."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort2_crossed_response_transfer as run

OUT=run.ROOT/'out/cohort2_stimulus_affect'


def artifact_ledger():
    names=['study_plan.json','development_config.json','development_predictions.csv','development_cv.csv',
        'development_diagnostics.json','development_selection.json','verification.json','independent_verification.json']
    return {str((run.OUT/name).relative_to(run.ROOT)):run.allocated.old.sha(run.OUT/name) for name in names}


def verify_existing():
    out = run.OUT
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes()
    assert json.loads((out / 'verification.json').read_text())['passed']
    frame, manifest, matched = run.load()
    registry=json.loads((run.ROOT/'out/research_holdouts_v5.json').read_text())
    assert set(frame.participant_id)==set(registry['cohort2_allowed_development_ids'])
    assert set(frame.participant_id).isdisjoint(registry['cohort2_closed_confirmation_ids'])
    predictions = pd.read_csv(out / 'development_predictions.csv')
    assert len(predictions) == 724632 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id)
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    checked = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(checked) == len(predictions)
    np.testing.assert_array_equal(checked.target, checked.rating_arousal)
    records = json.loads((out / 'development_diagnostics.json').read_text())
    video_keys = run.allocated.old.policy.video_keys
    for pid, person in frame.groupby('participant_id'):
        record, allocation = records[pid], manifest[pid]
        assert record['allocation'] == allocation == matched[pid]['allocation']
        assert record['selected_markers'] == matched[pid]['selected_markers']
        train = frame.loc[~frame.participant_id.eq(pid)]
        train = train.loc[~np.isin(video_keys(train.video), video_keys(person.video))]
        assert len(train) == allocation['train_rows'] and train.participant_id.nunique() == allocation['train_ids']
        assert hashlib.sha256(train[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest() == allocation['training_keys_sha256']
        inner_records = []
        for inner_pid in sorted(train.participant_id.unique()):
            held = train.loc[train.participant_id.eq(inner_pid)]
            inner = train.loc[~train.participant_id.eq(inner_pid)]
            inner = inner.loc[~np.isin(video_keys(inner.video), video_keys(held.video))]
            inner_records.append({'participant_id': inner_pid, 'inner_train_rows': len(inner),
                'inner_train_ids': inner.participant_id.nunique(),
                'inner_training_keys_sha256': hashlib.sha256(inner[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest()})
        for base in ['assignment', 'combined', 'theme']:
            assert record[base]['inner_folds'] == inner_records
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
        first = allocation['selected_markers']['chronological']
        calibration_videos = video_keys(key.loc[first, 'video'])
        full_query = person.loc[~np.isin(video_keys(person.video), calibration_videos), 'start_marker'].tolist()
        for setting, table in predictions.loc[predictions.participant_id.eq(pid)].groupby('setting'):
            query = allocation['query_markers'] if setting == run.SHARED else full_query
            query_videos = set(video_keys(key.loc[query, 'video']))
            for name, head in table.groupby('model'):
                assert len(head) == len(query) and set(head.start_marker) == set(query)
                if name.startswith(run.PREFIX):
                    policy = name.removeprefix(run.PREFIX).split('__')[0]
                    markers = record['selected_markers'][policy]
                    assert len(markers) == len(set(markers)) == 10
                    assert set(video_keys(key.loc[markers, 'video'])).isdisjoint(query_videos)
    cached = run.controls()
    retained = predictions.loc[~predictions.model.str.startswith(run.PREFIX)]
    compared = retained.merge(cached, on=run.KEYS, validate='one_to_one', suffixes=('_actual', '_control'))
    assert len(compared) == len(retained) == len(cached) == 573812
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(compared[field + '_actual'], compared[field + '_control'], rtol=0, atol=1e-12)
    predictions['error'] = abs(predictions.target - predictions.prediction)
    scores = predictions.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(out / 'development_cv.csv')
    compared = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(compared) == len(scores) == len(saved) == 19040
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
        draws = np.random.default_rng(20261112).integers(0, 68, size=(10000, 68))
        low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        actual = [means[best], means[reference], delta.mean(), delta.mean() / means[reference], low, high]
        np.testing.assert_allclose(actual, [selected[name] for name in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert selected['improved_ids'] == improved and selected['ids'] == 68
        assert selected['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 68 >= .6 and low > 0)
        assert selected['large_development_gain'] == bool(delta.mean() / means[reference] >= .2)
        assert not selected['fresh_test_opened']
    result = {'passed': True, 'official_targets_checked': len(checked), 'scores_recomputed': len(scores),
        'all_outer_and_all_three_nuisance_inner_training_keys': True, 'all_query_sets_and_own_ten_video_exclusions': True,
        'default_vocabulary_training_only': True, 'theme_signatures_match_verified_predecessor': True,
        'retained_controls_within_1e_minus12_absolute': True, 'both_selected_means_intervals_and_gates_recomputed': True,
        'closed_or_reserved_ids_scored': False, 'source_hashes_unchanged': config['source_hashes'] == run.hashes()}
    assert result['source_hashes_unchanged']
    return result

def main():
    before=artifact_ledger()
    result=verify_existing()
    assert before==artifact_ledger()
    result.update(immutable_parent_artifacts_sha256=before,
        readonly_verifier_sha256=run.allocated.old.sha(Path(__file__)),
        original_verifier_sha256=run.allocated.old.sha(run.ROOT/'verify_cohort2_crossed_transfer.py'),
        no_parent_artifacts_written=True,new_method_performance_computed=False)
    with (OUT/'parent_control_verification.json').open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
