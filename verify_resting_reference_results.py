"""Independent saved-output checks; full model refitting remains the study audit."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/resting_reference/study'


def video_key(value):
    return Path(str(value).replace('\\', '/')).name.casefold()


def run():
    config = json.loads((OUT / 'development_config.json').read_text())
    verification = json.loads((OUT / 'verification.json').read_text())
    assert verification['passed']
    for name, digest in config['source_hashes'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    predictions = pd.read_csv(OUT / 'development_predictions.csv')
    scores = pd.read_csv(OUT / 'development_cv.csv')
    choices = json.loads((OUT / 'development_selection.json').read_text())
    registry = json.loads((ROOT / 'out/research_holdouts_v3.json').read_text())
    plan = json.loads((ROOT / 'cohort4_protocol.json').read_text())
    allowed = set(plan['development_ids'])
    forbidden = set(registry['cohort2_closed_confirmation_ids'] + registry['cohort4_closed_confirmation_ids'] + registry['cohort3_reserved_ids'])
    assert set(predictions.participant_id) == allowed and allowed.isdisjoint(forbidden)
    raw = pd.read_csv(ROOT / 'sample/labels_train.csv',
        usecols=['participant_id', 'day', 'start_marker', 'rating_arousal', 'video'], dtype='string')
    raw = raw.loc[raw.participant_id.isin(allowed) & pd.to_numeric(raw.day).eq(1)].copy()
    for name in ['start_marker', 'rating_arousal']:
        raw[name] = pd.to_numeric(raw[name], errors='raise')
    aligned = predictions.merge(raw[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(aligned) == len(predictions) == 784641
    np.testing.assert_array_equal(aligned.target, aligned.rating_arousal)
    assert predictions.prediction.between(1, 9).all()
    trials = pd.read_csv(ROOT / 'out/cohort4/prestimulus/development_trials.csv')
    assert len(trials) == 1427 and set(trials.participant_id) == allowed
    manifest = json.loads((ROOT / 'out/calibration_policy/cohort4/allocations.json').read_text())
    primary_queries, secondary_queries = 0, 0
    for pid, valid in trials.groupby('participant_id'):
        valid = valid.sort_values(['start_s', 'start_marker'])
        first = valid.iloc[:10]
        full = set(valid.iloc[10:].loc[~valid.video.iloc[10:].isin(first.video), 'start_marker'])
        allocation = manifest['folds'][pid]
        union = set()
        for policy, markers in allocation['selected_markers'].items():
            own = valid.loc[valid.start_marker.isin(markers)]
            assert len(own) == 10
            union.update(own.video.map(video_key))
        common = set(valid.loc[~valid.video.map(video_key).isin(union), 'start_marker'])
        assert common == set(allocation['query_markers'])
        primary_queries += len(full)
        secondary_queries += len(common)
        for setting, expected in [('chronological10_full', full), ('coverage10_common', common)]:
            subset = predictions.loc[predictions.participant_id.eq(pid) & predictions.setting.eq(setting)]
            assert subset.model.nunique() == 403
            for _, head in subset.groupby('model'):
                assert not head.start_marker.duplicated().any() and set(head.start_marker) == expected
    assert (primary_queries, secondary_queries) == (1106, 841)
    independent = abs(predictions.target - predictions.prediction).groupby(
        [predictions.participant_id, predictions.setting, predictions.model]).mean().rename('independent').reset_index()
    matched = scores.merge(independent, on=['participant_id', 'setting', 'model'], validate='one_to_one')
    assert len(matched) == len(scores) == 25792
    np.testing.assert_allclose(matched.mae, matched.independent, rtol=0, atol=1e-12)
    for setting, choice in choices.items():
        wide = matched.loc[matched.setting.eq(setting)].pivot(index='participant_id', columns='model', values='independent')
        delta = (wide[choice['baseline']] - wide[choice['model']]).to_numpy()
        bootstrap = np.random.default_rng(20261112).integers(0, len(wide), size=(10000, len(wide)))
        ci = np.quantile(delta[bootstrap].mean(axis=1), [.025, .975])
        np.testing.assert_allclose([choice['model_mae'], choice['baseline_mae'], choice['gain'], choice['ci_low'], choice['ci_high']],
            [wide[choice['model']].mean(), wide[choice['baseline']].mean(), delta.mean(), *ci], rtol=0, atol=1e-12)
        assert choice['improved_ids'] == int((delta > 1e-12).sum())
    result = {'passed': True, 'official_targets_verified': len(predictions), 'scores_recomputed': len(scores),
        'every_model_same_query_keys': True, 'own_ten_and_video_union_verified': True,
        'selection_means_and_intervals_recomputed': True, 'source_hashes_unchanged': True,
        'closed_reserved_excluded': True, 'limits': 'Saved-output verification, not independent scientific confirmation.'}
    (OUT / 'independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
