"""Check uncalibrated semantic baselines on full-first10 and shared query regimes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort3_prior_study as previous

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/semantic_controls'


def run():
    assert json.loads((previous.OUT / 'verification.json').read_text())['passed']
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    source_hashes = {**previous.hashes(), 'cohort3_semantic_controls.py': previous.data.sha(Path(__file__))}
    manifest = json.loads((previous.OUT / 'allocations.json').read_text())
    frame, data_verified = previous.data.load_data()
    people = sorted(frame.participant_id.unique())
    records = []
    for pid in people:
        train, valid = previous.fold(frame, pid)
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        zero = previous.model.context.predict(train, hidden)['zero']
        calibrated = previous.model.predict(train, hidden)
        if pid in [people[0], people[len(people) // 2], people[-1]]:
            flipped = valid.copy()
            flipped.rating_arousal = 10 - valid.rating_arousal.to_numpy()
            other = previous.model.context.predict(train, flipped)['zero']
            for name in zero:
                np.testing.assert_array_equal(zero[name], other[name])
        full = np.arange(10, len(valid))[previous.hierarchy.style.query_mask(valid, 10)]
        query_markers = manifest['folds'][pid]['query_markers']
        shared = valid.index[valid.start_marker.isin(query_markers)].to_numpy()
        models = {'population__' + name: values for name, values in zero.items()}
        for name, values in calibrated.items():
            whole = np.full(len(valid), np.nan)
            whole[full] = values
            models['chronological__' + name] = whole
        for setting, indices in [('chronological10_full', full), ('fourpolicy_common', shared)]:
            for name, values in models.items():
                pred = values[indices]
                assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                for (_, trial), value in zip(valid.iloc[indices].iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('C3semantic control', pid, flush=True)
    predictions = pd.DataFrame(records)
    scores = abs(predictions.target - predictions.prediction).groupby(
        [predictions.participant_id, predictions.setting, predictions.model]).mean().rename('mae').reset_index()
    old = pd.read_csv(previous.OUT / 'development_predictions.csv')
    shared = predictions.loc[predictions.setting.eq('fourpolicy_common') & predictions.model.str.startswith('chronological__')]
    joined = shared.merge(old.loc[old.policy.eq('chronological')],
        on=['participant_id', 'model', 'start_marker'], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(joined) == len(shared) == 49 * manifest['config']['common_queries']
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(joined[field + '_new'], joined[field + '_old'], rtol=0, atol=1e-10)
    assert source_hashes == {**previous.hashes(), 'cohort3_semantic_controls.py': previous.data.sha(Path(__file__))}
    OUT.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUT / 'predictions.csv', index=False)
    scores.to_csv(OUT / 'scores.csv', index=False)
    summary = scores.groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'summary.csv', index=False)
    verified = {'passed': True, 'source_hashes': source_hashes, 'data_verification': data_verified,
        'matched_old_chronological_predictions': len(joined), 'population_calibration_target_flip_ids': [people[i] for i in [0, len(people) // 2, -1]],
        'queries': {setting: len(group[['participant_id', 'start_marker']].drop_duplicates()) for setting, group in predictions.groupby('setting')},
        'allC3reserve8_unscored': True, 'scope': 'Diagnostic development baselines; full-first10 and four-policy-common are distinct target sets. No large or independent improvement claim.'}
    (OUT / 'verification.json').write_text(json.dumps(verified, indent=2))
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(6).to_string(index=False), flush=True)
    print(json.dumps({key: value for key, value in verified.items() if key not in ['source_hashes', 'data_verification']}, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
