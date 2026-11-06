"""Development-only oracle bounds, explicitly not usable prediction results."""
import hashlib
import json

import numpy as np
import pandas as pd

import cohort4_token_mean_study as study


def bounds(target, predictions, people):
    target, predictions, people = np.asarray(target), np.asarray(predictions), np.asarray(people)
    assert predictions.shape[0] == len(target) == len(people) and np.isfinite(predictions).all()
    error = abs(target[:, None] - predictions)
    envelope = abs(target - np.clip(target, predictions.min(axis=1), predictions.max(axis=1)))
    assert np.all(envelope <= error.min(axis=1) + 1e-12)
    average = np.array([error[people == pid].mean(axis=0) for pid in np.unique(people)])
    optimistic = float(np.mean([envelope[people == pid].mean() for pid in np.unique(people)]))
    by_person = float(average.min(axis=1).mean())
    best_fixed = float(average.mean(axis=0).min())
    assert optimistic <= by_person + 1e-12 <= best_fixed + 2e-12
    return {'oracle_query_interval_lower_bound_mae': optimistic,
        'oracle_person_model_selection_mae': by_person, 'best_fixed_family_model_mae': best_fixed,
        'mean_prediction_range': float(np.ptp(predictions, axis=1).mean()),
        'median_prediction_range': float(np.median(np.ptp(predictions, axis=1)))}


def main():
    toy = bounds(np.array([2., 7.]), np.array([[1., 3.], [6., 8.]]), np.array(['a', 'b']))
    assert toy['oracle_query_interval_lower_bound_mae'] == 0 and toy['best_fixed_family_model_mae'] == 1
    path = study.OUT
    config = json.loads((path / 'development_config.json').read_text())
    assert config['source_hashes'] == study.hashes()
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((path / name).read_text())['passed']
    selected = json.loads((path / 'development_selection.json').read_text())
    data = pd.read_csv(path / 'development_predictions.csv')
    registry = json.loads((study.ROOT / 'out/research_holdouts_v5.json').read_text())
    assert set(data.participant_id) == set(registry['cohort4_allowed_development_ids'])
    analyses = []
    for setting in [study.FULL, study.SHARED]:
        group = data.loc[data.setting.eq(setting)]
        reference = group.loc[group.model.eq(selected[setting]['baseline'])].copy()
        reference['error'] = abs(reference.target - reference.prediction)
        baseline = float(reference.groupby('participant_id').error.mean().mean())
        np.testing.assert_allclose(baseline, selected[setting]['baseline_mae'], rtol=0, atol=1e-12)
        for strategy in ['chronological'] if setting == study.FULL else ['chronological', 'mse']:
            family = group.loc[group.model.str.startswith(study.PREFIX + strategy + '__') & group.model.str.endswith('__joint')]
            assert family.model.nunique() == 8
            keys = ['participant_id', 'start_marker']
            wide = family.pivot(index=keys, columns='model', values='prediction')
            assert family.groupby(keys).target.nunique().eq(1).all()
            target = family.drop_duplicates(keys).set_index(keys).loc[wide.index, 'target'].to_numpy()
            people = wide.index.get_level_values('participant_id').to_numpy()
            for subset in ['context_only', 'all_eight_joint_means']:
                columns = [c for c in wide if subset != 'context_only' or '__semantic__' in c or '__quality__' in c]
                result = bounds(target, wide[columns].to_numpy(), people)
                result.update(setting=setting, strategy=strategy, subset=subset, models=len(columns),
                    strongest_verified_baseline_mae=baseline,
                    maximum_envelope_relative_gain=1 - result['oracle_query_interval_lower_bound_mae'] / baseline,
                    envelope_allows20pct=bool(result['oracle_query_interval_lower_bound_mae'] <= .8 * baseline))
                analyses.append(result)
    result = {'status': 'oracle_diagnostic_NOT_a_predictor_or_verified_gain',
        'uses_development_query_targets': True, 'fresh_or_closed_ids_used': False,
        'interpretation': 'This deliberately uses query outcomes for impossible-oracle bounds, never for fitting or a claimed prediction. A mixture median of these same model distributions lies between their model medians. Passing the20pct envelope is necessary, not sufficient; this bound says nothing about new model families.',
        'analyses': analyses, 'source_sha256': hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()}
    (path / 'oracle_range_diagnostic.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
