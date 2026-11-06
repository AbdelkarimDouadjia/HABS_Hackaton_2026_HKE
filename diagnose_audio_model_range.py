"""Query-label oracle bound on choosing one completed procedure per person.

This is NOT an evaluated predictor, gain, confidence interval or fresh-test gate.
It diagnoses the limits of this finite menu; mixtures/new functions may go lower.
"""
import json

import numpy as np
import pandas as pd

import cohort4_panns_cosine_study as run


def summarize(wide):
    assert not wide.isna().any().any() and np.isfinite(wide.to_numpy()).all()
    assert (wide.to_numpy() >= 0).all()
    fixed = wide.mean().idxmin()
    choices, oracle = wide.idxmin(axis=1), wide.min(axis=1)
    fixed_mae, oracle_mae = float(wide[fixed].mean()), float(oracle.mean())
    assert (oracle <= wide[fixed] + 1e-12).all() and oracle_mae <= fixed_mae + 1e-12
    return {'best_fixed_procedure': str(fixed), 'best_fixed_macro_mae': fixed_mae,
        'unattainable_query_label_oracle_mae': oracle_mae,
        'unattainable_relative_headroom_for_selecting_one_completed_procedure_per_ID':
            (fixed_mae - oracle_mae) / fixed_mae if fixed_mae else 0.,
        'participants': len(wide), 'completed_procedures': len(wide.columns)}, choices, oracle


def main():
    toy = pd.DataFrame({'a': [1., 3.], 'b': [3., 1.]}, index=['p', 'q'])
    checked, _, _ = summarize(toy)
    assert checked['best_fixed_macro_mae'] == 2. and checked['unattainable_query_label_oracle_mae'] == 1.
    assert checked['unattainable_relative_headroom_for_selecting_one_completed_procedure_per_ID'] == .5
    assert json.loads((run.OUT / 'independent_verification.json').read_text())['passed']
    config = json.loads((run.OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes() and run.prediction_proof()['passed']
    binding = json.loads((run.OUT / 'control_binding.json').read_text())
    assert binding['control_artifact_sha256'] == run.control_ledger()
    scores = pd.concat([run.controls(), pd.read_csv(run.OUT / 'development_cv.csv')], ignore_index=True)
    assert len(scores) == 64672 and not scores.duplicated(run.KEYS[:-1]).any()
    expected_ids = set(json.loads((run.OUT / 'development_diagnostics.json').read_text()))
    assert len(expected_ids) == 32 and set(scores.participant_id) == expected_ids
    summary, rows = {}, []
    for setting, group in scores.groupby('setting'):
        assert setting in [run.FULL, run.SHARED]
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        result, choices, oracle = summarize(wide)
        assert result['participants'] == 32
        summary[setting] = result
        for pid in wide.index:
            rows.append({'setting': setting, 'participant_id': pid,
                'best_fixed_procedure': result['best_fixed_procedure'],
                'fixed_procedure_mae': float(wide.loc[pid, result['best_fixed_procedure']]),
                'unattainable_oracle_choice_using_query_errors': choices[pid],
                'unattainable_oracle_mae': float(oracle[pid])})
    assert config['source_hashes'] == run.hashes() and run.prediction_proof()['passed']
    assert binding['control_artifact_sha256'] == run.control_ledger()
    report = {'diagnostic_source_sha256': run.sha(run.ROOT / 'diagnose_audio_model_range.py'),
        'latest_predictive_plan_sha256': run.sha(run.OUT / 'study_plan.json'),
        'scores_checked': len(scores), 'summary': summary,
        'analytic_toy_macro_oracle_test_passed': True, 'prediction_or_scored_source_changed': False,
        'uses_existing_DEVELOPMENT_query_errors_for_DIAGNOSTIC_only': True,
        'is_a_predictor_or_achieved_gain': False, 'fresh_test_gate_opened': False,
        'new_participant_outcomes_opened': False,
        'interpretation': 'Per-person posthoc choice reads query errors and cannot be deployed. It lower-bounds error only for choosing one of this finite completed menu separately for each ID. It does NOT bound new functions, within-person mixtures, or all possible emotion prediction. No independent/physiological gain claim.'}
    out = run.INPUT / 'completed_model_range'
    out.mkdir(exist_ok=True)
    for name in ['report.json', 'unattainable_oracle_by_id.csv']:
        if (out / name).exists():
            raise FileExistsError('Preserve the original diagnostic')
    pd.DataFrame(rows).to_csv(out / 'unattainable_oracle_by_id.csv', index=False)
    with (out / 'report.json').open('x') as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
