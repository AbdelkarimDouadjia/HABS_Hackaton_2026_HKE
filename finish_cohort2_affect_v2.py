"""Versioned C2 report completion; original predictive artifacts stay unchanged."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort2_affect_mean_study as run

ROOT,OUT=run.ROOT,run.OUT
FULL,SHARED,KEYS=run.FULL,run.SHARED,run.KEYS
PREFIX,NEW_ROWS,SCORE_ROWS,ALL_SCORES=run.PREFIX,run.NEW_ROWS,run.SCORE_ROWS,run.ALL_SCORES
sha,hashes=run.sha,run.hashes
controls,control_ledger,prediction_proof=run.controls,run.control_ledger,run.prediction_proof
comparisons,candidate=run.comparisons,run.candidate
PROTOCOL=OUT/'finisher_protocol_v2.json'
FROZEN_PLAN_SHA='b810717463e04b97a9c8d4fcfa5be677854ecbaef3ac3ddf770daf08a33e05e4'


def parent_plan_sha(config):
    # The parent plan was already bound by digest; only its redundant metadata field was omitted.
    path=run.parent.OUT/'study_plan.json'
    key=str(path.relative_to(ROOT))
    expected=config['source_hashes'][key]
    assert sha(path)==expected
    return expected


def original_ledger():
    names=['independent_prediction_verification.json','sequence_state.json','sequence.log',
        'finalize.log','control_binding.json','paired_comparisons.csv']
    return {**run.prediction_ledger(),**{name:sha(OUT/name) for name in names}}


def own_hashes():
    names=['finish_cohort2_affect_v2.py','create_finish_cohort2_affect_v2.py',
        'test_cohort2_affect_finisher_v2.py','out/cohort2_stimulus_affect/finisher_unit_v2.log',
        'out/cohort2_stimulus_affect/finisher_source_reuse_v2.json']
    return {name:sha(ROOT/name) for name in names}


def prepare():
    unit=(OUT/'finisher_unit_v2.log').read_text()
    assert 'Ran 2 tests' in unit and '\nOK\n' in unit.replace('\r\n','\n')
    config=json.loads((OUT/'development_config.json').read_text())
    assert sha(OUT/'study_plan.json')==sha(OUT/'development_config.json')==FROZEN_PLAN_SHA
    assert config['source_hashes']==hashes() and prediction_proof()['passed']
    assert 'required_parent_control' not in config
    assert (OUT/'control_binding.json').stat().st_size==0
    assert not (OUT/'development_selection.json').exists() and not (OUT/'independent_verification.json').exists()
    state=json.loads((OUT/'sequence_state.json').read_text())
    assert state['stage']=='failed' and state['failed_stage']=='finalize'
    note={'source_hashes':own_hashes(),'original_artifacts_sha256':original_ledger(),
        'frozen_predictive_plan_sha256':FROZEN_PLAN_SHA,'parent_predictive_plan_sha256':parent_plan_sha(config),
        'repair':'Only derive the omitted parent-plan metadata from its existing frozen source_hashes binding. Preserve original emptycontrol_binding/failurelog/state; write version2 reporting artifacts.',
        'selection_math':'Exact materialized frozen finalize/independently_verified_selection functions; no changed candidates, predictions, scores, controls, RNG, bootstrap, thresholds or gates.',
        'new_training_or_prediction':False,'new_reserved_outcome_exposure':False}
    with PROTOCOL.open('x') as stream:json.dump(note,stream,indent=2)
    print('Frozen report-only finisher v2',sha(PROTOCOL),flush=True)


def validate():
    note=json.loads(PROTOCOL.read_text())
    assert note['source_hashes']==own_hashes() and note['original_artifacts_sha256']==original_ledger()
    assert sha(OUT/'study_plan.json')==sha(OUT/'development_config.json')==FROZEN_PLAN_SHA
    config=json.loads((OUT/'development_config.json').read_text())
    assert config['source_hashes']==hashes() and prediction_proof()['passed']
    assert note['parent_predictive_plan_sha256']==parent_plan_sha(config)
    return note

def finalize_calculations_v2():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and prediction_proof()['passed']
    prior = controls()
    ledger = control_ledger()
    scores = pd.read_csv(OUT / 'development_cv.csv')
    all_scores = pd.concat([prior, scores], ignore_index=True)
    assert len(all_scores) == ALL_SCORES and not all_scores.duplicated(KEYS[:-1]).any()
    paired = comparisons(all_scores, 'setting', lambda name: not candidate(name))
    paired = paired.loc[paired.model.str.startswith(PREFIX)]
    paired.to_csv(OUT / 'paired_comparisons_v2.csv', index=False)
    choices = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        choices[setting] = choice
    assert ledger == control_ledger() and config['source_hashes'] == hashes() and prediction_proof()['passed']
    with (OUT / 'control_binding_v2.json').open('x') as file:
        json.dump({'passed': True, 'parent_predictive_plan_sha256': parent_plan_sha(config),
            'historic_scores': 19040, 'control_artifact_sha256': ledger}, file, indent=2)
    with (OUT / 'development_selection_v2.json').open('x') as file:
        json.dump(choices, file, indent=2)
    print(json.dumps(choices, indent=2), flush=True)


def verify_selection_calculations_v2():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes()
    assert prediction_proof()['passed']
    binding = json.loads((OUT / 'control_binding_v2.json').read_text())
    assert binding['passed'] and binding['control_artifact_sha256'] == control_ledger()
    assert binding['parent_predictive_plan_sha256'] == parent_plan_sha(config)
    all_scores = pd.concat([controls(), pd.read_csv(OUT / 'development_cv.csv')], ignore_index=True)
    assert len(all_scores) == ALL_SCORES and not all_scores.duplicated(KEYS[:-1]).any()
    selected = json.loads((OUT / 'development_selection_v2.json').read_text())
    for setting, group in all_scores.groupby('setting'):
        means = group.groupby('model').mae.mean()
        mask = means.index.map(candidate)
        choice = selected[setting]; best, baseline = choice['model'], choice['baseline']
        assert best in means.index[mask] and baseline in means.index[~mask]
        assert means[best] <= means[mask].min() + 1e-12 and means[baseline] <= means[~mask].min() + 1e-12
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        assert len(wide) == 68 and wide.notna().all().all()
        delta = (wide[baseline] - wide[best]).to_numpy()
        indices = np.random.default_rng(20261112).integers(0, 68, size=(10000, 68))
        low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        np.testing.assert_allclose([means[best], means[baseline], delta.mean(), delta.mean() / means[baseline], low, high],
            [choice[name] for name in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert choice['ids'] == 68 and choice['improved_ids'] == improved
        assert choice['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 68 >= .6 and low > 0)
        assert choice['large_development_gain'] == bool(delta.mean() / means[baseline] >= .2) and not choice['fresh_test_opened']
    assert config['source_hashes'] == hashes() and binding['control_artifact_sha256'] == control_ledger() and prediction_proof()['passed']
    return {'passed': True, 'new_predictions_refit_and_independently_verified': NEW_ROWS,
            'new_scores': SCORE_ROWS, 'historic_control_scores': 19040,
            'parent_and_all_earlier_control_proofs_verified': True,
            'strongest_ALLcontrols_in_each_SAMEregime_verified': True,
            'selection_CIs_and_unrounded_gates_independently_recomputed': True,
            'source_and_control_artifact_hashes_unchanged': True, 'closed_or_reserved_ids_scored': False}


def finalize():
    validate()
    assert not any((OUT/name).exists() for name in ['paired_comparisons_v2.csv','control_binding_v2.json','development_selection_v2.json'])
    finalize_calculations_v2()
    assert (OUT/'paired_comparisons_v2.csv').read_bytes()==(OUT/'paired_comparisons.csv').read_bytes()
    validate()


def verify():
    note=validate()
    report=verify_selection_calculations_v2()
    validate()
    report.update(verifier_version=2,original_predictive_plan_sha256=FROZEN_PLAN_SHA,
        predictive_sources_config_model_predictions_scores_unchanged=True,
        original_reporting_failure_preserved=True,paired_comparisons_exact_original_bytes=True,
        finisher_protocol_sha256=sha(PROTOCOL),finisher_source_sha256=sha(Path(__file__)),
        immutable_original_artifacts_sha256=note['original_artifacts_sha256'],
        immutable_v2_selection_artifacts_sha256={name:sha(OUT/name) for name in
            ['paired_comparisons_v2.csv','control_binding_v2.json','development_selection_v2.json']})
    with (OUT/'independent_verification_v2.json').open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2),flush=True)


def sequence():
    state=OUT/'finisher_sequence_state_v2.json'
    if state.exists() or PROTOCOL.exists():raise FileExistsError('Do not duplicate this report-only finisher')
    for stage in ['prepare','finalize','verify']:
        value={'stage':stage,'updated_utc':datetime.now(timezone.utc).isoformat()}
        state.write_text(json.dumps(value,indent=2));print(json.dumps(value),flush=True)
        with (OUT/('finisher_'+stage+'_v2.log')).open('x',encoding='utf-8') as stream:
            result=subprocess.run([sys.executable,__file__,'--stage',stage],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            state.write_text(json.dumps({'stage':'failed','failed_stage':stage,'returncode':result.returncode},indent=2))
            raise RuntimeError('Finisher failed; preserve source and artifacts')
    assert json.loads((OUT/'independent_verification_v2.json').read_text())['passed']
    value={'stage':'completed_report_only_v2','updated_utc':datetime.now(timezone.utc).isoformat()}
    state.write_text(json.dumps(value,indent=2));print(json.dumps(value),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','finalize','verify','sequence'],required=True)
    with threadpool_limits(limits=1):
        {'prepare':prepare,'finalize':finalize,'verify':verify,'sequence':sequence}[parser.parse_args().stage]()
