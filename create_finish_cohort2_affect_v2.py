"""Correct report metadata without altering the frozen predictive experiment."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort2_stimulus_affect'

HEADER='''"""Versioned C2 report completion; original predictive artifacts stay unchanged."""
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
    assert 'Ran 2 tests' in unit and '\\nOK\\n' in unit.replace('\\r\\n','\\n')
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

'''

FOOTER='''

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
'''


def main():
    path=ROOT/'cohort2_affect_mean_study.py';source=path.read_text(encoding='utf-8')
    parsed=ast.parse(source)
    functions={node.name:ast.get_source_segment(source,node) for node in parsed.body if isinstance(node,ast.FunctionDef)}
    result=[]
    for old,new in [('finalize','finalize_calculations_v2'),('independently_verified_selection','verify_selection_calculations_v2')]:
        text=functions[old].replace('def '+old+'():','def '+new+'():',1)
        for name in ['paired_comparisons','control_binding','development_selection','independent_verification']:
            text=text.replace(name+'.',name+'_v2.')
        expression="config['required_parent_control']['predictive_plan_sha256']"
        assert expression in text;text=text.replace(expression,'parent_plan_sha(config)')
        if old=='independently_verified_selection':
            tree=ast.parse(text);statement=tree.body[0].body[-1]
            assert isinstance(statement,ast.With)
            expression=ast.get_source_segment(text,statement.body[0].value.args[0])
            position=text.index("    with (OUT / 'independent_verification_v2.json')")
            text=text[:position]+'    return '+expression+'\n'
        result.append(text)
    target=HEADER+'\n\n\n'.join(result)+FOOTER;ast.parse(target)
    with (ROOT/'finish_cohort2_affect_v2.py').open('x',encoding='utf-8') as stream:stream.write(target)
    with (OUT/'finisher_source_reuse_v2.json').open('x') as stream:
        json.dump({'original_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'new_source_sha256':hashlib.sha256(target.encode()).hexdigest(),
            'materialized_functions':['finalize','independently_verified_selection'],
            'metadata_fix_only':'Redundant missing parent-plan field resolved using its existing frozen digest; versioned output names and provenance. Mathematical statements unchanged.'},stream,indent=2)


if __name__=='__main__':main()
