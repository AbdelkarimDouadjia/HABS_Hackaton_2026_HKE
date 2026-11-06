"""Materialize the fixed conditional-cue model's complete 68-ID evaluation."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort2_context_affect/study'

HEAD='''"""Pre-task emotion-conditioned cue means on the fixed C2 development pool."""
import argparse
from datetime import datetime,timezone
import json
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import context_affect_readout as model
import cohort2_affect_mean_study as parent
import preflight_context_affect as contract
from report_continued_studies import comparisons

ROOT=parent.ROOT
PROTOTYPE=ROOT/'out/cohort2_context_affect'
OUT=PROTOTYPE/'study'
FULL,SHARED,KEYS,CORE=parent.FULL,parent.SHARED,parent.KEYS,parent.CORE
PREFIX='contextc2__'
NEW_ROWS,SCORE_ROWS,ALL_SCORES=965248,26112,66368
STRATEGIES=parent.STRATEGIES
sha=parent.sha
policy_data=parent.policy_data
score=parent.score
NOMINATION_SHA='2d8cafd00e8d17175d9a5e3d97935e62550d9ac10529352ceb0a15c07a16b4a2'


def nomination():
    assert sha(PROTOTYPE/'prototype_nomination.json')==NOMINATION_SHA
    note=json.loads((PROTOTYPE/'prototype_nomination.json').read_text())
    assert note['means']==json.loads(json.dumps(model.MEANS)) and note['styles']==model.STYLES
    for name in ['context_affect_readout.py','test_context_affect_readout.py','preflight_context_affect.py',
            'out/cohort2_context_affect/unit.log']:
        assert sha(ROOT/name)==note['source_hashes'][name]
    proof=json.loads((PROTOTYPE/'preflight.json').read_text())
    assert proof['passed'] and proof['nomination_sha256']==NOMINATION_SHA
    assert not proof['predictive_error_statistics_computed'] and not proof['reserved_outcomes_read']
    return note


def hashes():
    note=nomination();inherited=parent.hashes()
    assert json.loads((parent.OUT/'development_config.json').read_text())['source_hashes']==inherited
    actual={name:inherited[name] if name in inherited else sha(ROOT/name) for name in note['source_hashes']}
    assert actual==note['source_hashes']
    files=['cohort2_context_affect_study.py','create_context_affect_study_sources.py',
        'verify_context_affect_results.py','test_context_affect_study.py',
        'out/cohort2_context_affect/prototype_nomination.json','out/cohort2_context_affect/preflight.json',
        'out/cohort2_context_affect/study/verification_unit.log','out/cohort2_context_affect/study/source_reuse.json']
    return {**inherited,**actual,**{name:sha(ROOT/name) for name in files}}


def load():
    nomination()
    return parent.load()


def parent_finished_proof():
    note=nomination();actual=contract.parent_proof()
    assert actual==note['parent_artifacts_sha256']
    return actual


def controls():
    parent_finished_proof()
    earlier=parent.controls();latest=pd.read_csv(parent.OUT/'development_cv.csv')
    assert len(earlier)==19040 and len(latest)==21216
    result=pd.concat([earlier,latest],ignore_index=True)
    assert len(result)==40256 and not result.duplicated(KEYS[:-1]).any()
    return result


def control_ledger():
    note=nomination()
    return {**parent.control_ledger(),**{name:sha(ROOT/name) for name in note['parent_artifacts_sha256']}}


def required_parent_control():
    return {'predictive_plan_sha256':sha(parent.OUT/'study_plan.json'),'control_scores':40256,
        'version2_completion_sha256':sha(parent.OUT/'independent_verification_v2.json'),
        'report_only_finisher_protocol_sha256':sha(parent.OUT/'finisher_protocol_v2.json')}


def parent_name(strategy,style):
    return parent.PREFIX+strategy+'__semantic__'+style


def parent_predictions():
    wanted={parent_name(strategy,style) for strategy in STRATEGIES for style in model.STYLES}
    saved=pd.read_csv(parent.OUT/'development_predictions.csv')
    result=saved.loc[saved.model.isin(wanted),CORE].copy()
    assert len(result)==60328 and not result.duplicated(KEYS).any()
    return result


def candidate(name):
    return name.startswith(PREFIX) and any('__'+group+'_a' in name for group in ['intended','default'])


def preflight():
    unit=(OUT/'verification_unit.log').read_text()
    assert 'Ran 5 tests' in unit and '\\nOK\\n' in unit.replace('\\r\\n','\\n')
    result,diagnostics=evaluate(blind=True,pilot=True)
    assert len(diagnostics)==1 and result.model.nunique()==320
    frame,arrays,_,_=load();pid=next(iter(diagnostics));train,valid=policy_data.fold(frame,pid)
    from verify_context_affect_results import check_fold
    _,_,maximum=check_fold(sys.modules[__name__],train,valid,arrays,diagnostics[pid])
    assert len(controls())==40256
    with (OUT/'preflight.json').open('x') as stream:
        json.dump({'passed':True,'source_hashes':hashes(),'all64heads_each_of5allocations':True,
            'semantic4signatures_and_all4parentSEMpredictions_match':True,'raw_and_calibrated_query_blinds':True,
            'all_outer_inner_geometry_vocab_and_weighted_regression_oracles_passed':True,
            'maximum_independent_raw_mean_difference':maximum,'predictive_error_statistics_computed':False},stream,indent=2)


def plan():
    assert json.loads((OUT/'preflight.json').read_text())['source_hashes']==hashes()
    note=nomination()
    config={'source_hashes':hashes(),'environment':policy_data.environment(),
        'prototype_nomination_sha256':NOMINATION_SHA,'full_preflight_sha256':sha(OUT/'preflight.json'),
        'hypothesis':note['hypothesis'],'features':note['features'],'design':note['design'],
        'regression':note['regression'],'priors':note['priors'],'fallback':note['fallback'],
        'geometry_audit':note['geometry_audit'],'controls':note['controls'],
        'means':model.MEANS,'styles':model.STYLES,'development_ids':68,'development_rows':3507,'unique_clips':251,
        'queries':{FULL:2827,SHARED:2451},'allocations':STRATEGIES,
        'new_prediction_rows':NEW_ROWS,'new_score_rows':SCORE_ROWS,'all_score_rows':ALL_SCORES,
        'required_parent_control':required_parent_control(),
        'primary_candidates':'Only intended_a*/default_a* conditional cue means under4styles; allglobal/offset/SEMheads are controls.',
        'verification':'Full68refit and3realqueryblinds; independentALLouter+inner featuregeometry/vocab/counts, allweightednormal-equation rawmeans via square-root weights/generalLU, allfullmeanOOFresidualSHAs; officialtargets/outer+innerID+allvideo keys/5own10budgets/querysets/exactfallbacks/SEM4SHA+60328parentSEMpredictions/scores/own+controlledgers/strongestbaseline/pairedCI/unroundedgates.',
        'numerical_tolerances':{'geometry_absolute':1e-12,'independent_raw_mean_absolute':1e-8,
            'external_csv_absolute':1e-12,'internal_fallback':'exact'},
        'gate':{'minimum_gain':.01,'minimum_fraction_improved_ids':.6,'ci_above_zero':True},
        'large_gain_relative':.2,'fresh_test_opened':False,'scope':note['scope'],
        'limits':note['limits']+' Offset variance matching is nominal for nine varying standardized cues; degeneracy or missing-group subfits can change their relative marginal variance. Groupings can overlap; no identified causal effect.'}
    # Catch missing reporting metadata before any new performance is computed.
    assert config['required_parent_control']['predictive_plan_sha256']==sha(parent.OUT/'study_plan.json')
    assert config['required_parent_control']['control_scores']==40256
    with (OUT/'study_plan.json').open('x') as stream:json.dump(config,stream,indent=2)
    print('Frozen conditional-cue full predictive plan',sha(OUT/'study_plan.json'),flush=True)


def independently_verified_predictions():
    from verify_context_affect_results import verify_predictions
    report=verify_predictions(sys.modules[__name__])
    with (OUT/'independent_prediction_verification.json').open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2),flush=True)

'''

TESTS='''import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
import cohort2_context_affect_study as m


class ContextStudyChecks(unittest.TestCase):
    def test_failed_parent_proof_rejects_before_score_read(self):
        with patch.object(m,'nomination',return_value={'parent_artifacts_sha256':{}}), \\
                patch.object(m.contract,'parent_proof',side_effect=AssertionError('unverified parent')), \\
                patch.object(m.pd,'read_csv') as reader:
            with self.assertRaises(AssertionError):m.controls()
            reader.assert_not_called()

    def test_changed_parent_ledger_rejects_before_score_read(self):
        with patch.object(m,'nomination',return_value={'parent_artifacts_sha256':{'score':'before'}}), \\
                patch.object(m.contract,'parent_proof',return_value={'score':'after'}),patch.object(m.pd,'read_csv') as reader:
            with self.assertRaises(AssertionError):m.controls()
            reader.assert_not_called()

    def test_changed_new_scores_cannot_reuse_prediction_proof(self):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='context_own_',dir=base) as folder:
            directory=Path(folder).resolve();assert directory.parent==base
            with patch.object(m,'OUT',directory):
                for name in ['study_plan.json','development_config.json','development_predictions.csv',
                        'development_cv.csv','development_diagnostics.json','verification.json']:
                    (directory/name).write_text('synthetic artifact')
                (directory/'independent_prediction_verification.json').write_text(json.dumps({'passed':True,
                    'immutable_prediction_artifacts_sha256':m.prediction_ledger()}))
                self.assertTrue(m.prediction_proof()['passed'])
                (directory/'development_cv.csv').write_text('changed after audit')
                with self.assertRaises(AssertionError):m.prediction_proof()

    def test_independent_all_mean_geometry_weighting_and_fallback_oracle(self):
        from test_acoustic_mean_readout import data
        import verify_context_affect_results as check
        with threadpool_limits(limits=1):
            train,valid,arrays=data();valid=valid.copy();valid.loc[11,'pre_default']='unseen-pre-task'
            actual,available,fallback,geometry=m.model.mean_details(train,valid.drop(columns='rating_arousal'),arrays)
            expected,a,b,g=check.means_oracle(train,valid.drop(columns='rating_arousal'),arrays,m.model)
            check.check_geometry(geometry,g)
            for name in m.model.MEANS:
                np.testing.assert_allclose(actual[name],expected[name],rtol=0,atol=1e-10)
                np.testing.assert_array_equal(available[name],a[name])
                np.testing.assert_array_equal(fallback[name],b[name])

    def test_required_reporting_metadata_present_and_bound(self):
        value=m.required_parent_control()
        self.assertEqual(value['control_scores'],40256)
        self.assertEqual(value['predictive_plan_sha256'],m.sha(m.parent.OUT/'study_plan.json'))
        self.assertEqual(value['version2_completion_sha256'],m.sha(m.parent.OUT/'independent_verification_v2.json'))


if __name__=='__main__':unittest.main()
'''


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path=ROOT/'cohort2_affect_mean_study.py';source=path.read_text(encoding='utf-8')
    tree=ast.parse(source)
    functions={node.name:ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef)}
    evaluate=functions['evaluate']
    evaluate=evaluate.replace("sources=['cohort2_affect_mean_study.py','affect_mean_readout.py','acoustic_mean_readout.py']",
        "sources=['cohort2_context_affect_study.py','context_affect_readout.py','verify_context_affect_results.py']")
    evaluate=evaluate.replace("expected=semantic_record(historic[pid])","expected=historic[pid]['models']['semantic']")
    evaluate=evaluate.replace("for style in ['intended','joint']:","for style in model.STYLES:")
    evaluate=evaluate.replace("'C2 fixed affect'","'C2 conditional cue'")
    selected=['development','audit','prediction_ledger','prediction_proof','finalize','independently_verified_selection','sequence']
    pieces=[evaluate]
    for name in selected:
        value=functions[name]
        if name in ['finalize','independently_verified_selection']:value=value.replace('19040','40256')
        pieces.append(value)
    target=HEAD+'\n\n\n'.join(pieces)+'\n\n\n'+source[source.index("if __name__ == '__main__':"):]
    ast.parse(target);ast.parse(TESTS)
    with (ROOT/'cohort2_context_affect_study.py').open('x',encoding='utf-8') as stream:stream.write(target)
    with (ROOT/'test_context_affect_study.py').open('x',encoding='utf-8') as stream:stream.write(TESTS)
    with (OUT/'source_reuse.json').open('x') as stream:
        json.dump({'source':str(path.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'materialized_functions':['evaluate',*selected],'ordinary_new_source_no_runtime_parent_mutation':True,
            'changes':'Frozen64headprototype, V2finishedparent40256scores, all4SEMstyles;965248pred/26112scores ->66368. NewALLouter+inner geometry/weightedLU oracle; requiredparentreportmetadata explicit beforeperformance.'},stream,indent=2)


if __name__=='__main__':main()
