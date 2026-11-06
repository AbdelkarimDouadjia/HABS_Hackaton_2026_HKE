"""Materialize verified study mechanics for the new four-head personal metric."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'out/cohort4/stimulus_affect/personal_metric/study'

HEAD = '''"""Personal affect covariance, original C4 development IDs and fixed queries."""
import argparse
from datetime import datetime,timezone
import json
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import personal_affect_metric as model
import cohort4_affect_mean_study as parent
from report_continued_studies import comparisons

ROOT,INPUT=parent.ROOT,parent.INPUT
PROTOTYPE=INPUT/'personal_metric'
OUT=PROTOTYPE/'study'
linear=parent.linear
PREFIX='personal_affect__'
FULL,SHARED,KEYS,CORE=parent.FULL,parent.SHARED,parent.KEYS,parent.CORE
NEW_ROWS,SCORE_ROWS,ALL_SCORES=11152,384,71776
sha=parent.sha
NOMINATION_SHA='00fa56fb6c40bdf94ab2aa8545668be5bd26c7534a5aa83f5ce9d69e503ecd28'


def nomination():
    assert sha(PROTOTYPE/'prototype_nomination.json')==NOMINATION_SHA
    note=json.loads((PROTOTYPE/'prototype_nomination.json').read_text())
    assert note['heads']==model.HEADS and note['dimension']==model.DIMENSION
    assert note['iterations']==model.ITERATIONS and note['diagonal_shrinkage']==model.SHRINK
    assert note['strengths']==model.signal.STRENGTHS
    for name in ['personal_affect_metric.py','test_personal_affect_metric.py','preflight_personal_affect_metric.py',
            'out/cohort4/stimulus_affect/personal_metric/unit.log']:
        assert sha(ROOT/name)==note['source_hashes'][name]
    proof=json.loads((PROTOTYPE/'preflight.json').read_text())
    assert proof['passed'] and proof['nomination_sha256']==NOMINATION_SHA
    assert not proof['predictive_error_statistics_computed'] and not proof['reserved_outcomes_read']
    return note


def hashes():
    note=nomination();inherited=parent.hashes()
    assert json.loads((parent.OUT/'development_config.json').read_text())['source_hashes']==inherited
    bound={name:inherited[name] if name in inherited else sha(ROOT/name) for name in note['source_hashes']}
    assert bound==note['source_hashes']
    files=['cohort4_personal_affect_study.py','verify_personal_affect_results.py',
        'create_personal_affect_study_sources.py','test_personal_affect_study.py',
        'out/cohort4/stimulus_affect/personal_metric/prototype_nomination.json',
        'out/cohort4/stimulus_affect/personal_metric/preflight.json',
        'out/cohort4/stimulus_affect/personal_metric/study/verification_unit.log',
        'out/cohort4/stimulus_affect/personal_metric/study/source_reuse.json']
    return {**inherited,**bound,**{name:sha(ROOT/name) for name in files}}


def load():
    nomination()
    frame,arrays,manifest,transfer=parent.load()
    registry=json.loads((ROOT/'out/research_holdouts_v5.json').read_text())
    assert set(frame.participant_id)==set(registry['cohort4_allowed_development_ids'])
    assert set(frame.participant_id).isdisjoint(registry['cohort4_closed_confirmation_ids'])
    assert set(frame.participant_id).isdisjoint(registry['cohort4_reserved_ids'])
    assert len(frame)==1427 and len(manifest)==32
    return frame,arrays,manifest,transfer


def parent_name(strategy):
    return parent.PREFIX+strategy+'__semantic__joint'


def parent_predictions():
    assert parent.prediction_proof()['passed']
    saved=pd.read_csv(parent.OUT/'development_predictions.csv')
    result=saved.loc[saved.model.isin([parent_name(s) for s in ['chronological','mse']]),CORE].copy()
    assert len(result)==2788 and not result.duplicated(KEYS).any()
    return result


def candidate(name):
    return name.startswith(PREFIX) and name.endswith('__learned')


def evaluate(blind=False,pilot=False):
    frame,arrays,manifest,transfer=load()
    inherited=json.loads((parent.OUT/'development_diagnostics.json').read_text())
    saved=parent_predictions()
    sources=['cohort4_personal_affect_study.py','personal_affect_metric.py','personal_signal_kernel.py']
    guard={name:sha(ROOT/name) for name in sources}
    people=sorted(frame.participant_id.unique());records=[];diagnostics={}
    for pid in people[:1] if pilot else people:
        assert guard=={name:sha(ROOT/name) for name in sources}
        tick=time.monotonic();train,valid=linear.policy_data.fold(frame,pid)
        assert model.content.key_sha(train)==manifest[pid]['training_keys_sha256']
        bank,diagnostic=model.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
        for key in ['raw_sha256','residual_sha256','reference_sha256','joint_covariance_sha256']:
            assert diagnostic[key]==inherited[pid]['models']['semantic'][key]
        check=blind and pid in [people[0],people[len(people)//2],people[-1]]
        if check:
            poison=valid.copy();poison.rating_arousal='unread query outcome'
            alternate=model.personal.semantic_prediction(train,poison,'combined')
            np.testing.assert_array_equal(bank['raw'],alternate)
        lookup={int(marker):i for i,marker in enumerate(valid.start_marker)}
        common=np.asarray([lookup[int(marker)] for marker in manifest[pid]['query_markers']])
        full=np.arange(10,len(valid))[model.personal.old.hierarchy.style.query_mask(valid,10)]
        diagnostic.update(allocation=manifest[pid],selected_markers={})
        for strategy in ['chronological','mse']:
            markers=transfer[pid]['selected_markers'][strategy]
            chosen=np.asarray([lookup[int(marker)] for marker in markers])
            assert len(chosen)==len(set(chosen))==10
            assert set(model.content.video_keys(valid.video.iloc[chosen])).isdisjoint(model.content.video_keys(valid.video.iloc[common]))
            ordered,positions=linear.policy_data.policy.ordered(valid,chosen)
            hidden=ordered.copy();hidden.loc[10:,'rating_arousal']=np.nan
            values=model.predictions(hidden,positions,bank)
            if check:
                alternate=model.predictions(ordered,positions,bank)
                for name in values:np.testing.assert_array_equal(values[name],alternate[name])
            diagnostic['selected_markers'][strategy]=markers
            query_lookup={int(position):i for i,position in enumerate(positions[10:])}
            for setting,query in [(SHARED,common)]+([(FULL,full)] if strategy=='chronological' else []):
                take=[query_lookup[int(position)] for position in query]
                old=saved.loc[saved.participant_id.eq(pid)&saved.setting.eq(setting)&saved.model.eq(parent_name(strategy))].set_index('start_marker')
                assert len(old)==len(query)
                np.testing.assert_allclose(values['joint'][take],old.loc[valid.start_marker.iloc[query],'prediction'],rtol=0,atol=1e-12)
                for name,prediction in values.items():
                    for (_,trial),value in zip(valid.iloc[query].iterrows(),prediction[take]):
                        records.append({'participant_id':pid,'setting':setting,'model':PREFIX+strategy+'__'+name,
                            'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        diagnostics[pid]=diagnostic
        print('Personal affect','preflight' if pilot else 'replay' if blind else 'development',pid,
            'seconds',round(time.monotonic()-tick,1),flush=True)
    result=pd.DataFrame(records)
    if not pilot:assert len(result)==NEW_ROWS and not result.duplicated(KEYS).any()
    return result,diagnostics


def preflight():
    unit=(OUT/'verification_unit.log').read_text()
    assert 'Ran 4 tests' in unit and '\\nOK\\n' in unit.replace('\\r\\n','\\n')
    result,diagnostics=evaluate(blind=True,pilot=True)
    assert result.model.nunique()==8 and len(diagnostics)==1
    frame,arrays,_,_=load();pid=next(iter(diagnostics))
    train,valid=linear.policy_data.fold(frame,pid)
    from verify_personal_affect_results import check_fold
    numeric=check_fold(sys.modules[__name__],train,valid,arrays,diagnostics[pid])
    assert len(controls())==71392
    with (OUT/'preflight.json').open('x') as stream:
        json.dump({'passed':True,'source_hashes':hashes(),'all4heads_each_allocation':True,
            'all_semantic_parent_signatures_and_joint_predictions_match':True,
            'raw_and_calibrated_query_blinds':True,'independent_covariance_evidence_check':numeric,
            'predictive_error_statistics_computed':False},stream,indent=2)


def plan():
    assert json.loads((OUT/'preflight.json').read_text())['source_hashes']==hashes()
    note=nomination()
    config={'source_hashes':hashes(),'environment':linear.policy_data.environment(),
        'prototype_nomination_sha256':NOMINATION_SHA,'full_preflight_sha256':sha(OUT/'preflight.json'),
        'hypothesis':note['hypothesis'],'heads':model.HEADS,'main_candidate':'learned',
        'development_ids':32,'development_rows':1427,'unique_clips':244,
        'queries':{FULL:1106,SHARED:841},'new_prediction_rows':NEW_ROWS,'new_score_rows':SCORE_ROWS,
        'features':note['features'],'base':note['base'],'metric':note['metric'],
        'selection':note['selection'],'prediction':note['prediction'],'controls':note['controls'],
        'required_parent_control':{'predictive_plan_sha256':sha(parent.OUT/'study_plan.json'),'control_scores':71392},
        'verification':'Full32refit and3realblinds; independentofficialtargets/outer+innerID/everyvideo/own10/querysets/parentSEM4SHA+jointprediction/fallbacks. IndependentlyrebuildTRAINgeometry/nestedresiduals/priors; LU/slogdet sufficientstats, all20weightedmixtureEMupdates, allstrength-evidence sums. Ownpredictionledger andALLparentcontrolartifactledger. Independentstrongestcontrols/pairedCI/unroundedgates.',
        'numerical_tolerances':{'coordinate_absolute':1e-12,'stats_rtol':1e-9,'stats_atol':1e-8,
            'metric_and_EM_trace_absolute':1e-9,'validation_kernel_absolute':1e-8,
            'pertrial_evidence_absolute':1e-8,'independent_argmax_allowance':2e-8,
            'external_csv_absolute':1e-12,'internal_fallback':'exact'},
        'gate':{'minimum_gain':.01,'minimum_fraction_improved_ids':.6,'ci_above_zero':True},
        'large_gain_relative':.2,'fresh_test_opened':False,'scope':note['scope'],'limits':note['limits']}
    with (OUT/'study_plan.json').open('x') as stream:json.dump(config,stream,indent=2)
    print('Frozen personal affect predictive plan',sha(OUT/'study_plan.json'),flush=True)


def independently_verified_predictions():
    from verify_personal_affect_results import verify_predictions
    report=verify_predictions(sys.modules[__name__])
    with (OUT/'independent_prediction_verification.json').open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2),flush=True)

'''


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source_path=ROOT/'cohort4_affect_mean_study.py'
    source=source_path.read_text(encoding='utf-8');tree=ast.parse(source)
    functions={node.name:ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef)}
    selected=['controls','control_ledger','development','audit','prediction_ledger','prediction_proof',
        'finalize','independently_verified_selection','sequence']
    pieces=[]
    for name in selected:
        value=functions[name]
        if name=='controls':value=value.replace('66400','71392').replace('64672','66400').replace('1728','4992')
        if name in ['finalize','independently_verified_selection']:value=value.replace('66400','71392')
        pieces.append(value)
    target=HEAD+'\n\n\n'.join(pieces)+'\n\n\n'+source[source.index("if __name__ == '__main__':"):]
    ast.parse(target)
    with (ROOT/'cohort4_personal_affect_study.py').open('x',encoding='utf-8') as stream:stream.write(target)
    unit=(ROOT/'test_affect_study_controls.py').read_text().replace('cohort4_affect_mean_study','cohort4_personal_affect_study')
    unit=unit[:unit.index("if __name__ == '__main__':")]
    unit+='''class IndependentMetricOracleChecks(unittest.TestCase):
    def test_covariance_updates_and_noise_evidence_against_separate_oracle(self):
        import numpy as np
        from threadpoolctl import threadpool_limits
        import verify_personal_affect_results as check
        with threadpool_limits(limits=1):
            rng=np.random.default_rng(20261113);cases=[]
            for n in [10,13,19]:
                x=rng.normal(size=(n,3));u=rng.normal(size=(n,2))
                cases.append({'x':x,'base':u@u.T*.1,'residual':rng.normal(size=n),
                    'profile':rng.uniform(.6,1.5,size=n),'noise':np.array([.2,1.8]),'weights':np.array([.3,.7])})
            actual,trace=m.model.fit_metric(cases)
            oracle,other=check.metric_oracle(cases,m.model)
            np.testing.assert_allclose(actual,oracle,rtol=0,atol=1e-10)
            np.testing.assert_allclose(trace,other,rtol=0,atol=1e-10)
            for case in cases:
                covariance=case['base']+case['x']@actual@case['x'].T
                expected=m.model.signal.log_evidence(covariance,case['residual'],case['profile'],case['noise'],case['weights'])
                result=check.independent_log_evidence(covariance,case['residual'],case['profile'],case['noise'],case['weights'])
                self.assertAlmostEqual(result,expected,places=11)


if __name__=='__main__':
    unittest.main()
'''
    with (ROOT/'test_personal_affect_study.py').open('x',encoding='utf-8') as stream:stream.write(unit)
    with (OUT/'source_reuse.json').open('x') as stream:
        json.dump({'source':str(source_path.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'materialized_functions':selected,'ordinary_new_source_no_runtime_parent_mutation':True,
            'changes':'Four personalmetric heads;SEMreference;71392historic+384new=71776scores. Ownfoldsourceguard. NewindependentEMchecker. Prior/source/input/prototype files unchanged.'},stream,indent=2)


if __name__=='__main__':
    main()
