"""Nominate and test one real fold without interpreting predictive errors."""
import argparse
import json
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import personal_affect_metric as model
import cohort4_affect_mean_study as parent

ROOT = parent.ROOT
OUT = parent.INPUT/'personal_metric'


def own_hashes():
    return {name:parent.sha(ROOT/name) for name in ['personal_affect_metric.py','test_personal_affect_metric.py',
        'preflight_personal_affect_metric.py','out/cohort4/stimulus_affect/personal_metric/unit.log']}


def parent_proof():
    assert json.loads((parent.OUT/'sequence_state.json').read_text())['stage']=='completed_all_stages'
    assert parent.prediction_proof()['passed']
    assert json.loads((parent.OUT/'independent_verification.json').read_text())['passed']
    binding=json.loads((parent.OUT/'control_binding.json').read_text())
    assert binding['passed'] and binding['control_artifact_sha256']==parent.control_ledger()
    files=['study_plan.json','development_config.json','development_predictions.csv','development_cv.csv',
        'development_diagnostics.json','development_selection.json','verification.json',
        'independent_prediction_verification.json','control_binding.json','independent_verification.json']
    return {str((parent.OUT/name).relative_to(ROOT)):parent.sha(parent.OUT/name) for name in files}


def nominate():
    unit=(OUT/'unit.log').read_text()
    assert 'Ran 4 tests' in unit and '\nOK\n' in unit.replace('\r\n','\n')
    inherited=parent.hashes()
    assert json.loads((parent.OUT/'development_config.json').read_text())['source_hashes']==inherited
    artifacts=parent_proof()
    note={'source_hashes':{**inherited,**artifacts,**own_hashes()},
        'parent_predictive_plan_sha256':parent.sha(parent.OUT/'study_plan.json'),
        'parent_control_artifacts':artifacts,'heads':model.HEADS,'dimension':model.DIMENSION,
        'iterations':model.ITERATIONS,'diagonal_shrinkage':model.SHRINK,'strengths':model.signal.STRENGTHS,
        'hypothesis':'Specific fixed affect directions may carry individual response covariance missed by a single isotropic kernel strength.',
        'features':'First9mean cosine contrast coordinates only. Eligible-training-trial center/STD; STD<=1e-10 becomes1; standardized values clipped +/-5 then divided by3. Query rows individually transformed, never fitted.',
        'base':'Exact semantic raw mean, innerID/everyvideo OOF residuals, matching .1hetero intended and .1joint priors, all4parent signatures and joint predictions must match.',
        'metric':'9x9 response-slope covariance; starts.25I;20EMsteps, .5diagonalshrinkage+1e-6I. Mixture21noise posterior secondmoments; trainingcaseweights proportional1/n optimize equal-person per-trial evidence. No monotonicity claim for shrunkEM.',
        'selection':'All0/.25/1/4amplitudes scored on allowedOUTERtraining residual cases only, fullGaussian-noisemixture evidence. Learnedgeometry uses these training people; they are not held out during covariance parameter fitting.',
        'controls':'Matchingjoint, isotropic9Dresponse, constantoffset, plus ALL71392verifiedpreviousscores. Learnedmetric is the new main candidate; no weakbaseline substitution.',
        'prediction':'Eachpolicy sees itsOWN10ratings; original first10/sharedofflinequerysets. Frozen signal.predict mixturemedian;0strength/missingfeatures/unsupporteddefault exactjoint fallback.',
        'anticipated_counts':{'new_predictions':11152,'new_scores':384,'historic_scores':71392,'all_scores':71776},
        'scope':'Onlyexisting32C4dev; fullnewpreflight/predictiveplan/32CV/refit/independentaudits required. No55closed/16protected/14reserved outcomes.',
        'limits':'Unscored hypothesis. Syntheticdirectionrecovery is not a HABS gain. Assigned-first10s stimulus prior; exactplaybackoffset/contentpretrainingoverlap unknown. ContinuousoriginalA1..9. NoqueryA/V/D/postreport/flag/demographic/identityvalues asfeatures.'}
    with (OUT/'prototype_nomination.json').open('x') as stream:json.dump(note,stream,indent=2)
    print('Frozen personal affect metric prototype',parent.sha(OUT/'prototype_nomination.json'),flush=True)


def preflight():
    tick=time.monotonic()
    note=json.loads((OUT/'prototype_nomination.json').read_text())
    assert {name:parent.sha(ROOT/name) for name in note['source_hashes']}==note['source_hashes']
    assert note['parent_control_artifacts']==parent_proof()
    frame,arrays,manifest,transfer=parent.load()
    pid=sorted(frame.participant_id.unique())[0]
    train,valid=parent.linear.policy_data.fold(frame,pid)
    assert model.content.key_sha(train)==manifest[pid]['training_keys_sha256']
    bank,diagnostic=model.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
    previous=json.loads((parent.OUT/'development_diagnostics.json').read_text())[pid]['models']['semantic']
    for key in ['raw_sha256','residual_sha256','reference_sha256','joint_covariance_sha256']:
        assert diagnostic[key]==previous[key]
    poison=valid.copy();poison.rating_arousal='forbidden query target'
    np.testing.assert_array_equal(bank['raw'],model.personal.semantic_prediction(train,poison,'combined'))
    saved=pd.read_csv(parent.OUT/'development_predictions.csv',
        usecols=['participant_id','setting','model','start_marker','prediction'])
    lookup={int(marker):i for i,marker in enumerate(valid.start_marker)}
    common=np.asarray([lookup[int(marker)] for marker in manifest[pid]['query_markers']])
    full=np.arange(10,len(valid))[model.personal.old.hierarchy.style.query_mask(valid,10)]
    comparisons=[]
    for strategy in ['chronological','mse']:
        chosen=np.asarray([lookup[int(marker)] for marker in transfer[pid]['selected_markers'][strategy]])
        assert len(chosen)==len(set(chosen))==10
        ordered,positions=parent.linear.policy_data.policy.ordered(valid,chosen)
        hidden=ordered.copy();hidden.loc[10:,'rating_arousal']=np.nan
        predicted=model.predictions(hidden,positions,bank)
        unblinded=model.predictions(ordered,positions,bank)
        for name in model.HEADS:np.testing.assert_array_equal(predicted[name],unblinded[name])
        query_lookup={int(position):i for i,position in enumerate(positions[10:])}
        for setting,query in [(parent.SHARED,common)]+([(parent.FULL,full)] if strategy=='chronological' else []):
            reference=saved.loc[saved.participant_id.eq(pid)&saved.setting.eq(setting)&
                saved.model.eq(parent.PREFIX+strategy+'__semantic__joint')].set_index('start_marker')
            assert len(reference)==len(query)
            actual=predicted['joint'][[query_lookup[int(position)] for position in query]]
            expected=reference.loc[valid.start_marker.iloc[query],'prediction'].to_numpy()
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
            comparisons.append({'strategy':strategy,'setting':setting,'queries':len(query)})
    assert own_hashes()=={name:note['source_hashes'][name] for name in own_hashes()}
    report={'passed':True,'participant_id':pid,'seconds':time.monotonic()-tick,
        'nomination_sha256':parent.sha(OUT/'prototype_nomination.json'),
        'all4semantic_parent_signatures_match':True,'joint_parent_predictions_match':comparisons,
        'all4heads_each_allocation_raw_and_calibrated_query_blinds':True,
        'all_outer_inner_keys_and_covariance_evidence_need_full_independent_audit':True,
        'diagnostics':diagnostic,'predictive_error_statistics_computed':False,'reserved_outcomes_read':False}
    with (OUT/'preflight.json').open('x') as stream:json.dump(report,stream,indent=2)
    print('Real personal affect metric preflight passed',pid,'seconds',round(report['seconds'],1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['nominate','preflight'],required=True)
    with threadpool_limits(limits=1):
        {'nominate':nominate,'preflight':preflight}[parser.parse_args().stage]()
