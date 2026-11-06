"""Nominate and preflight conditional cue means without computing HABS errors."""
import argparse
import json
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import context_affect_readout as model
import cohort2_affect_mean_study as parent
import finish_cohort2_affect_v2 as completed

ROOT=parent.ROOT
OUT=ROOT/'out/cohort2_context_affect'


def own_hashes():
    names=['context_affect_readout.py','test_context_affect_readout.py','preflight_context_affect.py',
        'out/cohort2_context_affect/unit.log']
    return {name:parent.sha(ROOT/name) for name in names}


def parent_proof():
    completed.validate()
    state=json.loads((parent.OUT/'finisher_sequence_state_v2.json').read_text())
    assert state['stage']=='completed_report_only_v2'
    proof=json.loads((parent.OUT/'independent_verification_v2.json').read_text())
    assert proof['passed'] and proof['verifier_version']==2
    assert proof['predictive_sources_config_model_predictions_scores_unchanged']
    assert proof['finisher_source_sha256']==parent.sha(ROOT/'finish_cohort2_affect_v2.py')
    assert proof['finisher_protocol_sha256']==parent.sha(parent.OUT/'finisher_protocol_v2.json')
    for group in ['immutable_original_artifacts_sha256','immutable_v2_selection_artifacts_sha256']:
        assert all(parent.sha(parent.OUT/name)==expected for name,expected in proof[group].items())
    files=['study_plan.json','development_config.json','development_predictions.csv','development_cv.csv',
        'development_diagnostics.json','verification.json','independent_prediction_verification.json',
        'development_selection_v2.json','control_binding_v2.json','independent_verification_v2.json',
        'finisher_protocol_v2.json','finisher_source_reuse_v2.json','finisher_unit_v2.log']
    return {str((parent.OUT/name).relative_to(ROOT)):parent.sha(parent.OUT/name) for name in files}


def nominate():
    unit=(OUT/'unit.log').read_text()
    assert 'Ran 4 tests' in unit and '\nOK\n' in unit.replace('\r\n','\n')
    artifacts=parent_proof();inherited=parent.hashes()
    assert json.loads((parent.OUT/'development_config.json').read_text())['source_hashes']==inherited
    files=['finish_cohort2_affect_v2.py','create_finish_cohort2_affect_v2.py','test_cohort2_affect_finisher_v2.py']
    note={'source_hashes':{**inherited,**artifacts,**own_hashes(),**{name:parent.sha(ROOT/name) for name in files}},
        'parent_artifacts_sha256':artifacts,'means':model.MEANS,'styles':model.STYLES,
        'hypothesis':'Visual cue slopes may differ by pre-task intended/default emotion; pooled additive cue slopes can cancel those differences.',
        'features':'First9fixedaffectmean coordinates only. AvailableTRAINtrial center/STD, STD<=1e-10 becomes1. No query normalization fit, no new prompts.',
        'design':'Global9Xcontrol. Conditionalgroup design [X,onehot(group)timesX]/sqrt2, vocabulary fit on allowedtraining metadata only. Per-supported-row squarednorm equals globalX; singlegroup exactlycollapses toglobalRidge. Matchedoffsetcontrol [X,3timesonehot(group)]/sqrt2 has sameaverage groupvariance as9standardizedcues and tests extra groupcalibration.',
        'regression':'Exact inverse-person-count weighted trial primal Ridge20/100/1000; train SEM residual target. Globalfit needs30rows/3IDs; conditional/offset subfit needs30nonmissing-group rows/3IDs. No new penalty values or data-dependent normalization choices.',
        'priors':'Eachfullmean receivesitsOWNnestedID/allvideoOOF residuals, old.1hetero intended and.1jointpriors.4stylespopulation/half/intended/joint. SEM4SHAandall4parentSEMpredictions mustmatch.',
        'fallback':'Unknown/insufficientgroup rawreturns matchingglobal9raw; calibratedquery returns matchingglobal9STYLE exactly. Missing/insufficientimage rawreturnsSEM; calibratedqueryreturns matchingSEMstyle exactly. Everytrial remainsinallmodelresults.',
        'geometry_audit':'Store actualcenter/scales/groupvocabularies/nonmissingfitcounts/performed flags in everyouter andinner diagnostic. Allfitgeometry depends on filteredtrainingdata; hiddenmetadata mayonlydeterminewhetheranysupportedqueryneeds thatfit.',
        'controls':'ALL40256previousverifiedC2 scores, 3additiveglobal9means+6matchedgroupoffsetmeans+SEM each4styles. Primarycandidates onlyintended/default conditional means, neveroffset/additivecontrols. Differentpre-taskgroups mayoverlap; no causalmechanism claim.',
        'anticipated_counts':{'means':16,'heads_per_allocation':64,'new_predictions':965248,'new_scores':26112,
            'previous_scores':40256,'all_scores':66368},
        'scope':'ExistingC2allowed68/3507trials ONLY;original2827first10/2451sharedqueries and5allocations, own10each. NeedNEWfullpredictiveplanbeforeperformance; full68CV/refit/independentgeometry/Ridgemath/vocab/targets/keys/budgets/fallbacks/controls/statistics afterward. No55closed/16protected/14reserved outcomes.',
        'limits':'Unscored prototype. Syntheticconditionalresponse recovery is not a HABSgain. Development-selected intervals descriptive; nofreshgateopened or20%+CI+60%gate relaxed. Assignedfirst10s contentprior with unknownplaybackoffset/pretrainingcontentoverlap. Cohortsseparate, nohumanlinkage/globalnew-personclaim. NoqueryA/V/D/postreports/flags/demographic/identity/video-valuedregressors.'}
    with (OUT/'prototype_nomination.json').open('x') as stream:json.dump(note,stream,indent=2)
    print('Frozen conditional-affect prototype',parent.sha(OUT/'prototype_nomination.json'),flush=True)


def preflight():
    tick=time.monotonic();note=json.loads((OUT/'prototype_nomination.json').read_text())
    assert note['source_hashes']=={name:parent.sha(ROOT/name) for name in note['source_hashes']}
    assert note['parent_artifacts_sha256']==parent_proof()
    frame,arrays,manifest,transfer=parent.load();pid=sorted(frame.participant_id.unique())[0]
    train,valid=parent.policy_data.fold(frame,pid)
    bank,diagnostic=model.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
    historic=json.loads((parent.OUT/'development_diagnostics.json').read_text())[pid]['models']['semantic']
    for key in ['raw_sha256','residual_sha256','reference_sha256','joint_covariance_sha256']:
        assert diagnostic['models']['semantic'][key]==historic[key]
    poison=valid.copy();poison.rating_arousal='unread query target'
    again,_=model.fit_means(train,poison,arrays)
    for name in model.MEANS:np.testing.assert_array_equal(bank[name]['raw'],again[name])
    saved=[]
    for chunk in pd.read_csv(parent.OUT/'development_predictions.csv',
            usecols=['participant_id','setting','model','start_marker','prediction'],chunksize=100000):
        saved.append(chunk.loc[chunk.participant_id.eq(pid)&chunk.model.str.contains('__semantic__')])
    saved=pd.concat(saved,ignore_index=True)
    lookup={int(marker):i for i,marker in enumerate(valid.start_marker)}
    common=np.asarray([lookup[int(marker)] for marker in manifest[pid]['query_markers']])
    full=np.arange(10,len(valid))[model.personal.old.hierarchy.style.query_mask(valid,10)]
    checks=[]
    for strategy in parent.STRATEGIES:
        markers=transfer[pid]['selected_markers'][strategy]
        chosen=np.asarray([lookup[int(marker)] for marker in markers]);assert len(chosen)==len(set(chosen))==10
        ordered,positions=parent.policy_data.policy.ordered(valid,chosen)
        hidden=ordered.copy();hidden.loc[10:,'rating_arousal']=np.nan
        actual=model.predictions(hidden,positions,bank);unblinded=model.predictions(ordered,positions,bank)
        assert len(actual)==64
        for name in actual:np.testing.assert_array_equal(actual[name],unblinded[name])
        query_lookup={int(position):i for i,position in enumerate(positions[10:])}
        for setting,query in [(parent.SHARED,common)]+([(parent.FULL,full)] if strategy=='chronological' else []):
            for style in model.STYLES:
                old=saved.loc[saved.setting.eq(setting)&saved.model.eq(parent.PREFIX+strategy+'__semantic__'+style)].set_index('start_marker')
                assert len(old)==len(query)
                np.testing.assert_allclose(actual['semantic__'+style][[query_lookup[int(position)] for position in query]],
                    old.loc[valid.start_marker.iloc[query],'prediction'],rtol=0,atol=1e-12)
            checks.append({'strategy':strategy,'setting':setting,'queries':len(query)})
    assert own_hashes()=={name:note['source_hashes'][name] for name in own_hashes()}
    report={'passed':True,'participant_id':pid,'nomination_sha256':parent.sha(OUT/'prototype_nomination.json'),
        'all64heads_each_of5allocations_raw_and_calibration_query_blinds':True,
        'SEM4signatures_and_all4parentSEMstyles_match':checks,'diagnostics':diagnostic,
        'predictive_error_statistics_computed':False,'reserved_outcomes_read':False,'seconds':time.monotonic()-tick}
    with (OUT/'preflight.json').open('x') as stream:json.dump(report,stream,indent=2)
    print('Real conditional-affect preflight passed',pid,'seconds',round(report['seconds'],1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['nominate','preflight'],required=True)
    with threadpool_limits(limits=1):{'nominate':nominate,'preflight':preflight}[parser.parse_args().stage]()
