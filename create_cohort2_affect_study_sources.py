"""Materialize the unchanged affect family for a separately fitted larger cohort."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort2_stimulus_affect'

HEAD='''"""Exploratory fixed affect readout on the approved 68-ID C2 development pool."""
import argparse
from datetime import datetime,timezone
import json
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import affect_mean_readout as model
import cohort2_crossed_response_transfer as parent
import verify_cohort2_affect_parent as control_check
import extend_stimulus_affect_inputs as inputs
from report_continued_studies import comparisons

ROOT=parent.ROOT
OUT=ROOT/'out/cohort2_stimulus_affect'
FULL,SHARED,KEYS,CORE=parent.FULL,parent.SHARED,parent.KEYS,parent.CORE
PREFIX='affectc2__'
NEW_ROWS,SCORE_ROWS,ALL_SCORES=784264,21216,40256
STRATEGIES=['chronological','coverage','a_optimal','mse','mae']
sha=parent.allocated.old.sha
policy_data=parent.allocated.old
score=parent.method.score
INPUT_SHA='0c7c5ae07ec7c49f37cd76a3bf04cc9c6154ecc6239150a1ed54e131c4df2c87'
FEATURES_SHA='ce3d73ee507e63650713b07d21563d6d62e1c4369a87bb0d0e8e1b3651481f1f'
METHOD_SHA='f432c538d5f417f5907c0eb840d79c51a10655993f5aeee445e857c8c17d4960'


def method_contract():
    path=ROOT/'out/cohort4/stimulus_affect/readout/study_plan.json'
    assert sha(path)==METHOD_SHA
    contract=json.loads(path.read_text())
    assert contract['means']==json.loads(json.dumps(model.MEANS)) and contract['styles']==model.STYLES
    names=['affect_mean_readout.py','acoustic_mean_readout.py','cbramod_readout.py',
        'crossed_response_prior.py','matched_residual_prior.py','matched_calibration_policy.py','calibration_policy.py']
    for name in names:assert sha(ROOT/name)==contract['source_hashes'][name]
    return {name:contract['source_hashes'][name] for name in names}


def parent_artifacts():
    return control_check.artifact_ledger()


def parent_control_proof():
    config=json.loads((parent.OUT/'development_config.json').read_text())
    assert config['source_hashes']==parent.hashes()
    assert json.loads((parent.OUT/'verification.json').read_text())['passed']
    assert json.loads((parent.OUT/'independent_verification.json').read_text())['passed']
    proof=json.loads((OUT/'parent_control_verification.json').read_text())
    assert proof['passed'] and proof['no_parent_artifacts_written'] and not proof['new_method_performance_computed']
    assert proof['immutable_parent_artifacts_sha256']==parent_artifacts()
    assert proof['readonly_verifier_sha256']==sha(ROOT/'verify_cohort2_affect_parent.py')
    assert proof['original_verifier_sha256']==sha(ROOT/'verify_cohort2_crossed_transfer.py')
    return proof


def hashes():
    inherited=parent.hashes();contract=method_contract()
    assert json.loads((parent.OUT/'development_config.json').read_text())['source_hashes']==inherited
    input_hashes=inputs.hashes()
    assert json.loads(inputs.PROTOCOL.read_text())['source_hashes']==input_hashes
    for group in [contract,input_hashes]:
        assert all(inherited[name]==value for name,value in group.items() if name in inherited)
    files=['cohort2_affect_mean_study.py','create_cohort2_affect_study_sources.py','test_cohort2_affect_study.py',
        'verify_cohort2_affect_parent.py','create_cohort2_affect_parent_verifier.py','verify_cohort2_crossed_transfer.py',
        'out/cohort2_stimulus_affect/parent_control_verification.json','out/cohort2_stimulus_affect/parent_verifier_reuse.json',
        'out/cohort2_stimulus_affect/verification_unit.log','out/cohort2_stimulus_affect/source_reuse.json',
        'out/research_holdouts_v5.json','stimulus_development_extension_protocol.json',
        'out/development_stimulus_extension/features.npz','out/development_stimulus_extension/feature_verification.json',
        'out/development_stimulus_extension/feature_stamp.json',
        'out/cohort4/stimulus_affect/readout/study_plan.json','out/cohort4/stimulus_affect/readout/unit.log',
        'out/cohort4/stimulus_affect/readout/prototype_nomination.json','test_affect_mean_readout.py']
    return {**inherited,**contract,**input_hashes,**parent_artifacts(),**{name:sha(ROOT/name) for name in files}}


def load():
    method_contract()
    assert sha(inputs.PROTOCOL)==INPUT_SHA
    proof=json.loads((inputs.OUT/'feature_verification.json').read_text())
    assert proof['passed'] and proof['protocol_sha256']==INPUT_SHA
    assert proof['participant_outcome_columns_read']==[] and not proof['predictive_performance_computed']
    assert proof['features_sha256']==FEATURES_SHA==sha(inputs.OUT/'features.npz')
    frame,manifest,transfer=parent.load()
    registry=json.loads((ROOT/'out/research_holdouts_v5.json').read_text())
    assert set(frame.participant_id)==set(registry['cohort2_allowed_development_ids'])
    assert set(frame.participant_id).isdisjoint(registry['cohort2_closed_confirmation_ids'])
    with np.load(inputs.OUT/'features.npz',allow_pickle=False) as saved:
        names=saved['video'].astype(str)
        arrays={name:saved[name].copy() for name in ['mean','sequence','available']}
    assert arrays['mean'].shape==(252,18) and arrays['sequence'].shape==(252,45)
    assert arrays['available'].dtype==bool and arrays['available'].all()
    assert np.isfinite(arrays['mean']).all() and np.isfinite(arrays['sequence']).all()
    lookup={name.casefold():i for i,name in enumerate(names)};assert len(lookup)==252
    frame=frame.copy()
    # This legacy slot indexes fixed video-affect features, not sound or identifiers as predictors.
    frame['audio_row']=[lookup[str(video).casefold()] for video in frame.video]
    frame['audio_available']=arrays['available'][frame.audio_row.to_numpy(dtype=int)]
    assert len(frame)==3507 and frame.participant_id.nunique()==68 and frame.audio_row.nunique()==251
    assert len(manifest)==len(transfer)==68
    return frame,arrays,manifest,transfer


def semantic_record(record):
    item=record['combined']
    return {'raw_sha256':item['raw_sha256'],'residual_sha256':item['residual_sha256'],
        'reference_sha256':item['reference_sha256']['0.1'],
        'joint_covariance_sha256':item['joint']['0.1']['covariance_sha256']}


def parent_name(strategy,style):
    assert strategy in STRATEGIES and style in ['intended','joint']
    return parent.PREFIX+strategy+'__combined__'+style+'_s0.1'


def parent_predictions():
    wanted={parent_name(strategy,style) for strategy in STRATEGIES for style in ['intended','joint']}
    result=pd.read_csv(parent.OUT/'development_predictions.csv')
    result=result.loc[result.model.isin(wanted),CORE].copy()
    assert len(result)==30164 and not result.duplicated(KEYS).any()
    return result


def controls():
    parent_control_proof()
    saved=pd.read_csv(parent.OUT/'development_cv.csv')
    assert len(saved)==19040 and not saved.duplicated(KEYS[:-1]).any()
    return saved


def control_ledger():
    files=['parent_control_verification.json','parent_verifier_reuse.json']
    return {**parent_artifacts(),**{str((OUT/name).relative_to(ROOT)):sha(OUT/name) for name in files}}


def candidate(name):
    return name.startswith(PREFIX) and '__affect_' in name


def evaluate(blind=False,pilot=False):
    frame,arrays,manifest,transfer=load()
    historic=json.loads((parent.OUT/'development_diagnostics.json').read_text())
    saved=parent_predictions();people=sorted(frame.participant_id.unique())
    sources=['cohort2_affect_mean_study.py','affect_mean_readout.py','acoustic_mean_readout.py']
    guard={name:sha(ROOT/name) for name in sources};records=[];diagnostics={}
    for pid in people[:1] if pilot else people:
        assert guard=={name:sha(ROOT/name) for name in sources}
        tick=time.monotonic();train,valid=policy_data.fold(frame,pid)
        assert model.key_sha(train)==manifest[pid]['training_keys_sha256']
        bank,diagnostic=model.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
        expected=semantic_record(historic[pid])
        for key,value in expected.items():assert diagnostic['models']['semantic'][key]==value
        check=blind and pid in [people[0],people[len(people)//2],people[-1]]
        if check:
            poison=valid.copy();poison.rating_arousal='unread query outcome'
            alternate,_=model.fit_means(train,poison,arrays)
            for name in model.MEANS:np.testing.assert_array_equal(bank[name]['raw'],alternate[name])
        lookup={int(marker):i for i,marker in enumerate(valid.start_marker)}
        common=np.asarray([lookup[int(marker)] for marker in manifest[pid]['query_markers']])
        full=np.arange(10,len(valid))[model.personal.old.hierarchy.style.query_mask(valid,10)]
        diagnostic.update(allocation=manifest[pid],selected_markers={})
        assert set(transfer[pid]['selected_markers'])==set(STRATEGIES)
        for strategy in STRATEGIES:
            markers=transfer[pid]['selected_markers'][strategy]
            chosen=np.asarray([lookup[int(marker)] for marker in markers]);assert len(chosen)==len(set(chosen))==10
            assert set(model.video_keys(valid.video.iloc[chosen])).isdisjoint(model.video_keys(valid.video.iloc[common]))
            ordered,positions=policy_data.policy.ordered(valid,chosen)
            hidden=ordered.copy();hidden.loc[10:,'rating_arousal']=np.nan
            values=model.predictions(hidden,positions,bank)
            if check:
                alternate=model.predictions(ordered,positions,bank)
                for name in values:np.testing.assert_array_equal(values[name],alternate[name])
            diagnostic['selected_markers'][strategy]=markers
            query_lookup={int(position):i for i,position in enumerate(positions[10:])}
            for setting,query in [(SHARED,common)]+([(FULL,full)] if strategy=='chronological' else []):
                take=[query_lookup[int(position)] for position in query]
                for style in ['intended','joint']:
                    old=saved.loc[saved.participant_id.eq(pid)&saved.setting.eq(setting)&saved.model.eq(parent_name(strategy,style))].set_index('start_marker')
                    assert len(old)==len(query)
                    np.testing.assert_allclose(values['semantic__'+style][take],old.loc[valid.start_marker.iloc[query],'prediction'],rtol=0,atol=1e-12)
                for name,prediction in values.items():
                    for (_,trial),value in zip(valid.iloc[query].iterrows(),prediction[take]):
                        records.append({'participant_id':pid,'setting':setting,'model':PREFIX+strategy+'__'+name,
                            'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        diagnostics[pid]=diagnostic
        print('C2 fixed affect','preflight' if pilot else 'replay' if blind else 'development',pid,
            'seconds',round(time.monotonic()-tick,1),flush=True)
    result=pd.DataFrame(records)
    if not pilot:assert len(result)==NEW_ROWS and not result.duplicated(KEYS).any()
    return result,diagnostics


def preflight():
    unit=(OUT/'verification_unit.log').read_text()
    assert 'Ran 3 tests' in unit and '\\nOK\\n' in unit.replace('\\r\\n','\\n')
    result,diagnostic=evaluate(blind=True,pilot=True)
    assert len(diagnostic)==1 and result.model.nunique()==260
    assert len(controls())==19040
    with (OUT/'preflight.json').open('x') as stream:
        json.dump({'passed':True,'source_hashes':hashes(),'all52heads_each_of5allocations':True,
            'semantic4signatures_and_intended_joint_predictions_match_C2parent':True,
            'raw_and_calibration_query_blinds':True,'predictive_error_statistics_computed':False},stream,indent=2)


def plan():
    assert json.loads((OUT/'preflight.json').read_text())['source_hashes']==hashes()
    config={'source_hashes':hashes(),'environment':policy_data.environment(),
        'fixed_C4_method_plan_sha256':METHOD_SHA,'input_protocol_sha256':INPUT_SHA,
        'full_preflight_sha256':sha(OUT/'preflight.json'),
        'hypothesis':'A larger allowed development cohort may estimate low-dimensional fixed affect means better than the smaller C4 pool. All model choices are unchanged; this is a new exploratory cohort/sample-size test, not independent confirmation.',
        'development_ids':68,'development_rows':3507,'unique_clips':251,
        'queries':{FULL:2827,SHARED:2451},'allocations':STRATEGIES,
        'new_prediction_rows':NEW_ROWS,'new_score_rows':SCORE_ROWS,'all_score_rows':ALL_SCORES,
        'means':model.MEANS,'styles':model.STYLES,
        'model':'Exact frozen affect_mean_readout/acoustic_mean_readout. TRAINtrial column center/STD, duplicate-compressed weighted Ridge20/100/1000; population-median/context residual means. Each full mean gets its own ID/everyvideo-disjoint nested residuals, .1hetero intended and .1joint prior;4personalstyles.',
        'features':'Fixed252verifiedclip inputs,18summary/45phase. All251C2clips present. No prompt/axis/penalty/scale/feature changes or C4 weights pooled. Available query features individually transformed with training statistics only.',
        'controls':'ALL19040currently reverifiedC2 scores, including all102first10heads/178offlineheads and all newmatchingSEMstyles. Strongestcontrol in SAMEregime. Existing724632predictionartifacts/proofs digest-bound, never overwritten.',
        'verification':'Full68refit,3realqueryblinds,allSEM4signatures/intended+jointparentpredictions. Independent officialtargets,outer+innerID/everyvideo keys,5separateown10budgets,allquerysets,availability/exactfallbacks,784264pred/21216newscore ledger; independentstrongestbaseline/pairedCI/unroundedgates. Original continuous1..9A, all3507trialrules retained. CSV absolute tolerance1e-12; internalfallbackexact.',
        'gate':{'minimum_gain':.01,'minimum_fraction_improved_ids':.6,'ci_above_zero':True},
        'large_gain_relative':.2,'fresh_test_opened':False,
        'scope':'Onlyv5C2allowed68developmentIDs. All55closed/16protected/14reserved outcomes forbidden. Cohorts fitted separately, no humanoverlap inference or globallynew-person claim.',
        'limits':'Development-selected intervals descriptive. This exploratory test is separate from the previously planned conditional validation after a large gain; no confirmation gate relaxed. Assignedfirst10s stimulus prior with unknown playbackoffset/pretrainingclipoverlap; not neural decoding. NoqueryA/V/D/postreport/flag/demographic/identity/video-valued predictors; IDs/video keys only exclusions and joins.'}
    with (OUT/'study_plan.json').open('x') as stream:json.dump(config,stream,indent=2)
    print('Frozen C2 fixed-affect predictive plan',sha(OUT/'study_plan.json'),flush=True)


def independently_verified_predictions():
    config=json.loads((OUT/'development_config.json').read_text())
    assert config['source_hashes']==hashes() and config['environment']==policy_data.environment()
    assert sha(OUT/'preflight.json')==config['full_preflight_sha256']
    assert json.loads((OUT/'verification.json').read_text())['passed']
    artifact_sha=prediction_ledger()
    frame,arrays,manifest,transfer=load()
    diagnostics=json.loads((OUT/'development_diagnostics.json').read_text())
    historic=json.loads((parent.OUT/'development_diagnostics.json').read_text())
    predictions=pd.read_csv(OUT/'development_predictions.csv')
    assert len(predictions)==NEW_ROWS and not predictions.duplicated(KEYS).any()
    assert set(predictions.participant_id)==set(frame.participant_id) and len(diagnostics)==68
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1,9).all()
    targets=predictions.merge(frame[['participant_id','start_marker','rating_arousal']],on=['participant_id','start_marker'],validate='many_to_one')
    assert len(targets)==NEW_ROWS
    np.testing.assert_allclose(targets.target,targets.rating_arousal,rtol=0,atol=1e-12)
    vk=model.video_keys
    for pid,person in frame.groupby('participant_id'):
        record,allocation=diagnostics[pid],manifest[pid]
        assert record['allocation']==allocation==transfer[pid]['allocation']
        train=frame.loc[~frame.participant_id.eq(pid)&~np.isin(vk(frame.video),vk(person.video))]
        assert model.key_sha(train)==record['training_keys_sha256']==allocation['training_keys_sha256']
        assert {item['participant_id'] for item in record['inner_folds']}==set(train.participant_id)
        for item in record['inner_folds']:
            held=train.loc[train.participant_id.eq(item['participant_id'])]
            inner=train.loc[~train.participant_id.eq(item['participant_id'])&~np.isin(vk(train.video),vk(held.video))]
            assert len(inner)==item['train_rows'] and inner.participant_id.nunique()==item['train_ids']
            assert model.key_sha(inner)==item['training_keys_sha256']
        assert set(record['models'])==set(model.MEANS)
        sufficient=int(train.audio_available.sum())>=30 and train.loc[train.audio_available].participant_id.nunique()>=3
        for name in model.MEANS:
            expected=len(person) if name=='semantic' else int(person.audio_available.sum()) if sufficient else 0
            assert record['models'][name]['available_rows']==expected
        for key,value in semantic_record(historic[pid]).items():assert record['models']['semantic'][key]==value
        ordered=person.sort_values(['start_s','start_marker']).reset_index(drop=True);video=vk(ordered.video)
        full=set(ordered.start_marker.iloc[np.arange(10,len(ordered))[~np.isin(video[10:],video[:10])]])
        common=set(allocation['query_markers']);group=predictions.loc[predictions.participant_id.eq(pid)]
        assert group.model.nunique()==260
        for (setting,name),head in group.groupby(['setting','model']):
            query=full if setting==FULL else common
            assert setting in [FULL,SHARED] and len(head)==len(query) and set(head.start_marker)==query
            assert name.startswith(PREFIX)
            strategy,mean,style=name[len(PREFIX):].split('__')
            assert strategy in STRATEGIES and mean in model.MEANS and style in model.STYLES
            assert strategy=='chronological' or setting==SHARED
            chosen=transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy]==chosen and len(chosen)==len(set(chosen))==10
            lookup=ordered.set_index('start_marker')
            assert set(vk(lookup.loc[chosen,'video'])).isdisjoint(vk(lookup.loc[list(query),'video']))
            if mean!='semantic':
                missing=query&set(person.loc[~person.audio_available,'start_marker'])
                if record['models'][mean]['available_rows']==0:missing=query
                if missing:
                    ref=group.loc[group.setting.eq(setting)&group.model.eq(PREFIX+strategy+'__semantic__'+style)].set_index('start_marker')
                    np.testing.assert_array_equal(head.set_index('start_marker').loc[sorted(missing),'prediction'],ref.loc[sorted(missing),'prediction'])
    semantic=predictions.loc[predictions.model.str.contains('__semantic__')&predictions.model.str.endswith(('__intended','__joint'))].copy()
    semantic['model']=[parent_name(name[len(PREFIX):].split('__')[0],name.rsplit('__',1)[1]) for name in semantic.model]
    reference=parent_predictions()
    match=semantic.merge(reference,on=KEYS,validate='one_to_one',suffixes=('_new','_old'))
    assert len(match)==len(semantic)==len(reference)==30164
    for column in ['target','prediction']:np.testing.assert_allclose(match[column+'_new'],match[column+'_old'],rtol=0,atol=1e-12)
    scores=predictions.assign(error=abs(predictions.target-predictions.prediction)).groupby(KEYS[:-1],as_index=False).error.mean().rename(columns={'error':'mae'})
    saved=pd.read_csv(OUT/'development_cv.csv')
    match=scores.merge(saved,on=KEYS[:-1],validate='one_to_one',suffixes=('_new','_saved'))
    assert len(match)==len(scores)==len(saved)==SCORE_ROWS
    np.testing.assert_allclose(match.mae_new,match.mae_saved,rtol=0,atol=1e-12)
    assert config['source_hashes']==hashes() and artifact_sha==prediction_ledger()
    assert sha(OUT/'preflight.json')==config['full_preflight_sha256']
    report={'passed':True,'official_targets_verified':NEW_ROWS,'scores_independently_recomputed':SCORE_ROWS,
        'all68outer_inner_ID_everyvideo_keys_and_5own10budgets_querysets_verified':True,
        'all3507trials_kept_and_exact_missing_fallbacks_verified':True,
        'all_semantic4signatures_and30164parent_intended_joint_predictions_match':True,
        'source_environment_unchanged':True,'closed_or_reserved_ids_scored':False,
        'immutable_prediction_artifacts_sha256':artifact_sha,'final_control_comparison_pending':True}
    with (OUT/'independent_prediction_verification.json').open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2),flush=True)

'''


TESTS='''import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import cohort2_affect_mean_study as m


class C2AffectControlChecks(unittest.TestCase):
    def reject(self,verified,ledger_matches):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='c2affect_control_',dir=base) as folder:
            directory=Path(folder).resolve();assert directory.parent==base
            old=directory/'old';new=directory/'new';old.mkdir();new.mkdir()
            signature={'synthetic_source':'fixed'}
            (old/'development_config.json').write_text(json.dumps({'source_hashes':signature}))
            (old/'verification.json').write_text('{"passed":true}')
            (old/'independent_verification.json').write_text(json.dumps({'passed':verified}))
            actual={'synthetic_artifact':'fixed'}
            (new/'parent_control_verification.json').write_text(json.dumps({'passed':True,'no_parent_artifacts_written':True,
                'new_method_performance_computed':False,'immutable_parent_artifacts_sha256':actual if ledger_matches else {}}))
            with patch.object(m.parent,'OUT',old),patch.object(m,'OUT',new),patch.object(m.parent,'hashes',return_value=signature), \\
                    patch.object(m,'parent_artifacts',return_value=actual),patch.object(m.pd,'read_csv') as reader:
                with self.assertRaises(AssertionError):m.controls()
                reader.assert_not_called()

    def test_failed_parent_proof_rejects_before_score_read(self):self.reject(False,True)
    def test_changed_parent_artifact_rejects_before_score_read(self):self.reject(True,False)

    def test_changed_new_scores_cannot_reuse_prediction_proof(self):
        base=(m.ROOT/'out').resolve()
        with tempfile.TemporaryDirectory(prefix='c2affect_own_',dir=base) as folder:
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


if __name__=='__main__':unittest.main()
'''


def main():
    source_path=ROOT/'cohort4_affect_mean_study.py';source=source_path.read_text(encoding='utf-8')
    tree=ast.parse(source)
    functions={node.name:ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef)}
    selected=['development','audit','prediction_ledger','prediction_proof','finalize','independently_verified_selection','sequence']
    pieces=[]
    for name in selected:
        value=functions[name]
        value=value.replace('linear.policy_data.environment()','policy_data.environment()').replace('linear.score(','score(')
        if name in ['finalize','independently_verified_selection']:value=value.replace('66400','19040')
        if name=='independently_verified_selection':
            value=value.replace('== 32','== 68').replace('(0, 32, size=(10000, 32))','(0, 68, size=(10000, 68))')
            value=value.replace(' / 32',' / 68')
        pieces.append(value)
    ending=source[source.index("if __name__ == '__main__':"):]
    target=HEAD+'\n\n\n'.join(pieces)+'\n\n\n'+ending
    ast.parse(target);ast.parse(TESTS)
    with (ROOT/'cohort2_affect_mean_study.py').open('x',encoding='utf-8') as stream:stream.write(target)
    with (ROOT/'test_cohort2_affect_study.py').open('x',encoding='utf-8') as stream:stream.write(TESTS)
    with (OUT/'source_reuse.json').open('x') as stream:
        json.dump({'source':str(source_path.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'materialized_functions':selected,'ordinary_new_source_no_runtime_parent_mutation':True,
            'changes':'C2v5allowed68/frame3507; all5oldallocations; parentreadonlyproof; unchanged52headsfixedaffect.784264newpred/21216newscore+19040old=40256.68-IDselectionbootstrap andallSEMparent30164intended/jointpredictions.'},stream,indent=2)


if __name__=='__main__':main()
