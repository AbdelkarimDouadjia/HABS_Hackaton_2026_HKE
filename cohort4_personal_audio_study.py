"""Personal sound-response functions, original C4 development IDs and fixed queries."""
import argparse
from datetime import datetime, timezone
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import personal_audio_kernel as model
import cohort4_panns_cosine_study as parent
from report_continued_studies import comparisons

ROOT, INPUT = parent.ROOT, parent.INPUT
OUT = INPUT / 'personal_kernel'
linear = parent.linear
PREFIX = 'personal_audio__'
FULL, SHARED, KEYS, CORE = parent.FULL, parent.SHARED, parent.KEYS, parent.CORE
NEW_ROWS, SCORE_ROWS, ALL_SCORES = 50184, 1728, 66400
sha = parent.sha
NOMINATION_SHA = 'bed77b2aaf5b40dedc5a13136de8f90bad97742a310f3d64c245a639a9752e4d'


def nomination():
    path = OUT / 'prototype_nomination.json'
    assert sha(path) == NOMINATION_SHA
    note = json.loads(path.read_text())
    assert note['bases'] == model.BASES and note['sound_kernels'] == model.SOUNDS
    assert note['strengths'] == model.signal.STRENGTHS
    for name, expected in note['source_hashes'].items():
        assert sha(ROOT / name) == expected
    for key, name in [('parent_predictive_plan_sha256','study_plan.json'),
            ('parent_independent_proof_sha256','independent_verification.json'),
            ('parent_prediction_proof_sha256','independent_prediction_verification.json'),
            ('parent_control_binding_sha256','control_binding.json')]:
        assert note[key] == sha(parent.OUT / name)
    return note


def hashes():
    nomination()
    inherited = parent.hashes()
    assert json.loads((parent.OUT / 'development_config.json').read_text())['source_hashes'] == inherited
    files = ['cohort4_personal_audio_study.py','verify_personal_audio_results.py',
        'test_personal_audio_study.py','personal_audio_kernel.py','test_personal_audio_kernel.py',
        'out/cohort4/stimulus_panns/personal_kernel/unit.log',
        'out/cohort4/stimulus_panns/personal_kernel/verification_unit.log',
        'out/cohort4/stimulus_panns/personal_kernel/prototype_nomination.json',
        'out/cohort4/stimulus_panns/personal_kernel/source_reuse.json']
    files += list(nomination()['source_hashes'])
    files += [str((parent.OUT / name).relative_to(ROOT)) for name in
        ['study_plan.json','development_config.json','development_predictions.csv','development_cv.csv',
         'development_diagnostics.json','development_selection.json','verification.json',
         'independent_prediction_verification.json','control_binding.json','independent_verification.json']]
    return {**inherited,**{name:sha(ROOT/name) for name in files}}


def load():
    nomination()
    return parent.load()


def controls():
    config=json.loads((parent.OUT/'development_config.json').read_text())
    assert config['source_hashes']==parent.hashes() and parent.prediction_proof()['passed']
    assert json.loads((parent.OUT/'independent_verification.json').read_text())['passed']
    binding=json.loads((parent.OUT/'control_binding.json').read_text())
    assert binding['passed'] and binding['control_artifact_sha256']==parent.control_ledger()
    earlier=parent.controls();latest=pd.read_csv(parent.OUT/'development_cv.csv')
    assert len(earlier)==59680 and len(latest)==4992
    combined=pd.concat([earlier,latest],ignore_index=True)
    assert len(combined)==64672 and not combined.duplicated(KEYS[:-1]).any()
    return combined


def control_ledger():
    names=['study_plan.json','development_config.json','development_predictions.csv','development_cv.csv',
        'development_diagnostics.json','development_selection.json','verification.json',
        'independent_prediction_verification.json','control_binding.json','independent_verification.json']
    return {**parent.control_ledger(),**{str((parent.OUT/name).relative_to(ROOT)):sha(parent.OUT/name) for name in names}}


def parent_name(strategy,base):
    return parent.PREFIX+strategy+'__'+base+'__joint'


def parent_predictions():
    assert parent.prediction_proof()['passed']
    wanted={parent_name(strategy,base) for strategy in ['chronological','mse'] for base in model.BASES}
    result=pd.read_csv(parent.OUT/'development_predictions.csv')
    result=result.loc[result.model.isin(wanted),CORE].copy()
    assert len(result)==8364 and not result.duplicated(KEYS).any()
    return result


def candidate(name):
    return name.startswith(PREFIX) and any(name.endswith('__'+suffix) for suffix in model.SOUNDS)


def constant_candidate(name):
    return name.startswith(PREFIX) and name.endswith('__constant_offset')


def evaluate(blind=False,pilot=False):
    frame,arrays,manifest,transfer=load()
    inherited=json.loads((parent.OUT/'development_diagnostics.json').read_text())
    saved=parent_predictions()
    sources=['cohort4_personal_audio_study.py','personal_audio_kernel.py','panns_cosine_readout.py','personal_signal_kernel.py']
    guard={name:sha(ROOT/name) for name in sources}
    people=sorted(frame.participant_id.unique());records=[];diagnostics={}
    for pid in people[:1] if pilot else people:
        assert guard=={name:sha(ROOT/name) for name in sources}
        tick=time.monotonic();train,valid=linear.policy_data.fold(frame,pid)
        assert model.content.key_sha(train)==manifest[pid]['training_keys_sha256']
        bank,diagnostic=model.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
        for base in model.BASES:
            for key in ['raw_sha256','residual_sha256','reference_sha256','joint_covariance_sha256']:
                assert diagnostic['bases'][base][key]==inherited[pid]['models'][base][key]
        check=blind and pid in [people[0],people[len(people)//2],people[-1]]
        if check:
            poison=valid.copy();poison.rating_arousal='unread query outcome'
            alternate,_=model.content.fit_means(train,poison,arrays)
            for base in model.BASES:
                np.testing.assert_array_equal(bank[base]['raw'],alternate[base])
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
            predictions=model.predictions(hidden,positions,bank)
            if check:
                repeated=model.predictions(ordered,positions,bank)
                for name in predictions:np.testing.assert_array_equal(predictions[name],repeated[name])
            diagnostic['selected_markers'][strategy]=markers
            query_lookup={int(position):i for i,position in enumerate(positions[10:])}
            for setting,query in [(SHARED,common)]+([(FULL,full)] if strategy=='chronological' else []):
                take=[query_lookup[int(position)] for position in query]
                for base in model.BASES:
                    control=saved.loc[saved.participant_id.eq(pid)&saved.setting.eq(setting)&saved.model.eq(parent_name(strategy,base))].set_index('start_marker')
                    np.testing.assert_allclose(predictions[base+'__joint'][take],control.loc[valid.start_marker.iloc[query],'prediction'],rtol=0,atol=1e-12)
                for name,prediction in predictions.items():
                    for (_,trial),value in zip(valid.iloc[query].iterrows(),prediction[take]):
                        records.append({'participant_id':pid,'setting':setting,'model':PREFIX+strategy+'__'+name,
                            'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        diagnostics[pid]=diagnostic
        print('Personal audio','preflight' if pilot else 'replay' if blind else 'development',pid,
            'seconds',round(time.monotonic()-tick,1),flush=True)
    result=pd.DataFrame(records)
    if not pilot:assert len(result)==NEW_ROWS and not result.duplicated(KEYS).any()
    return result,diagnostics


def preflight():
    unit=(OUT/'verification_unit.log').read_text()
    assert 'Ran 4 tests' in unit and '\nOK\n' in unit.replace('\r\n','\n')
    result,diagnostic=evaluate(blind=True,pilot=True)
    controls()
    assert len(control_ledger()) == 36
    assert len(diagnostic)==1 and result.model.nunique()==36
    with (OUT/'preflight.json').open('x') as file:
        json.dump({'passed':True,'source_hashes':hashes(),'all18_heads_each_allocation':True,
            'all_three_base_raw_residual_prior_hashes_and_joint_predictions_match_parent':True,
            'real_raw_and_calibration_query_outcome_blinds':True,'predictive_error_statistics_computed':False},file,indent=2)


def plan():
    assert json.loads((OUT/'preflight.json').read_text())['source_hashes']==hashes()
    note=nomination()
    config={'source_hashes':hashes(),'environment':linear.policy_data.environment(),
        'prototype_nomination_sha256':NOMINATION_SHA,'hypothesis':note['hypothesis'],
        'development_ids':32,'development_rows':1427,'unique_clips':244,'queries':{FULL:1106,SHARED:841},
        'bases':model.BASES,'sound_kernels':model.SOUNDS,'strengths':model.signal.STRENGTHS,
        'heads_per_allocation':18,'new_prediction_rows':NEW_ROWS,'new_score_rows':SCORE_ROWS,
        'geometry':note['geometry'],'nuisance':note['nuisance'],'personal':note['personal'],
        'controls':note['controls'],'fallback':note['fallback'],'calibration':note['calibration'],
        'required_parent_control':{'predictive_plan_sha256':sha(parent.OUT/'study_plan.json'),'control_scores':64672},
        'verification':'Fullrefit+three realraw/calblinds. Independentofficialtargets,allouter/innerkeys,own10/query/availability/zero/default/missingfallbacks,base4SHA/parentjoint,geometry/width/covariance AND everytrainingevidencesum. IndependentGaussianformula usesslogdet+generalsolve,atol1e-8pertrial evidence;argmax checkedwith2e-8tolerance. CSV/geometry/covariance rtol0atol1e-12;internalfallbackexact. Ownprediction+36controlartifactledgers. Mainaudioselectionandpredeclaredsecondaryconstantselectionverifiedseparately.',
        'gate':{'minimum_gain':.01,'minimum_fraction_improved_ids':.6,'ci_above_zero':True},
        'large_gain_relative':.2,'fresh_test_opened':False,'limits':note['limits']}
    with (OUT/'study_plan.json').open('x') as file:json.dump(config,file,indent=2)
    print('Frozen personal-audio predictive plan',sha(OUT/'study_plan.json'),flush=True)


def independently_verified_predictions():
    from verify_personal_audio_results import verify_predictions
    verify_predictions(sys.modules[__name__])


def secondary_scores():
    new=pd.read_csv(OUT/'development_cv.csv')
    selected=new.loc[new.model.map(constant_candidate)]
    assert len(selected)==288
    return pd.concat([controls(),selected],ignore_index=True)


def finalize():
    finalize_primary()
    scores=secondary_scores()
    paired=comparisons(scores,'setting',lambda name:not constant_candidate(name))
    choices={}
    for setting in [FULL,SHARED]:
        best=paired.loc[paired.setting.eq(setting)&paired.model.map(constant_candidate)].sort_values('model_mae').iloc[0]
        choice={name:best[name] for name in ['model','baseline','model_mae','baseline_mae','gain','relative_gain','ci_low','ci_high']}
        choice.update(improved_ids=int(best.improved_ids),ids=int(best.ids),
            fresh_gate_passed=bool(best.gain>=.01 and best.improved_ids/best.ids>=.6 and best.ci_low>0),
            large_development_gain=bool(best.relative_gain>=.2),fresh_test_opened=False)
        choices[setting]=choice
    assert prediction_proof()['passed']
    with (OUT/'calibration_control_selection.json').open('x') as file:json.dump(choices,file,indent=2)


def independently_verified_selection():
    report=verify_primary_selection()
    assert report['historic_control_scores']==64672 and report['new_scores']==1728
    choices=json.loads((OUT/'calibration_control_selection.json').read_text())
    for setting,group in secondary_scores().groupby('setting'):
        means=group.groupby('model').mae.mean();mask=means.index.map(constant_candidate)
        choice=choices[setting];best,baseline=choice['model'],choice['baseline']
        assert best in means.index[mask] and baseline in means.index[~mask]
        assert means[best]<=means[mask].min()+1e-12 and means[baseline]<=means[~mask].min()+1e-12
        wide=group.pivot(index='participant_id',columns='model',values='mae')
        assert len(wide)==32 and wide.notna().all().all()
        delta=(wide[baseline]-wide[best]).to_numpy()
        indices=np.random.default_rng(20261112).integers(0,32,size=(10000,32))
        low,high=np.quantile(delta[indices].mean(axis=1),[.025,.975])
        np.testing.assert_allclose([means[best],means[baseline],delta.mean(),delta.mean()/means[baseline],low,high],
            [choice[name] for name in ['model_mae','baseline_mae','gain','relative_gain','ci_low','ci_high']],rtol=0,atol=1e-12)
        improved=int((delta>1e-12).sum())
        assert choice['ids']==32 and choice['improved_ids']==improved
        assert choice['fresh_gate_passed']==bool(delta.mean()>=.01 and improved/32>=.6 and low>0)
        assert choice['large_development_gain']==bool(delta.mean()/means[baseline]>=.2) and not choice['fresh_test_opened']
    assert prediction_proof()['passed']
    report['secondary_constant_calibration_gain_independently_verified']=True
    with (OUT/'independent_verification.json').open('x') as file:json.dump(report,file,indent=2)


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == linear.policy_data.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Scored predictions are immutable')
    predictions, diagnostics = evaluate()
    assert config['source_hashes'] == hashes()
    scores = linear.score(predictions)
    assert len(scores) == SCORE_ROWS
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == linear.policy_data.environment()
    replay, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = replay.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(replay) == len(saved) == NEW_ROWS
    for column in ['target', 'prediction']:
        np.testing.assert_allclose(merged[column + '_actual'], merged[column + '_saved'], rtol=0, atol=1e-12)
    scores, saved_scores = linear.score(replay), pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(saved_scores, on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == len(saved_scores) == SCORE_ROWS
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-12)
    assert config['source_hashes'] == hashes()
    with (OUT / 'verification.json').open('x') as file:
        json.dump({'passed': True, 'all_new_predictions_refit': NEW_ROWS, 'all_new_scores_recomputed': SCORE_ROWS,
            'three_real_outcome_blinds': True, 'all_nested_prior_diagnostics_replayed': True,
            'source_environment_unchanged': True, 'final_control_comparison_pending': True}, file, indent=2)


def prediction_ledger():
    return {name: sha(OUT / name) for name in ['study_plan.json', 'development_config.json',
        'development_predictions.csv', 'development_cv.csv', 'development_diagnostics.json', 'verification.json']}


def prediction_proof():
    report = json.loads((OUT / 'independent_prediction_verification.json').read_text())
    assert report['passed'] and report['immutable_prediction_artifacts_sha256'] == prediction_ledger()
    return report


def finalize_primary():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and prediction_proof()['passed']
    prior = controls()
    ledger = control_ledger()
    scores = pd.read_csv(OUT / 'development_cv.csv')
    all_scores = pd.concat([prior, scores], ignore_index=True)
    assert len(all_scores) == ALL_SCORES and not all_scores.duplicated(KEYS[:-1]).any()
    paired = comparisons(all_scores, 'setting', lambda name: not candidate(name))
    paired = paired.loc[paired.model.str.startswith(PREFIX)]
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    choices = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        choices[setting] = choice
    assert ledger == control_ledger() and config['source_hashes'] == hashes() and prediction_proof()['passed']
    with (OUT / 'control_binding.json').open('x') as file:
        json.dump({'passed': True, 'parent_predictive_plan_sha256': config['required_parent_control']['predictive_plan_sha256'],
            'historic_scores': 64672, 'control_artifact_sha256': ledger}, file, indent=2)
    with (OUT / 'development_selection.json').open('x') as file:
        json.dump(choices, file, indent=2)
    print(json.dumps(choices, indent=2), flush=True)


def verify_primary_selection():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes()
    assert prediction_proof()['passed']
    binding = json.loads((OUT / 'control_binding.json').read_text())
    assert binding['passed'] and binding['control_artifact_sha256'] == control_ledger()
    assert binding['parent_predictive_plan_sha256'] == config['required_parent_control']['predictive_plan_sha256']
    all_scores = pd.concat([controls(), pd.read_csv(OUT / 'development_cv.csv')], ignore_index=True)
    assert len(all_scores) == ALL_SCORES and not all_scores.duplicated(KEYS[:-1]).any()
    selected = json.loads((OUT / 'development_selection.json').read_text())
    for setting, group in all_scores.groupby('setting'):
        means = group.groupby('model').mae.mean()
        mask = means.index.map(candidate)
        choice = selected[setting]; best, baseline = choice['model'], choice['baseline']
        assert best in means.index[mask] and baseline in means.index[~mask]
        assert means[best] <= means[mask].min() + 1e-12 and means[baseline] <= means[~mask].min() + 1e-12
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        assert len(wide) == 32 and wide.notna().all().all()
        delta = (wide[baseline] - wide[best]).to_numpy()
        indices = np.random.default_rng(20261112).integers(0, 32, size=(10000, 32))
        low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
        np.testing.assert_allclose([means[best], means[baseline], delta.mean(), delta.mean() / means[baseline], low, high],
            [choice[name] for name in ['model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']], rtol=0, atol=1e-12)
        improved = int((delta > 1e-12).sum())
        assert choice['ids'] == 32 and choice['improved_ids'] == improved
        assert choice['fresh_gate_passed'] == bool(delta.mean() >= .01 and improved / 32 >= .6 and low > 0)
        assert choice['large_development_gain'] == bool(delta.mean() / means[baseline] >= .2) and not choice['fresh_test_opened']
    assert config['source_hashes'] == hashes() and binding['control_artifact_sha256'] == control_ledger() and prediction_proof()['passed']
    return {'passed': True, 'new_predictions_refit_and_independently_verified': NEW_ROWS, 'new_scores': SCORE_ROWS, 'historic_control_scores': 64672, 'parent_and_all_earlier_control_proofs_verified': True, 'strongest_ALLcontrols_in_each_SAMEregime_verified': True, 'selection_CIs_and_unrounded_gates_independently_recomputed': True, 'source_and_control_artifact_hashes_unchanged': True, 'closed_or_reserved_ids_scored': False}


def sequence():
    state=OUT/'sequence_state.json'
    if state.exists() or (OUT/'study_plan.json').exists():raise FileExistsError('Do not start duplicate work or overwrite a frozen plan')
    def note(stage,**extra):
        value={'stage':stage,'updated_utc':datetime.now(timezone.utc).isoformat(),**extra}
        state.write_text(json.dumps(value,indent=2));print(json.dumps(value),flush=True)
    for label,stage in [('preflight','preflight'),('freeze','plan'),('development','development'),
            ('audit','audit'),('independent_predictions','verify_predictions'),('finalize','finalize'),('independent_selection','verify_selection')]:
        note(label)
        try:
            with (OUT/(label+'.log')).open('x',encoding='utf-8') as log:
                result=subprocess.run([sys.executable,__file__,'--stage',stage],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'{label} failed;preserve logs and frozen sources')
        except Exception:
            note('failed',failed_stage=label);raise
    assert json.loads((OUT/'independent_verification.json').read_text())['passed']
    note('completed_all_stages')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['preflight','plan','development','audit','verify_predictions','finalize','verify_selection','sequence'],required=True)
    with threadpool_limits(limits=1):
        {'preflight':preflight,'plan':plan,'development':development,'audit':audit,'verify_predictions':independently_verified_predictions,
            'finalize':finalize,'verify_selection':independently_verified_selection,'sequence':sequence}[parser.parse_args().stage]()
