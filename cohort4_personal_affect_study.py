"""Personal affect covariance, original C4 development IDs and fixed queries."""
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
    assert 'Ran 4 tests' in unit and '\nOK\n' in unit.replace('\r\n','\n')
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

def controls():
    config = json.loads((parent.OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == parent.hashes()
    assert parent.prediction_proof()['passed']
    assert json.loads((parent.OUT / 'independent_verification.json').read_text())['passed']
    binding = json.loads((parent.OUT / 'control_binding.json').read_text())
    assert binding['passed'] and binding['control_artifact_sha256'] == parent.control_ledger()
    earlier = parent.controls()
    latest = pd.read_csv(parent.OUT / 'development_cv.csv')
    assert len(earlier) == 66400 and len(latest) == 4992
    result = pd.concat([earlier, latest], ignore_index=True)
    assert len(result) == 71392 and not result.duplicated(KEYS[:-1]).any()
    return result


def control_ledger():
    files = ['study_plan.json', 'development_config.json', 'development_predictions.csv',
        'development_cv.csv', 'development_diagnostics.json', 'development_selection.json',
        'verification.json', 'independent_prediction_verification.json', 'control_binding.json',
        'independent_verification.json']
    return {**parent.control_ledger(),
        **{str((parent.OUT / name).relative_to(ROOT)): sha(parent.OUT / name) for name in files}}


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


def finalize():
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
            'historic_scores': 71392, 'control_artifact_sha256': ledger}, file, indent=2)
    with (OUT / 'development_selection.json').open('x') as file:
        json.dump(choices, file, indent=2)
    print(json.dumps(choices, indent=2), flush=True)


def independently_verified_selection():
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
    with (OUT / 'independent_verification.json').open('x') as file:
        json.dump({'passed': True, 'new_predictions_refit_and_independently_verified': NEW_ROWS,
            'new_scores': SCORE_ROWS, 'historic_control_scores': 71392,
            'parent_and_all_earlier_control_proofs_verified': True,
            'strongest_ALLcontrols_in_each_SAMEregime_verified': True,
            'selection_CIs_and_unrounded_gates_independently_recomputed': True,
            'source_and_control_artifact_hashes_unchanged': True, 'closed_or_reserved_ids_scored': False}, file, indent=2)


def sequence():
    state = OUT / 'sequence_state.json'
    if state.exists() or (OUT / 'study_plan.json').exists():
        raise FileExistsError('Do not start duplicate work or overwrite a frozen plan')
    def note(stage, **extra):
        value = {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **extra}
        state.write_text(json.dumps(value, indent=2)); print(json.dumps(value), flush=True)
    for label, stage in [('preflight', 'preflight'), ('freeze', 'plan'), ('development', 'development'),
            ('audit', 'audit'), ('independent_predictions', 'verify_predictions'),
            ('finalize', 'finalize'), ('independent_selection', 'verify_selection')]:
        note(label)
        try:
            with (OUT / (label + '.log')).open('x', encoding='utf-8') as log:
                result = subprocess.run([sys.executable, __file__, '--stage', stage], cwd=ROOT,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'{label} failed; preserve the stage log and frozen sources')
        except Exception:
            note('failed', failed_stage=label)
            raise
    assert json.loads((OUT / 'independent_verification.json').read_text())['passed']
    note('completed_all_stages')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit', 'verify_predictions',
        'finalize', 'verify_selection', 'sequence'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit,
            'verify_predictions': independently_verified_predictions, 'finalize': finalize,
            'verify_selection': independently_verified_selection, 'sequence': sequence}[parser.parse_args().stage]()
