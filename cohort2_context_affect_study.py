"""Pre-task emotion-conditioned cue means on the fixed C2 development pool."""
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
    assert 'Ran 5 tests' in unit and '\nOK\n' in unit.replace('\r\n','\n')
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

def evaluate(blind=False,pilot=False):
    frame,arrays,manifest,transfer=load()
    historic=json.loads((parent.OUT/'development_diagnostics.json').read_text())
    saved=parent_predictions();people=sorted(frame.participant_id.unique())
    sources=['cohort2_context_affect_study.py','context_affect_readout.py','verify_context_affect_results.py']
    guard={name:sha(ROOT/name) for name in sources};records=[];diagnostics={}
    for pid in people[:1] if pilot else people:
        assert guard=={name:sha(ROOT/name) for name in sources}
        tick=time.monotonic();train,valid=policy_data.fold(frame,pid)
        assert model.key_sha(train)==manifest[pid]['training_keys_sha256']
        bank,diagnostic=model.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
        expected=historic[pid]['models']['semantic']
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
                for style in model.STYLES:
                    old=saved.loc[saved.participant_id.eq(pid)&saved.setting.eq(setting)&saved.model.eq(parent_name(strategy,style))].set_index('start_marker')
                    assert len(old)==len(query)
                    np.testing.assert_allclose(values['semantic__'+style][take],old.loc[valid.start_marker.iloc[query],'prediction'],rtol=0,atol=1e-12)
                for name,prediction in values.items():
                    for (_,trial),value in zip(valid.iloc[query].iterrows(),prediction[take]):
                        records.append({'participant_id':pid,'setting':setting,'model':PREFIX+strategy+'__'+name,
                            'start_marker':trial.start_marker,'target':trial.rating_arousal,'prediction':value})
        diagnostics[pid]=diagnostic
        print('C2 conditional cue','preflight' if pilot else 'replay' if blind else 'development',pid,
            'seconds',round(time.monotonic()-tick,1),flush=True)
    result=pd.DataFrame(records)
    if not pilot:assert len(result)==NEW_ROWS and not result.duplicated(KEYS).any()
    return result,diagnostics


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == policy_data.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Scored predictions are immutable')
    predictions, diagnostics = evaluate()
    assert config['source_hashes'] == hashes()
    scores = score(predictions)
    assert len(scores) == SCORE_ROWS
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == policy_data.environment()
    replay, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = replay.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(replay) == len(saved) == NEW_ROWS
    for column in ['target', 'prediction']:
        np.testing.assert_allclose(merged[column + '_actual'], merged[column + '_saved'], rtol=0, atol=1e-12)
    scores, saved_scores = score(replay), pd.read_csv(OUT / 'development_cv.csv')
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
            'historic_scores': 40256, 'control_artifact_sha256': ledger}, file, indent=2)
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
    with (OUT / 'independent_verification.json').open('x') as file:
        json.dump({'passed': True, 'new_predictions_refit_and_independently_verified': NEW_ROWS,
            'new_scores': SCORE_ROWS, 'historic_control_scores': 40256,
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
