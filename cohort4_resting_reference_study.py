"""Quiet-rest reference experiment after the prior C4 study is fully audited."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort4_conditional_physiology_study as parent
import resting_reference_readouts as model
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/resting_reference/study'
PRIMARY, SECONDARY = parent.PRIMARY, parent.SECONDARY
KEYS, CORE = parent.KEYS, parent.CORE


def hashes():
    names = ['cohort4_resting_reference_study.py', 'preflight_resting_reference.py',
        'out/cohort4/resting_reference/preflight.json', 'out/cohort4/resting_reference/feature_verification.json']
    names += [str((parent.OUT / name).relative_to(ROOT)) for name in
        ['development_predictions.csv', 'development_config.json', 'verification.json', 'independent_verification.json']]
    return {**parent.hashes(), **model.hashes(), **{name: parent.sha(ROOT / name) for name in names}}


def controls():
    assert json.loads((parent.OUT / 'verification.json').read_text())['passed']
    assert json.loads((parent.OUT / 'independent_verification.json').read_text())['passed']
    assert json.loads((parent.OUT / 'development_config.json').read_text())['source_hashes'] == parent.hashes()
    result = pd.read_csv(parent.OUT / 'development_predictions.csv')
    assert not result.duplicated(KEYS).any() and len(result) == 609411
    return result[CORE]


def evaluate(blind=False, pilot=False):
    frozen = hashes()
    base, verified, manifest, queries = parent.load()
    frame = model.add_reference(base)
    np.testing.assert_array_equal(frame.rating_arousal, base.rating_arousal)
    np.testing.assert_array_equal(frame.start_marker, base.start_marker)
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == frozen
        valid = model.shared.context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = model.shared.context.context.strict_training(frame, valid)
        no_labels = valid.copy()
        no_labels.rating_arousal = np.nan
        effects, fallback, available, diagnostic = model.raw_predictions(train, no_labels)
        diagnostics[pid] = diagnostic
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            other, f, a, d = model.raw_predictions(train, valid)
            assert diagnostic == d and fallback == f
            for name in effects:
                np.testing.assert_array_equal(effects[name], other[name])
            for name in available:
                np.testing.assert_array_equal(available[name], a[name])
        lookup = {int(marker): index for index, marker in enumerate(valid.start_marker)}
        coverage = np.array([lookup[int(marker)] for marker in manifest['folds'][pid]['selected_markers']['coverage']])
        for setting, indices in [(PRIMARY, np.arange(10)), (SECONDARY, coverage)]:
            ordered, positions = parent.reorder(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            reordered = {name: values[positions] for name, values in effects.items()}
            presence = {name: values[positions] for name, values in available.items()}
            predictions = model.calibrate(train, hidden, reordered, fallback, presence)
            if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
                other = model.calibrate(train, ordered, reordered, fallback, presence)
                for name in predictions:
                    np.testing.assert_array_equal(predictions[name], other[name])
            eligible = positions[10:][model.shared.context.context.distribution.previous.hierarchy.style.query_mask(ordered, 10)]
            eligible_lookup = {int(position): index for index, position in enumerate(eligible)}
            query_markers = queries.loc[queries.participant_id.eq(pid) & queries.setting.eq(setting), 'start_marker'].tolist()
            query_positions = [lookup[int(marker)] for marker in query_markers]
            assert set(query_positions).issubset(eligible_lookup)
            take = [eligible_lookup[position] for position in query_positions]
            for head, values in predictions.items():
                prediction = values[take]
                assert np.isfinite(prediction).all() and np.all((prediction >= 1) & (prediction <= 9))
                for (_, trial), value in zip(valid.iloc[query_positions].iterrows(), prediction):
                    records.append({'participant_id': pid, 'setting': setting, 'model': 'resting__' + head,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Quiet-rest study', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    assert hashes() == frozen
    return pd.DataFrame(records), diagnostics, verified


def preflight():
    predictions, diagnostics, verified = evaluate(blind=True, pilot=True)
    controls()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'all_previous_609411_control_rows_preserved': True, 'development_only': True,
        'both_regimes': True, 'new_heads_per_regime': 90}, indent=2))
    print('Quiet-rest complete-controls preflight passed', flush=True)


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': parent.environment(), 'development_ids': 32,
        'development_trials': 1427, 'queries': {PRIMARY: 1106, SECONDARY: 841},
        'scope': 'ExistingC4development only; noC2/C4closed orC3reserve8. Same target, tenlabel allocations, querykeys and strictID/everyvideo exclusions.',
        'hypothesis': 'A pre-task quiet-rest anchor may preserve physiology obscured by within-emotional-batch centering.',
        'references': 'Two measured10s windows withinmarker10002quiet30s, finitewindowmedian69features. 62EEGlogpower/relative/channelrelative, GSRlog1pmedianconductance,5ECGlevel/variation,pupillevel.',
        'candidates': 'Globaltrain-only imputation/scaling andRidge100/1000 of taskminusrest or task+rest; EEG62/fusion69.',
        'controls': 'Same penalties/target/scaling forrawtask,unlabeledwithinIDmedian/IQRtask,restonly,qualityandalltask/restmissingnessflags. All313earlierheads/609411rows retained, includingcontext and physiology.',
        'secondary_discovery': 'Also report everynewhead, includingrestonly controls, versusstrongestprevious313headreference. Thiscannotprove theprimaryrest-correctionhypothesis; a usefulnewcontrol would needitsownfrozen confirmation.',
        'normalization_guard': 'No within-ID centering aftersubtractingconstantrestreference: thiscancelsit. OriginalwithinIDtaskcontrol explicitly retained; prospectivecausalclaim notmade.',
        'target': 'Same nestedID/video-OOF semantic residual/personmedian centering. NootherIDs globalOOFcache used forfitting.',
        'calibration': 'Same quarter/full residualblends,half-offset/originaladaptivehierarchy. Onlyown10values. No pairedrestinput=>exactcalibratedrawtaskfallback; missingtask=>semanticqualityfallback; noqueryrowdrop.',
        'fresh_gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'descriptive_ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Exploratorydevelopmentselection. Quietrestmaydifferinstress/posture/illumination; notaneutralarousallabelorcausalmarker. Originalofflineunlabeledalignmentcontrol; unknowncrosscohorthumanoverlap.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostics, verified = evaluate()
    historical = controls()
    predictions = pd.concat([new, historical], ignore_index=True)
    assert not predictions.duplicated(KEYS).any()
    scores = parent.score(predictions)
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    config.update(data_verification=verified, new_prediction_rows=len(new), cached_control_rows=len(historical))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def candidate(name):
    return name.startswith('resting__') and model.is_candidate(name.split('__', 1)[1])


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == parent.environment()
    new, diagnostics, verified = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    assert verified == config['data_verification']
    predictions = pd.concat([new, controls()], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = predictions.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(predictions) == len(saved)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    scores = parent.score(predictions)
    old = pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(old, on=KEYS[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(scores) == len(old)
    np.testing.assert_allclose(merged.mae_new, merged.mae_old, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    choices = {}
    for setting in [PRIMARY, SECONDARY]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        choices[setting] = choice
    (OUT / 'development_selection.json').write_text(json.dumps(choices, indent=2))
    discovery = comparisons(scores, 'setting', lambda name: not name.startswith('resting__'))
    discovery.to_csv(OUT / 'new_heads_vs_previous.csv', index=False)
    check = {'passed': True, 'new_predictions_refit_replayed': len(new), 'cached_controls_hash_verified': len(controls()),
        'all_scores_recomputed': len(scores), 'all_prediction_rows_verified': len(saved),
        'all32nested_nuisance_fits_refit': True, 'three_raw_and_calibration_blinds': True,
        'source_hashes_unchanged': hashes() == config['source_hashes'], 'closed_or_reserved_ids_used': False}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=2), flush=True)
    print(json.dumps(choices, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[args.stage]()
