"""Prospective nonlinear acoustics; keep historic predictions by immutable reference."""
import argparse
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import nonlinear_acoustic_readout as model
import cohort4_acoustic_mean_study as parent
from report_continued_studies import comparisons

ROOT = parent.ROOT
OUT = ROOT / 'out/cohort4/stimulus_audio/nonlinear'
PREFIX = 'nonlinear_audio__'
FULL, SHARED, KEYS, CORE = parent.FULL, parent.SHARED, parent.KEYS, parent.CORE
NEW_ROWS, SCORE_ROWS = 167280, 5760
FILES = ['nonlinear_acoustic_readout.py', 'test_nonlinear_acoustic_readout.py',
    'cohort4_nonlinear_acoustic_study.py', 'verify_nonlinear_acoustic_results.py',
    'run_nonlinear_acoustic_sequence.py', 'absolute_loss.py', 'test_absolute_loss.py',
    'out/stimulus_audio_feasibility/nonlinear_unit.log']


def hashes():
    names = FILES + [str((parent.OUT / name).relative_to(ROOT)) for name in
        ['study_plan.json', 'development_config.json', 'development_predictions.csv',
         'development_cv.csv', 'development_diagnostics.json', 'development_selection.json',
         'verification.json', 'independent_verification.json']]
    return {**parent.hashes(), **{name: parent.sha(ROOT / name) for name in names}}


def controls():
    config = json.loads((parent.OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == parent.hashes()
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((parent.OUT / name).read_text())['passed']
    result = pd.read_csv(parent.OUT / 'development_cv.csv')
    assert len(result) == 48928 and not result.duplicated(KEYS[:-1]).any()
    return result


def evaluate(blind=False, pilot=False):
    frame, arrays, manifest, transfer = parent.load()
    historic = json.loads((parent.OUT / 'development_diagnostics.json').read_text())
    source_guard = {name: parent.sha(ROOT / name) for name in FILES}
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert source_guard == {name: parent.sha(ROOT / name) for name in FILES}
        tick = time.monotonic()
        train, valid = parent.policy_data.fold(frame, pid)
        allocation = manifest[pid]
        assert model.key_sha(train) == allocation['training_keys_sha256']
        bank, diagnostic = model.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        for key in ['residual_sha256', 'raw_sha256', 'reference_sha256', 'joint_covariance_sha256']:
            assert diagnostic['models']['semantic'][key] == historic[pid]['models']['semantic'][key]
        check = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check:
            poison = valid.copy(); poison.rating_arousal = 'unread query outcome'
            alternate, _ = model.fit_means(train, poison, arrays)
            for name in model.MEANS:
                np.testing.assert_array_equal(bank[name]['raw'], alternate[name])
        lookup = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        common = np.asarray([lookup[int(marker)] for marker in allocation['query_markers']])
        full = np.arange(10, len(valid))[model.personal.old.hierarchy.style.query_mask(valid, 10)]
        diagnostic.update(allocation=allocation, selected_markers={})
        for strategy in ['chronological', 'mse']:
            markers = transfer[pid]['selected_markers'][strategy]
            chosen = np.asarray([lookup[int(marker)] for marker in markers])
            assert len(chosen) == len(set(chosen)) == 10
            assert set(model.video_keys(valid.video.iloc[chosen])).isdisjoint(model.video_keys(valid.video.iloc[common]))
            ordered, positions = parent.policy_data.policy.ordered(valid, chosen)
            hidden = ordered.copy(); hidden.loc[10:, 'rating_arousal'] = np.nan
            values = model.predictions(hidden, positions, bank)
            if check:
                alternate = model.predictions(ordered, positions, bank)
                for name in values:
                    np.testing.assert_array_equal(values[name], alternate[name])
            diagnostic['selected_markers'][strategy] = markers
            query_lookup = {int(position): i for i, position in enumerate(positions[10:])}
            for setting, query in [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else []):
                take = [query_lookup[int(position)] for position in query]
                for name, prediction in values.items():
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), prediction[take]):
                        records.append({'participant_id': pid, 'setting': setting,
                            'model': PREFIX + strategy + '__' + name, 'start_marker': trial.start_marker,
                            'target': trial.rating_arousal, 'prediction': value})
        diagnostics[pid] = diagnostic
        print('Nonlinear sound', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == NEW_ROWS and not result.duplicated(KEYS).any()
    return result, diagnostics


def candidate(name):
    return name.startswith(PREFIX) and ('__rbf_' in name or '__hgb_' in name)


def preflight():
    result, diagnostics = evaluate(blind=True, pilot=True)
    controls()
    assert len(diagnostics) == 1 and result.model.nunique() == 120
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'preflight.json').open('x') as file:
        json.dump({'passed': True, 'source_hashes': hashes(), 'all60_heads_each_allocation': True,
            'raw_and_calibration_outcome_blinds': True, 'semantic_fullmean_prior_inheritance': True,
            'predictive_error_statistics_computed': False}, file, indent=2)


def plan():
    assert json.loads((OUT / 'preflight.json').read_text())['source_hashes'] == hashes()
    config = {'source_hashes': hashes(), 'environment': parent.policy_data.environment(),
        'hypothesis': 'Nonlinear absolute sound-level and spectral/dynamic relationships may survive where linear acoustic means failed.',
        'development_ids': 32, 'development_rows': 1427, 'unique_clips': 244,
        'queries': {FULL: 1106, SHARED: 841}, 'new_prediction_rows': NEW_ROWS, 'new_score_rows': SCORE_ROWS,
        'means': model.MEANS, 'specs': model.SPECS, 'styles': model.STYLES,
        'features': 'Verified first10s48k input only: mean136; dynamics48=8global physical summaries plus the same8 in each5phase. No metadata/ID/duration/target aggregates as sound covariates.',
        'kernel': 'Train-trial column mean/std; std<=1e-10 uses1, no row normalization. RBF exp(-squaredDistance/(2*medianPositiveUniqueTrainingClipSquaredDistance)); defaultwidth1 ifallidentical. Alpha1/20, weighted-mean intercept; exact weighted-trial Ridge compressed only after all exclusions.',
        'trees': 'Dynamics48 only. HGB80iterations/learning.05/leaves7/min40trialrows/l2=10/maxbins63/noearlystopping/seed20261111. Squared loss or previouslytested zero-tie L1 median line-search loss; actual trial residuals and macroIDweights; no L1 averaging across clips.',
        'mean': 'Inherited combinedsemantic+0.25or1 times fitted sound residual. Constantweightedmean/median residual means with fullymatched priors retained as additional nuisance controls.',
        'priors': 'Each fullmean has separate innerheldID/everyheldvideo OOFresiduals and intended.1hetero/joint.1 personal priors. All scalers/widths/bins/centers/weights fit only after both exclusions. Same population/half/intended/joint styles.',
        'calibration': 'Unchanged own10 chronological or frozenMSE, same1106first10/841common queries; no unionlabels, no queryA/V/D, postreports, outliers, demographics or identity regressors. Original continuous1..9 A.',
        'fallback': 'Unavailable sound or insufficient30audio trials/3IDs: exact semantic head aftercalibration, includingconstant controls. Silence is valid; all1427trials retained.',
        'controls': 'All48928scores from independentlyverified1,449,924parentpredictions retained by immutable hashed reference, without duplicating150MB. Strongest ALLold or newnonacoustic controls selected separately in each SAMEqueryregime.',
        'verification': 'Fullrefit+three real raw/calibration blinds+independent officialtarget/exclusion/keys/budget/control/score/selection verification. ExternalCSV rtol0atol1e-12, internalfallback exact.',
        'scope': 'C4existing32development only; all55closed,16protected and14reservedeligible sessions untouched. Humanoverlap acrosscohortsunknown. Assignedstimulus prior, not physiology/online/clinical gain. Playbackoffset/listeningvolumeunknown.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'intervals': 'Development-selected/descriptive; a future independenttest requires separate frozenconfirmation.',
        'primary_reference': 'https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html'}
    with (OUT / 'study_plan.json').open('x') as file:
        json.dump(config, file, indent=2)
    print('Frozen nonlinear sound plan', parent.sha(OUT / 'study_plan.json'), flush=True)


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == parent.policy_data.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Scored outputs are immutable')
    predictions, diagnostics = evaluate()
    assert config['source_hashes'] == hashes()
    scores = parent.score(predictions)
    assert len(scores) == SCORE_ROWS
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == parent.policy_data.environment()
    replay, diagnostics = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = replay.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(replay) == len(saved) == NEW_ROWS
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(merged[col + '_actual'], merged[col + '_saved'], rtol=0, atol=1e-12)
    scores = parent.score(replay)
    saved_scores = pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(saved_scores, on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == len(saved_scores) == SCORE_ROWS
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-12)
    paired = comparisons(pd.concat([controls(), scores], ignore_index=True), 'setting', lambda name: not candidate(name))
    # Save only new comparisons; historic predictions and scores stay in their original files.
    paired = paired.loc[paired.model.str.startswith(PREFIX)]
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = choice
    assert config['source_hashes'] == hashes()
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    (OUT / 'verification.json').write_text(json.dumps({'passed': True, 'all_new_predictions_refit': NEW_ROWS,
        'new_scores_recomputed': SCORE_ROWS, 'historic_scores_by_unchanged_reference': 48928,
        'three_real_outcome_blinds': True, 'all_nested_diagnostics_and_priors_replayed': True,
        'source_hashes_unchanged': True, 'closed_or_reserved_ids_scored': False}, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit}[parser.parse_args().stage]()
