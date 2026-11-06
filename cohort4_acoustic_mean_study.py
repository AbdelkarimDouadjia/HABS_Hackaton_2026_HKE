"""Assigned acoustics on existing development IDs and fixed query sets."""
import argparse
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import acoustic_mean_readout as model
import extract_stimulus_audio as audio_input
import cohort4_personal_visual_study as previous
import calibration_policy_study as policy_data
from cohort4_crossed_response_study import score
from report_continued_studies import comparisons

ROOT = previous.ROOT
OUT = ROOT / 'out/cohort4/stimulus_audio/readout'
FULL, SHARED, KEYS, CORE = previous.FULL, previous.SHARED, previous.KEYS, previous.CORE
PREFIX = 'acoustic_mean__'
NEW_ROWS, ALL_ROWS, SCORE_ROWS = 144976, 1449924, 48928
sha = previous.sha


def hashes():
    names = ['acoustic_mean_readout.py', 'test_acoustic_mean_readout.py', 'cohort4_acoustic_mean_study.py',
        'run_acoustic_mean_sequence.py', 'verify_acoustic_mean_results.py', 'stimulus_audio_protocol.json',
        'verify_personal_visual_results_v2.py', 'test_personal_visual_verification.py',
        'out/stimulus_audio_feasibility/readout_unit.log',
        'out/cohort4/stimulus_audio/features.npz', 'out/cohort4/stimulus_audio/feature_stamp.json',
        'out/cohort4/stimulus_audio/feature_verification.json']
    names += [str((previous.OUT / name).relative_to(ROOT)) for name in
        ['study_plan.json', 'development_config.json', 'development_predictions.csv',
         'development_diagnostics.json', 'verification.json', 'independent_verification.json']]
    return {**previous.hashes(), **audio_input.hashes(), **{name: sha(ROOT / name) for name in names}}


def controls():
    config = json.loads((previous.OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == previous.hashes()
    assert json.loads((previous.OUT / 'verification.json').read_text())['passed']
    proof = json.loads((previous.OUT / 'independent_verification.json').read_text())
    assert proof['passed'] and proof['verifier_version'] == 2 and proof['predictions_selection_and_scored_protocol_unchanged']
    assert proof['verifier_sha256'] == sha(ROOT / 'verify_personal_visual_results_v2.py')
    assert proof['original_frozen_verifier_sha256'] == config['source_hashes']['verify_personal_visual_results.py']
    for name, expected in proof['immutable_study_artifact_sha256'].items():
        assert sha(previous.OUT / name) == expected
    result = pd.read_csv(previous.OUT / 'development_predictions.csv')[CORE]
    assert len(result) == 1304948 and not result.duplicated(KEYS).any()
    return result


def load():
    frame, _, manifest, transfer = previous.load()
    plan, rows = audio_input.load()
    proof = json.loads((audio_input.OUT / 'feature_verification.json').read_text())
    assert proof['passed'] and proof['source_hashes_unchanged']
    assert proof['target_columns_read'] == [] and not proof['predictive_performance_computed']
    assert proof['protocol_sha256'] == sha(audio_input.PROTOCOL)
    path = audio_input.OUT / 'features.npz'
    assert proof['features_sha256'] == sha(path)
    with np.load(path, allow_pickle=False) as cache:
        names, available = cache['video'].astype(str), cache['available'].copy()
        means, sequences = cache['mean'].copy(), cache['sequence'].copy()
    assert means.shape == (244,136) and sequences.shape == (244,680) and available.dtype == bool
    assert np.isfinite(means[available]).all() and np.isfinite(sequences[available]).all()
    assert np.isnan(means[~available]).all() and np.isnan(sequences[~available]).all()
    assert set(names) == {row['video'] for row in rows}
    lookup = {name.casefold(): i for i,name in enumerate(names)}
    assert len(lookup) == 244
    frame = frame.copy()
    frame['audio_row'] = [lookup[str(video).casefold()] for video in frame.video]
    frame['audio_available'] = available[frame.audio_row.to_numpy(dtype=int)]
    assert len(frame) == 1427 and set(frame.audio_row) == set(range(244))
    arrays = {'mean':means,'sequence':sequences,'available':available}
    return frame, arrays, manifest, transfer


def evaluate(blind=False, pilot=False):
    frozen = hashes()
    frame, arrays, manifest, transfer = load()
    historical = json.loads((previous.OUT / 'development_diagnostics.json').read_text())
    records, diagnostics = [], {}
    people = sorted(frame.participant_id.unique())
    for pid in people[:1] if pilot else people:
        assert hashes() == frozen
        tick = time.monotonic()
        train, valid = policy_data.fold(frame, pid)
        allocation = manifest[pid]
        assert model.key_sha(train) == allocation['training_keys_sha256']
        bank, diagnostic = model.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        for key in ['residual_sha256','raw_sha256','reference_sha256','joint_covariance_sha256']:
            assert diagnostic['models']['semantic'][key] == historical[pid]['bases']['semantic'][key]
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            poison = valid.copy();poison.rating_arousal = 'unread query outcome'
            alternate, _ = model.fit_means(train, poison, arrays)
            for name in model.MEANS:
                np.testing.assert_array_equal(bank[name]['raw'], alternate[name])
        lookup = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        common = np.asarray([lookup[int(marker)] for marker in allocation['query_markers']])
        full = np.arange(10, len(valid))[model.personal.old.hierarchy.style.query_mask(valid, 10)]
        diagnostic.update(allocation=allocation, selected_markers={})
        for strategy in ['chronological', 'mse']:
            markers = transfer[pid]['selected_markers'][strategy]
            selected = np.asarray([lookup[int(marker)] for marker in markers])
            assert len(selected) == len(set(selected)) == 10
            assert set(model.video_keys(valid.video.iloc[selected])).isdisjoint(model.video_keys(valid.video.iloc[common]))
            ordered, positions = policy_data.policy.ordered(valid, selected)
            hidden = ordered.copy();hidden.loc[10:, 'rating_arousal'] = np.nan
            predictions = model.predictions(hidden, positions, bank)
            if check_blind:
                alternate = model.predictions(ordered, positions, bank)
                for name in predictions:
                    np.testing.assert_array_equal(predictions[name], alternate[name])
            diagnostic['selected_markers'][strategy] = markers
            query_lookup = {int(position): i for i, position in enumerate(positions[10:])}
            for setting, query in [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else []):
                take = [query_lookup[int(position)] for position in query]
                for head, prediction in predictions.items():
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), prediction[take]):
                        records.append({'participant_id': pid, 'setting': setting, 'model': PREFIX + strategy + '__' + head,
                            'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        diagnostics[pid] = diagnostic
        print('Acoustic mean', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == NEW_ROWS
    return result, diagnostics


def candidate(name):
    return name.startswith(PREFIX) and '__acoustic_' in name


def preflight():
    result, diagnostics = evaluate(blind=True, pilot=True)
    controls()
    assert len(diagnostics) == 1 and result.model.nunique() == 104
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'all52_heads_each_allocation': True, 'hidden_outcome_columns_not_required': True,
        'real_raw_and_calibration_outcome_blinds': True, 'predictive_error_statistics_computed': False}, indent=2))


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    assert json.loads((OUT / 'preflight.json').read_text())['source_hashes'] == hashes()
    path = OUT / 'study_plan.json'
    if path.exists():
        raise FileExistsError('The predictive plan is immutable')
    config = {'source_hashes': hashes(), 'environment': policy_data.environment(),
        'hypothesis': 'Assigned-stimulus acoustic dynamics may explain arousal beyond categorical/visual content and personal priors.',
        'development_ids':32,'development_rows':1427,'unique_clips':244,'queries':{FULL:1106,SHARED:841},
        'means':model.MEANS,'styles':model.STYLES,
        'features':'Global136 or orderedfivephase680acoustics fromverified48kfirst10sinput. No filename/identity/category/duration/codec or aggregate outcome asacoustic regressors. Missingstreams explicit; silencevalid.',
        'stages':'Population: trainmedian+Ridge on y-median. Context: exact inherited combinedsemantic Ridge20+Ridge on y-sem_train. Acousticcolumnmean/std fittedon currenteligibletrainingtrials after allheldID/everyvideoexclusions; std<=1e-10uses1. NOrowL2normalization, preserving level. FixedRidge20/100/1000, nointercept, macroIDweights overeligibleaudio trainingrows. Duplicateclipcompression algebraically identicaltofulltrialweightedRidge.',
        'personal':'Separate innerheldID/everyvideo OOFfullmeanresiduals andintended.1hetero/joint.1priors forEACHmean. Population/half/intended/joint styles fixed. Semanticraw/residual/prior hashes must match independentlyverifiedpersonalvisualparent.',
        'calibration':'Own10chronological orunchangedfrozenMSElabels, same1106first10/841offlinecommon queries andallvideobudgetexclusions. NoqueryA/V/D/postreport/outlier/demographic/identityregressors.',
        'fallback':'Unavailableaudioquery,orinsufficienteligibletrainingaudio,getsEXACTmatching semantic head AFTERcalibration. Raw unavailablemean alsosemantic. No participant/trial removed.',
        'controls':'All1304948verifiedparentpredictions,includingallvisual,personalvisual,EEG/body andsemanticcontrols; parentindependentV2source/hash/artifactledgersbound. Add matchingnewsemanticcontrols. Compare bestaudio with strongestALLnonaudio controls in SAMEregime.',
        'new_prediction_rows':NEW_ROWS,'all_prediction_rows':ALL_ROWS,'score_rows':SCORE_ROWS,
        'numeric_verification':'ExternalCSV/control/parentroundtripchecks rtol0atol1e-12; within-new-model missingfallbackexact. Selectionminima1e-12numericroundtrip tolerance; unroundedgates.',
        'gate':{'minimum_gain':.01,'minimum_fraction_improved_ids':.6,'ci_above_zero':True},'large_gain_relative':.2,'fresh_test_opened':False,
        'scope':'Existing32C4developmentonly; all55closed/16protected excluded. Original1..9continuousarousalunchanged; no newparticipantoutcomes opened.',
        'limits':'NEWstimulus-acoustic inputregime, not physiologicaldecoding. Development-selected intervals descriptive. First10sassignedasset, actualplaybackoffset/listeningvolumeunknown. Humanoverlap acrosscohortsunknown. A futureindependentconfirmationneedsaseparatefrozenprotocol.'}
    path.write_text(json.dumps(config, indent=2))
    print('Frozen acoustic predictive protocol', sha(path), flush=True)


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == policy_data.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Do not overwrite scored outputs')
    new, diagnostics = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == ALL_ROWS and not combined.duplicated(KEYS).any()
    scores = score(combined)
    assert len(scores) == SCORE_ROWS
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == policy_data.environment()
    new, diagnostics = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    match = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(combined) == len(saved) == ALL_ROWS
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(match[col + '_actual'], match[col + '_saved'], rtol=0, atol=1e-12)
    scores = score(combined)
    saved_scores = pd.read_csv(OUT / 'development_cv.csv')
    match = scores.merge(saved_scores, on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == len(saved_scores) == SCORE_ROWS
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-12)
    paired = comparisons(scores, 'setting', lambda name: not candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        selected = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        selected.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = selected
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    (OUT / 'verification.json').write_text(json.dumps({'passed': True, 'all_prediction_rows_refit_verified': len(combined),
        'all_scores_recomputed': len(scores), 'three_real_outcome_blinds': True,
        'all_nested_fullmean_residual_and_prior_hashes_match': True,
        'source_hashes_unchanged': config['source_hashes'] == hashes(), 'closed_or_reserved_ids_scored': False}, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit}[parser.parse_args().stage]()
