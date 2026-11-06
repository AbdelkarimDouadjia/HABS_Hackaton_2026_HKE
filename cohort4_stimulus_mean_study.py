"""New pixel-content input regime, existing development IDs and fixed query sets."""
import argparse
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import stimulus_mean_readout as model
import extract_stimulus_visual as visual_input
import cohort4_token_mean_study as previous
from report_continued_studies import comparisons

ROOT = previous.ROOT
OUT = ROOT / 'out/cohort4/stimulus_visual/readout'
FULL, SHARED, KEYS, CORE = previous.FULL, previous.SHARED, previous.KEYS, previous.CORE
PREFIX = 'stimulus_mean__'
NEW_ROWS, ALL_ROWS, SCORE_ROWS = 156128, 1238036, 41632
sha = previous.sha


def hashes():
    names = ['stimulus_mean_readout.py', 'test_stimulus_mean_readout.py', 'cohort4_stimulus_mean_study.py',
        'run_stimulus_mean_sequence.py',
        'verify_stimulus_mean_results.py', 'stimulus_visual_protocol.json',
        'out/cohort4/stimulus_visual/features.npz', 'out/cohort4/stimulus_visual/feature_stamp.json',
        'out/cohort4/stimulus_visual/feature_verification.json', 'out/stimulus_clip_feasibility/readout_unit.log']
    names += [str((previous.OUT / name).relative_to(ROOT)) for name in
        ['development_config.json', 'development_predictions.csv', 'development_diagnostics.json',
         'verification.json', 'independent_verification.json']]
    return {**previous.hashes(), **visual_input.hashes(), **{name: sha(ROOT / name) for name in names}}


def controls():
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((previous.OUT / name).read_text())['passed']
    result = pd.read_csv(previous.OUT / 'development_predictions.csv')[CORE]
    assert len(result) == 1081908 and not result.duplicated(KEYS).any()
    return result


def load():
    # The verified parent preserves all official-label joins, masks and own10 policies.
    frame, old_arrays, manifest, transfer = previous.load()
    plan, rows = visual_input.load()
    proof = json.loads((visual_input.OUT / 'feature_verification.json').read_text())
    assert proof['passed'] and proof['source_hashes_unchanged']
    assert proof['target_columns_read'] == [] and not proof['predictive_performance_computed']
    assert proof['protocol_sha256'] == sha(visual_input.PROTOCOL)
    path = visual_input.OUT / 'features.npz'
    assert proof['features_sha256'] == sha(path)
    with np.load(path, allow_pickle=False) as cache:
        names, vectors = cache['video'].astype(str), cache['frame_embeddings'].copy()
    assert vectors.shape == (244, 5, 512) and np.isfinite(vectors).all()
    assert set(names) == {r['video'] for r in rows}
    lookup = {name.casefold(): i for i, name in enumerate(names)}
    assert len(lookup) == 244
    frame['visual_row'] = [lookup[str(video).casefold()] for video in frame.video]
    assert set(frame.visual_row) == set(range(244))
    assert set(frame.participant_id) == set(plan['development_ids'])
    arrays = {'quality': old_arrays['quality'], 'mean': vectors.mean(axis=1).astype(float),
        'sequence': vectors.reshape(244, 2560).astype(float)}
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
        train, valid = previous.crossed.previous.old.fold(frame, pid)
        allocation = manifest[pid]
        assert model.key_sha(train) == allocation['training_keys_sha256']
        bank, diagnostic = model.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        for unchanged in ['semantic', 'quality']:
            assert diagnostic['models'][unchanged] == historical[pid]['models'][unchanged]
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
            ordered, positions = previous.crossed.previous.old.policy.ordered(valid, selected)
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
        print('Stimulus mean', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == NEW_ROWS
    return result, diagnostics


def candidate(name):
    return name.startswith(PREFIX) and '__vision_' in name


def preflight():
    result, diagnostics = evaluate(blind=True, pilot=True)
    controls()
    assert len(diagnostics) == 1 and result.model.nunique() == 112
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'all56_heads_each_allocation': True, 'hidden_outcome_columns_not_required': True,
        'real_raw_and_calibration_outcome_blinds': True, 'predictive_error_statistics_computed': False}, indent=2))


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    assert json.loads((OUT / 'preflight.json').read_text())['source_hashes'] == hashes()
    path = OUT / 'study_plan.json'
    if path.exists():
        raise FileExistsError('The predictive plan is immutable')
    config = {'source_hashes': hashes(), 'environment': previous.crossed.previous.old.environment(),
        'hypothesis': 'Actual assigned-stimulus pixel content may generalize across held videos better than categorical context alone.',
        'development_ids': 32, 'development_rows': 1427, 'unique_clips': 244, 'queries': {FULL: 1106, SHARED: 841},
        'means': model.MEANS, 'styles': model.STYLES,
        'features': 'Frozen external visual-only CLIP frame mean512 or ordered5x512sequence2560. No filename, video ID, frame time, duration, semantic prompt, audio or aggregate ratings as regressors.',
        'stages': 'Pixels: train-median + centered cosine feature Ridge on y-median. Context: exact inherited combined semantic Ridge20 + quality Ridge1000, then same pixel kernel Ridge on y-sem_train-quality_train. Alpha.1/1/10, macro-ID sample weights. All centering and duplicate-row compression happen after current exclusions. Compression is algebraically identical to ordinary weighted trial Ridge; repeated clips do not provide identity features.',
        'personal': 'Separate inner held-ID/every-video fullmean OOF residuals and intended.1hetero/joint.1 covariances for EACHmean. Population,half,intended,joint styles fixed. Personal categories remain available even for pixel-only population means. Semantic/quality hashes must exactly match verified parent.',
        'calibration': 'Exactly own10 chronological or unchanged frozenMSE labels. All query/calibrationvideo exclusions and fixed1106/841 common query identities retained.',
        'availability': 'Every one of1427developmenttrials has a verified stimulus embedding. No physiology availability filter or trial removal; quality-only/semantic historical controls retained.',
        'controls': 'All1081908 independently verified previous predictions, plus matching semantic and quality heads. Best image candidate compared with strongest ALLnonimage controls in the SAMEregime.',
        'new_prediction_rows': NEW_ROWS, 'all_prediction_rows': ALL_ROWS, 'score_rows': SCORE_ROWS,
        'numeric_verification': 'Independent per-row/control/CSVscore checks1e-12 absolute; exact minima within1e-12 numeric roundtrip tolerance; unrounded gates.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'Existing32C4developmentIDs only. All55closed/16protected excluded. Original1..9arousal and official joins unchanged. No query postreports/flags/demographics/identity predictors.',
        'limits': 'NEW input regime, not EEG decoding or physiology gain. Fixed first10s assigned assets, exact playbackoffset unknown; pretrained-content overlap unknown. Development-selected intervals descriptive. No prospective stimulus-order/online claim. Crosscohort human overlap unknown. Physiological fusion needs a separate plan against the strongest content baseline.'}
    path.write_text(json.dumps(config, indent=2))
    print('Frozen stimulus predictive protocol', sha(path), flush=True)


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.crossed.previous.old.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Do not overwrite scored outputs')
    new, diagnostics = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == ALL_ROWS and not combined.duplicated(KEYS).any()
    scores = previous.crossed.score(combined)
    assert len(scores) == SCORE_ROWS
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.crossed.previous.old.environment()
    new, diagnostics = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    match = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(combined) == len(saved) == ALL_ROWS
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(match[col + '_actual'], match[col + '_saved'], rtol=0, atol=1e-10)
    scores = previous.crossed.score(combined)
    saved_scores = pd.read_csv(OUT / 'development_cv.csv')
    match = scores.merge(saved_scores, on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == len(saved_scores) == SCORE_ROWS
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-10)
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
