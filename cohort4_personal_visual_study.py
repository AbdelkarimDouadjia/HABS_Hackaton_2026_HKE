"""Separately planned own-rating visual response functions beyond content means."""
import argparse
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import personal_visual_kernel as model
import cohort4_stimulus_mean_study as previous
from report_continued_studies import comparisons

ROOT, FULL, SHARED, KEYS, CORE = previous.ROOT, previous.FULL, previous.SHARED, previous.KEYS, previous.CORE
OUT = ROOT / 'out/cohort4/stimulus_visual/personal_kernel'
PREFIX = 'personal_visual__'
NEW_ROWS, ALL_ROWS, SCORE_ROWS = 66912, 1304948, 43936
sha = previous.sha
VISUAL = ['mean_linear', 'mean_rbf', 'sequence_linear', 'sequence_rbf']


def hashes():
    names = ['personal_visual_kernel.py', 'test_personal_visual_kernel.py', 'cohort4_personal_visual_study.py',
        'verify_personal_visual_results.py', 'out/stimulus_clip_feasibility/personal_visual_unit.log',
        'out/cohort4/stimulus_visual/personal_kernel/prototype_nomination.json']
    names += [str((previous.OUT / name).relative_to(ROOT)) for name in
        ['study_plan.json', 'development_predictions.csv', 'development_config.json',
         'development_diagnostics.json', 'verification.json', 'independent_verification.json']]
    return {**previous.hashes(), **{name: sha(ROOT / name) for name in names}}


def controls():
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((previous.OUT / name).read_text())['passed']
    result = pd.read_csv(previous.OUT / 'development_predictions.csv')[CORE]
    assert len(result) == 1238036 and not result.duplicated(KEYS).any()
    return result


def load():
    return previous.load()


def parent_name(strategy, base):
    return previous.PREFIX + strategy + '__' + base + '__joint'


def evaluate(blind=False, pilot=False):
    frozen = hashes()
    frame, arrays, manifest, transfer = load()
    parent = json.loads((previous.OUT / 'development_diagnostics.json').read_text())
    saved = controls()
    needed = {parent_name(strategy, base) for strategy in ['chronological', 'mse'] for base in model.BASES}
    saved = saved.loc[saved.model.isin(needed)].copy()
    records, diagnostics = [], {}
    people = sorted(frame.participant_id.unique())
    for pid in people[:1] if pilot else people:
        assert hashes() == frozen
        tick = time.monotonic()
        train, valid = previous.previous.crossed.previous.old.fold(frame, pid)
        allocation = manifest[pid]
        assert model.content.key_sha(train) == allocation['training_keys_sha256']
        bank, diagnostic = model.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        for base in model.BASES:
            for key in ['residual_sha256', 'raw_sha256', 'reference_sha256', 'joint_covariance_sha256']:
                assert diagnostic['bases'][base][key] == parent[pid]['models'][base][key]
        check_blind = blind and pid in [people[0], people[len(people)//2], people[-1]]
        if check_blind:
            poison = valid.copy();poison.rating_arousal = 'unread query outcome'
            raw, _ = model.content.fit_means(train, poison, arrays)
            for base in model.BASES:
                np.testing.assert_array_equal(bank[base]['raw'], raw[base])
        lookup = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        common = np.asarray([lookup[int(marker)] for marker in allocation['query_markers']])
        full = np.arange(10, len(valid))[model.personal.old.hierarchy.style.query_mask(valid, 10)]
        diagnostic.update(allocation=allocation, selected_markers={})
        for strategy in ['chronological', 'mse']:
            markers = transfer[pid]['selected_markers'][strategy]
            selected = np.asarray([lookup[int(marker)] for marker in markers])
            assert len(selected) == len(set(selected)) == 10
            assert set(model.content.video_keys(valid.video.iloc[selected])).isdisjoint(model.content.video_keys(valid.video.iloc[common]))
            ordered, positions = previous.previous.crossed.previous.old.policy.ordered(valid, selected)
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
                for base in model.BASES:
                    control = saved.loc[saved.participant_id.eq(pid) & saved.setting.eq(setting)
                        & saved.model.eq(parent_name(strategy, base))].set_index('start_marker')
                    np.testing.assert_allclose(predictions[base + '__joint'][take],
                        control.loc[valid.start_marker.iloc[query], 'prediction'], rtol=0, atol=1e-12)
                for head, prediction in predictions.items():
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), prediction[take]):
                        records.append({'participant_id': pid, 'setting': setting, 'model': PREFIX + strategy + '__' + head,
                            'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        diagnostics[pid] = diagnostic
        print('Personal visual', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == NEW_ROWS
    return result, diagnostics


def candidate(name):
    return name.startswith(PREFIX) and name.rsplit('__', 1)[-1] in VISUAL


def preflight():
    nomination = json.loads((OUT / 'prototype_nomination.json').read_text())
    assert nomination['base_names'] == model.BASES and not nomination['parent_predictive_plan_existed']
    for name, expected in nomination['source_hashes'].items():
        assert sha(ROOT / name) == expected
    result, diagnostics = evaluate(blind=True, pilot=True)
    assert len(diagnostics) == 1 and result.model.nunique() == 48
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'all24_heads_each_allocation': True, 'matched_fullmean_priors_and_parent_predictions_exact': True,
        'real_raw_and_calibration_outcome_blinds': True, 'predictive_error_statistics_computed': False}, indent=2))


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    assert json.loads((OUT / 'preflight.json').read_text())['source_hashes'] == hashes()
    path = OUT / 'study_plan.json'
    if path.exists():
        raise FileExistsError('Preserve the predictive plan')
    config = {'source_hashes': hashes(), 'environment': previous.previous.crossed.previous.old.environment(),
        'hypothesis': 'A person may respond similarly to visually related stimuli, beyond population content means and joint intended/default personal effects.',
        'development_ids': 32, 'development_rows': 1427, 'queries': {FULL: 1106, SHARED: 841},
        'fixed_bases': model.BASES,
        'base_selection': 'All3base means specified in source before parent image-performance scoring: semantic,quality,and context+meanCLIP Ridge1. No winning parent model substituted retrospectively.',
        'personal': 'Exact matching nested fullmean OOF residuals, intended.1hetero/joint.1 priors and noise mixtures for each base. Joint base predictions must equal completed parent predictions. Add training-EB qualitylinear covariance, then compare visual covariance to constantoffset and qualityRBF controls.',
        'visual': 'Frame-mean512 or ordered5x512 vectors. Subtract current retained training-trial average and L2normalize, no PCA or perperson centering. Linear cosine or RBF with median positive within-person training squared-distance width. No filename/identity/aggregate target regressors. Zero centered norm is unavailable, so constant images have zero visual covariance even for RBF.',
        'strength': 'Fixed choices0/.25/1/4, selected only by equal-training-person mean pertrial Gaussian-mixture evidence. Everycurrenttrainingcase uses already nested fullmean OOF residuals. Zero strength must return matching quality control exactly.',
        'fallback': 'Unsupported defaultcategory retains matching joint reference. Unavailable visual query returns exactqualitylinear calibrated prediction AFTER conditioning. No trial/ID removed.',
        'calibration': 'Own10chronological or unchanged frozenMSE labels only; same1106first10/841offlinecommon query keys and all videoexclusions.',
        'controls': 'ALL1238036verified previous predictions, including strongest new image means, plus each new joint,qualitylinear,constantoffset andqualityRBF control. Personalvisual candidates must beat strongest ALLothercontrols in SAMEregime.',
        'new_prediction_rows': NEW_ROWS, 'all_prediction_rows': ALL_ROWS, 'score_rows': SCORE_ROWS,
        'numeric_verification': 'Per-row/control/CSVscore1e-12 absolute, selectionminima1e-12 numericroundtrip tolerance; unrounded gates.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'Only existing32C4development IDs; all55closed/16protected excluded. OriginalA1..9, official joins, fullmean inner/outer heldID/everyvideo exclusions unchanged. No querypostreports/demographics/identity regressors.',
        'limits': 'Visual-content personalization, not a physiological gain. New inputregime; development-selected intervals descriptive. Fixed assignedfirst10s, exactplaybackoffset/pretrainingoverlap unknown. No prospective stimulusorder/globalnewhuman claim.'}
    path.write_text(json.dumps(config, indent=2))
    print('Frozen personal visual study', sha(path), flush=True)


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.previous.crossed.previous.old.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Do not overwrite scored results')
    new, diagnostics = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == ALL_ROWS and not combined.duplicated(KEYS).any()
    scores = previous.previous.crossed.score(combined)
    assert len(scores) == SCORE_ROWS
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.previous.crossed.previous.old.environment()
    new, diagnostics = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    match = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(combined) == len(saved) == ALL_ROWS
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(match[col + '_actual'], match[col + '_saved'], rtol=0, atol=1e-10)
    scores = previous.previous.crossed.score(combined)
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
        'matched_parent_fullmean_residual_prior_and_predictions_exact': True,
        'source_hashes_unchanged': config['source_hashes'] == hashes(), 'closed_or_reserved_ids_scored': False}, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit}[parser.parse_args().stage]()
