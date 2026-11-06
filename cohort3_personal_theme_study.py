"""Training-fitted within-person theme covariance on frozen C3 query sets."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort3_matched_acquisition_study as old
import personal_theme_covariance as model
from report_continued_studies import comparisons

ROOT = old.ROOT
OUT = ROOT / 'out/cohort3/personal_theme'
FULL, SHARED = old.previous.FULL, old.SETTING
KEYS, CORE = old.KEYS, old.CORE
PREFIX = 'personal_theme__'


def hashes():
    names = ['cohort3_personal_theme_study.py', 'test_personal_theme_covariance.py',
        'out/cohort3/matched_acquisition_theme_feasibility.json']
    names += [str((old.OUT / name).relative_to(ROOT)) for name in
        ['development_predictions.csv', 'development_config.json', 'verification.json',
         'independent_verification.json', 'development_diagnostics.json']]
    return {**old.hashes(), **model.hashes(), **{name: old.DATA.data.sha(ROOT / name) for name in names}}


LOADED_HASHES = hashes()


def controls():
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((old.OUT / name).read_text())['passed']
    assert json.loads((old.OUT / 'development_config.json').read_text())['source_hashes'] == old.hashes()
    original = pd.read_csv(old.previous.OUT / 'development_predictions.csv')
    added = pd.read_csv(old.OUT / 'development_predictions.csv')
    added = added.loc[added.model.str.startswith(old.PREFIX)]
    frame = pd.concat([original[CORE], added[CORE]], ignore_index=True)
    assert len(frame) == 135058 and not frame.duplicated(KEYS).any()
    return frame


def predict(ordered, raw, prior, share):
    mean = raw + old.MODEL.mean_values(prior, ordered)
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    delta = model.conditional_adjustment(prior, ordered[['intended_emotion', 'pre_theme']], known - mean[:10], share)
    return np.clip(mean[10:] + delta, 1, 9)


def evaluate(blind=False, pilot=False):
    frame, verified = old.load_development()
    previous_records = json.loads((old.OUT / 'development_diagnostics.json').read_text())
    manifest = json.loads((old.DATA.OUT / 'allocations.json').read_text())['folds']
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = old.DATA.fold(frame, pid)
        selected, shared, allocation = old.DATA.allocate(train, valid)
        assert allocation == manifest[pid]
        residual, inner = old.MODEL.crossfit_residuals(train, 'theme')
        prior = old.MODEL.fit_prior(train, residual, .1, True)
        assert old.MODEL.array_sha(residual) == previous_records[pid]['residual_sha256']
        assert inner == previous_records[pid]['inner_folds']
        assert old.MODEL.array_sha(np.r_[prior['mean'], prior['covariance'].ravel(), prior['profile'], prior['noise']]) == previous_records[pid]['prior_sha256']
        share, diagnostic = model.fit_share(train, residual, prior)
        no_labels = valid.copy()
        no_labels.rating_arousal = np.nan
        raw = old.MODEL.semantic_prediction(train, no_labels, 'theme')
        assert old.MODEL.array_sha(raw) == previous_records[pid]['raw_prediction_sha256']
        diagnostic.update(inner_folds=inner, residual_sha256=old.MODEL.array_sha(residual),
            allocation=allocation, prior_sha256=previous_records[pid]['prior_sha256'])
        diagnostics[pid] = diagnostic
        lookup_marker = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        for criterion in ['mse', 'mae']:
            selected['matched_' + criterion] = np.asarray([lookup_marker[int(marker)]
                for marker in previous_records[pid]['selected_markers'][criterion]])
        full = np.arange(10, len(valid))[old.DATA.hierarchy.style.query_mask(valid, 10)]
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            np.testing.assert_array_equal(raw, old.MODEL.semantic_prediction(train, valid, 'theme'))
        for strategy, indices in selected.items():
            ordered, positions = old.policy.original.ordered(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = predict(hidden, raw[positions], prior, share)
            # Zero correlation is exactly the already-audited predictor in every fold.
            np.testing.assert_allclose(predict(hidden, raw[positions], prior, 0.), old.predict(hidden, raw[positions], prior), rtol=0, atol=1e-10)
            if check_blind:
                np.testing.assert_array_equal(result, predict(ordered, raw[positions], prior, share))
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            regimes = [(SHARED, shared)] + ([(FULL, full)] if strategy == 'chronological' else [])
            for setting, query in regimes:
                pred = result[[lookup[int(position)] for position in query]]
                assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                for (_, trial), value in zip(valid.iloc[query].iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': PREFIX + strategy,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Personal theme covariance', 'preflight' if pilot else 'replay' if blind else 'development', pid, 'share', share, flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == 1669
    return result, diagnostics, verified


def preflight():
    result, diagnostic, _ = evaluate(blind=True, pilot=True)
    controls()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'zero_share_exact_reference_parity': True, 'all_prior_and_nuisance_hashes_match_previous': True,
        'real_raw_and_calibrated_outcome_blinds': True}, indent=2))
    assert result.model.nunique() == 6 and len(diagnostic) == 1


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': old.DATA.environment(),
        'hypothesis': 'Within-person responses to different videos sharing a content theme may covary beyond the intended-category personal prior; treating all residual trial noise as independent may waste own10 information.',
        'prior': 'Exact previous nested semantic theme nuisance, matched0.1 heterogeneous category prior. Split the noise covariance into theme-shared and independent parts, keeping its diagonal unchanged.',
        'estimation': 'Pick share0/.25/.5/.75 by minimum training-person-macro Gaussian negative log marginal likelihood per row, using only nested-OOF TRAINING residuals and their fitted individual noise. No held calibration/query ratings fit this hyperparameter.',
        'posterior': 'Same21 training noise grid, own10 evidence-weighted Gaussian-mixture median. Same-theme covariance is temperature*share*sqrt(profile_i*profile_j); independent diagonal is temperature*(1-share)*profile_i. Missing themes are unrelated trials.',
        'queries': {FULL: 433, SHARED: 206}, 'allocations': 'All original four allocations plus already-frozen matched MSE/MAE acquisition. No allocation changed.',
        'controls': 'All114 previous full-first10 heads and all416 previous shared-query heads. Every fold reproduces zero-share posterior and prior/nuisance signatures.',
        'scope': 'C3development18 only; held-ID/everyvideo exclusions outer and inner. Original official arousal target. Both regimes reported separately; no new test outcomes.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Development-selected intervals descriptive. Favorable pre-task theme availability. Personal theme variation is not a measured physiological effect. Unknown cross-cohort human overlap.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic, verified = evaluate()
    predictions = pd.concat([controls(), new], ignore_index=True)
    assert len(predictions) == 136727 and not predictions.duplicated(KEYS).any()
    scores = old.previous.previous.previous.score(predictions)
    assert len(scores) == 9666
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(data_verification=verified, new_prediction_rows=len(new))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == old.DATA.environment()
    new, diagnostic, verified = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    assert verified == config['data_verification']
    predictions = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = predictions.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(predictions) == len(saved) == 136727
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_actual'], merged[field + '_saved'], rtol=0, atol=1e-10)
    scores = old.previous.previous.previous.score(predictions)
    merged = scores.merge(pd.read_csv(OUT / 'development_cv.csv'), on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == 9666
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not name.startswith(PREFIX))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.str.startswith(PREFIX)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = choice
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    check = {'passed': True, 'new_predictions_refit_replayed': len(new), 'all_prediction_rows_verified': len(saved),
        'scores_recomputed': len(scores), 'all_training_prior_and_nuisance_hashes_match_previous': True,
        'all_six_allocations_zero_share_parity': True, 'three_real_raw_and_calibration_outcome_blinds': True,
        'closed_or_reserved_ids_scored': False, 'source_hashes_unchanged': config['source_hashes'] == hashes()}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[parser.parse_args().stage]()
