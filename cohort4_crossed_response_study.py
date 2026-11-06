"""Joint intended/default personal response priors, C4 development only."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import crossed_response_prior as model
import matched_acquisition_transfer as previous
from report_continued_studies import comparisons

ROOT = previous.ROOT
OUT = ROOT / 'out/cohort4/crossed_response'
FULL, SHARED = 'chronological10_full', 'coverage10_common'
KEYS, CORE = previous.KEYS, previous.CORE
PREFIX = 'crossedstudy__'


def hashes():
    names = ['cohort4_crossed_response_study.py', 'test_crossed_response_prior.py']
    for directory in [previous.c4_controls.OUT, previous.BASE / 'cohort4']:
        names += [str((directory / name).relative_to(ROOT)) for name in
            ['development_predictions.csv', 'development_config.json', 'verification.json', 'independent_verification.json']]
    names += ['out/matched_acquisition_transfer/cohort4/development_diagnostics.json']
    return {**previous.hashes('cohort4'), **model.hashes(), **{name: previous.old.sha(ROOT / name) for name in names}}


LOADED_HASHES = hashes()


def controls():
    for directory, signature in [(previous.c4_controls.OUT, previous.c4_controls.hashes()),
            (previous.BASE / 'cohort4', previous.hashes('cohort4'))]:
        assert json.loads((directory / 'development_config.json').read_text())['source_hashes'] == signature
        for name in ['verification.json', 'independent_verification.json']:
            assert json.loads((directory / name).read_text())['passed']
    original = pd.read_csv(previous.c4_controls.OUT / 'development_predictions.csv')
    added = pd.read_csv(previous.BASE / 'cohort4/development_predictions.csv')
    added = added.loc[added.model.str.startswith(previous.PREFIX)]
    frame = pd.concat([original[CORE], added[CORE]], ignore_index=True)
    assert len(frame) == 788846 and not frame.duplicated(KEYS).any()
    return frame


def load():
    frame = previous.load('cohort4')
    assert len(frame) == 1427 and frame.participant_id.nunique() == 32
    manifest = json.loads((previous.old.BASE / 'cohort4/allocations.json').read_text())['folds']
    transfer = json.loads((previous.BASE / 'cohort4/development_diagnostics.json').read_text())
    return frame, manifest, transfer


def fit_bank(train, hidden, pilot=False):
    bank, diagnostics = {}, {}
    for base in ['assignment', 'combined', 'theme']:
        residual, inner = model.crossfit_residuals(train, base)
        raw = model.semantic_prediction(train, hidden, base)
        refs, joint, records = {}, {}, {}
        for shrink in [.1, .5]:
            reference = model.old.fit_prior(train, residual, shrink, True)
            refs[shrink] = reference
            if base != 'theme':
                joint[shrink], records[str(shrink)] = model.fit_prior(train, residual, reference, shrink)
        bank[base] = {'raw': raw, 'reference': refs, 'joint': joint}
        diagnostics[base] = {'residual_sha256': model.old.array_sha(residual), 'inner_folds': inner,
            'raw_sha256': model.old.array_sha(raw), 'joint': records,
            'reference_sha256': {str(shrink): model.old.array_sha(np.r_[ref['mean'], ref['covariance'].ravel(), ref['profile'], ref['noise']])
                for shrink, ref in refs.items()}}
    if pilot:
        deltas, _ = model.old.context.adjustments(train, hidden)
        prior = model.old.context.context.median_prior(train, hidden, 'intended_emotion')
        for base in ['assignment', 'combined']:
            np.testing.assert_array_equal(bank[base]['raw'], prior + deltas[f'pre_{base}_response'])
    return bank, diagnostics


def predictions(ordered, positions, bank):
    result = {}
    for base, entry in bank.items():
        raw = entry['raw'][positions]
        for shrink, reference in entry['reference'].items():
            mean = raw + model.old.mean_values(reference, ordered)
            residual = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float) - mean[:10]
            result[f'{base}__intended_s{shrink:g}'] = np.clip(mean[10:] + model.old.conditional_adjustment(reference, ordered, residual), 1, 9)
            if shrink in entry['joint']:
                result[f'{base}__joint_s{shrink:g}'] = model.predict(ordered, raw, entry['joint'][shrink])
    assert len(result) == 10
    return result


def evaluate(blind=False, pilot=False):
    frame, manifest, transferred = load()
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = previous.old.fold(frame, pid)
        _, common, allocation = previous.old.allocate(train, valid)
        assert allocation == manifest[pid] == transferred[pid]['allocation']
        hidden = valid.copy()
        hidden.rating_arousal = np.nan
        bank, diagnostic = fit_bank(train, hidden, pilot=pilot)
        assert diagnostic['theme']['residual_sha256'] == transferred[pid]['residual_sha256']
        assert diagnostic['theme']['inner_folds'] == transferred[pid]['inner_folds']
        assert diagnostic['theme']['reference_sha256']['0.1'] == transferred[pid]['prior_sha256']
        assert diagnostic['theme']['raw_sha256'] == transferred[pid]['raw_sha256']
        diagnostic.update(allocation=allocation, selected_markers=transferred[pid]['selected_markers'])
        diagnostics[pid] = diagnostic
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            for base, entry in bank.items():
                np.testing.assert_array_equal(entry['raw'], model.semantic_prediction(train, valid, base))
        lookup_marker = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        full = np.arange(10, len(valid))[model.old.hierarchy.style.query_mask(valid, 10)]
        for strategy, markers in transferred[pid]['selected_markers'].items():
            selected = np.asarray([lookup_marker[int(marker)] for marker in markers])
            ordered, positions = previous.old.policy.ordered(valid, selected)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = predictions(hidden, positions, bank)
            if check_blind:
                other = predictions(ordered, positions, bank)
                for name in result:
                    np.testing.assert_array_equal(result[name], other[name])
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            regimes = [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else [])
            for setting, query in regimes:
                assert set(query).issubset(lookup)
                take = [lookup[int(position)] for position in query]
                for head, values in result.items():
                    pred = values[take]
                    assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), pred):
                        records.append({'participant_id': pid, 'setting': setting, 'model': PREFIX + strategy + '__' + head,
                            'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Crossed response prior', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == 53110
    return result, diagnostics


def score(frame):
    return abs(frame.target - frame.prediction).groupby([frame.participant_id, frame.setting, frame.model]).mean().rename('mae').reset_index()


def candidate(name):
    return name.startswith(PREFIX) and '__joint_' in name


def preflight():
    result, diagnostic = evaluate(blind=True, pilot=True)
    controls()
    assert result.model.nunique() == 50 and len(diagnostic) == 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'old_assignment_and_combined_raw_prediction_parity': True, 'theme_prior_and_nuisance_signatures_match_previous': True,
        'real_raw_and_calibration_outcome_blinds': True, 'new_heads_per_allocation': 10, 'allocations': 5}, indent=2))


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': previous.old.environment(),
        'hypothesis': 'Joint personal intended and pre-task-default category effects may transfer calibration information better than separate priors or convex prediction blends.',
        'development_ids': 32, 'development_trials': 1427, 'queries': {FULL: 1106, SHARED: 841},
        'nuisance': 'Nested held-ID/all-video-disjoint semantic Ridge20 residuals; assignment and combined bases as candidates, theme as matched control. No person residual centering.',
        'joint_prior': 'Concatenated one-hot intended/default design. Regularized EM-style covariance second moments40iterations, offdiagonal shrink.1/.5,+.001I; initial intended covariance from matching category-only prior and independent default diagonal half median category variance (floor.05).',
        'mean_and_noise': 'Exact matching nested-semantic category-residual mean and heterogeneous noise profile/individual noise/21temperature grid from category-only prior of same shrink. Joint fitting changes covariance only, including learned cross-group covariance.',
        'missing': 'Default missing or unseen at query gets exact calibrated matching intended-only reference. Calibration rows retained; missing default has zero default design. All-missing training defaults reduce exactly to reference.',
        'candidates': 'Two semantic bases x two covariance shrinks x five original/frozen acquisition allocations. Full first10 has four candidates; shared841 has20.',
        'controls': 'All403 previous full-first10 heads and408 previous shared-query heads, plus new matching intended-only priors for all three nuisance bases/shrink.1/.5 under every allocation. Primary baseline strongest of ALL controls in same regime.',
        'allocation': 'All five frozen transferred allocations unchanged, each model sees only own10 original arousal ratings. Same1106first10 and841shared query identities; no query outcome or V/D/emotion-report/flag/identity/demographic predictor.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'WithinC4development only. v5closed55 and all16protected IDs excluded from fitting/selection/scoring. Original targets, no changed officiallabel joins.',
        'limits': 'Development-selected intervals descriptive. Pre-task context availability favorable. This is response modeling, not established physiological decoding or causal rating-error identification. Cross-cohort human overlap unknown.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == 841956 and not combined.duplicated(KEYS).any()
    scores = score(combined)
    assert len(scores) == 27872
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(new_prediction_rows=len(new), all_prediction_rows=len(combined), score_rows=len(scores))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.old.environment()
    new, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(combined) == len(saved) == 841956
    for name in ['target', 'prediction']:
        np.testing.assert_allclose(merged[name + '_actual'], merged[name + '_saved'], rtol=0, atol=1e-10)
    scores = score(combined)
    merged = scores.merge(pd.read_csv(OUT / 'development_cv.csv'), on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == 27872
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = choice
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    check = {'passed': True, 'new_predictions_refit_replayed': len(new), 'all_prediction_rows_verified': len(saved),
        'scores_recomputed': len(scores), 'all32_theme_prior_and_nuisance_signatures_match_previous': True,
        'three_real_raw_and_calibrated_outcome_blinds': True, 'source_hashes_unchanged': config['source_hashes'] == hashes(),
        'closed_or_reserved_ids_scored': False}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[parser.parse_args().stage]()
