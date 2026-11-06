"""Transfer the fixed joint intended/default prior to C3 development only."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort3_personal_theme_study as source
import cohort4_crossed_response_study as method
from report_continued_studies import comparisons

ROOT = method.ROOT
OUT = ROOT / 'out/cohort3/crossed_response_transfer'
FULL, SHARED = source.FULL, source.SHARED
KEYS, CORE = method.KEYS, method.CORE
PREFIX = 'crossedc3__'


def hashes():
    names = ['cohort3_crossed_response_transfer.py']
    for path in [source.OUT, method.OUT]:
        names += [str((path / name).relative_to(ROOT)) for name in
            ['development_config.json', 'verification.json', 'independent_verification.json']]
    names += [str((source.OUT / 'development_predictions.csv').relative_to(ROOT))]
    return {**source.hashes(), **method.hashes(), **{name: source.old.DATA.data.sha(ROOT / name) for name in names}}


LOADED_HASHES = hashes()


def controls():
    assert json.loads((source.OUT / 'development_config.json').read_text())['source_hashes'] == source.hashes()
    assert json.loads((method.OUT / 'development_config.json').read_text())['source_hashes'] == method.hashes()
    for directory in [source.OUT, method.OUT]:
        for name in ['verification.json', 'independent_verification.json']:
            assert json.loads((directory / name).read_text())['passed']
    frame = pd.read_csv(source.OUT / 'development_predictions.csv')[CORE]
    assert len(frame) == 136727 and not frame.duplicated(KEYS).any()
    return frame


def load():
    frame, verified = source.old.load_development()
    allocations = json.loads((source.old.DATA.OUT / 'allocations.json').read_text())['folds']
    matched = json.loads((source.old.OUT / 'development_diagnostics.json').read_text())
    return frame, verified, allocations, matched


def evaluate(blind=False, pilot=False):
    frame, verified, allocations, matched = load()
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = source.old.DATA.fold(frame, pid)
        selected, common, allocation = source.old.DATA.allocate(train, valid)
        assert allocation == allocations[pid] == matched[pid]['allocation']
        hidden = valid.copy()
        hidden.rating_arousal = np.nan
        bank, diagnostic = method.fit_bank(train, hidden, pilot=pilot)
        assert diagnostic['theme']['residual_sha256'] == matched[pid]['residual_sha256']
        assert diagnostic['theme']['inner_folds'] == matched[pid]['inner_folds']
        assert diagnostic['theme']['reference_sha256']['0.1'] == matched[pid]['prior_sha256']
        assert diagnostic['theme']['raw_sha256'] == matched[pid]['raw_prediction_sha256']
        lookup_marker = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        for name, markers in matched[pid]['selected_markers'].items():
            selected['matched_' + name] = np.asarray([lookup_marker[int(marker)] for marker in markers])
        diagnostic.update(allocation=allocation, selected_markers={name: valid.start_marker.iloc[indices].tolist() for name, indices in selected.items()})
        diagnostics[pid] = diagnostic
        full = np.arange(10, len(valid))[method.model.old.hierarchy.style.query_mask(valid, 10)]
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            for base, entry in bank.items():
                np.testing.assert_array_equal(entry['raw'], method.model.semantic_prediction(train, valid, base))
        for strategy, indices in selected.items():
            ordered, positions = source.old.policy.original.ordered(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = method.predictions(hidden, positions, bank)
            if check_blind:
                other = method.predictions(ordered, positions, bank)
                for name in result:
                    np.testing.assert_array_equal(result[name], other[name])
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            regimes = [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else [])
            for setting, query in regimes:
                take = [lookup[int(position)] for position in query]
                for head, values in result.items():
                    pred = values[take]
                    assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), pred):
                        records.append({'participant_id': pid, 'setting': setting, 'model': PREFIX + strategy + '__' + head,
                            'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Crossed response C3 transfer', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == 16690
    return result, diagnostics, verified


def preflight():
    result, diagnostic, _ = evaluate(blind=True, pilot=True)
    controls()
    assert result.model.nunique() == 60 and len(diagnostic) == 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'old_assignment_combined_raw_parity': True, 'theme_prior_and_nuisance_signatures_match_previous': True,
        'real_raw_and_calibrated_outcome_blinds': True, 'same_six_allocations': True}, indent=2))


def candidate(name):
    return name.startswith(PREFIX) and '__joint_' in name


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': method.previous.old.environment(),
        'hypothesis': 'Transfer the fixed C4 joint intended/default response-prior family to C3 without changing parameters, targets, allocations or query keys.',
        'development_ids': 18, 'development_trials': 613, 'queries': {FULL: 433, SHARED: 206},
        'method': 'Exactly cohort4_crossed_response_study.fit_bank/predictions: assignment/combined jointcovariance shrinks.1/.5; intended-only controls for assignment/combined/theme. All nuisance residuals refit within C3 under nested held-ID/every-video exclusion.',
        'allocations': 'Original four C3 allocations plus frozen matched-MSE/MAE selection. Only own10 original arousal labels; all unallocated outcomes hidden.',
        'controls': 'All115 old first10 and422 shared-query heads, plus new matching intended-only priors; strongest matched control in each regime is primary reference.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'C3development18 only. No C4/C2 rows or weights pooled; v5closed55 and protected16 forbidden.',
        'limits': 'Development-selected intervals descriptive. Joint category coefficients are predictive parameters, not identified independent psychological mechanisms. Favorable pre-task availability, unknown cross-cohort human overlap.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic, verified = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == 153417 and not combined.duplicated(KEYS).any()
    scores = method.score(combined)
    assert len(scores) == 10926
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(new_prediction_rows=len(new), data_verification=verified)
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == method.previous.old.environment()
    new, diagnostic, verified = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    assert verified == config['data_verification']
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(combined) == len(saved) == 153417
    for name in ['target', 'prediction']:
        np.testing.assert_allclose(merged[name + '_actual'], merged[name + '_saved'], rtol=0, atol=1e-10)
    scores = method.score(combined)
    merged = scores.merge(pd.read_csv(OUT / 'development_cv.csv'), on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == 10926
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
        'scores_recomputed': len(scores), 'all18_theme_prior_and_nuisance_signatures_match_previous': True,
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
