"""Fixed crossed response family on C2 development, with complete matched controls."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort2_prestimulus_study as history
import cohort4_crossed_response_study as method
import matched_acquisition_transfer as allocated
from report_continued_studies import comparisons

ROOT = method.ROOT
OUT = ROOT / 'out/cohort2_crossed_response'
FULL, SHARED = 'chronological10_full', 'offline10_common'
KEYS, CORE = method.KEYS, method.CORE
PREFIX = 'crossedc2__'
HISTORIES = {'hierarchy': history.hierarchy, 'multiday': history.multiday}


def hashes():
    names = ['cohort2_crossed_response_transfer.py']
    for path in [history.OUT, *(item.OUT for item in HISTORIES.values()), method.OUT, allocated.BASE / 'cohort2']:
        names += [str((path / name).relative_to(ROOT)) for name in
            ['development_predictions.csv', 'development_config.json', 'verification.json']]
    names += ['out/cohort4/crossed_response/independent_verification.json',
        'out/matched_acquisition_transfer/cohort2/independent_verification.json',
        'out/matched_acquisition_transfer/cohort2/development_diagnostics.json']
    dependencies = {**method.hashes(), **allocated.hashes('cohort2'), **history.hashes()}
    for item in HISTORIES.values():
        dependencies.update(item.hashes())
    return {**dependencies, **{name: allocated.old.sha(ROOT / name) for name in names}}


LOADED_HASHES = hashes()


def controls():
    for item in [history, *HISTORIES.values(), method]:
        assert json.loads((item.OUT / 'development_config.json').read_text())['source_hashes'] == item.hashes()
        assert json.loads((item.OUT / 'verification.json').read_text())['passed']
    assert json.loads((method.OUT / 'independent_verification.json').read_text())['passed']
    directory = allocated.BASE / 'cohort2'
    assert json.loads((directory / 'development_config.json').read_text())['source_hashes'] == allocated.hashes('cohort2')
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((directory / name).read_text())['passed']
    original = pd.read_csv(history.OUT / 'development_predictions.csv')
    calibrated = original.loc[original.setting.eq('ten_ratings')].copy()
    head = calibrated.model.iloc[0]
    keys = calibrated.loc[calibrated.model.eq(head), ['participant_id', 'start_marker']]
    assert len(keys) == 2827 and not keys.duplicated().any()
    zero = original.loc[original.setting.eq('zero')].merge(keys, on=['participant_id', 'start_marker'], validate='many_to_one')
    rows = []
    for prefix, frame in [('old_pre', calibrated), ('old_zero', zero)]:
        frame = frame.copy()
        frame['model'] = prefix + '__' + frame.model
        frame['setting'] = FULL
        rows.append(frame[CORE])
    for prefix, item in HISTORIES.items():
        frame = pd.read_csv(item.OUT / 'development_predictions.csv')
        frame = frame.merge(keys, on=['participant_id', 'start_marker'], validate='many_to_one')
        frame['model'] = 'old_' + prefix + '__' + frame.model
        frame['setting'] = FULL
        rows.append(frame[CORE])
    offline = pd.read_csv(directory / 'development_predictions.csv')[CORE]
    assert len(offline) == 313728 and offline.setting.eq(SHARED).all()
    result = pd.concat([*rows, offline], ignore_index=True)
    assert len(result) == 573812 and not result.duplicated(KEYS).any()
    assert result.loc[result.setting.eq(FULL)].model.nunique() == 92
    assert result.loc[result.setting.eq(SHARED)].model.nunique() == 128
    return result


def load():
    frame = allocated.load('cohort2')
    assert len(frame) == 3507 and frame.participant_id.nunique() == 68
    manifest = json.loads((allocated.old.BASE / 'cohort2/allocations.json').read_text())['folds']
    matched = json.loads((allocated.BASE / 'cohort2/development_diagnostics.json').read_text())
    return frame, manifest, matched


def evaluate(blind=False, pilot=False):
    frame, manifest, matched = load()
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = allocated.old.fold(frame, pid)
        _, common, allocation = allocated.old.allocate(train, valid)
        assert allocation == manifest[pid] == matched[pid]['allocation']
        hidden = valid.copy()
        hidden.rating_arousal = np.nan
        bank, diagnostic = method.fit_bank(train, hidden, pilot=pilot)
        assert diagnostic['theme']['residual_sha256'] == matched[pid]['residual_sha256']
        assert diagnostic['theme']['inner_folds'] == matched[pid]['inner_folds']
        assert diagnostic['theme']['reference_sha256']['0.1'] == matched[pid]['prior_sha256']
        assert diagnostic['theme']['raw_sha256'] == matched[pid]['raw_sha256']
        diagnostic.update(allocation=allocation, selected_markers=matched[pid]['selected_markers'])
        diagnostics[pid] = diagnostic
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            for base, entry in bank.items():
                np.testing.assert_array_equal(entry['raw'], method.model.semantic_prediction(train, valid, base))
        lookup_marker = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        full = np.arange(10, len(valid))[method.model.old.hierarchy.style.query_mask(valid, 10)]
        for strategy, markers in matched[pid]['selected_markers'].items():
            selected = np.asarray([lookup_marker[int(marker)] for marker in markers])
            ordered, positions = allocated.old.policy.ordered(valid, selected)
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
        print('Crossed response C2 transfer', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == 150820
    return result, diagnostics


def candidate(name):
    return name.startswith(PREFIX) and '__joint_' in name


def preflight():
    result, diagnostic = evaluate(blind=True, pilot=True)
    controls()
    assert result.model.nunique() == 50 and len(diagnostic) == 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'old_assignment_combined_raw_parity': True, 'theme_prior_and_nuisance_signatures_match_previous': True,
        'raw_and_calibrated_outcome_blinds': True, 'old_complete_trial_controls_match_query_contract': True}, indent=2))


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': allocated.old.environment(),
        'hypothesis': 'Transfer the same frozen C4 joint intended/default personal covariance family to a larger, separately fitted C2 development pool, without new parameter choices.',
        'development_ids': 68, 'development_trials': 3507, 'queries': {FULL: 2827, SHARED: 2451},
        'method': 'Exact cohort4_crossed_response_study.fit_bank/predictions: assignment/combined jointcovariance shrink.1/.5, matching intended-only controls for assignment/combined/theme. All nuisance and prior fits restricted to C2.',
        'controls': 'All41 old prestimulus calibrated and14 zero heads on identical first10 query keys, all25 hierarchical and12 multiday heads; all128 preceding offline heads. New matching intended-only heads under all five allocations also controls.',
        'allocation': 'Same frozen five C2 allocations, only own10 original arousal; unallocated outcomes hidden. Same2827first10 and2451offline keys. All held-ID/videos removed before outer fit and every inner nuisance fold.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'C2development68 only; no C3/C4 rows/weights pooled. v5closed55/protected16 forbidden. Original complete official arousal trial rules unchanged.',
        'limits': 'Development-selected intervals descriptive. Predefined and intended groupings may overlap; coefficients are predictive, not identified independent mechanisms. Favorable pre-task inputs, cross-cohort human overlap unknown.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == 724632 and not combined.duplicated(KEYS).any()
    scores = method.score(combined)
    assert len(scores) == 19040
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(new_prediction_rows=len(new))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == allocated.old.environment()
    new, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(combined) == len(saved) == 724632
    for name in ['target', 'prediction']:
        np.testing.assert_allclose(merged[name + '_actual'], merged[name + '_saved'], rtol=0, atol=1e-10)
    scores = method.score(combined)
    merged = scores.merge(pd.read_csv(OUT / 'development_cv.csv'), on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == 19040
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
        'scores_recomputed': len(scores), 'all68_theme_prior_and_nuisance_signatures_match_previous': True,
        'three_real_raw_and_calibrated_outcome_blinds': True, 'closed_or_reserved_ids_scored': False,
        'source_hashes_unchanged': config['source_hashes'] == hashes()}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[parser.parse_args().stage]()
