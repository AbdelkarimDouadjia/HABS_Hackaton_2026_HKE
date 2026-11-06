"""Outcome-adaptive ten-rating acquisition with a precommitted virtual-path control."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import adaptive_calibration_policy as policy
import cohort4_joint_acquisition_study as previous
from report_continued_studies import comparisons

ROOT = previous.ROOT
OUT = ROOT / 'out/cohort4/adaptive_acquisition'
METHOD = previous.previous
SETTING = previous.SETTING
KEYS, CORE = previous.KEYS, previous.CORE
PREFIX = 'adaptive_acquire__'


def hashes():
    names = ['cohort4_adaptive_acquisition_study.py', 'test_adaptive_calibration_policy.py']
    names += [str((previous.OUT / name).relative_to(ROOT)) for name in
        ['development_predictions.csv', 'development_config.json', 'development_diagnostics.json',
         'verification.json', 'independent_verification.json']]
    return {**previous.hashes(), **policy.hashes(), **{name: METHOD.previous.old.sha(ROOT / name) for name in names}}


LOADED_HASHES = hashes()


def controls():
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((previous.OUT / name).read_text())['passed']
    result = pd.read_csv(previous.OUT / 'development_predictions.csv')[CORE]
    assert len(result) == 401998 and result.model.nunique() == 478 and not result.duplicated(KEYS).any()
    return result


def choose(valid, prior, mean, allowed, query, virtual=False, poisoned=False):
    metadata = valid[['intended_emotion', 'pre_default', 'video']].copy()
    if poisoned:
        metadata['rating_arousal'] = 'forbidden outcome'
        metadata['rating_valence'] = 'forbidden outcome'
    allowed_set, calls = set(allowed.tolist()), []

    def reveal(index):
        assert index in allowed_set and index not in calls
        calls.append(index)
        return float(valid.rating_arousal.iloc[index])

    callback = (lambda index: float(np.clip(mean[index], 1, 9))) if virtual else reveal
    chosen, trace = policy.select(metadata, prior, mean, allowed, query, callback)
    assert calls == ([] if virtual else chosen.tolist())
    return chosen, trace, calls


def numerical_check(valid, prior, mean, allowed, query, chosen):
    metadata = valid[['intended_emotion', 'pre_default', 'video']]
    design = policy.static.model.design(prior, metadata)
    profile = policy.static.model.profile_values(prior['reference'], metadata)
    video = policy.static.original.original.video_keys(valid.video)
    state, used = policy.initialize(prior), []
    absolute_error, high_resolution_regret = [], []
    for chosen_index in chosen:
        available = allowed[~np.isin(video[allowed], video[used])]
        low = np.asarray([policy.expected_mse_gain(state, design[i], design[query], profile[i], 64) for i in available])
        high = np.asarray([policy.expected_mse_gain(state, design[i], design[query], profile[i], 128) for i in available])
        assert int(available[int(np.argmax(low))]) == int(chosen_index)
        absolute_error.append(float(np.max(abs(high - low))))
        high_resolution_regret.append(float(high.max() - high[int(np.argmax(low))]))
        state = policy.update(state, design[chosen_index], float(valid.rating_arousal.iloc[chosen_index]) - mean[chosen_index], profile[chosen_index])
        used.append(int(chosen_index))
    assert max(absolute_error) <= 1e-4 and max(high_resolution_regret) <= 1e-4
    return {'states_checked': 10, 'nodes': [64, 128], 'maximum_utility_absolute_difference': max(absolute_error),
        'maximum_128node_regret_of_64node_choice': max(high_resolution_regret), 'prespecified_tolerance': 1e-4}


def evaluate(blind=False, pilot=False):
    frame, manifest, _ = METHOD.load()
    historical = json.loads((previous.OUT / 'development_diagnostics.json').read_text())
    people = sorted(frame.participant_id.unique())
    rows, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = METHOD.previous.old.fold(frame, pid)
        old_selected, query, allocation = METHOD.previous.old.allocate(train, valid)
        assert allocation == manifest[pid] == historical[pid]['allocation']
        hidden = valid.copy()
        hidden.rating_arousal = np.nan
        bank, diagnostic = METHOD.fit_bank(train, hidden, pilot=pilot)
        for base in ['assignment', 'combined', 'theme']:
            assert diagnostic[base] == historical[pid][base]
        prior = bank['combined']['joint'][.1]
        mean = bank['combined']['raw'] + METHOD.model.old.mean_values(prior['reference'], valid)
        video = policy.static.original.original.video_keys(valid.video)
        allowed = np.flatnonzero(np.isin(video, video[np.concatenate(list(old_selected.values()))]))
        diagnostic.update(allocation=allocation, allowed_markers=valid.start_marker.iloc[allowed].tolist(),
            policies={})
        diagnostics[pid] = diagnostic
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            for base, entry in bank.items():
                np.testing.assert_array_equal(entry['raw'], METHOD.model.semantic_prediction(train, valid, base))
        for strategy in ['adaptive', 'virtual']:
            selected, trace, calls = choose(valid, prior, mean, allowed, query, virtual=strategy == 'virtual')
            assert len(selected) == len(set(video[selected])) == 10
            assert set(video[selected]).isdisjoint(video[query])
            diagnostic['policies'][strategy] = {'selected_markers': valid.start_marker.iloc[selected].tolist(),
                'selection_oracle_read_markers': valid.start_marker.iloc[calls].tolist(), 'trace': trace}
            if pilot and strategy == 'adaptive':
                diagnostic['numerical_check'] = numerical_check(valid, prior, mean, allowed, query, selected)
            if check_blind:
                other, other_trace, other_calls = choose(valid, prior, mean, allowed, query, virtual=strategy == 'virtual', poisoned=True)
                np.testing.assert_array_equal(selected, other)
                assert trace == other_trace and calls == other_calls
            ordered, positions = policy.static.original.original.ordered(valid, selected)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = METHOD.predictions(hidden, positions, bank)
            if check_blind:
                other = METHOD.predictions(ordered, positions, bank)
                for name in result:
                    np.testing.assert_array_equal(result[name], other[name])
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            take = [lookup[int(position)] for position in query]
            for head, values in result.items():
                pred = values[take]
                assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                for (_, trial), value in zip(valid.iloc[query].iterrows(), pred):
                    rows.append({'participant_id': pid, 'setting': SETTING, 'model': PREFIX + strategy + '__' + head,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Adaptive-prior acquisition', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    result = pd.DataFrame(rows)
    if not pilot:
        assert len(result) == 16820
    return result, diagnostics


def preflight():
    result, diagnostic = evaluate(blind=True, pilot=True)
    controls()
    assert result.model.nunique() == 20 and len(diagnostic) == 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'all_three_nuisance_prior_banks_match_previous': True, 'raw_selector_and_calibration_outcome_blinds': True,
        'adaptive_reads_only_own10_virtual_selection_reads_zero': True,
        'numerical_check': diagnostic['P323']['numerical_check']}, indent=2))


def candidate(name):
    return name.startswith(PREFIX + 'adaptive__') and '__joint_' in name


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    preflight_result = json.loads((OUT / 'preflight.json').read_text())
    assert preflight_result['passed'] and preflight_result['source_hashes'] == hashes()
    config = {'source_hashes': hashes(), 'environment': METHOD.previous.old.environment(),
        'hypothesis': 'Acquired ratings update personal latent means and the21temperature posterior, potentially making later calibration choices more useful than a fixed prior-only schedule.',
        'development_ids': 32, 'development_trials': 1427, 'queries': 841,
        'design': 'Greedy expected squared-error reduction=expected variance of the updated query posterior mean. Deterministic64nodeGauss-Hermite integration per21noisecomponent. Sequential Gaussian conditioning and noise-evidence updates after each selected original arousal rating.',
        'prior': 'Fixed combined-semantic/jointcovariance shrink.1 from preceding C4 DEVELOPMENT. Same outcome-blind nuisance bank and production mixture-median predictor.',
        'virtual_control': 'Precommit the ten choices by responding with clipped training-predicted mean at each step, with zero access to held ratings during selection; afterwards production predictors receive only those ten actual ratings. This is a virtual-mean path, not an optimal nonadaptive joint design.',
        'budget_and_queries': 'Exactly10 original arousal values perpolicy; selector can read actual ratings only through loggedsingle-indexcallback after each choice. Candidates restricted to old calibration-video union; all841queries unchanged.',
        'controls': 'All478previousheads plus all10virtual-path heads and six adaptive intended-only heads. Primary candidates only the four adaptive joint heads; strongest matching control is reference.',
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'C4dev32 only; strictouter/innerheld-ID/everyvideo exclusion, no reserved/closed fitting or scoring.',
        'limits': 'Development-selected intervals descriptive; repeated C4development, no independent result. Offline outcome-adaptive chosen10, not unchangedfirst10 or causalonlinegain. Riskoptimizes unbounded Gaussian-mixture MSE, a proxy for clippedproductionmedianMAE. Unknowncrosscohorthumanoverlap.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == 418818 and not combined.duplicated(KEYS).any()
    scores = METHOD.score(combined)
    assert len(scores) == 15936
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(new_prediction_rows=len(new))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == METHOD.previous.old.environment()
    new, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(combined) == len(saved) == 418818
    for name in ['target', 'prediction']:
        np.testing.assert_allclose(merged[name + '_actual'], merged[name + '_saved'], rtol=0, atol=1e-10)
    scores = METHOD.score(combined)
    merged = scores.merge(pd.read_csv(OUT / 'development_cv.csv'), on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(merged) == len(scores) == 15936
    np.testing.assert_allclose(merged.mae_actual, merged.mae_saved, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    best = paired.loc[paired.model.map(candidate)].sort_values('model_mae').iloc[0]
    choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
        fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
        large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
    (OUT / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    check = {'passed': True, 'new_predictions_refit_replayed': len(new), 'all_prediction_rows_verified': len(saved),
        'scores_recomputed': len(scores), 'all_nuisance_and_prior_banks_match_previous': True,
        'all_adaptive_selection_callbacks_read_only_own10': True, 'virtual_selection_reads_no_held_targets': True,
        'three_real_raw_selector_and_calibration_outcome_blinds': True, 'closed_or_reserved_ids_scored': False,
        'source_hashes_unchanged': config['source_hashes'] == hashes()}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[parser.parse_args().stage]()
