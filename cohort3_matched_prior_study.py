"""Matched-residual priors, with original first-ten evaluation as the primary task."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort3_prior_study as previous
import matched_residual_prior as model
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/matched_prior'
SEMANTIC = ROOT / 'out/cohort3/semantic_controls'
FULL, SHARED = 'chronological10_full', 'fourpolicy_common'
KEYS = ['participant_id', 'setting', 'model', 'start_marker']
CORE = KEYS + ['target', 'prediction']


def hashes():
    paths = ['cohort3_matched_prior_study.py', 'cohort3_semantic_controls.py',
        'out/cohort3/prior_study/allocations.json', 'out/cohort3/prior_study/development_predictions.csv',
        'out/cohort3/prior_study/verification.json', 'out/cohort3/semantic_controls/predictions.csv',
        'out/cohort3/semantic_controls/verification.json']
    return {**previous.hashes(), **model.hashes(), **{name: previous.data.sha(ROOT / name) for name in paths}}


LOADED_HASHES = hashes()


def controls():
    assert json.loads((previous.OUT / 'verification.json').read_text())['passed']
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    verified = json.loads((SEMANTIC / 'verification.json').read_text())
    assert verified['passed']
    assert verified['source_hashes'] == {**previous.hashes(), 'cohort3_semantic_controls.py': previous.data.sha(ROOT / 'cohort3_semantic_controls.py')}
    old = pd.read_csv(previous.OUT / 'development_predictions.csv')
    old['setting'] = SHARED
    semantic = pd.read_csv(SEMANTIC / 'predictions.csv')
    semantic = semantic.loc[semantic.setting.eq(FULL) | semantic.model.str.startswith('population__')]
    result = pd.concat([old[CORE], semantic[CORE]], ignore_index=True)
    assert not result.duplicated(KEYS).any()
    assert len(result) == 70539
    return result


def evaluate(blind=False, pilot=False):
    manifest = json.loads((previous.OUT / 'allocations.json').read_text())
    frame, verified = previous.data.load_data()
    assert manifest['config']['data_verification'] == verified
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = previous.fold(frame, pid)
        chosen, shared, allocation = previous.allocate(train, valid)
        assert allocation == manifest['folds'][pid]
        bank, diagnostic = model.fit_bank(train)
        assert all(len(record['inner_folds']) == train.participant_id.nunique() for record in diagnostic.values())
        diagnostics[pid] = diagnostic
        full = np.arange(10, len(valid))[previous.hierarchy.style.query_mask(valid, 10)]
        for strategy, indices in chosen.items():
            ordered, positions = previous.model.policy.ordered(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = model.predict(train, hidden, bank)
            if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
                other = model.predict(train, ordered, bank)
                for name in result:
                    np.testing.assert_array_equal(result[name], other[name])
            regimes = [(SHARED, shared)] + ([(FULL, full)] if strategy == 'chronological' else [])
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            for setting, query in regimes:
                assert set(query).issubset(lookup)
                take = [lookup[int(position)] for position in query]
                for head, values in result.items():
                    pred = values[take]
                    assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), pred):
                        records.append({'participant_id': pid, 'setting': setting, 'model': f'{strategy}__{head}',
                            'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Matched residual prior', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(records), diagnostics


def score(predictions):
    return abs(predictions.target - predictions.prediction).groupby(
        [predictions.participant_id, predictions.setting, predictions.model]).mean().rename('mae').reset_index()


def preflight():
    predictions, diagnostic = evaluate(blind=True, pilot=True)
    json.dumps(diagnostic)
    assert predictions.groupby(['setting', 'model']).size().gt(0).all()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'development_only': True, 'pid': 'P284', 'new_models': 16, 'nested_bases': 2,
        'diagnostic_serialization': True, 'masked_unmasked_parity': True}, indent=2))
    print('Two-regime real-fold preflight passed', flush=True)


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': previous.environment(),
        'primary': FULL, 'secondary': SHARED, 'development_ids': 18, 'development_trials': 613,
        'queries': {FULL: 433, SHARED: 206},
        'scope': 'WithinC3development only. NoC2/C4closed orC3reserve8. Fullfirst10 task primary; offlinefour-policy common subset secondary. Different query sets never pooled.',
        'semantic_means': model.BASES,
        'nuisance': 'Raw y minus INNERheld-ID/every-video-disjoint semantic Ridge20 response predictions within each outertraining pool; no globalOOFreuse or person-median centering.',
        'prior': 'Training-macro categorymean residual; regularizedEM-style covariance40iterations, offdiagonalshrink.1/.5,+.001I. Withinperson/categorySSE/dof, populationmedian variancefloor.1, subject10dofshrink. Heteroprofile16dofshrinktowardpopulation,clip.25..4thengeometricnormalize; homogeneousprofile1.',
        'posterior': 'Same21training-logvariancegrid and Gaussianmixturemedian asoriginal; diagonalnoise=temperature*categoryprofile. Only own10arousal values; unallocated outcomes masked beforeallnewpredictions.',
        'candidates': 'Theme/combined mean xcovariance shrink.1/.5 xhomogeneous/heterogeneous variation:8heads perpolicy.',
        'controls': 'All49oldcontext/default/mixed heads,14zero-calibrationsemantic heads; plus eachnewbase withmean-bias only,half-offset,old.5priorafterbias,old.1priorwithoutbias. Cached oldcontrols hash-bound; three real fullchronological folds directly refit in audit.',
        'allocation': 'EXACT oldfour-policyallocations and206queryidentities; newpriors never selectcalibrationpositions. Full433chronologicalqueryset unchanged.',
        'fresh_gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'descriptive_ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Selecteddevelopment intervals descriptive. Residualvariation includes stimulus/state variation and self-report error; not an identified rating-error mechanism or physiological claim. Unknown crosscohorthumanoverlap.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic = evaluate()
    historical = controls()
    predictions = pd.concat([new, historical], ignore_index=True)
    assert not predictions.duplicated(KEYS).any()
    scores = score(predictions)
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(new_predictions=len(new), cached_control_predictions=len(historical))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))
    summary = scores.groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'development_summary.csv', index=False)
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(7).to_string(index=False), flush=True)


def is_control(name):
    return not name.split('__', 1)[1].startswith('matched_')


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.environment()
    new, diagnostics = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    historical = controls()
    predictions = pd.concat([new, historical], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = predictions.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(predictions) == len(saved)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    scores = score(predictions)
    old_scores = pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(old_scores, on=KEYS[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(scores) == len(old_scores)
    np.testing.assert_allclose(merged.mae_new, merged.mae_old, rtol=0, atol=1e-10)
    frame, _ = previous.data.load_data()
    people = sorted(frame.participant_id.unique())
    for pid in [people[0], people[len(people) // 2], people[-1]]:
        train, valid = previous.fold(frame, pid)
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        calibrated = previous.model.predict(train, hidden)
        zero = previous.model.context.predict(train, hidden)['zero']
        query = np.arange(10, len(valid))[previous.hierarchy.style.query_mask(valid, 10)]
        expected = historical.loc[historical.participant_id.eq(pid) & historical.setting.eq(FULL)]
        for head, values in calibrated.items():
            saved_head = expected.loc[expected.model.eq('chronological__' + head)].set_index('start_marker')
            np.testing.assert_allclose(values, saved_head.loc[valid.start_marker.iloc[query], 'prediction'], rtol=0, atol=1e-10)
        for head, values in zero.items():
            saved_head = expected.loc[expected.model.eq('population__' + head)].set_index('start_marker')
            np.testing.assert_allclose(values[query], saved_head.loc[valid.start_marker.iloc[query], 'prediction'], rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', is_control)
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & ~paired.model.map(is_control)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = choice
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    verification = {'passed': True, 'development_ids': 18, 'new_predictions_refit_replayed': len(new),
        'cached_control_predictions_hash_verified': len(historical), 'all_scores_recomputed': len(scores),
        'all_prediction_rows_verified': len(saved), 'nested_prior_banks_refit': len(diagnostics),
        'direct_old_full_chronological_refit_ids': [people[0], people[len(people) // 2], people[-1]],
        'source_hashes_unchanged': hashes() == config['source_hashes'], 'closed_or_reserved_ids_used': False,
        'scope': 'Newmodels fully refit; oldcontrols hash-verified plus three direct fullchronological refits. Development only.'}
    assert verification['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[args.stage]()
