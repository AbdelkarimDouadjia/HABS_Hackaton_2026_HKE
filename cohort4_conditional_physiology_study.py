"""Context-conditioned physiological increments; existing C4 development only."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import conditional_physiology as model
import cohort4_loss_study as data
import balanced_physiology_study as balanced
import cohort4_spectral_study as spectral_study
import cohort4_heartbeat_study as cardiac_study
from calibration_policy import ordered as reorder
from calibration_policy_study import environment, sha
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/conditional_physiology'
ALLOCATION = ROOT / 'out/calibration_policy/cohort4/allocations.json'
PRIMARY, SECONDARY = 'chronological10_full', 'coverage10_common'
KEYS = ['participant_id', 'setting', 'model', 'start_marker']
CORE = KEYS + ['target', 'prediction']
PARENTS = [ROOT / 'out/cohort4' / family / 'study' for family in ['spectral', 'heartbeat']]


def hashes():
    paths = ['cohort4_conditional_physiology_study.py', 'out/research_holdouts_v3.json',
        str(ALLOCATION.relative_to(ROOT)), 'out/calibration_policy/balanced_physiology/development_predictions.csv',
        'out/calibration_policy/balanced_physiology/verification.json']
    paths += [str((parent / name).relative_to(ROOT)) for parent in PARENTS for name in ['development_predictions.csv', 'verification.json']]
    return {**data.hashes(), **model.hashes(), **balanced.hashes(), **spectral_study.hashes(),
            **cardiac_study.hashes(), **{name: sha(ROOT / name) for name in paths}}


LOADED_HASHES = hashes()


def load():
    base, plan = model.context.load_data()
    signals, verified, _ = data.load_data()
    keys = ['participant_id', 'day', 'start_marker']
    check = base[keys + ['rating_arousal', 'video']].merge(signals[keys + ['rating_arousal', 'video']],
        on=keys, validate='one_to_one', suffixes=('_a', '_b'))
    assert len(check) == len(base) == len(signals) == 1427
    for field in ['rating_arousal', 'video']:
        np.testing.assert_array_equal(check[field + '_a'], check[field + '_b'])
    extra = [name for name in signals if name not in base]
    frame = base.merge(signals[keys + extra], on=keys, validate='one_to_one', how='left')
    assert frame.used_duration_s.notna().all() and set(model.QUALITY + model.PHYSICAL).issubset(frame.columns)
    registry = json.loads((ROOT / 'out/research_holdouts_v3.json').read_text())
    forbidden = registry['cohort2_closed_confirmation_ids'] + registry['cohort4_closed_confirmation_ids'] + registry['cohort3_reserved_ids']
    assert set(frame.participant_id) == set(plan['development_ids']) and set(frame.participant_id).isdisjoint(forbidden)
    assert frame.cohort.eq(4).all()
    allocation = json.loads(ALLOCATION.read_text())
    queries = []
    for pid in sorted(frame.participant_id.unique()):
        valid = model.context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        full = valid.iloc[10:].loc[model.context.context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        for setting, markers in [(PRIMARY, full.start_marker.tolist()), (SECONDARY, allocation['folds'][pid]['query_markers'])]:
            queries.extend({'participant_id': pid, 'setting': setting, 'start_marker': marker} for marker in markers)
    queries = pd.DataFrame(queries)
    assert queries.groupby('setting').size().to_dict() == {PRIMARY: 1106, SECONDARY: 841}
    return frame, verified, allocation, queries


def deduplicate(table):
    keys = ['participant_id', 'model', 'start_marker']
    grouped = table.groupby(keys)[['target', 'prediction']]
    assert np.all(abs((grouped.max() - grouped.min()).to_numpy()) < 1e-10)
    return table.drop_duplicates(keys)


def controls(queries):
    families = []
    for parent, source in zip(PARENTS, [spectral_study, cardiac_study]):
        assert json.loads((parent / 'verification.json').read_text())['passed']
        assert json.loads((parent / 'development_config.json').read_text())['source_hashes'] == source.hashes()
        families.append(pd.read_csv(parent / 'development_predictions.csv'))
    allrows = pd.concat(families, ignore_index=True)
    calibrated = deduplicate(allrows.loc[allrows.setting.eq('ten_ratings')].drop(columns='setting'))
    assert len(calibrated) == 153 * 1106
    calibrated['setting'] = PRIMARY
    population = deduplicate(allrows.loc[allrows.setting.eq('zero')].drop(columns='setting'))
    assert len(population) == 70 * 1427
    population['model'] = 'population__' + population['model']
    assert json.loads((balanced.OUT / 'verification.json').read_text())['passed']
    assert json.loads((balanced.OUT / 'development_config.json').read_text())['source_hashes'] == balanced.hashes()
    coverage = pd.read_csv(balanced.OUT / 'development_predictions.csv')
    assert len(coverage) == 153 * 841
    coverage['setting'] = SECONDARY
    pieces = [calibrated[CORE], coverage[CORE]]
    for setting in [PRIMARY, SECONDARY]:
        q = queries.loc[queries.setting.eq(setting), ['participant_id', 'start_marker']]
        p = population.merge(q, on=['participant_id', 'start_marker'], validate='many_to_one')
        p['setting'] = setting
        pieces.append(p[CORE])
    result = pd.concat(pieces, ignore_index=True)
    assert not result.duplicated(KEYS).any() and len(result) == 434181
    return result


def evaluate(blind=False, pilot=False):
    frame, verified, manifest, queries = load()
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        valid = model.context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = model.context.context.strict_training(frame, valid)
        assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
        no_labels = valid.copy()
        no_labels.rating_arousal = np.nan
        effects, fallback, available, diagnostic = model.raw_predictions(train, no_labels)
        diagnostics[pid] = diagnostic
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            alternate, other_fallback, other_available, other_diagnostic = model.raw_predictions(train, valid)
            assert diagnostic == other_diagnostic and fallback == other_fallback
            for name in effects:
                np.testing.assert_array_equal(effects[name], alternate[name])
            for name in available:
                np.testing.assert_array_equal(available[name], other_available[name])
        lookup = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        coverage = np.asarray([lookup[int(marker)] for marker in manifest['folds'][pid]['selected_markers']['coverage']])
        for setting, indices in [(PRIMARY, np.arange(10)), (SECONDARY, coverage)]:
            ordered, positions = reorder(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            reordered_effects = {name: values[positions] for name, values in effects.items()}
            reordered_availability = {name: values[positions] for name, values in available.items()}
            predicted = model.calibrate(train, hidden, reordered_effects, fallback, reordered_availability)
            if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
                other = model.calibrate(train, ordered, reordered_effects, fallback, reordered_availability)
                for name in predicted:
                    np.testing.assert_array_equal(predicted[name], other[name])
            present_positions = positions[10:][model.context.context.distribution.previous.hierarchy.style.query_mask(ordered, 10)]
            position_lookup = {int(position): i for i, position in enumerate(present_positions)}
            query_markers = queries.loc[queries.participant_id.eq(pid) & queries.setting.eq(setting), 'start_marker'].tolist()
            query_positions = [lookup[int(marker)] for marker in query_markers]
            assert set(query_positions).issubset(position_lookup)
            take = [position_lookup[position] for position in query_positions]
            for head, values in predicted.items():
                pred = values[take]
                assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                if pilot:
                    continue
                for (_, trial), value in zip(valid.iloc[query_positions].iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': head,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Conditional physiology', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(records), diagnostics, verified, queries


def score(predictions):
    return abs(predictions.target - predictions.prediction).groupby(
        [predictions.participant_id, predictions.setting, predictions.model]).mean().rename('mae').reset_index()


def preflight():
    _, diagnostic, verified, queries = evaluate(blind=True, pilot=True)
    historical = controls(queries)
    json.dumps(diagnostic)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'data_verification': verified, 'development_only': True, 'new_heads_per_regime': 90,
        'cached_control_predictions': len(historical), 'all_validation_outcomes_hidden_from_rawmodels': True}, indent=2))
    print('Two-regime conditional physiology preflight passed', flush=True)


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': environment(), 'development_ids': 32, 'development_trials': 1427,
        'primary': PRIMARY, 'secondary': SECONDARY, 'queries': {PRIMARY: 1106, SECONDARY: 841},
        'scope': 'C4development32 only, closedC2/C4 and C3reserve8 forbidden. No new download, feature extraction or target change.',
        'target': 'NestedID/video-OOF precombined semantic residual, person-median-centered; same target for everynewhead.',
        'values': '131physical descriptors, offline unlabeled within-ID median/IQR. 12rawquality/timing descriptors plus theirmissingness and everyphysicalvaluemissingness flag shared withqualitycontrols.',
        'context': 'Predefault/expected/source/theme and knownpredefault-vs-expected mismatch only. Train-only onehot/nativecategoryencoding; no numericID/video/marker orpost-taskreport predictors.',
        'candidates': 'Ridge100/1000 with explicit physicalvalue xexpected/default/mismatchonehot products. NativecategoricalHGB150/7/min40/L2=10/bins255 forcontext+EEG/EDA,cardio/pupil,fullfusion.',
        'controls': 'Same Ridge/HGB settings context-only,context+quality/masks,additivesignal models; Ridgejoint-additive without products. All153earliercalibrated+70zerocalheads retained onmatched queries.',
        'calibration': 'Samefirst10chronological primary; frozencoverage10 on841commonqueries secondary. Quarter/full residualblends,half-offset/hierarchical. Missingphysicalvalues receiveexact SAMEcalibratedsemantic-qualitycontrol fallback.',
        'fresh_gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'descriptive_ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Offline transductive physicalalignment, notcausalonline. Within-ID/video development only; selectedintervalsdescriptive. No newglobalhumanidentity claim.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostic, verified, queries = evaluate()
    historical = controls(queries)
    predictions = pd.concat([new, historical], ignore_index=True)
    assert not predictions.duplicated(KEYS).any()
    scores = score(predictions)
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    config.update(data_verification=verified, new_prediction_rows=len(new), cached_control_rows=len(historical))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))
    summary = scores.groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'development_summary.csv', index=False)
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(8).to_string(index=False), flush=True)


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == environment()
    new, diagnostics, verified, queries = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    assert verified == config['data_verification']
    historical = controls(queries)
    predictions = pd.concat([new, historical], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = predictions.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(predictions) == len(saved)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    scores = score(predictions)
    old = pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(old, on=KEYS[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(scores) == len(old)
    np.testing.assert_allclose(merged.mae_new, merged.mae_old, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not model.is_candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    choices = {}
    for setting in [PRIMARY, SECONDARY]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(model.is_candidate)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        choices[setting] = choice
    (OUT / 'development_selection.json').write_text(json.dumps(choices, indent=2))
    check = {'passed': True, 'new_predictions_refit_replayed': len(new), 'cached_control_predictions_hash_verified': len(historical),
        'all_scores_recomputed': len(scores), 'all_prediction_rows_verified': len(saved),
        'source_hashes_unchanged': hashes() == config['source_hashes'], 'closed_or_reserved_ids_used': False,
        'scope': 'Newconditionalmodels refit,three fullrawtargetblinds; oldauditedcontrols hash-verified. Development only.'}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=2), flush=True)
    print(json.dumps(choices, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[args.stage]()
