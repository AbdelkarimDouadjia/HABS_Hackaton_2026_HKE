"""One frozen C3 held-ID confirmation of offline ten-rating allocation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort3_prior_study as study
import cohort3_theme_study as evidence
import matched_residual_prior as model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/allocation_confirmation'
PLAN = OUT / 'frozen_protocol.json'
EXPOSURE = OUT / 'test_exposure.json'
REGISTRY = ROOT / 'out/research_holdouts_v4.json'
EVIDENCE = ROOT / 'out/cohort3/allocation_followup/development_comparison.json'


def sha(path):
    return study.data.sha(path)


def hashes():
    names = ['cohort3_allocation_confirmation.py', 'test_cohort3_allocation_confirmation.py',
        str(EVIDENCE.relative_to(ROOT)), 'out/cohort3/prior_study/allocations.json']
    names += ['out/cohort3/theme_study/' + name for name in ['development_predictions.csv',
        'development_cv.csv', 'development_config.json', 'verification.json', 'independent_verification.json']]
    return {**evidence.hashes(), **model.hashes(), **{name: sha(ROOT / name) for name in names}}


def specifications():
    return {'coverage_candidate': {'policy': 'coverage', 'heterogeneous': True},
        'chronological_reference': {'policy': 'chronological', 'heterogeneous': False},
        'chronological_same_head': {'policy': 'chronological', 'heterogeneous': True},
        'coverage_reference_head': {'policy': 'coverage', 'heterogeneous': False},
        'population_theme': {'policy': None, 'heterogeneous': False}}


def validate_training(train, plan):
    if not set(train.participant_id).issubset(plan['training_ids']) or set(train.participant_id) & set(plan['test_ids']):
        raise ValueError('Only frozen development IDs may supply training rows')


def load_ids(ids, numeric):
    split = json.loads((ROOT / 'cohort3_protocol.json').read_text())
    ids = list(ids)
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(split['eligible_ids']):
        raise ValueError('Explicit distinct cohort-3 eligible IDs required')
    if numeric and set(ids) & set(split['reserved_test_ids']):
        if not PLAN.exists() or not EXPOSURE.exists() or not REGISTRY.exists():
            raise ValueError('Reserved numeric outcomes require a frozen, recorded exposure first')
        frozen = checked_plan()
        if set(ids) != set(frozen['test_ids']):
            raise ValueError('Reserved numeric loading must use the exact frozen test pool')
        closure = json.loads(REGISTRY.read_text())
        assert set(closure['cohort3_closed_confirmation_ids']) == set(ids)
        assert closure['cohort3_allocation_confirmation_protocol_sha256'] == sha(PLAN)
    assert sha(ROOT / 'sample/labels_train.csv') == split['labels_sha256']
    keys = ['participant_id', 'day', 'cohort', 'start_marker', 'video', 'rating_arousal']
    raw = pd.read_csv(ROOT / 'sample/labels_train.csv', usecols=keys + list(study.data.context.FIELDS),
        dtype='string', na_values=['TESTSUBJECT'])
    # Presence and input-metadata checks may precede freezing; numeric test outcomes may not.
    raw = raw.loc[raw.participant_id.isin(ids) & pd.to_numeric(raw.day).eq(1)].copy()
    raw = raw.loc[raw.rating_arousal.notna()].rename(columns=study.data.context.FIELDS)
    if numeric:
        raw.rating_arousal = pd.to_numeric(raw.rating_arousal, errors='raise')
        assert raw.rating_arousal.between(1, 9).all()
    else:
        raw['rating_arousal'] = np.nan
    for field in ['day', 'cohort', 'start_marker']:
        value = pd.to_numeric(raw[field], errors='raise')
        assert np.equal(value, np.rint(value)).all()
        raw[field] = value.astype(int)
    assert raw.cohort.eq(3).all() and not raw.duplicated(['participant_id', 'day', 'start_marker']).any()
    tables = []
    for pid in ids:
        path = ROOT / 'data/cohort_metadata/PREPROCESSED' / pid / f'{pid}_day-1_metadata.json'
        assert sha(path) == split['metadata_sha256'][pid]
        metadata = json.loads(path.read_text())
        timing = study.data.context.context.timing_rows(metadata)
        videos = pd.DataFrame([{'start_marker': event['marker_id'], 'metadata_video': event['media_file']}
            for event in metadata['events'] if event['trial_type'] == 'emotion_video'])
        table = raw.loc[raw.participant_id.eq(pid)].merge(timing.merge(videos,
            on='start_marker', validate='one_to_one'), on='start_marker', validate='one_to_one')
        assert len(table) > 10 and table.video.eq(table.metadata_video).all()
        tables.append(table.drop(columns='metadata_video'))
    frame = pd.concat(tables, ignore_index=True)
    frame['intended_emotion'] = study.data.context.context.intended_context(frame)
    for name in study.data.context.FIELDS.values():
        frame[name] = frame[name].astype('string').str.strip().str.lower().replace('', pd.NA)
    assert set(frame.participant_id) == set(ids)
    if not numeric:
        assert frame.rating_arousal.isna().all()
    return frame


def fold_predictions(train, valid, specs, hide=True):
    chosen, query, allocation = study.allocate(train, valid)
    residual, inner = model.crossfit_residuals(train, 'theme')
    priors = {hetero: model.fit_prior(train, residual, .1, hetero) for hetero in [False, True]}
    predictions = {}
    for policy in ['chronological', 'coverage']:
        ordered, positions = study.model.policy.ordered(valid, chosen[policy])
        if hide:
            ordered.loc[10:, 'rating_arousal'] = np.nan
        raw = model.semantic_prediction(train, ordered, 'theme')
        lookup = {int(position): index for index, position in enumerate(positions[10:])}
        assert set(query).issubset(lookup)
        take = [lookup[int(position)] for position in query]
        for name, spec in specs.items():
            if spec['policy'] != policy:
                continue
            prior = priors[spec['heterogeneous']]
            mean = raw + model.mean_values(prior, ordered)
            known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float) - mean[:10]
            delta = model.conditional_adjustment(prior, ordered, known)
            predictions[name] = np.clip(mean[10:] + delta, 1, 9)[take]
    for name, spec in specs.items():
        if spec['policy'] is None:
            mean = model.semantic_prediction(train, valid, 'theme') + model.mean_values(priors[False], valid)
            predictions[name] = np.clip(mean[query], 1, 9)
    assert set(predictions) == set(specs)
    return predictions, allocation, {'inner_folds': inner, 'residual_sha256': model.array_sha(residual)}


def exposure_screen(test_ids):
    matches, scanned = [], 0
    for path in (ROOT / 'out').rglob('*.csv'):
        columns = pd.read_csv(path, nrows=0).columns
        if 'participant_id' not in columns or not any(name in columns for name in ['prediction', 'mae']):
            continue
        scanned += 1
        people = set(pd.read_csv(path, usecols=['participant_id'], dtype='string').participant_id.dropna())
        overlap = sorted(people & set(test_ids))
        if overlap:
            matches.append({'file': str(path.relative_to(ROOT)), 'ids': overlap})
    assert not matches, 'Reserved IDs already appear in saved prediction/error tables'
    return {'passed': True, 'score_or_prediction_tables_scanned': scanned, 'matches': matches,
        'scope': 'Saved prediction/error tables, not an assertion of globally new human identity'}


def preflight():
    assert not PLAN.exists() and not EXPOSURE.exists() and not REGISTRY.exists()
    frame, verified = study.data.load_data()
    previous = pd.read_csv(evidence.OUT / 'development_predictions.csv')
    specs = specifications()
    parity = []
    for pid in ['P284', 'P305', 'P321']:
        valid = study.data.context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        loaded = study.data.context.context.chronological(load_ids([pid], numeric=True))
        columns = ['participant_id', 'day', 'cohort', 'start_marker', 'video', 'rating_arousal', 'start_s',
            'intended_emotion'] + list(study.data.context.FIELDS.values())
        pd.testing.assert_frame_equal(valid[columns], loaded[columns], check_dtype=False)
        train, valid = study.fold(frame, pid)
        predictions, allocation, diagnostic = fold_predictions(train, valid, specs)
        other, other_allocation, other_diagnostic = fold_predictions(train, valid, specs, hide=False)
        assert allocation == other_allocation and diagnostic == other_diagnostic
        for name, spec in specs.items():
            np.testing.assert_array_equal(predictions[name], other[name])
            old_name = f"{spec['policy']}__matched_theme_s0.1_" + ('hetero' if spec['heterogeneous'] else 'homo') if spec['policy'] else 'chronological__bias_theme_population'
            rows = previous.loc[previous.participant_id.eq(pid) & previous.setting.eq('fourpolicy_common') & previous.model.eq(old_name)].set_index('start_marker')
            np.testing.assert_allclose(predictions[name], rows.loc[allocation['query_markers'], 'prediction'], rtol=0, atol=1e-10)
        parity.append(pid)
    split = json.loads((ROOT / 'cohort3_protocol.json').read_text())
    unseen_inputs = load_ids(split['reserved_test_ids'], numeric=False)
    allocations = {}
    for pid in split['reserved_test_ids']:
        valid = study.data.context.context.chronological(unseen_inputs.loc[unseen_inputs.participant_id.eq(pid)])
        train = study.data.context.context.strict_training(frame, valid)
        _, query, record = study.allocate(train, valid)
        assert len(query) > 0 and valid.rating_arousal.isna().all()
        allocations[pid] = record
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'metadata_only_test_allocations.json').write_text(json.dumps(allocations, indent=2))
    report = {'passed': True, 'source_hashes': hashes(), 'development_parity_ids': parity,
        'five_predictions_exactly_match_audited_development': True, 'new_loader_development_parity': True,
        'all_unallocated_ratings_masked': True, 'metadata_only_reserved_query_counts': {pid: row['query_rows'] for pid, row in allocations.items()},
        'reserved_numeric_outcomes_interpreted': False, 'exposure_screen': exposure_screen(split['reserved_test_ids'])}
    (OUT / 'preflight.json').write_text(json.dumps(report, indent=2))
    print('Three-development-fold parity and metadata-only test allocation preflight passed', flush=True)


def freeze():
    assert not PLAN.exists() and not EXPOSURE.exists() and not REGISTRY.exists()
    pre = json.loads((OUT / 'preflight.json').read_text())
    assert pre['passed'] and pre['source_hashes'] == hashes()
    development = json.loads(EVIDENCE.read_text())
    assert development['credible_development_gate'] and not development['fresh_test_opened']
    assert development['candidate'] == 'coverage__matched_theme_s0.1_hetero'
    assert development['reference'] == 'chronological__matched_theme_s0.1_homo'
    split = json.loads((ROOT / 'cohort3_protocol.json').read_text())
    registry = json.loads((ROOT / 'out/research_holdouts_v3.json').read_text())
    assert set(split['reserved_test_ids']) == set(registry['cohort3_reserved_ids'])
    assert set(split['development_ids']) == set(registry['cohort3_allowed_development_ids'])
    paths = [OUT / 'preflight.json', OUT / 'metadata_only_test_allocations.json', EVIDENCE]
    plan = {'frozen_utc': datetime.now(timezone.utc).isoformat(), 'source_hashes': hashes(),
        'environment': study.environment(), 'training_ids': split['development_ids'], 'test_ids': split['reserved_test_ids'],
        'models': specifications(), 'evidence_sha256': {str(path.relative_to(ROOT)): sha(path) for path in paths},
        'development_comparison': development, 'exposure_screen': exposure_screen(split['reserved_test_ids']),
        'primary': {'candidate': 'coverage_candidate', 'reference': 'chronological_reference', 'metric': 'IDmacroMAE',
            'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'bootstrap_ci_above_zero': True,
            'large_point_relative_gain': .2, 'bootstrap_seed': 20261112, 'bootstrap_draws': 10000},
        'method': 'Pure frozen matched-theme semantic prior, covariance shrink.1, homo/heteronoise exactly as development. NestedheldID/allvideo semantic residuals within each outertrainingpool; no globalOOFreuse.',
        'training': 'C3development18 only. Remove every held-ID video before ALL fitting and innernuisance fits. Other testparticipants never supply labels. No cohortpooling.',
        'calibration': 'Exactly eachpolicy own10 arousal ratings; hide allunallocated ratings. Four metadata-only allocationpolicies determine SAMEqueryunion exclusions asdevelopment. Chosenmetadata-onlytestallocations alreadyhashfrozen, no outcomedependentqueryselection or participantdrop.',
        'secondary': 'Fixedcrossed chronologicalhetero/coveragehomo pluszero-calibrationtheme. No test-dependent replacement of primary or post-test selection.',
        'limits': 'OFFLINEcalibrationregime comparison: later-sessionlabels mayberequested. Not an unchangedprospectivefirst10 improvement, newphysiological contribution, or a newmodelbeatingexistingbestoffline. Themeavailability isassumed. Crosscohorthumanoverlap unknown; heldIDs withinC3, notgloballynewhumanclaim.',
        'future_use': 'All8 close BEFORE numeric interpretation, regardless ofoutcome. Only exactfrozen audit mayreplay, never tuning or fitting theseIDs.'}
    PLAN.write_text(json.dumps(plan, indent=2))
    print('Frozen C3 allocation protocol SHA256', sha(PLAN), flush=True)


def checked_plan():
    plan = json.loads(PLAN.read_text())
    assert plan['source_hashes'] == hashes() and plan['environment'] == study.environment()
    assert plan['models'] == specifications()
    for name, digest in plan['evidence_sha256'].items():
        assert sha(ROOT / name) == digest
    return plan


def evaluate(plan, blind=False):
    development, _ = study.data.load_data()
    validate_training(development, plan)
    assert set(development.participant_id) == set(plan['training_ids'])
    tests = load_ids(plan['test_ids'], numeric=True)
    expected_allocations = json.loads((OUT / 'metadata_only_test_allocations.json').read_text())
    rows, records, allocations, diagnostics = [], [], {}, {}
    people = sorted(plan['test_ids'])
    for pid in people:
        assert checked_plan() == plan
        valid = study.data.context.context.chronological(tests.loc[tests.participant_id.eq(pid)])
        train = study.data.context.context.strict_training(development, valid)
        validate_training(train, plan)
        assert set(study.model.policy.video_keys(train.video)).isdisjoint(study.model.policy.video_keys(valid.video))
        predicted, allocation, diagnostic = fold_predictions(train, valid, plan['models'])
        assert allocation == expected_allocations[pid]
        allocations[pid], diagnostics[pid] = allocation, diagnostic
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            other, a, d = fold_predictions(train, valid, plan['models'], hide=False)
            assert a == allocation and d == diagnostic
            for name in predicted:
                np.testing.assert_array_equal(predicted[name], other[name])
        query = valid.set_index('start_marker').loc[allocation['query_markers']]
        for name, values in predicted.items():
            assert np.isfinite(values).all() and np.all((values >= 1) & (values <= 9))
            rows.append({'participant_id': pid, 'model': name, 'mae': float(abs(query.rating_arousal.to_numpy() - values).mean()),
                'train_rows': len(train), 'query_rows': len(query)})
            for marker, target, value in zip(query.index, query.rating_arousal, values):
                records.append({'participant_id': pid, 'model': name, 'start_marker': int(marker), 'target': target, 'prediction': value})
        print('C3 frozen allocation', 'replay' if blind else 'test', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(records), allocations, diagnostics


def run():
    plan = checked_plan()
    assert not EXPOSURE.exists() and not REGISTRY.exists(), 'Test exposure is one-time; only frozen audit may replay'
    previous = ROOT / 'out/research_holdouts_v3.json'
    successor = json.loads(previous.read_text())
    successor.update(cohort3_reserved_ids=[], cohort3_closed_confirmation_ids=plan['test_ids'],
        previous_registry_sha256=sha(previous), cohort3_allocation_confirmation_protocol_sha256=sha(PLAN),
        rules=['C2closed32,C4closed15,C3closed8 never enter future fitting/selection. Exactfrozen audits only.',
            'Registriesv1/v2/v3 are immutable; oldv3reserved8 guards still forbid the same closedC3IDs.'])
    REGISTRY.write_text(json.dumps(successor, indent=2))
    EXPOSURE.write_text(json.dumps({'started_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': sha(PLAN), 'successor_registry_sha256': sha(REGISTRY), 'test_ids': plan['test_ids']}, indent=2))
    scores, predictions, allocations, diagnostics = evaluate(plan)
    scores.to_csv(OUT / 'test_scores.csv', index=False)
    predictions.to_csv(OUT / 'test_predictions.csv', index=False)
    (OUT / 'test_allocations.json').write_text(json.dumps(allocations, indent=2))
    (OUT / 'test_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'test_manifest.json').write_text(json.dumps({'protocol_sha256': sha(PLAN),
        'source_hashes': hashes(), 'successor_registry_sha256': sha(REGISTRY)}, indent=2))


def audit():
    plan = checked_plan()
    manifest = json.loads((OUT / 'test_manifest.json').read_text())
    assert manifest['protocol_sha256'] == sha(PLAN) and manifest['source_hashes'] == hashes()
    assert manifest['successor_registry_sha256'] == sha(REGISTRY)
    scores, predictions, allocations, diagnostics = evaluate(plan, blind=True)
    assert allocations == json.loads((OUT / 'test_allocations.json').read_text())
    assert diagnostics == json.loads((OUT / 'test_diagnostics.json').read_text())
    saved = pd.read_csv(OUT / 'test_predictions.csv')
    keys = ['participant_id', 'model', 'start_marker']
    merged = predictions.merge(saved, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(predictions) == len(saved)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    merged = scores.merge(pd.read_csv(OUT / 'test_scores.csv'), on=keys[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(scores) == 40
    for field in ['mae', 'train_rows', 'query_rows']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    wide = scores.pivot(index='participant_id', columns='model', values='mae')
    candidate, reference = plan['primary']['candidate'], plan['primary']['reference']
    delta = (wide[reference] - wide[candidate]).to_numpy()
    rng = np.random.default_rng(plan['primary']['bootstrap_seed'])
    draws = rng.integers(0, len(wide), size=(plan['primary']['bootstrap_draws'], len(wide)))
    ci = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    gate = bool(delta.mean() >= .01 and (delta > 1e-12).mean() >= .6 and ci[0] > 0)
    summary = {'candidate': candidate, 'reference': reference, 'candidate_mae': float(wide[candidate].mean()),
        'reference_mae': float(wide[reference].mean()), 'gain': float(delta.mean()),
        'relative_gain': float(delta.mean() / wide[reference].mean()), 'ci_low': float(ci[0]), 'ci_high': float(ci[1]),
        'improved_ids': int((delta > 1e-12).sum()), 'ids': len(wide),
        'common_queries': int(predictions.model.eq(candidate).sum()), 'confirmation_gate_passed': gate,
        'large_allocation_gain_target_reached': bool(gate and delta.mean() / wide[reference].mean() >= .2),
        'all_five_model_macro_mae': wide.mean().to_dict(),
        'scope': plan['limits'], 'large_same_regime_new_model_gain_established': False}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    verification = {'passed': True, 'scores_replayed': len(scores), 'predictions_replayed': len(saved),
        'held_ids': len(wide), 'all8_test_ids_now_closed': True, 'source_hashes_unchanged': True,
        'metadata_only_allocations_match_before_exposure': True, 'all_unallocated_ratings_hidden': True,
        'raw_residual_nested_fits_refit': True,
        'unmasked_parity_ids': [sorted(plan['test_ids'])[index] for index in [0, len(plan['test_ids']) // 2, -1]],
        'protocol_sha256': sha(PLAN), 'primary_preselected_before_test': True}
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'freeze', 'run', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'freeze': freeze, 'run': run, 'audit': audit}[args.stage]()
