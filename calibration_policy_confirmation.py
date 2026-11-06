"""One frozen, cohort-4-only confirmation of the exploratory coverage policy."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import calibration_policy_study as study
import balanced_physiology_study as physiology

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/calibration_policy_confirmation'
PLAN = OUT / 'frozen_protocol.json'
REGISTRY = ROOT / 'out/research_holdouts_v2.json'


def hashes():
    return {**physiology.hashes(), 'calibration_policy_confirmation.py': study.sha(Path(__file__))}


def specifications():
    scores = pd.read_csv(study.BASE / 'cohort4/development_cv.csv')
    best = scores.groupby(['policy', 'head']).mae.mean()
    candidate, reference = best.loc['coverage'].idxmin(), best.loc['chronological'].idxmin()
    return {'coverage_candidate': {'policy': 'coverage', 'head': candidate},
        'chronological_reference': {'policy': 'chronological', 'head': reference},
        'chronological_same_head': {'policy': 'chronological', 'head': candidate},
        'coverage_reference_head': {'policy': 'coverage', 'head': reference},
        'a_optimal_same_head': {'policy': 'a_optimal', 'head': candidate}}


def fold_predictions(train, valid, specs, hide=True):
    chosen, query, record = study.allocate(train, valid)
    result = {}
    for strategy in ['chronological', 'coverage', 'a_optimal']:
        ordered, positions = study.policy.ordered(valid, chosen[strategy])
        if hide:
            ordered.loc[10:, 'rating_arousal'] = np.nan
        predictions = study.c4.predict(train, ordered)['ten_ratings']
        present = positions[10:][study.hierarchy.style.query_mask(ordered, 10)]
        lookup = {int(position): i for i, position in enumerate(present)}
        assert set(query).issubset(lookup)
        take = [lookup[int(position)] for position in query]
        for name, spec in specs.items():
            if spec['policy'] == strategy:
                result[name] = predictions[spec['head']][take]
    assert set(result) == set(specs)
    return result, record


def preflight():
    frame = study.load('cohort4')
    train, valid = study.fold(frame, 'P323')
    loaded = study.c4.context.chronological(load_test({'test_ids': ['P323']}))
    columns = ['participant_id', 'day', 'cohort', 'start_marker', 'video', 'rating_arousal', 'start_s',
               'intended_emotion'] + list(study.c4.FIELDS.values())
    pd.testing.assert_frame_equal(valid[columns], loaded[columns], check_dtype=False)
    specs = specifications()
    a, record = fold_predictions(train, valid, specs)
    b, other = fold_predictions(train, valid, specs, hide=False)
    assert record == other
    previous = pd.read_csv(study.BASE / 'cohort4/development_predictions.csv')
    query = record['query_markers']
    for name, spec in specs.items():
        np.testing.assert_array_equal(a[name], b[name])
        expected = previous.loc[previous.participant_id.eq('P323') & previous.policy.eq(spec['policy']) & previous['head'].eq(spec['head'])].set_index('start_marker')
        np.testing.assert_allclose(a[name], expected.loc[query, 'prediction'], rtol=0, atol=1e-10)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'pid': 'P323', 'models': specs,
        'development_only': True, 'source_hashes': hashes(), 'five_frozen_style_predictions_match_development': True,
        'new_loader_matches_original_development_loader': True}, indent=2))
    print('Confirmation preflight passed; five model predictions match development, all unallocated ratings hidden', flush=True)


def freeze():
    if PLAN.exists():
        assert json.loads(PLAN.read_text())['source_hashes'] == hashes()
        print('Existing frozen protocol unchanged', flush=True)
        return
    assert not (OUT / 'test_exposure.json').exists() and not REGISTRY.exists()
    evidence = [study.BASE / pool / 'verification.json' for pool in ['cohort2', 'cohort4']]
    evidence += [physiology.OUT / 'verification.json', physiology.OUT / 'development_selection.json',
        study.BASE / 'cohort4/exploratory_vs_chronological.json', OUT / 'preflight.json']
    for path in evidence:
        assert path.exists()
    for path in evidence[:3]:
        assert json.loads(path.read_text())['passed']
    assert not json.loads((physiology.OUT / 'development_selection.json').read_text())['fresh_gate_passed'], 'Physiology passed its gate; prepare its confirmation before exposing this test'
    pre = json.loads((OUT / 'preflight.json').read_text())
    assert pre['passed'] and pre['source_hashes'] == hashes()
    gain = json.loads((study.BASE / 'cohort4/exploratory_vs_chronological.json').read_text())['coverage']
    assert gain['gain'] >= .01 and gain['improved_ids'] / gain['ids'] >= .6 and gain['ci_low'] > 0
    split = json.loads((ROOT / 'cohort4_protocol.json').read_text())
    registry = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    assert set(split['reserved_test_ids']) == set(registry['cohort4_reserved_ids']) and len(split['reserved_test_ids']) == 15
    assert set(split['development_ids']).isdisjoint(split['reserved_test_ids'])
    plan = {'frozen_utc': datetime.now(timezone.utc).isoformat(), 'source_hashes': hashes(),
        'environment': study.environment(), 'models': specifications(), 'training_ids': split['development_ids'],
        'test_ids': split['reserved_test_ids'], 'evidence_sha256': {str(path.relative_to(ROOT)): study.sha(path) for path in evidence},
        'development_gain': gain, 'selection': 'Coverage was an exploratory control; variance-policy primary development comparison failed. This is a new, frozen coverage-versus-chronological hypothesis.',
        'primary': {'candidate': 'coverage_candidate', 'reference': 'chronological_reference', 'metric': 'ID macroMAE',
            'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'bootstrap_ci_above_zero': True, 'large_point_relative_gain': .2},
        'calibration': 'Each model gets only its own10 arousal ratings. Metadata-only three-policy selection. Evaluate identical queries excluding union of all3 calibration-video sets, exactly as in development.',
        'training': 'Only original32C4development IDs; exclude ALL held-ID video identities; never other testIDs or cohort2rows.',
        'limits': 'Separate offline ten-label allocation regime, not unchanged first10 chronology. Unknown cross-cohort human overlap; no physiological or neural contribution claim. Secondary fixed crossed-policy heads cannot select the primary outcome.',
        'future_use': 'All15testIDs become CLOSED upon opening numeric test outcomes, regardless of result. Only this frozen procedure may be replayed; no subsequent tuning on these IDs.'}
    PLAN.write_text(json.dumps(plan, indent=2))
    print('Frozen confirmation protocol SHA256', study.sha(PLAN), flush=True)


def checked_plan():
    plan = json.loads(PLAN.read_text())
    assert plan['source_hashes'] == hashes() and plan['environment'] == study.environment()
    for name, value in plan['evidence_sha256'].items():
        assert study.sha(ROOT / name) == value
    return plan


def load_test(plan):
    split = json.loads((ROOT / 'cohort4_protocol.json').read_text())
    path = ROOT / 'sample/labels_train.csv'
    assert study.sha(path) == split['labels_sha256']
    keys = ['participant_id', 'day', 'start_marker']
    fields = list(study.c4.FIELDS)
    frame = pd.read_csv(path, usecols=keys + ['cohort', 'video', 'rating_arousal'] + fields, na_values=['TESTSUBJECT'])
    frame = frame.loc[frame.participant_id.isin(plan['test_ids']) & frame.day.eq(1)].copy()
    frame.rating_arousal = pd.to_numeric(frame.rating_arousal, errors='coerce')
    frame = frame.loc[frame.rating_arousal.between(1, 9)].rename(columns=study.c4.FIELDS)
    tables = []
    for pid in plan['test_ids']:
        path = ROOT / 'data/cohort_metadata/PREPROCESSED' / pid / f'{pid}_day-1_metadata.json'
        assert study.sha(path) == split['metadata_sha256'][pid]
        metadata = json.loads(path.read_text())
        timing = study.c4.context.timing_rows(metadata)
        videos = pd.DataFrame([{'start_marker': event['marker_id'], 'metadata_video': event['media_file']}
            for event in metadata['events'] if event['trial_type'] == 'emotion_video'])
        table = frame.loc[frame.participant_id.eq(pid)].merge(timing.merge(videos, on='start_marker', validate='one_to_one'),
            on='start_marker', validate='one_to_one')
        assert len(table) >= 30 and table.video.eq(table.metadata_video).all()
        tables.append(table.drop(columns='metadata_video'))
    result = pd.concat(tables, ignore_index=True)
    result['intended_emotion'] = study.c4.context.intended_context(result)
    for name in study.c4.FIELDS.values():
        result[name] = result[name].astype('string').str.strip().str.lower().replace('', pd.NA)
    assert result.cohort.eq(4).all() and result.intended_emotion.ne('missing_context').all()
    assert set(result.participant_id) == set(plan['test_ids']) and not result.duplicated(keys).any()
    return result


def evaluate(plan, blind_checks=False):
    development = study.load('cohort4')
    assert set(development.participant_id) == set(plan['training_ids'])
    tests = load_test(plan)
    rows, predictions, allocations = [], [], {}
    people = sorted(plan['test_ids'])
    for pid in people:
        assert checked_plan() == plan
        valid = study.c4.context.chronological(tests.loc[tests.participant_id.eq(pid)])
        train = study.c4.context.strict_training(development, valid)
        assert set(train.participant_id).issubset(plan['training_ids']) and set(train.participant_id).isdisjoint(plan['test_ids'])
        assert set(study.policy.video_keys(train.video)).isdisjoint(study.policy.video_keys(valid.video))
        result, record = fold_predictions(train, valid, plan['models'])
        allocations[pid] = record
        if blind_checks and pid in [people[0], people[len(people) // 2], people[-1]]:
            alternate, other = fold_predictions(train, valid, plan['models'], hide=False)
            assert record == other
            for name in result:
                np.testing.assert_array_equal(result[name], alternate[name])
        table = valid.set_index('start_marker').loc[record['query_markers']]
        for name, pred in result.items():
            assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
            rows.append({'participant_id': pid, 'model': name, 'mae': float(abs(table.rating_arousal.to_numpy() - pred).mean()),
                'train_rows': len(train), 'query_rows': len(table)})
            for marker, target, value in zip(table.index, table.rating_arousal, pred):
                predictions.append({'participant_id': pid, 'model': name, 'start_marker': int(marker), 'target': target, 'prediction': value})
        print('Frozen coverage confirmation', 'replay' if blind_checks else 'test', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(predictions), allocations


def run():
    plan = checked_plan()
    assert not (OUT / 'test_exposure.json').exists(), 'Test already exposed; only audit may replay frozen procedures'
    exposure = {'started_utc': datetime.now(timezone.utc).isoformat(), 'protocol_sha256': study.sha(PLAN), 'test_ids': plan['test_ids']}
    (OUT / 'test_exposure.json').write_text(json.dumps(exposure, indent=2))
    legacy = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    successor = {**legacy, 'cohort4_reserved_ids': [], 'cohort4_closed_confirmation_ids': plan['test_ids'],
        'previous_registry_sha256': study.sha(ROOT / 'out/research_holdouts.json'),
        'calibration_confirmation_protocol_sha256': study.sha(PLAN),
        'rules': ['All C2closed32 and C4closed15 IDs are prohibited from future fitting or procedure selection. Only exact frozen test replays are allowed.',
                  'Legacy registry is immutable because older studies hash it; its C4forbidden list still prevents these same IDs from entering development.']}
    REGISTRY.write_text(json.dumps(successor, indent=2))
    scores, predictions, allocations = evaluate(plan)
    scores.to_csv(OUT / 'test_scores.csv', index=False)
    predictions.to_csv(OUT / 'test_predictions.csv', index=False)
    (OUT / 'test_allocations.json').write_text(json.dumps(allocations, indent=2))
    (OUT / 'test_manifest.json').write_text(json.dumps({'protocol_sha256': study.sha(PLAN), 'source_hashes': hashes(),
        'successor_registry_sha256': study.sha(REGISTRY)}, indent=2))


def audit():
    plan = checked_plan()
    manifest = json.loads((OUT / 'test_manifest.json').read_text())
    assert manifest['protocol_sha256'] == study.sha(PLAN) and manifest['source_hashes'] == hashes()
    assert manifest['successor_registry_sha256'] == study.sha(REGISTRY)
    scores, predictions, allocations = evaluate(plan, blind_checks=True)
    assert allocations == json.loads((OUT / 'test_allocations.json').read_text())
    saved = pd.read_csv(OUT / 'test_predictions.csv')
    keys = ['participant_id', 'model', 'start_marker']
    merged = predictions.merge(saved, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(predictions) == len(saved)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    original = pd.read_csv(OUT / 'test_scores.csv')
    merged = scores.merge(original, on=keys[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(scores) == len(original)
    for field in ['mae', 'train_rows', 'query_rows']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    wide = scores.pivot(index='participant_id', columns='model', values='mae')
    candidate, reference = plan['primary']['candidate'], plan['primary']['reference']
    delta = (wide[reference] - wide[candidate]).to_numpy()
    boot = np.random.default_rng(88123).integers(0, len(wide), size=(10000, len(wide)))
    low, high = np.quantile(delta[boot].mean(axis=1), [.025, .975])
    gate = bool(delta.mean() >= .01 and (delta > 1e-12).mean() >= .6 and low > 0)
    summary = {'candidate': candidate, 'reference': reference, 'candidate_mae': wide[candidate].mean(),
        'reference_mae': wide[reference].mean(), 'gain': delta.mean(), 'relative_gain': delta.mean() / wide[reference].mean(),
        'ci_low': low, 'ci_high': high, 'improved_ids': int((delta > 1e-12).sum()), 'ids': len(wide),
        'common_queries': len(saved.loc[saved.model.eq(candidate)]), 'confirmation_gate_passed': gate,
        'large_gain_target_reached': bool(gate and delta.mean() / wide[reference].mean() >= .2),
        'scope': 'One frozen independent held-ID test of offline ten-label allocation; not an unchanged chronological-task or physiological contribution claim'}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    verification = {'passed': True, 'scores_replayed': len(scores), 'predictions_replayed': len(saved),
        'held_ids': len(wide), 'all_test_ids_now_closed': True, 'source_hashes_unchanged': True,
        'query_outcomes_hidden_for_every_test_prediction': True, 'unblinded_parity_ids': [sorted(plan['test_ids'])[i] for i in [0, len(plan['test_ids']) // 2, -1]],
        'protocol_sha256': study.sha(PLAN), 'primary_preselected_before_test': True}
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'freeze', 'run', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'freeze': freeze, 'run': run, 'audit': audit}[args.stage]()
