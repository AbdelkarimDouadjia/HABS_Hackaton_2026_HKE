"""C3 development: temporal allocation control and default-category personalization."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort3_data as data
import normative_calibration as model
from calibration_policy_study import environment
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/prior_study'
hierarchy = model.context.context.distribution.previous.hierarchy


def hashes():
    return {**data.hashes(), **model.hashes(), 'cohort3_prior_study.py': data.sha(Path(__file__))}


LOADED_HASHES = hashes()


def fold(frame, pid):
    valid = model.context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
    train = model.context.context.strict_training(frame, valid)
    assert set(train.participant_id).isdisjoint(valid.participant_id)
    assert set(model.policy.video_keys(train.video)).isdisjoint(model.policy.video_keys(valid.video))
    assert len(train) >= 30 and train.participant_id.nunique() >= 3
    return train, valid


def allocate(train, valid):
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    metadata = valid[['intended_emotion', 'video', 'start_s']]
    chosen = model.policy.select(metadata, prior)
    chosen['time_spread'] = model.time_spread(metadata)
    query = model.policy.common_query(metadata, chosen)
    record = {'selected_markers': {name: valid.start_marker.iloc[indices].tolist() for name, indices in chosen.items()},
        'query_markers': valid.start_marker.iloc[query].tolist(), 'query_rows': len(query), 'train_rows': len(train),
        'category_coverage': {name: int(valid.intended_emotion.iloc[indices].nunique()) for name, indices in chosen.items()},
        'default_coverage': {name: int(valid.pre_default.iloc[indices].nunique()) for name, indices in chosen.items()},
        'training_keys_sha256': hashlib.sha256(train[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest()}
    return chosen, query, record


def allocation():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': environment(), 'development_ids': 18,
        'scope': 'C3development only, no crosscohort rows/weights; allC2/C4closed and C3reserve8 prohibited. Newoffline10label regime, not originalfirst10benchmark.',
        'policies': ['chronological', 'coverage', 'a_optimal', 'time_spread'],
        'allocation': 'Original three metadata-only policies; greedy nearest-to10uniform session times with distinct video identities for time control. Aoptprior fitted on outertraining only.',
        'query_rule': 'Same query identities for ALLfour policies/49heads: remove union of their calibration-video identities, basename/casefold. Refuse empty queries before any scoring; no participant dropout.',
        'controls': 'All41 original expected/marker-target context heads under every policy. Expectedlabel equalsmarker target in development, so it is not a novel grouping.',
        'candidates': 'Same predictor with intendedcategory replaced by pre-task DEFAULTvideoemotion; two hierarchical response heads (assignment/combined). Convex prediction blends.25/.5/.75 with their original expectedcategory counterparts. No new loss/target/scale/dependency.',
        'information': 'Each policy/model sees ONLYits own10arousal ratings. Remaining arousal values explicitly masked beforepredict; V/D/post-taskemotion/flags/demographics/identity excluded. Default/expected/source/theme are pre-task fields.',
        'fallback': 'Missing default uses original target category for prior construction; queryrows missing default return exact original-head prediction. No target row dropped for missing metadata.',
        'primary': 'Best default/mixedcandidate vsstrongest originalhead across ALLfour policies on identicalqueries. ParticipantmacroMAE; selecteddevelopment bootstrapintervals descriptive.',
        'fresh_gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'descriptive_ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Category/timecovary; addedtimecontrol doesnotrandomize stimulusorder. Unknown crosscohorthumanoverlap; no globalnew-person orphysiologicalclaim.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    frame, verified = data.load_data()
    records = {}
    for pid in sorted(frame.participant_id.unique()):
        assert hashes() == LOADED_HASHES
        train, valid = fold(frame, pid)
        _, _, records[pid] = allocate(train, valid)
    config.update(development_trials=len(frame), common_queries=sum(r['query_rows'] for r in records.values()),
        minimum_queries_per_id=min(r['query_rows'] for r in records.values()), data_verification=verified)
    (OUT / 'allocations.json').write_text(json.dumps({'config': config, 'folds': records}, indent=2))
    print(json.dumps({k: config[k] for k in ['development_ids', 'development_trials', 'common_queries', 'minimum_queries_per_id']}, indent=2), flush=True)


def evaluate(blind=False):
    manifest = json.loads((OUT / 'allocations.json').read_text())
    assert manifest['config']['source_hashes'] == hashes() == LOADED_HASHES
    assert manifest['config']['environment'] == environment()
    frame, verified = data.load_data()
    assert verified == manifest['config']['data_verification']
    people = sorted(frame.participant_id.unique())
    rows, records = [], []
    for pid in people:
        assert hashes() == LOADED_HASHES
        train, valid = fold(frame, pid)
        chosen, query, record = allocate(train, valid)
        assert record == manifest['folds'][pid]
        for strategy, indices in chosen.items():
            ordered, positions = model.policy.ordered(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = model.predict(train, hidden)
            if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
                other = model.predict(train, ordered)
                for name in result:
                    np.testing.assert_array_equal(result[name], other[name])
            predicted = positions[10:][hierarchy.style.query_mask(ordered, 10)]
            lookup = {int(position): i for i, position in enumerate(predicted)}
            assert set(query).issubset(lookup)
            take = [lookup[int(position)] for position in query]
            table = valid.iloc[query]
            for head, values in result.items():
                pred = values[take]
                assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                name = f'{strategy}__{head}'
                rows.append({'participant_id': pid, 'setting': 'offline10_fourpolicy_common', 'policy': strategy,
                    'head': head, 'model': name, 'mae': float(abs(table.rating_arousal.to_numpy() - pred).mean()),
                    'train_rows': len(train), 'query_rows': len(query)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'policy': strategy, 'head': head, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('C3category/time study', 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(records)


def development():
    scores, predictions = evaluate()
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    (OUT / 'development_config.json').write_text(json.dumps({'source_hashes': hashes(),
        'environment': environment(), 'allocation_sha256': data.sha(OUT / 'allocations.json')}, indent=2))
    summary = scores.groupby(['policy', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'development_summary.csv', index=False)
    print(summary.sort_values('mae').groupby('policy').head(3).to_string(index=False), flush=True)


def control(name):
    return not name.split('__', 1)[1].startswith(('normative__', 'mixed'))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == environment()
    assert config['allocation_sha256'] == data.sha(OUT / 'allocations.json')
    scores, predictions = evaluate(blind=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    keys = ['participant_id', 'model', 'start_marker']
    merged = predictions.merge(saved, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(saved) == len(predictions)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    old = pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(old, on=keys[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(scores) == len(old)
    for field in ['mae', 'train_rows', 'query_rows']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', control)
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    best = paired.loc[~paired.model.map(control)].sort_values('model_mae').iloc[0]
    choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
        fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
        large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
    (OUT / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    people = sorted(scores.participant_id.unique())
    verification = {'passed': True, 'development_ids': 18, 'scores_replayed': len(scores),
        'predictions_replayed': len(saved), 'source_hashes_unchanged': hashes() == config['source_hashes'],
        'all_predictions_mask_unallocated_outcomes': True, 'unmasked_parity_ids': [people[i] for i in [0, len(people) // 2, -1]],
        'closed_or_reserved_ids_used': False, 'scope': 'Development-selected comparison; allC3reserve8 unscored'}
    assert verification['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['allocation', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'allocation': allocation, 'development': development, 'audit': audit}[args.stage]()
