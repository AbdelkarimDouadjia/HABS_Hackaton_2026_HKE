"""Separate offline label-allocation study; the original chronological task stays frozen."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import calibration_policy as policy
import cohort2_prestimulus_study as c2
import cohort4_prestimulus_study as c4
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'out/calibration_policy'
SOURCES = {'cohort2': c2, 'cohort4': c4}
hierarchy = c4.context.distribution.previous.hierarchy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(pool):
    return {**SOURCES[pool].hashes(), **{name: sha(ROOT / name) for name in
        ['calibration_policy.py', 'calibration_policy_study.py', 'out/research_holdouts.json']}}


LOADED_HASHES = {pool: hashes(pool) for pool in SOURCES}


def environment():
    return {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'pandas', 'scikit-learn']}


def load(pool):
    frame, plan = SOURCES[pool].load_data()
    registry = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    forbidden = registry['cohort2_closed_confirmation_ids'] + registry['cohort4_reserved_ids']
    assert set(frame.participant_id).isdisjoint(forbidden)
    if pool == 'cohort2':
        assert set(frame.participant_id) == set(registry['cohort2_allowed_development_ids'])
    assert set(frame.participant_id) == set(plan['development_ids'])
    assert not frame.duplicated(['participant_id', 'day', 'start_marker']).any()
    return frame


def fold(frame, pid):
    valid = c4.context.chronological(frame.loc[frame.participant_id.eq(pid)])
    train = c4.context.strict_training(frame, valid)
    assert set(train.participant_id).isdisjoint(valid.participant_id)
    assert set(policy.video_keys(train.video)).isdisjoint(policy.video_keys(valid.video))
    return train, valid


def allocate(train, valid):
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    # Passing only these two columns makes validation outcomes inaccessible.
    metadata = valid[['intended_emotion', 'video']]
    chosen = policy.select(metadata, prior)
    query = policy.common_query(metadata, chosen)
    record = {'selected_markers': {name: valid.start_marker.iloc[index].tolist() for name, index in chosen.items()},
        'query_markers': valid.start_marker.iloc[query].tolist(),
        'category_counts': {name: int(valid.intended_emotion.iloc[index].nunique()) for name, index in chosen.items()},
        'train_rows': len(train), 'train_ids': train.participant_id.nunique(), 'query_rows': len(query),
        'training_keys_sha256': hashlib.sha256(train[['participant_id', 'day', 'start_marker', 'video']].to_csv(index=False).encode()).hexdigest(),
        'prior_levels': prior['levels'], 'prior_covariance_sha256': hashlib.sha256(prior['covariance'].tobytes()).hexdigest(),
        'prior_population_noise': prior['population_noise']}
    return chosen, query, record


def allocation(pool):
    out = BASE / pool
    out.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(pool), 'environment': environment(), 'pool': pool,
        'scope': 'Separate offline ten-label allocation study. No claim of improved performance on the unchanged chronological-first10 task; no cohorts pooled.',
        'policies': ['chronological', 'coverage', 'a_optimal'], 'labels_per_policy': 10,
        'allocation': 'Chronological first10; coverage greedily chooses least represented intended category, then largest session category frequency, chronological ties; greedy A-optimal expected session variance reduction from train-only latent0.5 covariance/populationnoise. Coverage/A-optimal use distinct videos.',
        'criterion': 'Fixed whole-unlabeled-session category weights W=X.T@X/n; score_j=(C@x_j).T@W@(C@x_j)/(noise+x_j.T@C@x_j); C updated by the Gaussian rank-one posterior formula. This is a variance proxy, not a guaranteed MAE optimum.',
        'query_rule': 'Same queries for every policy/head: remove union of all policies calibration-video identities, canonical basename/casefold matching; never drop participants according to errors.',
        'information': 'Each policy sees ONLY its own ten arousal ratings. All remaining held-ID outcomes and post-task reports are inaccessible during prediction. Selector receives intended category/video only; video identity used for exclusions, never a predictive feature.',
        'models': 'All41 existing calibrated context/pre-stimulus heads, unchanged; selected trials moved first for existing posterior contract, predictions restored by original trial keys.',
        'training': 'Only other development IDs in this cohort; every held-ID video excluded before prior/semantic fitting. C2closed32 and C4reserved15 prohibited.',
        'reference': 'Strongest matched chronological OR category-coverage head; separate descriptive contrasts also compare each head against its chronological counterpart.',
        'fresh_gate': {'minimum_absolute_gain': .01, 'minimum_fraction_improved_ids': .6, 'descriptive_ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Offline batch allocation uses metadata from the full session, unlike first10 chronological information. Common-query subset is smaller than original benchmark. Cross-cohort human overlap unknown; no re-identification.',
        'references': ['https://authors.library.caltech.edu/records/efefp-2j353', 'https://arxiv.org/abs/1408.6323']}
    (out / 'study_plan.json').write_text(json.dumps(config, indent=2))
    frame = load(pool)
    allocations = {}
    for pid in sorted(frame.participant_id.unique()):
        assert hashes(pool) == LOADED_HASHES[pool]
        train, valid = fold(frame, pid)
        _, _, allocations[pid] = allocate(train, valid)
    config.update(development_ids=frame.participant_id.nunique(), development_trials=len(frame),
        common_queries=sum(record['query_rows'] for record in allocations.values()),
        minimum_queries_per_id=min(record['query_rows'] for record in allocations.values()))
    (out / 'allocations.json').write_text(json.dumps({'config': config, 'folds': allocations}, indent=2))
    print(json.dumps({key: config[key] for key in ['pool', 'development_ids', 'development_trials', 'common_queries', 'minimum_queries_per_id']}, indent=2), flush=True)


def evaluate(pool, blind=False):
    out = BASE / pool
    manifest = json.loads((out / 'allocations.json').read_text())
    assert manifest['config']['source_hashes'] == hashes(pool) == LOADED_HASHES[pool]
    assert manifest['config']['environment'] == environment()
    frame = load(pool)
    people = sorted(frame.participant_id.unique())
    rows, records = [], []
    for pid in people:
        assert hashes(pool) == LOADED_HASHES[pool]
        train, valid = fold(frame, pid)
        chosen, query, allocation_record = allocate(train, valid)
        assert allocation_record == manifest['folds'][pid]
        for strategy, indices in chosen.items():
            ordered, positions = policy.ordered(valid, indices)
            result = c4.predict(train, ordered)['ten_ratings']
            assert len(result) == 41
            if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
                hidden = ordered.copy()
                hidden.loc[10:, 'rating_arousal'] = np.nan
                for name in ['rating_valence', 'rating_dominance', 'final_emotion_label', 'flagged_outliers']:
                    hidden[name] = 'hidden unallocated post-task report'
                alternate = c4.predict(train, hidden)['ten_ratings']
                for name in result:
                    np.testing.assert_array_equal(result[name], alternate[name])
                poisoned = valid.copy()
                poisoned.rating_arousal = np.nan
                other = policy.select(poisoned, hierarchy.fit_prior(train, 'latent_0.5'))
                for name in chosen:
                    np.testing.assert_array_equal(chosen[name], other[name])
            predicted_positions = positions[10:][hierarchy.style.query_mask(ordered, 10)]
            lookup = {int(position): i for i, position in enumerate(predicted_positions)}
            assert set(query).issubset(lookup)
            take = [lookup[int(position)] for position in query]
            table = valid.iloc[query]
            for head, values in result.items():
                pred = values[take]
                assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                name = f'{strategy}__{head}'
                rows.append({'participant_id': pid, 'setting': 'offline10_common', 'policy': strategy, 'head': head,
                    'model': name, 'mae': float(abs(table.rating_arousal.to_numpy() - pred).mean()),
                    'train_rows': len(train), 'query_rows': len(query)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'policy': strategy, 'head': head, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Offline calibration policy', pool, 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(records)


def development(pool):
    out = BASE / pool
    scores, predictions = evaluate(pool)
    scores.to_csv(out / 'development_cv.csv', index=False)
    predictions.to_csv(out / 'development_predictions.csv', index=False)
    config = {'source_hashes': hashes(pool), 'environment': environment(), 'allocation_sha256': sha(out / 'allocations.json')}
    (out / 'development_config.json').write_text(json.dumps(config, indent=2))
    summary = scores.groupby(['policy', 'model'], as_index=False).mae.mean()
    summary.to_csv(out / 'development_summary.csv', index=False)
    print(summary.sort_values('mae').groupby('policy').head(3).to_string(index=False), flush=True)


def audit(pool):
    out = BASE / pool
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes(pool) and config['environment'] == environment()
    assert config['allocation_sha256'] == sha(out / 'allocations.json')
    scores, predictions = evaluate(pool, blind=True)
    saved = pd.read_csv(out / 'development_predictions.csv')
    keys = ['participant_id', 'model', 'start_marker']
    joined = predictions.merge(saved, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(joined) == len(saved) == len(predictions)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(joined[field + '_new'], joined[field + '_old'], rtol=0, atol=1e-10)
    old_scores = pd.read_csv(out / 'development_cv.csv')
    joined = scores.merge(old_scores, on=keys[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(joined) == len(scores) == len(old_scores)
    for field in ['mae', 'query_rows', 'train_rows']:
        np.testing.assert_allclose(joined[field + '_new'], joined[field + '_old'], rtol=0, atol=1e-10)
    previous = pd.read_csv(SOURCES[pool].OUT / 'development_predictions.csv')
    chrono = predictions.loc[predictions.policy.eq('chronological')].copy()
    chrono['model'] = chrono['head']
    joined = chrono.merge(previous.loc[previous.setting.eq('ten_ratings')], on=keys, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(joined) == len(chrono)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(joined[field + '_new'], joined[field + '_old'], rtol=0, atol=1e-10)
    control = lambda name: not name.startswith('a_optimal__')
    paired = comparisons(scores, 'setting', control)
    paired.to_csv(out / 'paired_comparisons.csv', index=False)
    best = paired.loc[~paired.model.map(control)].sort_values('model_mae').iloc[0]
    choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
        fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
        large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False,
        scope='Separate offline allocation regime, not unchanged chronological task; development selection only')
    (out / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    contrasts = []
    wide = scores.pivot(index='participant_id', columns='model', values='mae')
    boot = np.random.default_rng(523).integers(0, len(wide), size=(10000, len(wide)))
    for name in wide:
        if name.startswith('chronological__'):
            continue
        reference = 'chronological__' + name.split('__', 1)[1]
        delta = (wide[reference] - wide[name]).to_numpy()
        low, high = np.quantile(delta[boot].mean(axis=1), [.025, .975])
        contrasts.append({'model': name, 'reference': reference, 'model_mae': wide[name].mean(),
            'reference_mae': wide[reference].mean(), 'gain': delta.mean(), 'relative_gain': delta.mean() / wide[reference].mean(),
            'ci_low': low, 'ci_high': high, 'improved_ids': int((delta > 1e-12).sum())})
    pd.DataFrame(contrasts).to_csv(out / 'same_head_policy_contrasts.csv', index=False)
    manifest = json.loads((out / 'allocations.json').read_text())
    verification = {'passed': True, 'pool': pool, 'development_ids': len(manifest['folds']),
        'common_queries': manifest['config']['common_queries'], 'scores_replayed': len(scores),
        'predictions_replayed': len(saved), 'original_chronological_predictions_unchanged_on_common_subset': len(chrono),
        'source_hashes_unchanged': hashes(pool) == config['source_hashes'], 'allocation_sha256': sha(out / 'allocations.json'),
        'closed_or_reserved_ids_used': False, 'scope': choice['scope']}
    assert verification['source_hashes_unchanged']
    (out / 'verification.json').write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2), flush=True)
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', choices=list(SOURCES), required=True)
    parser.add_argument('--stage', choices=['allocation', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'allocation': allocation, 'development': development, 'audit': audit}[args.stage](args.pool)
