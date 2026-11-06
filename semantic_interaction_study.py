"""Development-only semantic interactions, fitted separately within each cohort."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from threadpoolctl import threadpool_limits
from absolute_loss import ZeroTieAbsoluteError
import cohort4_prestimulus_study as source
import cohort2_prestimulus_study as cohort2
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
POOLS = {'cohort2': cohort2, 'cohort4': source}
FIELDS = list(source.FIELDS.values())
PAIRS = [('pre_theme', 'pre_expected'), ('pre_default', 'pre_expected'), ('pre_theme', 'pre_source')]


def hashes():
    return {**source.hashes(), **cohort2.hashes(), **{name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ['semantic_interaction_study.py', 'absolute_loss.py']}}


LOADED_HASHES = hashes()


def load_data(pool):
    frame, plan = POOLS[pool].load_data()
    registry = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    forbidden = set(registry['cohort2_closed_confirmation_ids']) | set(registry['cohort4_reserved_ids'])
    assert set(frame.participant_id).isdisjoint(forbidden)
    assert set(frame.participant_id) == set(plan['development_ids'])
    assert frame.cohort.eq(2 if pool == 'cohort2' else 4).all()
    return frame, plan


def pair_frame(frame):
    values = frame[FIELDS].fillna('__missing__').astype(str).copy()
    for a, b in PAIRS:
        values[a + '__' + b] = values[a] + '|' + values[b]
    return values


def adjustments(train, valid):
    residual = train.rating_arousal.to_numpy() - source.context.median_prior(train, train, 'intended_emotion')
    state = residual - pd.Series(residual, index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    ridge_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    x_pair = ridge_encoder.fit_transform(pair_frame(train))
    z_pair = ridge_encoder.transform(pair_frame(valid))
    tree_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan)
    x_tree = tree_encoder.fit_transform(train[FIELDS].fillna('__missing__').astype(str))
    z_tree = tree_encoder.transform(valid[FIELDS].fillna('__missing__').astype(str))
    assert all(len(c) <= 255 for c in tree_encoder.categories_)
    observed = valid[FIELDS].notna().any(axis=1).to_numpy()
    available = {'pair': observed & np.any(z_pair != 0, axis=1), 'tree': observed & np.isfinite(z_tree).any(axis=1)}
    result, availability = {}, {}
    for kind, x, z in [('pair', x_pair, z_pair), ('tree', x_tree, z_tree)]:
        for target_name, target in [('state', state), ('response', residual)]:
            model = Ridge(alpha=20, fit_intercept=False) if kind == 'pair' else HistGradientBoostingRegressor(
                loss=ZeroTieAbsoluteError(sample_weight=weights), learning_rate=.05, max_iter=150, max_leaf_nodes=7, max_bins=255,
                min_samples_leaf=40, l2_regularization=10, categorical_features=[True] * len(FIELDS),
                early_stopping=False, random_state=20261109)
            model.fit(x, target, sample_weight=weights)
            pred = model.predict(z)
            pred[~available[kind]] = 0
            key = kind + '_' + target_name
            result[key] = pred
            availability[key] = available[kind]
    return result, availability


def predict(train, valid):
    result = source.predict(train, valid)
    hierarchy = source.context.distribution.previous.hierarchy
    base = source.context.median_prior(train, valid, 'intended_emotion')
    known = valid.rating_arousal.iloc[:10].to_numpy()
    mask = hierarchy.style.query_mask(valid, 10)
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    deltas, availability = adjustments(train, valid)
    for name, delta in deltas.items():
        present = availability[name][10:][mask]
        for blend in [.25, 1.]:
            key = f'{name}_b{blend:g}'
            p = base + blend * delta
            result['zero'][key] = np.clip(p, 1, 9)
            half = np.clip(p[10:] + .5 * np.median(known - p[:10]), 1, 9)[mask]
            h = np.clip(p[10:] + hierarchy.conditional_adjustment(prior, valid, known - p[:10], True), 1, 9)[mask]
            half[~present] = result['ten_ratings']['offset_0.5'][~present]
            h[~present] = result['ten_ratings']['hierarchical_style'][~present]
            result['ten_ratings'][key + '_half_offset'] = half
            result['ten_ratings'][key + '_hierarchical'] = h
    return result


def output(pool):
    return ROOT / 'out/semantic_interactions' / pool


def evaluate(pool, blind=False):
    frame, plan = load_data(pool)
    people = sorted(plan['development_ids'])
    rows, records = [], []
    for pid in people:
        assert hashes() == LOADED_HASHES
        valid = source.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = source.context.strict_training(frame, valid)
        assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
        query = valid.iloc[10:].loc[source.context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        predictions = predict(train, valid)
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            hidden = valid.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            alternate = predict(train, hidden)
            for setting in predictions:
                for name in predictions[setting]:
                    np.testing.assert_array_equal(predictions[setting][name], alternate[setting][name])
            hidden.rating_arousal = 10 - valid.rating_arousal.to_numpy()
            alternate = predict(train, hidden)
            for name in predictions['zero']:
                np.testing.assert_array_equal(predictions['zero'][name], alternate['zero'][name])
        for setting, models in predictions.items():
            table = valid if setting == 'zero' else query
            for name, pred in models.items():
                assert len(pred) == len(table) and np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                rows.append({'participant_id': pid, 'setting': setting, 'model': name,
                    'mae': float(np.mean(abs(table.rating_arousal.to_numpy() - pred))), 'train_rows': len(train), 'query_rows': len(table)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Semantic interactions', pool, 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(records), len(frame)


def development(pool):
    out = output(pool)
    out.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'pool': pool,
        'environment': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'pandas', 'scikit-learn']},
        'hypothesis': 'Additive semantic effects omit theme×expected emotion, default×expected emotion and theme×assignment-source interactions',
        'models': 'Ridge20 with four original categorical fields and three explicit pairs; native categorical absolute-error HGB150/7leaves/min40/l2=10/max_bins255; participant balancing; state/response residuals',
        'tree_loss': 'Same weighted L1 objective and median line search; valid zero subgradient at exact target/prediction ties to avoid median-initialization stalling. Private sklearn BaseLoss API, verified on pinned1.9.1.',
        'calibration': 'Same ten chronological arousal labels, quarter/full residual blends, half-offset/hierarchical calibration; all55 previous additive/context heads retained as controls',
        'data_guard': 'Development only, each cohort fitted separately; closed C2confirmation IDs and C4reserved IDs forbidden by registry',
        'scope': 'Complete original query benchmark, strict held-ID/every-held-video exclusions; pre-stimulus content context, not physiological decoding or unseen-theme confirmation',
        'unknown_categories': 'Train-only encoding; unknown pairs→zero and unknown treecategories→missing; completely unavailable/unknown context gives exact corresponding prior fallback',
        'fresh_test_opened': False, 'fresh_gate': {'minimum_absolute_gain': .01, 'minimum_fraction_improved_ids': .6, 'require_descriptive_ci_above_zero': True},
        'large_gain_target_relative': .2}
    (out / 'study_plan.json').write_text(json.dumps(config, indent=2))
    scores, predictions, count = evaluate(pool)
    config['development_trials'] = count
    scores.to_csv(out / 'development_cv.csv', index=False)
    predictions.to_csv(out / 'development_predictions.csv', index=False)
    summary = scores.groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(out / 'development_summary.csv', index=False)
    (out / 'development_config.json').write_text(json.dumps(config, indent=2))
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(7).to_string(index=False), flush=True)


def audit(pool):
    out = output(pool)
    config = json.loads((out / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes()
    assert config['environment'] == {name: importlib.metadata.version(name) for name in config['environment']}
    scores, replay, count = evaluate(pool, blind=True)
    saved = pd.read_csv(out / 'development_predictions.csv')
    saved_scores = pd.read_csv(out / 'development_cv.csv')
    keys = ['participant_id', 'setting', 'model', 'start_marker']
    m = replay.merge(saved, on=keys, validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(m) == len(replay) == len(saved)
    np.testing.assert_allclose(m.target_replay, m.target_saved, rtol=0, atol=1e-10)
    np.testing.assert_allclose(m.prediction_replay, m.prediction_saved, rtol=0, atol=1e-10)
    m = scores.merge(saved_scores, on=keys[:-1], validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(m) == len(scores) == len(saved_scores)
    for field in ['mae', 'train_rows', 'query_rows']:
        np.testing.assert_allclose(m[field + '_replay'], m[field + '_saved'], rtol=0, atol=1e-10)
    previous = pd.read_csv(POOLS[pool].OUT / 'development_cv.csv')
    previous_config = json.loads((POOLS[pool].OUT / 'development_config.json').read_text())
    previous_verification = json.loads((POOLS[pool].OUT / 'verification.json').read_text())
    assert previous_config['source_hashes'] == POOLS[pool].hashes() and previous_verification['passed']
    old = scores.merge(previous, on=keys[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(old) == len(previous)
    for field in ['mae', 'train_rows', 'query_rows']:
        np.testing.assert_allclose(old[field + '_new'], old[field + '_old'], rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not name.startswith(('pair_', 'tree_')))
    paired.to_csv(out / 'paired_comparisons.csv', index=False)
    selected = paired.loc[paired.setting.eq('ten_ratings') & paired.model.str.startswith(('pair_', 'tree_'))].sort_values('model_mae').iloc[0]
    choice = {name: selected[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(selected.improved_ids), ids=int(selected.ids),
        fresh_gate_passed=bool(selected.gain >= .01 and selected.improved_ids / selected.ids >= .6 and selected.ci_low > 0),
        large_gain_target_reached_on_development=bool(selected.relative_gain >= .2), fresh_test_opened=False)
    (out / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    result = {'passed': True, 'pool': pool, 'development_ids': scores.participant_id.nunique(), 'development_trials': count,
        'scores_replayed': len(scores), 'predictions_replayed': len(replay), 'previous_control_scores_unchanged': len(old),
        'closed_or_reserved_ids_used': False, 'source_hashes_unchanged': hashes() == config['source_hashes'],
        'scope': 'Development-selected descriptive comparison, no independent/physiological gain claim'}
    assert result['source_hashes_unchanged']
    (out / 'verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', choices=list(POOLS), required=True)
    parser.add_argument('--stage', choices=['development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'development': development, 'audit': audit}[args.stage](args.pool)
