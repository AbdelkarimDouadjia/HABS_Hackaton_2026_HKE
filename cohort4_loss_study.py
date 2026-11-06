"""Isolate the zero-at-tie L1 subgradient on unchanged, timing-safe physiology."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from absolute_loss import ZeroTieAbsoluteError
import cohort4_duration_data as data
import cohort4_duration_study as previous
import cohort4_signal_study as fixed
import cohort4_prestimulus_study as context
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/absolute_loss'


class CountedLoss(ZeroTieAbsoluteError):
    def gradient_hessian(self, y_true, raw_prediction, **kwargs):
        self.tie_count = getattr(self, 'tie_count', 0) + int(np.count_nonzero(np.asarray(y_true).reshape(-1) == np.asarray(raw_prediction).reshape(-1)))
        self.gradient_rows = getattr(self, 'gradient_rows', 0) + np.asarray(y_true).size
        return super().gradient_hessian(y_true, raw_prediction, **kwargs)


def hashes():
    return {**data.hashes(), **context.hashes(), **fixed.hashes(), **{name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ['cohort4_loss_study.py', 'absolute_loss.py']}}


LOADED_HASHES = hashes()


def load_data():
    frame, verified, _ = data.load_data()
    semantic, plan = context.load_data()
    keys = ['participant_id', 'day', 'start_marker']
    joined = frame.merge(semantic[keys + ['rating_arousal', 'video'] + list(context.FIELDS.values())], on=keys,
        validate='one_to_one', suffixes=('', '_check'))
    assert len(joined) == len(frame) == len(semantic) == 1427
    np.testing.assert_array_equal(joined.rating_arousal, joined.rating_arousal_check)
    np.testing.assert_array_equal(joined.video, joined.video_check)
    registry = json.loads((ROOT / 'out/research_holdouts.json').read_text())
    assert set(joined.participant_id).isdisjoint(registry['cohort2_closed_confirmation_ids'] + registry['cohort4_reserved_ids'])
    return joined.drop(columns=['rating_arousal_check', 'video_check']), verified, plan


def adjustments(train, valid):
    residual = train.rating_arousal.to_numpy() - context.context.median_prior(train, train, 'intended_emotion')
    target = residual - pd.Series(residual, index=train.index).groupby(train.participant_id).transform('median').to_numpy()
    result, availability, diagnostics = {}, {}, []
    for group, columns in fixed.GROUPS.items():
        x = train[columns].to_numpy(dtype=float)
        z = valid[columns].to_numpy(dtype=float)
        if group == 'metadata':
            a, b = np.ones(len(train), dtype=bool), np.ones(len(valid), dtype=bool)
        else:
            signal = [c for c in columns if c not in fixed.QUALITY]
            a = np.isfinite(train[signal].to_numpy()).any(axis=1)
            b = np.isfinite(valid[signal].to_numpy()).any(axis=1)
            x = fixed.normalize(x, train.participant_id.to_numpy())
            z = fixed.normalize(z, valid.participant_id.to_numpy())
        name = 'tie_' + group + '_hgb'
        availability[name] = b
        if a.sum() < 30 or train.loc[a, 'participant_id'].nunique() < 3:
            result[name] = np.zeros(len(valid))
            continue
        weights = 1 / train.loc[a, 'participant_id'].map(train.loc[a, 'participant_id'].value_counts()).to_numpy()
        weights /= weights.mean()
        estimator = HistGradientBoostingRegressor(loss=CountedLoss(sample_weight=weights), learning_rate=.05,
            max_iter=150, max_leaf_nodes=7, max_bins=32, min_samples_leaf=40, l2_regularization=10,
            early_stopping=False, random_state=20261109)
        model = fixed.make_pipeline(fixed.SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True, add_indicator=True),
            fixed.StandardScaler(), estimator)
        model.fit(x[a], target[a], histgradientboostingregressor__sample_weight=weights)
        pred = model.predict(z)
        pred[~b] = 0
        result[name] = pred
        loss = model[-1]._loss
        diagnostics.append({'group': group, 'usable_train_rows': int(a.sum()), 'tie_count': loss.tie_count,
            'gradient_rows': loss.gradient_rows, 'tie_fraction': loss.tie_count / loss.gradient_rows})
    return result, availability, diagnostics


def predict(train, valid):
    result = fixed.predict(train, valid)
    for setting, models in context.predict(train, valid).items():
        for name, pred in models.items():
            if name in result[setting]:
                np.testing.assert_array_equal(pred, result[setting][name])
            result[setting][name] = pred
    hierarchy = context.context.distribution.previous.hierarchy
    base = context.context.median_prior(train, valid, 'intended_emotion')
    known = valid.rating_arousal.iloc[:10].to_numpy()
    mask = hierarchy.style.query_mask(valid, 10)
    prior = hierarchy.fit_prior(train, 'latent_0.5')
    deltas, availability, diagnostics = adjustments(train, valid)
    for name, delta in deltas.items():
        present = availability[name][10:][mask]
        for blend in [.25, 1.]:
            key = f'{name}_b{blend:g}'
            p = base + blend * delta
            result['zero'][key] = np.clip(p, 1, 9)
            half = np.clip(p[10:] + .5 * np.median(known - p[:10]), 1, 9)[mask]
            h = np.clip(p[10:] + hierarchy.conditional_adjustment(prior, valid, known - p[:10], True), 1, 9)[mask]
            if not name.startswith('tie_metadata_'):
                half[~present] = result['ten_ratings']['offset_0.5'][~present]
                h[~present] = result['ten_ratings']['hierarchical_style'][~present]
            result['ten_ratings'][key + '_half_offset'] = half
            result['ten_ratings'][key + '_hierarchical'] = h
    return result, diagnostics


def evaluate(blind=False):
    frame, _, plan = load_data()
    rows, records, diagnostics = [], [], []
    people = sorted(plan['development_ids'])
    for pid in people:
        assert hashes() == LOADED_HASHES
        valid = context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
        train = context.context.strict_training(frame, valid)
        assert set(train.participant_id).isdisjoint(valid.participant_id) and set(train.video).isdisjoint(valid.video)
        query = valid.iloc[10:].loc[context.context.distribution.previous.hierarchy.style.query_mask(valid, 10)]
        predictions, stats = predict(train, valid)
        diagnostics.extend({'participant_id': pid, **row} for row in stats)
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            hidden = valid.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            alternate, _ = predict(train, hidden)
            for setting in predictions:
                for name in predictions[setting]:
                    np.testing.assert_array_equal(predictions[setting][name], alternate[setting][name])
        for setting, models in predictions.items():
            table = valid if setting == 'zero' else query
            for name, pred in models.items():
                assert len(pred) == len(table) and np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                rows.append({'participant_id': pid, 'setting': setting, 'model': name,
                    'mae': float(np.mean(abs(table.rating_arousal.to_numpy() - pred))), 'train_rows': len(train), 'query_rows': len(table)})
                for (_, trial), value in zip(table.iterrows(), pred):
                    records.append({'participant_id': pid, 'setting': setting, 'model': name,
                        'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        print('Physiology loss ablation', 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(rows), pd.DataFrame(records), pd.DataFrame(diagnostics)


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'pandas', 'scikit-learn']},
        'scope': 'Cohort4 development32 only; unchanged1427 complete primary rows/1106querytrials and safe duration-aware139features; closed/reserved IDs forbidden',
        'intervention': 'Only HGB L1 subgradient at exact fits changes from-1 to0. Same objective, line search, sample weights, target centering, features, alignment, imputation/scaling,150iterations/7leaves/min40/l2=10/bins32 and calibration.',
        'controls': 'Every old scalar model plus verified additive pre-stimulus/context models. Corrected metadata-only trees count as controls, not physiological candidates.',
        'diagnostic': 'Count exact gradient ties for every fitted corrected tree; pair each corrected head with its unchanged original counterpart.',
        'fresh_test_opened': False, 'large_gain_target_relative': .2}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    scores, predictions, stats = evaluate()
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    stats.to_csv(OUT / 'gradient_ties.csv', index=False)
    summary = scores.groupby(['setting', 'model'], as_index=False).mae.mean()
    summary.to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))
    print(summary.sort_values(['setting', 'mae']).groupby('setting').head(7).to_string(index=False), flush=True)


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes()
    assert config['environment'] == {name: importlib.metadata.version(name) for name in config['environment']}
    scores, replay, stats = evaluate(blind=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    saved_scores = pd.read_csv(OUT / 'development_cv.csv')
    keys = ['participant_id', 'setting', 'model']
    m = replay.merge(saved, on=keys + ['start_marker'], validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(m) == len(replay) == len(saved)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(m[field + '_replay'], m[field + '_saved'], rtol=0, atol=1e-10)
    m = scores.merge(saved_scores, on=keys, validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(m) == len(scores) == len(saved_scores)
    for field in ['mae', 'query_rows', 'train_rows']:
        np.testing.assert_allclose(m[field + '_replay'], m[field + '_saved'], rtol=0, atol=1e-10)
    saved_stats = pd.read_csv(OUT / 'gradient_ties.csv')
    m = stats.merge(saved_stats, on=['participant_id', 'group'], validate='one_to_one', suffixes=('_replay', '_saved'))
    assert len(m) == len(stats) == len(saved_stats)
    for field in ['usable_train_rows', 'tie_count', 'gradient_rows', 'tie_fraction']:
        np.testing.assert_allclose(m[field + '_replay'], m[field + '_saved'], rtol=0, atol=1e-12)
    for study in [previous, context]:
        stamp = json.loads((study.OUT / 'development_config.json').read_text())
        assert stamp['source_hashes'] == study.hashes() and json.loads((study.OUT / 'verification.json').read_text())['passed']
        old = pd.read_csv(study.OUT / 'development_cv.csv')
        m = scores.merge(old, on=keys, validate='one_to_one', suffixes=('_new', '_old'))
        assert len(m) == len(old)
        for field in ['mae', 'query_rows', 'train_rows']:
            np.testing.assert_allclose(m[field + '_new'], m[field + '_old'], rtol=0, atol=1e-10)
    controls = lambda name: not name.startswith('tie_') or name.startswith('tie_metadata_')
    paired = comparisons(scores, 'setting', controls)
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    contrasts = []
    for setting, group in scores.groupby('setting'):
        wide = group.pivot(index='participant_id', columns='model', values='mae')
        boot = np.random.default_rng(20261112).integers(0, len(wide), size=(10000, len(wide)))
        for name in wide:
            if not name.startswith('tie_'):
                continue
            delta = (wide[name.removeprefix('tie_')] - wide[name]).to_numpy()
            lo, hi = np.quantile(delta[boot].mean(axis=1), [.025, .975])
            contrasts.append({'setting': setting, 'model': name, 'unchanged_model': name.removeprefix('tie_'),
                'gain': delta.mean(), 'ci_low': lo, 'ci_high': hi, 'improved_ids': int((delta > 1e-12).sum())})
    pd.DataFrame(contrasts).to_csv(OUT / 'loss_contrasts.csv', index=False)
    selected = paired.loc[paired.setting.eq('ten_ratings') & ~paired.model.map(controls)].sort_values('model_mae').iloc[0]
    choice = {name: selected[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
    choice.update(improved_ids=int(selected.improved_ids), ids=int(selected.ids),
        fresh_gate_passed=bool(selected.gain >= .01 and selected.improved_ids / selected.ids >= .6 and selected.ci_low > 0),
        large_gain_target_reached_on_development=bool(selected.relative_gain >= .2), fresh_test_opened=False)
    (OUT / 'development_selection.json').write_text(json.dumps(choice, indent=2))
    result = {'passed': True, 'development_ids': 32, 'development_trials': 1427, 'scores_replayed': len(scores), 'predictions_replayed': len(replay),
        'source_hashes_unchanged': hashes() == config['source_hashes'], 'old_controls_unchanged': True,
        'median_tie_fraction': float(stats.tie_fraction.median()), 'scope': 'Development loss ablation only; no independent or large-gain claim'}
    assert result['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    print(json.dumps(choice, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'development': development, 'audit': audit}[args.stage]()
