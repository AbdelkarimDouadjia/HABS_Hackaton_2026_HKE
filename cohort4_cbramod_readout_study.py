"""Development-only CBraMod readouts against all verified C4 controls."""
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cbramod_readout as model
import cohort4_crossed_response_study as crossed
import cohort4_adaptive_acquisition_study as adaptive
import conditional_physiology as scalar
from report_continued_studies import comparisons

ROOT = crossed.ROOT
OUT = ROOT / 'out/cohort4/cbramod/readout'
FEATURES = ROOT / 'out/cohort4/cbramod/features'
FULL, SHARED, KEYS, CORE = crossed.FULL, crossed.SHARED, crossed.KEYS, crossed.CORE
PREFIX = 'cbramod_readout__'
QUALITY = [c for c in scalar.QUALITY if c not in scalar.scalar.data.TIMING + ['used_duration_s']]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    files = ['cbramod_readout.py', 'cohort4_cbramod_readout_study.py',
        'test_cbramod_readout.py', 'verify_cbramod_readout_results.py',
        'cbramod_protocol_v2.json', 'out/cohort4/cbramod/trial_manifest.csv',
        'out/cohort4/cbramod/feature_verification.json', 'out/research_holdouts_v5.json',
        'out/cohort4/signals_fixed10/development_features.csv',
        'out/cohort4/signals_fixed10/development_config.json',
        'out/cohort4/signals_fixed10/verification.json']
    for directory in [crossed.OUT, adaptive.OUT]:
        files += [str((directory / n).relative_to(ROOT)) for n in
            ['development_predictions.csv', 'development_config.json', 'verification.json', 'independent_verification.json']]
    for path in sorted(FEATURES.glob('*')):
        if path.suffix in ['.json', '.npz']:
            files.append(str(path.relative_to(ROOT)))
    return {**crossed.hashes(), **adaptive.hashes(), **scalar.hashes(),
        **{name: sha(ROOT / name) for name in files}}


def controls():
    pieces = []
    for study, setting in [(crossed, FULL), (adaptive, SHARED)]:
        assert json.loads((study.OUT / 'development_config.json').read_text())['source_hashes'] == study.hashes()
        for name in ['verification.json', 'independent_verification.json']:
            assert json.loads((study.OUT / name).read_text())['passed']
        table = pd.read_csv(study.OUT / 'development_predictions.csv')
        pieces.append(table.loc[table.setting.eq(setting), CORE])
    result = pd.concat(pieces, ignore_index=True)
    assert len(result) == 875596 and not result.duplicated(KEYS).any()
    assert result.loc[result.setting.eq(FULL), 'model'].nunique() == 413
    assert result.loc[result.setting.eq(SHARED), 'model'].nunique() == 498
    return result


def load():
    frame, manifest, transfer = crossed.load()
    frame = frame.reset_index(drop=True)
    frame['feature_row'] = np.arange(len(frame))
    registry = json.loads((ROOT / 'out/research_holdouts_v5.json').read_text())
    assert set(frame.participant_id) == set(registry['cohort4_allowed_development_ids'])
    forbidden = set(registry['additional_unscored_candidate_ids'])
    for key, value in registry.items():
        if 'closed' in key and key.endswith('_ids'):
            forbidden.update(value)
    assert set(frame.participant_id).isdisjoint(forbidden)
    fixed = scalar.scalar
    assert json.loads((fixed.OUT / 'development_config.json').read_text())['source_hashes'] == fixed.hashes()
    assert json.loads((fixed.OUT / 'verification.json').read_text())['passed']
    physical = pd.read_csv(fixed.OUT / 'development_features.csv')
    cols = list(dict.fromkeys(QUALITY + scalar.PHYSICAL))
    joined = frame.merge(physical[['participant_id', 'start_marker', 'rating_arousal', 'fixed10_safe'] + cols],
        on=['participant_id', 'start_marker'], validate='one_to_one', suffixes=('', '_scalar'))
    np.testing.assert_array_equal(joined.rating_arousal, joined.rating_arousal_scalar)
    frame = joined.sort_values('feature_row').drop(columns='rating_arousal_scalar').reset_index(drop=True)
    protocol = json.loads((ROOT / 'cbramod_protocol_v2.json').read_text())
    audit = json.loads((ROOT / 'out/cohort4/cbramod/feature_verification.json').read_text())
    assert audit['passed'] and not audit['performance_scored'] and audit['outcome_columns_read'] == []
    assert audit['protocol_sha256'] == sha(ROOT / 'cbramod_protocol_v2.json')
    assert set(protocol['development_ids']) == set(frame.participant_id)
    features, quality = np.full((len(frame), 2400), np.nan), np.zeros(len(frame))
    for pid in sorted(frame.participant_id.unique()):
        person = frame.loc[frame.participant_id.eq(pid)]
        path = FEATURES / (pid + '.npz')
        stamp = json.loads(path.with_suffix('.json').read_text())
        assert stamp['protocol_sha256'] == audit['protocol_sha256']
        assert stamp['cache_sha256'] == sha(path)
        with np.load(path, allow_pickle=False) as cache:
            table = pd.DataFrame({'start_marker': cache['marker'], 'video_cache': cache['video'],
                'onset_cache': cache['start_s'], 'cache_row': np.arange(len(cache['marker']))})
            key = person.merge(table, on='start_marker', validate='one_to_one')
            assert len(key) == len(person) and key.video.eq(key.video_cache).all()
            np.testing.assert_allclose(key.start_s, key.onset_cache, rtol=0, atol=1e-8)
            ix = key.feature_row.to_numpy(dtype=int)
            take = key.cache_row.to_numpy(dtype=int)
            features[ix], quality[ix] = cache['features'][take], cache['quality'][take]
    assert np.isfinite(features).all(axis=1).sum() == 1419
    assert np.isnan(features).all(axis=1).sum() == 8
    features, quality = model.guard_windows(features, quality, frame.fixed10_safe.to_numpy())
    assert np.isfinite(features).all(axis=1).sum() == 1265
    values = frame[scalar.PHYSICAL].to_numpy(dtype=float)
    q = frame[QUALITY].to_numpy(dtype=float)
    arrays = {'regional': features, 'global': features[:, :600], 'scalar': values,
        'quality': np.c_[q, ~np.isfinite(q), ~np.isfinite(values), quality, ~np.isfinite(features).all(axis=1)]}
    return frame, arrays, manifest, transfer


def evaluate(blind=False, pilot=False):
    frozen = hashes()
    frame, arrays, manifest, transfer = load()
    records, diagnostics = [], {}
    people = sorted(frame.participant_id.unique())
    for pid in people[:1] if pilot else people:
        assert hashes() == frozen
        tick = time.monotonic()
        train, valid = crossed.previous.old.fold(frame, pid)
        allocation = manifest[pid]
        assert model.key_sha(train) == allocation['training_keys_sha256']
        hidden = valid.drop(columns='rating_arousal')
        bank, diagnostic = model.fit_bank(train, hidden, arrays)
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            poison = valid.copy()
            poison.rating_arousal = 'unread outcome'
            alternate, _ = model.fit_means(train, poison, arrays)
            for name in model.MEANS:
                np.testing.assert_array_equal(bank[name]['raw'], alternate[name])
        lookup = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        common = np.asarray([lookup[int(marker)] for marker in allocation['query_markers']])
        full = np.arange(10, len(valid))[model.personal.old.hierarchy.style.query_mask(valid, 10)]
        assert len(full) > 0 and len(common) > 0
        diagnostic.update(allocation=allocation, selected_markers={})
        for strategy in ['chronological', 'mse']:
            markers = transfer[pid]['selected_markers'][strategy]
            selected = np.asarray([lookup[int(marker)] for marker in markers])
            assert len(selected) == len(set(selected)) == 10
            assert set(model.video_keys(valid.video.iloc[selected])).isdisjoint(model.video_keys(valid.video.iloc[common]))
            ordered, positions = crossed.previous.old.policy.ordered(valid, selected)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = model.predictions(hidden, positions, bank)
            if check_blind:
                alternate = model.predictions(ordered, positions, bank)
                for name in result:
                    np.testing.assert_array_equal(result[name], alternate[name])
            diagnostic['selected_markers'][strategy] = markers
            query_lookup = {int(position): i for i, position in enumerate(positions[10:])}
            regimes = [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else [])
            for setting, query in regimes:
                take = [query_lookup[int(position)] for position in query]
                for head, prediction in result.items():
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), prediction[take]):
                        records.append({'participant_id': pid, 'setting': setting, 'model': PREFIX + strategy + '__' + head,
                            'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        diagnostics[pid] = diagnostic
        print('CBraMod', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == 89216
    return result, diagnostics


def candidate(name):
    return name.startswith(PREFIX) and any('__' + group + '_' in name for group in ['global', 'regional'])


def preflight():
    result, diagnostics = evaluate(blind=True, pilot=True)
    controls()
    assert len(diagnostics) == 1 and result.model.nunique() == 64
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'all32_heads_each_allocation': True, 'hidden_outcome_columns_not_required': True,
        'real_raw_and_calibration_outcome_blinds': True, 'predictive_error_statistics_computed': False}, indent=2))


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    assert json.loads((OUT / 'preflight.json').read_text())['source_hashes'] == hashes()
    path = OUT / 'study_plan.json'
    if path.exists():
        raise FileExistsError('The readout plan is immutable')
    config = {'source_hashes': hashes(), 'environment': crossed.previous.old.environment(),
        'hypothesis': 'Frozen CBraMod EEG representations may improve full arousal means when personal category/noise priors are matched to each full mean.',
        'development_ids': 32, 'development_rows': 1427, 'extraction_usable_encoder_rows': 1419,
        'measured_interval_eligible_encoder_rows': 1265,
        'queries': {FULL: 1106, SHARED: 841}, 'means': model.MEANS, 'styles': model.STYLES,
        'stages': 'Combined semantic Ridge20 then quality Ridge1000 then value Ridge1000, each trained on preceding in-sample training residuals; macro-ID weights; train-only median imputation/scaling; LSQR tol1e-6.',
        'quality_columns': QUALITY, 'scalar_columns': scalar.PHYSICAL,
        'quality_missingness': 'All scalar missingness bits, quality missingness, encoder quality fraction and encoder availability shared by every quality/value control. No presentation order, progress or measured total video duration.',
        'window_guard': 'Before any scoring, mask encoder windows failing the existing fixed10_safe measured BDF start/end/bounds +50ms guard. All1427 trials retained,1265 EEG eligible. Original feature caches/protocol unchanged; unsafe post-video samples never enter predictors or normalizers.',
        'normalization': 'raw or per-ID median/IQR clip5 (scale floor1e-6). Training statistics recomputed AFTER each outer/inner video exclusion. Held full unlabeled batch normalization is offline/transductive, not causal online.',
        'personal': 'Nested held-ID/every-held-video-disjoint OOF residuals of EACH full mean. Separate matched intended.1hetero prior and joint intended/default.1 covariance, same training residual category bias/noise. Population and half-offset controls get identical bias correction.',
        'calibration': 'Only own10 original arousal ratings, chronological or frozen MSE allocation; same full1106/offline841 query keys as verified ancestors. No union-label access.',
        'fallback': 'Every unavailable value query gets exact corresponding quality-only prediction AFTER calibration with same own10, no row removal.',
        'controls': 'All413 old first10 and498 old offline heads plus matching new semantic, quality and scalar raw/within controls. Primary EEG candidate versus strongest ALL controls within same regime.',
        'new_prediction_rows': 89216, 'all_prediction_rows': 964812, 'score_rows': 32224,
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'C4development32 only. All55closed and16protected IDs excluded. No change to encoder, raw inputs, official label joins, previous studies or workflow.',
        'limits': 'Development-selected intervals descriptive. Favorable pre-task metadata availability. Unknown cross-cohort human overlap; no claim about new humans or unseen semantic themes.'}
    path.write_text(json.dumps(config, indent=2))


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == crossed.previous.old.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Do not overwrite scored outputs')
    new, diagnostic = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == 964812 and not combined.duplicated(KEYS).any()
    scores = crossed.score(combined)
    assert len(scores) == 32224
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == crossed.previous.old.environment()
    new, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    match = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(combined) == len(saved) == 964812
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(match[col + '_actual'], match[col + '_saved'], rtol=0, atol=1e-10)
    scores = crossed.score(combined)
    saved_scores = pd.read_csv(OUT / 'development_cv.csv')
    match = scores.merge(saved_scores, on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == len(saved_scores) == 32224
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        selected = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        selected.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = selected
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    (OUT / 'verification.json').write_text(json.dumps({'passed': True, 'all_prediction_rows_refit_verified': len(combined),
        'all_scores_recomputed': len(scores), 'three_real_outcome_blinds': True,
        'all_nested_fullmean_residual_and_prior_hashes_match': True,
        'source_hashes_unchanged': config['source_hashes'] == hashes(), 'closed_or_reserved_ids_scored': False}, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit}[parser.parse_args().stage]()
