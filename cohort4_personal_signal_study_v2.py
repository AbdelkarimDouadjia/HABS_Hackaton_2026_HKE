"""Personal signal-response functions, with matched joint semantic/noise priors."""
import argparse
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import personal_signal_kernel as signal
import cohort4_cbramod_readout_study as previous
from matched_calibration_policy import noise_prior
from report_continued_studies import comparisons

ROOT, FULL, SHARED, KEYS, CORE = previous.ROOT, previous.FULL, previous.SHARED, previous.KEYS, previous.CORE
OUT = ROOT / 'out/cohort4/cbramod/personal_kernel_v2'
PREFIX = 'personal_signal__'
PERSONAL = previous.model.personal


def prototype_hashes():
    return {**previous.hashes(), **{name: previous.sha(ROOT / name) for name in
        ['personal_signal_kernel.py', 'test_personal_signal_kernel.py',
         'cohort4_personal_signal_study.py', 'verify_personal_signal_results.py',
         'out/cohort4/cbramod/personal_kernel/study_plan.json',
         'cohort4_personal_signal_study_v2.py', 'verify_personal_signal_results_v2.py',
         'test_personal_signal_controls.py']}}


def hashes():
    files = [str((previous.OUT / name).relative_to(ROOT)) for name in
        ['development_predictions.csv', 'development_config.json', 'development_diagnostics.json',
         'verification.json', 'independent_verification.json']]
    return {**prototype_hashes(), **{name: previous.sha(ROOT / name) for name in files}}


def controls():
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((previous.OUT / name).read_text())['passed']
    result = pd.read_csv(previous.OUT / 'development_predictions.csv')[CORE]
    assert len(result) == 964812 and not result.duplicated(KEYS).any()
    return result


def fit_bank(train, hidden, arrays):
    residual, inner = PERSONAL.old.crossfit_residuals(train, 'combined')
    reference = PERSONAL.old.fit_prior(train, residual, .1, True)
    joint, _ = PERSONAL.fit_prior(train, residual, reference, .1)
    raw = PERSONAL.semantic_prediction(train, hidden, 'combined')
    noise, weights = noise_prior(reference)
    train_people, valid_people = train.participant_id.to_numpy(), hidden.participant_id.to_numpy()
    tx, vx = train.feature_row.to_numpy(dtype=int), hidden.feature_row.to_numpy(dtype=int)
    train_design, valid_design = PERSONAL.design(joint, train), PERSONAL.design(joint, hidden)
    training_mean = PERSONAL.old.mean_values(reference, train)
    cases, positions = [], []
    for pid in sorted(train.participant_id.unique()):
        ix = np.flatnonzero(train_people == pid)
        x = train_design[ix]
        cases.append({'base': x @ joint['covariance'] @ x.T, 'residual': residual[ix] - training_mean[ix],
            'profile': PERSONAL.profile_values(reference, train.iloc[ix]), 'noise': noise, 'weights': weights})
        positions.append(ix)
    qx, qz, qa, qb = signal.features(arrays['quality'][tx], arrays['quality'][vx], train_people, valid_people)
    quality_cases = [{**case, 'kernel': signal.kernel(qx[ix], qa[ix], 'linear')} for case, ix in zip(cases, positions)]
    quality_strength, quality_scores = signal.fit_strength(quality_cases)
    quality_kernel = signal.kernel(qz, qb, 'linear')
    bank = {'raw': raw, 'reference': reference, 'joint': joint, 'noise': noise, 'weights': weights,
        'base_covariance': valid_design @ joint['covariance'] @ valid_design.T,
        'quality_kernel': quality_kernel, 'quality_strength': quality_strength, 'signals': {}}
    diagnostics = {'inner_folds': inner, 'training_keys_sha256': previous.model.key_sha(train),
        'residual_sha256': PERSONAL.old.array_sha(residual), 'raw_sha256': PERSONAL.old.array_sha(raw),
        'reference_sha256': PERSONAL.old.array_sha(np.r_[reference['mean'], reference['covariance'].ravel(), reference['profile'], reference['noise']]),
        'joint_covariance_sha256': PERSONAL.old.array_sha(joint['covariance']),
        'quality_strength': quality_strength, 'quality_evidence': quality_scores, 'signals': {}}
    for group in ['scalar', 'global', 'regional']:
        x, z, a, b = signal.features(arrays[group][tx], arrays[group][vx], train_people, valid_people)
        scale = signal.width(x, train_people, a)
        for kind in ['linear', 'rbf']:
            name = group + '_' + kind
            proposed = []
            for case, qcase, ix in zip(cases, quality_cases, positions):
                proposed.append({**case, 'base': case['base'] + quality_strength * qcase['kernel'],
                    'kernel': signal.kernel(x[ix], a[ix], kind, scale)})
            strength, scores = signal.fit_strength(proposed)
            covariance = signal.kernel(z, b, kind, scale)
            bank['signals'][name] = {'strength': strength, 'kernel': covariance, 'available': b}
            diagnostics['signals'][name] = {'strength': strength, 'evidence': scores, 'training_width': scale,
                'validation_covariance_sha256': PERSONAL.old.array_sha(covariance), 'available_rows': int(b.sum())}
    # A constant covariance can improve personal offsets without any signal information.
    quality_width = signal.width(qx, train_people, qa)
    for name, kind in [('constant_offset', 'constant'), ('quality_rbf', 'rbf')]:
        proposed = []
        for case, qcase, ix in zip(cases, quality_cases, positions):
            kernel = np.ones_like(case['base']) if kind == 'constant' else signal.kernel(qx[ix], qa[ix], 'rbf', quality_width)
            proposed.append({**case, 'base': case['base'] + quality_strength * qcase['kernel'], 'kernel': kernel})
        strength, scores = signal.fit_strength(proposed)
        covariance = np.ones_like(bank['base_covariance']) if kind == 'constant' else signal.kernel(qz, qb, 'rbf', quality_width)
        bank['signals'][name] = {'strength': strength, 'kernel': covariance, 'available': np.ones(len(hidden), dtype=bool)}
        diagnostics['signals'][name] = {'strength': strength, 'evidence': scores,
            'training_width': 1. if kind == 'constant' else quality_width,
            'validation_covariance_sha256': PERSONAL.old.array_sha(covariance), 'available_rows': len(hidden)}
    return bank, diagnostics


def predictions(ordered, positions, bank):
    raw = bank['raw'][positions]
    reference = PERSONAL.predict(ordered, raw, bank['joint'])
    mean = raw + PERSONAL.old.mean_values(bank['reference'], ordered)
    profile = PERSONAL.profile_values(bank['reference'], ordered)
    take = np.ix_(positions, positions)
    covariance, quality_covariance = bank['base_covariance'][take], bank['quality_kernel'][take]
    context_available = PERSONAL.defaults(ordered).isin(bank['joint']['default_levels']).to_numpy()[10:]
    result = {'reference_joint': reference}
    quality = None
    for name, entry in bank['signals'].items():
        q, values = signal.predict(ordered, mean, covariance, quality_covariance, entry['kernel'][take],
            bank['quality_strength'], entry['strength'], profile, bank['noise'], bank['weights'], reference,
            entry['available'][positions])
        q[~context_available], values[~context_available] = reference[~context_available], reference[~context_available]
        if quality is None:
            quality = q
        else:
            np.testing.assert_array_equal(quality, q)
        result[name] = values
    result['quality_linear'] = quality
    assert len(result) == 10
    return result


def evaluate(blind=False, pilot=False):
    frozen = prototype_hashes()
    frame, arrays, manifest, transfer = previous.load()
    people = sorted(frame.participant_id.unique())
    rows, diagnostics = [], {}
    parent = None if pilot else json.loads((previous.OUT / 'development_diagnostics.json').read_text())
    parent_predictions = None if pilot else pd.read_csv(previous.OUT / 'development_predictions.csv')
    for pid in people[:1] if pilot else people:
        assert prototype_hashes() == frozen
        tick = time.monotonic()
        train, valid = previous.crossed.previous.old.fold(frame, pid)
        assert previous.model.key_sha(train) == manifest[pid]['training_keys_sha256']
        bank, diagnostic = fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        if not pilot:
            matched = parent[pid]['models']['semantic']
            for key in ['residual_sha256', 'raw_sha256', 'reference_sha256', 'joint_covariance_sha256']:
                assert diagnostic[key] == matched[key]
        query_lookup = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        common = np.asarray([query_lookup[int(marker)] for marker in manifest[pid]['query_markers']])
        full = np.arange(10, len(valid))[PERSONAL.old.hierarchy.style.query_mask(valid, 10)]
        diagnostic.update(allocation=manifest[pid], selected_markers={})
        for strategy in ['chronological', 'mse']:
            markers = transfer[pid]['selected_markers'][strategy]
            selected = np.asarray([query_lookup[int(marker)] for marker in markers])
            ordered, positions = previous.crossed.previous.old.policy.ordered(valid, selected)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = predictions(hidden, positions, bank)
            if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
                other = predictions(ordered, positions, bank)
                for name in result:
                    np.testing.assert_array_equal(result[name], other[name])
            diagnostic['selected_markers'][strategy] = markers
            lookup = {int(position): i for i, position in enumerate(positions[10:])}
            regimes = [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else [])
            for setting, query in regimes:
                take = [lookup[int(position)] for position in query]
                if not pilot:
                    matching = parent_predictions.loc[parent_predictions.participant_id.eq(pid) &
                        parent_predictions.setting.eq(setting) & parent_predictions.model.eq(previous.PREFIX + strategy + '__semantic__joint')].set_index('start_marker')
                    np.testing.assert_allclose(result['reference_joint'][take],
                        matching.loc[valid.start_marker.iloc[query], 'prediction'], rtol=0, atol=1e-12)
                for head, values in result.items():
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), values[take]):
                        rows.append({'participant_id': pid, 'setting': setting, 'model': PREFIX + strategy + '__' + head,
                            'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        diagnostics[pid] = diagnostic
        print('Personal signal', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(rows)
    if not pilot:
        assert len(result) == 27880
    return result, diagnostics


def candidate(name):
    return name.startswith(PREFIX) and any('__' + group + '_' in name for group in ['global', 'regional'])


def preflight():
    result, diagnostic = evaluate(blind=True, pilot=True)
    assert result.model.nunique() == 20 and len(diagnostic) == 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'prototype_source_hashes': prototype_hashes(),
        '20_heads_each_real_fold': True, 'query_ratings_hidden_without_change': True,
        'predictive_error_statistics_computed': False}, indent=2))


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    controls()
    pre = json.loads((OUT / 'preflight.json').read_text())
    assert pre['passed'] and pre['prototype_source_hashes'] == prototype_hashes()
    path = OUT / 'study_plan.json'
    if path.exists():
        raise FileExistsError('The plan is immutable')
    config = {'source_hashes': hashes(), 'environment': previous.crossed.previous.old.environment(),
        'hypothesis': 'Person-specific signal-response functions may transfer own10 ratings better than a shared population EEG mean.',
        'supersession': 'V1plan and sources preserved unchanged, never scored. V2adds constant-offset and quality-RBF controls before any predictive scoring; existing8heads perallocation unchanged.',
        'development_ids': 32, 'development_rows': 1427, 'EEG_eligible_rows': 1265,
        'queries': {FULL: 1106, SHARED: 841},
        'mean_and_prior': 'Exact verified previous semantic combined Ridge20 mean and nested held-ID/every-video-disjoint OOF residuals; same matched intended.1hetero noise/bias and joint.1 covariance. Each fold must match all saved residual/raw/prior signatures.',
        'signal': 'Scalar131, global600 and regional2400, each linear cosine and RBF kernels after within-ID median/IQR clip5 and training-only median imputation/global scaling/PCA8. PCA fit only eligible training rows AFTER outer video exclusion; RBF width median positive within-ID squared distance on training latent vectors only.',
        'personalization': 'Add signal covariance to joint context covariance rather than a shared signed mean. Quality kernel fitted first and available to every physical model. Same21-component training-only noise mixture; posterior mixture median after exactly own10 labels.',
        'strength': 'Select0/.25/1/4 by macro-ID mean per-trial full training Gaussian-mixture log evidence. First quality, then signal conditional on fixed quality strength. This is training empirical Bayes, not validation performance. Zero signal strength gives exact quality reference.',
        'missing': 'Fixed10_safe masks before normalization; all1427retained. Missing signal query gets exact calibrated quality-GP; missing/unseen default query gets exact semantic reference in both quality and signal heads.',
        'controls': 'All964812 verified previous predictions, including population EEG means and all semantic/quality/scalar controls; plus new shared quality kernel, scalar kernels, constant-offset and nonlinear-quality covariance controls, and exact old semantic-joint reference. EEG candidate compared to strongest of ALL controls in same regime.',
        'allocation': 'Unchanged chronological first10 and frozenMSE own10 only; same1106 first10 and841offlinecommonqueries. No pooledcalibrationlabels, queryoutcomes, finalreports, flags, demographics, identity/video predictors or othercohort fitting.',
        'new_prediction_rows': 27880, 'all_prediction_rows': 992692, 'score_rows': 33184,
        'gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'scope': 'C4development only; all55closed and16protected IDs untouched. Independent errors remain unavailable until a separate credible-method confirmation plan is frozen.',
        'limits': 'Offline/transductive unlabeled batch alignment, favorable pre-task metadata. Development-selected intervals descriptive; empirical-Bayes evidence is not held-out evidence. Cross-cohort human overlap unknown.'}
    path.write_text(json.dumps(config, indent=2))


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.crossed.previous.old.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Do not overwrite scored outputs')
    new, diagnostics = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == 992692 and not combined.duplicated(KEYS).any()
    scores = previous.crossed.score(combined)
    assert len(scores) == 33184
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == previous.crossed.previous.old.environment()
    new, diagnostics = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    match = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(saved) == len(combined) == 992692
    for key in ['target', 'prediction']:
        np.testing.assert_allclose(match[key + '_actual'], match[key + '_saved'], rtol=0, atol=1e-10)
    scores = previous.crossed.score(combined)
    match = scores.merge(pd.read_csv(OUT / 'development_cv.csv'), on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == 33184
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        selected = {key: best[key] for key in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        selected.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = selected
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    (OUT / 'verification.json').write_text(json.dumps({'passed': True, 'all_prediction_rows_refit_verified': len(combined),
        'scores_recomputed': len(scores), 'all32_semantic_residual_mean_and_prior_signatures_match_parent': True,
        'three_real_calibration_outcome_blinds': True, 'closed_or_reserved_ids_scored': False,
        'source_hashes_unchanged': config['source_hashes'] == hashes()}, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit}[parser.parse_args().stage]()
