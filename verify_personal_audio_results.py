"""Independent geometry, evidence, target, exclusion and fallback verification."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


def independent_log_evidence(covariance, residual, profile, noise, weights):
    terms = []
    for variance, probability in zip(noise, weights):
        matrix = covariance + np.diag(variance * profile)
        sign, determinant = np.linalg.slogdet(matrix)
        assert sign > 0
        quadratic = residual @ np.linalg.solve(matrix, residual)
        terms.append(np.log(probability) - .5 * (len(residual) * np.log(2 * np.pi) + determinant + quadratic))
    return float(logsumexp(terms))


def geometry_oracle(train, valid, arrays, view, model):
    values = arrays[view].astype(float)
    tx, vx = train.audio_row.to_numpy(dtype=int), valid.audio_row.to_numpy(dtype=int)
    ta, va = arrays['available'][tx], arrays['available'][vx]
    x, z = np.zeros_like(values[tx]), np.zeros_like(values[vx])
    a, b = np.zeros(len(tx), dtype=bool), np.zeros(len(vx), dtype=bool)
    if ta.any():
        center = values[tx[ta]].sum(axis=0) / int(ta.sum())
        xx, zz = values[tx[ta]] - center, values[vx[va]] - center
        sx, sz = np.sqrt(np.sum(xx * xx, axis=1)), np.sqrt(np.sum(zz * zz, axis=1))
        aa, bb = sx > 1e-10, sz > 1e-10
        xx /= np.maximum(sx, 1e-10)[:, None]; zz /= np.maximum(sz, 1e-10)[:, None]
        xx[~aa], zz[~bb] = 0., 0.
        x[ta], z[va], a[ta], b[va] = xx, zz, aa, bb
    actual = model.coordinates(values, tx, vx, arrays['available'])
    np.testing.assert_allclose(actual[0], x, rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual[1], z, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actual[2], a); np.testing.assert_array_equal(actual[3], b)
    enough = int(ta.sum()) >= 30 and train.loc[ta].participant_id.nunique() >= 3
    if not enough:
        a[:], b[:] = False, False
    distances = []
    people = train.participant_id.to_numpy()
    for pid in sorted(np.unique(people)):
        part = x[(people == pid) & a]
        for i in range(len(part)):
            for j in range(i):
                difference = part[i] - part[j]
                distance = float(difference @ difference)
                if np.isfinite(distance) and distance > 1e-8:
                    distances.append(distance)
    width = float(np.median(distances)) if distances else 1.
    fitted = model.signal.width(actual[0], people, a)
    np.testing.assert_allclose(fitted, width, rtol=0, atol=1e-12)
    return {'train': actual[0], 'valid': actual[1], 'train_available': a, 'available': b,
        'width': fitted, 'enough': enough}


def kernel_oracle(values, available, kind, width):
    if kind == 'linear':
        norms = np.sqrt(np.sum(values * values, axis=1))
        unit = np.zeros_like(values)
        active = norms > 1e-8
        unit[active] = values[active] / norms[active, None]
        result = unit @ unit.T
    else:
        assert kind == 'rbf' and np.isfinite(width) and width > 0
        result = np.exp(-cdist(values, values, 'sqeuclidean') / (2 * width))
    result[~available, :], result[:, ~available] = 0., 0.
    return (result + result.T) / 2


def evidence_oracle(train, arrays, record, geometries, model):
    people = train.participant_id.to_numpy()
    residuals = {base: np.full(len(train), np.nan) for base in model.BASES}
    groups = [np.flatnonzero(people == pid) for pid in sorted(np.unique(people))]
    for ix in groups:
        held = train.iloc[ix]
        fit = model.content.previous.strict_training(train, held)
        raw, _ = model.content.fit_means(fit, held.drop(columns='rating_arousal'), arrays)
        for base in model.BASES:
            residuals[base][ix] = held.rating_arousal.to_numpy(dtype=float) - raw[base]
    ta = arrays['available'][train.audio_row.to_numpy(dtype=int)]
    enough = int(ta.sum()) >= 30 and train.loc[ta].participant_id.nunique() >= 3
    maximum_difference = 0.
    for base in model.BASES:
        detail = record['bases'][base]
        assert model.personal.old.array_sha(residuals[base]) == detail['residual_sha256']
        prior = model.personal.old.fit_prior(train, residuals[base], .1, True)
        joint, _ = model.personal.fit_prior(train, residuals[base], prior, .1)
        assert model.personal.old.array_sha(joint['covariance']) == detail['joint_covariance_sha256']
        noise, weights = model.noise_prior(prior)
        design = model.personal.design(joint, train)
        mean = model.personal.old.mean_values(prior, train)
        for name, item in detail['signals'].items():
            if name == 'constant_offset':
                kernels = [np.outer(ta[ix], ta[ix]).astype(float) * enough for ix in groups]
            else:
                view, kind = name.split('_')
                geo = geometries[view]
                kernels = [kernel_oracle(geo['train'][ix], geo['train_available'][ix], kind, geo['width']) for ix in groups]
            evidence = []
            for strength in model.signal.STRENGTHS:
                terms = []
                for ix, kernel in zip(groups, kernels):
                    covariance = design[ix] @ joint['covariance'] @ design[ix].T + strength * kernel
                    terms.append(independent_log_evidence(covariance, residuals[base][ix] - mean[ix],
                        model.personal.profile_values(prior, train.iloc[ix]), noise, weights) / len(ix))
                evidence.append(float(np.mean(terms)))
            difference = float(np.max(abs(np.asarray(evidence) - item['evidence'])))
            maximum_difference = max(maximum_difference, difference)
            np.testing.assert_allclose(evidence, item['evidence'], rtol=0, atol=1e-8)
            stored = np.asarray(item['evidence'])
            assert item['strength'] == model.signal.STRENGTHS[int(np.argmax(stored))]
            selected = model.signal.STRENGTHS.index(item['strength'])
            assert evidence[selected] >= max(evidence) - 2e-8
    return maximum_difference


def verify_predictions(run):
    config = json.loads((run.OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == run.hashes() and config['environment'] == run.linear.policy_data.environment()
    assert json.loads((run.OUT / 'verification.json').read_text())['passed']
    artifacts = run.prediction_ledger()
    frame, arrays, manifest, transfer = run.load()
    records = json.loads((run.OUT / 'development_diagnostics.json').read_text())
    parent = json.loads((run.parent.OUT / 'development_diagnostics.json').read_text())
    predictions = pd.read_csv(run.OUT / 'development_predictions.csv')
    assert len(predictions) == 50184 and not predictions.duplicated(run.KEYS).any()
    assert set(predictions.participant_id) == set(frame.participant_id) and len(records) == 32
    assert np.isfinite(predictions.prediction).all() and predictions.prediction.between(1, 9).all()
    checked = predictions.merge(frame[['participant_id', 'start_marker', 'rating_arousal']],
        on=['participant_id', 'start_marker'], validate='many_to_one')
    assert len(checked) == len(predictions)
    np.testing.assert_allclose(checked.target, checked.rating_arousal, rtol=0, atol=1e-12)
    references = run.parent_predictions()
    vk = run.model.content.video_keys
    max_evidence_difference = 0.
    for pid, person in frame.groupby('participant_id'):
        record = records[pid]; allocation = manifest[pid]
        assert record['allocation'] == allocation
        train = frame.loc[~frame.participant_id.eq(pid) & ~np.isin(vk(frame.video), vk(person.video))]
        assert run.model.content.key_sha(train) == record['training_keys_sha256'] == allocation['training_keys_sha256']
        assert {item['participant_id'] for item in record['inner_folds']} == set(train.participant_id)
        for item in record['inner_folds']:
            held = train.loc[train.participant_id.eq(item['participant_id'])]
            inner = train.loc[~train.participant_id.eq(item['participant_id']) & ~np.isin(vk(train.video), vk(held.video))]
            assert len(inner) == item['train_rows'] and inner.participant_id.nunique() == item['train_ids']
            assert run.model.content.key_sha(inner) == item['training_keys_sha256']
        assert set(record['bases']) == set(run.model.BASES)
        ordered = person.sort_values(['start_s', 'start_marker']).reset_index(drop=True)
        geometries = {view: geometry_oracle(train, ordered, arrays, view, run.model) for view in ['embedding', 'tags']}
        va = arrays['available'][ordered.audio_row.to_numpy(dtype=int)]
        enough = geometries['embedding']['enough']
        supported = run.model.personal.defaults(ordered).isin(run.model.personal.defaults(train).dropna().unique()).to_numpy()
        for base, detail in record['bases'].items():
            for key in ['raw_sha256', 'residual_sha256', 'reference_sha256', 'joint_covariance_sha256']:
                assert detail[key] == parent[pid]['models'][base][key]
            assert set(detail['signals']) == set(run.model.SOUNDS) | {'constant_offset'}
            for name, item in detail['signals'].items():
                scores = np.asarray(item['evidence'])
                assert scores.shape == (4,) and np.isfinite(scores).all()
                assert item['strength'] == run.model.signal.STRENGTHS[int(np.argmax(scores))]
                if name == 'constant_offset':
                    covariance = np.outer(va, va).astype(float) * enough
                    available, width = va & enough, 1.
                else:
                    view, kind = name.split('_'); geo = geometries[view]
                    available, width = geo['available'], geo['width']
                    covariance = run.model.signal.kernel(geo['valid'], available, kind, width)
                    np.testing.assert_allclose(covariance, kernel_oracle(geo['valid'], available, kind, width), rtol=0, atol=1e-12)
                assert item['validation_covariance_sha256'] == run.model.personal.old.array_sha(covariance)
                assert item['available_rows'] == int(available.sum())
                np.testing.assert_allclose(item['training_width'], width, rtol=0, atol=1e-12)
        max_evidence_difference = max(max_evidence_difference, evidence_oracle(train, arrays, record, geometries, run.model))
        video = vk(ordered.video)
        full = set(ordered.start_marker.iloc[np.arange(10, len(ordered))[~np.isin(video[10:], video[:10])]])
        common = set(allocation['query_markers'])
        group = predictions.loc[predictions.participant_id.eq(pid)]
        for (setting, name), head in group.groupby(['setting', 'model']):
            query = full if setting == run.FULL else common
            assert setting in [run.FULL, run.SHARED] and len(head) == len(query) and set(head.start_marker) == query
            strategy, base, suffix = name[len(run.PREFIX):].split('__')
            assert name.startswith(run.PREFIX) and base in run.model.BASES
            assert suffix in run.model.SOUNDS + ['joint', 'constant_offset']
            assert strategy in ['chronological', 'mse'] and (strategy == 'chronological' or setting == run.SHARED)
            chosen = transfer[pid]['selected_markers'][strategy]
            assert record['selected_markers'][strategy] == chosen and len(chosen) == len(set(chosen)) == 10
            lookup = ordered.set_index('start_marker')
            assert set(vk(lookup.loc[chosen, 'video'])).isdisjoint(vk(lookup.loc[list(query), 'video']))
            values = head.set_index('start_marker')
            joint_name = run.PREFIX + strategy + '__' + base + '__joint'
            joint = group.loc[group.setting.eq(setting) & group.model.eq(joint_name)].set_index('start_marker')
            if suffix == 'joint':
                ref = references.loc[references.participant_id.eq(pid) & references.setting.eq(setting)
                    & references.model.eq(run.parent_name(strategy, base))].set_index('start_marker')
                np.testing.assert_allclose(values.loc[sorted(query), 'prediction'], ref.loc[sorted(query), 'prediction'], rtol=0, atol=1e-12)
            else:
                item = record['bases'][base]['signals'][suffix]
                fallback = set(ordered.start_marker.loc[~supported | ~va]) & query
                if item['strength'] == 0:
                    fallback = query
                elif suffix in run.model.SOUNDS:
                    view, _ = suffix.split('_')
                    fallback |= set(ordered.start_marker.loc[~geometries[view]['available']]) & query
                if fallback:
                    np.testing.assert_array_equal(values.loc[sorted(fallback), 'prediction'], joint.loc[sorted(fallback), 'prediction'])
        print('Independent personal-audio geometry/evidence/targets/budgets', pid, flush=True)
    errors = predictions.assign(error=abs(predictions.target - predictions.prediction))
    scores = errors.groupby(run.KEYS[:-1], as_index=False).error.mean().rename(columns={'error': 'mae'})
    saved = pd.read_csv(run.OUT / 'development_cv.csv')
    match = scores.merge(saved, on=run.KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == len(saved) == 1728
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-12)
    assert artifacts == run.prediction_ledger() and config['source_hashes'] == run.hashes()
    result = {'passed': True, 'official_targets_verified': len(checked), 'new_scores_recomputed': 1728,
        'all_outer_inner_training_keys_and_own10_video_budgets_verified': True,
        'all_three_fullmean_parent_signatures_and_joint_predictions_verified': True,
        'all_audio_coordinates_widths_covariances_and_availability_independently_verified': True,
        'all_training_evidence_sums_independently_recomputed': True,
        'maximum_independent_pertrial_evidence_difference': max_evidence_difference,
        'all_zero_missing_unsupported_fallbacks_exact': True,
        'immutable_prediction_artifacts_sha256': artifacts, 'source_environment_unchanged': True,
        'closed_or_reserved_ids_scored': False, 'final_control_comparison_pending': True}
    with (run.OUT / 'independent_prediction_verification.json').open('x') as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
