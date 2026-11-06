"""Development prototype: own-rating response functions over frozen visual content."""
import numpy as np

import stimulus_mean_readout as content
import personal_signal_kernel as signal
from matched_calibration_policy import noise_prior

personal = content.personal
BASES = ['semantic', 'quality', 'vision_context_mean_a1']


def coordinates(features, train_rows, valid_rows):
    """Only the current retained training trials determine visual centering."""
    features = np.asarray(features, dtype=float)
    x, z = features[np.asarray(train_rows, dtype=int)].copy(), features[np.asarray(valid_rows, dtype=int)].copy()
    if x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError('Finite current-fold pixel vectors required')
    center = x.mean(axis=0)
    x -= center; z -= center
    sx, sz = np.linalg.norm(x, axis=1), np.linalg.norm(z, axis=1)
    a, b = sx > 1e-10, sz > 1e-10
    x /= np.maximum(sx, 1e-10)[:, None]; z /= np.maximum(sz, 1e-10)[:, None]
    x[~a] = 0.; z[~b] = 0.
    return x, z, a, b


def fit_bank(train, hidden, arrays):
    residuals, inner = content.crossfit_residuals(train, arrays)
    raw, _ = content.fit_means(train, hidden, arrays)
    tp, vp = train.participant_id.to_numpy(), hidden.participant_id.to_numpy()
    tx, vx = train.feature_row.to_numpy(dtype=int), hidden.feature_row.to_numpy(dtype=int)
    qx, qz, qa, qb = signal.features(arrays['quality'][tx], arrays['quality'][vx], tp, vp)
    positions = [np.flatnonzero(tp == pid) for pid in sorted(train.participant_id.unique())]
    quality_cases = [signal.kernel(qx[ix], qa[ix], 'linear') for ix in positions]
    quality_width = signal.width(qx, tp, qa)
    quality_rbf = [signal.kernel(qx[ix], qa[ix], 'rbf', quality_width) for ix in positions]
    visual = {}
    for view in ['mean', 'sequence']:
        x, z, a, b = coordinates(arrays[view], train.visual_row, hidden.visual_row)
        scale = signal.width(x, tp, a)
        for kind in ['linear', 'rbf']:
            visual[view + '_' + kind] = {'training': [signal.kernel(x[ix], a[ix], kind, scale) for ix in positions],
                'valid': signal.kernel(z, b, kind, scale), 'available': b, 'width': scale}
    bank, diagnostic = {}, {'training_keys_sha256': content.key_sha(train), 'inner_folds': inner, 'bases': {}}
    for base in BASES:
        reference = personal.old.fit_prior(train, residuals[base], .1, True)
        joint, _ = personal.fit_prior(train, residuals[base], reference, .1)
        noise, weights = noise_prior(reference)
        tdesign, vdesign = personal.design(joint, train), personal.design(joint, hidden)
        training_mean = personal.old.mean_values(reference, train)
        cases = []
        for ix in positions:
            x = tdesign[ix]
            cases.append({'base': x @ joint['covariance'] @ x.T,
                'residual': residuals[base][ix] - training_mean[ix],
                'profile': personal.profile_values(reference, train.iloc[ix]), 'noise': noise, 'weights': weights})
        qstrength, qscores = signal.fit_strength([{**case, 'kernel': kernel} for case, kernel in zip(cases, quality_cases)])
        entry = {'raw': raw[base], 'reference': reference, 'joint': joint, 'noise': noise, 'weights': weights,
            'base_covariance': vdesign @ joint['covariance'] @ vdesign.T,
            'quality_kernel': signal.kernel(qz, qb, 'linear'), 'quality_strength': qstrength, 'signals': {}}
        details = {'residual_sha256': personal.old.array_sha(residuals[base]),
            'raw_sha256': personal.old.array_sha(raw[base]),
            'reference_sha256': personal.old.array_sha(np.r_[reference['mean'], reference['covariance'].ravel(), reference['profile'], reference['noise']]),
            'joint_covariance_sha256': personal.old.array_sha(joint['covariance']),
            'quality_strength': qstrength, 'quality_evidence': qscores, 'signals': {}}
        extras = {**visual,
            'constant_offset': {'training': [np.ones_like(c['base']) for c in cases],
                'valid': np.ones_like(entry['base_covariance']), 'available': np.ones(len(hidden), dtype=bool), 'width': 1.},
            'quality_rbf': {'training': quality_rbf, 'valid': signal.kernel(qz, qb, 'rbf', quality_width),
                'available': np.ones(len(hidden), dtype=bool), 'width': quality_width}}
        for name, candidate in extras.items():
            proposed = [{**case, 'base': case['base'] + qstrength * quality,
                'kernel': kernel} for case, quality, kernel in zip(cases, quality_cases, candidate['training'])]
            strength, scores = signal.fit_strength(proposed)
            entry['signals'][name] = {'strength': strength, 'kernel': candidate['valid'], 'available': candidate['available']}
            details['signals'][name] = {'strength': strength, 'evidence': scores,
                'training_width': candidate['width'], 'validation_covariance_sha256': personal.old.array_sha(candidate['valid']),
                'available_rows': int(candidate['available'].sum())}
        bank[base], diagnostic['bases'][base] = entry, details
    return bank, diagnostic


def predictions(ordered, positions, bank):
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape != (10,) or not np.isfinite(known).all():
        raise ValueError('Exactly ten finite own calibration ratings required')
    take = np.ix_(positions, positions)
    result = {}
    for base, entry in bank.items():
        raw = entry['raw'][positions]
        reference = personal.predict(ordered, raw, entry['joint'])
        mean = raw + personal.old.mean_values(entry['reference'], ordered)
        profile = personal.profile_values(entry['reference'], ordered)
        supported = personal.defaults(ordered).isin(entry['joint']['default_levels']).to_numpy()[10:]
        result[base + '__joint'] = reference
        quality = None
        for name, extra in entry['signals'].items():
            q, pred = signal.predict(ordered, mean, entry['base_covariance'][take], entry['quality_kernel'][take],
                extra['kernel'][take], entry['quality_strength'], extra['strength'], profile,
                entry['noise'], entry['weights'], reference, extra['available'][positions])
            q[~supported], pred[~supported] = reference[~supported], reference[~supported]
            if quality is None:
                quality = q
            else:
                np.testing.assert_array_equal(quality, q)
            result[base + '__' + name] = pred
        result[base + '__quality_linear'] = quality
    assert len(result) == 24 and all(np.isfinite(value).all() for value in result.values())
    return result
