"""Training-only sound-response covariance, conditioned on ten own ratings."""
import numpy as np

import panns_cosine_readout as content
from personal_visual_kernel import coordinates as centered_coordinates
import personal_signal_kernel as signal
from matched_calibration_policy import noise_prior

personal = content.personal
BASES = ['semantic', 'audio_cos_context_embedding_a1', 'audio_cos_context_tags_a10']
SOUNDS = ['embedding_linear', 'embedding_rbf', 'tags_linear', 'tags_rbf']


def coordinates(features, train_rows, valid_rows, available):
    features = np.asarray(features, dtype=float)
    tx, vx = np.asarray(train_rows, dtype=int), np.asarray(valid_rows, dtype=int)
    a, b = np.flatnonzero(available[tx]), np.flatnonzero(available[vx])
    x, z = np.zeros((len(tx), features.shape[1])), np.zeros((len(vx), features.shape[1]))
    pa, pb = np.zeros(len(tx), dtype=bool), np.zeros(len(vx), dtype=bool)
    if len(a):
        u, v, ua, vb = centered_coordinates(features, tx[a], vx[b])
        x[a], z[b], pa[a], pb[b] = u, v, ua, vb
    return x, z, pa, pb


def fit_bank(train, hidden, arrays):
    tp = train.participant_id.to_numpy()
    tx, vx = train.audio_row.to_numpy(dtype=int), hidden.audio_row.to_numpy(dtype=int)
    residuals = {name: np.full(len(train), np.nan) for name in BASES}
    inner = []
    for pid in sorted(np.unique(tp)):
        ix = np.flatnonzero(tp == pid); held = train.iloc[ix]
        fit = content.previous.strict_training(train, held)
        raw, _ = content.fit_means(fit, held.drop(columns='rating_arousal'), arrays)
        for base in BASES:
            residuals[base][ix] = held.rating_arousal.to_numpy(dtype=float) - raw[base]
        inner.append({'participant_id': str(pid), 'train_rows': len(fit),
            'train_ids': int(fit.participant_id.nunique()), 'training_keys_sha256': content.key_sha(fit)})
    raw, raw_available = content.fit_means(train, hidden, arrays)
    groups = [np.flatnonzero(tp == pid) for pid in sorted(np.unique(tp))]
    ta, va = arrays['available'][tx], arrays['available'][vx]
    enough = int(ta.sum()) >= 30 and len(np.unique(tp[ta])) >= 3
    kernels = {}
    for view in ['embedding', 'tags']:
        x, z, a, b = coordinates(arrays[view], tx, vx, arrays['available'])
        if not enough:
            a[:], b[:] = False, False
        width = signal.width(x, tp, a)
        for kind in ['linear', 'rbf']:
            kernels[view + '_' + kind] = {'training': [signal.kernel(x[ix], a[ix], kind, width) for ix in groups],
                'valid': signal.kernel(z, b, kind, width), 'available': b.copy(), 'width': width}
    # This control carries no sound direction; it tests extra personal offset variance.
    kernels['constant_offset'] = {'training': [np.outer(ta[ix], ta[ix]).astype(float) * enough for ix in groups],
        'valid': np.outer(va, va).astype(float) * enough, 'available': va & enough, 'width': 1.}
    bank, diagnostic = {}, {'training_keys_sha256': content.key_sha(train), 'inner_folds': inner, 'bases': {}}
    for base in BASES:
        assert np.isfinite(residuals[base]).all()
        prior = personal.old.fit_prior(train, residuals[base], .1, True)
        joint, _ = personal.fit_prior(train, residuals[base], prior, .1)
        noise, weights = noise_prior(prior)
        design, valid_design = personal.design(joint, train), personal.design(joint, hidden)
        mean = personal.old.mean_values(prior, train)
        cases = [{'base': design[ix] @ joint['covariance'] @ design[ix].T,
            'residual': residuals[base][ix] - mean[ix],
            'profile': personal.profile_values(prior, train.iloc[ix]), 'noise': noise, 'weights': weights} for ix in groups]
        entry = {'raw': raw[base], 'raw_available': raw_available[base], 'audio_available': va,
            'reference': prior, 'joint': joint, 'noise': noise, 'weights': weights,
            'base_covariance': valid_design @ joint['covariance'] @ valid_design.T, 'signals': {}}
        details = {'residual_sha256': personal.old.array_sha(residuals[base]),
            'raw_sha256': personal.old.array_sha(raw[base]),
            'reference_sha256': personal.old.array_sha(np.r_[prior['mean'], prior['covariance'].ravel(), prior['profile'], prior['noise']]),
            'joint_covariance_sha256': personal.old.array_sha(joint['covariance']), 'signals': {}}
        for name, candidate in kernels.items():
            proposed = [{**case, 'kernel': kernel} for case, kernel in zip(cases, candidate['training'])]
            strength, evidence = signal.fit_strength(proposed)
            entry['signals'][name] = {'strength': strength, 'kernel': candidate['valid'], 'available': candidate['available']}
            details['signals'][name] = {'strength': strength, 'evidence': evidence,
                'training_width': candidate['width'], 'available_rows': int(candidate['available'].sum()),
                'validation_covariance_sha256': personal.old.array_sha(candidate['valid'])}
        bank[base], diagnostic['bases'][base] = entry, details
    return bank, diagnostic


def predictions(ordered, positions, bank):
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if known.shape != (10,) or not np.isfinite(known).all():
        raise ValueError('Exactly ten finite own calibration ratings required')
    take = np.ix_(positions, positions)
    references = {}
    for base in BASES:
        entry = bank[base]
        references[base] = personal.predict(ordered, entry['raw'][positions], entry['joint'])
        if base != 'semantic':
            missing = ~entry['raw_available'][positions][10:]
            references[base][missing] = references['semantic'][missing]
    result = {}
    for base in BASES:
        entry, reference = bank[base], references[base]
        result[base + '__joint'] = reference
        mean = entry['raw'][positions] + personal.old.mean_values(entry['reference'], ordered)
        profile = personal.profile_values(entry['reference'], ordered)
        supported = personal.defaults(ordered).isin(entry['joint']['default_levels']).to_numpy()[10:]
        zero = np.zeros_like(entry['base_covariance'][take])
        for name, extra in entry['signals'].items():
            baseline, prediction = signal.predict(ordered, mean, entry['base_covariance'][take], zero,
                extra['kernel'][take], 0., extra['strength'], profile, entry['noise'], entry['weights'],
                reference, extra['available'][positions])
            np.testing.assert_array_equal(baseline, reference)
            fallback = ~supported | ~entry['audio_available'][positions][10:]
            prediction[fallback] = reference[fallback]
            result[base + '__' + name] = prediction
    assert len(result) == 18 and all(np.isfinite(value).all() for value in result.values())
    return result
