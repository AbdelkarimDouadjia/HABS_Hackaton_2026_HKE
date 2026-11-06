"""Personal Gaussian priors matched to nested, semantic-model residuals."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
import cohort4_prestimulus_study as context
from calibration_policy import video_keys

hierarchy = context.context.distribution.previous.hierarchy
BASES = {'theme': ['pre_theme'], 'combined': list(context.FIELDS.values())}


def hashes():
    return {**context.hashes(), 'matched_residual_prior.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype=np.float64).tobytes()).hexdigest()


def semantic_prediction(train, valid, base):
    fields = BASES[base]
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    x = encoder.fit_transform(train[fields].fillna('__missing__').astype(str))
    z = encoder.transform(valid[fields].fillna('__missing__').astype(str))
    residual = train.rating_arousal.to_numpy() - context.context.median_prior(train, train, 'intended_emotion')
    weights = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy()
    weights /= weights.mean()
    estimator = Ridge(alpha=20, fit_intercept=False).fit(x, residual, sample_weight=weights)
    delta = estimator.predict(z)
    present = valid[fields].notna().any(axis=1).to_numpy() & np.any(z != 0, axis=1)
    delta[~present] = 0.
    return context.context.median_prior(train, valid, 'intended_emotion') + delta


def crossfit_residuals(train, base):
    residual = np.full(len(train), np.nan)
    records = []
    people = train.participant_id.to_numpy()
    for pid in np.unique(people):
        indices = np.flatnonzero(people == pid)
        valid = train.iloc[indices]
        inner = context.context.strict_training(train, valid)
        inner = inner.loc[~np.isin(video_keys(inner.video), video_keys(valid.video))]
        assert set(inner.participant_id).isdisjoint(valid.participant_id)
        assert set(video_keys(inner.video)).isdisjoint(video_keys(valid.video))
        if len(inner) < 30 or inner.participant_id.nunique() < 3:
            raise ValueError('Insufficient inner ID/video-disjoint nuisance data')
        residual[indices] = valid.rating_arousal.to_numpy() - semantic_prediction(inner, valid, base)
        records.append({'participant_id': str(pid), 'inner_train_rows': len(inner),
            'inner_train_ids': int(inner.participant_id.nunique()),
            'inner_training_keys_sha256': hashlib.sha256(inner[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest()})
    assert np.isfinite(residual).all()
    # Retain each person's overall offset; this is not a centered signal target.
    return residual, records


def fit_prior(frame, residual, shrink, heterogeneous):
    residual = np.asarray(residual, dtype=float)
    if residual.shape != (len(frame),) or not np.isfinite(residual).all() or shrink not in [.1, .5]:
        raise ValueError('Finite aligned residuals and a prespecified shrinkage required')
    levels = sorted(frame.intended_emotion.unique())
    people = sorted(frame.participant_id.unique())
    if len(people) < 3:
        raise ValueError('At least three training IDs required')
    person = pd.Categorical(frame.participant_id, categories=people).codes
    category = pd.Categorical(frame.intended_emotion, categories=levels).codes
    n = np.zeros((len(people), len(levels)))
    total, squares = np.zeros_like(n), np.zeros_like(n)
    np.add.at(n, (person, category), 1)
    np.add.at(total, (person, category), residual)
    np.add.at(squares, (person, category), residual ** 2)
    means = np.divide(total, n, out=np.full_like(n, np.nan), where=n > 0)
    mean = np.nanmean(means, axis=0)  # Macro-person category bias, training only.
    sse = np.maximum(squares - np.divide(total ** 2, n, out=np.zeros_like(n), where=n > 0), 0.)
    dof = np.maximum(n - 1, 0)
    person_dof = dof.sum(axis=1)
    variance = np.divide(sse.sum(axis=1), person_dof, out=np.ones(len(people)), where=person_dof > 0)
    population = max(float(np.median(variance)), .1)
    profile = np.ones(len(levels))
    if heterogeneous:
        profile = (sse.sum(axis=0) + 16 * population) / (dof.sum(axis=0) + 16) / population
        profile = np.clip(profile, .25, 4.)
        profile /= np.exp(np.log(profile).mean())
    noise = np.maximum(((sse / profile).sum(axis=1) + 10 * population) / (person_dof + 10), .1)
    centered = total - n * mean
    patterns = means - mean
    offsets = pd.Series(residual - mean[category]).groupby(person).median().reindex(range(len(people))).to_numpy()
    patterns = np.where(np.isfinite(patterns), patterns, offsets[:, None])
    covariance = LedoitWolf().fit(patterns).covariance_ + .05 * np.eye(len(levels))
    for _ in range(40):
        precision = np.linalg.inv(covariance)
        second = []
        for count, sums, sigma in zip(n, centered, noise):
            observation_noise = sigma * profile
            v = np.linalg.inv(precision + np.diag(count / observation_noise))
            m = v @ (sums / observation_noise)
            second.append(v + np.outer(m, m))
        updated = np.mean(second, axis=0)
        updated = (1 - shrink) * updated + shrink * np.diag(np.diag(updated)) + .001 * np.eye(len(levels))
        difference = np.max(abs(updated - covariance))
        covariance = updated
        if difference < 1e-5:
            break
    assert np.linalg.eigvalsh(covariance).min() > 0 and np.all(profile > 0) and np.all(noise > 0)
    return {'levels': levels, 'mean': mean, 'covariance': covariance, 'profile': profile,
        'noise': noise, 'population_noise': population}


def mean_values(prior, frame):
    return frame.intended_emotion.map(dict(zip(prior['levels'], prior['mean']))).fillna(0.).to_numpy(dtype=float)


def conditional_adjustment(prior, valid, residual, adaptive=True):
    residual = np.asarray(residual, dtype=float)
    if residual.shape != (10,) or not np.isfinite(residual).all():
        raise ValueError('Exactly ten finite calibration residuals required')
    design = hierarchy.category_design(valid, prior['levels'])
    covariance = design @ prior['covariance'] @ design.T
    profile = valid.intended_emotion.map(dict(zip(prior['levels'], prior['profile']))).fillna(1.).to_numpy(dtype=float)
    if adaptive:
        log = np.log(prior['noise'])
        spread, center = max(float(log.std()), .35), float(log.mean())
        grid = np.linspace(center - 2.5 * spread, center + 2.5 * spread, 21)
        variances = np.clip(np.exp(grid), .05, 32.)
        log_prior = -.5 * ((grid - center) / spread) ** 2
    else:
        variances, log_prior = [prior['population_noise']], [0.]
    means, deviations, evidence = [], [], []
    cross = covariance[10:, :10]
    for noise, lp in zip(variances, log_prior):
        a = covariance[:10, :10] + noise * np.diag(profile[:10])
        sign, logdet = np.linalg.slogdet(a)
        assert sign > 0
        alpha = np.linalg.solve(a, residual)
        means.append(cross @ alpha)
        variance = np.diag(covariance)[10:] - np.sum(cross * np.linalg.solve(a, cross.T).T, axis=1) + noise * profile[10:]
        deviations.append(np.sqrt(np.maximum(variance, .01)))
        evidence.append(lp - .5 * (logdet + residual @ alpha))
    weights = np.exp(np.asarray(evidence) - max(evidence))
    weights /= weights.sum()
    means, deviations = np.asarray(means), np.asarray(deviations)
    low, high = np.full(len(valid) - 10, -16.), np.full(len(valid) - 10, 16.)
    for _ in range(40):
        middle = (low + high) / 2
        cdf = np.sum(weights[:, None] * ndtr((middle[None, :] - means) / deviations), axis=0)
        low, high = np.where(cdf < .5, middle, low), np.where(cdf >= .5, middle, high)
    return (low + high) / 2


def fit_bank(train):
    bank = {'old': {shrink: hierarchy.fit_prior(train, f'latent_{shrink:g}') for shrink in [.1, .5]}, 'bases': {}}
    diagnostics = {}
    for base in BASES:
        residual, inner = crossfit_residuals(train, base)
        priors = {(shrink, hetero): fit_prior(train, residual, shrink, hetero)
            for shrink in [.1, .5] for hetero in [False, True]}
        bank['bases'][base] = priors
        diagnostics[base] = {'residual_sha256': array_sha(residual), 'inner_folds': inner,
            'prior_sha256': {f'{shrink:g}_{hetero}': array_sha(np.r_[p['mean'], p['covariance'].ravel(), p['profile'], p['noise']])
                for (shrink, hetero), p in priors.items()}}
    return bank, diagnostics


def predict(train, ordered, bank):
    known = ordered.rating_arousal.iloc[:10].to_numpy(dtype=float)
    if not np.isfinite(known).all():
        raise ValueError('Ten finite allowed ratings required')
    result = {}
    for base, priors in bank['bases'].items():
        raw = semantic_prediction(train, ordered, base)
        corrected = raw + mean_values(priors[(.5, False)], ordered)
        result[f'bias_{base}_population'] = corrected[10:]
        result[f'bias_{base}_half'] = corrected[10:] + .5 * np.median(known - corrected[:10])
        result[f'bias_{base}_old_s0.5'] = corrected[10:] + hierarchy.conditional_adjustment(bank['old'][.5], ordered, known - corrected[:10], True)
        result[f'old_{base}_s0.1'] = raw[10:] + hierarchy.conditional_adjustment(bank['old'][.1], ordered, known - raw[:10], True)
        for (shrink, heterogeneous), prior in priors.items():
            mean = raw + mean_values(prior, ordered)
            delta = conditional_adjustment(prior, ordered, known - mean[:10])
            result[f'matched_{base}_s{shrink:g}_' + ('hetero' if heterogeneous else 'homo')] = mean[10:] + delta
    assert len(result) == 16
    return {name: np.clip(values, 1, 9) for name, values in result.items()}
