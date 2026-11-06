"""Training-learned covariance of nine fixed affect response directions."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
import affect_mean_readout as content
import personal_signal_kernel as signal
from matched_calibration_policy import noise_prior

personal = content.personal
HEADS = ['joint', 'isotropic', 'learned', 'constant_offset']
DIMENSION, ITERATIONS, SHRINK = 9, 20, .5


def coordinates(features, tx, vx, available):
    features = np.asarray(features, dtype=float)
    tx, vx = np.asarray(tx, dtype=int), np.asarray(vx, dtype=int)
    a, b = np.asarray(available, dtype=bool)[tx], np.asarray(available, dtype=bool)[vx]
    x, z = np.zeros((len(tx), DIMENSION)), np.zeros((len(vx), DIMENSION))
    center, scale = np.zeros(DIMENSION), np.ones(DIMENSION)
    if a.any():
        selected = features[tx[a], :DIMENSION]
        if not np.isfinite(selected).all() or not np.isfinite(features[vx[b], :DIMENSION]).all():
            raise ValueError('Selected available affect rows must be finite')
        center, scale = selected.mean(axis=0), selected.std(axis=0)
        scale = np.where(scale > 1e-10, scale, 1.)
        x[a] = np.clip((selected-center)/scale, -5, 5) / np.sqrt(DIMENSION)
        z[b] = np.clip((features[vx[b], :DIMENSION]-center)/scale, -5, 5) / np.sqrt(DIMENSION)
    return x, z, a, b, center, scale


def sufficient_statistics(cases):
    result = []
    for case in cases:
        x, y = case['x'], case['residual']
        components = []
        for noise, weight in zip(case['noise'], case['weights']):
            factor = cho_factor(case['base'] + noise*np.diag(case['profile']), lower=True)
            inverse_x, inverse_y = cho_solve(factor, x), cho_solve(factor, y)
            components.append({'gram':x.T@inverse_x, 'total':x.T@inverse_y,
                'constant':float(np.log(weight)-.5*(2*np.log(np.diag(factor[0])).sum()+y@inverse_y+len(y)*np.log(2*np.pi)))})
        result.append({'components':components, 'n':len(y)})
    return result


def posterior_moments(covariance, record):
    factor = cho_factor(covariance, lower=True)
    precision = cho_solve(factor, np.eye(len(covariance)))
    logdet = 2*np.log(np.diag(factor[0])).sum()
    terms, second = [], []
    for component in record['components']:
        post_factor = cho_factor(precision+component['gram'], lower=True)
        variance = cho_solve(post_factor, np.eye(len(covariance)))
        mean = variance@component['total']
        terms.append(component['constant']-.5*(logdet+2*np.log(np.diag(post_factor[0])).sum()-component['total']@mean))
        second.append(variance+np.outer(mean,mean))
    evidence = float(logsumexp(terms))
    probabilities = np.exp(np.asarray(terms)-evidence)
    return evidence, np.einsum('k,kij->ij', probabilities, np.asarray(second))


def fit_metric(cases, iterations=ITERATIONS):
    if len(cases) < 3 or iterations < 1:
        raise ValueError('At least three allowed training people and one iteration required')
    records = sufficient_statistics(cases)
    dimension = cases[0]['x'].shape[1]
    covariance = .25*np.eye(dimension)
    weights = np.asarray([1/record['n'] for record in records]); weights /= weights.sum()
    trace = []
    for _ in range(iterations):
        second = np.asarray([posterior_moments(covariance, record)[1] for record in records])
        moment = np.einsum('k,kij->ij', weights, second)
        updated = (1-SHRINK)*moment + SHRINK*np.diag(np.diag(moment)) + 1e-6*np.eye(dimension)
        updated = (updated+updated.T)/2
        trace.append(float(np.max(abs(updated-covariance))))
        covariance = updated
    assert np.isfinite(covariance).all() and np.linalg.eigvalsh(covariance).min() > 0
    return covariance, trace


def fit_bank(train, hidden, arrays):
    people = train.participant_id.to_numpy()
    residual, inner = np.full(len(train),np.nan), []
    for pid in sorted(np.unique(people)):
        ix = np.flatnonzero(people == pid); held = train.iloc[ix]
        fit = content.previous.strict_training(train,held)
        residual[ix] = held.rating_arousal.to_numpy(dtype=float)-personal.semantic_prediction(fit,held,'combined')
        inner.append({'participant_id':str(pid),'train_rows':len(fit),'train_ids':int(fit.participant_id.nunique()),
            'training_keys_sha256':content.key_sha(fit)})
    raw = personal.semantic_prediction(train,hidden,'combined')
    reference = personal.old.fit_prior(train,residual,.1,True)
    joint, _ = personal.fit_prior(train,residual,reference,.1)
    noise, weights = noise_prior(reference)
    design, valid_design = personal.design(joint,train), personal.design(joint,hidden)
    x,z,a,b,center,scale = coordinates(arrays['mean'],train.audio_row,hidden.audio_row,arrays['available'])
    enough = int(a.sum()) >= 30 and len(np.unique(people[a])) >= 3
    if not enough:
        x[:],z[:],a[:],b[:] = 0,0,False,False
    mean = personal.old.mean_values(reference,train)
    cases = []
    for pid in sorted(np.unique(people)):
        ix = np.flatnonzero(people == pid)
        cases.append({'base':design[ix]@joint['covariance']@design[ix].T,
            'residual':residual[ix]-mean[ix], 'profile':personal.profile_values(reference,train.iloc[ix]),
            'noise':noise,'weights':weights,'x':x[ix]})
    metric, trace = fit_metric(cases) if enough else (np.zeros((DIMENSION,DIMENSION)),[])
    candidates = {'isotropic':np.eye(DIMENSION),'learned':metric}
    result, details = {}, {}
    for name in ['isotropic','learned','constant_offset']:
        kernels = [np.outer(a[people==pid],a[people==pid]).astype(float) if name=='constant_offset'
            else case['x']@candidates[name]@case['x'].T for pid,case in zip(sorted(np.unique(people)),cases)]
        strength,evidence = signal.fit_strength([{**case,'kernel':kernel} for case,kernel in zip(cases,kernels)])
        valid = np.outer(b,b).astype(float) if name=='constant_offset' else z@candidates[name]@z.T
        result[name] = {'strength':strength,'kernel':valid}
        details[name] = {'strength':strength,'evidence':evidence,'validation_kernel_sha256':personal.old.array_sha(valid)}
    diagnostic = {'training_keys_sha256':content.key_sha(train),'inner_folds':inner,
        'residual_sha256':personal.old.array_sha(residual),'raw_sha256':personal.old.array_sha(raw),
        'reference_sha256':personal.old.array_sha(np.r_[reference['mean'],reference['covariance'].ravel(),reference['profile'],reference['noise']]),
        'joint_covariance_sha256':personal.old.array_sha(joint['covariance']),
        'center':center.tolist(),'scale':scale.tolist(),'metric':metric.tolist(),'em_trace':trace,
        'available_rows':int(b.sum()),'signals':details}
    return {'raw':raw,'reference':reference,'joint':joint,'noise':noise,'weights':weights,
        'base_covariance':valid_design@joint['covariance']@valid_design.T,'available':b,'signals':result},diagnostic


def predictions(ordered, positions, bank):
    positions = np.asarray(positions,dtype=int)
    take = np.ix_(positions,positions)
    reference = personal.predict(ordered,bank['raw'][positions],bank['joint'])
    result = {'joint':reference}
    mean = bank['raw'][positions]+personal.old.mean_values(bank['reference'],ordered)
    profile = personal.profile_values(bank['reference'],ordered)
    supported = personal.defaults(ordered).isin(bank['joint']['default_levels']).to_numpy()[10:]
    zero = np.zeros_like(bank['base_covariance'][take])
    for name,entry in bank['signals'].items():
        _,value = signal.predict(ordered,mean,bank['base_covariance'][take],zero,entry['kernel'][take],
            0.,entry['strength'],profile,bank['noise'],bank['weights'],reference,bank['available'][positions])
        value[~supported] = reference[~supported]
        result[name] = value
    assert set(result) == set(HEADS) and all(np.isfinite(value).all() for value in result.values())
    return result
