"""Lossless frozen-token features and fold-local linear kernel operations."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def flatten(tokens):
    tokens = np.asarray(tokens)
    if tokens.ndim != 4 or tokens.shape[1:] != (62, 10, 200) or not np.isfinite(tokens).all():
        raise ValueError('Finite batch x62channels x10patches x200features required')
    return tokens.astype(np.float32, copy=False).reshape(len(tokens), 124000)


def gram(values, block=4096):
    values = np.asarray(values)
    if values.ndim != 2 or not np.isfinite(values).all() or values.shape[1] == 0:
        raise ValueError('Finite feature vectors required')
    result = np.zeros((len(values), len(values)), dtype=float)
    for offset in range(0, values.shape[1], block):
        part = np.asarray(values[:, offset:offset + block], dtype=float)
        result += part @ part.T
    return result / values.shape[1]


def centering(people):
    people = np.asarray(people)
    result = np.eye(len(people))
    for pid in np.unique(people):
        ix = np.flatnonzero(people == pid)
        result[np.ix_(ix, ix)] -= 1 / len(ix)
    return result


def prepare(raw, train, valid, people, within=False):
    """Caller supplies only eligible, already ID/video-filtered training rows.

    The fixed external feature dot products may be cached globally; every learned
    centering statistic is recomputed on the current training subset. Within-ID
    alignment of held rows uses their whole unlabeled batch (offline only).
    """
    raw, train, valid, people = np.asarray(raw), np.asarray(train), np.asarray(valid), np.asarray(people)
    if len(train) == 0 or len(valid) == 0 or raw.shape != (len(people), len(people)):
        raise ValueError('Nonempty compatible training/validation positions required')
    a, b, vv = raw[np.ix_(train, train)].copy(), raw[np.ix_(valid, train)].copy(), raw[np.ix_(valid, valid)].copy()
    if within:
        left, right = centering(people[train]), centering(people[valid])
        a, b, vv = left @ a @ left, right @ b @ left, right @ vv @ right
    average = a.mean(axis=0)
    grand, cross_average = float(average.mean()), b.mean(axis=1)
    a = a - average[:, None] - average[None, :] + grand
    b = b - cross_average[:, None] - average[None, :] + grand
    diagonal = np.diag(vv) - 2 * cross_average + grand
    good_train, good_valid = np.diag(a) > 1e-10, diagonal > 1e-10
    sx, sz = np.sqrt(np.maximum(np.diag(a), 1e-10)), np.sqrt(np.maximum(diagonal, 1e-10))
    a, b = a / np.outer(sx, sx), b / np.outer(sz, sx)
    a[~good_train, :], a[:, ~good_train] = 0., 0.
    b[~good_valid, :], b[:, ~good_train] = 0., 0.
    return (a + a.T) / 2, b


def ridge(train_kernel, valid_kernel, target, people, alpha):
    target, people = np.asarray(target), np.asarray(people)
    if alpha <= 0 or not np.isfinite(alpha) or target.shape != (len(people),) or not np.isfinite(target).all():
        raise ValueError('Positive alpha and finite aligned training targets required')
    _, inverse, count = np.unique(people, return_inverse=True, return_counts=True)
    weight = 1 / count[inverse]
    weight /= weight.mean()
    scale = np.sqrt(weight)
    system = train_kernel * np.outer(scale, scale) + alpha * np.eye(len(target))
    coefficient = scale * cho_solve(cho_factor(system, lower=True), target * scale)
    return train_kernel @ coefficient, valid_kernel @ coefficient
