"""MAE-consistent population baseline for the pre-video task (challenger M7-M9, see CHALLENGER_M7_FREEZE.md).

Same design (one-hot context + standardized numerics), ID weights, ridge alpha and normalization scale as
`calibration.common`; only the loss changes from squared to absolute error. Fitted by IRLS with sparse normal
equations so that it scales to the mounted training sets.
"""
import numpy as np
from scipy import sparse

from . import calibration as cal
from .ratings import CONTEXT_CATEGORICAL, CONTEXT_NUMERIC, columns, id_weights

ITERATIONS = 15
EPS = 1e-3


def _weighted_ridge(x, y, w, alpha):
    """Weighted ridge with an unpenalized intercept (same minimizer as sklearn Ridge with sample_weight)."""
    xa = sparse.hstack([x, sparse.csr_matrix(np.ones((x.shape[0], 1)))], format="csr")
    xw = xa.multiply(w[:, None]).tocsr()
    gram = np.asarray((xa.T @ xw).todense())
    gram[np.diag_indices(x.shape[1])] += alpha
    return np.linalg.solve(gram, np.asarray(xw.T @ y).ravel())


def irls_median_sparse(x, y, w, alpha, iterations=ITERATIONS, eps=EPS):
    x = sparse.csr_matrix(x)
    beta = _weighted_ridge(x, y, w, alpha)
    for _ in range(iterations):
        r = np.abs(y - x @ beta[:-1] - beta[-1])
        beta = _weighted_ridge(x, y, w / np.maximum(r, eps), alpha)
    return beta


def common_median(train, held, cfg, task, available):
    if task != "pre_video":
        raise ValueError("The median baseline is defined for the pre-video task only.")
    numeric = [name for name in CONTEXT_NUMERIC if name != "duration"]

    def fit(source, outcome):
        outcome = np.asarray(outcome, float).reshape(len(source), -1)
        scale = outcome.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.)
        design = columns(numeric, CONTEXT_CATEGORICAL).fit(source)
        xs, xh = sparse.csr_matrix(design.transform(source)), sparse.csr_matrix(design.transform(held))
        w = np.asarray(id_weights(source), float)
        pred = np.empty((xh.shape[0], outcome.shape[1]))
        for j in range(outcome.shape[1]):
            beta = irls_median_sparse(xs, outcome[:, j] / scale[j], w, cfg["ridge_alpha"])
            pred[:, j] = xh @ beta[:-1] + beta[-1]
        return pred, scale

    if not available:
        predictions, scale = fit(train, train[cal.OUTCOMES].to_numpy())
        return predictions, scale, dict.fromkeys(cal.OUTCOMES, len(train))
    predictions = np.full((len(held), len(cal.OUTCOMES)), np.nan)
    scales, counts = np.ones(len(cal.OUTCOMES)), {}
    for i, feature in enumerate(cal.OUTCOMES):
        observed = train.loc[train[feature].notna()]
        counts[feature] = len(observed)
        if len(observed) >= 30 and observed.participant_id.nunique() >= 2:
            p, s = fit(observed, observed[feature].to_numpy())
            predictions[:, i], scales[i] = p[:, 0], s[0]
    return predictions, scales, counts
