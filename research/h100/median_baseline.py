"""MAE-consistent population baseline for the pre-video task (challenger M7-M9, see CHALLENGER_M7_FREEZE.md).

Same design (one-hot context + standardized numerics), ID weights, ridge alpha and normalization scale as
`calibration.common`; only the loss changes from squared to absolute error (at the IRLS fixed point the
effective penalty is alpha/2 relative to the L1 loss). Fitted by IRLS with sparse normal
equations so that it scales to the mounted training sets.
"""
import numpy as np
from scipy import sparse

from . import calibration as cal
from .ratings import CONTEXT_CATEGORICAL, CONTEXT_NUMERIC, columns, id_weights  # noqa: F401 (columns = reference design)

ITERATIONS = 15
EPS = 1e-3


def _weighted_ridge(xa, xat, y, w, alpha):
    """Weighted ridge on an intercept-augmented design (last column = 1, unpenalized); same minimizer as sklearn
    Ridge(alpha).fit(x, y, sample_weight=w)."""
    gram = (xat @ xa.multiply(w[:, None]).tocsc()).toarray()
    gram[np.diag_indices(xa.shape[1] - 1)] += alpha
    return np.linalg.solve(gram, xat @ (w * y))


def irls_median_sparse(x, y, w, alpha, iterations=ITERATIONS, eps=EPS, trace=None):
    x = sparse.csr_matrix(x)
    xa = sparse.hstack([x, sparse.csr_matrix(np.ones((x.shape[0], 1)))], format="csr")
    xat = xa.T.tocsr()
    beta = _weighted_ridge(xa, xat, y, w, alpha)
    for _ in range(iterations):
        r = np.abs(y - xa @ beta)
        new = _weighted_ridge(xa, xat, y, w / np.maximum(r, eps), alpha)
        step, beta = float(np.max(np.abs(new - beta))), new
    if trace is not None:
        trace.append(step)
    return beta


def _design(numeric):
    """Same transformers as ratings.columns, with a sparse one-hot block (identical values, sparse storage)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=True), CONTEXT_CATEGORICAL)],
        sparse_threshold=1.0)


def common_median(train, held, cfg, task, available):
    if task != "pre_video":
        raise ValueError("The median baseline is defined for the pre-video task only.")
    numeric = [name for name in CONTEXT_NUMERIC if name != "duration"]
    designs = {}

    def fit(source, outcome):
        outcome = np.asarray(outcome, float).reshape(len(source), -1)
        scale = outcome.std(axis=0)
        scale = np.where(scale > 1e-12, scale, 1.)
        key = hash(source.index.values.tobytes())
        if key not in designs:  # coordinates observed on the same rows share one design
            design = _design(numeric)
            xs = sparse.csr_matrix(design.fit_transform(source))
            designs[key] = (xs, sparse.csr_matrix(design.transform(held)), np.asarray(id_weights(source), float))
        xs, xh, w = designs[key]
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
