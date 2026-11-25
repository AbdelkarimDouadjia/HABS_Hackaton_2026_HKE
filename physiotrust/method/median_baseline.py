# Generated from research/h100/median_baseline.py at 56bb131de33c by physiotrust/tools/vendor_method.py (eye-free fork).
# Do not edit by hand: change the generator and regenerate.
"""MAE-consistent population baseline for the pre-video task (challenger M7-M9, see CHALLENGER_M7_FREEZE.md).

Same design (one-hot context + standardized numerics), ID weights, ridge alpha and normalization scale as
`calibration.common`; only the loss changes from squared to absolute error (at the IRLS fixed point the
effective penalty is alpha/2 relative to the L1 loss). Fitted by IRLS with sparse normal
equations so that it scales to the mounted training sets.
"""
import numpy as np
import pandas as pd
from scipy import sparse

from . import calibration as cal
from .ratings import CONTEXT_CATEGORICAL, CONTEXT_NUMERIC, columns, fraction, id_weights  # noqa: F401 (columns = reference design)

ITERATIONS = 15
EPS = 1e-3
# M10: per-coordinate penalty grid and the cheaper iteration budget used only inside the nested selection.
ALPHA_GRID = (20., 100., 500., 2500., 1e4, 1e5)
SELECTION_ITERATIONS = 8


def _weighted_ridge(xa, xat, y, w, alpha):
    """Weighted ridge on an intercept-augmented design (last column = 1, unpenalized); same minimizer as sklearn
    Ridge(alpha).fit(x, y, sample_weight=w)."""
    gram = (xat @ xa.multiply(w[:, None]).tocsc()).toarray()
    gram[np.diag_indices(xa.shape[1] - 1)] += alpha
    return np.linalg.solve(gram, xat @ (w * y))


def _augment(x):
    xa = sparse.hstack([sparse.csr_matrix(x), sparse.csr_matrix(np.ones((x.shape[0], 1)))], format="csr")
    return xa, xa.T.tocsr()


def _irls_augmented(xa, xat, y, w, alpha, iterations=ITERATIONS, eps=EPS):
    beta = _weighted_ridge(xa, xat, y, w, alpha)
    for _ in range(iterations):
        beta = _weighted_ridge(xa, xat, y, w / np.maximum(np.abs(y - xa @ beta), eps), alpha)
    return beta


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


def select_alphas(train, cfg, folds=3, outcomes=None):
    """M10: per-coordinate penalty by nested recorded-ID CV on the complete-case training rows only (ID-balanced
    MAE; ties -> smaller alpha). No held, query or held-stimulus rows enter (caller passes training rows)."""
    # `outcomes` (M18): select only these coordinates, on rows complete on them; others are returned as NaN.
    selected = list(outcomes) if outcomes is not None else list(cal.OUTCOMES)
    strict = train.dropna(subset=selected)
    numeric = [name for name in CONTEXT_NUMERIC if name != "duration"]
    ids = sorted(strict.participant_id.unique(), key=lambda x: (fraction(x, cfg["seed"], "alpha-select"), x))
    fold = strict.participant_id.map({p: i % folds for i, p in enumerate(ids)}).to_numpy()
    y = strict[selected].to_numpy(float)
    sd = y.std(axis=0)
    y = y / np.where(sd > 1e-12, sd, 1.)
    loss = np.zeros((len(ALPHA_GRID), len(selected)))
    used = 0
    for k in range(folds):
        a, b = fold != k, fold == k
        if a.sum() < 30 or not b.any():
            continue
        used += 1
        design = _design(numeric)
        xa, xat = _augment(design.fit_transform(strict[a]))
        xh, _ = _augment(design.transform(strict[b]))
        w = np.asarray(id_weights(strict[a]), float)
        pid = strict.participant_id.to_numpy()[b]
        for gi, alpha in enumerate(ALPHA_GRID):
            for j in range(len(selected)):
                beta = _irls_augmented(xa, xat, y[a, j], w, alpha, SELECTION_ITERATIONS)
                loss[gi, j] += pd.Series(np.abs(y[b, j] - xh @ beta)).groupby(pid).mean().mean()
    # No usable selection fold -> all alphas equal the inherited penalty (M10 = M7); reported via `used`.
    chosen = np.array([ALPHA_GRID[i] for i in loss.argmin(axis=0)])
    if outcomes is None:
        return chosen, used
    full = np.full(len(cal.OUTCOMES), np.nan)
    full[[cal.OUTCOMES.index(c) for c in selected]] = chosen
    return full, used


def common_median(train, held, cfg, task, available, alphas=None):
    if task != "pre_video":
        raise ValueError("The median baseline is defined for the pre-video task only.")
    numeric = [name for name in CONTEXT_NUMERIC if name != "duration"]
    designs = {}

    def fit(source, outcome, coords):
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
            alpha = cfg["ridge_alpha"] if alphas is None else float(alphas[coords[j]])
            beta = irls_median_sparse(xs, outcome[:, j] / scale[j], w, alpha)
            pred[:, j] = xh @ beta[:-1] + beta[-1]
        return pred, scale

    if not available:
        predictions, scale = fit(train, train[cal.OUTCOMES].to_numpy(), list(range(len(cal.OUTCOMES))))
        return predictions, scale, dict.fromkeys(cal.OUTCOMES, len(train))
    predictions = np.full((len(held), len(cal.OUTCOMES)), np.nan)
    scales, counts = np.ones(len(cal.OUTCOMES)), {}
    for i, feature in enumerate(cal.OUTCOMES):
        observed = train.loc[train[feature].notna()]
        counts[feature] = len(observed)
        if len(observed) >= 30 and observed.participant_id.nunique() >= 2:
            p, s = fit(observed, observed[feature].to_numpy(), [i])
            predictions[:, i], scales[i] = p[:, 0], s[0]
    return predictions, scales, counts
