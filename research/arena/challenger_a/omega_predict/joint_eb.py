"""OMEGA-P1 joint (cross-modal) Gaussian empirical-Bayes correction (frozen in FREEZE_OMEGA_P1.md).

Units are M18 normalised residuals. A session's support clips r_t (J coordinates, NaN = missing) are modelled as
r_t = theta + e_t with theta ~ N(mu0, Sb) (mu0 = the M13 rest prior) and e_t ~ N(0, Sw). The posterior mean uses
only the observed coordinates of each clip, so missing modalities are handled exactly and observed modalities can
inform a missing one through the off-diagonal terms of Sb.

estimate()   Sb from the symmetrised cross-moment of (support mean - prior) and (query mean - prior) over training
             sessions; Sw from pooled within-session support deviations. Both are projected to the PSD cone, and
             their correlations are shrunk toward 0 with the Schafer-Strimmer intensity.
posterior()  theta = A^-1 b, A = Sb^-1 + sum_t P_t' Sw_OO^-1 P_t, b = Sb^-1 mu0 + sum_t P_t' Sw_OO^-1 r_tO.
"""
from __future__ import annotations

import numpy as np

RIDGE = 1e-4


def psd(m: np.ndarray, floor: float = 0.0) -> np.ndarray:
    m = (m + m.T) / 2.0
    w, v = np.linalg.eigh(m)
    return (v * np.maximum(w, floor)) @ v.T


def _shrink_corr(cov: np.ndarray, prods: list[tuple[int, int, np.ndarray]]) -> tuple[np.ndarray, float]:
    """Schafer-Strimmer correlation shrinkage toward the diagonal.

    prods: (j, k, per-unit products already standardised by sqrt(d_j d_k)). Returns (shrunk cov, lambda)."""
    d = np.diag(cov).copy()
    num = den = 0.0
    for j, k, w in prods:
        if d[j] <= 1e-12 or d[k] <= 1e-12 or w.size < 3:
            continue
        n = w.size
        r = cov[j, k] / np.sqrt(d[j] * d[k])
        num += n / (n - 1.0) ** 3 * float(np.sum((w - w.mean()) ** 2))
        den += r * r
    lam = 1.0 if den <= 1e-15 else float(min(1.0, max(0.0, num / den)))
    out = cov * (1.0 - lam)
    np.fill_diagonal(out, d)
    return out, lam


def estimate(sessions: list[dict], diagonal: bool = False, perm_blocks: list[list[int]] | None = None,
             rng: np.random.Generator | None = None) -> dict:
    """sessions: dicts with 'S' (support residuals, n x J), 'Q' (query residuals, m x J) and 'prior' (J).

    perm_blocks (negative control): coordinate blocks whose session labels are permuted independently, which keeps
    within-block structure and destroys between-block (cross-modal) offset covariance."""
    J = sessions[0]["prior"].size
    x = np.array([np.nanmean(s["S"], axis=0) - s["prior"] if s["S"].shape[0] else np.full(J, np.nan)
                  for s in sessions])
    y = np.array([np.nanmean(s["Q"], axis=0) - s["prior"] for s in sessions])
    if perm_blocks is not None:
        rng = rng or np.random.default_rng(0)
        for blk in perm_blocks:
            p = rng.permutation(len(sessions))
            x[:, blk] = x[p][:, blk]
            y[:, blk] = y[p][:, blk]
    # Sb: symmetrised cross-moment, pairwise complete
    c = np.zeros((J, J))
    for j in range(J):
        for k in range(J):
            ok = np.isfinite(x[:, j]) & np.isfinite(y[:, k]) & np.isfinite(x[:, k]) & np.isfinite(y[:, j])
            c[j, k] = 0.5 * float(np.mean(x[ok, j] * y[ok, k] + x[ok, k] * y[ok, j])) if ok.sum() >= 3 else 0.0
    sb = psd(c)
    db = np.diag(sb)
    prods_b = []
    for j in range(J):
        for k in range(j + 1, J):
            ok = np.isfinite(x[:, j]) & np.isfinite(y[:, k]) & np.isfinite(x[:, k]) & np.isfinite(y[:, j])
            if db[j] > 1e-12 and db[k] > 1e-12:
                w = 0.5 * (x[ok, j] * y[ok, k] + x[ok, k] * y[ok, j]) / np.sqrt(db[j] * db[k])
                prods_b.append((j, k, w))
    sb, lam_b = _shrink_corr(sb, prods_b)
    # Sw: pooled within-session covariance of support clips, pairwise complete
    num = np.zeros((J, J))
    dof = np.zeros((J, J))
    clip_prods: dict[tuple[int, int], list[float]] = {}
    for s in sessions:
        S = s["S"]
        for j in range(J):
            for k in range(j, J):
                ok = np.isfinite(S[:, j]) & np.isfinite(S[:, k])
                if ok.sum() < 2:
                    continue
                a = S[ok, j] - S[ok, j].mean()
                b = S[ok, k] - S[ok, k].mean()
                num[j, k] += float(a @ b)
                dof[j, k] += ok.sum() - 1.0
                if j != k:
                    clip_prods.setdefault((j, k), []).extend((a * b).tolist())
    sw = np.where(dof > 0, num / np.maximum(dof, 1.0), 0.0)
    sw = np.triu(sw) + np.triu(sw, 1).T
    sw = psd(sw)
    dw = np.diag(sw)
    prods_w = [(j, k, np.asarray(v) / np.sqrt(dw[j] * dw[k])) for (j, k), v in clip_prods.items()
               if dw[j] > 1e-12 and dw[k] > 1e-12]
    sw, lam_w = _shrink_corr(sw, prods_w)
    if diagonal:
        sb, sw = np.diag(np.diag(sb)), np.diag(np.diag(sw))
    rb = RIDGE * max(float(np.mean(np.diag(sb))), 1e-8)
    rw = RIDGE * max(float(np.mean(np.diag(sw))), 1e-8)
    sb_r = sb + rb * np.eye(J)
    sw_r = sw + rw * np.eye(J)
    return {"Sb": sb_r, "Sw": sw_r, "Sb_inv": np.linalg.inv(sb_r), "lambda_b": lam_b, "lambda_w": lam_w,
            "n_sessions": len(sessions)}


def posterior(S: np.ndarray, mu0: np.ndarray, est: dict) -> np.ndarray:
    """Posterior mean of the session offset from support residuals S (n x J, NaN = missing)."""
    A = est["Sb_inv"].copy()
    b = A @ mu0
    sw = est["Sw"]
    for row in np.atleast_2d(S):
        o = np.isfinite(row)
        if not o.any():
            continue
        wi = np.linalg.inv(sw[np.ix_(o, o)])
        A[np.ix_(o, o)] += wi
        b[o] += wi @ row[o]
    return np.linalg.solve(A, b)


def theory_mse_ratio(est_full: dict, n: int) -> float:
    """Gaussian offset-MSE ratio (trace) of the full posterior versus the per-coordinate (diagonal-gain) posterior,
    both evaluated under the full model with n complete support clips. < 1 means cross-modal information helps."""
    sb, sw = est_full["Sb"], est_full["Sw"]
    J = sb.shape[0]
    full = np.linalg.inv(np.linalg.inv(sb) + n * np.linalg.inv(sw))
    kd = np.diag(np.diag(sb) / (np.diag(sb) + np.diag(sw) / n))
    i_k = np.eye(J) - kd
    diag = i_k @ sb @ i_k.T + kd @ (sw / n) @ kd.T
    return float(np.trace(full) / np.trace(diag))
