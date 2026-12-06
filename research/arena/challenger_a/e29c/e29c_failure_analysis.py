"""E29C post hoc failure analysis. Evidence class: SYNTHETIC; every explanation here is DERIVED and POST HOC.

This module does not edit `e29c_witness.py`, does not change any frozen prediction and does not relabel anything.
It recomputes the two frozen-prediction mismatches from the frozen code, explains them, adds a taxonomy of reference
corruption, constructs observationally equivalent scenario pairs (non-identifiability) with two-point lower bounds,
and checks which safeguards still work without identification. No participant data is read.

Run (from the worktree root):
  PYTHONDONTWRITEBYTECODE=1 python -B research/arena/challenger_a/e29c/e29c_failure_analysis.py
It writes E29C_FAILURE_ANALYSIS.json next to this file.

The analysis-only random stream ANALYSIS_SEED is new; E29C's own streams are reused unchanged (common random numbers).
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import integrate
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import e29c_witness as W  # noqa: E402  (frozen; imported, never edited)
from physiotrust import reference_stability as rs  # noqa: E402
from physiotrust.method.robust_rest_eb import laplace_eb_1d  # noqa: E402

ANALYSIS_SEED = 20261206          # post hoc analysis stream only (never used by the frozen campaign)
KAPPA = 5.0                       # PERSONAL: sum / (n + 5)
LAM = W.LAM_ROBUST                # ROBUST: laplace_eb_1d(prior 0, lam 4)
MISMATCHES = (("W2_SCALE", "ROBUST"), ("W5_DISTRIBUTION", "ROBUST"))
EXP_MEDIAN = math.log(2.0) - 1.0  # median of Exp(1) - 1


# ------------------------------------------------------------------------------------------------ frozen recompute
@lru_cache(maxsize=None)
def world() -> dict:
    return W.base_world()


@lru_cache(maxsize=None)
def cube(name: str) -> np.ndarray:
    """Reference cube (P, n, J) for a frozen witness or an analysis scenario (support values only)."""
    w = world()
    if name in W.WITNESSES and name != "W6_SUPPORT":
        return W.reference(w, name)
    if name == "W6_n2":
        return W.reference(w, "W0_CLEAN")[:, :2, :]
    if name == "GAIN_x2":       # unit/gain change on the support only; 2.0 keeps the arithmetic exact
        return 2.0 * (w["b"][:, None, :] + w["eps_ref"])
    raise ValueError(name)


@lru_cache(maxsize=None)
def estimates(name: str) -> dict:
    return W.estimate(cube(name))


def rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def recompute_mismatch(witness: str, arm: str) -> dict:
    """Recompute E, E0, G and the label exactly as e29c_witness.score/label do, plus the boundary numbers."""
    b, allc = world()["b"], list(range(W.J))
    w_idx = W.WITNESSES.index(witness)
    scored = W.score(estimates(witness), world(), allc, estimates("W0_CLEAN"), W.SEED + 1000 + w_idx)[arm]
    E = rmse(estimates(witness)[arm] - b)
    E0 = rmse(estimates("W0_CLEAN")[arm] - b)
    G = rmse(estimates(witness)["GLOBAL"] - b)
    harm_t, deg_t = W.HARM * G, W.DEGRADE * E0
    expected = sorted(W.EXPECTED[witness][arm])
    return {"witness": witness, "arm": arm, "expected_frozen": expected, "observed": W.label(arm, E, E0, G),
            "observed_via_score": scored["label"], "prediction_met": W.label(arm, E, E0, G) in expected,
            "E_rmse": E, "E0_rmse_clean": E0, "G_rmse_global": G,
            "harmful_threshold_1.05G": harm_t, "degraded_threshold_1.25E0": deg_t,
            "E_over_G": E / G, "E_over_E0": E / E0,
            "gap_to_harmful_threshold": harm_t - E, "gap_above_degraded_threshold": E - deg_t,
            "boot95_rmse_minus_global": scored["rmse_minus_global_boot95"]}


def error_decomposition(witness: str, arm: str) -> dict:
    """Empirical decomposition of theta_hat - b over all participant x coordinate cells (synthetic)."""
    b = world()["b"].ravel()
    th = estimates(witness)[arm].ravel()
    e = th - b
    slope = float(np.cov(th, b, ddof=0)[0, 1] / np.var(b))
    return {"mean_error_bias": float(e.mean()), "sd_error": float(e.std()), "rmse": rmse(e),
            "slope_theta_on_b": slope, "mean_abs_theta": float(np.abs(th).mean())}


# ------------------------------------------------------------------------------------------------ derived theory
def laplace_linearised(n: int, lam: float, f_med: float, m_off: float, tau: float = W.TAU) -> dict:
    """First-order (large-n, smooth-density) approximation of the shrunk median. DERIVED APPROXIMATION, not exact.

    Optimality: lam*theta = #(r > theta) - #(r < theta). With noise density f_med at its median m_off,
    E[sign sum] ~ 2 n f_med (b + m_off - theta), so theta ~ w (b + m_off + median noise), w = 2 n f / (lam + 2 n f).
    MSE ~ (1 - w)^2 tau^2 + w^2 m_off^2 + w^2 / (4 n f^2).
    """
    c = 2.0 * n * f_med
    w = c / (lam + c)
    shrink_bias2, loc_bias2, var = (1 - w) ** 2 * tau ** 2, w ** 2 * m_off ** 2, w ** 2 / (4 * n * f_med ** 2)
    mse = shrink_bias2 + loc_bias2 + var
    return {"weight_w": w, "predicted_mean_error": w * m_off, "shrinkage_bias2": shrink_bias2,
            "location_bias2": loc_bias2, "variance": var, "mse": mse, "rmse": math.sqrt(mse)}


def personal_theory(n: int, sigma: float, kappa: float = KAPPA, tau: float = W.TAU) -> dict:
    """Exact MSE of sum/(n + kappa) when r = b + noise, noise mean 0 and SD sigma, b ~ (0, tau^2). DERIVED."""
    w = n / (n + kappa)
    mse = (1 - w) ** 2 * tau ** 2 + n * sigma ** 2 / (n + kappa) ** 2
    return {"weight_w": w, "mse": mse, "rmse": math.sqrt(mse),
            "sigma_harm_crossover": math.sqrt(((W.HARM * tau) ** 2 - (1 - w) ** 2 * tau ** 2) * (n + kappa) ** 2 / n)}


def scale_sweep(scales: tuple) -> list[dict]:
    """POST HOC: W2 with other reference-noise multipliers s (same CRN). PERSONAL vectorised (= correction)."""
    w = world()
    b, e = w["b"], w["eps_ref"]
    G = rmse(b)
    out = []
    for s in scales:
        R = b[:, None, :] + s * e
        pers = R.sum(axis=1) / (R.shape[1] + KAPPA)
        rob = np.array([[laplace_eb_1d(R[i, :, j], 0.0, LAM) for j in range(W.J)] for i in range(W.P)])
        Ep, Er = rmse(pers - b), rmse(rob - b)
        out.append({"scale": float(s), "PERSONAL_rmse": Ep, "ROBUST_rmse": Er,
                    "PERSONAL_harmful": Ep > W.HARM * G, "ROBUST_harmful": Er > W.HARM * G})
    return out


# ------------------------------------------------------------------------------------------------ taxonomy
@dataclass(frozen=True)
class Scenario:
    name: str
    cube: str
    target: str          # "b", "b+pA" or "b+eta"
    description: str


SCENARIOS = (
    Scenario("clean", "W0_CLEAN", "b", "no corruption"),
    Scenario("contamination", "W3_SPARSE", "b", "10% of support values +8 (artefact; query clean)"),
    Scenario("genuine_within_person_variation", "W3_SPARSE", "b+pA",
             "same support as contamination, but the excursions are real and the query shares them"),
    Scenario("distribution_shift", "W5_DISTRIBUTION", "b", "support noise Exp(1)-1 (skewed), query Gaussian"),
    Scenario("unit_gain_change", "GAIN_x2", "b", "support recorded at gain 2, query at gain 1"),
    Scenario("insufficient_support", "W6_n2", "b", "n = 2 support values"),
    Scenario("session_to_session_variation", "W0_CLEAN", "b+eta",
             "clean support, query session level differs by eta ~ N(0, 0.5^2)"),
    Scenario("centre_instability", "W1_LOCATION", "b", "coherent +1 on every support value"),
    Scenario("scale_instability", "W2_SCALE", "b", "support noise SD x 3"),
)
ETA_SD, P_EXC, A_EXC = 0.5, 0.10, 8.0


def target(kind: str) -> np.ndarray:
    b = world()["b"]
    if kind == "b":
        return b
    if kind == "b+pA":
        return b + P_EXC * A_EXC
    if kind == "b+eta":
        return b + np.random.default_rng(ANALYSIS_SEED).normal(0.0, ETA_SD, b.shape)
    raise ValueError(kind)


def support_signature(R: np.ndarray) -> dict:
    """Observable support-only statistics, averaged over cells (no truth used)."""
    med = np.median(R, axis=1)
    mad = 1.4826 * np.median(np.abs(R - med[:, None, :]), axis=1)
    sd = R.std(axis=1, ddof=1) if R.shape[1] > 1 else np.zeros_like(med)
    with np.errstate(divide="ignore", invalid="ignore"):
        tail = np.where(mad > 0, sd / mad, np.nan)
        outl = np.where(mad > 0, np.max(np.abs(R - med[:, None, :]), axis=1) / mad, np.nan)
    return {"n_support": int(R.shape[1]), "mean_support_median": float(med.mean()),
            "mean_mean_minus_median": float((R.mean(axis=1) - med).mean()),
            "median_s_mad": float(np.median(mad)), "median_sd_over_s_mad": float(np.nanmedian(tail)),
            "median_max_dev_over_s_mad": float(np.nanmedian(outl))}


def mean_envelope_width(R: np.ndarray, kind: str, lam: float, budget: int = 1) -> float:
    widths = [rs.envelope(R[i, :, j], budget, prior=0.0, lam=lam, kind=kind).width
              for i in range(R.shape[0]) for j in range(R.shape[2])]
    return float(np.mean(widths))


def taxonomy() -> dict:
    out = {}
    for sc in SCENARIOS:
        R, est, t = cube(sc.cube), estimates(sc.cube), target(sc.target)
        G = rmse(est["GLOBAL"] - t)
        row = {"description": sc.description, "support_cube": sc.cube, "target": sc.target,
               "support_signature": support_signature(R),
               "mean_support_mean_minus_target": float((R.mean(axis=1) - t).mean()),
               "gate_open_rate": float(est["gate_open_rate"].mean()),
               "envelope_width_b1_PERSONAL": mean_envelope_width(R, "normal", KAPPA),
               "envelope_width_b1_ROBUST": mean_envelope_width(R, "laplace", LAM),
               "rmse": {a: rmse(est[a] - t) for a in W.ARMS}}
        row["harmful_vs_global"] = {a: row["rmse"][a] > W.HARM * G for a in ("PERSONAL", "ROBUST", "GATED")}
        row["best_arm"] = min(W.ARMS, key=lambda a: row["rmse"][a])
        out[sc.name] = row
    return out


# ------------------------------------------------------------------------------------------------ non-identifiability
@dataclass(frozen=True)
class Hypothesis:
    story: str
    support: np.ndarray      # observed support residuals (one coordinate)
    target: float            # optimal query correction under this story (oracle)


def _eps(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1.0, n)


def pair_coherent_offset(delta: float = 1.0, level: float = 0.3, n: int = 10, seed: int = ANALYSIS_SEED):
    """(a) sensor offset +delta on support only vs (b) genuine personal level +delta. Support law identical."""
    e = _eps(n, seed)
    a = Hypothesis("sensor offset on support; person level = level", (level + delta) + e, level)
    b = Hypothesis("genuine personal level = level + delta; no offset", (level + delta + 0.0) + e, level + delta)
    return a, b


def pair_session_shift(eta: float = 0.8, level: float = 0.3, n: int = 10, seed: int = ANALYSIS_SEED + 1):
    """(a) query session at the support level vs (b) query session level shifted by eta. Support identical."""
    e = _eps(n, seed)
    return (Hypothesis("query session = support session", level + e, level),
            Hypothesis("query session level shifted by eta", level + e, level + eta))


def pair_contamination_vs_heavy_tail(level: float = 0.3, n: int = 10, p: float = P_EXC, amp: float = A_EXC,
                                     seed: int = ANALYSIS_SEED + 2, force_one: bool = True):
    """(c) artefact excursions on support only vs (d) genuine excursions shared by the query (target + p*amp).

    Law statement: support = level + eps + amp*B, B iid Bernoulli(p), identical under (c) and (d).
    force_one=True fixes one realisation with exactly one excursion (clip 0) for a concrete example.
    """
    rng = np.random.default_rng(seed)
    e = rng.normal(0.0, 1.0, n)
    B = np.zeros(n) if force_one else (rng.random(n) < p).astype(float)
    if force_one:
        B[0] = 1.0
    s = level + e + amp * B
    return (Hypothesis("artefact (contamination); query clean", s.copy(), level),
            Hypothesis("genuine heavy-tailed person; query shares excursions", s.copy(), level + p * amp))


def pair_gain(level: float = 0.3, g: float = 2.0, n: int = 10, seed: int = ANALYSIS_SEED + 3):
    """(a) support at gain g, person level `level` vs (b) person level g*level with noise SD g. g = 2 keeps it exact."""
    e = _eps(n, seed)
    return (Hypothesis("unit/gain change on support (gain g)", g * (level + e), level),
            Hypothesis("genuine level g*level, noise SD g", g * level + g * e, g * level))


PAIRS = {"coherent_offset_vs_personal_level": pair_coherent_offset,
         "same_session_vs_session_shift": pair_session_shift,
         "contamination_vs_genuine_heavy_tail": pair_contamination_vs_heavy_tail,
         "gain_change_vs_genuine_level": pair_gain}


def support_rules(v: np.ndarray) -> dict:
    """Every support-only rule we have, applied to one coordinate (the real implementations)."""
    tile = np.tile(np.asarray(v, float)[:, None], (1, W.J))
    pers = float(W.personal(tile)[0])
    rob = float(laplace_eb_1d(v, 0.0, LAM))
    gate = bool(W.gate_open(v[:, None])[0])
    env_p = rs.envelope(v, 1, prior=0.0, lam=KAPPA, kind="normal")
    env_r = rs.envelope(v, 1, prior=0.0, lam=LAM, kind="laplace")
    return {"PERSONAL": pers, "ROBUST": rob, "GATED": pers if gate else 0.0, "GLOBAL": 0.0, "gate_open": gate,
            "env_PERSONAL": [env_p.lower, env_p.upper], "env_ROBUST": [env_r.lower, env_r.upper]}


def g_abs_regret(u: float, sigma_q: float) -> float:
    """E|u + sigma Z| - E|sigma Z| (absolute-error regret of an offset u, Gaussian query noise). Closed form."""
    if sigma_q == 0:
        return abs(u)
    z = u / sigma_q
    return sigma_q * math.sqrt(2 / math.pi) * (math.exp(-z * z / 2) - 1.0) + u * (2 * norm.cdf(z) - 1)


def g_abs_regret_quad(u: float, sigma_q: float) -> float:
    f = lambda x: (abs(u - x) - abs(x)) * norm.pdf(x, scale=sigma_q)  # noqa: E731
    val, _ = integrate.quad(f, -12 * sigma_q, 12 * sigma_q, points=[0.0, u], limit=200)
    return float(val)


def two_point_bounds(delta: float, tv: float = 0.0, sigma_q: float = 1.0) -> dict:
    """Le Cam two-point lower bounds on the max (over the two stories) oracle regret of ANY support-only rule.

    squared: inf_T max_h E(T - theta_h)^2 >= (1 - tv) delta^2 / 4   (tight at tv = 0: midpoint rule)
    absolute (noise-free target): >= (1 - tv) delta / 2
    absolute on a noisy query y = theta_h + sigma_q Z (Z symmetric): >= (1 - tv) g(delta / 2)
    """
    d = abs(delta)
    return {"delta": d, "tv": tv, "squared": (1 - tv) * d * d / 4, "absolute": (1 - tv) * d / 2,
            "absolute_noisy_query": (1 - tv) * g_abs_regret(d / 2, sigma_q), "sigma_q": sigma_q}


def direct_minimax(theta_a: float, theta_b: float, sigma_q: float = 1.0, grid: int = 20001) -> dict:
    """Brute force: min over constant decisions t of max_h loss, for the three losses (tv = 0, so T is a constant
    function of the common support; a randomised or data-dependent T cannot do better by the pointwise argument)."""
    lo, hi = min(theta_a, theta_b) - 1.0, max(theta_a, theta_b) + 1.0
    t = np.linspace(lo, hi, grid)
    sq = np.maximum((t - theta_a) ** 2, (t - theta_b) ** 2)
    ab = np.maximum(np.abs(t - theta_a), np.abs(t - theta_b))
    mid = 0.5 * (theta_a + theta_b)
    noisy_mid = max(g_abs_regret_quad(mid - theta_a, sigma_q), g_abs_regret_quad(mid - theta_b, sigma_q))
    return {"squared": float(sq.min()), "absolute": float(ab.min()), "argmin_squared": float(t[sq.argmin()]),
            "absolute_noisy_query_at_midpoint_quad": noisy_mid}


def equivalence() -> dict:
    out = {}
    for name, fn in PAIRS.items():
        a, b = fn()
        ra, rb = support_rules(a.support), support_rules(b.support)
        delta = b.target - a.target
        bounds, direct = two_point_bounds(delta), direct_minimax(a.target, b.target)
        regrets = {k: {"sq_regret_a": (ra[k] - a.target) ** 2, "sq_regret_b": (ra[k] - b.target) ** 2,
                       "max_sq_regret": max((ra[k] - a.target) ** 2, (ra[k] - b.target) ** 2)}
                   for k in ("PERSONAL", "ROBUST", "GATED", "GLOBAL")}
        out[name] = {"story_a": a.story, "story_b": b.story,
                     "support_bitwise_identical": bool(np.array_equal(a.support, b.support)),
                     "rule_outputs_identical": ra == rb, "target_a": a.target, "target_b": b.target,
                     "delta": delta, "rule_outputs": ra, "lower_bounds": bounds, "direct_minimax": direct,
                     "actual_rule_regrets": regrets}
    return out


# ------------------------------------------------------------------------------------------------ safeguards
def coherent_shift_envelope(v: np.ndarray, deltas=(0.0, 1.0, 3.0, 10.0), budget: int = 1) -> dict:
    """Under a coherent shift the envelope moves with the shift and its width barely changes; the gate is
    translation invariant. Normal-kind width change is bounded by |delta| * (kmax - kmin), k_m = m / (m + lam)."""
    n = len(v)
    D = min(budget, n - 1)
    k = [m / (m + KAPPA) for m in range(n - D, n + 1)]
    rows = []
    for d in deltas:
        ep = rs.envelope(v + d, budget, prior=0.0, lam=KAPPA, kind="normal")
        er = rs.envelope(v + d, budget, prior=0.0, lam=LAM, kind="laplace")
        rows.append({"delta": float(d), "PERSONAL_estimate": ep.estimate, "PERSONAL_width": ep.width,
                     "ROBUST_estimate": er.estimate, "ROBUST_width": er.width,
                     "gate_open": bool(W.gate_open((v + d)[:, None])[0])})
    return {"rows": rows, "normal_width_slope_bound": max(k) - min(k)}


def replacement_bound_check(n: int = 10, k: int = 2, trials: int = 2000, seed: int = ANALYSIS_SEED + 7) -> dict:
    """ROBUST moves at most 2k/lam when k support values are REPLACED by anything (derived; checked here).
    Proof sketch: F'(theta) = lam (theta - pi) - S(theta), S = sum of signs, nonincreasing; replacing k values
    changes S by at most 2k at every theta, and F' has slope >= lam, so the root moves at most 2k/lam."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    worst_personal = 0.0
    for _ in range(trials):
        v = rng.normal(0, 1, n)
        u = v.copy()
        u[rng.choice(n, k, replace=False)] = rng.normal(0, 1, k) * 10 ** rng.uniform(0, 4)
        worst = max(worst, abs(laplace_eb_1d(u, 0.0, LAM) - laplace_eb_1d(v, 0.0, LAM)))
        worst_personal = max(worst_personal, abs(u.sum() - v.sum()) / (n + KAPPA))
    return {"k_replaced": k, "bound_2k_over_lam": 2 * k / LAM, "worst_observed_ROBUST_shift": worst,
            "worst_observed_PERSONAL_shift": worst_personal, "trials": trials}


# ------------------------------------------------------------------------------------------------ report
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run() -> dict:
    mism = [recompute_mismatch(w, a) for w, a in MISMATCHES]
    dec = {f"{w}:{a}": error_decomposition(w, a) for w in ("W0_CLEAN", "W2_SCALE", "W5_DISTRIBUTION")
           for a in ("PERSONAL", "ROBUST")}
    f_norm = norm.pdf(0.0)
    theory = {"ROBUST:W0": laplace_linearised(W.N_REF, LAM, f_norm, 0.0),
              "ROBUST:W2": laplace_linearised(W.N_REF, LAM, f_norm / 3.0, 0.0),
              "ROBUST:W5": laplace_linearised(W.N_REF, LAM, 0.5, EXP_MEDIAN),
              "PERSONAL:W0_or_W5": personal_theory(W.N_REF, 1.0), "PERSONAL:W2": personal_theory(W.N_REF, 3.0),
              "ROBUST:W5_naive_unattenuated_median_bias_rmse":
                  math.sqrt(rmse(estimates("W0_CLEAN")["ROBUST"] - world()["b"]) ** 2 + EXP_MEDIAN ** 2),
              "ROBUST:large_scale_limit_rmse": math.sqrt(float(np.mean(world()["b"] ** 2)) + W.N_REF / LAM ** 2)}
    scales = (1.0, 2.0, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 24.0, 1e6)
    sweep = scale_sweep(scales)
    first_harm = {a: next((r["scale"] for r in sweep if r[f"{a}_harmful"]), None) for a in ("PERSONAL", "ROBUST")}
    v = _eps(W.N_REF, ANALYSIS_SEED + 5)
    return {"schema": "physiotrust.e29c_failure_analysis/1", "evidence_class": "synthetic",
            "status": "post hoc explanation; the 2 frozen predictions remain NOT MET; nothing relabelled",
            "provenance": {"freeze_sha256_lf": W.freeze_sha256(),
                           "e29c_results_sha256": _sha(HERE / "E29C_RESULTS.json"),
                           "e29c_witness_sha256": _sha(HERE / "e29c_witness.py"),
                           "analysis_script_sha256": _sha(Path(__file__)), "analysis_seed": ANALYSIS_SEED,
                           "python": platform.python_version(), "numpy": np.__version__},
            "mismatches": mism, "error_decomposition": dec, "derived_theory": theory,
            "posthoc_w2_scale_sweep": {"rows": sweep, "first_harmful_scale_on_grid": first_harm,
                                       "harm_threshold": W.HARM * rmse(world()["b"])},
            "taxonomy": taxonomy(), "observational_equivalence": equivalence(),
            "safeguards": {"coherent_shift_envelope": coherent_shift_envelope(v),
                           "robust_replacement_bound": replacement_bound_check()}}


def main() -> int:
    out = run()
    (HERE / "E29C_FAILURE_ANALYSIS.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n",
                                                     encoding="utf-8")
    print(json.dumps({m["witness"] + ":" + m["arm"]: [m["observed"], m["prediction_met"]]
                      for m in out["mismatches"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
