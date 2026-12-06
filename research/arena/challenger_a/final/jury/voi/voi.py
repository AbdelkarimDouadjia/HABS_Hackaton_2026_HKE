"""Value of additional evidence for a binary ordinal decision with abstention.

This is established statistical decision theory: the expected value of sample information (Raiffa & Schlaifer 1961;
Howard 1966). It is not a novelty claim. What we add is an application to the PhysioTrust measurement setting, with a
validity gate and explicit costs. See VOI_MATH.md for the proofs.

## Setup

| Symbol | Meaning |
|---|---|
| Y | binary outcome (1 = clip A is rated higher than clip B) |
| p | P(Y=1 \\| X), the current prediction probability |
| Z | additional evidence |
| p' | P(Y=1 \\| X, Z) |
| c | abstention cost, in (0, 1/2] |
| k | acquisition cost of Z |

Losses are 0 for a correct action, 1 for an incorrect action, and c for abstaining.

Bayes risk: r(p) = min(p, 1 - p, c). Value of evidence: V = r(p) - E[r(p') | X], and the policy acquires Z iff V > k.

## Action convention

The convention is identical to `ascent/math/decision_math.py:decision_loss`:

| Action | Condition |
|---|---|
| act | max(p, 1 - p) >= 1 - c |
| predict A | p >= 1/2 |
| abstain | otherwise |

## Evidence models

**Gaussian log-likelihood-ratio channel (`s` = separation, d').** The log-likelihood ratio is λ = log P(Z|Y=1)/P(Z|Y=0).
It is N(+s²/2, s²) under Y=1 and N(-s²/2, s²) under Y=0, so p' = sigmoid(logit p + λ). This is the coherent
version: E[p' | X] = p exactly. A naive symmetric N(0, s²) logit perturbation would violate that martingale property.

**Binary channel.** Z is a noisy copy of Y with P(Z = Y) = a in [1/2, 1]. Its evidence is bounded, so V can be exactly
zero.

## Quality gate

The quality gate (declared assumption, illustrative):

| State | Effect |
|---|---|
| `valid` | s is used as is |
| `degraded` | s is multiplied by `DEGRADED_FACTOR` |
| `invalid` | the measurement is rejected: Z is discarded and V = 0, so it can never justify its cost |
"""
from __future__ import annotations

import json
import math
from pathlib import Path

N_GRID = 4001          # trapezoid nodes for the Gaussian channel (mirrored exactly in demo/index.html)
HALF_WIDTH_SD = 12.0   # integrate lambda over mean +- 12 sd under each class
DEGRADED_FACTOR = 0.5  # declared, illustrative: a degraded signal halves the separation
EPS = 1e-12


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def risk(p: float, c: float) -> float:
    """Bayes risk of the optimal action at posterior p: min(p, 1 - p, c)."""
    return min(p, 1.0 - p, c)


def action(p: float, c: float) -> str:
    """decision_math.decision_loss convention: act iff max(p, 1-p) >= 1-c; choose A iff p >= 1/2."""
    if max(p, 1.0 - p) >= 1.0 - c:
        return "predict_A" if p >= 0.5 else "predict_B"
    return "abstain"


def phi_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def gaussian_expected_posterior_risk(p: float, s: float, c: float, n: int = N_GRID) -> dict:
    """E[r(p') | X] and the action distribution after evidence, by trapezoid quadrature over lambda.

    The class-conditional densities are integrated separately on their own grids. The result is deterministic and is
    mirrored line for line in the demo's JavaScript.
    """
    if s <= 0:
        a = action(p, c)
        return {"expected_risk": risk(p, c), "mean_posterior": p,
                "p_actions": {"predict_A": float(a == "predict_A"), "predict_B": float(a == "predict_B"),
                              "abstain": float(a == "abstain")}}
    l0 = logit(p)
    m = s * s / 2.0
    out_r, out_mean = 0.0, 0.0
    acts = {"predict_A": 0.0, "predict_B": 0.0, "abstain": 0.0}
    for prior_w, mu in ((p, m), (1.0 - p, -m)):
        lo, hi = mu - HALF_WIDTH_SD * s, mu + HALF_WIDTH_SD * s
        h = (hi - lo) / (n - 1)
        for i in range(n):
            lam = lo + i * h
            w = (0.5 if i in (0, n - 1) else 1.0) * h
            dens = math.exp(-0.5 * ((lam - mu) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))
            q = sigmoid(l0 + lam)
            ww = prior_w * w * dens
            out_r += ww * risk(q, c)
            out_mean += ww * q
            acts[action(q, c)] += ww
    return {"expected_risk": out_r, "mean_posterior": out_mean, "p_actions": acts}


def gaussian_expected_posterior_risk_closed(p: float, s: float, c: float) -> float:
    """Closed form: E[r(p')] = P(choose B, Y=1) + P(choose A, Y=0) + c * P(abstain)."""
    if s <= 0:
        return risk(p, c)
    l0, m, L = logit(p), s * s / 2.0, math.log((1.0 - c) / c)
    F = phi_cdf
    b1 = F((-L - l0 - m) / s)               # Y=1, posterior logit <= -L: choose B (wrong)
    a0 = F((-L + l0 - m) / s)               # Y=0, posterior logit >= +L: choose A (wrong)
    ab1 = F((L - l0 - m) / s) - b1          # Y=1, abstain
    ab0 = F((L - l0 + m) / s) - F((-L - l0 + m) / s)  # Y=0, abstain
    return p * b1 + (1.0 - p) * a0 + c * (p * ab1 + (1.0 - p) * ab0)


def binary_channel(p: float, acc: float, c: float) -> dict:
    """Bounded evidence: Z is a noisy copy of Y with P(Z = Y) = acc. Exact."""
    if acc <= 0.5:
        return {"V": 0.0, "expected_risk": risk(p, c), "posteriors": [p, p]}
    pz1 = p * acc + (1.0 - p) * (1.0 - acc)
    q1 = p * acc / pz1
    q0 = p * (1.0 - acc) / (1.0 - pz1)
    er = pz1 * risk(q1, c) + (1.0 - pz1) * risk(q0, c)
    return {"V": risk(p, c) - er, "expected_risk": er, "posteriors": [q0, q1],
            "actions_after": [action(q0, c), action(q1, c)]}


def effective_s(s: float, quality: str) -> float:
    if quality == "valid":
        return s
    if quality == "degraded":
        return s * DEGRADED_FACTOR
    if quality == "invalid":
        return 0.0
    raise ValueError(quality)


def decide(p: float, s: float, c: float, k: float, quality: str = "valid") -> dict:
    """One-step (myopic) acquisition decision. Every output is a mathematical consequence of the declared inputs.

    No output is a measured property of HABS participants.
    """
    if not (0 < p < 1 and 0 < c <= 0.5 and k >= 0 and s >= 0):
        raise ValueError("p in (0,1), c in (0,1/2], k >= 0, s >= 0 required")
    r0 = risk(p, c)
    se = effective_s(s, quality)
    if quality == "invalid":
        return {"current_action": action(p, c), "current_risk": r0, "upper_bound_value": r0, "V": 0.0,
                "acquire": False, "reason": "measurement_rejected_quality_gate",
                "p_actions_after": {"predict_A": float(action(p, c) == "predict_A"),
                                    "predict_B": float(action(p, c) == "predict_B"),
                                    "abstain": float(action(p, c) == "abstain")},
                "effective_s": 0.0}
    if r0 <= k:  # stopping bound: V <= r(p) <= k, so acquisition can never pay
        reason, acq = "stopping_bound_risk_le_cost", False
    else:
        reason, acq = None, None
    g = gaussian_expected_posterior_risk(p, se, c)
    v = r0 - g["expected_risk"]
    if acq is None:
        acq = v > k
        reason = "value_exceeds_cost" if acq else "value_not_above_cost"
    return {"current_action": action(p, c), "current_risk": r0, "upper_bound_value": r0, "V": v, "acquire": acq,
            "reason": reason, "p_actions_after": g["p_actions"], "effective_s": se}


def test_vectors() -> list[dict]:
    """Deterministic vectors for the demo self-check: inputs and the Python outputs."""
    cases = []
    for p in (0.5, 0.62, 0.8, 0.93):
        for s in (0.0, 0.5, 1.5, 3.0):
            for c in (0.2, 0.35, 0.5):
                for k, q in ((0.01, "valid"), (0.05, "degraded"), (0.0, "invalid")):
                    d = decide(p, s, c, k, q)
                    cases.append({"p": p, "s": s, "c": c, "k": k, "quality": q, "V": d["V"],
                                  "acquire": d["acquire"], "current_action": d["current_action"],
                                  "p_after_A": d["p_actions_after"]["predict_A"],
                                  "p_after_abstain": d["p_actions_after"]["abstain"]})
    return cases


if __name__ == "__main__":
    out = Path(__file__).with_name("voi_test_vectors.json")
    vec = test_vectors()
    out.write_text(json.dumps({"generator": "voi.py", "n_grid": N_GRID, "half_width_sd": HALF_WIDTH_SD,
                               "degraded_factor": DEGRADED_FACTOR, "vectors": vec}, indent=0), encoding="utf-8")
    print(f"wrote {len(vec)} vectors to {out.name}")
