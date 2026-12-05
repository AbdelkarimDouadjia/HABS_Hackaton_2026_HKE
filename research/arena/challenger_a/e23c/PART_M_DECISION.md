# E23C Part M (mounted): does static physiology carry person × stimulus information?

**Frozen primary decision: `inconclusive`.**

**Physiology:** T1DC − T0DC = **−0.0026 [−0.0293, +0.0244]**.

**Ratings, secondary on this population:** theme-taste is `interaction_gain_supported`. TASTE − T0 = **+0.0628
[+0.0339, +0.0947]**, and TASTE − DRIFT = **+0.0480 [+0.0222, +0.0756]**.

## Provenance

| Item | Value |
|---|---|
| Protocol | `physiotrust/FREEZE_E23C.md` with A1–A3, all before the Part M outcome; LF sha256 `5b139a3f…` |
| Candidate code | `1971866`; code manifest `dabbe900…` |
| Route commit | `4345e3b`, reverted by `8d4fc69` |
| Hand-in route | `process.py` byte-identical to a03e78d after the revert |
| Workflow | run 47505095241, attempt 2 |
| Attempt 1 | failed at Azure OIDC login: no build, no organizer job; retried once as the freeze allows |
| Organizer job | `da8d0280…-20261205T093820-357973`, status ok, 6 min 00 s |
| Analysis stage | 57.6 s on CPU (device `cpu`) |
| Checksums | SHA256SUMS: both files OK |
| Strict scorer | `score_e23c/1` bound to `4345e3b`, organizer SHA256SUMS and the trusted provenance envelope (independent GO_TECHNICAL, technical consistency only): status **`scored`**, no problems. `SCORE_E23C.json` sha256 `c1deb0423681c550…` |
| Population | an exposed non-C1 mounted population (E20/E22): **explanatory**, not confirmatory |

## Population

- **Stage-0:** 203 IDs, 252 videos and 84 themes.
- **Query rows:** 11,337, with 0 unavailable predictions.
- **Quadruples:** 189,378 untied quadruples over 22,481 video pairs.
- **Exclusions:** 9,373 by the DRIFT window and 272 rating ties.

## Double-difference (DD) concordance (crossed participant × video bootstrap, 1,000 draws)

| Arm | DD concordance | E22-style within-video concordance (same rows) |
|---|---|---|
| CAL5 (norm + offset) | **0.5000** (identity, exact) | 0.5446 |
| T0 / T0DC (context) | 0.5077 / 0.5076 | 0.5134 / 0.5072 |
| T1 (context + static physiology) | 0.4975 | 0.5170 |
| **T1DC** (doubly centred physiology) | 0.5050 | 0.5011 |
| T1DC_SURR (1-step shifted physiology) | 0.4970 | 0.4873 |
| DRIFT (recency-matched ratings) | 0.5224 | 0.5334 |
| **TASTE** (same-theme earlier ratings) | **0.5705** | **0.5686** |

| Contrast | Mean | 95% CI |
|---|---|---|
| **T1DC − T0DC (primary)** | **−0.0026** | **[−0.0293, +0.0244]** |
| T1 − T0 | −0.0101 | [−0.0376, +0.0174] |
| T1DC − T1DC_SURR | +0.0081 | [−0.0211, +0.0360] |
| TASTE − T0 | +0.0628 | [+0.0339, +0.0947] |
| TASTE − T0DC | +0.0629 | [+0.0345, +0.0949] |
| TASTE − DRIFT | +0.0480 | [+0.0222, +0.0756] |
| DRIFT − T0 | +0.0148 | [−0.0166, +0.0461] |

**Controls:**

- **CAL5 identity:** exact, deviation 0.0.
- **Wrong-person support TASTE:** 0.4990 (SD 0.0029; 95% range [0.4933, 0.5039]). It passes.
- **A3 reporting rule:** not triggered, because the primary was not supported.

## What it means

1. **Physiology:** no person × stimulus signal is detectable in the tested static physiology.
   - **The estimates:** the point estimate is −0.003, and the 95% CI is ±0.027.
   - **What is not excluded:** a gain of +0.01. The DD design on 203 IDs and 252 videos is not precise enough for
     that.
2. **Ratings:** the same person's earlier same-theme ratings carry interaction information on this population.
   - **The contrasts:** TASTE − T0 = +0.063 [+0.034, +0.095], and TASTE − DRIFT = +0.048 [+0.022, +0.076].
   - **No head-to-head with physiology:** no TASTE − T1DC contrast was frozen, so none is claimed.
   - **Not a replication:** the 203 mounted IDs are a subset of the same 211 non-C1 IDs, with the same rating labels.
     This is a re-analysis on a subset, not an independent replication of Part L.
3. **What happens to static physiology across estimands (matched T1 − T0, descriptive):**
   - **Within-video:** +0.0036 (no CI).
   - **DD:** −0.0101 [−0.0376, +0.0174].
   - **Reading:** this provides **no evidence for** a stimulus-specific personal response in static physiology. It is
     compatible with the within-video gain reflecting person- or session-level state. The primary remains
     `inconclusive`.

## Qualitative design recommendation (no variance components were estimated)

**Why precision is limited:** the DD CI half-width for a physiology contrast is about 0.027 with 252 videos. Under
crossed random effects (Westfall, Kenny & Judd 2014), the CI depends on the number of **stimuli and themes**, not
only on participants.

**Two design changes could reduce the remaining ambiguity:**

1. **More stimuli within theme** (more than 3 siblings).
2. **A repeated-exposure subsample** of at least 2 exposures of the same video. This would make stable interaction
   separable from occasion noise, which it is not now: 8 multi-exposure cells exist in the mounted data.

## Limits

- **Scope:** static features only, and linear ridge.
- **Ratings, not feelings:** the outcome is self-reported arousal *ratings*.
- **Uncertainty:** CIs are conditional on the fitted predictions.
- **Exposure:** the population is exposed.
