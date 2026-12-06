# CHALLENGER_A final artifact

> **Update (OMEGA: E24C Part M mounted and E25C, 2026-12-05). This supersedes the E24C note below.**
>
> - **Physiology on the ordinal target (mounted, organizer run 47539671324):** the frozen label is
>   `physiology_ordering_meaningful_gain_excluded`.
>   - PH1 − T accuracy −0.00003 [−0.00207, +0.00179]; log loss −0.00005 [−0.00088, +0.00063].
>   - Static clip physiology adds no measurable individual ordering beyond rating history. This is a precise
>     negative: gains of ≥ 0.002 are excluded. See `e24c/mounted/PART_M_DECISION.md`.
> - **Fully rank-native pipeline (E25C, labels, exposed):** the frozen label is `inconclusive`.
>   - Personal ordinal theme history beyond a consistency-only (Kaplan-Damary) model: +0.0064 [+0.0029, +0.0105].
>   - Consistency improves log loss (+0.0081) while changing accuracy by only −0.00002 [−0.00028, +0.00024].
>     This is empirical, not guaranteed: the frozen RC arm can reverse decisions in principle
>     (`ascent/math/MATH_ASCENT.md`).
>   - **Preserved failure:** the invariant pipeline is weaker than the numeric reference T: log loss −0.0070
>     [−0.0124, −0.0014].
>   - See `e25c/PART_L_DECISION_E25C.md`.
>
> **Current one sentence:** in HABS ratings, population stimulus ordering dominates. Personal *confidence* is
> predictable but reorders almost nothing (empirically). Personal theme history reorders by under one point, in both numeric and
> rank-native form. Static clip physiology adds nothing measurable to individual ordering on the organizer-mounted
> population. Figure: `omega/OMEGA_figure.png`.

> **Update (E24C, 2026-12-05):** the E23C sentence below must be read with E24C.
>
> - **Scale share:** personal-slope predictors with no stimulus-specific personal information reach 45–61% of the
>   E23C taste DD gain (point ratios).
> - **What survives:** on a target invariant to every strictly increasing rating map, theme history improves
>   individual ordering by only +0.0071 [+0.0036, +0.0114]. The frozen label is `inconclusive` (below the 0.01
>   margin).
>
> **Current one sentence:** individual differences measured in rating *magnitudes* are largely response scale. Once
> scale is removed by an ordinal target, a small, non-zero, history-predictable individual ordering remains, and its
> practical size is unresolved. Physiology has not been tested on this target. Figure: `e24c/E24C_figure.png`.

## One sentence

On HABS ratings, once person, person × session and stimulus effects are cancelled exactly, a participant's own
earlier same-theme ratings carry person × stimulus information beyond context and beyond recency-matched drift,
while the tested static physiology shows **no detectable** person × stimulus information. Any claim of an individual
physiological response should therefore be tested against a rating-history reference, not only against context.

**Evidence status:** exposed non-C1 populations, so this is **explanatory, not confirmatory**. The mounted result
(203 IDs) is a re-analysis of a subset of the labels population (211 IDs), not an independent replication. No C1
reserve, masked target or eye stream was used.

## One figure

`e23c/E23C_figure.png` (sha256 `2eea8265…`): differences in double-difference (DD) concordance with 95% crossed
participant × video bootstrap CIs.

| Contrast | Population | Mean [95% CI] | Role |
|---|---|---|---|
| Rating taste − context | labels, 211 IDs | +0.077 [+0.045, +0.107] | Part L primary: `interaction_gain_supported` |
| Rating taste − recency-matched drift | labels | +0.027 [+0.004, +0.049] | Part L required second condition |
| Rating taste − context | mounted, 203 IDs | +0.063 [+0.034, +0.095] | Part M secondary |
| Rating taste − recency-matched drift | mounted | +0.048 [+0.022, +0.076] | Part M secondary |
| **Static physiology − context (doubly centred)** | mounted | **−0.003 [−0.029, +0.024]** | **Part M frozen primary: `inconclusive`** |
| Trial-aligned − 1-step-shifted physiology | mounted | +0.008 [−0.021, +0.036] | Part M secondary (A3 reporting rule) |

**Controls:**

- **Additive identity:** CAL5 (norm plus personal offset) scores exactly 0.5000 on DD.
- **Wrong-person support TASTE:** 0.4994 on labels and 0.4990 on mounted data.

## One experiment: E23C

- **Protocol:** `physiotrust/FREEZE_E23C.md`, with A1–A3 frozen before any Part M outcome. LF sha256 `5b139a3f…`.
- **Estimand:** D = (R_iv − R_iw) − (R_jv − R_jw).
  - **Participants:** i ≠ j, in the same fold.
  - **Videos:** v and w are different-theme query videos within one session of each participant.
  - **Score:** concordance of sign(D̂) with sign(D). Additive person, person × session and stimulus terms cancel
    exactly.
- **Arms:**
  - **Context:** T0 / T0DC.
  - **Static physiology:** T1 / T1DC, plus the shifted surrogate.
  - **Recency-matched drift:** DRIFT.
  - **Same-theme earlier ratings:** TASTE.
  - **Identity check:** CAL5.

## Reproducibility package

| Item | Location | Hash |
|---|---|---|
| Part L run (local CPU, labels) | `e23c/run_part_l.py`, `e23c/RUN_PART_L.txt` (code `7f6e4ae`) | results `49d789c2…` |
| Part M receipt (organizer job `da8d0280…-20261205T093820-357973`) | `e23c/E23C_PART_M_RESULTS.json` | `a13726f0…` |
| Part M strict score | `e23c/SCORE_E23C.json`: `score_e23c/1` status `scored`, no problems | `c1deb042…` |
| E22 strict verification | `E22_VERIFY_STRICT.json`: `verify_e22_strict/1` status `verified` | — |
| Decisions | `e23c/PART_L_DECISION.md`, `e23c/PART_M_DECISION.md`, `E22_CLOSURE.md` | — |
| Ledger | `e23c/LEDGER.md` (competitors and literature, with verification labels) | — |

**Reproduction commands:** see `REPRODUCTION.md`.

## What is *not* claimed

- **Emotion and identity:** no emotion decoding, and no stable biological identity.
- **Physiology:** no evidence of a physiological individual response. The DD design cannot exclude a gain of +0.01.
- **Other comparisons:** no head-to-head TASTE − T1DC contrast (it was not frozen), and no ranking claim.
