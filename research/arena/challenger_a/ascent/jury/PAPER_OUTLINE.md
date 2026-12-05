# Paper outline (2–5 pages plus at least 2 figures, as the organizer guide requires)

**Status:** draft for owner and team review. It uses actual results only and has not been submitted.

**Format source:** `docs/Hackathon_Guidelines.pdf`, section "Summary". The guide asks for a short research paper as a
PDF: an abstract, an introduction, methods (exact for the final submission), results and discussion; 2–5 pages,
plus at least two figures.

## Title (working)

**What individual evidence can justify: response scale, confidence and the static physiological increment in HABS
arousal ratings**

## Abstract (≤ 200 words; every number traceable via `EVIDENCE_INDEX.md`)

> We ask when individual-level evidence, such as personal rating history or physiology, justifies changing an
> individualized arousal prediction, using the HABS multimodal dataset (exposed, non-reserve populations; results are
> explanatory).
>
> First, personal 90% intervals for physiological coordinates are marginally calibrated (0.912), but all coordinates
> of a query are covered jointly only 52% of the time.
>
> Second, an apparent person × stimulus "taste" effect in ratings (double-difference concordance +0.077) is
> reproduced to 45–61% by a personal rating slope that carries no stimulus-specific information. On a target invariant
> to every strictly increasing rating map, the individual-ordering residue is +0.0071 accuracy [+0.0036, +0.0114],
> below a predeclared 0.01 margin.
>
> Third, personal consistency improves log loss (+0.0081) while leaving ordering accuracy unchanged (−0.00002). In
> the history model, 77.6% of the log-loss gain comes from pairs whose decision does not change.
>
> Fourth, on the organizer-mounted population (203 participants, 200,423 pairs), static clip physiology adds no
> ordering accuracy beyond personal history: −0.00003 [−0.0021, +0.0018]. A gain of ≥ 0.002 is excluded for this
> pipeline.
>
> Individual Neuro-AI claims should therefore be tested against personal-scale and history comparators, and reported
> separately as calibration gains and decision changes.

## 1. Introduction (≈ 0.4 page)

**The problem:**

- An "individual response" gain can come from four quite different things:
  - stimulus identity;
  - measurement gain;
  - personal rating scale;
  - confidence (consistency).
- Of these, only a change in the predicted ordering would be an individual stimulus response.

**Question:** what can the available HABS data identify, and does static physiology add individual ordering
information beyond the strongest legitimate rating-history reference?

**Contributions:** the four principal results in `EVIDENCE_INDEX.md`.

**Novelty limit:**

- The order-versus-confidence distinction is pre-empted by Kaplan-Damary, Oz & Stern (2026, *Psychometrika*).
- Our contribution is its application to individual-response Neuro-AI, with matched comparators and mounted
  evaluation.

## 2. Methods (≈ 1.5 pages; exact for the final submission)

### 2.1 Data and roles

**Data used:** organizer labels plus organizer-mounted eye-free raw physiology.

**Excluded:** the C1 reserve, masked targets and eye or pupil streams.

**Folds:** person-disjoint outer folds, sha256(pid) mod 5.

**Exposure:** every population was exposed before these analyses.

### 2.2 Measurement

**What was examined:**

- gain identifiability (E13, E14);
- joint versus marginal conformal coverage (E16);
- the information-time prefix test (E17).

### 2.3 Double-difference (DD) estimand (E23C)

**Estimand:** D = (R_iv − R_iw) − (R_jv − R_jw). It cancels additive person, session and stimulus effects.

**Arms:**

- TASTE: same-theme history;
- DRIFT: recency-matched history;
- SCALE_ROLL and SCALE_SUP: personal slope only.

### 2.4 Scale-invariant ordering target (E24C)

**Outcome:** within-session pairwise orders of clips at position ≥ 10.

**Arms:**

| Arm | Content |
|---|---|
| B0 | population norm |
| REF | B0 plus context |
| LAG | time-matched history |
| T | personal theme history |
| B2 | personal slope |
| PH0 / PH1 | physiology added |
| PH1S | causal lag surrogate |

**Inference:**

- participant-equal weights;
- crossed participant × video bootstrap with 1,000 draws, conditional on fitted predictions;
- a donor control.

### 2.5 Rank-native pipeline (E25C)

**Representation:** within-session dense ranks only. The full pipeline is invariant to per-session strictly
increasing maps (proved, and tested bit-exactly).

**Model components:**

- a tie-split Bradley–Terry population model (θ_v = η_theme + δ_v);
- Kaplan-Damary multiplicative consistency;
- per-clip ordinal theme residuals.

**Precise statement of the RC arm:**

- RC multiplies only the stimulus term by e^a, while the position coefficient is refit separately.
- RC therefore **can** reorder pairs in principle; it is not direction-preserving.
- A strictly direction-preserving consistency arm would multiply the entire reference logit. This is being
  documented separately in `ascent/math/`.

### 2.6 Decision accounting

**Identity:** with matched pairs and strict predictions, the accuracy difference equals the share of corrected
decisions minus the share of introduced errors.

**Ties:** ties are counted as 0.5. This is a fractional target, not a three-category likelihood.

**Decision loss:** abstaining costs 0.35 at a threshold of 0.65.

### 2.7 Mounted execution and verification

**The run:** dispatch commit `82b8c49`; its `physiotrust/` tree is identical to the frozen candidate `cc69bd8`.
Organizer run 47539671324.

**Verification:**

- SHA256SUMS checked;
- strict scorer `score_e24c/1`;
- trusted provenance envelope;
- the stable route restored, with the tree identical to `8d4fc69`.

**Device:** declared `cpu`; no CUDA claim.

## 3. Results (≈ 1.5 pages)

**R1, measurement:** Fig. 1 (panel 1 of the demo), with the E16 joint-coverage numbers.

**R2, scale confounding:**

- the E23C TASTE result;
- the SCALE_* share;
- E24C T − REF on labels and on the mounted population.

**R3, confidence versus ordering:**

- B2 − B1 (log loss +0.0128, accuracy −0.0002);
- RC − R0;
- the RT − RC decision-change decomposition (Fig. 2).

**R4, physiology:** E24C Part M PH1 − T, PH1 − PH1S and PH0 − REF, with T − REF for scale (Fig. 3, or the OMEGA
figure).

**Preserved failures:**

- E25C's rank-native RT is weaker than numeric T (log loss −0.0070 [−0.0124, −0.0014]);
- E22 is `inconclusive`;
- guided acquisition failed (A1).

## 4. Discussion (≈ 0.8 page)

1. **Reading individual-response gains:** they must be decomposed into scale, consistency and ordering.
   Physiological "individual" claims need a history comparator.
2. **What the negative covers, and what it does not:**
   - **Covers:** the frozen static per-clip pipeline. The precise negative is scoped to it.
   - **Does not cover:** temporal representations (E26C was pending at the time of writing), neural specificity, and
     physiology in general.
3. **Uncertainty:**
   - the CIs are conditional on fitted predictions;
   - full-pipeline fold-seed SD is about 0.0003 (E24C Part S);
   - all populations are exposed.
4. **For future HABS designs:**
   - repeated within-person exposures, to identify person × video effects;
   - recorded gain or calibration metadata;
   - joint, not marginal, assurance targets;
   - preregistered decision costs.

## Figures (at least 2 required)

| Fig. | Content | Source |
|---|---|---|
| 1 | Measurement: marginal versus joint coverage, and the gain-invariance classes | `evidence.json`. To be rendered from the demo data block, or a new figure script under `ascent/jury/` |
| 2 | Decision-change decomposition: changed versus unchanged pairs, and the log-loss split | `e25c/E25C_PART_L_RESULTS.json:analysis.decision_changes` |
| 3 | Forest plot: E25C contrasts and the E24C mounted PH1 − T (existing figure) | `research/arena/challenger_a/omega/OMEGA_figure.png` (from `omega/make_omega_figure.py`) |
| S1 | E23C DD concordance | `research/arena/challenger_a/e23c/E23C_figure.png` |
| S2 | E24C labels | `research/arena/challenger_a/e24c/E24C_figure.png` |

## Limitations box (verbatim in the paper)

- **Exposure:** every population is exposed, so no result is confirmatory.
- **Mounted population:** it overlaps the labels population.
- **Bootstrap:** the CIs are conditional on fitted predictions.
- **E24C inner stacking:** it had a disclosed role-boundary limitation (P0 5.1). The witnesses quantify its effect
  with placeholder physiology only, which is not a worst-case bound.
- **Ties:** counted as 0.5, which is a fractional-target convention.
- **Unidentifiable:** person × video interaction, given 3 videos per theme and too few repeated cells.
- **Judging eligibility:** no written organizer statement was found that post-30-Nov runs count for judging.
