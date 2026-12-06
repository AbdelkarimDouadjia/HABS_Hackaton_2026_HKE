# Paper outline (2–5 pages plus at least 2 figures, as the organizer guide requires)

> **Status note (5 Dec 2026, release):** this file belongs to the earlier `ascent` package and is kept as history. The authoritative entry point is `research/arena/challenger_a/release/START_HERE.md`. Where this file and the `final/jury` package disagree, the `final/jury` package and its receipts take precedence.

**Status:** draft outline for owner and team review. It uses actual results only and has not been submitted.

The review-ready PDF, its figures and slides are produced separately under `research/arena/challenger_a/final/jury/`
(paper, figures and slides workstream). This outline is the claim-level contract those artifacts must respect.

**Format source:** `docs/Hackathon_Guidelines.pdf`, section "Summary". The guide asks for a short research paper as a
PDF: an abstract, an introduction, methods (exact for the final submission), results and discussion; 2–5 pages,
plus at least two figures.

## Title (working)

**When does individual physiological evidence justify changing a Neuro-AI prediction, and how much evidence is
enough?**

## Abstract (≤ 200 words; every number traceable via `EVIDENCE_INDEX.md`)

> Using the HABS multimodal dataset (exposed, non-reserve populations; all results explanatory), we ask when
> individual evidence justifies changing an arousal prediction, and how much evidence makes it trustworthy.
>
> **Sufficiency.** Per-coordinate 90% intervals are marginally calibrated (0.912), but cover a query jointly only 52%
> of the time. A frozen session-fraction rule fixes this on the organizer mount: 90.8% [85.3%, 95.4%] of sessions have
> at least 80% of queries jointly covered, at 2.3× the width.
>
> **Individuality.** An apparent person × stimulus "taste" effect is reproduced to 45–61% by a personal rating slope.
> A scale-invariant ordering residue (+0.0071 [+0.0036, +0.0114]) stays below a predeclared 0.01 margin. Personal
> consistency improves log loss (+0.0081) without changing ordering (−0.00002).
>
> **Incremental value.** On 203 mounted participants, static clip physiology adds no ordering beyond personal history
> (−0.00003 [−0.0021, +0.0018]). An outcome-blind audit shows that a planned ≥ 12 s temporal design is infeasible,
> because the clips last about 10 s.
>
> Individual Neuro-AI claims need personal-scale and history comparators. Calibration gains and decision changes
> should be reported separately, and assurance should be joint.

## 1. Introduction (≈ 0.4 page)

**The problem.** An "individual response" gain can come from several quite different sources:

- stimulus identity;
- measurement gain;
- personal rating scale (a cardinal property);
- confidence or consistency;
- a genuine change in which clip a person rates higher (ordering).

Each is a legitimate kind of individual information, but they answer **different** questions. Only the last is an
individual *ordering* response. Personal magnitudes and confidence are individual too, and are not dismissed.

**Question:** when does additional individual physiological evidence justify changing a prediction, and how much
evidence is needed before the prediction is trustworthy?

**Contributions:** Parts I–IV in `EVIDENCE_INDEX.md`.

**Novelty limits:**

- The order-versus-confidence distinction is pre-empted by Kaplan-Damary, Oz & Stern (2026, *Psychometrika*).
- The value-of-information rule is classical decision theory (EVSI; Raiffa & Schlaifer 1961; Howard 1966).
- Our contribution is their application to individual-response Neuro-AI, with matched comparators, mounted evaluation
  and validity gates.

## 2. Methods (≈ 1.5 pages; exact for the final submission)

### 2.1 Data and roles

**Data used:** organizer labels and organizer-mounted eye-free raw physiology.

**Excluded:** the C1 reserve, masked targets and eye or pupil streams in every new analysis. Historical
pupil-conditioned populations are named as such (`EVIDENCE_INDEX.md`, "Modality eligibility").

**Folds:** person-disjoint outer folds, with two rules.

| Frame | Rule |
|---|---|
| Mounted (E22/E23C/E24C Part M) | participant codes ordered by the hex digest sha256(f"20261204:{pid}"), then assigned round-robin (rank mod 5) |
| Labels (Part L) | int(sha256(pid)) mod 5 |

**Exposure:** every population was exposed before these analyses.

### 2.2 Measurement validity and assurance

**What was examined:**

- gain identifiability (E13, E14);
- joint versus marginal conformal coverage (E16);
- session-fraction assurance with a frozen acceptance rule (E19, primary: participant-bootstrap lower bound ≥ 0.85);
- the exploratory acquisition frontier (E19 stage C);
- the trial-window information-time prefix test (E17). This is not a proof of streaming causality.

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

**Information time:** PH arms use physiology from both clips, so they are retrospective conditional predictions made
after clip b. They are not pre-viewing forecasts.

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

**RC can reorder.** RC multiplies only the stimulus term by e^a, while the position coefficient is refit separately.
It therefore **can** reorder pairs; a fold-0 witness is given in `ascent/math/MATH_ASCENT.md`. The strictly
direction-preserving arm is e^a·η_ref (`ascent/math/decision_math.py:eta_conf`).

**RT versus numeric T:** the two belong to different model families. Their difference is not a causal cost of
invariance.

### 2.6 Decision accounting and value of information

**Identity:** with matched pairs, Δaccuracy = correct reversals − incorrect reversals. A tie-extended version is given
in `ascent/math/MATH_ASCENT.md`.

**Ties:** counted as 0.5. This is a fractional-target convention.

**Decision loss:** abstaining costs 0.35 at a threshold of 0.65.

**Value of information:**

- Bayes risk r(p) = min(p, 1 − p, c), and V = r(p) − E[r(p′)], with 0 ≤ V ≤ r(p).
- V = 0 iff no evidence realisation changes the optimal action.
- Source: `final/jury/voi/VOI_MATH.md`. This is a mathematical demonstration, not an evaluated policy.

### 2.7 Temporal-physiology feasibility (E26C → E27C)

**The audit.** An outcome-blind duration audit read annotation times only, never rating values: 4,941 aligned non-C1
trials (`final/feasibility/DURATION_AUDIT_E26.json`). It showed that E26C's ≥ 12 s windows are unavailable.

**What follows.** E26C is preserved as an unexecuted historical candidate. Its successor E27C asks a different,
same-horizon question (arms T, S, O, P, P_DONOR) and has no result yet.

### 2.8 Mounted execution and verification

**The run:** dispatch commit `82b8c49`; its `physiotrust/` tree is identical to the frozen candidate `cc69bd8`.
Organizer run 47539671324.

**Verification:**

- SHA256SUMS checked;
- strict scorer `score_e24c/1`;
- trusted provenance envelope;
- the stable route restored.

**Device:** declared `cpu`; no CUDA claim.

E19 (run 47458157945) and E20 (run 47460183328) are recorded as scored in `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`.

## 3. Results (≈ 1.5 pages)

**R1, measurement and sufficiency (lead with the problem, then the positive result):**

- E16: joint 0.523 against marginal 0.912;
- E19: 0.908 [0.853, 0.954] of sessions meet the 80% joint target;
- the exploratory frontier: 7.44 vs 9.52 usable slots;
- the gain classes from E13 and E14.

**R2, scale confounding:**

- the E23C TASTE result;
- the SCALE_* share;
- E24C T − REF on labels and on the mounted population.

**R3, confidence versus ordering:**

- B2 − B1 (log loss +0.0128, accuracy −0.0002);
- RC − R0;
- the RT − RC decision-change decomposition, with 77.6% of the log-loss gain on unchanged pairs.

**R4, physiology:**

- E24C Part M: PH1 − T, PH1 − PH1S and PH0 − REF, with T − REF for scale;
- E20 (temporal EEG): practical gain excluded;
- E26C infeasibility audit;
- E27C: report only if it is completed, frozen, accepted and scored.

**Preserved failures:**

- E25C's rank-native RT is weaker than numeric T (model families differ);
- E22 is `inconclusive`;
- guided acquisition (A1) failed;
- E26C was infeasible as frozen.

## 4. Discussion (≈ 0.8 page)

1. **Reading individual-response gains:** they must be decomposed into scale, consistency and ordering, all of which
   are individual information answering different questions. Physiological "individual" claims need a history
   comparator.
2. **Sufficiency:** marginal calibration is not enough. Joint, session-level assurance is achievable for
   physiological coordinates, at about 2.3× width. Uncertainty bounds the value of more evidence but does not rank it.
3. **What the negative covers, and what it does not:**
   - **Covers:** the frozen static per-clip pipeline.
   - **Does not cover:** temporally ordered representations within the 10 s horizon (E27C excludes a 1-pt gain from within-window time order; 10-s horizon only), neural
     specificity, and physiology in general.
4. **Uncertainty:**
   - the CIs are conditional on fitted predictions;
   - full-pipeline fold-seed SD is about 0.0003 (E24C Part S);
   - all populations are exposed.
5. **For future HABS designs:**
   - longer or repeated within-person exposures, so that temporal and person × video effects become identifiable;
   - recorded gain or calibration metadata;
   - joint, not marginal, assurance targets;
   - preregistered decision and acquisition costs.

## Figures (at least 2 required)

The final figures are generated reproducibly in the paper workstream (`final/jury/`).

| Fig. | Concept | Source data |
|---|---|---|
| 1 | Measurement reliability and joint vs marginal uncertainty (E16 problem → E19 assurance) | `physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL`; `EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E19` |
| 2 | Scale confounding, and confidence versus ordering decomposition | `e23c`, `e24c` and `e25c` result files |
| 3 | Matched static (and, if run, temporal) incremental-value contrasts with CIs and the 0.01 margin | `e24c/mounted/SCORE_E24C.json`; E27C only if scored |
| 4 (if space) | Evidence acquisition and decision utility (VoI curve; E19 frontier) | `final/jury/voi/voi.py`; E19 ledger |

## Limitations box (verbatim in the paper)

- **Exposure:** every population is exposed, so no result is confirmatory or an independent external confirmation.
- **Mounted population:** it overlaps the labels population.
- **Bootstrap:** the CIs are conditional on fitted predictions.
- **E24C inner stacking:** it had a disclosed role-boundary limitation (P0 5.1). The witnesses quantify its effect
  with placeholder physiology only, which is not a worst-case bound.
- **Ties:** counted as 0.5, which is a fractional-target convention.
- **Unidentifiable:** person × video interaction, given 3 videos per theme and too few repeated cells.
- **Clip length:** about 10 s, which limits temporal physiology (ECG has about 11 beats per window; median 2 breath
  peaks).
- **Information time:** trial-window checks, not streaming causality. Physiology-pair predictions are retrospective
  conditional predictions.
- **E19 scope:** physiological coordinates only; it does not transfer to arousal ordering.
- **Judging eligibility:** no written organizer statement was found that post-30-Nov runs count for judging.

## CHANGELOG (OMEGA Final Ascension, 2026-12-05)

- **Reframed** around one question with four parts. E19 assurance is now in the abstract and in R1, as the principal
  positive result.
- **Folds:** replaced the incorrect blanket statement "sha256(pid) mod 5" with the two exact fold rules.
- **Individuality:** cardinal magnitude and confidence are acknowledged as individual information, answering
  different questions.
- **RC:** the "can reorder" correction is linked to the fold-0 witness. RT vs NT is a model-family difference, not a
  cost of invariance.
- **Additions:** the VoI method subsection (2.6) and the E26C → E27C feasibility subsection (2.7).
- **Wording:** retrospective-conditional wording for PH arms; trial-window (not streaming) information time.
- **Pending figures:** removed references to pending E26C numbers.
