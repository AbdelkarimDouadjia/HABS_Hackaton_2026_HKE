# Technical defense: backup answers for jury questions

> **Status note (5 Dec 2026, release):** this file belongs to the earlier `ascent` package and is kept as history. The authoritative entry point is `research/arena/challenger_a/release/START_HERE.md`. Where this file and the `final/jury` package disagree, the `final/jury` package and its receipts take precedence.

**Format:** each answer is at most 120 words and cites committed files. Paths are relative to
`research/arena/challenger_a/` unless they start with `physiotrust/`.

**Status:** draft for owner and team review.

## 1. Why are negative results valuable?

The organizer guide states that "a well-supported negative result... can be as strong" as a successful model
(`docs/Hackathon_Guidelines.pdf`, "Selecting the winner").

Our negative is **precise**, not underpowered. On the mounted population, PH1 − T accuracy is −0.00003 [−0.0021,
+0.0018]. That excludes any gain of 0.002 or more, a fifth of our predeclared 1-point margin, while the same design
detects history's +0.0081 (`e24c/mounted/SCORE_E24C.json`).

It tells HABS where *not* to look for individual ordering signal: static per-clip summaries. It does not cover
physiology in general.

## 2. What is genuinely original?

**Not original:**

- the confidence-versus-ordering distinction (Kaplan-Damary, Oz & Stern 2026; `omega/LEDGER_OMEGA.md`);
- the basic decision identities.

**Original:** applying them to individual-response Neuro-AI with matched, mounted comparators.

- **Scale confound:** we show that a personal-slope predictor reproduces 45–61% of an apparent taste interaction
  (`e24c/PART_L_DECISION.md`).
- **Fully rank-native pipeline:** a pipeline invariant to per-session monotone maps, with bit-exact tests
  (`e25c/test_e25c.py`).
- **Precise negative:** a mounted, strictly scored negative for static physiology beyond history.
- **Evidence instrument:** every displayed metric carries its population, comparator, class and source
  (`ascent/jury/DEMO/index.html`).

## 3. What does the strongest baseline accomplish?

**The baseline:** T, the population norm plus context plus the participant's own earlier same-theme ratings.

**What T adds:**

- on labels, ordering accuracy 0.7088, +0.0071 over REF (`e24c/PART_L_DECISION.md`);
- on the mounted population, +0.0081 [+0.0041, +0.0129].

**Against the rank-native alternative:** numeric T beats the rank-native RT on log loss by 0.0070 [0.0014, 0.0124]
(`e25c/E25C_PART_L_RESULTS.json`).

**Why it matters for physiology:** physiology must beat T, not chance. Population stimulus ordering alone already
reaches about 0.70 accuracy (B0).

## 4. Why are hundreds of thousands of pairs not independent observations?

Each participant contributes many pairs, and each video appears in many pairs. Errors are therefore correlated
within participants and within videos.

**What we do:**

- weight each participant equally;
- resample participants *and* videos (a crossed bootstrap, 1,000 draws);
- in E25C, pool personal residuals per clip, so the effective count is the number of clips, not the c(c − 1)/2 pairs.

The effective sample is about 200 people × 252 videos, not 382,248 pairs. Our intervals (about ±0.002 to ±0.004) are
correspondingly wider than naive pair-level intervals would be (`physiotrust/e24c_ordinal.py:crossed`).

## 5. Why is the population exposed?

**Why it is unavoidable:** the non-C1 labels and mounted populations were analysed in earlier experiments (E3–E23C)
before these questions were frozen. Freezing a new protocol cannot make an analysed population fresh again.

**How we treat it:** every result is labelled explanatory. The mounted population (203 IDs) overlaps the labels
population (211 IDs), so it is not a replication.

**What we did not do:** use the C1 reserve or masked targets. Those are the only untouched data, and the rules forbid
new selection on them (`AGENTS.md`).

## 6. What remains unidentifiable?

- **Person × video interaction:** there are only 3 videos per theme and few repeated person × video cells. Theme
  level is the finest we can identify (`e25c/FREEZE_E25C.md` M4).
- **Confidence versus additive personal ordering:** α_i and an unrestricted g_i(a, b) are not separately
  identified. We restrict g to theme level by assumption.
- **The source of slope reproducibility:** for `clean_2_2_relative` we cannot tell arousal reactivity from theme
  affinity or gain (E18).
- **Item-specific response processes** (Luo et al. 2026): these are not removed by rank invariance.

## 7. Why does an invariant target not imply an invariant algorithm?

**E24C's target** (within-session pairwise order) is invariant to strictly increasing rating maps.

**E24C's pipeline is not.** Cardinal population norms and ridge-on-deviation targets change under such maps. A
3-participant counterexample moves the norms and flips 189–344 of 9,470 predictions (`e24c/p0_audit/P0_DISPOSITION.md`
5.2; `P0_WITNESSES.json`).

**E25C** removes this by using only per-session dense ranks. It is bit-identical under any per-session monotone map
(`e25c/test_e25c.py`).

**A caution, not a cost estimate:** the rank-native RT is weaker than numeric T (log loss −0.0070 [−0.0124,
−0.0014]). However, the two use different model families (Bradley–Terry on dense ranks vs ridge on numeric
deviations). The difference is therefore **not** a causal cost of invariance. Discarding magnitudes is one plausible
contributor among several.

## 8. Why is confidence different from ordering?

Scaling the stimulus difference by a personal α > 0 changes how *sure* a prediction is, not which clip is predicted
higher. It changes ordering only through competing terms.

**The data agree:**

- RC − R0 log loss +0.0081, accuracy −0.00002 [−0.00028, +0.00024];
- B2 − B1 log loss +0.0128, accuracy −0.0002.

**A precision caveat:** our RC arm rescales only the stimulus term, while the position term is refit. It is therefore
not strictly direction-preserving, and it reorders rarely, not never. A fold-0 witness reverses R0's decision.

The strictly direction-preserving arm is e^a·η_ref, since sign(e^a·η) = sign(η), with proof and tests in
`ascent/math/`.

**Individual information is not only ordering:** confidence and personal magnitudes are individual information too.
They answer different questions from ordering.

## 9. What information arrives after viewing?

| Arm | Information used |
|---|---|
| T, LAG, REF | ratings given before clip a only (pos < pos_a) |
| PH arms | physiology recorded during both clips |

**PH arms:** this is a post-clip-b horizon, and it is disclosed (`e24c/p0_audit/P0_DISPOSITION.md` 5.4).

**Physiology windows:** they end 0.05 s before the clip end. Target ratings never enter features.

**Wording:** pair predictions that use physiology from both clips are *retrospective conditional predictions* made
after clip b. They are not pre-viewing forecasts.

**Extraction:** it is trial-window-local. Zeroing every sample from the first query onwards left all 190 calibration
rows bit-identical (E17, `physiotrust/evidence.json`). This is a trial-window test, **not** a proof of
sample-by-sample streaming causality. ECG and respiration filtering is zero-phase within each clip crop.

**Disclosed risk:** the EDA pre-onset baseline (2 s before onset) can overlap the previous rating period.

## 10. What does H100 execution actually establish?

**It establishes:** that the frozen code ran on the organizer's mounted data, with an organizer receipt whose
checksums we verified and which our strict scorer accepted (run 47539671324).

**It does not establish:** GPU or CUDA use. E24C Part M declared device `cpu`, and a job named "run on a GPU" is not
evidence. Nor does it establish any speed benefit.

**Resources:** about 2.0 of 40 GPU-hours had been consumed, according to `habs status` as recorded in
`e24c/mounted/RUN_RECORD_E24C.txt`.

**What the value is:** the mounted, provenance-bound evaluation, not the hardware.

## 11. How does this help HABS?

HABS's public material describes audience-level creative comparison and human-aware adaptation. For that use, our
evidence suggests the following.

1. **Population stimulus ordering is the strong, transferable signal:** B0 is about 0.70 accuracy.
2. **Personal confidence is predictable but does not reorder.** Treat it as calibration.
3. **Individual "preference" claims from static physiology are not supported** beyond history.
4. **Personal intervals need joint, not marginal, guarantees.**

We make no claim about HABS's proprietary indicators.

## 12. Which findings transfer to future experimental design?

- **Repeated exposures:** record repeated within-person exposures of the same videos and themes, so person × video
  effects become identifiable.
- **Gain metadata:** log amplifier gain and calibration. Gain silently changes 6 of 10 targets.
- **Comparators:** compare every personal model against personal-scale, time-matched and wrong-person controls.
- **Separate reporting:** report calibration gains and decision changes separately, with a prespecified decision
  cost.
- **Freezes:** push them before outcomes; the server-side push log proves the timing.
- **A reserve:** keep an untouched confirmation population.

## 13. What would independent confirmation require?

- an unexposed population (not C1 without organizer approval, and not any population analysed here);
- the frozen code and manifests unchanged (`cc69bd8` for E24C, `f609ffa` for E25C);
- the same estimands, tie convention and margin;
- ideally, an organizer-run evaluation with the strict scorer and an independent replication team.

Until then, every result here remains explanatory.

## 14. Why did you not run your temporal-physiology experiment (E26C)?

**The problem:** E26C required windows of at least 12 s, but HABS clips last about 10 s.

**The evidence:** an outcome-blind audit read annotation times only and no ratings, on 4,941 aligned non-C1 trials.

- Every trial is declared at 10.0 s.
- The physical median is 10.25 s and the maximum 11.60 s.
- Zero trials qualify (`final/feasibility/DURATION_AUDIT_E26.json`).

Running E26C would have produced "no support", which is not evidence that temporal information is useless.

**What we did instead:** we preserved E26C unexecuted and designed a same-horizon successor (E27C). That successor has
no result yet.

**How it was caught:** an independent referee spotted that our tests used 30 s synthetic clips, and the audit
confirmed it before any dispatch.

## 15. What is your strongest positive result?

**E19 session-fraction assurance**, on the organizer mount (run 47458157945, scored).

- **The problem it solves:** per-coordinate intervals are well calibrated (0.912) but cover a whole query only 52% of
  the time (E16).
- **The result:** with a frozen session-level rule, 0.908 [0.853, 0.954] of sessions have at least 80% of their
  queries jointly covered.
- **The price:** about 2.3× the width.
- **Scope:** it concerns physiological coordinates and does not transfer to arousal ordering
  (`EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E19`).

## 16. Is your value-of-information rule new?

**No.** V = r(p) − E[r(p′)] is the classical expected value of sample information (Raiffa & Schlaifer 1961;
Howard 1966).

**What we add:**

- its application with a validity gate and explicit abstention and acquisition costs;
- a proof that V = 0 whenever evidence cannot change the action;
- a working offline demonstrator (`final/jury/voi/VOI_MATH.md`; `final/jury/demo/index.html`).

**What has not been done:** it has not been evaluated as an acquisition policy on HABS data. That would need
calibrated pre-posterior predictions and declared costs.

## 17. Why did guided acquisition fail, and why is VoI different?

**A1** gave extra calibration clips to the sessions with the highest *uncertainty*. It failed on C2 and H100.

**Why VoI differs:** uncertainty r(p) is only an **upper bound** on the value of evidence. Value depends on whether
the evidence can move the decision across a boundary. Example: a query at p = 0.5 with weak evidence is worth almost
nothing (2.6·10⁻⁵), while one at p = 0.8 with strong evidence is worth 0.153.

**What we do not claim:** that VoI would have succeeded where A1 failed. The endpoints differ (MAE of coordinates vs
risk of an ordinal decision).

## 18. How exactly were folds assigned?

**Mounted frames** (`physiotrust/e22_calibration.py:frame`, seed 20261204): participant codes are sorted by the hex
digest of sha256("20261204:" + pid), then dealt round-robin into 5 folds (rank mod 5).

**Labels frames** (`calibration_boundary.py:54`): fold = int(sha256(pid)) mod 5.

**Fold-seed sensitivity (Part S):** fold = int(sha256(f"{s}:{pid}")) mod 5 over 10 or 20 seeds. The SD of the full
pipeline is about 0.0003.

## CHANGELOG (OMEGA Final Ascension, 2026-12-05)

- **§7:** the rank-native vs numeric difference is a model-family difference, not a causal cost of invariance.
- **§8:** added the fold-0 witness and the strictly direction-preserving arm. Individual information includes magnitude
  and confidence.
- **§9:** added retrospective-conditional wording, and stated that the checks are trial-window, not streaming.
- **§14–§18 added:** E26C infeasibility; E19 as the principal positive result; VoI novelty limits; A1 vs VoI; exact
  fold assignment.
