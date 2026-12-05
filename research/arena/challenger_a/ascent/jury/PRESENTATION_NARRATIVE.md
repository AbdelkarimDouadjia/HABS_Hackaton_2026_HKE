# Presentation narrative: 10 slides plus 4 backup (recorded PowerPoint)

> **Status note (5 Dec 2026, release):** this file belongs to the earlier `ascent` package and is kept as history. The authoritative entry point is `research/arena/challenger_a/release/START_HERE.md`. Where this file and the `final/jury` package disagree, the `final/jury` package and its receipts take precedence.

**Status:** draft for owner and team review. The human team must present and defend it. Numbers come only from
`EVIDENCE_INDEX.md`.

**Organizer guidance:** `docs/Hackathon_Guidelines.pdf`, section "Powerpoint presentation". The organizers want to
learn how we got there:

- what confused us;
- what took longer than expected;
- where AI tools helped, and where they could not be relied on;
- our biggest learning;
- what we would do with 4 more weeks.

Slide 10 and backup slide B1 cover these.

**Timing:**

- The kick-off deck states the 14 Dec Grand Final format: "Pitches: 10 min + 5 min of questions" (local kick-off PDF,
  sha256 prefix `31df06721247bc7d`).
- At 60 s per slide, the 10 main slides fit 10 minutes.
- The length of the *recorded* PowerPoint for the written submission is not stated in the guide (UNVERIFIED).

---

## 1. Why trusting individualized Neuro-AI is hard

**On the slide:**

- four boxes: stimulus, measurement, personal scale, consistency;
- one arrow to "individual stimulus response".

**Speaker notes:**

- A model that "personalizes" can win for four reasons that are not individual stimulus responses:
  - the clip itself;
  - the amplifier gain;
  - how a person uses the rating slider;
  - how consistently they follow the crowd.
- We built PhysioTrust to separate these before claiming an individual response.

## 2. What the HABS data can identify

**On the slide:** the data roles and their counts.

- 211 participants with labels; 203 on the organizer mount; 252 videos; 84 themes (3 videos per theme).
- The C1 reserve, masked targets and eye streams are excluded.

**Speaker notes:**

- With 3 videos per theme and few repeated person × video cells, person × video interaction is not identifiable.
  The finest level we can identify is theme-level individual ordering.
- Every population was exposed, so the results are explanatory.

## 3. Measurement and personalization (the problem)

**On the slide:** demo panel 1.

- Marginal coverage 0.912 against joint coverage 0.523.
- 6 of 10 targets are gain-sensitive.

**Speaker notes:**

- Personal intervals are calibrated per coordinate and beat one-size intervals (interval score 7.44 vs 7.85). Yet
  all coordinates of a query are covered together only half the time.
- Gain changes 6 of 10 targets, so we declare a gain range.
- Source: E13, E14, E16 and REL-H100-B5.

## 4. The positive result: joint assurance holds (E19)

**On the slide:** a big number, 90.8%, with its interval and the "Do not transfer" box.

**Speaker notes:**

- Slide 3 showed the problem: marginal intervals cover a whole query only about half the time.
- E19 fixes it with a frozen session-level rule. In 0.908 [0.853, 0.954] of sessions, at least 80% of the queries
  are jointly covered. The frozen acceptance rule needed a lower bound of at least 0.85, and every query had a finite
  interval.
- **The price:** intervals are 2.3× wider.
- **Exploratory:** adaptive stopping used 7.44 instead of 9.52 calibration slots (K10). This is a point estimate,
  not established at equal quality.
- **Source:** organizer run 47458157945, scored (acceptance ledger `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`).
- We do not transfer this guarantee to arousal ordering. It has not been calibrated or evaluated there.

## 5. The scale-confounding challenge

**On the slide:** demo panel 2, the first chart: TASTE against the personal-slope arms.

**Speaker notes:**

- Same-theme history seemed to reveal individual taste: +0.077 DD concordance.
- A personal rating slope, which carries no stimulus-specific information, reproduces 45–61% of that gain (point
  ratios).
- On an ordering target invariant to any monotone rescaling of ratings, the residue is +0.0071 [+0.0036, +0.0114],
  below our predeclared 1-point margin. That margin is neither met nor excluded.

## 6. Individual confidence versus ordering

**On the slide:** demo panel 4: 93.9% of decisions unchanged; the 3.31% / 2.67% split; 77.6% of the log-loss gain
on unchanged pairs.

**Speaker notes:**

- Individual information is not only ordering. Personal magnitude and confidence are individual too; they answer
  different questions.
- A personal-consistency model improves log loss by about 0.008 and accuracy by about 0.
- The personal history model changes 6.1% of decisions. Accuracy gain = corrected − newly wrong =
  3.314 − 2.675 = 0.639 points.
- Most of its log-loss gain is confidence, not ordering.
- The confidence/ordering distinction itself is due to Kaplan-Damary et al. (2026). We apply it to Neuro-AI.

## 7. Static physiological incremental-value boundary

**On the slide:** the hero chart, PH1 − T.

**Speaker notes:**

- The comparison ran on the organizer mount: 203 participants, 200,423 pairs.
- Physiology from both clips is a retrospective conditional prediction made after clip b, not a forecast.
- Physiology from both clips, compared with the strongest personal history: −0.00003 [−0.0021, +0.0018].
- History itself adds +0.0081.
- This is a precise negative for our frozen static pipeline, not for physiology in general.
- The verification chain: checksums verified, strict scorer `scored`, trusted provenance, and the main route
  restored.

## 8. Temporal physiology: a feasibility finding (E26C → E27C)

**On the slide:** "Clips last 10 s". Show the duration histogram summary: declared 10.0 s for 4,941 of 4,941; physical
median 10.25 s, maximum 11.60 s; 0 trials ≥ 12 s.

**Speaker notes:**

- Our planned temporal test (E26C) needed windows of at least 12 s.
- An independent referee flagged the risk. Our outcome-blind audit of annotation times, which read no ratings,
  confirmed that no trial qualifies. We therefore did not run E26C.
- It also showed that six cardiac bins would leave 95.7% of ECG windows with a bin of fewer than 2 beats, and that a
  window holds about 2 breaths.
- The successor E27C asks whether *time order within the same 10 s* adds anything beyond matched static and
  order-insensitive summaries.
- Present an E27C number **only** if it completed with a frozen protocol, independent acceptance and a verified
  receipt. Otherwise say: "frozen, not yet run".

## 9. Should we measure more? (working demonstrator)

**On the slide:** a screen recording of `final/jury/demo/index.html`, about 45 s.

**Speaker notes:**

- Move the prior probability, the evidence strength and the costs. The page shows when extra evidence can change the
  decision, its expected value V, and the upper bound r(p).
- Set the signal quality to "invalid" and the measurement is rejected.
- The decision panel is labelled "Mathematical demonstration". The real-data panel shows only measured aggregates,
  each with its source file and sha256.
- The page re-computes 144 reference vectors from `voi.py` on load.
- It works offline and holds no participant data. The older evidence demo, `ascent/jury/DEMO/index.html`, remains
  available as backup.

## 10. Recommendations for HABS research, and what we learned

**On the slide:** four recommendations and one learning.

**Recommendations:**

1. Test every individual-response claim against personal-scale and history comparators.
2. Report decision changes separately from calibration gains.
3. Record amplifier gain, and target joint (not marginal) assurance.
4. Design repeated within-person exposures, so person × video effects become identifiable.

**Speaker notes:**

- **Biggest learning:** our most exciting early result, the taste interaction, was largely response scale.
- **With 4 more weeks:** an unexposed confirmation population and a frozen temporal-physiology test.

---

## Backup slides

### B1. How we got there (the organizer's process questions)

**Speaker notes:**

- **What confused us:** why consistency-only models improve log loss. The answer: confidence is not ordering.
- **What took longer than expected:** mounted provenance, meaning freezes, checksums, strict scorers and restoring
  the route.
- **Where AI tools helped:** implementation, adversarial audits and fixtures.
- **Where they could not be relied on:** independent auditors caught real errors:
  - a vacuous permutation control (fixed before E25C ran);
  - a wrong-formula tie field (disclosed);
  - an overclaim that "consistency never reorders" (corrected with a fold-0 witness);
  - a temporal design (E26C) whose tests used 30 s synthetic clips while real clips last 10 s. The referee caught it,
    and an outcome-blind audit confirmed it before any dispatch.
- **Every claim was re-checked against committed files.**

### B2. Strongest baseline and controls

**Content:**

- the B0 → REF → T hierarchy;
- LAG (time-matched);
- wrong-person donor history (against REF: mounted −0.0039, labels −0.0032; both pass);
- the PH1S lag surrogate (weak; disclosed);
- the E25C history-theme shuffle (passes).

### B3. Information time

**Content:**

- T uses only history before clip a;
- PH arms use physiology recorded during both clips. They are retrospective conditional predictions after clip b,
  not forecasts;
- E17 prefix test: 0 of 190 calibration rows changed. This is a trial-window test, not proof of sample-by-sample
  streaming causality.

### B4. Preserved failures

**Content:**

- the rank-native pipeline is weaker than numeric T (log loss −0.0070 [−0.0124, −0.0014]). The model families
  differ, so this is not a causal cost of invariance;
- E26C was infeasible as frozen, because clips last about 10 s;
- E22 is `inconclusive`;
- guided acquisition failed;
- the E22 shift-4 control anomaly;
- the E24C inner-stacking role-boundary disclosure.

---

## CHANGELOG (OMEGA Final Ascension, 2026-12-05)

- **Timing:** added the verified Grand Final format (10 min plus 5 min of questions, kick-off deck). The recorded
  PowerPoint length remains unverified.
- **Slide 4:** rewritten as the principal positive result (E19), following the slide 3 problem.
- **Slide 8:** now reports the E26C outcome-blind infeasibility audit. E27C is pending, with no numbers. (Superseded 2026-12-05: deck slide 8 now shows the strict-scored E27C result, gain excluded.)
- **Slide 9:** points to the working value-of-evidence demonstrator `final/jury/demo/index.html`.
- **Wording:** added retrospective-conditional wording for physiology pairs, trial-window (not streaming)
  information time, the model-family caveat for rank-native vs numeric, and the note that magnitude and confidence are
  individual information too.
- **B1:** added the E26C duration mistake and how it was detected.
