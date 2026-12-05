# Presentation narrative: 10 slides plus 4 backup (recorded PowerPoint)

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

**Timing:** about 60–75 s per slide, 10–12 minutes in total. Adjust to the actual time limit once it is confirmed (it
was not found in the repository).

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

## 3. Measurement and personalization

**On the slide:** demo panel 1.

- Marginal coverage 0.912 against joint coverage 0.523.
- 6 of 10 targets are gain-sensitive.

**Speaker notes:**

- Personal intervals are calibrated per coordinate and beat one-size intervals (interval score 7.44 vs 7.85). Yet
  all coordinates of a query are covered together only half the time.
- Gain changes 6 of 10 targets, so we declare a gain range.
- Source: E13, E14, E16 and REL-H100-B5.

## 4. Predictive uncertainty and joint assurance

**On the slide:** demo panel 5, with the "Do not transfer" box.

**Speaker notes:**

- For measured coordinates, the session-fraction assurance met its frozen acceptance rule: at least 80% of a
  session's queries are jointly covered in 0.908 [0.853, 0.954] of sessions.
- It was reported from organizer run 47458157945.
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

- A personal-consistency model improves log loss by about 0.008 and accuracy by about 0.
- The personal history model changes 6.1% of decisions. Accuracy gain = corrected − newly wrong =
  3.314 − 2.675 = 0.639 points.
- Most of its log-loss gain is confidence, not ordering.
- The confidence/ordering distinction itself is due to Kaplan-Damary et al. (2026). We apply it to Neuro-AI.

## 7. Static physiological incremental-value boundary

**On the slide:** the hero chart, PH1 − T.

**Speaker notes:**

- The comparison ran on the organizer mount: 203 participants, 200,423 pairs.
- Physiology from both clips, compared with the strongest personal history: −0.00003 [−0.0021, +0.0018].
- History itself adds +0.0081.
- This is a precise negative for our frozen static pipeline, not for physiology in general.
- The verification chain: checksums verified, strict scorer `scored`, trusted provenance, and the main route
  restored.

## 8. Temporal physiology (E26C)

**On the slide:** "E26C pending". **No numbers.** Show the design only if it was frozen and accepted before
recording.

**Speaker notes:**

- Placeholder. Present an actual result only if E26C completed with a frozen protocol, independent acceptance and a
  verified receipt.
- Otherwise say: "untested; this is the next question".

## 9. Evidence-supported operational demonstration

**On the slide:** a screen recording of `ascent/jury/DEMO/index.html`, about 45 s.

**Speaker notes:**

- Each panel names its population, comparator, evidence class and source file.
- Opening "Provenance" shows the source key.
- It works offline and holds no participant data.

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
  - an overclaim that "consistency never reorders" (corrected).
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
- PH arms use physiology recorded during both clips, a post-clip-b horizon, which is disclosed;
- E17 prefix test: 0 of 190 calibration rows changed.

### B4. Preserved failures

**Content:**

- the rank-native pipeline is weaker than numeric T (log loss −0.0070 [−0.0124, −0.0014]);
- E22 is `inconclusive`;
- guided acquisition failed;
- the E22 shift-4 control anomaly;
- the E24C inner-stacking role-boundary disclosure.
