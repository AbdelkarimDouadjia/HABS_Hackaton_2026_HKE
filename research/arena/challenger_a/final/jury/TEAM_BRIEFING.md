# Team briefing: what we did, what it shows, and how to defend it

**For:** the human members of Team 30 before the recording and a possible Grand Final (14 Dec; "Pitches: 10 min + 5
min of questions", kick-off deck).
**Drafted by:** an AI agent (Claude Code) on 2026-12-05, from committed files. Every number below has a file path.

> **Authorship and roles are the team's decision.** This briefing does not assign authorship, work allocation or
> speaking roles, and it does not describe any person's contribution. The team decides and approves these. See
> `AI_PROVENANCE.md` for what the AI did.

## 1. The question, in one sentence

**When does an individual's physiological evidence justify changing a prediction about how they will respond to a
video, and how much evidence is enough?**

We ask this rather than "can we decode emotion?" for three reasons:

1. The data support it. Ratings are personal and ordinal, clips last about 10 s, and many sessions are short.
2. It is what a measurement company needs to decide: when to trust a shared model, when to use a person's own data,
   and when to say "not enough evidence".
3. A negative answer is informative. The guide says "a well-supported negative result or a careful account of a
   limitation can be as strong as a successful model".

## 2. What each experiment shows

| ID | Endpoint | Result (95% intervals as recorded in each source) | What it means | Source |
|---|---|---|---|---|
| **E16** | Joint coverage of all coordinates of a query at nominal 90% | marginal 0.912 [0.903, 0.921]; **joint 0.523** [0.490, 0.558] | Intervals that look calibrated one coordinate at a time fail for the whole query | `physiotrust/evidence.json:HABS-E16-SPLIT-CONFORMAL` |
| **E19** (principal positive) | Share of sessions with ≥ 80% of queries jointly covered (frozen bar: lower bound ≥ 0.85) | **0.908 [0.853, 0.954]**, 109 sessions, 4,195 queries; width ratio 2.32 | A session-level guarantee is achievable, at more than twice the interval width | `EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E19` |
| E19-C (exploratory) | Usable calibration slots per session | adaptive 7.44 vs fixed K10 9.52 (point estimates, no interval) | Suggests adaptive stopping could save slots. "Fewer slots at equal quality" is **not** established | same file, `stage_c_*` |
| E20 | Within-video ordering concordance, T3 − T2 (temporal EEG surprisal) | +0.00015 [−0.00469, +0.00650], label `practical_gain_excluded` | Higher-order EEG temporal structure adds nothing practical | same file, `mounted_executions.E20` |
| **E24C** | Ordering accuracy, PH1 − T (static clip physiology vs the strongest personal history) | **−0.0000348 [−0.00207, +0.00179]**, label `physiology_ordering_meaningful_gain_excluded` | Once the person's rating history is used, clip physiology adds no meaningful ordering | `e24c/mounted/SCORE_E24C.json` |
| E24C | T − REF (history vs reference) | +0.00813 [+0.00406, +0.01290] | The baseline we beat ourselves against is itself strong | same, `primary.T_vs_REF` |
| E24C Part L | Slope-only predictors vs T0 | 45–61% of the "taste" gain (point ratios, no CI) | Part of what looks like taste is personal use of the rating scale | `e24c/PART_L_DECISION.md` |
| **E25C** | RC − R0 accuracy; RT − RC accuracy and decision loss | RC − R0 −0.00002 [−0.00028, +0.00024] with log loss +0.0081; RT − RC +0.0064, decision loss +0.0056 [+0.0030, +0.0083]; 77.6% of the log-loss gain on unchanged pairs; label `inconclusive` | Personal scaling changes confidence, not order. Most "gain" is calibration, not new decisions | `e25c/E25C_PART_L_RESULTS.json` |
| **E26 audit** | Clip durations, outcome-blind | 4,941 trials; median 10.25 s, max 11.60 s; **0 trials ≥ 12 s** | Our E26C temporal design could not run on real clips; it was stopped before dispatch | `final/feasibility/DURATION_AUDIT_E26.json` |
| E27C | Same-horizon temporal order vs static summaries | **Gain excluded** for both frozen questions: P − O (u) +0.11 pt [−0.31, +0.57]; P − T −0.04 pt [−0.37, +0.23]. Strict scorer: scored, scientific | Say: "time order within a 10-s clip adds no ordering of a useful size"; never "physiology is useless" (10-s horizon, exposed population) |
| VoI | Value of new evidence for a decision | Mathematics with 16 passing tests; **untested on HABS data** | Explains *why* E24C/E25C look the way they do; a policy proposal, not a result | `final/jury/voi/` |

**Populations:** the mounted and labels populations were seen during development ("exposed"). None of these results is
an independent external confirmation. Say this before the jury does.

## 3. Why the strongest baseline matters

The easiest way to "find" a physiological effect is to compare against a weak baseline. Our baseline **T** uses each
person's own past ratings, and it already beats the reference by +0.0081. Physiology had to add something *beyond* T.
It did not (E24C). If we had compared against a population average instead, physiology would have looked useful only
because it carries some of the same personal information that history carries.

**One-line defence:** "We gave our own idea the hardest opponent we could build, and we report that it lost."

## 4. What the negative results establish

- **E24C:** the accuracy interval [−0.0021, +0.0018] shows that static clip physiology does not meaningfully improve
  ordering beyond personal history on this population. That is a bounded null, not an absence of evidence: the interval excludes a meaningful gain.
- **E20:** the same holds for higher-order EEG temporal structure, as a separate estimand.
- **E25C:** "personalisation" can improve log loss while changing almost no decisions. Metrics must be chosen for
  the decision the business makes.
- **E26 audit:** with clips of about 10 s, designs that need ≥ 12 s of signal cannot be tested. This is a design
  constraint for HABS studies, found before spending compute.

## 5. Where AI helped, where it made mistakes, and how we caught them

AI agents wrote most of the code and drafts. Their mistakes were caught by tests, independent read-only auditors and
data checks, not by trusting the agent.

| Mistake | How it was detected | Record |
|---|---|---|
| **Overclaim:** RC was described as never changing an ordering | A constructed fold-0 witness showed RC can reverse R0's decision, because the position term is refit | commit `65707da`; `TECHNICAL_DEFENSE.md` §8 |
| **Hash blocker in E25C:** the freeze note quoted a module hash that did not match the run | The independent auditor refused acceptance. The cause was line endings: one hash was of the Windows CRLF working file, the other of the LF-normalised committed file. Read-only git checks resolved it | `e25c/PART_L_DECISION_E25C.md` (Blocker #1) |
| **E26C design built on synthetic 30 s clips** while real clips last about 10 s | An independent referee flagged the duration risk; an outcome-blind audit of real clip lengths confirmed it (0/4,941 ≥ 12 s) | `final/feasibility/E26C_FEASIBILITY_DECISION.md` |
| **Filter bug** in the E26C candidate: scipy `sosfilt` returns a `(y, zf)` pair when given an initial state | Caught while the candidate's tests were being run, before freezing; the committed line unpacks the pair (`physiotrust/e26c_temporal.py:84`) | session record only; no committed note describes the original error |
| **Confidentiality incident** | A template identifier was masked | not described further, by design |
| **Overclaim:** "scale explains ~61%" | Audit: the 61% is one point ratio; another predictor gives 45%; there is no CI on a ratio | `e24c/AUDIT_E24C.md` |

**Where AI was reliable:** writing tests, running hashes and provenance checks, and finding mismatches between text
and data. **Where it was not:** wording of claims (it tends to round up), and assumptions about real data that
synthetic data cannot reveal (clip duration).

## 6. If we had 4 more weeks

1. **Week 1:** longer-horizon physiology needs longer stimuli: E27C excluded within-window time order at 10 s, so a new protocol with ≥ 30-s clips would be required (organizer data collection, not reanalysis).
2. **Week 2:** test the VoI acquisition rule on a held-out cohort: predeclared costs, calibrated pre-posterior
   predictions, and a matched comparison against random acquisition (the guided-acquisition test A1 failed, so this
   must be shown, not assumed).
3. **Week 3:** a confirmatory E19 run on a population never touched in development, with the same frozen rule.
4. **Week 4:** write up the design recommendations below with HABS, and check them against an operational cost.

## 7. Design changes we would recommend for future HABS studies

From `TECHNICAL_DEFENSE.md` §12, plus two from this work:

- Record repeated within-person exposures of the same videos and themes, so person × video effects become
  identifiable.
- Log amplifier gain and calibration metadata.
- Compare every personal model against personal-scale, time-matched and wrong-person controls.
- Report calibration gains and decision changes separately, with a prespecified decision cost.
- Freeze before outcomes, and keep an untouched confirmation population.
- Check the real clip duration against what a temporal measure needs *before* designing it (E26C needed ≥ 12 s of
  usable signal; real clips last about 10 s).
- Prefer session-level guarantees (E19) over per-coordinate coverage when a whole query must be right.

## 8. Questions to rehearse (23)

Short answers; the long ones are in `ascent/jury/TECHNICAL_DEFENSE.md` (§ numbers given).

1. **Did you decode emotion?** No. We studied when individual evidence justifies changing a prediction. Our frozen
   historical result is session-aware calibration.
2. **What is your strongest positive result?** E19: 0.908 [0.853, 0.954] of sessions are ≥ 80% jointly covered,
   passing a frozen 0.85 bar, at 2.3× the interval width. (§15)
3. **Why is a negative result valuable?** E24C bounds the gain of physiology beyond history to [−0.0021, +0.0018] accuracy; that saves
   future studies from chasing it. (§1)
4. **Why not compare to a simple baseline?** We did (REF); the strong one (T) beats it by 0.008, and the question is
   whether physiology adds beyond what a careful analyst would already use. (§3)
5. **Are 200,000 pairs 200,000 observations?** No. Pairs share people and videos; intervals use a crossed participant ×
   video bootstrap. (§4)
6. **Were the test data seen during development?** Yes, the populations are exposed. Labels and rules were frozen
   before outcomes, but this is not external confirmation. (§5)
7. **How were folds assigned?** By hashed participant code; mounted runs round-robin on sorted hashes, label analyses
   hash mod 5. No participant appears in two folds. (§18)
8. **What is the difference between confidence and ordering?** Scaling a predicted difference changes how sure we are,
   not which clip is predicted higher. E25C: log loss +0.008, accuracy −0.00002. (§8)
9. **Why did E26C not run?** Its design needed ≥ 12 s of signal; real clips last about 10 s. We found this before
   dispatch with an outcome-blind audit. (§14)
10. **Is there an E27C result?** Yes, run on the organizer mount on 5 Dec after independent acceptance, and strict-scored: both gains excluded. Whether a December run counts for judging is not verified; say so if asked.
11. **Is your value-of-information rule new?** No, the mathematics is classical (Raiffa and Schlaifer; Howard). Our
    contribution is the validity gate and linking it to our measured nulls. (§16)
12. **Why did guided acquisition fail, and why is VoI different?** A1 ranked sessions by uncertainty; uncertainty bounds
    the value of evidence but does not rank it. VoI is zero whenever evidence cannot change the action. (§17)
13. **Did you use the H100?** Workflow success does not prove GPU use. E24C recorded `cpu`; we claim no CUDA benefit.
    (§10)
14. **What information arrives after viewing?** Physiology arms use signals from both clips, so they are
    *retrospective conditional predictions* made after clip b, not pre-viewing forecasts. History arms use only ratings
    given before clip a. (§9)
15. **What remains unidentifiable?** Person × video interaction (only 3 videos per theme), and confidence versus an
    additive personal ordering; we identify at theme level by assumption. (§6)
16. **How does this help HABS?** When to use shared vs personal predictions, when to abstain, and how long clips must be
    for temporal measures. (§11)
17. **How reproducible is this?** Freezes, scorers and receipts are hash-pinned; `REPRODUCE.md` lists commands. The
    demo checks itself against 144 test vectors from the Python code.
18. **How much did AI do, and how do you know it is right?** AI wrote much of the code and text; we accepted results
    only after tests, independent audits and strict scorers. Section 5 lists the mistakes we caught.
19. **Does calibrated uncertainty make better decisions?** We tested it once, frozen before outcomes, on exposed Day-1
    data (100 participants). The point-only policy acted on 84.8% of coordinates and got the direction wrong 31.5% of
    the time, so calibrated margins are needed. Our personal-scale intervals were 33% narrower, yet cut review only
    2.6 points [0.6, 4.6] against equal-coordinate intervals (gate: 20% relative); a shuffled-scale control acted more
    often at higher error; at a matched 30% action rate the personal scales erred more (18.7%) than one global width
    (16.5%). Targets were matched on calibration data. Verdict: no_decision_gain.
    (`nexus_decision/NEXUS_DECISION_DOSSIER.md`)
20. **Always-review has zero errors, so why not use it?** It makes no automated decision, so its error rate is
    undefined, not zero. It only moves all the work to people.
21. **Does fewer review mean saved acquisition or money?** No. Review burden is a retrospective proxy; we claim no real
    review, acquisition or cost saving.
22. **Is 17.31% the eye-free engine's result?** It is scored without eye features, but on a historical complete-case
    population selected with pupil data. And C1 used a different retrospective conditional protocol, so it does not
    independently confirm the current engine.
23. **Did the run that crashed get rerun until it looked good?** No. Attempt 1 ran out of memory before any held-out
    fold was scored. Attempt 2 ran the identical frozen code (hash-checked) with fewer workers, once, and its
    negative result is reported unchanged.

## 9. What each speaker must be able to explain

Folds (Q7), the strongest baseline (Q4), E19's scope (session coverage of physiological coordinates, not arousal
ordering), and the E26C feasibility finding (Q9). Anyone may be asked any of these.
