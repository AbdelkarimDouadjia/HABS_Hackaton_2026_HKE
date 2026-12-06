# Defense briefing: 5-minute core talk and 11 likely questions

Written 2026-12-06 by Worker E (an AI agent). Draft for team review.

**Status.** AI-drafted. **Not rehearsed or timed by any person.** Timings assume about 140 spoken words per minute.
Speaker roles are for the team. It claims no human contribution, no rehearsal and no result in the competition.

**Format.** `../jury/NARRATION_AND_DEMO.md` records the Grand Final format as 10 min + 5 min of questions (from the
kick-off deck, not re-read by me). This 5-minute version is the core; the 10-minute narration in that file adds the
live demo and backups.

## 1. Five-minute core talk

| Clock | Time | Say |
|---|---|---|
| 0:00 | 0:30 | **Question.** When is a person's own physiological evidence enough to change a prediction, and when should we stop collecting it? Every population we used had been analysed before. So every result is explanatory, not an independent confirmation. |
| 0:30 | 0:50 | **Positive result 1: calibration works for physiology.** Before a video starts, a few of the person's own clips from the same session improve the forecast of later physiology. On 109 people and 4,195 queries, error fell from 1.127 to 0.932, about 17%, against a population model. This forecasts physiological summaries, not emotion. The strict-design model with the lowest error failed its promotion gate, and we kept the older champion. |
| 1:20 | 0:30 | **Where it does not work.** Levels improve. Within-video changes do not: in development, full correction made change error worse. On the reserved C1 IDs, the adaptive rule gained 2.6% over full correction, but that test conditions on post-video ratings and recording quality. It is retrospective, not a pre-video forecast. |
| 1:50 | 0:50 | **Positive result 2: a session-level guarantee.** Intervals that look calibrated per coordinate (0.91) cover a whole query only about half the time. So we froze a rule before running it: at least 80% of a session's queries jointly covered. On the organiser mount, 0.908 of sessions met it, 95% CI 0.853 to 0.954, against a bar of 0.85. The price: intervals 2.3 times as wide. Physiological coordinates only. |
| 2:40 | 0:40 | **Is the personal reference stable?** The personal correction comes from a few support clips. We proved an exact bound: if up to b clips are deleted, the estimate stays inside an envelope that specific deletions attain. 16 tests, including brute force, pass. It covers deletion only. A shift that moves every value together changes its width only a little (with a fixed prior; not zero), so it is a weak detector of such shifts. On real held sessions (E30C) a gate built on it helped against spikes but always trimming did better. |
| 3:20 | 0:55 | **Honest negatives.** Beyond personal rating history, static clip physiology added nothing detectable (E24C). Same-horizon temporal physiology and time order: both 1-point gains excluded (E27C). A learned policy for when to use physiology changed decision loss by −0.0005, interval −0.0020 to +0.0009 (E28C). That exclusion applies to this frozen policy. An outcome-aware oracle reached +0.0079, but the oracle reads outcomes: it shows the gain was reachable within that action family, not that any deployable policy can learn it. We stopped one design ourselves: clips last about 10 s, and 0 of 4,941 trials reached the 12 s it needed. |
| 4:15 | 0:35 | **Take-home.** Calibrate each session. Validate jointly, guarantee per session, and pay for it in width. Use personal history first. Collect more physiology only while it can still change the decision. |
| 4:50 | 0:10 | Buffer. |

## 2. Eleven likely questions and honest answers

| # | Question | Answer | Source |
|---|---|---|---|
| 1 | Do you decode emotion? | No. The positive results forecast physiological summaries. Physiology was not shown to improve self-reported arousal or valence over stimulus baselines. | `README.md` §4; `release/CLAIMS.json` |
| 2 | Is the 17% gain real or leakage? | It is pre-video, held-ID, no-eye scoring against the population model M0, on an exposed population (7th look). The comparison is matched within one budget. It is explanatory, not a fresh confirmation. | `physiotrust/evidence.json` `PRED-AVAIL-BUDGET` |
| 3 | Why is the C1 gain only 2.64%? | It compares adaptive to *full* personalisation, not to the population model. It also conditions on post-video ratings and query-window quality, so it is a retrospective conditional result. Paired gain +0.0328 [0.0081, 0.0672] on 31 reserved IDs. | `docs/HISTORICAL_C1_README.md` |
| 4 | What exactly does E19 guarantee? | Under exchangeable participants, a new session has at least 80% of its queries jointly covered with probability about 0.90. Observed 0.908 [0.853, 0.954] on an exposed population. Not a guarantee for any one person, and not for arousal ordering. The margin over the 0.85 bar is small (0.003). | `release/CLAIMS.json` E19-PRIMARY; `LITERATURE_TRANSFER.md` §1, §6 |
| 5 | What does the reference-stability envelope prove? | For any estimator that is symmetric and nondecreasing in each value (all four operational rules), deleting up to b support values keeps the estimate between two attained ends. Exact, finite-sample, 16 tests. | `physiotrust/reference_stability.py` |
| 6 | And what does it not prove? | It does not bound replaced or corrupted values. It does not say which value is wrong. It is a weak detector of a coherent shift: with a fixed prior the width changes by at most |δ|·(c(n) − c(n−b)), not zero (counterexample 0 → 1/18); it is exactly invariant only if support and prior shift together. In strict mode it is an outer bound for joint row deletions. On real held sessions (E30C) a gate built on it helped against a single spiked clip but did not beat always trimming; see question 11. | same docstring; `dominion/MATHEMATICS.md`; `e30c/PART_M_DECISION_E30C.md` |
| 7 | Does E28C show physiology is useless? | No. The exclusion applies to this frozen linear policy on this exposed population. Non-inferiority within 0.005 is a population average, not a safety guarantee for any individual. The bootstrap is conditional on the fitted predictions and policies. | `e28c_closure/E28C_CLOSURE.md` §1 |
| 8 | The oracle got +0.0079. Why not use it? | The oracle reads the outcomes. It shows the margin was reachable within the "use P or T per pair" action family. It is not a power calculation and not evidence that a deployable policy could learn it. A real policy can at best use the expected gain given its information, which is at most the oracle by Jensen. | same, §1–§2 |
| 9 | Did you use the GPU? | No CUDA use is claimed. E19, E24C, E27C, E28C and E30C report CPU. A successful HABS job is not proof of GPU use. | `release/CLAIMS.json` limits |
| 10 | What is new here? | The tools are classical: split and hierarchical conformal prediction, robust location, shrinkage, Chow's abstention rule. What we add is applying them to HABS physiology with frozen rules, strong baselines, strict scorers and every failed gate kept. | `LITERATURE_TRANSFER.md` summary |
| 11 | Does the stability gate work on real data (E30C)? | Partly. On exactly the E19 held sessions, with the earliest observed support value of each coordinate spiked by ±4 synthetically, it cut the harm against the operational rule by 0.0113 [0.0096, 0.0133] at a clean cost of 0.0017 [0.0006, 0.0028] (inside the 0.005 margin). But always dropping the value farthest from the support median did better under the spike, by 0.0064 [0.0044, 0.0084]. The gate flagged only 23% of spiked coordinates (our prediction F1 failed), rarely flagged a coherent ±1 shift (low power, not invariance), and hurt when normalised support residuals were scaled ×3 (not a verified amplifier-gain change). Exposed population; explanatory; not a hand-in result. | `e30c/PART_M_DECISION_E30C.md`; `release/CLAIMS.json` E30C |

## 3. Wording rules (binding)

| Say | Do not say |
|---|---|
| "forecasts later physiological summaries" | "predicts emotion", "measures attention" |
| "explanatory, on an exposed population" | "confirmed", "validated externally" |
| "excluded for this frozen policy" | "physiology has no value" |
| "population-average non-inferiority" | "safe for every participant" |
| "outcome-aware oracle; reachability within that action family" | "oracle bound", "power", "learnable gain" |
| "bootstrap conditional on fitted predictions" | "includes model-fitting uncertainty" |
| "exact deletion envelope" | "robustness certificate" (unqualified) |
| "no ranking against other teams is claimed" | any rank, score, or expected placing |

## 4. Numbers not to quote yet

Non-C1 conditional 0.672185 → 0.659258 (29 IDs, 957 queries, 1.92%) and pre-video level 19.85%. Both are now traced
to a hash-bound but uncommitted cloud aggregate (`../../dominion/SOURCE_RECOVERY.md`): 1.92% is conditional (uses
post-video context and query quality), 19.85% is one endpoint (levels) of a partial-coverage run whose overall gain was
4.92% and whose changes endpoint was −3.57%, and the run includes the excluded Pupil eye stream. Do not quote either. The E19 mean width 10.0777 is located:
organiser receipt `physiotrust_e19_study.json` (sha256 `92d25af7…`, pinned in committed `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`), field `E19.analysis.Stage_E_usable_assurance.practical_width`.

## 5. The 23 defense questions (DOMINION §30), answered for a human speaker

Added 6 December 2026 by Claude (AI agent, challenger A). Every number is in `release/CLAIMS.json`,
`dominion/E30C_REGRET_ANALYSIS.json` or `dominion/MATHEMATICS.md`. Not rehearsed by any person. Each answer is meant
to be said without an agent present.

| # | Question | Answer (say this) |
|---|---|---|
| 1 | Why does physiology forecast better after personal calibration? | Physiological levels differ between people and persist within a session. A few of the person's own support clips estimate that offset; empirical-Bayes shrinkage combines it with the population prior. Pre-video, on 109 people and 4,195 queries, error fell from 1.127 to 0.932 (about 17%) against the population model. Exposed population: explanatory. |
| 2 | Why does that not establish better subjective-emotion prediction? | The targets are physiological summaries, not ratings. When we asked whether physiology adds to self-reported arousal or valence beyond history and stimulus, the answers were negative: E24C (nothing detectable), E27C (1-point gains excluded), E28C (−0.0005 [−0.0020, +0.0009]). |
| 3 | What does the E30C gate actually achieve? | It keeps the personal rule unless deleting one support value could move the correction more than a training-only threshold; then it trims. On the 109 E19 sessions, with the earliest support value of each coordinate spiked by ±4, it cut harm by 0.0113 [0.0096, 0.0133] at a clean cost of 0.0017 [0.0006, 0.0028]. It is a middle option, not a dominant one. |
| 4 | Why does always trimming beat the gate under spikes? | The gate fired on only 23% of spiked coordinates, so it left most spikes in. Always trimming removes the farthest value every time. It recovered 89% of the degradation versus 54% for the gate, and cost almost nothing on clean support (+0.0019 [−0.0012, +0.0050] vs the gate, not significant). |
| 5 | Why is fixed shrinkage the best worst-regret compromise? | Regret is the gap to the best rule in each condition. Fixed half shrinkage halves its exposure to any support corruption while keeping most of the personal gain (clean 0.982 vs 0.978). Its worst-condition regret is 0.020, against 0.034 for the prior and 0.168 for the operational rule. Descriptive, chosen after seeing the receipt, not a frozen result. |
| 6 | Why is POP the strongest absolute worst-case reference? | It ignores the support, so corrupting the support cannot change it: 1.0117 in every condition. That makes its worst-case MAE the lowest of all rules, but it gives up the personal gain on clean data (0.0338). |
| 7 | What does the break-even prevalence mean? | If a share p of sessions were corrupted in a given way, which rule has lower average error? Fixed shrinkage overtakes the operational rule above p = 3.6% for coherent ±1 shifts and above 25.9% for spikes. It is arithmetic on measured condition means. |
| 8 | Why is it not an estimate of real corruption prevalence? | The corruptions are synthetic, applied to real support. We never measured how often real sensors spike or shift. The prevalence axis is hypothetical; measuring it needs artifact annotation on real recordings. |
| 9 | Why was the coherent-shift interpretation too broad? | We said the envelope "cannot see" a coherent shift. With a fixed prior, shifting every support value by δ changes the normal-rule width by up to |δ|·(c(n) − c(n−b)), with c(m) = m/(m+λ). Worked counterexample: five zeros to five ones, prior 0, λ = 5, b = 1: the width goes from 0 to 1/18. It is exactly invariant only when support and prior shift together. |
| 10 | What does the corrected deletion envelope guarantee? | For the operational rules (symmetric, nondecreasing in each value), deleting up to b support values keeps the estimate between two ends that specific deletions attain. Exact and finite-sample, checked by brute force. It says nothing about replaced values, does not identify the bad value, and is only weakly sensitive to coherent shifts. |
| 11 | Why can a stable reference still be unreliable? | Stability means deleting a few values barely moves it. A reference built from consistently biased support (an electrode drift, a wrong baseline day) is stable and wrong. Stability is necessary, not sufficient. |
| 12 | Why is the ×3 residual scaling not an amplifier-gain change? | SCALE3 multiplies normalised support residuals after the population prior is removed. A real gain change scales the raw signal, including its level, before feature extraction; several features are non-linear in the signal (E13: 6 of 10 targets gain-sensitive). We never injected a hardware gain. |
| 13 | Mathematical stability vs biological identification? | Stability is a property of an estimator on given numbers. Identification asks whether those numbers reflect the person's physiology rather than sensor, context or stimulus. The theorem proves the first and nothing about the second. |
| 14 | Why participant-balanced inference? | Queries from one person are correlated, so the person is the independent unit. Each participant gets equal weight, so prolific participants do not dominate, and intervals resample participants (and videos where stated), not queries. |
| 15 | Why are December experiments not automatically eligible? | The reported deadline was 30 November, 22:00 Paris. The hand-in candidate is `main` at `ac3a79a` (release A). Everything in December is post-deadline research (release B). Running on the mount, amending the submission, showing December results and replacing the hand-in are four separate permissions; the agents have seen none of them in writing (`release/ELIGIBILITY.md`). |
| 16 | What does the E19 assurance concern? | A session-level rule: for a new exchangeable session, at least 80% of its queries are jointly covered across physiological coordinates with probability about 0.90. Observed 0.908 [0.853, 0.954] against a bar of 0.85, on an exposed population. It is not a per-person guarantee and does not cover arousal ordering. |
| 17 | What does its width cost mean? | To reach that guarantee the intervals had to be about 2.3 times wider than the marginal ones (mean practical width 10.08). Joint guarantees cost width; the trade-off is explicit, not hidden. |
| 18 | What would make a new confirmation independent? | New participants never inspected by us, a protocol frozen and hashed before access, one run with a strict scorer, and an analysis we cannot tune afterwards; ideally a different site or time and organiser-held targets. |
| 19 | Which parts of the prototype are measured, mathematical or illustrative? | Measured: E19, E24C, E27C, E28C, E30C receipts and the E30C regret table (aggregates). Mathematical: the envelope, its corrected coherent-shift bound, minimax regret identity, r(p) bound. Illustrative: the decision-risk curve and the prevalence slider in the demo. Each claim is classed in `release/CLAIMS.json`. |
| 20 | How does our research help HABS? | It gives a checklist for physiological personalisation: validate the measurement, calibrate each session, guarantee coverage per session, use history before physiology, and buy more evidence only while it can change a decision. It validates no HABS product metric (`final/omega/HABS_ALIGNMENT.md`). |
| 21 | Where did AI help? | Claude Code (earlier Cursor and Codex) drafted protocols, code, tests, scorers, figures and text under written rules; independent agent reviewers caught real errors before dispatch. The team set the question and approved external actions (`final/jury/AI_PROVENANCE.md`). |
| 22 | Where did AI fail? | It overstated the coherent-shift claim (corrected by a counterexample). It claimed an arm "never reorders" (refuted). It designed E26C on 30-s synthetic clips when real clips last about 10 s (stopped before dispatch). It started an exact LP that would not finish (replaced by a grid). A tolerance bug briefly made the E31C mixture worse than its own sub-model (caught by a nesting test). Twice a status command showed the team identifier unmasked in the agent session. |
| 23 | What should a real lab do next? | (1) Run the frozen E31C once, after the key is rotated. (2) Confirm on a fresh, untouched cohort. (3) Measure real artifact prevalence by annotating recordings, replacing the hypothetical axis. (4) Inject known amplifier gains in hardware. (5) Re-record support clips to test physical slot interventions. (6) Test subjective outcomes with stimulus-controlled designs. |
