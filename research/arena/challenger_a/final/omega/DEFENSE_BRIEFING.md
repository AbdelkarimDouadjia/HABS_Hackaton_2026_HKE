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
| 2:40 | 0:40 | **Is the personal reference stable?** The personal correction comes from a few support clips. We proved an exact bound: if up to b clips are deleted, the estimate stays inside an envelope that specific deletions attain. 16 tests, including brute force, pass. It covers deletion only. It cannot see a shift that moves every clip together. A real-data test of a gate built on it is frozen and has not run. |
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
| 6 | And what does it not prove? | It does not bound replaced or corrupted values. It does not say which value is wrong. It cannot see a coherent shift of all values. In strict mode it is an outer bound for joint row deletions. On real held sessions (E30C) a gate built on it helped against a single spiked clip but did not beat always trimming; see question 11. | same docstring; `e30c/PART_M_DECISION_E30C.md` |
| 7 | Does E28C show physiology is useless? | No. The exclusion applies to this frozen linear policy on this exposed population. Non-inferiority within 0.005 is a population average, not a safety guarantee for any individual. The bootstrap is conditional on the fitted predictions and policies. | `e28c_closure/E28C_CLOSURE.md` §1 |
| 8 | The oracle got +0.0079. Why not use it? | The oracle reads the outcomes. It shows the margin was reachable within the "use P or T per pair" action family. It is not a power calculation and not evidence that a deployable policy could learn it. A real policy can at best use the expected gain given its information, which is at most the oracle by Jensen. | same, §1–§2 |
| 9 | Did you use the GPU? | No CUDA use is claimed. E19, E24C, E27C, E28C and E30C report CPU. A successful HABS job is not proof of GPU use. | `release/CLAIMS.json` limits |
| 10 | What is new here? | The tools are classical: split and hierarchical conformal prediction, robust location, shrinkage, Chow's abstention rule. What we add is applying them to HABS physiology with frozen rules, strong baselines, strict scorers and every failed gate kept. | `LITERATURE_TRANSFER.md` summary |
| 11 | Does the stability gate work on real data (E30C)? | Partly. On exactly the E19 held sessions, with one of 5 support clips spiked synthetically, it cut the harm against the operational rule by 0.0113 [0.0096, 0.0133] at a clean cost of 0.0017 [0.0006, 0.0028] (inside the 0.005 margin). But always dropping the most outlying clip did better under the spike, by 0.0064 [0.0044, 0.0084]. The gate flagged only 23% of spiked coordinates (our prediction F1 failed), missed a coherent shift as the theorem predicts, and hurt under a ×3 gain change. Exposed population; explanatory; not a hand-in result. | `e30c/PART_M_DECISION_E30C.md`; `release/CLAIMS.json` E30C |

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

Owner-supplied, with no committed source found in this worktree: non-C1 conditional 0.672185 → 0.659258 (29 IDs,
957 queries, 1.92%) and pre-video level 19.85%. Locate their receipts first. The E19 mean width 10.0777 is located:
organiser receipt `physiotrust_e19_study.json` (sha256 `92d25af7…`, pinned in committed `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`), field `E19.analysis.Stage_E_usable_assurance.practical_width`.
