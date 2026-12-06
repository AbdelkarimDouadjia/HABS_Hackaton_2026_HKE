# Timed narration and live-demo sequence (draft for the team)

**Format (VERIFIED-DOC):** the organiser kick-off deck (2 November 2026, page 26, "Grand final, 14 December 2026")
states "Pitches: 10 min + 5 min of questions". Finalists are announced on 10 December 2026 (same deck). The
recorded-presentation deliverable in `docs/Hackathon_Guidelines.pdf` gives no length; we assume the same 10 minutes.

**Status:** an AI-drafted script. It has **not** been rehearsed or timed by any person. Timings are estimates at
about 140 spoken words per minute and must be checked in a human rehearsal. Speaker roles are for the team to decide.
Deck: `final/jury/slides/PhysioTrust_jury_deck.pptx` (14 content slides + 8 backups). Live demo:
`http://127.0.0.1:8770/nexus` (PhysioTrust Nexus); offline fallback `final/jury/demo/index.html`.

## Talk plan: 10:00 total, 0:10 buffer

| Clock | Slide | Time | Say (core message; numbers are on the slide) |
|---|---|---|---|
| 0:00 | 1 Title | 0:40 | One question: when is individual physiological evidence sufficient to change a prediction, and when should we stop collecting it? Every population we analysed had been seen before, so every result is explanatory, not an external confirmation. |
| 0:40 | 2 Overview | 0:40 | Four connected answers, four estimands, never pooled: measurement validity, individuality, incremental value, evidence sufficiency. |
| 1:20 | 3 Part I | 0:50 | Per-coordinate 90% intervals look calibrated (0.912 marginal), yet a whole query is covered only about half the time (E16). A user reading coordinates separately is misled about the profile. |
| 2:10 | 4 Part IV result | 0:55 | Our principal positive result: E19 froze a session-level rule before execution, and on the organiser mount 0.908 [0.853, 0.954] of sessions met it (bar: lower bound ≥ 0.85). It costs width: 2.32× the cross-fitted intervals. Physiological coordinates only. |
| 3:05 | 5 Part II | 0:50 | Levels persist across days; single-session reactivity slopes do not. Better confidence is not different decisions (E25C): log loss improves while ordering accuracy does not. |
| 3:55 | 6 Part III | 0:50 | Static clip physiology adds nothing detectable beyond personal history (E24C, organiser-scored): −0.003 pt [−0.207, +0.179]. Scope: this frozen feature set and 10-s clips. |
| 4:45 | 7 Process | 0:45 | We stopped our own experiment: E26C passed synthetic tests, but clips last about 10 s and 0 of 4,941 trials reached 12 s. An independent check, not the tests, caught it. |
| 5:30 | 8 E27C | 0:50 | The redesigned same-horizon test ran once on the organiser mount and was strict-scored. Both labels exclude a 1-pt gain: P − T −0.04 pt [−0.37, +0.23]; time order P − O +0.11 pt [−0.31, +0.57]. Physiology reverses 2.22% of history's orderings, 1.09% correctly and 1.13% incorrectly: slightly more harmful than helpful. |
| 6:20 | 9 Decision rule | 0:30 | Evidence is worth at most the current decision risk r(p) = min(p, 1 − p, c). If the acquisition cost exceeds r(p), no physiology can pay. Textbook decision theory, applied here. |
| 6:50 | 10 Decision test | 0:50 | Does better uncertainty make decisions more useful? A direction is supported only when the whole interval clears the population expectation. Frozen and run once on 100 exposed Day-1 participants: our personal intervals were 33% narrower, yet review fell by only 2.6 points (gate: 20% less) and simpler rules erred less at a matched action rate. Not promoted. See the spoken text below. |
| 7:40 | **Live demo** | 1:00 | See the sequence below. |
| 8:40 | 11 Bounded personalisation | 0:20 | Post-deadline, and not a HABS result. A declared correction budget r caps the extra loss against a fixed reference at r; it cannot fix a wrong reference. The test (E32A) is frozen and has not been run. |
| 9:00 | 12 Limitations | 0:25 | Exposed populations; effects ≤ 1 pt; negatives bounded by frozen feature sets and 10-s clips; no attention, engagement or purchase metric is validated; no decision gain shown. |
| 9:25 | 13 Four more weeks | 0:20 | Longer stimuli; a prospective test of the decision question on a new population with explicit research decisions and real measurement costs; a confirmatory E19 run. Proposals only. |
| 9:45 | 14 Take-home | 0:15 | Validate jointly and guarantee per session; personal history first; better prediction, better uncertainty and better decisions are different achievements. |

## Spoken text for slide 10 (about 50 s; the owner's wording, checked against the receipt)

At this point we could personalise physiological forecasts, estimate their uncertainty, and check how reliable
several measurements were together. Then we asked: even if a prediction is more precise, does it help a researcher
make a better decision?

Imagine a researcher who wants to know whether a participant's response to a video will be above or below the
population's expected response. With the predicted value alone, deciding is easy. With its uncertainty, it is not:
if the interval crosses the population reference, the evidence does not support a direction. Here, the second
interval is narrower, yet both still cross the line, so the decision has not changed.

We tested this with a frozen protocol on 100 previously studied participants. Our personal-uncertainty intervals
were about 33% narrower than the equal-coordinate reference, which sounded encouraging. But review fell by only 2.6
percentage points, far below our predefined 20% target, and at similar action rates several simpler rules made
fewer wrong decisions. So we did not promote the policy. Better prediction, better uncertainty and better decisions
are related, but they are not the same achievement.

(Then go to the live demo. Say that the demo runs on a synthetic participant and is separate from the measured
result. If asked: targets were matched on calibration data, so held rates are not exactly 10% or 30%; no real review
saving is claimed.)

## Live-demo sequence (1:00, inside the talk): PhysioTrust Nexus

The live demo is **PhysioTrust Nexus** (`physiotrust/studio/nexus.html`), the redesigned interface the owner provided
and that we connected to the real engine. Start `python -m physiotrust.server --port 8770` at least 5 minutes before
the talk (the engine fits on synthetic data), then open `http://127.0.0.1:8770/nexus`. The header must read
"Synthetic engine connected". If it does not, the page runs as an offline preview that explains expected
behaviour without inventing values: say so, and switch to the offline fallback below.

1. **(0:10) Overview.** "Better forecasts. Clearer decisions." Click **Try the lab**. Say that every forecast here
   comes from the real engine on a synthetic person: no participant data.
2. **(0:15) Lab, steps 1-2.** Choose **Personal calibration**, budget **5**, click **Run forecast scenario**. Then
   choose **Missing calibration measurement**, mark one sensor missing and run again: "That sensor falls back to
   its budget-0 prior; the engine does not pretend it was calibrated."
3. **(0:15) Step 3, "Learn why uncertainty matters".** Move the interval half-width until the interval crosses the
   edge of the research band: "A narrower interval that still crosses the line still means review. In our frozen
   decision study, intervals 33% narrower cut review by only 2.6 points, so the policy was not promoted."
4. **(0:15) Step 4, the evidence gateway.** Click **Five calibration clips**: "Exploratory, because the person is
   synthetic; the gateway will not let it support a real decision." Click **Request with an eye-tracking field**:
   "Refused before any forecast was made."
5. **(0:05) Evidence tab.** Point to the decision-study paragraph (`no_decision_gain`) and one "view receipt" link.

## Offline fallback demo (no server needed)

If the server or browser fails, open `final/jury/demo/index.html` (a single offline file). Default inputs: p = 0.62,
moderate evidence (s = 1.5), valid signal, c = 0.35, k = 0.02. Show the default "abstain now; the evidence is worth
acquiring" state, then set quality to Invalid ("reject the measurement"), then scroll to the evidence table, which
includes the NEXUS decision-study row with its source file and SHA-256. If no browser works at all, slide 9 carries
the same rule.

Jury mode (`/jury`) also exists in the code and has its own tests, but it is not used in the talk.

## Questions (5:00): where the answers are

| Likely question | Backup / source |
|---|---|
| How were folds and uncertainty computed? | Slide 15 (B1); paper §2 |
| Why could the consistency arm reorder? | Slide 16 (B2); `ascent/math/DECISION_MATH_RESULTS.json` |
| Pupil populations vs eye-free pipeline; information time | Slide 17 (B3) |
| Is every number traceable? | Slide 18 (B4); `figures/FIGURE_VALUES.json`; `release/CLAIMS.json` |
| Data use and AI assistance | Slide 19 (B5); `final/jury/AI_PROVENANCE.md` |
| Did you use the GPU? | No CUDA use is claimed: E27C computed on CPU although an H100 was visible |
| Does this show physiology carries no affective information? | No. Bounded by the frozen feature sets, 10-s clips and these estimands |
| Team mastery questions | `final/jury/TEAM_BRIEFING.md` §8 (23 questions) and §9 |
