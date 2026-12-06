# LEVIATHAN defense answers (§31): 17 questions, for the human team

Claude (challenger A), 6 December 2026. **Draft for the team to learn, check and rewrite in their own words.** No
person has reviewed or rehearsed these answers yet. No speaking roles or authorship are assigned here; the team
decides those.

Every answer names its evidence class:

| Class | Meaning |
|---|---|
| measured | read from a hash-pinned organiser receipt |
| mathematical | proof plus executable witness (`LEVIATHAN_MATHEMATICS.md`, `bounded.py`) |
| synthetic | declared synthetic truths; says nothing about physiology |
| proposed | frozen, not run; no result exists |
| record | a process or eligibility fact |

Everything below is **post-deadline research (release B)** unless it is marked release A. Which commit counts as
release A is itself an open question (see question 12).

---

### 1. Why do EEG and EDA show different historical personalization gains?

**What we measured** (measured; exposed population; descriptive, chosen after the receipt was seen):

- On the E30C receipt (109 held sessions), personal calibration lowered the clean normalised MAE by:
  - EEG: 10.00% (0.7276 → 0.6548);
  - ECG: 2.94%;
  - respiration: 2.25%;
  - EDA: 0.38% (1.6839 → 1.6774).
- Source: `MODALITY_HETEROGENEITY.json`, which re-derives these from receipt `db9e12e5…`.

**Why: not identified.** Plausible hypotheses, none tested:

- EEG band features may carry stable personal offsets that five support clips estimate well.
- Normalised EDA may drift within a session (tonic level, habituation), so early clips predict later clips less well.

**Do not say:**

- that EDA sensors are worse (a larger normalised MAE is not evidence of sensor quality);
- that these per-modality means recombine into the equal-modality endpoint.

### 2. Why can a single global shrinkage rule leave useful performance unexploited?

- **The reason.** One shrinkage factor λ applies to every modality. When the personal signal is strong in EEG and
  near zero in EDA, any single λ is a compromise: it under-uses EEG or over-trusts EDA.
- **Synthetic evidence** (synthetic):
  - Under a declared heterogeneous truth, the budgeted global rule CLIP_T had max regret 0.010–0.023 higher than
    modality-wise partial pooling PPC_T, across 4 replicates.
  - Under a homogeneous truth the difference was below 0.0005, so a global rule loses almost nothing there.
  - Source: `e32a/SYNTHETIC_OC.json`.
- **On real data:** whether this happens is the question E32A would test (proposed; not run).

### 3. Why is bounded personalization not an absolute-error guarantee?

(Mathematical; T1–T2.)

- **What the budget bounds.** It bounds the *extra* loss relative to a stated reference prediction:
  L(personal) − L(reference) ≤ Σ a_j |d_j|.
- **What it does not bound.** If the reference itself is far from the truth, the personal prediction can be equally
  far.
- **What it is not:** a probability of being right, a safety certificate, or a statement about biology.

### 4. Why is the mathematical excess-loss bound tight?

(Mathematical; T2.)

- Take the outcome equal to the reference, y = ŷ0. The reference then has zero loss.
- The personal prediction then pays exactly Σ a_j |d_j|.
- So no smaller bound can hold for every outcome.
- The excess ranges exactly over [−B, +B]. The lower end is reached at y = ŷ0 + d.

### 5. Why can a reliable-looking reference still be corrupted?

- **The reference is a model.** It is the population model plus a rest-conditioned prior. It can be shifted
  coherently, for example by a gain change, drift or a different recording condition, and still look plausible.
- **What our checks bound.**
  - Reference-stability envelopes bound what *deleting* support values can do.
  - The E29C failure analysis shows exactly that a coherent sensor offset on the support cannot be told apart from
    a genuine personal level by any rule that sees only the support (`../e29c/E29C_FAILURE_ANALYSIS.md`).
- **The consequence.** No rule that only looks at the support can tell a coherent offset from a genuine personal
  level. This is derived and shown on synthetic witnesses (E29C failure analysis §3). T5 adds that the budget does
  not cover an anchor error.

### 6. What happens if the anchor is corrupted?

(Mathematical; T5.)

- **The budget controls only the correction d, not the anchor.**
- If the anchor is wrong by e, the excess against an uncorrupted anchor can reach Σ a_j (|e_j| + |d_j|).
  - Example: e = 1 and B = 0.1 give an excess of 1.1.
- **Other anchor changes.** A refitted population model, a changed horizon or new normalisation units also change the
  anchor. The guarantee must then be re-stated.

### 7. What happens if future target availability changes the score?

(Mathematical; T6.)

- **Contract A.** Coordinates and weights are fixed before the outcome. The full-mask bound holds.
- **Contract B (retrospective).** The score uses whichever targets turn out to be observed, and the weights change
  with the mask.
- **A full-mask weighted budget does not transfer to contract B.** On the HABS 4/2/2/2 layout, a mask keeping one EDA
  coordinate gives 8 times the full-mask budget (brute force over all 1,023 masks, for that correction).
  - For one EEG coordinate (full-mask weight 1/16) the ratio is 16.
  - In general the ratio can reach 1 / min_j a_j.
- **Rule:** declare per-coordinate or per-modality radii. The bound is then the largest radius over the observed
  coordinates, for every mask.

### 8. Why are positive and negative interventions different robustness questions?

(Mathematical; T8.)

- **Pooling hides the worst direction.** Pooling +δ and −δ answers a 50/50 mixture question.
  - Method A loses 0.8 / 1.2 and method B 1.0 / 1.0: both pool to 1.0.
  - A's worst direction is 1.2.
- **E31C keeps its pooled estimand, as frozen.**
- **E32A** freezes signed variants as separate conditions (proposed).

### 9. Why does ordinary bootstrap inference require care for maximum regret?

- **Why it is hard.** Max regret is a maximum over conditions, minus a minimum over arms. It is not smooth where two
  conditions tie. At such kinks, percentile bootstrap intervals can be unreliable (Fang and Santos 2019).
- **What E32A therefore reports** (proposed design):
  - the bootstrap-free T7 bounds;
  - the arg-max condition and its gap to the runner-up;
  - a "near a kink" flag when the gap is smaller than its bootstrap SD.
- **Neither E31C nor E32A claims exact finite-sample coverage.**

### 10. Why is training optimization not proof of generalization?

- **The certificate covers training only** (mathematical / synthetic). The §15 certificate shows that the E31C grid
  solution is within 6.06e-4 of the exact training optimum on synthetic sets. That says nothing about held sessions.
- **A concrete failure, synthetic, caught before the freeze** (agent-reported in `e32a/E32A_DESIGN.md` §7; the run
  itself was not archived). A fixed pooling price τ = 0.005 over-fitted homogeneous truth, using 3–4 effective
  parameters.
- **The fix.** τ is now chosen by inner cross-fitting over training sessions, and τ = ∞ (no pooling) is always
  allowed.

### 11. Why does E31C remain unexecuted?

(Record.)

- **The blockers:**
  - The team key was exposed in an agent session. It must be revoked and reissued by the owner with the organisers.
  - Written organiser permission for post-deadline runs has not been seen.
  - The owner has not approved a dispatch at the exact revision.
  - An independent review of the hardened scorer (`score_e31c/4`) returned GO_WITH_FIXES, with 3 MINOR gaps
    (`acceptance_v4/`). The owner decides whether to accept them or ask for a `/5`.
- **The rule we follow:** no dispatch with a credential known to be exposed.
- **E31C's question and decision rules are unchanged since the freeze** (`42ab32d`).

### 12. Which results are competition-eligible?

(Record.)

- **Release A.** `ELIGIBILITY.md` names `ac3a79a`, the last commit on `main`'s first-parent history whose commit
  date (30 Nov, 17:36 Paris) precedes the reported deadline (30 Nov 2026, 22:00 Paris).
  - **Open question.** This clone's reflogs show the remote `main` at `a03e78d` (29 Nov, 23:44) until 5 Dec, and
    `ac3a79a` pushed on 30 Nov only to `research/eclipse-20261130`.
  - So, unless another machine pushed `main` on 30 Nov, `main` at the deadline was `a03e78d`.
  - The GitHub events feed is incomplete and does not settle it. The owner must decide, ideally with organiser
    confirmation (`../release/ELIGIBILITY.md`).
- **Release B is post-deadline.** It holds every campaign dispatched after 30 Nov (E19–E30C), DOMINION and all of
  LEVIATHAN.
  - It may be shown only as labelled post-deadline work, and only if the organisers allow it. They have not been
    asked yet.

### 13. What does the research contribute to HABS?

- **The practical question it answers:** how far should a system adapt to one person's physiological measurements,
  when their reliability and meaning are uncertain?
- **Measured** (exposed populations):
  - session-aware calibration lowers physiological forecasting error, by 17.3% against the population model on
    109 IDs;
  - the gain differs strongly by modality.
- **Mathematical.** A per-modality correction budget gives an exact, auditable worst-case price for personalising.
- **What is not claimed:** endorsement by anyone, or validation of any HABS attention, engagement or purchase-intent
  metric. See `HABS_DESIGN_RECOMMENDATION.md`.

### 14. What remains unidentified?

- **Why the modalities differ.**
- **Whether budgeted modality-wise pooling beats a global rule on real data** (E32A, not run).
- **E31C's answer** (not run).
- **Reference reliability.** How reliable the reference is on real sessions, and how often real support is corrupted.
  E30C prevalences are hypothetical mixture weights.
- **The expected-gain assumption.** Whether corrections overshoot the conditional median (T4). That assumption is
  needed for any expected-gain guarantee.
- **Individual biological validity** of any endpoint.
- **CUDA use.** HABS workflow success did not prove it. The documented analysis ran on CPU.

### 15. Which parts of the demonstration are measured, mathematical or illustrative?

The offline demo (`../final/jury/demo/index.html`) labels every panel:

| Panel | Class |
|---|---|
| "Should we measure more?" (value of information) | mathematical demonstration |
| Measured decision accounting | measured (organiser receipt aggregates) |
| Reference stability | synthetic illustration (invented support values) |
| When the measurement condition is ambiguous | measured E30C aggregates; the prevalence slider is hypothetical |
| Personalization safety frontier | synthetic; its guarantee panel is exact arithmetic (T1, T5, T6); E32A not run |

### 16. Where did AI help?

(Record; see `../final/jury/AI_PROVENANCE.md`.)

AI agents wrote most of the LEVIATHAN code, tests and text:

- the proofs and witnesses;
- the hardened scorer and its adversarial suites;
- the E32A engine and design;
- the optimiser certificate;
- the latency study;
- the demo panel.

Independent read-only AI reviewers attacked the scorer twice, and an evidence auditor checked these defense notes.
Tests, freezes, strict scorers and independent reviews were the intended checks. Where a check has no archived log,
the file says "agent-reported".

### 17. Where did AI fail?

(Record.) Failures caught in LEVIATHAN, and how:

1. **The scorer still failed open after one hardening.** An independent reviewer showed that `score_e31c/3` still
   accepted impossible receipts, for example a forged "insufficient sessions" flag and off-grid weights.
   - `/4` addresses V3-01…07 and V3-09.
   - One V3-07 case (D07, an unusually small but possible training count) is still accepted. The disposition
     documents this choice: no construction identity rules that count out.
   - V3-08 was a strictness issue, not a fail-open one. It was turned back into a disclosure; the owner decides.
2. **A pooling design over-fitted.** It was caught by synthetic operating characteristics before the freeze
   (agent-reported).
3. **A dense linear program needed about 5 GiB** (agent-reported). It was rebuilt as a sparse problem.
4. **Several statements were wrong:**
   - a document said "five of six" problems converged (correct: six of eight);
   - a demo explanation said the bound was attained when it was not;
   - display rounding showed a value above its own bound.

   Each was caught by tests or review.
5. **An archived review contained a machine-specific path.** It was redacted before commit.
6. **The first draft of these defense notes had errors.** An independent evidence audit found three major ones,
   all now corrected:
   - a wrong release label on E24C;
   - an unverified basis for which commit is release A;
   - a false claim that a design used exactly the E32A arms.

Earlier failures (DOMINION and before) are listed in `AI_PROVENANCE.md` §2 and `TEAM_BRIEFING.md` §5.

---

**Wording rules:**

- Say "lower physiological forecasting error", never "emotion decoding".
- Say "exposed population", never "independent validation".
- Say "proposed", never "shown", for E31C and E32A.
- Never claim first place, a score, or human review that has not happened.
