# LEVIATHAN checkpoint (Claude, challenger A, 6 December 2026)

Branch `research/arena-claude-20261205`. This is post-deadline research (release B). The hand-in candidate stays
`main` at `ac3a79a` (release A). Nothing was dispatched, submitted, published or sent to organisers or mentors.

## Evidence classes

| Class | Meaning |
|---|---|
| measured | read from a hash-pinned organiser receipt |
| replayed | re-run locally on synthetic fixtures, with logs archived |
| mathematical | proof plus executable witnesses |
| synthetic | declared synthetic truths; says nothing about physiology |
| proposed | frozen and tested locally; not run; no result exists |

## What was done

| § | Item | Class | Where |
|---|---|---|---|
| 1 | IDs reserved before use (E32A, E32B, L-T1…8, L-W1…17) | record | `RESERVED_IDS.md` |
| 2 | Five-way security and eligibility record. Items 1 and 3–5 are open; item 2 is partly evidenced (agent-reported key rebind). A commit date is not hand-in proof. Repository confirmed private (live API). | record | `SECURITY_RESOLUTION_RECORD.md` |
| 3–4 | Scorer hardened twice before any outcome. `/3`: 17 witnesses. `/4`: V3-01…07 and V3-09 fixed; V3-08 turned into a disclosure. A fresh independent review of `/4` returned GO_WITH_FIXES (no BLOCKER or MAJOR; 3 MINOR gaps, all needing forged receipt bytes; `acceptance_v4/`). Run code and protocol pin are unchanged. | replayed | `acceptance_v3/`, `../dominion/acceptance_e31c/ACCEPTANCE_DISPOSITION.md` |
| 5 | E31C question and decision rules unchanged; **not run** (blocked) | proposed | `physiotrust/FREEZE_E31C.md` |
| 6 | Practical-margin limitation recorded for E31C. The successor uses an absolute 0.005 margin. | record | disposition C5; `e32a/E32A_DESIGN.md` §5 |
| 7 | Modality heterogeneity re-derived exactly from the pinned E30C receipt: EEG 10.00%, ECG 2.94%, EDA 0.38%, respiration 2.25% clean gain | measured aggregates, descriptive | `MODALITY_HETEROGENEITY.json` |
| 8–11 | T1–T8: excess-loss bound and its tightness, impossibility, expected-gain integral, support sensitivity 2r and its limits, missingness contracts A and B (witness on the HABS 4/2/2/2 layout: ratio 8), max-regret difference bounds, direction witness | mathematical | `LEVIATHAN_MATHEMATICS.md`, `bounded.py` |
| 12–14, 17 | E32A frozen: PPC_T (budgeted modality-wise partial pooling) against CLIP_T; signed family; absolute margin; pooling strength by inner training cross-fitting; effective parameters and collapse reported | proposed | `e32a/` (`E32A_FREEZE.json` manifest `c54c88e9…`) |
| 15 | E31C optimiser certificate. Kelley bound plus an exact sparse LP on every synthetic set; grid gap ≤ 6.06e-4; Kelley stops 3.0e-7 short on the two 25-session problems. | mathematical / synthetic | `OPT_CERTIFICATE.json` |
| 16, 23 | Three papers checked against publication records: result, assumptions, applicability, overlap, consequence, falsification | record | `LITERATURE.md` |
| 18–19 | Training-only frontier on one synthetic set; historical benchmarks unchanged | synthetic | `e32a/SYNTHETIC_FRONTIER.json` |
| 20 | Acquisition versus correction budget: declared as an E32A secondary; acquisition budget k implemented in the synthetic generator and the causality test | proposed | `E32A_DESIGN.md` §6 |
| 21 | CUDA study: **not justified.** E32A is a small LP and grid problem: about 39–140 s per synthetic replicate on CPU. (`E32A_DESIGN.md` §8 says "per fold"; that file is frozen and was left as is.) No GPU job was run. | decision | — |
| 25 | Concrete experimental-design recommendation for bounded, modality-aware personalization. No endorsement claimed, and no HABS metric validated. | proposed | `HABS_DESIGN_RECOMMENDATION.md` |
| 24 | Competitor heads refreshed (public metadata only); all match the brief; five teams have post-deadline head commits | record | `COMPETITOR_REFRESH.md` |
| 26 | Demo panel "PhysioTrust: personalization safety frontier": synthetic, labelled; self-check 400/400 and ratio 8; browser-checked at desktop and 375 px | synthetic / mathematical | `../final/jury/demo/` |
| 29 | Criterion-to-evidence closure with every column §29 asks for. Article 6 names come from the owner's brief: the primary text was not found, so no weights are given. Research-guide weights are verified in the guidelines PDF. Format: 2–5 pages and at least 2 figures; pitch 10 + 5 min. | record | `LEVIATHAN_CRITERIA.md` |
| 27 | Component latency: median 9.13 ms, p95 15.50 ms on the CPU, idle; E32A pooling step 0.014 ms; process peak working set about 156 MiB (whole Python process). Causality: 0 failures, and the early-slot negative control is detected. Not comparable with DOMINION's 22.4 ms end-to-end figure, which includes parsing and the decision step. | measured locally on synthetic features | `LATENCY_CAUSALITY.json` |
| 28 | Historical results untouched: C1 31 IDs and 1,088 queries, 1.2433428687714332 → 1.2105637272637702; E30C benchmarks | — | not edited |
| 30 | Two new key figures. K2 (modality gain and arm robustness) uses measured E30C aggregates. K3 pairs a mathematical budget guarantee with a synthetic frontier of robustness against retained value. Evidence class is shown by badge text, colour and border style. The build is deterministic and value-checked (`--check`). Key figure 1, forecasting performance, already exists in the jury figures. The images are built into `final/jury/figures/`: paper Figure 5 (K2 a + K3 a, one column), deck slide 10 (K3) and backup B8 (K2). | measured / mathematical / synthetic | `figures/make_key_figures.py`, `final/jury/figures/figK*` |
| 31 | Answers to all 17 defense questions, with an evidence class for each. Not reviewed or rehearsed by a person. | record | `LEVIATHAN_DEFENSE.md` |
| 32 | Attribution re-checked: Claude Code 2.1.332; empty `attribution` in both local checkouts; no trailers since `42ab32d`; 52 historical trailers kept; no history rewritten | record | `../final/jury/AI_PROVENANCE.md` §2–3 |

## Key synthetic finding behind E32A (not a physiological result)

**Without a budget, modality shrinkage is fragile.** Under homogeneous truth it reaches max regret 0.07–0.11, against
0.037–0.041 for the budgeted arms.

**The budgeted global rule loses under heterogeneous truth.** CLIP_T reaches 0.021–0.028.

**Budgeted partial pooling (PPC_T) is close to the best under both truths:**

- It beats CLIP_T in all 8 replicates.
- Under homogeneous truth its gain is below the absolute margin (+0.0002 to +0.0004), so the frozen ladder would not
  call it a practical gain.

## Tests actually run on this checkpoint

| Suite | Result |
|---|---|
| `physiotrust.tests.test_campaign_e31c` | 28 OK, 660 s (scratch worktree at the same content) |
| `leviathan/test_leviathan.py` | 14 OK |
| `leviathan/e32a/test_e32a.py` | 12 OK |
| `final/jury/demo/test_demo.py` | 23 OK, 1 skipped |
| Replays against `/4` | original adversarial suite 53/57 caught; reviewer suite 37 caught, the rest controls, inherent or by design; witnesses 17/17 |

## Limits and failed variants

- **PP_T with a fixed τ = 0.005** over-fitted homogeneous truth. Replaced before the freeze.
- **PP_T against SHRINK_T as the primary contrast** was demoted: CLIP_T is a much stronger comparator.
- **Kelley's method does not close** on the 25-session sets within 400 iterations. The exact LP settles the value.
- **E32A has no mounted runner or scorer yet.** Its mounted runtime is unmeasured and may approach the 1,500 s budget.
- **The scorer cannot detect a coherent fabricated receipt, or moved or duplicated sessions** (V3-10, V3-11). Only
  organiser provenance binds a receipt to a real run.

## Needs a person

1. **Owner → organisers:** the key exposure, revocation and a replacement; then post-deadline run permission,
   amendment rules and presentation eligibility. Each needs its own answer (`SECURITY_RESOLUTION_RECORD.md`).
2. **Owner:** accept V3-08 (E19 parity disclosed rather than blocking), or ask for it to block before any E31C run.
3. **Owner:** accept V4-01…03 as documented gaps, or ask for a `/5`.
4. **Owner:** after the key is rotated and permission given, approve or reject one E31C dispatch at the commit
   that holds the accepted scorer.
5. **Owner:** decide which commit is release A. This clone's reflogs suggest the remote `main` was `a03e78d` at
   the deadline, not `ac3a79a` (`LEVIATHAN_DEFENSE.md` question 12).
6. **Owner:** any merge into `main`, and any submission.
