# DOMINION status (Claude, challenger A, 6 December 2026)

Branch `research/arena-claude-20261205`. Everything here is **post-deadline research (release B)**; the hand-in
candidate is `main` at `ac3a79a` (release A). See `../release/ELIGIBILITY.md`. Nothing was dispatched, submitted,
published or sent to organisers or mentors during DOMINION.

## Evidence classes used below

- **measured:** read from a hash-pinned organiser receipt or a strict-scorer output.
- **measured aggregates, descriptive:** arithmetic on receipt aggregates, chosen after the receipt was seen.
- **mathematical:** a proof plus executable witnesses.
- **proposed:** frozen and tested locally, not run; no result exists.

## 1. E30C closed with correct terminology (measured)

| Condition | What it is |
|---|---|
| CLEAN | real support, unchanged |
| SPIKE | ±4 on the earliest observed support value of each coordinate (not one whole clip) |
| SHIFT | every support value of a session moved by ±1 |
| SCALE3 | normalised support residuals multiplied by 3 (not a verified amplifier-gain change) |

The decision record keeps its original text with a dated correction note (`../e30c/PART_M_DECISION_E30C.md`). The jury
headline in `../e30c/E30C_RESULTS_FOR_JURY.json` was reworded with numbers unchanged (`headline_wording_note`).

## 2. Regret, break-even and recovery (measured aggregates, descriptive)

`regret_analysis.py` → `E30C_REGRET_ANALYSIS.json`, receipt SHA-256 pinned (`db9e12e5…`).

| Rule | CLEAN | SPIKE | SHIFT | SCALE3 | Max regret |
|---|---|---|---|---|---|
| FIXED_SHRINK | 0.9822 | 0.9900 | 1.0320 | 1.0295 | **0.0202** |
| POP | 1.0117 | 1.0117 | 1.0117 | 1.0117 | 0.0338 |
| GATE_SHRINK | 0.9797 | 0.9934 | 1.1431 | 1.1357 | 0.1314 |
| PERSONAL | 0.9780 | 1.0021 | 1.1463 | 1.1795 | 0.1678 |
| TRIM1 | 0.9816 | 0.9843 | 1.1449 | 1.1875 | 0.1757 |
| GATE_TRIM | 0.9797 | 0.9907 | 1.1498 | 1.1937 | 0.1819 |
| MEDIAN | 0.9905 | 1.0083 | 1.1926 | 1.3001 | 0.2883 |

- **Break-even shares** p* = c/(c+g), where c is the clean cost and g is the gain under the condition:
  - PERSONAL → FIXED_SHRINK: 3.55% (SHIFT), 2.73% (SCALE3), 25.85% (SPIKE);
  - PERSONAL → GATE_TRIM: 13.06% (SPIKE);
  - PERSONAL → TRIM1: 17.00% (SPIKE).
  - These shares are hypothetical, not estimates of real corruption.
- **Recovery of the spike degradation:** GATE_TRIM 0.542, TRIM1 0.888.
- The minimax identity (worst-case regret over all mixtures = max over vertices) is proved in `MATHEMATICS.md`.

## 3. Coherent-shift interpretation corrected (mathematical)

- **Fixed prior:** a coherent shift δ changes the normal-rule width by at most |δ|·(c(n) − c(n−b)), with
  c(m) = m/(m+λ). The bound is |δ| for huber/laplace.
- **Counterexample:** support 0 → 1 (five values), prior 0, λ = 5, b = 1. The width goes from 0 to 1/18.
- **Joint translation** of support and prior leaves the width exactly invariant.
- Witnesses W1–W8 are in `math_witnesses.py`; `test_dominion.py` has 15 tests.
- **Corrected in:**
  - `physiotrust/reference_stability.py` (docstring);
  - `physiotrust/tests/test_reference_stability.py` (test renamed, exact bound asserted);
  - the paper, deck B6/B7 and demo, START_HERE, CLAIMS and the omega briefs.

## 4. E31C ambiguity-aware calibration (proposed; NOT run)

- **Frozen** at `42ab32d`: `physiotrust/FREEZE_E31C.md` (LF SHA-256 `fdf8e123…`), `physiotrust/e31c_ambiguity.py`,
  `physiotrust/campaign_e31c.py` and the strict scorer `physiotrust/verify/score_e31c.py`.
- **Tests:** 23 tests after acceptance fixes; the route patch is `dispatch/route_e31c.patch`.
- **Primary contrast:** max regret of training-tuned shrinkage (SHRINK_T, the strongest simple reference) minus that
  of the training-tuned simplex mixture (MIX_T), with a clean-cost safeguard and a 20% practical margin.
- **Weights:** fitted only on training participants (cross-fitted halves).
- **Independent acceptance:** a separate agent reviewed `42ab32d` read-only and returned **GO_WITH_FIXES**: no FAIL in
  the analysis, runner, protocol or route patch, but fail-open gaps in the strict scorer. The scorer gaps (C1, C2) and a
  vacuous test (C3) were fixed before any run; the other findings are documented. The run-code hash
  `38f0a3a1…51e2de` and the protocol pin are unchanged. After two further hardenings (LEVIATHAN witnesses, then
  a second independent review) the scorer reports `score_e31c/4` and its own file hash `1952b842…`; 28 E31C tests pass.
  See `acceptance_e31c/ACCEPTANCE_E31C.md` (verbatim) and `acceptance_e31c/ACCEPTANCE_DISPOSITION.md`. Any future run
  uses the commit containing these files, not `42ab32d`.
- **Dispatch is suspended.** The team key is exposed in committed files
  (`../final/omega/SECURITY_INCIDENT_SUMMARY.md`), and the repository transfer needs a replacement key anyway.
- **Preconditions for a run:**
  - key rotation by the organisers;
  - organiser permission for post-deadline runs;
  - owner approval of this exact revision;
  - an empty queue;
  - restoration of `process.py` on `main` (blob `99297dc0…`).

## 5. Source recovery, latency, demo

- **Source recovery:** 1.92% and 19.85% are traced to an uncommitted cloud aggregate and stay excluded
  (`SOURCE_RECOVERY.md`).
- **Latency:** estimate plus envelope for one session is 22.4 ms median and 31.5 ms p95 on CPU, with under 1 MiB
  peak heap. This excludes signal preprocessing and observation time (`LATENCY_BENCHMARK.json`).
- **Demo:** `final/jury/demo/index.html` has an ambiguity panel (hypothetical-prevalence slider, break-even and the
  coherent-shift counterexample). It was browser-checked at desktop and 375-px widths.

## 6. What needs a person

1. **Owner → organisers:** report the key exposure, request revocation and a replacement, and ask about post-deadline
   runs and December results (four separate permissions).
2. **Owner:** approve or reject one E31C dispatch after rotation.
3. **Team:** review the paper, deck (19 slides) and demo; rehearse `../final/omega/DEFENSE_BRIEFING.md` §5; fill in
   the human-contributions section of `../final/jury/AI_PROVENANCE.md`.
4. **Owner:** any push to a shared branch beyond this research branch, any merge, and any submission.
