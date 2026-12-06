# Research identifiers reserved by challenger A for LEVIATHAN (6 December 2026)

These IDs were reserved **before** any LEVIATHAN implementation used them. A search of this branch (`git grep` over
tracked text) found no earlier use of `E32*` or `E33*`. Matches inside binary sample recordings are byte noise.

| ID | Meaning | Status |
|---|---|---|
| `E31C` | ambiguity-aware calibration, frozen at `42ab32d`; run code `38f0a3a1…51e2de`, protocol pin `fdf8e123…` | frozen; **not run**; question and decision rules unchanged |
| `score_e31c/3` | E31C strict scorer after LEVIATHAN §4 witnesses | committed `b5609c9`; reviewed GO_WITH_FIXES |
| `score_e31c/4` | E31C strict scorer after the V3 review | committed with `acceptance_v3/` |
| `E32A` | successor: bounded modality-aware partial pooling (LEVIATHAN §12–§17) | design frozen (`e32a/E32A_FREEZE.json`); not run |
| `E32B` | spare ID for a second E32 arm or a declared repair of E32A, used only if `E32A_DESIGN.md` names it before any outcome exists | reserved, unused |
| `L-T1` … `L-T8` | LEVIATHAN theorems in `LEVIATHAN_MATHEMATICS.md` | mathematical (proof + witnesses) |
| `L-W1` … `L-W17` | scorer witnesses in `scorer_witnesses.py` | synthetic fixture only |

Rules:

- An ID is never reused for a different question.
- A failed or abandoned design keeps its ID, and the failure is recorded.
- Other challengers may have their own E32-series IDs in their own trees. This record covers only
  `research/arena/challenger_a/`. Their work was not inspected.
