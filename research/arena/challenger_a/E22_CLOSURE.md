# E22 closure

**The original frozen label is preserved: `inconclusive`.**

## 1. Reproduction (mounted, E23C job `…093820-357973`)

E22's code path was re-run at the E23C dispatch on the same mounted population:

- **Arms:** all 5 arm concordances reproduced the E22 receipt to within 1e-12.
- **Control shifts:** all 5 dispatched wrong-person shifts reproduced to within 1e-12.
- **Checked by:** the strict scorer, which reported `e22_arms_reproduced` and `e22_shifts_reproduced` as true.

## 2. The wrong-person control

**What was wrong:**

- **The deviation:** Amendment A1.3 said "all non-self cyclic shifts", but the dispatched code averaged shifts 1–5
  only.
- **The ambiguity:** A1.3 did not say how shifts combine across groups of different sizes.

**The A1.3-clarification (named `c1` in code and receipts; unrelated to the protected C1 reserve; frozen in FREEZE_E23C before any outcome):** the exact expectation under independent,
uniform non-self cyclic shifts per fold × day group. The code matches brute-force enumeration in a test.

| | Labels population | Mounted E22 population |
|---|---|---|
| **A1.3-clarification exact expectation** | 0.4993 | **0.4970** (passes ±0.01) |
| Single random draw: SD | 0.0100 | 0.0091 |
| Single random draw: 95% range | [0.480, 0.520] | [0.480, 0.514] |
| E22's dispatched shifts 1–5 | 0.502 / 0.514 / 0.511 / 0.517 / 0.489 | 0.4997 / 0.4982 / 0.4981 / **0.5317** / 0.5054 |

**How the control is constructed:**

- **Self-donation:** a participant never receives their own support, because self-shifts are excluded.
- **Singleton groups:** none exist in the mounted data (group sizes 3–39 across 15 fold × day groups).
- **Missing support:** offsets are always defined (every session has positions 0–4).
- **Weighting:** E22's equal-per-video weights over the identical 61,256 pairs.

**Disclosed, unexplained:**

- **The value:** E22's deterministic shift 4 (0.5317) is about 3.8 single-draw SDs above the exact expectation, and
  above the 97.5% quantile (0.514) of 200 random draws.
- **Untested hypothesis:** cyclic shifts over *pid-sorted* groups are not random permutations, so a fixed shift could
  align donors with structured neighbours in sort order, such as code ranges.
- **Why it was not investigated:** that would need participant-level inspection, which was not done (no
  re-identification).
- **Recommendation:** future controls should use exact expectations or seeded random derangements, not fixed cyclic
  shifts over sorted IDs.

## 3. Strict fail-closed verification

**The verifier:** `physiotrust/verify/e22_strict.py`, revision `verify_e22_strict/1`, with 13 adversarial tests. It
lives outside every campaign manifest, so `score_e22` and its hashes stay reproducible.

**What it binds:**

- **Protocol and code:** taken from the git blobs of revision `3fbf5cd`. The manifest at that revision is
  `520933…`, equal to the receipt's.
- **Checksums:** organizer SHA256SUMS.
- **External provenance envelope:** includes the GitHub run head SHA and the habs status. GO_TECHNICAL was granted by
  an independent read-only audit, on the condition that the verifier's only remaining problem was the missing GO.
  The envelope's sha256 is `b1d1f1b8…`.

**Result:** `verified`, with no problems (`E22_VERIFY_STRICT.json`).

## 4. First-exposure semantics

**What the code selects:** E22 and E20 both select the *first valid* exposure. A test demonstrates that a later valid
exposure is kept when the first one is invalid.

**Mounted audit:** 14,592 cells, of which 8 have multiple exposures and **0** have an invalid first exposure with a
later valid one. The distinction therefore has no effect on E20, E22 or E23C.

## 5. Information time and non-finite predictions

- **Information time:** E23C tests confirm that held later ratings never move earlier predictions, offsets or norms,
  and that training outcomes legitimately move norms.
- **Historical gap:** E22's concordance scores a NaN prediction difference as *incorrect* (0), not as unavailable. A
  test documents this.
- **The fix in E23C:** non-finite predictions are dropped for every arm, and the denominator stays matched. Mounted
  unavailable rows were 0.

## 6. Dependence and uncertainty

**Data dependence:** the pairs are not independent. All intervals use the zero-self-pair crossed participant × video
bootstrap, so effective precision is bounded by 203 to 211 participants and 252 videos.

**What the bootstrap leaves out:** it is conditional on the fitted predictions.

**Part S, full-pipeline fold sensitivity (labels CAL-5 contrast):**

- **Fold variability:** SD 0.007 across 20 fold assignments.
- **Bootstrap SD:** about 0.017.
- **Combined:** about 0.018.
