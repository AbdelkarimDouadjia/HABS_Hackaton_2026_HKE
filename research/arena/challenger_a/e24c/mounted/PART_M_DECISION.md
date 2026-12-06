# E24C Part M (mounted physiology): frozen decision

**Frozen label (strict scorer `score_e24c/1`, status `scored`, no problems, trusted provenance true):
`physiology_ordering_meaningful_gain_excluded`.**

**Trial-specific flag:** `false`.

**E24C labels rule applied to this mounted population:** `inconclusive`.

## Execution and provenance

| Item | Value |
|---|---|
| Dispatch commit X | `82b8c49958431dd6eae731c77facd6dc1201f456`, whose `physiotrust/` tree is identical to the frozen candidate `cc69bd8` (tree `f1422fc…`) |
| Protocol | `6042691a…` |
| Code manifest | `6259d09d…` (68 files) |
| Workflow | `47539671324` (workflow_dispatch on main, success; jobs 145734867980 and 145735165161) |
| HABS job | `…--20261205T160322-745d60`, 0:05:44 |
| Receipt elapsed | 283 s |
| Device | declared `cpu`; no device measurement. The job name "run on a GPU" is not evidence of CUDA use |
| Main | reverted by `c879e9a`; its tree is identical to `8d4fc69`'s |
| Artifacts (sha256) | receipt `1f68f497…`, coverage `e17aa153…`, SHA256SUMS `cfd6b3ed…` |
| Checks | `sha256sum -c` OK; `verify_bundle_e24c.py` verified |
| Independent review | GO_TECHNICAL from the independent auditor (rounds 2 and 3, `AUDIT_E24C.md`) |

**Scorer command:** `python -B -m physiotrust.verify.score_e24c <receipt> --sums <sums> --revision 82b8c49… --provenance
<envelope>`. Output: `SCORE_E24C.json`.

## Population (actual scored)

**Counts:**

| Quantity | Value |
|---|---|
| Participants | 203 |
| Videos | 252 |
| Themes | 84 |
| Sessions | 322 |
| Eligible pairs | 202,996 |
| Ties | 2,573 |
| Untied pairs | 200,423 |
| Pairs with earlier same-theme history | 36.2% (clip a), 30.7% (clip b) |

**Other gates:** Stage-0 passed; eye-access violations 0; 113 C1 codes excluded by the mounted exclusion proof.

**Exposure:** the population overlaps heavily with the labels population, so this is **not** an independent
replication of Part L.

## Results (participant-equal weights; 95% crossed participant × video CI, 1,000 draws, conditional on fitted predictions)

| Contrast | Accuracy | Log-loss reduction |
|---|---|---|
| **PH1 − T (primary)** | **−0.00003 [−0.00207, +0.00179]** | **−0.00005 [−0.00088, +0.00063]** |
| PH1 − PH1S (lag surrogate) | +0.00025 [−0.00179, +0.00218] | +0.00009 [−0.00108, +0.00116] |
| PH0 − REF (physiology without taste) | +0.00048 [−0.00206, +0.00273] | −0.00002 [−0.00091, +0.00071] |
| T − REF | +0.00813 [+0.00406, +0.01290] | +0.00739 [+0.00403, +0.01090] |
| T − LAG | +0.00800 [+0.00405, +0.01252] | +0.00751 [+0.00416, +0.01109] |
| B2 − B1 (personal slope) | −0.00132 [−0.00502, +0.00083] | +0.00978 [+0.00271, +0.01750] |

**Arm accuracy and log loss:**

| Arm | Accuracy | Log loss |
|---|---|---|
| B0 | 0.6982 | 0.5779 |
| REF | 0.6986 | 0.5673 |
| T | 0.7067 | 0.5599 |
| PH1 | 0.7067 | 0.5600 |
| PH1S | 0.7064 | 0.5601 |

**Donor control:** −0.0039 versus REF (100 draws; 2.5–97.5% range [−0.0058, −0.0023]); passes.

## Reading

1. **Physiology:** under the frozen design, static clip physiology from both target clips adds no measurable ordering
   information beyond rating history.
   - **What is excluded:** a gain of 0.0018 accuracy points or more (95% upper bound), far below the predeclared
     1-point margin. This is a **precise negative**, not an underpowered one.
   - **Without taste history:** PH0 − REF is also ≈ 0, so physiology does not help even before personal theme history
     is added.
2. **Rating history:** the theme-history effect on this mounted design (T − REF +0.0081) has the same size as on the
   labels (+0.0071), and stays below the margin. The consistency (personal slope) log-loss gain reappears (+0.0098).
3. **Not shown:**
   - that physiology carries no arousal information in general (Team 05/12-style stimulus-level information lives in
     B0's population norm);
   - anything about temporal or trial-resolved physiological representations: only static per-clip summaries
     (`X.FEATURES`) were tested;
   - anything about a neural-specific question.

## Disclosures carried from the P0 audit (`../p0_audit/P0_DISPOSITION.md`)

- **5.1 inner stacking:** not strictly role-independent. The quantified effect is at most 0.0004 accuracy in
  witnesses, which is immaterial to a CI of ±0.002.
- **5.2 pipeline:** not monotone-invariant (cardinal norms and ridge-on-deviation targets). The target is invariant.
- **5.3 tie field:** `tie_inclusive_accuracy` in this receipt uses the historical erroneous formula (acc ×
  untied/total). The exact value is not recomputable from aggregates and is not reported.
- **5.4 horizons:** PH arms use physiology recorded during both target clips (a post-clip-b horizon). T uses only
  pre-clip-a history.
- **5.5 surrogate:** PH1S is a weak surrogate. The flag `trial_specific = false` is moot, because no PH1 gain exists.
- **Coverage fields:** `dataset_coverage_accounting` counts read 0 (inert, inherited). The real counts are listed
  above.
- **Judging eligibility:** no written organizer statement that post-30-Nov runs count for judging was found.
