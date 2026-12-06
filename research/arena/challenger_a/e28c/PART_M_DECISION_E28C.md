# E28C Part M decision (organizer mount, strict-scored)

## Result

**Frozen decision** (`score_e28c/1`, `status: scored`, `problems: []`, `decision_class: scientific`):

| Label | Value |
|---|---|
| Primary | `value_use_gain_excluded` |
| Safety | `value_use_noninferior_to_T` |
| Acquire | `value_acquire_gain_excluded` |

**What this means.** For each query pair, a policy was learned only from participants outside the evaluated fold.
It decided whether to use the same-horizon physiology prediction (P) or the personal-history prediction (T). This
policy did not lower the frozen decision loss by the predeclared 0.005. The whole 95% interval lies below the margin.
Its lower bound is above −0.005, so on average over participants it was non-inferior to T within that margin. This is
a population-average statement, not a guarantee for any individual participant or query.

An outcome-aware oracle (use P exactly when it helps) reached +0.0079 [+0.0063, +0.0101], above the margin, so the
reachability rule did not apply. The oracle reads outcomes. It shows that the margin was reachable within this
outcome-aware action family on these predictions; it is not a power calculation and does not show that any
deployable policy could learn such a gain. The bootstrap is conditional on the fitted predictions and policies.

The acquisition variant also excluded a gain. It decides before seeing physiology, using T's confidence and session
history only.

Together with E27C, this answers the frozen decision-level question at this horizon for this population. Physiology
did not improve the average ordering, and this frozen linear value policy did not turn it into a selective gain.
That is not a claim that no policy could: helpful and harmful reversals were about equally frequent and, as far as
these four frozen features go, not predicted in advance. The regret decomposition is in
[../e28c_closure/E28C_CLOSURE.md](../e28c_closure/E28C_CLOSURE.md).

## Matched comparison

**Population:** the full E27C population, with participant-equal weights.

- 203 participants, 252 videos, 322 sessions.
- 200,423 untied pairs. Of these, 6,733 (3.63% after weighting) have differing T and P decisions.

All values are reductions in decision loss relative to the second policy (positive = better). Abstention cost is
0.35. Intervals are 95%, from a crossed participant × video bootstrap with 1,000 draws, conditional on the fitted
policies.

| Contrast | Mean | 95% CI |
|---|---|---|
| VALUE_USE vs T_ONLY (primary) | −0.00048 | [−0.00198, +0.00093] |
| VALUE_USE vs RANDOM_USE (matched rate) | −0.00005 | [−0.00113, +0.00123] |
| VALUE_USE vs UNCERTAINTY_USE (matched rate) | +0.00040 | [−0.00126, +0.00282] |
| VALUE_USE vs P_ALWAYS | +0.00051 | [−0.00145, +0.00283] |
| VALUE_USE vs MAXCONF_USE | +0.00043 | [−0.00124, +0.00270] |
| VALUE_ACQ vs T_ONLY | −0.00011 | [−0.00060, +0.00039] |
| VALUE_ACQ vs UNCERTAINTY_ACQ | +0.00034 | [−0.00051, +0.00176] |
| P_ALWAYS vs T_ONLY | −0.00098 | [−0.00418, +0.00135] |
| ORACLE_USE vs T_ONLY (unattainable bound) | +0.00789 | [+0.00631, +0.01010] |

Descriptive sensitivity: a participant × theme bootstrap of the primary contrast gives [−0.00194, +0.00097].

**Decision loss by policy:**

| Policy | Decision loss |
|---|---|
| T_ONLY | 0.26472 |
| VALUE_ACQ | 0.26484 |
| RANDOM_ACQ | 0.26497 |
| RANDOM_USE | 0.26515 |
| UNCERTAINTY_ACQ | 0.26518 |
| VALUE_USE | 0.26520 |
| UNCERTAINTY_USE | 0.26560 |
| MAXCONF_USE | 0.26563 |
| P_ALWAYS | 0.26571 |
| ORACLE_USE | 0.25683 |

Log loss, coverage, selective risk and calibration error are in the receipt. VALUE_USE log loss is 0.56009, against
0.55991 for T_ONLY.

**Use accounting:**

- VALUE_USE switched to P on 38.6% of the differing pairs.
- Its changes were 0.61% helpful and 0.79% harmful (shares of all pairs, weighted).
- Matched comparators: UNCERTAINTY used P on 39.8% of the differing pairs; RANDOM is expected to use it on 38.6%.
- VALUE_ACQ acquired physiology for 22.4% of queries; UNCERTAINTY_ACQ for 24.3%.

**Descriptive cost curve:** VALUE_ACQ never beats T_ONLY at any acquisition cost from 0 to 0.01 per acquired query.

**Inner support, per outer fold:**

- 154,889–167,192 inner rows.
- 5,457–7,264 differing rows.
- 159–163 participants.
- Minimum met in all 5 folds.

**E27C reproduction:** the T_ONLY and P_ALWAYS decision losses equal the E27C receipt exactly: 0.2647225340448286 and
0.26570520855353996.

## Scoring and provenance

```
python -B -m physiotrust.verify.score_e28c e28c/mounted --revision a5543289… \
    --provenance e28c/TRUSTED_PROVENANCE_E28C.json
```

- The scorer returned exit 0 and re-derived all three labels.
- `sha256sum -c SHA256SUMS.txt`: both files OK.
- The code manifest at X re-derives to the receipt's `code_sha256` (445f40e1…, 80 files).
- The protocol LF sha256 874d0529… equals the scorer pin.

## Execution

| Item | Value |
|---|---|
| Frozen candidate | `31246e0` (v2, after audit fixes M1/M2), in the `research/arena-claude-20261205` history |
| Execution commit X | `a554328` (parent `327ff80`); its physiotrust tree is identical to `31246e0` |
| Audit | independent `habs-evidence-auditor`: GO_TECHNICAL_WITH_DISCLOSURES on `cbd6f04` and again on `31246e0` (`AUDIT_E28C.md`) |
| Workflow run | 47589365513. Build 00:44:28–00:45:34 UTC; job 00:45:36–00:51:39 UTC; habs elapsed 0:05:54 |
| Receipt | elapsed 302.6 s; analysis 28.5 s |
| Extraction | complete, 0 eye-access violations |
| Device | `cpu`. The probe saw an NVIDIA H100 NVL with CUDA visible, but computation ran on CPU. No CUDA benefit is claimed. |
| Team GPU-hours | 2.2 of 40 after the run |
| Main restored | revert commit `7487b87`. Main's tree is `031bd2a7…` (equal to `327ff80`) and the `process.py` blob is `99297dc0…` |

## Limits (audit disclosures m5, m6, m8–m11 and r1–r5)

- **Population:** this is the same mount as E27C, whose results motivated the design. The result is explanatory,
  not an independent confirmation. No new model claim is made.
- **Retrospective conditional design:** USE conditions on signal quality observed after recording. It is not a
  pre-video forecast.
- **Scope of the negative:** it applies to this frozen 4-feature linear value model with threshold 0. It does not
  apply to every possible policy.
- **Inference:** no distribution-free risk guarantee is implemented (LTT/RCPS not used). The intervals are bootstrap
  intervals conditional on the fitted policies.
- **Training data:** inner models use 3/5 of the data, against 4/5 for outer models.
- **Rate matching:** uses fold-wise counts including ties. The weighted rates (above) differ slightly.
- **Acquire label (r1):** it has no reachability guard of its own. The ORACLE bound above applies to it too.
- **Authorization:** organizer permission was asserted by the owner; the agent has not seen the document. Whether
  December results are eligible for judging, and whether a replacement key was issued after the repository move,
  are **unverified**.
