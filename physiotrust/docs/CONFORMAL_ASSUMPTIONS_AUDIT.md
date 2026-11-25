> Published copy of a note from the team's local research archive. Receipts and logs it names stay local (they are aggregate-only, but tied to restricted runs); their values appear in `../evidence.json` with the sha256 of each source file.

# What the reliability intervals can and cannot claim (code audit, 2026-11-25)

**Scope:** `research/h100/reliability_intervals.py` at `56bb131`, and its eye-free copy in `physiotrust/method/`.
Every statement below is checked against the source, not against earlier write-ups.

## Construction (as implemented)

1. **Outer split.** Participants are split into 4 outer folds (`session-outer`). Each held fold is predicted by M18
   fitted on the other three.
2. **Calibration.** Inside the training part, participants are split again into 3 folds (`reliability-cal`). Each
   calibration session's errors come from an **inner** M18 fitted on the other two inner folds.
3. **Scale.** A session's personal scale is (sum of leave-one-support-out |error| + 5·tau) / (n + 5). The prior tau is
   the ID-balanced mean calibration error at the budget.
4. **Multiplier.** Per coordinate, the multiplier is the smallest score whose participant-weighted CDF reaches the
   level. The score is |error| / scale, and each of the N calibration participants carries weight 1/(N+1), split
   evenly over that participant's queries.
5. **Interval.** prediction ± multiplier × scale, per coordinate and level.

## Assumption by assumption

| Question | Finding | Consequence |
|---|---|---|
| Are calibration and held residuals produced by the **same fitted model**? | **No.** Calibration residuals come from inner models fitted on about 2/3 of the training IDs; held residuals come from the outer model fitted on all of them. | The split-conformal finite-sample theorem does **not** apply as stated. The scheme is a cross-fitted (CV+-like) construction. Inner models see less data and typically err more, so the expected bias is **conservative**. This is consistent with C2 over-coverage (0.835 / 0.939 with about 24 calibration IDs). On H100 (about 82 IDs) coverage is 0.812 / 0.912, close to nominal. |
| Is normalization comparable? | Yes in form. Each model uses its own training-only `scale_for`, so calibration scores and held errors are both normalized by their own model's training scale. | Small scale differences between inner and outer models add to the approximation; not separately quantified. |
| Unit of exchangeability | **Participants.** Weights are per ID, split over that ID's queries. Repeated clips of one person never count as independent. | The weighted quantile follows the clustered/hierarchical idea (pooled-CDF style, Dunn, Wasserman & Ramdas). The guarantee in that literature is for exchangeable groups; we rely on **IDs being exchangeable**, which pooled cohorts may violate (cohort mix: 81% cohort 2 on H100). |
| Shared stimuli | All participants watch overlapping videos, so errors are dependent across IDs through video effects. | Exchangeability holds only conditionally on the fixed video set. The ID bootstrap ignores video-level uncertainty. The double-unseen (new theme) node probes this shift and stayed calibrated (0.814 / 0.913 on H100), but that is an empirical check, not a guarantee. |
| Is the prior tau a symmetric function of calibration + test? | No. tau uses calibration sessions only, and the held session's scale also uses that tau. | Mild departure from exchangeability; same direction as any data-dependent score function. |
| Finite-sample correction | Weight 1/(N+1) per ID; level unreachable when level > N/(N+1). The function then returns the maximum score (a **cap hit**) instead of an infinite bound. | Cap hits must be zero for the 1/(N+1) correction to be honoured. The frozen V5 required 0 cap hits, **but the scorer did not enforce it** (now fixed: `scorer_v5/`). H100 rerun: 0 cap hits, so its decision is unchanged (byte-identical). |
| Marginal or conditional coverage? | **Marginal** over participants and queries, **per coordinate**. Not simultaneous across the 10 coordinates, and not conditional on the person. | On H100 at 80%, 7 of 109 IDs are more than 10 points under nominal (binomial noise alone produces some). A user must not read a single person's interval as a personal guarantee. |
| Subgroup coverage | Modality coverage is even (0.81 / 0.91 in every modality on H100). Cohort-conditional coverage was not computed. | Cross-cohort validity is untested. |
| Budgets other than 5 | Tested locally on C2 only, in E2 (`RESULTS.md`; exploratory). | The engine now returns one-size intervals at budget 0 and personal intervals at budgets 1–10 (`capabilities.json`, frozen rule). Only budget 5 has H100 evidence. |

## Wording rule for every report and for the engine output

Use **"empirically calibrated, participant-cluster conformal-style intervals (cross-fitted)"**.

- Do not write "distribution-free guarantee", "exact coverage" or "conformal theorem" for these intervals.
- Coverage statements must say "marginal, per coordinate, measured on the named population".
