# E24C ledger: sources turned into executable comparisons (CHALLENGER_A)

**Verification labels:**

| Label | Meaning |
|---|---|
| **Read** | the primary source text was read this session |
| **Metadata** | existence and topic confirmed from search or index metadata; full text not read |
| **Code** | public repository source read at the stated revision |
| **Prior** | background knowledge, not re-read |

## Literature

### Kaplan-Damary, Oz & Stern (2026), *Psychometrika*, doi 10.1017/psy.2026.10145, PMID 42878056 (**Metadata**)

**Full text:** PubMed served a cookie wall, so the full text was not read.

**Finding (from the abstract metadata):** heterogeneity among judges can be differences in preference *order* or
differences in *consistency or confidence*, and a single shared-strength model conflates them.

**Assumptions:** designed paired-comparison judgments, not retrospective comparisons of numerical ratings.

**What transfers:** separate "who orders differently" from "who is more or less decisive".

**Executable comparison in E24C:**

- **Consistency analogue:** B2 adds personal scale, which in a logistic pair model can only change confidence, except
  where it trades off against the position term.
- **Order analogue:** T adds a personal theme history, which can change the order.

**Our measured evidence (labels, exposed):**

| Contrast | Accuracy | Log-loss reduction |
|---|---|---|
| B2 − B1 | −0.0002 [−0.003, +0.002] | +0.0128 [+0.0045, +0.022] |
| T − REF | +0.0071 [+0.0036, +0.0114] | +0.0073 [+0.0043, +0.0104] |

**Reading, with the audit caveat:**

- **B2's accuracy change:** about 0 *by construction*. x_scale is proportional to x_norm, so this is not a test.
- **B2's log-loss gain:** a departure from H0 in the consistency dimension, meaning person-specific predictability
  of how consistently ratings follow the population order.
- **T:** changes the order itself.

**Not claimed:** that their model was implemented. A heterogeneous Bradley–Terry or Thurstone latent-class fit is a
possible stronger comparator. It was not run, because the pair targets here are derived from ratings, not designed
comparisons.

### Luo, Huang & Jeon (2026), response-level mixture IRTree, *Psychometrika* (**not found**)

**Status:** not located by search this session, so no claim is made about its content.

**Nearest verified neighbours (Metadata):**

- Tijmstra, Bolsinova & Jeon (2018), mixture IRTree;
- Tijmstra & Bolsinova (2025), response-mixture IRTree for within- and between-person middle-category use.

**Transferable principle (Prior):** response *process* can vary within person across items and occasions. Applied
here: E24C allows the personal slope and trend to change with history (the rolling cutoff) instead of fixing a
person-level style.

**Limit:** our ratings are continuous slider values (501 distinct values, 7.7% integers), not Likert categories, so
IRTree node structure does not transfer.

### Rocha et al. (2026), *Int J Psychophysiol* 222:113321, doi 10.1016/j.ijpsycho.2026.113321 (**Metadata**)

**Principle:** generalizability theory separates trial, task and session facets. Difference scores need the
reliability of each component.

**What transfers:**

- the person × stimulus interaction is confounded with residual when cells are not repeated;
- design recommendations should target the facet that limits reliability.

**Our evidence:**

- **Repeated cells:** 30 repeated person × video cells in labels and 8 in mounted data, so γ_iv is not identifiable.
  E24C therefore only claims *theme-level*, history-predictable ordering.
- **Precision bound:** fold-seed SD (0.0003) is far below participant and video sampling uncertainty (CI half-width
  about 0.004).

### Bradley–Terry and Thurstone–Mosteller (**Prior**)

**Relation to E24C:** the E24C arm model *is* a covariate Bradley–Terry model for P(R_a > R_b):

- no intercept;
- antisymmetric (x_a − x_b);
- logit link (a probit link would give Thurstone–Mosteller).

**Personal worth:** personal "worth" enters through history covariates, not free per-person parameters. Free
parameters would be unidentified for held participants.

### Judd, Westfall & Kenny (2012) and Westfall, Kenny & Judd (2014) (**Prior**)

**Principle:** stimuli are a random factor.

**Our design:** the bootstrap resamples participants *and* videos, and pair weights use both video draws.

### Gerster et al. (2026), doi 10.64898/2026.06.12.731889 (**brief-reported**, not re-read)

**Principle:** stimulus identity drives EEG "emotion" decoding.

**Extension in E24C (not their claim):**

- **Stimulus-only predictors:** a stimulus-only predictor is B0, which every candidate must beat on the *ordering*
  target.
- **Personal-scale predictors:** these are B2, and cannot improve ordering under H0.

### Guarino (KTH Digital Futures talk, 2026-11-05) (**not read**)

**Status:** no claim. E20, the temporal EEG-syntax campaign, was negative, so no temporal representation is
proposed without a new rationale.

## Competitors

**Revisions:** heads were checked on 2026-12-05 and equal the referee's listed revisions, so no new commits have
appeared.

### Team 32 `HazourliTasnim/habs-totally-spies` @ `71a489fa` (**Code**, `analysis.py` lines 17–30 and 124–133)

**Estimand:**

- **Target:** E3 is a rating minus other viewers' mean for the same video.
- **Score:** within-participant Pearson r, Fisher-averaged.
- **Null:** a same-video shuffle.

**Their claim:** the within-person score "removes personal scale use".

**Mathematical check (ours):** under a pure scale null R = a_i + b_i·μ_v, their target is (a_i − ā) + (b_i − b̄)·μ_v.
Within a participant this is perfectly linear in μ_v, with a *person-specific signed slope*.

- **Consequence:** a predictor equal to sign(b_i − b̄)·norm_v reaches within-person r = +1 for every participant.
- **Why the null does not catch it:** the same-video shuffle destroys who-felt-what, including scale. So a person-level
  scale correlate combined with stimulus information could appear as an "individual component".
- **Conclusion:** within-person correlation removes affine transforms of the *score*, but not scale heterogeneity
  embedded in the deviation *target*.

**Not claimed:** that their reported numbers are scale artefacts. We only state that their estimand does not exclude
scale. E24C's ordering target does.

### Team 11 `Louisagzz/hackaton-habs` @ `16a42ac9` (verified in the E23C ledger)

**Finding:** strong previous-rating baselines.

**Adopted:** REF and T are rating-history references that physiology must beat (Part M primary: PH1 − T).

### Team 12 `mathiaschebbah/habs` @ `1d7837b0` (brief-reported)

**Lesson:** the raw-EEG gain shrinks against a stronger body-only comparator.

**Adopted:** the Part M comparator includes taste history, not only context.

**Not adopted:** a body-only control. E24C makes no *neural*-specific claim.

### Team 05 `ShuaiLUO2024/habs-team05-physio-sync` @ `161ac0de` (brief-reported)

**Finding:** clip-level audiovisual features dominate.

**Relation to E24C:** in E24C such features live in B0, the population ordering, which is the floor every arm
starts from.

### Team 06 `miakovlevv/habs-team06` @ `1c6a3312` (brief-reported)

**Lesson:** preregistration and the exploration–confirmation split.

**Mirrored by:** the freeze was committed (`de45dc9`) before the Part L run, with outcome labels pre-specified. The
population is still exposed, so the analysis remains explanatory.

**Teams 01, 09, 14, 24 and the remaining repositories:** not re-inspected this round; no claims.

## HABS Insights relevance (**Read**: insights.habs.ai public page; habs.ai returned only a title)

**What the platform describes:** an A/B comparison of two creative routes using audience-level physiological and
brain-derived scores. It shows audience filters, and no individual-level prediction or uncertainty statement was
found.

**What E24C contributes to that use case:**

1. **Personal scale:** a person's rating scale cannot change their *ordering* of two stimuli (P1, exact), but people
   differ predictably in how consistently they follow the population ordering (B2 log-loss gain).
   - **Implication:** individual "differences" measured in rating magnitudes, such as deviation or DD targets, can be
     mostly scale.
2. **Individual orderings:** with earlier ratings of sibling stimuli, individual orderings depart predictably from the
   population ordering, but only by about +0.7 accuracy points (arousal ratings, lab stimuli).
   - **Practical implication:** for two-route comparisons on this data, the population ordering is a strong default.
     Personal rating history adds only a small, margin-unresolved ordering gain.

**Not claimed:** E24C does not validate any HABS proprietary indicator. Arousal ratings are not preference,
engagement or commercial effectiveness.
