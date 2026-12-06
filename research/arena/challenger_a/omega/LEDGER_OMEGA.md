# PROJECT OMEGA: transfer ledger (CHALLENGER_A, 2026-12-05)

**Verification labels:**

| Label | Meaning |
|---|---|
| **Read** | the primary text was read this session (open access) |
| **Code** | public source read at the stated revision |
| **Metadata** | existence confirmed only |
| **Not verified** | searched, not found |

## Literature → executable comparison

### Kaplan-Damary, Oz & Stern (2026), *Psychometrika*, doi 10.1017/psy.2026.10145 (**Read**)

**Scope of reading:** the abstract, sections 1–4 and the model and estimation sections (open access, CC BY). The
application and discussion were seen as a summary only. The model R code was not opened.

**Exact result:**

- **Model:** judge-level multiplicative confidence, P(i ≻ j) = F[(λ_i − λ_j)·e^{α_k}] with α_k ~ N(0, σ²), combined
  with latent classes u that carry distinct worth vectors λ^(u) (distinct orderings).
- **Identification:** one item is fixed per class; class labels are not identified.
- **Estimation:** ML or EM with quadrature.
- **Ties:** not addressed.
- **Empirical finding:** on three forensic-statement studies (about 120 judges each), mixture plus random-effect
  confidence fits better than mixture alone. The authors read this as intra-individual confidence variation.

**Assumptions:**

- normal α with constant variance;
- independent comparisons in the standard errors (violated);
- weak identification without repeated judge comparisons;
- no holdout validation.

**Overlap:** this substantially pre-empts any novelty claim about "confidence versus ordering" heterogeneity.

**What transfers:** the exact consistency-only parameterization. E25C's RC arm is their e^{α} scaling, estimated
causally per person (MAP from prior history only) instead of by marginal ML.

**What does not transfer:**

- designed paired comparisons, versus our rating-derived within-session comparisons;
- mixture classes, which need many comparisons per judge (we use a theme-level residual instead).

**Executable improvement:** RC as the consistency comparator that the ordering arm RT must beat.

**Falsification test:** RC − R0 should improve log loss but not accuracy (fixture D, then real data).

**Evidence (E25C Part L, exposed labels):** RC − R0 log loss +0.0081 [+0.0032, +0.0138], accuracy −0.00002 [−0.0003, +0.0002]. Consistency improves the proper score and, empirically, reorders almost nothing. *Corrected 2026-12-05:* the frozen RC arm scales only the stimulus term, so reversal is possible in principle (fold-0 witness in `../ascent/math/MATH_ASCENT.md`). A strictly direction-preserving arm must scale the complete reference logit, exp(a_i)·η_ref (`../e25c/PART_L_DECISION_E25C.md`).

### Luo, Huang & Jeon (2026), *Psychometrika*, doi 10.1017/psy.2026.10146 (**Read**)

**Scope of reading:** the abstract, introduction, simulation results and §5 (open access). The model sections were
seen as a summary. The repository README was read.

**Exact result:**

- **Model:** a response-level mixture of two IRTree processes (linear versus nested) with person and item prevalence
  effects, so a person can switch process across items.
- **Finding:** on verbal-aggression data (N = 316, 24 items), LPT prevalence is about 0.49, and MIX-R has the best
  LOOIC.

**Assumptions and limits:**

- conditional independence;
- class heterogeneity may be residual dependence;
- no ground truth for process labels.

**What transfers:** a per-person-session monotone map is an assumption, and response processes may vary across items
within a person.

- **E25C's guarantee:** invariance to any per-session strictly increasing map.
- **Not covered:** item-specific response processes (which would make the latent → rating map item-dependent within
  a session). These are **not** removed by rank-native processing.

**What does not transfer:** IRTree node structure. Our ratings are near-continuous sliders (501 values).

**Falsification test (future):** stability of α̂ between early and late history within a session.

### Bradley–Terry / Thurstone; Khetan & Oh 2016 (rank breaking); Jiang–Lim–Yao–Ye (Hodge); Park et al. 2015 (**Prior**, not re-read)

**What is applied:**

- the population is a participant-equal, tie-split, hierarchically penalised BT;
- per-clip residuals mean the effective count is the number of clips, not c(c − 1)/2 pairs (the rank-breaking
  dependence lesson);
- pair weights 2/c in the α̂ estimation;
- the crossed bootstrap resamples participants and videos.

**Not claimed:**

- global ranking coherence: pair-specific predictions use different histories at each cutoff, and no
  common-information-state test was run;
- low-rank collaborative ranking: not run (3 videos per theme; sparse personal history).

## Competitors (public repositories only; no private resources)

### Team 24 `claragarciaperez9/24-team-neuroai-habs` @ `4f0f7602` (**Code**: `load_signals.py`, `train.py`, diff from `50dd7c3`)

**Verified facts:**

- **Split:** despite the commit title "split on participant", `4f0f760` *removes* the participant-level
  `GroupShuffleSplit`. It replaces it with `_chronological_split`, a 70/30 split within each participant-day
  recording (`load_signals.py:342-361, 486`). The same people appear in train and test.
- **Checkpoint selection:** every epoch is evaluated on the test loader, and the best balanced-accuracy state is
  kept and then reported on that same test set (`train.py:361-385`). The reported held-out score is
  selection-optimistic.
- **Causality:** filtering is causal (`sosfilt`). However, `resample_poly` runs over the whole video segment before
  windowing (`:324`), so each window has a short polyphase look-ahead beyond its nominal end.
- **Target:** low/medium/high arousal class per video, from the last valid window.
- **Runs:** 47535896876 and 47525360470 completed successfully.

**What transfers:** engineering ideas (10 s causal context, 2 s stride, incremental GRU). These are not adopted:
our mounted precise negative concerns static features, and a temporal representation would need its own freeze.

**What does not transfer:** their selection practice. Their classification accuracy is not comparable to our
pairwise ordering accuracy (different target, population and information boundary).

### Team 12 `mathiaschebbah/habs` @ `1d7837b0` (referee-reported; not re-read)

**Reported result:** the raw-EEG increment over a strong body-only comparator is 0.0139 bpm [−0.0084, 0.0370].

**What transfers:** matched comparators and negative-result discipline. Our E24C Part M reports a precise negative in
the same spirit.

### Team 05 `ShuaiLUO2024/habs-team05-physio-sync` @ `161ac0de` (referee-reported)

**Reported result:** strong stimulus-only CLIP prediction (Spearman 0.80 and 0.88), with physiology changing it by at
most 0.002.

**Relation to ours:** consistent with our finding that population stimulus ordering dominates (B0/R0 ≈ 0.70 pairwise
accuracy).

### Team 32 `HazourliTasnim/habs-totally-spies` @ `71a489fa` (**Code**, E24C ledger)

**Target:** deviation from the others' mean.

**Scale invariance:** the *target* is not invariant to person-specific monotone maps. Their within-person Pearson
correlation is invariant only to affine transforms of the *prediction*, not to nonlinear transforms of the *target*.

**Not claimed:** that their results are invalid.

### Team 11 `Louisagzz/hackaton-habs` @ `16a42ac9` (**Code**, E23C ledger)

**What transfers:** strong previous-rating references. Mirrored by T, R0, RC and RT, which are history references
that physiology must beat.

### Team 06 `miakovlevv/habs-team06` (referee-reported)

**What transfers:** freeze-before-outcome discipline, mirrored by `f609ffa` (pushed before the E25C run) and
`de45dc9`.

### Remaining monitored repositories

Teams 01, 09, 14 and the others were not re-inspected this round. No claims are made about them.

## HABS public context

| Item | Status |
|---|---|
| HABS–Microsoft collaboration, 10 March 2026 (PR Newswire) | **Metadata**: cognitive-intelligence APIs on Microsoft cloud; more than 20 stated cognitive and emotional states, one of which is "purchase intention" |
| HABS Insights | **Read** earlier: audience-level A/B creative comparison |
| Publicis/Razorfish collaboration and VivaTech presentation | **Not verified** (searched; not found) |
| Guarino, "The organisation of experience", KTH Digital Futures, 5 Nov 2026 | **Not verified** (seminar abstract not found) |
| Gerster et al. (FACED stimulus confound) | brief-reported, not re-read |

**Relevance of our evidence:**

1. In this data, **population stimulus ordering dominates** individual ordering (about 0.70 accuracy).
2. **Personal confidence/consistency** is predictable, and empirically reorders almost nothing. It is not guaranteed
   to preserve ordering in the frozen RC parameterization.
3. **Personal theme history** reorders about 0.6–0.8 points (E25C +0.0064, E24C +0.0071 to +0.0081, with differing tie
   denominators). This is below the 0.01 margin, on exposed populations, and explanatory only.
4. **Static clip physiology adds nothing** measurable to individual ordering (E24C Part M, precise negative).

For an audience-level A/B product, this argues for reporting population orderings with calibrated uncertainty, and
against individual-level "preference" claims from static physiology. We make no claim about HABS's proprietary
indicators, or about purchase intention.
