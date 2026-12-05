# E23C competitor and literature ledger (CHALLENGER_A)

Each entry follows the chain: finding → evidence → limitation → transferable principle → experiment → our measured
result.

**Verification labels:**

- **Verified this session:** read from the public repository files named.
- **Brief-reported:** taken from the owner's mission brief, not re-read.
- **Prior knowledge:** a literature citation recalled from background knowledge. It was not re-read this session, so
  check it before formal citation.

## Competitors

### Team 11 (`Louisagzz/hackaton-habs` @ `16a42ac9`), verified this session

**Source:** `docs/research/master_scientific_report.md`.

- **Finding:** physiology added beyond stimulus and ratings did not reach their final criterion. "No usable same-person
  exact-video repeat across days" was recovered. Their 1,945 theme-matched comparisons were declared "neither
  test-retest reliability nor an irreducible model-error estimate", because theme matching confounds day differences
  with within-theme stimulus variation.
- **Limitation:** their theme-matched comparisons are *cross-day* and keep the person × day shift and the stimulus
  effect.
- **Transferable principle:** the absence of exact repeats blocks retest reliability.
- **Our experiment:** E23C Part L makes theme siblings identifiable *within one session*, with exact additive
  cancellation. Day shift, person level and stimulus effects all cancel in D.
- **Our measured result:** TASTE − T0 = +0.077 [+0.045, +0.107] and TASTE − DRIFT = +0.027 [+0.004, +0.049] (labels,
  exposed).
- **Numbers from the brief:** cross-day previous-ratings MAE 1.5727 vs +rest EEG 1.5712. These are brief-reported, not
  re-read here.

### Team 32 (`HazourliTasnim/habs-totally-spies`, HEAD), method verified this session

**Source:** `analysis.py`.

- **Finding:** their E3 target is a person's rating minus the other viewers' mean for that video. It is scored with a
  within-participant Pearson r, Fisher-averaged, against a same-video shuffle null.
- **Strongest evidence:** about 0.083 for valence (brief-reported, not re-read).
- **Limitation:** within-participant correlation pools a participant's sessions across days. It therefore keeps
  person × day shifts, and it has no control for within-session drift. Their features are z-scored over the
  *whole* session, future trials included.
- **Transferable principle:** they correctly remove video effects and person scale.
- **Our experiment:** the DD estimand also removes the person × session shift exactly. The DRIFT comparator shows that
  non-additive drift alone reaches +0.050 DD concordance over context.
- **What this means for them:** an E3-type within-person score can include drift and session shifts and still read as
  "individual response".

### Team 12 (`mathiaschebbah/habs`), brief-reported only

- **Finding:** the raw EEG gain over enriched Ridge (0.1085 bpm) shrinks to 0.0139 bpm against a stronger body-only
  comparator.
- **Transferable principle, adopted:** the comparator must contain the strongest non-target source. In E23C Part M,
  physiology must beat a *rating-history* reference (TASTE) to be useful, not just context.

### Team 05 (`ShuaiLUO2024/habs-team05-physio-sync`), brief-reported only

- **Finding:** CLIP features dominate clip-level prediction, and physiology adds almost nothing beyond them.
- **Our measured result:** the DD estimand is immune by construction. Any clip-level (stimulus) predictor scores exactly
  0.5 on DD, as the CAL5 identity demonstrates for additive predictors.

### Others

Teams 06, 01, 09, 07 and 24, and the additional repositories, were **not re-inspected this round**. No claims are made
about them.

## Literature

- **Judd, Westfall & Kenny (2012), DOI 10.1037/a0028347** (prior knowledge):
  - **Principle:** stimuli are a random factor.
  - **Adopted:** our bootstrap resamples participants *and* videos (zero-self-pair crossed). Effective precision is
    bounded by 252 videos and 84 themes, not by 700k quadruples.
- **Westfall, Kenny & Judd (2014), DOI 10.1037/xge0000014** (prior knowledge):
  - **Principle:** in crossed designs, power plateaus in the number of participants when stimuli are few.
  - **Implication for the design recommendation:** add stimuli and themes, not only participants.
- **Generalizability theory** (PMID 41520835, from the brief; classical Cronbach and Shavelson & Webb):
  - **Principle:** with one observation per person × stimulus cell, the p × s interaction and the residual are
    confounded.
  - **Our statement:** exactly this non-identifiability, measured as 30 repeated cells.
  - **D-study implication:** a ≥ 2-exposure subsample is the missing condition for a retest ceiling.
- **Hönekopp (2006), "Once more: is beauty in the eye of the beholder?"** (prior knowledge):
  - **Principle:** separates private from shared taste using repeated ratings.
  - **Analogue:** E23C uses theme siblings instead of repeats. It is a theme-level lower bound and makes no novelty
    claim for the decomposition itself.
- **Gerster et al. (2026), DOI 10.64898/2026.06.12.731889** (brief-reported):
  - **Principle:** stimulus identity drives EEG "emotion" decoding.
  - **Extension, not a claim they made:** E23C's DD estimand is a formal guard against the stimulus-identity
    confound *and* against person-level rating style.

**Novelty statement:** the double-difference interaction contrast is classical (a 2 × 2 interaction or G-theory p × s
term). Our contribution is applied and methodological:

- an executable additive-identity check;
- a recency-matched comparator;
- a ratings-history reference that any physiological individual-response claim must beat;
- measured values on HABS data.
