# HABS public research and product context (CHALLENGER_A, Workstream D, 2026-12-05)

**Scope:** public pages and public repositories only. Nobody was contacted.

**Labels:**

| Label | Meaning |
|---|---|
| **Verified** | read on a public page this session |
| **Vendor claim** | stated by HABS or a partner; not independently checked; **not** validated by our data |
| **Not viewed** | exists but was not read or watched |

**This file does not:**

- claim any mentor preference, endorsement or private organizer intent;
- treat a public research interest as a jury criterion. The jury criteria are the organizer guideline weights, recorded in `INDEX.md`.

## 1. Public research direction

### 1.1 KTH Digital Futures seminar, 5 Nov 2026, 13:00–14:00 CET

**Status:** Verified (event page abstract). The recording exists but is **Not viewed**.

- **Speaker:** Domenico Guarino, listed as Chief Scientific Director at HABS.
- **Abstract, paraphrased:**
  - Experience is temporally organised.
  - Neuronal population states form reproducible trajectories.
  - EEG microstate sequences carry dependencies beyond dwell times and beyond first-order Markov predictions.
  - Stimulus presentation reshapes those dependencies.
  - This may allow identifying classes of individual responses that could inform general AI models.

**Connection to our evidence (committed, not new):**

- **What E20 tested:** whether second-order microstate transition surprisal (arm T3) adds to arm T2. This is exactly
  the "beyond first-order" structure the abstract describes.
- **Result:** `practical_gain_excluded`, with T3 − T2 within-video concordance = +0.00015 [−0.00469, +0.00650]
  (203 IDs, 100,838 untied pairs; `EMPIRICAL_SUPREMACY_ACCEPTANCE.json:mounted_executions.E20`).
- **How to read it:**
  - It is a negative result **for our endpoint** (within-video concordance of ratings under our data-role rules). It
    is not a refutation of the seminar's claim, which concerns sequence structure itself.
  - Both can be true. Higher-order dependencies can exist and be stimulus-modulated without adding decision-relevant
    information beyond the T2 reference on a 10-s clip.

### 1.2 Gerster et al. 2026, stimulus-identity confound on FACED

**Status:** Verified (abstract via Crossref plus public repository README).

- **Authors:** Gerster, Sirotina, Orlovskii, Hertz, Champaud, Guarino, Tulli.
- **Publication:** openRxiv preprint, posted 2026-06-16, doi:10.64898/2026.06.12.731889.
- **Repository:** `moritz-gerster/faced-stimulus-confound` @ `156d1efc`, MIT licence.

**Finding:** on FACED (123 subjects, 9 emotion categories), EEG classifiers largely decode **which stimulus** was shown
rather than the emotion category. The paper gives five design recommendations.

**README-reported numbers (as stated there; not replayed by us):**

- intra-subject accuracy 58.8%, versus 71.3% in a one-video-per-emotion setting;
- a "subjective-label discordant" figure of 15.3% against 11.1% chance;
- the same pattern for the CLISA method.

The exact definitions are in the README and were not re-derived.

**Connection:**

- This is the same lesson as Teams 05 and 32 found on HABS: stimulus or video identity dominates the rating signal.
  It also matches our own design rule, which keeps video and theme separated and controls for population and context
  before crediting physiology.
- Our E24C Part M result is consistent with it:
  - Static clip physiology added nothing beyond T, the strongest personal-history model: PH1 − T =
    −0.00003 [−0.00207, +0.00179], `physiology_ordering_meaningful_gain_excluded`.
  - T itself beat the population-plus-context reference REF only by a small margin: T − REF = +0.0081
    [+0.0041, +0.0129], on an exposed population. This is not an independent replication.
- **Not comparable:**
  - FACED is a different dataset with different labels (categorical emotion versus HABS continuous ratings).
  - Their accuracy and our pairwise-ordering deltas are different endpoints.

## 2. Public product context

### 2.1 HABS Insights (public product page)

**Status:** Vendor claim.

- **Data asset:** the page describes a "BrainBank" of about 2,400 people and 100,000+ hours of brain data.
- **Scores:** attention, engagement, memorisation and related states, for content and advertising.
- **Headline claim:** an increase of +12 HABS-score points corresponds to an estimated +18% in brand recall.

**What our data can and cannot say:**

- These metrics and the recall claim are **not** validated by our evidence.
- None of our endpoints measures attention, memorisation or recall.

### 2.2 Publicis / Razorfish × HABS at VivaTech

**Status:** Verified (public page dated 16 June 2026, updated 17 June 2026). The metric definitions are vendor claims.

**Metrics:**

| Source | Metrics |
|---|---|
| HABS side | attention, attractiveness, engagement, memorisation, differentiation, rejection risk, clarity |
| Razorfish side | like/reaction intention, purchase intention, trend authenticity, brand affinity |

**Temporal presentation:**

- A first-3-s "hook".
- Chronological peaks across the content.

**Connection:**

- The product view is time-resolved within a short clip. That is the same information-time question as our
  same-horizon work: what is decision-relevant **by when**.
- Our literature check (`LITERATURE_VERIFIED.md`, Benedek & Kaernbach 2010) shows that stimulus-locked phasic EDA
  rarely starts before about 1 s. Its response tail to late content falls after a 10-s clip ends.
- **Design caution (not a measured claim):** a 3-s hook read from EDA would mostly reflect tonic state and carry-over.
  EEG and heart-rate latencies are shorter: Team 12's paper places EEG at under 1 s and HR or breathing at 1–3 s.

### 2.3 Microsoft collaboration

Metadata only, carried over from the earlier ledger. It was not re-checked this session and nothing is claimed about
its content.

## 3. Why our question fits the stated interests (interpretation, labelled as such)

**Our question:** *when should additional individual evidence change a prediction?* It is the decision layer that any
time-resolved neuro-marketing score needs before it is trusted. It covers:

- **Shared versus personal prediction:** personal rating history leaves only a small ordering residue over population
  plus context (E24C T − REF +0.0081), and static clip physiology adds nothing beyond that history (PH1 − T ≈ 0). The
  amount of personal calibration needed may be adaptive (E19 Stage C, exploratory: adaptive 7.440 against fixed K10
  9.523 usable slots, point estimates only; equal quality is not established).
- **Signal validity:** when a measurement is informative and when it is invalid (E13/E14 gain-invariance failure
  through absolute gates; Team 19's contaminated-reference result).
- **How much evidence is needed:** E19 session-fraction assurance 0.9083 [0.8532, 0.9541], set against E16's
  marginal-versus-joint gap. The guarantee concerns physiological coordinates and does not transfer to ordinal arousal
  decisions.
- **When to abstain:** a reject or abstain action rather than a forced score.

**Limits of this argument:**

- It is an interpretation of public material, not organizer guidance.
- Our data cannot validate the proprietary metrics or purchase intention.
- The KTH talk recording was not viewed, so any framing beyond its abstract is unsupported.
