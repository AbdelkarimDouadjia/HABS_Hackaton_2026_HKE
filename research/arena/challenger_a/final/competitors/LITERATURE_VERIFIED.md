# Verified literature for the final design (CHALLENGER_A, Workstream D, 2026-12-05)

**Verification routes:**

- Crossref REST API (`api.crossref.org/works/<doi>`) for bibliographic fields;
- PubMed E-utilities for abstracts;
- PubMed Central for open-access full text;
- the arXiv export API;
- publisher landing pages where they are open access.

**Labels:**

| Label | Meaning |
|---|---|
| **Full text** | the relevant passages were read |
| **Abstract** | only the abstract was read |
| **Bibliographic** | only metadata was confirmed |
| **Not verified** | standard reference cited from knowledge, not checked online this session |

## Electrodermal activity: what a 10-s clip can and cannot contain

### Benedek, M., & Kaernbach, C. (2010)

A continuous measure of phasic electrodermal activity. *Journal of Neuroscience Methods*, 190(1), 80–91.
doi:10.1016/j.jneumeth.2010.04.028. PMID 20451556, PMCID PMC2892750. **Full text** (PMC open access).

**Verified facts:**

- **Response window:** classic trough-to-peak scoring attributes to the stimulus those SCRs that occur within a
  predefined window, "typically 1–3 s or 1–5 s after the stimulus" (citing Dawson et al. 2007). A minimum amplitude
  criterion of about 0.05 µS is often applied.
- **Their own study:**
  - CTTP window 1–4 s, minimum 0.05 µS.
  - Response onset was typically found no earlier than about 1 s after stimulus onset.
  - The average driver impulse had onset latency 1.38 s and offset latency 3.23 s.
  - The 1–4 s interval captured about 92% of the driver response.
  - These come from **discrete 120-ms noise bursts** with ISIs of 2–8 s, not continuous videos.
- **Decomposition:**
  - Skin conductance = tonic level (SCL) + phasic activity.
  - Deconvolution uses a Bateman (biexponential) impulse response, initially with τ1 = 0.75 s and τ2 = 2 s.
  - The resulting phasic driver has a zero baseline and compact impulses averaging under 2 s.
  - The **time integral of the phasic driver over a response window** is proposed as the event-related indicator.

**Implications for the same-horizon successor.** These are design constraints, not results.

1. **Early bins carry little stimulus-locked phasic EDA.** In a crop starting at onset, the first ~1 s carries
   mainly tonic level and recovery from earlier responses. A late block is where phasic responses can appear.
2. **A positive derivative is not a sudomotor driver.** The driver needs deconvolution with an impulse response and a
   tonic estimate. Our E26C candidate's causal derivative features must be described as "causal EDA derivative
   summaries", not as driver estimates.
3. **The response tail is lost.** Stimulus-locked responses to late clip content extend past the clip end, which our
   pre-rating crop excludes. A 10-s crop is structurally truncated for late events.
4. **Continuous stimulation is not discrete stimulation.** Their latency numbers come from discrete stimuli. Applying
   them to continuous video is an assumption, to be stated.

### Boucsein, W., Fowles, D. C., Grimnes, S., Ben-Shakhar, G., Roth, W. T., Dawson, M. E., & Filion, D. L. (2012)

Publication recommendations for electrodermal measurements. *Psychophysiology*, 49(8), 1017–1034. Society for
Psychophysiological Research Ad Hoc Committee on Electrodermal Measures. doi:10.1111/j.1469-8986.2012.01384.x.
PMID 22680988. **Abstract only**: the full text is not open access and was not read this session.

**Verified from the abstract:**

- It is a stand-alone recommendation source covering endosomatic, exosomatic DC and exosomatic AC recording, plus
  ambulatory and fMRI-environment issues.
- It recommends **what details publications should report** for EDA methods and results.

**Not verified this session:** any specific numeric latency window or amplitude criterion *from this paper*. The
window values above are from Benedek & Kaernbach's text. **Do not attribute numeric criteria to Boucsein et al.
without reading the full text.**

**Implication:** our paper should report the EDA recording technique as available from organizer metadata, units
(µS after the organizer calibration), scoring definitions, window and filter. This follows the reporting spirit of
the recommendations.

## Costly evidence acquisition

### Janisch, J., Pevný, T., & Lisý, V. (2019)

Classification with costly features as a sequential decision-making problem. arXiv:1909.02564. Posted 2019-09-05.
**Abstract** (arXiv API).

Features are acquired for a cost under a per-sample budget, with average and hard budget variants. The problem is
converted into an equivalent MDP and solved with deep RL. Missing features are handled in a sparse-training setting.

### Janisch, J., Pevný, T., & Lisý, V. (2024)

Classification with costly features in hierarchical deep sets. *Machine Learning*, 113(7), 4487–4522.
doi:10.1007/s10994-024-06565-4. Open access, CC BY 4.0. **Abstract + method sections** (publisher HTML).

**Verified facts:**

- **Objective (their Eq. 1):** minimise E[ℓ(y_θ(x), y) + λ·c(k_θ(x))], with λ a trade-off between accuracy and cost.
- **Alternatives:** a per-sample average budget b, or a hard budget.
- **Action space:** features ∪ class labels, where a class label is a terminal action. Choosing a feature yields a
  reward proportional to its negative cost and reveals its value.
- **Structure:** hierarchical deep sets and hierarchical softmax handle structured (nested-set) inputs.

**What transfers to our value-of-evidence demonstrator:**

1. **Action set.** Our action set {population prediction, adjust confidence, personal ordering, request physiological
   evidence, abstain, reject invalid measurement} is a CwCF action space. Its terminal actions are the decision and
   abstention; its acquisition action is physiology.
2. **λ is the acquisition cost.** The myopic rule "acquire iff V(X) > cost" is the one-step special case.
3. **No RL needed for a single acquisition step.** With one optional acquisition and calibrated probabilities, the
   value can be computed in closed form. Their RL machinery is unsupported complexity here.
4. **Order-insensitive comparator.** Deep sets give a permutation-invariant representation. Applied to temporal
   blocks, they are a principled choice for the "O" arm, matched to a time-ordered "P" arm.

### Value-of-information background (bibliographic only)

**Howard, R. A. (1966).** Information value theory. *IEEE Transactions on Systems Science and Cybernetics*, 2(1),
22–26. doi:10.1109/TSSC.1966.300074. **Bibliographic** (Crossref).

**Raiffa, H., & Schlaifer, R. (1961).** *Applied Statistical Decision Theory*. Harvard University, Graduate School of
Business Administration. **Not verified** online this session.

**Note for Workstream B:** with r(p) = min(p, 1 − p, c), r is concave because it is the minimum of affine functions.
Under correct conditional probabilities, P(Y | X) = E[P(Y | X, Z) | X] by the tower property, so Jensen gives
E[r(P(Y | X, Z)) | X] ≤ r(P(Y | X)), that is, V ≥ 0. V ≤ r(P(Y | X)) follows from r ≥ 0. This is textbook expected
value of sample information, not a novelty claim.

## Representation learning and foundation models

### Cheng, J. Y., Goh, H., Dogrusoz, K., Tuzel, O., & Azemi, E. (2020)

Subject-aware contrastive learning for biosignals. arXiv:2007.04871. Posted 2020-06-30. **Abstract.**

Self-supervised contrastive learning for EEG and ECG with (1) a subject-specific contrastive loss and (2) adversarial
training for subject invariance, plus time-series augmentations.

**Relation:** Team 36's intra arm and Team 03's within-participant negatives follow the same idea. Team 36 found that
reducing the participant shortcut did not improve arousal decoding.

### El Ouahidi, Y., Lys, J., Thölke, P., Farrugia, N., Pasdeloup, B., & Gripon, V. (2025)

REVE: A foundation model for EEG — adapting to any setup with large-scale pretraining on 25,000 subjects.
arXiv:2510.21585. Posted 2025-10-24. **Abstract.**

- **Pretraining:** masked autoencoding with a 4D positional encoding for arbitrary length and electrode layout;
  more than 60,000 hours of EEG from 92 datasets and 25,000 subjects.
- **Weights:** `brain-bzh/reve-{small,base,large}` on the Hugging Face Hub, licence tag `other` (custom). The
  anonymous API reported them not gated at check time; the licence text was not read.
- **Pretraining overlap with HABS:** **not verified.** The HABS release is 2026, so overlap is unlikely, but the
  92-dataset list was not checked.
- **Use by others:** Team 12 used frozen REVE; its R4 − R1 logit gap was +0.026 (`study11_numbers.tex`).
- **Implication:** not adopted. It is not needed for a body-physiology question, and the licence and overlap are
  unresolved.

## Heterogeneity in paired comparisons

### Kaplan-Damary, N., Oz, B., & Stern, H. S. (2026)

Preference or confidence? Untangling heterogeneity in paired comparisons. *Psychometrika*, 1–23 (online 2026-10-15).
doi:10.1017/psy.2026.10145. **Bibliographic** (Crossref) this session. The content was read in the previous ledger,
`../../omega/LEDGER_OMEGA.md`.

## HABS-adjacent

### Gerster, M., Sirotina, E., Orlovskii, A., Hertz, A., Champaud, J., Guarino, D., & Tulli, S. (2026)

Stimulus identity rather than emotion drives EEG classification on the FACED dataset. openRxiv preprint, posted
2026-06-16. doi:10.64898/2026.06.12.731889. **Abstract** (Crossref), with repository README
`moritz-gerster/faced-stimulus-confound` @ `156d1efc` (MIT). See `HABS_CONNECTION.md`.

### Not located this session

Luo, Huang & Jeon 2026 (*Psychometrika*, doi 10.1017/psy.2026.10146) was read in the previous ledger and not
re-checked here.
