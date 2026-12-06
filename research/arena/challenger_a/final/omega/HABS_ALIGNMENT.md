# HABS public context and how our work aligns with it

Written 2026-12-06 by Worker E (an AI agent) on branch `research/arena-claude-20261205` (HEAD `95fed4f`). Draft for
team review.

## Rules

- Public pages only. Nobody was contacted.
- **No endorsement** by HABS, Microsoft, Publicis, Razorfish or anyone else is claimed or implied.
- Company metrics are **vendor claims**. None of our results validates them.
- Nothing here is organiser guidance. The judging criteria are in `CRITERIA_CLOSURE.md`.

| Label | Meaning |
|---|---|
| **Verified (this session)** | read on a public page on 2026-12-06 |
| **Verified earlier** | reported as read in a committed ledger; not re-read this session |
| **Unverified** | not found this session, or ledgers disagree |
| **Vendor claim** | stated by a company; not checked |

## 1. HABS Insights (public product page)

**Status:** Verified (this session), https://insights.habs.ai/ (public landing page). Metrics and figures are
**vendor claims**.

| Item | What the page says (paraphrased) |
|---|---|
| Product | A neuro-AI creative-testing platform: predicts how an audience is likely to respond to image creatives before production or media spend |
| Metrics | Attention, engagement, memorisation and other states; a 7-dimension advertising report; a composite "HABS score"; attention heatmaps from an eye-tracking model |
| Data asset | A "BrainBank" of brain and physiological responses from about 2,400 people, "100,000+ hours" |
| Headline claim | +12 HABS-score points ≈ +18% estimated brand recall (from the company's own validation studies) |
| Partners named | Microsoft (a "Human-Aware AI" collaboration); Publicis France with Razorfish France (neuro-AI and social-media engagement) |

**What our data can say:** nothing about these metrics. None of our endpoints measures attention, memorisation,
recall or purchase intention.

## 2. FACED dataset and the HABS-authored stimulus-confound preprint

| Item | Status | Detail |
|---|---|---|
| FACED paper | Verified (Crossref + Europe PMC full text) | Chen, J., Wang, X., Huang, C., Hu, X., Shen, X., & Zhang, D. (2023). A Large Finer-grained Affective Computing EEG Dataset. *Scientific Data*, 10, 740. doi:10.1038/s41597-023-02650-w. PMID 37880266, PMCID PMC10600242. 123 subjects, 32-channel EEG, 28 video clips, 9 emotion categories |
| FACED data DOI | Verified in the paper's Data Records section | **doi:10.7303/syn50614194** (Synapse, "FACED" repository, SynID syn50614194). Note: the DataCite record for this DOI currently returns the title "THU_EP". We did not resolve this metadata discrepancy; cite the DOI as the paper gives it |
| Gerster et al. preprint | Verified (Crossref) | Gerster, M., Sirotina, E., Orlovskii, A., Hertz, A., Champaud, J., Guarino, D., & Tulli, S. (2026). Stimulus identity rather than emotion drives EEG classification on the FACED dataset. bioRxiv/openRxiv preprint, posted 2026-06-16. doi:10.64898/2026.06.12.731889. Content: abstract and repository README were read in the earlier ledger (`../competitors/HABS_CONNECTION.md`); not re-read |

**Alignment.** The preprint's lesson (classifiers decode which stimulus was shown more than the emotion) is the same
design rule we follow: separate person, video and theme, and credit physiology only beyond strong stimulus and
history references. Our E24C result is consistent with it: static clip physiology added nothing beyond personal
history T (PH1 − T −0.0000348 [−0.00207, +0.00179]). FACED is a different dataset with different labels; nothing is
compared numerically.

## 3. Guarino seminar, 5 November 2026

**Status: Unverified this session.**

- `../competitors/HABS_CONNECTION.md` (2026-12-05) records a KTH Digital Futures seminar on 5 Nov 2026 by the HABS
  Chief Scientific Director as "Verified (event page abstract)", recording not viewed. It gives no URL.
- `../../omega/LEDGER_OMEGA.md` (2026-12-05) records the same seminar as "Not verified (seminar abstract not found)".
- This session's web searches did not find the event page.

**Consequence:** do not quote the seminar's content in the paper, slides or defense. If the team wants to cite it, a
person should open the event page and record its URL first. The E20 link described in `HABS_CONNECTION.md` (a
second-order microstate arm, label `practical_gain_excluded`, T3 − T2 +0.00015 [−0.00469, +0.00650]) stands on our
own receipt and does not need the seminar.

## 4. Microsoft collaboration

**Status:** Verified (this session) as a public announcement, via search results pointing to a PR Newswire release
dated 10 March 2026 ("HABS collaborates with Microsoft to build the next generation of Human-Aware AI") and syndicated
copies. The PR Newswire page itself did not render for our fetcher; content below is from syndicated copies.

| Public fact | Status |
|---|---|
| A collaboration announced in March 2026 | Verified (public release) |
| HABS cognitive-intelligence APIs to become available to developers on Microsoft's cloud | Stated in the release |
| Initial sectors include healthcare, retail and cybersecurity | Stated in the release |
| "More than 20 cognitive and emotional states", including purchase intention | **Vendor claim** (reported by a secondary article) |

We make no claim about Microsoft's view of HABS, of the hackathon, or of our work.

## 5. Publicis / Razorfish

**Status:** partly verified.

| Item | Status |
|---|---|
| A Publicis France / Razorfish France collaboration with HABS on neuro-AI and social-media engagement | Verified (this session) as named on the HABS Insights public page |
| A joint presentation at VivaTech 2026 with metric lists and a "first-3-s hook" view | **Unverified this session.** `HABS_CONNECTION.md` reports a public page dated 16 June 2026; `LEDGER_OMEGA.md` reports it not found; this session's searches found HABS at VivaTech 2026 (a brain-signal robot demonstration) but no page linking Publicis or Razorfish to it |

Do not quote the VivaTech metric list until a person records the public URL.

## 6. How our work aligns (interpretation, labelled as such)

Our question: **when is individual physiological evidence sufficient to change a prediction, and how much is enough?**

| HABS public interest | Our matching evidence | Limit |
|---|---|---|
| Physiology-based scores used in decisions | Session-aware physiological calibration: pre-video, held-ID forecasting of later physiology, available-coordinate MAE 1.126843 → 0.931693 (17.3%, M0 → M13; engine M18 0.931744), 109 IDs, 4,195 queries (`physiotrust/evidence.json`, `PRED-AVAIL-BUDGET`) | Exposed population; physiology, not affect or attention |
| Trust in a score for a given session | E19 session assurance: 0.9083 [0.8532, 0.9541] of sessions with ≥ 80% of queries jointly covered | Physiological coordinates only; costs 2.32× width |
| Signal validity | Reference-stability envelope (exact, tested); E13/E14 gain-invariance findings; E29C synthetic witnesses | Envelope bounds deletion only; E30C (real sessions, synthetic perturbations): the gate reduced spike harm (one value per coordinate) but did not beat always trimming, and rarely flagged coherent shifts (low sensitivity, not invariance; `dominion/MATHEMATICS.md`) |
| When to stop collecting or abstain | Chow-style abstention and VoI bound (`final/jury/voi/`); E19 adaptive stopping 7.44 vs 9.52 usable clips (exploratory) | Not equal-quality evidence; no Pareto claim |
| Honest limits | E24C, E27C, E28C precise negatives for physiology beyond personal history on 10-s clips | Bounded by frozen feature sets, clip length and these estimands |

**What this alignment does not claim:** that HABS shares our priorities, that our results validate any HABS metric, or
that a mentor or organiser endorsed the work.
