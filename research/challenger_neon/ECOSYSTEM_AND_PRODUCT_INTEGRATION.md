# HABS Ecosystem Integration, `NOESIS-Trace` / `NEUROQUEST` Audit & `IntelligentExperimentDesigner` API (`E25-B` Revision 2)

**Branch:** `research/arena-neon-20261205` · **Code Revision:** `CODE_E25B_R2_SHA = 983baa202e61bc25ee8db285bd15231fc97923d2` · **Scorer:** `score_e25b/2`

---

## 1. Verified HABS Infrastructure & `HABS Insights` Direction

Facts verified strictly from public records (`habs.ai`, `cnrs.fr`, `universite-paris-saclay.fr`, `publicisgroupe.com`, `acuitis.com`, `pypi.org` `HABSlib`) and `kickoff-neuro-ai-2026 lundi 2 nov  (1).pdf` (pp. 4–12); direct local HTTPS connections to `*.habs.ai` remain TLS-proxy-blocked as previously disclosed:

1. **BWaaS & Scientific Anchors:** HABS (*Human Augmented Brain Systems* / *Human-Aware AI Systems*, founded 2023) builds Brainwaves-as-a-Service (`BWaaS`), grounded scientifically in **Université Paris-Saclay** and **NeuroPSI (CNRS)** (researchers including Alain Destexhe's group, Sabir Jacquir Houssen, Philippe Ciuciu, and Chief Scientific Director Domenico Guarino).
2. **Data-Capture, Cloud & SDK Layer:**
   - **Eurofins Global Network:** `960` standardized labs across `62` countries targeting industrial-scale physiological capture (`300,000+` brains by 2028, Kickoff p. 6).
   - **Microsoft Partnership (March 10, 2026; Kickoff pp. 6 & 12):** Azure-native **Cognitive State API**, **NVIDIA H200** compute scaling, and Microsoft Copilot/Teams enterprise integration.
   - **Programmatic Transport (`HABSlib`):** Python client on PyPI authenticating and streaming encrypted EEG recordings into HABS's **`BrainOS` / `CognitiveOS`** services.
3. **Product Lines (`Insights`, `Sensora`, `Lab`):**
   - **`HABS Insights`:** Pre-deployment creative & market SaaS evaluating digital assets across **7 cognitive dimensions** (*Attention & Impact*, *Attractiveness & Pleasure*, *Engagement & Desire*, *Cognitive Clarity*, *Comfort & Rejection*, *Memorization*, *Differentiation*); publicly showcased with Publicis/Razorfish (VivaTech June 2026) and NRJ Global (*Audio Brain Impact*, `N = 33`: `+30%` attention, `+20%` memorization, `+40%` impact).
   - **`HABS Sensora` (`Point`, `Mobile`, `Lab`) & `HABS Lab`:** Real-time multimodal capture/inference (EEG, eye-tracking, ECG, GSR; e.g., Acuitis deployment) and custom research protocols.
4. **Strict Public vs. Proprietary Boundary:** HABS Insights' closed-source model weights, normative cohorts, cross-day calibration distributions, missingness rates, and conformal/PAC coverage guarantees over those 7 dimensions are **proprietary and unverified publicly**. Neon neither speculates about nor copies them.

---

## 2. `NOESIS-Trace` / `NEUROQUEST` Acquisition Study — Honest Non-Fabrication Audit

Exhaustive read-only verification (`2026-12-06`) across allowed workspace evidence (`docs/`, `RESEARCH_EVIDENCE/`, partial Slack export), GitHub (`search_web` / public repo queries), arXiv, CNRS/Paris-Saclay indexes, and PubMed established:

- **Local Workspace Matches:** **`0` matches** for `"NOESIS"`, `"NOESIS-Trace"`, or `"NEUROQUEST"`.
- **Public HABS / Peer-Reviewed Record:** **`NO` public HABS repository, arXiv preprint, peer-reviewed paper, or public hackathon submission** matches an official `"NOESIS-Trace"` / `"NEUROQUEST"` EEG or physiological acquisition study.
- **Disambiguated Unrelated Namesakes:**
  1. `Noēsis` / `noesis.trace` (`saraeloop/noesis`) — an LLM agent JSONL event logger, not EEG/physiology.
  2. `NeuroQuest` (NIH/PubMed / MSU) — a MATLAB extracellular microelectrode spike-sorting toolbox.
  3. `NeuroQuest, LLC` / `NeuroScreen®` — ambulatory clinical EEG services and an Alzheimer's blood assay co-cited with the unrelated *Harvard Aging Brain Study* (same `HABS` acronym, unrelated to Paris-Saclay).
  4. `NeuroQuestAi` — Big Five psychometric quiz libraries.

Because no public specification or cohort data exists for a `"NOESIS-Trace"` / `"NEUROQUEST"` study, **zero empirical claims or comparisons are fabricated against it**.

---

## 3. Orthogonal Product Integration: `physiotrust/experiment_designer_api.py`

Implemented in Priority Three as an upstream **uncertainty-budget and evidence-classification contract** complementing `HABS Insights`, `Sensora`/`CognitiveOS`, and adaptive acquisition research without copying proprietary cognitive dimensions or heuristic schedulers:

- **Core Entrypoints:** `IntelligentExperimentDesigner.evaluate(ExperimentDesignRequest) -> EvidenceDecision` over `EvidenceCategory` (`7` mutually exclusive fail-closed categories).
- **Verified Invariants (`experiment_designer_api.py --check`, exit `0`; `test_priority3_experiment_designer_api` OK):**
  1. **`HISTORICAL_EMPIRICAL_ASSURANCE`:** Surfaces Mounted E19 (`47458157945`: `109` sessions, `4,195` queries, `ge80 = 0.9083`, `wid = 10.0777`, `pac_certified = False`) explicitly as aggregate historical context.
  2. **`MATHEMATICALLY_APPLICABLE_GUARANTEE`:** Emits exact exchangeable conditional bound $[\min(k, F_{\text{all}}) - \mathbf{1}\{F_{\text{all}} = 1\}] / (m + 1)$ alongside PAC threshold $m_{\text{indep}} \ge 22/29/36$, and **always sets `unconditional_per_person_guarantee = False`**.
  3. **`PREDICTION_TIME_SENSOR_AVAILABILITY`:** Gates missing requested modalities (`requested_modalities` vs `available_modalities`) and invalid measurement scales (`+inf`, never `0.0`), keeping `missing_coord_weight_share` explicit under $\omega = 1/J$.
  4. **`UNSUPPORTED_CALIBRATION_CONFIGURATION`:** Refuses configurations where $m_{\text{eff}} = 0$, $k_{\text{rank}} > m_{\text{eff}}$ (e.g., $m_{\text{eff}} = 8$ at $\delta = 0.10$), or domain bounds fail.
  5. **`REFUSED_DECISION`:** Hard-refuses requests demanding `requires_unconditional_per_person_guarantee = True`, declared cap budgets violating `budget_W` (`validate_caps_budget`), `feasible_bags_F = 0`, `strict_complete_required` missing sensors, OR unmounted/synthetic/non-primary `acquisition_claim` inputs.
  6. **`ACQUISITION_RECOMMENDATION_UNPROVEN`:** Labels pre-mounted `FIT` design/support proposals strictly `status = "advisory_unproven"`.
  7. **`MEASURED_ACQUISITION_IMPROVEMENT`:** Accepted **exclusively** when backed by a verified `status == "scored"`, `mode == "organizer_mount"`, `decision == "PROMOTE_TO_CHAMPION"`, `scorer_revision == "score_e25b/2"` receipt for a arm inside `PRIMARY_HOLM_ARMS` (never `E25B_MILP_CAPPED_NESTED` or synthetic fixtures).

### CLI Verification (`--demo` & `--check`)
```powershell
python -m physiotrust.experiment_designer_api --check
# EXPERIMENT_DESIGNER_API_OK (all 7 evidence categories & refusal guards verified)
```
All `9` built-in self-check cases (`7` distinct categories + `3` adversarial refusal cases) passed cleanly with `unconditional_per_person_guarantee = false` across every case.
