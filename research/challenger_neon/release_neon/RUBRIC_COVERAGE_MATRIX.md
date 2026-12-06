# Jury Rubric Coverage Matrix — PhysioTrust Neon (E24-B / CHALLENGER_B)

Maps every Neon release deliverable directly to **both** official HABS Neuro-AI Hackathon 2026 rubrics:
1. **`docs/Hackathon_Guidelines.pdf` (Pages 4–5):** `15%` Research Question & Scope · `35%` Method & Evidence · `25%` Insight & Learning · `25%` Reproducibility & Communication (including explicit Negative Result Parity & Process Reflection).
2. **`kickoff-neuro-ai-2026 lundi 2 nov (1).pdf` (Pages 24 & 26):** 6 Jury Criteria (`01 Relevance`, `02 Innovation`, `03 Technical Quality`, `04 Feasibility`, `05 Presentation`, `06 Quality of answers / project mastery`) and `10 min + 5 min Q&A` pitch format.

---

## 1. Hackathon Guidelines Weighted Rubric (`15% / 35% / 25% / 25%`)

| Official Criterion & Weight | What Judges Look For | Neon Release Evidence (`release_neon/` & Repo) | Coverage Status |
|---|---|---|---|
| **1. Research Question & Scope (`15%`)** | Clear, focused question fitting available data/time; explicit assumptions & scope boundaries | Focused question: causal, eye-free conformal assurance under prespecified width budgets `w_max` without selective refusal or calibration leakage. Enforces `non-C1` scope, eye-stream block (`eye_access_violations = 0`), `sample/` Day-1 limit (`0` Day-2), and strict mounted vs. synthetic provenance separation (`PAPER` Sec 1 & 4; `DEMO` Tab 3; `CLAIM_TO_EVIDENCE_MATRIX.md`). | **Complete** |
| **2. Method & Evidence (`35%`)** | Appropriate comparisons, baselines, controls, and conclusions strictly supported by results | Mounted E19 (`109` sessions, `ge80 = 0.9083`) & E20 (`203` PIDs, `+0.00015` null) anchors; local 60+6 BDF benchmark comparing `E19_INCUMBENT`, `B_SIMPLE_QUANTILE_BOX`, `E24B_DISCARD_CAP`, `E24B_SATURATION_CMAX`, `E24B_CAPPED_NESTED` (`0.02344x`, `p_holm = 0.0020`), and `E24B_FIT_SELECTOR_CAPPED` (`0.02347x`, `p_holm = 0.0020`); **5/5 Negative Controls**; P0 `6.1`–`6.7` executable witnesses; 9-regime neutral simulation; `min(k, F)/(m+1)` 9-case + `Uniform[0, L]` MC (`0.8590 >= 0.8200`). | **Complete** (Mounted E24-B marked pending dispatch owner) |
| **3. Insight & Learning (`25%`)** | Useful finding, pipeline, or limitation others can learn from; honest negative results & failures | Preserved **E23-B `NEGATIVE_RESULT`** (`75%` `w_max` infeasibility, `N=60` CI LB `0.8167 < 0.85`); Theorem 1 non-monotonicity counterexample & impossibility separation; `B_SIMPLE` `0.145x` ECG near-zero scale root cause & `1.9547x` tail-cliff collapse; LTT `22/29/36` power starvation at HABS fold sizes; MNAR exchangeability failure (`0.814–0.843`); P0 `6.1`–`6.7` self-audit lessons (`Slide 3`, `PAPER` Sec 3–5, `TECHNICAL_DEFENSE.md`). | **Complete** |
| **4. Reproducibility & Communication (`25%`)** | Enough docs/code to reproduce main results; clean GitHub, 2–5p PDF with `>=2` figs, recorded PPTX covering journey/AI failures/next 4 weeks | `PAPER_PHYSIOTRUST_NEON.pdf` (`5` pages, `3` embedded source-bound PNG figures + 4 tables); `PRESENTATION_PHYSIOTRUST_NEON.pptx` (`10` main + `4` backup editable OpenXML slides + speaker notes covering journey, confusions, AI failures, biggest learning, next 4 weeks); offline `DEMO/index.html`; repo-only `REPRODUCTION.md`; `MANIFEST.sha256`; fail-closed `score_e24b.py` + `verify_release_neon.py`. | **Complete** |

---

## 2. Kickoff 6 Evaluation Criteria (`kickoff-neuro-ai-2026`, Page 24)

| Kickoff Criterion | Specific Verification in PhysioTrust Neon | Deliverable Reference |
|---|---|---|
| **01 Relevance** | Addresses HABS's core deployment barrier: multimodal EEG/ECG/EDA/Resp predictions degrade across days (`-16..-18 pp` Team 19) and themes (`0.50` Team 36), requiring auditable uncertainty & abstention (`8-state` engine) rather than fragile point scores. | `PAPER` Sec 1 & 5, `Slides 2, 8`, `DEMO/index.html` |
| **02 Innovation** | Original **Violation-Aware Capped Nested Conformal Assurance** (`h_j = min(q*s_j*u_j, b_j)`) with proven `1 - delta - P(T_new = +inf)` and conditional `min(k, F)/(m+1)` saturation law, separating unconditional useful coverage from conditional FCR (InfoSP/InfoSCOP) and keeping VC-dimension `1` (Gao et al.). | `THEOREM_CAPPED_ASSURANCE_AND_FEASIBILITY.md`, `PAPER` Sec 3, `Fig 2`, `Slide 5` |
| **03 Technical Quality** | `100%` fail-closed scorer (`score_e24b/1`), resolution of all 7 P0 audit findings (`6.1`–`6.7`), `5/5` passed NCs (incl. `NC_FUTURE_MASK_INVARIANCE`), `9/9` unit/E2E tests OK (`291.010s`), zero-collision `GIT_INDEX_FILE` overlay + rollback on `origin/main` (`327ff800`), `verify_release_neon.py` exit `0`. | `REFEREE_P0_WITNESSES.md`, `TECHNICAL_DEFENSE.md`, `Slide 4 & 11` |
| **04 Feasibility** | Pure CPU execution (`0 GPUh` vs `2.1 / 40.0` shared ledger, `< 6 min` on 60+6 BDFs); `0` collisions with `origin/main`; instant reversible `dispatch/route_e24b.patch`; offline HTML 8-state demo runs in any browser with zero dependencies. | `DISPATCH_APPROVAL_E24B.md`, `DEMO/index.html`, `Slide 10 & 14` |
| **05 Presentation** | Strict `5`-page PDF (`[2, 5]` guideline window) with `3` publication figures (`>= 2` required); `10` main + `4` backup `16:9` `.pptx` slides with `1920x1080` visual verification and timed `10 min + 5 min Q&A` speaker notes. | `PAPER_PHYSIOTRUST_NEON.pdf`, `PRESENTATION_PHYSIOTRUST_NEON.pptx`, `HUMAN_TEAM_BRIEFING.md` |
| **06 Quality of Answers / Project Mastery** | Deep Q&A readiness backed by 4 dedicated Backup Slides (`B1`–`B4`), counterfactual ablation of `B_SIMPLE`, honest disclosure of MNAR failure and pending mounted dispatch, and complete literature comparison across 11 papers and 5 public HABS teams. | `TECHNICAL_DEFENSE.md`, `HUMAN_TEAM_BRIEFING.md`, `Slides 11–14` |
