# PROJECT OMEGA — EMPIRICAL CLOSURE PACKAGE (SUCCESSOR CANDIDATE)

**Team:** HABS Team 30 — PhysioTrust  
**Branch:** `research/final-ascent-neon-20261204`  
**Prior Checkpoint:** `c5bfe1dd30179ad2adb8e7e9e968fd8708ce3a40` (superseding `1f8c62d44f84a3e2ea972c8b8919321d62f0df19`)  
**Canonical Fallback Release (Untouched):** `a03e78d179fd71641495a6a1e814087e0bbce32e` (E3–E5 hand-in)  
**Frontier Checkpoint (Untouched):** `4fa8b9d6378f42250588fcc21dc5c5336f19f555`  
**Acceptance Receipt LF SHA-256:** `15fa42e0a1955edddaff7a632e33b3a9733f5d12ce50d58c3a552d61fbfa26c0`

---

## 1. Execution Approval Cards (Blocked Pending Organizer Key & Explicit Owner Approval)

### Card E19 — Session-Fraction Predictive Assurance (80%-at-90%), HCP & Causal Budget
| Field | Value |
|---|---|
| **Candidate Branch / Prior SHA** | `research/final-ascent-neon-20261204` (`c5bfe1dd...` -> successor HEAD after remediation) |
| **Default `process.py` Route** | `physiotrust.cloud:process` (canonical `a03e78d` E3–E5 fallback preserved untouched) |
| **Route Activation Patch** | `dispatch/route_e19.patch` (`LF SHA-256: 3cf37b828dbecb2da53b13c0554f9c301c98bd71d3c34a7daddc7b2838084095`) |
| **Exact Runner / Entrypoint** | `physiotrust.campaign_e19:process` (dispatch) / `physiotrust.campaign_e19:run` |
| **Exact Fail-Closed Scorer** | `physiotrust.score_e19:score` (`strict_load`: rejects duplicate JSON keys, `1e9999` overflow, partial extraction, impossible intersections) |
| **Protocol Freeze File & Hash** | `physiotrust/FREEZE_E19.md` (`LF SHA-256: 466c116a2e35c54689127e8e13f0974aa46950b4d95e03fa09e64415dc32c3ec`; `0` amendments) |
| **Code Manifest SHA-256** | `2781855263b065ab33af0761a3b71ce241d068b452a8128930b2715d5431c82f` |
| **Runtime & `requirements.txt`** | CPU-only (`numpy==2.4.6`, `pandas==3.0.1`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `pyedflib==0.1.42`, `mne==1.13.2`; no `torch`) |
| **Approved Data Scope** | Pinned non-C1 organizer mount (`cohort_filter.PINNED_TABLES`); Cohort 1 excluded before outcomes; eye streams blocked |
| **Acceptance Rule** | Stage A query-key parity with E16 (`109` sessions, `4,195` queries, `85c7cded...`) + Stage B `min_m_eff >= 9` + Stage D 80%-at-90% CI lower bound `>= 0.85` + finite availability `>= 0.70` |
| **Wall Budget & Artifacts** | `3300s` -> `physiotrust_e19_study.json`, `PHYSIOTRUST_E19_COVERAGE.json`, `SHA256SUMS.txt` |
| **Rollback Plan** | `git apply -R dispatch/route_e19.patch` restores byte-identical `a03e78d179fd71641495a6a1e814087e0bbce32e:process.py` |
| **Independent Review Result** | Codex reproducers `H`, `A`, `U`, `F`, `R19`, `empty-CLI` + `test_empirical_closure_acceptance` (`18/18`) + `test_campaign_e19` (`4/4`) passed offline; zero HABS mount run yet |
| **Authorization Status** | `dispatch_authorized: false` — blocked on organizer `HABS_KEY` migration (`AGENTS.md`) & owner approval |

### Card E20 — Higher-Order Temporal EEG Microstate Syntax & Arousal Concordance
| Field | Value |
|---|---|
| **Candidate Branch / Prior SHA** | `research/final-ascent-neon-20261204` (`c5bfe1dd...` -> successor HEAD after remediation) |
| **Default `process.py` Route** | `physiotrust.cloud:process` (canonical `a03e78d` E3–E5 fallback preserved untouched) |
| **Route Activation Patch** | `dispatch/route_e20.patch` (`LF SHA-256: 59fc4dc01fd29a90de1b97b7c9404d955055c82377dc0df6f0251fed975dcf6b`) |
| **Exact Runner / Entrypoint** | `physiotrust.campaign_e20:process` (dispatch) / `physiotrust.campaign_e20:run` (metadata-only pre-Stage-0, bounded worker) |
| **Exact Fail-Closed Scorer** | `physiotrust.score_e20:score` (enforces Stage-0 `>=150` PIDs / `>=200` videos, `stages`, mounted non-C1 proof, complete extraction, `strict_load`) |
| **Protocol Freeze File & Hash** | `physiotrust/FREEZE_E20.md` (`LF SHA-256: 40afefbbdcaf995c317dc472cf81471159772d539d2f9bbdc148a9ade190a689`; `0` amendments) |
| **Code Manifest SHA-256** | `17d836406b1dfdebf4dd781ea42f5bcb1cdb9af7cabceff3a8b7eaed3505531b` |
| **Runtime & `requirements.txt`** | CPU-only verified locally (`requirements.txt`, no `torch` installed locally); CUDA parity unverified until GPU run |
| **Approved Data Scope** | Pinned non-C1 mount; metadata-only Stage-0 gate (zero numeric rating reads before Stage-0 pass; `>=150` PIDs & `>=200` videos); `first_exposure_only` policy |
| **Acceptance Rule** | Stage 0 passed + 5-fold person-disjoint `T3 - T2 >= 0.01` & 95% CI `> 0` + `T3_SURR` null (CI lo `<= 0`) + real-vs-surr CI `> 0` |
| **Wall Budget & Artifacts** | `3300s` -> `physiotrust_e20_study.json`, `PHYSIOTRUST_E20_COVERAGE.json`, `SHA256SUMS.txt` |
| **Rollback Plan** | `git apply -R dispatch/route_e20.patch` restores byte-identical `a03e78d179fd71641495a6a1e814087e0bbce32e:process.py` |
| **Independent Review Result** | Codex reproducers `M`, `B`, `X`, `R20`, `empty-CLI` + `test_empirical_closure_acceptance` (`18/18`) + `test_campaign_e20` (`4/4`) passed offline; zero HABS mount run yet |
| **Authorization Status** | `dispatch_authorized: false` — blocked on mounted Stage-0 gate, organizer `HABS_KEY` migration & owner approval |

---

## 2. Codex `NO_GO_TECHNICAL` Remediation Summary
1. **`U` (Useful coverage intersection):** Fixed `Stage_E_usable_assurance.useful_and_covered_rate` to direct query-level intersection (`numerator / denominator`), returning `0.0` on `coverage_check` (`0.5` availability, `0.5` formal joint, `0.0` direct intersection), fixed complete-case threshold evaluation to use `sf_comp["q"]`, updated selective nonvacuity with infinite-fold/availability checks, and asserted one held Day-2 session per ID across folds.
2. **`Q` (`+inf` joint score preservation):** Added `C19.joint_max_score` (`[+inf, 1] -> +inf`) for Stage D and reported `Stage_B_hcp.finite_vs_infinite_disagreements` while preserving `C16.max_score` verbatim for E16 historical parity.
3. **`A` (Stage C late horizon & per-arm causal errors):** Fixed Stage C to evaluate the exact Stage A late-query horizon (`order > 10`) using causal `E._session_core` at `k_nom in (5, 10, k_adap)` with `FIXED_K5` invariance under slots 6–10 perturbations and `horizon_key_sha256` matching `query_key_sha256`.
4. **`R19`, `F`, `R20` (Scorers & Ledger):** Added `strict_load` (rejects duplicate keys and `1e9999` float overflow), complete extraction gates, `Stage_E` numerator/denominator checks, `organizer_mount` pinned E16 population checks, `E20_temporal` stage status check, independent positive-surrogate refusal (`surrogate_control_failed_positive`), and real scorer execution in `campaign_status_ledger`.
5. **`B`, `M`, `X`, Empty CLI:** Added metadata-only `E20T.inventory_metadata_only` (zero `float()` outcome reads before Stage 0), immutable `mounted=True` minimums (`150`/`200`), bounded `cloud._bounded` worker `stage_analysis_e20` skipping analysis when `budget <= 0`, and CLI exit code `1` on failed/rejected E19 & E20 runs.

---

## 3. Executed Verification Suites (Post-Final-Edit, CPU)
- `test_empirical_closure_acceptance`: `18/18` OK (`1328.665s`, `exit 0`).
- `test_campaign_e20`: `4/4` OK (`43.185s`, `exit 0`).
- `test_campaign_e19`: `4/4` OK (`382.612s`, `exit 0`).
- `test_verdict` + `test_evidence_planner` + `test_engine`: `47/47` OK (`139.689s`, `exit 0`, with `NO_PROXY=127.0.0.1,localhost`).
- Codex reproducers executed offline against repaired tree: `H` (`exit 0`), `A` (`exit 0`), `U` (`exit 0`), `F` (`exit 0`), `R19` (`exit 0`), `R20` (`exit 0`), `M` (`exit 0`), `B` (`exit 0`), `X` (`exit 0`), `P` (`exit 0`), `EMPTY_E19_CLI` (`exit 1`), `EMPTY_E20_CLI` (`exit 1`). Note on `Q`: `quantile_check` returns `1` on `C16.max_score` (retained for E16 replay per `DECISION.md` Row 3), while `C19.joint_max_score([+inf, 1])` returns `inf` (`exit 0`).
- `research_workflow_demo`, `vendor_method --check`, `vendor_raw --check`: all `exit 0`.
