# PROJECT OMEGA — EMPIRICAL CLOSURE PACKAGE

**Team:** HABS Team 30 — PhysioTrust  
**Branch:** `research/final-ascent-neon-20261204`  
**Base Commit:** `1f8c62d44f84a3e2ea972c8b8919321d62f0df19`  
**Canonical Fallback Release (Untouched):** `a03e78d179fd71641495a6a1e814087e0bbce32e` (E3–E5 hand-in)  
**Frontier Checkpoint (Untouched):** `4fa8b9d6378f42250588fcc21dc5c5336f19f555`  
**Acceptance Receipt LF SHA-256:** `0ae2b71595592c0650da516cbd6d23d066ca5e1c27a66438825a2c1caeb233b5`

---

## 1. Execution Approval Cards (Blocked Pending Organizer Key & Explicit Owner Approval)

### Card E19 — Session-Fraction Predictive Assurance (80%-at-90%), HCP & Causal Budget
| Field | Value |
|---|---|
| **Candidate Branch / Base SHA** | `research/final-ascent-neon-20261204` (built on `1f8c62d44f84a3e2ea972c8b8919321d62f0df19`) |
| **Default `process.py` Route** | `physiotrust.cloud:process` (canonical `a03e78d` E3–E5 fallback preserved untouched) |
| **Route Activation Patch** | `dispatch/route_e19.patch` (`LF SHA-256: 3cf37b828dbecb2da53b13c0554f9c301c98bd71d3c34a7daddc7b2838084095`) |
| **Exact Runner / Entrypoint** | `physiotrust.campaign_e19:process` (dispatch) / `physiotrust.campaign_e19:run` |
| **Exact Fail-Closed Scorer** | `physiotrust.score_e19:score` (refuses fixtures unless `--allow-fixture`) |
| **Protocol Freeze File & Hash** | `physiotrust/FREEZE_E19.md` (`LF SHA-256: 466c116a2e35c54689127e8e13f0974aa46950b4d95e03fa09e64415dc32c3ec`; `0` amendments) |
| **Code Manifest SHA-256** | `600725b7971cace458a4ef18378be3d5bc40fc9c5f3a5283fc32b43668922511` |
| **Runtime & `requirements.txt`** | CPU-only (`numpy==2.4.6`, `pandas==3.0.1`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `pyedflib==0.1.42`, `mne==1.13.2`; no `torch`) |
| **Approved Data Scope** | Pinned non-C1 organizer mount (`cohort_filter.PINNED_TABLES`); Cohort 1 excluded before outcomes; eye streams blocked |
| **Acceptance Rule** | Stage A query-key parity with E16 + Stage B `min_m_eff >= 9` + Stage D 80%-at-90% CI lower bound `>= 0.85` + finite availability `>= 0.70` |
| **Wall Budget & Artifacts** | `3300s` -> `physiotrust_e19_study.json`, `PHYSIOTRUST_E19_COVERAGE.json`, `SHA256SUMS.txt` |
| **Rollback Plan** | `git apply -R dispatch/route_e19.patch` restores byte-identical `a03e78d:process.py` (`bffb9cb...` tree verified) |
| **Independent Review Result** | Passed offline: `test_empirical_closure_acceptance` (`15/15`), `test_campaign_e19` (`4/4`); Stage C horizon parity verified |
| **Authorization Status** | `dispatch_authorized: false` — blocked on organizer `HABS_KEY` migration (`AGENTS.md`) & owner approval |

### Card E20 — Higher-Order Temporal EEG Microstate Syntax & Arousal Concordance
| Field | Value |
|---|---|
| **Candidate Branch / Base SHA** | `research/final-ascent-neon-20261204` (built on `1f8c62d44f84a3e2ea972c8b8919321d62f0df19`) |
| **Default `process.py` Route** | `physiotrust.cloud:process` (canonical `a03e78d` E3–E5 fallback preserved untouched) |
| **Route Activation Patch** | `dispatch/route_e20.patch` (`LF SHA-256: 59fc4dc01fd29a90de1b97b7c9404d955055c82377dc0df6f0251fed975dcf6b`) |
| **Exact Runner / Entrypoint** | `physiotrust.campaign_e20:process` (dispatch) / `physiotrust.campaign_e20:run` |
| **Exact Fail-Closed Scorer** | `physiotrust.score_e20:score` (enforces Stage-0 `>=150` PIDs, `>=200` videos, mounted non-C1 proof) |
| **Protocol Freeze File & Hash** | `physiotrust/FREEZE_E20.md` (`LF SHA-256: 40afefbbdcaf995c317dc472cf81471159772d539d2f9bbdc148a9ade190a689`; `0` amendments) |
| **Code Manifest SHA-256** | `f977f081f192fdef795141fe08b75eb3035cee4538bed3ac7cea4c8ffee4d410` |
| **Runtime & `requirements.txt`** | CPU-only verified locally (`requirements.txt`, no `torch` installed locally); CUDA parity unverified until GPU run |
| **Approved Data Scope** | Pinned non-C1 mount; Stage-0 metadata gate (`>=150` PIDs, `>=200` videos) executes before reading outcomes; `first_exposure_only` policy |
| **Acceptance Rule** | Stage 0 passed + 5-fold person-disjoint `T3 - T2 >= 0.01` & 95% CI `> 0` + `T3_SURR` null (CI lo `<= 0`) + real-vs-surr CI `> 0` |
| **Wall Budget & Artifacts** | `3300s` -> `physiotrust_e20_study.json`, `PHYSIOTRUST_E20_COVERAGE.json`, `SHA256SUMS.txt` |
| **Rollback Plan** | `git apply -R dispatch/route_e20.patch` restores byte-identical `a03e78d:process.py` |
| **Independent Review Result** | Passed offline: `test_empirical_closure_acceptance` (`15/15`), `test_campaign_e20` (`4/4`); symmetric LOO pool `(B+1)` & positive-surrogate refusal verified |
| **Authorization Status** | `dispatch_authorized: false` — blocked on mounted Stage-0 gate, organizer `HABS_KEY` migration & owner approval |

---

## 2. Protocol Freeze & Canonical Parity Verification
- **Zero unauthorized protocol amendments:** `FREEZE_E19.md` (`466c116a...`) and `FREEZE_E20.md` (`40afefbb...`) match `RESEARCH_EVIDENCE/physiotrust/empirical_frontier/` byte-for-byte on LF normalization.
- **Canonical fallback release (`a03e78d`):** `git diff a03e78d -- process.py physiotrust/engine.py physiotrust/capabilities.json physiotrust/cloud.py physiotrust/score_cloud.py` is empty (`exit 0`). `git diff 4fa8b9d -- physiotrust/engine.py physiotrust/capabilities.json physiotrust/method/` is empty (`exit 0`).
- **Bit-exact inference parity:** `Engine().fit().predict()` produces identical JSON query predictions, intervals, reliability flags, and assurance records against `a03e78d` (`physiotrust-e8`) and `4fa8b9d` (`physiotrust-atlas2`). Note: `Engine.code_fingerprint()` changed to `d9aab800...` solely because `engine.py` hashes `HERE.glob("*.py")`, which includes `campaign_e19.py`, `campaign_e20.py`, `score_e19.py`, `score_e20.py`, `e20_surrogate.py`, and `e20_temporal.py`.

---

## 3. Adversarial Acceptance Matrix & Witnesses (`15/15` Pass, Exit Code `0`)
- **A–B (Fixture Gate & Ledger Isolation):** `score_e19` / `score_e20` refuse `synthetic_fixture` without `--allow-fixture` (`exit 1`); `evidence_planner.campaign_status_ledger` keeps fixtures `"Synthetic"` and refuses mode-only relabels as `"Blocked"`.
- **C (E20 Stage-0 Anti-Bypass):** `campaign_e20.run(..., mounted=True, min_participants=8, min_videos=8)` raises `ValueError` before extraction; default `mounted=True` halts at `stage0_rejected` before outcomes.
- **D–H (Fail-Closed Receipt Tampering):** Missing files, failed stages/`sessions=0`/impossible intersections (`useful_and_covered_rate > finite_interval_availability`), wrong `protocol_lf_sha256`, wrong `code_sha256`, altered E19 targets / E20 arms / `silent_averaging_performed=True`, and invalid or missing non-C1 `cohort_exclusion` proofs are all refused (`exit 1`).
- **I (Cohort-1 Exclusion Before Outcomes):** Injecting Cohort `1` raises `ValueError` before `F.run_extraction`; `X.inventory(..., excluded_ids)` strips all Cohort `1` recordings.
- **J (No Sample Inflation / Explicit Repeated Exposure):** E19 `session_fraction_quantile` deduplicates 8 participants with 10 scores each to `dedup_participants = 8` (`+inf`); E20 `evaluate_e20_ladder` enforces `"first_exposure_only"` (`silent_averaging_performed = False`).
- **K–L (Canonical Engine Parity & Reversible Dispatch):** Bit-exact `Engine.predict()` parity vs `a03e78d` & `4fa8b9d`; `git apply --cached` + `--reverse` on `dispatch/route_e19.patch` and `dispatch/route_e20.patch` routes `/data` cleanly and recovers exact tree `bffb9cb...`.
- **Non-AST Certificate Witness (Real Heterogeneous DataFrame, `61` validation PIDs):** `LS = 11.8188`, precommitted `IRLS = 13.3728`, `evidence_planner.design_certificate = 13.3728` (`radius_reduction = 6.30%`).
- **E19 & E20 Methodology Witnesses:** Fixed E19 Stage C double-horizon cut (`Stage_C_causal_budget.common_late_queries_evaluated == Stage_A_parity.queries`), implemented exact symmetric leave-one-out `(B+1)` surrogate standardization (`e20_surrogate.py`), and enforced `"surrogate_control_failed_positive"` refusal (`campaign_e20.decide`).

---

## 4. Executed Verification Suites & Workflow Demo
- `python -B -m unittest -v physiotrust.tests.test_empirical_closure_acceptance`: `15/15` OK (`758.102s`, `exit 0`).
- `python -B -m unittest -v physiotrust.tests.test_campaign_e19`: `4/4` OK (`429.470s`, `exit 0`).
- `python -B -m unittest -v physiotrust.tests.test_campaign_e20`: `4/4` OK (`53.211s`, `exit 0`).
- `python -B -m unittest -v physiotrust.tests.test_verdict physiotrust.tests.test_evidence_planner physiotrust.tests.test_engine`: `47/47` OK (`134.749s`, `exit 0`, with `NO_PROXY=127.0.0.1,localhost`).
- `python -B -m physiotrust.tools.research_workflow_demo`: `exit 0` (live E3–E5 receipt M18 nMAE `0.931744`, reactivity-vs-gain `not_identified`, `m=29` `q=1.33` vs `m=8` `+inf`, `min_cost_completion` exact `cost=6`, `gain_exact="1"`, E19/E20 `Blocked`).
- `python -B -m physiotrust.tools.vendor_method --check` & `vendor_raw --check`: both `exit 0`.

---

## 5. Limitations & Unresolved Blockers
- **No mounted H100 empirical execution in this closure:** Zero real mounted E19 or E20 H100 physiology outputs exist yet (`E19: Blocked`, `E20: Blocked`). Only canonical E3–E5 / prior completed receipts carry empirical HABS evidence.
- **CPU-only local verification:** `torch`/CUDA is absent in local Python (`clean-env`), so GPU execution and throughput parity on H100 are not locally verified.
- **External dispatch & GitHub CLI blocked:** Sandbox proxy TLS blocks `gh run list` (`x509: unknown authority`), and `HABS_KEY` team-transfer resolution (`AGENTS.md`) plus explicit owner approval are required before any external dispatch.
