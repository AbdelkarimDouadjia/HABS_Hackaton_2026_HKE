# PROJECT OMEGA — FINAL OFFENSIVE EVIDENCE PACKAGE

**Team:** HABS Team 30 — PhysioTrust  
**Branch:** `research/final-ascent-neon-20261204`  
**Successor Code Revision:** `26dbaac69e237dee7cf304311e8f7c3c143a80ee`  
**Prior Revisions:** `31ea99d5c81d0740ba30e1ffd3d87f6912f8ddb3` (intermediate), `c5bfe1dd30179ad2adb8e7e9e968fd8708ce3a40`, `1f8c62d44f84a3e2ea972c8b8919321d62f0df19` (audited `NO_GO_TECHNICAL` at `70de820e9ec1dd59831b3a3b5fa9aad29207419e`)  
**Canonical Fallback Release (Untouched):** `a03e78d179fd71641495a6a1e814087e0bbce32e` (`33` historical claims in `physiotrust/evidence.json`)  
**Independent Review Status:** `PENDING_CODEX_INDEPENDENT_RETEST` (never self-certified `GO_TECHNICAL`)  
**Organizer Authorization Status:** `Blocked` (`dispatch_authorized: false`; requires organizer `HABS_KEY` migration per `AGENTS.md` and explicit owner approval)

---

## 1. Executive P0 Defect Closure Summary (`DEFECT_CLOSURE_LEDGER.json`)

| ID | Codex Keys | Target Scope | Summary of Verified Fix | Exit | Review Status |
|---|---|---|---|---|---|
| `P0-01` | `H, A, R19` | `campaign_e19.py`, `score_e19.py` | Pinned E16 counts/digest (`109`/`4,195`/`85c7cded...`), per-fold query/mask SHA digests | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-02` | `A` | `campaign_e19.py` | Stage C causal `E._session_core` across `5`/`10`/`k_adap` on late queries + `horizon_key_sha256` | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-03` | `Q` | `campaign_e19.py`, `receipt_contract.py` | `joint_max_score` preserves `+inf`, Stage B disagreement count, tagged unbounded thresholds (E16 `max_score` intact) | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-04` | `U` | `campaign_e19.py`, `score_e19.py` | Direct query intersection `u_num / u_den`, Fréchet bounds check, complete-case `sf_comp["q"]`, 1 held session/ID assert | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-05` | `R19, F` | `score_e19.py`, `campaign_e19.py` | Pinned `code_manifest`, `protocol_lf_sha256`, cohort exclusion proof (`113`/`36`), complete extraction, stage status | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-06` | `R19` | `receipt_contract.py`, `score_e19/20.py` | Rejects nested dup keys, `NaN`/`Inf`, `1e309`/`1e9999` overflow, and `bool`-as-`int` coercion | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-07` | `R19, R20` | `evidence_planner.py`, `receipt_contract.py` | Requires passing scorer + external `organizer_artifact_retrieval` provenance bound to receipt SHA-256 | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-08` | `B` | `campaign_e20.py`, `e20_temporal.py` | `inventory_metadata_only` performs zero `float()` outcome reads pre-Stage-0 | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-09` | `M, R20` | `campaign_e20.py`, `score_e20.py` | Immutable `150`/`200` mounted minimums in runner & scorer; post-Stage-0 availability/coverage accounting | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-10` | `R20` | `campaign_e20.py`, `score_e20.py` | Full Section 11 8-status taxonomy + independent surrogate-missing & positive-surrogate refusals | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-11` | `X`, CLI | `campaign_e19.py`, `campaign_e20.py` | Bounded E20 analysis worker skipping analysis when `budget <= 0`; E19/E20 CLIs exit `1` on failed/empty runs | `0` / `1` | `PENDING_CODEX_INDEPENDENT_RETEST` |
| `P0-12` | `T`, Audits | `e20_temporal.py`, `test_final_offensive_p0.py` | Team 24 crop-first vs full-segment resampling & bit-exact 24-bit BDF pre-rating causality proof (`0.0` diff) | `0` | `PENDING_CODEX_INDEPENDENT_RETEST` |

---

## 2. Staged Dispatch Approval Cards & Finite 4-Slot Execution Queue

### Finite Queue Allocation (`queue_capacity = 4`)
- **Slot 1 (`E19`):** Authorized only after Codex `GO_TECHNICAL`, organizer `HABS_KEY` migration, and explicit owner approval.
- **Slot 2 (`E20`):** Authorized only after Codex `GO_TECHNICAL`, organizer `HABS_KEY` migration, mounted Stage-0 metadata gate pass (`>=150` participants, `>=200` videos), and explicit owner approval.
- **Slots 3–4 (Contingent Follow-Ups):** Reserved strictly for pre-specified diagnostic or follow-up runs triggered only by measured empirical outcomes in Slots 1–2 (unallocated until Slot 1/2 receipts are scored).

### Approval Card E19 (`dispatch/DISPATCH_E19.json`)
- **Entrypoint / Scorer:** `physiotrust.campaign_e19:process` / `physiotrust.score_e19:score` (`score_e19/1`, contract `physiotrust.receipt_contract/1`)
- **Route Patch & LF SHA-256:** `dispatch/route_e19.patch` (`3cf37b828dbecb2da53b13c0554f9c301c98bd71d3c34a7daddc7b2838084095`)
- **Protocol Freeze LF SHA-256:** `466c116a2e35c54689127e8e13f0974aa46950b4d95e03fa09e64415dc32c3ec` (`physiotrust/FREEZE_E19.md`, untouched)
- **Code Manifest SHA-256:** `7cb3ca2e4f61fc7b3563219a18a235f74e096f38cde1128d54d8c0687c64d28b`
- **Wall Budget / Rollback:** `3300s` CPU; `git apply -R dispatch/route_e19.patch` restores `a03e78d:process.py` identically.
- **`dispatch_authorized`:** `false`

### Approval Card E20 (`dispatch/DISPATCH_E20.json`)
- **Entrypoint / Scorer:** `physiotrust.campaign_e20:process` / `physiotrust.score_e20:score` (`score_e20/1`, contract `physiotrust.receipt_contract/1`)
- **Route Patch & LF SHA-256:** `dispatch/route_e20.patch` (`59fc4dc01fd29a90de1b97b7c9404d955055c82377dc0df6f0251fed975dcf6b`)
- **Protocol Freeze LF SHA-256:** `40afefbbdcaf995c317dc472cf81471159772d539d2f9bbdc148a9ade190a689` (`physiotrust/FREEZE_E20.md`, untouched)
- **Code Manifest SHA-256:** `e2d4d692ffea64e60d7afcd1a72b452367ec315a6750391fed2d2923229c82df`
- **Wall Budget / Rollback:** `3300s` CPU (local environment has no `torch`/CUDA installed); `git apply -R dispatch/route_e20.patch` restores `a03e78d:process.py` identically.
- **`dispatch_authorized`:** `false`

---

## 3. Executed Verification & Hardware Honesty

All checks below ran after final source/test edits on CPU-only local Windows environment (`clean-env`, 12 pinned dependencies in `requirements.txt`, no `torch`/CUDA installed, zero empirical HABS `.bdf` data opened):

- `test_final_offensive_p0` + `test_campaign_e20` + `test_verdict` + `test_evidence_planner` + `test_engine`: `58/58` tests passed (`285.986s`, `exit 0`, `NO_PROXY=127.0.0.1,localhost`).
- `test_empirical_closure_acceptance`: `18/18` tests passed (`992.536s`, `exit 0`).
- `test_campaign_e19`: `4/4` tests passed (`386.392s`, `exit 0`).
- Codex reproducer sweep (`H`, `U`, `F`, `M`, `B`, `X`, `A`, `RUN_E19_CLI`, `R19`, `RUN_E20_CLI`, `R20`): all `exit 0`; `EMPTY_E19_CLI` (`no_rows`) and `EMPTY_E20_CLI` (`stage0_rejected`) both exited `1` cleanly.
- `vendor_method --check`, `vendor_raw --check`, `research_workflow_demo`: all `exit 0`.
- Canonical fallback parity (`git diff a03e78d -- process.py physiotrust/engine.py physiotrust/capabilities.json physiotrust/cloud.py physiotrust/score_cloud.py physiotrust/evidence.json physiotrust/campaign_e16.py`): empty diff, `33` historical claims intact.
