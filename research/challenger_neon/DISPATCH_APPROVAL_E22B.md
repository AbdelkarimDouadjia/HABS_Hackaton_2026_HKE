# Section 8 Dispatch Approval Record — Campaign E22-B (Neon / CHALLENGER_B)

| Section 8 Field | Verified Value |
|---|---|
| **1. Campaign & Challenger ID** | **E22-B** (`CHALLENGER_B` / Neon — collision-free successor to E22) |
| **2. Candidate Branch & Commits** | Branch `research/arena-neon-20261205`; `CODE_E22B_SHA = 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` (ancestor `81bbb85a1df9e6756caf16dd696a391802b5d657`); overlay target `origin/main = 307d058c7e13d9d67c88c76e9a5c4671388ed210` |
| **3. Protocol & Manifest Digests** | `physiotrust/FREEZE_E22B.md` LF SHA-256: `d9dbec3f2a6ad8acf6f6e7020e499cadd58a8ea179fc51922f1723e10a271632`; `campaign_e22b.code_manifest()["sha256"]`: `fd78e93a03c0f0efb5fd481ce4c131eb9b412c5d503018266db29688057ad411` (`33` explicit files, byte-identical on `HEAD` and `origin/main + E22-B` overlay) |
| **4. Entrypoint, Scorer & Build Route** | Entrypoint `physiotrust.campaign_e22b:process`; Scorer `physiotrust.score_e22b:score` (`SCORER_REVISION = "score_e22b/1"`); Temporary dispatch patch `dispatch/route_e22b.patch` (LF SHA-256 `a46313b32f6ec4c58385e659c40d11a5c89a350ff90240b3400cb14bd8efe2bb`) routing `process.py` line 41 solely on the designated dispatch build commit |
| **5. Approved Data & Privacy Scope** | Pinned non-Cohort-1 organizer mount release (`cohort_filter.PINNED_TABLES`); Cohort 1 excluded prior to outcome access (`cohort_exclusion_proof.json`); eye streams hard-blocked (`eye_access_violations == 0` via `raw/guard.py`) |
| **6. Resource & Budget Ledger** | `device = "cpu"`; `wall_budget_seconds = 3300`; current shared arena budget ledger **`1.9 / 40` GPUh across `22` OK workflows** (no HABS GPU consumed by E22-B CPU campaign) |
| **7. Independent Technical Acceptance** | **`GO_TECHNICAL_E22B`** signed off by `@e22-verifier` at `CODE_E22B_SHA = 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` (`10/10` `test_campaign_e22b` OK, independent adversarial verification OK, `vendor_method --check` & `vendor_raw --check` OK) |
| **8. Collision-Free Overlay & Rollback Plan** | `0` file collisions vs `origin/main` (`307d058c`); verified via isolated `GIT_INDEX_FILE` that applying `dispatch/route_e22b.patch` (`t1 = b62b051140a531b220280f7b473ccfe943e0bdc9`) and reverting via `git apply -R dispatch/route_e22b.patch` restores exact `307d058c^{tree}` (`t0 == t2 = 0716c0ba335816c48b8e8c6de375c2200f4ff5eb`) and canonical `a03e78d179fd71641495a6a1e814087e0bbce32e:process.py` (`99297dc090678a7376b8bf4d65a500e08d6db8e7`) |
| **9. Dispatch Authorization & Owner** | **`dispatch_authorized = false`** in challenger branch; execution of mounted HABS dispatch (`habs.exe dispatch`) is strictly reserved for the designated dispatch owner after Phase 2 `PHASE2_CLEAR_E22B` sign-off |

## Expected Mounted Output Artifacts & Post-Run Scoring

Upon authorized mounted execution by the designated dispatch owner, verify `SHA256SUMS.txt` over:
- `physiotrust_e22b_study.json`
- `PHYSIOTRUST_E22B_COVERAGE.json`

and run `python -m physiotrust.score_e22b <out>/physiotrust_e22b_study.json --provenance <out>/PROVENANCE_E22B.json --sha256sums <out>/SHA256SUMS.txt --out <out>/DECISION_E22B.json`.
