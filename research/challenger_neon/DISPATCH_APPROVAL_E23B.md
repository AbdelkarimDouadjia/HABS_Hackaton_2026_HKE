# Section 8 Dispatch Approval Record — Campaign E23-B (Neon / CHALLENGER_B)

| Section 8 Field | Verified Value |
|---|---|
| **1. Campaign & Challenger ID** | **E23-B** (`CHALLENGER_B` / Neon — Selection-Safe Adaptive Hierarchical & Minimum Sufficient Evidence Assurance) |
| **2. Candidate Branch & Commits** | Branch `research/arena-neon-20261205`; `CODE_E23B_SHA = b5b25cca757268860fb9e4ce38d82320846e9fdc` (ancestor `ac9fe519d0d923fc72fbe7a8f1822f4250c73179`); live overlay target `origin/main = 8d4fc6926620e4c4604f9667959eefa94f22c161` |
| **3. Protocol & Manifest Digests** | `physiotrust/FREEZE_E23B.md` LF SHA-256: `af5221b02cd17c202d28ccbd5db338760be3f7370983ab40cf02e83316e2d838`; `campaign_e23b.code_manifest()["sha256"]`: `be4c2f4477d6189d5bc139f5243ec7ccb1696c5e2a69e2e5d2882d306e50a5e9` (`34` explicit files, byte-identical on `HEAD` and `8d4fc692` overlay) |
| **4. Entrypoint, Scorer & Build Route** | Entrypoint `physiotrust.campaign_e23b:process`; Scorer `physiotrust.score_e23b:score` (`SCORER_REVISION = "score_e23b/1"`); Temporary dispatch patch `dispatch/route_e23b.patch` (LF SHA-256 `2f947e92b420bdf369683a65bcf862d30d42deeb34cde58e916c8aa46b89de03`) |
| **5. Approved Data & Privacy Scope** | Pinned non-Cohort-1 organizer mount release (`cohort_filter.PINNED_TABLES`); Cohort 1 excluded prior to outcome access; eye streams blocked (`eye_access_violations == 0`) |
| **6. Resource & Budget Ledger** | `device = "cpu"`; `wall_budget_seconds = 3300`; live shared arena budget ledger **`2.0 / 40.0` GPUh across `23` OK jobs** (`0` GPUh used by CPU E23-B) |
| **7. Independent Technical Acceptance** | `10/10` `test_campaign_e23b` OK (`238.759s`), `evidence_engine_demo --scenario all` OK (`6/6` states), `vendor_method`/`vendor_raw` OK; pending `@e22-verifier` `BREAKTHROUGH_CLEAR` |
| **8. Collision-Free Overlay & Rollback Plan** | `0` file collisions vs `origin/main` (`8d4fc6926620e4c4604f9667959eefa94f22c161`); `GIT_INDEX_FILE` apply (`189a6a46...`) + revert (`031bd2a7...`) restores `a03e78d179fd71641495a6a1e814087e0bbce32e:process.py` (`99297dc090678a7376b8bf4d65a500e08d6db8e7`) |
| **9. Dispatch Authorization & Owner** | **`dispatch_authorized = false`** in challenger branch; mounted dispatch reserved strictly for the designated dispatch owner (`mounted_e23b_status = NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`) |
