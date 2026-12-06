# Section 8 Dispatch Approval Record — Campaign E22-B (Neon / CHALLENGER_B)

| Section 8 Field | Verified Value |
|---|---|
| **1. Campaign & Challenger ID** | **E22-B** (`CHALLENGER_B` / Neon — collision-free E22 successor preserved intact) |
| **2. Candidate Branch & Commits** | Branch `research/arena-neon-20261205`; `CODE_E22B_SHA = 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` (Phase 2 `FINAL_E22B_SHA = ac9fe519d0d923fc72fbe7a8f1822f4250c73179`; preserved 100% untouched through `CODE_E24B_SHA = 53737fcae09b736747c37df9fe64546027060953`); live overlay target `origin/main = 327ff800b6a26a9add529f9258da78399140969f` |
| **3. Protocol & Manifest Digests** | `physiotrust/FREEZE_E22B.md` LF SHA-256: `d9dbec3f2a6ad8acf6f6e7020e499cadd58a8ea179fc51922f1723e10a271632`; `campaign_e22b.code_manifest()["sha256"]`: `fd78e93a03c0f0efb5fd481ce4c131eb9b412c5d503018266db29688057ad411` (`33` explicit files) |
| **4. Entrypoint, Scorer & Build Route** | Entrypoint `physiotrust.campaign_e22b:process`; Scorer `physiotrust.score_e22b:score` (`SCORER_REVISION = "score_e22b/1"`); Temporary dispatch patch `dispatch/route_e22b.patch` (LF SHA-256 `a46313b32f6ec4c58385e659c40d11a5c89a350ff90240b3400cb14bd8efe2bb`) |
| **5. Approved Data & Privacy Scope** | Pinned non-Cohort-1 organizer mount release (`cohort_filter.PINNED_TABLES`); Cohort 1 excluded prior to outcome access; eye streams blocked (`eye_access_violations == 0`) |
| **6. Resource & Budget Ledger** | `device = "cpu"`; `wall_budget_seconds = 3300`; live shared arena budget ledger **`2.1 / 40.0` GPUh across `24` HABS jobs / `25` workflows** (`0` GPUh used by CPU E22-B) |
| **7. Independent Technical Acceptance** | **`GO_TECHNICAL_E22B`** (`#74`) & **`PHASE2_CLEAR_E22B`** (`#79`) signed off by `@e22-verifier` (`CODE_E22B_SHA` verified untouched on `HEAD`) |
| **8. Collision-Free Overlay & Rollback Plan** | `0` file collisions vs `origin/main` (`327ff800b6a26a9add529f9258da78399140969f`); `git apply -R dispatch/route_e22b.patch` restores canonical `a03e78d179fd71641495a6a1e814087e0bbce32e:process.py` (`99297dc090678a7376b8bf4d65a500e08d6db8e7`) |
| **9. Dispatch Authorization & Owner** | **`dispatch_authorized = false`** in challenger branch; mounted dispatch reserved strictly for the designated dispatch owner (`mounted_e22b_status = NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`) |
