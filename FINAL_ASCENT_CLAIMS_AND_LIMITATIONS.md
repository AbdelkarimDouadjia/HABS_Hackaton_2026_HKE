# FINAL ASCENT — Claims, Receipts, and Limitations Ledger (Team 30 / PhysioTrust)

**Branch:** `research/final-ascent-neon-20261204` (isolated worktree off Claude `4fa8b9d` at `F:\HABS_Competition_Sprint_2026\physiotrust-final-ascent`)  
**Canonical Main Preserved:** `a03e78d179fd71641495a6a1e814087e0bbce32e` (`F:\HABS_APEX_NEON_20261129` untouched @ `813216ff907367feb084443f5964aec9010f403c`)  
**Acceptance Receipt:** [FINAL_ASCENT_ACCEPTANCE_RESULTS.json](FINAL_ASCENT_ACCEPTANCE_RESULTS.json) (LF SHA-256: `e87632519b5d6366c5838a49768d032d9c0c0c19d881d08f76166ba41ec700a6`)  
**Dispatch Manifests:** [dispatch/DISPATCH_E19.json](dispatch/DISPATCH_E19.json) (LF SHA-256: `ca616e6db4d5c17a1ae7c7dfbda6e7b8359922505241ebcf7fb6106f35da6cb7`), [dispatch/DISPATCH_E20.json](dispatch/DISPATCH_E20.json) (LF SHA-256: `4eebf74a4e62d999c87d0d43a58e51957e807b27a8770eee2261e1baf0590451`)  
**Boundaries:** `zero_physiology_read_habs = true`, `cohort_1_excluded = true`, `zero_participant_ids_exposed = true`, `dispatch_authorized = false`

---

## 1. Closed Integration Defects (VERDICT & Flagship Evidence Planner)

| Component | Before (`4fa8b9d`) | Fixed State (`research/final-ascent-neon-20261204`) | Evidence Class |
|---|---|---|---|
| `physiotrust/interfaces/evidence_planner.py:68` | Post-outcome `max(least_squares, irls_optimized)` | Strictly precommitted `certified_lower_info_bound`; LS/IRLS kept diagnostic only | Mathematically guaranteed under assumptions |
| `physiotrust/design/verdict.py:303` | Float `g + 1e-12 >= need` tolerance | Exact rational `Fraction` arithmetic; rejects `5e-13` shortfall while keeping `cost=3` vs greedy `4` | Mathematically guaranteed under assumptions |
| `physiotrust/design/verdict.py` | No bounded-observation helper | Added `bounded_residual_bias_bound` (`4 * \|\|h - h0\|\|_1` under `[1,9]^n` + `1 in col(Z)`) | Mathematically guaranteed under assumptions |
| `physiotrust/interfaces/evidence_planner.py` & `server.py` | No live campaign ledger route | Added 9-class vocabulary, `campaign_status_ledger` (`E19`/`E20` = `"Blocked"` without mounted receipts), `/api/planner` | Observed (`33` historical claims in `evidence.json`) |

---

## 2. Section 7 Catalog Consistency Reconciliation (`labels_train.csv`, No Physiology Read)

- **Population & Row Ledger:** `29,514` raw rows -> `10,619` Cohort 1 / `testsubject` excluded -> `19` non-numeric `rating_arousal` dropped -> `18,876` numeric rows -> `30` duplicate `(video, participant_id)` rows averaged -> **`18,846` unique cells**, **`211` participants**, **`252` videos**.
- **Rating Scale & Ties:** Source `rating_arousal` lies on a **`501`-step continuous slider** `[1.0, 9.0]` (minimum grid step `0.016`; only `7.71%` exact integers). Exact pair counts = **`872,863` same-video viewer pairs** (`865,587` non-tied + **`7,276` tied**; per-video ties min/median/max `[0, 11.0, 378]`, `13` videos with zero ties). This fully reconciles why the discrete 9-integer lower bound (`88,608` floor / `88,609` ceil) does not apply without artificial rounding.
- **Limitation:** `872,863` is NOT the effective independent sample size; matched same-fold physiological pair counts must be recomputed after Stage-0/extraction on mounted recordings.

---

## 3. Campaign E19 — Runner (`campaign_e19.py`) & Pinned Scorer (`score_e19.py`)

- **Protocol Freeze:** [physiotrust/FREEZE_E19.md](physiotrust/FREEZE_E19.md) (LF SHA-256: `466c116a2e35c54689127e8e13f0974aa46950b4d95e03fa09e64415dc32c3ec`; CRLF: `1d4bc66edc20e3513f0b0915b2eb0890d490008e07e1bdd7ea06e14b28f6e377`).
- **Implemented Stages:** Stage A exact E16 parity (`campaign_e16.analyse`), Stage B exact `hcp_quantile` vs `ri.cluster_quantile` (`NaN` vs `+inf` preserved), Stage C strictly causal FIT-only prefix stopping (`FIXED_K5`, `FIXED_K10`, `ADAPTIVE_CAUSAL` + future-support/missingness/outcome perturbation audits), Stage D participant-deduplicated `80%-at-90%` (`T_i` at `ceil(4*n_i/5)` vs session-Bonferroni comparator; `any_finite` vs `complete_required` masks separately), Stage E availability, width vs Stage A CF, useful-and-covered, refusals, selective-risk nonvacuity (`Uniform(0,1)` `m=9` `0.90 -> 0.45` caveat recorded).
- **Synthetic BDF End-to-End Receipt (`test_campaign_e19` + `final_ascent_audit`, `n_people=60`, Synthetic):** `job_status = "completed"`, `eye_access_violations = 0`, `score_e19.score(..., allow_fixture=True)["status"] = "scored"`, `primary_e19_status = "session_fraction_accepted"` (`60` sessions, `300` queries, `ci95 = [0.8667, 0.9833]`, `finite_query_availability = 1.0`). Real mounted H100 status: **Blocked** (not dispatched).

---

## 4. Campaign E20 — Surrogate (`e20_surrogate.py`), Temporal Pipeline (`e20_temporal.py`, `campaign_e20.py`), Scorer (`score_e20.py`)

- **Protocol Freeze:** [physiotrust/FREEZE_E20.md](physiotrust/FREEZE_E20.md) (LF SHA-256: `40afefbbdcaf995c317dc472cf81471159772d539d2f9bbdc148a9ade190a689`; CRLF: `2e221168f6fc5632f864c3340f2cb52bfa17ff6511dc478069cf53a634bc5512`).
- **Owner's Exact Last-Exit-Tree Sampler:** Exact pure-integer tree weights + shuffled non-terminal remaining edges (`e20_surrogate.py`): `5/5` deterministic fixtures match exact `1/|Omega|` rational probabilities (including `1/6` on `A B A B A B C A C`), `0` mismatches across `120` random small graphs vs `sample_whittle_best` oracle. CPU benchmark (`100` chains × `250` states × `39` surrogates = `3,900` sequences): prepare `0.0065 s`, sampling `0.3848 s` (`10,134.1 seqs/sec`, `46.93x` speedup over Whittle–BEST; `4,900+`-scale `734,994` extrapolated ~`72.5 s` on this laptop CPU).
- **Pipeline Controls:** Stage-0 header/metadata gate before opening outcomes (`150` IDs / `200` videos mounted floor, zero eye violations, unmatched marker accounting); artifact-gap clean segmentation (never bridging gaps); training-only participant-balanced microstate k-means; matched `T0`/`T1`/`T2`/`T3` (`whittle_standardized_jump_cmi`)/`T3_SURR`; same-fold within-video concordance; zero-self-pair crossed U-stat bootstrap + nested theme sensitivity + paired real-vs-surrogate differential (`within_video_randomization` labeled `sensitivity_only_conditional_on_ratings`).
- **Synthetic BDF End-to-End Receipt (`test_campaign_e20` + `final_ascent_audit`, `n_people=12`, Synthetic):** `job_status = "completed"`, `stage0_passed = true`, `eye_access_violations = 0`, `device = "cpu"` (`torch` absent locally), `score_e20.score(..., allow_fixture=True)["status"] = "scored"`, `primary_e20_status = "no_practical_t3_gain"` (`delta_T3_minus_T2 = -0.00217` on pure 10 Hz sine+noise fixture as expected under null). Real mounted H100 status: **Blocked** (not dispatched).

---

## 5. Exact Verified Test Receipts (Per-Suite & Per-Module Exit 0)

- **`physiotrust-final-ascent` (`PYTHONPATH=F:\HABS_Competition_Sprint_2026\physiotrust-final-ascent`, `NO_PROXY=127.0.0.1,localhost`, `PHYSIOTRUST_WORKSPACE=F:\HABS_Competition_Sprint_2026`):**
  - `test_verdict`: `12` OK (`exit 0`)
  - `test_evidence_planner`: `5` OK (`exit 0`)
  - `test_query_scope`: `15` OK (`exit 0`)
  - `test_catalog_design`: `13` OK (`exit 0`)
  - `test_design_identifiability`: `12` OK (`exit 0`)
  - `test_panels`: `7` OK (`exit 0`)
  - `test_engine`: `30` OK, `0` skipped (`exit 0`, incl. `build_evidence` receipt match & `/api/planner` HTTP 200)
  - `test_hardening_and_gateway`: `17` OK (`exit 0`)
  - `test_raw`: `14` OK (`exit 0`)
  - `test_c1_anomaly`: `3` OK (`exit 0`)
  - `test_information_time`: `4` OK (`exit 0`)
  - `test_cloud`: `13` OK (`exit 0`, `161.834 s`)
  - `test_campaign_e19`: `4` OK (`exit 0`, `280.475 s`)
  - `test_campaign_e20`: `4` OK (`exit 0`, `111.794 s`)
  - `tools.final_ascent_audit`: `exit 0` (`e19=scored e20=scored`)
  - `tools.vendor_method --check`: `fork matches generator` (`exit 0`)
  - `tools.vendor_raw --check`: `raw fork matches generator` (`exit 0`)
  - Worktree `engine.code_fingerprint()`: `83d82fe0cf1d5210f57e88d331676807a9c844c9b3f39260406e6bc820b13906` (changed solely by adding `campaign_e19.py`, `campaign_e20.py`, `e20_*.py`, `score_e19/20.py` and `server.py` `/api/planner`; `engine.py`, `method/`, `capabilities.json` unchanged).
- **Preserved Neon Research Tree (`F:\HABS_APEX_NEON_20261129`, untouched `code_fingerprint = a23648e933838f9ead529861acb99e7a833c19c8808cb5d40bcfea9c6750e6ec`):**
  - `execution_lock` (`10`), `empirical_frontier` (`13`), `verdict` (`21`), `convergence` (`15`), `atlas_ii` (`7`), `atlas` (`12`), `meridian_ii` (`16`), `apex_neon` (`31`) -> **`125/125` passing across 8 suites**, `exit 0` per suite; `vendor_method --check` & `vendor_raw --check` `exit 0`.

---

## 6. Reproduction Commands & Remaining Blockers for Mounted H100 Dispatch

```powershell
$env:PYTHONPATH='F:\HABS_Competition_Sprint_2026\physiotrust-final-ascent'
$env:NO_PROXY='127.0.0.1,localhost'
$env:PHYSIOTRUST_WORKSPACE='F:\HABS_Competition_Sprint_2026'
$py='F:\HABS_Competition_Sprint_2026\clean-env\Scripts\python.exe'
& $py -m physiotrust.tools.final_ascent_audit
& $py -m unittest physiotrust.tests.test_campaign_e19 physiotrust.tests.test_campaign_e20 -v
```

**Explicit Blockers Before Real H100 Dispatch:**
1. Confirm organizer team-key migration (`HABS_KEY` for `AbdelkarimDouadjia/HABS_Hackaton_2026_HKE`, per `AGENTS.md`) so workflow dispatch is permitted.
2. Owner review and explicit approval to merge/cherry-pick `research/final-ascent-neon-20261204` onto canonical `main` and dispatch sequential jobs: first **E19** (`physiotrust.campaign_e19:process`), then **E20** (`physiotrust.campaign_e20:process`, which gates on Stage-0 mounted metadata before outcomes).
