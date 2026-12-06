# Priority One: E19 Incumbent Reconstruction Parity & Mounted Dispatch Readiness

**Candidate Branch:** `research/arena-neon-20261205` (no push; `origin/main = da196ccca3a2b4a4571bbbe0d8b3d18652ffa1c3`)  
**Canonical `process.py`:** `99297dc090678a7376b8bf4d65a500e08d6db8e7` (identical to `a03e78d179fd71641495a6a1e814087e0bbce32e` and `origin/main`)

---

## 1. Exact Reconstruction Parity Audit (`campaign_e19` vs `campaign_e22b` vs `campaign_e25b` Rev 2)

Executed on a matched synthetic 36-participant panel (`15` rows/ID, `seed = 20261205`, `4` outer folds, `36` held sessions / `180` queries, `RESULTS.json["priority_one_e19_parity"]`):

| Parity Dimension | `campaign_e19.py` | `campaign_e22b.py` (`840b5b6f`) | `campaign_e25b.py` Rev 2 (`983baa20`) | Measured Max Abs Diff |
|---|---|---|---|---|
| **Outer & Inner Folds (`sm.folds`)** | `session-outer` / `e16-split` / `e16-tau` | Identical | Identical | **`0.0` (Exact)** |
| **Population Scale (`DayPopulation`) & Units** | `pop` (`train`) & `pop_s` (`fit`); `pop_s.scale / pop.scale` | Identical | Identical (`report_units` on HELD only) | **`0.0` (Exact)** |
| **Held Query-Key SHA-256** | `5d56eb69264963b5caea3895815ccff816443898bd24d7bffcc8a7f5f7add659` | Identical | Identical | **`True` (`sha_cf == sha_sp`)** |
| **Target Masks (`fold 0..3`)** | Identical SHA-256 per fold | Identical | Identical | **`0` mismatches** |
| **Score Normalizers `c`, `C16.sigma`, `C19.joint_max_score`** | Reference | `0.0` diff (`fold 0..3`) | `0.0` diff (`fold 0..3`) | **`0.0` (Exact)** |
| **`E19_INCUMBENT` Fold Thresholds `q_e19`** | Reference (`4` folds) | `0.0` diff | `0.0` diff | **`0.0` (Exact)** |
| **Held `session_fraction_ge80_rate`** | `0.8888888888888888` (`36` sessions) | `0.8888888888888888` | `0.8888888888888888` | **`0.0` (Exact)** |
| **Held `wid` (Common Reporting Scale)** | `5.836047701347153` | `5.836047701347154` | `5.836047701347154` | **`0.0` (`1e-15` ULP)** |

### Mounted `E19` (`47458157945`, `wid = 10.077699`) Reference & Explicit Parity Limitation
- **Verified Mounted E19 Reference (`workflow_run_id = 47458157945`):** `109` held Day-2 sessions, `4,195` queries, `query_key_sha256 = 85c7cded8625d710b8cdfc0cfed871d09daba569174ecb26683d86fa11be433c`, `cal_effective_participants_by_fold = [29, 27, 30, 26]`, `fold_thresholds = [8.201763, 9.656738, 8.225834, 8.962785]`, `session_fraction_ge80_rate = 0.90825688`, `wid = 10.07769923`, `isc = 10.91344268`, `worst_modality_cov = 0.94094455`.
- **Aggregate-Only Parity Disclosure (`per_query_prediction_parity_available_in_mounted_e19_receipt = False`):** The retrieved mounted `47458157945` receipt stores **aggregate metrics, fold thresholds, and `query_key_sha256` only** — per-query predictions, residual matrices, and fold `DayPopulation` error vectors are **not stored locally**. Therefore, local reconstruction verifies code-path parity on synthetic frames, while exact paired mounted comparison against `E19` (`10.077699`) occurs strictly during authorized mounted execution inside `campaign_e25b.analyse` via `check_incumbent_e19_parity` + paired participant-cluster bootstrap.

---

## 2. Campaign Dispatch Readiness Matrix (`E22-B` Fallback vs. `E25-B` Pre-Mounted Revision 2 Primary)

| Field | `E22-B` (Preserved Fallback `JOB A`) | `E25-B` Pre-Mounted Revision 2 (Primary Candidate) |
|---|---|---|
| **Code Commit SHA** | `840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` | **`983baa202e61bc25ee8db285bd15231fc97923d2`** (Rev 1 `e5906768`) |
| **Entrypoint & Scorer** | `physiotrust.campaign_e22b:process` / `score_e22b/1` | `physiotrust.campaign_e25b:process` / **`score_e25b/2`** |
| **Protocol LF SHA-256** | `d9dbec3f2a6ad8acf6f6e7020e499cadd58a8ea179fc51922f1723e10a271632` | `083c828d5af256eb81db0c7367b3e6fe763a947c00cf5f70a3bdf7a74f307d4d` |
| **`code_manifest` SHA-256** | `fd78e93a03c0f0efb5fd481ce4c131eb9b412c5d503018266db29688057ad411` | `5ca33344f743a96affd5554768256b4f65c0fee3ae91db217b0f50fb90ab9c8f` (`37` files) |
| **Route Patch & LF SHA-256** | `dispatch/route_e22b.patch` (`a46313b3...`) | `dispatch/route_e25b.patch` (`d1b0d7c3f17320c595f4b38f184e90c640f26828b11995b16aa18ab6c662f116`) |
| **Dual `GIT_INDEX_FILE` Overlay (`da196ccc`)** | `0` collisions, `t1 = b91a1a9d...`, rollback `t2 == t0 == 031bd2a7...` | `0` collisions, `t1 = c41c5b7e...`, rollback `t2 == t0 == 031bd2a7...` |
| **Device & Shared GPU Budget** | `cpu` (`0` GPUh used; ledger `2.3 / 40.0 GPUh`, `27` runs) | `cpu` (`0` GPUh used; ledger `2.3 / 40.0 GPUh`, `27` runs) |
| **Primary Holm Family** | `("C1_LAGRANGIAN_TAIL_BOX", "C2_ADAPTIVE_TAIL_ASSURED")` | **`("E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED")`** |
| **Local Verification Status** | `P0-F = 0.0`, `P0-D` pass, `10/10` + `9/9` OK (`PROVISIONALLY_STRONG_LOCAL_ONLY`) | `10/10` tests OK (`334.923s`), `60+6` BDF **`LAGRANGIAN_CAPPED`** `0.02397x` + **`E25B_SIMPLE_QUANTILE_CAPPED`** `0.02411x` (`PROVISIONALLY_STRONG_LOCAL_ONLY`, `score_e25b/2` exit `0`) |

---

## 3. Exact Execution Blocker (Fail-Closed Boundary)

- **`dispatch_authorized = false`** in both `dispatch/DISPATCH_E22B.json` and `dispatch/DISPATCH_E25B.json`; **`mounted_e22b_status = NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`** and **`mounted_e25b_status = NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**.
- **Blocker:** Challenger Neon cannot modify `process.py` on `main`, cannot invoke `habs.exe dispatch` / `habs submit`, and cannot claim `PROMOTE_TO_CHAMPION` locally. Mounted execution requires explicit designated dispatch-owner authorization to apply `dispatch/route_e25b.patch` temporarily on `origin/main` (`da196ccc`), execute `physiotrust.campaign_e25b:process` on the organizer mount, retrieve external `trusted_provenance`, score with `score_e25b/2`, and immediately reverse `route_e25b.patch` cleanly back to `031bd2a7...`.
