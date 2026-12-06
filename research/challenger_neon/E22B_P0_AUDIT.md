# E22-B (`840b5b6f`) Independent Audit Against Referee P0-A through P0-H

**Audited Code Commit:** `CODE_E22B_SHA = 840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` (Phase 2 `ac9fe519d0d923fc72fbe7a8f1822f4250c73179`; preserved 100% untouched through `CODE_E25B_SHA = e5906768e5a0bbb7534b2b69a66d9b4184e4a5d6`)  
**Queue Role:** Preserved cleanly as fallback **`JOB A`** (`physiotrust.campaign_e22b:process` / `physiotrust.score_e22b:score`), secondary to primary successor **`E25-B`**.

---

## Executed P0-A..H Audit Table (`RESULTS.json["e22b_p0_audit"]`)

| Check | Status on `E22-B` (`840b5b6f`) | Executed Evidence & Exact Disclosure |
|---|---|---|
| **P0-A / P0-B / P0-C (Typed Saturation & Conditional Bound)** | `NOT_APPLICABLE_UNCAPPED_FAMILY` | `E22-B` uses uncapped nested boxes (`C1_LAGRANGIAN_TAIL_BOX`, `C2_ADAPTIVE_TAIL_ASSURED`) without `C_max` caps (`b_j`). When `m_eff < 9` (e.g. `m_eff = 8`), `C19.session_fraction_quantile` deterministically abstains (`is_infinite = True`, `+inf`), verified (`p0_h_m8_abstention_ok = True`). |
| **P0-D (Missingness / Vacuous `True`)** | **`PASS_WITH_DISCLOSURE`** | `_eval_arm_session` filters strictly by `any_mask = fin_e.any(axis=1)`: on an all-`NaN` session (`5 x 10`), **`n_queries = 0`** and **`sf_pass = NaN`** (`p0_d_all_missing_session_sf_pass_is_nan = True`), so all-missing sessions never count as covered (`1.0`). However, unlike `E25-B`, `E22-B` does not separate `req_mask` vs `meas_mask` vs `obs_mask` or emit `strict_complete_required` alongside `observed_subset_explicit`. |
| **P0-E (Primary Validity & Endpoint)** | **`HONEST_CAVEAT`** | `E22-B` gates validity on `ci95[0]` (`session_fraction_ge80_rate`, which is formal `sf_pass`) and uses Bonferroni over `min(p_width, p_isc)` inside `C1`/`C2` comparisons. Because `C1`/`C2` are uncapped, **`finite_availability = 1.0`** holds identically so `formal_ge80 == useful_ge80` on verified 60-BDF runs (`0.9167` `[0.8500, 0.9833]`), while `E25-B` formally separates and enforces `useful_ge80` + locked `width_ratio`. |
| **P0-F (Zero Outer-CAL Leakage)** | **`PASS_EXACT_0.0`** | `C22B.fit_tail_and_stop_params(fit, cfg)` does **not** accept `pop`, `cal_`, or `units` (`p0_f_fit_zero_outer_cal_leakage = True`, `p0_f_max_diff = 0.0`). Both `FIT` and `CAL` operate strictly in `pop_s.scale`; `units = pop_s.scale / pop.scale` is applied ONLY on `HELD` evaluation. |
| **P0-G (Fixed Declared Denominator Budget)** | `NOT_APPLICABLE_NO_DECLARED_BUDGET_CAP` | `E22-B` has no declared budget constraint $W_{\text{fit}}$ and uses unweighted coordinate width averages (`J=10`). |
| **P0-H (`evidence_engine` & Small-$m_{\text{eff}}$ Abstention)** | **`PASS`** | Deterministic `m_eff = 8` `+inf` abstention verified (`p0_h_m8_abstention_ok = True`); aggregate E19/E20 separation was added separately in `E24-B` and hardened in `E25-B`'s 10-state `evidence_engine_e25b.py`. |

**Audit Conclusion:** `E22-B` (`840b5b6f`) has **zero outer-CAL leakage (`P0-F = 0.0`)** and **non-vacuous missingness (`P0-D`)**, remaining valid as untouched fallback `JOB A`; `E25-B` (`e5906768`) supersedes it as primary queue candidate with full P0-A..H compliance and `2.41%` width vs E19 under capped budgets.
