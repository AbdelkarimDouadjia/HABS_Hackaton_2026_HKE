# Human Team Briefing — 10-Minute Pitch & 5-Minute Jury Q&A (PhysioTrust Neon E25-B)

**Format:** `10 min` pitch (Slides 1–10) + `5 min` Jury Q&A (Backup Slides 11–14 + `DEMO/index.html`) — Grand Final **14 December 2026** (Université Paris-Saclay, Orsay).  
**Eligibility Notice:** Official submission deadline was **30 November 2026**; written organizer permission is required before claiming official eligibility for **4–6 December 2026** post-deadline work (`ELIGIBLE_SUBMISSION_MANIFEST.md`).

---

## 1. Minute-by-Minute 10-Minute Presentation Walkthrough (`Slides 1–10`)

| Time | Slide | Key Message & Exact Verified Numbers | Watch-Out |
|---|---|---|---|
| **0:00–0:55** | **Slide 1** | Introduce **PhysioTrust Neon (E25-B)**: Mounted `E19` (`109` sessions, `ge80 = 0.9083`) & `E20` (`203` PIDs) are real organizer anchors; `E25-B` cuts synthetic 60-BDF width `97.59%` (`0.02411x`) with `E25B_SIMPLE_QUANTILE_CAPPED`; mounted `E22-B`/`E25-B` await dispatch owner. | Never conflate local 60-BDF metrics with mounted HABS runs. |
| **0:55–1:50** | **Slide 2** | Frame **Research Question & Public Ecosystem**: Cross-day drift (`T19` `-16..-18pp`, `T07` `91–99.5% -> 6.9–38.4%`), stimulus confound (`T36` `0.50`, Gerster), Team 24 (`6bcfe884` causal `sosfilt`), Team 04 (`firdaouseloua` corrected), eye-free (`0` violations), zero re-ID. | Do not claim to validate proprietary HABS Insights scores. |
| **1:50–2:55** | **Slide 3** | **Hackathon Guide Reflection (Journey & AI Failures):** Walk candidly through `E23-B` (`75%` refusal negative), `P0-A..H` audit catches (`6.0799` outer-CAL drift in `E24-B`), and why our own HiGHS `MILP` overfit EEG (`0.7667 < 0.85`). | Negative findings directly earn `25%` Insight points. |
| **2:55–4:00** | **Slide 4** | **E25-B Architecture & `P0-A..H`:** FIT-only normalization (`op_units=ones(J)`, `0.0` drift), fixed declared denominator (`omega_j=1/10`), `obs_subset` vs `strict_req`, fail-closed `score_e25b/1` gating on `useful_ge80 CI LB >= 0.85`. | Keep `B1` (`Slide 11`) for individual witnesses. |
| **4:00–4:55** | **Slide 5** | **Mounted Benchmark (`Figure 1`):** Pure `E19` (`47458157945`, `wid=10.08`, `[29,27,30,26]`) & `E20` (`+0.00015` null) vs unachieved mounted stretch targets (`8.57 / 7.56 / 6.05 / 5.04`). | State `pac_certified = False` on cross-fitted folds. |
| **4:55–5:55** | **Slide 6** | **Synthetic 60-BDF Frontier (`Figure 2`):** Contrast FIT inverse MILP frontier `W*(B)` (`18/18` FIT bags) with held-out 60-BDF reality: `E25B_SIMPLE_QUANTILE_CAPPED` wins (`0.9167 [0.850, 0.983]`, `0.02411x`, `p_holm=0.0020`) while `MILP` fails (`0.7667 < 0.85`). | Emphasize why fair 2-arm Holm testing protects generalization. |
| **5:55–6:55** | **Slide 7** | **Exact Combinatorics, PAC & Latency (`Figure 3`):** Show `[min(k,F_all)-1{F_all=1}]/(m+1)` across `4,096` LOO splits (`F_all=1 -> 0/144`), marginal `m>=9` vs PAC `22/29/36`, and `0.447 ms` conformal stack (`343.29 ms` 8-comp, `167.93 ms` MILP). | Separate `10s` signal window & BDF decoding from compute latency. |
| **6:55–7:50** | **Slide 8** | **10-State Fail-Closed Engine (`evidence_engine_e25b.py`):** Show `10` states separating privacy, measurement, rank, useful coverage, and PAC certification (plus `DEMO/index.html` offline explorer). | Highlight state #7 for Mounted E19. |
| **7:50–8:50** | **Slide 9** | **`E22-B` Fallback Audit & Prior Art:** `E22-B` (`840b5b6f`) verified `P0-F = 0.0` & non-vacuous `P0-D` as safe `JOB A`; contrast `InfoSP`/`InfoSCOP` FCR vs `E25-B` unconditional `useful_ge80` & `Gao et al.` VC-dim `1`. | Keep competitor SHAs accurate (`f047cdfd`, `6bcfe884`, `9a6cd68b`). |
| **8:50–10:00** | **Slide 10** | **Eligibility, Limitations & Next 4 Weeks:** `2.3 / 40.0` GPUh (`27` workflows), Nov 30 deadline permission notice, Week 1 mounted dispatch -> Week 2 regularized/equal-mod tight budgets -> Week 3 MNAR propensity -> Week 4 `n>=22` PAC holdout. | Finish cleanly at 10:00. |

---

## 2. Open Human Review Checks Before Final Delivery

1. **Written Organizer Permission:** Confirm written organizer permission for Dec 4–6 post-Nov-30 sprint deliverables before submitting for official competition scoring (`ELIGIBLE_SUBMISSION_MANIFEST.md`).
2. **Designated Dispatch Owner Run:** Execute mounted `E25-B` (`dispatch/route_e25b.patch`) and fallback `E22-B` (`dispatch/route_e22b.patch`) on `origin/main` (`da196ccc`) to transition `mounted_e25b_status` from `NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`.
3. **Native Viewer Check:** Open `PAPER_PHYSIOTRUST_NEON.pdf`, `PAPER_PHYSIOTRUST_NEON_v1_E24B.pdf`, `PRESENTATION_PHYSIOTRUST_NEON.pptx` (14 slides + notes), and `DEMO/index.html` locally.
