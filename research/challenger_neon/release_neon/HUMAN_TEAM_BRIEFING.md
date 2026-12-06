# Human Team Briefing — 10-Minute Live Pitch & 5-Minute Jury Q&A (PhysioTrust Neon E24-B)

**Format:** `10 min` pitch (Slides 1–10) + `5 min` Jury Q&A (Backup Slides 11–14 + `DEMO/index.html`) — Université Paris-Saclay Grand Final (`14 December 2026`).

---

## 1. Minute-by-Minute 10-Minute Presentation Script

| Time | Slide(s) | Core Message & Exact Numbers to Cite | Key Pitfall to Avoid |
|---|---|---|---|
| **0:00–0:50** | **Slide 1** | Introduce **PhysioTrust Neon (E24-B)**: a causal, eye-free conformal assurance wrapper for multimodal biosignals. State provenance upfront: Mounted `E19` (`109` sessions, `ge80 = 0.9083`) & `E20` (`203` PIDs) are empirically validated; `E24-B` cuts local 60-BDF width `97.66%` (`0.02344x`) and awaits the designated dispatch owner for mounted execution. | **Never** imply local 60-BDF metrics came from the mounted HABS dataset. |
| **0:50–1:45** | **Slide 2** | Frame the **Research Question**: Why point decoding fails across participants, days, and themes (Team 36 `LOPO-LOTO = 0.50` & `59%` re-ID; Team 19 `-16..-18 pp` cross-day drop; E20 `+0.00015` null). State strict `non-C1`, eye-free (`0` violations) scope. | Do **not** claim to validate proprietary HABS commercial scores. |
| **1:45–2:50** | **Slide 3** | **Hackathon Guide Reflection (Journey & AI Failures):** Walk candidly through `B_SIMPLE` `0.145x` confusion, `E23-B` honest `NEGATIVE_RESULT` (`75%` `w_max` infeasibility, `CI LB 0.8167 < 0.85`), and the 7 bugs caught in our P0 audit (`6.1` unit mismatch, `6.4` future mask peeking, `6.5` inner-FIT `+inf`, `6.3` fail-closed scorer). | Do **not** hide `E23-B`; judges reward well-documented failures (`25%` Insight weight). |
| **2:50–3:55** | **Slide 4** | Explain **E24-B Architecture**: FIT freezes weights `w_j^*` and caps `b_j`, leaving CAL to calibrate 1 scalar `q` in `h_j(q, x) = min(q*s_j*u_j, b_j)` (VC-dim 1). Walk briefly through the P0 `6.1`–`6.7` table. | Keep equation explanation intuitive; save individual witnesses for Backup B1. |
| **3:55–4:55** | **Slide 5** | **Theoretical Breakthrough (Figure 2):** Show why width caps break CRC monotonicity (`U(+inf) = 0`) and how saturating at `C_max` (`1 <= F < k`) proves `1 - delta - P(T_new = +inf)` and **`min(k, F)/(m + 1)`** (`Uniform[0, L]` MC: `0.8590 >= 0.8200` vs Discard `0.4360`). | Emphasize unconditional useful coverage vs conditional FCR (InfoSP/InfoSCOP). |
| **4:55–5:55** | **Slide 6** | **Results (Figure 1):** Contrast Mounted `E19/E20` vs Local `60+6` BDF `E24-B`: `E24B_CAPPED_NESTED` (`3,522.17`, `0.02344x`, `p_holm = 0.0020`, `useful_ge80 = 0.9167`, `finite_avail = 1.0000`) & `E24B_FIT_SELECTOR_CAPPED` (`0.02347x`), while `E24B_DISCARD_CAP` exposes selective refusal (`0.4500`). | Point out the distinct `pop_s` normalization scale on Mounted E19 (`wid = 10.08`). |
| **5:55–6:55** | **Slide 7** | **Frontier & 9-Regime Robustness (Figure 3):** Explain `B_SIMPLE`'s ECG near-zero scale artifact (`rr_mad c_5 = 8.07e-5`, `54/75` CAL dominance -> `1.9547x` blowup on tail cliffs), `m >= 9` vs LTT `22/29/36`, and the **MNAR boundary (`0.814–0.843`)**. | Own the MNAR failure explicitly—it proves we stress-tested exchangeability limits. |
| **6:55–7:50** | **Slide 8** | **8-State Minimum Sufficient Evidence Engine:** Show the 8 states (`evidence_engine_neon.py`) and how rank (`m >= 9`), PAC RCPS (`m >= 22`), and bootstrap CIs are kept strictly separate. (Optionally show `DEMO/index.html` briefly if live demo allowed.) | Stress that `+inf` abstention is a first-class safety state, not a bug. |
| **7:50–8:50** | **Slide 9** | **Prior Art & HABS Ecosystem:** Position against InfoSP/InfoSCOP, Gao et al. (ICML 2025), Janisch et al. (ML 2024), and public HABS teams (Team 11, Team 19, Team 24, Team 36 + Gerster/Guarino). | Stay factual on verified public SHAs; note `Team 04` as `NOT_LOCATED`. |
| **8:50–10:00** | **Slide 10** | **Honest Limitations & Next 4 Weeks:** Summarize pending mounted dispatch (`0` collisions, `0` GPUh), MNAR propensity weighting (Week 2), causal `sosfilt` streaming (Week 3), and stimulus-disjoint external validation (Week 4). | End cleanly on time, leaving Backup B1–B4 ready for Q&A. |

---

## 2. Anticipated 5-Minute Jury Q&A & Exact Pointers

1. **Q: *"Did you actually beat the HABS baseline on the real 355-participant dataset?"***
   - **A:** "Mounted E19 (`109` sessions) and E20 (`203` PIDs) ran and validated on the organizer runner. Our `E22-B` fallback and `E24-B` constructive successor have `0` collisions on `origin/main` (`327ff800`) and pass all local `60+6` BDF and unit/adversarial checks, and their mounted execution awaits the designated dispatch owner (`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`)."
2. **Q: *"If `B_SIMPLE` already achieved `0.145x` / `0.065x`, why add capped nesting and Lagrangian water-filling?"***
   - **A:** Point to **Slide 7 & Backup B3**: `B_SIMPLE` looked good on the BDF fixture only because `rr_mad` (`c_5 = 8.07e-5`) dominated `54/75` E19 draws, yet `B_SIMPLE` exploded to **`1.9547x`** on tail discontinuities, whereas `E24B_CAPPED_NESTED` cuts width a further **`64.11%`** below `B_SIMPLE` (`0.3589x`, `p = 0.000999`).
3. **Q: *"How do we know your scorer doesn't allow cherry-picking or post-hoc filtering?"***
   - **A:** Point to **Backup B1 (`P0 6.3, 6.4, 6.6, 6.7`)**: `score_e24b.py` recomputes all metrics from raw receipt arrays, blocks post-prediction `err` mask peeking (`NC_FUTURE_MASK_INVARIANCE = 0.0`), audits query-level availability deltas, and locks `width_ratio` as the sole `M = 2` Holm endpoint.

---

## 3. Honest Limitations & Open Human Review Checks Before Final Submission

- **Open Check 1 (Designated Dispatch Owner):** Run mounted `E24-B` (`dispatch/route_e24b.patch`) and `E22-B` fallback (`dispatch/route_e22b.patch`) on `origin/main` (`327ff800`) to transition `mounted_e24b_status` from `NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER` to `scored` (`PROMOTE_TO_CHAMPION` requires `mode == "organizer_mount"` + verified `trusted_provenance`).
- **Open Check 2 (Visual & PPTX Spot-Check):** Open `PAPER_PHYSIOTRUST_NEON.pdf` (`5` pages), `PRESENTATION_PHYSIOTRUST_NEON.pptx` (`14` slides + speaker notes), and `DEMO/index.html` in native viewers to confirm rendering before the Dec 14 pitch.
- **Open Check 3 (Rehearsal):** Time the 10-minute walkthrough against Slides 1–10 using the speaker notes in `PRESENTATION_PHYSIOTRUST_NEON.pptx`.
