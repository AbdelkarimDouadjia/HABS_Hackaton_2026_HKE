# OMEGA-P1 Amendment 2 (2026-12-06): corrected stimulus-headroom diagnostic. Post Phase A, diagnostic only.

**Status.** Written after Phase A was recorded. Phase A was **NO-GO**: no candidate passed the clean or the masked rule,
so Phase B did not run and M18 stays the incumbent. This amendment changes none of that. It adds no candidate, makes
no GO decision and does not touch held outer folds.

**Why.**
- The Phase A H_video was biased toward 0 or negative (Amendment 1, audit MAJOR 2), so it cannot answer the
  Priority-One question "does the remaining error come from stimulus information?".
- This diagnostic recomputes it without the cross-frame bias.

**Method (`video_diag.py`; frozen before it runs).** Same outer and inner folds as Phase A, outer-training participants
only. For each outer fold and inner fold i, fold i's records are residualised by the Population P_jk fitted on the
other two inner folds (as in Phase A). The video effect is the shrunk (n / (n + 5)) per-video median residual of the
folds j and k clips, computed two ways; neither depends on fold i:

- **V_B (primary, same frame):** residuals of folds j and k under P_jk itself (its in-sample residuals). The video term
  already in P_jk's baseline is not counted twice. In-sample residuals understate out-of-sample video structure, so
  V_B is **conservative**.
- **V_A (secondary, cross-fit):** fold j residualised by a Population fitted on fold k only, and vice versa. This is
  out of sample, but in a weaker baseline frame (about 8 participants), so its bias direction is unknown.

Reported for each: M18V = M18(5) with the video effect added to the forecast; ORACLE_VIDEO_CONST (the per-session query
median after removing the video effect; not deployable); H_video = (M18(5) − M18V) / M18(5) and H_video_const with a
participant bootstrap; and the share of query clips whose video appears in folds j and k.

**Reading rule (frozen).**
- H_video ≥ 1.0% with a 95% lower bound > 0 means "stimulus information at forecast time is a live lever beyond
  M18's video term".
- An upper bound < 1.0% means "no deployable stimulus headroom of 1% at this information boundary".
- Anything else is inconclusive.
- Either way this is a diagnostic on an exposed cohort. Any candidate built from it would need its own freeze and an
  independent test.

**Reading rule applies to V_B.** V_A is reported for context only.
