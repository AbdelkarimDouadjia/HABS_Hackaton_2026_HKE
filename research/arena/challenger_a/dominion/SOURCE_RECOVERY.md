# Source recovery: the "19.85%" and "1.92%" figures (bounded search, 6 December 2026)

## Search

- **Scope:** this worktree, `F:/HABS_Competition_Sprint_2026` and `C:/Users/pc/Desktop/Hackathon_Habs` (all text,
  Markdown, JSON and Python files).
- **Excluded:** other challengers' private worktrees (arena-neon, APEX_NEON, arena-astra).
- **Prose hits:** handoff, briefing and slide notes from 22–23 November.
- **Machine-readable hit:** one aggregate result file.

## Source

`C:/Users/pc/Desktop/Hackathon_Habs/docs/h100_full_dataset_audit_2026-11-23/team30_full_data_research.json`

- sha256 `e6203a3d5e5544a6c055fbb30ce21ade73c1af5a7adbf945c4fc78a806a66a79`, which equals the hash recorded in
  `CLOUD_AUDIT.json` and `RETURN.md` in the same folder (cloud run 44903272872);
- not in any git repository; local copy only;
- `job_status: partial_coverage_results`.

| Figure | JSON pointer | What it actually is |
|---|---|---|
| 1.92% | `/conditional/observed_context_and_quality/budgets/10/main/outcomes/overall`: full 0.6721847 → frozen_weights 0.6592577 (`relative_gain_pct` 1.9231, ID interval [0.0052, 0.0213]) | **conditional**: uses observed post-video context and query-window quality. 29 recorded IDs, 957 queries. Not pre-video. |
| 19.85% | `/pre_video/pre_video/budgets/5/main/outcomes/levels/full/vs_common/relative_gain_pct` | **one endpoint only**: pre-video *levels*, full calibration vs the common model (0.8202 → 0.6573). On the same run the overall pre-video gain is 4.92%, the *changes* endpoint is −3.57%, and adaptive weights add 0.0 over full. |

## Decision

Both numbers are now traced to a hash-bound aggregate output. They **stay excluded from every public-facing claim**:
1. the source is not in the repository, so a jury cannot verify it;
2. the run reports a **Pupil** modality, an eye stream excluded under the current rules;
3. 19.85% is a single endpoint chosen from several (levels), with a worse sibling endpoint (changes) on the same run;
4. coverage was partial.

The committed, verifiable historical comparisons are enough and are used instead:
- `docs/physiology/VERIFIED_AGGREGATE_RECEIPT.json`: C1 conditional, 31 IDs, 1,088 queries, full 1.24334 → adaptive
  1.21056, paired gain 0.03278 [0.00810, 0.06718], 20 improved, 8 worsened, 3 tied. Conditional on post-video ratings
  and same-window quality; not pre-video.
- `docs/physiology/PRE_VIDEO_DEVELOPMENT.md` (main `7c487ca`): C1 held development 0.582668 → 0.530684 (298 queries,
  8 IDs, paired gain 0.051984 [0.025055, 0.080069]); C1 → C2 transfer 0.660091 → 0.604786 (839 queries, 24 IDs,
  paired gain 0.055305 [0.038569, 0.075868]).

No receipt was reconstructed from conversation summaries.
