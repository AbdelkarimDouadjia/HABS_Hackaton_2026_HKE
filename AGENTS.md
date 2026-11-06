# HABS Team 30 — shared agent rules (Cursor / Codex / Claude)

## Mission and context
Maintain a reproducible, scientifically honest HABS Neuro-AI Team 30 entry. The frozen historical result is **session-aware physiological calibration**, not validated emotion decoding. Read the original 41-page A-to-Z handoff *and actual repo files* before planning major changes; the handoff (dated 21 Nov 2026) may be stale. Verify live Git SHA, worktrees, tests, results and organizer instructions. Deadline reported: 30 Nov 2026, 22:00 Paris; verify original message before hand-in.

## Canonical repository
- Use **https://github.com/AbdelkarimDouadjia/HABS_Hackaton_2026_HKE** (repository ID 1444474145, default branch `main`) for every new Git, `gh` or API command. It was transferred from `ElodieFl/HABS_Hackaton_2026_HKE`; GitHub redirects the old address, but do not rely on the redirect.
- Keep the old address where it is historical provenance: run receipts, `SINGLE_DISPATCH*.json`, dispatch and observer scripts of completed runs, release packages, patches and dated handoffs. Do not rewrite them.
- The HABS team key is bound to the registered repository address. Until the organizers confirm the move and issue a replacement key, treat HABS workflow dispatch as blocked, and never dispatch to test the migration.

## Absolute research boundaries
- **Protect original C1 reserve**: 36 historical candidate codes (31 scored historical IDs) must not be re-used for new tuning or selection. Never inspect masked organizer targets. Never export protected roster or participant-level biometric data.
- **Avoid evaluation leakage**: pre-video means no current query ratings, query-window quality, future physiology, or post-hoc normalization; conditional endpoints may use them only when explicitly labeled retrospective.
- **Separate person, video, time**: audit cohort/code aliases, repeated videos/themes, same-trial adjacency, chronological support, train-only transforms, and sensor missingness.
- **Compare like with like**: identical query keys, scoring function, target definitions, split roles and matched denominators. Report uncertainty by recorded ID and video when supported; do not pool distinct endpoint scales.
- **Evidence over confidence**: distinguish official facts, source-visible code, independently replayed numbers, agent-reported metrics and untested hypotheses. Never state a new gain until actually run and reproducible.
- **H100 caveat**: HABS workflow success is not proof of CUDA use; documented 21 Nov analysis executed on CPU with GPU diagnostic unresolved.

## Engineering and process
1. At session start: `git status`, branch/HEAD, worktrees, parallel agents, test suite, prior packages/hashes. Work read-only first.
2. Preserve original main and final owner-review package. Use isolated local worktrees for research. Never force-push, rewrite existing history, or run `git add .` over mixed/restricted data.
3. New experiments require a **predeclared dev-only** split and matched metric. Try only bounded endpoint-selective, robust-shrinkage, and support-only reliability challengers plus independent leakage audit. No inspected C1/cloud outcomes for selection.
4. Keep the original 43-test history as a reported benchmark, not as evidence today's tests pass. Record exact commands, versions, exit codes, seeds, query-key hashes, code SHA and result hashes.
5. Prefer small, explainable CPU methods; avoid large new dependencies or architectures near the deadline without clear clean-fold benefits.
6. Do not run destructive commands, large downloads, GPU jobs, Git push/merge, official submission, or organizer/mentor communication without fresh, scope-specific owner approval. Do not automatically relay results to ChatGPT.
7. Never print, paste or commit HABS_SAS, GitHub PAT, Hugging Face token, restricted participant files, raw signals, or private results URLs. Check staged paths and secrets before any owner-approved publication.

## Response contract
Report: **what was checked**, **files/SHAs**, **what changed**, **matched results and data role**, **tests truly executed**, **limits/failed variants**, **exactly what needs approval**. If evidence is missing, say so rather than inventing. For external actions stop at an approval request.
