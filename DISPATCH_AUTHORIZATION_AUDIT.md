# Dispatch Authorization & Infrastructure Audit (Team 30 — PhysioTrust)

**Audit date:** 2026-12-05 (UTC)  
**Target branch:** `research/final-ascent-neon-20261204` (`CODE_SHA`: `e424c1ba2df983eac289eadc0f26bf1c59064979`)  
**Canonical hand-in fallback:** `a03e78d179fd71641495a6a1e814087e0bbce32e` (`process.py` -> `physiotrust.cloud:process`)  
**Authorization Verdict:** **`BLOCKED_BY_ORGANIZER_AUTH`** (no push, no `main` mutation, no `workflow_dispatch` executed).

---

## 1. Repository Identity & Transfer Status

Verified from local checkout metadata, `REPO_MIGRATION_20261126.md`, `AGENTS.md`, and `SETUP_WINDOWS.txt`:

- **Canonical GitHub repository:** `AbdelkarimDouadjia/HABS_Hackaton_2026_HKE` (Repository ID `1444474145`, public, default branch `main`).
- **Pre-transfer registration origin:** `ElodieFl/HABS_Hackaton_2026_HKE` (redirect resolves to the same repo ID).
- **Collaborators:** `AbdelkarimDouadjia` (admin), `ElodieFl` (write), `HasAbdoul` (write).

---

## 2. Organizer Template & Platform Client Architecture

Inspected shallow clones of official organizer repositories:
- `HABS-BRAIN/habs-hackathon-template` (`c1fef43c2073c90a3eb84d23d8d12936b13e293e`): `README.md`, `DATASET.md`, `process.py`, `requirements.txt`, `docs/Hackathon_Guidelines.pdf`.
- `HABS-BRAIN/habs-hack` (`6adb1d9a4709c9887143686b8e79f259ec794527`): `README.md`, `src/habs_hack/{cli.py,store.py,github.py,model.py}`.

Key platform mechanisms directly observed in source:
1. **OIDC & `HABS_KEY` Dual Binding:** `.github/workflows/submit.yml` uses `azure/login@v2` via GitHub OIDC (`id-token: write`, `contents: read`) triggered strictly by manual `workflow_dispatch`. The workflow `HABS_KEY` serves simultaneously as the Azure Entra federated client ID and the team's Azure Blob Storage container name (`sthabshackweu.blob.core.windows.net/<team>`). The federated subject claim binds strictly to `repo:<owner>/<repo>:ref:refs/heads/main`.
2. **Transfer Impact (`habs-hackathon-template/README.md:32-34`, `AGENTS.md:9`):** Moving or renaming the repository breaks GPU runs silently at Azure OIDC login until `@HABS Bot` issues a replacement team key bound to `AbdelkarimDouadjia/HABS_Hackaton_2026_HKE`.
3. **Working Tree Parity:** `.github/workflows/submit.yml` in the sprint worktree is byte-identical to canonical `a03e78d179fd71641495a6a1e814087e0bbce32e` and still carries the pre-transfer Team 30 key prefix `da8d0280-...`.
4. **Submission Security Model (`habs-hack/src/habs_hack/store.py`):** Teams can write `_submit/<id>.json` and `_submit/<id>.tar.gz` only inside their own `<team>/` container; authoritative job records (`jobs/`, `active/`, `usage.json`, and `code/<job_id>.tar.gz`) live in a platform-only `control/` container (`submission.team` is taken from the container name, not the JSON body).

---

## 3. Local Environment & CLI Blockers

Direct non-destructive checks executed during this campaign:
- **GitHub CLI (`gh auth status`):** Failed with an invalid keyring token for `AbdelkarimDouadjia`.
- **Storage SAS Prefix Mismatch (`HABS_SAS`):** The local Windows environment variable `HABS_SAS` points to container prefix `a8acd2db-...`, whereas `.github/workflows/submit.yml` and all 10 archived Team 30 mounted runs use container prefix `da8d0280-...`. Per policy, `a8acd2db-...` was NOT queried and no secrets were printed or mutated.
- **`clean-env` Package Scope:** `azure-storage-blob` (`habs-hack[storage]` extra) is intentionally absent from `clean-env`, which keeps offline verification minimal and untouched (`pip` environment not mutated).

---

## 4. Official Quotas, Rubric, and Deadlines

| Parameter | Official Value | Source Verified |
|---|---|---|
| Concurrent running GPUs per team | `1` (`max_running_per_team = 1`) | `habs-hack/src/habs_hack/model.py:99` |
| Max queued jobs per team | `10` (`max_queued_per_team = 10`) | `habs-hack/src/habs_hack/model.py:102` |
| Total team GPU quota | `40.0` GPU-hours (`gpu_hours_per_team = 40.0`) | `habs-hack/src/habs_hack/model.py:111` |
| Max runtime per job | `1 hour` (`timedelta(hours=1)`) | `habs-hack/src/habs_hack/model.py:114` |
| Max submitted tarball size | `256 MB` (`MAX_SOURCE_BYTES`) | `habs-hack/src/habs_hack/store.py:94` |
| Default client log/artifact download cap | `25.0 MB` (`max_download_mb`) | `habs-hack` config |
| Runtime Python | `3.11` container (PyTorch + CUDA preinstalled) | `habs-hackathon-template/README.md` |
| Judging rubric weights | **Method & evidence 35%**, **Insight & learning 25%**, **Reproducibility & communication 25%**, **Research question & scope 15%** | `docs/Hackathon_Guidelines.pdf` (p. 5) |
| Official schedule / Owner window | Template close `30 Nov 2026 22:00 Paris`; Finalists `10 Dec`; Final `14 Dec`; owner sprint deadline `6 Dec 2026` | `README.md`, `Hackathon_Guidelines.pdf`, Owner brief |

---

## 5. Archived Mounted Executions (Team 30)

All `10` archived Team 30 mounted runs (`E3-E5`, `E6-E7`, `E8`, `E10`, `E13`, `E14`, `E15`, `E16`, `E17`, `E18`) completed successfully on `cpu` (elapsed wall times recorded where reported; `324` planned and `324` attempted recordings, `322` succeeded, `2` zero-aligned, `0` eye-access violations, `0` unattempted/timed-out recordings). Zero `GPU`/`H100` execution is claimed for E19 or E20.

---

## 6. Explicit Resolution Checklist Before Mounted Dispatch

1. **Refresh GitHub Auth (Owner):** Re-authenticate local `gh auth login` for `AbdelkarimDouadjia`.
2. **Resolve Organizer Key & Container Binding (Owner / Organizers):** Message `@HABS Bot` confirming the Team 30 transfer (`ElodieFl/HABS_Hackaton_2026_HKE` -> `AbdelkarimDouadjia/HABS_Hackaton_2026_HKE`), obtain a replacement `HABS_KEY`, and verify whether `HABS_SAS` should align with `da8d0280-...` or a newly provisioned container.
3. **External Codex Verification:** Have Codex externally re-verify `CODE_SHA` (`e424c1ba2df983eac289eadc0f26bf1c59064979`) for independent third-party clearance.
4. **Controlled Route Patch & Rollback Procedure:** Under explicit owner authorization only:
   - Apply `dispatch/route_e19.patch` (or `dispatch/route_e20.patch`) in a temporary route commit atop `main`, trigger `workflow_dispatch` once, collect `SHA256SUMS.txt` and `physiotrust_*_study.json`, score offline against `score_e19` / `score_e20` with external provenance, and immediately revert the route commit back to byte-identical `a03e78d` `process.py`.
