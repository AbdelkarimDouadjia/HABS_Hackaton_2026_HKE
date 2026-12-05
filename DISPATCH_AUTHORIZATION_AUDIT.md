# Dispatch Authorization & Infrastructure Audit (Team 30 — PhysioTrust)

**Audit date:** 2026-12-05 (UTC)  
**Target branch:** `research/final-ascent-neon-20261204` (`CODE_SHA`: `e424c1ba2df983eac289eadc0f26bf1c59064979`)  
**Canonical hand-in fallback:** `a03e78d179fd71641495a6a1e814087e0bbce32e` (`process.py` -> `physiotrust.cloud:process`)  
**Authorization Verdict:** **`AUTHORIZED_FOR_DISPATCH`** (`@HABS Bot` bound team key prefix `da8d0280-...` to `AbdelkarimDouadjia/HABS_Hackaton_2026_HKE` on `main`; read-only `HABS_SAS` valid until `2026-12-15`; owner authorized dispatch).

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

## 3. Credential Verification & Quota Check (Updated 2026-12-05)

- **Team Key (`HABS_KEY`):** `.github/workflows/submit.yml` already carries exact `@HABS Bot` Team 30 key prefix `da8d0280-...`, now confirmed bound to `AbdelkarimDouadjia/HABS_Hackaton_2026_HKE` on `main`.
- **Results Storage Link (`HABS_SAS`):** Updated in the private Windows User environment only (never written to repo or logs). Verified HTTP `200` against container prefix `da8d0280-...` (valid until `2026-12-15`), `9` archived blob jobs listed (`E3-E5` through `E18`), `limits.json` max download `25.0 MB`, and `habs.exe status` showing **`1.2` GPU-hours used of `40.0`**, with **`0` running or queued jobs**.
- **Archive & Actions Check:** `git archive` size `5.201 MB` (`<< 256 MB`), `git push --dry-run` `exit 0`, and GitHub Actions REST API confirmed workflow `405875813` (`.github/workflows/submit.yml`) is `active`.
- **`gh auth status` keyring notice:** Direct `gh workflow list` fails certificate verification when `gh` inspects the local keyring directly, whereas `gh auth token` + Python `urllib` via the environment TLS CA bundle (`SSL_CERT_FILE`) authenticates cleanly (`HTTP 200`).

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

## 6. Executed Dispatch Procedure (E19 -> E20)

1. Push clean `BASE_AUTH_SHA` (`process.py` byte-identical to `a03e78d`) to `origin/main` and `origin/research/final-ascent-neon-20261204`.
2. Stage `dispatch/route_e19.patch` on temporary dispatch branch -> push to `origin/main` -> trigger `workflow_dispatch` on workflow `405875813` (`ref: "main"`) -> wait for `build` completion -> **immediately revert `origin/main` back to `a03e78d:process.py`** while the cloud run executes -> retrieve via `habs.exe get`, verify `SHA256SUMS.txt`, and run production `score_e19 --provenance`.
3. Repeat cleanly with `dispatch/route_e20.patch` once E19 reaches terminal state (`0` jobs active), reverting `origin/main` immediately after `build` and retrieving + scoring via `score_e20 --provenance`.
4. Note that external Codex third-party retest on `CODE_SHA` remains tracked separately in `EMPIRICAL_SUPREMACY_ACCEPTANCE.json`.
