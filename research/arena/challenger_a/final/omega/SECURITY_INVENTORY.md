# Redacted security inventory (PROJECT OMEGA §23), 6 December 2026

Read-only inventory, written as a recommendation only: nothing was rotated, rewritten or published. No secret value
appears here. Identifiers are compared by the first 8 hex characters of their SHA-256, never by value.

## What was scanned

- **Tracked files at `research/arena-claude-20261205` HEAD:** 8 credential patterns. No match for any of them:
  - GitHub `ghp_` / `github_pat_` / `gho_`;
  - Hugging Face `hf_`;
  - Anthropic `sk-ant-`;
  - SAS `sig=`;
  - AWS `AKIA`;
  - Slack `xox[bp]-`.
- **Uncommitted files at scan time (18):** same patterns, no match.
- **Release verifier credential scan (`release/verify_release.py`), over the jury-facing files:** passes.
- **Key-prefixed job identifiers** (`<uuid>--<date>`), compared by prefix hash:

| Where | Files | Prefix hash | Is it the live team key? |
|---|---|---|---|
| Research branch HEAD: older provenance (E22, E23C, E24C records, dispatch manifest, one E22 test) | 6 | `9c3c3819` | **yes** (equals the hash of the live team identity reported by `habs status`) |
| Research branch HEAD: `release/test_verify_release.py` (`fake_job` test string) | 1 | `f24eb0ca` | no: a test fixture |
| `origin/main`: `physiotrust/tests/test_verify_e22_strict.py`, `research/arena/challenger_a/DISPATCH_MANIFEST.json`, `research/arena/challenger_a/E22_RESULTS.json` | 3 | `9c3c3819` | **yes** |

Since E27C, the receipts and provenance written in this campaign show the prefix only as `<TEAM_KEY>`. The organiser
artifacts retrieved for E30C were copied without their key-named folder. The scratch download containing that folder
name was deleted after copying.

## Findings

1. **The live HABS team key appears in committed files**, on `main` and on the research branch. The repository is
   PRIVATE, so this is not a public exposure today. It becomes one if the repository, a fork or a release package is
   ever published.
2. **`habs status` prints the team identity in its footer** ("GPU-hours used by …"), not only in job names. Every
   status call must mask any UUID pattern, not just `<uuid>--<date>`.
   - During this session, one unmasked footer and one PowerShell error message showed the identity inside the
     local agent session.
   - It was not written to any file, commit or external service.
3. **The SAS token stays in-process:** it is read from the Windows user environment, used and removed. It was never
   printed or written.

## Recommendations (owner decisions; none carried out)

1. **Ask the organisers to rotate the team key.** A replacement key is needed anyway after the repository transfer
   (AGENTS.md). After rotation, the committed identifiers are historical and inert.
2. **Do not rewrite history to remove them.** Force-pushing is forbidden, and the files are provenance. Rotation is
   the correct remedy.
3. **Before any publication**, re-run this inventory and `verify_release.py`. Publish only the sanitised jury-facing
   set, never the whole repository.
4. **Keep the masking rule** for every `habs` call: replace any `[0-9a-f]{8}-…-[0-9a-f]{12}` with `<GUID>` and
   key-prefixed job names with `<TEAM_KEY>`.
5. **Rotate any GitHub PAT or Hugging Face token** that was ever pasted into a chat or terminal. None was found in
   tracked files.
