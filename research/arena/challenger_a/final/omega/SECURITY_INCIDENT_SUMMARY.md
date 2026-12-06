# Credential incident summary for the owner (6 December 2026)

No secret value appears in this file. Details: `SECURITY_INVENTORY.md` (same folder).

## What happened

- **The live team key is in committed files.** The live HABS team identifier is part of older organiser job names.
  It appears in 3 committed files on `main` and 6 on the research branch: older E22–E24C provenance, the dispatch
  manifest, and one E22 test. Matches were made by SHA-256 prefix (`9c3c3819`), never by value.
- **The repository is private, but that is not a safeguard.** A private repository limits who can read the key; it
  does not make an exposed credential safe. Anyone with read access now, or in future, to the repository, a fork, a
  clone or a release bundle can read it.
- **The status footer prints it too.** `habs status` prints the identifier in its footer. Twice during this campaign
  it reached the local agent session unmasked. It was not written to any file, commit or external service.
- **The storage SAS token was never printed, written or committed.**

## What is already in place (local, history untouched)

- Every `habs` output written by the agents masks key-prefixed job names as `<TEAM_KEY>` and any UUID as `<GUID>`.
- `release/scan_identifiers.py` scans staged changes or files for identifier and credential patterns. It prints only
  a hash and exits non-zero on a match. Positive control: it catches the RFC 4122 example UUID.
- The scan is run manually before each commit. It is not installed as a git hook, because hooks are shared by every
  worktree, including other challengers'.
- `verify_release.py` also scans the jury-facing files for credential patterns and key-prefixed job IDs.
- **No new dispatch.** The E31C successor is frozen and tested locally but not dispatched. Dispatch with a key known
  to be exposed is suspended until the steps below are done.

## Exact replacement procedure (owner and organisers; the agents do none of it)

1. **Owner → organisers.** Report that the team identifier appears in private-repository history. Ask for it to be
   revoked and a replacement issued. The same request covers the repository transfer: AGENTS.md says a replacement
   key is needed for the new repository address anyway. Ask whether runs on the old key in December remain valid.
2. **Organisers revoke the old key.** Only after this is the committed copy harmless; until then it is a live
   credential.
3. **Owner installs the replacement** only where the workflow reads it: the repository's Actions secret, or the
   Windows user environment for local `habs` calls. Never in a file, a commit, a chat or a log.
4. **Verify.** Run one masked `habs status` (footer UUIDs masked) and confirm that the identifier's hash prefix
   differs from `9c3c3819`. Record only the new hash prefix.
5. **Leave history alone.** Once the old key is revoked, the committed copies are historical and inert. Rewriting
   history would need a force-push, which is forbidden, and would destroy provenance.
6. **Before any publication**, re-run `scan_identifiers.py` on the files to be published and `verify_release.py`,
   and publish only the sanitised jury-facing set.
7. Rotate any GitHub PAT or Hugging Face token that was ever pasted into a chat or terminal. None was found in
   tracked files.

## Decisions only the owner can make

- Contacting the organisers (steps 1–2). The agents do not contact organisers or mentors.
- Whether to resume dispatch after rotation, and under whose dispatch ownership.
