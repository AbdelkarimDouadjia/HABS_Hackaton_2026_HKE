# Security and eligibility resolution record (owner-facing; 6 December 2026)

This record contains no secret value, no organiser identifier, and no credential-bearing status output. The incident
itself is described in `../final/omega/SECURITY_INCIDENT_SUMMARY.md`.

The five questions below are **independent**. A yes on one never implies a yes on another.

| # | Question | Who decides | Evidence the agents have seen | Status on 6 Dec 2026 |
|---|---|---|---|---|
| 1 | **Credential rotation.** Has the exposed team key been revoked, and a replacement issued and installed outside Git? | organisers revoke; owner installs | none | **open.** No revocation notice and no replacement have been shown to the agents. The agents did not probe the credential to find out. |
| 2 | **Repository binding.** Do the organisers accept the transferred repository address (`AbdelkarimDouadjia/HABS_Hackaton_2026_HKE`) as Team 30's registered repository? | organisers | agent-reported only: `DISPATCH_AUTHORIZATION_AUDIT.md` at `528660d` (5 Dec) says the organiser bot rebound the team key to the new address on `main`, and the E19–E30C December runs then succeeded from it. No organiser-written message has been seen by this agent. | **partly evidenced.** The rebind happened *before* the exposure was found on 6 Dec, so it does not close item 1. |
| 3 | **Research execution permission.** May Team 30 run new jobs on the organiser mount after the 30 Nov deadline? | organisers | asserted by the owner; no written permission seen | **open.** Dispatch is also suspended by item 1, whatever the answer to item 3. |
| 4 | **Submission amendment.** May anything after the deadline change the official hand-in? | organisers | none | **not established; never assumed.** The hand-in candidate stays `main` at `ac3a79a` (`../release/ELIGIBILITY.md`). |
| 5 | **Presentation eligibility.** May December (post-deadline) results be shown at the 14 December presentation, and how must they be labelled? | organisers | none | **not established.** Release B material is labelled post-deadline throughout. |

## Facts that are easy to over-read

- **A commit date is not proof of hand-in.**
  - `ac3a79a` has author and committer dates 2026-11-30 17:36:23 +01:00 (16:36:23 UTC), before the reported
    deadline of 22:00 Paris.
  - Git dates are set by the committing machine and can be written by anyone.
  - The date shows when the commit object says it was made, not when it reached GitHub, and not which snapshot the
    organisers took.
  - Proof of hand-in would be the organisers' own record (a snapshot, a receipt or a written acknowledgement). None
    has been seen by the agents.
- **A successful workflow run is not permission.** The December E19–E30C runs completed on the organiser
  infrastructure. That shows the old key still worked on those dates. It does not show that the organisers authorised
  the runs, or that their results may be presented.
- **A private repository is not a mitigation.** See the incident summary.
- **`main` is restored.**
  - `origin/main` was at `da196cc`, tree `031bd2a7…`, at the fetch made for this record.
  - `process.py` is blob `99297dc0…`, byte-identical to its state before every December dispatch.
  - All eight temporary route commits on `main` after the deadline (E19, E20, E22, E23C, E24C, E27C, E28C,
    E30C) have a matching revert or restore, and are visible in history. None was rewritten.
  - **`main` also carries research commits made after the deadline** (from `37de2fc` on 2 Dec onwards). That is
    why release A is pinned to `ac3a79a`, not to the tip of `main`.
- **Repository visibility.**
  - The live check on 6 Dec (read-only GitHub API) returned `private: true`, repository ID 1444474145.
  - The 5 Dec audit text describes the repository as public. That line is stale or wrong for today, and is left
    unedited as history.

## Separate manifests (unchanged by LEVIATHAN)

- **Release A (hand-in candidate):** `../release/MANIFEST_A_HANDIN_CANDIDATE.txt`, checked by
  `../release/make_eligibility_manifests.py --check`.
- **Release B (post-deadline research):** `../release/RELEASE_MANIFEST.sha256`, checked by
  `../release/verify_release.py`. LEVIATHAN files are added to B only.
- **Never combined.** A file that is in B is never added to A.

## What the agents did not do

They did not:

- rotate, print, extract or hash-probe the credential;
- dispatch, submit or publish;
- contact the organisers or mentors;
- rewrite history.

## What the owner needs to do, in order

1. Report the exposure to the organisers, and ask for revocation and a replacement (item 1). The same message can ask
   about items 2–5, but **each needs its own answer**.
2. Install the replacement only as an Actions secret or a user environment variable. Then verify it by hash prefix
   only, as described in the incident summary, step 4.
3. Decide on a single E31C dispatch (queue item B), only after item 1 is closed and item 3 is answered yes.
