# Two releases, never combined

## A. Competition-eligible candidate

- **What it is:** `main` at `ac3a79a93e8011615d91ac7ad456c5e736934a25` (tree `ede28b26…`, 199 files). Manifest:
  [MANIFEST_A_HANDIN_CANDIDATE.txt](MANIFEST_A_HANDIN_CANDIDATE.txt), regenerated and checked by
  `make_eligibility_manifests.py --check`.
- **Why that commit:** it is the last `main` commit whose committer date precedes the reported deadline (30 Nov 2026,
  22:00 Paris). Its date is 2026-11-30 17:36 +01:00; the next `main` commit is `37de2fc` on 2 December.
- **Its contents:** the hand-in route `physiotrust.cloud` (E3–E5) and its own paper, deck and demo
  (`docs/physiology/SCIENTIFIC_PAPER_FINAL_REVIEW.pdf`, `JURY_PRESENTATION_REVIEW.pptx`,
  `OFFLINE_DEMO_REVIEW.html`).
- **Unverified:** the push time and the organisers' snapshot rule.
- **Push-time evidence found 6 December 2026. It weakens the choice of `ac3a79a`.**
  - This clone's reflog shows the remote `main` at `a03e78d` (committed 29 Nov, 23:44 Paris) from 29 Nov, 23:45
    until 5 Dec, 01:57.
  - `ac3a79a` was pushed on 30 Nov, 17:37 Paris, only to `research/eclipse-20261130`. It entered `main`'s
    first-parent history later, with MERIDIAN II (2 Dec).
  - So, unless another machine pushed `main` on 30 Nov, the remote `main` at the deadline was `a03e78d`.
  - The GitHub events feed omits several known pushes, so it settles nothing.
  - `a03e78d` and `ac3a79a` differ only by 6 added ECLIPSE files (823 lines). Every release-A result quoted in the
    jury materials is present at both.
  - **Nothing was changed.** The owner decides which commit is A, ideally with the organisers' snapshot rule.

## B. Post-deadline research extension (this branch)

- **What it is:** everything in [START_HERE.md](START_HERE.md) and [RELEASE_MANIFEST.sha256](RELEASE_MANIFEST.sha256):
  the December jury paper, deck and demo; E27C–E30C; and the DOMINION analyses.
- **All of it is dated after the deadline.** Nothing in B is part of A, and A is never silently updated with B.

## Four different authorisations; none has been seen in writing by the agents

| Authorisation | Status |
|---|---|
| Run new research jobs on the organiser mount after the deadline | asserted by the owner; written permission not seen |
| Amend the submitted repository | not established; `main` was changed only temporarily, for dispatch, and restored |
| Show December results in the 14 December presentation | not established |
| Replace the official hand-in with B | not established; never assumed |

## Deadline reconciliation (6 December 2026, 19:50 Paris)

- The owner's command of 6 December gives a deadline of 6 December 2026, 23:00 Paris. In the repository, 6 December
  appears only as the **owner's sprint deadline** (`DISPATCH_AUTHORIZATION_AUDIT.md`); the organiser sources found
  (`README.md`, `docs/Hackathon_Guidelines.pdf`, a partial Slack export) give 30 November 22:00 (one earlier message:
  29 November 23:59). **No organiser confirmation of a 6 December deadline was found in any tracked file.**
- A revised deadline, if the organisers confirm it, would not by itself grant any of the four authorisations above
  (mount jobs, repository amendment, December results in the presentation, replacing the hand-in). Each still needs
  its own written answer. Release A and the fallback package stay unchanged.

**Until the organisers answer, present A as the submission.** B may be mentioned only as clearly labelled
post-deadline work, and only if the organisers allow it.

## Verified organiser rubric

Source: `docs/Hackathon_Guidelines.pdf` at `ac3a79a`.

| Criterion | Weight |
|---|---|
| Research question and scope | 15% |
| Method and evidence | 35% |
| Insight and learning | 25% |
| Reproducibility and communication | 25% |

The paper must be 2–5 pages with at least two figures. The guidelines PDF gives no presentation duration.
