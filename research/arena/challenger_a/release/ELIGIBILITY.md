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
