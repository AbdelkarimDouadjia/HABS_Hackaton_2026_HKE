# Eligible Submission Manifest & Security Checklist — PhysioTrust Neon (E25-B)

## 1. Competition Timeline & Post-Deadline Eligibility Notice

Directly verified from `docs/Hackathon_Guidelines.pdf` and `kickoff-neuro-ai-2026 lundi 2 nov (1).pdf` (Pages 23–26):

| Milestone | Official Date | Scope & Eligibility Implication |
|---|---|---|
| **Hackathon Kick-off** | **2 November 2026** | Official problem statement, 3 tracks, and 6 evaluation criteria introduced. |
| **Official Submission Deadline** | **30 November 2026** | Official final repository / paper / recorded presentation cutoff per kickoff schedule. |
| **10 Finalist Teams Announced** | **10 December 2026** | Selected by HABS mentors. |
| **Grand Final (Orsay, Paris-Saclay)** | **14 December 2026** | Live pitches: **`10 min` presentation + `5 min` Q&A**. |

> [!IMPORTANT]
> **Mandatory Post-Deadline Eligibility Disclosure:** All `E22`, `E22-B`, `E23-B`, `E24-B`, and `E25-B` artifacts on branch `research/arena-neon-20261205` were engineered during **4–6 December 2026** (after the official **30 November 2026** cutoff). **Written organizer permission is strictly required before claiming official competition eligibility or presenting post-deadline updates as part of the November 30 submission.** Mounted `E19` (`47458157945`) and `E20` (`47460183328`) are prior organizer-runner runs (`2026-12-05`); mounted `E22-B` and `E25-B` remain **`NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`**.

---

## 2. Canonical Release Artifacts (`release_neon/`)

| Artifact | Purpose & Role | Provenance Status |
|---|---|---|
| `PAPER_PHYSIOTRUST_NEON.pdf` (+ `paper_pages/page_01..05.png`) | Current `E25-B` 5-page technical paper (`>= 2` figures satisfied with `3` figures) | Generated strictly from `RESULTS.json` & `LATENCY_BENCHMARK.json` |
| `PAPER_PHYSIOTRUST_NEON_v1_E24B.pdf` | Preserved `E24-B` release PDF snapshot | Historical `v1` snapshot preserved before `E25-B` update |
| `PRESENTATION_PHYSIOTRUST_NEON.pptx` (+ `slides_preview/slide_01..14.png`) | Editable OpenXML `16:9` deck (`10` main + `4` backup slides + `<p:notes>`) | Covers journey, AI failures, `E25-B`, `10+5` Q&A |
| `figures/fig1_historical_benchmark_e19_e20.png` | Mounted `E19`/`E20` benchmark + unachieved stretch targets (`8.57/7.56/6.05/5.04`) | Pure mounted aggregates (zero synthetic mixing) |
| `figures/fig2_useful_coverage_vs_budget_frontier.png` | Synthetic `60`-BDF `W*(B)` MILP frontier & `E25B_SIMPLE_QUANTILE_CAPPED` win | Explicit `SYNTHETIC` banner |
| `figures/fig3_feasibility_and_acquisition_requirements.png` | Exact `P0-C` `4,096`-split LOO check, `9/19` vs `22/29/36` PAC, local CPU latency | `RESULTS.json` + `LATENCY_BENCHMARK.json` |
| `DEMO/index.html` | Offline interactive *"PhysioTrust Neon — Experiment Design and Evidence Frontier"* | Zero external URLs; `10`-state classifier + theorem witness + frontier |
| `CRITERION_TO_EVIDENCE_CLOSURE.md` | 7-column closure across Article 6 (unweighted), Technical Guide (`35/25/25/15`), Kickoff 6 | Zero invented weights |
| `ELIGIBLE_SUBMISSION_MANIFEST.md` | This eligibility, deadline & security compliance manifest | Authoritative submission scope gate |
| `TECHNICAL_DEFENSE.md`, `HUMAN_TEAM_BRIEFING.md`, `AI_PROVENANCE_NOTE.md`, `REPRODUCTION.md` | Jury Q&A defense, `10+5` script, AI provenance, repo-only reproduction | Zero external `tmp/` refs |
| `verify_release_neon.py` & `MANIFEST.sha256` | Fail-closed integrity & SHA-256 verification suite | Must exit `0` (`RELEASE_NEON_VERIFIED`) |

---

## 3. Security, Credential & Privacy Handling Checklist

- [x] **No Credentials / SAS Tokens / Team Keys:** Zero Azure SAS tokens, storage query signatures, private keys, Azure storage URLs, or team keys across `release_neon/`.
- [x] **No Raw Participant Identifiers:** Zero `\bP\d{3,}\b` strings or raw participant BDF identifiers anywhere in release artifacts.
- [x] **Eye-Tracking & Cohort 1 Guard Enforced:** `eye_access_violations == 0` via `raw/guard.py`; Cohort 1 excluded prior to outcome access (`cohort_filter.PINNED_TABLES`).
- [x] **Zero Auto-Dispatch or Unauthorized Submission:** `dispatch_authorized = false` in candidate branch; `process.py` untouched (`99297dc0`); zero `git push` or `habs submit` executed.
- [x] **Clean Git Hygiene:** Zero AI `Co-Authored-By` trailers on any commit; `0` collisions against `origin/main` (`da196ccca3a2b4a4571bbbe0d8b3d18652ffa1c3`).
- [x] **Resource Ledger Disclosed Accurately:** `2.3 / 40.0` GPU-hours used across `27` verified workflows (`0` GPUh used by CPU `E25-B` or fallback `E22-B`).
