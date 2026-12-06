# AI Provenance & Authorship Note — PhysioTrust Neon (CHALLENGER_B)

This note accurately documents human design, competition anchors, AI engineering contributions (**Neon / Gemini 4 Hydrogen** multi-agent sprint), and fail-closed verification across `E22`, `E22-B`, `E23-B`, `E24-B`, and `E25-B`, fulfilling `Hackathon_Guidelines.pdf` (Page 4).

---

## 1. Transparent Division of Contributions

- **Human Competition Framework & Mounted Organizers:**
  - Defined HABS dataset boundaries (`non-C1`, hard eye-stream blocking via `raw/guard.py`), official rules (Article 6, Technical Guide `35/25/25/15`, Kickoff 6 criteria), and authorized runner anchors (`E19` workflow `47458157945`, `E20` workflow `47460183328`).
- **Neon / Gemini 4 Hydrogen Multi-Agent Engineering (`research/arena-neon-20261205`):**
  - **Architecture, Solvers & Audits:** Implemented frozen specs (`FREEZE_E22B.md`, `FREEZE_E23B.md`, `FREEZE_E24B.md`, `FREEZE_E25B.md`), HiGHS MILP frontier solver (`milp_frontier_e25b.py`), fail-closed scorers (`score_e22b.py` .. `score_e25b.py`), 10-state engine (`evidence_engine_e25b.py`), latency benchmark (`benchmark_latency_e25b.py`), and `release_neon/` artifacts.
  - **Public Literature & Repo Verification:** Verified 9 primary papers (Section 22, 7 fields each), 18 public GitHub HABS repos (retracting an earlier `seq #98` missing-repo error for Team 04 to verify `firdaouseloua/neurohackathon-2026`), and official guidelines/dates, explicitly flagging local TLS blocks (`*.habs.ai`, `gh api`).
  - **Independent Adversarial Verification:** Read-only verifier audited `process.py` immutability (`99297dc0`), `P0-A..H` witnesses, `4,096`-split LOO combinatorics, `GIT_INDEX_FILE` triple overlays on `origin/main` (`da196ccc`), and regex leak scans.

---

## 2. Where AI Helped vs. Where AI Failed / Required Fail-Closed Guards

| Domain | Where Neon / Gemini 4 Hydrogen Helped | Where AI Failed or Required Deterministic Verification |
|---|---|---|
| **Mathematical & Statistical Rigor** | Derived `min(k,F_all)` bounds, built HiGHS inverse MILP frontier, and implemented `4,096`-split LOO verification. | Earlier AI drafts introduced subtle flaws caught only by referee audits: `P0-F` outer `pop.scale` leakage (`6.0799` drift in `E24-B`), `P0-C` `F_all=1` overstatement (`1/12` vs `0`), `P0-D` vacuous `0.0`/`True` on missing targets, `P0-G` subset `nanmean` budget violation, and `E25B_MILP_CAPPED_NESTED` EEG overfitting (`0.7667 < 0.85`). |
| **Empirical Claims & Eligibility** | Enforced strict schema parity and SHA-256 verification across `RESULTS.json` and manifests. | AI never substitutes synthetic BDFs for mounted HABS runs (`E22-B`/`E25-B` stay `NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`), and explicitly discloses the Nov 30 deadline permission gate. |
| **Visuals & Formatting** | Generated reproducible `matplotlib`/`reportlab`/OpenXML `.pptx` pipelines and offline HTML demos bound to `RESULTS.json`. | Initial automated chart labels overlapped until caught and corrected via visual PNG inspection (`read_file`). |

---

## 3. Authorship & Git Integrity

- **Zero Falsified Authorship:** Every git commit uses clean descriptive messages with zero `Co-Authored-By` AI trailers and zero fabricated human claims.
- **Zero Unauthorized Dispatch:** `dispatch_authorized = false` on candidate branch; no remote `git push` or `habs submit` executed.
