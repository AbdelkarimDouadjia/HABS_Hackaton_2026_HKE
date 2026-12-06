# AI Provenance & Authorship Note — PhysioTrust Neon (CHALLENGER_B)

This note accurately documents how AI coding and research assistants were used alongside human-designed protocols, deterministic verification suites, and external ground-truth checks during the Neon (`CHALLENGER_B`) sprint, in accordance with `Hackathon_Guidelines.pdf` (Page 4: *"In which cases did AI tools help you and in which cases could you not rely on it?"*).

---

## 1. Accurate Division of Contributions

- **Human / Competition Framework & Mounted Anchors:**
  - Defined the HABS dataset schema, privacy boundaries (`non-C1`, hard eye-stream exclusion via `raw/guard.py`), and organizer mount runner (`E19` workflow `47458157945`, `E20` workflow `47460183328`).
  - Established the judging criteria (`Hackathon_Guidelines.pdf` 15/35/25/25 weights + Kickoff 6 criteria), pitch format (`10 min + 5 min Q&A`), and negative-result disclosure policy.
- **Neon Multi-Agent Engineering & Audit Workflow (`research/arena-neon-20261205`):**
  - **Protocol Implementation & Code Generation:** AI engineering agents implemented frozen specs (`FREEZE_E22B.md`, `FREEZE_E23B.md`, `FREEZE_E24B.md`), campaign runners (`campaign_e22b.py`, `campaign_e23b.py`, `campaign_e24b.py`), fail-closed scorers (`score_e22b.py`, `score_e23b.py`, `score_e24b.py`), the 8-state evidence engine (`evidence_engine_neon.py`), and the release artifact pipeline (`release_neon/`).
  - **Literature & Public Repo Verification:** AI literature scouts verified 11 prior-art citations (`doi`/`arXiv`/PMLR), live `git ls-remote` commits on Dec 6 (`T19`, `T36`, `T24`, `T11`, `T13`), and organizer seminar/confound records (Guarino, Gerster et al.), explicitly flagging TLS-blocked endpoints (`habs.ai`, `insights.habs.ai`) and unlocated repos (`Team 04 = NOT_LOCATED`) without inventing data.
  - **Independent Adversarial Verification:** An isolated read-only verifier agent audited `process.py` immutability (`99297dc0`), P0 `6.1`–`6.7` witnesses, `score_e24b` refusal matrices, `GIT_INDEX_FILE` overlay+rollback on `origin/main` (`327ff800`), and regex leak checks.

---

## 2. Where AI Tools Helped vs. Where AI Tools Failed / Could Not Be Relied On

| Aspect | Where AI Helped | Where AI Failed or Required Fail-Closed Guards |
|---|---|---|
| **Mathematical & Statistical Rigor** | Rapidly proved `min(k, F)/(m + 1)` saturation bounds, exact LTT binomial power thresholds (`22/29/36`), and executed 9-regime neutral benchmarks. | AI initially failed to catch subtle statistical leaks in `E23-B` (P0 `6.1` `err` vs `half*units` mismatch, P0 `6.4` outcome-mask peeking, P0 `6.5` stripping `+inf` in inner-FIT CV, and P0 `6.3` trusting precomputed flags). Only deterministic executable witnesses exposed and fixed all 7 defects in `E24-B`. |
| **Empirical Claims & Provenance** | Enforced strict schema parity and SHA-256 manifest verification across `RESULTS.json`, `CANDIDATE_MANIFEST.json`, and `DISPATCH_MANIFEST.json`. | AI must never be trusted to estimate mounted HABS scores from local synthetic BDFs; every deliverable explicitly separates `Mounted E19/E20` from `Local 60+6 BDF` and marks `E22-B`/`E24-B` as `NOT_RUN_PENDING_DESIGNATED_DISPATCH_OWNER`. |
| **Visuals & Formatting** | Generated reproducible `matplotlib`/`reportlab`/OpenXML `.pptx` pipelines and offline HTML demos bound directly to `RESULTS.json`. | Automated layouts produced initial label overlaps and missing Unicode font glyphs (`ceil`, `Q.E.D.`) that required visual PNG inspection (`read_file` on rendered previews) to detect and repair. |

---

## 3. Authorship Integrity

- **Zero Falsified Authorship or Hidden AI Contributions:** All repository commits use clean project commit messages with zero fabricated human co-authors and zero undisclosed synthetic claims.
- **No Unverified Mounted Execution:** No AI tool was permitted to trigger or claim mounted HABS runner execution (`dispatch_authorized = false` in candidate branch; reserved strictly for the designated dispatch owner).
