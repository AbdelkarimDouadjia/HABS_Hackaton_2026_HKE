# E24C against the official judging criteria

**Source:** `docs/Hackathon_Guidelines.pdf`, "Selecting the winner", read via pdftotext this session. No jury score is
implied.

| Criterion (weight) | What judges look for (organizer text, paraphrased) | E24C evidence | Honest gap |
|---|---|---|---|
| Research question and scope (15%) | A focused question that fits data and time | One question: does individual stimulus *ordering* survive response-scale heterogeneity? Theme-level only, because 3 videos per theme and too few repeated cells make anything finer unidentifiable | Only arousal ratings were tested; physiology (Part M) is not run |
| Method and evidence (35%) | Appropriate comparisons and baselines; conclusions supported | Scale-invariance theorem (P1–P2) and the DD scale counterexample (P4), validated by adversarial Simulations A–E. Protocol pushed 11 s before the run (GitHub server push log). Baseline hierarchy B0 → REF. Time-matched LAG and history-matched donor controls. Information boundary tested on synthetic data (identical features within 1e-12) and confirmed by audit inspection. Crossed participant × video CIs plus a fold-seed sensitivity | Exposed population (explanatory). CIs are conditional on fitted predictions |
| Insight and learning (25%) | A useful finding or limitation others can learn from | (1) Personal-slope predictors with no stimulus-specific personal information reach 45–61% of our own E23C taste DD gain (point ratios). (2) Personal slope improves ordering *confidence* (log loss +0.0128), a departure from H0 in consistency; its accuracy change is ~0 by construction. (3) The scale-free individual-ordering residue is +0.7 points, below the margin. (4) Team 32's deviation target is not scale-invariant (mathematical, from their verified source) | The size of the residue relative to 1 point is unresolved |
| Reproducibility and communication (25%) | Enough code and documentation to reproduce; clear explanation | One module (`e24c_ordinal.py`), one runner, one figure script; the result JSON with hashes; 14 E24C tests; the exact reproduction command (`REPRODUCTION.md`) | The mounted part needs an organizer job; labels data are restricted |
