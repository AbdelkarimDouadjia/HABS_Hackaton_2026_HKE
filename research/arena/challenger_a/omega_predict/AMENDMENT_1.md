# OMEGA-P1 Amendment 1 (2026-12-06, written while Phase A was running, before any Phase A or Phase B number was seen)

Source: independent pre-outcome design audit (read-only `habs-evidence-auditor`, which did not see results).
`FREEZE_OMEGA_P1.md` and `joint_eb.py` are unchanged. Phase A ran on the committed code (commit `5277973`; its code
hashes were recorded at start).

## Phase B changes (`run_omega.py` only)

1. **Labels only where GO passed (audit MAJOR 1).**
   - A candidate gets a Phase B label only for a regime in which it passed the Phase A GO rule. This matches FREEZE §8.
   - For the masked-modality regime, the label uses the four-modality mean relative gain over masked M18.
   - Its 95% interval is a participant-cluster bootstrap that recomputes the four per-modality relative gains in each
     draw and averages them (2,000 draws, seed 20261206).
   - `dev_gain_meaningful` requires a mean gain ≥ 1.0% and a lower bound > 0.
   - `dev_gain_excluded` requires an upper bound < 1.0%.
2. **Code-integrity check (audit MINOR).** Phase B refuses to run if `joint_eb.py` or `FREEZE_OMEGA_P1.md` differ from
   the hashes recorded at Phase A. Phase B also records the query-key SHA-256 of the held queries.

## Disclosures added to the reading of Phase A (no code change; Phase A cannot be re-run)

- **H_video and ORACLE_VIDEO_CONST are biased toward 0 or negative (audit MAJOR 2).**
  - The video effect for inner fold i comes from the other folds' residuals, whose baselines were fitted with fold i
    included. Each video median therefore carries a negative copy of fold i's own mean.
  - These quantities **cannot** support "stimulus information is not a lever". They are reported as a lower bound
    only.
- **Phase A Σ leakage (audit MINOR).** The other folds' residuals depend on baselines that saw fold i. J0 and J1 share
  this, so it does not favour J1 over J0. Phase B Σ is clean.
- **Phase B scale (audit MINOR).** Σ comes from inner-fit residuals and is applied to residuals from
  `Population(train)`. This makes J0, J1 and J1R slightly conservative.
- **Sparse-coordinate Sw (audit MINOR).** A coordinate with no within-session degrees of freedom keeps only the ridge
  variance. Its few support values are then trusted almost fully, which favours M18 over J0 and J1 on that coordinate.
- **Permuted-Σ_b control (audit MINOR).** The permutation acts on Sb only. The Sw off-diagonals stay, so a residual
  cross-modal channel survives the control.
