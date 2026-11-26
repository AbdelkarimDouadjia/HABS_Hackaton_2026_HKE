"""Synthetic algebraic verification of the historical C1 overall-vs-within-video B-D identity.

Section 25 audit: in `docs/physiology/VERIFIED_AGGREGATE_RECEIPT.json`, the archived paired B-D contrast (Full minus
Adaptive) is identical to floating-point rounding between `overall` (GROUPS) and `within_video` (CHANGES), while the
absolute MAEs and A-B / A-D contrasts differ.

Algebraic explanation verified here on synthetic trials only (no protected C1 outcomes accessed):
- Frozen C1 weights are EEG=1.0, ECG=1.0, Respiration=1.0, EDA=0.2911728296908761, Pupil=0.0359017766224475.
- Because w=1.0 for EEG, ECG, and Respiration, Adaptive (D) equals Full (B) identically on every coordinate in those
  three modalities, so their contribution to B - D is identically zero in both GROUPS and CHANGES.
- For the only two modalities with w < 1.0 (EDA and Pupil), GROUPS[m] == CHANGES[m] (both modalities consist solely of
  within-video change features).
- Because `id_scores` averages within each modality and then equally across all 5 modalities (factor 1/5),
  `id_scores(trials, GROUPS)["B"] - id_scores(trials, GROUPS)["D"]` equals
  `id_scores(trials, CHANGES)["B"] - id_scores(trials, CHANGES)["D"]` identically for every participant and trial.
- Perturbing any weight among {EEG, ECG, Respiration} away from 1.0 immediately breaks the identity.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.physiology import model as M

REPO = Path(__file__).resolve().parents[2]


def _synthetic_trial_errors(weights: dict, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_ids, n_videos = 24, 12
    rows = []
    for i in range(n_ids):
        for v in range(n_videos):
            rows.append({"participant_id": f"SYN{i:03d}", "canonical_video": f"vid_{v:02d}"})
    df = pd.DataFrame(rows)
    res = rng.normal(0.0, 1.2, (len(df), len(M.FEATURES)))
    cor = rng.normal(0.0, 0.5, (len(df), len(M.FEATURES)))
    vals = M.compare_errors(res, cor, weights)
    cols = [f"{a}_{c}" for a in M.ARMS for c in M.FEATURES]
    return pd.concat([df, pd.DataFrame(vals, columns=cols)], axis=1)


class HistoricalC1AlgebraicIdentity(unittest.TestCase):
    def test_frozen_c1_weights_make_overall_and_within_video_BD_algebraically_identical(self):
        frozen = json.loads((REPO / "research/physiology/frozen.json").read_text(encoding="utf-8"))
        weights = frozen["weights"]
        self.assertEqual((weights["EEG"], weights["ECG"], weights["Respiration"]), (1.0, 1.0, 1.0))
        self.assertEqual(M.GROUPS["EDA"], M.CHANGES["EDA"])
        self.assertEqual(M.GROUPS["Pupil"], M.CHANGES["Pupil"])

        trials = _synthetic_trial_errors(weights)
        overall = M.id_scores(trials, M.GROUPS)
        within = M.id_scores(trials, M.CHANGES)

        # Absolute MAEs and A-B / A-D contrasts genuinely differ across the two outcome sets
        self.assertGreater(abs(float(overall["B"].mean() - within["B"].mean())), 1e-3)
        self.assertGreater(abs(float((overall["A"] - overall["B"]).mean() - (within["A"] - within["B"]).mean())), 1e-3)
        # B - D is algebraically identical per participant (up to floating-point rounding)
        np.testing.assert_allclose((overall["B"] - overall["D"]).to_numpy(),
                                   (within["B"] - within["D"]).to_numpy(), atol=1e-14, rtol=0)
        p_over = M.paired(overall["B"] - overall["D"])
        p_with = M.paired(within["B"] - within["D"])
        self.assertAlmostEqual(p_over["gain"], p_with["gain"], places=14)
        np.testing.assert_allclose(p_over["ci95"], p_with["ci95"], atol=1e-14, rtol=0)

    def test_perturbing_eeg_weight_breaks_the_identity(self):
        frozen = json.loads((REPO / "research/physiology/frozen.json").read_text(encoding="utf-8"))
        perturbed = dict(frozen["weights"], EEG=0.5)
        trials = _synthetic_trial_errors(perturbed)
        overall = M.id_scores(trials, M.GROUPS)
        within = M.id_scores(trials, M.CHANGES)
        diff = np.max(np.abs((overall["B"] - overall["D"]).to_numpy() - (within["B"] - within["D"]).to_numpy()))
        self.assertGreater(float(diff), 1e-3)

    def test_archived_receipt_exhibits_exact_identity(self):
        receipt = json.loads((REPO / "docs/physiology/VERIFIED_AGGREGATE_RECEIPT.json").read_text(encoding="utf-8"))
        o = receipt["results"]["overall"]["paired"]["B-D"]
        w = receipt["results"]["within_video"]["paired"]["B-D"]
        self.assertAlmostEqual(o["gain"], w["gain"], places=14)
        np.testing.assert_allclose(o["ci95"], w["ci95"], atol=1e-13, rtol=0)
        self.assertEqual((o["improved"], o["worsened"], o["tied"]), (w["improved"], w["worsened"], w["tied"]))


if __name__ == "__main__":
    unittest.main()
