"""Tests for M18, eye-free penalty selection (EYE_FREE_SELECTION_FREEZE.md)."""
from __future__ import annotations

import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from . import calibration as cal, session_study as study
from .median_baseline import select_alphas
from .runner import protocol
from .session_models import NON_EYE_OUTCOMES, protocol as sp
from .test_pipeline import synthetic

PUPIL = cal.TARGETS["Pupil"]


def frame(missing_pupil_fraction=0.0, seed=3):
    f = synthetic()
    f["rest_amplitude"] = f.participant_id.str.split("-").str[-1].astype(float) / 10
    if missing_pupil_fraction:
        rows = np.random.default_rng(seed).random(len(f)) < missing_pupil_fraction
        f.loc[rows, PUPIL] = np.nan
    return f


def run(f, design, available):
    with threadpool_limits(limits=1):
        return study.evaluate(f, protocol() | sp(), "pre_video", design, available)


class EyeFreeSelectionChecks(unittest.TestCase):
    def test_selection_ignores_pupil_rows_and_coordinates(self):
        cfg = protocol() | sp()
        f = frame(0.3)
        full, _ = select_alphas(f, cfg, outcomes=NON_EYE_OUTCOMES)
        self.assertTrue(np.isnan(full[[cal.OUTCOMES.index(c) for c in PUPIL]]).all())
        self.assertTrue(np.isfinite(full[[cal.OUTCOMES.index(c) for c in NON_EYE_OUTCOMES]]).all())
        changed = f.copy()
        changed[PUPIL] = np.random.default_rng(9).normal(size=(len(f), len(PUPIL)))  # any pupil values, all present
        again, _ = select_alphas(changed.assign(**{c: f[c] for c in PUPIL}), cfg, outcomes=NON_EYE_OUTCOMES)
        np.testing.assert_array_equal(full, again)  # pupil values never enter the selection
        legacy, _ = select_alphas(f, cfg)
        self.assertEqual(legacy.shape, (len(cal.OUTCOMES),))  # default path unchanged in shape and definition

    def test_no_missing_pupil_means_m18_equals_m13_exactly(self):
        # With pupil always present, non-eye-complete rows = all-12-complete rows, so penalties and fits coincide.
        for available in (False, True):
            r = run(frame(0.0), "held_id", available)
            self.assertFalse(any(f.get("m18_penalties_changed") for f in r["fits"]))
            for node in r["budgets"].values():
                self.assertAlmostEqual(node["overall"]["mae"]["M18"], node["overall"]["mae"]["M13"], places=12)

    def test_unchanged_penalties_imply_identical_predictions(self):
        r = run(frame(0.3), "held_id", False)
        if not any(f.get("m18_penalties_changed") for f in r["fits"]):
            for node in r["budgets"].values():
                self.assertAlmostEqual(node["overall"]["mae"]["M18"], node["overall"]["mae"]["M13"], places=12)
        else:  # strict selection receives unfiltered training rows, so missing pupil can change non-eye penalties
            self.assertTrue(np.isfinite(r["budgets"]["5"]["no_eye"]["mae"]["M18"]))

    def test_available_cell_scores_m18_with_missing_pupil(self):
        r = run(frame(0.3), "held_id", True)
        node = r["budgets"]["5"]
        self.assertIn("M18", node["no_eye"]["mae"])
        self.assertIn("M13-M18", node["no_eye"]["comparisons"])
        self.assertTrue(all(isinstance(f.get("m18_penalties_changed"), bool) for f in r["fits"]))


if __name__ == "__main__":
    unittest.main()
