"""E32A engine tests (synthetic only).

    python -B -m unittest research/arena/challenger_a/leviathan/e32a/test_e32a.py
"""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e32a_pooling as E  # noqa: E402

HET = (1.0, 0.5, 0.0, 0.3)
_CACHE: dict = {}


def ts(sig=HET, seed=11, sessions=14):
    key = (sig, seed, sessions)
    if key not in _CACHE:
        _CACHE[key] = E.synthetic_training(seed=seed, sessions=sessions, signal=sig)
    return _CACHE[key]


class Engine(unittest.TestCase):
    def test_signed_family_keeps_directions_separate(self):
        self.assertIn("SHIFT_POS", E.SIGNED)
        self.assertIn("SHIFT_NEG", E.SIGNED)
        self.assertIn("SLOT_SPIKE_POS", E.SIGNED)
        self.assertNotIn("SHIFT", E.SIGNED)

    def test_shrink_lp_is_at_least_as_good_as_the_grid(self):
        t = ts()
        ref, cap = E.references(t)
        sol = E.solve_lp(t, "shrink")
        grid = min(E.objective(t, np.full(4, g), None, 0.0, np.inf, ref) for g in E.LAM_GRID
                   if E.risk(t, "CLEAN", np.full(4, g)) <= cap + 1e-12)
        self.assertLessEqual(sol["lp_value"], grid + 1e-9)
        self.assertAlmostEqual(sol["lp_value"], E.objective(t, sol["lam"], None, 0.0, np.inf, ref), places=7)
        self.assertLessEqual(sol["training_clean"], cap + 1e-9)

    def test_nesting_mod_le_pp_le_shrink(self):
        t = ts()
        ref, _ = E.references(t)
        mr = {m: E.solve_lp(t, m, 0.01)["training_max_regret"] for m in ("shrink", "pp", "mod")}
        self.assertLessEqual(mr["mod"], mr["pp"] + 1e-7)
        self.assertLessEqual(mr["pp"], mr["shrink"] + 0.01 * 4 + 1e-7)    # pp pays at most tau * sum|delta|

    def test_large_tau_collapses_to_global(self):
        sol = E.solve_lp(ts(), "pp", 1e3)
        self.assertTrue(sol["collapsed_to_global"])
        self.assertEqual(sol["effective_parameters"], 1)
        self.assertAlmostEqual(sol["training_max_regret"], E.solve_lp(ts(), "shrink")["training_max_regret"], places=6)

    def test_heterogeneous_truth_is_recovered_in_order(self):
        lam = E.solve_lp(ts(sessions=40, seed=3), "mod")["lam"]
        eeg, eda = lam[E.MODS.index("EEG")], lam[E.MODS.index("EDA")]
        self.assertGreater(eeg, eda + 0.2)

    def test_clip_with_infinite_radius_matches_shrink_grid(self):
        t = ts()
        ref, cap = E.references(t)
        c = E.solve_clip(t)
        self.assertIn(c["radius"], E.CLIP_RADII)
        best_inf = min(E.objective(t, np.full(4, g), None, 0.0, np.inf, ref) for g in E.LAM_GRID
                       if E.risk(t, "CLEAN", np.full(4, g)) <= cap + 1e-12)
        self.assertLessEqual(c["objective"], best_inf + 1e-12)

    def test_fit_fold_reads_training_only(self):
        self.assertEqual(list(inspect.signature(E.fit_fold).parameters), ["ts", "seed"])
        f = E.fit_fold(ts())
        self.assertEqual(set(f), {"SHRINK_T", "MOD_T", "PP_T", "CLIP_T", "PPC_T", "training_sessions"})
        pp = f["PP_T"]
        self.assertEqual(pp["effective_parameters"],
                         1 + int(np.sum(np.abs(np.asarray(pp["lam"]) - pp["lam_g"]) > E.ACTIVE)))
        self.assertEqual(pp["collapsed_to_global"], pp["effective_parameters"] == 1)

    def test_ppc_infinite_tau_is_clip_and_finite_tau_never_worse(self):
        t = ts()
        clip = E.solve_clip(t)
        inf = E.solve_ppc(t, np.inf, clip)
        self.assertEqual(inf["lam"], clip["lam"])
        self.assertTrue(inf["collapsed_to_global"])
        self.assertAlmostEqual(inf["objective"], clip["objective"], places=12)
        fin = E.solve_ppc(t, 0.005, clip)
        self.assertLessEqual(fin["objective"], clip["objective"] + 1e-12)
        self.assertLessEqual(fin["training_clean"], fin["training_clean_cap"] + 1e-12)

    def test_ppc_correction_respects_the_uniform_radius(self):
        t = ts()
        sol = E.solve_ppc(t, 0.005)
        c, b, th, mod = t.stacked("SCALE3")
        d = E.predict(th, mod, np.asarray(sol["lam"]), sol["radius"]) - th[0]
        self.assertLessEqual(float(np.max(np.abs(d))), sol["radius"] + 1e-12)

    def test_fit_is_deterministic(self):
        a, b = E.fit_fold(ts()), E.fit_fold(ts())
        np.testing.assert_array_equal(a["PP_T"]["lam"], b["PP_T"]["lam"])
        np.testing.assert_array_equal(a["PPC_T"]["lam"], b["PPC_T"]["lam"])
        self.assertEqual(a["PP_T"]["tau"], b["PP_T"]["tau"])

    def test_too_few_sessions_fails_closed(self):
        with self.assertRaises(RuntimeError):
            E.fit_fold(E.synthetic_training(seed=1, sessions=3))

    def test_acquisition_budget_masks_later_slots(self):
        t1 = E.synthetic_training(seed=5, sessions=6, k=1)
        c, b, th, mod = t1.stacked("CLEAN")
        self.assertEqual(th.shape[0], 3)
        self.assertTrue(np.all(np.isfinite(th)))


if __name__ == "__main__":
    unittest.main()
