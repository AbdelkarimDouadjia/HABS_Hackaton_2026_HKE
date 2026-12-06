"""E30C: perturbation and arm invariants, end-to-end fixture run, strict scorer (FREEZE_E30C.md)."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from physiotrust import campaign_e30c as C30
from physiotrust import e30c_reference as R
from physiotrust import reference_stability as RS
from physiotrust.method import robust_rest_eb as rr
from physiotrust.synthetic_raw import write_release
from physiotrust.verify import score_e30c as S30


class Perturbations(unittest.TestCase):
    def setUp(self):
        self.V = np.array([[np.nan, 0.2, 1.0], [0.5, -0.1, np.nan], [0.1, 0.3, 0.4]])

    def test_clean_is_copy(self):
        W = R.perturb(self.V, "CLEAN")
        np.testing.assert_array_equal(np.isnan(W), np.isnan(self.V))
        W[2, 0] = 9
        self.assertEqual(self.V[2, 0], 0.1)

    def test_spike_hits_earliest_observed_clip_per_coordinate(self):
        W = R.perturb(self.V, "SPIKE_POS")
        D = np.nan_to_num(W - self.V)
        self.assertEqual(D[1, 0], R.SPIKE)    # coordinate 0: clip 0 unobserved -> clip 1
        self.assertEqual(D[0, 1], R.SPIKE)
        self.assertEqual(D[0, 2], R.SPIKE)
        self.assertEqual(np.count_nonzero(D), 3)
        self.assertEqual(np.nan_to_num(R.perturb(self.V, "SPIKE_NEG") - self.V)[0, 1], -R.SPIKE)

    def test_shift_and_scale_keep_missingness(self):
        for k in ("SHIFT_POS", "SHIFT_NEG", "SCALE3"):
            np.testing.assert_array_equal(np.isnan(R.perturb(self.V, k)), np.isnan(self.V))
        np.testing.assert_allclose(R.perturb(self.V, "SCALE3"), self.V * 3)

    def test_unknown_perturbation(self):
        with self.assertRaises(ValueError):
            R.perturb(self.V, "OTHER")


class Arms(unittest.TestCase):
    def test_personal_matches_operational_rule(self):
        rng = np.random.default_rng(0)
        for kind in ("normal", "huber", "laplace", "zero"):
            v, pr, lam = rng.normal(size=5), float(rng.normal()), 3.0
            est, _, _ = R.coordinate_arms(v, pr, (kind, lam if kind != "zero" else np.inf), tau=np.inf)
            self.assertAlmostEqual(est["PERSONAL"], rr._eval_eb_1d(v, pr, kind, lam if kind != "zero" else np.inf))

    def test_gate_unflagged_equals_personal(self):
        v = np.array([0.1, 0.2, 0.0, 0.15, 0.05])
        est, w, fl = R.coordinate_arms(v, 0.0, ("normal", 5.0), tau=10.0)
        self.assertFalse(fl)
        self.assertEqual(est["GATE_TRIM"], est["PERSONAL"])
        self.assertEqual(est["GATE_SHRINK"], est["PERSONAL"])
        self.assertAlmostEqual(w, RS.envelope(v, 1).width)

    def test_gate_flagged_uses_trim_and_closest(self):
        v = np.array([0.1, 0.2, 0.0, 0.15, 4.05])
        est, _, fl = R.coordinate_arms(v, 0.0, ("normal", 5.0), tau=0.05)
        self.assertTrue(fl)
        self.assertEqual(est["GATE_TRIM"], est["TRIM1"])
        env = RS.envelope(v, 1)
        self.assertAlmostEqual(est["GATE_SHRINK"], float(np.clip(0.0, env.lower, env.upper)))
        self.assertLess(abs(est["TRIM1"]), abs(est["PERSONAL"]))     # the spike is removed

    def test_zero_rule_never_flags(self):
        est, w, fl = R.coordinate_arms(np.array([9.0, -9.0]), 0.3, ("zero", np.inf), tau=0.0)
        self.assertFalse(fl)
        self.assertEqual(w, 0.0)
        self.assertTrue(all(v == 0.3 for k, v in est.items() if k != "MEDIAN" and k != "TRIM1"))

    def test_empty_support(self):
        est, w, fl = R.coordinate_arms(np.array([np.nan]), 0.4, ("normal", 5.0), tau=0.0)
        self.assertEqual((w, fl), (0.0, False))
        self.assertTrue(all(v == 0.4 for v in est.values()))


class Pin(unittest.TestCase):
    def test_scorer_pin_equals_freeze_lf_hash(self):
        import hashlib
        b = (Path(C30.__file__).parent / "FREEZE_E30C.md").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(b).hexdigest(), S30.PINNED_PROTOCOL_LF_SHA256)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=60, seed=42)
        cls.out = root / "out"
        cls.receipt = C30.run(root / "release", cls.out, mounted=False, workers=2)
        cls.pin = cls.receipt["protocol_lf_sha256"]
        cls.man = {"files": cls.receipt["code_files"], "sha256": cls.receipt["code_sha256"]}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _score(self, bundle):
        return S30.score(bundle, allow_fixture=True, expected_manifest=self.man, pinned_protocol=self.pin)

    def test_completes_with_aggregates_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("job_status"))
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        a = r["E30C"]["analysis"]
        self.assertLessEqual(a["meta"]["personal_parity_max_abs"], 1e-9)
        text = (self.out / C30.REPORT).read_text(encoding="utf-8")
        self.assertNotIn("participant_id", text)
        self.assertNotIn("P9001", text)

    def test_scores_cleanly_and_refuses_fixture_by_default(self):
        s = self._score(self.out)
        self.assertEqual(s["status"], "scored", s["problems"])
        self.assertIn("code_binding_unavailable", S30.score(self.out, allow_fixture=True)["problems"])
        self.assertIn("mode_not_scorable", S30.score(self.out, pinned_protocol=self.pin)["problems"])

    def _tampered(self, mutate):
        d = Path(self.tmp.name) / f"t{np.random.default_rng().integers(10**9)}"
        shutil.copytree(self.out, d)
        r = json.loads((d / C30.REPORT).read_text(encoding="utf-8"))
        mutate(r)
        (d / C30.REPORT).write_text(json.dumps(r), encoding="utf-8")
        C30._seal(d)
        return self._score(d)

    def test_fabricated_label_detected(self):
        def m(r):
            r["E30C"]["decisions"]["label"] = "gate_reduces_spike_harm" if r["E30C"]["decisions"]["label"] != \
                "gate_reduces_spike_harm" else "gate_spike_gain_excluded"
        self.assertIn("stored_label_differs_from_rederived", self._tampered(m)["problems"])

    def test_contrast_not_mae_difference_detected(self):
        def m(r):
            r["E30C"]["analysis"]["contrasts"]["CLEAN_POP_minus_PERSONAL"]["mean"] += 0.01
        self.assertIn("contrast_not_mae_difference:CLEAN_POP_minus_PERSONAL", self._tampered(m)["problems"])

    def test_frozen_constant_change_detected(self):
        def m(r):
            r["E30C"]["analysis"]["frozen"]["spike"] = 2.0
        self.assertIn("frozen_constants_differ", self._tampered(m)["problems"])

    def test_bundle_hash_mismatch_detected(self):
        d = Path(self.tmp.name) / "hash"
        shutil.copytree(self.out, d)
        with (d / C30.COVERAGE).open("a", encoding="utf-8") as h:
            h.write(" ")
        self.assertIn(f"artifact_hash_mismatch:{C30.COVERAGE}", self._score(d)["problems"])


if __name__ == "__main__":
    unittest.main()
