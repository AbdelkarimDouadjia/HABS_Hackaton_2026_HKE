"""Deterministic tests for E29C (synthetic reference-integrity witnesses)."""
import json
import unittest
from pathlib import Path

import numpy as np

import e29c_witness as W

HERE = Path(__file__).resolve().parent


class TestEstimatorsAreTheImplementedOnes(unittest.TestCase):
    def test_personal_is_sum_over_n_plus_5(self):
        rng = np.random.default_rng(1)
        r = rng.normal(size=(7, W.J))
        np.testing.assert_allclose(W.personal(r), r.sum(axis=0) / (7 + 5.0), rtol=0, atol=1e-12)

    def test_zero_support_is_global(self):
        self.assertTrue(np.array_equal(W.personal(np.zeros((0, W.J))), np.zeros(W.J)))

    def test_available_case_is_channel_local_complete_case_is_not(self):
        rng = np.random.default_rng(2)
        r = rng.normal(size=(6, W.J))
        rn = r.copy()
        rn[:3, 0] = np.nan
        a, c = W.personal(rn, True), W.personal(rn, False)
        np.testing.assert_array_equal(a[1:], W.personal(r, True)[1:])          # other channels untouched
        np.testing.assert_allclose(c[1:], r[3:, 1:].sum(axis=0) / (3 + 5.0))   # rows dropped on every channel

    def test_robust_is_laplace_eb(self):
        r = np.array([[0.0] * W.J, [1.0] * W.J, [10.0] * W.J])
        th = W.robust(r)
        self.assertTrue(np.all(th < 1.0) and np.all(th >= 0.0))  # median-type: the outlier 10 does not drag it

    def test_gate_rules(self):
        self.assertFalse(W.gate_open(np.array([[0.1], [0.2]]))[0])           # n < N_MIN
        rng = np.random.default_rng(3)
        clean = rng.normal(size=(200, 1))
        self.assertTrue(W.gate_open(clean)[0])
        self.assertFalse(W.gate_open(3.0 * clean)[0])                          # MAD above 2 x sigma_pop
        spiky = clean.copy()
        spiky[:20] += 8.0
        self.assertFalse(W.gate_open(spiky)[0])                                # SD/MAD tail check


class TestDeterministicCampaign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = W.run()
        cls.stored = json.loads((HERE / "E29C_RESULTS.json").read_text(encoding="utf-8"))

    def test_freeze_hash_recorded(self):
        self.assertEqual(self.out["frozen_sha256"], W.freeze_sha256())
        self.assertEqual(self.stored["frozen_sha256"], W.freeze_sha256())

    def test_rerun_reproduces_stored_results(self):
        """Labels and structure exactly; floats to 1e-9 (BLAS/thread builds differ in the last bits)."""
        def same(a, b, path="$"):
            if isinstance(a, dict):
                self.assertEqual(set(a), set(b), path)
                for k in a:
                    same(a[k], b[k], f"{path}.{k}")
            elif isinstance(a, list):
                self.assertEqual(len(a), len(b), path)
                for i, (x, y) in enumerate(zip(a, b)):
                    same(x, y, f"{path}[{i}]")
            elif isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
                self.assertTrue(abs(a - b) <= 1e-9 * max(1.0, abs(b)), f"{path}: {a} vs {b}")
            else:
                self.assertEqual(a, b, path)
        same(json.loads(json.dumps(self.out, sort_keys=True)), self.stored)

    def test_evidence_class_synthetic(self):
        self.assertEqual(self.out["evidence_class"], "synthetic")

    def test_locality_and_zero_support(self):
        loc = self.out["locality"]
        self.assertTrue(loc["W4_CHANNEL_LOCAL:PERSONAL:coords1_9_bit_identical_to_W0"])
        self.assertTrue(loc["W4b_CHANNEL_LOCAL_MISSING:PERSONAL:coords1_9_bit_identical_to_W0"])
        self.assertFalse(loc["W4b_CHANNEL_LOCAL_MISSING:PERSONAL_CC:coords1_9_bit_identical_to_W0"])
        self.assertTrue(loc["W6_n0_personal_equals_global_exactly"])

    def test_shrinkage_never_harmful_under_low_support(self):
        for n in (0, 1, 2):
            self.assertNotEqual(self.out["labels"][f"W6_SUPPORT:n{n}"]["PERSONAL"], "harmful")


if __name__ == "__main__":
    unittest.main()
