"""Tests for the E28C closure: regret identities on the receipt and the referee witnesses.

Run from the worktree root:
    python -B -m unittest research/arena/challenger_a/e28c_closure/test_e28c_closure.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_witnesses as AW          # noqa: E402
import regret_decomposition as RD     # noqa: E402

RECEIPT = json.loads(RD.RECEIPT.read_text(encoding="utf-8"))


class RegretDecomposition(unittest.TestCase):
    def setUp(self):
        self.r = RD.decompose(RECEIPT)

    def test_contract_values_match_receipt(self):
        self.assertAlmostEqual(self.r["V_oracle"], self.r["receipt_contract"]["V_oracle"], places=15)
        self.assertAlmostEqual(self.r["V_policy"], self.r["receipt_contract"]["V_policy"], places=15)

    def test_mission_reference_numbers(self):
        self.assertAlmostEqual(self.r["regret"], 0.0084, places=4)
        self.assertAlmostEqual(self.r["regret_compatible_with_margin"], 0.0029, places=4)
        self.assertAlmostEqual(self.r["required_share_of_oracle"], 0.6336, places=4)
        self.assertAlmostEqual(self.r["required_regret_reduction"], 0.6544, places=4)

    def test_flip_mass_identified_zero(self):
        self.assertLess(abs(self.r["population_case_masses"]["flip_mass_identity_residual"]), 1e-12)

    def test_case_table_reproduces_oracle(self):
        self.assertAlmostEqual(self.r["population_case_masses"]["oracle_value_from_masses"], self.r["V_oracle"], places=14)

    def test_case_masses_sum_to_differing_share(self):
        M = self.r["population_case_masses"]
        ds = RECEIPT["E28C"]["analysis"]["populations"]["full"]["use_accounting"]["differing_share"]
        self.assertAlmostEqual(M["helpful_mass_total"] + M["harmful_mass_total"], ds, places=14)

    def test_terms_add_to_regret_at_both_ends(self):
        S = self.r["value_use_split"]
        for end in ("at_lo", "at_hi"):
            e = S[end]
            missed = self.r["V_oracle"] - e["E_AGplus"]
            self.assertAlmostEqual(missed + e["E_AGminus"], self.r["regret"], places=14)
            self.assertAlmostEqual(e["E_AG"], S["V_policy_receipt"], places=14)
            for k in "abcd":
                self.assertGreaterEqual(e[k], -1e-15)

    def test_identity_check(self):
        self.assertLess(abs(self.r["value_use_split"]["identity_check_d_minus_a"]), 1e-12)

    def test_regret_identity_on_random_data(self):
        rng = np.random.default_rng(1)
        g = rng.choice([-0.65, -0.35, 0.0, 0.35, 0.65], 500)
        a = rng.random(500) < 0.4
        w = rng.random(500)
        w /= w.sum()
        lhs = np.sum(w * np.maximum(g, 0)) - np.sum(w * a * g)
        rhs = np.sum(w * (1 - a) * np.maximum(g, 0)) + np.sum(w * a * np.maximum(-g, 0))
        self.assertAlmostEqual(lhs, rhs, places=15)


class Witnesses(unittest.TestCase):
    def test_a_budget(self):
        r = AW.witness_a_budget()
        self.assertEqual(r["count_rate_value"], r["count_rate_uncertainty"])
        self.assertAlmostEqual(r["weighted_rate_value"], 1 / 18, places=12)
        self.assertAlmostEqual(r["weighted_rate_uncertainty"], 0.5, places=12)

    def test_a_receipt_gap(self):
        r = AW.receipt_budget_gap(RECEIPT)
        self.assertAlmostEqual(r["use_gap_points"], 1.21, places=2)
        self.assertLess(r["max_loss_shift_uncertainty_use_from_gap"], 0.0003)

    def test_b_subset_weights_flip_the_decision(self):
        r = AW.witness_b_subset_weights()
        self.assertTrue(r["subset_policy_uses_P"])
        self.assertFalse(r["operational_policy_uses_P"])
        self.assertLess(r["population_value_of_using_P_in_cell"], 0)

    def test_c_units(self):
        r = AW.witness_c_units(RECEIPT)
        self.assertGreater(r["pair_ends_per_row_lower_bound"], 27)

    def test_d_key_parity(self):
        r = AW.witness_d_key_parity()
        self.assertTrue(r["aggregates_equal"])
        self.assertNotEqual(r["digest_1"], r["digest_2"])

    def test_digest_order_free(self):
        k, a, b = ["x", "y"], np.array([.1, .2]), np.array([.3, .4])
        self.assertEqual(AW.prediction_key_digest(k, a, b), AW.prediction_key_digest(k[::-1], a[::-1], b[::-1]))


if __name__ == "__main__":
    unittest.main()
