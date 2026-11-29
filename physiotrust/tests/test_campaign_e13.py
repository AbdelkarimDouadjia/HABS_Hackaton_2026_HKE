"""Synthetic tests for Campaign E13 (gain identifiability and modality-aware assurance) and its scorer.

Fixtures test the code only; they carry no scientific weight.
"""
from __future__ import annotations

import copy
import hashlib
import re
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from physiotrust import campaign_e13 as C13
from physiotrust import engine as E
from physiotrust import score_e13 as S13
from physiotrust.method import reliability_intervals as ri
from physiotrust.tests.test_campaign_e8 import write_release

warnings.simplefilter("ignore")


class Units(unittest.TestCase):
    def test_gain_transform_is_exact_log1p_and_early_only(self):
        f = pd.DataFrame({"order": [1, 5, 12], "resp_log_amplitude": [np.log1p(100.0), np.nan, np.log1p(50.0)],
                          "rest_resp_log_amplitude": [np.log1p(80.0)] * 3, "rest_amplitude": [np.log1p(80.0)] * 3})
        for g in C13.GAINS:
            out = C13.gain_perturb(f, g)
            self.assertAlmostEqual(out.loc[0, "resp_log_amplitude"], np.log1p(g * 100.0), places=12)
            self.assertTrue(np.isnan(out.loc[1, "resp_log_amplitude"]))
            self.assertEqual(out.loc[2, "resp_log_amplitude"], f.loc[2, "resp_log_amplitude"])  # query untouched
            for rc in ("rest_resp_log_amplitude", "rest_amplitude"):
                self.assertAlmostEqual(out.loc[0, rc], np.log1p(g * 80.0), places=12)

    def _calib(self):
        mult = {(arm, lv): np.full(C13.J, base) for arm, base in (("personal", 2.0), ("global", 3.0), ("raw", 2.5))
                for lv in ri.LEVELS}
        c = {"tau": np.full(C13.J, 0.5), "tau_raw": np.full(C13.J, 0.5), "mult": mult}
        c0 = {"tau": np.full(C13.J, 0.8), "tau_raw": np.full(C13.J, 0.8),
              "mult": {k: np.full(C13.J, 4.0) for k in mult}}
        return {5: c, 0: c0}, {lv: np.full(C13.J, 7.0) for lv in ri.LEVELS}

    def test_maf_levels_follow_the_information_supplied(self):
        calib, mpop = self._calib()
        rest_spec = [t in C13.rr.FULL_REST_SPECS for t in E.TARGETS]
        rest_ok = list(rest_spec)
        rest_ok[C13.RESP_J] = False  # respiration rest missing
        rec = {"loo": {5: np.full((3, C13.J), 0.4), 0: np.zeros((0, C13.J))},
               "raw": {5: np.full((3, C13.J), 0.4), 0: np.zeros((0, C13.J))},
               "sup_obs": {"EEG": 3, "ECG": 0, "EDA": 3, "Respiration": 0},
               "rest_spec": rest_spec, "rest_ok": [True if not s else ok for s, ok in zip(rest_spec, rest_ok)]}
        scale = np.ones(C13.J)
        h, used = C13.halves(rec, calib, mpop, 0.90, scale)
        for j in C13.MOD_IDX["EEG"]:
            self.assertEqual(used[j], 0)
            self.assertEqual(h["MAF"][j], h["BASE"][j])
        for j in C13.MOD_IDX["ECG"]:
            self.assertEqual(used[j], 1)  # no support, rest present or no rest model -> budget 0
            self.assertAlmostEqual(h["MAF"][j], 4.0 * 0.8)
        self.assertEqual(used[C13.RESP_J], 2)  # no support, rest missing -> population
        self.assertEqual(h["MAF"][C13.RESP_J], 7.0)
        self.assertAlmostEqual(h["MAF_ENV"][C13.RESP_J] - h["MAF"][C13.RESP_J], np.log(2.0))
        others = [j for j in range(C13.J) if j != C13.RESP_J]
        np.testing.assert_array_equal(h["MAF_ENV"][others], h["MAF"][others])

    def _part_a(self, resp_shift=True, eeg_breaks=False):
        part = {}
        for m in C13.MODALITIES:
            gains = {}
            for g in C13.GAINS:
                node = {"rows": 50}
                for t in E.TARGETS:
                    own = C13.MOD_OF[t] == m
                    p95 = 0.0
                    if own and C13.DERIVED[t] == "gain_sensitive":
                        p95 = 0.5
                    if own and t == "resp_log_amplitude" and resp_shift:
                        p95 = abs(np.log(g))
                    if own and m == "EEG" and eeg_breaks and g == 2.0:
                        p95 = 0.3
                    node[t] = {"rows_both": 50, "availability_change": 0.0, "median_abs": p95, "p95_abs": p95}
                    if t == "resp_log_amplitude":
                        node[t]["p95_abs_minus_exact"] = abs(p95 - abs(np.log(g))) if resp_shift else abs(np.log(g))
                node["scaled_reads"] = 10
                gains[str(g)] = node
            part[m] = {"gains": gains, "eye_access_violations": 0}
        return part

    def test_classification_and_h3(self):
        c = C13.classify(self._part_a())
        self.assertEqual({t: v["class"] for t, v in c.items()}, C13.DERIVED)
        self.assertEqual(C13.label_h3(c), "derivation_confirmed")
        c2 = C13.classify(self._part_a(eeg_breaks=True))
        self.assertTrue(C13.label_h3(c2).startswith("derivation_refuted:"))
        self.assertIn("clean_0_1_relative", C13.label_h3(c2))
        thin = self._part_a()
        thin["EDA"]["gains"]["2.0"]["eda_rise"]["rows_both"] = 5
        self.assertEqual(C13.label_h3(C13.classify(thin)), "insufficient_data")  # missing data is not refutation
        noop = self._part_a()
        noop["ECG"]["gains"]["0.5"]["scaled_reads"] = 0
        self.assertEqual(C13.classify(noop)["rr_mad"]["reason"], "gain_patch_not_effective")

    def test_gain_reader_scales_one_stream_and_keeps_the_guard(self):
        class Fake:
            def readSignal(self, k, *a, **kw):
                return np.ones(4)
        r = C13.GainReader.__new__(C13.GainReader)
        r._reader, r._allowed, r.channels_read = Fake(), frozenset({0, 1}), set()
        r._scaled, r._gain = {1}, 2.0
        np.testing.assert_array_equal(r.readSignal(0, 0, 4), np.ones(4))
        np.testing.assert_array_equal(r.readSignal(1, 0, 4), 2 * np.ones(4))
        with self.assertRaises(C13.G.EyeAccessError):
            r.readSignal(5, 0, 4)

    def test_scorer_pins_the_protocol(self):
        raw = (Path(C13.__file__).parent / "FREEZE_E13.md").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), S13.PINNED_PROTOCOL_SHA256)


class FixtureRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="pt-e13-")
        root = Path(cls.tmp.name)
        write_release(root / "release")
        cls.receipt = C13.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_completed_and_aggregate_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("stages"))
        self.assertEqual(r["extraction"]["eye_access_violations"], 0)
        b = r["E13"]["part_b"]
        self.assertEqual(set(C13.SCENARIOS) <= set(b), True)
        nat = b["NATURAL"]["90"]
        self.assertEqual(nat["MAF"]["cov"] is not None, True)
        for m in C13.MODALITIES:
            self.assertEqual(set(r["E13"]["part_a"][m]["gains"]), {str(g) for g in C13.GAINS})
        for f in self.out.iterdir():
            self.assertIsNone(re.search(r"\bP[0-9]+\b", f.read_text(encoding="utf-8")), f.name)

    def test_gain_changes_only_the_scaled_stream_and_the_patch_took_effect(self):
        a = self.receipt["E13"]["part_a"]
        for m in C13.MODALITIES:
            for g in C13.GAINS:
                self.assertGreater(a[m]["gains"][str(g)]["scaled_reads"], 0, (m, g))
        self.assertGreater(a["Respiration"]["gains"]["2.0"]["resp_log_amplitude"]["p95_abs"], 0)
        for t, v in C13.classify(a).items():
            self.assertEqual(v.get("cross_talk", []), [], t)

    def test_scorer(self):
        d = S13.score(self.receipt, allow_fixture=True)
        self.assertEqual(d["status"], "scored", d)
        self.assertEqual(S13.score(self.receipt)["status"], "refused")
        bad = copy.deepcopy(self.receipt)
        lab = bad["E13"]["decisions"]["H1_modality_aware"]["label"]
        bad["E13"]["decisions"]["H1_modality_aware"]["label"] = "fallback_insufficient" if lab != "fallback_insufficient" else "natural_cost_too_high"
        self.assertIn("H1_modality_aware:stored_label_mismatch", S13.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        del bad["E13"]["part_b"]["GAIN_2.0"]
        self.assertIn("GAIN_2.0:missing", S13.score(bad, allow_fixture=True)["problems"])
        bad = copy.deepcopy(self.receipt)
        bad["protocol_sha256"] = "0" * 64
        self.assertIn("provenance_mismatch:protocol_sha256", S13.score(bad, allow_fixture=True)["problems"])


if __name__ == "__main__":
    unittest.main()
