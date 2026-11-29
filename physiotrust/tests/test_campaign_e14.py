"""Synthetic tests for Campaign E14 (EEG gain-invariance mechanism) and its scorer.

Fixtures test the code only; they carry no scientific weight.
"""
from __future__ import annotations

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

from physiotrust import campaign_e14 as C14
from physiotrust import score_e14 as S14
from physiotrust.raw import definitions as D
from physiotrust.raw import duration_physiology as sig
from physiotrust.tests.test_campaign_e8 import write_release

warnings.simplefilter("ignore")
NAMES = sorted(set().union(*D.REGIONS) | set(D.ELECTRODES))


def window(seed, amp=15.0, fs=512, dur=20.0, spikes=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, amp, (len(NAMES), int(fs * dur)))
    for _ in range(spikes):
        c, a = rng.integers(0, len(NAMES)), rng.integers(0, x.shape[1] - 30)
        x[c, a:a + 30] += rng.choice([-1, 1]) * rng.uniform(60, 200)
    return x, fs, dur


class Units(unittest.TestCase):
    def test_split_pipeline_is_bit_identical_to_production(self):
        for seed, amp, spikes in ((1, 15, 0), (2, 35, 40), (3, 0.6, 0), (4, 70, 10), (5, 20, 200)):
            x, fs, dur = window(seed, amp, spikes=spikes)
            prod, _ = sig.eeg(x, NAMES, fs, dur)
            mine, _ = C14.variant(C14.blocks_of(C14.preprocess(x, fs, dur), dur), NAMES, "A")
            np.testing.assert_array_equal(np.isfinite(prod), np.isfinite(mine))
            np.testing.assert_array_equal(prod[np.isfinite(prod)], mine[np.isfinite(mine)])

    def test_fixed_mask_is_invariant_and_recomputed_gates_are_not(self):
        x, fs, dur = window(2, 35, spikes=40)  # near the absolute gates
        b = C14.blocks_of(C14.preprocess(x, fs, dur), dur)
        base, mask = C14.variant(b, NAMES, "A")
        changed = False
        for g in C14.GAINS:
            fixed, _ = C14.variant(b * g, NAMES, "A", mask=mask)
            d = np.abs(fixed[C14.TIDX] - base[C14.TIDX])
            self.assertLess(np.nanmax(d), 1e-9, g)
            _, m2 = C14.variant(b * g, NAMES, "A")
            changed |= bool((m2 != mask).any())
            for k in ("E", "F"):
                v1, _ = C14.variant(b, NAMES, k)
                vg, _ = C14.variant(b * g, NAMES, k)
                if k == "E":  # targets only: absolute band powers shift by 2*log10(g) by construction
                    t1, tg = v1[C14.TIDX], vg[C14.TIDX]
                    np.testing.assert_array_equal(np.isfinite(t1), np.isfinite(tg))
                    np.testing.assert_allclose(tg[np.isfinite(tg)], t1[np.isfinite(t1)], rtol=0, atol=1e-9)
        self.assertTrue(changed, "the fixture should sit near an absolute gate")

    def test_corruptions_and_relative_gate_detection(self):
        x, fs, dur = window(1, 15)
        pre = C14.preprocess(x, fs, dur)
        b = C14.blocks_of(pre, dur)
        for kind in ("flat", "noise"):
            xc = pre.copy()
            xc[3] = C14.preprocess(C14.corrupt(x[3:4], kind, 0, 2, fs), fs, dur)[0]
            for k in C14.GATES:
                _, m = C14.variant(C14.blocks_of(xc, dur), NAMES, k)
                self.assertFalse(m[:, 3].any(), (kind, k))
        xc = pre.copy()
        xc[3] = C14.preprocess(C14.corrupt(x[3:4], "spike", 0, 5, fs), fs, dur)[0]
        for k in C14.GATES:
            _, m = C14.variant(C14.blocks_of(xc, dur), NAMES, k)
            self.assertFalse(m[5, 3], k)
        xo = pre.copy()
        xo[3] = C14.preprocess(C14.corrupt(x[3:4], "offset", 0, 0, fs), fs, dur)[0]
        _, m_off = C14.variant(C14.blocks_of(xo, dur), NAMES, "A")
        _, m_clean = C14.variant(b, NAMES, "A")
        np.testing.assert_array_equal(m_off, m_clean)  # the band-pass removes DC

    def test_trial_diag_reports_parity_and_anchor(self):
        x, fs, dur = window(2, 35, spikes=40)
        prod, _ = sig.eeg(x, NAMES, fs, dur)
        diag = C14.trial_diag(x, NAMES, fs, dur, 0, prod, sig.eeg)
        self.assertEqual(diag["e14_parity_max"], 0.0)
        self.assertEqual(diag["e14_parity_nan"], 0.0)
        self.assertLess(diag["e14_anchor_max"], 1e-9)
        self.assertEqual(diag["e14_anchor_nan"], 0.0)
        for g in C14.GAINS:
            for t in C14.TARGETS:
                for cond in ("B", "C", "E", "F"):
                    self.assertIn(f"e14_{cond}_{g}_{t}", diag)
        for kind in C14.CORRUPTIONS:
            for k in C14.GATES:
                self.assertIn(f"e14_x_{kind}_{k}_rej", diag)
        self.assertTrue(all(isinstance(v, float) for v in diag.values()))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=24)
        cls.receipt = C14.run(root / "release", root / "out", mounted=False, workers=2)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_completes_with_aggregates_only(self):
        r = self.receipt
        self.assertEqual(r["job_status"], "completed", r.get("stages"))
        self.assertEqual(r["extraction"]["counts"]["e14_unmatched_rows"], 0)
        self.assertEqual(r["extraction"]["counts"]["e14_errors"], 0)
        mech = r["E14"]["mechanism"]
        self.assertGreater(mech["instrumented_trials"], 0)
        self.assertEqual(mech["parity_max"], 0.0)
        self.assertEqual(set(mech["gains"]), {str(g) for g in C14.GAINS})
        text = (self.out / C14.REPORT).read_text(encoding="utf-8")
        self.assertNotIn("participant_id", text)
        self.assertNotIn("e14_B_0.5_clean", text)  # no per-trial columns leave the job
        self.assertTrue((self.out / "SHA256SUMS.txt").exists())

    def test_scorer_rederives_labels_and_refuses_tampering(self):
        d = S14.score(self.receipt, allow_fixture=True)
        if self.receipt["E14"]["decisions"]["M"] == "insufficient":  # small fixture: fewer than 1,000 trials
            self.assertEqual(d["status"], "refused")
            self.assertIn("M:insufficient_is_not_a_scored_outcome", d["problems"])
        else:
            self.assertEqual(d["status"], "scored", d)
        bad = json.loads(json.dumps(self.receipt))
        bad["E14"]["decisions"]["M"] = "mask_explains_change" if d.get("primary", {}).get("label") != \
            "mask_explains_change" else "other_mechanism"
        self.assertIn("M:stored_label_mismatch", S14.score(bad, allow_fixture=True)["problems"])
        self.assertEqual(S14.score(self.receipt)["status"], "refused")  # fixture mode needs the flag

    def test_label_rules(self):
        m = json.loads(json.dumps(self.receipt["E14"]["mechanism"]))
        m["instrumented_trials"] = 5000
        m["anchor"] = {"trials": 10, "max_abs": 0.0, "max_normalized": 0.0, "nan_mismatch": 0.0}
        for g in C14.GAINS:
            m["gains"][str(g)]["C"]["max_abs_normalized"] = 1e-12
            m["gains"][str(g)]["attribution"]["unstable_trials"] = 0
            m["gains"][str(g)]["attribution"]["unstable_with_mask_change_share"] = None
        self.assertEqual(C14.label_m(m), "no_change_observed")  # A3: M2 must not pass vacuously
        for g in C14.GAINS:
            m["gains"][str(g)]["attribution"]["unstable_trials"] = 40
            m["gains"][str(g)]["attribution"]["unstable_with_mask_change_share"] = 1.0
        self.assertEqual(C14.label_m(m), "mask_explains_change")
        m["gains"]["0.5"]["attribution"]["unstable_with_mask_change_share"] = 0.0  # a real zero is not a pass
        self.assertNotEqual(C14.label_m(m), "mask_explains_change")
        m["gains"]["0.5"]["attribution"]["unstable_with_mask_change_share"] = 1.0
        m["gains"]["1.41"]["C"]["max_abs_normalized"] = None
        self.assertEqual(C14.label_m(m), "insufficient")
        m["gains"]["1.41"]["C"]["max_abs_normalized"] = 1e-12
        m["gains"]["2.0"]["C"]["max_abs_normalized"] = 0.2
        m["gains"]["2.0"]["C"]["any_target_unstable_share"] = 0.5
        self.assertEqual(C14.label_m(m), "other_mechanism")
        m["anchor"]["nan_mismatch"] = 1.0
        self.assertEqual(C14.label_m(m), "insufficient")


if __name__ == "__main__":
    unittest.main()
