"""Recorded test of verify_bundle_e24c.py on a genuine synthetic E24C bundle (frozen campaign, fixture mode).

    python -B research/arena/challenger_a/e24c/p0_audit/test_verify_bundle.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(ROOT), str(HERE)]
warnings.filterwarnings("ignore")
import verify_bundle_e24c as V  # noqa: E402
from physiotrust import campaign_e24c as C  # noqa: E402
from physiotrust.synthetic_raw import write_release  # noqa: E402


def _resum(d: Path) -> None:
    (d / "SHA256SUMS.txt").write_text("".join(
        f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n" for n in V.MANDATORY), encoding="utf-8")


class VerifyBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_release(root / "release", n_people=20, seed=71, clips=22, n_videos=24)
        C.run(root / "release", root / "out", mounted=False, workers=2, n_surrogates=19)
        cls.out = root / "out"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _copy(self, name):
        d = Path(self.tmp.name) / name
        shutil.copytree(self.out, d)
        return d

    def test_genuine_bundle_verified(self):
        r = V.verify(self.out)
        self.assertEqual(r["status"], "verified", r)
        self.assertTrue(all(r["sha256_checked"].values()))

    def test_modified_coverage_refused(self):
        d = self._copy("cov")
        with open(d / V.MANDATORY[1], "a", encoding="utf-8") as fh:
            fh.write(" ")
        self.assertIn(f"sha256_mismatch:{V.MANDATORY[1]}", V.verify(d)["problems"])

    def test_mean_outside_ci_is_disclosure_not_refusal(self):
        d = self._copy("ci")
        r = json.loads((d / V.MANDATORY[0]).read_text(encoding="utf-8"))
        k = next(iter(r["E24C"]["analysis"]["contrasts"]))
        c = r["E24C"]["analysis"]["contrasts"][k]
        c["ci95"] = [c["mean"] + 0.001, c["mean"] + 0.002]
        (d / V.MANDATORY[0]).write_text(json.dumps(r), encoding="utf-8")
        _resum(d)
        res = V.verify(d)
        self.assertEqual(res["status"], "verified", res)
        self.assertIn(k, res["actual_scored_population"]["contrasts_with_mean_outside_percentile_ci_disclosure"])

    def test_reversed_ci_and_draws_refused(self):
        d = self._copy("bad")
        r = json.loads((d / V.MANDATORY[0]).read_text(encoding="utf-8"))
        k = next(iter(r["E24C"]["analysis"]["contrasts"]))
        r["E24C"]["analysis"]["contrasts"][k]["ci95"] = [0.5, -0.5]
        r["E24C"]["analysis"]["contrasts"][k]["valid_draws"] = 999
        (d / V.MANDATORY[0]).write_text(json.dumps(r), encoding="utf-8")
        _resum(d)
        p = V.verify(d)["problems"]
        self.assertIn(f"ci_malformed:{k}", p)
        self.assertIn(f"valid_draws:{k}=999", p)

    def test_unlisted_mandatory_refused(self):
        d = self._copy("unl")
        (d / "SHA256SUMS.txt").write_text(
            f"{hashlib.sha256((d / V.MANDATORY[0]).read_bytes()).hexdigest()}  {V.MANDATORY[0]}\n", encoding="utf-8")
        self.assertIn(f"mandatory_not_listed:{V.MANDATORY[1]}", V.verify(d)["problems"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
