"""Synthetic-only regression tests for the release runner."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .__main__ import guard_roles, join_features, sha, verified
from .model import ARMS, FEATURES, id_scores, paired, shrink_profile
from .smoke import exercise


class PhysiologyTests(unittest.TestCase):
    def test_smoke(self):
        with threadpool_limits(limits=1):
            self.assertFalse(exercise()["experimental_performance"])

    def test_shrink_support_distinct_video_and_zero(self):
        r=pd.DataFrame([[1.0]*12,[3.0]*12,[6.0]*12],columns=FEATURES)
        videos=pd.Series(["α","α","β"])
        np.testing.assert_allclose(shrink_profile(r,videos),np.full(12,8/7))
        np.testing.assert_array_equal(shrink_profile(r.iloc[:0],videos.iloc[:0]),np.zeros(12))

    def test_balance_repeated_clips_then_ids(self):
        x=pd.DataFrame({"participant_id":["left","left","left","right"],"canonical_video":["a","a","b","a"]})
        for arm in ARMS:
            for name in FEATURES:
                x[f"{arm}_{name}"]=[0,2,7,10]
        np.testing.assert_array_equal(id_scores(x)["A"],[4.,10.])

    def test_bootstrap_deterministic(self):
        x=[0,.1,.2]
        self.assertEqual(paired(x),paired(x))
        self.assertEqual(paired(x)["tied"],1)
        self.assertAlmostEqual(paired(x)["gain"],.1)

    def test_reject_overlapping_and_unregistered_roles(self):
        ok={"candidate_ids":["held"],"development_ids":["train"]}
        fit={"final_day_2_nuisance_training_IDs":["train"]}
        guard_roles(ok,fit,{"held"})
        with self.assertRaisesRegex(ValueError,"roles"):
            guard_roles(ok,fit,{"outside"})
        with self.assertRaisesRegex(ValueError,"roles"):
            guard_roles(ok | {"candidate_ids":["held","train"]},fit,{"held"})

    def test_hash_mismatch_and_feature_join_fail_closed(self):
        with TemporaryDirectory() as path:
            a,b=Path(path)/"a",Path(path)/"b"
            a.write_text("participant_id,day,start_marker,video\nsample,2,1,A\n",encoding="utf-8")
            b.write_text("participant_id,day,start_marker,video\nsample,2,1,B\n",encoding="utf-8")
            self.assertEqual(verified(a,sha(a)),sha(a))
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                verified(a,sha(b))
            with self.assertRaisesRegex(ValueError,"window keys"):
                join_features(a,b)
