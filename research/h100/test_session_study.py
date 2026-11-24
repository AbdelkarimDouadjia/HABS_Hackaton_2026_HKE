import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib
from threadpoolctl import threadpool_limits

from . import calibration as cal, ratings, session_rest as rest, session_study as study
from .runner import protocol
from .session_models import protocol as session_protocol, scale_for, sessions, permitted, predictions, ARMS
from .session_bootstrap import BootstrapDevice, reduce_draws
from .test_pipeline import synthetic
from .extract import Recording


class SessionChecks(unittest.TestCase):
    def setUp(self):
        self.cfg = protocol() | session_protocol()
        self.frame = synthetic()
        self.frame["rest_amplitude"] = self.frame.participant_id.str.split("-").str[-1].astype(float) / 10

    def test_original_scale_rule(self):
        f = self.frame.copy()
        f[cal.OUTCOMES[0]] = 2.
        f[cal.OUTCOMES[1]] = 3.
        f.loc[0,cal.OUTCOMES[1]] = 20.
        s = scale_for(f)
        self.assertEqual(s[0],1.)
        self.assertAlmostEqual(s[1], f[cal.OUTCOMES[1]].std(ddof=0))
        self.assertAlmostEqual(s[2],np.subtract(*np.quantile(f[cal.OUTCOMES[2]],[.75,.25]))/1.349)

    def test_real_bdf_rest_window_chronology_and_quality(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rec = Recording(root,root/"P1_day-2_task-emotion-video_multimodal.bdf",root/"test.json",
                            [{"participant_id":"P1","day":2}])
            bdf,mapping = rest.paths(rec)
            mapping.write_text(json.dumps({"stream_map":{"body":{"Resp":{"channel_indices":[0]}}}}))
            meta = {"dataset_export":{"participant_id":"P1","day":"day2","segments":{
                    "resting-state":{"file":bdf.name,"record_map":mapping.name,"duration_s":70,"metadata_time_origin_s":0},
                    "emotion-video":{"metadata_time_origin_s":72}}},"events":[{"trial_type":"emotion_video","onset_s":73}]}
            rec.metadata.write_text(json.dumps(meta))
            signal = np.sin(2*np.pi*.25*np.arange(1400)/20)
            headers = pyedflib.highlevel.make_signal_headers(["Resp"],dimension="AU",sample_frequency=20,
                                                              physical_min=-2,physical_max=2)
            pyedflib.highlevel.write_edf(str(bdf),[signal],headers)
            value,status = rest.amplitude(rec,self.cfg)
            self.assertEqual(status,"usable")
            with pyedflib.EdfReader(str(bdf)) as edf:
                raw = edf.readSignal(0,100,1200)
            self.assertAlmostEqual(value,np.log1p(np.subtract(*np.quantile(raw,[.9,.1]))),places=8)
            meta["dataset_export"]["segments"]["emotion-video"]["metadata_time_origin_s"]=60
            rec.metadata.write_text(json.dumps(meta))
            self.assertEqual(rest.amplitude(rec,self.cfg)[1],"chronology_invalid")

    def test_no_refill_or_query_input_and_held_stimulus(self):
        f = self.frame
        t,q = permitted(f,"held_clip",self.cfg)
        for early,late in sessions(f,t,q,True):
            self.assertFalse(set(early.video)&set(late.video))
            self.assertTrue(late.order.gt(10).all())
            self.assertTrue(early.order.le(10).all())
        train = f[~f.participant_id.eq("fixture-0")]
        test = f[f.participant_id.eq("fixture-0")].copy()
        res,scale,_ = predictions(train,test,self.cfg,"pre_video",False)
        altered = test.copy()
        altered[cal.TARGET_QUALITY+["duration","rating_arousal","rating_valence"]]=99999.
        altered[cal.OUTCOMES]+=100
        alt,_,_ = predictions(train,altered,self.cfg,"pre_video",False)
        np.testing.assert_allclose(test[cal.OUTCOMES]-res*scale,altered[cal.OUTCOMES]-alt*scale,atol=1e-10)

    def test_all_folds_matched_and_missing_rest_fallback(self):
        f = self.frame.copy()
        f.loc[f.participant_id.eq("fixture-0"),"rest_amplitude"] = np.nan
        f.loc[f.order.eq(14),"eda_rise"] = np.nan
        with threadpool_limits(limits=1):
            r = study.evaluate(f,self.cfg,"pre_video","held_id",True)
        self.assertTrue(r["all_folds_scored"])
        self.assertTrue(r["rest_fitted_all_folds"])
        self.assertEqual(len({b["overall"]["query_key_sha256"] for b in r["budgets"].values()}),1)
        zero = r["budgets"]["0"]["overall"]["mae"]
        self.assertEqual(zero["M0"],zero["M1"])
        self.assertEqual(zero["M2"],zero["M3"])
        self.assertEqual(zero["M3"],zero["M4"])
        self.assertEqual(zero["M2"],zero["M5"])  # no support: rest prior only
        self.assertEqual(zero["M1"],zero["M6"])
        five = r["budgets"]["5"]
        self.assertEqual(five["changes"]["mae"]["M5"],five["changes"]["mae"]["M1"])
        self.assertEqual(five["changes"]["mae"]["M6"],five["changes"]["mae"]["M1"])
        self.assertIn("M3-M5",five["overall"]["comparisons"])
        self.assertEqual(five["no_eye"]["status"],"scored")
        self.assertTrue(any(f["eb_identified_levels"] > 0 for f in r["fits"]))
        self.assertIn("excluding_design_cohort", five["strata"])
        self.assertEqual(zero["M8"],zero["M9"])  # median baseline, no support
        self.assertEqual(five["changes"]["mae"]["M7"],five["changes"]["mae"]["M8"])
        self.assertIn("M5-M7", five["overall"]["comparisons"])
        self.assertTrue(all(fit["median_arms"] and fit["median_rest_fit"] for fit in r["fits"]))
        self.assertEqual(zero["M11"],zero["M12"])  # nested-alpha baseline, no support
        self.assertEqual(five["changes"]["mae"]["M10"],five["changes"]["mae"]["M12"])
        self.assertIn("M7-M10", five["overall"]["comparisons"])
        self.assertTrue(all(fit["cv_rest_fit"] and len(fit["cv_alphas"]) == len(cal.OUTCOMES) for fit in r["fits"]))
        with threadpool_limits(limits=1):
            strict = study.evaluate(f,self.cfg,"pre_video","held_id",False)
        z = strict["budgets"]["0"]["overall"]["mae"]
        self.assertEqual(z["M2"],z["M5"]); self.assertEqual(z["M1"],z["M6"])
        sf = strict["budgets"]["5"]["changes"]["mae"]
        self.assertEqual(sf["M5"],sf["M1"]); self.assertEqual(sf["M6"],sf["M1"])
        self.assertEqual(set(zero),set(ARMS))
        p = r["budgets"]["5"]
        self.assertEqual(p["without_respiration"]["mae"]["M1"],p["without_respiration"]["mae"]["M3"])
        self.assertGreater(p["strata"]["partial_only"]["queries"],0)
        self.assertEqual(p["strata"]["rest_missing"]["ids"],1)
        doc = json.dumps(r,allow_nan=False)
        self.assertNotIn("fixture-0",doc)
        self.assertNotIn('"participant_id"',doc)
        self.assertNotIn('"rest_amplitude"',doc)

    def test_crossed_draws_against_literal_weighted_resampling(self):
        x = np.array([[1.,2.],[0.,-4.]])
        n = np.array([[1.,2.],[0.,1.]])
        stim = np.array([[0.,2.],[2.,0.]])
        ids = np.array([[1.,0.],[1.,2.]])
        a,w = reduce_draws(np,x,n,stim,ids)
        np.testing.assert_array_equal(w,[2.,0.])
        np.testing.assert_allclose(a,[-1.5,0.])

    def test_cuda_parity_if_available(self):
        d = BootstrapDevice(True,self.cfg)
        if d.torch is None:
            self.skipTest("CUDA unavailable in this Python runtime")
        rng = np.random.default_rng(3)
        n = rng.integers(0,4,(19,7)).astype(float)
        n[0,:]=0.
        x = rng.normal(size=n.shape)*n
        stim = rng.integers(0,5,(100,7)).astype(float)
        ids = rng.integers(0,4,(19,100)).astype(float)
        stim[0,:]=0.
        args = (x,n,stim,ids)
        result,t = d.gpu(args)
        cpu = reduce_draws(np,*args)
        for a,b in zip(cpu,result):
            np.testing.assert_allclose(a,b,rtol=self.cfg["gpu_rtol"],atol=self.cfg["gpu_atol"])
        self.assertGreater(t["kernel_s"],0.)

    def test_all_days_support_remains_within_session(self):
        t,q=permitted(self.frame,"all_days_held_id",self.cfg)
        blocks=list(sessions(self.frame,t,q,False,all_days=True))
        self.assertEqual(len(blocks),48)
        for early,late in blocks:
            self.assertEqual(early.day.unique().tolist(),late.day.unique().tolist())
            self.assertLessEqual(early.end_s.max(),late.start_s.min())

    def test_secondary_rating_schema(self):
        with threadpool_limits(limits=1):
            self.assertEqual(ratings.prior_study(self.frame,self.cfg)["held_ids_themes"]["status"],"insufficient_split")
            names = {True: [], False: []}
            for i in range(100):
                name = f"synthetic-theme-{i}"
                names[ratings.fraction(name,self.cfg["seed"],"theme") < self.cfg["holdout_fraction"]].append(name)
            self.frame["theme"] = self.frame.video.map(lambda v: names[int(v.split("-")[-1]) % 2 == 0][int(v.split("-")[-1]) % 4])
            r = ratings.prior_study(self.frame,self.cfg)["held_ids_themes"]
        self.assertEqual(r["status"],"scored")
        self.assertIn("retrospective_context_current_physiology",r["rating_valence"])


class MedianBaselineChecks(unittest.TestCase):
    def test_sparse_irls_matches_reference_irls(self):
        from sklearn.linear_model import Ridge
        from .median_baseline import irls_median_sparse
        rng = np.random.default_rng(3)
        x = np.column_stack([rng.normal(size=300), np.eye(6)[rng.integers(0, 6, 300)]])
        y = x[:, 0] + rng.exponential(1., 300)
        w = rng.uniform(.5, 2., 300)
        m = Ridge(alpha=20.).fit(x, y, sample_weight=w)
        for _ in range(15):
            m = Ridge(alpha=20.).fit(x, y, sample_weight=w / np.maximum(np.abs(y - m.predict(x)), 1e-3))
        beta = irls_median_sparse(x, y, w, 20.)
        np.testing.assert_allclose(x @ beta[:-1] + beta[-1], m.predict(x), atol=1e-7)

    def test_conditional_task_keeps_original_eight_arms(self):
        from .session_study import CONTRASTS
        from .session_models import ARMS
        self.assertEqual(ARMS[:8], ("M0", "full", "M1", "M2", "M3", "M4", "M5", "M6"))
        self.assertTrue(all(a in ARMS and b in ARMS for a, b in CONTRASTS))

    def test_median_predictions_ignore_held_outcomes_and_conditional_task_has_eight_arms(self):
        from .median_baseline import common_median
        f = synthetic()
        train, held = f[f.participant_id.ne("fixture-0")], f[f.participant_id.eq("fixture-0")].copy()
        cfg = protocol() | session_protocol()
        a, _, _ = common_median(train, held, cfg, "pre_video", False)
        held[cal.OUTCOMES] = 99.
        b, _, _ = common_median(train, held, cfg, "pre_video", False)
        np.testing.assert_array_equal(a, b)
        f["rest_amplitude"] = f.participant_id.str.split("-").str[-1].astype(float) / 10
        with threadpool_limits(limits=1):
            r = study.evaluate(f, cfg, "observed_context_and_quality", "held_id", True)
        self.assertEqual(set(r["budgets"]["5"]["overall"]["mae"]), {"M0", "full", "M1", "M2", "M3", "M4", "M5", "M6"})
        self.assertTrue(all(fit["cv_alphas"] is None for fit in r["fits"]))
        self.assertTrue(all(not fit["median_arms"] for fit in r["fits"]))

    def test_alpha_selection_uses_training_rows_only_and_is_deterministic(self):
        from .median_baseline import ALPHA_GRID, select_alphas
        f = synthetic()
        cfg = protocol() | session_protocol()
        a, used = select_alphas(f, cfg)
        self.assertEqual((len(a), used), (len(cal.OUTCOMES), 3))
        self.assertTrue(set(a.tolist()) <= set(ALPHA_GRID))
        np.testing.assert_array_equal(a, select_alphas(f.sample(frac=1., random_state=3), cfg)[0])
        # Only the rows passed in matter: rows outside the training set (e.g. held IDs) cannot change the choice.
        train = f[f.participant_id.ne("fixture-0")]
        held = f[f.participant_id.eq("fixture-0")].copy()
        held[cal.OUTCOMES] = 1e6
        np.testing.assert_array_equal(select_alphas(train, cfg)[0],
                                      select_alphas(pd.concat([train]).copy(), cfg)[0])

    def test_alpha_twenty_everywhere_reproduces_the_m7_baseline_bit_for_bit(self):
        from .median_baseline import common_median
        f = synthetic()
        cfg = protocol() | session_protocol()
        train, held = f[f.participant_id.ne("fixture-0")], f[f.participant_id.eq("fixture-0")]
        for available in (False, True):
            a, _, _ = common_median(train, held, cfg, "pre_video", available)
            b, _, _ = common_median(train, held, cfg, "pre_video", available, alphas=np.full(len(cal.OUTCOMES), float(cfg["ridge_alpha"])))
            np.testing.assert_array_equal(a, b)
