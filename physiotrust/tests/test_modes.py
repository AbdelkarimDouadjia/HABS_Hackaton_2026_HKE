"""Forecast modes: refusals happen before the engine, missing measurements fall back exactly, numbers stay labelled."""
from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
import warnings
from http.server import ThreadingHTTPServer

from physiotrust import engine as E, modes as M, server, synthetic as S


class Modes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.engine = E.Engine()
            cls.engine.fit(S.cohort(n_people=16, seed=11), instance_kind="synthetic_demonstration",
                           reference_label="synthetic test cohort")
        people = S.cohort(n_people=2, seed=12, id_prefix="demo")
        cls.base = S.request_from(people, sorted(people.participant_id.unique())[0], 5)

    def test_unsupported_and_unknown_modes_are_refused_with_evidence(self):
        with self.assertRaises(M.ModeRefused) as ctx:
            M.request_for(self.base, "sequential_preonset")
        self.assertEqual(ctx.exception.code, "MODE_NOT_SUPPORTED")
        self.assertIn("shuffle control", ctx.exception.evidence["measured"])
        for bad in ("emotion_decoding", None):
            with self.assertRaises(M.ModeRefused) as ctx:
                M.request_for(self.base, bad)
            self.assertEqual(ctx.exception.code, "MODE_UNKNOWN")
        with self.assertRaises(M.ModeRefused):
            M.request_for(self.base, "personal_calibration", budget=4)
        with self.assertRaises(M.ModeRefused):
            M.request_for(self.base, "missing_measurement", missing_modality="Pupil")
        for bad_budget in (True, 5.0, "5", 4):
            with self.assertRaises(M.ModeRefused):
                M.request_for(self.base, "personal_calibration", budget=bad_budget)
            with self.assertRaises(M.ModeRefused):
                M.request_for(self.base, "missing_measurement", budget=bad_budget, missing_modality="EDA")

    def test_missing_modality_falls_back_exactly_to_the_budget0_forecast(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prior = M.summarise(self.engine.predict(M.request_for(self.base, "rest_aware_prior")))["targets"]
            for mod in ("EEG", "ECG", "EDA", "Respiration"):
                miss = M.summarise(self.engine.predict(
                    M.request_for(self.base, "missing_measurement", missing_modality=mod)))["targets"]
                for t, r in miss.items():
                    if r["modality"] == mod:
                        self.assertEqual(r["support_observations"], 0)
                        self.assertNotEqual(r["information"], "calibration_support")
                        self.assertAlmostEqual(r["prediction"], prior[t]["prediction"], places=12)
                    else:
                        self.assertEqual(r["information"], "calibration_support")

    def test_request_is_not_mutated_and_budgets_apply(self):
        before = repr(self.base)
        for b in (1, 3, 5, 10):
            self.assertEqual(M.request_for(self.base, "personal_calibration", b)["budget"], b)
        self.assertEqual(M.request_for(self.base, "rest_aware_prior")["budget"], 0)
        self.assertEqual(repr(self.base), before)

    def test_mode_texts_carry_evidence_and_never_claim_individual_guarantees(self):
        modes = M.evidence_modes()
        self.assertEqual(set(modes), {"rest_aware_prior", "personal_calibration", "missing_measurement",
                                      "sequential_preonset"})
        for v in modes.values():
            self.assertIn("exploratory", v["evidence"])
            self.assertIn("not a replication", v["evidence"])
        self.assertIn("not a pure population reference", modes["rest_aware_prior"]["caveat"])
        self.assertIn("not attributed to sample size alone", modes["missing_measurement"]["measured"])
        self.assertTrue(modes["sequential_preonset"]["status"].startswith("unsupported"))
        self.assertIn("never transferred to an individual session", M.LIMITS["historical_assurance"]["status"])

    def test_demonstration_and_http_paths(self):
        app = server.App.__new__(server.App)
        app.engine, app.seed, app.lock, app._modes, app.latencies = self.engine, 11, threading.Lock(), None, []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            demo = app.modes()["demonstration"]
        self.assertEqual(demo["refusal"]["error"], "MODE_NOT_SUPPORTED")
        self.assertEqual(demo["missing_EDA_check"]["max_abs_difference_from_prior"], 0.0)
        self.assertEqual(set(demo["runs"]), {"rest_aware_prior", "personal_calibration_1", "personal_calibration_3",
                                             "personal_calibration_5", "missing_EDA"})
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_address[1]}/api/mode"

        def post(body):
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.assertEqual(post({"mode": "sequential_preonset"})[0], 422)
                self.assertEqual(post({"mode": "emotion"})[1]["error"], "MODE_UNKNOWN")
                self.assertEqual(post({"mode": "rest_aware_prior", "extra": 1})[1]["error"], "INVALID_MODE_REQUEST")
                code, body = post({"mode": "personal_calibration", "budget": 3})
                self.assertEqual((code, body["result"]["budget"]), (200, 3))
            root = url.rsplit("/api/", 1)[0]
            for path, ctype, marker in (("/nexus", "text/html", b"PhysioTrust Nexus"),
                                        ("/nexus/", "text/html", b"PhysioTrust Nexus"),
                                        ("/favicon.svg", "image/svg+xml", b"<svg")):
                with urllib.request.urlopen(root + path) as r:
                    page = r.read()
                    self.assertEqual(r.status, 200)
                    self.assertTrue(r.headers["Content-Type"].startswith(ctype))
                    self.assertIn(marker, page)
            nexus = urllib.request.urlopen(root + "/nexus").read().decode("utf-8")
            for forbidden in ("github.com", "actions/runs"):
                self.assertNotIn(forbidden, nexus)
            self.assertIn("not an official habs product", nexus.lower())
            self.assertIn('href="/jury"', nexus)
            for path in ("/jury", "/jury/"):
                with urllib.request.urlopen(root + path) as r:
                    self.assertEqual(r.status, 200)
                    self.assertTrue(r.headers["Content-Type"].startswith("text/html"))
                    jury = r.read().decode("utf-8")
            self.assertIn("SYNTHETIC DEMONSTRATION", jury)
            self.assertIn("not an official HABS product", jury)
            for forbidden in ("github.com", "actions/runs", "innerHTML", "participant_id"):
                self.assertNotIn(forbidden, jury)
            with urllib.request.urlopen(root + "/jury_recorded.json") as r:
                rec = json.loads(r.read())
            self.assertEqual(rec["schema"], "physiotrust.jury_recording/1")
            self.assertIn("synthetic", rec["fitted_on"])
            inline = jury.split('<script type="application/json" id="recorded">', 1)[1].split("</script>", 1)[0]
            self.assertEqual(json.loads(inline.replace("<\\/", "</")), rec)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
