"""Interface test: the adapter reproduces Engine predictions exactly on the synthetic demonstration cohort."""
from __future__ import annotations

import json
import sys
import unittest
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[3]))
import predictor as P  # noqa: E402
from physiotrust import engine as E, synthetic as S  # noqa: E402


class Adapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = S.cohort(n_people=20, seed=7)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.p = P.M18Predictor()
            cls.p.fit(cls.frame[cls.frame.participant_id != cls.frame.participant_id.iloc[0]])
            cls.e = E.Engine()
            cls.e.fit(cls.frame[cls.frame.participant_id != cls.frame.participant_id.iloc[0]])

    def test_same_prediction_as_engine(self):
        req = S.request_from(self.frame, self.frame.participant_id.iloc[0], budget=5)
        a, b = self.p.predict(req), self.e.predict(req)
        self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))

    def test_contract_forbids_future_and_test_normalisation(self):
        never = " ".join(self.p.information_contract()["never"])
        self.assertIn("later than the forecast point", never)
        self.assertIn("test-population normalisation", never)

    def test_evidence_modes_cover_studio_cases_and_never_promote_unsupported(self):
        modes = self.p.evidence_modes()
        self.assertEqual(set(modes), {"rest_aware_prior", "personal_calibration", "missing_measurement",
                                      "sequential_preonset"})
        self.assertTrue(modes["sequential_preonset"]["status"].startswith("unsupported"))
        self.assertIsInstance(self.p, P.ForecastPredictor)

    def test_calibration_value_is_labelled_exploratory(self):
        v = self.p.calibration_value()
        if v["available"]:
            self.assertIn("exploratory", v["evidence"])
            self.assertLess(v["oracle_constant_floor"], v["mae_by_budget"]["5"])


if __name__ == "__main__":
    unittest.main()
