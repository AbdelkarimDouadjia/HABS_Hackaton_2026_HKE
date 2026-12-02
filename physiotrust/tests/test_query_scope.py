"""MERIDIAN II: tests of the opt-in query-scoped decision interface (synthetic fixture)."""
from __future__ import annotations

import copy
import json
import unittest
import unittest.mock
import warnings

from threadpoolctl import threadpool_limits

from physiotrust import engine as E, gateway as G, synthetic as S
from physiotrust.interfaces import query_scope as QS


def _j(o):
    return json.dumps(o, sort_keys=True, default=str)


def _unseen(q, i):
    q = copy.deepcopy(q)
    q["video"], q["theme"], q["category"] = f"unseen_v{i}", f"unseen_t{i}", "unseen_c"
    return q


class QueryScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")
        with threadpool_limits(limits=1):
            cls.eng = E.Engine()
            cls.eng.fit(S.cohort(n_people=16, clips=24, seed=11))
            cls.gw = G.EvidenceGateway(cls.eng)
            new = S.cohort(n_people=2, seed=12, id_prefix="new")
            cls.req = S.request_from(new, "new000", 5, queries=6)
        cls.mixed = copy.deepcopy(cls.req)
        cls.mixed["queries"][3] = _unseen(cls.mixed["queries"][3], 3)

    def _single(self, req, i, policy=None):
        return self.gw.decide(dict(req, queries=[req["queries"][i]]), policy)

    def test_each_query_equals_its_single_query_decision(self):
        out = QS.decide_queries(self.gw, self.mixed)
        self.assertEqual(out["schema"], QS.QUERY_SCOPED_SCHEMA)
        for i, q in enumerate(out["queries"]):
            s = self._single(self.mixed, i)
            self.assertEqual(q["verdict"], s["verdict"], i)
            self.assertEqual(_j(q["target_decisions"]), _j(s["target_decisions"]), i)
            self.assertEqual(_j(q["prediction"]), _j(s["prediction"]["queries"][0]), i)

    def test_unrelated_unseen_query_no_longer_downgrades_seen_queries(self):
        request_scoped = self.gw.decide(self.mixed)
        out = QS.decide_queries(self.gw, self.mixed)
        seen = [q for i, q in enumerate(out["queries"]) if i != 3]
        clean = QS.decide_queries(self.gw, self.req)
        self.assertTrue(all(q["verdict"] == c["verdict"] for q, c in zip(seen, [c for i, c in enumerate(clean["queries"]) if i != 3])))
        self.assertIn("unseen_stimulus_in_queries", out["queries"][3]["reasons"])
        self.assertNotIn("unseen_stimulus_in_queries", seen[0]["reasons"])
        self.assertIn("unseen_stimulus_in_queries", request_scoped["reasons"])  # the defect being corrected
        self.assertEqual(out["batch_verdict"], out["queries"][3]["verdict"])  # batch summary = worst query

    def test_stimulus_refusal_is_query_scoped_but_other_refusals_stay_global(self):
        pol = {"reject_unseen_stimulus": True}
        self.assertEqual(self.gw.decide(self.mixed, pol)["verdict"], "REFUSE")  # request-scoped: all refused
        out = QS.decide_queries(self.gw, self.mixed, pol)
        self.assertFalse(out["global_refusal"])
        self.assertEqual(out["queries"][3]["verdict"], "REFUSE")
        self.assertTrue(all(q["verdict"] != "REFUSE" for i, q in enumerate(out["queries"]) if i != 3))
        self.assertEqual(out["batch_verdict"], "REFUSE")
        norest = copy.deepcopy(self.req)
        norest["rest"] = {}
        g = QS.decide_queries(self.gw, norest, {"reject_missing_rest": True})
        self.assertTrue(g["global_refusal"])
        self.assertTrue(all(q["verdict"] == "REFUSE" and q["prediction"] is None for q in g["queries"]))

    def test_reordering_and_added_future_queries_do_not_change_decisions(self):
        out = QS.decide_queries(self.gw, self.mixed)
        by_order = {q["order"]: _j(q) for q in out["queries"]}
        rev = copy.deepcopy(self.mixed)
        rev["queries"] = rev["queries"][::-1]
        self.assertEqual({q["order"]: _j(q) for q in QS.decide_queries(self.gw, rev)["queries"]}, by_order)
        first = dict(self.mixed, queries=self.mixed["queries"][:1])
        self.assertEqual(_j(QS.decide_queries(self.gw, first)["queries"][0]), by_order[self.mixed["queries"][0]["order"]])

    def test_support_beyond_the_budget_is_irrelevant(self):
        changed = copy.deepcopy(self.mixed)
        for c in changed["support"]:
            if c["order"] > 5:
                c["observed"] = {t: (None if v is None else 10.0 * v + 3.0) for t, v in c["observed"].items()}
        self.assertEqual(_j(QS.decide_queries(self.gw, changed)), _j(QS.decide_queries(self.gw, self.mixed)))

    def test_batch_invalidity_is_a_global_refusal(self):
        observed = copy.deepcopy(self.req)
        observed["queries"][2]["observed"] = {"heart_rate_change": 1.0}
        overlap = copy.deepcopy(self.req)
        last = max(overlap["support"], key=lambda c: c["order"])
        last["end_s"] = overlap["queries"][4]["start_s"] + 1.0
        dup = copy.deepcopy(self.req)
        dup["queries"][1]["order"] = dup["queries"][0]["order"]
        for bad in (observed, overlap, dup):
            out = QS.decide_queries(self.gw, bad)
            self.assertTrue(out["global_refusal"])
            self.assertEqual(out["batch_verdict"], "REFUSE")
            self.assertTrue(all(q["verdict"] == "REFUSE" and q["prediction"] is None for q in out["queries"]))

    def test_nonfinite_output_refuses_only_that_query(self):
        real = self.eng.predict

        def poisoned(request):
            r = real(request)
            if any(q["order"] == self.req["queries"][2]["order"] for q in request["queries"]):
                for q in r["queries"]:
                    if q["order"] == self.req["queries"][2]["order"]:
                        q["coordinates"]["heart_rate_change"]["prediction"] = None
            return r

        with unittest.mock.patch.object(self.eng, "predict", side_effect=poisoned):
            out = QS.decide_queries(self.gw, self.req)
        self.assertEqual(out["queries"][2]["verdict"], "REFUSE")
        self.assertIn("NONFINITE_OUTPUT", out["queries"][2]["reasons"])
        self.assertIsNone(out["queries"][2]["prediction"])
        self.assertTrue(all(q["verdict"] != "REFUSE" for i, q in enumerate(out["queries"]) if i != 2))

    def test_mixed_validity_modalities_keep_per_target_decisions(self):
        out = QS.decide_queries(self.gw, self.req, {"refuse_unidentifiable_targets": True})
        for q in out["queries"]:
            withheld = {t for t, c in q["prediction"]["coordinates"].items() if c.get("withheld") == "REFUSE"}
            refused = {t for t, d in q["target_decisions"].items() if d["verdict"] == "REFUSE"}
            self.assertEqual(withheld, refused)

    def test_production_path_and_fingerprint_are_untouched(self):
        self.assertFalse(hasattr(G.EvidenceGateway, "decide_queries"))  # default interface unchanged
        import physiotrust.engine as eng_mod
        from pathlib import Path
        here = Path(eng_mod.__file__).parent
        fingerprinted = [*here.glob("*.py"), *here.glob("method/*.py")]
        self.assertFalse(any("interfaces" in p.parts for p in fingerprinted))


if __name__ == "__main__":
    unittest.main()
