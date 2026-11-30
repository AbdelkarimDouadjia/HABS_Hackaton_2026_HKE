"""ECLIPSE end-to-end information-time audit of the feature-level engine and gateway (synthetic fixture).

Scope, stated so that a pass is not over-read:
- this is the feature-level request path (support clips with measured targets, queries without), not the raw
  extraction path (E17 covered prefix containment of the raw extractor on sampled recordings);
- the synthetic fixture supports the tested properties on this fixture only, not an unrestricted real-data guarantee;
- rest features are a declared request input: the engine cannot verify that they were recorded before the session.

What is held fixed: the permitted history (support slots 1..k at budget k, the rest features, the query's own metadata).
What is perturbed: information that is not available to a budget-k prediction of query 1 (later support slots, other
queries and their metadata, their timing). Future physiology cannot enter by construction: queries carry no targets
and support must end before the first query starts; both are refused (see the refusal tests below).
"""
from __future__ import annotations

import copy
import json
import unittest
import warnings

from threadpoolctl import threadpool_limits

from physiotrust import engine as E, gateway as G, synthetic as S

BUDGETS = (0, 1, 3, 5, 10)
VERDICT_RANK = {"RETAIN": 0, "FLAG_CAUTION": 1, "EXPLORATORY": 2, "REFUSE": 3}


def _j(o):
    return json.dumps(o, sort_keys=True, default=str)


class InformationTime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")
        with threadpool_limits(limits=1):
            cls.eng = E.Engine()
            cls.eng.fit(S.cohort(n_people=16, clips=24, seed=11))
            cls.gw = G.EvidenceGateway(cls.eng)
            cls.new = S.cohort(n_people=2, seed=12, id_prefix="new")
            cls.req = {k: S.request_from(cls.new, "new000", k, queries=6) for k in BUDGETS}

    def _later_unseen(self, req):
        r = copy.deepcopy(req)
        for i, q in enumerate(r["queries"][1:], 1):
            q["video"], q["theme"], q["category"] = f"unseen_v{i}", f"unseen_t{i}", "unseen_c"
            q["start_s"] += 500.0 * i
            q["end_s"] += 500.0 * i
        return r

    def test_query_outputs_do_not_depend_on_other_queries(self):
        for k in BUDGETS:
            full = self.req[k]
            alone = copy.deepcopy(full)
            alone["queries"] = full["queries"][:1]
            pf, pa, pm = (self.eng.predict(r) for r in (full, alone, self._later_unseen(full)))
            self.assertEqual(_j(pa["queries"][0]), _j(pf["queries"][0]), k)  # point, intervals, per-target fields
            self.assertEqual(_j(pm["queries"][0]), _j(pf["queries"][0]), k)
            for block in ("reliability", "assurance", "budget", "rest", "capability"):
                self.assertEqual(_j(pa[block]), _j(pf[block]), (k, block))
                self.assertEqual(_j(pm[block]), _j(pf[block]), (k, block))

    def test_support_beyond_the_budget_is_never_used(self):
        for k in (1, 3, 5):
            full = self.req[k]
            changed = copy.deepcopy(full)
            for c in changed["support"]:
                if c["order"] > k:
                    c["observed"] = {t: (None if v is None else 10.0 * v + 3.0) for t, v in c["observed"].items()}
            removed = copy.deepcopy(full)
            removed["support"] = [c for c in full["support"] if c["order"] <= k]
            self.assertTrue(any(c["order"] > k for c in full["support"]))  # the perturbation is real
            ref = _j(self.eng.predict(full))
            self.assertEqual(_j(self.eng.predict(changed)), ref, k)
            self.assertEqual(_j(self.eng.predict(removed)), ref, k)
            self.assertEqual(_j(self.gw.decide(changed)), _j(self.gw.decide(full)), k)

    def test_gateway_decision_is_request_scoped_and_only_downgrades(self):
        """Known property (ECLIPSE finding): unseen stimuli among *other* queries add request-level warnings, so the
        verdict for a seen-stimulus query can depend on what it is batched with. The coupling is conservative: it can
        only downgrade the decision, never upgrade it. Query-scoped decisions would remove it (owner decision)."""
        coupled = False
        for k in BUDGETS:
            full = self.req[k]
            alone = copy.deepcopy(full)
            alone["queries"] = full["queries"][:1]
            ga, gm = self.gw.decide(alone), self.gw.decide(self._later_unseen(full))
            self.assertEqual(_j(self.gw.decide(full)["target_decisions"]), _j(ga["target_decisions"]), k)
            self.assertGreaterEqual(VERDICT_RANK[gm["verdict"]], VERDICT_RANK[ga["verdict"]], k)
            coupled |= gm["verdict"] != ga["verdict"]
        self.assertTrue(coupled, "if this fails the coupling was removed: update the ECLIPSE record")

    def test_future_physiology_is_refused_by_construction(self):
        r = copy.deepcopy(self.req[5])
        r["queries"][0]["observed"] = {"heart_rate_change": 1.0}
        with self.assertRaises(E.EngineError) as e:
            self.eng.predict(r)
        self.assertEqual(e.exception.code, "QUERY_TARGETS_GIVEN")
        r = copy.deepcopy(self.req[5])
        last = max(r["support"], key=lambda c: c["order"])
        last["end_s"] = r["queries"][0]["start_s"] + 1.0
        with self.assertRaises(E.EngineError) as e:
            self.eng.predict(r)
        self.assertIn(e.exception.code, {"QUERY_BEFORE_SUPPORT_END", "INVALID_CHRONOLOGY"})


if __name__ == "__main__":
    unittest.main()
