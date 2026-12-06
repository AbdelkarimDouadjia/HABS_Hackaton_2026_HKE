"""Priority One witnesses against an unmodified checkout. Usage: python witness_p1.py <worktree>"""
import sys, json, math, inspect
import numpy as np
sys.path.insert(0, sys.argv[1])
from physiotrust import campaign_e25b as C25, score_e25b as S, receipt_contract as RC

out = {}
J = 10
# W1: ten requested coordinates; 9 observed+valid+covered; coord 9 missing outcome AND invalid scale.
err = np.full((1, J), 0.5); err[0, 9] = np.nan
sig = np.ones((1, J)); sig[0, 9] = np.nan
scale = np.ones(J); caps = np.full(J, 10.0)
rec = C25._eval_arm_session_e25b(err, sig, scale, 2.0, np.ones(J), {}, ["k0"], caps_b=caps, budget_W=1e6,
                                 report_units=np.ones(J), effective_threshold_tagged=2.0, cal_state="FINITE_RANK_Q")
out["W1_useful_cert_defect"] = {
    "useful_joint": bool(rec["useful_joint"][0]), "useful_cert": bool(rec["useful_cert"][0]),
    "issued_cert": bool(rec["issued_cert"][0]), "within_budget": bool(rec["within_budget"][0]),
    "wid_q_finite": bool(np.isfinite(rec["wid_q"][0])), "formal_joint": bool(rec["formal_joint"][0]),
    "useful_joint_strict": bool(rec["useful_joint_strict"][0]),
    "useful_cells": int(rec["useful_cell"].sum()), "abst_cells": int(rec["abst_cell"].sum()),
    "reproduced": bool(rec["useful_joint"][0] and not rec["useful_cert"][0] and not np.isfinite(rec["wid_q"][0])),
}
# W2: paired efficiency point vs bootstrap eligibility (zero numerator).
num = np.array([0.0, 2.0, 2.0]); den = np.array([1.0, 1.0, 1.0])
boot = np.tile(np.arange(3), (200, 1))  # identity resamples: bootstrap mean must equal point estimate
st = C25._paired_efficiency_stats(num, den, boot)
out["W2_paired_efficiency_mask"] = {"point_ratio": st["ratio"], "boot_ci95": st["ci95"], "n_pairs": st["n_pairs"],
                                    "reproduced": bool(st["ratio"] is not None and st["ci95"][0] is not None and abs(st["ratio"] - st["ci95"][0]) > 1e-9)}
# W3: query-key intersection silently accepts unequal key sets.
cv = {"q_wid_map": {"a": 1.0, "b": 1.0}, "q_coord_fin_map": {"a": np.ones(J, bool), "b": np.ones(J, bool)}, "wid": np.array([1.0])}
bv = {"q_wid_map": {"a": 2.0, "c": 2.0}, "q_coord_fin_map": {"a": np.ones(J, bool), "c": np.ones(J, bool)}, "wid": np.array([2.0])}
qa = C25.build_query_level_matched_audit(cv, bv)
out["W3_key_intersection"] = {"all_eligible_query_keys_count": qa["all_eligible_query_keys_count"],
                              "flags": {k: v for k, v in qa.items() if "flag" in k},
                              "reproduced": bool(qa["all_eligible_query_keys_count"] == 1 and not any("equal" in k for k in qa))}
# W4: mounted-mode scorer provenance call signature.
sig_v = inspect.signature(RC.verify_trusted_provenance)
src = inspect.getsource(S.score)
out["W4_scorer_mounted_provenance_call"] = {
    "verify_trusted_provenance_params": list(sig_v.parameters),
    "scorer_passes_expected_receipt_sha256_kw": "expected_receipt_sha256=" in src,
    "reproduced": ("expected_receipt_sha256" not in sig_v.parameters) and ("expected_receipt_sha256=" in src),
}
try:
    RC.verify_trusted_provenance({}, expected_campaign="E25B", expected_protocol_lf_sha256="x", expected_code_sha256="y",
                                 expected_scorer_revision=S.SCORER_REVISION, expected_receipt_sha256="z")
    out["W4_scorer_mounted_provenance_call"]["call_result"] = "no_exception"
except TypeError as e:
    out["W4_scorer_mounted_provenance_call"]["call_result"] = f"TypeError: {e}"
print(json.dumps(out, indent=1, default=str))
