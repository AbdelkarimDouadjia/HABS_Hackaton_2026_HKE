"""Read-only E25-B Revision 2 width-scale diagnostic on the regenerated synthetic frame.

Instruments (does not alter) campaign_e25b.analyse by wrapping helper calls, then
writes per-fold fitted budgets/caps/scales/q_fit_ref/CAL thresholds/saturation and
per-coordinate widths per arm in the common reporting unit, plus matched paired
comparisons of every arm against every other on identical query keys.

Usage: python diag_scale.py <worktree> <workdir>
"""
import sys, json, math, pickle, hashlib, warnings
from pathlib import Path
import numpy as np

wt, work = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(wt))
from physiotrust import campaign_e25b as C25, campaign_e19 as C19, engine as E

frame = pickle.load(open(work / "frame.pkl", "rb"))
J = C25.J
CALL_ORDER = ["E19_INCUMBENT", "B_SIMPLE_UNCAPPED", "EQUAL_COORD_CAPPED", "EQUAL_MOD_CAPPED",
              "E25B_SIMPLE_QUANTILE_CAPPED", "LAGRANGIAN_CAPPED", "E25B_MILP_CAPPED_NESTED",
              "NC_INVERTED_CAPPED", "SATURATION_MILP_CMAX"]

state = {"stage": None, "fold": -1}
folds = []          # per-fold fit params
cal_ratio = []      # per-fold CAL err/sg arrays
eval_log = {a: [] for a in CALL_ORDER}
agg_vecs = {}
_counter = {"n": 0}

orig_fit = C25.fit_tail_caps_and_milp_params
def fit_wrap(fit, cfg, **kw):
    state["stage"] = "fit"
    fp = orig_fit(fit, cfg, **kw)
    state["stage"] = "cal"; state["fold"] += 1
    folds.append(fp); cal_ratio.append([])
    return fp
C25.fit_tail_caps_and_milp_params = fit_wrap

orig_jms = C19.joint_max_score
def jms_wrap(err, sig, c):
    if state["stage"] == "cal":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cal_ratio[-1].append(np.asarray(err, float) / np.asarray(sig, float))
    return orig_jms(err, sig, c)
C19.joint_max_score = jms_wrap

orig_eval = C25._eval_arm_session_e25b
def eval_wrap(err, sig, scale, q_cal, units, support_audit, q_keys=None, **kw):
    if kw.get("report_units") is None:  # negative-control audits outside the fold loop
        return orig_eval(err, sig, scale, q_cal, units, support_audit, q_keys, **kw)
    arm = CALL_ORDER[_counter["n"] % len(CALL_ORDER)]; _counter["n"] += 1
    rec = orig_eval(err, sig, scale, q_cal, units, support_audit, q_keys, **kw)
    sig_a = np.broadcast_to(np.asarray(sig, float), np.asarray(err).shape)
    ru = np.asarray(kw.get("report_units"), float)
    tag = kw.get("effective_threshold_tagged")
    caps = kw.get("caps_b")
    # recompute hw_op identically for per-coordinate diagnostics
    if rec["is_infinite"]:
        hw = np.full_like(sig_a, np.inf)
    elif rec["saturated_at_cmax"]:
        hw = np.broadcast_to(np.asarray(caps, float)[None, :], sig_a.shape).astype(float)
    else:
        qn = float(tag) if isinstance(tag, (int, float)) and not isinstance(tag, bool) else float(q_cal)
        hw = qn * sig_a * np.asarray(scale, float)[None, :]
        if caps is not None:
            hw = np.minimum(hw, np.asarray(caps, float)[None, :])
    sat = (np.isclose(hw, np.asarray(caps, float)[None, :]) if caps is not None else np.zeros_like(hw, bool))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = np.asarray(err, float) / (sig_a * np.asarray(scale, float)[None, :])
    drv = np.full(z.shape[0], -1)
    okq = np.isfinite(z).any(axis=1)
    drv[okq] = np.nanargmax(np.where(np.isfinite(z[okq]), z[okq], -np.inf), axis=1)
    eval_log[arm].append({"fold": state["fold"], "hw_rep": hw * ru[None, :], "sat": sat, "driver": drv,
                          "keys": list(rec["q_keys"]), "wid_q": rec["wid_q"], "useful": rec["useful_joint"],
                          "useful_cert": rec["useful_cert"], "ru": ru})
    return rec
C25._eval_arm_session_e25b = eval_wrap

orig_agg = C25._aggregate_arm
_agg_n = {"n": 0}
AGG_ORDER = list(C25.ALL_ARMS)
def agg_wrap(*a, **k):
    s, v = orig_agg(*a, **k)
    agg_vecs[AGG_ORDER[_agg_n["n"]]] = (s, v); _agg_n["n"] += 1
    return s, v
C25._aggregate_arm = agg_wrap

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    an = C25.analyse(frame, mounted=False)

ref = json.load(open(wt / "research/challenger_neon/RESULTS.json"))["local_e25b_60bdf"]["E25B"]["analysis"]
parity = {a: {"replayed": an["arms"][a]["wid"], "recorded": ref["arms"][a]["wid"],
              "abs_diff": abs(an["arms"][a]["wid"] - ref["arms"][a]["wid"])} for a in C25.ALL_ARMS}
parity_key = {"replayed": an["query_key_sha256"], "recorded": ref["query_key_sha256"]}

T = list(E.TARGETS)
mod_of = {j: m for m, idx in C25.MODALITY_INDICES.items() for j in idx}

fold_out = []
for f, fp in enumerate(folds):
    r = np.vstack(cal_ratio[f]) if cal_ratio[f] else np.empty((0, J))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qs = {f"q{int(p*100)}": np.nanquantile(r, p, axis=0).tolist() for p in (0.5, 0.8, 0.95, 0.99)}
        zero_frac = np.nanmean(np.where(np.isfinite(r), (np.abs(r) < 1e-9).astype(float), np.nan), axis=0).tolist()
    cal_arms = {}
    for a in CALL_ORDER:
        rows = [x for x in eval_log[a] if x["fold"] == f]
        if not rows:
            continue
        hw = np.vstack([x["hw_rep"] for x in rows]); sat = np.vstack([x["sat"] for x in rows])
        drv = np.concatenate([x["driver"] for x in rows])
        cal_arms[a] = {"report_units": rows[0]["ru"].tolist(),
                       "mean_full_width_rep_by_coord": np.nanmean(2 * np.where(np.isfinite(hw), hw, np.nan), axis=0).tolist(),
                       "saturated_cell_share_by_coord": sat.mean(axis=0).tolist(),
                       "driver_coord_share": np.bincount(drv[drv >= 0], minlength=J).astype(float).__truediv__(max(1, (drv >= 0).sum())).tolist()}
    fc = {a: next((x for x in an["arms"][a]["fold_cal_records"] if x["fold"] == f), None) for a in CALL_ORDER}
    fold_out.append({
        "fold": f, "q_fit_ref": float(fp["q_fit_ref"]), "W_fit": float(fp["W_fit"]), "tau_stop": float(fp["tau_stop"]),
        "c": fp["c"].tolist(), "bar_sig": fp["bar_sig"].tolist(), "w_star": fp["w_star"].tolist(), "w_simple": fp["w_simple"].tolist(),
        "b_ref": fp["b_ref"].tolist(),
        "matched_scales": {k: v.tolist() for k, v in fp["matched_scales"].items()},
        "matched_caps": {k: v.tolist() for k, v in fp["matched_caps"].items()},
        "matched_cmax": fp["matched_cmax"],
        "cal_err_over_sigma_quantiles": qs, "cal_err_over_sigma_zero_share": zero_frac,
        "cal_records": {a: ({k: fc[a][k] for k in ("cal_state", "m_eff", "effective_threshold_tagged", "is_infinite") if k in fc[a]} | {"saturated_at_cmax": fc[a].get("saturated_at_cmax"), "k_rank": fc[a].get("k_rank"), "feasible_bags_F": fc[a].get("feasible_bags_F"), "max_finite_cal_score_diagnostic": fc[a].get("max_finite_cal_score_diagnostic")}) if fc[a] else None for a in CALL_ORDER},
        "held": cal_arms,
    })

# common-key, common-mask pairwise comparisons (participant-cluster bootstrap reused from campaign)
n_p = len(agg_vecs["E19_INCUMBENT"][1]["wid"])
rng_b = np.random.default_rng(C25.SEED)
boot = rng_b.integers(0, n_p, size=(C25.BOOT, n_p))
def cmp(a, b):
    sa, va = agg_vecs[a]; sb, vb = agg_vecs[b]
    keys_a, keys_b = set(va["q_wid_map"]), set(vb["q_wid_map"])
    c = C25.build_matched_comparison(sa, sb, va, vb, boot)
    return {"key_sets_equal": keys_a == keys_b, "n_keys": len(keys_a),
            "width_ratio": c["width_ratio"], "tier": c["efficiency_inference_audit"]["width_tier"],
            "matched_query_level": c["query_level_matched_audit"]["matched_query_level_width"],
            "common_finite_queries": c["query_level_matched_audit"]["common_finite_query_keys_count"]}
pairs = [("LAGRANGIAN_CAPPED", "EQUAL_COORD_CAPPED"), ("LAGRANGIAN_CAPPED", "EQUAL_MOD_CAPPED"),
         ("EQUAL_COORD_CAPPED", "E19_INCUMBENT"), ("EQUAL_MOD_CAPPED", "E19_INCUMBENT"),
         ("EQUAL_MOD_CAPPED", "EQUAL_COORD_CAPPED"), ("LAGRANGIAN_CAPPED", "E19_INCUMBENT"),
         ("E25B_SIMPLE_QUANTILE_CAPPED", "E19_INCUMBENT"), ("B_SIMPLE_UNCAPPED", "E19_INCUMBENT")]
pairwise = {f"{a}__vs__{b}": cmp(a, b) for a, b in pairs}

arm_table = {a: {k: an["arms"][a].get(k) for k in ("wid", "isc", "session_fraction_ge80_rate", "ci95", "finite_availability",
                                                   "useful_and_covered_rate_participant_balanced", "worst_modality_cov",
                                                   "wid_by_modality", "cov_by_modality", "width_by_coordinate", "infinite_cal_folds")}
             for a in C25.ALL_ARMS}
out = {"evidence_class": "Synthetic (write_release n_people=60 seed=42), local replay, not organizer data",
       "code_sha": "fe88c837e1e7324dd9ad70283ab7fd8ed2b7b8aa", "targets": T, "modality_of_coord": [mod_of[j] for j in range(J)],
       "parity_vs_recorded_RESULTS": parity, "query_key_parity": parity_key, "arm_table": arm_table,
       "folds": fold_out, "pairwise_common_key": pairwise, "decision_replayed": C25.decide(an, mounted=False)}
(work / "diag_scale.json").write_text(json.dumps(C25._json_safe(out), indent=1, allow_nan=False))
print(json.dumps({k: v for k, v in parity.items()}, indent=0)); print(parity_key)
