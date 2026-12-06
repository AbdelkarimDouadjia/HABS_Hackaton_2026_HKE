"""Replay E25-B analyse() on the regenerated synthetic frame with a given checkout (R2 or R3).

Usage: python r3_replay.py <worktree> <workdir> <label>
The frame pickle is produced by make_frame.py in this same scratch folder (trusted, self-written).
"""
import sys, json, pickle, warnings
from pathlib import Path

wt, work, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(wt))
from physiotrust import campaign_e25b as C25

frame = pickle.load(open(work / "frame.pkl", "rb"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    an = C25.analyse(frame, mounted=False)
dec = C25.decide(an, mounted=False)
keep = ("wid", "isc", "session_fraction_ge80_rate", "ci95", "finite_availability", "useful_and_covered_rate",
        "useful_and_covered_numerator", "useful_and_covered_denominator", "useful_and_covered_rate_participant_balanced",
        "worst_modality_cov", "min_m_eff")
out = {
    "label": label, "query_key_sha256": an["query_key_sha256"], "sessions": an["sessions"], "queries": an["queries"],
    "arms": {a: {k: an["arms"][a].get(k) for k in keep} for a in C25.ALL_ARMS},
    "primary_advancement": {a: an["comparisons_vs_e19"][a].get("advancement_checks") for a in C25.PRIMARY_HOLM_ARMS},
    "primary_width_ratio_vs_e19": {a: an["comparisons_vs_e19"][a]["width_ratio"] for a in C25.PRIMARY_HOLM_ARMS},
    "decision": dec,
}
amend = an.get("simple_comparator_amendment")
if amend:
    out["simple_comparator_amendment"] = {
        "simple_comparator_valid": amend["simple_comparator_valid"],
        "ratios": {k: {"ratio": v["width_ratio"]["ratio"], "ci95": v["width_ratio"]["ci95"],
                       "tier": v["efficiency_inference_audit"]["width_tier"],
                       "keys_equal": v["query_level_matched_audit"].get("query_key_sets_exactly_equal")}
                   for k, v in amend["comparisons"].items()},
    }
(work / f"replay_{label}.json").write_text(json.dumps(C25._json_safe(out), indent=1, allow_nan=False))
print(json.dumps({"label": label, "decision": dec, "key": out["query_key_sha256"],
                  "LAG_wid": out["arms"]["LAGRANGIAN_CAPPED"]["wid"], "EQC_wid": out["arms"]["EQUAL_COORD_CAPPED"]["wid"]}, default=str))
