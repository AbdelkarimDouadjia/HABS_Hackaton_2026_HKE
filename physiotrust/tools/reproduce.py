"""External reviewer reproduction entrypoint for PhysioTrust (zero private HABS data required).

    python -m physiotrust.tools.reproduce                # verify evidence, print central tables, exercise gateway
    python -m physiotrust.tools.reproduce --skip-fit     # aggregate evidence & tables only (instant)

Distinguishes aggregate evidence reproduction (from physiotrust/evidence.json) from live engine execution on synthetic
data (physiotrust/synthetic.py). Authorized full-data reproduction uses physiotrust.cloud / physiotrust.campaign_e6_e7
on the organizer mount (/data).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

from threadpoolctl import threadpool_limits

from .. import engine as E
from .. import gateway as G
from .. import synthetic as S

PKG = Path(__file__).resolve().parent.parent


def _load_evidence() -> dict:
    doc = json.loads((PKG / "evidence.json").read_text(encoding="utf-8"))
    if doc.get("schema") != 1 or not isinstance(doc.get("claims"), list) or not doc["claims"]:
        raise RuntimeError("evidence.json schema or claims list is invalid")
    return doc


def print_tables(doc: dict) -> None:
    by_id = {c["id"]: c for c in doc["claims"]}
    print(f"=== PhysioTrust Aggregate Evidence Verification ({len(doc['claims'])} claims) ===")
    e3 = by_id["H100-EYEFREE-E3"]
    print(f"E3 Eye-Free Parity: {e3['parity']} | IDs={e3['population']['ids']} | "
          f"Queries={e3['population']['queries']} | Max |diff|={e3['max_abs_difference']:.2e} | "
          f"Eye violations={e3['extraction']['eye_access_violations']}")
    print()
    e4 = by_id["H100-EYEFREE-E4"]
    print(f"--- Table 1: Eye-Free H100 Calibration-Budget Frontier (E4 label: {e4['label']}, N={e4['ids']} IDs, exposed) ---")
    print(f"{'Slots':>5} | {'Usable':>6} | {'MAE':>8} | {'Cov90(P)':>8} | {'ISC90 Gain%':>11} | {'AURC Gain%':>10} | {'Rules(C/P/F)':>12}")
    for k in ("0", "1", "3", "5", "10"):
        b = e4["budgets"][k]
        r = b["rules"]
        rstr = f"{int(r['C_calibrated'])}/{int(r['P_personal'])}/{int(r['F_flag'])}"
        ig = f"{b['interval_gain90_percent']:+.3f}%" if b["interval_gain90_percent"] is not None else "n/a"
        ag = f"{b['aurc_gain_vs_random_percent']:+.3f}%" if b["aurc_gain_vs_random_percent"] is not None else "n/a"
        print(f"{k:>5} | {b['usable_support_mean']:>6.3f} | {b['mae']:>8.6f} | "
              f"{b['coverage90']['personal']:>8.4f} | {ig:>11} | {ag:>10} | {rstr:>12}")
    print()
    e5 = by_id["H100-EYEFREE-E5"]
    print("--- Table 2: Eye-Free H100 Leave-One-Cohort-Out Generalization (E5, shared stimuli) ---")
    for c, row in sorted(e5["cohorts"].items()):
        if row["status"] == "scored":
            print(f"Cohort {c}: scored | held_ids={row['held_ids']} | cold90={row['cold_start_global_coverage']['90']:.4f} | "
                  f"b5_pers90={row['budget5_coverage']['90/personal']:.4f} | "
                  f"gain90={row['personal_gain_isc90']:+.4f} CI95={row['personal_gain_ci95']}")
        else:
            print(f"Cohort {c}: {row['status']} (Day-2 protocol)")
    print()
    negs = [c for c in doc["claims"] if c.get("category") == "negative result"]
    print(f"--- Negative Results Preserved ({len(negs)}) ---")
    for c in negs:
        print(f"  - {c['id']}: {c['wording']}")


def exercise_gateway() -> dict:
    """Fit the real engine on synthetic data and verify Evidence-to-Decision Gateway contracts."""
    t0 = time.perf_counter()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        train = S.cohort(n_people=16, clips=24, seed=20261126)
        eng = E.Engine()
        eng.fit(train, instance_kind="caller_supplied")
        syn_eng = E.Engine()
        syn_eng.fit(train, instance_kind="synthetic_demonstration")
        alt_eng = E.Engine(cfg={"seed": 999999})
        alt_eng.fit(train, instance_kind="caller_supplied")
    new = S.cohort(n_people=2, clips=24, seed=20261127, id_prefix="rev")
    req = S.request_from(new, "rev000", 5)

    gw = G.EvidenceGateway(eng)
    gw_syn = G.EvidenceGateway(syn_eng)
    gw_alt = G.EvidenceGateway(alt_eng)

    checks = {
        "caller_frozen_b5_retain": gw.decide(req, {"max_calibration_percentile": 100.0})["verdict"],
        "caller_frozen_b3_exploratory": gw.decide(dict(req, budget=3))["verdict"],
        "synthetic_demo_capped_exploratory": gw_syn.decide(req, {"max_calibration_percentile": 100.0})["verdict"],
        "overridden_config_refused": gw_alt.decide(req)["verdict"],
        "overridden_config_zero_evidence": len(gw_alt.decide(req, {"require_frozen_config": False})["applicable_evidence"]),
        "eye_field_refused": gw.decide(dict(req, rest={"eye_signal": 1.0}))["refusal"]["error"],
        "guided_acquisition_refused": gw.decide(req, {"action": "guided_acquisition"})["refusal"]["error"],
    }
    expected = {
        "caller_frozen_b5_retain": "RETAIN",
        "caller_frozen_b3_exploratory": "EXPLORATORY",
        "synthetic_demo_capped_exploratory": "EXPLORATORY",
        "overridden_config_refused": "REFUSE",
        "overridden_config_zero_evidence": 0,
        "eye_field_refused": "EYE_DATA_REJECTED",
        "guided_acquisition_refused": "UNSUPPORTED_RESEARCH_ACTION",
    }
    if checks != expected:
        raise RuntimeError(f"Gateway reproduction mismatch: got {checks}, expected {expected}")
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n=== Live Synthetic Gateway Verification: ALL 7 CONTRACT CHECKS PASSED ({elapsed} s) ===")
    for k, v in checks.items():
        print(f"  [OK] {k}: {v}")
    return checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-fit", action="store_true", help="Only verify aggregate evidence and print tables")
    args = parser.parse_args(argv)
    doc = _load_evidence()
    print_tables(doc)
    if not args.skip_fit:
        exercise_gateway()
    return 0


if __name__ == "__main__":
    sys.exit(main())
