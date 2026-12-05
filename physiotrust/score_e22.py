"""Fail-closed scorer for E22 (FREEZE_E22.md): re-derives the decision from the receipt; never trusts stored labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import campaign_e22 as C22
from . import e22_calibration as E22
from . import score_e20 as S20

PINNED_PROTOCOL_LF_SHA256 = "1445199c86876ce0e716e86e457d4cacabe06c94f1053f5e7150b503129070e4"


def score(receipt: dict, *, allow_fixture: bool = False) -> dict:
    problems = []
    mode = receipt.get("mode")
    if mode != "organizer_mount" and not (allow_fixture and mode == "synthetic_fixture"):
        return {"status": "refused", "problems": [f"mode:{mode}"]}
    if receipt.get("job_status") != "completed":
        problems.append(f"job_status:{receipt.get('job_status')}")
    if receipt.get("protocol_lf_sha256") != PINNED_PROTOCOL_LF_SHA256:
        problems.append("provenance_mismatch:protocol_lf_sha256")
    if receipt.get("code_sha256") != C22.code_manifest()["sha256"]:
        problems.append("provenance_mismatch:code_sha256 (score at the dispatched commit)")
    if int((receipt.get("extraction") or {}).get("eye_access_violations", 1)) != 0:
        problems.append("eye_access_violations")
    if mode == "organizer_mount" and not S20._valid_mounted_exclusion(receipt.get("cohort_exclusion")):
        problems.append("mounted_exclusion_proof_invalid")
    e22 = receipt.get("E22") or {}
    analysis = e22.get("analysis") or {}
    if e22.get("status") != "computed":
        problems.append(f"e22_status:{e22.get('status')}")
    st0 = receipt.get("stage0") or {}
    if analysis.get("stage0") != st0 or not st0.get("stage0_passed"):
        problems.append("stage0_mismatch_or_not_passed")
    if analysis.get("support_k") != E22.SUPPORT_K or analysis.get("query_from_position") != E22.QUERY_FROM:
        problems.append("design_constants_changed")
    derived = E22.decide(analysis)
    stored = (e22.get("decisions") or {}).get("primary_e22_status")
    if stored != derived["primary_e22_status"]:
        problems.append("primary_e22_status:stored_label_mismatch")
    prim = analysis.get("primary_person_disjoint_5fold") or {}
    return {"status": "scored" if not problems else "problems", "problems": problems, "decision": derived,
            "primary": (prim.get("contrasts") or {}).get("T1C_minus_T0C"), "arms": prim.get("arm_mean_concordance"),
            "pairs": prim.get("untied_fold_matched_pairs"), "participants": prim.get("n_participants"),
            "videos": prim.get("n_videos")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("receipt", type=Path)
    ap.add_argument("--allow-fixture", action="store_true")
    a = ap.parse_args(argv)
    r = score(json.loads(a.receipt.read_text(encoding="utf-8")), allow_fixture=a.allow_fixture)
    print(json.dumps(r, indent=1))
    return 0 if r["status"] == "scored" else 1


if __name__ == "__main__":
    raise SystemExit(main())
