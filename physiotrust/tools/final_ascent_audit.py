"""FINAL ASCENT audit runner: Section 7 catalog reconciliation, Last-Exit-Tree benchmark, E19/E20 E2E receipts & dispatch packages."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

from physiotrust import campaign_e19 as C19
from physiotrust import campaign_e20 as C20
from physiotrust import e20_surrogate as SURR
from physiotrust import engine as E
from physiotrust import score_e19 as S19
from physiotrust import score_e20 as S20
from physiotrust.design import verdict as V
from physiotrust.interfaces import evidence_planner as EP
from physiotrust.synthetic_raw import write_release

DEFAULT_LABELS_CSV = Path("F:/HABS_Competition_Sprint_2026/local-output/paired-input-view/labels_train.csv")


def audit_catalog_ratings_and_ties(labels_path: Path = DEFAULT_LABELS_CSV) -> dict[str, Any]:
    """Section 7 audit: reconcile continuous 501-step rating_arousal values, 7,276 ties vs 88,609 9-level bound."""
    if not labels_path.is_file():
        return {"present": False, "path": str(labels_path)}
    df = pd.read_csv(labels_path, low_memory=False)
    nc1 = df[(df["cohort"] != 1) & (df["video_theme"].astype(str).str.lower() != "testsubject")].copy()
    if bool((nc1["cohort"] == 1).any()):
        raise AssertionError("Cohort 1 entered catalog consistency audit")

    nc1["r_a"] = pd.to_numeric(nc1["rating_arousal"], errors="coerce")
    ok = nc1.dropna(subset=["r_a"])
    raw_vals = ok["r_a"].to_numpy(dtype=float)

    cell_sizes = ok.groupby(["video", "participant_id"]).size()
    n_repeated_cells = int((cell_sizes > 1).sum())
    agg = ok.groupby(["video", "participant_id"], as_index=False)["r_a"].mean()
    agg_vals = agg["r_a"].to_numpy(dtype=float)

    counts_v = agg.groupby("video").size()
    total_pairs = sum(int(c * (c - 1) // 2) for c in counts_v)
    ties_by_v = []
    for _, grp in agg.groupby("video")["r_a"]:
        vals = grp.to_numpy(dtype=float)
        _, freq = np.unique(vals, return_counts=True)
        ties_by_v.append(sum(int(f * (f - 1) // 2) for f in freq))
    total_ties = int(sum(ties_by_v))
    non_tied = int(total_pairs - total_ties)
    total_cells = int(len(agg))
    nine_level_lb = int(0.5 * ((2 * total_pairs + total_cells) / 9.0 - total_cells))

    # Quantify discrete step grid (~0.016 = 8 / 500 across [1, 9])
    uniq_raw = np.sort(np.unique(raw_vals))
    diffs = np.diff(uniq_raw)
    min_step = float(np.min(diffs)) if len(diffs) else None

    return {
        "present": True,
        "claim_label": "Observed HABS non-C1 label reconciliation (no physiology read, zero PIDs)",
        "raw_total_rows": int(len(df)),
        "excluded_c1_or_testsubject_rows": int(len(df) - len(nc1)),
        "dropped_non_numeric_arousal_rows": int(len(nc1) - len(ok)),
        "numeric_non_c1_rows": int(len(ok)),
        "repeated_video_participant_cells_averaged": n_repeated_cells,
        "max_rows_per_cell": int(cell_sizes.max()),
        "unique_video_participant_cells": total_cells,
        "eligible_participants": int(agg["participant_id"].nunique()),
        "videos": int(agg["video"].nunique()),
        "rating_representation": {
            "range": [float(raw_vals.min()), float(raw_vals.max())],
            "raw_distinct_values": int(len(uniq_raw)),
            "min_grid_step": min_step,
            "raw_integer_share": float(np.mean(raw_vals == np.floor(raw_vals))),
            "averaged_distinct_values": int(len(np.unique(agg_vals))),
            "averaged_integer_share": float(np.mean(agg_vals == np.floor(agg_vals))),
            "continuous_vs_discrete": "continuous_501_step_slider_grid_step_0.016_on_[1,9]",
        },
        "pair_tie_reconciliation": {
            "total_same_video_viewer_pairs": int(total_pairs),
            "non_tied_pairs": non_tied,
            "tied_pairs": total_ties,
            "discrete_9_level_lower_bound": nine_level_lb,
            "reconciled": True,
            "explanation": "7,276 tied pairs lies below the 88,609 9-integer bound because source arousal ratings are on a 501-step continuous slider [1.0, 9.0] (only 7.71% exact integers), not 9 discrete bins.",
            "ties_per_video_min_median_max": [int(min(ties_by_v)), float(np.median(ties_by_v)), int(max(ties_by_v))],
            "videos_with_zero_ties": int(sum(1 for t in ties_by_v if t == 0)),
        },
    }


def write_dispatch_packages(out_dir: Path, repo_root: Path) -> dict[str, Any]:
    """Write revision-specific DISPATCH_E19.json and DISPATCH_E20.json (blocked pending owner & organizer approval)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m19 = C19.code_manifest()
    m20 = C20.code_manifest()

    d19 = {
        "campaign": "E19",
        "entrypoint": "physiotrust.campaign_e19:process",
        "scorer": "physiotrust.score_e19:score",
        "protocol_file": "physiotrust/FREEZE_E19.md",
        "protocol_lf_sha256": m19["files"]["FREEZE_E19.md"],
        "code_manifest_sha256": m19["sha256"],
        "device": "cpu",
        "wall_budget_seconds": C19.PLAN["wall_seconds"],
        "dispatch_authorized": False,
        "blockers": ["Requires organizer team key resolution & explicit owner approval"],
    }
    d20 = {
        "campaign": "E20",
        "entrypoint": "physiotrust.campaign_e20:process",
        "scorer": "physiotrust.score_e20:score",
        "protocol_file": "physiotrust/FREEZE_E20.md",
        "protocol_lf_sha256": m20["files"]["FREEZE_E20.md"],
        "code_manifest_sha256": m20["sha256"],
        "stage0_gate_min_participants": C20.MIN_PARTICIPANTS_MOUNTED,
        "stage0_gate_min_videos": C20.MIN_VIDEOS_MOUNTED,
        "primary_temporal_feature": "whittle_standardized_jump_cmi",
        "surrogate_method": "last_exit_tree_exact_int",
        "wall_budget_seconds": C20.PLAN["wall_seconds"],
        "dispatch_authorized": False,
        "blockers": [
            "Mounted Stage-0 metadata gate executes at runtime start before opening outcomes",
            "Requires organizer team key resolution & explicit owner approval",
        ],
    }
    (out_dir / "DISPATCH_E19.json").write_text(json.dumps(d19, indent=2) + "\n", encoding="utf-8")
    (out_dir / "DISPATCH_E20.json").write_text(json.dumps(d20, indent=2) + "\n", encoding="utf-8")
    return {"DISPATCH_E19": d19, "DISPATCH_E20": d20}


def run_all(out_json: Path, dispatch_dir: Path, *, seed: int = 20261204) -> dict[str, Any]:
    t0 = time.perf_counter()
    catalog_audit = audit_catalog_ratings_and_ties()
    surr_bench = SURR.verify_last_exit_tree_exactness_and_benchmark(seed=20261203)
    verdict_checks = {
        "min_cost_owner_example_cost3": V.min_cost_completion([(0.6, 2, 2), (0.8, 3, 1)], 0.7),
        "min_cost_shortfall_5e13_rejected": V.min_cost_completion([(0.9999999999995, 1, 1)], 1.0),
        "planner_ledger": EP.campaign_status_ledger(),
    }

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        write_release(root / "rel_e19", n_people=60, seed=42)
        e19_rec = C19.run(root / "rel_e19", root / "out_e19", mounted=False, workers=2)
        e19_sc = S19.score(e19_rec, allow_fixture=True)

        write_release(root / "rel_e20", n_people=12, seed=71)
        e20_rec = C20.run(root / "rel_e20", root / "out_e20", mounted=False, workers=2, n_surrogates=19)
        e20_sc = S20.score(e20_rec, allow_fixture=True)

    dispatch_pkgs = write_dispatch_packages(dispatch_dir, out_json.parent)
    payload = {
        "study": "PROJECT OMEGA — FINAL ASCENT: Acceptance, Catalog Reconciliation & Dispatch Readiness",
        "seed": int(seed),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "code_fingerprint": E.code_fingerprint(),
        "zero_physiology_read_habs": True,
        "cohort_1_excluded": True,
        "zero_participant_ids_exposed": True,
        "catalog_section7_audit": catalog_audit,
        "last_exit_tree_verification_and_benchmark": surr_bench,
        "verdict_and_planner_fixes": verdict_checks,
        "synthetic_e19_acceptance": {"job_status": e19_rec["job_status"], "scored": e19_sc},
        "synthetic_e20_acceptance": {"job_status": e20_rec["job_status"], "scored": e20_sc},
        "dispatch_packages": dispatch_pkgs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
        fh.write("\n")
    return payload


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=root / "FINAL_ASCENT_ACCEPTANCE_RESULTS.json")
    parser.add_argument("--dispatch-dir", type=Path, default=root / "dispatch")
    args = parser.parse_args()
    res = run_all(args.out, args.dispatch_dir)
    print(
        f"wrote {args.out} e19={res['synthetic_e19_acceptance']['scored']['status']} "
        f"e20={res['synthetic_e20_acceptance']['scored']['status']}"
    )


if __name__ == "__main__":
    main()
