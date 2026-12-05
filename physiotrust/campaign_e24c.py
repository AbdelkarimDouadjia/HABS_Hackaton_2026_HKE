"""Campaign E24C: response-scale-invariant individual stimulus ordering (FREEZE_E24C.md, Part M). Generated from
campaign_e23c (itself from campaign_e22) by guarded
substitution (gating, exclusion, extraction and receipts unchanged); only the analysis stage, decision and names differ.

E20 original docstring follows.
Campaign E20: higher-order temporal EEG syntax & individual emotional arousal concordance.

FREEZE_E20.md. Runs Stage 0 metadata gate before opening outcomes, streaming eye-free extraction through
physiotrust/raw guardrails, training-only microstates, T0-T3 + matched Last-Exit-Tree surrogate control
T3_SURR, same-fold concordance, and zero-self-pair crossed U-statistic bootstrap.
Outputs aggregates only; `_write` refuses participant codes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

from . import cloud
from . import e20_temporal as E20T
from . import e22_calibration as E22
from . import e24c_ordinal as E24C
from . import receipt_contract as RC
from .raw import cohort_filter as C
from .raw import extract as X
from .raw import full_data as F

HERE = Path(__file__).resolve().parent
REPORT = "physiotrust_e24c_study.json"
COVERAGE = "PHYSIOTRUST_E24C_COVERAGE.json"
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
PLAN = {"wall_seconds": 3300, "extraction_seconds": 1500, "analysis_seconds": 1500, "finalize_seconds": 90}
WORKERS = 8
MIN_PARTICIPANTS_MOUNTED = 150
MIN_VIDEOS_MOUNTED = 200
PRACTICAL_MARGIN = E20T.PRACTICAL_MARGIN


def code_manifest() -> dict:
    """Platform-independent (POSIX-sorted) LF SHA-256 manifest (E24C run)."""
    files = [
        *HERE.glob("*.py"),
        *HERE.glob("method/*"),
        *HERE.glob("raw/*"),
        HERE / "FREEZE_E20.md",
        HERE / "FREEZE_E22.md",
        HERE / "FREEZE_E23C.md",
        HERE / "FREEZE_E24C.md",
        HERE / "capabilities.json",
    ]
    digest = {
        p.relative_to(HERE).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in files
        if p.is_file() and p.suffix in {".py", ".json", ".md"}
    }
    whole = hashlib.sha256("".join(f"{k}\t{digest[k]}\n" for k in sorted(digest)).encode()).hexdigest()
    return {"files": digest, "sha256": whole}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    return obj


def decide(a: dict[str, Any]) -> dict[str, Any]:
    """Frozen FREEZE_E20 advancement decision rules (T3 - T2 > 0 CI & >= 0.01 margin, vs surrogate)."""
    stage0_ok = bool((a.get("stage0") or {}).get("stage0_passed", False))
    prim = a.get("primary_person_disjoint_5fold") or {}
    c_node = (prim.get("contrasts") or {}).get("T3_minus_T2") or {}
    s_node = (prim.get("contrasts") or {}).get("T3_SURR_minus_T2") or {}
    d_node = (prim.get("contrasts") or {}).get("paired_real_minus_surr_differential") or {}
    n_pairs = prim.get("untied_fold_matched_pairs", 1)

    mean_dc = c_node.get("mean")
    ci = c_node.get("ci95") or [None, None]
    surr_ci = s_node.get("ci95") or [None, None]
    diff_ci = d_node.get("ci95") or [None, None]

    if not stage0_ok:
        label = "rejected_stage0_gate"
        category = "insufficient_eligible_data"
    elif mean_dc is None or ci[0] is None or ci[1] is None or (isinstance(n_pairs, int) and n_pairs < 1):
        label = "insufficient_data"
        category = "insufficient_eligible_data"
    elif surr_ci[0] is None or diff_ci[0] is None:
        label = "surrogate_control_missing"
        category = "control_failure"
    elif surr_ci[0] > 0.0:
        label = "surrogate_control_failed_positive"
        category = "control_failure"
    else:
        practical_met = mean_dc >= PRACTICAL_MARGIN
        stat_pos = ci[0] > 0.0
        beats_surr = diff_ci[0] > 0.0
        if practical_met and stat_pos and beats_surr:
            label = "t3_higher_order_supported"
            category = "practical_positive_gain_supported"
        elif stat_pos and not beats_surr:
            label = "t3_not_above_markov1_surrogate"
            category = "gain_not_established"
        elif ci[1] < PRACTICAL_MARGIN:
            label = "practical_gain_excluded"
            category = "practical_gain_excluded"
        else:
            label = "inconclusive_precision"
            category = "inconclusive_precision"

    return {
        "primary_e20_status": label,
        "decision_category": category,
        "stage0_passed": stage0_ok,
        "surr_null_passed": bool(stage0_ok and mean_dc is not None and ci[0] is not None and surr_ci[0] is not None and surr_ci[0] <= 0.0),
        "practical_margin": PRACTICAL_MARGIN,
        "t3_minus_t2_mean": mean_dc,
        "t3_minus_t2_ci95_lo": ci[0],
        "t3_minus_t2_ci95_hi": ci[1],
        "t3_surr_minus_t2_ci95_lo": surr_ci[0],
        "real_minus_surr_ci95_lo": diff_ci[0],
    }


def stage_analysis_e20(payload: tuple[Any, int, dict[str, Any]], path: str) -> None:
    """Top-level multiprocessing worker running the bounded E24C ordinal analysis."""
    trials_extracted, n_surrogates, stage0_report = payload
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            analysis = E24C.evaluate_e24c(trials_extracted, seed=20261204)
            analysis["stage0"] = stage0_report
            decisions = E24C.decide_mounted(analysis)
            out_d = {"status": "computed", "analysis": analysis, "decisions": decisions}
        except Exception as err:  # noqa: BLE001
            out_d = {"status": "failed", "error": type(err).__name__}
    Path(path).write_text(json.dumps(_json_safe(out_d), allow_nan=False), encoding="utf-8")


def run(
    data_dir,
    out_dir,
    *,
    mounted: bool,
    workers: int = WORKERS,
    min_participants: int | None = None,
    min_videos: int | None = None,
    n_surrogates: int = E20T.DEFAULT_N_SURROGATES,
) -> dict[str, Any]:
    """End-to-end E20 runner: Stage 0 metadata gate -> streaming extraction -> T0..T3 ladder + crossed inference."""
    started = time.monotonic()
    deadline = started + PLAN["wall_seconds"]
    root, out = Path(data_dir).resolve(strict=True), Path(out_dir).resolve()
    if mounted != (root == cloud.MOUNT):
        raise ValueError("the organizer mount is read only in mounted mode, and mounted mode reads only the mount")
    if out.is_relative_to(root):
        raise ValueError("output must lie outside the input tree")
    out.mkdir(parents=True, exist_ok=True)
    if (out / REPORT).exists():
        raise FileExistsError("use a fresh output directory")

    min_p = MIN_PARTICIPANTS_MOUNTED if min_participants is None else int(min_participants)
    min_v = MIN_VIDEOS_MOUNTED if min_videos is None else int(min_videos)
    if mounted:
        if min_p < MIN_PARTICIPANTS_MOUNTED or min_v < MIN_VIDEOS_MOUNTED:
            raise ValueError(
                f"Mounted E20 forbids lowering Stage-0 thresholds below "
                f"min_participants={MIN_PARTICIPANTS_MOUNTED}, min_videos={MIN_VIDEOS_MOUNTED}"
            )
    elif min_participants is None:
        min_p, min_v = 8, 8

    cfg = cloud.config()
    manifest = code_manifest()
    receipt: dict[str, Any] = {
        "contract_version": RC.CONTRACT_VERSION,
        "study": "PhysioTrust Campaign E24C (response-scale-invariant individual stimulus ordering; physiology increment)",
        "mode": "organizer_mount" if mounted else "synthetic_fixture",
        "protocol_lf_sha256": manifest["files"]["FREEZE_E24C.md"],
        "code_sha256": manifest["sha256"],
        "code_files": manifest["files"],
        "job_status": "started",
        "device": "cpu",
        "versions": cloud._versions(),
        "effective_cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    }
    cloud._write(out / REPORT, receipt)

    excluded, cohort_evidence = C.mounted_exclusions(root) if mounted else (frozenset(), {"fixture": True})
    recordings_meta, released_meta, _ = E20T.inventory_metadata_only(root, excluded)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings_meta):
        raise ValueError("Protected or ambiguous cohort entered E20 Stage 0")

    tasks_meta = sorted(recordings_meta, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    stage0_report, eligible_meta = E20T.stage0_metadata_audit(
        tasks_meta, cfg, min_participants=min_p, min_videos=min_v
    )
    receipt["stage0"] = stage0_report
    receipt |= {
        "cohort_exclusion": cohort_evidence,
        "inventory": released_meta,
        "declared_streams": F.channels(eligible_meta),
    }

    if not stage0_report["stage0_passed"]:
        receipt["E24C"] = {"status": "rejected_before_outcomes", "analysis": {"stage0": stage0_report}, "decisions": E24C.decide_mounted({"stage0": stage0_report})}
        receipt["job_status"] = "stage0_rejected"
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        cloud._write(out / REPORT, receipt)
        cloud._write(out / COVERAGE, {"status": "stage0_rejected", "stage0": stage0_report, "inventory": released_meta})
        sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
        (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
        return receipt

    # Parse numeric ratings strictly AFTER Stage 0 metadata gate passes
    recordings, released, _ = X.inventory(root, excluded, prospective=False)
    if any(C.cohort(r.trials[0]["cohort"]) in {None, "1"} for r in recordings):
        raise ValueError("Protected or ambiguous cohort entered E20 extraction")
    eligible_keys = {(str(r.trials[0]["participant_id"]), int(r.trials[0]["day"])) for r in eligible_meta}
    eligible_tasks = sorted(
        [r for r in recordings if (str(r.trials[0]["participant_id"]), int(r.trials[0]["day"])) in eligible_keys],
        key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest(),
    )
    receipt["inventory"] = released
    receipt["outcome_availability_post_stage0"] = {
        "metadata_eligible_recordings": int(len(eligible_meta)),
        "rated_eligible_recordings": int(len(eligible_tasks)),
        "metadata_label_rows": int(released_meta.get("eligible_label_rows", 0)),
        "valid_rated_rows": int(released.get("eligible_label_rows", 0)),
        "invalid_or_missing_rating_rows": int(released.get("invalid_labels_or_day_marker", 0)),
        "stage0_thresholds_lowered_after_outcomes": False,
    }

    receipt["job_status"] = "extraction_started"
    cloud._write(out / REPORT, receipt)

    stop = min(started + PLAN["extraction_seconds"], deadline - PLAN["analysis_seconds"] - PLAN["finalize_seconds"])

    def checkpoint(counts, attempted, pending, rows):
        cloud._write(
            out / COVERAGE,
            {
                "status": "extracting",
                "attempted": attempted,
                "pending": pending,
                "rows": rows,
                "eye_access_violations": int(counts.get("eye_access_violations", 0)),
            },
        )

    t = time.monotonic()
    trials_extracted, counts, runtimes, unresolved = F.run_extraction(
        eligible_tasks, cfg, workers, stop, E20T.extract_recording_e20, checkpoint
    )
    counts = dict(counts)
    counts.setdefault("eye_access_violations", 0)
    receipt["extraction"] = {
        "counts": counts,
        "recordings_planned": len(eligible_tasks),
        "workers": workers,
        "wall_seconds": round(time.monotonic() - t, 3),
        "median_recording_seconds": float(np.median(runtimes)) if runtimes else None,
        "unresolved_recording_manifest_sha256": unresolved,
        "eye_access_violations": int(counts["eye_access_violations"]),
        "recordings_without_violation_report": int(
            counts.get("timed_out_recordings", 0) + counts.get("unattempted_recordings", 0)
        ),
    }

    budget = min(PLAN["analysis_seconds"], deadline - time.monotonic() - PLAN["finalize_seconds"])
    extraction_complete = bool(
        eligible_tasks
        and unresolved == EMPTY_SHA256
        and int(counts.get("timed_out_recordings", 0)) == 0
        and int(counts.get("unattempted_recordings", 0)) == 0
        and int(counts.get("attempted_recordings", 0)) == len(eligible_tasks)
    )

    if budget <= 0:
        receipt["stages"] = {"E24C_ordinal": {"status": "time_budget_exceeded", "wall_seconds": 0.0}}
        receipt["E24C"] = None
        receipt["job_status"] = "analysis_time_budget_exceeded"
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        cloud._write(out / REPORT, receipt)
        cloud._write(out / COVERAGE, {"status": receipt["job_status"], "stage0": stage0_report, "inventory": released, "extraction": receipt["extraction"]})
        sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
        (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
        return receipt

    if not trials_extracted or not extraction_complete:
        receipt["stages"] = {"E24C_ordinal": {"status": "skipped_incomplete_extraction"}}
        receipt["E24C"] = None
        receipt["job_status"] = "no_rows" if not trials_extracted else "incomplete_extraction"
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        cloud._write(out / REPORT, receipt)
        cloud._write(out / COVERAGE, {"status": receipt["job_status"], "stage0": stage0_report, "inventory": released, "extraction": receipt["extraction"]})
        sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
        (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
        return receipt

    receipt["job_status"] = "analysis_started"
    cloud._write(out / REPORT, receipt)

    stages = cloud._bounded({"E24C_ordinal": (stage_analysis_e20, (trials_extracted, n_surrogates, stage0_report))}, budget)
    receipt["stages"] = {name: phase for name, (_, phase) in stages.items()}
    st_val, st_phase = stages["E24C_ordinal"]
    if st_phase["status"] == "computed" and isinstance(st_val, dict) and st_val.get("status") == "computed":
        receipt["E24C"] = st_val
        receipt["device"] = ((st_val.get("analysis") or {}).get("template_meta") or {}).get("device_profile", {}).get("device", "cpu")
        an = st_val.get("analysis") or {}
        pr = an.get("primary_person_disjoint_5fold") or {}
        receipt["dataset_coverage_accounting"] = {
            "authorized_candidate_recordings": int(len(recordings_meta)),
            "stage0_mapped_recordings": int(len(eligible_meta)),
            "rated_planned_recordings": int(len(eligible_tasks)),
            "valid_e20_trials": int(counts.get("valid_e20_trials", 0)),
            "exclusion_counts": dict(stage0_report.get("exclusion_counts") or {}),
            "distinct_participants_scored": int(pr.get("n_participants", 0)),
            "distinct_videos_scored": int(pr.get("n_videos", 0)),
                                                "distinct_themes_scored": int(pr.get("n_themes", 0)),
            "scored_cells": int(pr.get("unique_scored_observations", 0)),
            "same_fold_viewer_pairs": int(pr.get("untied_fold_matched_pairs", 0)),
            "endpoint_information_time_contract": "trial_window_local_prerate_crop_first (not a 2-second streaming-prefix claim)",
        }
        receipt["job_status"] = "completed"
    elif st_phase["status"] == "time_budget_exceeded":
        receipt["E24C"] = None
        receipt["job_status"] = "analysis_time_budget_exceeded"
    else:
        err_tag = st_val.get("error") if isinstance(st_val, dict) else st_phase["status"]
        receipt["E24C"] = None
        receipt["job_status"] = f"analysis_failed:{err_tag}"

    receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
    cloud._write(out / REPORT, receipt)
    cloud._write(
        out / COVERAGE,
        {"status": "final", "stage0": stage0_report, "inventory": released, "extraction": receipt["extraction"]},
    )
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in (REPORT, COVERAGE))
    (out / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    return receipt


def process(data_dir, out_dir) -> None:
    """HABS dispatch entry point (organizer mount only after explicit owner approval)."""
    receipt = run(data_dir, out_dir, mounted=True)
    if receipt["job_status"] != "completed":
        raise RuntimeError(f"campaign E24C incomplete: {receipt['job_status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    r = run(a.data, a.out, mounted=False, workers=a.workers)
    print(r["job_status"], r.get("elapsed_seconds"))
    raise SystemExit(0 if r["job_status"] == "completed" else 1)
