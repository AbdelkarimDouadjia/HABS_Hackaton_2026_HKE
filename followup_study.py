"""Prespecified twelve-new-participant evaluation with a separate metadata sensitivity analysis."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, snapshot_download

from audit_labels import analysis_labels, reconcile
from plot_pilot import plot_results
from process import evaluate, extract_trials

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "followup"


def prepare_data():
    OUT.mkdir(parents=True, exist_ok=True)
    pilot = json.loads((ROOT / "out/pilot/run_config.json").read_text())
    download = json.loads((ROOT / "out/setup/data_manifest.json").read_text())
    api = HfApi()
    files = set(api.list_repo_files(download["repository"], repo_type="dataset", revision=download["revision"]))
    plan_path = OUT / "study_plan.json"
    if not plan_path.exists():
        labels = pd.read_csv(ROOT / "sample/labels_train.csv", na_values=["TESTSUBJECT"])
        cohort = set(labels.loc[(labels.cohort == 1) & (labels.day == 1), "participant_id"])
        available = {Path(f).parent.name for f in files if f.startswith("PREPROCESSED/")
                     and f.endswith("_day-1_task-emotion-video_multimodal.bdf")}
        candidates = sorted(cohort.intersection(available).difference(pilot["participants"]))
        selected = sorted(np.random.default_rng(20261106).choice(candidates, 12, replace=False).tolist())
        plan = {"repository": download["repository"], "revision": download["revision"],
                "selection_seed": 20261106, "pilot_ids": pilot["participants"], "new_ids": selected,
                "candidate_count": len(candidates), "frozen_model_sha256": pilot["code_sha256"],
                "selection_rule": "12 random available cohort-1 day-1 IDs, excluding pilot; no score selection"}
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    plan = json.loads(plan_path.read_text())
    assert set(plan["pilot_ids"]).isdisjoint(plan["new_ids"])
    selected = [f"PREPROCESSED/{p}/{p}_day-1_metadata.json" for p in plan["pilot_ids"] + plan["new_ids"]]
    for person in plan["new_ids"]:
        stem = f"PREPROCESSED/{person}/{person}_day-1_task-emotion-video_multimodal"
        selected.extend([stem + ".bdf", stem + ".record_map"])
    if not set(selected) <= files:
        raise ValueError("Selected release files are missing.")
    snapshot_download(plan["repository"], repo_type="dataset", revision=plan["revision"],
                      local_dir=ROOT / "sample", allow_patterns=selected, max_workers=3)
    return plan


def check_frozen_method():
    frozen_path = ROOT / "out/pilot/process_frozen.py"
    if not frozen_path.exists():
        raise ValueError("Preserve the original pilot process.py snapshot before follow-up evaluation.")
    old = ast.parse(frozen_path.read_text(encoding="utf-8-sig"))
    new = ast.parse((ROOT / "process.py").read_text(encoding="utf-8-sig"))
    for name in ["to_250hz", "paired_intervals", "gsr_features", "eeg_features", "estimator"]:
        a = next(n for n in old.body if isinstance(n, ast.FunctionDef) and n.name == name)
        b = next(n for n in new.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert ast.dump(a) == ast.dump(b), f"Frozen method changed: {name}"


def main():
    plan = prepare_data()
    check_frozen_method()
    cache = OUT / "new_trial_features.csv"
    if cache.exists():
        new = pd.read_csv(cache)
        assert set(new.participant_id) == set(plan["new_ids"])
    else:
        new, audit = extract_trials(ROOT / "sample", 12, participant_ids=plan["new_ids"])
        new.to_csv(cache, index=False)
        audit.to_csv(OUT / "new_extraction_audit.csv", index=False)
    original = pd.read_csv(ROOT / "out/pilot/trial_features.csv")
    assert set(original.participant_id) == set(plan["pilot_ids"])
    audited = reconcile(pd.concat([original, new], ignore_index=True), ROOT / "sample")
    audited.to_csv(OUT / "label_resolution.csv", index=False)
    print("Label resolutions:", audited.groupby(["participant_id", "resolution"]).size().to_string(), flush=True)
    summaries = []
    for policy in ("official_csv", "metadata_sensitivity"):
        output = OUT / policy
        output.mkdir(exist_ok=True)
        trials = analysis_labels(audited, policy)
        trials.to_csv(output / "trial_features.csv", index=False)
        predictions, folds, summary = evaluate(trials, test_participants=plan["new_ids"],
                                                training_participants=plan["pilot_ids"])
        assert set(predictions.participant_id) == set(plan["new_ids"])
        predictions.to_csv(output / "predictions.csv", index=False)
        folds.to_csv(output / "fold_metrics.csv", index=False)
        summary.to_csv(output / "summary.csv", index=False)
        plot_results(output)
        summary["label_policy"] = policy
        summaries.append(summary)
        config = {**plan, "label_policy": policy, "train_ids": plan["pilot_ids"], "test_ids": plan["new_ids"],
                  "training_trials": int(trials.participant_id.isin(plan["pilot_ids"]).sum()),
                  "test_trials": int(trials.participant_id.isin(plan["new_ids"]).sum()),
                  "seed": 42, "ridge_alpha": 10, "metadata_time_tolerance_s": .05,
                  "quality_and_features_unchanged": True,
                  "source_sha256": hashlib.sha256((ROOT / "process.py").read_bytes()).hexdigest()}
        (output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"Completed {policy}: {config['training_trials']} training / {config['test_trials']} new test trials.", flush=True)
    result = pd.concat(summaries, ignore_index=True)
    result.to_csv(OUT / "combined_summary.csv", index=False)
    print(result.loc[(result.protocol == "participant_and_video") & (result.missing_gsr_fraction == 0)].to_string(index=False))


if __name__ == "__main__":
    main()
