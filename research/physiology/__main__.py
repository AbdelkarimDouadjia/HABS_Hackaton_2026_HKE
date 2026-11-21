"""Verify and reproduce the frozen C1 physiology study from explicit local inputs."""
import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .model import ARMS, CHANGES, FEATURES, GROUPS, KEY, META, QUALITY, RATINGS, id_scores, paired, score

CONFIG = Path(__file__).with_name("frozen.json")
ERROR_ATOL = 1e-10
METRIC_ATOL = 1e-12
STATS_FILES = ("CONFIRMATION_FREEZE.json","TRAINED_MODEL_FREEZE.json","SCORING_COVERAGE.json",
               "PRIMARY_TRIAL_ERRORS.csv","PAIRED_ESTIMATES.csv")
MEASURED_FILES = ("CONFIRMATION_WINDOWS.csv","CONFIRMATION_FEATURES.csv","MEASUREMENT_PROOF.json")


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle,"sha256").hexdigest()


def verified(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"Frozen SHA-256 mismatch for {path.name}")
    return actual


def guard_roles(lock, fit, test_ids):
    candidate, development = set(lock["candidate_ids"]), set(lock["development_ids"])
    nuisance = set(fit["final_day_2_nuisance_training_IDs"])
    if candidate & development or not candidate or not nuisance <= development or not set(test_ids) <= candidate:
        raise ValueError("Drifted or overlapping recorded-ID roles")


def join_features(windows, features):
    left, right = pd.read_csv(windows), pd.read_csv(features)
    if not left[KEY].equals(right[KEY]) or left[KEY].isna().any().any() or left.duplicated(KEY).any():
        raise ValueError("Feature/window keys are missing, duplicated or differ")
    left[FEATURES+QUALITY] = right[FEATURES+QUALITY]
    return left


def load_ratings(universe, labels):
    wanted = set(universe[KEY].itertuples(index=False,name=None))
    authorized = set(universe.participant_id)
    found = {}
    with labels.open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle):
            if row["participant_id"] not in authorized or row["cohort"] != "1":
                continue
            key = row["participant_id"],int(float(row["day"])),int(float(row["start_marker"])),row["video"]
            if key not in wanted:
                continue
            if key in found or any(row[c]=="TESTSUBJECT" for c in RATINGS):
                raise ValueError("Duplicate or organizer-masked authorized label")
            ratings = pd.to_numeric(pd.Series({c:row[c] for c in RATINGS}), errors="coerce")
            found[key] = ratings.where(ratings.between(1,9)).tolist()
    if set(found) != wanted:
        raise ValueError("Unmatched label key on the frozen population")
    return np.array([found[k] for k in universe[KEY].itertuples(index=False,name=None)])


def statistics(errors, reference):
    out = {}
    for label, group in (("overall",GROUPS),("within_video",CHANGES)):
        ids = id_scores(errors,group)
        scores = {k:float(ids[k].mean()) for k in ARMS}
        effects = {}
        for b,d in (("B","D"),("A","D"),("A","B")):
            effect = paired(ids[b]-ids[d])
            actual = [scores[b],scores[d],effect["gain"],*effect["ci95"]]
            row = reference.loc[(reference.outcome_set==label) & (reference.outcome=="Composite") &
                                (reference.baseline==b) & (reference.candidate==d)]
            if len(row) != 1:
                raise ValueError("Duplicate or missing archived paired result")
            expected = row[["MAE_baseline","MAE_candidate","mean_gain","ci_low","ci_high"]].iloc[0].to_numpy(float)
            np.testing.assert_allclose(actual,expected,atol=METRIC_ATOL,rtol=0)
            effects[b+"-"+d] = effect
        out[label] = {"mae":scores,"paired":effects}
    b, d = (out["overall"]["mae"][k] for k in ("B","D"))
    return out, (b-d)/b


def check_coverage(trial, source_ledger, count):
    if trial[KEY].isna().any().any() or trial.duplicated(KEY).any() or not trial.index.is_unique:
        raise ValueError("Nonunique scored rows")
    if (len(trial),trial.participant_id.nunique(),int((~trial.support).sum())) != (
        count["queries"],count["recorded_ids"],count["unsupported_queries"]
    ) or not trial.day.eq(2).all():
        raise ValueError("Scored coverage differs from frozen coverage")
    queries = sorted(q for r in source_ledger for q in r["query_indices"])
    if queries != sorted(trial.index):
        raise ValueError("Scored row index does not match the original query ledger")
    empty_sources = {q for r in source_ledger if not r["C_profile_indices"] for q in r["query_indices"]}
    fallback = (~trial.support) | trial.index.isin(empty_sources)
    if int(fallback.sum()) != count["common_fallback_queries"]:
        raise ValueError("Common fallback membership differs")
    for f in FEATURES:
        np.testing.assert_array_equal(trial.loc[fallback,"A_"+f],trial.loc[fallback,"B_"+f])
        np.testing.assert_array_equal(trial.loc[fallback,"A_"+f],trial.loc[fallback,"D_"+f])


def reproduce(args):
    cfg = json_read(CONFIG)
    base = args.archive
    archive = {name:verified(base/name,cfg["archive_sha256"][name]) for name in STATS_FILES}
    lock = json_read(base/"CONFIRMATION_FREEZE.json")
    frozen_fit = json_read(base/"TRAINED_MODEL_FREEZE.json")
    fit = frozen_fit["fit"]["primary"]
    if (frozen_fit["confirmation_freeze_sha256"] != archive["CONFIRMATION_FREEZE.json"] or
        fit["weights"] != cfg["weights"] or fit["selected_lambda"] != cfg["lambda"] or
        lock["dataset_revision"] != cfg["dataset_revision"] or not lock["closed_and_official_forbidden"]):
        raise ValueError("Inconsistent frozen fit, configuration or exclusion policy")
    count = cfg["coverage"]
    if len(lock["candidate_ids"]) != count["candidate_ids"]:
        raise ValueError("Frozen eligible role count changed")
    ledger = json_read(base/"SCORING_COVERAGE.json")["primary"]
    old = pd.read_csv(base/"PRIMARY_TRIAL_ERRORS.csv",index_col="source_row",float_precision="round_trip")
    guard_roles(lock,fit,set(old.participant_id))
    check_coverage(old,ledger["sources_and_fallbacks"],count)
    delta = None
    if args.mode == "predictions":
        if args.development is None or args.labels is None:
            raise ValueError("Predictions mode requires --development and --labels")
        archive.update({name:verified(base/name,cfg["archive_sha256"][name]) for name in MEASURED_FILES})
        for n,h in cfg["development_sha256"].items():
            archive["development/"+n] = verified(args.development/n,h)
        archive["authorized_label_table"] = verified(args.labels,cfg["labels_sha256"])
        train = join_features(args.development/"TRIAL_WINDOWS.csv",args.development/"FEATURES.csv")
        test = join_features(base/"CONFIRMATION_WINDOWS.csv",base/"CONFIRMATION_FEATURES.csv")
        guard_roles(lock,fit,set(test.participant_id))
        if (set(train.participant_id) != set(lock["development_ids"]) or set(test.participant_id) != set(lock["candidate_ids"])
                or not test.day.eq(2).all() or len(test) != count["eligible_windows"] or len(train) != count["development_rows"]):
            raise ValueError("Input population or recording day differs from the frozen roles")
        train[RATINGS] = load_ratings(train,args.labels)
        test[RATINGS] = load_ratings(test,args.labels)
        pool = train.loc[fit["final_day_2_nuisance_training_indices"]]
        if (set(pool.participant_id)!=set(fit["final_day_2_nuisance_training_IDs"]) or
            len(pool)!=count["nuisance_training_rows"] or not pool.status.eq("ok").all() or pool[RATINGS+FEATURES].isna().any().any()):
            raise ValueError("Training windows differ from the frozen nuisance recipe")
        rebuilt, cases, scales, videos = score(pool,test,fit["weights"])
        if not rebuilt[META].equals(old[META]) or not rebuilt.index.equals(old.index) or videos != ledger["nuisance"]["supported_videos"]:
            raise ValueError("Prediction roles, held keys, video support or fold differ")
        previous = ledger["sources_and_fallbacks"]
        for shot, expected in zip(cases,previous,strict=True):
            if any(shot[k] != expected[k] for k in ("participant_id","C_profile_indices","query_indices")):
                raise ValueError("Source or query chronology differs from the archive")
        check_coverage(rebuilt,cases,count)
        np.testing.assert_allclose(scales,ledger["nuisance"]["scales"],atol=METRIC_ATOL,rtol=0)
        num = rebuilt.drop(columns=META).columns
        np.testing.assert_allclose(rebuilt[num],old[num],atol=ERROR_ATOL,rtol=0)
        delta = float(np.max(abs(rebuilt[num].to_numpy()-old[num].to_numpy())))
        old = rebuilt
    values, relative = statistics(old,pd.read_csv(base/"PAIRED_ESTIMATES.csv",float_precision="round_trip"))
    return {"schema":1,"experiment":"reserved_C1_Day_2_conditional_physiology","mode":args.mode,"official_score":None,
            "dataset_revision":cfg["dataset_revision"],"weights":cfg["weights"],"coverage":count,
            "relative_full_to_adaptive":relative,"results":values,"verified_input_sha256":archive,
            "max_feature_error_delta":delta,"feature_error_atol":ERROR_ATOL,"metric_atol":METRIC_ATOL}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    smoke = sub.add_parser("smoke",help="exercise a synthetic fixture with no HABS inputs")
    smoke.add_argument("--out",type=Path)
    run = sub.add_parser("reproduce",help="verify the archived C1 experiment")
    run.add_argument("--mode",choices=("statistics","predictions"),required=True)
    run.add_argument("--archive",required=True,type=Path)
    run.add_argument("--development",type=Path)
    run.add_argument("--labels",type=Path)
    run.add_argument("--out",type=Path)
    figures = sub.add_parser("figures",help="render cohort-level plots from a verified result")
    figures.add_argument("--result",type=Path,required=True)
    figures.add_argument("--output-dir",type=Path,required=True)
    return parser.parse_args()


def main():
    args = arguments()
    with threadpool_limits(limits=1):
        if args.command=="smoke":
            from .smoke import exercise
            result = exercise()
        elif args.command=="figures":
            from .figures import render
            render(json_read(args.result),args.output_dir)
            return
        else:
            result = reproduce(args)
    document = json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(document,encoding="utf-8")
    print(document,end="")


if __name__=="__main__":
    main()
