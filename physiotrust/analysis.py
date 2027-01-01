"""The tests of the study, computed from one table with a row per clip."""

import numpy as np
import pandas as pd

from .signals import MEASURES, SIGNALS

BUDGETS = [0, 1, 2, 3, 5, 10]     # clips used to learn a new person
FIRST_SCORED = 10                 # clips 1-10 are for learning, 11 onwards for scoring
RESAMPLES = 2000
PARTS = {"levels": MEASURES[:4], "reactions": MEASURES[4:], "all": MEASURES}


def standardise(clips):
    """Centre on the campaign mean and scale, so the eight measures share one unit."""
    clips = clips.sort_values(["person", "position"], ignore_index=True)
    values = clips[MEASURES] - clips.groupby("campaign")[MEASURES].transform("mean")
    scale = values.std()
    clips[MEASURES] = (values / scale).clip(-4, 4)
    return clips, scale


def resample_people(n, seed=0):
    """How often each person is drawn in each bootstrap resample; row 0 is the real sample."""
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), RESAMPLES)
    return np.vstack([np.ones(n), draws])


def estimate(values):
    """First row is the estimate, the others give its 95% interval."""
    low, high = np.nanpercentile(values[1:], [2.5, 97.5], axis=0)
    return {"value": float(values[0]), "low": float(low), "high": float(high)}


# ---------------------------------------------------------------- Test 1

def pair_differences(clips):
    """Half squared differences between clips, summed for every pair of people.

    Returns totals and counts with shape (kind of pair, measure, person, person).
    """
    person, people = pd.factorize(clips.person)
    video, _ = pd.factorize(clips.video)
    member = np.eye(len(people), dtype=np.float32)[person]
    campaign = clips.campaign.to_numpy()
    same_campaign = campaign[:, None] == campaign
    same_person = person[:, None] == person
    same_video = video[:, None] == video
    gaps = [np.abs(clips[r].to_numpy()[:, None] - clips[r].to_numpy()) for r in ("arousal", "valence")]
    gap = np.maximum(*gaps)
    others = same_campaign & ~same_person
    kinds = {
        "same person, other video": same_person & ~same_video,
        "same video": others & same_video,
        "same video, similar feelings": others & same_video & (gap <= 1),
        "same video, different feelings": others & same_video & (gap >= 3),
        "other person, other video": others & ~same_video,
    }
    totals = np.zeros((len(kinds), len(MEASURES), len(people), len(people)))
    counts = np.zeros_like(totals)
    for m, measure in enumerate(MEASURES):
        y = clips[measure].to_numpy(np.float32)
        valid = np.isfinite(y)
        difference = (np.nan_to_num(y)[:, None] - np.nan_to_num(y)) ** 2 / 2
        both = valid[:, None] & valid
        for k, mask in enumerate(kinds.values()):
            use = (mask & both).astype(np.float32)
            totals[k, m] = member.T @ (difference * use) @ member
            counts[k, m] = member.T @ use @ member
    return list(kinds), totals, counts


def mean_differences(kinds, totals, counts, weights):
    """Average pair difference for each resample: (resample, kind, measure)."""
    result = np.empty((len(weights), len(kinds), totals.shape[1]))
    for k, kind in enumerate(kinds):
        if kind.startswith("same person"):
            top, bottom = (np.einsum("rp,mpp->rm", weights, x[k]) for x in (totals, counts))
        else:
            top, bottom = (np.einsum("rp,mpq,rq->rm", weights, x[k], weights, optimize=True)
                           for x in (totals, counts))
        result[:, k] = top / bottom
    return result


def variance_parts(kinds, differences):
    """Variance due to the person, the video and the remainder: (..., part, measure)."""
    unrelated = differences[:, kinds.index("other person, other video")]
    person = unrelated - differences[:, kinds.index("same person, other video")]
    video = unrelated - differences[:, kinds.index("same video")]
    return np.stack([person, video, unrelated - person - video], axis=1)


def compare_pairs(clips):
    kinds, totals, counts = pair_differences(clips)
    weights = resample_people(totals.shape[2])
    differences = mean_differences(kinds, totals, counts, weights)
    relative = differences / differences[:, [kinds.index("other person, other video")]]
    column = {m: i for i, m in enumerate(MEASURES)}
    distances = {part: {kind: estimate(100 * relative[:, k, [column[m] for m in names]].mean(axis=1))
                        for k, kind in enumerate(kinds)} for part, names in PARTS.items()}
    for part, names in PARTS.items():
        picked = [column[m] for m in names]
        similar, different = (relative[:, kinds.index(f"same video, {f} feelings")][:, picked].mean(axis=1)
                              for f in ("similar", "different"))
        distances[part]["different minus similar feelings"] = estimate(100 * (different - similar))
    parts = variance_parts(kinds, differences)
    shares = 100 * parts / parts.sum(axis=1, keepdims=True)
    table = {m: {name: estimate(shares[:, i, column[m]]) for i, name in enumerate(("person", "video", "remainder"))}
             for m in MEASURES}
    pairs = {kind: int(counts[k, 1].sum() / 2) for k, kind in enumerate(kinds)}
    return {"distance_percent": distances, "variance_percent": table, "pairs": pairs}


# ---------------------------------------------------------------- Test 2

def prediction_errors(clips):
    """Predict each person from everyone else.

    Returns the mean absolute error and the personal offset that was learned,
    both with shape (version, person, measure).
    """
    kinds, totals, counts = pair_differences(clips)
    person, people = pd.factorize(clips.person)
    video, videos = pd.factorize(clips.video)
    campaign = clips.campaign.to_numpy()
    versions = ([("calibrated", k) for k in BUDGETS] + [("uncorrected", k) for k in BUDGETS[1:]]
                + [("wrong person", k) for k in BUDGETS[1:]])
    errors = np.full((len(versions), len(people), len(MEASURES)), np.nan)
    learned = errors.copy()

    for p in range(len(people)):
        others = (np.arange(len(people)) != p).astype(float)[None]
        parts = variance_parts(kinds, mean_differences(kinds, totals, counts, others))[0]
        mine = person == p
        friends = np.unique(person[(campaign == campaign[mine][0]) & ~mine])
        for m, measure in enumerate(MEASURES):
            var_person, var_video, var_rest = np.maximum(parts[:, m], [1e-6, 1e-6, 1e-6])
            y = clips[measure].to_numpy()
            known = ~mine & np.isfinite(y)
            centre = {c: y[known & (campaign == c)].mean() for c in np.unique(campaign)}
            y = y - np.vectorize(centre.get)(campaign)
            usual = np.bincount(person[known], y[known], len(people)) / np.maximum(
                np.bincount(person[known], minlength=len(people)), 1)
            shown = np.bincount(video[known], minlength=len(videos))
            effect = np.bincount(video[known], (y - usual[person])[known], len(videos)) / (shown + var_rest / var_video)
            offset = y - effect[video]              # what the average viewer does not explain
            scored = offset[mine][FIRST_SCORED:]
            if not np.isfinite(scored).any():
                continue

            def learn(rows, k, pull=var_rest / var_person):
                first = offset[rows][:k]
                n = np.isfinite(first).sum()
                return np.nansum(first) / (n + pull) if n else 0.0

            for v, (name, k) in enumerate(versions):
                if name == "calibrated":
                    offsets = [learn(mine, k)]
                elif name == "uncorrected":
                    offsets = [learn(mine, k, pull=0)]
                else:
                    offsets = [learn(person == f, k) for f in friends]
                errors[v, p, m] = np.mean([np.nanmean(np.abs(scored - o)) for o in offsets])
                learned[v, p, m] = np.mean(offsets)
    return versions, errors, learned


def learn_new_person(clips, scale):
    versions, errors, _ = prediction_errors(clips)
    weights = resample_people(errors.shape[1], seed=1)
    valid = np.isfinite(errors)
    average = (np.einsum("rp,vpm->rvm", weights, np.nan_to_num(errors))
               / np.einsum("rp,vpm->rvm", weights, valid.astype(float)))
    reference = average[:, [0]]
    result = {"people_scored": {m: int(valid[0, :, i].sum()) for i, m in enumerate(MEASURES)}}
    for part, names in PARTS.items():
        picked = [MEASURES.index(m) for m in names]
        drop = 100 * (1 - average[..., picked].mean(axis=2) / reference[..., picked].mean(axis=2))
        result[part] = {f"{name}, {k} clips": estimate(drop[:, v]) for v, (name, k) in enumerate(versions)}
    result["each_measure"] = {}
    for i, m in enumerate(MEASURES):
        drop = 100 * (1 - average[..., i] / reference[..., i])
        result["each_measure"][m] = {
            "error_average_viewer": float(average[0, 0, i] * scale[m]),
            "error_after_5_clips": float(average[0, versions.index(("calibrated", 5)), i] * scale[m]),
            "drop_percent_after_5_clips": estimate(drop[:, versions.index(("calibrated", 5))])}
    helped = errors[versions.index(("calibrated", 5))].mean(axis=1) < errors[0].mean(axis=1)
    result["people_helped_percent"] = float(100 * helped[np.isfinite(errors[0].mean(axis=1))].mean())
    return result


# ---------------------------------------------------------------- Tests 3 and 4

def session_drift(clips):
    """Change over fifty clips, in standard deviations, averaged over people."""
    slopes = []
    centred = clips[MEASURES] - clips.groupby("person")[MEASURES].transform("mean")
    centred = centred - centred.groupby(clips.video).transform("mean")
    for _, rows in centred.groupby(clips.person):
        x = clips.position[rows.index] / 50
        slopes.append([np.polyfit(x[ok], rows[m][ok], 1)[0] if (ok := rows[m].notna()).sum() > 20 else np.nan
                       for m in MEASURES])
    slopes = np.array(slopes)
    weights = resample_people(len(slopes), seed=2)
    average = weights @ np.nan_to_num(slopes) / (weights @ np.isfinite(slopes))
    return {m: estimate(average[:, i]) for i, m in enumerate(MEASURES)}


def rest_against_clips(clips, rest):
    """Across people, does the resting level go with the level during the videos?"""
    usual = clips.groupby("person")[MEASURES[:4]].mean()
    campaign = clips.groupby("person").campaign.first()
    result = {}
    for signal in SIGNALS:
        both = pd.DataFrame({"rest": rest.set_index("person")[signal], "clips": usual[f"{signal}_level"]}).dropna()
        both = both - both.groupby(campaign[both.index]).transform("mean")
        if len(both) < 10:
            continue
        r = [both.corr(method="spearman").iloc[0, 1]]
        draw = np.random.default_rng(3)
        r += [both.iloc[draw.integers(0, len(both), len(both))].corr(method="spearman").iloc[0, 1]
              for _ in range(RESAMPLES)]
        result[signal] = {"people": len(both), **estimate(np.array(r))}
    return result


def robustness(clips):
    """The main numbers again: each campaign alone, and a baseline that ends two seconds before the video."""
    earlier = clips.copy()
    for signal in SIGNALS:
        earlier[f"{signal}_reaction"] = clips[f"{signal}_level"] - clips[f"{signal}_early"]
    versions = {f"campaign {c} only": clips[clips.campaign == c] for c in sorted(clips.campaign.unique())}
    versions["earlier baseline"] = earlier
    result = {}
    for name, table in versions.items():
        table, scale = standardise(table)
        distance = compare_pairs(table)["distance_percent"]
        learned = learn_new_person(table, scale)
        result[name] = {part: {"same video, similar feelings": distance[part]["same video, similar feelings"],
                               "same person, other video": distance[part]["same person, other video"],
                               "calibrated, 5 clips": learned[part]["calibrated, 5 clips"]}
                        for part in ("levels", "reactions")}
    return result


def run_all(clips, rest):
    sample = {"people": int(clips.person.nunique()), "clips": len(clips), "videos": int(clips.video.nunique()),
              "missing_percent": (100 * clips[MEASURES].isna().mean()).round(1).to_dict()}
    checks = robustness(clips)
    clips, scale = standardise(clips)
    return {"sample": sample, "pairs": compare_pairs(clips), "new_person": learn_new_person(clips, scale),
            "session_drift": session_drift(clips), "rest": rest_against_clips(clips, rest),
            "robustness": checks}


# ---------------------------------------------------------------- Made-up data

def simulate(people=40, videos=120, clips_each=45, seed=0):
    """A made-up table with known answers, for the demo and the tests.

    Levels are 60% person, 2% video; reactions are 2% person, 4% video.
    """
    rng = np.random.default_rng(seed)
    shares = {"level": (0.60, 0.02), "reaction": (0.02, 0.04)}
    rows = pd.DataFrame([{"person": f"S{p:02d}", "campaign": "2" if p % 3 else "4", "video": f"video{v}",
                          "position": i + 1, "p": p, "v": v}
                         for p in range(people) for i, v in enumerate(rng.permutation(videos)[:clips_each])])
    rows["arousal"], rows["valence"] = rng.uniform(1, 9, (2, len(rows)))
    for m in MEASURES:
        person, video = shares[m.split("_")[1]]
        rows[m] = (rng.normal(0, person ** 0.5, people)[rows.p] + rng.normal(0, video ** 0.5, videos)[rows.v]
                   + rng.normal(0, (1 - person - video) ** 0.5, len(rows)))
    for signal in SIGNALS:
        rows[f"{signal}_early"] = rows[f"{signal}_level"] - rows[f"{signal}_reaction"]
    usual = rows.groupby("person")[MEASURES[:4]].mean()
    rest = (usual + rng.normal(0, 0.5, usual.shape)).set_axis(SIGNALS, axis=1).reset_index()
    return rows.drop(columns=["p", "v"]), rest
