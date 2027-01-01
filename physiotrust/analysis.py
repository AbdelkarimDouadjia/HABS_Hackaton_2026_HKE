"""The tests of the study, computed from one table with a row per clip."""

import numpy as np
import pandas as pd

from .signals import MEASURES, SIGNALS

BUDGETS = [0, 1, 2, 3, 5, 10]     # clips used to learn a new person
FIRST_SCORED = 10                 # clips 1-10 are for learning, 11 onwards for scoring
RESAMPLES = 2000
LEVELS, REACTIONS = MEASURES[:4], MEASURES[4:]
PARTS = {"levels": LEVELS, "reactions": REACTIONS, "all": MEASURES}


def resample_people(n, seed=0):
    """How often each person is drawn in each bootstrap resample; row 0 is the real sample."""
    draws = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), RESAMPLES)
    return np.vstack([np.ones(n), draws]).astype(float)


def estimate(values):
    """First row is the estimate, the others give its 95% interval."""
    low, high = np.nanpercentile(values[1:], [2.5, 97.5], axis=0)
    return {"value": float(values[0]), "low": float(low), "high": float(high)}


# ---------------------------------------------------------------- Test 1

def limit_outliers(clips):
    """Keep every measure within four standard deviations of its campaign mean."""
    centred = clips[MEASURES] - clips.groupby("campaign")[MEASURES].transform("mean")
    return clips.assign(**(centred / centred.std()).clip(-4, 4))


def pair_differences(clips):
    """Half squared differences between clips, summed for every pair of people.

    Returns totals and counts with shape (kind of pair, measure, person, person).
    """
    person, people = pd.factorize(clips.person, sort=True)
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
        y = np.nan_to_num(y)
        difference = (y[:, None] - y) ** 2 / 2
        both = valid[:, None] & valid
        for k, mask in enumerate(kinds.values()):
            use = (mask & both).astype(np.float32)
            totals[k, m] = member.T @ (difference * use) @ member
            counts[k, m] = member.T @ use @ member
    return list(kinds), totals, counts


def mean_differences(totals, counts, campaign, weights):
    """Average pair difference for each resample: (resample, kind, measure).

    Each campaign is averaged on its own, then campaigns are weighted by their
    number of people, so that every kind of pair gets the same mix of campaigns.
    """
    result, people = 0, 0
    for c in np.unique(campaign):
        w = weights * (campaign == c)
        # A person drawn twice still forms same-person pairs only with themselves.
        pairs = [np.einsum("rp,kmpq,rq->rkm", w, x[1:], w, optimize=True) for x in (totals, counts)]
        alone = [np.einsum("rp,mpp->rm", w, x[0])[:, None] for x in (totals, counts)]
        top, bottom = (np.concatenate(x, axis=1) for x in zip(alone, pairs))
        size = w.sum(axis=1)[:, None, None] * (bottom > 0)      # no such pairs here: leave the campaign out
        result, people = result + size * top / np.maximum(bottom, 1e-9), people + size
    return result / people


def variance_parts(kinds, differences):
    """Variance due to the person, the video and the remainder: (..., part, measure)."""
    unrelated = differences[:, kinds.index("other person, other video")]
    person = unrelated - differences[:, kinds.index("same person, other video")]
    video = unrelated - differences[:, kinds.index("same video")]
    return np.stack([person, video, unrelated - person - video], axis=1)


def compare_pairs(clips):
    clips = limit_outliers(clips)
    campaign = clips.groupby("person").campaign.first().to_numpy()
    kinds, totals, counts = pair_differences(clips)
    differences = mean_differences(totals, counts, campaign, resample_people(len(campaign)))
    relative = 100 * differences / differences[:, [kinds.index("other person, other video")]]
    column = {m: i for i, m in enumerate(MEASURES)}
    distances = {}
    for part, names in PARTS.items():
        average = relative[:, :, [column[m] for m in names]].mean(axis=2)
        distances[part] = {kind: estimate(average[:, k]) for k, kind in enumerate(kinds)}
        similar, different = (average[:, kinds.index(f"same video, {f} feelings")] for f in ("similar", "different"))
        distances[part]["different minus similar feelings"] = estimate(different - similar)
    parts = variance_parts(kinds, differences)
    shares = 100 * parts / parts.sum(axis=1, keepdims=True)
    table = {m: {name: estimate(shares[:, i, column[m]]) for i, name in enumerate(("person", "video", "remainder"))}
             for m in MEASURES}
    pairs = {kind: int(counts[k, column["breathing_level"]].sum() / 2) for k, kind in enumerate(kinds)}
    return {"distance_percent": distances, "variance_percent": table, "pairs": pairs}


# ---------------------------------------------------------------- Test 2

def prediction_errors(clips):
    """Predict each person from everyone else, in the original units.

    Returns the mean absolute error and the personal offset that was used, both
    as {version: array of shape (person, measure)}.
    """
    clips = clips.sort_values(["person", "position"], ignore_index=True)
    kinds, totals, counts = pair_differences(clips)
    person, people = pd.factorize(clips.person, sort=True)
    video, videos = pd.factorize(clips.video)
    campaign = clips.campaign.to_numpy()
    campaign_of = clips.groupby("person").campaign.first().to_numpy()
    errors, used = {}, {}

    for p in range(len(people)):
        others = (np.arange(len(people)) != p).astype(float)[None]
        parts = variance_parts(kinds, mean_differences(totals, counts, campaign_of, others))[0]
        mine = person == p
        friends = [f for f in range(len(people)) if f != p and campaign_of[f] == campaign_of[p]]
        for m, measure in enumerate(MEASURES):
            var_person, var_video, var_rest = np.maximum(parts[:, m], 1e-6 * parts[:, m].sum())
            y = clips[measure].to_numpy()
            known = ~mine & np.isfinite(y)
            centre = {c: y[known & (campaign == c)].mean() for c in np.unique(campaign)}
            centre = np.vectorize(centre.get)(campaign)
            usual = np.bincount(person[known], (y - centre)[known], len(people)) / np.maximum(
                np.bincount(person[known], minlength=len(people)), 1)
            shown = np.bincount(video[known], minlength=len(videos))
            effect = np.bincount(video[known], (y - centre - usual[person])[known], len(videos)) / (
                shown + var_rest / var_video)
            average_viewer = centre + effect[video]
            offset = y - average_viewer             # what the average viewer does not explain
            scored = offset[mine][FIRST_SCORED:]
            if not np.isfinite(scored).any():
                continue

            def learn(who, k, pull=var_rest / var_person):
                first = offset[person == who][:k]
                n = np.isfinite(first).sum()
                return np.nansum(first) / (n + pull) if n else 0.0

            versions = {("perfect personal average", 0): [np.nanmedian(scored)]}
            for k in BUDGETS:
                versions["own clips", k] = [learn(p, k)]
                versions["own clips, no pull", k] = [learn(p, k, pull=0)]
                versions["somebody else's clips", k] = [learn(f, k) for f in friends]
                versions["everybody else's first clips", k] = [np.mean([learn(f, k) for f in friends])]
            if measure in LEVELS:                   # the same signal from 5 to 2 s before the same video
                before = clips[measure.replace("level", "early")].to_numpy() - average_viewer
                # A clip without a usable signal before it falls back on the average viewer,
                # so that every version is scored on the same clips.
                versions["just before the video", 0] = [np.nan_to_num(before[mine][FIRST_SCORED:])]
            for name, guesses in versions.items():
                for store in (errors, used):
                    store.setdefault(name, np.full((len(people), len(MEASURES)), np.nan))
                errors[name][p, m] = np.mean([np.nanmean(np.abs(scored - g)) for g in guesses])
                used[name][p, m] = np.nanmean([np.nanmean(g) for g in guesses])
    return errors, used


def learn_new_person(clips):
    errors, _ = prediction_errors(clips)
    reference = errors["own clips", 0]
    weights = resample_people(len(reference), seed=1)

    def drop(name):
        """Percent lower error than the average viewer: (resample, measure)."""
        both = np.isfinite(reference) & np.isfinite(errors[name])
        return 100 * (1 - weights @ np.where(both, errors[name], 0) / np.maximum(weights @ np.where(both, reference, 0), 1e-12))

    drops = {name: drop(name) for name in errors}
    result = {part: {f"{name}, {k} clips" if k else name: estimate(values[:, [MEASURES.index(m) for m in names]].mean(axis=1))
                     for (name, k), values in drops.items()
                     if k or name not in ("own clips, no pull", "somebody else's clips", "everybody else's first clips")
                     if not (name == "just before the video" and part != "levels")}
              for part, names in PARTS.items()}
    five = errors["own clips", 5]
    result["each_measure"] = {m: {"people": int(np.isfinite(reference[:, i]).sum()),
                                  "error_average_viewer": float(np.nanmean(reference[:, i])),
                                  "error_after_5_clips": float(np.nanmean(five[:, i])),
                                  "drop_percent_after_5_clips": estimate(drops["own clips", 5][:, i]),
                                  **({"drop_percent_just_before": estimate(drops["just before the video", 0][:, i])}
                                     if m in LEVELS else {})}
                              for i, m in enumerate(MEASURES)}
    return result


# ---------------------------------------------------------------- Further checks

def session_drift(clips):
    """Change over fifty clips, in standard deviations, averaged over people."""
    clips = limit_outliers(clips)
    centred = clips[MEASURES] - clips.groupby("person")[MEASURES].transform("mean")
    centred = centred - centred.groupby(clips.video).transform("mean")
    slopes = np.array([[np.polyfit(clips.position[rows.index][ok] / 50, rows[m][ok], 1)[0]
                        if (ok := rows[m].notna()).sum() > 20 else np.nan for m in MEASURES]
                       for _, rows in centred.groupby(clips.person)])
    weights = resample_people(len(slopes), seed=2)
    average = weights @ np.nan_to_num(slopes) / (weights @ np.isfinite(slopes))
    return {m: estimate(average[:, i]) for i, m in enumerate(MEASURES)}


def rest_against_clips(clips, rest):
    """Across people, does the resting level go with the level during the videos?"""
    usual = clips.groupby("person")[LEVELS].mean()
    campaign = clips.groupby("person").campaign.first()
    result = {}
    for signal in SIGNALS:
        both = pd.DataFrame({"rest": rest.set_index("person")[signal], "clips": usual[f"{signal}_level"]}).dropna()
        both = both - both.groupby(campaign[both.index]).transform("mean")
        if len(both) < 10:
            continue
        draw = np.random.default_rng(3)
        r = [both.corr(method="spearman").iloc[0, 1]]
        r += [both.iloc[draw.integers(0, len(both), len(both))].corr(method="spearman").iloc[0, 1]
              for _ in range(RESAMPLES)]
        result[signal] = {"people": len(both), **estimate(np.array(r))}
    return result


def robustness(clips):
    """The main numbers again under other choices."""
    usual = clips.groupby("person")[MEASURES].transform("mean")
    versions = {f"campaign {c} only": clips[clips.campaign == c] for c in sorted(clips.campaign.unique())}
    versions["earlier baseline"] = clips.assign(
        **{f"{s}_reaction": clips[f"{s}_level"] - clips[f"{s}_early"] for s in SIGNALS})
    result = {}
    for name, table in versions.items():
        distance, learned = compare_pairs(table)["distance_percent"], learn_new_person(table)
        result[name] = {part: {"same video, similar feelings": distance[part]["same video, similar feelings"],
                               "same person, other video": distance[part]["same person, other video"],
                               "own clips, 5 clips": learned[part]["own clips, 5 clips"]}
                        for part in ("levels", "reactions")}
    without = compare_pairs(clips.assign(**(clips[MEASURES] - usual)))["distance_percent"]
    result["each person's average removed"] = {
        part: {kind: without[part][kind] for kind in ("same video", "same video, similar feelings",
                                                      "different minus similar feelings")}
        for part in ("levels", "reactions")}
    return result


def run_all(clips, rest):
    return {"sample": {"women": int((rest.gender == "Female").sum()), "men": int((rest.gender == "Male").sum()),
                       "mean_age": round(float(rest.age.mean()), 1),
                       "people": int(clips.person.nunique()), "clips": len(clips), "videos": int(clips.video.nunique()),
                       "people_per_campaign": clips.groupby("campaign").person.nunique().to_dict(),
                       "missing_percent": (100 * clips[MEASURES].isna().mean()).round(1).to_dict()},
            "pairs": compare_pairs(clips), "new_person": learn_new_person(clips),
            "session_drift": session_drift(clips), "rest": rest_against_clips(clips, rest),
            "robustness": robustness(clips)}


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
    usual = rows.groupby("person")[LEVELS].mean()
    rest = (usual + rng.normal(0, 0.5, usual.shape)).set_axis(SIGNALS, axis=1).reset_index()
    rest["age"], rest["gender"] = rng.integers(18, 70, people), np.where(np.arange(people) % 2, "Female", "Male")
    return rows.drop(columns=["p", "v"]), rest
