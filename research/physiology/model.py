"""C1 feature-level score equations from the frozen confirmation and adaptive studies."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

KEY = ["participant_id", "day", "start_marker", "video"]
META = KEY + ["canonical_video", "support", "fold"]
RATINGS = ["rating_arousal", "rating_valence"]
GROUPS = {
    "EEG": ["clean_0_1_relative", "clean_2_2_relative", "clean_1_3_relative", "clean_2_2_change"],
    "ECG": ["heart_rate_change", "rr_mad"],
    "EDA": ["eda_rise", "eda_late_change"],
    "Respiration": ["resp_log_amplitude", "resp_late_amp_ratio"],
    "Pupil": ["pupil_relative_change", "pupil_late_change"],
}
FEATURES = sum(GROUPS.values(), [])
CHANGES = {
    "EEG": ["clean_2_2_change"], "ECG": ["heart_rate_change"], "EDA": GROUPS["EDA"],
    "Respiration": ["resp_late_amp_ratio"], "Pupil": GROUPS["Pupil"],
}
QUALITY = ["clean_eeg_quality", "ecg_quality", "clean_gsr_quality", "resp_quality", "pupil_quality"]
CONTEXT = ["metadata_order", "actual_duration", "observed_exposure", *QUALITY]
ARMS = ("A", "B", "D")


def numeric(frame):
    arousal, valence = frame[RATINGS].to_numpy(float).T
    array = np.c_[arousal, valence, arousal**2, valence**2, arousal*valence, frame[CONTEXT].to_numpy(float)]
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite observed context for an otherwise eligible window")
    return array


def common(train, held):
    if set(train.participant_id) & set(held.participant_id):
        raise ValueError("Held recorded ID entered the common fit")
    if not train.day.eq(2).all() or not held.day.eq(2).all():
        raise ValueError("Mixed recording days")
    weight = 1 / train.participant_id.map(train.participant_id.value_counts()).to_numpy(float)
    weight /= weight.mean()
    z = numeric(train)
    mean = np.average(z, axis=0, weights=weight)
    sd = np.sqrt(np.average((z-mean)**2, axis=0, weights=weight))
    sd = np.where(sd > 1e-10, sd, 1.0)
    counts = train.groupby("canonical_video").participant_id.nunique()
    supported = sorted(counts[counts >= 2].index)
    video = OneHotEncoder(categories=[supported], handle_unknown="ignore", sparse_output=False).fit(train[["canonical_video"]])
    emotion = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[["intended_emotion"]])

    def design(frame, values):
        return np.c_[video.transform(frame[["canonical_video"]])/2,
                     emotion.transform(frame[["intended_emotion"]])/np.sqrt(.025*weight.sum()),
                     (values-mean)/sd/np.sqrt(.1*weight.sum())]

    target = train[FEATURES].to_numpy(float)
    fit = Ridge(alpha=1).fit(design(train, z), target, sample_weight=weight)
    estimate = fit.predict(design(held, numeric(held)))
    lo, hi = np.quantile(target, [.25,.75], axis=0)
    scale = (hi-lo)/1.349
    scale = np.where(scale > 1e-10, scale, np.where(target.std(axis=0) > 1e-10, target.std(axis=0), 1.0))
    return estimate, scale, supported


def split(session):
    ordered = session.loc[session.status.eq("ok")].sort_values(["start_s", "start_marker"])
    early = ordered.drop_duplicates("canonical_video").head(10)
    if early.empty:
        return early, ordered
    later = ordered.loc[ordered.start_s.gt(early.start_s.iloc[-1]) & ~ordered.canonical_video.isin(early.canonical_video)]
    return early, later


def shrink_profile(residuals, videos):
    means = residuals.groupby(videos).mean()
    n = len(means)
    return means.mean().to_numpy()*n/(n+5) if n else np.zeros(len(FEATURES))


def compare_errors(residual, correction, weights):
    if set(weights) != set(GROUPS) or any(not 0 <= v <= 1 for v in weights.values()):
        raise ValueError("Invalid frozen modality weights")
    if residual.shape != correction.shape or residual.shape[-1] != len(FEATURES):
        raise ValueError("Wrong feature dimensions")
    expanded = [weights[m] for m, cols in GROUPS.items() for _ in cols]
    return np.abs(np.concatenate((residual, residual-correction, residual-correction*expanded), axis=1))


def score(train, test, weights):
    # Candidate support is chosen on the verified chronology before filtering complete cases.
    usable = test.status.eq("ok") & test[RATINGS+FEATURES].notna().all(axis=1)
    held = test.loc[usable].copy()
    estimate, scale, supported = common(train, held)
    residual = pd.DataFrame(held[FEATURES].to_numpy()-estimate, index=held.index, columns=FEATURES)
    held["support"] = held.canonical_video.isin(supported)
    held["fold"] = -1
    pieces, cases = [], []
    for pid, session in test.groupby("participant_id"):
        early, later = split(session)
        source = held.loc[held.index.intersection(early.index)]
        source = source.loc[source.support]
        query = held.loc[held.index.intersection(later.index)]
        if set(source.canonical_video) & set(query.canonical_video) or (
            len(source) and len(query) and source.start_s.max() >= query.start_s.min()
        ):
            raise ValueError("Support overlaps query video or chronology")
        profile = shrink_profile(residual.loc[source.index], source.canonical_video)
        correction = np.where(query.support.to_numpy()[:,None], profile, 0.0) / scale
        values = compare_errors(residual.loc[query.index].to_numpy()/scale, correction, weights)
        table = query[META].copy()
        table[[f"{a}_{c}" for a in ARMS for c in FEATURES]] = values
        pieces.append(table)
        cases.append({"participant_id":pid,"C_profile_indices":source.index.tolist(),"query_indices":query.index.tolist(),
                      "fallback":int((~query.support).sum()) if len(source) else len(query)})
    result = pd.concat(pieces).sort_index()
    if not np.isfinite(result.iloc[:,len(META):].to_numpy()).all():
        raise ValueError("Nonfinite errors")
    return result, cases, scale.tolist(), supported


def id_scores(trials, groups=GROUPS):
    aggregates = {}
    for arm in ARMS:
        modalities = [trials[[f"{arm}_{c}" for c in cols]].mean(axis=1).to_numpy() for cols in groups.values()]
        aggregates[arm] = np.stack(modalities).mean(axis=0)
    t = pd.DataFrame(aggregates, index=trials.index)
    return t.groupby([trials.participant_id,trials.canonical_video]).mean().groupby(level=0).mean()


def paired(values):
    sample = np.asarray(values,float)
    rng = np.random.default_rng(301119)
    lo, hi = np.quantile(sample[rng.integers(0,len(sample),(10000,len(sample)))].mean(axis=1),[.025,.975])
    return {"gain":float(sample.mean()),"ci95":[float(lo),float(hi)],
            "improved":int((sample>1e-12).sum()),"worsened":int((sample< -1e-12).sum()),
            "tied":int((abs(sample)<=1e-12).sum())}
