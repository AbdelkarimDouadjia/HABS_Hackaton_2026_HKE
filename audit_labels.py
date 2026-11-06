"""Trace trial labels to the released CSV and independently timed session metadata."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyedflib

KEYS = ["participant_id", "day", "start_marker"]


def reconcile(features, data_dir):
    """Preserve official labels; expose metadata-only ratings for sensitivity analysis."""
    labels = pd.read_csv(data_dir / "labels_train.csv", na_values=["TESTSUBJECT"])
    for col in ("day", "start_marker", "rating_arousal"):
        labels[col] = pd.to_numeric(labels[col], errors="coerce")
    labels = labels.loc[labels.day == 1, KEYS + ["video", "rating_arousal", "cohort"]]
    if labels.duplicated(KEYS).any():
        raise ValueError("Ambiguous official label key.")
    base = features.drop(columns=[c for c in ["video", "rating_arousal", "cohort", "label_available"] if c in features])
    base = base.merge(labels, on=KEYS, how="left", validate="one_to_one", indicator="csv_row")
    metadata_rows = []
    for participant in sorted(base.participant_id.unique()):
        directory = data_dir / "PREPROCESSED" / participant
        metadata = json.loads((directory / f"{participant}_day-1_metadata.json").read_text(encoding="utf-8"))
        export = metadata["dataset_export"]
        if export["participant_id"] != participant or str(export["day"]) not in ("day1", "day-1", "1"):
            raise ValueError("Session identifiers disagree with metadata path.")
        origin = export["segments"]["emotion-video"]["metadata_time_origin_s"]
        with pyedflib.EdfReader(str(directory / f"{participant}_day-1_task-emotion-video_multimodal.bdf")) as reader:
            onsets, _, codes = reader.readAnnotations()
        event_times = {}
        for onset, code in zip(onsets, codes):
            if code in event_times:
                raise ValueError(f"Ambiguous repeated BDF marker {participant}/{code}.")
            event_times[code] = float(onset)
        events = [e for e in metadata["events"] if e.get("trial_type") == "emotion_video"]
        ids = [e["marker_id"] for e in events]
        if len(ids) != len(set(ids)):
            raise ValueError("Ambiguous metadata marker.")
        for event in events:
            marker = int(event["marker_id"])
            expected_onset = float(event["onset_s"]) - origin
            observed_onset = event_times.get(str(marker), np.nan)
            metadata_rows.append({"participant_id": participant, "day": 1, "start_marker": marker,
                                  "metadata_video": event.get("media_file"),
                                  "metadata_arousal": event.get("arousal_score"),
                                  "metadata_rating_tool": event.get("rating_tool"),
                                  "timing_error_s": abs(expected_onset - observed_onset)})
    result = base.merge(pd.DataFrame(metadata_rows), on=KEYS, how="left", validate="one_to_one")
    result["metadata_arousal"] = pd.to_numeric(result.metadata_arousal, errors="coerce")
    result["metadata_valid"] = (result.metadata_arousal.between(1, 9)
                                & result.metadata_video.notna() & result.timing_error_s.le(.05))
    result["csv_valid"] = result.rating_arousal.between(1, 9) & result.video.notna()
    result["rating_disagreement"] = (result.csv_valid & result.metadata_valid
                                      & ~np.isclose(result.rating_arousal, result.metadata_arousal))
    result["video_disagreement"] = (result.video.notna() & result.metadata_video.notna()
                                     & result.video.ne(result.metadata_video))
    if result.video_disagreement.any():
        raise ValueError("Metadata/CSV video identity disagreement; stop before modeling.")
    result["resolution"] = np.select(
        [result.csv_valid & result.rating_disagreement, result.csv_valid, result.metadata_valid],
        ["official_csv_retained_despite_metadata_conflict", "official_csv", "metadata_only_sensitivity"],
        default="unresolved_excluded")
    return result


def analysis_labels(audited, policy):
    if policy not in ("official_csv", "metadata_sensitivity"):
        raise ValueError("Unknown label policy.")
    result = audited.copy()
    result["label_source"] = np.where(result.csv_valid, "official_csv", "unavailable")
    if policy == "metadata_sensitivity":
        fallback = ~result.csv_valid & result.metadata_valid
        result.loc[fallback, "rating_arousal"] = result.loc[fallback, "metadata_arousal"]
        result.loc[fallback, "video"] = result.loc[fallback, "metadata_video"]
        result.loc[fallback, "label_source"] = "metadata_only"
    return result.loc[result.label_source.ne("unavailable")].reset_index(drop=True)
