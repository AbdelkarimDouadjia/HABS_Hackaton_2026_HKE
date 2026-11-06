import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from audit_labels import analysis_labels, reconcile


class LabelPolicyChecks(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({"csv_valid": [True, False, False],
                                  "metadata_valid": [True, True, False],
                                  "rating_arousal": [6., float("nan"), float("nan")],
                                  "metadata_arousal": [5., 3., 4.],
                                  "video": ["a.mp4", None, None],
                                  "metadata_video": ["a.mp4", "b.mp4", "c.mp4"]})

    def test_official_conflict_is_never_overwritten(self):
        for policy in ("official_csv", "metadata_sensitivity"):
            result = analysis_labels(self.rows, policy)
            self.assertEqual(result.iloc[0].rating_arousal, 6)
            self.assertEqual(result.iloc[0].label_source, "official_csv")

    def test_recovery_is_explicit_and_invalid_metadata_stays_excluded(self):
        self.assertEqual(len(analysis_labels(self.rows, "official_csv")), 1)
        result = analysis_labels(self.rows, "metadata_sensitivity")
        self.assertEqual(len(result), 2)
        self.assertEqual(result.iloc[1].label_source, "metadata_only")
        self.assertEqual(result.iloc[1].video, "b.mp4")
        self.assertEqual(result.iloc[1].rating_arousal, 3)

    def test_bad_metadata_timing_blocks_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame({"participant_id": ["P001"], "day": [1], "start_marker": [10100],
                          "video": ["a.mp4"], "rating_arousal": [7], "cohort": [1]}).to_csv(root / "labels_train.csv", index=False)
            folder = root / "PREPROCESSED/P001"
            folder.mkdir(parents=True)
            metadata = {"dataset_export": {"participant_id": "P001", "day": "day1",
                        "segments": {"emotion-video": {"metadata_time_origin_s": 100}}},
                        "events": [{"trial_type": "emotion_video", "marker_id": 10100, "onset_s": 110,
                                    "media_file": "a.mp4", "arousal_score": 7},
                                   {"trial_type": "emotion_video", "marker_id": 10200, "onset_s": 150,
                                    "media_file": "b.mp4", "arousal_score": 4}]}
            (folder / "P001_day-1_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            features = pd.DataFrame({"participant_id": ["P001", "P001"], "day": [1, 1], "start_marker": [10100, 10200]})
            with patch("audit_labels.pyedflib.EdfReader") as reader:
                reader.return_value.__enter__.return_value.readAnnotations.return_value = ([10., 20.], [0., 0.], ["10100", "10200"])
                audited = reconcile(features, root)
            self.assertEqual(audited.resolution.tolist(), ["official_csv", "unresolved_excluded"])
            self.assertEqual(len(analysis_labels(audited, "metadata_sensitivity")), 1)


if __name__ == "__main__":
    unittest.main()
