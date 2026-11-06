import unittest
import numpy as np
import pandas as pd
import candidate_pool_metadata as model


class CandidateMetadataTest(unittest.TestCase):
    def labels(self):
        rows = pd.DataFrame({'participant_id': ['new'] * 3, 'day': ['2'] * 3, 'cohort': ['2'] * 3,
            'start_marker': ['10100', '10200', '10300'], 'video': ['a.mp4', 'b.mp4', 'c.mp4'],
            'rating_arousal': ['1', '8', '4']})
        for name in model.FIELDS:
            rows[name] = 'default'
        return rows

    def test_candidate_outcomes_discarded_before_metadata_parsing(self):
        raw = self.labels()
        before = model.input_labels(raw)
        raw.rating_arousal = ['9', '2', '6']
        pd.testing.assert_frame_equal(before, model.input_labels(raw))
        self.assertTrue(before.rating_arousal.isna().all())

    def test_complete_boundaries_and_video_disagreement(self):
        metadata = {'dataset_export': {'segments': {'emotion-video': {'metadata_time_origin_s': 100., 'duration_s': 20.}}},
            'events': [{'marker_id': marker, 'trial_type': 'emotion_video', 'onset_s': onset, 'duration_s': 10., 'media_file': name}
                for marker, onset, name in [(10100, 100., 'a.mp4'), (10200, 110., 'wrong.mp4'), (10300, 125., 'c.mp4')]]}
        frame, report = model.matched_inputs(model.input_labels(self.labels()), metadata)
        self.assertEqual(frame.start_marker.tolist(), [10100, 10200])
        self.assertEqual(report['video_mismatches'], 1)
        self.assertTrue(np.isnan(frame.rating_arousal).all())
        metadata['events'][1]['media_file'] = None
        _, missing = model.matched_inputs(model.input_labels(self.labels()), metadata)
        self.assertEqual(missing['video_mismatches'], 1)
        missing_labels = self.labels()
        missing_labels.loc[1, 'video'] = None
        _, missing_both = model.matched_inputs(model.input_labels(missing_labels), metadata)
        self.assertEqual(missing_both['video_mismatches'], 1)
        duplicate = model.input_labels(self.labels())
        duplicate.loc[1, 'start_marker'] = 10100
        with self.assertRaises(ValueError):
            model.matched_inputs(duplicate, metadata)


if __name__ == '__main__':
    unittest.main()
