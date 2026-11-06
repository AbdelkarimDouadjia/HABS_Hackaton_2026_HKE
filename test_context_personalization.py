import unittest
import copy
from context_personalization import timing_rows


class ContextTimingChecks(unittest.TestCase):
    def test_event_annotations_cannot_supply_labels_or_predictions(self):
        m={'dataset_export':{'segments':{'emotion-video':{'metadata_time_origin_s':100.,'duration_s':40.}}},
           'events':[{'marker_id':10100,'onset_s':100.,'duration_s':10.,'trial_type':'emotion_video',
                      'arousal_score':9.,'emotion_label':'fear'},
                     {'marker_id':10200,'onset_s':135.,'duration_s':10.,'trial_type':'emotion_video'}]}
        a=timing_rows(m);changed=copy.deepcopy(m)
        changed['events'][0]['arousal_score']=-999;changed['events'][0]['emotion_label']='wrong'
        self.assertTrue(a.equals(timing_rows(changed)))
        self.assertEqual(a.start_marker.tolist(),[10100]);self.assertEqual(a.start_s.tolist(),[0.])


if __name__=='__main__':unittest.main()
