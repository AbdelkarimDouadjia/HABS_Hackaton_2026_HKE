import unittest
import pandas as pd
from marker_context import intended_context,median_prior


class MarkerContextChecks(unittest.TestCase):
    def test_intended_category_uses_only_event_lookup(self):
        f=pd.DataFrame({'start_marker':[10100,10800,10900,10700,99999],
                        'rating_arousal':[1,2,3,4,5],'expected_emotion_label':['wrong']*5})
        self.assertEqual(intended_context(f).tolist(),['anger','relaxation','guilt','excitement','missing_context'])
        changed=f.copy();changed.rating_arousal=999;changed.expected_emotion_label='also wrong'
        self.assertEqual(intended_context(f).tolist(),intended_context(changed).tolist())

    def test_missing_context_falls_back_to_training_median(self):
        train=pd.DataFrame({'intended_emotion':['anger','anger','relaxation'],'rating_arousal':[6.,8.,2.]})
        test=pd.DataFrame({'intended_emotion':['unseen']})
        self.assertEqual(median_prior(train,test,'intended_emotion')[0],6.)


if __name__=='__main__':unittest.main()
