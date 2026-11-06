import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from rating_style_study import posterior,predict_styles,query_mask,category_covariance
from modal_study import GROUPS


class RatingStyleChecks(unittest.TestCase):
    def test_posterior_transfers_category_specific_calibration(self):
        f=pd.DataFrame({'intended_emotion':['fear','joy','fear','joy','unknown']})
        cov=category_covariance(['fear','joy'],np.eye(2)*4,f)
        prediction=posterior(cov,np.array([2.,-2.]),2,.5)
        np.testing.assert_allclose(prediction,[16/9,-16/9,0])

    def test_query_targets_and_masked_descriptions_never_enter_prediction(self):
        rng=np.random.default_rng(17);rows=[]
        for person in range(5):
            for i in range(16):
                rows.append({**dict(zip(GROUPS['all'],rng.normal(size=len(GROUPS['all'])))),
                    'participant_id':str(person),'fm_index':len(rows),'rating_arousal':rng.uniform(1,9),
                    'intended_emotion':'fear' if i%2 else 'joy','video':str(i),'default_emotion_label':'fear'})
        f=pd.DataFrame(rows);train=f.loc[f.participant_id.ne('4')];valid=f.loc[f.participant_id.eq('4')].reset_index(drop=True)
        valid.loc[7,'video']=valid.loc[0,'video'];self.assertFalse(query_mask(valid,5)[2])
        changed=valid.copy();changed.loc[5:,'rating_arousal']=np.nan;changed.default_emotion_label='TESTSUBJECT'
        e=rng.normal(size=(len(f),40))
        with threadpool_limits(limits=1):a=predict_styles(train,valid,e,5);b=predict_styles(train,changed,e,5)
        self.assertEqual(len(a),25)
        for name in a:
            np.testing.assert_allclose(a[name],b[name]);self.assertTrue(np.isfinite(a[name]).all())
            self.assertEqual(len(a[name]),10)


if __name__=='__main__':unittest.main()
