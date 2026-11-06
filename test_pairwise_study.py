import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from pairwise_study import GROUPS,MODELS,training_pairs,query_rows,fit_delta,predict_choice,prior_value


class PairwiseChecks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(123);rows=[]
        for person in range(4):
            for trial in range(24):
                x=rng.normal(size=len(GROUPS['all']))
                rows.append({**dict(zip(GROUPS['all'],x)),'participant_id':f'P{person:03}',
                    'video':f'video_{person}_{trial}','start_s':trial,'start_marker':trial,
                    'rating_arousal':np.clip(4+.5*person+.5*x[0],1,9),'cohort':2})
        return pd.DataFrame(rows)

    def test_symmetric_pairs_and_person_offset_invariance(self):
        f=self.fixture();x,y,owners,unit=training_pairs(f,GROUPS['new'],'raw')
        changed=f.copy();changed.rating_arousal+=changed.participant_id.map({'P000':10,'P001':20,'P002':30,'P003':40})
        xx,yy,oo,uu=training_pairs(changed,GROUPS['new'],'raw')
        np.testing.assert_allclose(x,xx);np.testing.assert_allclose(y,yy,atol=1e-12)
        self.assertAlmostEqual(y.mean(),0);self.assertEqual(set(owners),set(f.participant_id))

    def test_query_video_cannot_repeat_calibration(self):
        f=self.fixture().iloc[:24].copy();f.loc[12,'video']=f.iloc[0].video
        q=query_rows(f,10);self.assertNotIn(12,set(q.start_marker));self.assertTrue(set(q.video).isdisjoint(f.video.iloc[:10]))

    def test_query_targets_do_not_change_any_prediction(self):
        f=self.fixture();train=f.loc[f.participant_id.ne('P003')];test=f.loc[f.participant_id.eq('P003')].copy()
        changed=test.copy();changed.iloc[10:,changed.columns.get_loc('rating_arousal')]=-999
        with threadpool_limits(limits=1):
            for name in MODELS:
                fitted=fit_delta(name,train);choice=name+'__s5__b0.25'
                a=predict_choice(choice,train,test,10,fitted);b=predict_choice(choice,train,changed,10,fitted)
                np.testing.assert_allclose(a,b);self.assertTrue(np.isfinite(a).all());self.assertTrue(((a>=1)&(a<=9)).all())

    def test_zero_difference_returns_prior_even_with_missing_sensors(self):
        f=self.fixture();train=f.loc[f.participant_id.ne('P003')];test=f.loc[f.participant_id.eq('P003')].copy()
        test[GROUPS['all']]=np.nan
        test['start_s']=0.
        with threadpool_limits(limits=1):
            for name in MODELS:
                p=predict_choice(name+'__s5__b1',train,test,10)
                np.testing.assert_allclose(p,prior_value(train,test.rating_arousal.iloc[:10].to_numpy(),5))

    def test_neighbor_ties_include_all_equal_anchors(self):
        f=self.fixture();train=f.loc[f.participant_id.ne('P003')];test=f.loc[f.participant_id.eq('P003')].copy()
        test[GROUPS['all']]=0.;test.iloc[:10,test.columns.get_loc('rating_arousal')]=[1,1,1,9,9,9,9,9,9,9]
        for name in ['core_knn_local','new_knn_local','all_knn_local']:
            np.testing.assert_allclose(predict_choice(name+'__s0__b1',train,test,10),9)

    def test_local_metric_does_not_use_training_labels(self):
        f=self.fixture();train=f.loc[f.participant_id.ne('P003')];test=f.loc[f.participant_id.eq('P003')].copy()
        changed=train.copy();changed.rating_arousal=999
        for name in ['core_knn_local','new_knn_local','all_knn_local']:
            a=predict_choice(name+'__s0__b1',train,test,10)
            b=predict_choice(name+'__s0__b1',changed,test,10)
            np.testing.assert_allclose(a,b)


if __name__=='__main__':unittest.main()
