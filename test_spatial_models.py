import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from spatial_models import prepare_covariances,spoc_filters,spoc_features,log_features


class SpatialModelChecks(unittest.TestCase):
    def covariance(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(30,3,2,5,5));return x@np.swapaxes(x,-1,-2)+np.eye(5)

    def test_alignment_removes_scalar_gain_per_person(self):
        c=self.covariance();ids=np.array(['a']*15+['b']*15)
        a,valid=prepare_covariances(c,ids,True);cc=c.copy();cc[:15]*=100;cc[15:]*=.01
        b,_=prepare_covariances(cc,ids,True);np.testing.assert_allclose(a,b,atol=1e-10)
        for pid in ['a','b']:np.testing.assert_allclose(a[ids==pid,0].mean(axis=0),np.broadcast_to(np.eye(5),(2,5,5)),atol=1e-10)

    def test_missing_windows_do_not_produce_fake_signal(self):
        c=self.covariance();c[0]=np.nan;a,valid=prepare_covariances(c,np.array(['a']*30),True)
        full,change=log_features(a,valid);self.assertTrue(np.isnan(full[0]).all());self.assertTrue(np.isnan(change[0]).all())
        self.assertTrue(np.isfinite(full[1:]).all())

    def test_spoc_recovers_covarying_source_power(self):
        rng=np.random.default_rng(10);y=np.linspace(-1,1,80);mix=rng.normal(size=(5,5))
        cov=[]
        for z in y:
            powers=np.r_[np.exp(2*z),np.ones(4)]
            c=(mix*powers)@mix.T+np.eye(5)*.01;cov.append(c)
        c=np.broadcast_to(np.array(cov)[:,None,None],(80,3,1,5,5)).copy()
        filt=spoc_filters(c,y,np.ones(80,dtype=bool),np.ones(80),n_components=1)
        features=spoc_features(c,filt,np.ones(80,dtype=bool))
        self.assertGreater(np.corrcoef(features[:,0],y)[0,1],.99)

    def test_feature_bank_does_not_use_test_targets(self):
        from modal_study import GROUPS
        from spatial_study import feature_bank
        rng=np.random.default_rng(78);rows=[]
        for person in range(5):
            for i in range(20):
                rows.append({**dict(zip(GROUPS['all'],rng.normal(size=len(GROUPS['all'])))),
                    'participant_id':str(person),'rating_arousal':rng.uniform(1,9),'default_emotion_label':'fear' if i%2 else 'joy',
                    'spatial_quality':1.,'cov_index':len(rows)})
        frame=pd.DataFrame(rows);x=rng.normal(size=(100,3,2,5,5));cov=x@np.swapaxes(x,-1,-2)+np.eye(5)
        train=frame.loc[frame.participant_id.ne('4')];test=frame.loc[frame.participant_id.eq('4')].copy()
        changed=test.copy();changed.rating_arousal=-999
        with threadpool_limits(limits=1):
            a=feature_bank(train,test,cov);b=feature_bank(train,changed,cov)
        np.testing.assert_allclose(a[1],b[1])
        for name in a[0]:
            np.testing.assert_allclose(a[0][name][0],b[0][name][0]);np.testing.assert_allclose(a[0][name][1],b[0][name][1])
        self.assertFalse(np.allclose(a[0]['aligned_spoc'][0],a[0]['dynamic_spoc'][0]),
                         'Full-power and temporal-change spatial filters must be distinct comparisons')


if __name__=='__main__':unittest.main()
