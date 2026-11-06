import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from hierarchical_residual_study import cavity_target,predict,body,hierarchy
from marker_context import median_prior


class ConditionalResidualChecks(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(487);columns=list(dict.fromkeys(body.GROUPS['fusion']));rows=[]
        for person in range(5):
            for i in range(18):rows.append({**dict(zip(columns,rng.normal(size=len(columns)))),
                'participant_id':str(person),'intended_emotion':['fear','joy','neutral'][i%3],
                'video':str(i),'fm_index':len(rows),'rating_arousal':rng.uniform(1,9)})
        frame=pd.DataFrame(rows);return frame,rng.normal(size=(len(frame),40))

    def test_cavity_matches_explicit_leave_one_rating_out(self):
        f,_=self.fixture()
        with threadpool_limits(limits=1):prior=hierarchy.fit_prior(f,'latent_0.1');target=cavity_target(f,prior)
        j=4;pid=f.participant_id.iloc[j];owner=prior['people'].index(pid);k=prior['levels'].index(f.intended_emotion.iloc[j])
        n=prior['count'][owner].copy();s=prior['sum'][owner].copy();noise=prior['noise'][owner]
        r=f.rating_arousal.to_numpy()-median_prior(f,f,'intended_emotion');n[k]-=1;s[k]-=r[j]
        v=np.linalg.inv(np.linalg.inv(prior['covariance'])+np.diag(n/noise));mean=v@(s/noise)
        self.assertAlmostEqual(target[j],r[j]-mean[k],places=10)

    def test_query_ratings_never_enter_physiology_heads(self):
        f,embeddings=self.fixture();train=f.loc[f.participant_id.ne('4')];valid=f.loc[f.participant_id.eq('4')].reset_index(drop=True)
        blind=valid.copy();blind.loc[10:,'rating_arousal']=np.nan
        with threadpool_limits(limits=1):a=predict(train,valid,embeddings);b=predict(train,blind,embeddings)
        self.assertEqual(len(a['zero']),33);self.assertEqual(len(a['ten_ratings']),66)
        for setting in a:
            for name in a[setting]:
                np.testing.assert_allclose(a[setting][name],b[setting][name],atol=1e-10);self.assertTrue(np.isfinite(a[setting][name]).all())


if __name__=='__main__':unittest.main()
