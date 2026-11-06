import unittest
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import personal_affect_metric as m
from test_acoustic_mean_readout import data


class LearnedAffectMetricChecks(unittest.TestCase):
    def test_known_individual_direction_recovers_in_unseen_synthetic_people(self):
        with threadpool_limits(limits=1):
            rng=np.random.default_rng(740)
            covariance=np.diag([2.]+[.005]*8)
            cases=[]
            for _ in range(32):
                x=rng.normal(size=(35,9))/3
                person=rng.multivariate_normal(np.zeros(9),covariance)
                cases.append({'x':x,'base':np.zeros((35,35)),
                    'residual':x@person+rng.normal(scale=.15,size=35),
                    'profile':np.ones(35),'noise':np.array([.0225]),'weights':np.array([1.])})
            learned,_=m.fit_metric(cases)
            self.assertGreater(learned[0,0],10*np.median(np.diag(learned)[1:]))
            error,control=[],[]
            for _ in range(20):
                x=rng.normal(size=(30,9))/3
                truth=x@rng.multivariate_normal(np.zeros(9),covariance)
                observed=truth+rng.normal(scale=.15,size=30)
                predicted=m.signal.adjustment(x@learned@x.T,observed[:10],np.ones(30),np.array([.0225]),np.array([1.]))
                error.extend(abs(predicted-observed[10:]))
                control.extend(abs(observed[10:]))
            self.assertLess(np.mean(error),.65*np.mean(control))

    def test_gaussian_mixture_moments_against_direct_observation_covariance(self):
        rng=np.random.default_rng(741)
        cases=[]
        for n in [12,17,21]:
            x=rng.normal(size=(n,3));u=rng.normal(size=(n,2))
            cases.append({'x':x,'base':u@u.T*.2,'residual':rng.normal(size=n),
                'profile':rng.uniform(.5,1.5,size=n),'noise':np.array([.3,2.]),'weights':np.array([.4,.6])})
        c=np.array([[.7,.1,-.05],[.1,.3,.02],[-.05,.02,.4]])
        records=m.sufficient_statistics(cases)
        for case,record in zip(cases,records):
            terms,second=[],[]
            x,y=case['x'],case['residual']
            for noise,weight in zip(case['noise'],case['weights']):
                a=case['base']+x@c@x.T+noise*np.diag(case['profile'])
                sign,det=np.linalg.slogdet(a);self.assertEqual(sign,1)
                mean=c@x.T@np.linalg.solve(a,y)
                variance=c-c@x.T@np.linalg.solve(a,x@c)
                second.append(variance+np.outer(mean,mean))
                terms.append(np.log(weight)-.5*(det+y@np.linalg.solve(a,y)+len(y)*np.log(2*np.pi)))
            evidence=logsumexp(terms)
            expected=np.einsum('k,kij->ij',np.exp(np.array(terms)-evidence),np.array(second))
            actual,moment=m.posterior_moments(c,record)
            self.assertAlmostEqual(actual,evidence,places=11)
            np.testing.assert_allclose(moment,expected,rtol=0,atol=2e-13)
        initial=.25*np.eye(3)
        weighted=sum(m.posterior_moments(initial,r)[1]/r['n'] for r in records)/sum(1/r['n'] for r in records)
        expected=(1-m.SHRINK)*weighted+m.SHRINK*np.diag(np.diag(weighted))+1e-6*np.eye(3)
        actual,trace=m.fit_metric(cases,iterations=1)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-14)
        self.assertEqual(len(trace),1)

    def test_only_training_available_coordinates_fit_and_extrapolation_is_bounded(self):
        rng=np.random.default_rng(742);f=rng.normal(size=(30,18));available=np.ones(30,dtype=bool)
        available[9]=False;f[9]=np.nan
        x,z,a,b,center,scale=m.coordinates(f,np.arange(10),np.array([10,11]),available)
        np.testing.assert_allclose(center,f[:9,:9].mean(axis=0))
        altered=f.copy();altered[12:]=np.nan
        again=m.coordinates(altered,np.arange(10),np.array([10,11]),available)
        for u,v in zip((x,z,a,b,center,scale),again):np.testing.assert_array_equal(u,v)
        altered[10,:9]=1e20
        self.assertLessEqual(abs(m.coordinates(altered,np.arange(10),np.array([10,11]),available)[1]).max(),5/3)
        np.testing.assert_array_equal(x[9],0)

    def test_full_semantic_inheritance_query_blind_and_exact_fallbacks(self):
        with threadpool_limits(limits=1):
            train,valid,arrays=data()
            bank,diag=m.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
            inherited,old=m.content.reference.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
            for key in ['residual_sha256','raw_sha256','reference_sha256','joint_covariance_sha256']:
                self.assertEqual(diag[key],old['models']['semantic'][key])
            hidden=valid.copy();hidden.loc[10:,'rating_arousal']=np.nan
            positions=np.arange(len(valid))
            actual=m.predictions(hidden,positions,bank)
            full=m.predictions(valid,positions,bank)
            parent=m.content.reference.predictions(hidden,positions,inherited)['semantic__joint']
            np.testing.assert_array_equal(actual['joint'],parent)
            for name in m.HEADS:
                np.testing.assert_array_equal(actual[name],full[name])
                np.testing.assert_array_equal(actual[name][-2:],parent[-2:])
            for entry in bank['signals'].values():entry['strength']=0.
            zero=m.predictions(hidden,positions,bank)
            for value in zero.values():np.testing.assert_array_equal(value,parent)
            for entry in bank['signals'].values():entry['strength']=1.
            hidden.loc[10:,'pre_default']='unseen-before-task-default'
            fallback=m.predictions(hidden,positions,bank)
            for value in fallback.values():np.testing.assert_array_equal(value,fallback['joint'])
            hidden.loc[:9,'rating_arousal']=1.
            changed=m.predictions(hidden,positions,bank)
            self.assertGreater(abs(changed['joint']-fallback['joint']).max(),.01)


if __name__ == '__main__':
    unittest.main()
