import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import context_affect_readout as m
from test_acoustic_mean_readout import data


class ContextAffectChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.limits=threadpool_limits(limits=1)
    @classmethod
    def tearDownClass(cls):cls.limits.restore_original_limits()

    def test_weighted_primal_matches_direct_solution_and_group_design_norm(self):
        rng=np.random.default_rng(81);x=rng.normal(size=(37,9));z=rng.normal(size=(7,9));y=rng.normal(size=37)
        people=np.array(['a']*7+['b']*11+['c']*19)
        actual=m.weighted_ridge(x,z,y,people)
        _,ix,count=np.unique(people,return_inverse=True,return_counts=True)
        weight=1/count[ix];weight/=weight.mean()
        for alpha,value in actual.items():
            expected=z@np.linalg.solve(x.T@np.diag(weight)@x+alpha*np.eye(9),x.T@(weight*y))
            np.testing.assert_allclose(value,expected,rtol=0,atol=1e-12)
        group=pd.Series(['fear','joy','calm']*12+['fear'],dtype='string')
        design=m.group_design(x,group,['calm','fear','joy'])
        np.testing.assert_allclose((design**2).sum(axis=1),(x**2).sum(axis=1),rtol=0,atol=1e-13)
        single=m.group_design(x,pd.Series(['fear']*len(x),dtype='string'),['fear'])
        single_query=m.group_design(z,pd.Series(['fear']*len(z),dtype='string'),['fear'])
        duplicated=m.weighted_ridge(single,single_query,y,people)
        for alpha in m.ALPHAS:np.testing.assert_allclose(actual[alpha],duplicated[alpha],rtol=0,atol=1e-12)
        offset=m.group_design(x,group,['calm','fear','joy'],'offset')
        expected=np.c_[x,3*np.column_stack([group.eq(value).to_numpy() for value in ['calm','fear','joy']])]/np.sqrt(2)
        np.testing.assert_array_equal(offset,expected)

    def test_opposing_synthetic_group_slopes_recovered_on_unseen_rows(self):
        rng=np.random.default_rng(82);x=rng.uniform(-1,1,size=(480,9));z=rng.uniform(-1,1,size=(200,9))
        group=pd.Series(['fear']*240+['joy']*240,dtype='string');held=pd.Series(['fear']*100+['joy']*100,dtype='string')
        y=np.where(group.eq('fear'),1.,-1.)*1.5*x[:,0]
        truth=np.where(held.eq('fear'),1.,-1.)*1.5*z[:,0]
        people=np.repeat(np.arange(24),20)
        additive=m.weighted_ridge(x,z,y,people)[20.]
        conditional=m.weighted_ridge(m.group_design(x,group,['fear','joy']),m.group_design(z,held,['fear','joy']),y,people)[20.]
        self.assertLess(np.mean(abs(conditional-truth)),.4*np.mean(abs(additive-truth)))

    def test_raw_query_blind_training_only_groups_and_unknown_fallback(self):
        train,valid,arrays=data()
        raw,_,fallback,geometry=m.mean_details(train,valid.drop(columns='rating_arousal'),arrays)
        poison=valid.copy();poison.rating_arousal='unread target'
        other,_=m.fit_means(train,poison,arrays)
        for name in m.MEANS:np.testing.assert_array_equal(raw[name],other[name])
        unknown=valid.copy();unknown.pre_default='new-before-task-group'
        alternate,_,flags,_=m.mean_details(train,unknown.drop(columns='rating_arousal'),arrays)
        for alpha in m.ALPHAS:
            np.testing.assert_array_equal(alternate[f'default_a{alpha:g}'],alternate[f'global_a{alpha:g}'])
            self.assertTrue(flags[f'default_a{alpha:g}'].all())
            np.testing.assert_array_equal(alternate[f'default_offset_a{alpha:g}'],alternate[f'global_a{alpha:g}'])
            self.assertTrue(flags[f'default_offset_a{alpha:g}'].all())
        poisoned={key:value.copy() for key,value in arrays.items()}
        for view in ['mean','sequence']:
            poisoned[view]=np.vstack([arrays[view],np.full((2,arrays[view].shape[1]),np.nan)])
        poisoned['available']=np.r_[arrays['available'],True,True]
        again,_=m.fit_means(train,valid.drop(columns='rating_arousal'),poisoned)
        for name in m.MEANS:np.testing.assert_array_equal(raw[name],again[name])
        constant={key:value.copy() for key,value in arrays.items()};constant['mean'][:]=1.
        unchanged,_=m.fit_means(train,valid.drop(columns='rating_arousal'),constant)
        for name,spec in m.MEANS.items():
            if spec is not None and not spec[0].endswith('_offset'):np.testing.assert_array_equal(unchanged[name],unchanged['semantic'])

    def test_full_semantic_inheritance_own10_missing_unknown_and_calibration_blind(self):
        train,valid,arrays=data();unknown=valid.copy();unknown.loc[11,'pre_default']='new-before-task-group'
        bank,diagnostic=m.fit_bank(train,unknown.drop(columns='rating_arousal'),arrays)
        original,source=m.reference.reference.fit_bank(train,unknown.drop(columns='rating_arousal'),arrays)
        for key in ['raw_sha256','residual_sha256','reference_sha256','joint_covariance_sha256']:
            self.assertEqual(diagnostic['models']['semantic'][key],source['models']['semantic'][key])
        hidden=unknown.copy();hidden.loc[10:,'rating_arousal']=np.nan;positions=np.arange(len(valid))
        actual=m.predictions(hidden,positions,bank);full=m.predictions(unknown,positions,bank)
        parent=m.reference.reference.predictions(hidden,positions,original)
        for name,value in actual.items():
            np.testing.assert_array_equal(value,full[name])
            np.testing.assert_array_equal(value[-2:],actual['semantic__'+name.rsplit('__',1)[1]][-2:])
        for style in m.STYLES:
            np.testing.assert_array_equal(actual['semantic__'+style],parent['semantic__'+style])
            for alpha in m.ALPHAS:
                self.assertEqual(actual[f'default_a{alpha:g}__{style}'][1],actual[f'global_a{alpha:g}__{style}'][1])
                self.assertEqual(actual[f'default_offset_a{alpha:g}__{style}'][1],actual[f'global_a{alpha:g}__{style}'][1])
        hidden.loc[:9,'rating_arousal']=1.
        changed=m.predictions(hidden,positions,bank)
        self.assertGreater(abs(changed['global_a20__half']-actual['global_a20__half']).max(),.01)


if __name__=='__main__':unittest.main()
