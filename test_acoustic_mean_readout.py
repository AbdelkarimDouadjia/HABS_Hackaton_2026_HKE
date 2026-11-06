import unittest

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import acoustic_mean_readout as m
from test_cbramod_readout import fixture


def data():
    frame, _ = fixture()
    frame['audio_row'] = frame.feature_row
    rng = np.random.default_rng(20261112)
    arrays = {'mean': rng.normal(size=(len(frame),136)), 'sequence': rng.normal(size=(len(frame),680)),
        'available':np.ones(len(frame),dtype=bool)}
    arrays['available'][14:16] = False
    arrays['mean'][14:16] = np.nan;arrays['sequence'][14:16] = np.nan
    valid = frame.loc[frame.participant_id.eq('P0')].reset_index(drop=True)
    return m.previous.strict_training(frame,valid),valid,arrays


class AcousticMeanChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_duplicate_compression_exact_primal_and_unused_rows_cannot_fit(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(15,9));x[:,0]=1.
        train=np.array([0,2,2,1,0,3,4,4,4,1]);valid=np.array([5,6,7])
        people=np.array(['a']*2+['b']*3+['c']*5);y=rng.normal(size=(10,2))
        actual=m.standardized_ridge(x,train,valid,y,people)
        scaler=StandardScaler().fit(x[train]);z=scaler.transform(x)
        _,index,count=np.unique(people,return_inverse=True,return_counts=True)
        weight=1/count[index];weight/=weight.mean()
        for alpha in m.ALPHAS:
            model=Ridge(alpha=alpha,fit_intercept=False,solver='cholesky').fit(z[train],y,sample_weight=weight)
            np.testing.assert_allclose(actual[alpha][0],model.predict(z[train]),rtol=0,atol=1e-12)
            np.testing.assert_allclose(actual[alpha][1],model.predict(z[valid]),rtol=0,atol=1e-12)
        x[8:]=np.nan
        again=m.standardized_ridge(x,train,valid,y,people)
        for alpha in m.ALPHAS:np.testing.assert_array_equal(actual[alpha][1],again[alpha][1])

    def test_continuous_level_information_and_constant_context_control(self):
        x=np.linspace(-2,2,22)[:,None]
        train=np.tile(np.arange(20),20);valid=np.array([20,21])
        people=np.repeat(np.array(['a','b','c','d']),100)
        y=(2*(x[train,0]-x[train,0].mean()))[:,None]
        predicted=m.standardized_ridge(x,train,valid,y,people)[20.][1][:,0]
        self.assertGreater(predicted[1]-predicted[0],.3)
        train_frame,hidden,arrays=data()
        arrays['mean'][:]=1.;arrays['sequence'][:]=1.
        raw,_=m.fit_means(train_frame,hidden.drop(columns='rating_arousal'),arrays)
        for name,spec in m.MEANS.items():
            if spec is not None and spec[0]=='context':np.testing.assert_array_equal(raw[name],raw['semantic'])

    def test_nested_prior_query_blind_own_ten_and_exact_missing_fallback(self):
        train,valid,arrays=data()
        bank,diagnostics=m.fit_bank(train,valid.drop(columns='rating_arousal'),arrays)
        poison=valid.copy();poison.rating_arousal='forbidden query rating'
        repeated,_=m.fit_means(train,poison,arrays)
        for name in m.MEANS:np.testing.assert_array_equal(bank[name]['raw'],repeated[name])
        for record in diagnostics['inner_folds']:
            held=train.loc[train.participant_id.eq(record['participant_id'])]
            self.assertEqual(record['training_keys_sha256'],m.key_sha(m.previous.strict_training(train,held)))
        full=m.predictions(valid,np.arange(len(valid)),bank)
        hidden=valid.copy();hidden.loc[10:,'rating_arousal']=np.nan
        blind=m.predictions(hidden,np.arange(len(valid)),bank)
        for name in full:np.testing.assert_array_equal(full[name],blind[name])
        for name,spec in m.MEANS.items():
            if spec is not None:
                for style in m.STYLES:np.testing.assert_array_equal(full[name+'__'+style][-2:],full['semantic__'+style][-2:])
        hidden.loc[:9,'rating_arousal']=1.
        changed=m.predictions(hidden,np.arange(len(valid)),bank)
        self.assertGreater(np.max(abs(changed['acoustic_context_mean_a20__half']-full['acoustic_context_mean_a20__half'])),.01)


if __name__=='__main__':
    unittest.main()
