import unittest
import warnings
import numpy as np
from fast_alignment import normalize
from eegfm_study import normalize as reference


class AlignmentParityChecks(unittest.TestCase):
    def test_equivalence_for_dense_missing_constant_and_infinite_features(self):
        rng=np.random.default_rng(514);x=rng.normal(size=(60,80));people=np.repeat(['a','b','c'],20)
        x[3]=np.nan;x[22,3:9]=np.nan;x[:,12]=np.nan;x[:,13]=7.;x[40:,14]=np.inf;x[:,15]*=1e-8
        original=x.copy()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            np.testing.assert_allclose(normalize(x,people),reference(x,people),atol=1e-12,rtol=1e-12,equal_nan=True)
        np.testing.assert_array_equal(x,original)

    def test_all_missing_group_and_row_order_preserved(self):
        x=np.array([[1.,2.],[2.,4.],[np.nan,np.nan],[np.nan,np.nan]]);people=np.array(['a','a','b','b'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            np.testing.assert_allclose(normalize(x,people),reference(x,people),equal_nan=True)


if __name__=='__main__':unittest.main()
