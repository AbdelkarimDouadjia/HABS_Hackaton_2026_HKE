import unittest

import numpy as np

import cbramod_features as old
import cbramod_regional_features as features
from process import REGIONS


class CBraModRegionalTest(unittest.TestCase):
    def test_region_definitions_match_frozen_baseline_and_global_prefix_is_exact(self):
        self.assertEqual(features.REGIONS, REGIONS)
        tokens = np.random.default_rng(20261110).normal(size=(2, 62, 10, 200)).astype(np.float32)
        result = features.pool_features(tokens)
        self.assertEqual(result.shape, (2, 2400))
        np.testing.assert_array_equal(result[:, :600], old.pool_features(tokens))

    def test_single_frontal_channel_impulse_has_analytic_spatial_means(self):
        tokens = np.zeros((1, 62, 10, 200))
        tokens[:, old.CHANNELS.index('Fp1')] = 1.
        result = features.pool_features(tokens)
        n = len(set(old.CHANNELS) & features.REGIONS[0])
        np.testing.assert_allclose(result[:, :200], 1 / 62)
        np.testing.assert_allclose(result[:, 600:800], 1 / n)
        np.testing.assert_allclose(result[:, 800:1200], 0., rtol=0, atol=1e-12)
        np.testing.assert_array_equal(result[:, 1200:], 0.)

    def test_central_change_does_not_enter_frontal_or_posterior_summaries(self):
        tokens = np.zeros((1, 62, 10, 200))
        tokens[:, old.CHANNELS.index('C3')] = np.arange(10)[None, :, None]
        result = features.pool_features(tokens)
        np.testing.assert_array_equal(result[:, 600:1200], 0.)
        np.testing.assert_array_equal(result[:, 1800:], 0.)
        self.assertGreater(float(abs(result[:, 1200:1800]).sum()), 0.)


if __name__ == '__main__':
    unittest.main()
