import unittest
import numpy as np
from threadpoolctl import threadpool_limits
from test_spectral_readouts import fixture
import conditional_physiology as model


class ConditionalPhysiologyChecks(unittest.TestCase):
    def test_explicit_interaction_recovers_opposite_context_slopes_on_new_samples(self):
        rng = np.random.default_rng(320)
        train_values, valid_values = rng.normal(size=2048), rng.normal(size=256)
        x, z = np.tile(train_values, 2)[:, None], np.tile(valid_values, 2)[:, None]
        tx = np.repeat(np.eye(2), len(train_values), axis=0)
        tz = np.repeat(np.eye(2), len(valid_values), axis=0)
        target = np.r_[train_values, -train_values]
        truth = np.r_[valid_values, -valid_values]
        with threadpool_limits(limits=1):
            additive = model.fit_ridge(np.c_[x, tx], np.c_[z, tz], target, np.ones(len(target)), 100)
            conditional = model.fit_ridge(np.c_[x, tx, model.interaction(x, tx)],
                np.c_[z, tz, model.interaction(z, tz)], target, np.ones(len(target)), 100)
        self.assertGreater(np.mean(abs(additive - truth)), .5)
        self.assertLess(np.mean(abs(conditional - truth)), .08)
        np.testing.assert_array_equal(model.interaction(np.array([[np.nan, 2.]]), np.zeros((1, 3))), np.zeros((1, 6)))

    def test_hidden_query_reports_and_exact_unavailable_physiology_fallback(self):
        train, valid, _ = fixture()
        for name in model.QUALITY:
            if name not in train:
                train[name], valid[name] = 10., 10.
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        for name in ['rating_valence', 'rating_dominance', 'final_emotion_label', 'flagged_outliers']:
            hidden[name] = 'unavailable post-task response'
        missing = valid.copy()
        missing.loc[12, model.PHYSICAL] = np.nan
        with threadpool_limits(limits=1):
            a, diag = model.predict(train, valid)
            b, other = model.predict(train, hidden)
            effects, fallback, available, missing_diag = model.raw_predictions(train, missing)
            absent = model.calibrate(train, missing, effects, fallback, available)
        self.assertEqual(diag, other)
        self.assertEqual(len(a), 90)
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
            self.assertTrue(np.isfinite(a[name]).all())
            self.assertTrue(((a[name] >= 1) & (a[name] <= 9)).all())
        self.assertEqual(missing_diag['available_validation_rows']['fusion'], len(valid) - 1)
        for name, control in fallback.items():
            for blend in [.25, 1.]:
                for calibration in ['half_offset', 'hierarchical']:
                    self.assertEqual(absent[f'{name}_b{blend:g}_{calibration}'][2],
                        absent[f'{control}_b{blend:g}_{calibration}'][2])

    def test_default_expected_mismatch_uses_only_available_pretask_fields(self):
        train, valid, _ = fixture()
        valid.loc[0, 'pre_default'] = 'unseen_default'
        valid.loc[1, 'pre_expected'] = None
        attributes = model.attributes(valid)
        self.assertEqual(attributes.pre_mismatch.iloc[0], 'different')
        self.assertEqual(attributes.pre_mismatch.iloc[1], 'unknown')
        poisoned = valid.copy()
        poisoned['rating_arousal'] = np.nan
        poisoned['final_emotion_label'] = 'secret response'
        np.testing.assert_array_equal(attributes.to_numpy(), model.attributes(poisoned).to_numpy())


if __name__ == '__main__':
    unittest.main()
