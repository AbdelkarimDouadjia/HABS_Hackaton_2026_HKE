import unittest

import numpy as np
from threadpoolctl import threadpool_limits

import personal_audio_kernel as m
from test_panns_cosine_readout import fixture


class PersonalAudioChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limits = threadpool_limits(limits=1)
        train, valid, arrays = fixture()
        all_rows = np.r_[valid.audio_row.to_numpy(), train.audio_row.to_numpy()]
        t = np.linspace(-np.pi, np.pi, 16, endpoint=False)
        for group in [valid] + [part.copy() for _, part in train.groupby('participant_id')]:
            pid = int(str(group.participant_id.iloc[0])[1:])
            phase = np.random.default_rng(100 + pid).permutation(t)
            indices = group.audio_row.to_numpy(dtype=int)
            arrays['embedding'][indices] = 0.
            arrays['embedding'][indices, 0] = np.cos(phase)
            arrays['embedding'][indices, 1] = np.sin(phase)
            arrays['tags'][indices] = .2
            arrays['tags'][indices, 0] = .5 + .4 * np.cos(phase)
            arrays['tags'][indices, 1] = .5 + .4 * np.sin(phase)
            rating = 5 + (-1 if pid % 2 else 1) * 2 * np.cos(phase) + 1.5 * np.sin(phase)
            if pid == 0:
                valid.loc[:, 'rating_arousal'] = rating
            else:
                train.loc[train.participant_id.eq('P' + str(pid)), 'rating_arousal'] = rating
        for view in ['embedding', 'tags']:
            arrays[view][~arrays['available']] = np.nan
        cls.train, cls.valid, cls.arrays = train, valid, arrays
        cls.bank, cls.diagnostic = m.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)
        cls.parent_bank, cls.parent_diagnostic = m.content.fit_bank(train, valid.drop(columns='rating_arousal'), arrays)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_geometry_training_only_missing_mask_and_independent_width(self):
        values = np.random.default_rng(3).normal(size=(12, 7)); available = np.ones(12, dtype=bool)
        available[6] = False; values[6] = np.nan
        tx, vx = np.array([0, 1, 1, 2, 3]), np.array([4, 5, 6])
        actual = m.coordinates(values, tx, vx, available)
        center = values[tx].mean(axis=0)
        x, z = values[tx] - center, values[vx[:2]] - center
        x /= np.linalg.norm(x, axis=1, keepdims=True); z /= np.linalg.norm(z, axis=1, keepdims=True)
        np.testing.assert_array_equal(actual[0], x)
        np.testing.assert_array_equal(actual[1][:2], z)
        np.testing.assert_array_equal(actual[1][2], np.zeros(7))
        self.assertFalse(actual[3][2])
        values[7:] = np.nan
        again = m.coordinates(values, tx, vx, available)
        for a, b in zip(actual, again):
            np.testing.assert_array_equal(a, b)
        people = np.array(['a', 'a', 'a', 'b', 'b'])
        distances = []
        for pid in ['a', 'b']:
            subset = x[people == pid]
            for i in range(len(subset)):
                for j in range(i):
                    d = float(np.sum((subset[i] - subset[j]) ** 2))
                    if d > 1e-8:
                        distances.append(d)
        self.assertEqual(m.signal.width(x, people, actual[2]), float(np.median(distances)))

    def test_real_personal_sound_pattern_learns_positive_variance(self):
        details = self.diagnostic['bases']['semantic']['signals']
        self.assertGreater(details['embedding_linear']['strength'], 0)
        predictions = m.predictions(self.valid, np.arange(len(self.valid)), self.bank)
        query = self.valid.rating_arousal.to_numpy()[10:]
        present = self.arrays['available'][self.valid.audio_row.to_numpy()][10:]
        reference = np.mean(abs(query[present] - predictions['semantic__joint'][present]))
        actual = np.mean(abs(query[present] - predictions['semantic__embedding_linear'][present]))
        self.assertLess(actual, reference * .75)

    def test_fullmean_prior_inheritance_and_exact_parent_predictions(self):
        self.assertEqual(self.diagnostic['inner_folds'], self.parent_diagnostic['inner_folds'])
        predictions = m.predictions(self.valid, np.arange(len(self.valid)), self.bank)
        parent = m.content.predictions(self.valid, np.arange(len(self.valid)), self.parent_bank)
        for base in m.BASES:
            for key in ['raw_sha256', 'residual_sha256', 'reference_sha256', 'joint_covariance_sha256']:
                self.assertEqual(self.diagnostic['bases'][base][key], self.parent_diagnostic['models'][base][key])
            np.testing.assert_array_equal(predictions[base + '__joint'], parent[base + '__joint'])

    def test_query_blind_own10_unknown_default_missing_and_zero_exact(self):
        positions = np.arange(len(self.valid))
        full = m.predictions(self.valid, positions, self.bank)
        hidden = self.valid.copy(); hidden.loc[10:, 'rating_arousal'] = np.nan
        blind = m.predictions(hidden, positions, self.bank)
        for name in full:
            np.testing.assert_array_equal(full[name], blind[name])
        unknown = hidden.copy(); unknown['pre_default'] = 'unseen_default'
        fallback = m.predictions(unknown, positions, self.bank)
        zero_bank = {base: {**entry, 'signals': {name: {**extra, 'strength': 0.}
            for name, extra in entry['signals'].items()}} for base, entry in self.bank.items()}
        zero = m.predictions(hidden, positions, zero_bank)
        for base in m.BASES:
            for suffix in m.SOUNDS + ['constant_offset']:
                np.testing.assert_array_equal(fallback[base + '__' + suffix], fallback[base + '__joint'])
                np.testing.assert_array_equal(zero[base + '__' + suffix], zero[base + '__joint'])
                np.testing.assert_array_equal(full[base + '__' + suffix][-2:], full['semantic__joint'][-2:])
        hidden.loc[:9, 'rating_arousal'] = 1.
        changed = m.predictions(hidden, positions, self.bank)
        self.assertGreater(np.max(abs(changed['semantic__embedding_linear'] - full['semantic__embedding_linear'])), .01)


if __name__ == '__main__':
    unittest.main()
