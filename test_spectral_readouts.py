import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import spectral_readouts as study


def fixture():
    rng = np.random.default_rng(912)
    numeric = list(dict.fromkeys(study.scalar.data.FEATURES + study.scalar.GROUPS['metadata']))
    rows, powers = [], []
    f = study.spectral.FREQUENCIES
    for person in range(6):
        for i in range(18):
            centre = 9 + .1 * person
            offset, exponent = 2 + .05 * np.sin(i), 1.5 + .05 * np.cos(i)
            power = 10 ** (offset - exponent * np.log10(f) + .65 * np.exp(-.5 * ((f - centre) / 1.) ** 2))
            values = {**dict(zip(numeric, rng.normal(size=len(numeric)))), 'participant_id': str(person),
                'video': f'{person}-{i}', 'rating_arousal': rng.uniform(1, 9), 'intended_emotion': 'joy' if i % 2 else 'fear',
                'pre_default': 'joy' if i % 2 else 'fear', 'pre_expected': 'joy' if i % 2 else 'fear',
                'pre_source': 'emotinder', 'pre_theme': ['animals', 'accidents'][i % 2], 'spectral_index': len(rows)}
            for r in range(3):
                parameters = [offset, exponent, np.nan, 0., np.nan, centre, .65, 2., np.nan, 0., np.nan, -exponent]
                values.update({f'spec_r{r}_{name}': value for name, value in zip(study.spectral.PARAMETERS, parameters)})
                values.update({f'spec_r{r}_fit_r2': .99, f'spec_r{r}_fit_error': .001, f'spec_r{r}_n_peaks': 1., f'spec_r{r}_eeg_quality': 1.})
            rows.append(values)
            powers.append(np.tile(power, (3, 1)))
    frame = pd.DataFrame(rows)
    return frame.loc[frame.participant_id.ne('5')], frame.loc[frame.participant_id.eq('5')].reset_index(drop=True), np.asarray(powers)


class SpectralReadoutChecks(unittest.TestCase):
    def test_feature_profiles_ignore_excluded_trials_and_rating_columns(self):
        train, valid, powers = fixture()
        subset = train.iloc[1:].copy()
        poisoned = powers.copy()
        excluded = set(range(len(powers))) - set(subset.spectral_index)
        poisoned[list(excluded)] = 1e8
        with threadpool_limits(limits=1):
            a, diag_a = study.feature_frame(subset, powers)
            b, diag_b = study.feature_frame(subset, poisoned)
        columns = study.BAND_COLUMNS + study.ALPHA_COLUMNS
        np.testing.assert_array_equal(a[columns], b[columns])
        pd.testing.assert_frame_equal(diag_a, diag_b)
        hidden = subset.copy()
        hidden.rating_arousal = np.nan
        with threadpool_limits(limits=1):
            c, _ = study.feature_frame(hidden, powers)
        np.testing.assert_array_equal(a[columns], c[columns])
        relative = a[[name for name in study.BAND_COLUMNS if name.endswith('_relative')]].to_numpy().reshape(len(a), 3, 5)
        np.testing.assert_allclose((10 ** relative).sum(axis=2), 1., atol=1e-12)

    def test_nuisance_matches_frozen_context_and_excludes_inner_videos(self):
        train, valid, _ = fixture()
        with threadpool_limits(limits=1):
            raw = study.prestimulus_prediction(train, valid)
            prior = study.context.predict(train, valid)
            shared = train.copy()
            for person in ['0', '1']:
                index = shared.index[shared.participant_id.eq(person)][0]
                shared.loc[index, 'video'] = 'overlapping_inner_video'
            target, records = study.crossfit_residuals(shared)
        np.testing.assert_allclose(np.clip(raw, 1, 9), prior['zero']['pre_combined_response_b1'], rtol=0, atol=1e-12)
        self.assertEqual(len(records), train.participant_id.nunique())
        counts = {record['participant_id']: record['inner_train_rows'] for record in records}
        self.assertEqual(counts['0'], 71)
        self.assertEqual(counts['1'], 71)
        self.assertEqual(counts['2'], 72)
        self.assertTrue(np.isfinite(target).all())
        medians = pd.Series(target).groupby(train.participant_id.to_numpy()).median()
        np.testing.assert_allclose(medians, 0., atol=1e-12)

    def test_hidden_query_targets_and_missing_physiology_fallback(self):
        train, valid, powers = fixture()
        hidden = valid.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        for name in ['rating_valence', 'final_emotion_label', 'flagged_outliers']:
            hidden[name] = 'poisoned hidden report'
        missing = valid.copy()
        missing[study.data.PARAMETER_COLUMNS + study.data.FIT_COLUMNS + study.scalar.data.FEATURES] = np.nan
        missing[study.data.EEG_QUALITY_COLUMNS] = 0.
        absent = powers.copy()
        absent[missing.spectral_index.to_numpy()] = np.nan
        with threadpool_limits(limits=1):
            a, payload = study.predict(train, valid, powers)
            b, other = study.predict(train, hidden, powers)
            c, _ = study.predict(train, missing, absent)
        self.assertEqual(payload['nuisance_target_sha256'], other['nuisance_target_sha256'])
        pd.testing.assert_frame_equal(payload['alpha'], other['alpha'])
        for setting in a:
            for name in a[setting]:
                np.testing.assert_array_equal(a[setting][name], b[setting][name])
        for setting in c:
            for name, prediction in c[setting].items():
                if name.startswith('spectral_') and not name.startswith('spectral_quality_'):
                    control = 'pre_combined_response_b1' if setting == 'zero' else ('pre_combined_response_b1_half_offset' if name.endswith('_half_offset') else 'pre_combined_response_b1_hierarchical')
                    np.testing.assert_array_equal(prediction, c[setting][control])


if __name__ == '__main__':
    unittest.main()
