"""Development-only blinding/integration check; no predictive error is computed."""
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import cohort4_conditional_physiology_study as parent
import resting_reference_readouts as model

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/resting_reference'


def run():
    assert json.loads((OUT / 'feature_verification.json').read_text())['passed']
    frozen = model.hashes()
    base, verified, manifest, queries = parent.load()
    frame = model.add_reference(base)
    np.testing.assert_array_equal(base.rating_arousal, frame.rating_arousal)
    np.testing.assert_array_equal(base.start_marker, frame.start_marker)
    pid = 'P323'
    valid = model.shared.context.context.chronological(frame.loc[frame.participant_id.eq(pid)])
    train = model.shared.context.context.strict_training(frame, valid)
    no_labels = valid.copy()
    no_labels.rating_arousal = np.nan
    effects, fallback, available, diagnostic = model.raw_predictions(train, no_labels)
    other, other_fallback, other_available, other_diagnostic = model.raw_predictions(train, valid)
    assert fallback == other_fallback and diagnostic == other_diagnostic
    for name in effects:
        np.testing.assert_array_equal(effects[name], other[name])
    for name in available:
        np.testing.assert_array_equal(available[name], other_available[name])
    lookup = {int(marker): index for index, marker in enumerate(valid.start_marker)}
    coverage = np.array([lookup[int(marker)] for marker in manifest['folds'][pid]['selected_markers']['coverage']])
    for indices in [np.arange(10), coverage]:
        ordered, positions = parent.reorder(valid, indices)
        hidden = ordered.copy()
        hidden.loc[10:, 'rating_arousal'] = np.nan
        reordered = {name: values[positions] for name, values in effects.items()}
        presence = {name: values[positions] for name, values in available.items()}
        predictions = model.calibrate(train, hidden, reordered, fallback, presence)
        unmasked = model.calibrate(train, ordered, reordered, fallback, presence)
        assert len(predictions) == 90
        for name in predictions:
            np.testing.assert_array_equal(predictions[name], unmasked[name])
            assert np.isfinite(predictions[name]).all()
    assert frozen == model.hashes()
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'development_only': True,
        'participant_id': pid, 'source_hashes': frozen,
        'preflight_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'original_1427_targets_and_order_unchanged': True, 'new_heads_per_regime': 90,
        'all_raw_validation_ratings_blinded': True, 'both_allocations_blind_unallocated_ratings': True,
        'raw_and_calibrated_masked_unmasked_parity': True, 'diagnostic': diagnostic,
        'no_error_statistic_or_model_selection': True}, indent=2))
    print('Quiet-rest real-fold preflight passed: 23 raw /90 calibrated heads, both ten-label regimes, no query-outcome influence.', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run()
