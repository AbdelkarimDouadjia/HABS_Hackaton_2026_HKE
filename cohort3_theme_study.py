"""Frozen theme embeddings on C3 development, with lexical/random controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import cohort3_temporal_study as previous
import theme_semantic_readouts as model
from report_continued_studies import comparisons

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort3/theme_study'
FULL, SHARED = previous.FULL, previous.SHARED
KEYS, CORE = previous.KEYS, previous.CORE
DATA = previous.previous.previous


def hashes():
    paths = ['cohort3_theme_study.py', 'out/cohort3/temporal_study/development_predictions.csv',
        'out/cohort3/temporal_study/verification.json']
    return {**previous.hashes(), **model.hashes(), **{name: DATA.data.sha(ROOT / name) for name in paths}}


LOADED_HASHES = hashes()


def controls():
    assert json.loads((previous.OUT / 'verification.json').read_text())['passed']
    assert json.loads((previous.OUT / 'development_config.json').read_text())['source_hashes'] == previous.hashes()
    result = pd.read_csv(previous.OUT / 'development_predictions.csv')
    assert not result.duplicated(KEYS).any() and len(result) == 96936
    return result[CORE]


def evaluate(blind=False, pilot=False):
    frame, verified = DATA.data.load_data()
    manifest = json.loads((DATA.OUT / 'allocations.json').read_text())
    lookup = model.load_embeddings()
    people = sorted(frame.participant_id.unique())
    records, diagnostics = [], {}
    for pid in people[:1] if pilot else people:
        assert hashes() == LOADED_HASHES
        train, valid = DATA.fold(frame, pid)
        chosen, common, allocation = DATA.allocate(train, valid)
        assert allocation == manifest['folds'][pid]
        no_labels = valid.copy()
        no_labels.rating_arousal = np.nan
        raw = model.raw_predictions(train, no_labels, lookup)
        reference = previous.model.static.semantic_prediction(train, no_labels, 'combined')
        np.testing.assert_allclose(raw['onehot_ridge20'], reference, rtol=0, atol=1e-12)
        if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
            other = model.raw_predictions(train, valid, lookup)
            for name in raw:
                np.testing.assert_array_equal(raw[name], other[name])
        diagnostics[pid] = {'training_ids': train.participant_id.nunique(), 'training_rows': len(train),
            'training_keys_sha256': hashlib.sha256(train[['participant_id', 'video']].to_csv(index=False).encode()).hexdigest(),
            'onehot_raw_parity': True, 'raw_prediction_sha256': previous.model.static.array_sha(np.concatenate(list(raw.values())))}
        full = np.arange(10, len(valid))[DATA.hierarchy.style.query_mask(valid, 10)]
        for strategy, indices in chosen.items():
            ordered, positions = DATA.model.policy.ordered(valid, indices)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            reordered = {name: values[positions] for name, values in raw.items()}
            predictions = model.calibrate(train, hidden, reordered)
            if blind and pid in [people[0], people[len(people) // 2], people[-1]]:
                other = model.calibrate(train, ordered, reordered)
                for name in predictions:
                    np.testing.assert_array_equal(predictions[name], other[name])
            lookup_position = {int(position): i for i, position in enumerate(positions[10:])}
            regimes = [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else [])
            for setting, query in regimes:
                assert set(query).issubset(lookup_position)
                take = [lookup_position[int(position)] for position in query]
                for head, values in predictions.items():
                    pred = values[take]
                    assert np.isfinite(pred).all() and np.all((pred >= 1) & (pred <= 9))
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), pred):
                        records.append({'participant_id': pid, 'setting': setting,
                            'model': f'{strategy}__theme_{head}', 'start_marker': trial.start_marker,
                            'target': trial.rating_arousal, 'prediction': value})
        print('Theme semantic', 'preflight' if pilot else 'replay' if blind else 'development', pid, flush=True)
    return pd.DataFrame(records), diagnostics, verified


def preflight():
    predictions, diagnostics, verified = evaluate(blind=True, pilot=True)
    assert predictions.model.nunique() == 120
    controls()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'development_only': True, 'onehot_raw_parity': True, 'raw_and_calibration_outcome_blinds': True,
        'new_heads_per_policy': 30, 'data_verification': verified}, indent=2))
    print('Theme real-fold preflight passed', flush=True)


def development():
    OUT.mkdir(parents=True, exist_ok=True)
    config = {'source_hashes': hashes(), 'environment': DATA.environment(),
        'scope': 'C3development18/613trials only; same heldID/everyvideo separation. No raw physical data or reserved/closed IDs.',
        'primary': FULL, 'secondary': SHARED, 'queries': {FULL: 433, SHARED: 206},
        'encoder': json.loads((ROOT / 'theme_encoder_protocol.json').read_text()),
        'hypothesis': 'Share information between semantically related pre-task themes, including unseen themes, instead of treating everytheme as unrelated.',
        'design': 'Same fourgroup train-only onehot context, augmented with unit384D frozen theme embeddings. Two Ridge penalties20/100; participant-balanced raw categoryresidual target, fitinterceptFalse. No person median centering.',
        'controls': 'Unaugmentedonehot, unit384D fixedSHAseeded random themevectors, train-only word1..2gram/char_wb3..5gram L2TFIDF. Same penalties and calibration. All96936 old predictions retained, includingstrong matchedpersonalpriors.',
        'calibration': 'Zero,half-offset,original latent.5 adaptive categoryprior. Eachpolicy onlyitsown10 arousal. Fourallocations/querysets unchanged. No queryV/D/emotion/post-task fields ornumericmarker/video/ID predictors.',
        'fresh_gate': {'minimum_gain': .01, 'minimum_fraction_improved_ids': .6, 'descriptive_ci_above_zero': True},
        'large_gain_relative': .2, 'fresh_test_opened': False,
        'limits': 'Pre-task context hypothesis, not physiologicaldecoding. Theme availability is a favorableinput assumption. Development-selected intervals descriptive; crosscohorthumanoverlap unknown.'}
    (OUT / 'study_plan.json').write_text(json.dumps(config, indent=2))
    new, diagnostics, verified = evaluate()
    predictions = pd.concat([controls(), new], ignore_index=True)
    assert not predictions.duplicated(KEYS).any()
    scores = previous.previous.score(predictions)
    predictions.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    config.update(data_verification=verified, new_prediction_rows=len(new))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == DATA.environment()
    new, diagnostics, verified = evaluate(blind=True)
    assert diagnostics == json.loads((OUT / 'development_diagnostics.json').read_text())
    assert verified == config['data_verification']
    predictions = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    merged = predictions.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(predictions) == len(saved)
    for field in ['target', 'prediction']:
        np.testing.assert_allclose(merged[field + '_new'], merged[field + '_old'], rtol=0, atol=1e-10)
    scores = previous.previous.score(predictions)
    old = pd.read_csv(OUT / 'development_cv.csv')
    merged = scores.merge(old, on=KEYS[:-1], validate='one_to_one', suffixes=('_new', '_old'))
    assert len(merged) == len(scores) == len(old)
    np.testing.assert_allclose(merged.mae_new, merged.mae_old, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not model.is_candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(model.is_candidate)].sort_values('model_mae').iloc[0]
        choice = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        choice.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = choice
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    check = {'passed': True, 'new_predictions_refit_replayed': len(new), 'cached_control_predictions_hash_verified': len(controls()),
        'all_scores_recomputed': len(scores), 'all_prediction_rows_verified': len(saved),
        'all18_original_onehot_raw_prediction_parity': True, 'three_raw_and_calibration_outcome_blinds': True,
        'source_hashes_unchanged': hashes() == config['source_hashes'], 'closed_or_reserved_ids_used': False}
    assert check['source_hashes_unchanged']
    (OUT / 'verification.json').write_text(json.dumps(check, indent=2))
    print(json.dumps(check, indent=2), flush=True)
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'development', 'audit'], required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'development': development, 'audit': audit}[args.stage]()
