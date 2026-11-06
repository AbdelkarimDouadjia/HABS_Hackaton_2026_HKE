"""Development-only CBraMod readouts against all verified C4 controls."""
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import token_mean_readout as model
import cohort4_cbramod_readout_study as data_source
import cohort4_personal_signal_study_v2 as previous
import extract_cbramod_tokens as token_input
import cohort4_crossed_response_study as crossed
import cohort4_adaptive_acquisition_study as adaptive
import conditional_physiology as scalar
from report_continued_studies import comparisons

ROOT = crossed.ROOT
OUT = ROOT / 'out/cohort4/cbramod/full_tokens/readout'
FEATURES = ROOT / 'out/cohort4/cbramod/features'
FULL, SHARED, KEYS, CORE = crossed.FULL, crossed.SHARED, crossed.KEYS, crossed.CORE
PREFIX = 'fulltoken_mean__'
QUALITY = [c for c in scalar.QUALITY if c not in scalar.scalar.data.TIMING + ['used_duration_s']]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    files = ['cohort4_token_mean_study.py', 'token_mean_readout.py', 'test_token_mean_readout.py',
        'verify_token_mean_results.py', 'verify_personal_signal_results_v3.py', 'cbramod_tokens_protocol.json',
        'out/cohort4/cbramod/full_tokens/manifest.csv', 'out/cohort4/cbramod/full_tokens/raw_gram.npy',
        'out/cohort4/cbramod/full_tokens/gram_manifest.json', 'out/cohort4/cbramod/full_tokens/feature_verification.json',
        'out/core_tests_20261111_fulltoken_readout.log']
    for directory in [previous.OUT, data_source.OUT]:
        files += [str((directory / name).relative_to(ROOT)) for name in
            ['development_predictions.csv', 'development_config.json', 'development_diagnostics.json',
             'verification.json', 'independent_verification.json']]
    return {**previous.hashes(), **token_input.hashes(), **{name: sha(ROOT/name) for name in files}}


def controls():
    assert json.loads((previous.OUT/'development_config.json').read_text())['source_hashes'] == previous.hashes()
    assert json.loads((previous.OUT/'verification.json').read_text())['passed']
    proof = json.loads((previous.OUT/'independent_verification.json').read_text())
    assert proof['passed'] and proof['verifier_version'] == 3
    assert sha(ROOT/'verify_personal_signal_results_v3.py') == proof['verifier_sha256']
    result = pd.read_csv(previous.OUT/'development_predictions.csv')[CORE]
    assert len(result) == 992692 and not result.duplicated(KEYS).any()
    return result


def load():
    frame, old_arrays, manifest, transfer = data_source.load()
    feature_plan, token_manifest = token_input.load()
    report = json.loads((token_input.OUT/'feature_verification.json').read_text())
    assert report['passed'] and report['source_hashes_unchanged']
    assert report['target_columns_read'] == [] and not report['predictive_performance_computed']
    assert report['protocol_sha256'] == sha(token_input.PROTOCOL)
    assert report['gram_sha256'] == sha(token_input.OUT/'raw_gram.npy')
    gram = np.load(token_input.OUT/'raw_gram.npy', allow_pickle=False)
    assert gram.shape == (1427,1427) and np.isfinite(gram).all()
    np.testing.assert_array_equal(np.diag(gram)>0, token_manifest.eligible)
    token_manifest['gram_row'] = np.arange(len(token_manifest))
    names=['participant_id','day','start_marker']
    extra=token_manifest[names+['video','start_s','eligible','gram_row']].rename(columns={'video':'token_video','start_s':'token_start_s'})
    frame=frame.merge(extra,on=names,validate='one_to_one').sort_values('feature_row').reset_index(drop=True)
    assert len(frame)==1427 and frame.video.eq(frame.token_video).all()
    np.testing.assert_allclose(frame.start_s,frame.token_start_s,rtol=0,atol=1e-8)
    available=frame.eligible.to_numpy(dtype=bool)
    np.testing.assert_array_equal(available,np.isfinite(old_arrays['global']).all(axis=1))
    arrays={'quality':old_arrays['quality'],'gram':gram,'gram_people':token_manifest.participant_id.to_numpy(),
        'available':available}
    return frame,arrays,manifest,transfer


def evaluate(blind=False, pilot=False):
    frozen = hashes()
    frame, arrays, manifest, transfer = load()
    records, diagnostics = [], {}
    people = sorted(frame.participant_id.unique())
    for pid in people[:1] if pilot else people:
        assert hashes() == frozen
        tick = time.monotonic()
        train, valid = crossed.previous.old.fold(frame, pid)
        allocation = manifest[pid]
        assert model.key_sha(train) == allocation['training_keys_sha256']
        hidden = valid.drop(columns='rating_arousal')
        bank, diagnostic = model.fit_bank(train, hidden, arrays)
        historical=json.loads((data_source.OUT/'development_diagnostics.json').read_text())[pid]['models']
        for unchanged in ['semantic','quality']:
            assert diagnostic['models'][unchanged] == historical[unchanged]
        check_blind = blind and pid in [people[0], people[len(people) // 2], people[-1]]
        if check_blind:
            poison = valid.copy()
            poison.rating_arousal = 'unread outcome'
            alternate, _ = model.fit_means(train, poison, arrays)
            for name in model.MEANS:
                np.testing.assert_array_equal(bank[name]['raw'], alternate[name])
        lookup = {int(marker): i for i, marker in enumerate(valid.start_marker)}
        common = np.asarray([lookup[int(marker)] for marker in allocation['query_markers']])
        full = np.arange(10, len(valid))[model.personal.old.hierarchy.style.query_mask(valid, 10)]
        assert len(full) > 0 and len(common) > 0
        diagnostic.update(allocation=allocation, selected_markers={})
        for strategy in ['chronological', 'mse']:
            markers = transfer[pid]['selected_markers'][strategy]
            selected = np.asarray([lookup[int(marker)] for marker in markers])
            assert len(selected) == len(set(selected)) == 10
            assert set(model.video_keys(valid.video.iloc[selected])).isdisjoint(model.video_keys(valid.video.iloc[common]))
            ordered, positions = crossed.previous.old.policy.ordered(valid, selected)
            hidden = ordered.copy()
            hidden.loc[10:, 'rating_arousal'] = np.nan
            result = model.predictions(hidden, positions, bank)
            if check_blind:
                alternate = model.predictions(ordered, positions, bank)
                for name in result:
                    np.testing.assert_array_equal(result[name], alternate[name])
            diagnostic['selected_markers'][strategy] = markers
            query_lookup = {int(position): i for i, position in enumerate(positions[10:])}
            regimes = [(SHARED, common)] + ([(FULL, full)] if strategy == 'chronological' else [])
            for setting, query in regimes:
                take = [query_lookup[int(position)] for position in query]
                for head, prediction in result.items():
                    for (_, trial), value in zip(valid.iloc[query].iterrows(), prediction[take]):
                        records.append({'participant_id': pid, 'setting': setting, 'model': PREFIX + strategy + '__' + head,
                            'start_marker': trial.start_marker, 'target': trial.rating_arousal, 'prediction': value})
        diagnostics[pid] = diagnostic
        print('Full-token mean', 'preflight' if pilot else 'replay' if blind else 'development', pid,
            'seconds', round(time.monotonic() - tick, 1), flush=True)
    result = pd.DataFrame(records)
    if not pilot:
        assert len(result) == 89216
    return result, diagnostics


def candidate(name):
    return name.startswith(PREFIX) and '__token_' in name


def preflight():
    result, diagnostics = evaluate(blind=True, pilot=True)
    controls()
    assert len(diagnostics) == 1 and result.model.nunique() == 64
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'preflight.json').write_text(json.dumps({'passed': True, 'source_hashes': hashes(),
        'all32_heads_each_allocation': True, 'hidden_outcome_columns_not_required': True,
        'real_raw_and_calibration_outcome_blinds': True, 'predictive_error_statistics_computed': False}, indent=2))


def plan():
    OUT.mkdir(parents=True,exist_ok=True)
    assert json.loads((OUT/'preflight.json').read_text())['source_hashes']==hashes()
    path=OUT/'study_plan.json'
    if path.exists(): raise FileExistsError('The predictive plan is immutable')
    config={'source_hashes':hashes(),'environment':crossed.previous.old.environment(),
        'hypothesis':'Retaining full frozen channel/time tokens may improve physiological means beyond pooled EEG representations.',
        'development_ids':32,'development_rows':1427,'eligible_EEG_rows':1265,'queries':{FULL:1106,SHARED:841},
        'means':model.MEANS,'styles':model.STYLES,
        'stages':'Exact matching combined semantic Ridge20 and quality Ridge1000, then dual token-kernel Ridge alpha.1/1/10 on y-sem_train-quality_train. Macro-ID weights over eligible signal training rows; no truey person centering.',
        'kernel':'Frozen external features,124000 coordinates; cached rawdot/p has no HABS fitting. token_kernel.prepare recomputes training-global centering/cosine and optional within-ID mean centering AFTER every outer/inner held-ID/every-video exclusion. Held whole unlabeled batch alignment is offline/transductive, not causal online.',
        'personal':'Separate nested fullmean OOFresiduals and matched intended.1hetero/joint.1 covariance for EACHmean. Population and half-offset controls use same training category bias. All semantic/quality raw/residual/prior signatures must match verified pooled-readout parent.',
        'calibration':'Original own10 chronological or frozenMSE only; unchanged1106 first10 and841offlinecommon query identities. No pooled calibration labels or query outcomes/postreports/flags/demographics/identity/video predictors.',
        'fallback':'Unavailable value queries get EXACTmatching quality-only head AFTERcalibration; no trial/ID removed. Quality inputs and availability are unchanged from verified pooled readout.',
        'controls':'All992692 previous verified predictions, including all pooledEEG,personalGP,scalar,semantic,constant-offset and nonlinear-quality models. Add matching newsemantic/quality controls; EEG candidate vs strongest ALLcontrols in SAMEregime.',
        'new_prediction_rows':89216,'all_prediction_rows':1081908,'score_rows':36256,
        'numeric_verification':'Per-row/control/CSV-score checks1e-12 absolute. Independent selection allows only minima within1e-12 to cover CSV-roundtrip ordering of equivalent models; all reported values and gates use original unrounded selected errors.',
        'gate':{'minimum_gain':.01,'minimum_fraction_improved_ids':.6,'ci_above_zero':True},
        'large_gain_relative':.2,'fresh_test_opened':False,
        'scope':'C4development32 only. All55closed and16protected excluded. No target scaling or changed officiallabel joins, no newweights or inputpreprocessing.',
        'limits':'Frozen linear representation readout, not authors end-to-end fine-tuning. Favorable pre-task information; development-selected intervals descriptive, global human overlap unknown.'}
    path.write_text(json.dumps(config,indent=2))


def development():
    config = json.loads((OUT / 'study_plan.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == crossed.previous.old.environment()
    if (OUT / 'development_predictions.csv').exists():
        raise FileExistsError('Do not overwrite scored outputs')
    new, diagnostic = evaluate()
    combined = pd.concat([controls(), new], ignore_index=True)
    assert len(combined) == 1081908 and not combined.duplicated(KEYS).any()
    scores = crossed.score(combined)
    assert len(scores) == 36256
    combined.to_csv(OUT / 'development_predictions.csv', index=False)
    scores.to_csv(OUT / 'development_cv.csv', index=False)
    scores.groupby(['setting', 'model'], as_index=False).mae.mean().to_csv(OUT / 'development_summary.csv', index=False)
    (OUT / 'development_diagnostics.json').write_text(json.dumps(diagnostic, indent=2))
    (OUT / 'development_config.json').write_text(json.dumps(config, indent=2))


def audit():
    config = json.loads((OUT / 'development_config.json').read_text())
    assert config['source_hashes'] == hashes() and config['environment'] == crossed.previous.old.environment()
    new, diagnostic = evaluate(blind=True)
    assert diagnostic == json.loads((OUT / 'development_diagnostics.json').read_text())
    combined = pd.concat([controls(), new], ignore_index=True)
    saved = pd.read_csv(OUT / 'development_predictions.csv')
    match = combined.merge(saved, on=KEYS, validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(combined) == len(saved) == 1081908
    for col in ['target', 'prediction']:
        np.testing.assert_allclose(match[col + '_actual'], match[col + '_saved'], rtol=0, atol=1e-10)
    scores = crossed.score(combined)
    saved_scores = pd.read_csv(OUT / 'development_cv.csv')
    match = scores.merge(saved_scores, on=KEYS[:-1], validate='one_to_one', suffixes=('_actual', '_saved'))
    assert len(match) == len(scores) == len(saved_scores) == 36256
    np.testing.assert_allclose(match.mae_actual, match.mae_saved, rtol=0, atol=1e-10)
    paired = comparisons(scores, 'setting', lambda name: not candidate(name))
    paired.to_csv(OUT / 'paired_comparisons.csv', index=False)
    selections = {}
    for setting in [FULL, SHARED]:
        best = paired.loc[paired.setting.eq(setting) & paired.model.map(candidate)].sort_values('model_mae').iloc[0]
        selected = {name: best[name] for name in ['model', 'baseline', 'model_mae', 'baseline_mae', 'gain', 'relative_gain', 'ci_low', 'ci_high']}
        selected.update(improved_ids=int(best.improved_ids), ids=int(best.ids),
            fresh_gate_passed=bool(best.gain >= .01 and best.improved_ids / best.ids >= .6 and best.ci_low > 0),
            large_development_gain=bool(best.relative_gain >= .2), fresh_test_opened=False)
        selections[setting] = selected
    (OUT / 'development_selection.json').write_text(json.dumps(selections, indent=2))
    (OUT / 'verification.json').write_text(json.dumps({'passed': True, 'all_prediction_rows_refit_verified': len(combined),
        'all_scores_recomputed': len(scores), 'three_real_outcome_blinds': True,
        'all_nested_fullmean_residual_and_prior_hashes_match': True,
        'source_hashes_unchanged': config['source_hashes'] == hashes(), 'closed_or_reserved_ids_scored': False}, indent=2))
    print(json.dumps(selections, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['preflight', 'plan', 'development', 'audit'], required=True)
    with threadpool_limits(limits=1):
        {'preflight': preflight, 'plan': plan, 'development': development, 'audit': audit}[parser.parse_args().stage]()
