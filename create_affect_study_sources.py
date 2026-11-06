"""Materialize audited study mechanics in ordinary new source; never patch parents."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/stimulus_affect/readout'

HEAD = '''"""Fixed affect directions on the original C4 development IDs and query sets."""
import argparse
from datetime import datetime, timezone
import json
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import affect_mean_readout as model
import cohort4_personal_audio_study as parent
import verify_stimulus_affect as inputs
from report_continued_studies import comparisons

ROOT = parent.ROOT
INPUT = ROOT / 'out/cohort4/stimulus_affect'
OUT = INPUT / 'readout'
SEM_PARENT = parent.parent
linear = parent.linear
PREFIX = 'affect_mean__'
FULL, SHARED, KEYS, CORE = parent.FULL, parent.SHARED, parent.KEYS, parent.CORE
NEW_ROWS, SCORE_ROWS, ALL_SCORES = 144976, 4992, 71392
sha = parent.sha
NOMINATION_SHA = '@NOMINATION@'


def nomination():
    path = OUT / 'prototype_nomination.json'
    assert sha(path) == NOMINATION_SHA
    note = json.loads(path.read_text())
    assert note['means'] == json.loads(json.dumps(model.MEANS)) and note['styles'] == model.STYLES
    for name, expected in note['source_hashes'].items():
        assert sha(ROOT / name) == expected
    for key, name in [('parent_predictive_plan_sha256','study_plan.json'),
            ('parent_independent_proof_sha256','independent_verification.json'),
            ('parent_prediction_proof_sha256','independent_prediction_verification.json'),
            ('parent_control_binding_sha256','control_binding.json')]:
        assert note[key] == sha(parent.OUT / name)
    return note


def hashes():
    nomination()
    inherited = parent.hashes()
    assert json.loads((parent.OUT / 'development_config.json').read_text())['source_hashes'] == inherited
    assert json.loads(inputs.PROTOCOL.read_text())['source_hashes'] == inputs.hashes()
    files = ['cohort4_affect_mean_study.py','create_affect_study_sources.py','test_affect_study_controls.py',
        'affect_mean_readout.py','test_affect_mean_readout.py','nominate_affect_readout.py',
        'stimulus_affect_protocol.json','out/cohort4/stimulus_affect/features.npz',
        'out/cohort4/stimulus_affect/extraction.json','out/cohort4/stimulus_affect/feature_verification.json',
        'out/cohort4/stimulus_affect/readout/unit.log',
        'out/cohort4/stimulus_affect/readout/control_unit.log',
        'out/cohort4/stimulus_affect/readout/prototype_nomination.json',
        'out/cohort4/stimulus_affect/readout/source_reuse.json']
    files += [str((parent.OUT / name).relative_to(ROOT)) for name in
        ['study_plan.json','development_config.json','development_predictions.csv','development_cv.csv',
         'development_diagnostics.json','development_selection.json','calibration_control_selection.json',
         'verification.json','independent_prediction_verification.json','control_binding.json','independent_verification.json']]
    return {**inherited, **inputs.hashes(), **{name:sha(ROOT/name) for name in files}}


def load():
    note = nomination()
    assert sha(inputs.PROTOCOL) == note['input_protocol_sha256']
    proof = json.loads((INPUT / 'feature_verification.json').read_text())
    assert proof['passed'] and proof['protocol_sha256'] == note['input_protocol_sha256']
    assert proof['participant_outcome_columns_read'] == [] and not proof['predictive_performance_computed']
    assert proof['features_sha256'] == note['features_sha256'] == sha(INPUT / 'features.npz')
    frame, _, manifest, transfer = parent.load()
    with np.load(INPUT / 'features.npz', allow_pickle=False) as saved:
        names = saved['video'].astype(str)
        arrays = {name:saved[name].copy() for name in ['mean','sequence','available']}
    assert arrays['mean'].shape == (244,18) and arrays['sequence'].shape == (244,45)
    assert arrays['available'].dtype == bool and len(set(names)) == 244
    for view in ['mean','sequence']:
        assert np.isfinite(arrays[view][arrays['available']]).all()
        assert np.isnan(arrays[view][~arrays['available']]).all()
    lookup = {name.casefold():i for i,name in enumerate(names)}
    assert len(lookup) == 244
    frame = frame.copy()
    # Keep the established row-slot name; it indexes only the explicitly bound affect arrays here.
    frame['audio_row'] = [lookup[str(video).casefold()] for video in frame.video]
    frame['audio_available'] = arrays['available'][frame.audio_row.to_numpy(dtype=int)]
    assert len(frame) == 1427 and frame.participant_id.nunique() == 32 and set(frame.audio_row) == set(range(244))
    return frame, arrays, manifest, transfer


def candidate(name):
    return name.startswith(PREFIX) and '__affect_' in name


def plan():
    assert json.loads((OUT / 'preflight.json').read_text())['source_hashes'] == hashes()
    note = nomination()
    config = {'source_hashes': hashes(), 'environment': linear.policy_data.environment(),
        'prototype_nomination_sha256': NOMINATION_SHA, 'input_protocol_sha256': note['input_protocol_sha256'],
        'hypothesis': note['hypothesis'], 'development_ids':32, 'development_rows':1427,
        'unique_clips':244, 'queries':{FULL:1106,SHARED:841},
        'new_prediction_rows':NEW_ROWS,'new_score_rows':SCORE_ROWS,
        'means':model.MEANS,'styles':model.STYLES,'normalization':note['normalization'],
        'model':note['model'],'priors':note['personal'],'missing':note['missing'],'controls':note['controls'],
        'required_parent_control':{'predictive_plan_sha256':sha(parent.OUT/'study_plan.json'),
            'control_scores':66400,'rule':'All parents fully verified and source/prediction/control/proof digests bound before evaluation.'},
        'verification':'Full refit, three real raw/calibration query blinds; independent official targets, outer/inner ID/every-video exclusions, own10budgets, exactfallbacks, parentSEMpriors/predictions, scores/strongestbaseline/pairedCI/unroundedgates. ExternalCSV absolute tolerance1e-12; internalfallbackexact.',
        'gate':{'minimum_gain':.01,'minimum_fraction_improved_ids':.6,'ci_above_zero':True},
        'large_gain_relative':.2,'fresh_test_opened':False,
        'scope':'Existing C4development32only;55closed/16protected/14reserved untouched. Originalcontinuous1..9A. NoqueryA/V/D/postreport/flag/demographic/identity/video-valuedpredictors.',
        'limits':note['limits']}
    assert len(controls()) == 66400
    with (OUT/'study_plan.json').open('x') as stream:
        json.dump(config,stream,indent=2)
    print('Frozen affect predictive plan',sha(OUT/'study_plan.json'),flush=True)

'''


def main():
    source_path = ROOT / 'cohort4_panns_cosine_study.py'
    source = source_path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    selected = ['controls','control_ledger','preflight','evaluate','development','audit',
        'independently_verified_predictions','prediction_ledger','prediction_proof',
        'finalize','independently_verified_selection','sequence']
    functions = {node.name:ast.get_source_segment(source,node) for node in tree.body if isinstance(node,ast.FunctionDef)}
    pieces = []
    for name in selected:
        value = functions[name]
        if name == 'controls':
            value = value.replace('54688','64672').replace('4992','1728').replace('59680','66400')
        if name == 'evaluate':
            value = value.replace("(parent.OUT / 'development_diagnostics.json')", "(SEM_PARENT.OUT / 'development_diagnostics.json')")
            value = value.replace("'cohort4_panns_cosine_study.py', 'panns_cosine_readout.py',\n        'stimulus_mean_readout.py', 'acoustic_mean_readout.py'", "'cohort4_affect_mean_study.py', 'affect_mean_readout.py', 'acoustic_mean_readout.py'")
            value = value.replace("'PANNs mean'", "'Affect mean'")
        if name == 'independently_verified_predictions':
            value = value.replace("(parent.OUT / 'development_diagnostics.json')", "(SEM_PARENT.OUT / 'development_diagnostics.json')")
            value = value.replace('parent.PREFIX','SEM_PARENT.PREFIX').replace("parent.OUT / 'development_predictions.csv'", "SEM_PARENT.OUT / 'development_predictions.csv'")
        if name in ['finalize','independently_verified_selection']:
            value = value.replace('59680','66400')
        pieces.append(value)
    main_source = source[source.index("if __name__ == '__main__':"):]
    digest = hashlib.sha256((OUT/'prototype_nomination.json').read_bytes()).hexdigest()
    target = HEAD.replace('@NOMINATION@',digest) + '\n\n\n'.join(pieces) + '\n\n\n' + main_source
    ast.parse(target)
    with (ROOT/'cohort4_affect_mean_study.py').open('x',encoding='utf-8') as stream:
        stream.write(target)
    tests = (ROOT/'test_panns_cosine_study_controls.py').read_text().replace('cohort4_panns_cosine_study','cohort4_affect_mean_study').replace('BoundedStudyControlChecks','AffectStudyControlChecks').replace('cosine_','affect_')
    with (ROOT/'test_affect_study_controls.py').open('x',encoding='utf-8') as stream:
        stream.write(tests)
    with (OUT/'source_reuse.json').open('x') as stream:
        json.dump({'source':str(source_path.relative_to(ROOT)), 'source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'materialized_functions':selected,'ordinary_new_source_no_runtime_parent_mutation':True,
            'changes':'Ownnames/paths/features/nomination/protocol/hashes; current66400controls+4992new; SEMsignatures/predictions use unchanged bounded-parent SEM. Realfold sourceguard binds ownrunner/model/solver. All model math inherited.'},stream,indent=2)


if __name__ == '__main__':
    main()
