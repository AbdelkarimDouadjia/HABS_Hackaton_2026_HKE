"""Preserve the original C2 verifier and redirect a copy's output to a new audit."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out/cohort2_stimulus_affect'


def main():
    source_path=ROOT/'verify_cohort2_crossed_transfer.py'
    source=source_path.read_text(encoding='utf-8')
    tree=ast.parse(source)
    original=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
    function=ast.get_source_segment(source,original).replace('def main():','def verify_existing():',1)
    ending="    (out / 'independent_verification.json').write_text(json.dumps(result, indent=2))\n    print(json.dumps(result, indent=2))"
    assert ending in function
    function=function.replace(ending,'    return result')
    anchor='    frame, manifest, matched = run.load()'
    function=function.replace(anchor,anchor+"\n    registry=json.loads((run.ROOT/'out/research_holdouts_v5.json').read_text())\n    assert set(frame.participant_id)==set(registry['cohort2_allowed_development_ids'])\n    assert set(frame.participant_id).isdisjoint(registry['cohort2_closed_confirmation_ids'])")
    assert 'write_text' not in function and 'open(' not in function
    header='''"""Read-only replay of all original C2 control checks; old artifacts are untouched."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import cohort2_crossed_response_transfer as run

OUT=run.ROOT/'out/cohort2_stimulus_affect'


def artifact_ledger():
    names=['study_plan.json','development_config.json','development_predictions.csv','development_cv.csv',
        'development_diagnostics.json','development_selection.json','verification.json','independent_verification.json']
    return {str((run.OUT/name).relative_to(run.ROOT)):run.allocated.old.sha(run.OUT/name) for name in names}


'''
    footer='''

def main():
    before=artifact_ledger()
    result=verify_existing()
    assert before==artifact_ledger()
    result.update(immutable_parent_artifacts_sha256=before,
        readonly_verifier_sha256=run.allocated.old.sha(Path(__file__)),
        original_verifier_sha256=run.allocated.old.sha(run.ROOT/'verify_cohort2_crossed_transfer.py'),
        no_parent_artifacts_written=True,new_method_performance_computed=False)
    with (OUT/'parent_control_verification.json').open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
'''
    target=header+function+footer;ast.parse(target)
    OUT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'verify_cohort2_affect_parent.py').open('x',encoding='utf-8') as stream:stream.write(target)
    with (OUT/'parent_verifier_reuse.json').open('x') as stream:
        json.dump({'original_source_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'original_file':str(source_path.relative_to(ROOT)),
            'new_source_sha256':hashlib.sha256(target.encode()).hexdigest(),
            'changes':'Exact original 68-ID checker; original writes removed; explicit current C2 allowlist guard; parent artifact digests before/after; report written only under new study directory.'},stream,indent=2)


if __name__=='__main__':main()
