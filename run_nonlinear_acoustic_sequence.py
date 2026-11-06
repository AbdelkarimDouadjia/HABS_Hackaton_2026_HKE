"""Run one prospective local sequence and stop on the first failed check."""
from datetime import datetime, timezone
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/stimulus_audio/nonlinear'


def note(stage, **details):
    value = {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details}
    (OUT / 'sequence_state.json').write_text(json.dumps(value, indent=2))
    print(json.dumps(value), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'sequence_state.json').exists() or (OUT / 'study_plan.json').exists():
        raise FileExistsError('Do not start duplicate work or overwrite a plan')
    unit = (ROOT / 'out/stimulus_audio_feasibility/nonlinear_unit.log').read_text()
    assert 'Ran 3 tests' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    stages = [(name, ['cohort4_nonlinear_acoustic_study.py', '--stage', stage]) for name, stage in
        [('preflight', 'preflight'), ('freeze', 'plan'), ('development', 'development'), ('audit', 'audit')]]
    stages.append(('independent_verification', ['verify_nonlinear_acoustic_results.py']))
    for name, args in stages:
        note(name)
        with (OUT / (name + '.log')).open('x', encoding='utf-8') as log:
            result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), *args],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            note('failed', failed_stage=name, returncode=result.returncode)
            raise RuntimeError('Check the original stage log; preserve all frozen sources and outputs')
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((OUT / name).read_text())['passed']
    note('completed_all_stages')


if __name__ == '__main__':
    main()
