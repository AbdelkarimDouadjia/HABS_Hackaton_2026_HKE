"""Wait for the specific live input job, then run the predeclared local study stages."""
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/cohort4/stimulus_visual/readout'


def note(stage, **details):
    state = {'stage': stage, 'updated_utc': datetime.now(timezone.utc).isoformat(), **details}
    (OUT / 'sequence_state.json').write_text(json.dumps(state, indent=2))
    print(json.dumps(state), flush=True)


def wait_input(pid):
    proof = ROOT / 'out/cohort4/stimulus_visual/feature_verification.json'
    if proof.exists():
        return
    windows = ctypes.WinDLL('kernel32', use_last_error=True)
    windows.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    windows.OpenProcess.restype = wintypes.HANDLE
    windows.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    windows.WaitForSingleObject.restype = wintypes.DWORD
    windows.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = windows.OpenProcess(0x00100000, False, pid)
    if not handle:
        raise OSError(ctypes.get_last_error(), 'The specific input coordinator is not accessible; inspect its original tool handle')
    note('waiting_for_verified_input', input_coordinator_pid=pid)
    try:
        deadline = time.monotonic() + 4 * 60 * 60
        while not proof.exists():
            status = windows.WaitForSingleObject(handle, 0)
            if status == 0:
                raise RuntimeError('The input coordinator stopped without a verified feature report; inspect extraction/audit logs')
            if status != 258:
                raise RuntimeError(f'Unexpected input-coordinator wait status {status}')
            if time.monotonic() >= deadline:
                raise TimeoutError('Observation deadline reached; inspect original live input job, do not restart it')
            time.sleep(10)
    finally:
        windows.CloseHandle(handle)


def run(label, script, *arguments):
    note(label)
    with (OUT / (label + '.log')).open('x', encoding='utf-8') as log:
        result = subprocess.run([str(ROOT / '.venv/Scripts/python.exe'), script, *arguments],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        note('failed', failed_stage=label, returncode=result.returncode)
        raise RuntimeError(f'{label} failed; preserve log and scored outputs for investigation')


def main(pid):
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'sequence_state.json').exists() or (OUT / 'study_plan.json').exists():
        raise FileExistsError('Do not start a duplicate study sequence')
    wait_input(pid)
    proof = json.loads((ROOT / 'out/cohort4/stimulus_visual/feature_verification.json').read_text())
    assert proof['passed'] and proof['source_hashes_unchanged']
    assert proof['target_columns_read'] == [] and not proof['predictive_performance_computed']
    unit = (ROOT / 'out/stimulus_clip_feasibility/readout_unit.log').read_text()
    assert 'Ran 3 tests' in unit and '\nOK\n' in unit.replace('\r\n', '\n')
    run('preflight', 'cohort4_stimulus_mean_study.py', '--stage', 'preflight')
    run('freeze', 'cohort4_stimulus_mean_study.py', '--stage', 'plan')
    run('development', 'cohort4_stimulus_mean_study.py', '--stage', 'development')
    run('audit', 'cohort4_stimulus_mean_study.py', '--stage', 'audit')
    run('independent_verification', 'verify_stimulus_mean_results.py')
    for name in ['verification.json', 'independent_verification.json']:
        assert json.loads((OUT / name).read_text())['passed']
    note('completed_all_stages')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-coordinator-pid', type=int, required=True)
    main(parser.parse_args().input_coordinator_pid)
