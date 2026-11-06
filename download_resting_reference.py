"""Download only the frozen cohort-4 development quiet-rest BDF/map pairs."""
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent


def run():
    plan = json.loads((ROOT / 'resting_reference_protocol.json').read_text())
    path = ROOT / 'out/cohort4/resting_reference/file_inventory.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == plan['inventory_sha256']
    inventory = json.loads(path.read_text())
    assert set(inventory['allowed_ids']) == set(plan['development_ids'])
    assert set(plan['development_ids']).isdisjoint(plan['forbidden_ids'])
    paths = list(inventory['file_sizes'])
    assert len(paths) == 64
    assert all(Path(path).parent.name in plan['development_ids'] and '_day-1_task-resting-state_' in path for path in paths)
    snapshot_download(plan['repository'], revision=plan['revision'], repo_type='dataset',
        allow_patterns=paths, local_dir=ROOT / 'sample', max_workers=2)
    for path, size in inventory['file_sizes'].items():
        assert (ROOT / 'sample' / path).stat().st_size == size
    print('Verified 64 planned development-only rest files; no reserved IDs or new labels downloaded.', flush=True)


if __name__ == '__main__':
    run()
