"""Download pinned public vision weights and a portable decoder; no environment edits."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'out/stimulus_clip_feasibility'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(url, destination, expected, limit):
    if destination.exists():
        assert sha(destination) == expected
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.partial')
    assert temporary.resolve().parent == destination.resolve().parent
    print('Downloading public asset', destination.name, flush=True)
    digest, size = hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as stream:
        while True:
            chunk = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            assert size <= limit
            digest.update(chunk)
            stream.write(chunk)
    assert digest.hexdigest() == expected
    temporary.replace(destination)
    print('Verified public asset', destination.name, size, 'bytes', flush=True)


def main():
    manifest = json.loads((OUT / 'source_manifest.json').read_text())
    for name, info in manifest['files'].items():
        assert sha(OUT / 'vendor' / name) == info['sha256']
    model = manifest['selected_model']
    weights = OUT / 'weights/ViT-B-32.pt'
    assert re.fullmatch('[a-f0-9]{64}', model['sha256'])
    download(model['url'], weights, model['sha256'], 450 * 1024 * 1024)
    with urllib.request.urlopen('https://pypi.org/pypi/imageio-ffmpeg/json', timeout=60) as response:
        package = json.load(response)
    candidates = [f for f in package['urls'] if f['filename'].endswith('-py3-none-win_amd64.whl')]
    assert len(candidates) == 1
    candidate = candidates[0]
    wheel = OUT / 'decoder' / candidate['filename']
    download(candidate['url'], wheel, candidate['digests']['sha256'], 100 * 1024 * 1024)
    executable = OUT / 'decoder/ffmpeg.exe'
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if '/binaries/' in n and n.lower().endswith('.exe')]
        assert len(names) == 1
        assert archive.getinfo(names[0]).file_size < 160 * 1024 * 1024
        content = archive.read(names[0])
        if executable.exists():
            assert hashlib.sha256(content).hexdigest() == sha(executable)
        else:
            executable.write_bytes(content)
        licenses = [n for n in archive.namelist() if 'license' in n.lower() or n.endswith('/binaries/README.md')]
        for i, name in enumerate(licenses):
            (OUT / 'decoder' / f'package_notice_{i}.txt').write_bytes(archive.read(name))
    version = subprocess.run([str(executable.resolve()), '-version'], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    result = {'passed': True, 'vision_code_revision': manifest['revision'],
        'vision_weights_sha256': sha(weights), 'vision_weights_bytes': weights.stat().st_size,
        'decoder_package': 'imageio-ffmpeg', 'decoder_package_version': package['info']['version'],
        'decoder_wheel_sha256': sha(wheel), 'decoder_binary_sha256': sha(executable),
        'decoder_version_line': version, 'decoder_package_notices': licenses,
        'existing_environments_changed': False, 'dataset_recordings_or_clips_downloaded': False,
        'new_model_performance_computed': False}
    (OUT / 'asset_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
