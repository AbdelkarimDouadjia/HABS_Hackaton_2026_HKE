"""Download the exact public LaBraM checkpoint used by the local EEG study."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT=Path(__file__).resolve().parent


def prepare():
    pin=json.loads((ROOT/'eegfm_protocol.json').read_text())['encoder']
    target=ROOT/'data/models/labram';target.mkdir(parents=True,exist_ok=True)
    for name in ['config.json','README.md','model.safetensors']:
        hf_hub_download(pin['repository'],filename=name,revision=pin['revision'],local_dir=target)
    actual=hashlib.sha256((target/'model.safetensors').read_bytes()).hexdigest()
    if actual!=pin['weights_sha256']:raise ValueError('Checkpoint checksum mismatch; extraction must not proceed')
    (target/'revision.json').write_text(json.dumps(pin,indent=2))
    print('Pinned LaBraM checkpoint verified:',actual)


if __name__=='__main__':prepare()
