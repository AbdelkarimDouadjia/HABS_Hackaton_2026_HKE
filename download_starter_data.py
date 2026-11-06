"""Download twelve available day-1 emotion recordings and the dataset tables."""
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent
REPO = "HABSteam/multimodal-eeg-emotion"


def select_files(files):
    available = set(files)
    recordings = sorted(f for f in available if f.startswith("PREPROCESSED/")
                        and f.endswith("_day-1_task-emotion-video_multimodal.bdf"))[:12]
    selected = ["labels_train.csv", "participants_train.csv", "markers.csv"]
    for recording in recordings:
        selected.extend([recording, str(Path(recording).with_suffix(".record_map")).replace("\\", "/")])
    if len(recordings) < 12 or not set(selected).issubset(available):
        raise ValueError("Dataset layout changed: expected twelve recordings, sidecars and tables.")
    return selected


if __name__ == "__main__":
    api = HfApi()
    revision = api.dataset_info(REPO).sha
    selected = select_files(api.list_repo_files(REPO, repo_type="dataset", revision=revision))
    print(f"Downloading {len(selected)} files from dataset revision {revision}", flush=True)
    snapshot_download(REPO, repo_type="dataset", revision=revision,
                      local_dir=ROOT / "sample", allow_patterns=selected, max_workers=3)
    assert all((ROOT / "sample" / name).is_file() for name in selected)
    output = ROOT / "out" / "setup"
    output.mkdir(parents=True, exist_ok=True)
    (output / "data_manifest.json").write_text(
        json.dumps({"repository": REPO, "revision": revision, "files": selected}, indent=2), encoding="utf-8")
    print("Starter data downloaded and manifest saved.")
