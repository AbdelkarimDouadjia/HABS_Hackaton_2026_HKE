"""Regenerate the 60-person synthetic fixture (seed 42) and extract the E25-B frame.

Usage: python make_frame.py <worktree> <workdir>
Writes <workdir>/frame.pkl. Synthetic only; never touches the organizer mount.
"""
import sys, time, pickle
from pathlib import Path

wt, work = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(wt))
from physiotrust.synthetic_raw import write_release
from physiotrust import campaign_e25b as C25, cloud
from physiotrust.raw import extract as X, full_data as F

def main():
    rel = Path(sys.argv[3]) if len(sys.argv) > 3 else work / "release"
    if not rel.exists():
        write_release(rel, n_people=60, seed=42)
    cfg = cloud.config()
    recordings, released, _ = X.inventory(rel.resolve(), frozenset(), prospective=True)
    tasks = sorted(recordings, key=lambda r: __import__("hashlib").sha256(r.bdf.name.encode()).hexdigest())
    t = time.monotonic()
    results, counts, runtimes, unresolved = F.run_extraction(tasks, cfg, C25.WORKERS, time.monotonic() + 3000, cloud.measure, lambda *a: None)
    frame = X.frame_from(results)
    print("recordings", len(tasks), "rows", len(frame), "extract_s", round(time.monotonic() - t, 1), "counts", dict(counts))
    with open(work / "frame.pkl", "wb") as h:
        pickle.dump(frame, h)


if __name__ == "__main__":
    main()
