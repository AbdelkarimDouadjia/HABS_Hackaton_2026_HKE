"""Own fixture run: bundle via campaign_e31c.run(mounted=False) and pickled frame for witnesses."""
import hashlib, pickle, sys, time
from pathlib import Path
root = Path(sys.argv[1]); S = Path(sys.argv[2]); sys.path.insert(0, str(root))
if __name__ == "__main__":
    from physiotrust.synthetic_raw import write_release
    from physiotrust import campaign_e31c as C31, cloud
    from physiotrust.raw import extract as X, full_data as F
    rel = S / "fx_release"
    if not rel.exists():
        write_release(rel, n_people=60, seed=42)
    t = time.time()
    rec = C31.run(rel, S / "fx_out", mounted=False, workers=2)
    print("run job_status", rec["job_status"], "elapsed", rec.get("elapsed_seconds"), "wall", round(time.time() - t, 1))
    # frame for witnesses: identical extraction calls as campaign_e31c.run in fixture mode
    recordings, released, _ = X.inventory(rel.resolve(), frozenset(), prospective=True)
    tasks = sorted(recordings, key=lambda r: hashlib.sha256(r.bdf.name.encode()).hexdigest())
    results, counts, runtimes, unresolved = F.run_extraction(tasks, cloud.config(), 2, time.monotonic() + 3000,
                                                             cloud.measure, lambda *a: None)
    frame = X.frame_from(results)
    pickle.dump(frame, open(S / "fx_frame.pkl", "wb"))
    print("frame rows", len(frame), "ids", frame.participant_id.nunique())
