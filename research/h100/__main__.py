"""Run the same research code locally with explicit input and output paths."""
import argparse
from pathlib import Path

from .runner import REPORT, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-seconds", type=int, default=3600)
    p.add_argument("--private-cache", type=Path)
    p.add_argument("--role-file", type=Path)
    p.add_argument("--full-data-protocol", action="store_true")
    a = p.parse_args()
    result = run(a.data, a.out, limit=a.limit, workers=a.workers, max_seconds=a.max_seconds,
                 private_cache=a.private_cache, role_file=a.role_file, full_local=a.full_data_protocol)
    print(f"{result['job_status']}. Report {REPORT}. "
          f"{result['measured_coverage']['aligned_labeled_trials']} verified trial windows.", flush=True)
    return 0 if result["job_status"] in {"analyses_completed_selected_recordings", "partial_coverage_results"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
