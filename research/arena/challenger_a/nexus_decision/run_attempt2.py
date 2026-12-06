"""Execution attempt 2 of the frozen NEXUS decision study (FREEZE_NEXUS_DECISION.md, code 4e6a1e6).

Attempt 1 died with MemoryError before any HELD fold was scored (RUN_FAILED_NO_RESULT.md). This launcher does NOT
modify decision_study.py: it imports the frozen module unchanged and only replaces the worker-pool size (4 -> N) to
lower peak memory. Folds are deterministic and independent, so the pool size cannot change any number.

    set OMP_NUM_THREADS=2 & python -B run_attempt2.py 2
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decision_study as ds  # noqa: E402  (frozen, unchanged)

FROZEN_CODE_SHA256 = hashlib.sha256((HERE / "decision_study.py").read_bytes()).hexdigest()


class _Ctx:
    def __init__(self, n: int):
        self._c, self._n = mp.get_context("spawn"), n

    def Pool(self, _requested: int):  # noqa: N802 - mirrors multiprocessing API
        return self._c.Pool(self._n)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    print(f"attempt2 start {time.strftime('%Y-%m-%d %H:%M:%S')} workers={n} frozen_code_sha256={FROZEN_CODE_SHA256}",
          flush=True)
    ds.get_context = lambda _kind: _Ctx(n)
    ds.main()
    print(f"attempt2 end {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
