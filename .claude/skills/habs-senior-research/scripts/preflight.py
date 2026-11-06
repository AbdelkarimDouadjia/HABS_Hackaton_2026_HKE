#!/usr/bin/env python3
"""Read-only local HABS repository preflight. No network, data opening, or secret printing."""
import argparse
import json
import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> dict:
    try:
        proc = subprocess.run(
            ["git", *args], cwd=repo, text=True, capture_output=True,
            timeout=15, check=False,
        )
        return {"ok": proc.returncode == 0, "value": proc.stdout.strip() if proc.returncode == 0 else "unavailable"}
    except (OSError, subprocess.TimeoutExpired):
        return {"ok": False, "value": "unavailable"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Checkout root")
    args = parser.parse_args()
    repo = args.repo.resolve()
    if not repo.is_dir():
        parser.error("--repo must be an existing directory")
    checks = {
        "process.py": "process.py",
        "submit_workflow": ".github/workflows/submit.yml",
        "h100_calibration": "research/h100/calibration.py",
        "test_directory": "tests",
        "agent_rules": "AGENTS.md",
    }
    report = {
        "repository": str(repo),
        "git_head": git(repo, "rev-parse", "HEAD"),
        "git_branch": git(repo, "branch", "--show-current"),
        "git_status": git(repo, "status", "--porcelain", "--untracked-files=no"),
        "git_worktrees": git(repo, "worktree", "list", "--porcelain"),
        "paths_exist": {key: (repo / relative).exists() for key, relative in checks.items()},
        "warning": "Status excludes untracked paths to avoid exposing private filenames. Check untracked state locally before writing.",
    }
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
