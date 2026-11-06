---
trigger: glob
globs: "research/**/*.py, tests/**/*.py, **/process.py"
description: "Apply rigorous Python test and reproducibility requirements to HABS research source."
---
# Python experiment review
- Use existing package versions; don't auto-upgrade or bulk-download signals.
- Prefer small test-first, deterministic patches, with explicit seeds and preserved baseline SHAs.
- Before optimizing MAE, confirm target/input availability times and identical scored query grids.
- For runtime comparisons, measure correctness, cold/warm timings, memory, tested hardware, and multiple repetitions.
- Record test failures; do not delete them or cherry-pick to make a model appear better.
