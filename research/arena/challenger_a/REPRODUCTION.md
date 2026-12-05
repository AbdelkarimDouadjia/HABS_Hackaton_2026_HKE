# Reproduce

```
python -B research/arena/challenger_a/calibration_boundary.py --labels <labels_train.csv sha c981a683...> --participants <participants_train.csv sha 07377e3e...> --out RESULTS.json
```

**Determinism:** seed 20261205 and 1,000 bootstrap draws.

**Records:**

- `RUN.txt`: exit code and code hash.
- `RESULTS.json`.
- The frozen protocol hash, in `CANDIDATE_MANIFEST.json`.
