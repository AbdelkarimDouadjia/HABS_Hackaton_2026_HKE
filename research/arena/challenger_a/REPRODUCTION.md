# Reproduce

```
python -B research/arena/challenger_a/calibration_boundary.py --labels <labels_train.csv sha c981a683...> --participants <participants_train.csv sha 07377e3e...> --out RESULTS.json
```

**Determinism:** seed 20261205 and 1,000 bootstrap draws.

**Records:**

- `RUN.txt`: exit code and code hash.
- `RESULTS.json`.
- The frozen protocol hash, in `CANDIDATE_MANIFEST.json`.

# Reproduce E23C

**Part L (local CPU, labels only; about 9 min; seeds 20261206 for the bootstrap and 20261207 for the wrong-person
control):**

```
python -B research/arena/challenger_a/e23c/run_part_l.py --labels <labels_train.csv sha c981a683...> --participants <participants_train.csv sha 07377e3e...> --out E23C_PART_L_RESULTS.json
```

**Part M (organizer-mounted; the receipt cannot be regenerated without an organizer job):**

1. Import `physiotrust.campaign_e23c` from `process.py` at candidate `1971866` (route `dispatch/route_e23c.patch`).
2. Dispatch `submit.yml` once.
3. Restore `process.py` to a03e78d.

**Independent re-scoring of the retrieved receipt (from repository root):**

```
python -B -m physiotrust.verify.score_e23c <out>/physiotrust_e23c_study.json --sums <out>/SHA256SUMS.txt --revision 4345e3b970520e6772b832500ef2bc070c280c95 --provenance <out>/TRUSTED_PROVENANCE_E23C.json
python -B -m physiotrust.verify.e22_strict <e22 out>/physiotrust_e22_study.json --sums <e22 out>/SHA256SUMS.txt --revision 3fbf5cd --provenance <e22 out>/TRUSTED_PROVENANCE_E22.json
```

**Tests:**

```
python -B -m unittest physiotrust.tests.test_e23c_interaction physiotrust.tests.test_verify_e22_strict physiotrust.tests.test_campaign_e23c
```

# Reproduce E24C

**Part L (labels, local CPU, about 5.5 min; frozen protocol `FREEZE_E24C.md`; seeds 20261208 for the bootstrap and
20261209 for the donor control):**

```
python -B research/arena/challenger_a/e24c/run_part_l.py --labels <labels_train.csv sha c981a683...> --participants <participants_train.csv sha 07377e3e...> --out E24C_PART_L_RESULTS.json
python -B research/arena/challenger_a/e24c/make_figure.py
python -B -m unittest physiotrust.tests.test_e24c_ordinal physiotrust.tests.test_campaign_e24c
```

**Part M:** not executed. See `e24c/DISPATCH_REQUEST_E24C.md`; the scorer is `physiotrust.verify.score_e24c`.
