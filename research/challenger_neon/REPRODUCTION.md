# Reproduction Guide — E22 (Neon / CHALLENGER_B)

## 1. Environment & Repository

- **Repository Worktree:** `F:/HABS_Competition_Sprint_2026/arena-neon-20261205`
- **Branch:** `research/arena-neon-20261205`
- **Code Commit (`CODE_SHA`):** `b874ece40ffb7f041b9fe840fb45ca8b8f080b7b` (ancestor `4b5306ddb1d23f747b119d7cf948e44d2c6a6996`)
- **Python Environment:** `F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe` (Python `3.12.1`, `numpy==2.4.6`, `pandas==3.0.1`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `pyEDFlib==0.1.42`, `mne==1.13.2`)

## 2. Verify E22, E19 & E20 Test Suites + Vendor Forks

```powershell
$py = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"

# E22 unit, adversarial scorer, heavy-tailed benchmark, FIT-isolation, causal prefix & BDF E2E tests (8/8 OK)
& $py -m unittest physiotrust.tests.test_campaign_e22 -v

# Existing E19 & E20 regression suites (8/8 OK)
& $py -m unittest physiotrust.tests.test_campaign_e19 physiotrust.tests.test_campaign_e20 -v

# Eye-free method/raw vendor integrity checks
& $py -m physiotrust.tools.vendor_method --check
& $py -m physiotrust.tools.vendor_raw --check
```

## 3. Reproduce Local Day-1/Day-2 Synthetic BDF E2E + Scorer + Benchmark

Run the deterministic local runner (generates temporary Day-1/Day-2 BDFs via `physiotrust.synthetic_raw.write_release` inside a self-cleaning temporary directory, runs `campaign_e22.run(mounted=False)`, checks `SHA256SUMS.txt`, runs `score_e22.score(..., allow_fixture=True)`, and executes the `seed=20261205` heterogeneous heavy-tailed benchmark & Monte Carlo exchangeability checks):

```powershell
$env:PYTHONPATH = "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
& $py "F:/HABS_Competition_Sprint_2026/tmp/arena_neon_e22/run_e22_local_e2e.py"
```

Alternatively, run `campaign_e22` CLI directly on any synthetic release directory and score the output receipt:

```powershell
& $py -m physiotrust.campaign_e22 --data <synthetic_release_dir> --out <fresh_out_dir> --workers 2
& $py -m physiotrust.score_e22 <fresh_out_dir>/physiotrust_e22_study.json --allow-fixture --sha256sums <fresh_out_dir>/SHA256SUMS.txt
```

## 4. Verify `process.py` Immutability & Temporary-Index Patch Rollback

```powershell
git hash-object process.py
git rev-parse "a03e78d179fd71641495a6a1e814087e0bbce32e:process.py"

$tmpIdx = "F:/HABS_Competition_Sprint_2026/tmp/e22_repro_idx"
$env:GIT_INDEX_FILE = $tmpIdx
git read-tree HEAD
$t0 = git write-tree
git apply --cached dispatch/route_e22.patch
$t1 = git write-tree
git apply --cached -R dispatch/route_e22.patch
$t2 = git write-tree
Remove-Item $tmpIdx
Remove-Item Env:GIT_INDEX_FILE
# Verify $t0 -eq $t2
```
