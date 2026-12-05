# Independent Acceptance Request — Campaign E22 (Neon / CHALLENGER_B)

## 1. Frozen Target Revision & Integrity Digests

- **Branch:** `research/arena-neon-20261205`
- **Base Ancestor Commit:** `4b5306ddb1d23f747b119d7cf948e44d2c6a6996`
- **Code Commit (`CODE_SHA`):** `b874ece40ffb7f041b9fe840fb45ca8b8f080b7b`
- **Canonical Fallback (`process.py`):** `a03e78d179fd71641495a6a1e814087e0bbce32e` (blob `99297dc090678a7376b8bf4d65a500e08d6db8e7`, unmodified)
- **Protocol (`physiotrust/FREEZE_E22.md`) LF SHA-256:** `e1a02ae0c47ce2858fdc744021a699731a69d2d5c39f4ed6fda442016875055e`
- **Package Code Manifest SHA-256 (`C22.code_manifest()["sha256"]`):** `8f973c9a636a9b210658f4988eea63fe96c1d85d576344931ee323c6b375188d`
- **Route Patch (`dispatch/route_e22.patch`) LF SHA-256:** `4393543a9092bde4540d2d25ef254764037a42830f37b58580b045a80b6c84dc`
- **Scorer Revision:** `score_e22/1` (`physiotrust/score_e22.py`)

## 2. Independent Verification Commands

Run from `F:/HABS_Competition_Sprint_2026/arena-neon-20261205` using `F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe`:

```powershell
$py = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
& $py -m unittest physiotrust.tests.test_campaign_e22 -v
& $py -m unittest physiotrust.tests.test_campaign_e19 physiotrust.tests.test_campaign_e20 -v
& $py -m physiotrust.tools.vendor_method --check
& $py -m physiotrust.tools.vendor_raw --check
```

## 3. Temporary Dispatch Route & Rollback Contract

When authorized for mounted HABS execution, apply `dispatch/route_e22.patch` strictly against `process.py` for the dispatch build commit, and immediately revert before returning `main` to `a03e78d`:

```powershell
$tmpIdx = "F:/HABS_Competition_Sprint_2026/tmp/e22_verify_idx"
$env:GIT_INDEX_FILE = $tmpIdx
git read-tree HEAD
$t0 = git write-tree
git apply --cached dispatch/route_e22.patch
$t1 = git write-tree
git apply --cached -R dispatch/route_e22.patch
$t2 = git write-tree
Remove-Item $tmpIdx
Remove-Item Env:GIT_INDEX_FILE
# Require: $t0 -eq $t2 and `git hash-object process.py` == 99297dc090678a7376b8bf4d65a500e08d6db8e7
```

## 4. Mounted Post-Retrieval Acceptance Command

Once retrieved artifacts (`physiotrust_e22_study.json`, `PHYSIOTRUST_E22_COVERAGE.json`, `SHA256SUMS.txt`, and external `PROVENANCE_E22.json`) are placed in `<out_dir>`:

```powershell
& $py -m physiotrust.score_e22 <out_dir>/physiotrust_e22_study.json `
  --provenance <out_dir>/PROVENANCE_E22.json `
  --sha256sums <out_dir>/SHA256SUMS.txt `
  --out <out_dir>/DECISION_E22.json
```
