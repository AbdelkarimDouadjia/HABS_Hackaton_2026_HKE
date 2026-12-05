# Reproduction Guide — E22-B & E23-B (Neon / CHALLENGER_B)

All verification commands below run strictly from the repository worktree using committed repo modules only (no external temporary script dependencies).

## 1. Environment & Repository

- **Repository Worktree:** `F:/HABS_Competition_Sprint_2026/arena-neon-20261205`
- **Branch:** `research/arena-neon-20261205`
- **Frozen E22-B Code Commit (`CODE_E22B_SHA`):** `840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` (Phase 2 `ac9fe519d0d923fc72fbe7a8f1822f4250c73179`)
- **Frozen E23-B Code Commit (`CODE_E23B_SHA`):** `b5b25cca757268860fb9e4ce38d82320846e9fdc`
- **Overlay Target (`origin/main`):** `8d4fc6926620e4c4604f9667959eefa94f22c161`
- **Python Environment:** `F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe` (Python `3.12.1`)

## 2. Verify E23-B & E22-B Test Suites, Evidence Engine CLI & Vendor Forks

```powershell
$py = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"

# E23-B unit, Section 5.1-5.6 contracts, Section 10 math, FIT selector, adversarial scorer & BDF E2E (10/10 OK)
& $py -m unittest physiotrust.tests.test_campaign_e23b -v

# Minimum Sufficient Evidence Engine CLI (all 6 operational states)
& $py -m physiotrust.evidence_engine_demo --scenario all

# Frozen E22-B unit, Findings 3.1-3.6 & synthetic BDF E2E (10/10 OK)
& $py -m unittest physiotrust.tests.test_campaign_e22b -v

# Eye-free method/raw vendor integrity checks
& $py -m physiotrust.tools.vendor_method --check
& $py -m physiotrust.tools.vendor_raw --check
```

## 3. Standalone CLI Synthetic Release & Fail-Closed Scoring

```powershell
$py = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
$rel = "$env:TEMP\e23b_repro_release"
$out = "$env:TEMP\e23b_repro_out"

& $py -c "from pathlib import Path; from physiotrust.synthetic_raw import write_release; write_release(Path(r'$rel'), n_people=40, seed=42)"
& $py -m physiotrust.campaign_e23b --data "$rel" --out "$out" --workers 2
& $py -m physiotrust.score_e23b "$out/physiotrust_e23b_study.json" --allow-fixture --sha256sums "$out/SHA256SUMS.txt"
```

## 4. Verify `process.py` Immutability, Collision-Free Overlay & Rollback on `origin/main` (`8d4fc692`)

```powershell
git hash-object process.py
git rev-parse "a03e78d179fd71641495a6a1e814087e0bbce32e:process.py"

$tmpIdx = "$env:TEMP\e23b_overlay_idx"
$env:GIT_INDEX_FILE = $tmpIdx
git read-tree 8d4fc6926620e4c4604f9667959eefa94f22c161
$t0 = git write-tree
git apply --cached dispatch/route_e23b.patch
$t1 = git write-tree
git apply --cached -R dispatch/route_e23b.patch
$t2 = git write-tree
Remove-Item $tmpIdx
Remove-Item Env:GIT_INDEX_FILE
# Expect: $t0 -eq $t2 == 031bd2a707a62ce0d0242a4e9a1edcfed274efc5, $t1 -ne $t0
```
