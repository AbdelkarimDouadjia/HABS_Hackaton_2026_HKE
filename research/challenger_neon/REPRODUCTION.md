# Reproduction Guide — E22-B (Neon / CHALLENGER_B)

All verification commands below run strictly from the repository worktree using committed repo modules only (no external temporary script dependencies).

## 1. Environment & Repository

- **Repository Worktree:** `F:/HABS_Competition_Sprint_2026/arena-neon-20261205`
- **Branch:** `research/arena-neon-20261205`
- **Code Commit (`CODE_E22B_SHA`):** `840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` (ancestor `81bbb85a1df9e6756caf16dd696a391802b5d657`)
- **Overlay Target (`origin/main`):** `307d058c7e13d9d67c88c76e9a5c4671388ed210`
- **Python Environment:** `F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe` (Python `3.12.1`)

## 2. Verify E22-B Test Suite & Vendor Forks

```powershell
$py = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"

# E22-B unit, Findings 3.1-3.6, Section 6 B_SIMPLE_QUANTILE_BOX, FIT-isolation, C2 causal prefix, adversarial scorer & synthetic BDF E2E (10/10 OK)
& $py -m unittest physiotrust.tests.test_campaign_e22b -v

# Eye-free method/raw vendor integrity checks
& $py -m physiotrust.tools.vendor_method --check
& $py -m physiotrust.tools.vendor_raw --check
```

## 3. Standalone CLI Synthetic Release & Fail-Closed Scoring

```powershell
$py = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
$rel = "$env:TEMP\e22b_repro_release"
$out = "$env:TEMP\e22b_repro_out"

& $py -c "from pathlib import Path; from physiotrust.synthetic_raw import write_release; write_release(Path(r'$rel'), n_people=48, seed=42)"
& $py -m physiotrust.campaign_e22b --data "$rel" --out "$out" --workers 2
& $py -m physiotrust.score_e22b "$out/physiotrust_e22b_study.json" --allow-fixture --sha256sums "$out/SHA256SUMS.txt"
```

## 4. Verify `process.py` Immutability, Collision-Free Overlay & Rollback on `origin/main`

```powershell
git hash-object process.py
git rev-parse "a03e78d179fd71641495a6a1e814087e0bbce32e:process.py"

$tmpIdx = "$env:TEMP\e22b_overlay_idx"
$env:GIT_INDEX_FILE = $tmpIdx
git read-tree 307d058c7e13d9d67c88c76e9a5c4671388ed210
$t0 = git write-tree
git apply --cached dispatch/route_e22b.patch
$t1 = git write-tree
git apply --cached -R dispatch/route_e22b.patch
$t2 = git write-tree
Remove-Item $tmpIdx
Remove-Item Env:GIT_INDEX_FILE
# Expect: $t0 -eq $t2 == 0716c0ba335816c48b8e8c6de375c2200f4ff5eb, $t1 -ne $t0
```
