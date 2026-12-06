# Reproduction Guide — PhysioTrust Neon Release Package (`E25-B` & `E22-B` Fallback)

All verification and build commands below run strictly inside the repository worktree using committed repo modules only (**zero external scratch-folder dependencies**).

---

## 1. Repository & Verified Commit Anchors

- **Repository Worktree:** `F:/HABS_Competition_Sprint_2026/arena-neon-20261205`
- **Branch:** `research/arena-neon-20261205`
- **Frozen `E25-B` Code Commit (`CODE_E25B_SHA`):** `e5906768e5a0bbb7534b2b69a66d9b4184e4a5d6`
- **Top-Level `E25-B` Docs Commit (`DOCS_E25B_SHA`):** `819426cfa77930621f63483905997517468c8bc3`
- **Preserved Fallback `E22-B` (`JOB A`):** `840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` (audited in `E22B_P0_AUDIT.md`)
- **Overlay Target (`origin/main`):** `da196ccca3a2b4a4571bbbe0d8b3d18652ffa1c3` (`process.py` blob SHA-1: `99297dc090678a7376b8bf4d65a500e08d6db8e7`)
- **System Python (figures/PDF/PPTX/verifier):** `C:/Users/pc/AppData/Local/Programs/Python/Python312/python.exe`
- **Clean Repo Env Python (`physiotrust` + SciPy HiGHS MILP):** `F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe`

---

## 2. Verify `E25-B` Test Suite, 10-State Engine, Latency & Vendor Integrity

```powershell
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$env:PYTHONPATH = "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$pyClean = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"

# 1. E25-B unit tests, P0-A..H witnesses, 4,096-split LOO theorem, HiGHS MILP & BDF E2E (7/7 OK)
& $pyClean -m unittest physiotrust.tests.test_campaign_e25b -v

# 2. 10-State Fail-Closed Evidence Engine (all_10_states_covered == True)
& $pyClean -m physiotrust.evidence_engine_e25b --scenario all

# 3. Local CPU latency & peak memory benchmark (J=10, excluding raw BDF extraction)
& $pyClean -m physiotrust.benchmark_latency_e25b

# 4. Frozen E22-B fallback test suite & eye-free vendor integrity checks
& $pyClean -m unittest physiotrust.tests.test_campaign_e22b -v
& $pyClean -m physiotrust.tools.vendor_method --check
& $pyClean -m physiotrust.tools.vendor_raw --check
```

---

## 3. Rebuild Figures, 5-Page Paper PDF, 14-Slide PPTX & Verify Release Package

```powershell
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$pySys = "C:/Users/pc/AppData/Local/Programs/Python/Python312/python.exe"

& $pySys research/challenger_neon/release_neon/scripts/build_figures.py
& $pySys research/challenger_neon/release_neon/scripts/build_paper.py
& $pySys research/challenger_neon/release_neon/scripts/build_presentation.py
& $pySys -B research/challenger_neon/release_neon/verify_release_neon.py
# Expected: RELEASE_NEON_VERIFIED (exit 0)
```

---

## 4. Standalone Synthetic `60+6` BDF Run & Collision-Free Overlay on `origin/main` (`da196ccc`)

```powershell
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$pyClean = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
$rel = "$env:TEMP\e25b_repro_release"
$out = "$env:TEMP\e25b_repro_out"

& $pyClean -c "from pathlib import Path; from physiotrust.synthetic_raw import write_release; write_release(Path(r'$rel'), n_people=66, seed=42)"
& $pyClean -m physiotrust.campaign_e25b --data "$rel" --out "$out" --workers 4
& $pyClean -m physiotrust.score_e25b "$out/physiotrust_e25b_study.json" --allow-fixture --sha256sums "$out/SHA256SUMS.txt"

# Verify process.py untouched & clean GIT_INDEX_FILE overlay + rollback on origin/main (da196ccc)
git hash-object process.py
$tmpIdx = "$env:TEMP\e25b_overlay_idx"
$env:GIT_INDEX_FILE = $tmpIdx
git read-tree da196ccca3a2b4a4571bbbe0d8b3d18652ffa1c3
$t0 = git write-tree
git apply --cached dispatch/route_e25b.patch
$t1 = git write-tree
git apply --cached -R dispatch/route_e25b.patch
$t2 = git write-tree
Remove-Item $tmpIdx
Remove-Item Env:GIT_INDEX_FILE
# Expect: $t0 -eq $t2 -and $t1 -ne $t0
```
