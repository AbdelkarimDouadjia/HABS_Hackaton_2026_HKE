# Reproduction Guide — PhysioTrust Neon Release Package (`E24-B`)

All commands below run strictly inside the repository worktree using committed repo modules and `release_neon/` scripts only (**zero external scratch-directory dependencies**).

---

## 1. Repository & Verified Commit Anchors

- **Repository Worktree:** `F:/HABS_Competition_Sprint_2026/arena-neon-20261205`
- **Branch:** `research/arena-neon-20261205`
- **Frozen `E24-B` Code Commit (`CODE_E24B_SHA`):** `53737fcae09b736747c37df9fe64546027060953`
- **Top-Level `E24-B` Docs Commit (`DOCS_E24B_SHA`):** `a526e56e6511db8fde4f8dfff2ee4eac80cec0d2`
- **Preserved Ancestors:** `E22-B` fallback (`840b5b6f47928c2ba3ae5d48d074ef464bc8dd70`), `E23-B` honest negative (`b5b25cca757268860fb9e4ce38d82320846e9fdc`)
- **Overlay Target (`origin/main`):** `327ff800b6a26a9add529f9258da78399140969f` (`process.py` blob SHA-1: `99297dc090678a7376b8bf4d65a500e08d6db8e7`)
- **System Python (for figures/PDF/PPTX/release verification):** `C:/Users/pc/AppData/Local/Programs/Python/Python312/python.exe`
- **Clean Repo Env Python (for `physiotrust` unit/E2E suite):** `F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe`

---

## 2. Verify Core `E24-B` Code, Evidence Engine & Vendor Integrity

```powershell
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$env:PYTHONPATH = "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$pyClean = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"

# 1. E24-B unit tests, P0 6.1-6.7 witnesses, min(k,F)/(m+1) 9 cases, 24-BDF E2E (9/9 OK)
& $pyClean -m unittest physiotrust.tests.test_campaign_e24b -v

# 2. 8-State Minimum Sufficient Evidence Engine (all_8_states_covered == True)
& $pyClean -m physiotrust.evidence_engine_neon --scenario all

# 3. Eye-free vendor integrity checks
& $pyClean -m physiotrust.tools.vendor_method --check
& $pyClean -m physiotrust.tools.vendor_raw --check
```

---

## 3. Rebuild Figures, 5-Page Paper PDF, 14-Slide PPTX & Previews from `RESULTS.json`

```powershell
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$pySys = "C:/Users/pc/AppData/Local/Programs/Python/Python312/python.exe"

# 1. Regenerate 3 source-bound publication figures
& $pySys research/challenger_neon/release_neon/scripts/build_figures.py

# 2. Regenerate 5-page scientific paper PDF + page_01..page_05 PNG previews
& $pySys research/challenger_neon/release_neon/scripts/build_paper.py

# 3. Regenerate 14-slide editable OpenXML PPTX + 1920x1080 slide_01..slide_14 previews
& $pySys research/challenger_neon/release_neon/scripts/build_presentation.py
```

---

## 4. Run Standalone Fail-Closed Release Verifier (`verify_release_neon.py`)

```powershell
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$pySys = "C:/Users/pc/AppData/Local/Programs/Python/Python312/python.exe"

& $pySys research/challenger_neon/release_neon/verify_release_neon.py
# Expected: RELEASE_NEON_VERIFIED (exit 0)
```

---

## 5. Standalone Synthetic 60+6 BDF Run & Collision-Free `origin/main` Overlay Check

```powershell
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"
$pyClean = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
$rel = "$env:TEMP\e24b_repro_release"
$out = "$env:TEMP\e24b_repro_out"

& $pyClean -c "from pathlib import Path; from physiotrust.synthetic_raw import write_release; write_release(Path(r'$rel'), n_people=66, seed=42)"
& $pyClean -m physiotrust.campaign_e24b --data "$rel" --out "$out" --workers 2
& $pyClean -m physiotrust.score_e24b "$out/physiotrust_e24b_study.json" --allow-fixture --sha256sums "$out/SHA256SUMS.txt"

# Verify process.py untouched & clean GIT_INDEX_FILE overlay + rollback on origin/main (327ff800)
git hash-object process.py
$tmpIdx = "$env:TEMP\e24b_overlay_idx"
$env:GIT_INDEX_FILE = $tmpIdx
git read-tree 327ff800b6a26a9add529f9258da78399140969f
$t0 = git write-tree
git apply --cached dispatch/route_e24b.patch
$t1 = git write-tree
git apply --cached -R dispatch/route_e24b.patch
$t2 = git write-tree
Remove-Item $tmpIdx
Remove-Item Env:GIT_INDEX_FILE
# Expect: $t0 -eq $t2 -and $t1 -ne $t0
```
