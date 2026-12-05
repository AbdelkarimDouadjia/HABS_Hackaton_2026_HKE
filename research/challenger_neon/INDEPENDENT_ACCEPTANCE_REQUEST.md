# Independent Acceptance Request — Campaign E22-B (Neon / CHALLENGER_B)

## 1. Frozen Target Revision & Integrity Digests

- **Branch:** `research/arena-neon-20261205`
- **Code Commit (`CODE_E22B_SHA`):** `840b5b6f47928c2ba3ae5d48d074ef464bc8dd70` (parent `81bbb85a1df9e6756caf16dd696a391802b5d657`)
- **Overlay Target (`origin/main`):** `307d058c7e13d9d67c88c76e9a5c4671388ed210` (`0` colliding files)
- **Canonical Fallback (`process.py`):** `a03e78d179fd71641495a6a1e814087e0bbce32e` (blob `99297dc090678a7376b8bf4d65a500e08d6db8e7`, unmodified)
- **Protocol (`physiotrust/FREEZE_E22B.md`) LF SHA-256:** `d9dbec3f2a6ad8acf6f6e7020e499cadd58a8ea179fc51922f1723e10a271632`
- **Code Manifest SHA-256 (`C22B.code_manifest()["sha256"]`):** `fd78e93a03c0f0efb5fd481ce4c131eb9b412c5d503018266db29688057ad411` (`33` explicit files, identical on `HEAD` and `origin/main + E22-B`)
- **Route Patch (`dispatch/route_e22b.patch`) LF SHA-256:** `a46313b32f6ec4c58385e659c40d11a5c89a350ff90240b3400cb14bd8efe2bb`
- **Scorer Revision:** `score_e22b/1` (`physiotrust/score_e22b.py`)

## 2. Independent Verification Commands

```powershell
$py = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"

& $py -m unittest physiotrust.tests.test_campaign_e22b -v
& $py -m physiotrust.tools.vendor_method --check
& $py -m physiotrust.tools.vendor_raw --check
```

## 3. Collision-Free Overlay & Rollback Contract

Apply `dispatch/route_e22b.patch` only on the designated dispatch build commit (temporary routing from `process.py` line 41 to `physiotrust.campaign_e22b:process`), then revert via `git apply -R dispatch/route_e22b.patch` to restore `a03e78d179fd71641495a6a1e814087e0bbce32e:process.py`.

## 4. Mounted Post-Retrieval Scoring Command

Once the designated dispatch owner retrieves (`physiotrust_e22b_study.json`, `PHYSIOTRUST_E22B_COVERAGE.json`, `SHA256SUMS.txt`, and external `PROVENANCE_E22B.json`) into `<out_dir>`:

```powershell
& $py -m physiotrust.score_e22b <out_dir>/physiotrust_e22b_study.json `
  --provenance <out_dir>/PROVENANCE_E22B.json `
  --sha256sums <out_dir>/SHA256SUMS.txt `
  --out <out_dir>/DECISION_E22B.json
```
