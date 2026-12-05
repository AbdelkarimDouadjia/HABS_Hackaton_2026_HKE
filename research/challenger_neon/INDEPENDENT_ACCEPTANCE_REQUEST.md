# Independent Acceptance Request — Campaigns E22-B & E23-B (Neon / CHALLENGER_B)

## 1. Frozen Target Revisions & Integrity Digests

- **Branch:** `research/arena-neon-20261205`
- **Overlay Target (`origin/main`):** `8d4fc6926620e4c4604f9667959eefa94f22c161` (`0` colliding files for both E22-B and E23-B)
- **Canonical Fallback (`process.py`):** `a03e78d179fd71641495a6a1e814087e0bbce32e` (blob `99297dc090678a7376b8bf4d65a500e08d6db8e7`, unmodified)

### E22-B (Frozen & Cleared `PHASE2_CLEAR_E22B`)
- **Code Commit (`CODE_E22B_SHA`):** `840b5b6f47928c2ba3ae5d48d074ef464bc8dd70`
- **`FREEZE_E22B.md` LF SHA-256:** `d9dbec3f2a6ad8acf6f6e7020e499cadd58a8ea179fc51922f1723e10a271632`
- **`C22B.code_manifest()["sha256"]`:** `fd78e93a03c0f0efb5fd481ce4c131eb9b412c5d503018266db29688057ad411` (`33` explicit files)
- **`dispatch/route_e22b.patch` LF SHA-256:** `a46313b32f6ec4c58385e659c40d11a5c89a350ff90240b3400cb14bd8efe2bb`

### E23-B (Breakthrough Candidate)
- **Code Commit (`CODE_E23B_SHA`):** `b5b25cca757268860fb9e4ce38d82320846e9fdc`
- **`FREEZE_E23B.md` LF SHA-256:** `af5221b02cd17c202d28ccbd5db338760be3f7370983ab40cf02e83316e2d838`
- **`C23B.code_manifest()["sha256"]`:** `be4c2f4477d6189d5bc139f5243ec7ccb1696c5e2a69e2e5d2882d306e50a5e9` (`34` explicit files)
- **`dispatch/route_e23b.patch` LF SHA-256:** `2f947e92b420bdf369683a65bcf862d30d42deeb34cde58e916c8aa46b89de03`
- **Scorer Revision:** `score_e23b/1` (`physiotrust/score_e23b.py`)

## 2. Independent Verification & Mounted Scoring Commands

```powershell
$py = "F:/HABS_Competition_Sprint_2026/clean-env/Scripts/python.exe"
Set-Location "F:/HABS_Competition_Sprint_2026/arena-neon-20261205"

& $py -m unittest physiotrust.tests.test_campaign_e23b -v
& $py -m physiotrust.evidence_engine_demo --scenario all
& $py -m physiotrust.tools.vendor_method --check
& $py -m physiotrust.tools.vendor_raw --check

# After authorized mounted execution by designated dispatch owner:
& $py -m physiotrust.score_e23b <out_dir>/physiotrust_e23b_study.json `
  --provenance <out_dir>/PROVENANCE_E23B.json `
  --sha256sums <out_dir>/SHA256SUMS.txt `
  --out <out_dir>/DECISION_E23B.json
```
