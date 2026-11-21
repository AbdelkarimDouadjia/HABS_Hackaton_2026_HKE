# Full-data HABS research experiment

The /data route uses the registered process callable and writes aggregate coverage, GPU diagnostics and scientific model results to its supplied output directory. The separate physiology reproduction CLI and non-mounted C4 arousal reference remain available.

The registered worker needs private access to the original archived reserve role manifest. It checks the archived digest and excludes all 36 candidates before labels or physiological features can enter training. The input must be supplied by the authorized HABS environment at the configured HABS_TEAM30_ROLE_FILE location or its default path /data/team30_confirmation_roles.json. The committed tree contains only the digest, with no protected roster. The generic /data contract does not establish that the file is available.

## Local checks

From the root in Python 3.12:

    python -m pip install -r requirements.txt
    python -m pip check
    python -B -m unittest -v test_reference research.physiology.test_protocol research.h100.test_pipeline research.h100.test_full_data
    python -B -m research.physiology smoke
    python -B -m research.h100 --data AUTHORIZED_DEVELOPMENT_ROOT --out FRESH_REPORT_DIR --role-file PRIVATE_ROLE_FILE --full-data-protocol --workers 4

The local full-protocol command uses the same study design but labels hardware as local CPU. The optional legacy local preflight uses the archival short protocol. The full protocol always selects all available eligible session files from its input root. It excludes the private reserve and official masks, uses a seeded metadata-only order, respects chronological support slots and records partial state separately.

The primary comparisons are strict conditional adaptive versus full at ten slots, strict pre-video full versus common at five and matched crossed held-ID/theme rating physiology addition over context and quality. The conditional, pre-video and rating domains have separate endpoints and interpretation. Archived weights are unchanged, and no CUDA diagnostic uses test outcomes. Raw rows and features stay in memory on the mounted run. Output scope and authentication remain governed by the registered workflow and organizer.