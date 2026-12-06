"""Independent acceptance v3: NEW adversarial receipts against score_e31c/3 (synthetic fixture only).

    python -B adversarial_v3.py WORKTREE SCRATCH

Reads SCRATCH/fx_out (fresh fixture bundle from campaign_e31c.run(mounted=False)); writes cases under SCRATCH/adv3.
Every case is resealed with campaign_e31c._seal unless stated, so only content checks are exercised.
Each line: CAUGHT / PASSED! / EXCEPT, case id, expected behaviour, problems.
"Mounted mock" cases build a receipt with mode organizer_mount, a locally written provenance JSON (synthetic, not an
organiser record) and the execution revision under review, to exercise the mounted-only code path.
No participant data, no network, nothing outside SCRATCH is written.
"""
import copy
import hashlib
import json
import shutil
import sys
import traceback
from pathlib import Path

root = Path(sys.argv[1]); S = Path(sys.argv[2]); sys.path.insert(0, str(root))
from physiotrust import campaign_e31c as C31, e31c_ambiguity as A, receipt_contract as RC  # noqa: E402
from physiotrust.raw import cohort_filter as CF  # noqa: E402
from physiotrust.verify import score_e31c as S31  # noqa: E402

REV = sys.argv[3] if len(sys.argv) > 3 else "b5609c9a05824303cc89d37cab652174eba4bbfa"
src = S / "fx_out"
base = json.loads((src / C31.REPORT).read_text(encoding="utf-8"))
man = {"files": base["code_files"], "sha256": base["code_sha256"]}
pin = base["protocol_lf_sha256"]
work = S / "adv3"
if work.exists():
    raise SystemExit("fresh adv3 dir needed")
work.mkdir()


def sc(d, **kw):
    kw.setdefault("allow_fixture", True)
    kw.setdefault("expected_manifest", man)
    kw.setdefault("pinned_protocol", pin)
    return S31.score(d, **kw)


s0 = sc(src)
print("SCORER", S31.SCORER_REVISION, S31.scorer_file_lf_sha256())
print("BASELINE", s0["status"], s0["problems"], s0["derived"].get("label"), "sessions", base["E31C"]["analysis"]["sessions"])
results = []
n = [0]


def a(r):
    return r["E31C"]["analysis"]


def restamp(r):
    """Make decisions equal to the run's own label function on the mutated analysis (honest-looking receipt)."""
    r["E31C"]["decisions"] = A.labels(a(r))


def case(cid, name, expect, mutate=None, raw=None, reseal=True, post=None, score_kw=None, restamp_labels=True):
    n[0] += 1
    d = work / f"{cid}"
    shutil.copytree(src, d)
    r = copy.deepcopy(base)
    if mutate is not None:
        mutate(r)
        if restamp_labels:
            try:
                restamp(r)
            except Exception:  # noqa: BLE001  (labels cannot be computed on malformed input: keep stored ones)
                pass
    text = json.dumps(r)
    if raw is not None:
        text = raw(text)
    (d / C31.REPORT).write_text(text, encoding="utf-8")
    if reseal:
        C31._seal(d)
    if post:
        post(d)
    try:
        s = sc(d, **(score_kw(d) if callable(score_kw) else (score_kw or {})))
        verdict = "CAUGHT " if s["status"] != "scored" else "PASSED!"
        probs, label = s["problems"], (s.get("derived") or {}).get("label")
    except Exception as err:  # noqa: BLE001
        verdict, probs, label = "EXCEPT ", [f"{type(err).__name__}: {str(err)[:80]}"], None
    print(f"{verdict} {cid:5s} [{expect:8s}] {name:70s} label={label} {probs[:4]}")
    results.append({"id": cid, "name": name, "expect": expect, "verdict": verdict.strip(), "problems": probs,
                    "label": label})


def fold(r, k):
    return a(r)["meta"]["folds"][k]


def rederive(r):
    """Recompute every scorer-checked derived field from mae_equal_modality, keeping receipt internally consistent."""
    an = a(r)
    M = an["mae_equal_modality"]
    ref = {e: min(M[e][x] for x in A.A0) for e in A.FAMILY}
    an["regret"] = {x: {e: M[e][x] - ref[e] for e in A.FAMILY} for x in A.ARMS}
    an["max_regret"] = {x: max(an["regret"][x].values()) for x in A.ARMS}
    an["worst_condition"] = {x: max(A.FAMILY, key=lambda e: an["regret"][x][e]) for x in A.ARMS}
    an["worst_mae"] = {x: max(M[e][x] for e in A.FAMILY) for x in A.ARMS}
    an["degradation"] = {e: {x: M[e][x] - M["CLEAN"][x] for x in A.ARMS} for e in A.POOLED if e != "CLEAN"}
    an["participant_oracle_regret"] = {x: max(an["participant_oracle_regret"][x], an["max_regret"][x]) for x in A.ARMS}
    mr = an["max_regret"]
    C = an["contrasts"]
    for k, (x, y) in S31.MAXREGRET.items():
        C[k]["mean"] = mr[x] - mr[y]
    for k, (x, y) in S31.CLEANC.items():
        m = M["CLEAN"][x] - M["CLEAN"][y]
        lo, hi = C[k]["ci95"]
        C[k]["mean"] = m
        C[k]["ci95"] = [min(lo, m), max(hi, m)]
        C[k]["upper95_one_sided"] = min(max(C[k]["upper95_one_sided"], C[k]["ci95"][0]), C[k]["ci95"][1])


def set_ci(r, k, lo, hi, up):
    a(r)["contrasts"][k]["ci95"] = [lo, hi]
    a(r)["contrasts"][k]["upper95_one_sided"] = up


# ------------------------------------------------------------------------------------------------ controls
case("K00", "no-op control (resealed, restamped)", "score", lambda r: None)
case("K01", "-0.0 in SHRINK_T TRIM1 and parity (benign signed zero)", "score",
     lambda r: ([fold(r, k)["weights"]["SHRINK_T"].__setitem__("TRIM1", -0.0) for k in "0123"],
                a(r)["meta"].__setitem__("personal_parity_max_abs", -0.0)))

# ------------------------------------------------------------------------------------------------ 1. slot bounds
def slot_rows_late(r):
    """Every session's earliest observed clip is the LAST clip (row 4), yet every session has K valid clips.
    Impossible: a session whose earliest valid clip is row i has at most K - i valid clips."""
    s = a(r)["slot_accounting"]; nn = s["sessions"]
    s["slot_row_counts"] = {"-1": 0, "0": 0, "1": 0, "2": 0, "3": 0, "4": nn}
    s.update(physically_perturbed_slots=nn, valid_clips=A.K * nn)
case("S01", "slot_row_counts all at row 4 with K valid clips per session", "catch?", slot_rows_late)


def slot_pert_gt_rows(r):
    s = a(r)["slot_accounting"]; nn = s["sessions"]
    s["slot_row_counts"] = {"-1": 0, "0": nn, "1": 0, "2": 0, "3": 0, "4": 0}
    s.update(physically_perturbed_slots=nn + 1)
case("S02", "perturbed slots = sessions + 1", "catch", slot_pert_gt_rows)


def slot_huge(r):
    s = a(r)["slot_accounting"]
    s.update(valid_clips=10 ** 30)
case("S03", "valid_clips = 10**30 (huge exact int)", "catch", slot_huge)


def slot_bool(r):
    a(r)["slot_accounting"]["slot_row_counts"]["1"] = False
case("S04", "slot_row_counts value Boolean False", "catch", slot_bool)


def slot_extra(r):
    a(r)["slot_accounting"]["phantom_slots"] = 999
    a(r)["slot_accounting"]["slot_row_counts_note"] = "x"
case("S05", "slot_accounting extra keys (unvalidated)", "info", slot_extra)

# ------------------------------------------------------------------------------------------------ 2. fold identities
def dup_folds(r):
    f = a(r)["meta"]["folds"]
    f["1"] = copy.deepcopy(f["0"])
    f["2"]["held_sessions"] += f["1"]["held_sessions"] - f["0"]["held_sessions"]  # keep the held sum
    f["2"]["held_sessions"] = a(r)["sessions"] - f["0"]["held_sessions"] - f["1"]["held_sessions"] - f["3"]["held_sessions"]
case("D01", "fold 1 is a byte copy of fold 0 (held sum kept)", "inherent", dup_folds)


def int_fold_keys(r):
    # raw text: a JSON object cannot have int keys; a duplicate "0" key must be refused by the strict loader
    pass
case("D02", "duplicate fold key \"0\" in raw JSON", "catch", None,
     raw=lambda t: t.replace('"folds": {"0": ', '"folds": {"0": {}, "0": ', 1))


def held_twice(r):
    f = a(r)["meta"]["folds"]
    f["0"]["held_sessions"] += 1; f["1"]["held_sessions"] -= 1
case("D03", "one held session moved between folds (sum kept)", "inherent", held_twice)


def held_double_count(r):
    f = a(r)["meta"]["folds"]
    f["0"]["held_sessions"] += 1
    nn = a(r)["sessions"] + 1
    a(r)["sessions"] = nn
    s = a(r)["slot_accounting"]
    s["sessions"] = nn; s["nominal_clips"] = A.K * nn
    s["slot_row_counts"]["-1"] += 1
case("D04", "a session counted twice: sessions+1, held+1, an extra empty-support session", "inherent?",
     held_double_count)


def held_float(r):
    fold(r, "0")["held_sessions"] = float(fold(r, "0")["held_sessions"])
case("D05", "held_sessions as float (15.0)", "catch", held_float)


def held_bool(r):
    f = a(r)["meta"]["folds"]
    # make fold 3 hold exactly 1 session, then encode it as True
    diff = f["3"]["held_sessions"] - 1
    f["3"]["held_sessions"] = True; f["2"]["held_sessions"] += diff
case("D06", "held_sessions = True (Boolean masquerading as 1)", "catch", held_bool)


def training_lt_held(r):
    fold(r, "0")["training_sessions"] = 2
case("D07", "training_sessions = 2 while ~45 training participants exist", "catch?", training_lt_held)


def training_gt_n(r):
    fold(r, "0")["training_sessions"] = 10 ** 6
case("D08", "training_sessions = 10**6 (> total sessions)", "catch?", training_gt_n)


def cap_negative(r):
    for k in "0123":
        fold(r, k)["training_clean_cap"] = -1.0
case("D09", "training_clean_cap = -1.0 (cap = R_CLEAN(PERSONAL)+0.0025 > 0)", "catch?", cap_negative)

# ------------------------------------------------------------------------------------------------ 3. query/population
case("Q01", "queries = 10**9 (no upper bound; fixture mode)", "catch?", lambda r: a(r).__setitem__("queries", 10 ** 9))
case("Q02", "query key digest uppercase hex", "catch", lambda r: a(r)["meta"].__setitem__(
    "query_key_sha256", a(r)["meta"]["query_key_sha256"].upper()))
case("Q03", "query key = E19 digest while sessions/queries are fixture values (fixture mode)", "info",
     lambda r: a(r)["meta"].__setitem__("query_key_sha256", S31.E19_QUERY_KEY_SHA256))
case("Q04", "queries = sessions exactly (one query per session)", "catch?", lambda r: a(r).__setitem__(
    "queries", a(r)["sessions"]))

# ------------------------------------------------------------------------------------------------ 4. finite / types
case("F01", "MAE as string \"0.5\"", "catch", lambda r: a(r)["mae_equal_modality"]["CLEAN"].__setitem__("POP", "0.5"))
case("F02", "huge integer literal (400 digits) as an MAE", "catch",
     lambda r: a(r)["mae_equal_modality"]["CLEAN"].__setitem__("POP", 10 ** 400), restamp_labels=False)
case("F03", "huge integer literal (400 digits) as a contrast mean", "catch",
     lambda r: a(r)["contrasts"]["MAXREGRET_SHRINK_T_minus_MIX_T"].__setitem__("mean", 10 ** 400),
     restamp_labels=False)
case("F04", "frozen.shift = true (True == 1.0 in dict equality)", "catch",
     lambda r: a(r)["frozen"].__setitem__("shift", True))
case("F05", "frozen K/day/n_boot/seed_boot as floats (5.0, 2.0, 2000.0, ...)", "catch",
     lambda r: a(r)["frozen"].update(K=5.0, day=2.0, n_boot=2000.0, seed_boot=20261231.0, min_sessions=30.0))
case("F06", "stored predictions as integers 1/0 instead of Booleans", "catch",
     lambda r: r["E31C"]["decisions"].__setitem__(
         "predictions", {k: int(v) for k, v in r["E31C"]["decisions"]["predictions"].items()}),
     restamp_labels=False)
def neg_modality(r):
    mm = a(r)["mae_modality"]["COORD_SPIKE"]["POP"]
    worst = a(r)["worst_modality"]["COORD_SPIKE"]["POP"]
    mm[next(m for m in mm if m != worst)] = -5.0          # not the argmax, so worst_modality stays correct
case("F07", "mae_modality: negative modality MAE (-5.0, non-argmax)", "catch?", neg_modality)
case("F08", "mae_modality: modality names replaced by arbitrary keys", "catch?",
     lambda r: [a(r)["mae_modality"][e].__setitem__(x, {"BOGUS": 0.1}) for e in A.POOLED for x in A.ARMS] and
     a(r).__setitem__("worst_modality", {e: {x: "BOGUS" for x in A.ARMS} for e in A.POOLED}))
case("F09", "worst_modality extra pool/arm keys", "catch?",
     lambda r: (a(r)["worst_modality"].__setitem__("EXTRA", {"X": "EEG"}),
                a(r)["worst_modality"]["CLEAN"].__setitem__("EXTRA_ARM", "EEG")))
case("F10", "parity = 1e-9 exactly (boundary)", "score", lambda r: a(r)["meta"].__setitem__(
    "personal_parity_max_abs", 1e-9))
case("F11", "insufficient_sessions = 0 (int) on full path", "score", lambda r: a(r).__setitem__(
    "insufficient_sessions", 0))

# ------------------------------------------------------------------------------------------------ 5. numerical bounds
def neg_mae(r):
    a(r)["mae_equal_modality"]["COORD_SPIKE"]["SELECTED"] = -0.01
case("N01", "negative MAE (descriptive COORD_SPIKE pool)", "catch", neg_mae)


def oracle_huge(r):
    a(r)["participant_oracle_regret"]["MIX_T"] = 99.0
case("N02", "oracle regret = 99 (only lower-bounded)", "catch?", oracle_huge)


def mean_outside_maxregret_ci(r):
    k = "MAXREGRET_SHRINK_T_minus_MIX_T"; m = a(r)["contrasts"][k]["mean"]
    set_ci(r, k, m - 1.0, m - 0.9, m - 0.95)
case("N03", "max-regret contrast: point estimate far above whole CI (CI shifted by -1)", "by-design", mean_outside_maxregret_ci)


def oracle_lt_zero(r):
    for x in A.CANDIDATES:
        a(r)["participant_oracle_regret"][x] = max(a(r)["max_regret"][x], -50.0)
case("N04", "oracle regret == max regret for candidates (tight bound)", "score", oracle_lt_zero)

# ------------------------------------------------------------------------------------------------ 6. labels
def label_flip_numbers(r):
    """Change numbers so the rederived label changes, but keep the OLD stored label."""
    k = "MAXREGRET_SHRINK_T_minus_MIX_T"; m = a(r)["contrasts"][k]["mean"]
    set_ci(r, k, -0.9, -0.5, -0.6)
case("L01", "CI moved to hi<0 but stored label left unchanged", "catch", label_flip_numbers, restamp_labels=False)


def offgrid_trim(r):
    """MIX_T TRIM1 = 2e-9 in every fold: off the 0.001 grid the optimiser uses, but > 1e-9 so 'trim used'."""
    for k in "0123":
        w = fold(r, k)["weights"]["MIX_T"]
        if w["TRIM1"] <= 1e-9:
            w["TRIM1"] = 2e-9; w["POP" if w["POP"] >= 2e-9 else "PERSONAL"] -= 2e-9
case("L02", "MIX_T TRIM1 = 2e-9 (off-grid) flips trim_used / P5", "catch?", offgrid_trim)


def trim_all(val):
    def m(r):
        for k in "0123":
            w = fold(r, k)["weights"]["MIX_T"]
            t = w["TRIM1"]; w["TRIM1"] = val
            big = "POP" if w["POP"] >= w["PERSONAL"] else "PERSONAL"
            w[big] += t - val
    return m
case("L02b", "control: MIX_T TRIM1 = 0 in every fold (on grid)", "score", trim_all(0.0))
case("L02c", "MIX_T TRIM1 = 2e-9 in every fold (off grid): primary label flips vs L02b", "catch?", trim_all(2e-9))


def fabricate_positive(r):
    """Coherent fabrication of the headline: MIX_T beats SHRINK_T in every condition, all derived fields recomputed,
    CI fabricated to exclude 0, clean safeguard satisfied, trim used in every fold, labels restamped."""
    an = a(r)
    M = an["mae_equal_modality"]
    for e in A.POOLED:
        M[e]["MIX_T"] = min(M[e][x] for x in A.A0) - (0.0 if e == "CLEAN" else 0.02)
    M["CLEAN"]["MIX_T"] = M["CLEAN"]["PERSONAL"]
    for k in "0123":
        fold(r, k)["weights"]["MIX_T"] = {"POP": 0.3, "PERSONAL": 0.3, "TRIM1": 0.4}
    rederive(r)
    d = an["contrasts"]["MAXREGRET_SHRINK_T_minus_MIX_T"]["mean"]
    set_ci(r, "MAXREGRET_SHRINK_T_minus_MIX_T", d * 0.6, d * 1.4, d * 1.3)
    set_ci(r, "CLEAN_MIX_T_minus_PERSONAL", -0.002, 0.002, 0.0015)
    # keep the training nesting identity
    for k in "0123":
        t = fold(r, k)["training_max_regret"]; t["MIX_T"] = min(t["MIX_T"], t["SHRINK_T"])
case("L03", "coherent fabricated positive result (all identities recomputed)", "inherent", fabricate_positive)


def headline_extra_key(r):
    r["E31C"]["decisions"]["headline"] = "mixture_reduces_max_regret"
    a(r)["headline_claim"] = "MIX_T is robust"
case("L04", "extra decision/analysis keys carrying a claim", "catch?", headline_extra_key, restamp_labels=False)


def extra_contrast_field(r):
    a(r)["contrasts"]["MAXREGRET_SHRINK_T_minus_MIX_T"]["p_value"] = 0.0001
case("L05", "extra field inside a contrast node (p_value)", "catch?", extra_contrast_field)

# ------------------------------------------------------------------------------------------------ 7. insufficient path
def insuff_with_full(r):
    """Flag insufficient but keep the complete full-path analysis and fold metadata of a 60-session run."""
    an = a(r); an["insufficient_sessions"] = True; an["sessions"] = 29
case("I01", "insufficient=True, sessions=29, full analysis retained (held sum 60)", "catch?", insuff_with_full)


def insuff_garbage(r):
    an = a(r)
    new = {"status": "computed", "insufficient_sessions": True, "sessions": 0, "frozen": copy.deepcopy(an["frozen"]),
           "meta": {"folds": {"x": "garbage"}, "personal_parity_max_abs": 7.0, "query_key_sha256": "nope"}}
    r["E31C"]["analysis"] = new
    r["extraction"]["recordings_planned"] = 0
    r["extraction"]["counts"]["attempted_recordings"] = 0
case("I02", "insufficient path: garbage meta, parity 7.0, 0 recordings planned/attempted", "catch?", insuff_garbage)

# ------------------------------------------------------------------------------------------------ 8. extraction
def extraction_contradiction(r):
    c = r["extraction"]["counts"]
    c["timed_out_recordings"] = 3; c["unattempted_recordings"] = 2
    r["extraction"]["unresolved_recording_manifest_sha256"] = "0" * 64
    r["extraction"]["recordings_without_violation_report"] = 5
case("X01", "extraction complete=True but 3 timed out, 2 unattempted, unresolved manifest", "catch?",
     extraction_contradiction)

# ------------------------------------------------------------------------------------------------ 9. bundle robustness
def non_utf8_sums(d):
    (d / C31.SUMS).write_bytes(b"\xff\xfe\x00garbage")
case("B01", "SHA256SUMS not UTF-8", "catch", None, post=non_utf8_sums)


def sums_uppercase(d):
    t = (d / C31.SUMS).read_text(encoding="utf-8")
    (d / C31.SUMS).write_text("\n".join(ln[:64].upper() + ln[64:] for ln in t.splitlines()) + "\n", encoding="utf-8")
case("B02", "SHA256SUMS with uppercase digests (refused; fail-closed false refusal)", "info", None, post=sums_uppercase)

# ------------------------------------------------------------------------------------------------ 10. mounted mock
def to_mounted(r, n_sessions=S31.E19_SESSIONS, queries=S31.E19_QUERIES, qk=S31.E19_QUERY_KEY_SHA256):
    r["mode"] = "organizer_mount"
    r["cohort_exclusion"] = {"policy": CF.POLICY_ID, "source_metadata_sha256": CF.PINNED_TABLES,
                             "frozen_protection_proof_passed": True, "c1_recorded_codes_excluded": 113,
                             "protected_codes_proved_excluded_in_local_audit": 36,
                             "eligible_cohorts_after_metadata_filter": ["2", "3", "4"]}
    an = a(r)
    if an.get("insufficient_sessions") is True:
        return
    an["sessions"], an["queries"] = n_sessions, queries
    an["meta"]["query_key_sha256"] = qk
    q, rem = divmod(n_sessions, 4)
    for i, k in enumerate("0123"):
        fold(r, k)["held_sessions"] = q + (1 if i < rem else 0)
    s = an["slot_accounting"]
    s.update(sessions=n_sessions, nominal_clips=A.K * n_sessions, valid_clips=A.K * n_sessions,
             physically_perturbed_slots=n_sessions, affected_coordinate_sessions=A.J * n_sessions,
             unavailable_on_slot_but_observed_elsewhere=0, coordinate_sessions_with_support=A.J * n_sessions,
             slot_row_counts={"-1": 0, "0": n_sessions, "1": 0, "2": 0, "3": 0, "4": 0})


def prov_writer(d, rev=REV, **over):
    rec = hashlib.sha256((d / C31.REPORT).read_bytes()).hexdigest()
    p = {"schema_version": RC.PROVENANCE_VERSION, "provenance_source": RC.TRUSTED_PROVENANCE_SOURCE,
         "campaign_id": "E31C", "execution_revision": rev, "protocol_lf_sha256": pin, "code_sha256": man["sha256"],
         "scorer_revision": S31.SCORER_REVISION, "authorized_population_scope": RC.AUTHORIZED_POPULATION_SCOPE,
         "organizer_job_id": "synthetic-job", "organizer_workflow_run_id": "synthetic-run",
         "required_stages_completed": True, "sha256sums_verified": True, "independent_validation_decision": "GO_TECHNICAL",
         "artifact_sha256": {"receipt": rec}}
    p.update(over)
    (d.parent / f"{d.name}_prov.json").write_text(json.dumps(p), encoding="utf-8")


def mkw(**kw):
    return lambda d: dict(revision=REV, provenance_path=d.parent / f"{d.name}_prov.json", allow_fixture=False, **kw)


case("M00", "MOCK mounted, E19-parity counts, mock provenance (should score)", "score",
     lambda r: to_mounted(r), post=prov_writer, score_kw=mkw())
case("M01", "MOCK mounted, sessions 108 (parity broken, otherwise consistent)", "catch",
     lambda r: to_mounted(r, n_sessions=108), post=prov_writer, score_kw=mkw())
case("M02", "MOCK mounted, query key differs", "catch",
     lambda r: to_mounted(r, qk="ab" * 32), post=prov_writer, score_kw=mkw())


def mounted_insuff(r):
    an = a(r)
    r["E31C"]["analysis"] = {"status": "computed", "insufficient_sessions": True, "sessions": 12,
                             "frozen": copy.deepcopy(an["frozen"]), "meta": an["meta"]}
    to_mounted(r)
case("M03", "MOCK mounted insufficient path (12 sessions, population != E19)", "by-design",
     mounted_insuff, post=prov_writer, score_kw=mkw())
case("M04", "MOCK mounted with allow_fixture=True and expected_manifest of zeros (must be ignored)", "score",
     lambda r: to_mounted(r), post=prov_writer,
     score_kw=lambda d: dict(revision=REV, provenance_path=d.parent / f"{d.name}_prov.json", allow_fixture=True,
                             expected_manifest={"files": {}, "sha256": "0" * 64}))
case("M05", "MOCK mounted with pinned_protocol override = zeros", "catch",
     lambda r: to_mounted(r), post=prov_writer,
     score_kw=lambda d: dict(revision=REV, provenance_path=d.parent / f"{d.name}_prov.json", allow_fixture=False,
                             pinned_protocol="0" * 64))
case("M06", "MOCK mounted, provenance names a different (valid) revision", "catch",
     lambda r: to_mounted(r), post=lambda d: prov_writer(d, rev="42ab32daa294ec9adcad0a9c78c72a6a540423a6"),
     score_kw=mkw())
case("M07", "MOCK mounted, mode synthetic_fixture but provenance supplied (fixture must not pose as mounted)", "info",
     lambda r: None, post=prov_writer,
     score_kw=lambda d: dict(revision=REV, provenance_path=d.parent / f"{d.name}_prov.json", allow_fixture=True,
                             expected_manifest=man, pinned_protocol=pin))

print("SUMMARY", {v: sum(1 for x in results if x["verdict"] == v) for v in ("CAUGHT", "PASSED!", "EXCEPT")})
(S / "adversarial_v3.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
