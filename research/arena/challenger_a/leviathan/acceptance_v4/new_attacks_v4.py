"""Independent acceptance v4: own reproducers of V3-01..V3-09 and NEW hostile receipts against score_e31c/4.

    python -B new_attacks_v4.py WORKTREE RUNDIR [REVISION]

RUNDIR/fx_out must be a fresh synthetic-fixture bundle (campaign_e31c.run(mounted=False)). Cases are written under
RUNDIR/adv4 (must not exist). Every case is resealed with campaign_e31c._seal unless stated, so only content checks
are exercised. Each line: verdict (CAUGHT / PASSED / EXCEPT), outcome vs expectation, case id, problems.
Expectations: catch = must be refused (want = problem code that must appear); score = must score; inherent / info =
recorded only. Outcome FAIL_OPEN = expected catch but scored; WRONG_CODE = caught without the wanted code;
FALSE_REFUSAL = expected score but refused; EXCEPTION = score() raised.
"Mounted mock" cases write a synthetic provenance JSON locally (not an organiser record). No participant data, no
network; nothing outside RUNDIR is written.
"""
import copy
import hashlib
import json
import shutil
import sys
import traceback
from pathlib import Path

root = Path(sys.argv[1]); R = Path(sys.argv[2]); sys.path.insert(0, str(root))
from physiotrust import campaign_e31c as C31, e31c_ambiguity as A, receipt_contract as RC  # noqa: E402
from physiotrust.raw import cohort_filter as CF  # noqa: E402
from physiotrust.verify import score_e31c as S31  # noqa: E402

REV = sys.argv[3] if len(sys.argv) > 3 else "42708e07939638986c17cd751684505ac80ea693"
TREE = "2903dc3bc9977aed7ca78ebe1082961d989140d3"
src = R / "fx_out"
base = json.loads((src / C31.REPORT).read_text(encoding="utf-8"))
man = {"files": base["code_files"], "sha256": base["code_sha256"]}
pin = base["protocol_lf_sha256"]
work = R / "adv4"
if work.exists():
    raise SystemExit("fresh adv4 dir needed")
work.mkdir()
results = []


def sc(d, **kw):
    kw.setdefault("allow_fixture", True)
    kw.setdefault("expected_manifest", man)
    kw.setdefault("pinned_protocol", pin)
    return S31.score(d, **kw)


def a(r):
    return r["E31C"]["analysis"]


def fold(r, k):
    return a(r)["meta"]["folds"][k]


def restamp(r):
    r["E31C"]["decisions"] = A.labels(a(r))


def case(cid, name, expect, mutate=None, raw=None, reseal=True, post=None, score_kw=None, restamp_labels=True,
         want=None, check=None, direct=None):
    d = work / cid
    if direct is None:
        shutil.copytree(src, d)
        r = copy.deepcopy(base)
        if mutate is not None:
            mutate(r)
            if restamp_labels:
                try:
                    restamp(r)
                except Exception:  # noqa: BLE001  (malformed input: keep stored labels)
                    pass
        text = json.dumps(r)
        if raw is not None:
            text = raw(text)
        if isinstance(text, bytes):
            (d / C31.REPORT).write_bytes(text)
        else:
            (d / C31.REPORT).write_text(text, encoding="utf-8")
        if reseal:
            C31._seal(d)
        if post:
            post(d)
    try:
        if direct is not None:
            s = direct()
        else:
            s = sc(d, **(score_kw(d) if callable(score_kw) else (score_kw or {})))
        verdict = "CAUGHT" if s["status"] != "scored" else "PASSED"
        probs, label = s.get("problems", []), (s.get("derived") or {}).get("label")
    except Exception as err:  # noqa: BLE001
        s = None
        verdict, probs, label = "EXCEPT", [f"{type(err).__name__}: {str(err)[:100]}"], None
        traceback.print_exc(limit=2)
    if verdict == "EXCEPT":
        outcome = "EXCEPTION"
    elif expect == "catch":
        if verdict == "PASSED":
            outcome = "FAIL_OPEN"
        elif want and not any(want in p for p in probs):
            outcome = "WRONG_CODE"
        else:
            outcome = "ok"
    elif expect == "score":
        outcome = "ok" if verdict == "PASSED" else "FALSE_REFUSAL"
    else:
        outcome = expect
    extra = ""
    if check is not None and s is not None:
        try:
            extra = " " + str(check(s))
        except Exception as err:  # noqa: BLE001
            extra = f" check_error:{err}"
    print(f"{verdict:6s} {outcome:13s} {cid:5s} {name:78s} label={label} {probs[:5]}{extra}", flush=True)
    results.append({"id": cid, "name": name, "expect": expect, "verdict": verdict, "outcome": outcome,
                    "problems": probs, "label": label, "extra": extra.strip()})
    return s


def setp(path, val):
    def m(r):
        node = r
        for k in path[:-1]:
            node = node[k]
        node[path[-1]] = val
    return m


AN = ("E31C", "analysis")
EXT = ("extraction",)
s0 = sc(src)
print("SCORER", S31.SCORER_REVISION, S31.scorer_file_lf_sha256())
print("BASELINE", s0["status"], s0["problems"], s0["derived"].get("label"), "mode", s0.get("mode"),
      "disclosures", s0.get("disclosures"), "sessions", a(base)["sessions"], "planned",
      base["extraction"]["recordings_planned"])
print("BASELINE folds", {k: (f["held_sessions"], f["training_sessions"], f["weights"]) for k, f in
                         a(base)["meta"]["folds"].items()})
print("BASELINE slot", a(base)["slot_accounting"])
labels_run = A.labels(a(base))
print("C5 derived == run labels():", s0["derived"] == labels_run, "| stored == run labels():",
      base["E31C"]["decisions"] == labels_run)


# ------------------------------------------------------------------------------- R: own reproducers of V3 findings
def insuff(n=29, held=(8, 7, 7, 7), keep_full=False, parity=None, meta_override=None):
    def m(r):
        an = a(r)
        an["insufficient_sessions"] = True
        an["sessions"] = n
        if not keep_full:
            for k in list(an):
                if k not in S31.ANALYSIS_KEYS_INSUFFICIENT | S31.ANALYSIS_OPTIONAL:
                    del an[k]
        if held is not None:
            for k, h in zip("0123", held):
                an["meta"]["folds"][k]["held_sessions"] = h
        if parity is not None:
            an["meta"]["personal_parity_max_abs"] = parity
        if meta_override is not None:
            an["meta"] = meta_override(an["meta"])
    return m


case("R01", "V3-01 insufficient=true, 29 sessions, full analysis keys kept", "catch",
     insuff(keep_full=True), want="insufficient_analysis_keys_not_exact")
case("R02", "V3-01 insufficient, minimal keys, fold held sum 60 != 29", "catch",
     insuff(held=None), want="insufficient_folds_inconsistent")
case("R03", "V3-01 insufficient, consistent folds, parity 7.0", "catch",
     insuff(parity=7.0), want="personal_parity_invalid")
case("R04", "V3-01 insufficient, consistent, recordings_planned 0 attempted 0", "catch",
     lambda r: (insuff()(r), r["extraction"].update(recordings_planned=0),
                r["extraction"]["counts"].update(attempted_recordings=0)), want="extraction_counts_inconsistent")
case("R05", "V3-01 control: insufficient, minimal keys, folds sum 29 (by design: scores insufficient)", "score",
     insuff())
case("R06", "V3-02 frozen K = 5.0", "catch", setp(AN + ("frozen", "K"), 5.0), want="frozen_constants_differ")
case("R07", "V3-02 frozen shift = true", "catch", setp(AN + ("frozen", "shift"), True), want="frozen_constants_differ")
case("R08", "V3-02 frozen n_boot = 2000.0", "catch", setp(AN + ("frozen", "n_boot"), 2000.0),
     want="frozen_constants_differ")
case("R09", "V3-02 frozen spike = 4 (int for float)", "catch", setp(AN + ("frozen", "spike"), 4),
     want="frozen_constants_differ")
case("R10", "V3-02 frozen min_sessions = 30.0 on insufficient path", "catch",
     lambda r: (insuff()(r), a(r)["frozen"].update(min_sessions=30.0)), want="frozen_constants_differ")


def preds_int(r):
    restamp(r)
    p = r["E31C"]["decisions"]["predictions"]
    for k in p:
        p[k] = int(p[k])


case("R11", "V3-03 stored predictions as 1/0 instead of booleans", "catch", preds_int, restamp_labels=False,
     want="stored_predictions_differs_from_rederived")
BIG = "1" + "0" * 400
case("R12", "V3-04 400-digit int as MAE (CLEAN/POP)", "catch",
     raw=lambda t: t.replace(json.dumps(a(base)["mae_equal_modality"]["CLEAN"]["POP"]), BIG, 1))
case("R13", "V3-04 400-digit int as contrast mean", "catch",
     setp(AN + ("contrasts", "MAXREGRET_SHRINK_T_minus_MIX_T", "mean"), 10 ** 400), restamp_labels=False)
case("R14", "V3-04 400-digit int as personal_parity_max_abs", "catch",
     setp(AN + ("meta", "personal_parity_max_abs"), 10 ** 400), restamp_labels=False)
case("R15", "V3-04 400-digit int as parity on the insufficient path", "catch", insuff(parity=10 ** 400))
case("R16", "V3-04 SHA256SUMS not UTF-8", "catch",
     post=lambda d: (d / C31.SUMS).write_bytes(b"\xff\xfe\x00bad  " + C31.REPORT.encode() + b"\n"),
     want="sha256sums_not_utf8")
case("R17", "V3-05 complete=true but timed_out_recordings 1", "catch",
     lambda r: r["extraction"]["counts"].update(timed_out_recordings=1),
     want="extraction_completeness_not_rederived")
case("R18", "V3-05 complete=true but unattempted_recordings 1", "catch",
     lambda r: r["extraction"]["counts"].update(unattempted_recordings=1),
     want="extraction_completeness_not_rederived")
case("R19", "V3-05 complete=true but unresolved manifest non-empty", "catch",
     setp(EXT + ("unresolved_recording_manifest_sha256",), "ab" * 32), want="extraction_completeness_not_rederived")
case("R20", "V3-05 complete=true but recordings_without_violation_report 1", "catch",
     setp(EXT + ("recordings_without_violation_report",), 1), want="extraction_completeness_not_rederived")
case("R21", "V3-05 timed_out_recordings key missing", "catch",
     lambda r: r["extraction"]["counts"].pop("timed_out_recordings"), want="extraction_completeness_not_rederived")


def mix_trim(v):
    def m(r):
        for k in "0123":
            w = fold(r, k)["weights"]["MIX_T"]
            tot = w["POP"] + w["PERSONAL"] + w["TRIM1"]
            w["TRIM1"] = v
            w["PERSONAL"] = tot - v - w["POP"]
    return m


case("R22", "V3-06 MIX_T TRIM1 = 2e-9 in every fold (flips primary label)", "catch", mix_trim(2e-9),
     want="fold_weights_off_grid")
n0 = a(base)["sessions"]


def slot_all4(r):
    s = a(r)["slot_accounting"]
    s.update(valid_clips=A.K * n0, physically_perturbed_slots=n0, affected_coordinate_sessions=A.J * n0,
             unavailable_on_slot_but_observed_elsewhere=0, coordinate_sessions_with_support=A.J * n0,
             slot_row_counts={"-1": 0, "0": 0, "1": 0, "2": 0, "3": 0, "4": n0})


case("R23", "V3-07 every slot row '4' but K*n valid clips", "catch", slot_all4, want="slot_accounting_inconsistent")
case("R24", "V3-07 training_clean_cap = -1.0", "catch", setp(AN + ("meta", "folds", "0", "training_clean_cap"), -1.0),
     want="fold_training_numbers_invalid")
case("R25", "V3-07 training_sessions = 10**6", "catch", setp(AN + ("meta", "folds", "1", "training_sessions"), 10 ** 6),
     want="fold_training_sessions_invalid")
case("R26", "V3-07 queries = 10**9", "catch", setp(AN + ("queries",), 10 ** 9), want="queries_invalid")
case("R27", "V3-07 participant_oracle_regret = 99 for every arm", "catch",
     lambda r: a(r).update(participant_oracle_regret={x: 99.0 for x in S31.ARMS}), want="oracle_regret_above_bound")


def rename_mod(r):
    for e, byarm in a(r)["mae_modality"].items():
        for x, mods in byarm.items():
            mods["EOG"] = mods.pop("EEG")
        a(r)["worst_modality"][e] = {x: max(byarm[x], key=byarm[x].get) for x in byarm}


case("R28", "V3-07 mae_modality modality renamed EEG->EOG, worst recomputed", "catch", rename_mod,
     want="worst_modality_not_rederived")


def neg_mod(r):
    mm = a(r)["mae_modality"]
    mm["CLEAN"]["POP"]["EEG"] = -5.0
    a(r)["worst_modality"]["CLEAN"]["POP"] = max(mm["CLEAN"]["POP"], key=mm["CLEAN"]["POP"].get)


case("R29", "V3-07 negative modality MAE -5.0, worst recomputed", "catch", neg_mod, want="worst_modality_not_rederived")
case("R30", "V3-07 extra key in slot_accounting", "catch", setp(AN + ("slot_accounting", "note"), 0),
     want="slot_accounting_malformed")
case("R31", "V3-07 extra pool key in worst_modality", "catch",
     lambda r: a(r)["worst_modality"].update(EXTRA={x: "EEG" for x in S31.ARMS}), want="worst_modality_not_rederived")
case("R32", "V3-07 extra key in decisions", "catch",
     lambda r: (restamp(r), r["E31C"]["decisions"].update(p_value=0.01)), restamp_labels=False,
     want="decision_keys_not_exact")
case("R33", "V3-07 extra key in a contrast node", "catch",
     setp(AN + ("contrasts", "MAXREGRET_SHRINK_T_minus_MIX_T", "p_value"), 0.01), want="contrast_malformed")
case("R34", "V3-07 extra key at analysis root", "catch", setp(AN + ("claimed_label",), "mixture_reduces_max_regret"),
     want="analysis_keys_not_exact")


# ------------------------------------------------------------------------------- mounted mock (synthetic provenance)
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
         "required_stages_completed": True, "sha256sums_verified": True,
         "independent_validation_decision": "GO_TECHNICAL", "artifact_sha256": {"receipt": rec}}
    p.update(over)
    (d.parent / f"{d.name}_prov.json").write_text(json.dumps(p), encoding="utf-8")


def mkw(rev=REV, **kw):
    return lambda d: dict(revision=rev, provenance_path=d.parent / f"{d.name}_prov.json", allow_fixture=False, **kw)


def out_fields(s):
    return {k: s.get(k) for k in ("mode", "protocol_pin", "trusted_provenance", "disclosures")}


case("M00", "MOCK mounted control: E19-parity counts, mock provenance", "score", to_mounted, post=prov_writer,
     score_kw=mkw(), check=out_fields)
case("R35", "V3-09 MOCK mounted, pinned_protocol override = zeros", "catch", to_mounted, post=prov_writer,
     score_kw=mkw(pinned_protocol="0" * 64), want="protocol_pin_override_refused_when_mounted", check=out_fields)
case("R36", "V3-08 MOCK mounted, sessions 108 (parity broken) -> scored WITH disclosure", "score",
     lambda r: to_mounted(r, n_sessions=108), post=prov_writer, score_kw=mkw(), check=out_fields)
case("R37", "V3-08 MOCK mounted, query key differs -> scored WITH disclosure", "score",
     lambda r: to_mounted(r, qk="ab" * 32), post=prov_writer, score_kw=mkw(), check=out_fields)
case("N01", "MOCK mounted, pinned_protocol = '' (empty string)", "catch", to_mounted, post=prov_writer,
     score_kw=mkw(pinned_protocol=""), want="protocol_pin_override_refused_when_mounted", check=out_fields)
case("N02", "MOCK mounted, pinned_protocol equal to the frozen pin (no-op)", "score", to_mounted, post=prov_writer,
     score_kw=mkw(pinned_protocol=S31.PINNED_PROTOCOL_LF_SHA256), check=out_fields)
case("N03", "MOCK mounted, --revision is the TREE sha (not a commit), provenance names the tree", "info", to_mounted,
     post=lambda d: prov_writer(d, rev=TREE), score_kw=mkw(rev=TREE), check=out_fields)
case("N04", "MOCK mounted, mode lookalike 'organizer_mоunt' (Cyrillic o) with allow_fixture", "catch",
     lambda r: (to_mounted(r), r.update(mode="organizer_mоunt")), post=prov_writer,
     score_kw=lambda d: dict(revision=REV, provenance_path=d.parent / f"{d.name}_prov.json", allow_fixture=True,
                             expected_manifest=man, pinned_protocol=pin), want="mode_not_scorable")
case("N05", "MOCK mounted insufficient path (12 sessions): no population disclosure emitted", "info",
     lambda r: (insuff(n=12, held=(3, 3, 3, 3))(r), to_mounted(r)), post=prov_writer, score_kw=mkw(), check=out_fields)


# ------------------------------------------------------------------------------- N: new hostile receipts
def shrink_personal(v):
    def m(r):
        for k in "0123":
            w = fold(r, k)["weights"]["SHRINK_T"]
            w.update(POP=1.0 - v, PERSONAL=v, TRIM1=0.0)
    return m


def p1(s):
    return {"P1": (s.get("derived") or {}).get("predictions", {}).get("P1_shrink_factor_between_0.3_and_0.9_all_folds")}


case("N06", "control: SHRINK_T PERSONAL = 0.3 exactly in every fold (P1 False)", "score", shrink_personal(0.3), check=p1)
case("N07", "P1 flip: SHRINK_T PERSONAL = 0.3 + 5e-10 (sub-grid, within grid tolerance)", "catch",
     shrink_personal(0.3 + 5e-10), want="fold_weights_off_grid", check=p1)
case("N08", "control: SHRINK_T PERSONAL = 0.9 exactly in every fold (P1 False)", "score", shrink_personal(0.9), check=p1)
case("N09", "P1 flip: SHRINK_T PERSONAL = 0.9 - 5e-10 (sub-grid)", "catch", shrink_personal(0.9 - 5e-10),
     want="fold_weights_off_grid", check=p1)
case("N10", "control: MIX_T TRIM1 = 0 in every fold (label trim_component_not_selected)", "score", mix_trim(0.0))
case("N11", "ON-grid MIX_T TRIM1 = 0.001 in every fold (same flip as V3-06, on grid)", "inherent", mix_trim(0.001))
case("N12", "MIX_T TRIM1 = 1e-9 exactly (threshold) in every fold", "info", mix_trim(1e-9))
case("N13", "MIX_T TRIM1 = 1.0000001e-9 (just above threshold) in every fold", "catch", mix_trim(1.0000001e-9),
     want="fold_weights_off_grid")


def wsum(eps):
    def m(r):
        w = fold(r, "0")["weights"]["CLEAN_FIT"]
        b = max(w, key=w.get)
        w[b] = w[b] + eps
    return m


case("N14", "weights sum off by 1e-12 (benign float tolerance)", "info", wsum(1e-12))
case("N15", "weights sum off by 9e-10 (inside both tolerances; not a simplex point)", "info", wsum(9e-10))
case("N16", "weight -0.0 (SHRINK_T TRIM1)", "info", setp(AN + ("meta", "folds", "0", "weights", "SHRINK_T", "TRIM1"), -0.0))
case("N17", "MIX_T at the TRIM1 vertex (0,0,1) in every fold", "inherent",
     lambda r: [fold(r, k)["weights"]["MIX_T"].update(POP=0.0, PERSONAL=0.0, TRIM1=1.0) for k in "0123"])
case("N18", "SHRINK_T TRIM1 = 1e-10 (on grid, tiny)", "catch",
     lambda r: fold(r, "0")["weights"]["SHRINK_T"].update(TRIM1=1e-10,
                                                         POP=fold(r, "0")["weights"]["SHRINK_T"]["POP"] - 1e-10),
     want="shrink_t_uses_trim")
case("N19", "bool in counts: eye_access_violations = false", "catch", setp(EXT + ("eye_access_violations",), False),
     want="eye_access_violations_not_exact_zero")
case("N20", "bool in counts: timed_out_recordings = false", "catch",
     lambda r: r["extraction"]["counts"].update(timed_out_recordings=False), want="extraction_completeness_not_rederived")
case("N21", "bool in counts: recordings_planned = true and attempted = true", "catch",
     lambda r: (r["extraction"].update(recordings_planned=True), r["extraction"]["counts"].update(attempted_recordings=True)),
     want="extraction_counts_inconsistent")
case("N22", "float in counts: attempted_recordings = 60.0", "catch",
     lambda r: r["extraction"]["counts"].update(attempted_recordings=float(r["extraction"]["recordings_planned"])),
     want="extraction_counts_inconsistent")
case("N23", "bool slot count physically_perturbed_slots = true", "catch",
     setp(AN + ("slot_accounting", "physically_perturbed_slots"), True), want="slot_accounting_malformed")
case("N24", "lookalike analysis key 'mае_equal_modality' (Cyrillic) added", "catch",
     lambda r: a(r).update({"mае_equal_modality": a(r)["mae_equal_modality"]}), want="analysis_keys_not_exact")
case("N25", "lookalike frozen key Cyrillic 'K'", "catch",
     lambda r: a(r)["frozen"].update({"К": a(r)["frozen"].pop("K")}), want="frozen_constants_differ")
case("N26", "lookalike decision key 'label\\u200b' added", "catch",
     lambda r: (restamp(r), r["E31C"]["decisions"].update({"label​": "mixture_reduces_max_regret"})),
     restamp_labels=False, want="decision_keys_not_exact")
case("N27", "fold key fullwidth zero '０'", "catch",
     lambda r: a(r)["meta"]["folds"].update({"０": a(r)["meta"]["folds"].pop("0")}), want="folds_not_four")
case("N28", "worst_condition value lookalike 'SCАLE3' (Cyrillic A)", "catch",
     lambda r: a(r)["worst_condition"].update(
         {x: v.replace("SCALE3", "SCАLE3") for x, v in a(r)["worst_condition"].items()}),
     want="worst_condition_not_rederived")
case("N28b", "worst_modality value lookalike 'ЕEG' (Cyrillic E)", "catch",
     lambda r: [a(r)["worst_modality"][e].update({x: v.replace("EEG", "ЕEG") for x, v in
                                                   a(r)["worst_modality"][e].items()}) for e in a(r)["worst_modality"]],
     want="worst_modality_not_rederived")
case("N29", "root lookalike key 'Е31C' (Cyrillic E) carrying a fabricated decision; real E31C intact", "info",
     lambda r: r.update({"Е31C": {"status": "computed", "decisions": {"label": "mixture_reduces_max_regret"}}}))
case("N30", "fixture receipt with mounted-looking root flags (trusted_provenance true, e19 parity true)", "info",
     lambda r: r.update(trusted_provenance=True, e19_key_parity={"query_key_sha256_matches": True},
                        disclosures=[], provenance={"verified": True}), check=out_fields)


def big_pop(r, n=10 ** 6):
    an = a(r)
    an["sessions"], an["queries"] = n, 5 * n
    for k in "0123":
        fold(r, k)["held_sessions"] = n // 4
    an["slot_accounting"].update(sessions=n, nominal_clips=A.K * n, valid_clips=A.K * n, physically_perturbed_slots=n,
                                 affected_coordinate_sessions=A.J * n, unavailable_on_slot_but_observed_elsewhere=0,
                                 coordinate_sessions_with_support=A.J * n,
                                 slot_row_counts={"-1": 0, "0": n, "1": 0, "2": 0, "3": 0, "4": 0})


case("N31", "coherent population of 10**6 sessions from 60 planned recordings", "catch", big_pop)
case("N32", "training_sessions = all sessions (60) while 15 are held in that fold", "info",
     lambda r: [fold(r, k).update(training_sessions=a(r)["sessions"]) for k in "0123"])
case("N33", "analysis_wall_seconds carries a dict with a fabricated label", "catch",
     setp(AN + ("analysis_wall_seconds",), {"label": "mixture_reduces_max_regret", "p": 0.001}))
case("N34", "analysis_wall_seconds = 900-deep nested list", "catch",
     raw=lambda t: t.replace('"analysis_wall_seconds": ', '"analysis_wall_seconds": ' + "[" * 900 + "]" * 900 + ', "x_": ', 1)
     if '"analysis_wall_seconds"' in t else t)
case("N35", "E31C node extra key 'decisions_final' with a different label", "info",
     lambda r: r["E31C"].update(decisions_final={"label": "mixture_reduces_max_regret"}))
case("N36", "fixture: receipt protocol hash 'ab'*64 and caller pin equal to it (FREEZE entry unchanged)", "info",
     setp(("protocol_lf_sha256",), "ab" * 32), score_kw=dict(pinned_protocol="ab" * 32), check=out_fields)
case("N37", "insufficient path with empty meta {}", "info", insuff(held=None, meta_override=lambda m: {}))
case("N38", "insufficient path with a single fold {'0': {'held_sessions': 29}}", "info",
     insuff(held=None, meta_override=lambda m: {**m, "folds": {"0": {"held_sessions": 29}}}))
case("N39", "insufficient path, folds carry garbage fields (weights 'x', selected_arm 7)", "info",
     insuff(meta_override=lambda m: {**m, "folds": {k: {**f, "weights": "x", "selected_arm": 7}
                                                    for k, f in m["folds"].items()}}))
case("N40", "insufficient path, sessions 0, folds all held 0", "info", insuff(n=0, held=(0, 0, 0, 0)))
case("N41", "deep nesting 200000 '[' in a root extra key", "catch",
     raw=lambda t: t[:-1] + ', "deep": ' + "[" * 200000 + "]" * 200000 + "}")
case("N42", "NaN token in a root extra key", "catch", raw=lambda t: t[:-1] + ', "x": NaN}')
case("N43", "-Infinity token as an MAE", "catch",
     raw=lambda t: t.replace(json.dumps(a(base)["mae_equal_modality"]["CLEAN"]["POP"]), "-Infinity", 1))
case("N44", "1e400 float literal as an MAE", "catch",
     raw=lambda t: t.replace(json.dumps(a(base)["mae_equal_modality"]["CLEAN"]["POP"]), "1e400", 1))
case("N45", "duplicate key inside decisions.predictions", "catch",
     raw=lambda t: t.replace('"P1_shrink_factor_between_0.3_and_0.9_all_folds": ',
                             '"P1_shrink_factor_between_0.3_and_0.9_all_folds": true, '
                             '"P1_shrink_factor_between_0.3_and_0.9_all_folds": ', 1))
case("N46", "UTF-8 BOM before the receipt JSON", "catch", raw=lambda t: "﻿" + t)
case("N47", "receipt is a JSON array", "catch", raw=lambda t: "[" + t + "]")
case("N48", "receipt is 'null'", "catch", raw=lambda t: "null")
case("N49", "receipt is empty", "catch", raw=lambda t: "")
case("N50", "receipt bytes not UTF-8", "catch", raw=lambda t: b"\xff\xfe" + t.encode("utf-16-le"))
case("N51", "5000-digit integer literal", "catch", raw=lambda t: t[:-1] + ', "big": ' + "9" * 5000 + "}")
case("N52", "10**4000 as valid_clips (exact int path)", "catch",
     setp(AN + ("slot_accounting", "valid_clips"), 10 ** 4000), want="slot_accounting_inconsistent")
case("N53", "10**400 as held_sessions and training_clean_cap", "catch",
     lambda r: (fold(r, "0").update(held_sessions=10 ** 400), fold(r, "1").update(training_clean_cap=10 ** 400)))


def crlf_sums(d):
    t = (d / C31.SUMS).read_text(encoding="utf-8")
    (d / C31.SUMS).write_bytes(t.replace("\n", "\r\n").encode())


case("N54", "SHA256SUMS with CRLF line endings (benign)", "score", post=crlf_sums)
case("N55", "SHA256SUMS hashes upper-case", "catch",
     post=lambda d: (d / C31.SUMS).write_text((d / C31.SUMS).read_text(encoding="utf-8").upper()
                                              .replace(C31.REPORT.upper(), C31.REPORT)
                                              .replace(C31.COVERAGE.upper(), C31.COVERAGE), encoding="utf-8"),
     want="artifact_hash_mismatch")
case("N56", "SHA256SUMS binary marker '*name'", "catch",
     post=lambda d: (d / C31.SUMS).write_text((d / C31.SUMS).read_text(encoding="utf-8").replace("  ", "  *"),
                                              encoding="utf-8"), want="bundle_listing_not_exact")
case("N57", "SHA256SUMS with './' path prefix", "catch",
     post=lambda d: (d / C31.SUMS).write_text((d / C31.SUMS).read_text(encoding="utf-8").replace("  ", "  ./"),
                                              encoding="utf-8"), want="bundle_listing_not_exact")
case("N58", "SHA256SUMS name with trailing space (strip() normalises it)", "info",
     post=lambda d: (d / C31.SUMS).write_text((d / C31.SUMS).read_text(encoding="utf-8").replace(".json\n", ".json \n"),
                                              encoding="utf-8"))
case("N59", "string MAE '0.5'", "catch", setp(AN + ("mae_equal_modality", "CLEAN", "POP"), "0.5"),
     want="mae_not_finite_nonnegative")
case("N60", "folds as a list", "catch", lambda r: a(r)["meta"].update(folds=list(a(r)["meta"]["folds"].values())),
     want="folds_not_four")
case("N61", "fold weights values as strings", "catch",
     lambda r: fold(r, "2")["weights"]["MIX_T"].update(POP="0.5"), want="fold_weights_not_simplex")
case("N62", "selected_arm = 'SELECTED'", "catch", setp(AN + ("meta", "folds", "3", "selected_arm"), "SELECTED"),
     want="selected_arm_not_in_a0")
case("N63", "frozen family order swapped", "catch",
     lambda r: a(r)["frozen"].update(family=["SHIFT", "CLEAN", "SLOT_SPIKE", "SCALE3"]), want="frozen_constants_differ")
case("N64", "frozen eps_train as 0.0025000000000000001 (same float)", "score",
     raw=lambda t: t.replace('"eps_train": 0.0025', '"eps_train": 0.0025000000000000001', 1))
case("N65", "insufficient_sessions = 'false' (string)", "catch", setp(AN + ("insufficient_sessions",), "false"),
     want="insufficient_flag_not_boolean")
case("N66", "insufficient_sessions = 0 (int)", "catch", setp(AN + ("insufficient_sessions",), 0),
     want="insufficient_flag_not_boolean")
case("N67", "E31C analysis is a list", "catch", lambda r: r["E31C"].update(analysis=[a(r)]), want="e31c_not_computed")


def null_modality(r):
    mm = a(r)["mae_modality"]
    for e in mm:
        for x in mm[e]:
            mm[e][x]["Respiration"] = None
    # what the run would emit if a modality were absent in every session (nanmean -> NaN -> null via _json_safe)


case("N68", "a whole modality absent (null) in mae_modality, as _json_safe would write NaN", "info", null_modality,
     restamp_labels=False)


def toctou():
    """Simulated concurrent writer: swap receipt bytes after verify_bundle returned (checksums verified)."""
    d = work / "T01"
    shutil.copytree(src, d)
    forged = copy.deepcopy(base)
    mix_trim(0.0)(forged)
    restamp(forged)
    orig = S31.verify_bundle

    def vb(b):
        out = orig(b)
        (Path(b) / C31.REPORT).write_text(json.dumps(forged), encoding="utf-8")
        return out
    S31.verify_bundle = vb
    try:
        return sc(d)
    finally:
        S31.verify_bundle = orig


case("T01", "simulated race: receipt swapped after checksum verification (fixture mode)", "info", direct=toctou,
     check=lambda s: {"receipt_sha256_matches_SUMS": None})
case("N69", "score(bundle_dir=None)", "catch", direct=lambda: S31.score(None))
case("N70", "score(bundle_dir=<a file>)", "catch", direct=lambda: S31.score(src / C31.REPORT, allow_fixture=True,
                                                                          expected_manifest=man))
case("N71", "MOCK mounted, provenance path is a directory", "catch", to_mounted,
     score_kw=lambda d: dict(revision=REV, provenance_path=d, allow_fixture=False))
case("N72", "MOCK mounted, provenance not UTF-8", "catch", to_mounted,
     post=lambda d: (d.parent / f"{d.name}_prov.json").write_bytes(b"\xff\xfe\xfa"), score_kw=mkw())

json.dump(results, open(R / "new_attacks_v4.json", "w"), indent=1)
from collections import Counter  # noqa: E402
print("TOTAL", len(results), dict(Counter(r["outcome"] for r in results)))
print("VERDICTS", dict(Counter(r["verdict"] for r in results)))
