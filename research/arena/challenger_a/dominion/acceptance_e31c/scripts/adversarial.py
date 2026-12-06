import copy, hashlib, json, shutil, sys
from pathlib import Path
root = Path(sys.argv[1]); S = Path(sys.argv[2]); sys.path.insert(0, str(root))
from physiotrust import campaign_e31c as C31, e31c_ambiguity as A
from physiotrust.verify import score_e31c as S31
src = S / "fx_out"
base = json.loads((src / C31.REPORT).read_text(encoding="utf-8"))
man = {"files": base["code_files"], "sha256": base["code_sha256"]}
pin = base["protocol_lf_sha256"]
def sc(d): return S31.score(d, allow_fixture=True, expected_manifest=man, pinned_protocol=pin)
s0 = sc(src); print("BASELINE", s0["status"], s0["problems"], s0["derived"].get("label"))
work = S / "adv"; work.mkdir(exist_ok=True)
n = [0]
def case(name, mutate=None, raw=None, reseal=True, post=None):
    n[0] += 1; d = work / f"c{n[0]:02d}"
    if d.exists(): raise SystemExit("fresh dir needed")
    shutil.copytree(src, d)
    if raw is not None:
        (d / C31.REPORT).write_text(raw(json.dumps(copy.deepcopy(base))), encoding="utf-8")
    elif mutate is not None:
        r = copy.deepcopy(base); mutate(r); (d / C31.REPORT).write_text(json.dumps(r), encoding="utf-8")
    if reseal: C31._seal(d)
    if post: post(d)
    s = sc(d)
    caught = s["status"] != "scored"
    print(f"{'CAUGHT ' if caught else 'PASSED!'} {name:62s} {s['status']:9s} {s['problems'][:4]}")
    return caught
a = lambda r: r["E31C"]["analysis"]
def setp(path, val):
    def m(r):
        o = r
        for k in path[:-1]: o = o[k]
        o[path[-1]] = val
    return m
AN = ["E31C", "analysis"]
case("boolean parity True", setp(AN + ["meta", "personal_parity_max_abs"], True))
case("boolean parity False", setp(AN + ["meta", "personal_parity_max_abs"], False))
case("boolean MAE", setp(AN + ["mae_equal_modality", "CLEAN", "MIX_T"], True))
case("NaN literal in MAE (raw JSON)", raw=lambda t: t.replace(json.dumps(base["E31C"]["analysis"]["mae_equal_modality"]["CLEAN"]["POP"]), "NaN", 1))
case("Infinity literal in parity", setp(AN + ["meta", "personal_parity_max_abs"], 0.0), )
case("Infinity literal (raw JSON)", raw=lambda t: t.replace('"personal_parity_max_abs": 0.0', '"personal_parity_max_abs": Infinity', 1))
case("parity null (non-finite converted by _json_safe)", setp(AN + ["meta", "personal_parity_max_abs"], None))
def lohi(r):
    c = a(r)["contrasts"]["MAXREGRET_SHRINK_T_minus_MIX_T"]; c["ci95"] = [c["ci95"][1] + 0.01, c["ci95"][0]]
case("interval lower > upper (max-regret contrast)", lohi)
def outside(r):
    c = a(r)["contrasts"]["CLEAN_SHRINK_T_minus_PERSONAL"]; m = c["mean"]; c["ci95"] = [m + 0.01, m + 0.03]; c["upper95_one_sided"] = m + 0.02
case("mean outside clean-contrast interval", outside)
def upout(r):
    c = a(r)["contrasts"]["CLEAN_MIX_T_minus_PERSONAL"]; c["upper95_one_sided"] = c["ci95"][1] + 1
case("one-sided upper outside [lo, hi]", upout)
case("missing arm in MAE", lambda r: a(r)["mae_equal_modality"]["CLEAN"].pop("SELECTED"))
case("extra arm in MAE", setp(AN + ["mae_equal_modality", "CLEAN", "EXTRA"], 1.0))
case("missing pool", lambda r: a(r)["mae_equal_modality"].pop("COORD_SPIKE"))
case("missing contrast", lambda r: a(r)["contrasts"].pop("CLEAN_FIXED_SHRINK_minus_PERSONAL"))
case("extra contrast", setp(AN + ["contrasts", "EXTRA"], {"mean": 0, "ci95": [0, 0], "upper95_one_sided": 0}))
case("missing max_regret arm", lambda r: a(r)["max_regret"].pop("POP"))
def wsum(r):
    for f in a(r)["meta"]["folds"].values(): f["weights"]["MIX_T"]["POP"] += 0.01
case("weights not summing to 1", wsum)
def wneg(r):
    w = a(r)["meta"]["folds"]["0"]["weights"]["CLEAN_FIT"]; w["POP"] -= 0.1; w["PERSONAL"] += 0.1
    if w["POP"] >= 0: w["POP"], w["PERSONAL"] = -0.1, w["PERSONAL"] + w["POP"] + 0.1 - 0.1 + 0.1 - 0.1
case("negative weight (CLEAN_FIT)", lambda r: a(r)["meta"]["folds"]["0"]["weights"].__setitem__("CLEAN_FIT", {"POP": -0.1, "PERSONAL": 1.1, "TRIM1": 0.0}))
def strim(r):
    w = a(r)["meta"]["folds"]["1"]["weights"]["SHRINK_T"]; w["TRIM1"] = 0.05; w["PERSONAL"] -= 0.05
case("SHRINK_T with TRIM1 weight (sum kept 1)", strim)
case("boolean weight", lambda r: a(r)["meta"]["folds"]["0"]["weights"].__setitem__("CLEAN_FIT", {"POP": False, "PERSONAL": True, "TRIM1": 0}))
case("extra weight key", lambda r: a(r)["meta"]["folds"]["0"]["weights"]["MIX_T"].__setitem__("X", 0.0))
case("three folds", lambda r: a(r)["meta"]["folds"].pop("3"))
case("selected_arm not in A0", setp(AN + ["meta", "folds", "0", "selected_arm"], "MIX_T"))
case("worst_condition tampered", lambda r: a(r)["worst_condition"].__setitem__("SHRINK_T", "SLOT_SPIKE" if a(r)["worst_condition"]["SHRINK_T"] != "SLOT_SPIKE" else "SHIFT"))
def fab_label(r):
    d = r["E31C"]["decisions"]; d["label"] = "mixture_reduces_max_regret" if d["label"] != "mixture_reduces_max_regret" else "tuned_shrinkage_better"
case("fabricated primary label", fab_label)
case("fabricated secondary label", lambda r: r["E31C"]["decisions"].__setitem__("label_negative_control", "clean_fit_worse" if r["E31C"]["decisions"]["label_negative_control"] != "clean_fit_worse" else "clean_fit_not_shown_worse"))
def fab_pred(r):
    p = r["E31C"]["decisions"]["predictions"]; k = "P3_shrink_worst_condition_coherent"; p[k] = not p[k]
case("fabricated prediction P3", fab_pred)
case("extra prediction key", lambda r: r["E31C"]["decisions"]["predictions"].__setitem__("P6", True))
case("frozen constant altered (sufficient path)", setp(AN + ["frozen", "margin"], 0.01))
case("frozen extra key", setp(AN + ["frozen", "extra"], 1))
def insuff(mod):
    def m(r):
        an = a(r); new = {"status": "computed", "insufficient_sessions": True, "sessions": 5, "frozen": copy.deepcopy(an["frozen"]), "meta": an["meta"]}
        mod(new); r["E31C"]["analysis"] = new; r["E31C"]["decisions"] = A.labels(new)
    return m
case("insufficient path, frozen eps_train altered", insuff(lambda x: x["frozen"].__setitem__("eps_train", 0.01)))
case("insufficient path, frozen n_boot altered", insuff(lambda x: x["frozen"].__setitem__("n_boot", 10)))
case("insufficient path, sessions = 200 (>= 30)", insuff(lambda x: x.__setitem__("sessions", 200)))
case("insufficient path, sessions missing", insuff(lambda x: x.pop("sessions")))
case("insufficient path, sessions = true (bool)", insuff(lambda x: x.__setitem__("sessions", True)))
case("insufficient path, sessions = 30.0 (float)", insuff(lambda x: x.__setitem__("sessions", 30.0)))
case("sufficient path claimed with sessions = 5", lambda r: (a(r).__setitem__("sessions", 5), a(r)["slot_accounting"].update(sessions=5, nominal_clips=25, valid_clips=min(25, a(r)["slot_accounting"]["valid_clips"]), physically_perturbed_slots=min(5, a(r)["slot_accounting"]["physically_perturbed_slots"]))))
case("slot accounting nominal_clips wrong", lambda r: a(r)["slot_accounting"].__setitem__("nominal_clips", 3))
case("slot_row_counts not summing to sessions", lambda r: a(r)["slot_accounting"]["slot_row_counts"].__setitem__("0", a(r)["slot_accounting"]["slot_row_counts"]["0"] + 7))
case("perturbed slots > valid clips", lambda r: a(r)["slot_accounting"].__setitem__("valid_clips", 0))
case("unavailable > coordinate_sessions_with_support", lambda r: a(r)["slot_accounting"].__setitem__("unavailable_on_slot_but_observed_elsewhere", 10**6))
case("participant_oracle_regret tampered", lambda r: a(r)["participant_oracle_regret"].__setitem__("MIX_T", -5.0))
case("queries tampered", lambda r: a(r).__setitem__("queries", 1))
case("degradation tampered", lambda r: a(r)["degradation"]["SHIFT"].__setitem__("MIX_T", 99.0))
case("training_max_regret tampered", lambda r: a(r)["meta"]["folds"]["0"]["training_max_regret"].__setitem__("MIX_T", -1.0))
case("mode organizer_mount without revision", setp(["mode"], "organizer_mount"))
case("job_status not completed", setp(["job_status"], "partial_stages"))
case("eye violations = 1", setp(["extraction", "eye_access_violations"], 1))
case("eye violations = false (bool)", setp(["extraction", "eye_access_violations"], False))
case("bundle hash mismatch (no reseal)", setp(["elapsed_seconds"], 1.0), reseal=False)
def extra_listing(d):
    (d / "extra.txt").write_text("x", encoding="utf-8")
    with open(d / C31.SUMS, "a", encoding="utf-8") as fh: fh.write(f"{hashlib.sha256(b'x').hexdigest()}  extra.txt\n")
case("extra file listed in SHA256SUMS", None, post=extra_listing)
case("extra unlisted file in bundle dir", None, post=lambda d: (d / "extra.txt").write_text("x", encoding="utf-8"))
case("duplicate JSON key (raw)", raw=lambda t: t.replace('"job_status": "completed"', '"job_status": "completed", "job_status": "completed"', 1))
case("contract_version changed", setp(["contract_version"], "x"))
case("protocol hash changed", setp(["protocol_lf_sha256"], "0" * 64))
case("code_files changed", lambda r: r["code_files"].__setitem__("e31c_ambiguity.py", "0" * 64))
def mr_shift(r):
    an = a(r)
    for e in an["mae_equal_modality"]: 
        for x in an["mae_equal_modality"][e]: an["mae_equal_modality"][e][x] += 0.0   # no-op control
case("no-op control (should pass)", mr_shift)
