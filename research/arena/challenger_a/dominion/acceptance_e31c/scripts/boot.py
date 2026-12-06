import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np
from physiotrust import e31c_ambiguity as A

rng = np.random.default_rng(5)
n = 60
# per-session scores designed so SHRINK_T's worst condition is near-tied between SHIFT and SLOT_SPIKE
base = {"CLEAN": 1.0, "SLOT_SPIKE": 1.02, "SHIFT": 1.05, "SCALE3": 1.04, "COORD_SPIKE": 1.01}
arm_off = {"POP": {"CLEAN": .03, "SLOT_SPIKE": 0, "SHIFT": -.04, "SCALE3": -.03, "COORD_SPIKE": 0},
           "PERSONAL": {"CLEAN": 0, "SLOT_SPIKE": .02, "SHIFT": .10, "SCALE3": .12, "COORD_SPIKE": .02},
           "FIXED_SHRINK": {"CLEAN": .004, "SLOT_SPIKE": .01, "SHIFT": .02, "SCALE3": .02, "COORD_SPIKE": .01},
           "TRIM1": {"CLEAN": .003, "SLOT_SPIKE": .005, "SHIFT": .10, "SCALE3": .13, "COORD_SPIKE": .005},
           "SHRINK_T": {"CLEAN": .002, "SLOT_SPIKE": .03, "SHIFT": .03, "SCALE3": .025, "COORD_SPIKE": .01},
           "MIX_T": {"CLEAN": .002, "SLOT_SPIKE": .02, "SHIFT": .03, "SCALE3": .025, "COORD_SPIKE": .01},
           "CLEAN_FIT": {"CLEAN": 0, "SLOT_SPIKE": .02, "SHIFT": .10, "SCALE3": .12, "COORD_SPIKE": .02},
           "SELECTED": {"CLEAN": .004, "SLOT_SPIKE": .01, "SHIFT": .02, "SCALE3": .02, "COORD_SPIKE": .01}}
recs = []
for i in range(n):
    u = rng.normal(0, 0.05); score = {}
    for a in A.ARMS:
        for e, vs in A.POOLED.items():
            for p in vs:
                score[(a, p)] = base[e] + arm_off[a][e] + u + rng.normal(0, 0.05)
    mods = {k: {m: v for m in A.MOD_IDX} for k, v in score.items()}
    recs.append({"score": score, "mods": mods, "slot": A.slot_accounting(rng.normal(size=(5, A.J))), "n_queries": 10})
fw = {"SHRINK_T": {"POP": .4, "PERSONAL": .6, "TRIM1": 0.0}, "MIX_T": {"POP": .4, "PERSONAL": .5, "TRIM1": .1},
      "CLEAN_FIT": {"POP": 0, "PERSONAL": 1, "TRIM1": 0}}
meta = {"folds": {f: {"weights": fw} for f in range(4)}, "personal_parity_max_abs": 0.0, "query_key_sha256": "x"}
out = A.evaluate(recs, meta)

# independent re-implementation of the bootstrap with the same RNG stream
S = {(a, e): np.array([np.mean([r["score"][(a, p)] for p in A.POOLED[e]]) for r in recs]) for a in A.ARMS for e in A.POOLED}
g = np.random.default_rng(A.SEED_BOOT); d, worst, refarm, clean = [], [], [], []
for _ in range(A.N_BOOT):
    i = g.integers(0, n, n)
    m = {k: v[i].mean() for k, v in S.items()}
    ref = {e: min(m[(a, e)] for a in A.A0) for e in A.FAMILY}
    refarm.append(tuple(min(A.A0, key=lambda a: m[(a, e)]) for e in A.FAMILY))
    mr = {a: max(m[(a, e)] - ref[e] for e in A.FAMILY) for a in A.ARMS}
    worst.append(max(A.FAMILY, key=lambda e: m[("SHRINK_T", e)] - ref[e]))
    d.append(mr["SHRINK_T"] - mr["MIX_T"])
    clean.append(m[("MIX_T", "CLEAN")] - m[("PERSONAL", "CLEAN")])
c = out["contrasts"]["MAXREGRET_SHRINK_T_minus_MIX_T"]
print("delta point", c["mean"], "ci", c["ci95"], "indep ci", [float(np.quantile(d, .025)), float(np.quantile(d, .975))])
print("clean_mix up95", out["contrasts"]["CLEAN_MIX_T_minus_PERSONAL"]["upper95_one_sided"], "indep", float(np.quantile(clean, .95)))
from collections import Counter
print("SHRINK_T worst condition across draws", Counter(worst))
print("A0 reference arm per FAMILY condition across draws (distinct tuples)", len(set(refarm)), Counter(refarm).most_common(3))
print("resample unit: index over records (sessions) of length n =", n, "; not over queries")
print("point worst", out["worst_condition"]["SHRINK_T"], "labels", A.labels(out)["label"])
