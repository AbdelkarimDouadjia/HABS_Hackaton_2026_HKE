"""E20 conditional first-order Markov surrogates: Last-Exit-Tree (exact fast) + Whittle-BEST oracle + jump CMI."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import math
import time
from typing import Any, Sequence

import numpy as np


def transition_counts(seq: Sequence[int], n_states: int) -> tuple[list[list[int]], int, int]:
    """Return integer transition matrix R, start state u, and end state t."""
    arr = [int(x) for x in seq]
    if not arr:
        raise ValueError("Sequence must be non-empty")
    for x in arr:
        if x < 0 or x >= n_states:
            raise ValueError(f"State {x} out of range [0, {n_states - 1}]")
    R = [[0] * n_states for _ in range(n_states)]
    for a, b in zip(arr[:-1], arr[1:]):
        R[a][b] += 1
    return R, arr[0], arr[-1]


def _det_int(M: list[list[int]]) -> int:
    """Exact pure-integer determinant (closed form <= 3x3, Bareiss >= 4x4)."""
    n = len(M)
    if n == 0:
        return 1
    if n == 1:
        return M[0][0]
    if n == 2:
        return M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if n == 3:
        a0, a1, a2 = M[0]
        b0, b1, b2 = M[1]
        c0, c1, c2 = M[2]
        return a0 * (b1 * c2 - b2 * c1) - a1 * (b0 * c2 - b2 * c0) + a2 * (b0 * c1 - b1 * c0)
    a = [list(row) for row in M]
    sign = 1
    prev = 1
    for i in range(n - 1):
        if a[i][i] == 0:
            sw = next((j for j in range(i + 1, n) if a[j][i] != 0), -1)
            if sw == -1:
                return 0
            a[i], a[sw] = a[sw], a[i]
            sign = -sign
        piv = a[i][i]
        ai = a[i]
        for j in range(i + 1, n):
            aj = a[j]
            aji = aj[i]
            for k in range(i + 1, n):
                aj[k] = (aj[k] * piv - aji * ai[k]) // prev
        prev = piv
    return sign * a[n - 1][n - 1]


def _validate_euler_path(R: Sequence[Sequence[int]], u: int, t: int) -> tuple[bool, list[int], list[int], int]:
    """Validate square non-negative counts, Euler balance with virtual return t -> u, and active connectivity."""
    k = len(R)
    if k == 0 or u < 0 or u >= k or t < 0 or t >= k:
        return False, [], [], 0
    total_edges = 0
    row_sums = [0] * k
    col_sums = [0] * k
    for i in range(k):
        ri = R[i]
        if len(ri) != k:
            return False, [], [], 0
        for j in range(k):
            v = int(ri[j])
            if v < 0:
                return False, [], [], 0
            total_edges += v
            row_sums[i] += v
            col_sums[j] += v

    if total_edges == 0:
        if u == t:
            return True, [u], row_sums, 0
        return False, [], [], 0

    row_a = list(row_sums)
    col_a = list(col_sums)
    row_a[t] += 1
    col_a[u] += 1
    for i in range(k):
        if row_a[i] != col_a[i]:
            return False, [], [], 0

    act = [i for i in range(k) if row_a[i] > 0]
    if u not in act or t not in act:
        return False, [], [], 0

    seen = {u}
    queue = [u]
    while queue:
        cur = queue.pop()
        rc = R[cur]
        for nxt in act:
            if ((rc[nxt] > 0) or (cur == t and nxt == u)) and nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    if len(seen) != len(act):
        return False, [], [], 0
    return True, act, row_sums, total_edges


def exact_conditional_markov_count(R: Sequence[Sequence[int]], u: int, t: int) -> int:
    """Exact Whittle-BEST count |Omega(u -> t, R)| of distinct state sequences (pure Python arbitrary ints)."""
    ok, act, row_sums, total_edges = _validate_euler_path(R, u, t)
    if not ok:
        return 0
    if total_edges == 0:
        return 1
    m = len(act)
    if m == 1:
        return 1
    row_a = list(row_sums)
    row_a[t] += 1
    idx = {v: pos for pos, v in enumerate(act)}
    L = [[0] * m for _ in range(m)]
    for vi in act:
        ii = idx[vi]
        rvi = R[vi]
        for vj in act:
            if vi == vj:
                continue
            w = int(rvi[vj]) + (1 if (vi == t and vj == u) else 0)
            if w:
                L[ii][ii] += w
                L[ii][idx[vj]] -= w
    ru = idx[u]
    minor = [[L[r][c] for c in range(m) if c != ru] for r in range(m) if r != ru]
    T_u = _det_int(minor)
    if T_u <= 0:
        return 0
    num = T_u
    for vi in act:
        num *= math.factorial(row_a[vi] - 1)
    den = 1
    for vi in act:
        rvi = R[vi]
        for vj in act:
            c_val = int(rvi[vj])
            if c_val > 1:
                den *= math.factorial(c_val)
    return num // den


def enumerate_conditional_markov_sequences(
    R: Sequence[Sequence[int]],
    u: int,
    t: int,
    *,
    max_seqs: int = 20000,
) -> list[tuple[int, ...]]:
    """Brute-force DFS enumerator over Omega(u -> t, R) for exact oracle testing on small graphs."""
    k = len(R)
    ok, _, _, total = _validate_euler_path(R, u, t)
    if not ok:
        return []
    rem = [[int(v) for v in row] for row in R]
    out: list[tuple[int, ...]] = []

    def dfs(cur: int, left: int, path: list[int]) -> None:
        if len(out) >= max_seqs:
            return
        if left == 0:
            if cur == t:
                out.append(tuple(path))
            return
        rc = rem[cur]
        for nxt in range(k):
            if rc[nxt] > 0:
                rc[nxt] -= 1
                path.append(nxt)
                dfs(nxt, left - 1, path)
                path.pop()
                rc[nxt] += 1

    dfs(u, total, [u])
    out.sort()
    return out


def _rand_int_lt(upper: int, rng: np.random.Generator) -> int:
    """Exact uniform integer in [0, upper) without 64-bit / float overflow."""
    if upper <= 1:
        return 0
    if upper < (1 << 50):
        return int(rng.integers(0, upper))
    nbits = upper.bit_length()
    while True:
        acc = 0
        left = nbits
        while left > 0:
            take = min(30, left)
            acc = (acc << take) | int(rng.integers(0, 1 << take))
            left -= take
        if acc < upper:
            return acc


def _step_weight_fast(
    rem: list[list[int]],
    cur: int,
    nxt: int,
    t: int,
    row_sums: list[int],
    rem_after: int,
) -> int:
    cnt = rem[cur][nxt]
    if cnt <= 0:
        return 0
    if rem_after == 0:
        return cnt if nxt == t else 0
    k = len(rem)
    act = [i for i in range(k) if (row_sums[i] - (1 if i == cur else 0) + (1 if i == t else 0)) > 0]
    if nxt not in act or t not in act:
        return 0
    if len(act) == 1:
        return cnt
    sub = [i for i in act if i != nxt]
    pos_map = {v: p for p, v in enumerate(sub)}
    mm = len(sub)
    M = [[0] * mm for _ in range(mm)]
    for ii, vi in enumerate(sub):
        rvi = rem[vi]
        diag = 0
        for vj in act:
            if vj == vi:
                continue
            w = rvi[vj] - (1 if (vi == cur and vj == nxt) else 0) + (1 if (vi == t and vj == nxt) else 0)
            if w > 0:
                diag += w
                if vj != nxt:
                    M[ii][pos_map[vj]] = -w
        M[ii][ii] = diag
    dv = _det_int(M)
    return cnt * dv if dv > 0 else 0


def sample_whittle_best(R: Sequence[Sequence[int]], u: int, t: int, rng: np.random.Generator) -> tuple[int, ...]:
    """Sequential exact Whittle-BEST oracle sampler over Omega(u -> t, R)."""
    k = len(R)
    ok, _, row_sums_orig, total = _validate_euler_path(R, u, t)
    if not ok:
        raise ValueError("No valid sequence exists in Omega(u -> t, R)")
    if total == 0:
        return (int(u),)
    rem = [[int(v) for v in row] for row in R]
    row_sums = list(row_sums_orig)
    path = [int(u)]
    cur = int(u)
    rem_left = total
    for _ in range(total):
        rem_left -= 1
        rc = rem[cur]
        pos_nxts = [nxt for nxt in range(k) if rc[nxt] > 0]
        if len(pos_nxts) == 1:
            chosen = pos_nxts[0]
        else:
            cands: list[int] = []
            weights: list[int] = []
            for nxt in pos_nxts:
                w = _step_weight_fast(rem, cur, nxt, t, row_sums, rem_left)
                if w > 0:
                    cands.append(nxt)
                    weights.append(w)
            if len(cands) == 1:
                chosen = cands[0]
            else:
                acc = _rand_int_lt(sum(weights), rng)
                cum = 0
                chosen = cands[-1]
                for cv, wv in zip(cands, weights):
                    cum += wv
                    if acc < cum:
                        chosen = cv
                        break
        rem[cur][chosen] -= 1
        row_sums[cur] -= 1
        cur = chosen
        path.append(cur)
    return tuple(path)


# =========================================================================
# Owner's Exact Last-Exit-Tree Conditional Sampler (Section 6)
# =========================================================================
@dataclass(frozen=True)
class PreparedLastExitTrees:
    """Precomputed exact integer Last-Exit-Tree data structure for fixed (R, u, t)."""
    u: int
    t: int
    total_edges: int
    active_states: tuple[int, ...]
    nonterminals: tuple[int, ...]
    # For each admissible arborescence: (tree_parents_dict_tuple, cum_weight)
    trees: tuple[tuple[int, ...], ...]
    cum_weights: tuple[int, ...]
    total_weight: int
    base_outgoing: dict[int, tuple[int, ...]]


def prepare_last_exit_trees(R: Sequence[Sequence[int]], u: int, t: int) -> PreparedLastExitTrees:
    """Enumerate admissible rooted last-exit trees reaching terminal state `t` with exact integer weights.

    Handles open trails (u != t), closed trails (u == t), self-transitions, unused states, singleton sequences,
    degenerate/invalid matrices, and repeated edges. Never uses floating-point probabilities.
    """
    ok, act, row_sums, total_edges = _validate_euler_path(R, u, t)
    if not ok:
        raise ValueError("Invalid or infeasible conditional Markov transition specification (R, u, t)")
    act_tup = tuple(act)
    nonterms = tuple(v for v in act if v != t)
    base_out: dict[int, tuple[int, ...]] = {}
    for v in act:
        edges: list[int] = []
        rv = R[v]
        for nxt in range(len(R)):
            cnt = int(rv[nxt])
            if cnt > 0:
                edges.extend([nxt] * cnt)
        base_out[v] = tuple(edges)

    if total_edges == 0 or not nonterms:
        # Singleton sequence or single active state with self-loops only
        return PreparedLastExitTrees(
            u=int(u), t=int(t), total_edges=int(total_edges), active_states=act_tup,
            nonterminals=nonterms, trees=(tuple(),), cum_weights=(1,), total_weight=1, base_outgoing=base_out,
        )

    # Candidate outgoing parents for each nonterminal v != t (exclude self-loops as last-exit parent)
    cand_parents: list[list[tuple[int, int]]] = []
    for v in nonterms:
        rv = R[v]
        opts = [(nxt, int(rv[nxt])) for nxt in act if nxt != v and int(rv[nxt]) > 0]
        if not opts:
            raise ValueError(f"Nonterminal state {v} cannot reach terminal state {t}")
        cand_parents.append(opts)

    nt_idx = {v: i for i, v in enumerate(nonterms)}
    m_nt = len(nonterms)
    trees: list[tuple[int, ...]] = []
    cum_weights: list[int] = []
    running = 0

    def _reaches_t(parents: list[int]) -> bool:
        state = [0] * m_nt  # 0=unvisited, 1=visiting, 2=reaches t
        for start in range(m_nt):
            if state[start] == 2:
                continue
            cur = start
            trail = []
            while True:
                if state[cur] == 2:
                    for node in trail:
                        state[node] = 2
                    break
                if state[cur] == 1:
                    return False  # cycle not reaching t
                state[cur] = 1
                trail.append(cur)
                p = parents[cur]
                if p == t:
                    for node in trail:
                        state[node] = 2
                    break
                cur = nt_idx[p]
        return True

    chosen_parents = [0] * m_nt

    def _dfs(pos: int, weight: int) -> None:
        nonlocal running
        if pos == m_nt:
            if _reaches_t(chosen_parents):
                trees.append(tuple(chosen_parents))
                running += weight
                cum_weights.append(running)
            return
        for nxt, mult in cand_parents[pos]:
            chosen_parents[pos] = nxt
            _dfs(pos + 1, weight * mult)

    _dfs(0, 1)
    if not trees:
        raise ValueError("No rooted last-exit arborescence reaches terminal state t")

    return PreparedLastExitTrees(
        u=int(u),
        t=int(t),
        total_edges=int(total_edges),
        active_states=act_tup,
        nonterminals=nonterms,
        trees=tuple(trees),
        cum_weights=tuple(cum_weights),
        total_weight=running,
        base_outgoing=base_out,
    )


def sample_last_exit_tree(prepared: PreparedLastExitTrees, rng: np.random.Generator) -> tuple[int, ...]:
    """Sample one exact uniformly random conditional sequence using precomputed integer Last-Exit-Trees."""
    if prepared.total_edges == 0:
        return (prepared.u,)

    # 1. Select arborescence with exact integer weights
    if len(prepared.trees) == 1:
        tree = prepared.trees[0]
    else:
        acc = _rand_int_lt(prepared.total_weight, rng)
        # Binary or linear search (small count <= 27 for 4 states)
        lo, hi = 0, len(prepared.cum_weights) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if acc < prepared.cum_weights[mid]:
                hi = mid
            else:
                lo = mid + 1
        tree = prepared.trees[lo]

    # 2. Construct outgoing edge queues
    queues: dict[int, list[int]] = {}
    for v, parent in zip(prepared.nonterminals, tree):
        edges = list(prepared.base_outgoing[v])
        # Remove exactly one copy of reserved final edge (v -> parent)
        edges.remove(parent)
        if len(edges) > 1:
            perm = rng.permutation(len(edges))
            edges = [edges[i] for i in perm]
        edges.append(parent)
        queues[v] = edges

    t_edges = list(prepared.base_outgoing[prepared.t])
    if len(t_edges) > 1:
        perm = rng.permutation(len(t_edges))
        t_edges = [t_edges[i] for i in perm]
    queues[prepared.t] = t_edges

    # 3. Traverse from u consuming outgoing edges
    ptr = {v: 0 for v in prepared.active_states}
    path = [prepared.u]
    cur = prepared.u
    for _ in range(prepared.total_edges):
        p = ptr[cur]
        nxt = queues[cur][p]
        ptr[cur] = p + 1
        cur = nxt
        path.append(cur)

    # Assert endpoint consistency & full consumption of every transition
    if cur != prepared.t or any(ptr[v] != len(queues[v]) for v in prepared.active_states):
        raise RuntimeError("Last-exit-tree traversal failed Euler conservation check")
    return tuple(path)


def sample_conditional_markov_sequence(
    R: Sequence[Sequence[int]],
    u: int,
    t: int,
    rng: np.random.Generator | None = None,
    *,
    method: str = "last_exit_tree",
    prepared: PreparedLastExitTrees | None = None,
) -> tuple[int, ...]:
    """Uniform exact sampler over Omega(u -> t, R) preferring Last-Exit-Tree (<= 6 states) with Whittle-BEST fallback."""
    if rng is None:
        rng = np.random.default_rng()
    if method == "whittle_best":
        return sample_whittle_best(R, u, t, rng)
    if prepared is not None:
        return sample_last_exit_tree(prepared, rng)
    ok, act, _, _ = _validate_euler_path(R, u, t)
    if not ok:
        raise ValueError("Invalid or infeasible conditional Markov specification")
    if len(act) <= 6:
        prep = prepare_last_exit_trees(R, u, t)
        return sample_last_exit_tree(prep, rng)
    return sample_whittle_best(R, u, t, rng)


# =========================================================================
# Temporal Syntax Features (von Wegner jump CMI + finite rank test)
# =========================================================================
def collapse_to_jump_sequence(seq: Sequence[int]) -> tuple[list[int], list[int]]:
    """Collapse contiguous identical states into (jump_states, dwell_lengths)."""
    arr = [int(x) for x in seq]
    if not arr:
        return [], []
    jumps = [arr[0]]
    dwells = [1]
    for s in arr[1:]:
        if s == jumps[-1]:
            dwells[-1] += 1
        else:
            jumps.append(s)
            dwells.append(1)
    return jumps, dwells


def compute_cmi_second_order(seq: Sequence[int], n_states: int) -> dict[str, float]:
    """Plug-in conditional mutual information I(S_{t+1}; S_{t-1} | S_t) in bits (+ Miller-Madow comparator)."""
    arr = np.asarray(seq, dtype=int)
    if arr.ndim != 1 or arr.size < 3:
        return {"cmi_bits": 0.0, "cmi_miller_madow_bits": 0.0, "h1_bits": 0.0, "h2_bits": 0.0, "n_triples": 0}
    c1 = np.zeros((n_states, n_states), dtype=float)
    c2 = np.zeros((n_states, n_states, n_states), dtype=float)
    for t in range(1, arr.size - 1):
        c1[int(arr[t]), int(arr[t + 1])] += 1.0
        c2[int(arr[t - 1]), int(arr[t]), int(arr[t + 1])] += 1.0

    tot = float(arr.size - 2)
    h1, mm1, h2, mm2 = 0.0, 0.0, 0.0, 0.0
    for s in range(n_states):
        rs = float(np.sum(c1[s]))
        if rs > 0.0:
            nz = c1[s] > 0.0
            p = c1[s][nz] / rs
            h1 -= (rs / tot) * float(np.sum(p * np.log2(p)))
            ke = int(np.sum(nz))
            if ke > 1:
                mm1 += (rs / tot) * ((ke - 1) / (2.0 * rs * math.log(2.0)))
    for sp in range(n_states):
        for s in range(n_states):
            rs = float(np.sum(c2[sp, s]))
            if rs > 0.0:
                nz = c2[sp, s] > 0.0
                p = c2[sp, s][nz] / rs
                h2 -= (rs / tot) * float(np.sum(p * np.log2(p)))
                ke = int(np.sum(nz))
                if ke > 1:
                    mm2 += (rs / tot) * ((ke - 1) / (2.0 * rs * math.log(2.0)))
    return {
        "cmi_bits": float(max(0.0, h1 - h2)),
        "cmi_miller_madow_bits": float((h1 + mm1) - (h2 + mm2)),
        "h1_bits": float(h1),
        "h2_bits": float(h2),
        "n_triples": int(arr.size - 2),
    }


def _aggregate_segment_cmi(segments_jumps: Sequence[Sequence[int]], n_states: int) -> float:
    c1 = np.zeros((n_states, n_states), dtype=float)
    c2 = np.zeros((n_states, n_states, n_states), dtype=float)
    tot = 0.0
    for jseq in segments_jumps:
        if len(jseq) < 3:
            continue
        for t in range(1, len(jseq) - 1):
            c1[jseq[t], jseq[t + 1]] += 1.0
            c2[jseq[t - 1], jseq[t], jseq[t + 1]] += 1.0
            tot += 1.0
    if tot <= 0.0:
        return 0.0
    h1, h2 = 0.0, 0.0
    for s in range(n_states):
        rs = float(np.sum(c1[s]))
        if rs > 0.0:
            nz = c1[s] > 0.0
            p = c1[s][nz] / rs
            h1 -= (rs / tot) * float(np.sum(p * np.log2(p)))
    for sp in range(n_states):
        for s in range(n_states):
            rs = float(np.sum(c2[sp, s]))
            if rs > 0.0:
                nz = c2[sp, s] > 0.0
                p = c2[sp, s][nz] / rs
                h2 -= (rs / tot) * float(np.sum(p * np.log2(p)))
    return float(max(0.0, h1 - h2))


def whittle_standardized_jump_cmi(
    segments: Sequence[Sequence[int]],
    *,
    n_states: int = 4,
    n_surrogates: int = 39,
    min_triples: int = 1,
    seed: int = 20261203,
    sampler: str = "last_exit_tree",
) -> dict[str, Any]:
    """Primary E20 feature: exact conditional-Markov standardized jump CMI across non-bridged segments.

    Handles zero surrogate variance (degenerate_null=True -> z_score=0.0) and insufficient triples safely.
    """
    rng = np.random.default_rng(seed)
    jump_segs = [collapse_to_jump_sequence(seg)[0] for seg in segments]
    valid_segs = [js for js in jump_segs if len(js) >= 3]
    total_triples = sum(len(js) - 2 for js in valid_segs)
    if not valid_segs or total_triples < min_triples:
        return {
            "feature_name": "whittle_standardized_jump_cmi",
            "standardization_policy": "symmetric_leave_one_out_pool_B_plus_1",
            "valid": False,
            "degenerate_null": True,
            "n_segments": int(len(segments)),
            "total_jump_triples": int(total_triples),
            "obs_jump_cmi_bits": 0.0,
            "surr_mean_bits": 0.0,
            "surr_std_bits": 0.0,
            "excess_jump_cmi_bits": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "p_value_resolution": 1.0 / float(n_surrogates + 1),
            "one_surrogate_jump_cmi_bits": 0.0,
            "one_surrogate_excess_bits": 0.0,
            "one_surrogate_z_score": 0.0,
            "one_surrogate_p_value": 1.0,
        }

    obs_cmi = _aggregate_segment_cmi(valid_segs, n_states)
    seg_preps: list[tuple[list[list[int]], int, int, PreparedLastExitTrees | None]] = []
    for js in valid_segs:
        R, u, t = transition_counts(js, n_states)
        ok, act, _, _ = _validate_euler_path(R, u, t)
        prep = prepare_last_exit_trees(R, u, t) if (ok and sampler == "last_exit_tree" and len(act) <= 6) else None
        seg_preps.append((R, u, t, prep))

    surr_vals = np.empty(n_surrogates, dtype=float)
    for b in range(n_surrogates):
        s_segs = [
            sample_conditional_markov_sequence(R, u, t, rng, method=sampler, prepared=prep)
            for R, u, t, prep in seg_preps
        ]
        surr_vals[b] = _aggregate_segment_cmi(s_segs, n_states)

    # Exact symmetric leave-one-out standardization over the (B + 1) exchangeable pool {obs, surr_0, ..., surr_{B-1}}
    s_mean = float(np.mean(surr_vals))
    s_std = float(np.std(surr_vals, ddof=1)) if n_surrogates > 1 else 0.0
    degenerate = s_std < 1e-8  # Never manufacture extreme z-scores from near-zero Monte Carlo variance
    excess = obs_cmi - s_mean
    z = 0.0 if degenerate else float(excess / s_std)

    surr_one = float(surr_vals[0])
    ref_for_surr = np.concatenate(([obs_cmi], surr_vals[1:])) if n_surrogates > 1 else np.array([obs_cmi], dtype=float)
    r_mean = float(np.mean(ref_for_surr))
    r_std = float(np.std(ref_for_surr, ddof=1)) if len(ref_for_surr) > 1 else 0.0
    surr_excess = surr_one - r_mean
    z_surr_ctrl = 0.0 if r_std < 1e-8 else float(surr_excess / r_std)
    surr_count_ge = int(np.sum(ref_for_surr >= surr_one - 1e-12))
    surr_p_val = float((1 + surr_count_ge) / (n_surrogates + 1))

    count_ge = int(np.sum(surr_vals >= obs_cmi - 1e-12))
    return {
        "feature_name": "whittle_standardized_jump_cmi",
        "standardization_policy": "symmetric_leave_one_out_pool_B_plus_1",
        "valid": True,
        "degenerate_null": bool(degenerate),
        "n_segments": int(len(valid_segs)),
        "total_jump_triples": int(total_triples),
        "obs_jump_cmi_bits": float(obs_cmi),
        "surr_mean_bits": s_mean,
        "surr_std_bits": s_std,
        "excess_jump_cmi_bits": float(excess),
        "z_score": float(z),
        "p_value": float((1 + count_ge) / (n_surrogates + 1)),
        "p_value_resolution": 1.0 / float(n_surrogates + 1),
        "one_surrogate_jump_cmi_bits": surr_one,
        "one_surrogate_excess_bits": float(surr_excess),
        "one_surrogate_z_score": float(z_surr_ctrl),
        "one_surrogate_p_value": surr_p_val,
    }


# =========================================================================
# Exact Verification & Benchmark vs Whittle-BEST Oracle (Section 6)
# =========================================================================
def exact_last_exit_tree_distribution(R: Sequence[Sequence[int]], u: int, t: int) -> dict[tuple[int, ...], Fraction]:
    """Compute exact analytical rational sampling probability of every sequence under Last-Exit-Tree construction."""
    prep = prepare_last_exit_trees(R, u, t)
    if prep.total_edges == 0:
        return {(u,): Fraction(1, 1)}

    import itertools
    dist: Counter[tuple[int, ...]] = Counter()
    probs: dict[tuple[int, ...], Fraction] = {}
    tot_w = Fraction(prep.total_weight, 1)

    for tree, cum_prev, cum_curr in zip(
        prep.trees, (0, *prep.cum_weights[:-1]), prep.cum_weights
    ):
        tree_prob = Fraction(cum_curr - cum_prev, 1) / tot_w
        nonterm_choices: list[list[tuple[int, ...]]] = []
        for v, parent in zip(prep.nonterminals, tree):
            rem_edges = list(prep.base_outgoing[v])
            rem_edges.remove(parent)
            perms = list(set(itertools.permutations(rem_edges))) if rem_edges else [()]
            # Preserve exact multiplicity probability via Counter of full permutations
            nonterm_choices.append([(*p, parent) for p in itertools.permutations(rem_edges)] if rem_edges else [(parent,)])
        term_edges = list(prep.base_outgoing[prep.t])
        term_perms = list(itertools.permutations(term_edges)) if term_edges else [()]

        n_comb = math.prod(len(c) for c in nonterm_choices) * len(term_perms)
        w_per_perm = tree_prob / Fraction(n_comb, 1)
        for combo in itertools.product(*nonterm_choices, term_perms):
            q_map = {v: seq_v for v, seq_v in zip(prep.nonterminals, combo[:-1])}
            q_map[prep.t] = combo[-1]
            ptr = {v: 0 for v in prep.active_states}
            path = [u]
            cur = u
            for _ in range(prep.total_edges):
                p = ptr[cur]
                nxt = q_map[cur][p]
                ptr[cur] = p + 1
                cur = nxt
                path.append(cur)
            tpath = tuple(path)
            probs[tpath] = probs.get(tpath, Fraction(0, 1)) + w_per_perm
    return probs


def verify_last_exit_tree_exactness_and_benchmark(seed: int = 20261203) -> dict[str, Any]:
    """Verify exact rational probabilities on 5 fixtures + 120 random small graphs, and benchmark 100 x 250 x 39 CPU speed."""
    rng = np.random.default_rng(seed)
    deterministic_fixtures = [
        ("owner_6_seq_ABC", [0, 1, 0, 1, 0, 1, 2, 0, 2], 3),
        ("closed_trail_u_eq_t", [0, 1, 2, 0, 2, 1, 0], 3),
        ("self_loops_mixed", [0, 0, 1, 1, 0, 1, 0], 2),
        ("unused_state_present", [0, 2, 0, 3, 2, 3], 4),
        ("singleton_sequence", [1], 4),
    ]
    fixture_results = []
    for name, seq, n_st in deterministic_fixtures:
        R, u, t = transition_counts(seq, n_st)
        enum = enumerate_conditional_markov_sequences(R, u, t)
        w_cnt = exact_conditional_markov_count(R, u, t)
        rdist = exact_last_exit_tree_distribution(R, u, t)
        target_p = Fraction(1, w_cnt)
        exact_ok = (len(enum) == w_cnt == len(rdist)) and all(p == target_p for p in rdist.values())
        fixture_results.append({"name": name, "count": w_cnt, "uniform_prob_ok": exact_ok})

    # 120 random small asymmetric configurations (total_edges <= 7 so permutation enumeration stays instant!)
    rand_mismatches = 0
    for trial in range(120):
        k = int(rng.choice([2, 3, 4]))
        n = int(rng.integers(3, 8))
        rseq = [int(rng.integers(0, k)) for _ in range(n)]
        Rr, ur, tr = transition_counts(rseq, k)
        w_cnt = exact_conditional_markov_count(Rr, ur, tr)
        rdist = exact_last_exit_tree_distribution(Rr, ur, tr)
        tp = Fraction(1, w_cnt)
        if len(rdist) != w_cnt or not all(p == tp for p in rdist.values()):
            rand_mismatches += 1

    # Edge / invalid matrix rejections
    invalid_rejected = all([
        exact_conditional_markov_count([[0, 2], [0, 0]], 0, 1) == 0,
        exact_conditional_markov_count([[1, 0, 0], [0, 1, 1], [0, 1, 0]], 0, 1) == 0,
        exact_conditional_markov_count([[0, -1], [0, 0]], 0, 1) == 0,
    ])

    # Benchmark: 100 chains, 250 states per chain, 39 surrogates per chain (3,900 sequences)
    P = np.array([[0, 0.5, 0.3, 0.2], [0.2, 0, 0.5, 0.3], [0.3, 0.2, 0, 0.5], [0.5, 0.3, 0.2, 0]], dtype=float)
    chains = []
    for _ in range(100):
        s = [int(rng.integers(0, 4))]
        for _ in range(249):
            s.append(int(rng.choice(4, p=P[s[-1]])))
        chains.append(transition_counts(s, 4))

    t0 = time.perf_counter()
    preps = [prepare_last_exit_trees(R, u, t) for R, u, t in chains]
    prep_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    for prep in preps:
        for _ in range(39):
            out_s = sample_last_exit_tree(prep, rng)
            assert len(out_s) == 250
    samp_s = time.perf_counter() - t1

    # Compare speed on 10 chains x 39 against Whittle-BEST sequential sampler
    t2 = time.perf_counter()
    for R, u, t in chains[:10]:
        for _ in range(39):
            out_w = sample_whittle_best(R, u, t, rng)
            assert len(out_w) == 250
    whittle_10_s = time.perf_counter() - t2
    whittle_est_100_s = whittle_10_s * 10.0

    throughput = 3900.0 / max(samp_s, 1e-9)
    return {
        "claim_label": "Exact rational + CPU synthetic benchmark",
        "deterministic_fixtures_5_passed": all(f["uniform_prob_ok"] for f in fixture_results),
        "deterministic_fixtures": fixture_results,
        "random_120_mismatches": rand_mismatches,
        "invalid_degenerate_rejected": invalid_rejected,
        "benchmark_100_chains_250_states_39_surrogates": {
            "total_sequences": 3900,
            "prepare_seconds": round(prep_s, 4),
            "last_exit_tree_sampling_seconds": round(samp_s, 4),
            "throughput_seqs_per_sec": round(throughput, 1),
            "extrapolated_734994_seqs_seconds": round(734994.0 / throughput, 1),
            "whittle_best_est_100_chains_seconds": round(whittle_est_100_s, 3),
            "speedup_factor_over_whittle_best": round(whittle_est_100_s / max(prep_s + samp_s, 1e-6), 2),
        },
    }
