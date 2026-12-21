"""Evaluation slates and global potentials for F7-AnaCross (copied unchanged from pipeline/orth_diffcross_v3/slates.py,
branch s1b-diffcross-v3: low-diameter expander slates, the exact least-squares potential, the Bradley-Terry diagnostic).


v2 (`pipeline/orth_diffcross_v2/slates.py`, branch s1b-diffcross-v2) scored a same-formula set of N candidates with
overlapping windows of 8 along a greedy Tanimoto nearest-neighbour path plus a few medoid bridge slates. The candidate
co-occurrence graph of that design is nearly a chain: its diameter grows like N / 4 (about 22 at N = 100) and the
least-squares system is poorly conditioned, which is where v2's standalone signal decayed for N > 80.

v3 keeps the local windows and adds global rounds:

  `structure_slates_expander(T, size=8, stride=4, n_global_rounds=2)`
      1. `path = nn_path(T)` (greedy Tanimoto nearest-neighbour path from the medoid, deterministic);
      2. local windows of `size` with `stride` along the path (every close regioisomer meets its neighbours head to
         head), about N / 4 slates;
      3. `n_global_rounds` partitions of the path positions into ceil(N / size) slates of nearly equal size: round r
         orders the positions t -> (a_r * t + o_r) mod N (a_r coprime with N, so this is a permutation) and cuts the
         order into consecutive chunks. Round 1 is the strided transpose (a_1 = the smallest stride >= ceil(N / size)
         coprime with N, o_1 = 0), so every round-1 slate spans the whole path. Round 2 is a shifted coprime stride:
         for N <= `SEARCH_MAX_N` the first (a_2, o_2) in a fixed scan order that gives co-occurrence diameter <= 2
         (else the one with the fewest pairs at distance > 2); for larger N the golden-ratio stride.
      About N / 4 + 2 N / 8 = N / 2 slates. The structure depends on N only (positions along the path), so it is cached
      per N; the candidates enter only through the path. No label and no model score is used.

  `ls_potential`      exact global least-squares potential (v2, unchanged): min over phi, c of
                      sum_m sum_{i in S_m} (z_{m,i} - phi_i - c_m)^2 with sum_i phi = 0. A score z_{m,i} = f(i) + c_m is
                      recovered exactly (f minus its mean), so a candidate-only score gives identical potentials for
                      every query spectrum and the twin swap T = 0 exactly.
  `bt_potential`      Plackett-Luce / Bradley-Terry ML potential (secondary diagnostic, v2 unchanged).
  `graph_diagnostics` co-occurrence diameter and the Fiedler value lambda_2 of the least-squares normal matrix
                      L = sum_m (I_{S_m} - 1 1^T / |S_m|).

`structure_slates` (the v2 design) is kept for the comparison tests.
"""
from __future__ import annotations

import functools
import math
from typing import Any, Sequence

import numpy as np

EVAL_SLATE = 8
EVAL_STRIDE = 4
N_GLOBAL_ROUNDS = 2
BRIDGE_BLOCK = 8
BRIDGE_STRIDE = 6
MIN_OVERLAP = 2
SEARCH_MAX_N = 160
GOLDEN = 0.6180339887498949


# ----------------------------------------------------------------------------- path and windows (v2)


def nn_path(T: np.ndarray) -> np.ndarray:
    """Greedy nearest-neighbour path through all nodes, starting at the medoid (max mean Tanimoto, lowest index on
    ties); each step goes to the unvisited node most similar to the current one (lowest index on ties)."""
    n = len(T)
    if n == 0:
        return np.zeros(0, np.int64)
    Tm = np.asarray(T, dtype=np.float64)
    mean = (Tm.sum(1) - np.diag(Tm)) / max(1, n - 1)
    cur = int(np.flatnonzero(mean == mean.max())[0])
    visited = np.zeros(n, bool)
    path = [cur]
    visited[cur] = True
    for _ in range(n - 1):
        row = np.where(visited, -np.inf, Tm[cur])
        cur = int(np.flatnonzero(row == row.max())[0])
        path.append(cur)
        visited[cur] = True
    return np.asarray(path, np.int64)


def _windows(n: int, size: int, stride: int) -> list[tuple[int, int]]:
    if n <= size:
        return [(0, n)]
    starts = list(range(0, n - size, stride)) + [n - size]
    return [(s, s + size) for s in starts]


# ----------------------------------------------------------------------------- v3 expander slates


def _coprime_at_least(a: int, n: int) -> int:
    a = max(1, int(a))
    while math.gcd(a, n) != 1:
        a += 1
    return a


def _chunks(order: np.ndarray, size: int) -> list[np.ndarray]:
    n = len(order)
    m = math.ceil(n / size)
    b = np.linspace(0, n, m + 1).round().astype(np.int64)
    return [order[b[i]:b[i + 1]] for i in range(m)]


def _round_slates(n: int, a: int, o: int, size: int) -> list[np.ndarray]:
    order = (int(a) * np.arange(n, dtype=np.int64) + int(o)) % n
    return [c for c in _chunks(order, size) if len(c) >= 2]


def _cooc(slates: Sequence[np.ndarray], n: int) -> np.ndarray:
    A = np.zeros((n, n), np.float32)
    for s in slates:
        s = np.asarray(s, np.int64)
        A[np.ix_(s, s)] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


def _far_pairs(A: np.ndarray) -> int:
    """Number of ordered node pairs at co-occurrence distance > 2."""
    R = (A + A @ A) > 0
    np.fill_diagonal(R, True)
    return int((~R).sum())


@functools.lru_cache(maxsize=4096)
def expander_positions(n: int, size: int = EVAL_SLATE, stride: int = EVAL_STRIDE,
                       n_global_rounds: int = N_GLOBAL_ROUNDS) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, int], ...]]:
    """Slates over path positions 0..n-1 (local windows, then the global rounds) and the (a_r, o_r) of each round.
    Depends on n and the sizes only; deterministic."""
    local = [tuple(range(a, b)) for a, b in _windows(n, size, stride)]
    if n <= size:
        return tuple(local), ()
    rounds: list[tuple[int, int]] = []
    glob: list[np.ndarray] = []
    loc_arr = [np.asarray(s, np.int64) for s in local]
    for r in range(n_global_rounds):
        if r == 0:
            a, o = _coprime_at_least(math.ceil(n / size), n), 0
        elif r == 1 and n <= SEARCH_MAX_N:
            best: tuple[int, int, int] | None = None
            base = loc_arr + glob
            for a2 in range(2, n):
                if math.gcd(a2, n) != 1:
                    continue
                for o2 in range(min(n, size)):
                    far = _far_pairs(_cooc(base + _round_slates(n, a2, o2, size), n))
                    if best is None or far < best[0]:
                        best = (far, a2, o2)
                    if far == 0:
                        break
                if best is not None and best[0] == 0:
                    break
            assert best is not None
            a, o = best[1], best[2]
        else:
            a = _coprime_at_least(max(2, int(round(n * (GOLDEN if r == 1 else GOLDEN ** r)))), n)
            o = r % n
        rounds.append((int(a), int(o)))
        glob += _round_slates(n, a, o, size)
    seen: set[tuple[int, ...]] = set()
    out: list[tuple[int, ...]] = []
    for s in local + [tuple(int(x) for x in np.sort(g)) for g in glob]:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out), tuple(rounds)


def structure_slates_expander(T: np.ndarray, *, size: int = EVAL_SLATE, stride: int = EVAL_STRIDE,
                              n_global_rounds: int = N_GLOBAL_ROUNDS) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Deterministic local windows + global expander rounds over N nodes (see the module docstring).

    Returns (slates as sorted node-index arrays, info). Raises if the co-occurrence graph is not connected."""
    n = len(T)
    if n <= size:
        return [np.arange(n, dtype=np.int64)], {"n_nodes": n, "n_local": 1, "n_global": 0, "connected": True,
                                                "rounds": []}
    path = nn_path(np.asarray(T, dtype=np.float64))
    pos_slates, rounds = expander_positions(n, size, stride, n_global_rounds)
    slates = [np.sort(path[np.asarray(s, np.int64)]) for s in pos_slates]
    n_local = len(_windows(n, size, stride))
    info = {"n_nodes": n, "n_local": n_local, "n_global": len(slates) - n_local, "rounds": [list(r) for r in rounds],
            "connected": node_graph_connected(slates, n)}
    if not info["connected"]:
        raise AssertionError(f"expander slates are not connected (n={n}): {info}")
    return slates, info


# ----------------------------------------------------------------------------- v2 design (comparison only)


def structure_slates(T: np.ndarray, *, size: int = EVAL_SLATE, stride: int = EVAL_STRIDE) -> tuple[list[np.ndarray], dict[str, Any]]:
    """v2: overlapping local windows along the nearest-neighbour path + medoid bridge slates (kept for comparison)."""
    n = len(T)
    if n <= size:
        return [np.arange(n, dtype=np.int64)], {"n_nodes": n, "n_local": 1, "n_bridge": 0, "connected": True}
    Tm = np.asarray(T, dtype=np.float64)
    path = nn_path(Tm)
    local = [np.sort(path[a:b]) for a, b in _windows(n, size, stride)]
    medoids = []
    for a in range(0, n, BRIDGE_BLOCK):
        blk = path[a:a + BRIDGE_BLOCK]
        sub = Tm[np.ix_(blk, blk)]
        mm = (sub.sum(1) - np.diag(sub)) / max(1, len(blk) - 1)
        medoids.append(int(blk[int(np.flatnonzero(mm == mm.max())[0])]))
    bridges = []
    if len(medoids) >= 2:
        bridges = [np.sort(np.asarray(medoids[a:b], np.int64)) for a, b in _windows(len(medoids), size, BRIDGE_STRIDE)]
        bridges = [b for b in bridges if len(b) >= 2]
    seen: set[tuple[int, ...]] = set()
    slates = []
    for s in local + bridges:
        t = tuple(int(x) for x in s)
        if t not in seen:
            seen.add(t)
            slates.append(np.asarray(t, np.int64))
    info = {"n_nodes": n, "n_local": len(local), "n_bridge": len(slates) - len(local),
            "connected": node_graph_connected(slates, n)}
    return slates, info


# ----------------------------------------------------------------------------- graph diagnostics


def node_graph_connected(slates: Sequence[np.ndarray], n: int) -> bool:
    """True iff every node is covered and the candidate co-occurrence graph is connected."""
    if n == 0:
        return True
    par = list(range(n))
    cov = np.zeros(n, bool)

    def find(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for s in slates:
        s = [int(x) for x in s]
        cov[s] = True
        for x in s[1:]:
            a, b = find(s[0]), find(x)
            if a != b:
                par[a] = b
    return bool(cov.all()) and len({find(i) for i in range(n)}) == 1


def ls_matrix(slates: Sequence[np.ndarray], n: int) -> np.ndarray:
    """Dense least-squares normal matrix L = sum_m (I_S - 1 1^T / |S|) (a weighted graph Laplacian)."""
    L = np.zeros((n, n))
    for s in slates:
        s = np.asarray(s, np.int64)
        k = len(s)
        if k >= 2:
            L[np.ix_(s, s)] += np.eye(k) - 1.0 / k
    return L


def graph_diagnostics(slates: Sequence[np.ndarray], n: int) -> dict[str, Any]:
    """Co-occurrence diameter (hops) and the Fiedler value lambda_2 of `ls_matrix`."""
    from scipy.sparse.csgraph import shortest_path

    if n < 2:
        return {"n": n, "n_slates": len(slates), "diameter": 0, "fiedler": 0.0}
    d = shortest_path(_cooc(slates, n), unweighted=True, directed=False)
    ev = np.linalg.eigvalsh(ls_matrix(slates, n))
    return {"n": n, "n_slates": len(slates), "diameter": float(d.max()), "fiedler": float(ev[1])}


# ----------------------------------------------------------------------------- global potentials (v2)


def ls_potential(n: int, slates: Sequence[np.ndarray], z: Sequence[np.ndarray]) -> np.ndarray:
    """Exact least-squares potential phi [n] (sum 0) from per-slate scores z_m (any per-slate offset is absorbed)."""
    if n == 0:
        return np.zeros(0)
    if n == 1:
        return np.zeros(1)
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    rows, cols, vals = [], [], []
    b = np.zeros(n, dtype=np.float64)
    for S, zs in zip(slates, z):
        S = np.asarray(S, np.int64)
        zs = np.asarray(zs, np.float64)
        k = len(S)
        if k < 2:
            continue
        P = np.eye(k) - 1.0 / k
        rr, cc = np.meshgrid(S, S, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(P.ravel())
        np.add.at(b, S, zs - zs.mean())
    if not rows:
        return np.zeros(n)
    L = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
    sol = spsolve(L[1:, 1:], b[1:])
    phi = np.concatenate([[0.0], np.atleast_1d(sol)])
    if not np.isfinite(phi).all():
        raise FloatingPointError("least-squares potential is not finite (slates not connected?)")
    return phi - phi.mean()


def bt_potential(n: int, slates: Sequence[np.ndarray], z: Sequence[np.ndarray], *, init: np.ndarray | None = None,
                 max_iter: int = 500, tol: float = 1e-12) -> np.ndarray:
    """Plackett-Luce / Bradley-Terry ML potential (sum 0): minimizes sum_m KL(softmax(z_m) || softmax(phi_{S_m}))."""
    if n <= 1:
        return np.zeros(n)
    from scipy.optimize import minimize

    S_list = [np.asarray(S, np.int64) for S in slates]
    P_list = []
    for zs in z:
        zs = np.asarray(zs, np.float64)
        e = np.exp(zs - zs.max())
        P_list.append(e / e.sum())

    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        phi = np.concatenate([[0.0], x])
        f = 0.0
        g = np.zeros(n)
        for S, p in zip(S_list, P_list):
            v = phi[S]
            mx = v.max()
            e = np.exp(v - mx)
            lse = mx + np.log(e.sum())
            q = e / e.sum()
            f += lse - float(p @ v)
            np.add.at(g, S, q - p)
        return f, g[1:]

    x0 = np.zeros(n - 1) if init is None else (np.asarray(init, np.float64)[1:] - float(init[0]))
    res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": max_iter, "ftol": tol, "gtol": 1e-10})
    phi = np.concatenate([[0.0], res.x])
    return phi - phi.mean()
