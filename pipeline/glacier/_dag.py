"""The fragment step of GLACIER's forward pass without the dense transitive closure (results/rankers/perf/README.md).

CheckpointGLACIER.breakpoints_to_patterns (MIST's model.py at 48e339be) turns each of the 200 predicted breakpoint
patterns of a molecule into fragments: it removes the edges of the breakpoint atoms, takes the transitive closure of
the adjacency by repeated boolean squaring of a (patterns x atoms x atoms) tensor (compute_reachability), packs every
atom's reachability row into 32-bit words, prepends the batch index and keeps the distinct non-empty rows, sorted, with
torch.unique(dim=0). On the laptop that is a third of a simulation's time (7.4 of 23.3 ms; torch.unique(dim=0) compares
rows one pair at a time).

A reachability row is, exactly, the atom set of the connected component holding the atom when the component has at
least two atoms (the atom reaches itself through a neighbour) and empty otherwise (a breakpoint atom has no edges left;
an atom without a neighbour has no path of length one or more); the closure is complete because ceil(log2 N) squarings
cover every path of up to N edges and the loop also stops at a fixed point. So the distinct non-empty rows are the
distinct components of two or more atoms over all patterns, restricted to the batch element's first num_nodes atoms (the
original clears the other rows and columns after the closure). `unique_rows` computes them with a union-find per pattern
(numba when available, numpy otherwise) and sorts them lexicographically as torch.unique(dim=0) does, so that the
fragments, their order and every value computed from them are bit for bit those of the original
(tests/test_glacier_dag.py compares the two on random graphs and on simulations).

The adjacency must be symmetric (RDKit's GetAdjacencyMatrix is); `unique_rows` returns None for any other input and
the caller then runs the original.
"""
from __future__ import annotations

import numpy as np

CHUNK_BITS = 32  # the original's word width


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _rows_python(adj, mask, num_nodes, n_chunks):
    """(rows, count): per batch element and pattern, one row (batch index, words) per component of two or more atoms
    that holds an atom below num_nodes, words over the atoms below num_nodes; rows[:count] filled, unsorted, repeats kept."""
    B, M, N = mask.shape
    out = np.zeros((max(B * M * N, 1), 1 + n_chunks), np.int64)
    k = 0
    parent = np.zeros(N, np.int64)
    size = np.zeros(N, np.int64)
    words = np.zeros((N, n_chunks), np.int64)
    for b in range(B):
        n = num_nodes[b]
        for m in range(M):
            for i in range(N):
                parent[i] = i
                size[i] = 0
            for i in range(N):
                if mask[b, m, i]:
                    continue
                for j in range(i + 1, N):
                    if adj[b, i, j] and not mask[b, m, j]:
                        ri, rj = _find(parent, i), _find(parent, j)
                        if ri != rj:
                            parent[ri] = rj
            for i in range(N):
                size[_find(parent, i)] += 1
            words[:] = 0
            for j in range(N):
                r = _find(parent, j)
                if size[r] >= 2 and j < n:
                    words[r, j // CHUNK_BITS] |= np.int64(1) << np.int64(j % CHUNK_BITS)
            for r in range(N):
                if parent[r] == r and size[r] >= 2:
                    nonzero = False
                    for c in range(n_chunks):
                        if words[r, c] != 0:
                            nonzero = True
                    if nonzero:
                        out[k, 0] = b
                        for c in range(n_chunks):
                            out[k, 1 + c] = words[r, c]
                        k += 1
    return out, k


try:
    from numba import njit
    _find_nb = njit(cache=True)(_find)

    def _make_kernel():
        find = _find_nb
        CB = CHUNK_BITS

        def kernel(adj, mask, num_nodes, n_chunks):
            B, M, N = mask.shape
            out = np.zeros((max(B * M * N, 1), 1 + n_chunks), np.int64)
            k = 0
            parent = np.zeros(N, np.int64)
            size = np.zeros(N, np.int64)
            words = np.zeros((N, n_chunks), np.int64)
            for b in range(B):
                n = num_nodes[b]
                for m in range(M):
                    for i in range(N):
                        parent[i] = i
                        size[i] = 0
                    for i in range(N):
                        if mask[b, m, i]:
                            continue
                        for j in range(i + 1, N):
                            if adj[b, i, j] and not mask[b, m, j]:
                                ri, rj = find(parent, i), find(parent, j)
                                if ri != rj:
                                    parent[ri] = rj
                    for i in range(N):
                        size[find(parent, i)] += 1
                    words[:] = 0
                    for j in range(N):
                        r = find(parent, j)
                        if size[r] >= 2 and j < n:
                            words[r, j // CB] |= np.int64(1) << np.int64(j % CB)
                    for r in range(N):
                        if parent[r] == r and size[r] >= 2:
                            nonzero = False
                            for c in range(n_chunks):
                                if words[r, c] != 0:
                                    nonzero = True
                            if nonzero:
                                out[k, 0] = b
                                for c in range(n_chunks):
                                    out[k, 1 + c] = words[r, c]
                                k += 1
            return out, k
        return njit(cache=True)(kernel)

    _rows = _make_kernel()
    COMPILED = True
except ImportError:  # pragma: no cover - numba is in the kernel's image and the dry run's venv
    _rows = _rows_python
    COMPILED = False


def sorted_unique(rows: np.ndarray) -> np.ndarray:
    """The distinct rows of an int64 matrix in torch.unique(dim=0)'s order: lexicographic, first column first."""
    if len(rows) == 0:
        return rows
    o = np.lexsort(rows.T[::-1])
    rows = rows[o]
    keep = np.ones(len(rows), bool)
    keep[1:] = (rows[1:] != rows[:-1]).any(axis=1)
    return rows[keep]


def unique_rows(adj: np.ndarray, mask: np.ndarray, num_nodes: np.ndarray, python: bool = False) -> np.ndarray | None:
    """breakpoints_to_patterns' `unique_rows` after its non-empty filter: (K, 1 + ceil(N / 32)) int64, the batch index
    then the packed atom words of each distinct fragment, sorted; None when the adjacency is not symmetric.
    `adj` (B, N, N) (entries > 0 are edges), `mask` (B, M, N) bool (the breakpoint atoms of each pattern), `num_nodes` (B,)."""
    a = np.asarray(adj) > 0
    if a.ndim != 3 or not np.array_equal(a, a.transpose(0, 2, 1)):
        return None
    mask = np.ascontiguousarray(np.asarray(mask, bool))
    N = mask.shape[-1]
    n_chunks = (N + CHUNK_BITS - 1) // CHUNK_BITS
    fn = _rows_python if python else _rows
    out, k = fn(np.ascontiguousarray(a), mask, np.ascontiguousarray(np.asarray(num_nodes, np.int64)), n_chunks)
    return sorted_unique(out[:k])
