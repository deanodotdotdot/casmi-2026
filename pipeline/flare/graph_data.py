"""Fast compact Graphormer graph featurization and batching for FLARE.

Computes exact s3_arm3.pt Graphormer node features (89-d: 75 chemical + 14 random-walk PE),
heavy-atom degrees, shortest-path spatial distances, and compact shortest-path bond-index
tables `(bond_feats: (M+1, 30), path_edge_idx: (N, N, D))` that reproduce GLACIER's dense
`(N, N, D, 30)` `edge_input` bit-for-bit while cutting memory and H2D transfer by ~50-240x.
"""
from __future__ import annotations

import collections
from typing import Any

import numpy as np
import torch
from rdkit import Chem
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from pipeline.glacier._chem import MAX_HEAVY_ATOMS, MODEL_ATOMIC_NUMBERS
from pipeline.glacier._features import TreeProcessor
from pipeline.glacier.timstof import MAX_DEGREE, MIN_HEAVY_ATOMS, simulable_smiles

try:
    import numba as _numba

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover - pure-NumPy fallback exercised explicitly in tests
    _numba = None
    _HAS_NUMBA = False

DEFAULT_PE_EMBED_K = 14
DEFAULT_MULTI_HOP_MAX_DIST = 10
DEFAULT_SPATIAL_POS_MAX = 1024
DEFAULT_NODE_FEATS = 89
DEFAULT_EDGE_FEATS = 30

_PROCESSOR: TreeProcessor | None = None


def get_tree_processor(
    pe_embed_k: int = DEFAULT_PE_EMBED_K,
    multi_hop_max_dist: int = DEFAULT_MULTI_HOP_MAX_DIST,
) -> TreeProcessor:
    global _PROCESSOR
    if (
        _PROCESSOR is None
        or _PROCESSOR.pe_embed_k != pe_embed_k
        or _PROCESSOR.multi_hop_max_dist != multi_hop_max_dist
    ):
        _PROCESSOR = TreeProcessor(
            pe_embed_k=pe_embed_k,
            root_encode="graphormer",
            embed_elem_group=True,
            multi_hop_max_dist=multi_hop_max_dist,
        )
    return _PROCESSOR


def strip_stereo_smiles(smiles: str) -> str | None:
    """Return canonical stereochemistry-free SMILES (`isomericSmiles=False`) or None on invalid input."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol = Chem.RemoveHs(mol)
    try:
        return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    except Exception:  # noqa: BLE001
        return None


def check_simulable_smiles(
    smiles: str,
    max_degree: int = MAX_DEGREE,
    min_atoms: int = MIN_HEAVY_ATOMS,
    *,
    strip_stereo: bool = False,
) -> str | None:
    """Return canonical GLACIER-safe SMILES or None (enforces 3..100 heavy atoms, deg<8, >=1 bond, valid elements, kekulizable)."""
    s_in: str | None = strip_stereo_smiles(smiles) if strip_stereo else smiles
    if not s_in:
        return None
    return simulable_smiles(s_in, adduct="[M+H]+", max_degree=max_degree, min_atoms=min_atoms)


def _parse_simulable_mol(
    smiles: str,
    max_degree: int = MAX_DEGREE,
    min_atoms: int = MIN_HEAVY_ATOMS,
    *,
    strip_stereo: bool = False,
) -> Chem.Mol | None:
    """Single/double-parse equivalent of `check_simulable_smiles(smiles)` + `Chem.RemoveHs(Chem.MolFromSmiles(canon))`.

    Eliminates the redundant 3rd RDKit parse (and 2nd parse when `smiles` is already canonical) while preserving
    100% identical validity checks (valid elements, 3..100 heavy atoms, deg<8, >=1 bond, kekulizable) and canonical
    atom ordering. When `strip_stereo=True`, stereochemistry is stripped before canonicalization so chiral and
    achiral inputs produce bit-identical `Chem.Mol` atom orderings and graph features.
    """
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None
    raw_mol = Chem.MolFromSmiles(smiles)
    if raw_mol is None:
        return None
    if any(a.GetAtomicNum() not in MODEL_ATOMIC_NUMBERS for a in raw_mol.GetAtoms()):
        return None
    if strip_stereo:
        Chem.RemoveStereochemistry(raw_mol)
    mol_no_h = Chem.RemoveHs(raw_mol)
    if mol_no_h.GetNumAtoms() > MAX_HEAVY_ATOMS:
        return None
    try:
        canon = Chem.MolToSmiles(mol_no_h, isomericSmiles=not strip_stereo, canonical=True)
    except Exception:  # noqa: BLE001
        return None

    if canon == smiles and not strip_stereo:
        chk_mol = raw_mol
        out_mol: Chem.Mol | None = mol_no_h
    else:
        chk_mol = Chem.MolFromSmiles(canon)
        if chk_mol is None:
            return None
        out_mol = None

    n_chk = chk_mol.GetNumAtoms()
    if n_chk < int(min_atoms) or n_chk > MAX_HEAVY_ATOMS or chk_mol.GetNumBonds() < 1:
        return None
    deg_limit = int(max_degree)
    for atom in chk_mol.GetAtoms():
        deg = atom.GetTotalDegree() - atom.GetTotalNumHs()
        if deg < 0 or deg >= deg_limit:
            return None
    try:
        Chem.Kekulize(Chem.Mol(chk_mol), clearAromaticFlags=True)
    except Exception:  # noqa: BLE001
        return None

    return out_mol if out_mol is not None else Chem.RemoveHs(chk_mol)


def _shortest_path_and_edges_py(
    n: int,
    begin_idx: np.ndarray,
    end_idx: np.ndarray,
    multi_hop_max_dist: int,
    spatial_pos_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy/SciPy reference shortest-path distance + deterministic min-parent `path_edge_idx` (fallback if numba is absent)."""
    m_bonds = int(begin_idx.shape[0])
    adj_matrix = np.zeros((n, n), dtype=np.bool_)
    edge_id_mat = np.zeros((n, n), dtype=np.int16)
    if m_bonds:
        adj_matrix[begin_idx, end_idx] = True
        adj_matrix[end_idx, begin_idx] = True
        bids = np.arange(1, m_bonds + 1, dtype=np.int16)
        edge_id_mat[begin_idx, end_idx] = bids
        edge_id_mat[end_idx, begin_idx] = bids

    dist = shortest_path(csr_matrix(adj_matrix), method="D", unweighted=True, directed=False)
    reachable = np.isfinite(dist)
    parents = np.full((n, n), -1, dtype=np.int16)
    node = np.arange(n)
    parents[node, node] = node.astype(np.int16)
    nbr_p, nbr_t = np.nonzero(adj_matrix)
    for e in np.argsort(-nbr_p, kind="stable"):
        p = int(nbr_p[e])
        t = int(nbr_t[e])
        match = reachable[:, t] & (dist[:, p] == dist[:, t] - 1)
        parents[match, t] = p
    path_len = np.where(reachable, dist, -1).astype(np.intp)
    dist_matrix = np.clip(
        np.where(reachable, dist, 32767), 0, spatial_pos_max - 1
    ).astype(np.int16)

    idx_dtype = np.uint8 if m_bonds < 255 else np.int16
    path_edge_idx = np.zeros((n, n, multi_hop_max_dist), dtype=idx_dtype)
    P = parents.astype(np.intp)
    s_col = np.arange(n, dtype=np.intp)[:, None]
    t_row = np.broadcast_to(np.arange(n, dtype=np.intp)[None, :], (n, n))
    A = np.where(reachable, t_row, s_col).astype(np.intp)
    max_path = int(path_len.max()) if path_len.size else 0
    for k in range(max_path):
        A_next = np.take_along_axis(P, A, axis=1)
        slot = path_len - 1 - k
        valid = (k < path_len) & (slot >= 0) & (slot < multi_hop_max_dist)
        ss, tt = np.nonzero(valid)
        if ss.size:
            path_edge_idx[ss, tt, slot[ss, tt]] = edge_id_mat[A_next[ss, tt], A[ss, tt]].astype(idx_dtype)
        A = A_next
    return dist_matrix, path_edge_idx


if _HAS_NUMBA:
    @_numba.njit(cache=False)
    def _shortest_path_and_edges_numba_fill(
        n: int,
        begin_idx: np.ndarray,
        end_idx: np.ndarray,
        spatial_pos_max: int,
        out_spatial: np.ndarray,
        out_path_edge: np.ndarray,
    ) -> None:
        m_bonds = begin_idx.shape[0]
        d_hop = out_path_edge.shape[2]
        max_sp = spatial_pos_max - 1 if spatial_pos_max > 0 else 0
        unreach_val = 32767 if 32767 < max_sp else max_sp

        # Undirected CSR adjacency with 1-based bond IDs (1..m_bonds)
        deg = np.zeros(n + 1, dtype=np.int32)
        for b in range(m_bonds):
            u = int(begin_idx[b])
            v = int(end_idx[b])
            deg[u + 1] += 1
            deg[v + 1] += 1
        for i in range(n):
            deg[i + 1] += deg[i]
        total_e = deg[n]
        nbrs = np.empty(total_e, dtype=np.int32)
        nbr_bid = np.empty(total_e, dtype=np.int32)
        cur_pos = deg.copy()
        for b in range(m_bonds):
            u = int(begin_idx[b])
            v = int(end_idx[b])
            bid = b + 1
            pu = cur_pos[u]
            nbrs[pu] = v
            nbr_bid[pu] = bid
            cur_pos[u] = pu + 1
            pv = cur_pos[v]
            nbrs[pv] = u
            nbr_bid[pv] = bid
            cur_pos[v] = pv + 1

        dist = np.empty(n, dtype=np.int32)
        parent = np.empty(n, dtype=np.int32)
        parent_bid = np.empty(n, dtype=np.int32)
        queue = np.empty(n, dtype=np.int32)

        for s in range(n):
            for i in range(n):
                dist[i] = -1
                parent[i] = -1
                parent_bid[i] = 0
            dist[s] = 0
            parent[s] = s
            queue[0] = s
            head = 0
            tail = 1
            while head < tail:
                u = queue[head]
                head += 1
                du1 = dist[u] + 1
                e0 = deg[u]
                e1 = deg[u + 1]
                for ei in range(e0, e1):
                    v = nbrs[ei]
                    dv = dist[v]
                    if dv == -1:
                        dist[v] = du1
                        parent[v] = u
                        parent_bid[v] = nbr_bid[ei]
                        queue[tail] = v
                        tail += 1
                    elif dv == du1 and u < parent[v]:
                        # Exact minimum-index predecessor tie-breaking matching `np.argsort(-nbr_p)`
                        parent[v] = u
                        parent_bid[v] = nbr_bid[ei]

            for t in range(n):
                d = dist[t]
                if d < 0:
                    out_spatial[s, t] = unreach_val
                else:
                    out_spatial[s, t] = d if d < max_sp else max_sp

            # BFS topological order guarantees `parent[t]` is already populated before `t`
            for qi in range(1, tail):
                t = queue[qi]
                p = parent[t]
                d = dist[t]
                lim = d - 1
                if lim > d_hop:
                    lim = d_hop
                for k in range(lim):
                    out_path_edge[s, t, k] = out_path_edge[s, p, k]
                if d - 1 < d_hop:
                    out_path_edge[s, t, d - 1] = parent_bid[t]


def _shortest_path_and_edges(
    n: int,
    begin_idx: np.ndarray,
    end_idx: np.ndarray,
    multi_hop_max_dist: int,
    spatial_pos_max: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not _HAS_NUMBA:
        return _shortest_path_and_edges_py(n, begin_idx, end_idx, multi_hop_max_dist, spatial_pos_max)
    m_bonds = int(begin_idx.shape[0])
    idx_dtype = np.uint8 if m_bonds < 255 else np.int16
    dist_matrix = np.empty((n, n), dtype=np.int16)
    path_edge_idx = np.zeros((n, n, multi_hop_max_dist), dtype=idx_dtype)
    _shortest_path_and_edges_numba_fill(
        int(n),
        np.ascontiguousarray(begin_idx, dtype=np.int64),
        np.ascontiguousarray(end_idx, dtype=np.int64),
        int(spatial_pos_max),
        dist_matrix,
        path_edge_idx,
    )
    return dist_matrix, path_edge_idx


def random_walk_pe_np(mol: Chem.Mol, k: int) -> np.ndarray:
    """Pure-NumPy exact bit-for-bit match for pipeline.glacier._nn.random_walk_pe (ZERO torch/OpenMP threads)."""
    adj = Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=True).astype(np.float32)
    n = adj.shape[0]
    row_sum = adj.sum(axis=1, keepdims=True) + np.float32(1e-30)
    rw = adj / row_sum
    out = rw
    pe = np.empty((n, k), dtype=np.float32)
    pe[:, 0] = np.diag(out)
    for step in range(1, k):
        out = out @ rw
        pe[:, step] = np.diag(out)
    return pe


def featurize_compact_graph(
    smiles: str,
    *,
    canonicalized: bool = False,
    strip_stereo: bool = False,
    multi_hop_max_dist: int = DEFAULT_MULTI_HOP_MAX_DIST,
    spatial_pos_max: int = DEFAULT_SPATIAL_POS_MAX,
    fp16_x: bool = True,
) -> dict[str, Any] | None:
    """Featurize one SMILES into compact Graphormer numpy arrays matching s3_arm3.pt bit-for-bit (pure NumPy/RDKit + Numba)."""
    if canonicalized:
        if not isinstance(smiles, str) or not smiles:
            return None
        s_parse = strip_stereo_smiles(smiles) if strip_stereo else smiles
        if not s_parse:
            return None
        mol = Chem.MolFromSmiles(s_parse)
        if mol is None:
            return None
        mol = Chem.RemoveHs(mol)
    else:
        mol = _parse_simulable_mol(smiles, strip_stereo=strip_stereo)
        if mol is None:
            return None
    num_atoms = mol.GetNumAtoms()
    if num_atoms < MIN_HEAVY_ATOMS or num_atoms > MAX_HEAVY_ATOMS or mol.GetNumBonds() < 1:
        return None

    tp = get_tree_processor(multi_hop_max_dist=multi_hop_max_dist)

    sssr = Chem.GetSymmSSSR(mol)
    atom_ring_counts = [0] * num_atoms
    atom_ring_sizes: list[set[int]] = [set() for _ in range(num_atoms)]
    bond_ring_counts: dict[tuple[int, int], int] = {}
    bond_ring_sizes: dict[tuple[int, int], set[int]] = {}
    for bond in mol.GetBonds():
        a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        key = (a1, a2) if a1 <= a2 else (a2, a1)
        bond_ring_counts[key] = 0
        bond_ring_sizes[key] = set()
    for ring in sssr:
        ring_atoms = list(ring)
        r_len = len(ring_atoms)
        for a in ring_atoms:
            atom_ring_counts[a] += 1
            atom_ring_sizes[a].add(r_len)
        for k in range(r_len):
            a1, a2 = ring_atoms[k], ring_atoms[(k + 1) % r_len]
            key = (a1, a2) if a1 <= a2 else (a2, a1)
            if key in bond_ring_counts:
                bond_ring_counts[key] += 1
                bond_ring_sizes[key].add(r_len)

    node_features, degrees_arr = tp._atom_feature_matrix(
        mol, num_atoms, atom_ring_counts, atom_ring_sizes
    )
    if degrees_arr.size and (int(degrees_arr.min()) < 0 or int(degrees_arr.max()) >= MAX_DEGREE):
        return None
    if tp.pe_embed_k > 0:
        pe_embeds = random_walk_pe_np(mol, tp.pe_embed_k)
        x_f32 = np.concatenate((node_features.astype(np.float32, copy=False), pe_embeds), axis=-1)
    else:
        x_f32 = node_features.astype(np.float32, copy=False)
    x_np = x_f32.astype(np.float16 if fp16_x else np.float32, copy=False)
    if not np.isfinite(x_f32).all() or not np.isfinite(x_np).all():
        return None

    begin_idx, end_idx, bond_feats = tp._bond_feature_arrays(
        mol, bond_ring_counts, bond_ring_sizes
    )
    m_bonds = bond_feats.shape[0]
    ef = bond_feats.shape[1]
    # Index 0 is the all-zeros padding bond (matches GraphAttnBias edge_encoder(0) = bias);
    # indices 1..m_bonds match TreeProcessor._features.py line 371 (`attn_edge_type.astype(int64)`).
    bond_feats_int = np.zeros((m_bonds + 1, ef), dtype=np.float32)
    if m_bonds:
        if not np.isfinite(bond_feats).all():
            return None
        bond_feats_int[1:] = bond_feats.astype(np.int64).astype(np.float32)
        if not np.isfinite(bond_feats_int.astype(np.float16)).all():
            return None

    n = num_atoms
    dist_matrix, path_edge_idx = _shortest_path_and_edges(
        n, begin_idx, end_idx, multi_hop_max_dist, spatial_pos_max
    )

    return {
        "x": x_np,
        "degree": degrees_arr.astype(np.uint8),
        "spatial_pos": dist_matrix,
        "bond_feats": bond_feats_int,
        "path_edge_idx": path_edge_idx,
        "num_atoms": int(n),
    }


def featurize_compact_graphs_batch(
    smiles_list: list[str] | tuple[str, ...],
    *,
    strip_stereo: bool = False,
    multi_hop_max_dist: int = DEFAULT_MULTI_HOP_MAX_DIST,
    spatial_pos_max: int = DEFAULT_SPATIAL_POS_MAX,
    fp16_x: bool = True,
    n_threads: int | None = None,
) -> list[dict[str, Any] | None]:
    """Batch-featurize SMILES into compact Graphormer dicts using `pipeline.fast_chem` when available."""
    smis = list(smiles_list)
    if not smis:
        return []
    try:
        from pipeline import fast_chem

        if fast_chem.is_available():
            return fast_chem.batch_compact_graphs(
                smis,
                strip_stereo=bool(strip_stereo),
                multi_hop_max_dist=int(multi_hop_max_dist),
                spatial_pos_max=int(spatial_pos_max),
                fp16_x=bool(fp16_x),
                n_threads=n_threads,
            )
    except Exception:  # noqa: BLE001
        pass
    return [
        featurize_compact_graph(
            s,
            canonicalized=False,
            strip_stereo=bool(strip_stereo),
            multi_hop_max_dist=int(multi_hop_max_dist),
            spatial_pos_max=int(spatial_pos_max),
            fp16_x=bool(fp16_x),
        )
        for s in smis
    ]


def permute_compact_graph(g: dict[str, Any], perm: np.ndarray) -> dict[str, Any]:
    """Permute atom indices of a compact graph by `perm` (new atom i = old atom perm[i])."""
    p = np.asarray(perm, dtype=np.int64)
    return {
        "x": g["x"][p].copy(),
        "degree": g["degree"][p].copy(),
        "spatial_pos": g["spatial_pos"][np.ix_(p, p)].copy(),
        "bond_feats": g["bond_feats"].copy(),
        "path_edge_idx": g["path_edge_idx"][np.ix_(p, p)].copy(),
        "num_atoms": int(g["num_atoms"]),
    }


def collate_compact_graphs(graphs: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate a non-empty list of compact graph dicts into ultra-compact IPC/H2D tensors (~2.7x smaller)."""
    b = len(graphs)
    if b == 0:
        raise ValueError("collate_compact_graphs requires a non-empty list")
    n_max = max(int(g["num_atoms"]) for g in graphs)
    m_max = max(int(g["bond_feats"].shape[0]) for g in graphs)
    d_hop = int(graphs[0]["path_edge_idx"].shape[2])
    nf = int(graphs[0]["x"].shape[1])
    ef = int(graphs[0]["bond_feats"].shape[1])

    x_dtype = np.float16 if graphs[0]["x"].dtype == np.float16 else np.float32
    pei_dtype = np.uint8 if m_max <= 255 else np.int16

    x = np.zeros((b, n_max, nf), dtype=x_dtype)
    degree = np.zeros((b, n_max), dtype=np.uint8)
    spatial_pos = np.zeros((b, n_max, n_max), dtype=np.int16)
    bond_feats = np.zeros((b, m_max, ef), dtype=np.float16)
    path_edge_idx = np.zeros((b, n_max, n_max, d_hop), dtype=pei_dtype)
    num_atoms = np.empty(b, dtype=np.int64)

    for i, g in enumerate(graphs):
        k = int(g["num_atoms"])
        m = int(g["bond_feats"].shape[0])
        num_atoms[i] = k
        x[i, :k] = g["x"]
        degree[i, :k] = g["degree"]
        spatial_pos[i, :k, :k] = g["spatial_pos"]
        bond_feats[i, :m] = g["bond_feats"]
        path_edge_idx[i, :k, :k] = g["path_edge_idx"]

    num_atoms_t = torch.from_numpy(num_atoms)
    atom_mask = torch.arange(n_max, dtype=torch.long).unsqueeze(0) < num_atoms_t.unsqueeze(1)
    return {
        "x": torch.from_numpy(x),
        "degree": torch.from_numpy(degree),
        "spatial_pos": torch.from_numpy(spatial_pos),
        "bond_feats": torch.from_numpy(bond_feats),
        "path_edge_idx": torch.from_numpy(path_edge_idx),
        "num_atoms": num_atoms_t,
        "atom_mask": atom_mask,
    }


def validate_compact_graph_batch(
    batch: dict[str, torch.Tensor],
    max_degree: int = MAX_DEGREE,
    max_spatial: int = 1025,
) -> None:
    """Validate integer indices on CPU before transferring to CUDA (prevents fatal CUDA asserts)."""
    deg = batch["degree"]
    if deg.numel() > 0:
        dmin, dmax = int(deg.min().item()), int(deg.max().item())
        if dmin < 0 or dmax >= max_degree:
            raise ValueError(f"degree index out of range [{dmin}, {dmax}] for size {max_degree}")
    sp = batch["spatial_pos"]
    if sp.numel() > 0:
        smin, smax = int(sp.min().item()), int(sp.max().item())
        if smin < 0 or smax >= max_spatial:
            raise ValueError(f"spatial_pos index out of range [{smin}, {smax}] for size {max_spatial}")
    pei = batch["path_edge_idx"]
    max_m = int(batch["bond_feats"].shape[1])
    if pei.numel() > 0:
        pmin, pmax = int(pei.min().item()), int(pei.max().item())
        if pmin < 0 or pmax >= max_m:
            raise ValueError(f"path_edge_idx out of range [{pmin}, {pmax}] for bond_feats size {max_m}")
    x_t = batch["x"]
    if x_t.numel() > 0 and not bool(torch.isfinite(x_t).all().item()):
        raise ValueError("compact graph batch contains non-finite node features x")
    bf_t = batch["bond_feats"]
    if bf_t.numel() > 0 and not bool(torch.isfinite(bf_t).all().item()):
        raise ValueError("compact graph batch contains non-finite bond_feats")


def move_graph_batch(
    batch: dict[str, torch.Tensor],
    device: str | torch.device,
    non_blocking: bool = False,
    *,
    pin_if_cuda: bool = False,
) -> dict[str, torch.Tensor]:
    dev = torch.device(device)
    is_cuda = dev.type == "cuda" and torch.cuda.is_available()
    nb = bool(non_blocking) or is_cuda
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        t = v
        if is_cuda and pin_if_cuda and t.device.type == "cpu" and not t.is_pinned():
            t = t.pin_memory()
        out[k] = t.to(dev, non_blocking=nb)
    return out


def pin_graph_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if not torch.cuda.is_available():
        return batch
    return {k: (v.pin_memory() if v.device.type == "cpu" and not v.is_pinned() else v) for k, v in batch.items()}


class CompactGraphCache:
    """Bounded LRU cache from SMILES -> compact Graphormer dict (or None if unsimulable)."""

    def __init__(
        self,
        max_size: int = 60000,
        canonicalized: bool = False,
        fp16_x: bool = True,
        strip_stereo: bool = False,
    ):
        self.max_size = int(max_size)
        self.canonicalized = bool(canonicalized)
        self.fp16_x = bool(fp16_x)
        self.strip_stereo = bool(strip_stereo)
        self._cache: collections.OrderedDict[str, dict[str, Any] | None] = collections.OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, smiles: str) -> dict[str, Any] | None:
        if smiles in self._cache:
            self.hits += 1
            self._cache.move_to_end(smiles)
            return self._cache[smiles]
        self.misses += 1
        val = featurize_compact_graph(
            smiles,
            canonicalized=self.canonicalized,
            strip_stereo=self.strip_stereo,
            fp16_x=self.fp16_x,
        )
        if self.max_size > 0:
            self._cache[smiles] = val
            if len(self._cache) > self.max_size:
                self._cache.popitem(last=False)
        return val

    def __len__(self) -> int:
        return len(self._cache)
