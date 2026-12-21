"""Three-stage GPU/CPU fine-tuning trainer for ICEBERG 2.1 timsTOF + Multi-Adduct.

Stages:
  1. `--stage gen`: Fine-tune `IcebergGen` on peak-explained MAGMa fragmentation trees across all 8+
     adducts (`[M+H]+`, `[M+Na]+`, `[M+K]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-H]-`, `[M+CH2O2-H]-`,
     `[M+Cl]-`) + `timsTOF`, with frozen MassSpecGym teacher distillation anchor on `[M+H]+`/`[M+Na]+`.
  2. `--stage inten`: Fine-tune `IcebergInten` on `IcebergGen`'s exact predicted DAGs using sparse
     high-resolution `0.01 Da` differentiable hybrid loss (`0.5 cosine + 0.5 weighted spectral entropy`)
     focused 70% on the fragment region (`<= precursor - ION_LOSS - 1.5 Da`) + 30% full spectrum,
     with adduct- and timsTOF-balanced sampling + size-bucketed microbatch loss scaling.
  3. `--stage contr`: Contrastive isomer-discrimination fine-tuning of `IcebergInten` pairing each
     anchor spectrum with `K` exact-formula zero-leakage decoy isomers (`InfoNCE` + spectral fidelity).

Strict evaluation discipline:
  - Validation selection runs ONLY on `split == "val"` (whole-formula held-out from `train_spectra.parquet`).
  - NEVER touches CASMI 2022, CASMI 2017, or unseen dev evaluation datasets.
  - Enforces runtime zero-leakage check whenever `--banned-keys` is supplied.
  - Saves atomic `weights_only=True` `IcebergJoint` checkpoints (`best.pt`, `last.pt`) and exact `train_state.pt`.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.iceberg import _chem as C  # noqa: E402
from pipeline.iceberg import _graph as G  # noqa: E402
from pipeline.iceberg._model import (  # noqa: E402
    IcebergJoint,
    MERGE_NUM_BINS,
    UPPER_LIMIT,
    build_inten_inputs_from_dag,
    load_checkpoint,
    merge_rows,
)
from pipeline.isomer_rank import simulated as sim_mod  # noqa: E402
from pipeline.paths import OUT  # noqa: E402

SIZE_BUCKETS: tuple[tuple[int, int], ...] = (
    (25, 1),
    (40, 1),
    (55, 1),
    (70, 2),
    (100, 4),
)

CORE_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
)

LN4 = math.log(4.0)
TRAIN_LOG_FILENAME = "log.jsonl"


def _safe_ce(ce: float) -> float:
    """Replace missing/NaN/non-positive collision energies with finite 35.0 eV."""
    val = float(ce)
    return val if (math.isfinite(val) and val > 0.0) else 35.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------------- sparse 0.01 Da differentiable loss


def sparse_hybrid_similarity_batch(
    pred_mz: torch.Tensor,         # [B, P] float64/float32
    pred_it: torch.Tensor,         # [B, P] float32 (requires_grad)
    pred_valid: torch.Tensor,      # [B, P] bool
    targ_mz: torch.Tensor,         # [B, T] float32
    targ_it: torch.Tensor,         # [B, T] float32
    targ_valid: torch.Tensor,      # [B, T] bool
    cut_mz: torch.Tensor,          # [B] float32 upper m/z cutoff
    entropy_weight: float = 0.5,
    bin_scale: float = 100.0,      # 0.01 Da bins for unmatched predicted peaks
    tol_da: float = 0.01,
    tol_ppm: float = 15.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable tolerance-matched sqrt-cosine + Li et al. (2021) weighted spectral entropy similarity.

    Matches predicted peaks to target peaks by exact mass tolerance `max(tol_da, tol_ppm * 1e-6 * targ_mz)`
    (eliminating 0.01 Da floor bin-boundary misses), scatters matched predictions onto their nearest
    target peak slot, and hashes only unmatched predicted peaks into 0.01 Da bins.
    Uses `eps = 1e-8` so sqrt/log gradients stay strictly finite and bounded.
    Returns `(hybrid, cosine, entropy)` each of shape `[B]`.
    """
    device = pred_it.device
    b_size = int(pred_it.shape[0])
    max_t = int(targ_mz.shape[1])
    max_bins = 200000  # > 1500 * 100
    key_stride = max_t + max_bins

    p_mask = pred_valid & (pred_mz > 10.0) & (pred_mz <= cut_mz[:, None])
    t_mask = targ_valid & (targ_mz > 10.0) & (targ_mz <= cut_mz[:, None]) & (targ_it > 0.0)

    if (not p_mask.any()) or (not t_mask.any()):
        z = pred_it.sum() * 0.0 + torch.zeros(b_size, device=device, dtype=torch.float32)
        return z, z, z

    # Exact tolerance matching [B, P, T] -> nearest target peak within max(tol_da, tol_ppm * 1e-6 * targ_mz)
    pmz_f = pred_mz.float()
    tmz_f = targ_mz.float()
    tol = torch.clamp(float(tol_ppm) * 1e-6 * tmz_f, min=float(tol_da))  # [B, T]
    diff = torch.abs(pmz_f.unsqueeze(2) - tmz_f.unsqueeze(1))            # [B, P, T]
    in_tol = p_mask.unsqueeze(2) & t_mask.unsqueeze(1) & (diff <= tol.unsqueeze(1))
    inf_fill = torch.full_like(diff, float("inf"))
    min_d, best_t = torch.where(in_tol, diff, inf_fill).min(dim=2)       # [B, P]
    matched = torch.isfinite(min_d)

    p_b, p_j = p_mask.nonzero(as_tuple=True)
    t_b, t_j = t_mask.nonzero(as_tuple=True)

    p_vals = pred_it[p_b, p_j].clamp(min=0.0)
    p_is_m = matched[p_b, p_j]
    p_bt = best_t[p_b, p_j]
    p_unm_bins = torch.floor(pmz_f[p_b, p_j] * bin_scale).long().clamp(0, max_bins - 1)
    p_slot = torch.where(p_is_m, p_bt, p_unm_bins + max_t)
    p_keys = p_b * key_stride + p_slot

    t_vals = targ_it[t_b, t_j].clamp(min=0.0)
    t_keys = t_b * key_stride + t_j

    all_keys = torch.cat([p_keys, t_keys], dim=0)
    uniq_keys, inv = torch.unique(all_keys, return_inverse=True)
    n_u = int(uniq_keys.numel())
    n_p = int(p_keys.numel())

    u_batch = torch.div(uniq_keys, key_stride, rounding_mode="floor")
    u_p = torch.zeros(n_u, device=device, dtype=torch.float32)
    u_t = torch.zeros(n_u, device=device, dtype=torch.float32)
    u_p.scatter_add_(0, inv[:n_p], p_vals)
    u_t.scatter_add_(0, inv[n_p:], t_vals)

    # 1) Sqrt-intensity cosine per batch item (eps=1e-8 keeps d/du sqrt(u+eps) bounded <= 5000)
    eps = 1e-8
    sp = torch.sqrt(u_p + eps) - math.sqrt(eps)
    st = torch.sqrt(u_t + eps) - math.sqrt(eps)
    dot = torch.zeros(b_size, device=device, dtype=torch.float32).scatter_add_(0, u_batch, sp * st)
    np2 = torch.zeros(b_size, device=device, dtype=torch.float32).scatter_add_(0, u_batch, sp * sp)
    nt2 = torch.zeros(b_size, device=device, dtype=torch.float32).scatter_add_(0, u_batch, st * st)
    cos = dot / (torch.sqrt(np2.clamp(min=eps)) * torch.sqrt(nt2.clamp(min=eps)))
    has_t = nt2 > 1e-8
    cos = torch.where(has_t, cos.clamp(0.0, 1.0), torch.zeros_like(cos))

    # 2) Weighted spectral entropy similarity (Li et al. 2021)
    def _weighted_probs(u_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tot = torch.zeros(b_size, device=device, dtype=torch.float32).scatter_add_(0, u_batch, u_x).clamp(min=eps)
        prob = u_x / tot[u_batch]
        ent_term = torch.where(prob > eps, -prob * torch.log(prob.clamp(min=eps)), torch.zeros_like(prob))
        s_ent = torch.zeros(b_size, device=device, dtype=torch.float32).scatter_add_(0, u_batch, ent_term)
        w = torch.where(s_ent < 3.0, 0.25 + 0.25 * s_ent, torch.ones_like(s_ent)).detach()
        w_u = w[u_batch]
        pw = torch.where(prob > eps, torch.pow(prob.clamp(min=eps), w_u), torch.zeros_like(prob))
        wtot = torch.zeros(b_size, device=device, dtype=torch.float32).scatter_add_(0, u_batch, pw).clamp(min=eps)
        return pw / wtot[u_batch], tot > 1e-7

    pa_u, ok_p = _weighted_probs(u_p)
    pb_u, ok_t = _weighted_probs(u_t)
    ab_u = pa_u + pb_u

    def _xlogx(x: torch.Tensor) -> torch.Tensor:
        return torch.where(x > eps, x * torch.log(x.clamp(min=eps)), torch.zeros_like(x))

    ent_contrib = _xlogx(ab_u) - _xlogx(pa_u) - _xlogx(pb_u)
    ent_sim = torch.zeros(b_size, device=device, dtype=torch.float32).scatter_add_(0, u_batch, ent_contrib) / LN4
    ent_sim = torch.where(ok_p & ok_t, ent_sim.clamp(0.0, 1.0), torch.zeros_like(ent_sim))

    hyb = (1.0 - float(entropy_weight)) * cos + float(entropy_weight) * ent_sim
    return hyb, cos, ent_sim


# --------------------------------------------------------------------------------------------- fast MAGMa-style DAG tree annotator for Stage 1 (gen)


def annotate_gen_tree(
    info: dict[str, Any],
    adduct: str,
    peak_mzs: np.ndarray,
    peak_its: np.ndarray,
    *,
    precursor_mz: float | None = None,
    max_depth: int = 2,
    max_frags_per_depth: int = 36,
    max_leaf_negatives: int = 4,
    min_intensity: float = 0.005,
    tol_da: float = 0.015,
    tol_ppm: float = 20.0,
) -> list[dict[str, Any]]:
    """Fast breadth-first atom-removal tree annotator for multi-adduct `IcebergGen` supervision.

    Filters noise (`it < 0.005`) and precursor peaks (`mz > precursor_mz - ION_LOSS - 1.5`),
    enumerates connected fragments up to `max_depth`, marks parent -> child `atoms_pulled` targets
    along every explained fragmentation path, AND includes up to `max_leaf_negatives` explained
    non-expanding leaf nodes with all-zero targets so `IcebergGen` learns realistic stopping probabilities.
    """
    natoms = int(info["natoms"])
    if natoms < 2 or len(peak_mzs) == 0:
        return []
    pmz_raw = np.asarray(peak_mzs, dtype=np.float64)
    pit_raw = np.asarray(peak_its, dtype=np.float64)
    ok = np.isfinite(pmz_raw) & np.isfinite(pit_raw) & (pit_raw >= float(min_intensity))
    if precursor_mz is not None and math.isfinite(float(precursor_mz)):
        cut = max(20.0, float(precursor_mz) - sim_mod.ION_LOSS.get(adduct, 0.0) - sim_mod.BELOW_PRECURSOR)
        ok &= (pmz_raw <= cut)
    pmz_f = pmz_raw[ok]
    pit_f = pit_raw[ok]
    if len(pmz_f) == 0:
        return []

    adj: list[list[tuple[int, int]]] = [[] for _ in range(natoms)]
    for (u, v), bt in zip(info["bonds"], info["bond_types"]):
        adj[int(u)].append((int(v), int(bt)))
        adj[int(v)].append((int(u), int(bt)))

    norm_add = C.normalize_iceberg_adduct(adduct)
    shift_add = C.ion2mass[norm_add]
    shift_unsh = -C.ELECTRON_MASS if C.is_positive_adduct(norm_add) else C.ELECTRON_MASS
    h_mass = C.ELEMENT_TO_MASS["H"]
    weights_h = info["atom_weights_h"]
    atom_hs = info["atom_hs"]

    # Keep top 40 strongest filtered fragment peaks for fast matching
    if len(pmz_f) > 40:
        keep = np.argsort(-pit_f)[:40]
        pmz = np.sort(pmz_f[keep])
    else:
        pmz = np.sort(pmz_f)

    def _matches_any_peak(base_mass: float, broken: int, frag_hs: int) -> bool:
        lo_k = -min(broken, frag_hs, C.MAX_BROKEN_BONDS)
        hi_k = min(broken, C.MAX_BROKEN_BONDS)
        # Allow +1 / -1 on unshifted channel for adduct loss
        lo_u = max(-C.MAX_BROKEN_BONDS, min(lo_k, -1 if not C.is_positive_adduct(norm_add) else lo_k))
        hi_u = min(C.MAX_BROKEN_BONDS, max(hi_k, 1 if C.is_positive_adduct(norm_add) else hi_k))
        for shift, a_k, b_k in ((shift_add, lo_k, hi_k), (shift_unsh, lo_u, hi_u)):
            for k in range(a_k, b_k + 1):
                m = base_mass + shift + k * h_mass
                if m < 15.0:
                    continue
                tol = max(tol_da, tol_ppm * 1e-6 * m)
                idx = int(np.searchsorted(pmz, m - tol))
                if idx < len(pmz) and abs(pmz[idx] - m) <= tol:
                    return True
        return False

    def _components_after_remove(frag_bits: int, rem: int) -> list[tuple[int, int]]:
        rem_bit = 1 << rem
        template = frag_bits ^ rem_bit
        if template == 0:
            return []
        neigh = [(nb, bt) for nb, bt in adj[rem] if (template >> nb) & 1]
        if not neigh:
            return []
        visited = 0
        comps: list[tuple[int, int]] = []
        for nb, _ in neigh:
            if (visited >> nb) & 1:
                continue
            comp = 0
            stack = [nb]
            comp |= 1 << nb
            while stack:
                cur = stack.pop()
                for nxt, _ in adj[cur]:
                    bit = 1 << nxt
                    if (template & bit) and not (comp & bit):
                        comp |= bit
                        stack.append(nxt)
            visited |= comp
            # Require >= 2 heavy atoms per fragment (matching ICEBERG's connected_components)
            if comp.bit_count() >= 2:
                cut_bo = sum(bt for n2, bt in neigh if (comp >> n2) & 1)
                comps.append((comp, cut_bo))
        return comps

    root_bits = (1 << natoms) - 1
    nodes: dict[int, dict[str, Any]] = {
        root_bits: {
            "bits": root_bits,
            "broken": 0,
            "depth": 0,
            "parents": [],  # list of (parent_bits, removed_atom)
            "explained": True,
        }
    }
    frontier = [root_bits]

    for depth in range(max_depth):
        next_frontier: list[int] = []
        for f_bits in frontier:
            p_broken = nodes[f_bits]["broken"]
            # Iterate atoms present in fragment
            for a in range(natoms):
                if not ((f_bits >> a) & 1):
                    continue
                for c_bits, cut_bo in _components_after_remove(f_bits, a):
                    nb = min(C.MAX_BROKEN_BONDS, p_broken + cut_bo)
                    if c_bits not in nodes:
                        # Compute base mass & H count
                        bm = 0.0
                        fh = 0
                        tmp = c_bits
                        while tmp:
                            lsb = tmp & -tmp
                            idx = lsb.bit_length() - 1
                            bm += float(weights_h[idx])
                            fh += int(atom_hs[idx])
                            tmp ^= lsb
                        exp = _matches_any_peak(bm, nb, fh)
                        nodes[c_bits] = {
                            "bits": c_bits,
                            "broken": nb,
                            "depth": depth + 1,
                            "parents": [(f_bits, a)],
                            "explained": exp,
                        }
                        if exp or len(next_frontier) < max_frags_per_depth:
                            next_frontier.append(c_bits)
                    elif nodes[c_bits]["depth"] == depth + 1:
                        nodes[c_bits]["parents"].append((f_bits, a))
        # Prioritize explained fragments for deeper expansion
        next_frontier.sort(key=lambda b: (not nodes[b]["explained"], nodes[b]["broken"], -b.bit_count()))
        frontier = next_frontier[:max_frags_per_depth]

    # Propagate `explained` upward from explained leaves to ancestors
    by_depth = sorted(nodes.values(), key=lambda d: d["depth"], reverse=True)
    for nd in by_depth:
        if nd["explained"] and nd["depth"] > 0:
            for p_bits, _a in nd["parents"]:
                nodes[p_bits]["explained"] = True

    # Collect training examples for every explained parent node at depth < max_depth
    pulled_by_parent: dict[int, set[int]] = collections.defaultdict(set)
    for nd in nodes.values():
        if nd["explained"] and nd["depth"] > 0:
            for p_bits, a in nd["parents"]:
                if nodes[p_bits]["explained"] and nodes[p_bits]["depth"] < max_depth:
                    pulled_by_parent[p_bits].add(a)

    examples: list[dict[str, Any]] = []

    def _make_example(f_bits: int, pulled: set[int]) -> dict[str, Any]:
        nd = nodes[f_bits]
        atom_mask = np.array([(f_bits >> i) & 1 for i in range(natoms)], dtype=bool)
        kept_idx = np.flatnonzero(atom_mask)
        targ = np.array([1.0 if int(orig_i) in pulled else 0.0 for orig_i in kept_idx], dtype=np.float32)
        fvec = np.zeros(C.CHEM_ELEMENT_NUM, dtype=np.float32)
        for orig_i in kept_idx:
            fvec[C.element_to_ind[info["atom_symbols"][int(orig_i)]]] += 1.0
        fvec[C.element_to_ind["H"]] = float(info["atom_hs"][kept_idx].sum())
        return {
            "atom_mask": atom_mask,
            "broken": int(nd["broken"]),
            "targ": targ,
            "form_vec": fvec,
        }

    for p_bits, pulled in pulled_by_parent.items():
        if not pulled:
            continue
        examples.append(_make_example(p_bits, pulled))

    # Also include bounded explained non-expanding leaf fragments with all-zero targets so IcebergGen
    # learns stopping probabilities (not just positive expansion).
    if examples and max_leaf_negatives > 0:
        leaf_nodes = [
            nd for bits, nd in nodes.items()
            if nd["explained"] and nd["depth"] > 0 and bits not in pulled_by_parent
        ]
        leaf_nodes.sort(key=lambda d: (d["depth"], d["broken"], -d["bits"].bit_count()))
        for nd in leaf_nodes[: int(max_leaf_negatives)]:
            examples.append(_make_example(nd["bits"], set()))

    return examples


# Worker-local cache for Stage-1 parallel MAGMa tree annotation
_GEN_WORKER_CACHE: collections.OrderedDict[str, tuple[dict[str, Any], G.BatchedGraph]] = collections.OrderedDict()
_GEN_WORKER_CACHE_CAP = 12000


def _gen_worker_init(root_dir: str) -> None:
    """Spawned worker initializer: ensure repo root on sys.path, clamp torch to 1 thread, silence RDKit warnings."""
    if root_dir and root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    torch.set_num_threads(1)
    try:
        from rdkit import RDLogger

        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass


def _worker_get_mol(smi: str) -> tuple[dict[str, Any], G.BatchedGraph]:
    hit = _GEN_WORKER_CACHE.get(smi)
    if hit is not None:
        _GEN_WORKER_CACHE.move_to_end(smi)
        return hit
    info = C.mol_atom_info(smi)
    g = G.featurize_mol_graph(info, add_hs=True, embed_elem_group=True)
    _GEN_WORKER_CACHE[smi] = (info, g)
    if len(_GEN_WORKER_CACHE) > _GEN_WORKER_CACHE_CAP:
        _GEN_WORKER_CACHE.popitem(last=False)
    return info, g


def _annotate_gen_batch_worker(
    items: list[tuple[str, str, str, float, float, np.ndarray, np.ndarray]],
    timstof_conditioning: bool,
) -> dict[str, Any] | None:
    """Picklable worker function building a complete Stage-1 CPU batch off the GPU thread."""
    inst_map = C.instrument2onehot_pos_timstof if timstof_conditioning else C.instrument2onehot_pos
    root_graphs_l: list[G.BatchedGraph] = []
    frag_masks_l: list[torch.Tensor] = []
    frag_nnodes_l: list[int] = []
    ind_maps_l: list[int] = []
    brokens_l: list[int] = []
    targs_l: list[torch.Tensor] = []
    root_forms_l: list[np.ndarray] = []
    frag_forms_l: list[np.ndarray] = []
    adducts_l: list[int] = []
    insts_l: list[int] = []
    ces_l: list[float] = []
    is_msg_adduct_l: list[bool] = []

    for smi, ad, inst, ce, prec_mz, tmz, tit in items:
        info, rg = _worker_get_mol(smi)
        examples = annotate_gen_tree(
            info, ad, tmz, tit, precursor_mz=prec_mz, max_depth=2, max_frags_per_depth=24
        )
        if not examples:
            continue
        if len(examples) > 12:
            # Preserve mix of positive parents and leaf stopping examples
            pos_ex = [e for e in examples if float(e["targ"].sum()) > 0.0]
            neg_ex = [e for e in examples if float(e["targ"].sum()) == 0.0]
            examples = pos_ex[:9] + neg_ex[:3]
        mol_idx = len(root_graphs_l)
        root_graphs_l.append(rg)
        root_forms_l.append(info["root_form_vec"])
        norm_ad = C.normalize_iceberg_adduct(ad)
        adducts_l.append(C.ion2onehot_pos[norm_ad])
        insts_l.append(inst_map[C.normalize_iceberg_instrument(inst, timstof_conditioning)])
        ces_l.append(_safe_ce(ce))
        is_msg = norm_ad in ("[M+H]+", "[M+Na]+")
        for ex in examples:
            m = torch.from_numpy(ex["atom_mask"])
            frag_masks_l.append(m)
            frag_nnodes_l.append(int(m.sum().item()))
            ind_maps_l.append(mol_idx)
            brokens_l.append(int(ex["broken"]))
            targs_l.append(torch.from_numpy(ex["targ"]))
            frag_forms_l.append(ex["form_vec"])
            is_msg_adduct_l.append(is_msg)

    if not ind_maps_l:
        return None
    return {
        "root_base": G.batch_graphs(root_graphs_l),
        "ind_maps": torch.tensor(ind_maps_l, dtype=torch.long),
        "node_mask": torch.cat(frag_masks_l, dim=0),
        "nnodes_new": torch.tensor(frag_nnodes_l, dtype=torch.long),
        "broken_t": torch.tensor(brokens_l, dtype=torch.long),
        "ce_t": torch.tensor(ces_l, dtype=torch.float32),
        "add_t": torch.tensor(adducts_l, dtype=torch.long),
        "inst_t": torch.tensor(insts_l, dtype=torch.long),
        "rf_t": torch.from_numpy(np.stack(root_forms_l, axis=0)).float(),
        "ff_t": torch.from_numpy(np.stack(frag_forms_l, axis=0)).float(),
        "targ_pad": torch.nn.utils.rnn.pad_sequence(targs_l, batch_first=True),
        "msg_mask": torch.tensor(is_msg_adduct_l, dtype=torch.bool),
        "n_frags": len(ind_maps_l),
    }


# --------------------------------------------------------------------------------------------- dataset wrapper


class IcebergSpectrumTable:
    """In-memory compact store of `train_spectra.parquet` with size-bucketed adduct/timsTOF balanced sampling."""

    def __init__(
        self,
        parquet_path: Path,
        banned_keys_path: Path | None = None,
        max_rows: int | None = None,
    ) -> None:
        t0 = time.monotonic()
        tbl = pq.read_table(parquet_path)
        if max_rows is not None and tbl.num_rows > max_rows:
            # Keep balanced mix of train & val rows for quick smoke runs
            sp_arr = tbl.column("split").to_pylist()
            tr_i = [i for i, s in enumerate(sp_arr) if s == "train"][: max(1, int(max_rows * 0.8))]
            va_i = [i for i, s in enumerate(sp_arr) if s == "val"][: max(1, int(max_rows * 0.2))]
            keep_i = sorted(tr_i + va_i)
            tbl = tbl.take(keep_i)

        self.molecule_key = tbl.column("molecule_key").to_pylist()
        self.inchikey14 = tbl.column("inchikey14").to_pylist()
        self.smiles = tbl.column("iceberg_smiles").to_pylist()
        self.formula = tbl.column("formula").to_pylist()
        self.natoms = tbl.column("natoms").to_numpy().astype(np.int32)
        self.adduct = tbl.column("adduct").to_pylist()
        self.instrument = tbl.column("instrument").to_pylist()
        self.ingest_lib = tbl.column("ingest_lib").to_pylist()
        self.precursor_mz = tbl.column("precursor_mz").to_numpy().astype(np.float32)
        raw_ce = tbl.column("ce_ev").to_numpy().astype(np.float32)
        # Sanitize missing/NaN/non-positive CEs to 35.0 eV so training never hits OOD zero-norm merged CE
        self.ce_ev = np.where(np.isfinite(raw_ce) & (raw_ce > 0.0), raw_ce, np.float32(35.0))
        self.split = tbl.column("split").to_pylist()

        # Store peaks compactly as flat float32 arrays + offsets
        mz_col = tbl.column("mz").combine_chunks()
        it_col = tbl.column("intensity").combine_chunks()
        self.offsets = mz_col.offsets.to_numpy().astype(np.int64)
        self.mz_flat = mz_col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        self.it_flat = it_col.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)

        self.n = len(self.molecule_key)
        self.train_idx = np.array([i for i, s in enumerate(self.split) if s == "train"], dtype=np.int64)
        self.val_idx = np.array([i for i, s in enumerate(self.split) if s == "val"], dtype=np.int64)

        # Runtime zero-leakage check if ban list is provided
        if banned_keys_path is not None and banned_keys_path.is_file():
            banned = {ln.strip() for ln in banned_keys_path.read_text().splitlines() if ln.strip()}
            banned14 = {k[:14] for k in banned if len(k) >= 14}
            bad = sum(
                1
                for mk, ik in zip(self.molecule_key, self.inchikey14)
                if mk in banned or mk[:14] in banned14 or (ik and ik[:14] in banned14)
            )
            if bad:
                raise RuntimeError(f"ZERO-LEAKAGE VIOLATION in {parquet_path}: {bad} banned rows found!")

        # Bounded LRU cache of RDKit mol_atom_info + root BatchedGraph per canonical SMILES
        self._info_cache: collections.OrderedDict[str, tuple[dict[str, Any], G.BatchedGraph]] = collections.OrderedDict()
        self._cache_cap = 50000
        log(f"Loaded {self.n:,} spectra (train={len(self.train_idx):,}, val={len(self.val_idx):,}) in {time.monotonic()-t0:.1f}s")

    def get_mol(self, smi: str) -> tuple[dict[str, Any], G.BatchedGraph]:
        hit = self._info_cache.get(smi)
        if hit is not None:
            self._info_cache.move_to_end(smi)
            return hit
        info = C.mol_atom_info(smi)
        g = G.featurize_mol_graph(info, add_hs=True, embed_elem_group=True)
        self._info_cache[smi] = (info, g)
        if len(self._info_cache) > self._cache_cap:
            self._info_cache.popitem(last=False)
        return info, g

    def get_peaks(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = int(self.offsets[row]), int(self.offsets[row + 1])
        return self.mz_flat[a:b], self.it_flat[a:b]

    def build_train_weights(self, timstof_cap: float = 0.45, adduct_alpha: float = 0.5) -> np.ndarray:
        """Compute per-train-row sampling probabilities balancing adducts (boosting Na+/K+/NH4+/formate/Cl-)
        and capping `enveda-180` / timsTOF share so all adducts and instruments train evenly."""
        idx = self.train_idx
        if len(idx) == 0:
            return np.zeros(0, dtype=np.float64)
        ad_cnt = collections.Counter(self.adduct[i] for i in idx)
        # Tempered inverse-frequency adduct weight: count^(alpha - 1) so effective share ~ count^alpha
        ad_w = {a: float(c) ** (adduct_alpha - 1.0) for a, c in ad_cnt.items()}
        w = np.array([ad_w[self.adduct[i]] for i in idx], dtype=np.float64)

        # Cap enveda-180 share to prevent one synthetic library dominating timsTOF
        is_e180 = np.array([self.ingest_lib[i] == "enveda-180" for i in idx], dtype=bool)
        if is_e180.any() and (~is_e180).any():
            e_sum = float(w[is_e180].sum())
            o_sum = float(w[~is_e180].sum())
            cur_share = e_sum / (e_sum + o_sum)
            if cur_share > timstof_cap:
                scale = (timstof_cap / (1.0 - timstof_cap)) * (o_sum / max(e_sum, 1e-12))
                w[is_e180] *= scale

        # Mild 1.5x boost for non-enveda180 timsTOF natural products
        is_np_tims = np.array(
            [(self.instrument[i] == "timsTOF") and (self.ingest_lib[i] != "enveda-180") for i in idx],
            dtype=bool,
        )
        w[is_np_tims] *= 1.5
        w /= w.sum()
        return w

    def sample_size_bucketed_batch(
        self,
        rng: np.random.Generator,
        base_batch: int,
        probs: np.ndarray,
        bucket_indices: list[np.ndarray],
        bucket_probs: np.ndarray,
        bucket_row_cdfs: list[np.ndarray],
    ) -> tuple[np.ndarray, int]:
        """Pick one heavy-atom size bucket proportional to weight and sample `base_batch // div` rows in O(bs log N)."""
        bi = int(rng.choice(len(bucket_indices), p=bucket_probs))
        b_rows = bucket_indices[bi]
        div = SIZE_BUCKETS[bi][1]
        bs = max(1, min(len(b_rows), base_batch // div))
        cdf = bucket_row_cdfs[bi]
        u = rng.random(bs)
        pos = np.searchsorted(cdf, u, side="right")
        pos = np.minimum(pos, len(b_rows) - 1)
        chosen = b_rows[pos]
        return chosen.astype(np.int64), bs

    def prepare_buckets(self, train_probs: np.ndarray) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
        idx = self.train_idx
        ha = self.natoms[idx]
        b_id = np.full(len(idx), len(SIZE_BUCKETS) - 1, dtype=np.int32)
        for k in range(len(SIZE_BUCKETS) - 1, -1, -1):
            b_id[ha <= SIZE_BUCKETS[k][0]] = k
        b_rows, b_w, b_cdfs = [], [], []
        for k in range(len(SIZE_BUCKETS)):
            m = b_id == k
            if not m.any():
                b_rows.append(np.zeros(0, dtype=np.int64))
                b_w.append(0.0)
                b_cdfs.append(np.zeros(0, dtype=np.float64))
            else:
                rows_k = idx[m]
                pk = train_probs[m]
                s = float(pk.sum())
                b_rows.append(rows_k)
                b_w.append(s)
                cdf = np.cumsum(pk / s, dtype=np.float64)
                cdf[-1] = 1.0
                b_cdfs.append(cdf)
        bw = np.array(b_w, dtype=np.float64)
        bw /= bw.sum()
        return b_rows, bw, b_cdfs

    def has_fragment_peak(self, row: int, min_intensity: float = 0.005) -> bool:
        tmz, tit = self.get_peaks(row)
        if len(tmz) == 0:
            return False
        cut = max(20.0, float(self.precursor_mz[row]) - sim_mod.ION_LOSS.get(self.adduct[row], 0.0) - sim_mod.BELOW_PRECURSOR)
        return bool(np.any((tit >= min_intensity) & (tmz > 10.0) & (tmz <= cut)))


def load_decoy_map(path: Path | None) -> dict[str, list[tuple[str, str]]]:
    if path is None or not path.is_file():
        return {}
    tbl = pq.read_table(path, columns=["formula", "molecule_key", "iceberg_smiles"])
    out: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    for fm, mk, smi in zip(
        tbl.column("formula").to_pylist(),
        tbl.column("molecule_key").to_pylist(),
        tbl.column("iceberg_smiles").to_pylist(),
    ):
        out[fm].append((mk, smi))
    return out


# --------------------------------------------------------------------------------------------- batch collation & evaluation


def _collate_targets(table: IcebergSpectrumTable, rows: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    b = len(rows)
    pks = [table.get_peaks(int(r)) for r in rows]
    max_t = max((len(m) for m, _ in pks), default=1)
    max_t = max(max_t, 1)
    t_mz = torch.zeros((b, max_t), dtype=torch.float32)
    t_it = torch.zeros((b, max_t), dtype=torch.float32)
    t_val = torch.zeros((b, max_t), dtype=torch.bool)
    cut_frag = torch.zeros(b, dtype=torch.float32)
    cut_full = torch.zeros(b, dtype=torch.float32)
    for i, (r, (mz, it)) in enumerate(zip(rows, pks)):
        n = len(mz)
        if n > 0:
            t_mz[i, :n] = torch.from_numpy(mz.copy())
            t_it[i, :n] = torch.from_numpy(it.copy())
            t_val[i, :n] = True
        pmz = float(table.precursor_mz[int(r)])
        ad = table.adduct[int(r)]
        cut_frag[i] = max(20.0, pmz - sim_mod.ION_LOSS.get(ad, 0.0) - sim_mod.BELOW_PRECURSOR)
        cut_full[i] = pmz + 0.05
    return {
        "targ_mz": t_mz.to(device),
        "targ_it": t_it.to(device),
        "targ_valid": t_val.to(device),
        "cut_frag": cut_frag.to(device),
        "cut_full": cut_full.to(device),
    }


@torch.no_grad()
def evaluate_val(
    model: IcebergJoint,
    table: IcebergSpectrumTable,
    val_rows: np.ndarray,
    *,
    device: torch.device,
    max_nodes: int = 80,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate downstream fragment-only `hybrid (0.5 cosine + 0.5 weighted entropy)` on `split == 'val'`."""
    model.eval()
    by_adduct: dict[str, list[float]] = collections.defaultdict(list)
    by_inst: dict[str, list[float]] = collections.defaultdict(list)
    all_hyb: list[float] = []
    all_cos: list[float] = []
    all_ent: list[float] = []

    # Sort val rows by natoms for clean batching
    order = val_rows[np.argsort(table.natoms[val_rows])]
    for start in range(0, len(order), batch_size):
        b_rows = order[start : start + batch_size]
        mols = [table.get_mol(table.smiles[int(r)]) for r in b_rows]
        infos = [x[0] for x in mols]
        graphs = [x[1] for x in mols]
        evs = [_safe_ce(table.ce_ev[int(r)]) for r in b_rows]
        adds = [table.adduct[int(r)] for r in b_rows]
        insts = [table.instrument[int(r)] for r in b_rows]
        with torch.autocast(device_type=device.type, enabled=False):
            preds = model.predict_batch(
                infos, evs, adds, insts, max_nodes=max_nodes, device=device, root_graphs_cpu=graphs
            )
        for r, pr in zip(b_rows, preds):
            r = int(r)
            ad = table.adduct[r]
            inst = table.instrument[r]
            pmz = float(table.precursor_mz[r])
            tmz, tit = table.get_peaks(r)
            # Build measured query spectrum matching downstream exact preprocessing
            cut = pmz - sim_mod.ION_LOSS.get(ad, 0.0) - sim_mod.BELOW_PRECURSOR
            ok = (tit >= sim_mod.FLOOR) & (tmz <= cut)
            if not ok.any():
                continue
            mmz = tmz[ok].astype(np.float64)
            mit = tit[ok].astype(np.float64)
            if len(mmz) > sim_mod.MEASURED_TOP:
                top_o = np.sort(np.argsort(-mit, kind="stable")[: sim_mod.MEASURED_TOP])
                mmz, mit = mmz[top_o], mit[top_o]
            mw = np.sqrt(mit)
            mn = float(np.linalg.norm(mw))
            if mn <= 0.0:
                continue
            mw = mw / mn
            smz, sit = merge_rows(pr["rows_mz"], pr["rows_intensity"], UPPER_LIMIT, MERGE_NUM_BINS)
            c_v = sim_mod.cosine(cut, mmz, mw, smz, sit)
            e_v = sim_mod.entropy_similarity(cut, mmz, mw, smz, sit)
            h_v = 0.5 * c_v + 0.5 * e_v
            all_hyb.append(h_v)
            all_cos.append(c_v)
            all_ent.append(e_v)
            by_adduct[ad].append(h_v)
            by_inst[inst].append(h_v)

    per_adduct = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_adduct.items()) if v}
    per_inst = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_inst.items()) if v}
    core_vals = [per_adduct[a] for a in CORE_ADDUCTS if a in per_adduct]
    macro_core = float(np.mean(core_vals)) if core_vals else (float(np.mean(all_hyb)) if all_hyb else 0.0)
    overall_hyb = float(np.mean(all_hyb)) if all_hyb else 0.0
    tims_hyb = per_inst.get("timsTOF", overall_hyb)
    # Selection score balances macro-adduct coverage (especially Na+/K+/neg) and timsTOF fidelity
    selection_score = 0.50 * macro_core + 0.30 * tims_hyb + 0.20 * overall_hyb
    return {
        "n_eval": len(all_hyb),
        "overall_hybrid": round(overall_hyb, 5),
        "overall_cosine": round(float(np.mean(all_cos)) if all_cos else 0.0, 5),
        "overall_entropy": round(float(np.mean(all_ent)) if all_ent else 0.0, 5),
        "macro_core_adducts": round(macro_core, 5),
        "timstof_hybrid": round(tims_hyb, 5),
        "selection_score": round(selection_score, 5),
        "by_adduct": per_adduct,
        "by_instrument": per_inst,
    }


def select_val_subset(table: IcebergSpectrumTable, max_per_adduct: int = 160, seed: int = 42) -> np.ndarray:
    """Select deterministic adduct-stratified validation subset from `split == 'val'`."""
    rng = np.random.default_rng(seed)
    by_ad: dict[str, list[int]] = collections.defaultdict(list)
    for r in table.val_idx.tolist():
        by_ad[table.adduct[r]].append(r)
    picked: list[int] = []
    for ad in sorted(by_ad):
        arr = np.array(by_ad[ad], dtype=np.int64)
        if len(arr) > max_per_adduct:
            arr = rng.choice(arr, size=max_per_adduct, replace=False)
        picked.extend(arr.tolist())
    return np.array(sorted(picked), dtype=np.int64)


# --------------------------------------------------------------------------------------------- stage step functions


def _pack_gen_items(table: IcebergSpectrumTable, rows: np.ndarray) -> list[tuple[str, str, str, float, float, np.ndarray, np.ndarray]]:
    out = []
    for r in rows.tolist():
        tmz, tit = table.get_peaks(r)
        out.append((
            table.smiles[r],
            table.adduct[r],
            table.instrument[r],
            _safe_ce(table.ce_ev[r]),
            float(table.precursor_mz[r]),
            tmz.copy(),
            tit.copy(),
        ))
    return out


def step_gen_from_prepared(
    model: IcebergJoint,
    teacher_gen: torch.nn.Module | None,
    prep: dict[str, Any] | None,
    device: torch.device,
    distill_weight: float = 0.25,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Run GPU forward+loss for Stage 1 (`IcebergGen`) from a pre-annotated CPU batch."""
    if prep is None or prep["n_frags"] == 0:
        return None, {"n_frags": 0}

    root_base = prep["root_base"].to(device)
    ind_maps = prep["ind_maps"].to(device)
    rep_roots, _, _ = G.slice_batched_graph(root_base, ind_maps)
    node_mask = prep["node_mask"].to(device)
    nnodes_new = prep["nnodes_new"].to(device)
    frag_base = G.batched_mask_subgraph(rep_roots, node_mask, nnodes_new)

    if model.gen.pe_embed_k > 0:
        r_pe = G.random_walk_pe(root_base, model.gen.pe_embed_k)
        f_pe = G.random_walk_pe(frag_base, model.gen.pe_embed_k)
        root_in = root_base.clone_with_h(torch.cat([root_base.h, r_pe], dim=-1))
        frag_in = frag_base.clone_with_h(torch.cat([frag_base.h, f_pe], dim=-1))
    else:
        root_in, frag_in = root_base, frag_base

    broken_t = prep["broken_t"].to(device)
    ce_t = prep["ce_t"].to(device)
    add_t = prep["add_t"].to(device)
    inst_t = prep["inst_t"].to(device)
    rf_t = prep["rf_t"].to(device)
    ff_t = prep["ff_t"].to(device)
    targ_pad = prep["targ_pad"].to(device)

    logits = model.gen.forward_logits(
        frag_in, root_in, ind_maps, broken_t, ce_t,
        adducts=add_t, instruments=inst_t, root_forms=rf_t, frag_forms=ff_t,
    )
    valid = torch.arange(logits.shape[1], device=device)[None, :] < nnodes_new[:, None]
    bce = F.binary_cross_entropy_with_logits(logits, targ_pad, reduction="none")
    # Mild positive-class boost (2x) because leaving atoms are sparse
    pw = 1.0 + targ_pad
    loss_bce = (bce * pw * valid.float()).sum() / valid.float().sum().clamp(min=1.0)

    loss_distill = logits.sum() * 0.0
    if teacher_gen is not None and distill_weight > 0.0:
        msg_mask = prep["msg_mask"].to(device)
        if msg_mask.any():
            with torch.no_grad():
                t_logits = teacher_gen.forward_logits(
                    frag_in, root_in, ind_maps, broken_t, ce_t,
                    adducts=add_t, instruments=inst_t, root_forms=rf_t, frag_forms=ff_t,
                )
                t_probs = torch.sigmoid(t_logits)
            d_mask = valid & msg_mask[:, None]
            d_bce = F.binary_cross_entropy_with_logits(logits, t_probs, reduction="none")
            loss_distill = (d_bce * d_mask.float()).sum() / d_mask.float().sum().clamp(min=1.0)

    total = loss_bce + float(distill_weight) * loss_distill
    return total, {
        "n_frags": int(prep["n_frags"]),
        "loss_bce": float(loss_bce.item()),
        "loss_distill": float(loss_distill.item()),
    }


def step_gen(
    model: IcebergJoint,
    teacher_gen: torch.nn.Module | None,
    table: IcebergSpectrumTable,
    rows: np.ndarray,
    device: torch.device,
    distill_weight: float = 0.25,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Synchronous Stage 1 (`IcebergGen`) step using `table`'s in-process mol cache."""
    inst_map = C.instrument2onehot_pos_timstof if model.gen.timstof_conditioning else C.instrument2onehot_pos
    root_graphs_l: list[G.BatchedGraph] = []
    frag_masks_l: list[torch.Tensor] = []
    frag_nnodes_l: list[int] = []
    ind_maps_l: list[int] = []
    brokens_l: list[int] = []
    targs_l: list[torch.Tensor] = []
    root_forms_l: list[np.ndarray] = []
    frag_forms_l: list[np.ndarray] = []
    adducts_l: list[int] = []
    insts_l: list[int] = []
    ces_l: list[float] = []
    is_msg_adduct_l: list[bool] = []

    for r in rows.tolist():
        smi = table.smiles[r]
        ad = table.adduct[r]
        inst = table.instrument[r]
        ce = _safe_ce(table.ce_ev[r])
        prec_mz = float(table.precursor_mz[r])
        info, rg = table.get_mol(smi)
        tmz, tit = table.get_peaks(r)
        examples = annotate_gen_tree(
            info, ad, tmz, tit, precursor_mz=prec_mz, max_depth=2, max_frags_per_depth=24
        )
        if not examples:
            continue
        if len(examples) > 12:
            pos_ex = [e for e in examples if float(e["targ"].sum()) > 0.0]
            neg_ex = [e for e in examples if float(e["targ"].sum()) == 0.0]
            examples = pos_ex[:9] + neg_ex[:3]
        mol_idx = len(root_graphs_l)
        root_graphs_l.append(rg)
        root_forms_l.append(info["root_form_vec"])
        norm_ad = C.normalize_iceberg_adduct(ad)
        adducts_l.append(C.ion2onehot_pos[norm_ad])
        insts_l.append(inst_map[C.normalize_iceberg_instrument(inst, model.gen.timstof_conditioning)])
        ces_l.append(ce)
        is_msg = norm_ad in ("[M+H]+", "[M+Na]+")
        for ex in examples:
            m = torch.from_numpy(ex["atom_mask"])
            frag_masks_l.append(m)
            frag_nnodes_l.append(int(m.sum().item()))
            ind_maps_l.append(mol_idx)
            brokens_l.append(int(ex["broken"]))
            targs_l.append(torch.from_numpy(ex["targ"]))
            frag_forms_l.append(ex["form_vec"])
            is_msg_adduct_l.append(is_msg)

    if not ind_maps_l:
        return None, {"n_frags": 0}
    prep = {
        "root_base": G.batch_graphs(root_graphs_l),
        "ind_maps": torch.tensor(ind_maps_l, dtype=torch.long),
        "node_mask": torch.cat(frag_masks_l, dim=0),
        "nnodes_new": torch.tensor(frag_nnodes_l, dtype=torch.long),
        "broken_t": torch.tensor(brokens_l, dtype=torch.long),
        "ce_t": torch.tensor(ces_l, dtype=torch.float32),
        "add_t": torch.tensor(adducts_l, dtype=torch.long),
        "inst_t": torch.tensor(insts_l, dtype=torch.long),
        "rf_t": torch.from_numpy(np.stack(root_forms_l, axis=0)).float(),
        "ff_t": torch.from_numpy(np.stack(frag_forms_l, axis=0)).float(),
        "targ_pad": torch.nn.utils.rnn.pad_sequence(targs_l, batch_first=True),
        "msg_mask": torch.tensor(is_msg_adduct_l, dtype=torch.bool),
        "n_frags": len(ind_maps_l),
    }
    return step_gen_from_prepared(model, teacher_gen, prep, device, distill_weight=distill_weight)


def step_inten(
    model: IcebergJoint,
    table: IcebergSpectrumTable,
    rows: np.ndarray,
    device: torch.device,
    *,
    max_nodes: int = 80,
    entropy_weight: float = 0.5,
    frag_focus: float = 0.70,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One forward+loss step for Stage 2 (`IcebergInten`) on `IcebergGen`'s exact predicted DAGs."""
    mols = [table.get_mol(table.smiles[int(r)]) for r in rows]
    infos = [x[0] for x in mols]
    graphs = [x[1] for x in mols]
    evs = [_safe_ce(table.ce_ev[int(r)]) for r in rows]
    adds = [table.adduct[int(r)] for r in rows]
    insts = [table.instrument[int(r)] for r in rows]

    with torch.no_grad():
        frag_preds, root_base = model.gen.predict_batch(
            infos, evs, adds, insts, max_nodes=max_nodes, device=device, root_graphs_cpu=graphs
        )
    inten_in = build_inten_inputs_from_dag(frag_preds, root_base, adds, max_broken=model.inten.broken_clamp)
    inst_map = C.instrument2onehot_pos_timstof if model.inten.timstof_conditioning else C.instrument2onehot_pos
    add_t = torch.tensor([C.ion2onehot_pos[C.normalize_iceberg_adduct(a)] for a in adds], device=device, dtype=torch.long)
    inst_t = torch.tensor(
        [inst_map[C.normalize_iceberg_instrument(i, model.inten.timstof_conditioning)] for i in insts],
        device=device, dtype=torch.long,
    )
    ce_t = torch.tensor(evs, device=device, dtype=torch.float32)

    out = model.inten(
        frag_graphs=inten_in["frag_graphs"],
        root_graphs=inten_in["root_graphs"],
        ind_maps=inten_in["ind_maps"],
        num_frags=inten_in["num_frags"],
        broken=inten_in["broken"],
        collision_engs=ce_t,
        adducts=add_t if model.inten.embed_adduct else None,
        instruments=inst_t if model.inten.embed_instrument else None,
        max_add_hs=inten_in["max_add_hs"],
        max_remove_hs=inten_in["max_remove_hs"],
        masses=inten_in["masses"],
        root_forms=inten_in["root_forms"],
        frag_forms=inten_in["frag_forms"],
    )

    b_size = len(rows)
    masses = inten_in["masses"]
    if not model.inten.include_unshifted_mz:
        masses = masses[:, :, :1, :].contiguous()
    p_mz = masses.reshape(b_size, -1)
    p_it = out["output"][:, :, 0, :].reshape(b_size, -1)
    p_val = out["valid_pos"][:, :, 0, :].reshape(b_size, -1)

    targs = _collate_targets(table, rows, device)
    hyb_frag, cos_frag, ent_frag = sparse_hybrid_similarity_batch(
        p_mz, p_it, p_val,
        targs["targ_mz"], targs["targ_it"], targs["targ_valid"],
        targs["cut_frag"], entropy_weight=entropy_weight,
    )
    hyb_full, _, _ = sparse_hybrid_similarity_batch(
        p_mz, p_it, p_val,
        targs["targ_mz"], targs["targ_it"], targs["targ_valid"],
        targs["cut_full"], entropy_weight=entropy_weight,
    )

    # Mask out spectra that have no fragment peaks below cut_frag from fragment loss
    has_frag_peaks = (targs["targ_valid"] & (targs["targ_mz"] <= targs["cut_frag"][:, None])).any(dim=1)
    loss_full = (1.0 - hyb_full).mean()
    if has_frag_peaks.any():
        loss_frag = (1.0 - hyb_frag[has_frag_peaks]).mean()
        loss = float(frag_focus) * loss_frag + (1.0 - float(frag_focus)) * loss_full
    else:
        loss = loss_full

    return loss, {
        "loss": float(loss.item()),
        "hyb_frag": float(hyb_frag[has_frag_peaks].mean().item()) if has_frag_peaks.any() else 0.0,
        "cos_frag": float(cos_frag[has_frag_peaks].mean().item()) if has_frag_peaks.any() else 0.0,
        "ent_frag": float(ent_frag[has_frag_peaks].mean().item()) if has_frag_peaks.any() else 0.0,
        "hyb_full": float(hyb_full.mean().item()),
    }


def step_contr(
    model: IcebergJoint,
    table: IcebergSpectrumTable,
    decoy_map: dict[str, list[tuple[str, str]]],
    rows: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
    *,
    k_decoys: int = 5,
    tau: float = 0.06,
    contr_weight: float = 0.5,
    max_nodes: int = 80,
    entropy_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One forward+loss step for Stage 3 (`contr`): spectral fidelity + exact-formula isomer InfoNCE."""
    # Assemble (true + up to k_decoys) per anchor spectrum
    flat_infos, flat_graphs, flat_evs, flat_adds, flat_insts = [], [], [], [], []
    group_sizes: list[int] = []
    kept_rows: list[int] = []

    for r in rows.tolist():
        if not table.has_fragment_peak(r):
            continue
        mk = table.molecule_key[r]
        fm = table.formula[r]
        cands = [s for k, s in decoy_map.get(fm, ()) if k != mk]
        if not cands:
            continue
        k_use = min(int(k_decoys), len(cands))
        dec_smis = [cands[int(j)] for j in rng.choice(len(cands), size=k_use, replace=False)]
        all_smis = [table.smiles[r]] + dec_smis
        ev = _safe_ce(table.ce_ev[r])
        ad = table.adduct[r]
        inst = table.instrument[r]
        for s in all_smis:
            inf, gr = table.get_mol(s)
            flat_infos.append(inf)
            flat_graphs.append(gr)
            flat_evs.append(ev)
            flat_adds.append(ad)
            flat_insts.append(inst)
        group_sizes.append(1 + k_use)
        kept_rows.append(r)

    if not kept_rows:
        return step_inten(model, table, rows, device, max_nodes=max_nodes, entropy_weight=entropy_weight)

    with torch.no_grad():
        frag_preds, root_base = model.gen.predict_batch(
            flat_infos, flat_evs, flat_adds, flat_insts, max_nodes=max_nodes, device=device, root_graphs_cpu=flat_graphs
        )
    inten_in = build_inten_inputs_from_dag(frag_preds, root_base, flat_adds, max_broken=model.inten.broken_clamp)
    inst_map = C.instrument2onehot_pos_timstof if model.inten.timstof_conditioning else C.instrument2onehot_pos
    add_t = torch.tensor([C.ion2onehot_pos[C.normalize_iceberg_adduct(a)] for a in flat_adds], device=device, dtype=torch.long)
    inst_t = torch.tensor(
        [inst_map[C.normalize_iceberg_instrument(i, model.inten.timstof_conditioning)] for i in flat_insts],
        device=device, dtype=torch.long,
    )
    ce_t = torch.tensor(flat_evs, device=device, dtype=torch.float32)

    out = model.inten(
        frag_graphs=inten_in["frag_graphs"],
        root_graphs=inten_in["root_graphs"],
        ind_maps=inten_in["ind_maps"],
        num_frags=inten_in["num_frags"],
        broken=inten_in["broken"],
        collision_engs=ce_t,
        adducts=add_t if model.inten.embed_adduct else None,
        instruments=inst_t if model.inten.embed_instrument else None,
        max_add_hs=inten_in["max_add_hs"],
        max_remove_hs=inten_in["max_remove_hs"],
        masses=inten_in["masses"],
        root_forms=inten_in["root_forms"],
        frag_forms=inten_in["frag_forms"],
    )

    n_flat = len(flat_infos)
    masses = inten_in["masses"]
    if not model.inten.include_unshifted_mz:
        masses = masses[:, :, :1, :].contiguous()
    p_mz = masses.reshape(n_flat, -1)
    p_it = out["output"][:, :, 0, :].reshape(n_flat, -1)
    p_val = out["valid_pos"][:, :, 0, :].reshape(n_flat, -1)

    # Expand anchor targets to match each group's candidates
    rep_rows = np.array([r for r, gs in zip(kept_rows, group_sizes) for _ in range(gs)], dtype=np.int64)
    targs = _collate_targets(table, rep_rows, device)
    hyb_frag, _, _ = sparse_hybrid_similarity_batch(
        p_mz, p_it, p_val,
        targs["targ_mz"], targs["targ_it"], targs["targ_valid"],
        targs["cut_frag"], entropy_weight=entropy_weight,
    )
    has_frag_row = (targs["targ_valid"] & (targs["targ_mz"] <= targs["cut_frag"][:, None])).any(dim=1)

    # Full-spectrum stabilizer on true anchor molecules only so Stage 3 never drifts full-spectrum calibration
    pos_offsets = []
    off_tmp = 0
    for gs in group_sizes:
        pos_offsets.append(off_tmp)
        off_tmp += gs
    pos_idx_t = torch.tensor(pos_offsets, device=device, dtype=torch.long)
    hyb_full_pos, _, _ = sparse_hybrid_similarity_batch(
        p_mz[pos_idx_t], p_it[pos_idx_t], p_val[pos_idx_t],
        targs["targ_mz"][pos_idx_t], targs["targ_it"][pos_idx_t], targs["targ_valid"][pos_idx_t],
        targs["cut_full"][pos_idx_t], entropy_weight=entropy_weight,
    )

    # Compute InfoNCE per group (index 0 is true molecule) + spectral fidelity on true molecules with fragment peaks
    pos_sims = []
    ce_losses = []
    top1_hits = []
    offset = 0
    for gs in group_sizes:
        if bool(has_frag_row[offset].item()):
            g_sim = hyb_frag[offset : offset + gs]
            pos_sims.append(g_sim[0])
            logits_g = g_sim / float(tau)
            ce_losses.append(F.cross_entropy(logits_g.unsqueeze(0), torch.zeros(1, device=device, dtype=torch.long)))
            top1_hits.append(float((g_sim[0] > g_sim[1:].max()).item()))
        offset += gs

    loss_full = 1.0 - hyb_full_pos.mean()
    if not pos_sims:
        return loss_full, {"loss": float(loss_full.item()), "spec_loss": 0.0, "full_loss": float(loss_full.item()), "contr_loss": 0.0, "top1_in_group": 0.0}

    spec_loss = 1.0 - torch.stack(pos_sims).mean()
    contr_loss = torch.stack(ce_losses).mean()
    total = 0.85 * spec_loss + 0.15 * loss_full + float(contr_weight) * contr_loss
    return total, {
        "loss": float(total.item()),
        "spec_loss": float(spec_loss.item()),
        "full_loss": float(loss_full.item()),
        "contr_loss": float(contr_loss.item()),
        "top1_in_group": float(np.mean(top1_hits)),
    }


# --------------------------------------------------------------------------------------------- main loop


def train(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(int(args.seed))
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / TRAIN_LOG_FILENAME

    table = IcebergSpectrumTable(
        Path(args.data),
        banned_keys_path=Path(args.banned_keys) if args.banned_keys else None,
        max_rows=args.max_rows,
    )
    decoy_map = load_decoy_map(Path(args.decoys)) if args.stage == "contr" and args.decoys else {}

    model = load_checkpoint(Path(args.init), device="cpu").to(device)
    teacher_gen = None
    if args.stage == "gen":
        model.gen.requires_grad_(True)
        model.inten.requires_grad_(False)
        params = [p for p in model.gen.parameters() if p.requires_grad]
        if float(args.distill_weight) > 0.0:
            teacher_gen = copy.deepcopy(model.gen).eval().requires_grad_(False).to(device)
    else:
        model.gen.requires_grad_(False).eval()
        model.inten.requires_grad_(True)
        params = [p for p in model.inten.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(params, lr=float(args.lr), weight_decay=float(args.weight_decay))
    total_steps = int(args.steps)
    warmup = min(int(args.warmup), max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    start_step = 0
    best_score = -1e9
    state_path = out_dir / "train_state.pt"
    if args.resume and state_path.is_file():
        st = torch.load(state_path, map_location="cpu", weights_only=True)
        model.gen.load_state_dict(st["gen_state_dict"], strict=True)
        model.inten.load_state_dict(st["inten_state_dict"], strict=True)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_step = int(st["step"])
        best_score = float(st["best_score"])
        log(f"Resumed {args.stage} from step {start_step} (best_score={best_score:.5f})")

    train_probs = table.build_train_weights(timstof_cap=float(args.timstof_cap), adduct_alpha=float(args.adduct_alpha))
    b_rows, b_probs, b_rprobs = table.prepare_buckets(train_probs)
    val_rows = select_val_subset(table, max_per_adduct=int(args.val_per_adduct), seed=int(args.seed))
    rng = np.random.default_rng(int(args.seed) + start_step)

    # Filter contr rows to formulas with at least 1 other-molecule decoy AND at least 1 fragment peak <= cut_frag
    if args.stage == "contr" and decoy_map:
        valid_c = np.array(
            [
                any(k != table.molecule_key[int(r)] for k, _ in decoy_map.get(table.formula[int(r)], ()))
                and table.has_fragment_peak(int(r))
                for r in table.train_idx
            ],
            dtype=bool,
        )
        if valid_c.any():
            c_probs = train_probs * valid_c.astype(np.float64)
            c_probs /= c_probs.sum()
            b_rows, b_probs, b_rprobs = table.prepare_buckets(c_probs)

    def _save_eval_checkpoint(step_num: int, val_res: dict[str, Any], update_best: bool = True) -> None:
        nonlocal best_score, last_saved_step, last_metrics
        val_rec = {"type": "val", "stage": args.stage, "step": step_num, **val_res}
        with open(log_path, "a") as f:
            f.write(json.dumps(val_rec) + "\n")
        log(
            f"VAL step {step_num:6d} | sel={val_res['selection_score']:.4f} | macro8={val_res['macro_core_adducts']:.4f} "
            f"| tims={val_res['timstof_hybrid']:.4f} | overall={val_res['overall_hybrid']:.4f} | adducts={val_res['by_adduct']}"
        )
        extra_meta = {
            "stage": args.stage,
            "step": step_num,
            "val": val_res,
            "args": vars(args),
        }
        model.save(out_dir / "last.pt", extra=extra_meta)
        if (not update_best) or (float(val_res["selection_score"]) > best_score) or (not (out_dir / "best.pt").is_file()):
            best_score = float(val_res["selection_score"])
            model.save(out_dir / "best.pt", extra=extra_meta)
            log(f"  -> Saved BEST checkpoint (step={step_num}, selection_score={best_score:.5f})")
        tmp_st = state_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "step": step_num,
                "best_score": best_score,
                "gen_state_dict": model.gen.state_dict(),
                "inten_state_dict": model.inten.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            tmp_st,
        )
        tmp_st.replace(state_path)
        last_saved_step = step_num
        last_metrics = val_rec

    last_metrics: dict[str, Any] = {}
    last_saved_step = -1
    last_completed_step = start_step

    # Step-0 validation baseline so best.pt is guaranteed >= init even if training regresses or exits early
    if start_step == 0:
        val0 = evaluate_val(
            model, table, val_rows, device=device, max_nodes=int(args.max_nodes), batch_size=max(8, int(args.batch))
        )
        _save_eval_checkpoint(0, val0, update_best=False)

    log(
        f"Starting ICEBERG stage={args.stage} on {device}: steps={start_step}->{total_steps}, "
        f"batch={args.batch}, lr={args.lr}, max_nodes={args.max_nodes}, workers={args.workers}, val_rows={len(val_rows)}"
    )
    t_start = time.monotonic()
    grad_accum = max(1, int(args.grad_accum))
    use_gen_pool = (args.stage == "gen") and (int(args.workers) > 0) and (total_steps > start_step)

    gen_pool: ProcessPoolExecutor | None = None
    gen_queue: collections.deque = collections.deque()
    total_micro = max(0, (total_steps - start_step) * grad_accum)
    submitted_micro = 0

    def _enqueue_gen_micro() -> None:
        nonlocal submitted_micro
        assert gen_pool is not None
        rows_q, bs_q = table.sample_size_bucketed_batch(rng, int(args.batch), train_probs, b_rows, b_probs, b_rprobs)
        items_q = _pack_gen_items(table, rows_q)
        fut = gen_pool.submit(_annotate_gen_batch_worker, items_q, bool(model.gen.timstof_conditioning))
        gen_queue.append((fut, bs_q))
        submitted_micro += 1

    try:
        if use_gen_pool:
            n_w = int(args.workers)
            gen_pool = ProcessPoolExecutor(
                max_workers=n_w,
                mp_context=mp.get_context("spawn"),
                initializer=_gen_worker_init,
                initargs=(str(ROOT),),
            )
            prefetch = min(max(2 * n_w, grad_accum * 2), total_micro)
            for _ in range(prefetch):
                _enqueue_gen_micro()

        for step in range(start_step + 1, total_steps + 1):
            last_completed_step = step
            if args.stage == "gen":
                model.gen.train()
                model.inten.eval()
            else:
                model.gen.eval()
                model.inten.train()

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_info: dict[str, float] = {}
            valid_micro = 0

            for _ in range(grad_accum):
                if use_gen_pool:
                    fut, bs = gen_queue.popleft()
                    if submitted_micro < total_micro:
                        _enqueue_gen_micro()
                    prep = fut.result()
                    scale = float(bs) / float(int(args.batch) * grad_accum)
                    loss, info = step_gen_from_prepared(
                        model, teacher_gen, prep, device, distill_weight=float(args.distill_weight)
                    )
                else:
                    rows, bs = table.sample_size_bucketed_batch(rng, int(args.batch), train_probs, b_rows, b_probs, b_rprobs)
                    scale = float(bs) / float(int(args.batch) * grad_accum)
                    if args.stage == "gen":
                        loss, info = step_gen(model, teacher_gen, table, rows, device, distill_weight=float(args.distill_weight))
                    elif args.stage == "inten":
                        loss, info = step_inten(
                            model, table, rows, device,
                            max_nodes=int(args.max_nodes),
                            entropy_weight=float(args.entropy_weight),
                            frag_focus=float(args.frag_focus),
                        )
                    else:
                        loss, info = step_contr(
                            model, table, decoy_map, rows, rng, device,
                            k_decoys=int(args.k_decoys),
                            tau=float(args.contr_tau),
                            contr_weight=float(args.contr_weight),
                            max_nodes=int(args.max_nodes),
                            entropy_weight=float(args.entropy_weight),
                        )
                if loss is None or not torch.isfinite(loss):
                    continue
                (loss * scale).backward()
                step_loss_val += float(loss.item()) * scale
                step_info = info
                valid_micro += 1

            grad_norm = float("nan")
            step_applied = False
            if valid_micro > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(args.grad_clip)).item())
                if math.isfinite(grad_norm):
                    optimizer.step()
                    scheduler.step()
                    step_applied = True
                else:
                    optimizer.zero_grad(set_to_none=True)
                    log(f"  step {step}: non-finite grad_norm={grad_norm}, skipping optimizer step")

            if step_applied and (step == 1 or step % int(args.log_every) == 0 or step == total_steps):
                lr_now = optimizer.param_groups[0]["lr"]
                sps = (step - start_step) / max(time.monotonic() - t_start, 1e-6)
                rec = {
                    "type": "train",
                    "stage": args.stage,
                    "step": step,
                    "loss": round(step_loss_val, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr_now,
                    "steps_per_sec": round(sps, 2),
                    **step_info,
                }
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                log(f"step {step:6d}/{total_steps} | loss={step_loss_val:.4f} | gnorm={grad_norm:.2f} | lr={lr_now:.2e} | {sps:.2f} st/s | {step_info}")
                last_metrics = rec

            hit_wall = float(args.max_wall_seconds) > 0.0 and (time.monotonic() - t_start) >= float(args.max_wall_seconds)
            if (args.eval_every > 0 and step % int(args.eval_every) == 0) or step == total_steps or hit_wall:
                val_res = evaluate_val(
                    model, table, val_rows, device=device, max_nodes=int(args.max_nodes), batch_size=max(8, int(args.batch))
                )
                _save_eval_checkpoint(step, val_res, update_best=True)
                if hit_wall:
                    log(f"Reached max_wall_seconds={args.max_wall_seconds}s at step {step}; stopping cleanly after checkpoint save.")
                    break
    finally:
        if gen_pool is not None:
            gen_pool.shutdown(wait=True, cancel_futures=True)

    # Guarantee final checkpoint save even if the loop ended without hitting an eval boundary
    if last_saved_step != last_completed_step:
        val_fin = evaluate_val(
            model, table, val_rows, device=device, max_nodes=int(args.max_nodes), batch_size=max(8, int(args.batch))
        )
        _save_eval_checkpoint(last_completed_step, val_fin, update_best=True)

    summary = {"stage": args.stage, "out_dir": str(out_dir), "best_score": best_score, "last": last_metrics}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", required=True, choices=("gen", "inten", "contr"))
    ap.add_argument("--init", required=True, help="Initial IcebergJoint .pt checkpoint")
    ap.add_argument("--data", required=True, help="Path to train_spectra.parquet")
    ap.add_argument("--out", required=True, help="Output directory for checkpoints & logs")
    ap.add_argument("--banned-keys", default=None, help="Optional banned_keys_iceberg.txt for runtime zero-leakage check")
    ap.add_argument("--decoys", default=None, help="Path to isomer_decoys.parquet (for --stage contr)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--max-nodes", type=int, default=80)
    ap.add_argument("--entropy-weight", type=float, default=0.5)
    ap.add_argument("--frag-focus", type=float, default=0.70)
    ap.add_argument("--distill-weight", type=float, default=0.25)
    ap.add_argument("--k-decoys", type=int, default=5)
    ap.add_argument("--contr-tau", type=float, default=0.06)
    ap.add_argument("--contr-weight", type=float, default=0.5)
    ap.add_argument("--timstof-cap", type=float, default=0.45)
    ap.add_argument("--adduct-alpha", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-per-adduct", type=int, default=160)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0, help="Background CPU worker processes for Stage-1 MAGMa annotation (0 = in-process)")
    ap.add_argument("--max-wall-seconds", type=float, default=0.0, help="Optional soft wall-clock limit (0 = unlimited)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None, help="Optional row cap for fast local CPU smoke test")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
