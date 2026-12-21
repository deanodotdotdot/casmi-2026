"""Track 1C: Confidence-gated, biosynthetic-delta-verified batch molecular networking + UNIQ.

A second-pass reranker operating strictly within each isolated batch of query molecules:
  1. Strict batch isolation: molecules only link to other molecules in the same batch
     (never across datasets, never across source libraries in `public_natural_products`,
     never across train/dev splits, and never reading any ground-truth answer).
  2. Confidence-gated batch anchors: only propagate from batch neighbors B that have high
     confidence (high neural posterior p1 / top1-vs-top2 margin, or library promotion under
     `wave_d_s4_t1a`), preventing noisy guesses from corrupting neighbors.
  3. Exact biosynthetic ΔFormula + structural verification: when query A and anchor B share
     high modified spectral similarity (>= min_sim, >= 4 matched peaks, same polarity,
     |Δm| <= 200 Da), check exact biosynthetic ΔFormula matching Δm(A, B), 1-step curated
     SMIRKS reaction products, Bemis-Murcko scaffold match, and sharp Morgan Tanimoto.
  4. Optional UNIQ toggle: resolves Place-1 `competition_key` collisions within an isolated
     batch only when confidence is clearly asymmetric and the weaker query is not
     library-promoted.
  5. Zero spectral-to-prior shrinkage, non-negative weights (w >= 0), and library-promoted
     candidates are never overridden.

Zero imports from `pipeline.results.*` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import time
from typing import Any, Mapping, Sequence

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

from pipeline.formula import rules
from pipeline.formula_to_isomer import structures, virtual_np_grounded as VNP
from pipeline.isomer_rank import analogue as A
from pipeline.isomer_rank import score as S

VERSION = "1.0"

# Default parameters (tuned strictly via 5-fold OOF CV on np_0_4)
DEFAULT_SCOPE = 100
DEFAULT_N_RELATIVES = 10
DEFAULT_POOL = 3
DEFAULT_MIN_MATCHED = A.MIN_MATCHED
DEFAULT_WINDOW_DA = A.WINDOW_DA
DEFAULT_DELTA_TOL_DA = 0.02


@dataclass(frozen=True)
class DeltaNetConfig:
    """Configuration for confidence-gated biosynthetic-delta batch networking and UNIQ."""
    # Networking weights (strictly >= 0; 0 disables that term)
    w_tan: float = 0.0
    w_struct: float = 0.0
    # Spectral pair matching
    sim_mode: str = "entropy"  # "entropy" | "modcos" | "max"
    min_sim: float = 0.50
    min_matched: int = DEFAULT_MIN_MATCHED
    window_da: float = DEFAULT_WINDOW_DA
    sim_power: float = 3.0
    n_relatives: int = DEFAULT_N_RELATIVES
    pool: int = DEFAULT_POOL
    scope: int = DEFAULT_SCOPE
    # Anchor confidence gating
    anchor_mode: str = "nolib_conf"  # "nolib_conf" | "lib_or_conf" | "lib_agree_or_conf" | "unconditional"
    anchor_min_p1: float = 0.70
    anchor_min_margin: float = 1.0
    anchor_conf_power: float = 1.0
    # Biosynthetic delta + structural verification
    delta_tol_da: float = DEFAULT_DELTA_TOL_DA
    require_bio_delta: bool = False
    delta_boost: float = 1.0
    tan_power: float = 2.0
    smirks_weight: float = 1.0
    scaf_weight: float = 0.5
    eps: float = 0.05
    center_tan: bool = True
    center_struct: bool = False
    # Query protection (1.0 = no gate; <1.0 protects confident Place-1 queries)
    query_max_p1: float = 1.0
    # UNIQ toggle (Place-1 collision resolution within isolated batch)
    enable_uniq: bool = False
    uniq_penalty: float = 0.5
    uniq_margin_gap: float = 1.5
    uniq_max_loser_margin: float = 1.5

    def __post_init__(self) -> None:
        if self.w_tan < 0.0:
            raise ValueError(f"w_tan must be >= 0, got {self.w_tan}")
        if self.w_struct < 0.0:
            raise ValueError(f"w_struct must be >= 0, got {self.w_struct}")
        if self.uniq_penalty < 0.0:
            raise ValueError(f"uniq_penalty must be >= 0, got {self.uniq_penalty}")
        if self.sim_mode not in ("entropy", "modcos", "max"):
            raise ValueError(f"unsupported sim_mode: {self.sim_mode!r}")
        if self.anchor_mode not in ("nolib_conf", "lib_or_conf", "lib_agree_or_conf", "unconditional"):
            raise ValueError(f"unsupported anchor_mode: {self.anchor_mode!r}")


# ---------------------------------------------------------------------------
# Biosynthetic ΔFormula catalog & cached RDKit structural helpers
# ---------------------------------------------------------------------------

ZERO_DELTA: tuple[int, ...] = tuple([0] * len(rules.ELEMENTS))
BIO_DELTAS: tuple[tuple[int, ...], ...] = (*VNP.UNIQUE_DELTAS, ZERO_DELTA)
BIO_DELTA_MASSES: dict[tuple[int, ...], float] = {
    d: float(np.asarray(d, dtype=np.float64) @ rules.MASSES) for d in BIO_DELTAS
}
BIO_DELTA_SET: frozenset[tuple[int, ...]] = frozenset(BIO_DELTAS)

_COMPILED_RXNS_BY_DELTA: dict[tuple[int, ...], tuple[tuple[str, Any, int], ...]] | None = None


def _rxns_by_delta() -> dict[tuple[int, ...], tuple[tuple[str, Any, int], ...]]:
    global _COMPILED_RXNS_BY_DELTA
    if _COMPILED_RXNS_BY_DELTA is None:
        by_d: dict[tuple[int, ...], list[tuple[str, Any, int]]] = defaultdict(list)
        for r in VNP.CURATED_REACTIONS:
            rxn = AllChem.ReactionFromSmarts(r.smirks)
            if rxn is not None:
                by_d[r.delta].append((r.name, rxn, r.max_products_per_parent))
        _COMPILED_RXNS_BY_DELTA = {d: tuple(v) for d, v in by_d.items()}
    return _COMPILED_RXNS_BY_DELTA


def matching_bio_deltas(delta_mass: float, tol_da: float = DEFAULT_DELTA_TOL_DA) -> tuple[tuple[int, ...], ...]:
    """Return all curated biosynthetic ΔFormulas (including 0-delta isomer) whose exact mass matches `delta_mass`."""
    return tuple(d for d, m in BIO_DELTA_MASSES.items() if abs(m - delta_mass) <= tol_da)


@lru_cache(maxsize=500_000)
def formula_vector(smiles: str) -> tuple[int, ...] | None:
    """Exact 10-element formula vector in `rules.ELEMENTS` order, or None if unreadable/unsupported."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    vec = [0] * len(rules.ELEMENTS)
    idx_h = rules.INDEX["H"]
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        pos = rules.INDEX.get(sym)
        if pos is None:
            return None
        vec[pos] += 1
        vec[idx_h] += atom.GetTotalNumHs()
    return tuple(vec)


@lru_cache(maxsize=500_000)
def murcko_scaffold(smiles: str) -> str:
    """Canonical achiral Bemis-Murcko scaffold SMILES, or '' if acyclic/unreadable."""
    if not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or ""
    except Exception:
        return ""


@lru_cache(maxsize=500_000)
def morgan_fp(smiles: str) -> np.ndarray | None:
    """Cached packed Morgan fingerprint (radius 2, 2048 bits) via `analogue.fingerprint`."""
    if not smiles:
        return None
    return A.fingerprint(smiles)


@lru_cache(maxsize=50_000)
def smirks_product_keys(parent_smiles: str, delta: tuple[int, ...]) -> frozenset[str]:
    """Return frozen set of `competition_key`s from applying 1-step curated SMIRKS for `delta` to `parent_smiles`."""
    if not parent_smiles or delta == ZERO_DELTA:
        return frozenset()
    rxns = _rxns_by_delta().get(delta)
    if not rxns:
        return frozenset()
    mol = Chem.MolFromSmiles(parent_smiles)
    if mol is None:
        return frozenset()
    out: set[str] = set()
    for _name, rxn, max_p in rxns:
        try:
            prods = rxn.RunReactants((mol,), maxProducts=max_p)
        except Exception:
            continue
        for tup in prods:
            if not tup:
                continue
            p = tup[0]
            try:
                Chem.SanitizeMol(p)
                smi = Chem.MolToSmiles(p, isomericSmiles=False, canonical=True)
                k = structures.competition_key(smi)
                if k:
                    out.add(k)
            except Exception:
                continue
    return frozenset(out)


# ---------------------------------------------------------------------------
# Fast within-batch spectral pair computation (modified entropy & modcos)
# ---------------------------------------------------------------------------

def _pair_row(
    a,
    sp_off,
    mz,
    w,
    e,
    prec,
    mass,
    sign,
    start,
    tol,
    window,
    min_matched,
    sim_mode_code,
    sim_out,
    shift_out,
    pi,
    pj,
    pw,
    used_q,
    used_r,
):
    """Best modified spectral similarity (ties: smaller |shift|) of molecule `a` against `b > a`."""
    n_mol = len(start) - 1
    for b in range(a + 1, n_mol):
        best_s, best_abs, best_shift = -1.0, 0.0, 0.0
        for q in range(start[a], start[a + 1]):
            for r in range(start[b], start[b + 1]):
                if sign[q] != sign[r] or abs(mass[q] - mass[r]) > window:
                    continue
                q0, q1, r0, r1 = sp_off[q], sp_off[q + 1], sp_off[r], sp_off[r + 1]
                c, ent, m = A._modified_cosine(
                    mz[q0:q1],
                    w[q0:q1],
                    prec[q],
                    e[q0:q1],
                    mz[r0:r1],
                    w[r0:r1],
                    prec[r],
                    e[r0:r1],
                    tol,
                    pi,
                    pj,
                    pw,
                    used_q,
                    used_r,
                )
                if m < min_matched:
                    continue
                if sim_mode_code == 0:
                    val = ent
                elif sim_mode_code == 1:
                    val = c
                else:
                    val = ent if ent >= c else c
                d = mass[q] - mass[r]
                if val > best_s or (val == best_s and abs(d) < best_abs):
                    best_s, best_abs, best_shift = val, abs(d), d
        sim_out[b] = best_s
        shift_out[b] = best_shift


if A.COMPILED:
    from numba import njit
    _pair_row = njit(nogil=True, cache=True)(_pair_row)


def compute_batch_pairs(
    spectra: Sequence[Sequence[tuple]],
    *,
    sim_mode: str = "entropy",
    min_matched: int = DEFAULT_MIN_MATCHED,
    window_da: float = DEFAULT_WINDOW_DA,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute symmetric `(n, n)` similarity matrix and antisymmetric `(n, n)` neutral mass shift matrix.

    `shift[a, b] = neutral_mass(a) - neutral_mass(b)` for the best-matching spectrum pair of `(a, b)`.
    Entries with no pair meeting `min_matched` and `window_da` have `sim[a, b] = -1.0`.
    """
    n = len(spectra)
    if n == 0:
        return np.zeros((0, 0), np.float64), np.zeros((0, 0), np.float64)
    sim_mode_code = {"entropy": 0, "modcos": 1, "max": 2}[sim_mode]
    mzs, ws, es, prec, mass, sign, start = [], [], [], [], [], [], [0]
    for specs in spectra:
        for mz, it, p, m, s in specs:
            x = np.sqrt(it)
            norm = float(np.sqrt(x @ x))
            if norm <= 0.0:
                continue
            mzs.append(mz)
            ws.append(x / norm)
            es.append(A._entropy_weights(it))
            prec.append(p)
            mass.append(m)
            sign.append(s)
        start.append(len(mzs))
    lens = np.array([len(x) for x in mzs], np.int64)
    sp_off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    flat0 = np.concatenate(mzs) if mzs else np.zeros(0, np.float64)
    flat1 = np.concatenate(ws) if ws else np.zeros(0, np.float64)
    flat2 = np.concatenate(es) if es else np.zeros(0, np.float64)
    prec_a = np.array(prec, np.float64)
    mass_a = np.array(mass, np.float64)
    sign_a = np.array(sign, np.int64)
    start_a = np.array(start, np.int64)
    longest = int(lens.max()) if len(lens) else 1

    sim = np.full((n, n), -1.0, dtype=np.float64)
    shift = np.zeros((n, n), dtype=np.float64)
    size = 2 * longest * longest
    pi = np.empty(size, np.int64)
    pj = np.empty(size, np.int64)
    pw = np.empty(size, np.float64)
    used_q = np.zeros(longest, np.bool_)
    used_r = np.zeros(longest, np.bool_)
    for a in range(n):
        _pair_row(
            a,
            sp_off,
            flat0,
            flat1,
            flat2,
            prec_a,
            mass_a,
            sign_a,
            start_a,
            A.TOL_DA,
            window_da,
            min_matched,
            sim_mode_code,
            sim[a],
            shift[a],
            pi,
            pj,
            pw,
            used_q,
            used_r,
        )
    iu = np.triu_indices(n, 1)
    sim[(iu[1], iu[0])] = sim[iu]
    shift[(iu[1], iu[0])] = -shift[iu]
    return sim, shift


# ---------------------------------------------------------------------------
# Core isolated-batch networking & UNIQ passes
# ---------------------------------------------------------------------------

def _center_by_formula(vals: np.ndarray, valid: np.ndarray, formula_key: np.ndarray, eps: float) -> np.ndarray:
    """Log-ratio centering within each formula among valid scope candidates (matching `batch_term.py`)."""
    out = np.zeros(len(vals), dtype=np.float64)
    if len(vals) == 0 or not valid.any():
        return out
    fk = np.asarray(formula_key)
    for k in np.unique(fk):
        v = np.flatnonzero((fk == k) & valid)
        if len(v):
            mean_k = float(vals[v].mean())
            out[v] = np.log(eps + vals[v]) - np.log(eps + mean_k)
    return out


def _process_single_batch(
    batch_mol_indices: list[int],
    mol_ids: Sequence[str],
    mol_rows_nolib: list[np.ndarray],
    mol_promoted_row: list[int | None],
    tot: np.ndarray,
    keys: np.ndarray,
    smiles: np.ndarray,
    formula_key: np.ndarray,
    spectra_batch: Sequence[Sequence[tuple]],
    cfg: DeltaNetConfig,
    precomputed_pairs: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute `(f_tan, f_struct)` updates for molecules in one strictly isolated batch.

    Returns arrays of shape `(len(tot),)` containing updates ONLY for rows belonging to
    `batch_mol_indices`, plus diagnostic counts.
    """
    n_b = len(batch_mol_indices)
    f_tan_out = np.zeros(len(tot), dtype=np.float64)
    f_struct_out = np.zeros(len(tot), dtype=np.float64)
    stats = {
        "batch_size": n_b,
        "n_anchors": 0,
        "n_queries_updated": 0,
        "n_bio_delta_edges": 0,
        "n_smirks_hits": 0,
        "n_scaf_hits": 0,
    }
    if n_b < 2 or (cfg.w_tan == 0.0 and cfg.w_struct == 0.0):
        return f_tan_out, f_struct_out, stats

    # 1. Compute per-molecule anchor confidence & anchor candidate (strictly within batch)
    p1 = np.zeros(n_b, dtype=np.float64)
    margin = np.zeros(n_b, dtype=np.float64)
    anchor_weight = np.zeros(n_b, dtype=np.float64)
    anchor_smi: list[str] = [""] * n_b
    anchor_key: list[str] = [""] * n_b
    anchor_fp: list[np.ndarray | None] = [None] * n_b
    anchor_fvec: list[tuple[int, ...] | None] = [None] * n_b
    anchor_scaf: list[str] = [""] * n_b

    for bi, mi in enumerate(batch_mol_indices):
        rows = mol_rows_nolib[mi]
        if len(rows) == 0:
            continue
        sc = np.nan_to_num(tot[rows], nan=-1e9)
        m_val = float(sc[0] - sc[1]) if len(sc) > 1 else 10.0
        ex = np.exp(np.clip(sc - sc.max(), -50.0, 0.0))
        p_val = float(ex[0] / ex.sum())
        p1[bi] = p_val
        margin[bi] = m_val

        prom_r = mol_promoted_row[mi]
        use_row: int | None = None
        w_anc = 0.0

        if cfg.anchor_mode == "unconditional":
            use_row = int(rows[0])
            w_anc = 1.0
        elif cfg.anchor_mode == "nolib_conf":
            if p_val >= cfg.anchor_min_p1 and m_val >= cfg.anchor_min_margin:
                use_row = int(rows[0])
                w_anc = (p_val ** cfg.anchor_conf_power) if cfg.anchor_conf_power > 0.0 else 1.0
        elif cfg.anchor_mode == "lib_or_conf":
            if prom_r is not None:
                use_row = int(prom_r)
                w_anc = 1.0
            elif p_val >= cfg.anchor_min_p1 and m_val >= cfg.anchor_min_margin:
                use_row = int(rows[0])
                w_anc = (p_val ** cfg.anchor_conf_power) if cfg.anchor_conf_power > 0.0 else 1.0
        elif cfg.anchor_mode == "lib_agree_or_conf":
            if prom_r is not None and (prom_r in rows[:3]):
                use_row = int(prom_r)
                w_anc = 1.0
            elif p_val >= cfg.anchor_min_p1 and m_val >= cfg.anchor_min_margin:
                use_row = int(rows[0])
                w_anc = (p_val ** cfg.anchor_conf_power) if cfg.anchor_conf_power > 0.0 else 1.0

        if use_row is not None and w_anc > 0.0:
            smi = str(smiles[use_row])
            anchor_weight[bi] = w_anc
            anchor_smi[bi] = smi
            anchor_key[bi] = str(keys[use_row])
            if cfg.w_tan > 0.0:
                anchor_fp[bi] = morgan_fp(smi)
            if cfg.require_bio_delta or (cfg.w_tan > 0.0 and cfg.delta_boost > 0.0) or cfg.w_struct > 0.0:
                anchor_fvec[bi] = formula_vector(smi)
            if cfg.w_struct > 0.0 and cfg.scaf_weight > 0.0:
                anchor_scaf[bi] = murcko_scaffold(smi)

    stats["n_anchors"] = int((anchor_weight > 0.0).sum())
    if stats["n_anchors"] == 0:
        return f_tan_out, f_struct_out, stats

    # 2. Spectral pairs within this isolated batch
    if precomputed_pairs is not None:
        sim_mat, shift_mat = precomputed_pairs
    else:
        sim_mat, shift_mat = compute_batch_pairs(
            spectra_batch,
            sim_mode=cfg.sim_mode,
            min_matched=cfg.min_matched,
            window_da=cfg.window_da,
        )

    batch_mids = [str(mol_ids[mi]) for mi in batch_mol_indices]

    # 3. For each query A in this batch, aggregate verified evidence from confident anchors B
    for ia, ma in enumerate(batch_mol_indices):
        if p1[ia] > cfg.query_max_p1:
            continue
        rows = mol_rows_nolib[ma]
        if len(rows) == 0:
            continue
        # Find confident neighbors B with sim >= min_sim, deterministic permutation-invariant sort
        neigh: list[tuple[float, float, str, int]] = []
        for ib in range(n_b):
            if ib == ia or anchor_weight[ib] <= 0.0:
                continue
            s_val = float(sim_mat[ia, ib])
            if s_val >= cfg.min_sim:
                neigh.append((-s_val, abs(float(shift_mat[ia, ib])), batch_mids[ib], ib))
        if not neigh:
            continue
        neigh.sort()
        neigh = neigh[: cfg.n_relatives]

        n_c = len(rows)
        c_smis = [str(smiles[r]) for r in rows]
        c_keys = np.asarray(keys[rows], dtype=object)
        c_fk = np.asarray(formula_key[rows])

        need_tan = cfg.w_tan > 0.0
        need_struct = cfg.w_struct > 0.0
        need_scaf = need_struct and cfg.scaf_weight > 0.0
        need_delta = cfg.require_bio_delta or (need_tan and cfg.delta_boost > 0.0)

        # Pre-filter neighbors if require_bio_delta is enabled
        active_neigh: list[tuple[float, float, int, tuple[tuple[int, ...], ...]]] = []
        for neg_s, _abs_dm, _bid, ib in neigh:
            s_val = -neg_s
            dm = float(shift_mat[ia, ib])
            md = matching_bio_deltas(dm, tol_da=cfg.delta_tol_da) if (need_delta or need_struct) else ()
            if cfg.require_bio_delta and not md:
                continue
            active_neigh.append((s_val, dm, ib, md))
        if not active_neigh:
            continue

        if need_tan:
            c_fps_list = [morgan_fp(s) for s in c_smis]
            c_valid = np.array([fp is not None for fp in c_fps_list], dtype=bool)
            if not c_valid.any():
                continue
            c_fps = np.stack([fp if fp is not None else np.zeros(A.N_FP_BYTES, np.uint8) for fp in c_fps_list])
        else:
            c_valid = np.ones(n_c, dtype=bool)
            c_fps = None

        # Compute formula vectors once per unique formula_key (typically 1-3 per molecule instead of 100!)
        c_fvecs: list[tuple[int, ...] | None] | None = None
        if need_delta and any(md for _, _, _, md in active_neigh):
            fk_to_vec: dict[Any, tuple[int, ...] | None] = {}
            c_fvecs = []
            for fk_val, smi in zip(c_fk, c_smis):
                if fk_val not in fk_to_vec:
                    fk_to_vec[fk_val] = formula_vector(smi)
                c_fvecs.append(fk_to_vec[fk_val])

        # Compute Murcko scaffolds only if needed and at least one neighbor has a scaffold
        c_scafs: list[str] | None = None
        if need_scaf and any(anchor_scaf[ib] for _, _, ib, _ in active_neigh):
            c_scafs = [murcko_scaffold(s) for s in c_smis]

        tan_cols: list[np.ndarray] = []
        struct_cols: list[np.ndarray] = []

        for s_val, _dm, ib, matched_deltas in active_neigh:
            if matched_deltas:
                stats["n_bio_delta_edges"] += 1

            edge_w = anchor_weight[ib] * (s_val ** cfg.sim_power)
            b_fvec = anchor_fvec[ib]
            b_scaf = anchor_scaf[ib]
            b_fp = anchor_fp[ib]
            b_key = anchor_key[ib]
            b_smi = anchor_smi[ib]

            # Exact ΔFormula match indicator per candidate
            exact_delta = np.zeros(n_c, dtype=np.float64)
            if matched_deltas and b_fvec is not None and c_fvecs is not None:
                md_set = set(matched_deltas)
                for ci, cf in enumerate(c_fvecs):
                    if cf is not None:
                        diff_vec = tuple(cf[k] - b_fvec[k] for k in range(len(b_fvec)))
                        if diff_vec in md_set:
                            exact_delta[ci] = 1.0

            # Sharp Morgan Tanimoto term
            if need_tan and c_fps is not None and b_fp is not None:
                t_vec = A.tanimoto(c_fps, b_fp[None, :])[:, 0].astype(np.float64)
                t_vec = np.where(c_keys == b_key, 1.0, t_vec)
                t_vec[~c_valid] = 0.0
                if cfg.tan_power != 1.0:
                    t_vec = np.power(np.clip(t_vec, 0.0, 1.0), cfg.tan_power)
                if cfg.require_bio_delta:
                    t_vec = t_vec * exact_delta
                elif cfg.delta_boost > 0.0:
                    t_vec = t_vec * (1.0 + cfg.delta_boost * exact_delta)
                tan_cols.append(edge_w * t_vec)

            # Structural verification term: 1-step SMIRKS exact product + Murcko scaffold match
            if need_struct:
                st_vec = np.zeros(n_c, dtype=np.float64)
                if cfg.smirks_weight > 0.0 and matched_deltas:
                    prod_keys: set[str] = set()
                    for d in matched_deltas:
                        if d != ZERO_DELTA:
                            prod_keys.update(smirks_product_keys(b_smi, d))
                    if prod_keys:
                        for ci, ck in enumerate(c_keys):
                            if str(ck) in prod_keys:
                                st_vec[ci] += cfg.smirks_weight
                                stats["n_smirks_hits"] += 1
                if need_scaf and b_scaf and c_scafs is not None:
                    for ci, cs in enumerate(c_scafs):
                        if cs and cs == b_scaf:
                            if not cfg.require_bio_delta or exact_delta[ci] > 0.0:
                                st_vec[ci] += cfg.scaf_weight
                                stats["n_scaf_hits"] += 1
                if np.any(st_vec > 0.0):
                    struct_cols.append(edge_w * st_vec)

        updated = False
        if tan_cols:
            mat = np.stack(tan_cols, axis=1)
            k_tan = -np.sort(-mat, axis=1)[:, : cfg.pool].mean(axis=1)
            if cfg.center_tan:
                v_tan = _center_by_formula(k_tan, c_valid, c_fk, cfg.eps)
            else:
                v_tan = k_tan
            f_tan_out[rows] = v_tan
            updated = updated or bool(np.any(v_tan != 0.0))

        if struct_cols:
            mat_s = np.stack(struct_cols, axis=1)
            k_st = -np.sort(-mat_s, axis=1)[:, : cfg.pool].mean(axis=1)
            if cfg.center_struct:
                v_st = _center_by_formula(k_st, c_valid, c_fk, cfg.eps)
            else:
                v_st = k_st
            f_struct_out[rows] = v_st
            updated = updated or bool(np.any(v_st != 0.0))

        if updated:
            stats["n_queries_updated"] += 1

    return f_tan_out, f_struct_out, stats


def apply_uniq_pass(
    mol_arr: np.ndarray,
    n_mol: int,
    mol_ids: Sequence[str],
    tot: np.ndarray,
    frank: np.ndarray,
    keys: np.ndarray,
    lib_sim: np.ndarray | None,
    lib_cut: float | np.ndarray,
    batch_ids: Sequence[str] | None,
    cfg: DeltaNetConfig,
) -> tuple[np.ndarray, dict[str, int]]:
    """Resolve Place-1 `competition_key` collisions strictly within each isolated batch.

    Never overrides a library-promoted candidate. Only penalizes a weaker colliding molecule A
    when another molecule B in the same batch predicts the exact same Place-1 `competition_key`
    with clearly higher confidence (B is library-promoted, or margin(B) - margin(A) >= gap)
    and A itself is uncertain (margin(A) <= uniq_max_loser_margin).
    """
    out_tot = tot.copy()
    info = {"uniq_collision_groups": 0, "uniq_penalized_mols": 0}
    if not cfg.enable_uniq or cfg.uniq_penalty <= 0.0 or n_mol < 2:
        return out_tot, info

    perm, promoted = S.order(mol_arr, np.nan_to_num(out_tot, nan=-1e9), frank, lib_sim, lib_cut)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]

    top1_key = [""] * n_mol
    top1_prom = np.zeros(n_mol, dtype=bool)
    top1_margin = np.zeros(n_mol, dtype=np.float64)
    top1_p1 = np.zeros(n_mol, dtype=np.float64)

    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if a == b:
            continue
        r0 = perm[a]
        top1_key[mi] = str(keys[r0])
        top1_prom[mi] = bool(promoted[r0])
        sc = np.nan_to_num(out_tot[perm[a:b]], nan=-1e9)
        top1_margin[mi] = float(sc[0] - sc[1]) if len(sc) > 1 else 10.0
        ex = np.exp(np.clip(sc - sc.max(), -50.0, 0.0))
        top1_p1[mi] = float(ex[0] / ex.sum())

    b_labels = ["__all__"] * n_mol if batch_ids is None else [str(x) for x in batch_ids]
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for mi in range(n_mol):
        if top1_key[mi]:
            groups[(b_labels[mi], top1_key[mi])].append(mi)

    for (_b, col_key), members in groups.items():
        if len(members) < 2:
            continue
        info["uniq_collision_groups"] += 1
        # Deterministic permutation-invariant winner selection
        members_sorted = sorted(
            members,
            key=lambda m: (not bool(top1_prom[m]), -float(top1_margin[m]), -float(top1_p1[m]), str(mol_ids[m])),
        )
        winner = members_sorted[0]
        w_prom = bool(top1_prom[winner])
        w_margin = float(top1_margin[winner])

        for loser in members_sorted[1:]:
            if top1_prom[loser]:
                continue  # never override a library-promoted candidate
            l_margin = float(top1_margin[loser])
            if l_margin > cfg.uniq_max_loser_margin:
                continue
            if not w_prom and (w_margin - l_margin) < cfg.uniq_margin_gap:
                continue
            a, b = int(starts[loser]), int(ends[loser])
            rows_l = perm[a:b]
            hit = np.asarray(keys[rows_l], dtype=object) == col_key
            if np.any(hit):
                out_tot[rows_l[hit]] -= cfg.uniq_penalty
                info["uniq_penalized_mols"] += 1

    return out_tot, info


def apply_batch_delta_network(
    mol_arr: np.ndarray,
    n_mol: int,
    mol_ids: Sequence[str],
    tot: np.ndarray,
    frank: np.ndarray,
    keys: np.ndarray,
    smiles: np.ndarray,
    formula_key: np.ndarray,
    spectra: Sequence[Sequence[tuple]],
    *,
    lib_sim: np.ndarray | None = None,
    lib_cut: float | np.ndarray = 0.75,
    batch_ids: Sequence[str] | None = None,
    config: DeltaNetConfig | None = None,
    precomputed_batch_pairs: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run confidence-gated biosynthetic-delta batch networking (+ optional UNIQ) strictly per batch.

    Returns `(tot_new, info)`. `lib_sim` and `lib_cut` are never modified.
    """
    t0 = time.time()
    cfg = config if config is not None else DeltaNetConfig()
    tot_in = np.asarray(tot, dtype=np.float64)
    if n_mol == 0 or len(tot_in) == 0:
        return tot_in.copy(), {"n_batches": 0, "seconds": 0.0}

    # First pass: library-off ordering for clean neural confidence & scope selection
    perm_nl, _ = S.order(mol_arr, np.nan_to_num(tot_in, nan=-1e9), frank, None, 0.75)
    pm_nl = mol_arr[perm_nl]
    st_nl = np.searchsorted(pm_nl, np.arange(n_mol))
    en_nl = np.r_[st_nl[1:], len(perm_nl)]
    mol_rows_nolib = [perm_nl[int(st_nl[m]) : min(int(en_nl[m]), int(st_nl[m]) + cfg.scope)] for m in range(n_mol)]

    # Identify library-promoted top row per molecule (if lib_sim is provided)
    mol_promoted_row: list[int | None] = [None] * n_mol
    if lib_sim is not None:
        perm_lib, prom_lib = S.order(mol_arr, np.nan_to_num(tot_in, nan=-1e9), frank, lib_sim, lib_cut)
        pm_l = mol_arr[perm_lib]
        st_l = np.searchsorted(pm_l, np.arange(n_mol))
        en_l = np.r_[st_l[1:], len(perm_lib)]
        for m in range(n_mol):
            if en_l[m] > st_l[m]:
                r0 = int(perm_lib[int(st_l[m])])
                if prom_lib[r0]:
                    mol_promoted_row[m] = r0

    # Partition molecules into strictly isolated batches
    b_labels = ["__all__"] * n_mol if batch_ids is None else [str(x) for x in batch_ids]
    by_batch: dict[str, list[int]] = defaultdict(list)
    for m, bl in enumerate(b_labels):
        by_batch[bl].append(m)

    f_tan_total = np.zeros(len(tot_in), dtype=np.float64)
    f_struct_total = np.zeros(len(tot_in), dtype=np.float64)
    agg_stats = {
        "n_batches": len(by_batch),
        "n_anchors": 0,
        "n_queries_updated": 0,
        "n_bio_delta_edges": 0,
        "n_smirks_hits": 0,
        "n_scaf_hits": 0,
    }

    keys_arr = np.asarray(keys, dtype=object)
    smiles_arr = np.asarray(smiles, dtype=object)
    fk_arr = np.asarray(formula_key)

    for bname, b_idxs in sorted(by_batch.items()):
        specs_b = [spectra[m] for m in b_idxs]
        pre_p = None if precomputed_batch_pairs is None else precomputed_batch_pairs.get(bname)
        ft, fs, st = _process_single_batch(
            b_idxs,
            mol_ids,
            mol_rows_nolib,
            mol_promoted_row,
            tot_in,
            keys_arr,
            smiles_arr,
            fk_arr,
            specs_b,
            cfg,
            precomputed_pairs=pre_p,
        )
        f_tan_total += ft
        f_struct_total += fs
        for k in ("n_anchors", "n_queries_updated", "n_bio_delta_edges", "n_smirks_hits", "n_scaf_hits"):
            agg_stats[k] += st[k]

    tot_out = tot_in + cfg.w_tan * f_tan_total + cfg.w_struct * f_struct_total

    # Optional UNIQ pass (strictly within each isolated batch)
    tot_out, uniq_info = apply_uniq_pass(
        mol_arr,
        n_mol,
        mol_ids,
        tot_out,
        frank,
        keys_arr,
        lib_sim,
        lib_cut,
        b_labels,
        cfg,
    )
    agg_stats.update(uniq_info)
    agg_stats["seconds"] = round(time.time() - t0, 3)
    return tot_out, agg_stats


# ---------------------------------------------------------------------------
# Official `judge.py cube --hook pipeline.isomer_rank.batch_delta_net:cube_hook`
# ---------------------------------------------------------------------------

_SPECTRA_CACHE: dict[str, dict[str, list[tuple]]] = {}
_BATCH_MAP_CACHE: dict[str, dict[str, str]] = {}
_PAIRS_CACHE: dict[tuple[str, str, int, float, tuple[str, ...]], tuple[np.ndarray, np.ndarray]] = {}


def _load_dev_spectra(ds: str) -> dict[str, list[tuple]]:
    if ds not in _SPECTRA_CACHE:
        if "casmi" in ds.lower():
            raise PermissionError(f"STRICT CASMI LOCK: batch_delta_net refused to load spectra for {ds!r}")
        import pandas as pd
        from pipeline.paths import INPUTS

        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pd.read_parquet(
            sp_path,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "precursor_mz"],
        )
        _SPECTRA_CACHE[ds] = A.molecule_spectra(df)
    return _SPECTRA_CACHE[ds]


def _dev_batch_ids(ds: str, mols: Sequence[str], *, gnps_batch_size: int = 400, seed: int = 0) -> list[str]:
    """Strict batch assignment for dev04 evaluation:
    - `enveda_natural_products`: 1 isolated batch (171 mols)
    - `timsbench_plant_standards`: 1 isolated batch (17 mols)
    - `public_natural_products`: strictly isolated per `source_studies` library
    - `gnps_timstof_stress`: strictly isolated deterministic batches of `<= gnps_batch_size` molecules
    """
    if "casmi" in ds.lower():
        raise PermissionError(f"STRICT CASMI LOCK: batch_delta_net refused dataset {ds!r}")
    if ds == "public_natural_products":
        if ds not in _BATCH_MAP_CACHE:
            from pipeline.evaluation import catalog

            pop = catalog.population(ds)[["case_id", "source_studies"]].drop_duplicates("case_id")
            _BATCH_MAP_CACHE[ds] = dict(
                zip(pop["case_id"].astype(str), pop["source_studies"].fillna("unknown").astype(str))
            )
        bmap = _BATCH_MAP_CACHE[ds]
        return [f"pubnp::{bmap.get(str(m), 'unknown')}" for m in mols]
    if ds == "gnps_timstof_stress":
        ids = sorted(str(m) for m in mols)
        order = np.random.default_rng(seed).permutation(len(ids))
        bmap = {ids[i]: f"gnps::b{k // gnps_batch_size}" for k, i in enumerate(order)}
        return [bmap[str(m)] for m in mols]
    return [f"{ds}::all" for _ in mols]


def _config_from_spec(spec: Mapping[str, Any]) -> DeltaNetConfig:
    """Build `DeltaNetConfig` from `hook_*` overrides in a `judge.py` spec."""
    kw: dict[str, Any] = {}
    for field_name in DeltaNetConfig.__dataclass_fields__:
        k = f"hook_{field_name}"
        if k in spec and spec[k] is not None:
            kw[field_name] = spec[k]
    return DeltaNetConfig(**kw)


# OOF-selected Track 1C configuration (strictly 5-fold OOF CV on np_0_4: w_tan=1.0 in all 5/5 folds, w_struct=0.0, UNIQ off)
RECOMMENDED_CONFIG = DeltaNetConfig(
    w_tan=1.0,
    w_struct=0.0,
    sim_mode="modcos",
    min_sim=0.50,
    min_matched=DEFAULT_MIN_MATCHED,
    window_da=DEFAULT_WINDOW_DA,
    sim_power=3.0,
    n_relatives=DEFAULT_N_RELATIVES,
    pool=DEFAULT_POOL,
    scope=DEFAULT_SCOPE,
    anchor_mode="nolib_conf",
    anchor_min_p1=0.70,
    anchor_min_margin=1.0,
    anchor_conf_power=1.0,
    delta_tol_da=DEFAULT_DELTA_TOL_DA,
    require_bio_delta=False,
    delta_boost=1.0,
    tan_power=2.0,
    eps=0.05,
    center_tan=True,
    query_max_p1=0.90,
    enable_uniq=False,
)


def cube_hook_recommended(ds: str, ctx: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Official `judge.py cube --hook` entry point using `RECOMMENDED_CONFIG` (allows `hook_*` overrides)."""
    merged_spec = {f"hook_{k}": v for k, v in RECOMMENDED_CONFIG.__dict__.items()}
    merged_spec.update(ctx.get("spec") or {})
    new_ctx = dict(ctx)
    new_ctx["spec"] = merged_spec
    return cube_hook(ds, new_ctx)


def cube_hook(ds: str, ctx: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray | None, float | np.ndarray]:
    """Official `judge.py cube --hook` entry point for Track 1C batch delta networking.

    Strictly isolated by dataset and within-dataset source library / realistic batch size.
    NEVER reads `is_answer` or any ground-truth label.
    """
    if "casmi" in str(ds).lower():
        raise PermissionError(f"STRICT CASMI LOCK: cube_hook refused dataset {ds!r}")
    spec = ctx.get("spec") or {}
    cfg = _config_from_spec(spec)
    mols = [str(m) for m in ctx["mols"]]
    mol_arr = ctx["mol_arr"]
    tot = ctx["tot"]
    lib_sim = ctx["lib_sim"]
    lib_cut = ctx["lib_cut"]
    sub = ctx["candidates"]

    if cfg.w_tan == 0.0 and cfg.w_struct == 0.0 and not cfg.enable_uniq:
        return tot, lib_sim, lib_cut

    gnps_bs = int(spec.get("hook_gnps_batch_size", 400))
    batch_ids = _dev_batch_ids(ds, mols, gnps_batch_size=gnps_bs, seed=0)
    sp_map = _load_dev_spectra(ds)
    spectra = [sp_map.get(m, []) for m in mols]

    # Cache within-batch spectral pair matrices across noref/twins/nolib modes (spectra don't change!)
    precomputed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    by_batch: dict[str, list[int]] = defaultdict(list)
    for idx, bl in enumerate(batch_ids):
        by_batch[bl].append(idx)
    for bl, idxs in by_batch.items():
        if len(idxs) < 2:
            continue
        cache_key = (ds, cfg.sim_mode, cfg.min_matched, float(cfg.window_da), tuple(mols[i] for i in idxs))
        if cache_key not in _PAIRS_CACHE:
            _PAIRS_CACHE[cache_key] = compute_batch_pairs(
                [spectra[i] for i in idxs],
                sim_mode=cfg.sim_mode,
                min_matched=cfg.min_matched,
                window_da=cfg.window_da,
            )
        precomputed[bl] = _PAIRS_CACHE[cache_key]

    tot_new, _info = apply_batch_delta_network(
        mol_arr=mol_arr,
        n_mol=len(mols),
        mol_ids=mols,
        tot=tot,
        frank=sub["formula_rank"].to_numpy(np.int32),
        keys=sub["key"].astype(str).to_numpy(),
        smiles=sub["smiles"].astype(str).to_numpy(),
        formula_key=sub["formula_key"].to_numpy(),
        spectra=spectra,
        lib_sim=lib_sim,
        lib_cut=lib_cut,
        batch_ids=batch_ids,
        config=cfg,
        precomputed_batch_pairs=precomputed,
    )
    return tot_new, lib_sim, lib_cut
