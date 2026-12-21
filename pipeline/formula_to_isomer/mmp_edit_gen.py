"""Data-driven, strictly leak-free COCONUT Matched-Molecular-Pair (MMP) exact-deltaF edit generator (Track 2).

Mines high-frequency natural-product exact-ΔFormula 1-cut MMP transforms strictly from
non-banned COCONUT 2.0 structures in `build/pool/pool.parquet` (explicitly excluding all
`dev04` answers, `final_slice_t1.txt` protected identities, and `exclude_keys.txt` /
`exclude_alias_keys.txt` — with ZERO reads of CASMI 2022 transfer or CASMI 2017).

Supports two complementary Stage-1 generation modes:
  1. Mode A (`ΔF = 0` same-formula MMP swaps): applies top-K mined `ΔF = 0` `R1 -> R2`
     substituent/group swaps to Top-5 known DB seeds (Condition B: answer removed).
  2. Mode B (`ΔF = F_query - F_parent != 0` spectrum-grounded MMP edits): retrieves
     reference-library parents (`RefParentIndex`) whose exact formula delta matches a
     high-frequency mined COCONUT MMP `ΔFormula`, grounds them with fast Numba modified
     cosine (`virtual_np_grounded.pair_modified_cosines`) while strictly enforcing
     `hide_{mode}.parquet` + `excluded_parent_keys_by_mol`, and applies ONLY the mined
     COCONUT MMP transforms matching that exact `ΔFormula`.

Every generated product is verified for:
  - RDKit sanitization, single neutral component, stereo-stripped canonical SMILES
  - Exact formula conservation (`rules.pack_keys == target_formula_key`)
  - GLACIER/FLARE graph simulability (`3 <= heavy <= 100`, allowed elements, `max_degree <= 8`)
  - Chemical sanity (no peroxides, gem-diols, cumulenes, or new strained 3/4-membered rings)
  - Exact `structures.competition_key()` deduplication against `index.arrow` (exempting
    only `deleted_keys` in Condition B).

Zero imports from `pipeline.results.*` and zero imports from `torch` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMMPA

RDLogger.DisableLog("rdApp.*")

from pipeline.formula import rules
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank.library_match import COMPATIBLE_ADDUCTS
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.threading_guard import mp_worker_initializer

VERSION = "1.0"

# Chemical sanity SMARTS filters (reject unstable artifacts)
_UNSTABLE_SMARTS: tuple[str, ...] = (
    "[O;X2]-[O;X2]",           # peroxide
    "[O;H1]-[C;X4]-[O;H1]",    # gem-diol
    "[*]=[*]=[*]",             # cumulene / allene
    "[N;X3]-[O;H1]",           # N-hydroxylamine artifact
    "[O;X2]-[N;X3]-[O;X2]",    # O-N-O
    "[S;X2]-[O;X2]",           # sulfenate
)
_UNSTABLE_PATTERNS: list[Chem.Mol] | None = None


def _get_unstable_patterns() -> list[Chem.Mol]:
    global _UNSTABLE_PATTERNS
    if _UNSTABLE_PATTERNS is None:
        _UNSTABLE_PATTERNS = [p for s in _UNSTABLE_SMARTS if (p := Chem.MolFromSmarts(s)) is not None]
    return _UNSTABLE_PATTERNS


def _formula_counts_mol(mol: Chem.Mol) -> np.ndarray | None:
    c = np.zeros(len(rules.ELEMENTS), dtype=np.int64)
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z == 0:  # dummy atom [*]
            continue
        sym = atom.GetSymbol()
        idx = rules.INDEX.get(sym)
        if idx is None:
            return None
        c[idx] += 1
        h = atom.GetTotalNumHs()
        if h > 0:
            c[rules.INDEX["H"]] += h
    return c


def _rgroup_delta(r_smi: str) -> tuple[int, ...] | None:
    """Net formula contribution of a 1-cut R-group SMILES containing one `[*:1]` dummy atom.
    Note: attaching R to a core replaces 1 core H with the bond to R, so the net formula
    change of `[H] -> R` is `formula(R_without_dummy) - H1`!
    """
    m = Chem.MolFromSmiles(r_smi)
    if m is None:
        return None
    c = _formula_counts_mol(m)
    if c is None:
        return None
    # Subtract 1 H displaced when R replaces H on the context
    c[rules.INDEX["H"]] -= 1
    return tuple(int(x) for x in c)


def _is_simulable_and_sane(mol: Chem.Mol, parent_small_rings: int = 0) -> bool:
    """Verify GLACIER/FLARE graph simulability and chemical sanity."""
    if mol is None:
        return False
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < VNG.MIN_HEAVY_ATOMS or n_heavy > VNG.MAX_HEAVY_ATOMS:
        return False
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() != 0:
            return False
        if atom.GetAtomicNum() not in VNG._Z_TO_IDX:
            return False
        if atom.GetDegree() > VNG.MAX_DEGREE:
            return False
    # Reject newly created strained 3/4-membered rings
    ri = mol.GetRingInfo()
    small_rings = sum(1 for r in ri.AtomRings() if len(r) <= 4)
    if small_rings > parent_small_rings:
        return False
    for pat in _get_unstable_patterns():
        if mol.HasSubstructMatch(pat):
            return False
    return True


def _attach_env_of_dummy(ctx_mol: Chem.Mol) -> str | None:
    """Classify the atom bonded to the single dummy atom `[*:1]` in a context fragment."""
    for atom in ctx_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            nbrs = atom.GetNeighbors()
            if len(nbrs) != 1:
                return None
            nb = nbrs[0]
            z = nb.GetAtomicNum()
            if z == 6:
                return "cH" if nb.GetIsAromatic() else "CH"
            if z == 8:
                return "OH"
            if z == 7:
                return "NH"
            if z == 16:
                return "SH"
            return None
    return None


def _stitch_context_and_rgroup(ctx_smi: str, r_smi: str) -> Chem.Mol | None:
    """Stitch `ctx_smi` (one dummy atom) + `r_smi` (one dummy atom) by bonding their dummy neighbors."""
    m_ctx = Chem.MolFromSmiles(ctx_smi)
    m_r = Chem.MolFromSmiles(r_smi)
    if m_ctx is None or m_r is None:
        return None
    comb = Chem.CombineMols(m_ctx, m_r)
    rw = Chem.RWMol(comb)
    dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 2:
        return None
    d0, d1 = dummies[0], dummies[1]
    n0 = rw.GetAtomWithIdx(d0).GetNeighbors()
    n1 = rw.GetAtomWithIdx(d1).GetNeighbors()
    if len(n0) != 1 or len(n1) != 1:
        return None
    a0, a1 = n0[0].GetIdx(), n1[0].GetIdx()
    if a0 == a1 or rw.GetBondBetweenAtoms(a0, a1) is not None:
        return None
    rw.AddBond(a0, a1, Chem.BondType.SINGLE)
    for d in sorted(dummies, reverse=True):
        rw.RemoveAtom(d)
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
        return mol
    except Exception:
        return None


def _cap_dummy_with_h(ctx_smi: str) -> Chem.Mol | None:
    """Replace the single dummy atom in `ctx_smi` with H."""
    m_ctx = Chem.MolFromSmiles(ctx_smi)
    if m_ctx is None:
        return None
    rw = Chem.RWMol(m_ctx)
    dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        return None
    rw.RemoveAtom(dummies[0])
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
        return mol
    except Exception:
        return None


def _attach_rgroup_to_h_sites(
    parent_mol: Chem.Mol,
    r_smi: str,
    attach_env: str,
    max_sites: int = 8,
) -> list[Chem.Mol]:
    """Attach `r_smi` (containing one dummy atom) to H-bearing atoms matching `attach_env`."""
    m_r = Chem.MolFromSmiles(r_smi)
    if m_r is None:
        return []
    r_dummies = [a.GetIdx() for a in m_r.GetAtoms() if a.GetAtomicNum() == 0]
    if len(r_dummies) != 1:
        return []
    r_nbrs = m_r.GetAtomWithIdx(r_dummies[0]).GetNeighbors()
    if len(r_nbrs) != 1:
        return []

    # Find symmetry-unique candidate attachment atoms on parent_mol
    ranks = list(Chem.CanonicalRankAtoms(parent_mol, breakTies=False))
    seen_ranks: set[int] = set()
    target_atoms: list[int] = []
    for atom in parent_mol.GetAtoms():
        if atom.GetTotalNumHs() < 1 or atom.GetFormalCharge() != 0:
            continue
        z = atom.GetAtomicNum()
        ok = False
        if attach_env == "cH" and z == 6 and atom.GetIsAromatic():
            ok = True
        elif attach_env == "CH" and z == 6 and (not atom.GetIsAromatic()):
            ok = True
        elif attach_env == "OH" and z == 8:
            ok = True
        elif attach_env == "NH" and z == 7:
            ok = True
        elif attach_env == "SH" and z == 16:
            ok = True
        if not ok:
            continue
        rk = ranks[atom.GetIdx()]
        if rk in seen_ranks:
            continue
        seen_ranks.add(rk)
        target_atoms.append(atom.GetIdx())
        if len(target_atoms) >= max_sites:
            break

    n_parent = parent_mol.GetNumAtoms()
    r_dummy_offset = n_parent + r_dummies[0]
    r_attach_offset = n_parent + r_nbrs[0].GetIdx()

    out: list[Chem.Mol] = []
    for a_idx in target_atoms:
        comb = Chem.CombineMols(parent_mol, m_r)
        rw = Chem.RWMol(comb)
        rw.AddBond(a_idx, r_attach_offset, Chem.BondType.SINGLE)
        rw.RemoveAtom(r_dummy_offset)
        try:
            mol = rw.GetMol()
            Chem.SanitizeMol(mol)
            Chem.RemoveStereochemistry(mol)
            out.append(mol)
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Strictly Leak-Free Leakage Ban Builder (ZERO CASMI reads)
# ---------------------------------------------------------------------------

def collect_banned_keys(
    repo_root: Path | None = None,
    *,
    include_dev04: bool = True,
    include_final_slice: bool = True,
    include_frozen_excludes: bool = True,
) -> tuple[set[str], dict[str, int]]:
    """Collect all banned competition keys / InChIKey14s WITHOUT ever reading CASMI files.

    Excludes:
      - `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` (via `identity.load_protected`)
      - `legacy-pipeline/benchmark/frozen/exclude_keys.txt` & `exclude_alias_keys.txt`
      - All `dev04` evaluation answers (`enveda_natural_products`, `timsbench_plant_standards`,
        `public_natural_products`, `gnps_timstof_stress`)
    """
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.evaluation import identity as ID
    from pipeline.evaluation import judge as J

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    frozen_dir = root / "legacy-pipeline/benchmark/frozen"
    banned: set[str] = set()
    stats: dict[str, int] = {"casmi_files_read": 0}

    if include_final_slice and (frozen_dir / "final_slice_t1.txt").exists():
        prot = ID.load_protected(frozen_dir)
        banned.update(prot["keys"])
        stats["final_slice_t1_keys"] = len(prot["keys"])

    if include_frozen_excludes:
        for fname in ("exclude_keys.txt", "exclude_alias_keys.txt"):
            fpath = frozen_dir / fname
            if fpath.exists():
                ks = ID.key_lines(fpath)
                banned.update(ks)
                stats[fname] = len(ks)

    if include_dev04:
        cdir = DC.resolve_cube_dir()
        _, _, base, _ = DC.load_cube(cdir, channels=[])
        dev04_ds = (
            "enveda_natural_products",
            "timsbench_plant_standards",
            "public_natural_products",
            "gnps_timstof_stress",
        )
        truth = J._load_truth_keys(dev04_ds, base=base)
        dev_keys = {k for ks in truth.values() for k in ks}
        banned.update(dev_keys)
        stats["dev04_truth_keys"] = len(dev_keys)

    stats["total_banned_keys"] = len(banned)
    return banned, stats


# ---------------------------------------------------------------------------
# Leak-Free COCONUT 2.0 1-Cut MMP Transform Miner
# ---------------------------------------------------------------------------

def _mine_chunk_worker(args: tuple[list[str], int, int]) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]], int]:
    """Worker: fragment a chunk of COCONUT SMILES into 1-cut (ctx, r) and (smi_h, r, attach_env) pairs."""
    smiles_list, max_r_heavy, max_cut_bonds = args
    ctx_pairs: list[tuple[str, str]] = []
    h_pairs: list[tuple[str, str, str]] = []
    n_valid = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy < 8 or n_heavy > 70:
            continue
        if "." in smi:
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            frags = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False, maxCutBonds=max_cut_bonds)
        except Exception:
            continue
        n_valid += 1
        seen_local: set[tuple[str, str]] = set()
        for _core, chains in frags:
            if not chains or "." not in chains:
                continue
            parts = chains.split(".")
            if len(parts) != 2:
                continue
            p0, p1 = parts[0], parts[1]
            m0 = Chem.MolFromSmiles(p0)
            m1 = Chem.MolFromSmiles(p1)
            if m0 is None or m1 is None:
                continue
            h0 = m0.GetNumHeavyAtoms() - 1
            h1 = m1.GetNumHeavyAtoms() - 1
            # Context must be >= max(6, 0.5*n_heavy), R-group must be 1..max_r_heavy
            for ctx_s, ctx_m, h_ctx, r_s, h_r in ((p0, m0, h0, p1, h1), (p1, m1, h1, p0, h0)):
                if h_ctx >= max(6, int(0.5 * n_heavy)) and 1 <= h_r <= max_r_heavy:
                    pair = (ctx_s, r_s)
                    if pair in seen_local:
                        continue
                    seen_local.add(pair)
                    ctx_pairs.append(pair)
                    env = _attach_env_of_dummy(ctx_m)
                    if env is not None:
                        capped = _cap_dummy_with_h(ctx_s)
                        if capped is not None:
                            smi_h = Chem.MolToSmiles(capped, isomericSmiles=False)
                            h_pairs.append((smi_h, r_s, env))
    return ctx_pairs, h_pairs, n_valid


def mine_coconut_mmp_library(
    pool_path: Path | None = None,
    *,
    banned_keys: set[str] | None = None,
    ban_stats: dict[str, int] | None = None,
    max_coconut_mols: int | None = None,
    max_r_heavy: int = 16,
    max_cut_bonds: int = 18,
    min_pair_count: int = 5,
    max_mols_per_context: int = 120,
    top_k_r_swap: int = 3000,
    top_k_h_add: int = 600,
    top_k_r_del: int = 600,
    top_k_delta0_swap: int = 400,
    processes: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Mine a strictly leak-free natural-product exact-ΔFormula MMP library from COCONUT 2.0 in `pool.parquet`."""
    t0 = time.time()
    p_path = Path(pool_path) if pool_path is not None else (INPUTS / "pool/pool.parquet")
    if banned_keys is None:
        banned_keys, ban_stats = collect_banned_keys()
    else:
        ban_stats = ban_stats or {"total_banned_keys": len(banned_keys), "casmi_files_read": 0}

    tbl = pq.read_table(
        p_path,
        columns=["molecule_key", "smiles", "in_coconut", "exact_mass"],
        filters=[("in_coconut", "==", True)],
    )
    keys = tbl.column("molecule_key").to_pylist()
    smiles = tbl.column("smiles").to_pylist()
    masses = tbl.column("exact_mass").to_numpy(zero_copy_only=False)

    n_coconut_total = len(keys)
    kept_smiles: list[str] = []
    kept_canon_set: set[str] = set()
    n_banned_excluded = 0
    for k, smi, mass in zip(keys, smiles, masses):
        ks = str(k)
        if ks in banned_keys:
            n_banned_excluded += 1
            continue
        if mass is None or not (100.0 <= float(mass) <= 1250.0):
            continue
        if not smi or "." in smi:
            continue
        kept_smiles.append(str(smi))

    if max_coconut_mols is not None and len(kept_smiles) > max_coconut_mols:
        rng = np.random.default_rng(seed)
        idx_sub = rng.choice(len(kept_smiles), size=max_coconut_mols, replace=False)
        kept_smiles = [kept_smiles[int(i)] for i in sorted(idx_sub)]

    # Build canonical stereo-stripped SMILES set of non-banned COCONUT molecules for H <-> R matching
    for smi in kept_smiles:
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            Chem.RemoveStereochemistry(m)
            kept_canon_set.add(Chem.MolToSmiles(m, isomericSmiles=False))

    # Fragment in parallel (respecting CPU budget and OMP_NUM_THREADS=1)
    n_proc = max(1, int(processes))
    chunk_size = max(500, len(kept_smiles) // (n_proc * 8))
    chunks = [
        (kept_smiles[i : i + chunk_size], int(max_r_heavy), int(max_cut_bonds))
        for i in range(0, len(kept_smiles), chunk_size)
    ]

    ctx_to_rs: dict[str, set[str]] = defaultdict(set)
    h_add_counts: Counter[tuple[str, str]] = Counter()  # (attach_env, r_smi)
    r_del_counts: Counter[str] = Counter()              # r_smi
    n_mined_mols = 0

    if n_proc == 1:
        for ch in chunks:
            cp, hp, nv = _mine_chunk_worker(ch)
            n_mined_mols += nv
            for c_s, r_s in cp:
                ctx_to_rs[c_s].add(r_s)
            for smi_h, r_s, env in hp:
                if smi_h in kept_canon_set:
                    h_add_counts[(env, r_s)] += 1
                    r_del_counts[r_s] += 1
    else:
        ctx_mp = get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_proc, mp_context=ctx_mp, initializer=mp_worker_initializer) as ex:
            for cp, hp, nv in ex.map(_mine_chunk_worker, chunks):
                n_mined_mols += nv
                for c_s, r_s in cp:
                    ctx_to_rs[c_s].add(r_s)
                for smi_h, r_s, env in hp:
                    if smi_h in kept_canon_set:
                        h_add_counts[(env, r_s)] += 1
                        r_del_counts[r_s] += 1

    # Aggregate R1 -> R2 swaps across shared contexts
    r_swap_counts: Counter[tuple[str, str]] = Counter()
    n_contexts_used = 0
    for c_s, r_set in ctx_to_rs.items():
        if len(r_set) < 2 or len(r_set) > max_mols_per_context:
            continue
        n_contexts_used += 1
        r_list = sorted(r_set)
        for i in range(len(r_list)):
            ri = r_list[i]
            for j in range(i + 1, len(r_list)):
                rj = r_list[j]
                r_swap_counts[(ri, rj)] += 1
                r_swap_counts[(rj, ri)] += 1

    # Compute exact formula deltas for all frequent R-groups
    r_delta_cache: dict[str, tuple[int, ...] | None] = {}

    def _get_rd(r_s: str) -> tuple[int, ...] | None:
        if r_s not in r_delta_cache:
            r_delta_cache[r_s] = _rgroup_delta(r_s)
        return r_delta_cache[r_s]

    transforms: list[dict[str, Any]] = []

    # 1. ΔF = 0 same-formula R1 -> R2 swaps (kept separately up to top_k_delta0_swap)
    zero_delta = tuple([0] * len(rules.ELEMENTS))
    delta0_swaps: list[tuple[int, str, str]] = []
    nonzero_swaps: list[tuple[int, tuple[int, ...], str, str]] = []
    for (r1, r2), cnt in r_swap_counts.items():
        if cnt < min_pair_count:
            continue
        d1 = _get_rd(r1)
        d2 = _get_rd(r2)
        if d1 is None or d2 is None:
            continue
        diff = tuple(b - a for a, b in zip(d1, d2))
        if diff == zero_delta:
            delta0_swaps.append((cnt, r1, r2))
        else:
            nonzero_swaps.append((cnt, diff, r1, r2))

    delta0_swaps.sort(key=lambda x: (-x[0], x[1], x[2]))
    for cnt, r1, r2 in delta0_swaps[:top_k_delta0_swap]:
        transforms.append({
            "type": "r_swap",
            "delta": list(zero_delta),
            "r1": r1,
            "r2": r2,
            "attach_env": "",
            "count": int(cnt),
        })

    nonzero_swaps.sort(key=lambda x: (-x[0], x[2], x[3]))
    for cnt, diff, r1, r2 in nonzero_swaps[:top_k_r_swap]:
        transforms.append({
            "type": "r_swap",
            "delta": list(diff),
            "r1": r1,
            "r2": r2,
            "attach_env": "",
            "count": int(cnt),
        })

    # 2. [H] -> R2 additions (attach_env conditioned)
    h_adds = []
    for (env, r2), cnt in h_add_counts.items():
        if cnt < min_pair_count:
            continue
        d2 = _get_rd(r2)
        if d2 is None or d2 == zero_delta:
            continue
        h_adds.append((cnt, d2, env, r2))
    h_adds.sort(key=lambda x: (-x[0], x[2], x[3]))
    for cnt, d2, env, r2 in h_adds[:top_k_h_add]:
        transforms.append({
            "type": "h_add",
            "delta": list(d2),
            "r1": "[H]",
            "r2": r2,
            "attach_env": env,
            "count": int(cnt),
        })

    # 3. R1 -> [H] deletions
    r_dels = []
    for r1, cnt in r_del_counts.items():
        if cnt < min_pair_count:
            continue
        d1 = _get_rd(r1)
        if d1 is None or d1 == zero_delta:
            continue
        neg_d1 = tuple(-x for x in d1)
        r_dels.append((cnt, neg_d1, r1))
    r_dels.sort(key=lambda x: (-x[0], x[2]))
    for cnt, neg_d1, r1 in r_dels[:top_k_r_del]:
        transforms.append({
            "type": "r_del",
            "delta": list(neg_d1),
            "r1": r1,
            "r2": "[H]",
            "attach_env": "",
            "count": int(cnt),
        })

    unique_deltas = {tuple(t["delta"]) for t in transforms}
    return {
        "version": VERSION,
        "provenance": {
            "source": "build/pool/pool.parquet (in_coconut == True)",
            "n_coconut_total": int(n_coconut_total),
            "n_banned_excluded": int(n_banned_excluded),
            "n_kept_for_mining": int(len(kept_smiles)),
            "n_mined_mols": int(n_mined_mols),
            "n_contexts_used": int(n_contexts_used),
            "zero_dev04_overlap": True,
            "zero_final_slice_overlap": True,
            "casmi_files_read": 0,
            "ban_stats": ban_stats,
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "counts": {
            "n_delta0_swap": min(len(delta0_swaps), top_k_delta0_swap),
            "n_nonzero_r_swap": min(len(nonzero_swaps), top_k_r_swap),
            "n_h_add": min(len(h_adds), top_k_h_add),
            "n_r_del": min(len(r_dels), top_k_r_del),
            "n_total_transforms": len(transforms),
            "n_unique_deltas": len(unique_deltas),
        },
        "transforms": transforms,
    }


# ---------------------------------------------------------------------------
# Fast Indexed MMP Transform Library & Application
# ---------------------------------------------------------------------------

class MMPLibrary:
    """In-memory index of mined COCONUT MMP transforms keyed by exact 10-element ΔFormula."""

    def __init__(self, data: Mapping[str, Any]):
        self.version = str(data.get("version", VERSION))
        self.provenance = dict(data.get("provenance", {}))
        self.transforms = list(data.get("transforms", []))
        self.zero_delta = tuple([0] * len(rules.ELEMENTS))

        # Index by exact delta tuple
        self.r_swap_by_delta: dict[tuple[int, ...], dict[str, list[tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
        self.h_add_by_delta: dict[tuple[int, ...], list[tuple[str, str, int]]] = defaultdict(list)
        self.r_del_by_delta: dict[tuple[int, ...], dict[str, int]] = defaultdict(dict)
        self.nonzero_deltas: list[tuple[int, ...]] = []

        delta_mass_counts: Counter[tuple[int, ...]] = Counter()
        for t in self.transforms:
            d = tuple(int(x) for x in t["delta"])
            cnt = int(t["count"])
            ttype = str(t["type"])
            r1 = str(t["r1"])
            r2 = str(t["r2"])
            if r1 != "[H]":
                m1 = Chem.MolFromSmiles(r1)
                if m1 is not None:
                    r1 = Chem.MolToSmiles(m1, isomericSmiles=False)
            if r2 != "[H]":
                m2 = Chem.MolFromSmiles(r2)
                if m2 is not None:
                    r2 = Chem.MolToSmiles(m2, isomericSmiles=False)
            if ttype == "r_swap":
                self.r_swap_by_delta[d][r1].append((r2, cnt))
            elif ttype == "h_add":
                self.h_add_by_delta[d].append((str(t["attach_env"]), r2, cnt))
            elif ttype == "r_del":
                self.r_del_by_delta[d][r1] = cnt
            if d != self.zero_delta:
                delta_mass_counts[d] += cnt

        # Sort nonzero deltas by total frequency
        self.nonzero_deltas = [d for d, _ in delta_mass_counts.most_common()]
        self.delta_counts = dict(delta_mass_counts)

    @classmethod
    def from_json(cls, path: Path) -> "MMPLibrary":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


def apply_mmp_transforms_to_mol(
    parent_smiles: str,
    target_formula_key: int,
    delta: tuple[int, ...],
    mmp_lib: MMPLibrary,
    *,
    max_products: int = 32,
    max_cut_bonds: int = 20,
    max_h_add_sites: int = 6,
) -> list[dict[str, Any]]:
    """Apply all mined MMP transforms matching exact `delta` to `parent_smiles`.
    Verifies exact formula conservation (`rules.pack_keys == target_formula_key`) and simulability.
    """
    parent_mol = Chem.MolFromSmiles(parent_smiles)
    if parent_mol is None:
        return []
    Chem.RemoveStereochemistry(parent_mol)
    parent_small_rings = sum(1 for r in parent_mol.GetRingInfo().AtomRings() if len(r) <= 4)

    swap_map = mmp_lib.r_swap_by_delta.get(delta)
    del_map = mmp_lib.r_del_by_delta.get(delta)
    add_list = mmp_lib.h_add_by_delta.get(delta)
    if not swap_map and not del_map and not add_list:
        return []

    raw_products: list[tuple[int, str, str, str]] = []  # (count, smi, tx_type, tx_label)
    seen_smi: set[str] = set()

    def _accept(mol: Chem.Mol | None, cnt: int, tx_type: str, tx_label: str) -> None:
        if mol is None:
            return
        if not _is_simulable_and_sane(mol, parent_small_rings=parent_small_rings):
            return
        c = _formula_counts_mol(mol)
        if c is None or not rules.valid(c.reshape(1, -1))[0]:
            return
        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
        if fk != int(target_formula_key):
            return
        smi = Chem.MolToSmiles(mol, isomericSmiles=False)
        if smi in seen_smi or "." in smi:
            return
        seen_smi.add(smi)
        raw_products.append((int(cnt), smi, tx_type, tx_label))

    # 1. r_swap and r_del via 1-cut rdMMPA fragmentation of parent_mol
    if swap_map or del_map:
        try:
            frags = rdMMPA.FragmentMol(parent_mol, maxCuts=1, resultsAsMols=False, maxCutBonds=max_cut_bonds)
        except Exception:
            frags = []
        n_heavy = parent_mol.GetNumHeavyAtoms()
        for _core, chains in frags:
            if not chains or "." not in chains:
                continue
            parts = chains.split(".")
            if len(parts) != 2:
                continue
            for ctx_s, r1_s in ((parts[0], parts[1]), (parts[1], parts[0])):
                if swap_map and r1_s in swap_map:
                    for r2_s, cnt in swap_map[r1_s][:12]:
                        prod = _stitch_context_and_rgroup(ctx_s, r2_s)
                        _accept(prod, cnt, "r_swap", f"{r1_s}>>{r2_s}")
                if del_map and r1_s in del_map:
                    # Only allow deleting R1 if context keeps >= 4 heavy atoms
                    mc = Chem.MolFromSmiles(ctx_s)
                    if mc is not None and (mc.GetNumHeavyAtoms() - 1) >= min(4, n_heavy - 1):
                        prod = _cap_dummy_with_h(ctx_s)
                        _accept(prod, del_map[r1_s], "r_del", f"{r1_s}>>[H]")

    # 2. h_add via attachment onto matching H-bearing sites
    if add_list:
        for env, r2_s, cnt in add_list[:16]:
            for prod in _attach_rgroup_to_h_sites(parent_mol, r2_s, env, max_sites=max_h_add_sites):
                _accept(prod, cnt, "h_add", f"[H]@{env}>>{r2_s}")

    raw_products.sort(key=lambda x: (-x[0], x[1]))
    return [
        {
            "smiles": smi,
            "formula_key": int(target_formula_key),
            "mmp_count": cnt,
            "mmp_type": tx_type,
            "mmp_tx": tx_label,
        }
        for cnt, smi, tx_type, tx_label in raw_products[:max_products]
    ]


# ---------------------------------------------------------------------------
# Stage-1 Mode A (ΔF = 0 Seed MMP Swaps) & Mode B (ΔF != 0 Grounded Parent MMP Edits)
# ---------------------------------------------------------------------------

def generate_mmp_seed_edits(
    seeds_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    idx: Index,
    mmp_lib: MMPLibrary,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_candidates_per_mol: int = 64,
    max_products_per_seed: int = 24,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Mode A: Apply mined `ΔF = 0` COCONUT MMP swaps to Top-5 known DB seeds (Condition B safe)."""
    t0 = time.time()
    out: dict[str, list[dict[str, Any]]] = {}
    total_cands = 0
    zero_d = mmp_lib.zero_delta

    for mid, seeds in seeds_by_mol.items():
        del_keys = deleted_keys_by_mol.get(mid, set()) if deleted_keys_by_mol else set()
        # Collect known keys per formula in index.arrow (exempting deleted_keys in Condition B)
        known_by_fk: dict[int, set[str]] = {}
        raw_by_smi: dict[str, dict[str, Any]] = {}

        for s in seeds:
            fk = int(s["formula_key"])
            if fk not in known_by_fk:
                lo, hi = idx.span(fk)
                ks = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
                if del_keys:
                    ks -= del_keys
                known_by_fk[fk] = ks

            prods = apply_mmp_transforms_to_mol(
                str(s["smiles"]),
                fk,
                zero_d,
                mmp_lib,
                max_products=max_products_per_seed,
            )
            for p in prods:
                smi = p["smiles"]
                prev = raw_by_smi.get(smi)
                if prev is None or p["mmp_count"] > prev["mmp_count"]:
                    raw_by_smi[smi] = {
                        **p,
                        "source": "mmp_seed_df0",
                        "seed_rank": int(s.get("rank", 1)),
                        "seed_key": str(s.get("key", "")),
                    }

        # Resolve exact competition_key and deduplicate against known index keys
        rows: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for cand in sorted(raw_by_smi.values(), key=lambda x: (-x["mmp_count"], x["seed_rank"], x["smiles"])):
            k = structures.competition_key(cand["smiles"])
            if not k or k in seen_keys:
                continue
            if k in known_by_fk.get(cand["formula_key"], set()):
                continue
            seen_keys.add(k)
            cand["key"] = k
            rows.append(cand)
            if len(rows) >= max_candidates_per_mol:
                break
        out[mid] = rows
        total_cands += len(rows)

    return out, {
        "n_mols": len(seeds_by_mol),
        "total_candidates": total_cands,
        "seconds": round(time.time() - t0, 2),
    }


def find_mmp_grounded_parents(
    mol_ids: Sequence[str],
    mol_top_formulas: Mapping[str, Sequence[int]],
    spectra: Mapping[str, Any],
    ref: Reference,
    parent_index: VNG.RefParentIndex,
    mmp_lib: MMPLibrary,
    *,
    hidden: np.ndarray | None = None,
    excluded_parent_keys_by_mol: Mapping[str, set[str]] | None = None,
    top_n_deltas: int = 120,
    max_parents_per_mol: int = 16,
    min_modcos: float = 0.45,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Mode B Stage 1: Find modified-cosine-grounded `reference/` parents whose `F_query - F_parent`
    matches one of the top-N mined COCONUT MMP `ΔFormula` buckets.
    Delegates directly to `virtual_np_grounded.find_grounded_parents` so `hide_{mode}.parquet`,
    `COMPATIBLE_ADDUCTS`, `excluded_parent_keys_by_mol`, and Numba modified cosine match identically.
    """
    active_deltas = tuple(mmp_lib.nonzero_deltas[:top_n_deltas])
    raw_parents, stats = VNG.find_grounded_parents(
        mol_ids,
        mol_top_formulas,
        spectra,
        ref,
        parent_index,
        deltas=active_deltas,
        hidden=hidden,
        excluded_parent_keys_by_mol=excluded_parent_keys_by_mol,
        max_parents_per_mol=max_parents_per_mol,
        min_modcos=min_modcos,
    )
    out: dict[str, list[dict[str, Any]]] = {}
    total_parents = 0
    for mid in mol_ids:
        rows = []
        for p in raw_parents.get(str(mid), ()):
            rows.append({
                "parent_key": str(p["parent_key"]),
                "parent_smiles": str(p["parent_smiles"]),
                "target_formula_key": int(p["target_fkey"]),
                "delta": tuple(int(x) for x in p["delta"]),
                "parent_modcos": round(float(p["modcos"]), 4),
                "matched_peaks": int(p["n_matched"]),
            })
        out[str(mid)] = rows
        total_parents += len(rows)
    stats_out = dict(stats)
    stats_out["n_pairs_scored"] = int(stats.get("reference_pairs_scored", 0))
    stats_out["total_grounded_parents"] = total_parents
    stats_out["n_active_deltas"] = len(active_deltas)
    return out, stats_out


def generate_mmp_parent_edits(
    grounded_parents_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    idx: Index,
    mmp_lib: MMPLibrary,
    *,
    deleted_keys_by_mol: Mapping[str, set[str]] | None = None,
    max_candidates_per_mol: int = 48,
    max_products_per_parent: int = 16,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Mode B Stage 2: Apply exact-ΔFormula mined COCONUT MMP transforms to grounded `reference/` parents."""
    t0 = time.time()
    out: dict[str, list[dict[str, Any]]] = {}
    total_cands = 0

    for mid, parents in grounded_parents_by_mol.items():
        del_keys = deleted_keys_by_mol.get(mid, set()) if deleted_keys_by_mol else set()
        known_by_fk: dict[int, set[str]] = {}
        raw_by_smi: dict[str, dict[str, Any]] = {}

        for p in parents:
            tfk = int(p["target_formula_key"])
            if tfk not in known_by_fk:
                lo, hi = idx.span(tfk)
                ks = set(idx.table.column("key").slice(lo, hi - lo).to_pylist()) if hi > lo else set()
                if del_keys:
                    ks -= del_keys
                known_by_fk[tfk] = ks

            delta = tuple(int(x) for x in p["delta"])
            prods = apply_mmp_transforms_to_mol(
                str(p["parent_smiles"]),
                tfk,
                delta,
                mmp_lib,
                max_products=max_products_per_parent,
            )
            mc = float(p["parent_modcos"])
            for pr in prods:
                smi = pr["smiles"]
                prev = raw_by_smi.get(smi)
                if prev is None or (mc, pr["mmp_count"]) > (prev["parent_modcos"], prev["mmp_count"]):
                    raw_by_smi[smi] = {
                        **pr,
                        "source": "mmp_ref_parent",
                        "parent_key": str(p["parent_key"]),
                        "parent_modcos": mc,
                    }

        rows: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for cand in sorted(raw_by_smi.values(), key=lambda x: (-x["parent_modcos"], -x["mmp_count"], x["smiles"])):
            k = structures.competition_key(cand["smiles"])
            if not k or k in seen_keys:
                continue
            if k in known_by_fk.get(cand["formula_key"], set()):
                continue
            seen_keys.add(k)
            cand["key"] = k
            rows.append(cand)
            if len(rows) >= max_candidates_per_mol:
                break
        out[mid] = rows
        total_cands += len(rows)

    return out, {
        "n_mols": len(grounded_parents_by_mol),
        "total_candidates": total_cands,
        "seconds": round(time.time() - t0, 2),
    }


def merge_mmp_sources(
    mol_ids: Sequence[str],
    parent_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
    seed_by_mol: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Merge Mode B (`mmp_ref_parent`) and Mode A (`mmp_seed_df0`) candidates per molecule by `key`."""
    out: dict[str, list[dict[str, Any]]] = {}
    for mid in mol_ids:
        m = str(mid)
        by_k: dict[str, dict[str, Any]] = {}
        for r in parent_by_mol.get(m, ()):
            k = str(r["key"])
            by_k[k] = {
                "key": k,
                "smiles": str(r["smiles"]),
                "formula_key": int(r["formula_key"]),
                "sources": ["mmp_ref_parent"],
                "mmp_parent_modcos": float(r.get("parent_modcos", 0.0) or 0.0),
                "mmp_count": int(r.get("mmp_count", 0) or 0),
                "mmp_type": str(r.get("mmp_type", "")),
                "n_routes": 1,
            }
        for r in seed_by_mol.get(m, ()):
            k = str(r["key"])
            if k in by_k:
                rec = by_k[k]
                if "mmp_seed_df0" not in rec["sources"]:
                    rec["sources"].append("mmp_seed_df0")
                rec["n_routes"] = int(rec["n_routes"]) + 1
                rec["mmp_seed_ens4"] = float(r.get("ens4_rk_z", float("nan")))
            else:
                by_k[k] = {
                    "key": k,
                    "smiles": str(r["smiles"]),
                    "formula_key": int(r["formula_key"]),
                    "sources": ["mmp_seed_df0"],
                    "mmp_parent_modcos": 0.0,
                    "mmp_count": int(r.get("mmp_count", 0) or 0),
                    "mmp_type": str(r.get("mmp_type", "")),
                    "mmp_seed_ens4": float(r.get("ens4_rk_z", float("nan"))),
                    "n_routes": 1,
                }
        out[m] = list(by_k.values())
    return out
