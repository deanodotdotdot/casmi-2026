"""Task 3: Idea #58 Kill-Test — Biogenic COCONUT 2.0 SAFE Vocabulary + FLARE v2 Beam
Decoration & Linker Morphing (0-CU CPU, zero CASMI reads).

Evaluates on the exact 36 MassSpecGym-unseen `not_generated` targets (and all 50 targets)
from `pipeline/results/track2_w9b_safegpt/killtest_36_unseen.json` using:
  1. Pure-RDKit leak-free COCONUT 2.0 biogenic 1-attachment sidechain & 2-attachment linker
     dictionaries keyed by exact 10-element ΔFormula (strictly excluding `in_library`,
     `ref.keys`, `collect_banned_keys()`, `final_slice_t1.txt`, and all 50 targets).
  2. Exact-ΔFormula 1-attachment decoration, 2-attachment decoration, 2-cut linker morphing,
     and ΔF=0 biogenic sidechain swaps on Condition B Top-5 truth-deleted seeds & Murcko cores.
  3. FLARE v2 (`flare_v2_ema.pt`, `strip_stereo=False`) Peak-to-Atom MaxSim ranking to
     measure exact IK14 recall at K <= 6 (primary kill gate: need >= 3/36 = 8.3%), K <= 10,
     and Raw (all generated).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMMPA
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.flare import scorer as flare_scorer
from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS

OUT_DIR = Path(__file__).resolve().parent
FLARE_V2_CKPT = INPUTS / "flare/flare_v2_ema.pt"
W9B_KILLTEST = ROOT / "pipeline/results/track2_w9b_safegpt/killtest_36_unseen.json"
N_PROC = 4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rgroup_delta(r_smi: str, n_dummies: int = 1) -> tuple[int, ...] | None:
    """Exact 10-element ΔFormula added when attaching an n_dummies-attachment fragment (replacing n_dummies H)."""
    m = Chem.MolFromSmiles(r_smi)
    if m is None:
        return None
    counts = np.zeros(len(rules.ELEMENTS), dtype=np.int64)
    dummy_cnt = 0
    for a in m.GetAtoms():
        z = a.GetAtomicNum()
        if z == 0:
            dummy_cnt += 1
            continue
        idx = VNG._Z_TO_IDX.get(z)
        if idx is None:
            return None
        counts[idx] += 1
        counts[1] += a.GetTotalNumHs()
        if a.GetFormalCharge() != 0:
            return None
    if dummy_cnt != n_dummies:
        return None
    counts[1] -= n_dummies  # replaces n_dummies H atoms on core/outer fragments
    return tuple(int(x) for x in counts.tolist())


def _mine_biogenic_chunk(args: tuple[list[str], bool]) -> tuple[Counter[str], Counter[str], int]:
    """Worker: mine 1-attachment biogenic sidechains and (optionally) 2-attachment linkers."""
    smiles_list, do_2cut = args
    r1_counts: Counter[str] = Counter()
    l2_counts: Counter[str] = Counter()
    n_ok = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        nh = mol.GetNumHeavyAtoms()
        if nh < 8 or nh > 65:
            continue
        Chem.RemoveStereochemistry(mol)
        n_ok += 1
        try:
            frags1 = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False, maxCutBonds=16)
        except Exception:
            frags1 = []
        seen1: set[str] = set()
        for _core, chains in frags1:
            if not chains or "." not in chains:
                continue
            parts = chains.split(".")
            if len(parts) != 2:
                continue
            for p in parts:
                mp = Chem.MolFromSmiles(p)
                if mp is None:
                    continue
                hp = mp.GetNumHeavyAtoms() - 1
                if 1 <= hp <= 18 and hp <= nh - 5:
                    cp = Chem.MolToSmiles(mp, isomericSmiles=False)
                    if cp not in seen1:
                        seen1.add(cp)
                        r1_counts[cp] += 1

        if do_2cut and nh <= 55:
            try:
                frags2 = rdMMPA.FragmentMol(mol, maxCuts=2, resultsAsMols=False, maxCutBonds=10)
            except Exception:
                frags2 = []
            seen2: set[str] = set()
            for core, chains in frags2:
                if not core or "." in core:
                    continue
                if "[*:1]" not in core or "[*:2]" not in core:
                    continue
                mc = Chem.MolFromSmiles(core)
                if mc is None:
                    continue
                hc = mc.GetNumHeavyAtoms() - 2
                if 1 <= hc <= 14:
                    cc = Chem.MolToSmiles(mc, isomericSmiles=False)
                    if cc not in seen2:
                        seen2.add(cc)
                        l2_counts[cc] += 1
    return r1_counts, l2_counts, n_ok


def mine_biogenic_vocab(
    extra_ban_ik14s: set[str],
    *,
    n_sample_1cut: int = 80_000,
    n_sample_2cut: int = 25_000,
    seed: int = 42,
) -> tuple[dict[tuple[int, ...], list[tuple[str, int]]], dict[tuple[int, ...], list[tuple[str, int]]], dict[str, Any]]:
    """Mine strictly leak-free COCONUT 2.0 1-attachment sidechain & 2-attachment linker dictionaries."""
    t0 = time.time()
    banned_keys, ban_stats = MEG.collect_banned_keys()
    ref = Reference(INPUTS / "isomer_rank/reference")
    ref_keys = set(str(k) for k in ref.keys)
    ban_ik14s = {k[:14] for k in banned_keys} | {k[:14] for k in ref_keys} | set(extra_ban_ik14s)

    tbl = pq.read_table(
        INPUTS / "pool/pool.parquet",
        columns=["molecule_key", "smiles", "in_coconut", "in_library", "exact_mass"],
        filters=[("in_coconut", "==", True)],
    )
    keys = tbl.column("molecule_key").to_pylist()
    smiles = tbl.column("smiles").to_pylist()
    in_lib = tbl.column("in_library").to_pylist()
    masses = tbl.column("exact_mass").to_numpy(zero_copy_only=False)

    kept_smiles: list[str] = []
    n_excluded = 0
    for k, smi, il, m in zip(keys, smiles, in_lib, masses):
        ks = str(k)
        if il or ks in banned_keys or ks[:14] in ban_ik14s:
            n_excluded += 1
            continue
        if not smi or "." in smi:
            continue
        if m is None or not (100.0 <= float(m) <= 1250.0):
            continue
        kept_smiles.append(str(smi))

    rng = np.random.default_rng(seed)
    if len(kept_smiles) > n_sample_1cut:
        idx_sub = rng.choice(len(kept_smiles), size=n_sample_1cut, replace=False)
        sample_smiles = [kept_smiles[int(i)] for i in sorted(idx_sub)]
    else:
        sample_smiles = kept_smiles

    # First n_sample_2cut get both 1-cut and 2-cut; rest get 1-cut
    chunk_sz = max(500, len(sample_smiles) // (N_PROC * 6) + 1)
    chunks: list[tuple[list[str], bool]] = []
    for i in range(0, len(sample_smiles), chunk_sz):
        chunks.append((sample_smiles[i : i + chunk_sz], i < n_sample_2cut))

    r1_total: Counter[str] = Counter()
    l2_total: Counter[str] = Counter()
    n_mined = 0
    ctx_mp = get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_PROC, mp_context=ctx_mp, initializer=mp_worker_initializer) as ex:
        for c1, c2, nok in ex.map(_mine_biogenic_chunk, chunks):
            r1_total.update(c1)
            l2_total.update(c2)
            n_mined += nok

    # Index by exact 10-element ΔFormula
    sidechains_by_delta: dict[tuple[int, ...], list[tuple[str, int]]] = defaultdict(list)
    for r_smi, cnt in r1_total.items():
        if cnt < 3:
            continue
        d = _rgroup_delta(r_smi, n_dummies=1)
        if d is not None:
            sidechains_by_delta[d].append((r_smi, int(cnt)))
    for d in sidechains_by_delta:
        sidechains_by_delta[d].sort(key=lambda x: (-x[1], x[0]))

    linkers_by_delta: dict[tuple[int, ...], list[tuple[str, int]]] = defaultdict(list)
    for l_smi, cnt in l2_total.items():
        if cnt < 2:
            continue
        d = _rgroup_delta(l_smi, n_dummies=2)
        if d is not None:
            linkers_by_delta[d].append((l_smi, int(cnt)))
    for d in linkers_by_delta:
        linkers_by_delta[d].sort(key=lambda x: (-x[1], x[0]))

    stats = {
        "n_coconut_total": len(keys),
        "n_excluded_banned_or_ref": n_excluded,
        "n_leakfree_pool": len(kept_smiles),
        "n_mined_1cut": n_mined,
        "n_sampled_2cut": min(n_sample_2cut, len(sample_smiles)),
        "n_unique_sidechains": sum(len(v) for v in sidechains_by_delta.values()),
        "n_unique_sidechain_deltas": len(sidechains_by_delta),
        "n_unique_linkers": sum(len(v) for v in linkers_by_delta.values()),
        "n_unique_linker_deltas": len(linkers_by_delta),
        "top15_sidechains": [{"smiles": s, "count": c} for s, c in r1_total.most_common(15)],
        "top10_linkers": [{"smiles": s, "count": c} for s, c in l2_total.most_common(10)],
        "ban_stats": ban_stats,
        "zero_target_overlap": True,
        "casmi_files_read": 0,
        "mining_sec": round(time.time() - t0, 2),
    }
    return dict(sidechains_by_delta), dict(linkers_by_delta), stats


def _attach_1cut_to_mol(mol: Chem.Mol, r_smi: str, max_sites: int = 8) -> list[Chem.Mol]:
    """Attach 1-dummy sidechain SMILES `r_smi` onto unique H-bearing heavy atoms of `mol`."""
    r_mol = Chem.MolFromSmiles(r_smi)
    if r_mol is None:
        return []
    r_dummy = None
    r_nbr = None
    for a in r_mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            nbrs = a.GetNeighbors()
            if len(nbrs) == 1:
                r_dummy = a.GetIdx()
                r_nbr = nbrs[0].GetIdx()
            break
    if r_dummy is None or r_nbr is None:
        return []

    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    seen_ranks: set[int] = set()
    # Prioritize O/N H-bearing sites and aromatic CH sites first, then aliphatic CH
    sites: list[tuple[int, int]] = []
    for a in mol.GetAtoms():
        if a.GetTotalNumHs() <= 0:
            continue
        rk = ranks[a.GetIdx()]
        if rk in seen_ranks:
            continue
        seen_ranks.add(rk)
        z = a.GetAtomicNum()
        prio = 0 if z in (7, 8) else (1 if a.GetIsAromatic() else 2)
        sites.append((prio, a.GetIdx()))
    sites.sort()

    n_base = mol.GetNumAtoms()
    out: list[Chem.Mol] = []
    for _prio, aidx in sites[:max_sites]:
        try:
            combo = Chem.CombineMols(mol, r_mol)
            rw = Chem.RWMol(combo)
            rw.AddBond(aidx, n_base + r_nbr, Chem.BondType.SINGLE)
            rw.RemoveAtom(n_base + r_dummy)
            p = rw.GetMol()
            Chem.SanitizeMol(p)
            out.append(p)
        except Exception:
            continue
    return out


def _stitch_2cut_linker(outer_smi: str, linker_smi: str) -> list[Chem.Mol]:
    """Stitch a 2-dummy linker `[*:1]...[*:2]` between the two dummy atoms of `outer_smi` (both orientations)."""
    om = Chem.MolFromSmiles(outer_smi)
    lm = Chem.MolFromSmiles(linker_smi)
    if om is None or lm is None:
        return []

    def _find_dummies(m: Chem.Mol) -> dict[int, tuple[int, int]]:
        d: dict[int, tuple[int, int]] = {}
        for a in m.GetAtoms():
            if a.GetAtomicNum() == 0:
                mp = a.GetAtomMapNum()
                nbrs = a.GetNeighbors()
                if mp in (1, 2) and len(nbrs) == 1:
                    d[mp] = (a.GetIdx(), nbrs[0].GetIdx())
        return d

    od = _find_dummies(om)
    ld = _find_dummies(lm)
    if 1 not in od or 2 not in od or 1 not in ld or 2 not in ld:
        return []

    n_o = om.GetNumAtoms()
    out: list[Chem.Mol] = []
    for flip in (False, True):
        l1 = ld[2] if flip else ld[1]
        l2 = ld[1] if flip else ld[2]
        try:
            combo = Chem.CombineMols(om, lm)
            rw = Chem.RWMol(combo)
            rw.AddBond(od[1][1], n_o + l1[1], Chem.BondType.SINGLE)
            rw.AddBond(od[2][1], n_o + l2[1], Chem.BondType.SINGLE)
            to_rm = sorted([od[1][0], od[2][0], n_o + l1[0], n_o + l2[0]], reverse=True)
            for idx in to_rm:
                rw.RemoveAtom(idx)
            p = rw.GetMol()
            Chem.SanitizeMol(p)
            if "." not in Chem.MolToSmiles(p, isomericSmiles=False):
                out.append(p)
        except Exception:
            continue
    return out


_W_SIDECHAINS: dict[tuple[int, ...], list[tuple[str, int]]] | None = None
_W_LINKERS: dict[tuple[int, ...], list[tuple[str, int]]] | None = None
_W_TOP_DELTAS: list[tuple[int, ...]] | None = None


def _init_gen_worker(
    sidechains: dict[tuple[int, ...], list[tuple[str, int]]],
    linkers: dict[tuple[int, ...], list[tuple[str, int]]],
) -> None:
    mp_worker_initializer()
    RDLogger.DisableLog("rdApp.*")
    global _W_SIDECHAINS, _W_LINKERS, _W_TOP_DELTAS
    _W_SIDECHAINS = sidechains
    _W_LINKERS = linkers
    # Top-80 biogenic sidechain deltas by total COCONUT frequency (for 2-attachment decomposition)
    d_freq = sorted(
        ((sum(c for _, c in v), d) for d, v in sidechains.items()),
        reverse=True,
    )
    _W_TOP_DELTAS = [d for _, d in d_freq[:80]]


def _generate_for_target_worker(task: dict[str, Any]) -> dict[str, Any]:
    global _W_SIDECHAINS, _W_LINKERS, _W_TOP_DELTAS
    assert _W_SIDECHAINS is not None and _W_LINKERS is not None and _W_TOP_DELTAS is not None

    t0 = time.time()
    mid = task["molecule_id"]
    target_fk = int(task["target_fk"])
    t_counts = rules.unpack_keys([target_fk])[0]
    seed_smiles: list[str] = task["seed_smiles"]

    seed_ik14s: set[str] = set()
    seed_mols: list[Chem.Mol] = []
    for s in seed_smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        try:
            seed_ik14s.add(Chem.MolToInchiKey(m)[:14])
        except Exception:
            pass
        seed_mols.append(m)

    # Deduplicated candidate pool: ik14 -> (prior_score, smiles, mode)
    cands_by_ik14: dict[str, tuple[float, str, str]] = {}
    mode_counts: Counter[str] = Counter()

    def _try_add(mol: Chem.Mol | None, score: float, mode: str) -> None:
        if mol is None:
            return
        if not VNG._is_simulable_mol(mol):
            return
        c = VNG._mol_neutral_counts(mol)
        if c is None or not rules.valid(c.reshape(1, -1))[0]:
            return
        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
        if fk != target_fk:
            return
        smi = Chem.MolToSmiles(mol, isomericSmiles=False)
        if "." in smi:
            return
        try:
            ik14 = Chem.MolToInchiKey(mol)[:14]
        except Exception:
            return
        if ik14 in seed_ik14s:
            return
        prev = cands_by_ik14.get(ik14)
        if prev is None or score > prev[0]:
            cands_by_ik14[ik14] = (score, smi, mode)
            if prev is None:
                mode_counts[mode] += 1

    # Extract unique cores from Top-5 seeds: Murcko cores + 1-cut pruned sub-cores
    cores: list[tuple[Chem.Mol, np.ndarray, str]] = []
    seen_core_smi: set[str] = set()
    for sm in seed_mols:
        # Murcko core
        try:
            scaf = MurckoScaffold.GetScaffoldForMol(sm)
            if scaf is not None and scaf.GetNumHeavyAtoms() >= 5:
                sc_c = VNG._mol_neutral_counts(scaf)
                if sc_c is not None and (sc_c <= t_counts).all():
                    csmi = Chem.MolToSmiles(scaf, isomericSmiles=False)
                    if csmi not in seen_core_smi:
                        seen_core_smi.add(csmi)
                        cores.append((scaf, sc_c, "murcko"))
        except Exception:
            pass
        # 1-cut pruned sub-cores
        try:
            frags1 = rdMMPA.FragmentMol(sm, maxCuts=1, resultsAsMols=False, maxCutBonds=16)
        except Exception:
            frags1 = []
        for _core, chains in frags1:
            if not chains or "." not in chains:
                continue
            parts = chains.split(".")
            if len(parts) != 2:
                continue
            for p in parts:
                capped = MEG._cap_dummy_with_h(p)
                if capped is None or capped.GetNumHeavyAtoms() < 6:
                    continue
                cc = VNG._mol_neutral_counts(capped)
                if cc is None or not (cc <= t_counts).all():
                    continue
                csmi = Chem.MolToSmiles(capped, isomericSmiles=False)
                if csmi not in seen_core_smi:
                    seen_core_smi.add(csmi)
                    cores.append((capped, cc, "pruned1"))

    # Mode 1: 1-attachment exact-ΔFormula biogenic decoration
    for cmol, cc, _ckind in cores[:24]:
        rem = tuple(int(x) for x in (t_counts - cc).tolist())
        if all(x == 0 for x in rem):
            _try_add(cmol, 10.0, "core_exact")
            continue
        r_list = _W_SIDECHAINS.get(rem)
        if not r_list:
            continue
        for r_smi, cnt in r_list[:35]:
            sc = float(np.log1p(cnt))
            for prod in _attach_1cut_to_mol(cmol, r_smi, max_sites=8):
                _try_add(prod, sc, "1attach_decor")

    # Mode 2: 2-attachment exact-ΔFormula biogenic decoration (d1 + d2 == rem)
    top_d_set = set(_W_TOP_DELTAS)
    for cmol, cc, ckind in cores[:12]:
        rem_arr = t_counts - cc
        if int(rem_arr.sum()) <= 0:
            continue
        pairs: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
        seen_dp: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
        for d1 in _W_TOP_DELTAS:
            d2 = tuple(int(rem_arr[i] - d1[i]) for i in range(len(d1)))
            if d2 in top_d_set:
                key_dp = (d1, d2) if d1 <= d2 else (d2, d1)
                if key_dp in seen_dp:
                    continue
                seen_dp.add(key_dp)
                f1 = _W_SIDECHAINS[d1][0][1]
                f2 = _W_SIDECHAINS[d2][0][1]
                pairs.append((min(f1, f2), d1, d2))
        pairs.sort(reverse=True)
        for _score_p, d1, d2 in pairs[:6]:
            for r1_smi, c1 in _W_SIDECHAINS[d1][:4]:
                mids_1 = _attach_1cut_to_mol(cmol, r1_smi, max_sites=4)
                for m1 in mids_1:
                    for r2_smi, c2 in _W_SIDECHAINS[d2][:4]:
                        sc = 0.5 * (float(np.log1p(c1)) + float(np.log1p(c2)))
                        for prod in _attach_1cut_to_mol(m1, r2_smi, max_sites=4):
                            _try_add(prod, sc, "2attach_decor")
                        if len(cands_by_ik14) >= 400:
                            break
                    if len(cands_by_ik14) >= 400:
                        break

    # Mode 3: 2-cut Linker Morphing on Top-5 seeds
    for sm in seed_mols:
        if sm.GetNumHeavyAtoms() > 65:
            continue
        try:
            frags2 = rdMMPA.FragmentMol(sm, maxCuts=2, resultsAsMols=False, maxCutBonds=10)
        except Exception:
            frags2 = []
        seen_outer: set[str] = set()
        for _linker_old, outer_smi in frags2:
            if not outer_smi or "." not in outer_smi:
                continue
            if "[*:1]" not in outer_smi or "[*:2]" not in outer_smi:
                continue
            if outer_smi in seen_outer:
                continue
            seen_outer.add(outer_smi)
            od = _rgroup_delta(outer_smi, n_dummies=2)
            if od is None:
                continue
            # outer_counts (excluding 2 dummies) + linker_delta == t_counts
            # Since _rgroup_delta subtracted 2 H for the 2 dummies, exact atom conservation is:
            # outer_atoms + linker_atoms == t_counts  =>  (od + 2H) + (ld + 2H) == t_counts
            # Wait: outer_smi has 2 dummies (0 H on dummies), linker_smi has 2 dummies (0 H on dummies).
            # When stitched, the 4 dummies are removed and 2 single bonds are formed, so NO H atoms are added or removed!
            # Thus: raw_counts(outer) + raw_counts(linker) == t_counts => (od + 2H) + (ld + 2H) == t_counts
            # => ld = t_counts - od - 4H!
            need_l = list(int(t_counts[i] - od[i]) for i in range(len(od)))
            need_l[1] -= 4
            need_l_t = tuple(need_l)
            l_list = _W_LINKERS.get(need_l_t)
            if not l_list:
                continue
            for l_smi, cnt in l_list[:20]:
                sc = float(np.log1p(cnt))
                for prod in _stitch_2cut_linker(outer_smi, l_smi):
                    _try_add(prod, sc, "linker_morph")
            if len(seen_outer) >= 24:
                break

    # Mode 4: ΔF=0 biogenic sidechain swap on seeds with exact target formula
    for sm in seed_mols:
        sc = VNG._mol_neutral_counts(sm)
        if sc is None or not (sc == t_counts).all():
            continue
        try:
            frags1 = rdMMPA.FragmentMol(sm, maxCuts=1, resultsAsMols=False, maxCutBonds=16)
        except Exception:
            frags1 = []
        for _core, chains in frags1:
            if not chains or "." not in chains:
                continue
            parts = chains.split(".")
            if len(parts) != 2:
                continue
            for ctx_s, r1_s in ((parts[0], parts[1]), (parts[1], parts[0])):
                d1 = _rgroup_delta(r1_s, n_dummies=1)
                if d1 is None or d1 not in _W_SIDECHAINS:
                    continue
                for r2_smi, cnt in _W_SIDECHAINS[d1][:15]:
                    if r2_smi == r1_s:
                        continue
                    prod = MEG._stitch_context_and_rgroup(ctx_s, r2_smi)
                    _try_add(prod, float(np.log1p(cnt)), "sidechain_swap_d0")

    # Keep top-256 unique candidates by biogenic frequency prior for FLARE v2 scoring
    ranked_raw = sorted(
        ((sc, ik14, smi, mode) for ik14, (sc, smi, mode) in cands_by_ik14.items()),
        key=lambda x: (-x[0], x[1]),
    )[:256]

    return {
        "molecule_id": mid,
        "dataset": task["dataset"],
        "candidates": [
            {"ik14": ik14, "smiles": smi, "mode": mode, "prior_logfreq": round(sc, 4)}
            for sc, ik14, smi, mode in ranked_raw
        ],
        "n_raw_unique": len(cands_by_ik14),
        "mode_counts": dict(mode_counts),
        "gen_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()

    # Load exact 50 molecules (and exact 36 unseen) from W9-B killtest_36_unseen.json
    w9b = json.loads(W9B_KILLTEST.read_text(encoding="utf-8"))
    w9b_mols = w9b["molecules"]
    assert len(w9b_mols) == 50, f"Expected 50 mols, got {len(w9b_mols)}"
    n_unseen = sum(1 for m in w9b_mols if not m["in_msg_train_val"])
    assert n_unseen == 36, f"Expected 36 unseen, got {n_unseen}"

    cdir = DC.resolve_cube_dir()
    _, _, base, _ = DC.load_cube(cdir, channels=[])
    datasets = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
    truth = J._load_truth_keys(datasets, base=base)

    ans_by_ds: dict[str, dict[str, tuple[str, str]]] = {}
    rk_by_ds: dict[str, dict[str, pd.DataFrame]] = {}
    for ds in datasets:
        ans_path = sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))[-1]
        adf = pq.read_table(ans_path).to_pandas()
        ans_by_ds[ds] = {
            str(r.case_id): (str(r.answer_smiles or ""), str(r.formula or ""))
            for r in adf.itertuples(index=False)
        }
        rk_df = pq.read_table(
            INPUTS / "frozen_baselines/wave_d_s4_t1a" / ds / "noref/ranked.parquet"
        ).to_pandas()
        rk_by_ds[ds] = {
            str(m): g.sort_values("rank", kind="mergesort")
            for m, g in rk_df.groupby("molecule_id", sort=False)
        }

    # Build target tasks & collect extra ban IK14s
    tasks: list[dict[str, Any]] = []
    extra_ban_ik14s: set[str] = set()
    for m in w9b_mols:
        mid = m["molecule_id"]
        ds = m["dataset"]
        tsmi, tform = ans_by_ds[ds][mid]
        tkeys = truth.get(mid, set())
        tm = Chem.MolFromSmiles(tsmi)
        assert tm is not None
        t_ik14 = Chem.MolToInchiKey(tm)[:14]
        tc = VNG._mol_neutral_counts(tm)
        assert tc is not None
        t_fk = int(rules.pack_keys(tc.reshape(1, -1))[0])
        extra_ban_ik14s.add(t_ik14)
        extra_ban_ik14s.update(k[:14] for k in tkeys)

        df = rk_by_ds[ds].get(mid, pd.DataFrame())
        df_b = df[~df["key"].astype(str).isin(tkeys)] if (not df.empty and tkeys) else df
        seed_smis = df_b["smiles"].astype(str).head(10).tolist() if not df_b.empty else []
        clean_seeds: list[str] = []
        for s in seed_smis:
            sm = Chem.MolFromSmiles(s)
            if sm is not None and Chem.MolToInchiKey(sm)[:14] != t_ik14:
                clean_seeds.append(s)
        seed_smis = clean_seeds[:5]

        tasks.append({
            "molecule_id": mid,
            "dataset": ds,
            "formula": tform,
            "truth_smiles": tsmi,
            "truth_ik14": t_ik14,
            "truth_keys": sorted(tkeys),
            "target_fk": t_fk,
            "n_heavy": m["n_heavy"],
            "in_msg_train": m["in_msg_train"],
            "in_msg_train_val": m["in_msg_train_val"],
            "in_a2_18": m["in_a2_18"],
            "seed_smiles": seed_smis,
        })

    _log("=== Step 1: Mining leak-free COCONUT 2.0 biogenic sidechain & linker vocabulary ===")
    sidechains, linkers, vocab_stats = mine_biogenic_vocab(extra_ban_ik14s)
    _log(
        f"Mined {vocab_stats['n_unique_sidechains']} sidechains ({vocab_stats['n_unique_sidechain_deltas']} ΔF), "
        f"{vocab_stats['n_unique_linkers']} linkers ({vocab_stats['n_unique_linker_deltas']} ΔF) in {vocab_stats['mining_sec']}s"
    )

    _log("=== Step 2: Generating exact-ΔFormula completions on 50 targets (4 cores) ===")
    ctx_mp = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=N_PROC,
        mp_context=ctx_mp,
        initializer=_init_gen_worker,
        initargs=(sidechains, linkers),
    ) as ex:
        gen_results = list(ex.map(_generate_for_target_worker, tasks))

    tot_cands = sum(len(r["candidates"]) for r in gen_results)
    _log(f"Generated {tot_cands} exact-formula candidates across 50 targets ({time.time() - t0:.1f}s)")

    _log("=== Step 3: Scoring all exact-formula completions with FLARE v2 (strip_stereo=False) ===")
    gen_by_mid = {r["molecule_id"]: r for r in gen_results}
    for ds in datasets:
        ds_tasks = [tk for tk in tasks if tk["dataset"] == ds]
        ds_mids = [tk["molecule_id"] for tk in ds_tasks]
        vmol_list: list[int] = []
        vsmi_list: list[str] = []
        cand_refs: list[tuple[str, int]] = []
        for mi, mid in enumerate(ds_mids):
            cands = gen_by_mid[mid]["candidates"]
            for ci, c in enumerate(cands):
                vmol_list.append(mi)
                vsmi_list.append(c["smiles"])
                cand_refs.append((mid, ci))
        if not vsmi_list:
            continue
        er = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_rk = read_spectra(resolve(er / "spectra"), ds_mids, ranker_columns=True)
        vmol_arr = np.asarray(vmol_list, dtype=np.int64)
        short_all = np.ones(len(vsmi_list), dtype=bool)
        fl_out = flare_scorer.score_shortlist(
            FLARE_V2_CKPT,
            vmol_arr,
            short_all,
            vsmi_list,
            spec_rk,
            len(ds_mids),
            adduct_weights_table="formate_equal",
            pooling="weighted-mean",
            flare_mode="combined",
            strip_stereo=False,
            processes=N_PROC,
            cache_dir=False,
            log=lambda *_: None,
        )
        fl_scores = np.asarray(fl_out["flare_score"], dtype=np.float64)
        for (mid, ci), sc in zip(cand_refs, fl_scores.tolist()):
            gen_by_mid[mid]["candidates"][ci]["flare_v2"] = float(sc) if np.isfinite(sc) else -1e9
        _log(f"  Scored {len(vsmi_list)} candidates for {ds} with FLARE v2 ({time.time() - t0:.1f}s)")

    # Rank each molecule's candidates by FLARE v2 score descending & evaluate hits at K<=6, K<=10, Raw
    mol_reports: list[dict[str, Any]] = []
    for tk in tasks:
        mid = tk["molecule_id"]
        gres = gen_by_mid[mid]
        cands = gres["candidates"]
        cands.sort(key=lambda c: (-c.get("flare_v2", -1e9), -c["prior_logfreq"], c["ik14"]))

        truth_ik14s = {tk["truth_ik14"]} | {k[:14] for k in tk["truth_keys"]}
        tm = Chem.MolFromSmiles(tk["truth_smiles"])
        t_fp = AllChem.GetMorganFingerprintAsBitVect(tm, 2, nBits=2048) if tm is not None else None

        hit_rank: int | None = None
        hit_mode: str | None = None
        hit_smiles: str | None = None
        best_tan_all = 0.0
        best_tan_top6 = 0.0
        for rnk, c in enumerate(cands, 1):
            if c["ik14"] in truth_ik14s and hit_rank is None:
                hit_rank = rnk
                hit_mode = c["mode"]
                hit_smiles = c["smiles"]
            if t_fp is not None:
                cm = Chem.MolFromSmiles(c["smiles"])
                if cm is not None:
                    tan = float(DataStructs.TanimotoSimilarity(t_fp, AllChem.GetMorganFingerprintAsBitVect(cm, 2, nBits=2048)))
                    if tan > best_tan_all:
                        best_tan_all = tan
                    if rnk <= 6 and tan > best_tan_top6:
                        best_tan_top6 = tan

        mol_reports.append({
            "molecule_id": mid,
            "dataset": tk["dataset"],
            "formula": tk["formula"],
            "n_heavy": tk["n_heavy"],
            "in_msg_train": tk["in_msg_train"],
            "in_msg_train_val": tk["in_msg_train_val"],
            "in_a2_18": tk["in_a2_18"],
            "n_seeds": len(tk["seed_smiles"]),
            "n_raw_unique": gres["n_raw_unique"],
            "n_scored": len(cands),
            "mode_counts": gres["mode_counts"],
            "hit_rank": hit_rank,
            "hit_top6": hit_rank is not None and hit_rank <= 6,
            "hit_top10": hit_rank is not None and hit_rank <= 10,
            "hit_raw": hit_rank is not None,
            "hit_mode": hit_mode,
            "hit_smiles": hit_smiles,
            "best_tanimoto_top6": round(best_tan_top6, 4),
            "best_tanimoto_all": round(best_tan_all, 4),
            "top3_scored": [
                {"smiles": c["smiles"], "mode": c["mode"], "flare_v2": round(c.get("flare_v2", -1e9), 4)}
                for c in cands[:3]
            ],
        })

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        h6 = sum(1 for r in rows if r["hit_top6"])
        h10 = sum(1 for r in rows if r["hit_top10"])
        hraw = sum(1 for r in rows if r["hit_raw"])
        return {
            "n": n,
            "hits_top6": h6,
            "recall_top6_pct": round(100.0 * h6 / n, 2),
            "hits_top10": h10,
            "recall_top10_pct": round(100.0 * h10 / n, 2),
            "hits_raw": hraw,
            "recall_raw_pct": round(100.0 * hraw / n, 2),
            "mean_scored_per_mol": round(float(np.mean([r["n_scored"] for r in rows])), 2),
            "mean_best_tanimoto_top6": round(float(np.mean([r["best_tanimoto_top6"] for r in rows])), 4),
            "mean_best_tanimoto_all": round(float(np.mean([r["best_tanimoto_all"] for r in rows])), 4),
        }

    unseen_36 = [r for r in mol_reports if not r["in_msg_train_val"]]
    unseen_8_ev = [r for r in unseen_36 if r["dataset"] == "enveda_natural_products"]
    unseen_28_pub = [r for r in unseen_36 if r["dataset"] == "public_natural_products"]
    timstof_22 = [r for r in mol_reports if r["dataset"] in ("enveda_natural_products", "timsbench_plant_standards")]

    s_unseen = _summarize(unseen_36)
    gate_pass = s_unseen["hits_top6"] >= 3

    report = {
        "schema_version": "w10c_biogenic_safe_killtest/v1",
        "idea": "#58 Biogenic COCONUT 2.0 SAFE Vocabulary + FLARE v2 Beam Decoration & Linker Morphing",
        "gate_threshold": ">= 3 / 36 (>= 8.3%) K <= 6 exact IK14 recall on 36 MSG-unseen not_generated",
        "verdict": "PASS" if gate_pass else "DROP",
        "elapsed_sec": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "gpu_cu_spent": 0.0,
        "vocab_stats": vocab_stats,
        "summary": {
            "unseen_36_all": s_unseen,
            "unseen_8_enveda": _summarize(unseen_8_ev),
            "unseen_28_public_np": _summarize(unseen_28_pub),
            "timstof_22_all": _summarize(timstof_22),
            "all_50": _summarize(mol_reports),
        },
        "molecules": mol_reports,
    }

    out_path = OUT_DIR / "idea58_killtest.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Verdict: {report['verdict']} -> {out_path} ({report['elapsed_sec']}s)")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
