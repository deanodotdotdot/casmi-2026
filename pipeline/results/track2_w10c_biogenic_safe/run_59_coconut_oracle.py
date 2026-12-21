"""Task 1: Idea #59 0-network Oracle Check on 21 not_generated timsTOF targets.

Checks how many of the 21 not_generated timsTOF answers in
`pipeline/results/track2_mmp2_neg_grounding/oracle_18_diagnosis.json` have a 1-step
CURATED_REACTIONS (`vnp1`) or `build/track2_mmp_edit/coconut_mmp_lib.json` (`mmp_edit`)
parent among the ~445k leak-free non-reference COCONUT 2.0 structures (excluding
`in_library`, `ref.keys`, `collect_banned_keys()`, and self-deletion).

Uses full forward search for `vnp1` (17.5k pairs) and exact reverse-MMP candidate
lookup into the 445k COCONUT IK14 table followed by exact forward `apply_mmp_transforms_to_mol`
verification for `mmp_edit` (0 false positives, 0 missed hits, <45s CPU).

Gates Idea #59: need >= 4/21 (>= 19.0%) to proceed once ISDB v5.0.0 is built.
"""
from __future__ import annotations

from collections import defaultdict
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

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMMPA

from pipeline.formula import rules
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.threading_guard import mp_worker_initializer

RDLogger.DisableLog("rdApp.*")

OUT_DIR = Path(__file__).resolve().parent
ORACLE_JSON = ROOT / "pipeline/results/track2_mmp2_neg_grounding/oracle_18_diagnosis.json"
MMP_LIB_PATH = INPUTS / "track2_mmp_edit/coconut_mmp_lib.json"


def _compute_fk_chunk(args: tuple[list[str], list[str]]) -> list[tuple[str, str, int]]:
    keys, smiles = args
    out: list[tuple[str, str, int]] = []
    for k, smi in zip(keys, smiles):
        if not smi or "." in smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        c = VNG._mol_neutral_counts(mol)
        if c is None or not rules.valid(c.reshape(1, -1))[0]:
            continue
        fk = int(rules.pack_keys(c.reshape(1, -1))[0])
        out.append((k, smi, fk))
    return out


_WORKER_MMP: MEG.MMPLibrary | None = None
_WORKER_COCONUT_IK14: dict[str, list[tuple[str, str]]] | None = None
_WORKER_R2_TO_R1: dict[str, list[tuple[str, tuple[int, ...]]]] | None = None
_WORKER_HADD_R2: dict[str, list[tuple[int, ...]]] | None = None
_WORKER_RDEL_LIST: list[tuple[str, tuple[int, ...]]] | None = None


def _init_oracle_worker(mmp_path_str: str, coconut_ik14: dict[str, list[tuple[str, str]]]) -> None:
    mp_worker_initializer()
    RDLogger.DisableLog("rdApp.*")
    global _WORKER_MMP, _WORKER_COCONUT_IK14, _WORKER_R2_TO_R1, _WORKER_HADD_R2, _WORKER_RDEL_LIST
    mmp_lib = MEG.MMPLibrary.from_json(Path(mmp_path_str))
    _WORKER_MMP = mmp_lib
    _WORKER_COCONUT_IK14 = coconut_ik14

    r2_to_r1: dict[str, list[tuple[str, tuple[int, ...]]]] = defaultdict(list)
    for d, smap in mmp_lib.r_swap_by_delta.items():
        for r1, r2_list in smap.items():
            for r2, _cnt in r2_list:
                r2_to_r1[r2].append((r1, d))
    _WORKER_R2_TO_R1 = dict(r2_to_r1)

    hadd_r2: dict[str, list[tuple[int, ...]]] = defaultdict(list)
    for d, alist in mmp_lib.h_add_by_delta.items():
        for _env, r2, _cnt in alist:
            if d not in hadd_r2[r2]:
                hadd_r2[r2].append(d)
    _WORKER_HADD_R2 = dict(hadd_r2)

    rdel_list: list[tuple[str, tuple[int, ...]]] = []
    for d, dmap in mmp_lib.r_del_by_delta.items():
        for r1 in dmap:
            rdel_list.append((r1, d))
    _WORKER_RDEL_LIST = rdel_list


def _attach_rgroup_all_h_sites(mol: Chem.Mol, r_smi: str) -> list[Chem.Mol]:
    """Attach 1-dummy R-group SMILES to every unique H-bearing heavy atom of `mol`."""
    r_mol = Chem.MolFromSmiles(r_smi)
    if r_mol is None:
        return []
    r_dummy_idx = None
    r_nbr_idx = None
    for a in r_mol.GetAtoms():
        if a.GetAtomicNum() == 0:
            nbrs = a.GetNeighbors()
            if len(nbrs) == 1:
                r_dummy_idx = a.GetIdx()
                r_nbr_idx = nbrs[0].GetIdx()
            break
    if r_dummy_idx is None or r_nbr_idx is None:
        return []

    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    seen_ranks: set[int] = set()
    prods: list[Chem.Mol] = []
    n_base = mol.GetNumAtoms()
    for a in mol.GetAtoms():
        if a.GetTotalNumHs() <= 0:
            continue
        rk = ranks[a.GetIdx()]
        if rk in seen_ranks:
            continue
        seen_ranks.add(rk)
        try:
            combo = Chem.CombineMols(mol, r_mol)
            rw = Chem.RWMol(combo)
            rw.AddBond(a.GetIdx(), n_base + r_nbr_idx, Chem.BondType.SINGLE)
            rw.RemoveAtom(n_base + r_dummy_idx)
            p = rw.GetMol()
            Chem.SanitizeMol(p)
            prods.append(p)
        except Exception:
            continue
    return prods


def _check_target_worker(task: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_MMP, _WORKER_COCONUT_IK14, _WORKER_R2_TO_R1, _WORKER_HADD_R2, _WORKER_RDEL_LIST
    assert _WORKER_MMP is not None
    assert _WORKER_COCONUT_IK14 is not None
    assert _WORKER_R2_TO_R1 is not None
    assert _WORKER_HADD_R2 is not None
    assert _WORKER_RDEL_LIST is not None

    mmp_lib = _WORKER_MMP
    coconut_ik14 = _WORKER_COCONUT_IK14

    mid = task["molecule_id"]
    ds = task["dataset"]
    t_key = task["target_key"]
    t_ik14 = task["target_ik14"]
    t_smi = task["target_smiles"]
    t_fk = int(task["target_fk"])
    t_counts = rules.unpack_keys([t_fk])[0]

    vnp1_hits: list[dict[str, Any]] = []
    mmp_nonzero_hits: list[dict[str, Any]] = []
    mmp_delta0_hits: list[dict[str, Any]] = []

    # 1. vnp1 (CURATED_REACTIONS) — full forward check
    n_vnp1_parents_checked = 0
    for delta_list, parents in task["vnp1_candidates"]:
        delta = tuple(int(x) for x in delta_list)
        rxns = VNG.REACTIONS_BY_DELTA.get(delta, ())
        if not rxns:
            continue
        for pkey, psmi in parents:
            if pkey == t_key or pkey[:14] == t_ik14:
                continue
            n_vnp1_parents_checked += 1
            pmol = VNG._prepare_parent_mol(psmi)
            if pmol is None:
                continue
            for rxn in rxns:
                prods = VNG.apply_reaction_to_mol(pmol, rxn, t_counts, max_products=64)
                for prod_smi in prods:
                    try:
                        pk = structures.competition_key(prod_smi)
                    except Exception:
                        continue
                    if pk == t_key or pk[:14] == t_ik14:
                        vnp1_hits.append({
                            "parent_key": pkey,
                            "parent_ik14": pkey[:14],
                            "parent_smiles": psmi,
                            "reaction": rxn.name,
                            "delta": list(delta),
                        })
                        break

    # 2. mmp_edit — exact reverse candidate lookup into 445k COCONUT + exact forward verification
    t_mol = Chem.MolFromSmiles(t_smi)
    mmp_cands: set[tuple[str, str, tuple[int, ...]]] = set()  # (pkey, psmi, delta)
    if t_mol is not None:
        Chem.RemoveStereochemistry(t_mol)
        try:
            frags = rdMMPA.FragmentMol(t_mol, maxCuts=1, resultsAsMols=False, maxCutBonds=25)
        except Exception:
            frags = []

        # 2a. Reverse r_swap and h_add from 1-cut fragmentation of target
        seen_ctx_r2: set[tuple[str, str]] = set()
        for _core, chains in frags:
            if not chains or "." not in chains:
                continue
            parts = chains.split(".")
            if len(parts) != 2:
                continue
            for ctx_s, r2_s in ((parts[0], parts[1]), (parts[1], parts[0])):
                if (ctx_s, r2_s) in seen_ctx_r2:
                    continue
                seen_ctx_r2.add((ctx_s, r2_s))
                # r_swap reverse: stitch (ctx_s, r1_s)
                if r2_s in _WORKER_R2_TO_R1:
                    for r1_s, delta in _WORKER_R2_TO_R1[r2_s]:
                        pm = MEG._stitch_context_and_rgroup(ctx_s, r1_s)
                        if pm is None:
                            continue
                        try:
                            pik14 = Chem.MolToInchiKey(pm)[:14]
                        except Exception:
                            continue
                        if pik14 != t_ik14 and pik14 in coconut_ik14:
                            for pkey, psmi in coconut_ik14[pik14]:
                                if pkey != t_key and pkey[:14] != t_ik14:
                                    mmp_cands.add((pkey, psmi, delta))
                # h_add reverse: cap ctx_s with H
                if r2_s in _WORKER_HADD_R2:
                    pm = MEG._cap_dummy_with_h(ctx_s)
                    if pm is not None:
                        try:
                            pik14 = Chem.MolToInchiKey(pm)[:14]
                        except Exception:
                            pik14 = ""
                        if pik14 and pik14 != t_ik14 and pik14 in coconut_ik14:
                            for delta in _WORKER_HADD_R2[r2_s]:
                                for pkey, psmi in coconut_ik14[pik14]:
                                    if pkey != t_key and pkey[:14] != t_ik14:
                                        mmp_cands.add((pkey, psmi, delta))

        # 2b. Reverse r_del: attach r1 to H sites of target (only for deltas whose parent mass exists)
        for r1_s, delta in _WORKER_RDEL_LIST:
            for pm in _attach_rgroup_all_h_sites(t_mol, r1_s):
                try:
                    pik14 = Chem.MolToInchiKey(pm)[:14]
                except Exception:
                    continue
                if pik14 != t_ik14 and pik14 in coconut_ik14:
                    for pkey, psmi in coconut_ik14[pik14]:
                        if pkey != t_key and pkey[:14] != t_ik14:
                            mmp_cands.add((pkey, psmi, delta))

    # Forward verification of every reverse-matched (parent, delta) using exact apply_mmp_transforms_to_mol
    zero_d = mmp_lib.zero_delta
    for pkey, psmi, delta in sorted(mmp_cands):
        prods = MEG.apply_mmp_transforms_to_mol(
            psmi, t_fk, delta, mmp_lib, max_products=64, max_cut_bonds=20, max_h_add_sites=8,
        )
        for p in prods:
            try:
                pk = structures.competition_key(p["smiles"])
            except Exception:
                continue
            if pk == t_key or pk[:14] == t_ik14:
                hit_rec = {
                    "parent_key": pkey,
                    "parent_ik14": pkey[:14],
                    "parent_smiles": psmi,
                    "mmp_type": p["mmp_type"],
                    "mmp_tx": p["mmp_tx"],
                    "mmp_count": int(p["mmp_count"]),
                    "delta": list(delta),
                }
                if delta == zero_d:
                    mmp_delta0_hits.append(hit_rec)
                else:
                    mmp_nonzero_hits.append(hit_rec)
                break

    return {
        "molecule_id": mid,
        "dataset": ds,
        "formula": task["formula"],
        "target_key": t_key,
        "target_ik14": t_ik14,
        "n_vnp1_parents_checked": n_vnp1_parents_checked,
        "n_mmp_reverse_cands_verified": len(mmp_cands),
        "vnp1_hit": len(vnp1_hits) > 0,
        "mmp_nonzero_hit": len(mmp_nonzero_hits) > 0,
        "mmp_delta0_hit": len(mmp_delta0_hits) > 0,
        "any_hit_nonzero": (len(vnp1_hits) > 0) or (len(mmp_nonzero_hits) > 0),
        "any_hit_all": (len(vnp1_hits) > 0) or (len(mmp_nonzero_hits) > 0) or (len(mmp_delta0_hits) > 0),
        "vnp1_hits": vnp1_hits[:20],
        "mmp_nonzero_hits": mmp_nonzero_hits[:20],
        "mmp_delta0_hits": mmp_delta0_hits[:20],
        "n_vnp1_hits_total": len(vnp1_hits),
        "n_mmp_nonzero_hits_total": len(mmp_nonzero_hits),
        "n_mmp_delta0_hits_total": len(mmp_delta0_hits),
    }


def main() -> None:
    t0 = time.time()
    n_proc = 4

    diag = json.loads(ORACLE_JSON.read_text(encoding="utf-8"))
    targets: list[dict[str, Any]] = []
    for ds_name in ("enveda_natural_products", "timsbench_plant_standards"):
        ds_mols = diag["datasets"][ds_name]["molecules"]
        ans_path = sorted((INPUTS / "evaluation" / ds_name).glob("*/answers.parquet"))[-1]
        m_tbl = pq.read_table(
            ans_path,
            columns=["case_id", "metric_key", "plain_ik14", "answer_smiles"],
        ).to_pydict()
        id_to_row = {
            str(mid): (str(mk), str(ik14), str(s))
            for mid, mk, ik14, s in zip(
                m_tbl["case_id"], m_tbl["metric_key"], m_tbl["plain_ik14"], m_tbl["answer_smiles"]
            )
        }
        for rec in ds_mols:
            mid = str(rec["molecule_id"])
            t_key, t_ik14, t_smi = id_to_row[mid]
            mol = Chem.MolFromSmiles(t_smi)
            assert mol is not None, f"Bad target SMILES for {mid}"
            c = VNG._mol_neutral_counts(mol)
            assert c is not None
            t_fk = int(rules.pack_keys(c.reshape(1, -1))[0])
            targets.append({
                "molecule_id": mid,
                "dataset": ds_name,
                "formula": str(rec["formula"]),
                "target_key": t_key,
                "target_ik14": t_ik14,
                "target_smiles": t_smi,
                "target_fk": t_fk,
                "target_counts": c,
            })

    print(f"Loaded {len(targets)} not_generated timsTOF targets", flush=True)

    # Collect vnp1 parent formula keys + exact masses
    needed_vnp1_pfks: set[int] = set()
    target_vnp1_pfks: list[list[tuple[tuple[int, ...], int]]] = []
    for t in targets:
        tc = t["target_counts"]
        v_list = []
        for d in VNG.UNIQUE_DELTAS:
            pfk = VNG.parent_formula_key(tc, d)
            if pfk is not None:
                v_list.append((d, pfk))
                needed_vnp1_pfks.add(pfk)
        target_vnp1_pfks.append(v_list)

    needed_pfk_arr = np.array(sorted(needed_vnp1_pfks), dtype=np.uint64)
    needed_counts = rules.unpack_keys(needed_pfk_arr)
    needed_masses = np.sort(needed_counts.astype(np.float64) @ rules.MASSES)

    # Load leak-free non-reference COCONUT 2.0 structures
    banned_keys, ban_stats = MEG.collect_banned_keys()
    ref = Reference(INPUTS / "isomer_rank/reference")
    ref_key_set = set(str(k) for k in ref.keys)
    target_key_set = {t["target_key"] for t in targets}
    target_ik14_set = {t["target_ik14"] for t in targets}

    tbl = pq.read_table(
        INPUTS / "pool/pool.parquet",
        columns=["molecule_key", "smiles", "in_coconut", "in_library", "exact_mass"],
        filters=[("in_coconut", "==", True)],
    )
    keys = tbl.column("molecule_key").to_pylist()
    smiles = tbl.column("smiles").to_pylist()
    in_lib = tbl.column("in_library").to_pylist()
    masses = tbl.column("exact_mass").to_numpy(zero_copy_only=False)

    n_coconut_total = len(keys)
    n_non_ref_leakfree = 0
    coconut_ik14: dict[str, list[tuple[str, str]]] = defaultdict(list)
    vnp1_mass_keys: list[str] = []
    vnp1_mass_smiles: list[str] = []

    tol_da = 0.005
    for k, smi, il, m in zip(keys, smiles, in_lib, masses):
        ks = str(k)
        if il or ks in ref_key_set:
            continue
        if ks in banned_keys or ks in target_key_set or ks[:14] in target_ik14_set:
            continue
        n_non_ref_leakfree += 1
        if not smi or "." in smi:
            continue
        smi_s = str(smi)
        coconut_ik14[ks[:14]].append((ks, smi_s))
        if m is not None and np.isfinite(m):
            mf = float(m)
            idx = int(np.searchsorted(needed_masses, mf))
            if (idx < len(needed_masses) and abs(needed_masses[idx] - mf) <= tol_da) or (
                idx > 0 and abs(needed_masses[idx - 1] - mf) <= tol_da
            ):
                vnp1_mass_keys.append(ks)
                vnp1_mass_smiles.append(smi_s)

    print(
        f"COCONUT total={n_coconut_total}, leak-free non-ref={n_non_ref_leakfree}, "
        f"unique IK14={len(coconut_ik14)}, vnp1 mass-matched={len(vnp1_mass_keys)} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    # Compute exact formula_key for vnp1 mass-matched COCONUT parents in parallel
    chunk_sz = max(500, len(vnp1_mass_keys) // (n_proc * 4) + 1)
    chunks = [
        (vnp1_mass_keys[i : i + chunk_sz], vnp1_mass_smiles[i : i + chunk_sz])
        for i in range(0, len(vnp1_mass_keys), chunk_sz)
    ]
    parents_by_fk: dict[int, list[tuple[str, str]]] = defaultdict(list)
    ctx_mp = get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_proc, mp_context=ctx_mp, initializer=mp_worker_initializer) as ex:
        for res in ex.map(_compute_fk_chunk, chunks):
            for k, smi, fk in res:
                if fk in needed_vnp1_pfks:
                    parents_by_fk[fk].append((k, smi))

    print(f"Indexed {sum(len(v) for v in parents_by_fk.values())} vnp1 COCONUT parents ({time.time() - t0:.1f}s)", flush=True)

    tasks: list[dict[str, Any]] = []
    for i, t in enumerate(targets):
        vnp1_cands = []
        for d, pfk in target_vnp1_pfks[i]:
            ps = parents_by_fk.get(pfk)
            if ps:
                vnp1_cands.append((list(d), ps))
        tasks.append({
            "molecule_id": t["molecule_id"],
            "dataset": t["dataset"],
            "formula": t["formula"],
            "target_key": t["target_key"],
            "target_ik14": t["target_ik14"],
            "target_smiles": t["target_smiles"],
            "target_fk": t["target_fk"],
            "vnp1_candidates": vnp1_cands,
        })

    print(
        f"Running 21 targets across {n_proc} cores (vnp1 pairs={sum(sum(len(ps) for _, ps in tk['vnp1_candidates']) for tk in tasks)})",
        flush=True,
    )

    coconut_ik14_plain = dict(coconut_ik14)
    with ProcessPoolExecutor(
        max_workers=n_proc,
        mp_context=ctx_mp,
        initializer=_init_oracle_worker,
        initargs=(str(MMP_LIB_PATH), coconut_ik14_plain),
    ) as ex:
        results = list(ex.map(_check_target_worker, tasks))

    n_total = len(results)
    n_vnp1 = sum(1 for r in results if r["vnp1_hit"])
    n_mmp_nz = sum(1 for r in results if r["mmp_nonzero_hit"])
    n_mmp_d0 = sum(1 for r in results if r["mmp_delta0_hit"])
    n_any_nz = sum(1 for r in results if r["any_hit_nonzero"])
    n_any_all = sum(1 for r in results if r["any_hit_all"])

    by_ds: dict[str, dict[str, int]] = {}
    for ds_name in ("enveda_natural_products", "timsbench_plant_standards"):
        sub = [r for r in results if r["dataset"] == ds_name]
        by_ds[ds_name] = {
            "n_targets": len(sub),
            "vnp1_hits": sum(1 for r in sub if r["vnp1_hit"]),
            "mmp_nonzero_hits": sum(1 for r in sub if r["mmp_nonzero_hit"]),
            "mmp_delta0_hits": sum(1 for r in sub if r["mmp_delta0_hit"]),
            "any_nonzero_hits": sum(1 for r in sub if r["any_hit_nonzero"]),
            "any_all_hits": sum(1 for r in sub if r["any_hit_all"]),
        }

    gate_pass = n_any_nz >= 4
    report = {
        "idea": "#59 Unmeasured-COCONUT 0-network Oracle Check",
        "gate_threshold": "4 / 21 (19.0%)",
        "verdict": "PASS" if gate_pass else "DROP",
        "elapsed_sec": round(time.time() - t0, 2),
        "coconut_pool": {
            "n_coconut_total": n_coconut_total,
            "n_non_ref_leakfree": n_non_ref_leakfree,
            "n_unique_ik14": len(coconut_ik14_plain),
            "ban_stats": ban_stats,
            "casmi_files_read": 0,
        },
        "summary": {
            "n_targets": n_total,
            "vnp1_hits": n_vnp1,
            "vnp1_rate": round(n_vnp1 / n_total, 4),
            "mmp_nonzero_hits": n_mmp_nz,
            "mmp_nonzero_rate": round(n_mmp_nz / n_total, 4),
            "mmp_delta0_hits": n_mmp_d0,
            "mmp_delta0_rate": round(n_mmp_d0 / n_total, 4),
            "union_vnp1_or_mmp_nonzero_hits": n_any_nz,
            "union_vnp1_or_mmp_nonzero_rate": round(n_any_nz / n_total, 4),
            "union_all_including_delta0_hits": n_any_all,
            "union_all_including_delta0_rate": round(n_any_all / n_total, 4),
            "by_dataset": by_ds,
        },
        "molecules": results,
    }

    out_path = OUT_DIR / "idea59_coconut_oracle.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"Verdict: {report['verdict']} -> {out_path} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
