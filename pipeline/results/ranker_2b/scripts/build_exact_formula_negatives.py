"""Build the zero-leakage exact same-formula constitutional isomer hard-negative pool for Experiment 2b (`exp-ranker-2b`).

Reads (all read-only):
  - Shared cleaned library table (`build/clean/combined.parquet`)
  - Track 2 simulated molecules table (`simulated_timstof_s2_arm3_molecules.parquet`)
  - Shared isomer index (`build/formula_to_isomer/index/index.arrow`, 90.5M rows)
  - All strict zero-leakage exclusions:
      * `legacy-pipeline/benchmark/frozen/{exclude_keys.txt,exclude_alias_keys.txt,final_slice_t1.txt}`
      * All `CASMI 2022 transfer` and `CASMI 2017` answer keys (`metric_key` and `plain_ik14`)
      * All `external_check` fold molecules across the 4 dev evaluation datasets
      * All unseen (`trained_on=False`) answers of the 4 dev evaluation datasets
      * `placeholder_answers.parquet` keys (`molecule_key` and `inchikey14`)
      * The ranker trainer's own 3,000 validation molecules (`molecule_split`)

Writes (strictly to this worktree's `build/ranker_2b/negatives/` under `paths.lock()`):
  - `exact_formula_negatives.parquet`: `(formula_key, molecule_key, inchikey14, smiles, annotated, in_library)`
      Per training formula: up to `cap_ann` (default 40) annotated isomers (balanced between library and non-library
      annotated, prioritizing natural-product / cited structures + uniform diversity) and up to `cap_pub` (default 24)
      neutral (`charge == 0`) PubChem-only isomers (half top literature/low-CID realistic hard rivals, half uniform
      random for broad PubChem coverage). Deduplicated by both `molecule_key` and RDKit plain `inchikey14` within each
      formula, with 0 overlap against all exclusions.
  - `train_molecule_formulas.parquet`: `(molecule_key, formula_key, inchikey14)` for every library and simulated
      molecule so training looks up each positive's exact formula and InChIKey14 in O(1) without RDKit overhead.
  - `record.json`: full coverage statistics, exclusion counts, zero-leakage audit assertions, and SHA-256 digests.

Usage:
  .venv/bin/python -I pipeline/results/ranker_2b/scripts/build_exact_formula_negatives.py --processes 24
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "ranker_2b"))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import build_table as BT  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402
from ranker.data import exclude_keys as read_exclude_keys, molecule_split  # noqa: E402

DEFAULT_SIM_MOLS = (
    ROOT.parent
    / "mass-spec-exp-timstof-downstream"
    / "build"
    / "timstof_downstream"
    / "track2"
    / "simulated_timstof_s2_arm3_molecules.parquet"
)
DEFAULT_OUT = OUT / "ranker_2b" / "negatives"
SEED = 20261124


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _smiles_formula_and_ik14_chunk(smiles_list: list[str]) -> list[tuple[int, str]]:
    """Worker: compute (formula_key, plain_inchikey14) for a chunk of SMILES."""
    from rdkit import Chem, RDLogger
    from pipeline.formula_to_isomer.structures import neutral_form

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[int, str]] = []
    for s in smiles_list:
        if not isinstance(s, str) or not s:
            out.append((0, ""))
            continue
        f = neutral_form(s)
        fk = int(f.formula_key) if f.drop is None else 0
        mol = Chem.MolFromSmiles(s)
        ik14 = ""
        if mol is not None:
            try:
                ik14 = Chem.MolToInchiKey(mol)[:14] or ""
            except Exception:
                ik14 = ""
        out.append((fk, ik14))
    return out


def _smiles_ik14_chunk(smiles_list: list[str]) -> list[str]:
    """Worker: validate SMILES in RDKit and return plain InChIKey14 ('' if invalid/unparsable)."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    for s in smiles_list:
        if not isinstance(s, str) or not s or "." in s:
            out.append("")
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append("")
            continue
        try:
            ik14 = Chem.MolToInchiKey(mol)[:14] or ""
        except Exception:
            ik14 = ""
        out.append(ik14)
    return out


def _parallel_map_chunks(fn, items: list, processes: int, chunk_size: int = 8000) -> list:
    if not items:
        return []
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
    if processes <= 1 or len(chunks) == 1:
        res = [fn(c) for c in chunks]
    else:
        with get_context("spawn").Pool(processes) as pool:
            res = pool.map(fn, chunks)
    out = []
    for part in res:
        out.extend(part)
    return out


def _pick_diverse(
    rows: np.ndarray,
    priority: np.ndarray,
    cap: int,
    rng: np.random.Generator,
    top_share: float = 0.5,
) -> np.ndarray:
    """Keep up to `cap` rows: `top_share` by descending `priority`, the rest uniformly at random without replacement."""
    n = len(rows)
    if n <= cap:
        return rows
    n_top = int(round(cap * top_share))
    n_rand = cap - n_top
    if n_top > 0:
        # argpartition on -priority for O(n) selection of top realistic hard rivals
        part = np.argpartition(-priority, n_top - 1)
        top_idx = part[:n_top]
        rest_idx = part[n_top:]
        chosen_top = rows[top_idx]
        if n_rand > 0 and len(rest_idx) > 0:
            pick_rest = rows[rest_idx[rng.choice(len(rest_idx), min(n_rand, len(rest_idx)), replace=False)]]
            return np.concatenate([chosen_top, pick_rest])
        return chosen_top
    return rows[rng.choice(n, cap, replace=False)]


def build_exact_formula_pool(
    sim_mols_path: Path,
    out_dir: Path,
    cap_ann: int = 40,
    cap_pub: int = 24,
    processes: int = 24,
) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        # 1. Strict zero-leakage exclusion union
        log("Collecting strict zero-leakage exclusion blocks...")
        excluded, excl_meta = BT.load_all_exclusions()

        # Also exclude the ranker trainer's 3,000 validation molecules so val targets are never pushed down as negatives
        comb_path = INPUTS / "clean" / "combined.parquet"
        comb = pq.read_table(comb_path, columns=["molecule_key", "normalized_smiles", "inchikey14"])
        comb_mk = comb.column("molecule_key").to_pylist()
        comb_smi = comb.column("normalized_smiles").to_pylist()
        comb_ik = comb.column("inchikey14").to_pylist()

        lib_info: dict[str, tuple[str, str]] = {}
        for k, s, ik in zip(comb_mk, comb_smi, comb_ik):
            if k not in lib_info:
                lib_info[k] = (s or "", (ik or "")[:14])
        lib_keys = set(lib_info.keys())

        frozen_ex = read_exclude_keys(ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "exclude_keys.txt")
        _, val_keys = molecule_split(comb_mk, frozen_ex, 3000, None)
        val_blocks = set()
        for k in val_keys:
            val_blocks.add(k[:14])
            ik = lib_info.get(k, ("", ""))[1]
            if ik:
                val_blocks.add(ik)
        excluded |= val_blocks
        excl_meta["ranker_val_molecules"] = {"molecules": len(val_keys), "blocks": len(val_blocks)}
        excl_meta["total_excluded_blocks_with_val"] = len(excluded)
        log(f"Total strict excluded 14-char blocks: {len(excluded):,} (base={excl_meta['total_excluded_blocks']:,}, +val={len(val_blocks):,})")

        # 2. Load simulated molecules table
        sim_tbl = pq.read_table(sim_mols_path, columns=["molecule_key", "smiles"])
        sim_mk = sim_tbl.column("molecule_key").to_pylist()
        sim_smi = sim_tbl.column("smiles").to_pylist()
        all_mols: dict[str, tuple[str, str]] = dict(lib_info)
        for k, s in zip(sim_mk, sim_smi):
            if k not in all_mols:
                all_mols[k] = (s or "", "")
        log(f"Training universe: {len(lib_info):,} library + {len(all_mols) - len(lib_info):,} simulated-only = {len(all_mols):,} unique molecules")

        # 3. Map every library & simulated molecule to exact (formula_key, inchikey14)
        idx = Index()
        log(f"Loaded isomer index: {idx.table.num_rows:,} rows, {len(idx.keys):,} formulas")

        # Fast lookup in index.arrow by key first (hits ~97.5% of keys in ~6s)
        t1 = time.time()
        all_key_list = sorted(all_mols.keys())
        key_col = idx.table.column("key")
        fk_col = idx.table.column("formula_key")
        hit_mask = pc.is_in(key_col, value_set=pa.array(all_key_list, pa.large_string()))
        hit_k = key_col.filter(hit_mask).to_pylist()
        hit_fk = fk_col.filter(hit_mask).to_numpy()
        mol_fk: dict[str, int] = {}
        for k, fk in zip(hit_k, hit_fk):
            mol_fk.setdefault(k, int(fk))

        # Compute exact formula_key for the ~2.5% not matched by key AND plain inchikey14 for simulated molecules
        need_fk_or_ik = [k for k in all_key_list if k not in mol_fk or not all_mols[k][1]]
        log(f"Index key-hit: {len(mol_fk):,}/{len(all_key_list):,} ({len(mol_fk)/len(all_key_list):.2%}) in {time.time()-t1:.1f}s; running RDKit on {len(need_fk_or_ik):,} molecules for formula/IK14...")
        t2 = time.time()
        computed = _parallel_map_chunks(
            _smiles_formula_and_ik14_chunk,
            [all_mols[k][0] for k in need_fk_or_ik],
            processes=processes,
            chunk_size=10000,
        )
        mol_ik14: dict[str, str] = {k: v[1] for k, v in all_mols.items()}
        for k, (fk, ik14) in zip(need_fk_or_ik, computed):
            if k not in mol_fk and fk > 0:
                mol_fk[k] = int(fk)
            if not mol_ik14.get(k) and ik14:
                mol_ik14[k] = ik14
        log(f"RDKit formula/IK14 pass done in {time.time()-t2:.1f}s; molecules with formula_key: {len(mol_fk):,}/{len(all_key_list):,} ({len(mol_fk)/len(all_key_list):.2%})")

        # Write train_molecule_formulas.parquet
        tmf_path = out_dir / "train_molecule_formulas.parquet"
        tmf_tbl = pa.table(
            {
                "molecule_key": pa.array(all_key_list, pa.string()),
                "formula_key": pa.array([mol_fk.get(k, 0) for k in all_key_list], pa.uint64()),
                "inchikey14": pa.array([mol_ik14.get(k, "") for k in all_key_list], pa.string()),
            }
        )
        tmf_tmp = tmf_path.with_suffix(".parquet.tmp")
        pq.write_table(tmf_tbl, tmf_tmp, compression="zstd")
        os.replace(tmf_tmp, tmf_path)
        log(f"Wrote {tmf_path} ({tmf_tbl.num_rows:,} rows, {tmf_path.stat().st_size / 1e6:.1f} MB)")

        # 4. Select diverse exact-formula isomers from index.arrow for every matched training formula
        t3 = time.time()
        target_fks = np.unique(np.array([fk for fk in mol_fk.values() if fk > 0], dtype=np.uint64))
        spans = idx.spans(target_fks)
        present = spans[:, 1] > spans[:, 0]
        target_fks = target_fks[present]
        spans = spans[present]
        log(f"Selecting exact-formula isomers across {len(target_fks):,} formulas present in index.arrow (cap_ann={cap_ann}, cap_pub={cap_pub})...")

        # Load the relevant columns as contiguous numpy/arrow views once (fast vectorized slicing!)
        col_bio = idx.table.column("biological").to_numpy(zero_copy_only=False)
        col_chg = idx.table.column("charge").to_numpy(zero_copy_only=False)
        col_coco = idx.table.column("in_coconut").to_numpy(zero_copy_only=False)
        col_pmid = idx.table.column("pmid_count").to_numpy(zero_copy_only=False).astype(np.int64)
        col_pat = idx.table.column("patent_count").to_numpy(zero_copy_only=False).astype(np.int64)
        col_cid = idx.table.column("cid").to_numpy(zero_copy_only=False)
        col_key = idx.table.column("key").combine_chunks()
        col_smi = idx.table.column("smiles").combine_chunks()

        # Precompute a single monotonic priority score for realistic hard rivals:
        # higher log1p(pmid + patent), plus bonus for in_coconut, plus tie-break favoring lower positive CID
        lit_score = np.log1p(np.maximum(col_pmid + col_pat, 0)).astype(np.float64)
        cid_bonus = np.where(col_cid > 0, 1.0 / np.log1p(np.maximum(col_cid, 1).astype(np.float64)), 0.0)
        prio_pub = lit_score + 0.25 * cid_bonus
        prio_ann = lit_score + 2.0 * col_coco.astype(np.float64) + 0.25 * cid_bonus

        rng = np.random.default_rng(SEED)
        # Over-sample slightly (x1.1 + 4) before RDKit plain_ik14 verification & exclusion check so caps stay full
        pick_indices: list[np.ndarray] = []
        pick_is_lib: list[np.ndarray] = []
        n_skipped_excl_key = 0
        n_formulas_selected = 0

        for fk, (a, b) in zip(target_fks, spans):
            a_i, b_i = int(a), int(b)
            rows = np.arange(a_i, b_i, dtype=np.int64)
            keys_slice = col_key.slice(a_i, b_i - a_i).to_pylist()
            keep_not_excl = np.fromiter((k[:14] not in excluded for k in keys_slice), dtype=bool, count=b_i - a_i)
            n_skipped_excl_key += int((~keep_not_excl).sum())
            if not keep_not_excl.any():
                continue
            rows = rows[keep_not_excl]
            keys_kept = [k for k, ok in zip(keys_slice, keep_not_excl) if ok]

            bio_s = col_bio[rows]
            chg_s = col_chg[rows]
            in_lib_s = np.fromiter((k in lib_keys for k in keys_kept), dtype=bool, count=len(rows))

            # Annotated: biological OR in_library (covers any library entry even if tier != A)
            is_ann = bio_s | in_lib_s
            lib_rows = rows[in_lib_s]
            ann_nonlib_rows = rows[is_ann & ~in_lib_s]
            # PubChem-only: strictly NOT annotated AND neutral (charge == 0) to exclude charged radical/salt artifacts
            pub_rows = rows[(~is_ann) & (chg_s == 0)]

            # Balance library vs non-library annotated within cap_ann (half/half with spare transfer)
            half_ann = cap_ann // 2
            take_lib = min(len(lib_rows), half_ann)
            take_nonlib = min(len(ann_nonlib_rows), cap_ann - take_lib)
            take_lib = min(len(lib_rows), cap_ann - take_nonlib)

            sel_parts = []
            lib_flags = []
            if take_lib > 0:
                sel = _pick_diverse(lib_rows, prio_ann[lib_rows], take_lib, rng, top_share=0.5)
                sel_parts.append(sel)
                lib_flags.append(np.ones(len(sel), dtype=bool))
            if take_nonlib > 0:
                sel = _pick_diverse(ann_nonlib_rows, prio_ann[ann_nonlib_rows], take_nonlib, rng, top_share=0.5)
                sel_parts.append(sel)
                lib_flags.append(np.zeros(len(sel), dtype=bool))
            if len(pub_rows) > 0 and cap_pub > 0:
                sel = _pick_diverse(pub_rows, prio_pub[pub_rows], cap_pub, rng, top_share=0.5)
                sel_parts.append(sel)
                lib_flags.append(np.zeros(len(sel), dtype=bool))

            if sel_parts:
                pick_indices.append(np.concatenate(sel_parts))
                pick_is_lib.append(np.concatenate(lib_flags))
                n_formulas_selected += 1

        all_idx = np.concatenate(pick_indices)
        all_is_lib = np.concatenate(pick_is_lib)
        log(f"Selected {len(all_idx):,} candidate rows across {n_formulas_selected:,} formulas in {time.time()-t3:.1f}s (skipped {n_skipped_excl_key:,} excluded keys)")

        # Materialize selected columns
        pa_idx = pa.array(all_idx, pa.int64())
        sel_fk = idx.table.column("formula_key").combine_chunks().take(pa_idx).to_numpy()
        sel_key = col_key.take(pa_idx).to_pylist()
        sel_smi = col_smi.take(pa_idx).to_pylist()
        sel_ann = (col_bio[all_idx] | all_is_lib).astype(bool)

        # 5. Parallel RDKit validation + plain InChIKey14 computation + strict zero-leakage filter & dedup
        t4 = time.time()
        log(f"Running parallel RDKit validation & plain InChIKey14 check on {len(sel_smi):,} rows ({processes} procs)...")
        sel_ik14 = _parallel_map_chunks(_smiles_ik14_chunk, sel_smi, processes=processes, chunk_size=10000)
        log(f"RDKit validation done in {time.time()-t4:.1f}s")

        # Filter out parse failures, excluded plain_ik14, and duplicates within each formula (by key or plain_ik14)
        keep_rows: list[int] = []
        n_bad_smiles = 0
        n_excl_ik14 = 0
        n_dup = 0
        cur_fk = None
        seen_k: set[str] = set()
        seen_ik: set[str] = set()

        for i in range(len(sel_fk)):
            fk_i = int(sel_fk[i])
            if fk_i != cur_fk:
                cur_fk = fk_i
                seen_k.clear()
                seen_ik.clear()
            k14 = sel_key[i][:14]
            ik14 = sel_ik14[i]
            if not ik14:
                n_bad_smiles += 1
                continue
            if k14 in excluded or ik14 in excluded:
                n_excl_ik14 += 1
                continue
            if k14 in seen_k or ik14 in seen_ik:
                n_dup += 1
                continue
            seen_k.add(k14)
            seen_ik.add(ik14)
            keep_rows.append(i)

        keep_arr = np.array(keep_rows, dtype=np.int64)
        final_fk = sel_fk[keep_arr]
        final_key = [sel_key[i] for i in keep_rows]
        final_ik14 = [sel_ik14[i] for i in keep_rows]
        final_smi = [sel_smi[i] for i in keep_rows]
        final_ann = sel_ann[keep_arr]
        final_lib = all_is_lib[keep_arr]

        # Sort cleanly by (formula_key, annotated DESC, in_library DESC, molecule_key) for deterministic CSR layout
        order = np.lexsort((np.array(final_key, dtype=object), (~final_lib).astype(np.int8), (~final_ann).astype(np.int8), final_fk))
        final_fk = final_fk[order]
        final_key = [final_key[i] for i in order]
        final_ik14 = [final_ik14[i] for i in order]
        final_smi = [final_smi[i] for i in order]
        final_ann = final_ann[order]
        final_lib = final_lib[order]

        # 6. Hard Zero-Leakage Audit Assertions (MUST BE 0!)
        leak_key = sum(1 for k in final_key if k[:14] in excluded)
        leak_ik = sum(1 for ik in final_ik14 if ik[:14] in excluded)
        if leak_key != 0 or leak_ik != 0:
            raise RuntimeError(f"ZERO-LEAKAGE AUDIT FAILED: leak_key={leak_key}, leak_ik={leak_ik}")

        out_path = out_dir / "exact_formula_negatives.parquet"
        out_tbl = pa.table(
            {
                "formula_key": pa.array(final_fk, pa.uint64()),
                "molecule_key": pa.array(final_key, pa.string()),
                "inchikey14": pa.array(final_ik14, pa.string()),
                "smiles": pa.array(final_smi, pa.string()),
                "annotated": pa.array(final_ann, pa.bool_()),
                "in_library": pa.array(final_lib, pa.bool_()),
            }
        )
        tmp_out = out_path.with_suffix(".parquet.tmp")
        pq.write_table(out_tbl, tmp_out, compression="zstd")
        os.replace(tmp_out, out_path)

        # 7. Coverage statistics on training molecules (library vs simulated)
        uniq_fks, fk_starts, fk_counts = np.unique(final_fk, return_index=True, return_counts=True)
        fk_to_counts = {}
        ann_ps = np.concatenate([[0], np.cumsum(final_ann, dtype=np.int64)])
        lib_ps = np.concatenate([[0], np.cumsum(final_lib, dtype=np.int64)])
        for fk_v, s_i, c_i in zip(uniq_fks, fk_starts, fk_counts):
            e_i = s_i + c_i
            n_a = int(ann_ps[e_i] - ann_ps[s_i])
            n_l = int(lib_ps[e_i] - lib_ps[s_i])
            fk_to_counts[int(fk_v)] = (int(c_i), n_a, n_l, int(c_i) - n_a)

        def _cov(keys_subset: list[str]) -> dict:
            tot = len(keys_subset)
            ge1 = ge8 = ge16 = ge1_pub = ge8_pub = ge1_ann = 0
            rivals = []
            for k in keys_subset:
                fk_v = mol_fk.get(k, 0)
                c_tot, c_a, _, c_p = fk_to_counts.get(fk_v, (0, 0, 0, 0))
                # Subtract 1 if molecule itself is in the formula's annotated bucket
                eff = max(0, c_tot - (1 if k not in excluded else 0))
                eff_a = max(0, c_a - (1 if k not in excluded else 0))
                rivals.append(eff)
                ge1 += eff >= 1
                ge8 += eff >= 8
                ge16 += eff >= 16
                ge1_pub += c_p >= 1
                ge8_pub += c_p >= 8
                ge1_ann += eff_a >= 1
            arr = np.array(rivals, dtype=np.int64)
            return {
                "molecules": tot,
                "ge_1_rival": int(ge1),
                "ge_1_share": round(ge1 / max(tot, 1), 4),
                "ge_8_rivals": int(ge8),
                "ge_8_share": round(ge8 / max(tot, 1), 4),
                "ge_16_rivals": int(ge16),
                "ge_16_share": round(ge16 / max(tot, 1), 4),
                "ge_1_annotated_rival": int(ge1_ann),
                "ge_1_pubchem_rival": int(ge1_pub),
                "ge_8_pubchem_rivals": int(ge8_pub),
                "median_rivals": float(np.median(arr)) if tot else 0.0,
            }

        lib_train_list = [k for k in lib_keys if k[:14] not in excluded]
        sim_train_list = [k for k in sim_mk if k not in lib_keys and k[:14] not in excluded]
        n_unique_keys = len(set(final_key))
        n_unique_pub_keys = len({k for k, a in zip(final_key, final_ann) if not a})

        record = {
            "what": "Zero-leakage exact same-formula constitutional isomer negative pool (exp-ranker-2b)",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - t0, 1),
            "config": {"cap_ann": cap_ann, "cap_pub": cap_pub, "seed": SEED, "processes": processes},
            "exclusions": excl_meta,
            "zero_leakage_audit": {
                "excluded_key_overlap": leak_key,
                "excluded_inchikey14_overlap": leak_ik,
                "dropped_bad_smiles": n_bad_smiles,
                "dropped_excluded_plain_ik14": n_excl_ik14,
                "dropped_intra_formula_duplicates": n_dup,
            },
            "counts": {
                "rows": int(len(final_fk)),
                "formulas": int(len(uniq_fks)),
                "annotated_rows": int(final_ann.sum()),
                "in_library_rows": int(final_lib.sum()),
                "annotated_nonlib_rows": int((final_ann & ~final_lib).sum()),
                "pubchem_only_rows": int((~final_ann).sum()),
                "unique_molecule_keys": n_unique_keys,
                "unique_pubchem_only_keys": n_unique_pub_keys,
            },
            "coverage": {
                "library_train": _cov(lib_train_list),
                "simulated_train": _cov(sim_train_list),
            },
            "files": {
                "exact_formula_negatives.parquet": {
                    "bytes": out_path.stat().st_size,
                    "mb": round(out_path.stat().st_size / 1e6, 2),
                    "sha256": sha256_file(out_path),
                },
                "train_molecule_formulas.parquet": {
                    "bytes": tmf_path.stat().st_size,
                    "mb": round(tmf_path.stat().st_size / 1e6, 2),
                    "sha256": sha256_file(tmf_path),
                },
            },
        }
        rec_path = out_dir / "record.json"
        rec_path.write_text(json.dumps(record, indent=2) + "\n")
        log(
            f"DONE in {record['seconds']}s! rows={record['counts']['rows']:,} ({record['counts']['annotated_rows']:,} ann, "
            f"{record['counts']['pubchem_only_rows']:,} pub), formulas={record['counts']['formulas']:,}, "
            f"size={record['files']['exact_formula_negatives.parquet']['mb']} MB + {record['files']['train_molecule_formulas.parquet']['mb']} MB; "
            f"ZERO-LEAKAGE AUDIT OK (0 key, 0 ik14 overlaps)"
        )
        return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sim-mols", default=str(DEFAULT_SIM_MOLS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--cap-ann", type=int, default=40)
    ap.add_argument("--cap-pub", type=int, default=24)
    ap.add_argument("--processes", type=int, default=24)
    args = ap.parse_args()
    build_exact_formula_pool(Path(args.sim_mols), Path(args.out), args.cap_ann, args.cap_pub, args.processes)


if __name__ == "__main__":
    main()
