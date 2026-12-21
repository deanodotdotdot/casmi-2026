#!/usr/bin/env python3
"""Core auditing engine for Experiment 4: exact pipeline canonicalization, drop diagnostics, and 93M index lookup."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

ROOT = Path("/home/dean/mass-spec-exp-cause1-db-audit")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.formula.rules import ELEMENTS, INDEX as EL_IDX, HALOGENS, mass_of, unpack_keys
from pipeline.formula_to_isomer.lookup import Index
from pipeline.formula_to_isomer import structures

INDEX_PATH = Path("/home/dean/mass-spec/build/formula_to_isomer/index")
POOL_PARQUET = Path("/home/dean/mass-spec/build/pool/pool.parquet")
AUDIT_DIR = ROOT / "build" / "db_audit"
MISSING_DIR = AUDIT_DIR / "missing_tables"
MISSING_DIR.mkdir(parents=True, exist_ok=True)


def _file_chunk(smiles_list: list[str]) -> list[tuple]:
    """Worker: run exact neutral_form + competition_key on a chunk of unique SMILES strings.
    Returns list of tuples:
      (drop, rule, formula_key, comp_key, stored_smiles, charge, labelled, extra_elements_str,
       desalt_drop, desalt_fk, desalt_key)
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    allowed = set(ELEMENTS)
    out = []
    for s in smiles_list:
        f = structures.neutral_form(s)
        extra_els = ""
        desalt_drop = None
        desalt_fk = 0
        desalt_key = None
        k = None

        if f.drop is None:
            k = structures.competition_key(f.smiles)
            if k is None:
                f = structures.Filed("no_competition_key", 0, f.charge, f.labelled, f.smiles)
        elif f.drop == "element_outside_the_ten":
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                bad = sorted({a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() not in allowed})
                extra_els = ",".join(bad)
        elif f.drop == "several_components":
            # Diagnostic: what happens if we keep the largest heavy-atom fragment (clean.chem desalting)?
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                frags = Chem.GetMolFrags(mol, asMols=True)
                if frags:
                    big = max(frags, key=lambda m: m.GetNumHeavyAtoms())
                    big_smi = Chem.MolToSmiles(big)
                    df = structures.neutral_form(big_smi)
                    if df.drop is None:
                        dk = structures.competition_key(df.smiles)
                        if dk is not None:
                            desalt_drop = None
                            desalt_fk = df.formula_key
                            desalt_key = dk
                        else:
                            desalt_drop = "no_competition_key"
                    else:
                        desalt_drop = f"{df.drop}:{df.rule}" if df.rule else df.drop
                else:
                    desalt_drop = "empty_frags"
            else:
                desalt_drop = "unparsable"

        out.append((
            f.drop, f.rule, f.formula_key, k, f.smiles, f.charge, f.labelled,
            extra_els, desalt_drop, desalt_fk, desalt_key,
        ))
    return out


def _inchi_to_smiles_chunk(inchis: list[str]) -> list[str | None]:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for inc in inchis:
        try:
            m = Chem.MolFromInchi(inc)
            out.append(Chem.MolToSmiles(m) if m is not None else None)
        except Exception:
            out.append(None)
    return out


def convert_inchis_to_smiles(inchis: list[str], processes: int = 20) -> dict[str, str | None]:
    uniq = sorted({x for x in inchis if isinstance(x, str) and x.strip()})
    if not uniq:
        return {}
    if len(uniq) < 1000:
        return dict(zip(uniq, _inchi_to_smiles_chunk(uniq)))
    chunk = max(200, len(uniq) // (processes * 4))
    chunks = [uniq[i:i + chunk] for i in range(0, len(uniq), chunk)]
    res = []
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as ex:
        for r in ex.map(_inchi_to_smiles_chunk, chunks):
            res.extend(r)
    return dict(zip(uniq, res))


def file_unique_smiles(uniq_smiles: list[str], processes: int = 20) -> list[tuple]:
    if not uniq_smiles:
        return []
    if len(uniq_smiles) < 1000:
        return _file_chunk(uniq_smiles)
    chunk = max(500, min(5000, len(uniq_smiles) // (processes * 4) + 1))
    chunks = [uniq_smiles[i:i + chunk] for i in range(0, len(uniq_smiles), chunk)]
    res = []
    with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as ex:
        for r in ex.map(_file_chunk, chunks):
            res.extend(r)
    return res


class IndexChecker:
    """Fast batch lookup against the 93M memory-mapped Arrow index."""

    def __init__(self, path: Path = INDEX_PATH):
        self.idx = Index(path)
        self._key_col = self.idx.table.column("key")
        self._bio_col = self.idx.table.column("biological")
        self._cid_col = self.idx.table.column("cid")
        self._coco_col = self.idx.table.column("in_coconut")

    def check_pairs(self, pairs: list[tuple[int, str]]) -> dict[tuple[int, str], dict]:
        """For unique (formula_key, key) pairs, return membership & index metadata.
        Returns dict[(fk, k)] -> {
            'formula_in_index': bool,
            'in_index': bool,
            'biological': bool | None,
            'cid': int | None,
            'in_coconut': bool | None,
        }
        """
        by_fk: dict[int, list[str]] = defaultdict(list)
        for fk, k in pairs:
            by_fk[fk].append(k)

        fks = np.array(sorted(by_fk.keys()), dtype=np.uint64)
        spans = self.idx.spans(fks)
        out: dict[tuple[int, str], dict] = {}

        for fk_val, (a, b) in zip(fks.tolist(), spans.tolist()):
            keys_q = by_fk[fk_val]
            if b <= a:
                for k in keys_q:
                    out[(fk_val, k)] = {
                        "formula_in_index": False,
                        "in_index": False,
                        "biological": None,
                        "cid": None,
                        "in_coconut": None,
                    }
                continue
            # Slice the key column for this formula (sorted ascending by key)
            slice_keys = self._key_col.slice(a, b - a).to_pylist()
            pos_map = {k: i for i, k in enumerate(slice_keys)}
            bio_slice = None
            cid_slice = None
            coco_slice = None
            for k in keys_q:
                p = pos_map.get(k)
                if p is None:
                    out[(fk_val, k)] = {
                        "formula_in_index": True,
                        "in_index": False,
                        "biological": None,
                        "cid": None,
                        "in_coconut": None,
                    }
                else:
                    if bio_slice is None:
                        bio_slice = self._bio_col.slice(a, b - a).to_numpy(zero_copy_only=False)
                        cid_slice = self._cid_col.slice(a, b - a).to_numpy(zero_copy_only=False)
                        coco_slice = self._coco_col.slice(a, b - a).to_numpy(zero_copy_only=False)
                    out[(fk_val, k)] = {
                        "formula_in_index": True,
                        "in_index": True,
                        "biological": bool(bio_slice[p]),
                        "cid": int(cid_slice[p]),
                        "in_coconut": bool(coco_slice[p]),
                    }
        return out

    def check_keys_anywhere(self, keys: set[str]) -> set[str]:
        """Scan index.arrow's `key` column once via Arrow pc.is_in to find which keys appear under ANY formula."""
        if not keys:
            return set()
        val_set = pa.array(sorted(keys), type=pa.large_string())
        found = set()
        for chunk in self._key_col.iterchunks():
            mask = pc.is_in(chunk, value_set=val_set)
            if pc.any(mask).as_py():
                hits = pc.filter(chunk, mask).to_pylist()
                found.update(hits)
        return found


def check_keys_in_pool_parquet(keys: set[str]) -> set[str]:
    """Scan pool.parquet's `molecule_key` column (plain InChIKey14 for PubChem rows, comp_key for base rows)."""
    if not keys:
        return set()
    val_set = pa.array(sorted(keys), type=pa.large_string())
    pf = pq.ParquetFile(POOL_PARQUET)
    found = set()
    for rg in range(pf.metadata.num_row_groups):
        col = pf.read_row_group(rg, columns=["molecule_key"]).column("molecule_key").combine_chunks()
        mask = pc.is_in(col, value_set=val_set)
        if pc.any(mask).as_py():
            found.update(pc.filter(col, mask).to_pylist())
    return found


def classify_elements(counts_row: np.ndarray) -> dict:
    """Return disjoint and inclusive elemental tags for one (10,) counts vector."""
    n = int(counts_row[EL_IDX["N"]])
    p = int(counts_row[EL_IDX["P"]])
    s = int(counts_row[EL_IDX["S"]])
    hal = sum(int(counts_row[EL_IDX[e]]) for e in HALOGENS)
    has_p = p > 0
    has_s = s > 0
    has_hal = hal > 0
    if not has_p and not has_s and not has_hal:
        cls = "CHO" if n == 0 else "CHNO"
    elif has_hal:
        cls = "Hal"
    elif has_p:
        cls = "P"
    else:
        cls = "S"
    return {"class": cls, "CHO_only": (n == 0 and not has_p and not has_s and not has_hal),
            "CHNO_only": (n > 0 and not has_p and not has_s and not has_hal),
            "has_S": has_s, "has_P": has_p, "has_Hal": has_hal}


def summarize_missing_records(records: list[dict]) -> dict:
    """Summarize mass distribution, elemental breakdown, formula novelty, and PubChem metadata for missing valid pairs."""
    n = len(records)
    if n == 0:
        return {"count": 0}
    fks = np.array([r["formula_key"] for r in records], dtype=np.uint64)
    counts = unpack_keys(fks)
    masses = mass_of(counts)

    mass_bands = {
        "below_150": int((masses < 150.0).sum()),
        "150_to_300": int(((masses >= 150.0) & (masses < 300.0)).sum()),
        "below_300": int((masses < 300.0).sum()),
        "300_to_500": int(((masses >= 300.0) & (masses < 500.0)).sum()),
        "500_to_700": int(((masses >= 500.0) & (masses < 700.0)).sum()),
        "700_to_1200": int(((masses >= 700.0) & (masses <= 1200.0)).sum()),
        "above_1200": int((masses > 1200.0).sum()),
        "in_scope_150_1200": int(((masses >= 150.0) & (masses <= 1200.0)).sum()),
        "in_test_scope_157_1159": int(((masses >= 157.0) & (masses <= 1159.0)).sum()),
        "heavy_ge_500_all": int((masses >= 500.0).sum()),
        "heavy_500_to_1200": int(((masses >= 500.0) & (masses <= 1200.0)).sum()),
    }

    def elem_stats(mask: np.ndarray) -> dict:
        sub = counts[mask]
        m = len(sub)
        if m == 0:
            return {"n": 0}
        n_pos = sub[:, EL_IDX["N"]] > 0
        p_pos = sub[:, EL_IDX["P"]] > 0
        s_pos = sub[:, EL_IDX["S"]] > 0
        hal_pos = sum(sub[:, EL_IDX[e]] for e in HALOGENS) > 0
        cho_only = (~n_pos) & (~p_pos) & (~s_pos) & (~hal_pos)
        chno_only = n_pos & (~p_pos) & (~s_pos) & (~hal_pos)
        return {
            "n": m,
            "CHO_only": int(cho_only.sum()),
            "CHNO_only_Ngt0": int(chno_only.sum()),
            "CHNO_total": int((cho_only | chno_only).sum()),
            "has_S": int(s_pos.sum()),
            "has_P": int(p_pos.sum()),
            "has_Hal": int(hal_pos.sum()),
            "has_F": int((sub[:, EL_IDX["F"]] > 0).sum()),
            "has_Cl": int((sub[:, EL_IDX["Cl"]] > 0).sum()),
            "has_Br": int((sub[:, EL_IDX["Br"]] > 0).sum()),
            "has_I": int((sub[:, EL_IDX["I"]] > 0).sum()),
        }

    in_scope_mask = (masses >= 150.0) & (masses <= 1200.0)
    f_in_idx = np.array([r["formula_in_index"] for r in records], dtype=bool)
    has_cid = np.array([bool(r.get("has_pubchem_cid")) for r in records], dtype=bool)
    any_cid_meta = any(r.get("has_pubchem_cid") is not None for r in records)

    return {
        "count": n,
        "formula_already_in_index": int(f_in_idx.sum()),
        "brand_new_formula": int((~f_in_idx).sum()),
        "distinct_brand_new_formulas": len({r["formula_key"] for r in records if not r["formula_in_index"]}),
        "in_scope_150_1200": {
            "count": int(in_scope_mask.sum()),
            "formula_already_in_index": int((in_scope_mask & f_in_idx).sum()),
            "brand_new_formula": int((in_scope_mask & (~f_in_idx)).sum()),
            "distinct_brand_new_formulas": len({r["formula_key"] for r, ok in zip(records, in_scope_mask) if ok and not r["formula_in_index"]}),
            "metadata_has_pubchem_cid": int((in_scope_mask & has_cid).sum()) if any_cid_meta else None,
        },
        "metadata_has_pubchem_cid_all": int(has_cid.sum()) if any_cid_meta else None,
        "mass_bands": mass_bands,
        "elements_all": elem_stats(np.ones(n, dtype=bool)),
        "elements_in_scope_150_1200": elem_stats(in_scope_mask),
    }


def audit_smiles_dataset(
    name: str,
    rows: list[dict],
    checker: IndexChecker,
    processes: int = 20,
    notes: str = "",
) -> dict:
    """Audit a dataset of records with fields:
      smiles: str | None
      inchi: str | None (optional fallback when smiles is None)
      inchikey: str | None (optional)
      has_pubchem_cid: bool | None (optional)
    Saves missing_valid pairs to MISSING_DIR / f"{name}.parquet".
    """
    t0 = time.time()
    n_raw = len(rows)
    n_smiles = 0
    n_inchi_only = 0
    n_ik_only = 0
    n_none = 0

    inchis_needed = []
    ik_only_set = set()
    for r in rows:
        smi = (r.get("smiles") or "").strip()
        inc = (r.get("inchi") or "").strip()
        ik = (r.get("inchikey") or "").strip()
        if smi:
            n_smiles += 1
        elif inc and inc.startswith("InChI="):
            n_inchi_only += 1
            inchis_needed.append(inc)
        elif len(ik) >= 14 and ik[:14].isalpha() and ik[:14].isupper():
            n_ik_only += 1
            ik_only_set.add(ik[:14])
        else:
            n_none += 1

    inchi_map = convert_inchis_to_smiles(inchis_needed, processes=processes) if inchis_needed else {}
    inchi_parse_fail = sum(1 for inc in inchis_needed if inchi_map.get(inc) is None)

    # Map every row with a SMILES (or converted InChI) to raw_smiles -> count & has_cid
    smi_row_counts: Counter = Counter()
    smi_has_cid: dict[str, bool | None] = {}
    for r in rows:
        smi = (r.get("smiles") or "").strip()
        if not smi:
            inc = (r.get("inchi") or "").strip()
            if inc and inc.startswith("InChI="):
                smi = inchi_map.get(inc) or ""
        if not smi:
            continue
        smi_row_counts[smi] += 1
        cid_flag = r.get("has_pubchem_cid")
        if smi not in smi_has_cid:
            smi_has_cid[smi] = cid_flag
        elif cid_flag is True:
            smi_has_cid[smi] = True

    uniq_smiles = sorted(smi_row_counts.keys())
    filed = file_unique_smiles(uniq_smiles, processes=processes)

    drop_raw_rows: Counter = Counter()
    drop_unique_smiles: Counter = Counter()
    bad_elements: Counter = Counter()
    desalt_summary: Counter = Counter()
    desalt_valid_pairs: dict[tuple[int, str], str] = {}

    # Valid unique (formula_key, key) pairs
    valid_pairs: dict[tuple[int, str], dict] = {}
    sample_dropped: dict[str, list[str]] = defaultdict(list)

    for smi, res in zip(uniq_smiles, filed):
        drop, rule, fk, k, stored, charge, labelled, extra_els, d_drop, d_fk, d_key = res
        rc = smi_row_counts[smi]
        if drop is not None:
            reason = f"{drop}:{rule}" if rule else drop
            drop_raw_rows[reason] += rc
            drop_unique_smiles[reason] += 1
            if len(sample_dropped[reason]) < 5:
                sample_dropped[reason].append(smi[:120])
            if drop == "element_outside_the_ten" and extra_els:
                for el in extra_els.split(","):
                    bad_elements[el] += 1
            if drop == "several_components":
                if d_drop is None and d_key is not None:
                    desalt_summary["desalted_valid_unique_smiles"] += 1
                    desalt_valid_pairs[(d_fk, d_key)] = smi
                else:
                    desalt_summary[f"desalted_still_dropped:{d_drop}"] += 1
            continue

        pair = (fk, k)
        if pair not in valid_pairs:
            valid_pairs[pair] = {
                "formula_key": fk,
                "key": k,
                "smiles": stored,
                "charge": charge,
                "labelled": labelled,
                "has_pubchem_cid": smi_has_cid[smi],
                "raw_rows": rc,
            }
        else:
            valid_pairs[pair]["raw_rows"] += rc
            if smi_has_cid[smi] is True:
                valid_pairs[pair]["has_pubchem_cid"] = True

    # Check all valid pairs against 93M index
    idx_res = checker.check_pairs(list(valid_pairs.keys()))

    in_idx_bio = 0
    in_idx_nonbio = 0
    in_idx_cid_pos = 0
    in_idx_cid_neg = 0
    in_idx_coconut = 0
    missing_recs = []

    for pair, rec in valid_pairs.items():
        info = idx_res[pair]
        if info["in_index"]:
            if info["biological"]:
                in_idx_bio += 1
            else:
                in_idx_nonbio += 1
            if info["cid"] >= 0:
                in_idx_cid_pos += 1
            else:
                in_idx_cid_neg += 1
            if info["in_coconut"]:
                in_idx_coconut += 1
        else:
            rec["formula_in_index"] = info["formula_in_index"]
            missing_recs.append(rec)

    # Check desalted parents of several_components against 93M index
    desalt_in_idx = 0
    desalt_missing = 0
    desalt_missing_in_scope = 0
    if desalt_valid_pairs:
        d_idx = checker.check_pairs(list(desalt_valid_pairs.keys()))
        d_miss_fks = []
        for dpair in desalt_valid_pairs:
            if d_idx[dpair]["in_index"]:
                desalt_in_idx += 1
            else:
                desalt_missing += 1
                d_miss_fks.append(dpair[0])
        if d_miss_fks:
            dm = mass_of(unpack_keys(np.array(d_miss_fks, dtype=np.uint64)))
            desalt_missing_in_scope = int(((dm >= 150.0) & (dm <= 1200.0)).sum())

    # Save missing_recs parquet for Part 4C union + cross-index key check + crowding
    if missing_recs:
        fks_arr = np.array([r["formula_key"] for r in missing_recs], dtype=np.uint64)
        masses_arr = mass_of(unpack_keys(fks_arr))
        tbl = pa.table({
            "formula_key": pa.array(fks_arr, type=pa.uint64()),
            "key": pa.array([r["key"] for r in missing_recs], type=pa.large_string()),
            "smiles": pa.array([r["smiles"] for r in missing_recs], type=pa.large_string()),
            "mass": pa.array(masses_arr, type=pa.float64()),
            "formula_in_index": pa.array([r["formula_in_index"] for r in missing_recs], type=pa.bool_()),
            "charge": pa.array([r["charge"] for r in missing_recs], type=pa.int8()),
            "labelled": pa.array([r["labelled"] for r in missing_recs], type=pa.bool_()),
            "has_pubchem_cid": pa.array([r["has_pubchem_cid"] for r in missing_recs], type=pa.bool_()),
        })
        pq.write_table(tbl, MISSING_DIR / f"{name}.parquet")
    else:
        p = MISSING_DIR / f"{name}.parquet"
        p.unlink(missing_ok=True)

    # Collect top 8 in-scope missing samples for inspection
    missing_samples = []
    if missing_recs:
        fks_arr = np.array([r["formula_key"] for r in missing_recs], dtype=np.uint64)
        masses_arr = mass_of(unpack_keys(fks_arr))
        for r, m in zip(missing_recs, masses_arr.tolist()):
            if 150.0 <= m <= 1200.0:
                missing_samples.append({
                    "key": r["key"],
                    "mass": round(m, 4),
                    "formula_in_index": r["formula_in_index"],
                    "smiles": r["smiles"][:120],
                    "has_pubchem_cid": r["has_pubchem_cid"],
                })
                if len(missing_samples) >= 8:
                    break

    n_valid = len(valid_pairs)
    n_in_idx = in_idx_bio + in_idx_nonbio
    n_missing = len(missing_recs)

    result = {
        "name": name,
        "notes": notes,
        "elapsed_s": round(time.time() - t0, 1),
        "input": {
            "raw_rows": n_raw,
            "with_smiles": n_smiles,
            "with_inchi_only": n_inchi_only,
            "inchi_parse_fail": inchi_parse_fail,
            "with_inchikey_only": n_ik_only,
            "unique_inchikey_only_blocks": len(ik_only_set),
            "no_structure": n_none,
            "unique_smiles_evaluated": len(uniq_smiles),
        },
        "dropped": {
            "total_raw_rows": int(sum(drop_raw_rows.values())),
            "total_unique_smiles": int(sum(drop_unique_smiles.values())),
            "by_reason_raw_rows": dict(sorted(drop_raw_rows.items())),
            "by_reason_unique_smiles": dict(sorted(drop_unique_smiles.items())),
            "top_outside_elements_unique_smiles": dict(bad_elements.most_common(15)),
            "several_components_desalt_diagnostic": {
                **dict(desalt_summary),
                "desalted_unique_valid_pairs": len(desalt_valid_pairs),
                "desalted_already_in_index": desalt_in_idx,
                "desalted_missing_from_index": desalt_missing,
                "desalted_missing_in_scope_150_1200": desalt_missing_in_scope,
            },
            "sample_dropped_smiles": dict(sample_dropped),
        },
        "valid_unique_pairs": n_valid,
        "in_index": {
            "count": n_in_idx,
            "pct_of_valid": round(100.0 * n_in_idx / max(n_valid, 1), 3),
            "biological_tier_A": in_idx_bio,
            "non_biological_tier_B": in_idx_nonbio,
            "has_pubchem_cid_in_index": in_idx_cid_pos,
            "no_pubchem_cid_in_index": in_idx_cid_neg,
            "in_coconut_flag": in_idx_coconut,
        },
        "missing_valid": summarize_missing_records(missing_recs),
        "missing_samples_in_scope": missing_samples,
        "_ik_only_blocks": sorted(ik_only_set) if ik_only_set else [],
    }
    print(
        f"[{name}] raw={n_raw:,} uniq_smi={len(uniq_smiles):,} valid={n_valid:,} "
        f"in_idx={n_in_idx:,} ({result['in_index']['pct_of_valid']:.2f}%) "
        f"missing={n_missing:,} (in_scope={result['missing_valid'].get('in_scope_150_1200', {}).get('count', 0):,}) "
        f"dropped_smi={result['dropped']['total_unique_smiles']:,} ({result['elapsed_s']}s)",
        flush=True,
    )
    return result
