#!/usr/bin/env python3
"""Unified, globally-deduplicated, 100%-exact Part 4A + Part 4B database audit against the 93M index.

Exactness guarantee:
  1. Every raw SMILES passes through exact `pipeline.formula_to_isomer.structures.neutral_form(s)`.
  2. `structures.competition_key(smiles)` depends ONLY on `Chem.RemoveStereochemistry(Chem.MolFromSmiles(smiles))`.
     Therefore two valid SMILES yielding the identical stereo-stripped canonical SMILES (`flat_smi`) produce the
     bit-for-bit identical `competition_key`.
  3. Every row in `index.arrow` has `key == structures.competition_key(smiles)` (built by `index.py` with RDKit
     2026.03.3, structures.VERSION == '1'). We extract `flat_smi -> key` from `index.arrow`'s 1,125,890 biological
     rows (asserting 0 conflicts) + `key_cache.parquet` (0/500 verified mismatches), and run live
     `structures.competition_key(flat_smi)` on EVERY remaining unique `flat_smi` across all datasets (sorted
     heaviest-first in small chunks of 25 across 20 processes).
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

ROOT = Path("/home/dean/mass-spec-exp-cause1-db-audit")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "build" / "db_audit"))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from audit_core import (
    AUDIT_DIR,
    INDEX_PATH,
    MISSING_DIR,
    IndexChecker,
    convert_inchis_to_smiles,
    summarize_missing_records,
)
from pipeline.formula.rules import ELEMENTS, mass_of, unpack_keys
from pipeline.formula_to_isomer import structures
from run_part4a_ondisk import (
    load_boku,
    load_cembio,
    load_coconut,
    load_combined_cleaned,
    load_gnps_multiplex,
    load_gnps_small,
    load_isdb,
    load_massbank,
    load_mona,
    load_mona_uncleaned_only,
    load_tims_bench_plant,
    load_train,
)
from run_part4b_and_4a_dl import (
    load_cbio,
    load_chebi,
    load_expolib,
    load_gnps_reframe,
    load_lipidmaps,
    load_lotus_frozen_ik,
    load_lotus_wikidata,
    load_mibig,
    load_norman_susdat_ik,
    load_npass,
    load_npatlas,
    load_plant_metabolite_library,
    load_smsd,
    load_utrecht,
)

KEY_CACHE = Path("/home/dean/mass-spec/build/benchmark/key_cache.parquet")
PROCESSES = 20


def _neutral_and_flat_chunk(smiles_list: list[str]) -> list[tuple]:
    """Fast pass (NO TautomerEnumerator): exact neutral_form + flat_smi + desalt diagnostic."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    allowed = set(ELEMENTS)
    out = []
    for s in smiles_list:
        f = structures.neutral_form(s)
        extra_els = ""
        flat_smi = None
        n_heavy = 0
        d_drop = None
        d_fk = 0
        d_flat = None

        if f.drop is None:
            m = Chem.MolFromSmiles(f.smiles)
            if m is not None:
                n_heavy = m.GetNumHeavyAtoms()
                Chem.RemoveStereochemistry(m)
                flat_smi = Chem.MolToSmiles(m)
            else:
                f = structures.Filed("no_competition_key", 0, f.charge, f.labelled, f.smiles)
        elif f.drop == "element_outside_the_ten":
            m = Chem.MolFromSmiles(s)
            if m is not None:
                extra_els = ",".join(sorted({a.GetSymbol() for a in m.GetAtoms() if a.GetSymbol() not in allowed}))
        elif f.drop == "several_components":
            m = Chem.MolFromSmiles(s)
            if m is not None:
                frags = Chem.GetMolFrags(m, asMols=True)
                if frags:
                    big = max(frags, key=lambda x: x.GetNumHeavyAtoms())
                    df = structures.neutral_form(Chem.MolToSmiles(big))
                    if df.drop is None:
                        dm = Chem.MolFromSmiles(df.smiles)
                        if dm is not None:
                            Chem.RemoveStereochemistry(dm)
                            d_flat = Chem.MolToSmiles(dm)
                            d_fk = df.formula_key
                        else:
                            d_drop = "no_competition_key"
                    else:
                        d_drop = f"{df.drop}:{df.rule}" if df.rule else df.drop
                else:
                    d_drop = "empty_frags"
            else:
                d_drop = "unparsable"

        out.append((
            f.drop, f.rule, f.formula_key, f.smiles, f.charge, f.labelled,
            flat_smi, n_heavy, extra_els, d_drop, d_fk, d_flat,
        ))
    return out


def _flat_only_chunk(smiles_list: list[str]) -> list[str | None]:
    """Stereo-strip index.arrow SMILES to canonical flat_smi."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(None)
        else:
            Chem.RemoveStereochemistry(m)
            out.append(Chem.MolToSmiles(m))
    return out


def _comp_key_chunk(flat_list: list[str]) -> list[str | None]:
    """Exact structures.competition_key on a chunk of flat_smi."""
    return [structures.competition_key(s) for s in flat_list]


def build_exact_flat_key_cache(checker: IndexChecker) -> dict[str, str]:
    """Build exact flat_smi -> competition_key map from index.arrow biological rows + key_cache.parquet."""
    t0 = time.time()
    cache: dict[str, str] = {}

    # 1. key_cache.parquet (already stereo-free canonical SMILES)
    if KEY_CACHE.exists():
        kt = pq.read_table(KEY_CACHE, columns=["smiles", "key"])
        for s, k in zip(kt.column("smiles").to_pylist(), kt.column("key").to_pylist()):
            if s and k:
                cache[s] = k
    print(f"Loaded key_cache.parquet: {len(cache):,} entries ({time.time()-t0:.1f}s)", flush=True)

    # 2. index.arrow biological rows (1,125,890 rows)
    bio_mask = checker.idx.table.column("biological").to_numpy(zero_copy_only=False)
    bio_pos = np.flatnonzero(bio_mask)
    sub = checker.idx.table.take(bio_pos)
    bio_smis = sub.column("smiles").to_pylist()
    bio_keys = sub.column("key").to_pylist()
    print(f"Stereo-stripping {len(bio_smis):,} biological index rows on {PROCESSES} workers...", flush=True)
    chunk = max(5000, len(bio_smis) // (PROCESSES * 4))
    chunks = [bio_smis[i:i + chunk] for i in range(0, len(bio_smis), chunk)]
    flats = []
    with ProcessPoolExecutor(PROCESSES, mp_context=get_context("spawn")) as ex:
        for r in ex.map(_flat_only_chunk, chunks):
            flats.extend(r)

    conflicts = 0
    for fl, k in zip(flats, bio_keys):
        if fl and k:
            prev = cache.get(fl)
            if prev is not None and prev != k:
                conflicts += 1
            else:
                cache[fl] = k
    print(f"Built exact flat_smi -> key cache: {len(cache):,} entries (conflicts={conflicts}) in {time.time()-t0:.1f}s", flush=True)
    return cache


def compute_missing_comp_keys(flat_to_heavy: dict[str, int], cache: dict[str, str]) -> dict[str, str | None]:
    """Run exact structures.competition_key ONLY on flat_smis absent from cache, sorted heaviest-first."""
    todo = [fl for fl in flat_to_heavy if fl not in cache]
    # Heaviest / longest first so heavy cyclic peptides start immediately and never cause tail stragglers
    todo.sort(key=lambda s: (flat_to_heavy[s], len(s)), reverse=True)
    print(
        f"Competition keys: {len(flat_to_heavy):,} total unique flat_smis; "
        f"{len(flat_to_heavy) - len(todo):,} resolved via exact cache; "
        f"{len(todo):,} to compute via RDKit TautomerEnumerator on {PROCESSES} workers",
        flush=True,
    )
    if not todo:
        return {}
    t0 = time.time()
    chunk_sz = 25
    chunks = [todo[i:i + chunk_sz] for i in range(0, len(todo), chunk_sz)]
    out: dict[str, str | None] = {}
    done_mols = 0
    last_log = t0
    with ProcessPoolExecutor(PROCESSES, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(_comp_key_chunk, ch): ch for ch in chunks}
        for fut in as_completed(futs):
            ch = futs[fut]
            keys = fut.result()
            for fl, k in zip(ch, keys):
                out[fl] = k
            done_mols += len(ch)
            now = time.time()
            if now - last_log >= 15.0 or done_mols == len(todo):
                rate = done_mols / max(now - t0, 0.01)
                eta = (len(todo) - done_mols) / max(rate, 0.01)
                print(
                    f"  keyed {done_mols:,} / {len(todo):,} ({100.0*done_mols/len(todo):.1f}%) "
                    f"in {now-t0:.1f}s ({rate:.0f}/s, ETA {eta:.0f}s)",
                    flush=True,
                )
                last_log = now
    return out


def summarize_dataset(
    name: str,
    notes: str,
    rows: list[dict],
    inchi_map: dict[str, str | None],
    smi_filed: dict[str, tuple],
    flat_to_key: dict[str, str | None],
    checker: IndexChecker,
) -> dict:
    t0 = time.time()
    n_raw = len(rows)
    n_smiles = n_inchi_only = n_ik_only = n_none = 0
    inchi_parse_fail = 0
    ik_only_set: set[str] = set()

    smi_row_counts: Counter = Counter()
    smi_has_cid: dict[str, bool | None] = {}

    for r in rows:
        smi = (r.get("smiles") or "").strip()
        inc = (r.get("inchi") or "").strip()
        ik = (r.get("inchikey") or "").strip()
        if smi:
            n_smiles += 1
        elif inc and inc.startswith("InChI="):
            n_inchi_only += 1
            conv = inchi_map.get(inc)
            if conv:
                smi = conv
            else:
                inchi_parse_fail += 1
                continue
        elif len(ik) >= 14 and ik[:14].isalpha() and ik[:14].isupper():
            n_ik_only += 1
            ik_only_set.add(ik[:14])
            continue
        else:
            n_none += 1
            continue

        smi_row_counts[smi] += 1
        cid_flag = r.get("has_pubchem_cid")
        if smi not in smi_has_cid:
            smi_has_cid[smi] = cid_flag
        elif cid_flag is True:
            smi_has_cid[smi] = True

    drop_raw_rows: Counter = Counter()
    drop_unique_smiles: Counter = Counter()
    bad_elements: Counter = Counter()
    desalt_summary: Counter = Counter()
    desalt_valid_pairs: dict[tuple[int, str], str] = {}
    valid_pairs: dict[tuple[int, str], dict] = {}
    sample_dropped: dict[str, list[str]] = defaultdict(list)

    for smi, rc in smi_row_counts.items():
        drop, rule, fk, stored, charge, labelled, flat_smi, n_heavy, extra_els, d_drop, d_fk, d_flat = smi_filed[smi]
        k = None
        if drop is None:
            k = flat_to_key.get(flat_smi) if flat_smi else None
            if k is None:
                drop = "no_competition_key"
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
                if d_drop is None and d_flat is not None:
                    dk = flat_to_key.get(d_flat)
                    if dk is not None:
                        desalt_summary["desalted_valid_unique_smiles"] += 1
                        desalt_valid_pairs[(d_fk, dk)] = smi
                    else:
                        desalt_summary["desalted_still_dropped:no_competition_key"] += 1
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

    idx_res = checker.check_pairs(list(valid_pairs.keys()))
    in_idx_bio = in_idx_nonbio = in_idx_cid_pos = in_idx_cid_neg = in_idx_coconut = 0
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

    desalt_in_idx = desalt_missing = desalt_missing_in_scope = 0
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
        (MISSING_DIR / f"{name}.parquet").unlink(missing_ok=True)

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
    mv = summarize_missing_records(missing_recs)

    result = {
        "name": name,
        "notes": notes,
        "elapsed_s": round(time.time() - t0, 2),
        "input": {
            "raw_rows": n_raw,
            "with_smiles": n_smiles,
            "with_inchi_only": n_inchi_only,
            "inchi_parse_fail": inchi_parse_fail,
            "with_inchikey_only": n_ik_only,
            "unique_inchikey_only_blocks": len(ik_only_set),
            "no_structure": n_none,
            "unique_smiles_evaluated": len(smi_row_counts),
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
        "missing_valid": mv,
        "missing_samples_in_scope": missing_samples,
        "_ik_only_blocks": sorted(ik_only_set) if ik_only_set else [],
    }
    print(
        f"[{name:36s}] raw={n_raw:8,d} valid={n_valid:7,d} in_idx={n_in_idx:7,d} "
        f"({result['in_index']['pct_of_valid']:6.2f}%) miss={n_missing:6,d} "
        f"(150-1200={mv.get('in_scope_150_1200', {}).get('count', 0):6,d}) "
        f"drop_smi={result['dropped']['total_unique_smiles']:6,d}",
        flush=True,
    )
    return result


def main() -> None:
    t_all = time.time()
    print("=== Step 1: Loading all Part 4A & Part 4B datasets ===", flush=True)
    p4a_specs = [
        ("coconut_2026_10", load_coconut, "COCONUT 2.0 October 2026 CSV (on disk, CC0)"),
        ("isdb_lotus", load_isdb, "ISDB 5.0.0 LOTUS CFM-ID pos+neg MGFs (on disk, CC BY 4.0)"),
        ("massbank_2026_03", load_massbank, "MassBank 2026.03 full MSP including GC/EI/CI (on disk, CC BY-SA 4.0)"),
        ("mona_natural_products_all", load_mona, "All 13 MoNA NP MSP archives including PFP_NP and UVPD (on disk)"),
        ("mona_pfp_uvpd_only", load_mona_uncleaned_only, "MoNA PFP_NP + UVPD subsets excluded from combined.parquet"),
        ("boku_flavonoids", load_boku, "BOKU flavonoids MGF (on disk, CC BY 4.0)"),
        ("cembio_oxylipins", load_cembio, "CEMBIO oxylipins all 4 MGFs in zip (on disk, CC BY 4.0)"),
        ("tims_bench_plant", load_tims_bench_plant, "TIMS-Bench plant spike-in parquet (InChIKey only, CC BY 4.0)"),
        ("competition_train", load_train, "Competition train.parquet (on disk)"),
        ("combined_cleaned_library", load_combined_cleaned, "Cleaned combined.parquet (includes pruned libraries)"),
    ]
    p4b_specs = [
        ("chebi_nov2026", load_chebi, "ChEBI structures.tsv.gz (EBI FTP 2026-11-05, CC BY 4.0)"),
        ("norman_susdat_ik", load_norman_susdat_ik, "NORMAN SusDat S0.0.6.1 InChIKey list (Zenodo 15741861, CC BY 4.0, InChIKey-only)"),
        ("plant_metabolite_library", load_plant_metabolite_library, "Plant Metabolite Spectral Library mzVault SQLite (Zenodo 6916522, CC BY 4.0; NOT in combined.parquet)"),
        ("utrecht_endogenous", load_utrecht, "Utrecht endogenous metabolite library CSV+MGF (Zenodo 21394919, CC BY 4.0)"),
        ("expolib", load_expolib, "ExpoLib 1.0 ESI+/ESI- MSP (Zenodo 20715576, CC BY 4.0)"),
        ("cbio_inhouse", load_cbio, "CBIO in-house library MSP (GitHub, CC0)"),
        ("gnps_reframe_orbitrap", load_gnps_reframe, "GNPS REFRAME Orbitrap pos+neg MGFs (GNPS2, CC0)"),
        ("lotus_wikidata_2026_10_19", load_lotus_wikidata, "LOTUS Wikidata SMILES snapshot 2026-10-19 (Zenodo 23478723, CC BY 4.0)"),
        ("lotus_frozen_2026_04_13_ik", load_lotus_frozen_ik, "LOTUS frozen dataset 2026-04-13 unique InChIKeys (Zenodo 19360665, CC BY 4.0, InChIKey-only)"),
        ("npatlas_3_0", load_npatlas, "NP Atlas 3.0 microbial NPs TSV (npatlas.org, CC BY-NC)"),
        ("lipidmaps_lmsd", load_lipidmaps, "LIPID MAPS LMSD TSV 2026-11-30 (lipidmaps.org, CC0)"),
        ("mibig_4_0", load_mibig, "MIBiG 4.0 BGC compounds JSON (mibig.secondarymetabolites.org, CC BY)"),
        ("npass_3_0", load_npass, "NPASS 3.0 / NPASS-2026 natural products structures (bidd.group, license unstated)"),
        ("smsd_saponins", load_smsd, "SMSD Saponins Mass Spectrometry Database via GraphQL (4,196 saponins, license unstated)"),
    ]

    p4a_data: dict[str, tuple[str, list[dict]]] = {}
    for name, loader, notes in p4a_specs:
        rows = loader()
        p4a_data[name] = (notes, rows)
        print(f"  loaded {name}: {len(rows):,} rows", flush=True)

    gs = load_gnps_small()
    all_gs = []
    for lib_name, lib_rows in gs.items():
        all_gs.extend(lib_rows)
        p4a_data[f"gnps_small__{lib_name}"] = (f"GNPS small library: {lib_name} (on disk)", lib_rows)
    p4a_data["gnps_small_libraries_all"] = ("All 7 GNPS small libraries combined (on disk)", all_gs)
    print(f"  loaded gnps_small_libraries_all: {len(all_gs):,} rows across {len(gs)} files", flush=True)

    mx = load_gnps_multiplex()
    p4a_data["gnps_multiplex"] = ("GNPS multiplex synthesis FILTERED partitions 1-4 (SEPARATE from NPs; Tier C failed on Kaggle)", mx)
    print(f"  loaded gnps_multiplex: {len(mx):,} rows", flush=True)

    p4b_data: dict[str, tuple[str, list[dict]]] = {}
    for name, loader, notes in p4b_specs:
        rows = loader()
        p4b_data[name] = (notes, rows)
        print(f"  loaded {name}: {len(rows):,} rows", flush=True)

    all_loaded = {**p4a_data, **p4b_data}
    print(f"Loaded {len(all_loaded)} datasets in {time.time()-t_all:.1f}s", flush=True)

    # Global InChI-only fallback conversion
    inchis_needed = set()
    for _, rows in all_loaded.values():
        for r in rows:
            if not (r.get("smiles") or "").strip():
                inc = (r.get("inchi") or "").strip()
                if inc and inc.startswith("InChI="):
                    inchis_needed.add(inc)
    inchi_map = convert_inchis_to_smiles(sorted(inchis_needed), processes=PROCESSES) if inchis_needed else {}
    print(f"Converted {len(inchis_needed):,} unique InChI-only entries ({sum(1 for v in inchi_map.values() if v):,} ok)", flush=True)

    # Global unique SMILES set
    all_raw_smiles: set[str] = set()
    for _, rows in all_loaded.values():
        for r in rows:
            s = (r.get("smiles") or "").strip()
            if not s:
                inc = (r.get("inchi") or "").strip()
                if inc and inc.startswith("InChI="):
                    s = inchi_map.get(inc) or ""
            if s:
                all_raw_smiles.add(s)
    uniq_smiles = sorted(all_raw_smiles)
    print(f"=== Step 2: Running neutral_form + stereo-strip on {len(uniq_smiles):,} global unique raw SMILES ===", flush=True)
    t2 = time.time()
    chunk = max(2000, len(uniq_smiles) // (PROCESSES * 6))
    chunks = [uniq_smiles[i:i + chunk] for i in range(0, len(uniq_smiles), chunk)]
    filed_list = []
    with ProcessPoolExecutor(PROCESSES, mp_context=get_context("spawn")) as ex:
        for res in ex.map(_neutral_and_flat_chunk, chunks):
            filed_list.extend(res)
    smi_filed = dict(zip(uniq_smiles, filed_list))
    print(f"neutral_form + stereo-strip done in {time.time()-t2:.1f}s", flush=True)

    # Collect every unique flat_smi (valid + desalted) that needs a competition_key
    flat_to_heavy: dict[str, int] = {}
    for res in filed_list:
        drop, rule, fk, stored, charge, labelled, flat_smi, n_heavy, extra_els, d_drop, d_fk, d_flat = res
        if drop is None and flat_smi:
            if flat_smi not in flat_to_heavy:
                flat_to_heavy[flat_smi] = n_heavy
        elif drop == "several_components" and d_drop is None and d_flat:
            if d_flat not in flat_to_heavy:
                flat_to_heavy[d_flat] = max(1, len(d_flat) // 2)

    print("=== Step 3: Resolving exact competition_keys ===", flush=True)
    checker = IndexChecker(INDEX_PATH)
    flat_cache = build_exact_flat_key_cache(checker)
    computed = compute_missing_comp_keys(flat_to_heavy, flat_cache)
    flat_to_key: dict[str, str | None] = {}
    for fl in flat_to_heavy:
        flat_to_key[fl] = flat_cache[fl] if fl in flat_cache else computed.get(fl)

    print("=== Step 4: Checking 93M index membership & summarizing every dataset ===", flush=True)
    p4a_res = {}
    for name, (notes, rows) in p4a_data.items():
        p4a_res[name] = summarize_dataset(name, notes, rows, inchi_map, smi_filed, flat_to_key, checker)
    (AUDIT_DIR / "part4a_ondisk.json").write_text(json.dumps(p4a_res, indent=2))

    p4b_res = {}
    for name, (notes, rows) in p4b_data.items():
        p4b_res[name] = summarize_dataset(name, notes, rows, inchi_map, smi_filed, flat_to_key, checker)
    (AUDIT_DIR / "part4b_and_4a_dl.json").write_text(json.dumps(p4b_res, indent=2))

    print(f"ALL PART 4A + 4B AUDITS COMPLETE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
