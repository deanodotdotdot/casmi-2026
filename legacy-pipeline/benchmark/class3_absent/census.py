"""Experiment 1, steps 1 to 3 (results/evaluation/class3-absent/exp1/README.md): the universe of library molecules absent
from PubChem and COCONUT, their structural-absence evidence, and the per-molecule classification.

  universe   library metric keys whose pool rows by that key are all library-only (cid -1, in_coconut False)
  evidence   each universe molecule's InChIKey first blocks (every library row's) against every pool row: a block that
             keys a PubChem or COCONUT row is a false absence by key mismatch; the pool snapshot's identity
  classes    sources (ingest_lib, source_id), multiplex-program product (metric key or block among the multiplex
             structures, benchmark/class3_absent/multiplex.py), enveda-180 (Enamine screening compounds), instruments,
             test adducts (all, unflagged, on timsTOF), exact mass in the test's range, formal charge, NP-likeness and SA
             (predict.scorers.poolprior.structure_features), chemistry classes by SMARTS (common.chemistry), the generic
             Murcko scaffold, label_flags, other database flags of the pool row, training exposure (benchmark tiers,
             exclude_keys.txt, exclude_alias_keys.txt, the contrastive ranker's split, competition-train provenance)

Tier-1 molecules of the final slice (benchmark/frozen/final_slice_t1.txt) are counted and dropped before any property is
computed (the slice is never read). Writes build/class3_absent/census.parquet (one row per universe molecule),
build/class3_absent/library_keys.parquet (every library metric key with its representative SMILES, for the novelty
diagnostics) and results/evaluation/class3-absent/exp1/census.json.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec .venv/bin/python -I benchmark/class3_absent/census.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark.class3_absent.common import (BUILD, EXP1, LIBRARY, MASS_HI, MASS_LO, POOL, ROOT, STRUCTURE_FLAGS, TEST_ADDUCTS,  # noqa: E402
                                            chemistry, destereo_mol, generic_scaffold, git_commit, log, sha256_file, write_json)

LIB_COLUMNS = ["ingest_lib", "normalized_smiles", "inchikey", "inchikey14", "molecule_key", "observation_key", "source_id", "label_flags", "instrument_class",
               "adduct", "ionization_mode", "precursor_mz"]
POOL_COLUMNS = ["molecule_key", "smiles", "exact_mass", "tier", "cid", "in_coconut", "in_library", "in_pubchemlite", "in_chebi", "in_norman", "hmdb",
                "lipidmaps", "kegg", "drugbank"]
OTHER_DB = ["in_pubchemlite", "in_chebi", "in_norman", "hmdb", "lipidmaps", "kegg", "drugbank"]
N_VAL_RANKER = 3000  # ranker.train.Config.n_val_molecules (E2's preset, the final30 checkpoint's: results/ranker/README.md)


def pool_identity() -> dict:
    f = pq.ParquetFile(POOL)
    max_cid = max(f.metadata.row_group(i).column(f.schema_arrow.get_field_index("cid")).statistics.max for i in range(f.num_row_groups))
    st = POOL.stat()
    return {"path": str(POOL), "bytes": st.st_size, "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(st.st_mtime)), "rows": f.metadata.num_rows,
            "row_groups": f.num_row_groups, "max_cid": int(max_cid), "sha256": sha256_file(POOL)}


def pool_rows(keys: set) -> pd.DataFrame:
    """Every pool row whose molecule_key is in `keys`, streamed by row group (the needed columns only)."""
    f = pq.ParquetFile(POOL)
    want = pa.array(sorted(keys), pa.large_string())
    parts = []
    for i in range(f.num_row_groups):
        g = f.read_row_group(i, columns=POOL_COLUMNS)
        m = pc.is_in(g.column("molecule_key"), value_set=want)
        if pc.any(m).as_py():
            parts.append(g.filter(m))
    return pa.concat_tables(parts).to_pandas()


def structure_row(item: tuple[str, str]) -> dict:
    """RDKit properties of one universe molecule's representative SMILES (worker processes)."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from predict.scorers.poolprior import structure_features
    key, smiles = item
    out = {"molecule_key": key, "parsed": False, "formal_charge": None, "exact_mass_rdkit": None, "formula": None, "np_score": np.nan, "sa_score": np.nan,
           "smarts": "[]", "chem_class": None, "scaffold": None, "heavy_atoms": None}
    mol = destereo_mol(smiles)
    if mol is None:
        return out
    sf = structure_features(smiles)
    hit, primary = chemistry(mol)
    out.update(parsed=True, formal_charge=int(Chem.GetFormalCharge(mol)), exact_mass_rdkit=float(rdMolDescriptors.CalcExactMolWt(mol)),
               formula=rdMolDescriptors.CalcMolFormula(mol), np_score=float(sf[0]), sa_score=float(sf[1]), smarts=json.dumps(hit), chem_class=primary,
               scaffold=generic_scaffold(mol), heavy_atoms=int(mol.GetNumHeavyAtoms()))
    return out


def ranker_split(keys) -> dict:
    """{key: "val" or "train"} for the non-excluded library keys by ranker.data.molecule_split (the final checkpoint's
    split, n_val 3000); excluded keys are absent."""
    from ranker.data import exclude_keys, molecule_split
    ex = exclude_keys(ROOT / "benchmark" / "frozen" / "exclude_keys.txt")
    train, val = molecule_split(list(keys), ex, N_VAL_RANKER)
    return {**{k: "train" for k in train}, **{k: "val" for k in val}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    t0 = time.time()
    BUILD.mkdir(parents=True, exist_ok=True)
    lib = pq.read_table(LIBRARY, columns=LIB_COLUMNS).to_pandas()
    log(f"library {len(lib):,} rows, {lib['molecule_key'].nunique():,} metric keys")
    blocks_of = lib.groupby("molecule_key")["inchikey14"].agg(lambda s: sorted(set(s.dropna()))).to_dict()
    keys = set(lib["molecule_key"].dropna())
    allblocks = {b for v in blocks_of.values() for b in v}
    pr = pool_rows(keys | allblocks)
    log(f"pool rows keyed by a library key or block: {len(pr):,} ({time.time() - t0:.0f} s)")
    pr["db"] = (pr["cid"] != -1) | pr["in_coconut"]
    by_key = pr.groupby("molecule_key")
    db_keys = set(pr.loc[pr["db"], "molecule_key"])
    pool_key_set = set(pr["molecule_key"])
    n_rows_key = by_key.size().to_dict()

    # 1. the universe (the manager's definition) and 2. the block evidence
    no_pool_row = sorted(k for k in keys if k not in pool_key_set)
    universe = sorted(k for k in keys if k in pool_key_set and k not in db_keys)
    block_db = {k: sorted(b for b in blocks_of.get(k, []) if b != k and b in db_keys) for k in universe}
    lib_only_row = pr[~pr["db"]].drop_duplicates("molecule_key").set_index("molecule_key")
    u = pd.DataFrame({"molecule_key": universe})
    u["blocks"] = [json.dumps(blocks_of.get(k, [])) for k in universe]
    u["pool_rows_by_key"] = [int(n_rows_key.get(k, 0)) for k in universe]
    u["block_db_hits"] = [json.dumps(block_db[k]) for k in universe]
    u["absent_by_block"] = [not block_db[k] for k in universe]
    u["smiles"] = u["molecule_key"].map(lib_only_row["smiles"])
    u["exact_mass"] = u["molecule_key"].map(lib_only_row["exact_mass"])
    u["pool_tier"] = u["molecule_key"].map(lib_only_row["tier"])
    u["pool_in_library"] = u["molecule_key"].map(lib_only_row["in_library"]).astype(bool)
    for c in OTHER_DB:
        u[f"pool_{c}"] = u["molecule_key"].map(lib_only_row[c]).fillna(False).astype(bool)
    u["other_db_flags"] = [json.dumps([c for c in OTHER_DB if r[f"pool_{c}"]]) for _, r in u.iterrows()]
    log(f"universe {len(u):,} (by metric key); absent by block too {int(u['absent_by_block'].sum()):,}; library keys without a pool row {len(no_pool_row):,}")

    # final-slice molecules are counted and dropped before any property is read
    from benchmark.conditions import molecule_keys
    from rankers.realistic import final_slice_ids
    t1 = json.loads((ROOT / "benchmark" / "frozen" / "tier1.json").read_text())["molecules"]
    t1_key_ids: dict[str, list[str]] = {}
    for mid, m in t1.items():
        t1_key_ids.setdefault(m["molecule_key"], []).append(mid)
    fs = final_slice_ids()
    in_final = {k for k, ids in t1_key_ids.items() if any(i in fs for i in ids)}
    n_final = int(u["molecule_key"].isin(in_final).sum())
    u = u[~u["molecule_key"].isin(in_final)].reset_index(drop=True)
    log(f"dropped {n_final} universe molecules of the final slice (never read)")

    # 3. per-molecule classification: the library rows of the universe
    ul = lib[lib["molecule_key"].isin(set(u["molecule_key"]))].copy()
    ul["flags"] = ul["label_flags"].fillna("")
    ul["test_adduct"] = ul["adduct"].isin(TEST_ADDUCTS)
    ul["unflagged"] = ul["flags"] == ""
    ul["tims"] = ul["instrument_class"] == "timsTOF"
    ul["train_row"] = ul["source_id"].fillna("").str.startswith("train:")
    g = ul.groupby("molecule_key")
    agg = pd.DataFrame({
        "n_spectra": g.size(),
        "ingest_libs": g["ingest_lib"].agg(lambda s: json.dumps(dict(Counter(s).most_common()))),
        "primary_lib": g["ingest_lib"].agg(lambda s: Counter(s).most_common(1)[0][0]),
        "sub_libraries": g.apply(lambda d: json.dumps(sorted({lb for lb in d["ingest_lib"] if ":" in lb} |
                                                             {sid.split(":")[0] for sid, tr in zip(d["source_id"].fillna(""), d["train_row"]) if not tr and sid.startswith("CCMSLIB")})),
                                 include_groups=False),
        "enveda180": g["ingest_lib"].agg(lambda s: bool((s == "enveda-180").any())),
        "enveda180_only": g["ingest_lib"].agg(lambda s: bool((s == "enveda-180").all())),
        "instruments": g["instrument_class"].agg(lambda s: json.dumps(dict(Counter(s).most_common()))),
        "n_tims": g["tims"].sum(),
        "adducts": g["adduct"].agg(lambda s: json.dumps(dict(Counter(s).most_common()))),
        "n_test_adduct": g["test_adduct"].sum(),
        "n_test_adduct_unflagged": g.apply(lambda d: int((d["test_adduct"] & d["unflagged"]).sum()), include_groups=False),
        "n_tims_test_adduct_unflagged": g.apply(lambda d: int((d["test_adduct"] & d["unflagged"] & d["tims"]).sum()), include_groups=False),
        "label_flags": g["flags"].agg(lambda s: json.dumps(sorted({f for x in s for f in x.split(",") if f}))),
        "structure_flagged": g["flags"].agg(lambda s: bool(any(f in STRUCTURE_FLAGS for x in s for f in x.split(",")))),
        "n_train_rows": g["train_row"].sum(),
        "polarities": g["ionization_mode"].agg(lambda s: json.dumps(sorted(set(s.dropna())))),
        "inchikeys": g["inchikey"].agg(lambda s: json.dumps(sorted(set(s.dropna())))),
        "representative_smiles_lib": g["normalized_smiles"].first(),
    }).reset_index()
    u = u.merge(agg, on="molecule_key", how="left")
    u["smiles"] = u["smiles"].fillna(u["representative_smiles_lib"])
    log(f"library aggregates ({time.time() - t0:.0f} s)")

    with get_context("spawn").Pool(args.processes) as pool:
        st = pd.DataFrame(pool.map(structure_row, list(zip(u["molecule_key"], u["smiles"])), chunksize=50))
    u = u.merge(st, on="molecule_key", how="left")
    u["exact_mass"] = u["exact_mass"].fillna(u["exact_mass_rdkit"])
    u["in_range"] = (u["exact_mass"] >= MASS_LO) & (u["exact_mass"] <= MASS_HI)
    log(f"structures ({time.time() - t0:.0f} s)")

    # multiplex membership
    mx = pd.read_parquet(BUILD / "multiplex_structures.parquet", columns=["metric_key", "block"])
    mx_keys = set(mx["metric_key"].dropna()) | set(mx["block"].dropna())
    u["multiplex"] = [k in mx_keys or any(b in mx_keys for b in json.loads(bl)) for k, bl in zip(u["molecule_key"], u["blocks"])]
    u["multiplex_by_metric_key"] = u["molecule_key"].isin(set(mx["metric_key"].dropna()))

    # exposure
    t2keys = molecule_keys(2)
    ex = set((ROOT / "benchmark" / "frozen" / "exclude_keys.txt").read_text().split())
    exa = set((ROOT / "benchmark" / "frozen" / "exclude_alias_keys.txt").read_text().split())
    split = ranker_split(keys)
    u["tier1_ids"] = [json.dumps(t1_key_ids.get(k, [])) for k in u["molecule_key"]]
    u["in_tier1"] = u["molecule_key"].isin(set(t1_key_ids))
    u["in_tier2"] = u["molecule_key"].isin(t2keys)
    u["in_exclude_keys"] = u["molecule_key"].isin(ex)
    u["in_exclude_alias_keys"] = u["molecule_key"].isin(exa) | u["blocks"].map(lambda bl: any(b in exa for b in json.loads(bl)))
    u["ranker_split"] = u["molecule_key"].map(split).fillna("excluded")
    u["in_competition_train"] = u["n_train_rows"] > 0
    u["massspecgym"] = "not determined"
    u = u.drop(columns=["representative_smiles_lib"])
    u.to_parquet(BUILD / "census.parquet", index=False)

    # every library metric key's representative SMILES (the pool's row of that key, else the first library row's)
    rep = pr.drop_duplicates("molecule_key").set_index("molecule_key")["smiles"]
    lk = pd.DataFrame({"molecule_key": sorted(keys)})
    first = lib.drop_duplicates("molecule_key").set_index("molecule_key")["normalized_smiles"]
    lk["smiles"] = lk["molecule_key"].map(rep).fillna(lk["molecule_key"].map(first))
    lk["blocks"] = [json.dumps(blocks_of.get(k, [])) for k in lk["molecule_key"]]
    lk.to_parquet(BUILD / "library_keys.parquet", index=False)

    # the record
    def counts(s: pd.Series) -> dict:
        return {str(k): int(v) for k, v in s.value_counts(dropna=False).items()}

    def lib_counts(col: str) -> dict:
        c = Counter()
        for v in u[col]:
            c.update(json.loads(v).keys() if isinstance(json.loads(v), dict) else json.loads(v))
        return dict(c.most_common())

    ok = u["absent_by_block"]
    doc = {"git_commit": git_commit(), "pool": pool_identity(), "library": {"path": str(LIBRARY), "rows": int(len(lib)), "metric_keys": len(keys),
                                                                             "sha256": sha256_file(LIBRARY)},
           "universe": {"definition": "library metric keys whose pool rows by that key are all library-only (cid -1, in_coconut False)",
                        "by_metric_key": len(universe), "library_keys_without_pool_row": len(no_pool_row),
                        "final_slice_dropped_before_reading": n_final, "after_final_slice": int(len(u)),
                        "absent_by_block_too": int(ok.sum()), "false_absence_by_block": int((~ok).sum()),
                        "pool_rows_per_key": counts(u["pool_rows_by_key"]), "other_db_flags_of_the_pool_row": lib_counts("other_db_flags")},
           "by_primary_lib": counts(u["primary_lib"]), "molecules_with_spectra_from": lib_counts("ingest_libs"),
           "sub_libraries": lib_counts("sub_libraries"),
           "multiplex": {"product": int(u["multiplex"].sum()), "by_metric_key": int(u["multiplex_by_metric_key"].sum()),
                         "by_primary_lib": {k: int(v) for k, v in u.loc[u["multiplex"], "primary_lib"].value_counts().items()}},
           "enveda180": {"any_spectrum": int(u["enveda180"].sum()), "only": int(u["enveda180_only"].sum()), "and_multiplex": int((u["enveda180"] & u["multiplex"]).sum())},
           "instruments": lib_counts("instruments"), "with_timsTOF": int((u["n_tims"] > 0).sum()),
           "test_adducts": {"any": int((u["n_test_adduct"] > 0).sum()), "unflagged": int((u["n_test_adduct_unflagged"] > 0).sum()),
                            "timsTOF_unflagged": int((u["n_tims_test_adduct_unflagged"] > 0).sum())},
           "adducts": lib_counts("adducts"),
           "mass": {"in_range": int(u["in_range"].sum()), "below": int((u["exact_mass"] < MASS_LO).sum()), "above": int((u["exact_mass"] > MASS_HI).sum()),
                    "median": round(float(u["exact_mass"].median()), 2)},
           "charge": counts(u["formal_charge"]), "parsed": int(u["parsed"].sum()),
           "np_score": {"positive": int((u["np_score"] > 0).sum()), "median": round(float(u["np_score"].median()), 3)},
           "chem_class": counts(u["chem_class"]), "smarts": lib_counts("smarts"),
           "label_flags": lib_counts("label_flags"), "structure_flagged": int(u["structure_flagged"].sum()),
           "exposure": {"in_tier1": int(u["in_tier1"].sum()), "in_tier2": int(u["in_tier2"].sum()), "in_exclude_keys": int(u["in_exclude_keys"].sum()),
                        "in_exclude_alias_keys": int(u["in_exclude_alias_keys"].sum()), "ranker_split": counts(u["ranker_split"]),
                        "in_competition_train": int(u["in_competition_train"].sum()),
                        "ranker_split_note": f"ranker.data.molecule_split over the library's keys, exclude_keys.txt removed, n_val {N_VAL_RANKER} (E2's preset); "
                                             "the checkpoint's own split was not re-read from it",
                        "massspecgym": "not determined (no MassSpecGym molecule list among the inputs)"},
           "seconds": round(time.time() - t0, 1)}
    write_json(EXP1 / "census.json", doc, overwrite=True)
    log(f"wrote census.parquet ({len(u):,} molecules) and census.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
