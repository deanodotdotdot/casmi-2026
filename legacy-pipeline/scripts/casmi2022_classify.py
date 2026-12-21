"""Every CASMI 2022 molecule classified for the held-out read (results/benchmark/casmi2022/README.md): its metric key,
whether train, the cleaned table, the benchmark's exclude list, MassSpecGym (GLACIER's leakage rule: any split, by
metric key or InChIKey first block), COCONUT and PubChem hold it, its pool tier and would-be class (as
benchmark/merge_features_ab.would_be_of defines them: A when its pool row is in COCONUT or carries a biology link, B
when it has a PubChem CID and no such flag, 3 otherwise), and the contrastive ranker's role for it (training,
validation, benchmark, or not in the table: ranker/data.py's split of the cleaned table's keys).

  .venv/bin/python -I scripts/casmi2022_classify.py [--processes 8]

Writes results/benchmark/casmi2022/molecules.csv (one row per molecule) and classification.json (the counts).
"""
from __future__ import annotations

import os
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark import COMBINED, FROZEN, ROOT  # noqa: E402
from clean import casmi2022 as C  # noqa: E402

OUT = ROOT / "results" / "benchmark" / "casmi2022"
POOL = ROOT / "build" / "pool" / "pool.parquet"
TRAIN = ROOT / "build" / "clean" / "train.parquet"
LIBRARY_KEYS = ROOT / "build" / "ranker" / "library_keys.parquet"
MSG_LABELS = ROOT / "build" / "rankers" / "glacier" / "downloads" / "msg_all_extracted" / "data" / "msg_all" / "labels.tsv"
MEMBERSHIP = ("in_coconut", "in_library")
N_VAL = 3000  # ranker/train.py Config.n_val_molecules


def exact_mass(smiles: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.rdmolops import GetMolFrags
    mol = Chem.MolFromSmiles(smiles)
    frags = GetMolFrags(mol, asMols=True)
    return float(Descriptors.ExactMolWt(max(frags, key=lambda m: m.GetNumHeavyAtoms())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    from benchmark.merge_features_ab import keys_and_compositions_readonly
    from pool.windows import read_windows
    from ranker.data import exclude_keys, molecule_split
    key, _ = C.read_archive()
    rows = {}
    for r in key:
        d = rows.setdefault(r["inchikey"][:14], {"inchikey14": r["inchikey"][:14], "inchikeys": set(), "smiles": r["smiles"], "formula": r["formula"], "mass_key": r["mass"],
                                                 "collection": r["collection"], "priority": set(), "numbers": [], "files": set(), "adducts": set()})
        d["inchikeys"].add(r["inchikey"]); d["priority"].add(r["priority"]); d["numbers"].append(r["number"]); d["files"].add(r["file"]); d["adducts"].add(r["adduct"])
    stats = {}
    kc = keys_and_compositions_readonly([d["smiles"] for d in rows.values()], a.processes, stats)
    for d in rows.values():
        d["metric_key"], d["composition"] = kc[d["smiles"]]
        d["exact_mass"] = exact_mass(d["smiles"])
    keys = {d["metric_key"] for d in rows.values()}
    # the cleaned table and train
    lib = pq.read_table(COMBINED, columns=["molecule_key", "ingest_lib", "adduct", "instrument_class"]).filter(pc.is_in(pc.field("molecule_key"), pa_keys := __import__("pyarrow").array(sorted(keys)))).to_pandas()
    lib_of = {k: g for k, g in lib.groupby("molecule_key")}
    train_keys = set(pq.read_table(TRAIN, columns=["molecule_key"]).filter(pc.is_in(pc.field("molecule_key"), pa_keys)).column("molecule_key").to_pylist())
    exclude = exclude_keys(FROZEN / "exclude_keys.txt")
    alias = exclude_keys(FROZEN / "exclude_alias_keys.txt")
    # MassSpecGym, GLACIER's rule (rankers/glacier/leakage.py): any split, by metric key or InChIKey first block
    msg = pd.read_csv(MSG_LABELS, sep="\t", dtype=str, usecols=["smiles", "inchikey"])
    msg_kc = keys_and_compositions_readonly(sorted(set(msg["smiles"].dropna())), a.processes, msg_stats := {})
    msg_keys = {v[0] for v in msg_kc.values() if v[0]}
    msg_ik = set(msg["inchikey"].dropna().str[:14])
    # the ranker's split
    all_keys = pq.read_table(LIBRARY_KEYS, columns=["molecule_key"]).column("molecule_key").to_pylist()
    _, val = molecule_split(all_keys, exclude, N_VAL)
    val, all_keys = set(val), set(all_keys)
    # the pool rows at the molecules' masses
    f = pq.ParquetFile(POOL)
    flags = [n for n, t in zip(f.schema_arrow.names, f.schema_arrow.types) if str(t) == "bool"]
    masses = np.array(sorted(d["exact_mass"] for d in rows.values()))
    pool = read_windows(POOL, masses, 10.0, "AB", columns=("molecule_key", "exact_mass", "tier", "cid", *flags)).to_pandas()
    pool = pool[pool["molecule_key"].isin(keys | set(rows))].drop_duplicates("molecule_key").set_index("molecule_key")
    out = []
    for ik14, d in sorted(rows.items(), key=lambda kv: min(kv[1]["numbers"])):
        k = d["metric_key"]
        prow = pool.loc[k] if k in pool.index else (pool.loc[ik14] if ik14 in pool.index else None)
        linked = bool(prow[[c for c in flags if c not in MEMBERSHIP]].any()) if prow is not None else False
        in_pubchem = bool(prow is not None and pd.notna(prow["cid"]) and prow["cid"] > 0)
        would_be = "A" if prow is not None and (bool(prow["in_coconut"]) or linked) else ("B" if in_pubchem else "3")
        g = lib_of.get(k)
        in_table = k in all_keys
        role = "not_in_table" if not in_table else ("benchmark" if k in exclude else ("validation" if k in val else "training"))
        out.append({"numbers": ";".join(map(str, sorted(d["numbers"]))), "inchikey14": ik14, "inchikeys": ";".join(sorted(d["inchikeys"])), "metric_key": k,
                    "metric_key_equals_inchikey14": k == ik14, "composition": d["composition"], "smiles": d["smiles"], "formula": d["formula"], "exact_mass": round(d["exact_mass"], 5),
                    "collection": d["collection"], "priority": ";".join(sorted(d["priority"])), "key_adducts": ";".join(sorted(d["adducts"])), "key_runs": len(d["files"]),
                    "in_train": k in train_keys, "in_cleaned_table": in_table, "library_rows": 0 if g is None else int(len(g)),
                    "library_libs": "" if g is None else ";".join(sorted(set(g["ingest_lib"]))), "library_adducts": "" if g is None else ";".join(sorted(set(g["adduct"]))),
                    "library_instruments": "" if g is None else ";".join(sorted(set(g["instrument_class"]))),
                    "in_benchmark_exclude": k in exclude, "in_benchmark_alias": k in alias, "in_msg_key": k in msg_keys, "in_msg_inchikey14": ik14 in msg_ik,
                    "glacier_clean": not (k in msg_keys or ik14 in msg_ik), "in_pool": prow is not None, "pool_key": "" if prow is None else prow.name,
                    "pool_tier": "" if prow is None else prow["tier"], "pool_cid": "" if prow is None or pd.isna(prow["cid"]) else int(prow["cid"]),
                    "in_coconut": bool(prow is not None and prow["in_coconut"]), "in_library_flag": bool(prow is not None and prow["in_library"]), "biology_linked": linked,
                    "in_pubchem": in_pubchem, "would_be": would_be, "ranker_role": role,
                    "honest": (not in_table) and not (k in msg_keys or ik14 in msg_ik)})
    df = pd.DataFrame(out)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "molecules.csv", index=False)
    new = df[~df["in_cleaned_table"]]
    doc = {"molecules": int(len(df)), "key_rows": len(key), "metric_keys": int(df["metric_key"].nunique()), "metric_key_differs_from_inchikey14": int((~df["metric_key_equals_inchikey14"]).sum()),
           "keys_computed_not_cached": stats, "msg": {"smiles": int(msg["smiles"].nunique()), "metric_keys": len(msg_keys), "inchikey_blocks": len(msg_ik), **msg_stats},
           "in_train": int(df["in_train"].sum()), "in_cleaned_table": int(df["in_cleaned_table"].sum()), "not_in_cleaned_table": int(len(new)),
           "in_benchmark_exclude": int(df["in_benchmark_exclude"].sum()), "in_benchmark_alias": int(df["in_benchmark_alias"].sum()),
           "in_msg": int((df["in_msg_key"] | df["in_msg_inchikey14"]).sum()), "glacier_clean": int(df["glacier_clean"].sum()),
           "ranker_role": dict(Counter(df["ranker_role"])), "would_be": dict(Counter(df["would_be"])), "pool_tier": dict(Counter(df["pool_tier"])),
           "collection": dict(Counter(df["collection"])), "in_pool": int(df["in_pool"].sum()), "in_coconut": int(df["in_coconut"].sum()), "in_pubchem": int(df["in_pubchem"].sum()),
           "new_molecules": {"n": int(len(new)), "would_be": dict(Counter(new["would_be"])), "glacier_clean": int(new["glacier_clean"].sum()),
                             "would_be_of_glacier_clean": dict(Counter(new.loc[new["glacier_clean"], "would_be"])), "collection": dict(Counter(new["collection"])),
                             "in_msg": int((new["in_msg_key"] | new["in_msg_inchikey14"]).sum())},
           "in_table_molecules": {"n": int(df["in_cleaned_table"].sum()), "library_rows": {"min": int(df.loc[df["in_cleaned_table"], "library_rows"].min()) if df["in_cleaned_table"].any() else None,
                                                                                            "median": float(df.loc[df["in_cleaned_table"], "library_rows"].median()) if df["in_cleaned_table"].any() else None,
                                                                                            "max": int(df.loc[df["in_cleaned_table"], "library_rows"].max()) if df["in_cleaned_table"].any() else None},
                                  "would_be": dict(Counter(df.loc[df["in_cleaned_table"], "would_be"])), "ranker_role": dict(Counter(df.loc[df["in_cleaned_table"], "ranker_role"]))},
           "honest_for_everything": int(df["honest"].sum())}
    (OUT / "classification.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: doc[k] for k in ("molecules", "in_cleaned_table", "not_in_cleaned_table", "in_msg", "glacier_clean", "would_be", "ranker_role", "new_molecules", "honest_for_everything")}, indent=0))


if __name__ == "__main__":
    main()
