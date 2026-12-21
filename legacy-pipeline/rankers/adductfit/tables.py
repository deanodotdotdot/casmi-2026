"""adductfit's tables for stage 2 (results/rankers/adductfit/README.md): the shipped likelihood table and the feature
blocks on the baseline bundle's candidate tables.

  params   fit the likelihood table on every tier-2 class-2 molecule (build/merge/rerank_t2.parquet, S4's first 100:
           stage 1's population) and write predict/scorers/adductfit_params.json, the table the scorer serves with.
  blocks   score every row of the bundle's five candidate tables (tier 2 ordinary and resampled, the training rows;
           tier 1's dev ordinary, kept and resampled) with predict/scorers/adductfit.py, exactly as the lab's `score`
           producer calls a scorer (per condition and molecule: the molecule's cleaned query rows, its keys and SMILES),
           written as features/v1 blocks bound to their candidate file (lab.candidates_sha256). For tier 2 it also
           writes the out-of-fold blocks the champion's fit reads on outer test rows: the bundle's frag2 OOF columns
           joined with adductfit's columns scored with a likelihood table fitted on the source fold's training molecules
           (the frag2 OOF provenance's folds), with a provenance record in the same format.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/adductfit/tables.py params
  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/adductfit/tables.py blocks
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.adductfit.refit import BLOCKS, BUNDLE  # noqa: E402
from rankers.common import BUILD, ROOT, candidate_table, dump, git_commit, input_path, key_smiles, log, raw_rows  # noqa: E402

KEY = ["condition", "molecule_id", "candidate_key"]
TABLES = {"t2_ordinary": ("candidates_t2_ordinary", "queries_t2"), "t2_resampled": ("candidates_t2_resampled", "queries_t2"),
          "t1_ordinary": ("candidates_ordinary", "queries_t1"), "t1_kept": ("candidates_kept", "queries_t1"),
          "t1_resampled": ("candidates_resampled", "queries_t1")}


def _stage1_inputs():
    """Stage 1's tier-2 class-2 rows (S4's first 100), flags per key and adducts per molecule."""
    import predict.scorers.adductfit as A
    from rankers.adductfit.stage1 import structures_table
    df = candidate_table(2, columns=["condition", "molecule_id", "candidate_key", "position", "composition", "is_answer"])
    df = df[df["condition"] == "class2"].sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    smiles = key_smiles()
    df["smiles"] = df["candidate_key"].map(smiles)
    structs = structures_table(df["smiles"].unique().tolist(), len(os.sched_getaffinity(0)))
    rows = raw_rows(2)
    adducts_of = {m: A.observed_adducts(rows.get(m)) for m in df["molecule_id"].unique()}
    flags_of = {k: A.flags(structs[s]) for k, s in zip(df["candidate_key"], df["smiles"])}
    return df, flags_of, adducts_of


def params() -> None:
    from rankers.adductfit.likelihood import fit
    df, flags_of, adducts_of = _stage1_inputs()
    t = fit(df, flags_of, adducts_of)
    t["fitted_on"] = ("every tier-2 class-2 molecule with an answer and a same-formula rival among S4's first 100 "
                      "(build/merge/rerank_t2.parquet; rankers/adductfit/tables.py params)")
    t["git_commit"] = git_commit()
    full = json.loads((BUILD / "adductfit" / "llr_full.json").read_text())
    same = all(full["adducts"][a][k] == t["adducts"][a][k] for a in t["adducts"] for k in ("present", "absent"))
    log(f"params: {t['molecules']} molecules; identical to stage 1's in-sample table: {same}")
    path = ROOT / "predict" / "scorers" / "adductfit_params.json"
    path.write_text(json.dumps(t, indent=1) + "\n")
    log(f"wrote {path}")


def pool_smiles(keys) -> dict:
    """candidate key -> SMILES from the pool (the bundle's `structures` input), for these keys."""
    import pyarrow.parquet as pq
    t = pq.read_table(input_path("build/pool/pool.parquet"), columns=["molecule_key", "smiles"],
                      filters=[("molecule_key", "in", sorted(set(keys)))]).to_pandas().drop_duplicates("molecule_key")
    out = dict(zip(t["molecule_key"].astype(str), t["smiles"]))
    missing = set(keys) - set(out)
    if missing:
        raise ValueError(f"{len(missing)} keys without SMILES, e.g. {sorted(missing)[:3]}")
    return out


def score_rows(cand: pd.DataFrame, queries: pd.DataFrame, smiles: dict, structs: dict, table_of) -> pd.DataFrame:
    """The adductfit columns of every row of `cand`, per (condition, molecule) as the lab's score producer batches them
    (rows sorted by condition, molecule and position); table_of(molecule_id) -> the likelihood table."""
    import predict.scorers.adductfit as A
    cand = cand.sort_values(["condition", "molecule_id", "position"], kind="stable").reset_index(drop=True)
    rows = {m: g for m, g in queries.groupby("molecule_id", sort=False)}
    X = np.full((len(cand), len(A.COLUMNS)), np.nan, np.float32)
    sm = cand["candidate_key"].map(smiles).to_numpy()
    for (cond, mid), idx in cand.groupby(["condition", "molecule_id"], sort=False).indices.items():
        if mid not in rows:
            raise ValueError(f"no query rows for {mid}")
        v = A.molecule_features([structs[s] for s in sm[idx]], A.observed_adducts(rows[mid]), table_of(mid))
        if np.isinf(v).any():
            raise ValueError("infinite adductfit values")
        X[idx] = v.astype(np.float32)
    out = cand[KEY].copy()
    for i, c in enumerate(A.COLUMNS):
        out[c] = X[:, i]
    return out


def write_block(df: pd.DataFrame, path: Path, candidates: Path, extra_meta: dict | None = None) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from labtools.artifacts import file_hash
    tab = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(tab.schema.metadata or {})
    meta[b"lab.candidates_sha256"] = file_hash(candidates).encode()
    for k, v in (extra_meta or {}).items():
        meta[k.encode()] = v.encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    pq.write_table(tab.replace_schema_metadata(meta), tmp)
    os.replace(tmp, path)
    return file_hash(path)


def blocks() -> None:
    import predict.scorers.adductfit as A
    from labtools.artifacts import file_hash
    from rankers.adductfit.likelihood import fit
    from rankers.adductfit.stage1 import structures_table
    t0 = time.time()
    shipped = A.load_table(A.PARAMS)
    if shipped is None:
        raise SystemExit("predict/scorers/adductfit_params.json is missing: run `params` first")
    record = {"git_commit": git_commit(), "params_sha256": file_hash(A.PARAMS), "bundle": str(BUNDLE), "tables": {}}
    # the source folds of the frag2 OOF blocks; adductfit's fold tables are fitted on each fold's training molecules
    prov = json.loads((BUNDLE / "features_t2_frag2_oof_ordinary/provenance.json").read_text())
    s1, flags_of, adducts_of = _stage1_inputs()
    fold_tables, fold_of = {}, {}
    for f in prov["folds"]:
        k = f["fold"]
        fold_tables[k] = fit(s1, flags_of, adducts_of, molecules=f["training_molecule_ids"])
        stage1 = json.loads((BUILD / "adductfit" / f"llr_fold{k}.json").read_text())
        same = all(stage1["adducts"][a][x] == fold_tables[k]["adducts"][a][x] for a in A.ADDUCTS for x in ("present", "absent"))
        dump({**fold_tables[k], "fitted_on": f"tier 2 class 2, the training molecules of the frag2 OOF provenance's fold {k}",
              "identical_to_stage1_fold_table": same}, BLOCKS / f"llr_source_fold{k}.json")
        record.setdefault("source_folds", {})[k] = {"training": len(f["training_molecule_ids"]), "scoring": len(f["scoring_molecule_ids"]),
                                                    "identical_to_stage1_fold_table": same}
        for m in f["scoring_molecule_ids"]:
            fold_of[m] = k
    for name, (cand_dir, q_dir) in TABLES.items():
        t = time.time()
        cpath = BUNDLE / cand_dir / "candidates.parquet"
        cand = pd.read_parquet(cpath, columns=KEY + ["position"])
        for c in KEY:
            cand[c] = cand[c].astype(str)
        if name.startswith("t1_"):
            from rankers.realistic import final_slice_ids
            if set(cand["molecule_id"]) & final_slice_ids():
                raise SystemExit(f"{name}: the bundle's tier-1 table holds final-slice molecules")
        queries = pd.read_parquet(BUNDLE / q_dir / "queries.parquet", filters=[("molecule_id", "in", sorted(set(cand["molecule_id"])))])
        queries["molecule_id"] = queries["molecule_id"].astype(str)
        smiles = pool_smiles(cand["candidate_key"].unique())
        structs = structures_table(sorted(set(smiles.values())), len(os.sched_getaffinity(0)))
        full = score_rows(cand, queries, smiles, structs, lambda m: shipped)
        sha = write_block(full, BLOCKS / f"features_{name}.parquet", cpath)
        rec = {"candidates": str(cpath), "rows": len(full), "molecules": int(full["molecule_id"].nunique()), "sha256": sha,
               "seconds": round(time.time() - t, 1), "nan_share_cap_min": round(float(full["adductfit_cap_min"].isna().mean()), 4)}
        if name.startswith("t2_"):
            variant = name.split("_", 1)[1]
            missing = set(cand["molecule_id"]) - set(fold_of)
            if missing:
                raise SystemExit(f"{len(missing)} tier-2 molecules outside the OOF source folds")
            oof = score_rows(cand, queries, smiles, structs, lambda m: fold_tables[fold_of[m]])
            frag2 = pd.read_parquet(BUNDLE / f"features_t2_frag2_oof_{variant}/features.parquet")
            for c in KEY:
                frag2[c] = frag2[c].astype(str)
            joined = frag2.merge(oof, on=KEY, how="outer", validate="one_to_one", indicator=True)
            if (joined["_merge"] != "both").any():
                raise SystemExit("the frag2 OOF block and the candidate table hold different rows")
            joined = joined.drop(columns="_merge")
            opath = BLOCKS / f"oof_t2_{variant}.parquet"
            osha = write_block(joined, opath, cpath, {"lab.import_provenance": json.dumps(
                {"format": "legacy-oof-features/v1", "trust": "frag2 columns imported from the bundle; adductfit columns computed here"})})
            p = json.loads((BUNDLE / f"features_t2_frag2_oof_{variant}/provenance.json").read_text())
            if p["candidates_sha256"] != file_hash(cpath):
                raise SystemExit("frag2 OOF provenance names other candidates")
            p["features_sha256"] = osha
            p["adductfit"] = {"columns": list(A.COLUMNS), "fitted_columns": [c for c in A.COLUMNS if "_llr" in c],
                              "tables": {str(k): file_hash(BLOCKS / f"llr_source_fold{k}.json") for k in fold_tables},
                              "note": "adductfit's out-of-fold columns use a likelihood table fitted on the fold's training molecules "
                                      "(rankers/adductfit/likelihood.py on build/merge/rerank_t2.parquet class 2)"}
            (BLOCKS / f"oof_t2_{variant}_provenance.json").write_text(json.dumps(p, indent=1) + "\n")
            diff = [c for c in A.COLUMNS if not np.array_equal(full[c].to_numpy(), oof[c].to_numpy(), equal_nan=True)]
            rec["oof"] = {"sha256": osha, "columns_differing_from_full": diff}
        record["tables"][name] = rec
        log(f"{name}: {rec}")
    record["seconds"] = round(time.time() - t0, 1)
    dump(record, BLOCKS / "blocks.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("params", "blocks"))
    a = ap.parse_args()
    {"params": params, "blocks": blocks}[a.what]()


if __name__ == "__main__":
    main()
