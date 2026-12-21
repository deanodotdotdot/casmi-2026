"""fragbde's stage-2 feature blocks (results/rankers/fragbde/PREREGISTRATION_STAGE2.md) on the baseline bundle's five
candidate tables. Adapted from en-adduct's rankers/adductfit/tables.py (commit 5d9d3eb, worktree
/home/dean/mass-spec-en-adduct; copied, not imported): the same tables, row order, block format and OOF join.

  blocks   score every row of the bundle's five candidate tables (tier 2 ordinary and resampled, the training rows;
           tier 1's dev ordinary, kept and resampled) with predict/scorers/fragbde.py's served columns, per condition and
           molecule as the lab's `score` producer batches a scorer (the molecule's cleaned query rows, its keys and
           SMILES; computed in the SMILES' sorted order exactly as FragbdeScorer.score does), with the served fitted table
           (fragbde_params.json "fitted", every tier-2 molecule), as features/v1 blocks bound to their candidate file
           (lab.candidates_sha256). For tier 2 it also writes the out-of-fold blocks the champion's fit reads on outer test
           rows: the bundle's frag2 OOF columns joined with fragbde's columns scored with the table fitted without the
           molecule's source fold (results/rankers/fragbde/fitted_energies.json; the frag2 OOF provenance's folds, whose
           training molecules are checked to be the complements of those folds).

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec OMP_NUM_THREADS=12 /home/dean/mass-spec/.venv/bin/python -I rankers/fragbde/tables.py blocks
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

BUNDLE = Path("/home/dean/mass-spec/build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df")
ROOT = Path(__file__).resolve().parent.parent.parent
BLOCKS = ROOT / "build" / "rankers" / "fragbde" / "blocks"
FITTED = ROOT / "results" / "rankers" / "fragbde" / "fitted_energies.json"
KEY = ["condition", "molecule_id", "candidate_key"]
TABLES = {"t2_ordinary": ("candidates_t2_ordinary", "queries_t2"), "t2_resampled": ("candidates_t2_resampled", "queries_t2"),
          "t1_ordinary": ("candidates_ordinary", "queries_t1"), "t1_kept": ("candidates_kept", "queries_t1"),
          "t1_resampled": ("candidates_resampled", "queries_t1")}


# ------------------------------------------------------------------------------------------------------------- scoring

_ENERGIES: dict = {}
_CACHE: dict = {}


def _init(energies: dict) -> None:
    _ENERGIES.clear()
    _ENERGIES.update(energies)


def features_for(smiles: list, spectra: list, table_id: str) -> np.ndarray:
    """(len(smiles), len(COLUMNS)) as FragbdeScorer.score computes them (the SMILES' sorted order, put back), with the
    energy table `table_id` of _ENERGIES."""
    import predict.scorers.fragbde as B
    B.ENERGY_OVERRIDE = _ENERGIES[table_id]
    o = np.argsort(np.array(smiles, dtype=object).astype(str), kind="stable")
    structs = []
    for i in o:
        k = (table_id, smiles[i])
        if k not in _CACHE:
            if len(_CACHE) > 300000:
                _CACHE.clear()
            _CACHE[k] = B.structure(smiles[i])
        structs.append(_CACHE[k])
    keep = [B.ALL_COLUMNS.index(c) for c in B.COLUMNS]
    X = B.molecule_features(structs, spectra)[:, keep]
    res = np.empty_like(X)
    res[o] = X
    return res


def work(job):
    """One molecule: its lists (per condition: row indices and SMILES) scored with one energy table."""
    import predict.scorers.frag2 as F2
    mid, lists, rows, table_id = job
    spectra = F2.spectra_of(rows)
    out = []
    for idx, smiles in lists:
        X = features_for(smiles, spectra, table_id)
        if np.isinf(X).any():
            raise ValueError(f"infinite fragbde values for {mid}")
        out.append((idx, X))
    return out


def score_rows(cand: pd.DataFrame, queries: pd.DataFrame, smiles: dict, table_of, energies: dict, processes: int) -> pd.DataFrame:
    """fragbde's columns for every row of `cand` (sorted by condition, molecule and position, as the lab's score producer
    batches them); table_of(molecule_id) names the energy table."""
    from multiprocessing import get_context
    import predict.scorers.fragbde as B
    cand = cand.sort_values(["condition", "molecule_id", "position"], kind="stable").reset_index(drop=True)
    rows = {m: g.reset_index(drop=True) for m, g in queries.groupby("molecule_id", sort=False)}
    sm = cand["candidate_key"].map(smiles).to_numpy()
    per_mol: dict = {}
    for (cond, mid), idx in cand.groupby(["condition", "molecule_id"], sort=False).indices.items():
        if mid not in rows:
            raise ValueError(f"no query rows for {mid}")
        per_mol.setdefault(mid, []).append((idx, list(sm[idx])))
    jobs = [(mid, lists, rows[mid], table_of(mid)) for mid, lists in sorted(per_mol.items())]
    X = np.full((len(cand), len(B.COLUMNS)), np.nan, np.float32)
    with get_context("spawn").Pool(processes, initializer=_init, initargs=(energies,)) as pool:
        for res in pool.imap(work, jobs, chunksize=2):
            for idx, v in res:
                X[idx] = v.astype(np.float32)
    out = cand[KEY].copy()
    for i, c in enumerate(B.COLUMNS):
        out[c] = X[:, i]
    return out


# ------------------------------------------------------------------------------------------------------------- writing

def pool_smiles(keys) -> dict:
    """candidate key -> SMILES from the pool (the bundle's `structures` input), for these keys."""
    import pyarrow.parquet as pq
    from labtools.paths import input_path
    t = pq.read_table(input_path("build/pool/pool.parquet"), columns=["molecule_key", "smiles"],
                      filters=[("molecule_key", "in", sorted(set(keys)))]).to_pandas().drop_duplicates("molecule_key")
    out = dict(zip(t["molecule_key"].astype(str), t["smiles"]))
    missing = set(keys) - set(out)
    if missing:
        raise ValueError(f"{len(missing)} keys without SMILES, e.g. {sorted(missing)[:3]}")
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


def blocks(processes: int) -> None:
    import predict.scorers.fragbde as B
    from labtools.artifacts import file_hash
    from rankers.common import dump, git_commit, log
    from rankers.fragbde.fit import fold_map
    t0 = time.time()
    if B.FITTED is None:
        raise SystemExit("predict/scorers/fragbde_params.json has no fitted table: run rankers/fragbde/fit.py --serve first")
    fitted = json.loads(FITTED.read_text())
    energies = {"full": B.FITTED, **{f"fold{k}": v for k, v in fitted["folds"].items()}}
    record = {"git_commit": git_commit(), "params_sha256": file_hash(B.PARAMS_FILE), "fitted_energies_sha256": file_hash(FITTED),
              "bundle": str(BUNDLE), "scorer_version": B.SCORER.version, "columns": list(B.COLUMNS), "processes": processes, "tables": {}}
    # the source folds of the frag2 OOF blocks must be stage 1's folds: each fold's training molecules are the other folds'
    prov = json.loads((BUNDLE / "features_t2_frag2_oof_ordinary/provenance.json").read_text())
    fm = fold_map()
    fold_of = {}
    for f in prov["folds"]:
        k = int(f["fold"])
        complement = {m for m, j in fm.items() if j != k}
        if set(f["training_molecule_ids"]) != complement or not set(f["scoring_molecule_ids"]) <= {m for m, j in fm.items() if j == k}:
            raise SystemExit(f"the frag2 OOF provenance's fold {k} is not stage 1's fold {k}")
        for m in f["scoring_molecule_ids"]:
            fold_of[m] = f"fold{k}"
    record["source_folds"] = "the frag2 OOF provenance's folds equal rankers/folds.py's (training = complement): checked"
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
        full = score_rows(cand, queries, smiles, lambda m: "full", energies, processes)
        sha = write_block(full, BLOCKS / f"features_{name}.parquet", cpath)
        rec = {"candidates": str(cpath), "rows": len(full), "molecules": int(full["molecule_id"].nunique()), "sha256": sha,
               "seconds": round(time.time() - t, 1), "nan_share_weighted": round(float(full["fragbde_weighted"].isna().mean()), 4)}
        if name.startswith("t2_"):
            variant = name.split("_", 1)[1]
            missing = set(cand["molecule_id"]) - set(fold_of)
            if missing:
                raise SystemExit(f"{len(missing)} tier-2 molecules outside the OOF source folds")
            oof = score_rows(cand, queries, smiles, lambda m: fold_of[m], energies, processes)
            frag2 = pd.read_parquet(BUNDLE / f"features_t2_frag2_oof_{variant}/features.parquet")
            for c in KEY:
                frag2[c] = frag2[c].astype(str)
            joined = frag2.merge(oof, on=KEY, how="outer", validate="one_to_one", indicator=True)
            if (joined["_merge"] != "both").any():
                raise SystemExit("the frag2 OOF block and the candidate table hold different rows")
            joined = joined.drop(columns="_merge")
            opath = BLOCKS / f"oof_t2_{variant}.parquet"
            osha = write_block(joined, opath, cpath, {"lab.import_provenance": json.dumps(
                {"format": "legacy-oof-features/v1", "trust": "frag2 columns imported from the bundle; fragbde columns computed here"})})
            p = json.loads((BUNDLE / f"features_t2_frag2_oof_{variant}/provenance.json").read_text())
            if p["candidates_sha256"] != file_hash(cpath):
                raise SystemExit("frag2 OOF provenance names other candidates")
            p["features_sha256"] = osha
            p["fragbde"] = {"columns": list(B.COLUMNS), "fitted_columns": list(B.COLUMNS),
                            "tables": {k: f"results/rankers/fragbde/fitted_energies.json folds[{k[4:]}]" for k in energies if k != "full"},
                            "fitted_energies_sha256": file_hash(FITTED),
                            "note": "every fragbde column depends on the fitted energies; outer test rows take the table fitted "
                                    "without the molecule's source fold (rankers/fragbde/fit.py on build/merge/rerank_t2.parquet class 2)"}
            (BLOCKS / f"oof_t2_{variant}_provenance.json").write_text(json.dumps(p, indent=1) + "\n")
            diff = [c for c in B.COLUMNS if not np.array_equal(full[c].to_numpy(), oof[c].to_numpy(), equal_nan=True)]
            rec["oof"] = {"sha256": osha, "columns_differing_from_full": diff}
        record["tables"][name] = rec
        log(f"{name}: {rec}")
    record["seconds"] = round(time.time() - t0, 1)
    dump(record, BLOCKS / "blocks.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("blocks",))
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    blocks(a.processes)


if __name__ == "__main__":
    main()
