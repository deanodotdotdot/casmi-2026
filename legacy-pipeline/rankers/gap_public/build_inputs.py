"""Build the replay inputs for the public notebook run (gap-public): our 609 GLACIER-clean would-be A and B dev
molecules as a competition-format test, and Kaggle's train.parquet stripped of every row of their answers' structures
(our class-2 condition).

Reads (read-only, MASS_SPEC_INPUT_ROOT, default /home/dean/mass-spec):
  results/gap/crossfit/folds.json (the 609 ids, this worktree), build/benchmark/tier1_queries.parquet,
  build/benchmark/tier1_answers.parquet, build/benchmark/key_cache.parquet, build/merge/features_t1_AB.parquet
  (would-be tiers), data/competition/{train,test}.parquet (train to strip; test for its schema only).
Never loads a final-slice molecule's rows: every tier-1 read is filtered to the 609 ids at read time, and the ids are
asserted to lie outside benchmark/frozen/final_slice_t1.txt first.

Writes build/gap_public/inputs/{full,smoke}/ (test.parquet, sample_submission.csv, replay_manifest.json), the
stripped train build/gap_public/inputs/train.parquet, and the stripping record build/gap_public/inputs/strip.json.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/gap_public/build_inputs.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", "/home/dean/mass-spec"))
OUT = ROOT / "build" / "gap_public" / "inputs"
FOLDS = ROOT / "results" / "gap" / "crossfit" / "folds.json"
QUERIES = INPUT / "build/benchmark/tier1_queries.parquet"
ANSWERS = INPUT / "build/benchmark/tier1_answers.parquet"
KEY_CACHE = INPUT / "build/benchmark/key_cache.parquet"
WOULD_BE = INPUT / "build/merge/features_t1_AB.parquet"
TRAIN = INPUT / "data/competition/train.parquet"
TEST = INPUT / "data/competition/test.parquet"
PLACEHOLDER_SIGNATURE = "654e030e4173780e945252b4a5adf70b"  # the notebooks' md5 of the visible test's sorted spectrum ids
SMOKE_PER_STRATUM, SMOKE_SEED = 3, 0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 23), b""):
            h.update(b)
    return h.hexdigest()


def key_of(smiles: str):
    from benchmark.scorer import key_and_composition
    return key_and_composition(smiles)[0]


def keys(smiles: list[str]) -> dict[str, str | None]:
    """The scorer's metric key of each SMILES: the shared key cache (read only), the rest computed here."""
    c = pd.read_parquet(KEY_CACHE, columns=["smiles", "key"])
    cache = dict(zip(c["smiles"], c["key"]))
    todo = sorted({s for s in smiles if s not in cache})
    print(f"keys: {len(set(smiles)):,} SMILES, {len(todo):,} not in the shared cache", flush=True)
    if todo:
        with get_context("spawn").Pool(len(os.sched_getaffinity(0))) as pool:
            new = pool.map(key_of, todo, chunksize=200)
        cache.update(zip(todo, new))
    return {s: cache[s] for s in smiles}


def write_sample(ids: list[str], path: Path) -> None:
    pd.DataFrame({"molecule_id": ids, "smiles": ";".join(["CCO"] * 25)}).to_csv(path, index=False)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    from rankers.realistic import final_mask, final_slice_info

    ids = sorted(json.loads(FOLDS.read_text())["fold"])
    assert len(ids) == 609, len(ids)
    assert not final_mask(ids).any(), "a final-slice molecule among the 609"

    ans = pq.read_table(ANSWERS, filters=[("molecule_id", "in", ids)]).to_pandas()
    assert sorted(ans["molecule_id"]) == ids
    wb = pq.read_table(WOULD_BE, columns=["molecule_id", "would_be"], filters=[("molecule_id", "in", ids)]).to_pandas()
    wb = wb.drop_duplicates("molecule_id").set_index("molecule_id")["would_be"].astype(str)
    ans["would_be"] = ans["molecule_id"].map(wb)
    assert ans["would_be"].isin(["A", "B"]).all(), ans["would_be"].value_counts(dropna=False)
    counts = {"would_be": ans["would_be"].value_counts().to_dict(), "refs0": int((ans["refs"] == "0").sum())}
    assert counts["would_be"] == {"A": 379, "B": 230} and counts["refs0"] == 129, counts

    # ---- the test file: the 609 molecules' query spectra in test.parquet's schema
    test_schema = pq.read_schema(TEST)
    q = pq.read_table(QUERIES, filters=[("molecule_id", "in", ids)])
    assert q.num_rows == 1785 and len(set(q.column("molecule_id").to_pylist())) == 609, q.num_rows
    assert q.schema.names == test_schema.names, (q.schema.names, test_schema.names)
    q = q.cast(test_schema)
    assert q.schema.equals(test_schema, check_metadata=False)
    sids = q.column("spectrum_id").to_pylist()
    assert len(set(sids)) == len(sids)
    signature = hashlib.md5(",".join(sorted(map(str, sids))).encode()).hexdigest()
    assert signature != PLACEHOLDER_SIGNATURE

    # ---- the smoke subset: 3 molecules from each of A/refs, A/refs0, B/refs, B/refs0 (seed 0)
    rng = np.random.default_rng(SMOKE_SEED)
    strata = ans.assign(r0=ans["refs"] == "0").sort_values("molecule_id")
    smoke = []
    for (w, r0), g in strata.groupby(["would_be", "r0"], sort=True):
        smoke += sorted(rng.choice(g["molecule_id"].to_numpy(), SMOKE_PER_STRATUM, replace=False).tolist())
    smoke = sorted(smoke)

    sets = {}
    for name, keep in (("full", ids), ("smoke", smoke)):
        d = OUT / name
        d.mkdir(exist_ok=True)
        sub = q.filter(pc.is_in(q.column("molecule_id"), value_set=pa.array(keep, pa.large_string())))
        pq.write_table(sub, d / "test.parquet")
        write_sample(keep, d / "sample_submission.csv")
        sig = hashlib.md5(",".join(sorted(map(str, sub.column("spectrum_id").to_pylist()))).encode()).hexdigest()
        sets[name] = {"molecules": len(keep), "spectra": sub.num_rows, "spectrum_id_md5": sig, "ids": keep}

    # ---- strip train: every row whose structure is an answer's (inchikey14 or the scorer's key)
    accepted = sorted({s for a in ans["smiles"] for s in a.split(";") if s})
    akeys = keys(accepted)
    answer_keys = set(ans["molecule_key"]) | {k for k in akeys.values() if k}
    answer_ik14 = set(ans["inchikey14"])
    targets = answer_keys | answer_ik14
    meta = pq.read_table(TRAIN, columns=["inchikey14", "normalized_smiles"]).to_pandas()
    usmi = meta["normalized_smiles"].dropna().unique().tolist()
    tkeys = keys(usmi)
    meta["key"] = meta["normalized_smiles"].map(tkeys)
    by_ik = meta["inchikey14"].isin(targets).to_numpy()
    by_key = meta["key"].isin(targets).to_numpy()
    drop = by_ik | by_key
    n_rows = len(meta)

    # per answer: is its structure in train at all, and how
    ik_of = {}
    for r in ans.itertuples(index=False):
        ks = {r.molecule_key} | {akeys[s] for s in r.smiles.split(";") if s and akeys.get(s)}
        ik_of[r.molecule_id] = (ks, {r.inchikey14})
    train_ik = set(meta["inchikey14"].dropna())
    train_key = set(meta["key"].dropna())
    in_train = {m: bool((ks | ik) & (train_ik | train_key)) for m, (ks, ik) in ik_of.items()}
    via_ik_only = sum(bool(ik & train_ik) and not (ks & train_key) for ks, ik in ik_of.values())
    via_key_only = sum(bool(ks & train_key) and not (ik & train_ik) for ks, ik in ik_of.values())

    removed = meta[drop]
    strip = {
        "rule": "a train row goes if its inchikey14 or its normalized_smiles' scorer key (benchmark.scorer.key_and_composition)"
                " equals an answer's inchikey14, molecule_key or the key of any of its accepted SMILES",
        "train_rows": int(n_rows), "rows_removed": int(drop.sum()), "rows_kept": int(n_rows - drop.sum()),
        "rows_removed_by_inchikey14": int(by_ik.sum()), "rows_removed_by_key": int(by_key.sum()),
        "rows_removed_by_key_only": int((by_key & ~by_ik).sum()), "rows_removed_by_inchikey14_only": int((by_ik & ~by_key).sum()),
        "structures_removed_inchikey14": int(removed["inchikey14"].nunique()),
        "structures_removed_scorer_key": int(removed["key"].nunique()),
        "structures_removed_smiles": int(removed["normalized_smiles"].nunique()),
        "answers_in_train": int(sum(in_train.values())), "answers_not_in_train": int(609 - sum(in_train.values())),
        "answers_matched_only_by_inchikey14": int(via_ik_only), "answers_matched_only_by_scorer_key": int(via_key_only),
        "answers_in_train_by_group": {f"{w}/{'refs0' if r0 else 'refs'}": int(sum(in_train[m] for m in g["molecule_id"]))
                                      for (w, r0), g in strata.groupby(["would_be", "r0"])},
        "train_smiles_without_key": int(sum(v is None for v in tkeys.values())),
        "libraries_of_removed_rows": {} ,
    }
    lib = pq.read_table(TRAIN, columns=["ingest_lib"]).column("ingest_lib").to_pandas()
    strip["libraries_of_removed_rows"] = lib[drop].value_counts().to_dict()
    del meta, removed, lib

    out_train = OUT / "train.parquet"
    src = pq.ParquetFile(TRAIN)
    schema = src.schema_arrow
    offset, kept = 0, 0
    with pq.ParquetWriter(out_train, schema, compression="zstd") as w:
        for i in range(src.metadata.num_row_groups):
            t = src.read_row_group(i)
            m = ~drop[offset:offset + t.num_rows]
            offset += t.num_rows
            t = t.filter(pa.array(m))
            assert t.schema.equals(schema, check_metadata=True)
            kept += t.num_rows
            w.write_table(t, row_group_size=131072)
    assert offset == n_rows and kept == strip["rows_kept"]
    check = pq.ParquetFile(out_train)
    assert check.schema_arrow.equals(schema, check_metadata=True) and check.metadata.num_rows == kept
    left = pq.read_table(out_train, columns=["inchikey14"]).column("inchikey14").to_pylist()
    assert not (set(left) & targets), "an answer's inchikey14 is still in the stripped train"

    files = {"train.parquet": {"bytes": out_train.stat().st_size, "sha256": sha256(out_train)}}
    for name in sets:
        for f in ("test.parquet", "sample_submission.csv"):
            p = OUT / name / f
            files[f"{name}/{f}"] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    record = {
        "what": "gap-public replay inputs (rankers/gap_public/build_inputs.py)",
        "molecules": 609, "groups": counts, "final_slice": final_slice_info(), "final_slice_overlap": 0,
        "sets": sets, "strip": strip, "files": files,
        "sources": {"queries": {"path": str(QUERIES), "sha256": sha256(QUERIES)}, "answers": {"path": str(ANSWERS), "sha256": sha256(ANSWERS)},
                    "train": {"path": str(TRAIN), "bytes": TRAIN.stat().st_size}, "folds": str(FOLDS.relative_to(ROOT))},
        "seconds": round(time.time() - t0, 1),
    }
    (OUT / "strip.json").write_text(json.dumps(record, indent=1, default=str))
    for name in sets:
        man = {"replay": name, "molecules": sets[name]["molecules"], "spectra": sets[name]["spectra"],
               "train_rows": kept, "train_sha256": files["train.parquet"]["sha256"],
               "test_sha256": files[f"{name}/test.parquet"]["sha256"]}
        (OUT / name / "replay_manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in record.items() if k != "sets"}, indent=1, default=str))
    print({k: {x: y for x, y in v.items() if x != "ids"} for k, v in sets.items()})


if __name__ == "__main__":
    main()
