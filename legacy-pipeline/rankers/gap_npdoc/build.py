"""gap-npdoc: the tier-1 blocks of the COCONUT and substance-count columns over every tier-1 dev molecule.

The two experiments' own tier-1 blocks (gap-coconut, gap-sid) cover only the GLACIER-clean dev molecules. This script
rebuilds them over the molecules of build/quickscreen/dev_all.txt minus the final slice, with the two builders'
functions unchanged (rankers/gap_coconut/build.py: coconut, build; rankers/gap_sid/build.py: Counts, raw_columns,
resample, features), so the columns' definitions and the resampled tables' donor rule are exactly theirs: in the
"resampled" table a retiered answer (is_answer and tier_b == 1) takes the raw values of one donor row, a tier-B
non-answer row of the same list drawn with rankers.regroup.donor(molecule_id, keys), drawn from the list's rows (the
tables' own donor came from the whole 5 ppm window and is not recorded); within-list columns are computed afterwards.

The final slice. dev_all.txt names every tier-1 molecule, the final slice's 488 included. Its ids are read only to
remove them from the kept set (written to --keep-out, the file the reads take as --keep-ids); every table is read
through a parquet filter on the kept ids, so no row of a final-slice molecule is loaded.

Check. On the GLACIER-clean molecules the rebuilt blocks must equal the two experiments' own tier-1 blocks row for row
(lists are independent, so they must be bit-identical); the comparison is in the record.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/gap_npdoc/build.py \
      --blocks build/gap_npdoc/blocks --keep-out build/gap_npdoc/dev_all_nofinal.txt --record results/gap/npdoc/blocks.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import rankers.gap_coconut.build as C  # noqa: E402
import rankers.gap_sid.build as S  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
DEV_ALL = INPUT / "build/quickscreen/dev_all.txt"
CLEAN = INPUT / "build/rankers/regroup/dev_glacier_clean.txt"
FINAL = INPUT / "benchmark/frozen/final_slice_t1.txt"
SID_RAW = Path("/home/dean/mass-spec-gap-sid/build/gap_sid/raw")  # read-only: the gap-sid experiment's download
OLD = {"coco": Path("/home/dean/mass-spec-gap-coconut/build/gap_coconut/blocks"),
       "sid": Path("/home/dean/mass-spec-gap-sid/build/gap_sid/blocks")}
T1 = ("t1_ordinary", "t1_kept", "t1_resampled")
KEY = ["condition", "molecule_id", "candidate_key"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def same_as_old(block: pd.DataFrame, old_path: Path, clean: set) -> dict:
    """The rebuilt block against the experiment's own block on the rows the old block holds."""
    old = pd.read_parquet(old_path)
    for c in KEY:
        old[c] = old[c].astype(str)
    cols = [c for c in old.columns if c not in KEY]
    if cols != [c for c in block.columns if c not in KEY]:
        raise SystemExit(f"{old_path}: columns differ from the rebuilt block's")
    m = old.merge(block, on=KEY, how="left", suffixes=("_old", "_new"), validate="one_to_one", indicator=True)
    missing = int((m["_merge"] != "both").sum())
    a, b = m[[c + "_old" for c in cols]].to_numpy(np.float64), m[[c + "_new" for c in cols]].to_numpy(np.float64)
    equal = bool(np.array_equal(a, b, equal_nan=True))
    both = ~(np.isnan(a) | np.isnan(b))
    out = {"old_block": str(old_path), "old_sha256": C.sha256(old_path), "old_rows": int(len(old)),
           "old_rows_missing_in_rebuilt": missing, "identical": equal,
           "nan_pattern_identical": bool(np.array_equal(np.isnan(a), np.isnan(b))),
           "max_abs_difference": float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0,
           "rebuilt_rows_of_clean_molecules": int(block["molecule_id"].isin(clean).sum())}
    if missing or not equal:
        raise SystemExit(f"{old_path}: the rebuilt block differs on the GLACIER-clean rows: {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blocks", required=True, help="a new directory: coco/ and sid/ with the three tier-1 blocks each")
    ap.add_argument("--keep-out", required=True, help="the kept molecule ids to write (dev_all minus the final slice)")
    ap.add_argument("--record", required=True, help="the JSON record to write (must not exist)")
    a = ap.parse_args()
    blocks, record, keep_out = Path(a.blocks).resolve(), Path(a.record).resolve(), Path(a.keep_out).resolve()
    if record.exists() or keep_out.exists():
        raise SystemExit("the record or the kept-ids file exists: completed evidence is not overwritten")
    for arm in OLD:
        (blocks / arm).mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    dev_all, final, clean = S.ids_file(DEV_ALL), S.ids_file(FINAL), S.ids_file(CLEAN)
    keep = dev_all - final
    if keep & final:
        raise SystemExit("the kept molecules overlap the final slice")
    keep_out.write_text("# gap-npdoc: build/quickscreen/dev_all.txt minus benchmark/frozen/final_slice_t1.txt (ids only)\n" +
                        "\n".join(sorted(keep)) + "\n")
    doc = {"what": "gap-npdoc tier-1 blocks over every tier-1 dev molecule (rankers/gap_npdoc/build.py)",
           "kept_ids": {"file": str(keep_out), "sha256": C.sha256(keep_out), "dev_all": len(dev_all),
                        "final_slice_removed": len(dev_all & final), "kept": len(keep),
                        "glacier_clean": len(clean), "glacier_clean_in_kept": len(clean & keep)},
           "donor_rule": "resampled table: each retiered answer (is_answer and tier_b == 1) takes the raw values of "
                         "rankers.regroup.donor(molecule_id, the list's tier-B non-answer keys); the donor is drawn from the "
                         "list's rows (the tables' own donor came from the whole 5 ppm window and is not recorded); "
                         "within-list columns are computed after the substitution",
           "coco": {"columns": C.COLS, "tables": {}}, "sid": {"columns": S.COLUMNS, "tables": {}}}

    # COCONUT's ten columns: the builder's own table reader (a parquet filter on the kept ids) and block function.
    coco, note = C.coconut()
    doc["coco"]["coconut"] = note
    log(f"COCONUT: {note['rows']} rows, {note['blocks']} blocks ({time.time() - t0:.0f} s)")
    for name in T1:
        block, rows, note = C.build(name, coco, keep)
        path = blocks / "coco" / f"{name}.parquet"
        block.to_parquet(path, index=False)
        note["block"] = {"path": str(path), "sha256": C.sha256(path)}
        note["against_the_experiments_block"] = same_as_old(block, OLD["coco"] / f"{name}.parquet", clean)
        doc["coco"]["tables"][name] = note
        log(f"coco {name}: {note['rows']} rows, {note['lists']} lists, {note['molecules']} molecules; identical on the clean rows")

    # The nine substance-count columns: the builder's functions on tables read through the same filter.
    S.RAW = SID_RAW
    doc["sid"]["sources"] = S.sources()  # sha256 of the dataset's files against its PROVENANCE.json
    counts = S.Counts()
    tables = {}
    for name in T1:
        path = S.TABLES[name][0]
        df = pd.read_parquet(path, columns=KEY + ["tier_b", "pop", "is_answer"],
                             filters=[("condition", "in", ["class1", "class2"]), ("molecule_id", "in", sorted(keep))])
        for c in KEY:
            df[c] = df[c].astype(str)
        if not set(df.molecule_id) <= keep:
            raise SystemExit(f"{name}: rows outside the kept dev molecules")
        tables[name] = df.reset_index(drop=True)
    table = counts.lookup(np.concatenate([t["candidate_key"].to_numpy() for t in tables.values()]))
    doc["sid"]["unique_keys"] = int(len(table))
    doc["sid"]["unique_keys_covered"] = round(float(table["sid_count"].notna().mean()), 4)
    for name in T1:
        path, _, resampled = S.TABLES[name]
        df = S.raw_columns(tables[name], table)
        note = S.resample(df) if resampled else None
        df = S.features(df)
        block = df[KEY + S.COLUMNS]
        out = blocks / "sid" / f"{name}.parquet"
        block.to_parquet(out, index=False)
        doc["sid"]["tables"][name] = {
            "table": str(path), "rows": int(len(df)), "lists": int(df.groupby(S.LIST).ngroups),
            "molecules": int(df.molecule_id.nunique()), "rows_with_a_value": round(float(df["sid_log"].notna().mean()), 4),
            "resampled": note, "block": {"path": str(out), "sha256": C.sha256(out)},
            "against_the_experiments_block": same_as_old(block, OLD["sid"] / f"{name}.parquet", clean)}
        log(f"sid {name}: {len(df)} rows, {doc['sid']['tables'][name]['molecules']} molecules; identical on the clean rows")
    doc["seconds"] = round(time.time() - t0, 1)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"done in {doc['seconds']} s -> {record}")


if __name__ == "__main__":
    main()
