"""Build a compact sorted key set of `build/formula_to_isomer/index/index.arrow` (read-only, memory-mapped).

Writes build/w16_big2_db_coverage/index_keyset.npz with
  codes            sorted unique uint64 key codes (common.codes_from_bytes)
  flag_pubchem     key carried by at least one row with cid > 0
  flag_biological  key carried by at least one Tier A (biological) row
  flag_coconut     key carried by at least one in_coconut row
  flag_library     key carried by at least one in_library row
and build/w16_big2_db_coverage/formula_counts.npz with per-formula row counts (all rows and Tier A rows), plus the
Tier A rows themselves (formula_key, key, smiles) as tierA_rows.parquet for the derivative audit.

Usage: nice -n 10 .venv/bin/python -I pipeline/results/w16_big2_db_coverage/build_index_keyset.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.ipc as ipc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def main() -> None:
    src = C.INDEX_DIR / "index.arrow"
    reader = ipc.open_file(pa.memory_map(str(src)))
    n_b = reader.num_record_batches
    codes_l, pub_l, bio_l, coco_l, lib_l, fk_l = [], [], [], [], [], []
    tierA_tables = []
    n_rows = 0
    for i in range(n_b):
        b = reader.get_batch(i)
        key = b.column("key")
        assert key.null_count == 0
        offs = np.frombuffer(key.buffers()[1], dtype=np.int64)[key.offset:key.offset + len(key) + 1]
        assert np.all(np.diff(offs) == 14), "non-14-char key"
        data = np.frombuffer(key.buffers()[2], dtype=np.uint8)[offs[0]:offs[-1]].reshape(-1, 14)
        codes_l.append(C.codes_from_bytes(data))
        pub_l.append(b.column("cid").to_numpy() > 0)
        bio = b.column("biological").to_numpy(zero_copy_only=False)
        bio_l.append(bio)
        coco_l.append(b.column("in_coconut").to_numpy(zero_copy_only=False))
        lib_l.append(b.column("in_library").to_numpy(zero_copy_only=False))
        fk = b.column("formula_key").to_numpy()
        fk_l.append(fk)
        if bio.any():
            sel = pa.array(np.flatnonzero(bio))
            tierA_tables.append(pa.Table.from_batches([b.select(["formula_key", "key", "smiles", "cid", "in_coconut"])]).take(sel))
        n_rows += b.num_rows
        if (i + 1) % 10 == 0:
            C.log(f"batch {i + 1}/{n_b} rows={n_rows:,}")
    codes = np.concatenate(codes_l)
    flags = {"pubchem": np.concatenate(pub_l), "biological": np.concatenate(bio_l),
             "coconut": np.concatenate(coco_l), "library": np.concatenate(lib_l)}
    fks = np.concatenate(fk_l)
    del codes_l, pub_l, bio_l, coco_l, lib_l, fk_l

    order = np.argsort(codes, kind="stable")
    sc = codes[order]
    starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    uniq = sc[starts]
    out = {"codes": uniq}
    for name, arr in flags.items():
        out[f"flag_{name}"] = np.logical_or.reduceat(arr[order], starts)
    # distinct keys filed under more than one formula (a key collision check of the code is impossible to do exactly
    # without the strings; instead check that formula is constant within a code group)
    fk_sorted = fks[order]
    fk_min = np.minimum.reduceat(fk_sorted, starts)
    fk_max = np.maximum.reduceat(fk_sorted, starts)
    n_multi_formula = int(np.sum(fk_min != fk_max))
    np.savez(C.KEYSET_PATH, **out)

    fu, fc = np.unique(fks, return_counts=True)
    fbu, fbc = np.unique(fks[flags["biological"]], return_counts=True)
    np.savez(C.WORK / "formula_counts.npz", fk=fu, n_all=fc, fk_bio=fbu, n_bio=fbc)
    tA = pa.concat_tables(tierA_tables)
    pq.write_table(tA, C.WORK / "tierA_rows.parquet", compression="zstd")
    stats = {"rows": int(n_rows), "unique_keys": int(len(uniq)), "codes_with_more_than_one_formula": n_multi_formula,
             "unique_pubchem_keys": int(out["flag_pubchem"].sum()), "unique_tierA_keys": int(out["flag_biological"].sum()),
             "unique_coconut_keys": int(out["flag_coconut"].sum()), "unique_library_keys": int(out["flag_library"].sum()),
             "non_pubchem_keys": int((~out["flag_pubchem"]).sum()), "formulas": int(len(fu)),
             "tierA_rows": int(tA.num_rows), "tierA_formulas": int(len(fbu)),
             "index_arrow_bytes": int(src.stat().st_size)}
    C.write_json(C.RES_DIR / "index_keyset_stats.json", stats)
    C.log(str(stats))


if __name__ == "__main__":
    main()
