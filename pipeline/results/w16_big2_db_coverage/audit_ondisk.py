"""Deliverable 1a: audit every permitted structure source already on disk against index.arrow.

For each source: unique structures (by SMILES), fast check of the source's own plain InChIKey first block against the
index key set, full filing + competition-key canonicalisation (pipeline.formula_to_isomer.structures) of everything
the fast check does not place, and a classification of every valid key that is still absent:
  in_index_plain               the source's plain IK14 is an index key
  in_index_after_canonical     plain IK14 absent, competition key present (tautomer / canonicalisation mismatch)
  dropped:<reason>             the index's filing rules drop it (several components that do not desalt into the
                               index, elements outside the ten, radicals/parity, count overflow, unparsable)
  missing_lt150 / missing_gt1200 / missing_in_scope   valid key, not in the index, by neutral mass band
Writes ondisk_audit.json (counts) and build/w16_big2_db_coverage/missing_<source>.parquet (missing keys + SMILES).

data/ is parsed as text, zip members as text, parquet with pyarrow; nothing in data/ is executed or unpickled.
Usage: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16_big2_db_coverage/audit_ondisk.py
"""
from __future__ import annotations

import csv
import io
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

csv.field_size_limit(1 << 30)


# ---------------------------------------------------------------------------------------------------------------------
# Safe readers: yield (smiles, plain_ik14 or None)
# ---------------------------------------------------------------------------------------------------------------------

def _ik14(s: str | None) -> str | None:
    if not s:
        return None
    s = s.strip()
    if s.upper().startswith("INCHIKEY="):
        s = s[9:]
    k = s[:14]
    return k if C.valid_key(k) else None


def read_mgf(path: Path, skip_name_substr: tuple[str, ...] = ()) -> Iterator[tuple[str, str | None]]:
    smi = ik = None
    name = ""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("BEGIN IONS"):
                smi = ik = None
                name = ""
            elif line.startswith("SMILES="):
                smi = line[7:].strip()
            elif line.startswith("INCHIKEY="):
                ik = _ik14(line[9:])
            elif line.startswith("NAME=") or line.startswith("COMPOUND_NAME="):
                name = line.split("=", 1)[1]
            elif line.startswith("END IONS"):
                if smi and smi not in ("N/A", "NA", " ") and not any(s in name for s in skip_name_substr):
                    yield smi, ik
                smi = ik = None


def _read_msp_lines(lines: Iterator[str]) -> Iterator[tuple[str, str | None]]:
    smi = ik = None
    dbid = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            if smi and not dbid.startswith("MSBNK-Metabolon"):
                yield smi, ik
            smi = ik = None
            dbid = ""
            continue
        low = line.lower()
        if low.startswith("smiles:"):
            smi = line.split(":", 1)[1].strip() or None
        elif low.startswith("inchikey:"):
            ik = _ik14(line.split(":", 1)[1])
        elif low.startswith("db#:"):
            dbid = line.split(":", 1)[1].strip()
        elif low.startswith("comments:") and smi is None and '"smiles=' in low:
            try:
                smi = line.split('"SMILES=', 1)[1].split('"', 1)[0]
            except IndexError:
                pass
    if smi and not dbid.startswith("MSBNK-Metabolon"):
        yield smi, ik


def read_msp(path: Path) -> Iterator[tuple[str, str | None]]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        yield from _read_msp_lines(fh)


def read_msp_zips(paths: list[Path]) -> Iterator[tuple[str, str | None]]:
    for p in paths:
        with zipfile.ZipFile(p) as zf:
            for info in zf.infolist():
                if info.filename.lower().endswith(".msp"):
                    with zf.open(info) as fh:
                        yield from _read_msp_lines(io.TextIOWrapper(fh, encoding="utf-8", errors="replace"))


def read_coconut_csv(path: Path) -> Iterator[tuple[str, str | None]]:
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            s = r.get("canonical_smiles")
            if s:
                yield s, _ik14(r.get("standard_inchi_key"))


def read_parquet_smiles(path: Path, smi_col: str, ik_col: str | None) -> Iterator[tuple[str, str | None]]:
    cols = [smi_col] + ([ik_col] if ik_col else [])
    t = pq.read_table(path, columns=cols).to_pandas().drop_duplicates()
    for s, k in zip(t[smi_col].astype(str), (t[ik_col] if ik_col else [None] * len(t))):
        yield s, (k if C.valid_key(k) else _ik14(k) if isinstance(k, str) else None)


# ---------------------------------------------------------------------------------------------------------------------

def audit_source(name: str, records: Iterator[tuple[str, str | None]], ks: C.KeySet, note: str = "") -> dict:
    C.log(f"== {name}")
    n_rec = 0
    smi_to_ik: dict[str, str | None] = {}
    for s, k in records:
        n_rec += 1
        if s not in smi_to_ik or (smi_to_ik[s] is None and k):
            smi_to_ik[s] = k
    smiles = list(smi_to_ik)
    iks = [smi_to_ik[s] for s in smiles]
    has_ik = np.array([k is not None for k in iks])
    fast_hit = np.zeros(len(smiles), dtype=bool)
    if has_ik.any():
        fast_hit[has_ik] = ks.contains([k for k in iks if k is not None])
    todo = [s for s, h in zip(smiles, fast_hit) if not h]
    C.log(f"  records={n_rec:,} unique_smiles={len(smiles):,} plain-IK14 hits={int(fast_hit.sum()):,} to canonicalise={len(todo):,}")
    res = C.parallel_file_and_key(todo)
    keys = [r["key"] for r in res]
    in_idx = ks.contains([k or "" for k in keys]) if keys else np.zeros(0, dtype=bool)

    status: list[str] = []
    rows_missing = []
    for r, hit, s in zip(res, in_idx, todo):
        if r["drop"] is not None:
            status.append("dropped:" + r["drop"].split(":")[0] + (":" + r["drop"].split(":")[1] if r["drop"].startswith("fails_the_rules") else ""))
        elif hit:
            status.append("in_index_after_canonical_desalted" if r["desalted"] else "in_index_after_canonical")
        else:
            m = r["mass"] if r["mass"] is not None else -1.0
            band = "missing_lt150" if m < C.MASS_LO else ("missing_gt1200" if m > C.MASS_HI else "missing_in_scope")
            status.append(band + ("_desalted" if r["desalted"] else ""))
            rows_missing.append({"key": r["key"], "smiles": s, "mass": m, "formula_key": r["formula_key"],
                                 "desalted": r["desalted"], "band": band,
                                 "in_test_range": bool(C.TEST_LO <= m <= C.TEST_HI)})
    st = Counter(status)
    # unique-key view: a key is "in index" if any of its SMILES forms reached the index
    key_status: dict[str, str] = {}
    for s, h, k in zip(smiles, fast_hit, iks):
        if h:
            key_status[k] = "in_index"
    for r, hit in zip(res, in_idx):
        k = r["key"]
        if k is None or r["drop"] is not None:
            continue
        if hit:
            key_status[k] = "in_index"
        elif key_status.get(k) != "in_index":
            key_status[k] = "missing"
    all_keys = sorted(key_status)
    pd.DataFrame({"key": all_keys, "in_index": [key_status[k] == "in_index" for k in all_keys]}).to_parquet(
        C.WORK / f"keys_{name}.parquet", index=False)
    miss_df = pd.DataFrame(rows_missing)
    if len(miss_df):
        miss_df = miss_df.sort_values("key").drop_duplicates("key")
        miss_df = miss_df[miss_df["key"].map(lambda k: key_status.get(k) == "missing")]
        miss_df.to_parquet(C.WORK / f"missing_{name}.parquet", index=False)
    n_valid_keys = len(key_status)
    n_miss_keys = sum(1 for v in key_status.values() if v == "missing")
    out = {
        "source": name,
        "note": note,
        "records": n_rec,
        "unique_smiles": len(smiles),
        "unique_smiles_with_plain_ik14": int(has_ik.sum()),
        "smiles_status": {"in_index_plain_ik14": int(fast_hit.sum()), **dict(sorted(st.items()))},
        "unique_valid_keys": n_valid_keys,
        "unique_valid_keys_in_index": n_valid_keys - n_miss_keys,
        "unique_valid_keys_missing": n_miss_keys,
        "coverage_pct": round(100.0 * (n_valid_keys - n_miss_keys) / max(1, n_valid_keys), 3),
        "missing_keys_by_band": dict(Counter(miss_df["band"])) if len(miss_df) else {},
        "missing_keys_in_test_range_157_1159": int(miss_df["in_test_range"].sum()) if len(miss_df) else 0,
        "missing_keys_desalted": int(miss_df["desalted"].sum()) if len(miss_df) else 0,
    }
    C.log(f"  -> keys={n_valid_keys:,} missing={n_miss_keys:,} bands={out['missing_keys_by_band']}")
    return out


def audit_pool(ks: C.KeySet) -> dict:
    """pool.parquet holds 93.0M rows vs 90.48M index keys: explain the difference by key-level membership."""
    C.log("== pool.parquet (key-level)")
    pf = pq.ParquetFile(C.INPUTS / "pool" / "pool.parquet")
    n = 0
    miss_codes = []
    miss_rows = []
    n_bad = 0
    tiers = Counter()
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["molecule_key", "smiles", "exact_mass", "tier", "cid", "in_coconut"]).to_pandas()
        n += len(t)
        k = t["molecule_key"].astype(str).tolist()
        hit = ks.contains(k)
        n_bad += int(sum(1 for x in k if not C.valid_key(x)))
        mt = t[~hit]
        tiers.update(mt["tier"].astype(str).tolist())
        miss_codes.append(C.codes_from_keys(mt["molecule_key"].astype(str).tolist()))
        if len(mt):
            miss_rows.append(mt.sample(min(len(mt), 200), random_state=rg))
    codes = np.unique(np.concatenate(miss_codes)) if miss_codes else np.zeros(0, np.uint64)
    sample = pd.concat(miss_rows, ignore_index=True) if miss_rows else pd.DataFrame()
    # classify a 3,000-row sample of missing pool rows with the filing rules
    samp = sample.sample(min(3000, len(sample)), random_state=0) if len(sample) else sample
    res = C.parallel_file_and_key(samp["smiles"].astype(str).tolist()) if len(samp) else []
    cls = Counter()
    for r, (_, row) in zip(res, samp.iterrows()):
        if r["drop"] is not None:
            cls["dropped:" + r["drop"].split(":")[0]] += 1
        elif r["key"] and ks.contains([r["key"]])[0]:
            cls["key_differs_but_in_index"] += 1
        else:
            m = float(row["exact_mass"]) if pd.notna(row["exact_mass"]) else -1
            cls["valid_not_in_index_" + ("lt150" if m < 150 else "gt1200" if m > 1200 else "in_scope")] += 1
    out = {"source": "pool.parquet", "rows": n, "rows_with_invalid_key": n_bad,
           "unique_pool_keys_missing_from_index": int(len(codes)),
           "missing_rows_by_tier": dict(tiers),
           "sample_classification_n": int(len(samp)), "sample_classification": dict(cls)}
    C.log(f"  -> {out}")
    return out


def main() -> None:
    ks = C.KeySet()
    D = C.DATA
    pruned = []
    for d in ("chebi", "pubchemlite", "pubchem_extras", "norman_susdat", "massbank_human", "plant_metabolite_library", "tims_bench"):
        files = sorted(p.name for p in (D / d).iterdir()) if (D / d).is_dir() else []
        pruned.append({"source": d, "files_on_disk": files})
    sources = [
        ("gnps_multiplex", lambda: (x for p in sorted((D / "gnps_multiplex").glob("*.mgf")) for x in read_mgf(p)),
         "4 partitions, CC0, host-approved Topic 757307"),
        ("coconut_2026_10", lambda: read_coconut_csv(D / "coconut" / "coconut_csv-10-2026.csv"), "CC0"),
        ("massbank_2026_03", lambda: read_msp(D / "massbank_2026.03" / "MassBank_NISTformat.msp"),
         "MSP export of release 2026.03 (MSBNK-Metabolon records skipped); name only, no NIST spectra used"),
        ("mona_natural_products", lambda: read_msp_zips(sorted((D / "mona_natural_products").glob("*-msp.zip"))), "13 MSP zips"),
        ("isdb_lotus", lambda: (x for p in sorted((D / "isdb").glob("*.mgf")) for x in read_mgf(p)), "ISDB LOTUS in-silico, CC BY 4.0"),
        ("gnps_small_libraries", lambda: (x for p in sorted((D / "gnps_small_libraries").glob("*.mgf")) for x in read_mgf(p)), "7 GNPS MGFs"),
        ("combined_parquet", lambda: read_parquet_smiles(C.INPUTS / "clean" / "combined.parquet", "normalized_smiles", "inchikey14"), "cleaned reference library"),
        ("extlib_gapfill_0iso", lambda: read_parquet_smiles(C.INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet", "normalized_smiles", "inchikey14"), "T27 multiplex overlay"),
    ]
    results = []
    for name, fn, note in sources:
        results.append(audit_source(name, fn(), ks, note))
    # TIMS Bench plant spike-in library: InChIKey 2D blocks only (no SMILES)
    tb = pq.read_table(D / "tims_bench_plant" / "plant_spikein_lib.pq", columns=["inchikey_2d", "metabolite_name"]).to_pandas()
    tbk = sorted({_ik14(k) for k in tb["inchikey_2d"].astype(str) if _ik14(k)})
    tb_hit = ks.contains(tbk)
    results.append({"source": "tims_bench_plant", "note": "InChIKey first blocks only (no SMILES); plain IK14 check",
                    "unique_valid_keys": len(tbk), "unique_valid_keys_in_index": int(tb_hit.sum()),
                    "unique_valid_keys_missing": int((~tb_hit).sum()), "missing_plain_keys": [k for k, h in zip(tbk, tb_hit) if not h]})
    pool = audit_pool(ks)
    # union of missing in-scope keys across sources
    union = {}
    for r in results:
        p = C.WORK / f"missing_{r['source']}.parquet"
        if p.is_file():
            m = pd.read_parquet(p)
            for k, b in zip(m["key"], m["band"]):
                union.setdefault(k, (b, set()))[1].add(r["source"])
    in_scope = {k: v for k, v in union.items() if v[0] == "missing_in_scope"}
    non_multiplex = {k for k, v in in_scope.items() if v[1] - {"gnps_multiplex", "extlib_gapfill_0iso"}}
    out = {"index_keyset": C.KEYSET_PATH.name, "sources": results, "pool": pool, "pruned_dirs": pruned,
           "union_missing_keys_all_bands": len(union), "union_missing_in_scope_150_1200": len(in_scope),
           "union_missing_in_scope_excluding_multiplex_only": len(non_multiplex)}
    C.write_json(C.RES_DIR / "ondisk_audit.json", out)
    pd.DataFrame([{"key": k, "band": v[0], "sources": ";".join(sorted(v[1]))} for k, v in union.items()]).to_parquet(
        C.WORK / "missing_union_ondisk.parquet", index=False)
    C.log("done")


if __name__ == "__main__":
    main()
