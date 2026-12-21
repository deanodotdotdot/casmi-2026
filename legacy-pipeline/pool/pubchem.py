"""PubChem's per-CID flat files (data/pubchem_extras, README-Extras) joined into one table of candidate structures:
build/pool/pubchem.parquet with cid, inchikey14, smiles, formula, mass, and per-CID counts of PubMed links.

Filters, in order: monoisotopic mass inside MASS_RANGE; an organic formula over the allowed elements (carbon
present, no metals); a parent compound (CID-Parent maps salts and mixtures to their parent; a CID that is its own
parent or has no parent is kept); a single-fragment SMILES. The files are tab-separated, one row per CID, sorted
by CID, so the join is a sorted merge on numpy arrays; the InChI column of CID-InChI-Key is never read.

Run: .venv/bin/python -I pool/pubchem.py   (reads about 10 GB of gzip; tens of minutes)
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.csv as pcsv  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pool import BUILD, DATA, MASS_RANGE, RESULTS  # noqa: E402

EXTRAS = DATA / "pubchem_extras"
OUT = BUILD / "pubchem.parquet"
ELEMENTS = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "B", "Si", "Se"}  # organic and the few others seen in natural products
_ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")


def read_tsv(name: str, columns: list[str], keep: list[str] | None = None, types: dict | None = None) -> pa.Table:
    """A whole gzipped tab-separated file as an Arrow table, reading only `keep` of the named columns."""
    opts = pcsv.ReadOptions(column_names=columns, block_size=64 << 20)
    parse = pcsv.ParseOptions(delimiter="\t", quote_char=False, escape_char=False)
    convert = pcsv.ConvertOptions(include_columns=keep or columns, column_types=types or {})
    t0 = time.time()
    t = pcsv.read_csv(EXTRAS / name, read_options=opts, parse_options=parse, convert_options=convert)
    print(f"  {name}: {t.num_rows:,} rows in {time.time() - t0:.0f}s", flush=True)
    return t


def organic(formula: str) -> bool:
    """True for a formula over ELEMENTS that contains carbon."""
    if not formula or "C" not in formula:
        return False
    seen_c = False
    for el, _ in _ELEMENT.findall(formula):
        if el not in ELEMENTS:
            return False
        seen_c |= el == "C"
    return seen_c


def organic_mask(formulas: pa.ChunkedArray) -> np.ndarray:
    """Vectorised `organic` over distinct formulas (there are far fewer formulas than compounds)."""
    uniq = pc.unique(formulas)
    ok = np.array([organic(f) for f in uniq.to_pylist()], bool)
    codes = pc.index_in(formulas, value_set=uniq).to_numpy()
    return ok[codes]


def sorted_join(a_cid: np.ndarray, b_cid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions (ia, ib) of the CIDs present in both sorted arrays."""
    assert np.all(np.diff(a_cid) > 0) and np.all(np.diff(b_cid) > 0), "the files must be sorted by CID"
    pos = np.searchsorted(b_cid, a_cid)
    pos[pos == len(b_cid)] = 0
    hit = b_cid[pos] == a_cid
    return np.flatnonzero(hit), pos[hit]


def main() -> None:
    t0 = time.time()
    BUILD.mkdir(parents=True, exist_ok=True)
    counts = {}
    mass = read_tsv("CID-Mass.gz", ["cid", "formula", "mono", "exact"], ["cid", "formula", "mono"], {"cid": pa.int64(), "mono": pa.float64()})
    counts["pubchem_cids"] = mass.num_rows
    mono = mass.column("mono").to_numpy()
    keep = (mono >= MASS_RANGE[0]) & (mono <= MASS_RANGE[1])
    counts["in_mass_range"] = int(keep.sum())
    keep &= organic_mask(mass.column("formula"))
    counts["organic"] = int(keep.sum())
    mass = mass.filter(pa.array(keep))
    mass = mass.set_column(mass.schema.get_field_index("formula"), "formula", pc.cast(mass.column("formula"), pa.large_string()))
    cid = mass.column("cid").to_numpy()
    print(f"mass filter: {counts}", flush=True)

    parent = read_tsv("CID-Parent.gz", ["cid", "parent"], types={"cid": pa.int64(), "parent": pa.int64()})
    p_cid, p_par = parent.column("cid").to_numpy(), parent.column("parent").to_numpy()
    ia, ib = sorted_join(cid, p_cid)
    not_parent = np.zeros(len(cid), bool)
    not_parent[ia] = p_par[ib] != cid[ia]
    keep = ~not_parent
    counts["parent_compound"] = int(keep.sum())
    del parent, p_cid, p_par
    mass, cid = mass.filter(pa.array(keep)), cid[keep]

    keys = read_tsv("CID-InChI-Key.gz", ["cid", "inchi", "inchikey"], ["cid", "inchikey"], {"cid": pa.int64()})
    ia, ib = sorted_join(cid, keys.column("cid").to_numpy())
    inchikey14 = pc.utf8_slice_codeunits(pc.cast(keys.column("inchikey"), pa.large_string()).take(pa.array(ib)), 0, 14)
    counts["with_inchikey"] = len(ia)
    mass, cid = mass.take(pa.array(ia)), cid[ia]
    del keys

    smiles = read_tsv("CID-SMILES.gz", ["cid", "smiles"], types={"cid": pa.int64()})
    ia, ib = sorted_join(cid, smiles.column("cid").to_numpy())
    smi = pc.cast(smiles.column("smiles"), pa.large_string()).take(pa.array(ib))  # large_string: 118 M SMILES exceed 2 GB of offsets
    mass, cid, inchikey14 = mass.take(pa.array(ia)), cid[ia], inchikey14.take(pa.array(ia))
    single = pc.invert(pc.match_substring(smi, "."))
    counts["with_smiles"] = len(ia)
    counts["single_fragment"] = int(pc.sum(single).as_py())
    del smiles

    pmid = read_tsv("CID-PMID.gz", ["cid", "pmid", "type"], ["cid"], {"cid": pa.int64()})
    p_cid, p_n = np.unique(pmid.column("cid").to_numpy(), return_counts=True)
    ia, ib = sorted_join(cid, p_cid)
    pmid_count = np.zeros(len(cid), np.int32)
    pmid_count[ia] = p_n[ib]
    del pmid

    table = pa.table({"cid": cid, "inchikey14": inchikey14, "smiles": smi, "formula": mass.column("formula"), "mass": mass.column("mono"),
                      "pmid_count": pmid_count}).filter(single)
    pq.write_table(table, OUT, compression="zstd", row_group_size=1 << 20)
    counts["rows_written"] = table.num_rows
    counts["distinct_inchikey14"] = pc.count_distinct(table.column("inchikey14")).as_py()
    counts["elapsed_s"] = round(time.time() - t0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "pubchem_counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
