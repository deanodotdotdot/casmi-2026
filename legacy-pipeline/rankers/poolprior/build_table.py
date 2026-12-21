"""The poolprior scorer's tier-A evidence table (predict/scorers/poolprior.py): every tier-A row of build/pool/pool.parquet
with its link flags beyond the tier (pool/build.py's FLAGS without in_library), PubChemLite's eleven annotation
categories (data/pubchemlite, by CID and by InChIKey first block) and the taxonomy lineage (data/pubchem_links:
taxonomy2cid joined to taxonomy2info; the distinct organisms per kingdom and the distinct data sources, per InChIKey
first block over every CID of the block through build/pool/pubchem.parquet, else by the row's CID). Written to
build/rankers/poolprior/kaggle_dataset/poolprior_tierA.parquet, the file the scorer reads on the laptop and, uploaded as
the private dataset mass-spec-poolprior, on Kaggle; the manifest beside it (poolprior_tierA.json) records the counts,
the coverage against the pool's own flags, the sha256 and the sources.

  .venv/bin/python -I rankers/poolprior/build_table.py

Tier-B rows are not in the table: a tier-B row has no flag by the pool's definition, and the scorer gives a row the
list holds as tier B zeros without looking it up.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pool import DATA  # noqa: E402
from pool.sources import complete  # noqa: E402
from predict.scorers.poolprior import EVIDENCE, FLAGS, LITE, LOCAL_TABLE, TAXA  # noqa: E402
from rankers.common import POOL, ROOT, git_commit, log  # noqa: E402

PUBCHEM = ROOT / "build" / "pool" / "pubchem.parquet"
LITE_CSV = DATA / "pubchemlite" / "PubChemLite_exposomics_20260925.csv"
TAX2CID = DATA / "pubchem_links" / "taxonomy2cid.tsv.gz"
TAXINFO = DATA / "pubchem_links" / "taxonomy2info.tsv.gz"
KINGDOMS = ("plant", "animal", "fungi", "bacteria", "other")


def kingdom_of_taxa() -> dict[str, str]:
    """NCBI taxonomy id -> kingdom (KINGDOMS): Viridiplantae, Metazoa and Fungi from the lineage, Bacteria and Archaea
    from the domain, everything else (viruses, protists, algae, unplaced) `other`."""
    out = {}
    with gzip.open(TAXINFO, "rt", newline="") as f:
        r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        hdr = next(r)
        i_dom, i_lin, i_name = hdr.index("Domain"), hdr.index("Rank Lineage"), hdr.index("Scientific Name")
        for row in r:
            if len(row) <= i_lin:
                continue
            lin = set(row[i_lin].split("|")) | {row[i_name]}
            dom = row[i_dom]
            if "Viridiplantae" in lin:
                k = "plant"
            elif "Metazoa" in lin:
                k = "animal"
            elif "Fungi" in lin:
                k = "fungi"
            elif dom in ("Bacteria", "Archaea"):
                k = "bacteria"
            else:
                k = "other"
            out[row[0]] = k
    return out


def lineage_by_cid(kingdom: dict[str, str]) -> dict[int, tuple[set, set]]:
    """CID -> ({(kingdom, taxonomy id)}, {data source})."""
    taxa, src = defaultdict(set), defaultdict(set)
    with gzip.open(TAX2CID, "rt", newline="") as f:
        r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(r)
        for row in r:
            if len(row) > 2 and row[1].isdigit():
                cid = int(row[1])
                taxa[cid].add((kingdom.get(row[0], "other"), row[0]))
                src[cid].add(row[2])
    return {c: (taxa[c], src[c]) for c in taxa}


def counts_of(entries: list[tuple[set, set]]) -> np.ndarray:
    """The TAXA columns of one structure from the (taxa, sources) of its CIDs: distinct organisms per kingdom, distinct sources."""
    taxa, src = set(), set()
    for t, s in entries:
        taxa |= t
        src |= s
    out = np.zeros(len(TAXA), np.int32)
    for k, t in taxa:
        out[KINGDOMS.index(k)] += 1
    out[len(KINGDOMS)] = len(src)
    return out


def lite_categories() -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    """PubChemLite's eleven categories by CID and by InChIKey first block (LITE's order)."""
    by_cid, by_block = {}, {}
    if not complete("pubchemlite/PubChemLite_exposomics_20260925.csv"):
        return by_cid, by_block
    cols = list(LITE)
    with open(LITE_CSV, newline="") as f:
        for row in csv.DictReader(f):
            try:
                cid = int(row["Identifier"])
            except (ValueError, KeyError):
                continue
            v = np.array([int(row.get(c) or 0) for c in cols], np.int16)
            by_cid[cid] = v
            block = (row.get("FirstBlock") or "")[:14]
            if block:
                by_block[block] = v
    return by_cid, by_block


def main() -> None:
    t0 = time.time()
    counts = {"source": {"pool": str(POOL.relative_to(ROOT)), "pubchem": str(PUBCHEM.relative_to(ROOT)), "pubchemlite": str(LITE_CSV.relative_to(ROOT)),
                         "taxonomy2cid": str(TAX2CID.relative_to(ROOT)), "taxonomy2info": str(TAXINFO.relative_to(ROOT))}}
    pool = pq.read_table(POOL, columns=["molecule_key", "cid"] + list(FLAGS), filters=[("tier", "=", "A")])
    keys = pool.column("molecule_key").to_pylist()
    cids = pool.column("cid").to_numpy()
    counts["tier_a_rows"] = len(keys)
    log(f"tier A: {len(keys):,} rows ({time.time() - t0:.0f} s)")

    # the taxonomy lineage: per CID, then per block over every CID of the block (build/pool/pubchem.parquet), else the row's CID
    kingdom = kingdom_of_taxa()
    counts["taxonomy_kingdoms"] = {k: sum(1 for v in kingdom.values() if v == k) for k in KINGDOMS}
    lin = lineage_by_cid(kingdom)
    counts["taxonomy_cids"] = len(lin)
    log(f"taxonomy: {len(kingdom):,} taxa, {len(lin):,} CIDs with a lineage ({time.time() - t0:.0f} s)")
    cid_list = pa.array(sorted(lin), pa.int64())
    pub = pq.read_table(PUBCHEM, columns=["cid", "inchikey14"], filters=[("cid", "in", cid_list)])
    by_block = defaultdict(list)
    for c, b in zip(pub.column("cid").to_pylist(), pub.column("inchikey14").to_pylist()):
        if b:
            by_block[b].append(lin[c])
    counts["taxonomy_blocks"] = len(by_block)
    log(f"taxonomy: {pub.num_rows:,} PubChem rows of those CIDs in {len(by_block):,} blocks ({time.time() - t0:.0f} s)")
    taxa_cols = np.zeros((len(keys), len(TAXA)), np.int32)
    hit_block = hit_cid = 0
    for i, (k, c) in enumerate(zip(keys, cids)):
        if k in by_block:
            taxa_cols[i] = counts_of(by_block[k]); hit_block += 1
        elif c > 0 and c in lin:
            taxa_cols[i] = counts_of([lin[c]]); hit_cid += 1
    counts["taxonomy_rows"] = {"by_block": hit_block, "by_cid": hit_cid, "with_lineage": int((taxa_cols[:, len(KINGDOMS)] > 0).sum())}

    # PubChemLite's categories: by the row's CID, else by the block
    lite_cid, lite_block = lite_categories()
    counts["pubchemlite_cids"] = len(lite_cid)
    lite_cols = np.zeros((len(keys), len(LITE)), np.int16)
    hit_c = hit_b = 0
    for i, (k, c) in enumerate(zip(keys, cids)):
        if c > 0 and c in lite_cid:
            lite_cols[i] = lite_cid[c]; hit_c += 1
        elif k in lite_block:
            lite_cols[i] = lite_block[k]; hit_b += 1
    counts["pubchemlite_rows"] = {"by_cid": hit_c, "by_block": hit_b, "with_any_category": int((lite_cols > 0).any(axis=1).sum())}
    log(f"pubchemlite: {len(lite_cid):,} CIDs; {hit_c + hit_b:,} rows matched ({time.time() - t0:.0f} s)")

    # the coverage against the pool's own flags
    in_tax = pool.column("in_taxonomy").to_numpy(zero_copy_only=False)
    in_lite = pool.column("in_pubchemlite").to_numpy(zero_copy_only=False)
    has_lin = taxa_cols[:, len(KINGDOMS)] > 0
    has_lite = (lite_cols > 0).any(axis=1)
    counts["coverage"] = {"in_taxonomy": int(in_tax.sum()), "in_taxonomy_with_lineage": int((in_tax & has_lin).sum()),
                          "lineage_without_in_taxonomy": int((has_lin & ~in_tax).sum()),
                          "in_pubchemlite": int(in_lite.sum()), "in_pubchemlite_with_category": int((in_lite & has_lite).sum()),
                          "category_without_in_pubchemlite": int((has_lite & ~in_lite).sum())}
    counts["flag_rows"] = {f: int(pool.column(f).to_numpy(zero_copy_only=False).sum()) for f in FLAGS}
    counts["kingdom_rows"] = {k: int((taxa_cols[:, i] > 0).sum()) for i, k in enumerate(KINGDOMS)}

    order = np.argsort(np.array(keys, dtype=object).astype(str), kind="stable")
    cols = {"molecule_key": pa.array([keys[i] for i in order], pa.string())}
    for f in FLAGS:
        cols[f] = pa.array(pool.column(f).to_numpy(zero_copy_only=False)[order], pa.bool_())
    for j, c in enumerate(LITE.values()):
        cols[c] = pa.array(lite_cols[order, j], pa.int16())
    for j, c in enumerate(TAXA):
        cols[c] = pa.array(taxa_cols[order, j], pa.int32())
    table = pa.table(cols)
    assert list(table.column_names) == ["molecule_key"] + list(EVIDENCE)
    out = LOCAL_TABLE
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out)
    doc = {"file": out.name, "rows": table.num_rows, "columns": list(EVIDENCE), **counts,
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bytes": out.stat().st_size, "git_commit": git_commit(),
           "seconds": round(time.time() - t0, 1)}
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1) + "\n")
    meta = out.parent / "dataset-metadata.json"
    if not meta.exists():
        meta.write_text(json.dumps({"title": "mass-spec-poolprior", "id": "deanodotdotdot/mass-spec-poolprior", "licenses": [{"name": "other"}]}, indent=1) + "\n")
    log(f"wrote {out}: {table.num_rows:,} rows, {doc['bytes'] / 1e6:.1f} MB ({doc['seconds']} s)")


if __name__ == "__main__":
    main()
