"""The pool table: build/pool/pool.parquet, one row per InChIKey first block, sorted by exact mass.

Rows come from two places. The benchmark's pool (build/benchmark/pool.parquet: COCONUT 2.0 and the cleaned
library's molecules, normalised to the scorer's key with a representative SMILES) is taken as is. PubChem
(build/pool/pubchem.parquet) adds every compound whose first block is not there yet, one CID per block (the most
cited, then the lowest CID), keyed by the block itself. Tier-A flags are attached to both kinds of row by CID or by
block; a row is tier A when any flag is set, else tier B.

Run: .venv/bin/python -I pool/build.py   (after pool/pubchem.py; a few minutes)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pool import BUILD, RESULTS, ROOT  # noqa: E402
from pool import sources as S  # noqa: E402

BASE_POOL = ROOT / "build" / "benchmark" / "pool.parquet"
LIBRARY = ROOT / "build" / "clean" / "combined.parquet"
PUBCHEM = BUILD / "pubchem.parquet"
OUT = BUILD / "pool.parquet"
FLAGS = ["in_coconut", "in_library", "in_taxonomy", "in_pathway", "in_pubchemlite", "in_chebi", "in_norman"] + sorted(set(S.IDENTIFIER_TYPES.values()))


def block_runs(t: pa.Table) -> tuple[pa.Table, np.ndarray]:
    """The PubChem table sorted by InChIKey first block (then pmid_count descending, CID ascending) and the start
    index of every block's run: row `starts[i]` is block i's representative (most cited, then lowest CID)."""
    order = pc.sort_indices(t, sort_keys=[("inchikey14", "ascending"), ("pmid_count", "descending"), ("cid", "ascending")])
    t = t.take(order)
    blocks = t.column("inchikey14")
    n = t.num_rows
    first = np.ones(n, bool)
    if n > 1:
        first[1:] = pc.not_equal(blocks.slice(1), blocks.slice(0, n - 1)).to_numpy(zero_copy_only=False)
    return t, np.flatnonzero(first)


def first_per_block(t: pa.Table) -> pa.Table:
    """One PubChem row per InChIKey first block: the highest pmid_count, then the lowest CID."""
    t, starts = block_runs(t)
    return t.take(pa.array(starts))


def flag_by_cid(cids: np.ndarray, members) -> np.ndarray:
    return np.isin(cids, np.fromiter(members, np.int64, len(members)) if not isinstance(members, np.ndarray) else members)


def strings(values) -> pa.Array:
    """A string-typed Arrow array for `is_in` value sets (an empty set would otherwise be null-typed and fail)."""
    return pa.array(sorted(values), pa.string())


def any_per_block(flag: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """OR of a per-row flag over each block's run: a skeleton is linked when any of its CIDs is."""
    return np.logical_or.reduceat(flag, starts) if len(starts) else flag[:0]


def max_per_block(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.maximum.reduceat(values, starts) if len(starts) else values[:0]


def main() -> None:
    t0 = time.time()
    counts = {}
    base = pq.read_table(BASE_POOL, columns=["molecule_key", "inchikey14", "smiles", "exact_mass", "in_coconut", "source"])
    library_keys = set(pq.read_table(LIBRARY, columns=["molecule_key"]).column(0).to_pylist())
    counts["base_rows"] = base.num_rows
    print(f"base pool {base.num_rows:,} rows; library keys {len(library_keys):,}", flush=True)

    pub_all, starts = block_runs(pq.read_table(PUBCHEM))
    counts["pubchem_rows"] = pub_all.num_rows
    counts["pubchem_blocks"] = len(starts)
    print(f"pubchem {pub_all.num_rows:,} rows, {len(starts):,} blocks ({time.time() - t0:.0f}s)", flush=True)

    # tier-A memberships
    taxa = S.taxonomy_links(); pathways = S.pathway_cids(); lite = S.pubchemlite(); norman = S.norman_blocks(); chebi = S.chebi_blocks()
    ids = S.identifier_cids()
    counts["members"] = {"taxonomy_cids": len(taxa), "pathway_cids": len(pathways), "pubchemlite_cids": len(lite), "norman_blocks": len(norman),
                         "chebi_blocks": len(chebi), **{f"{k}_cids": len(v) for k, v in ids.items()}}
    print(f"memberships {counts['members']} ({time.time() - t0:.0f}s)", flush=True)
    lite_blocks = {v["block"] for v in lite.values() if v["block"]}

    # flags per CID row, then any-over-block; counts and the representative row per block
    cid_all = pub_all.column("cid").to_numpy()
    row_flags = {"in_taxonomy": flag_by_cid(cid_all, taxa.keys()), "in_pathway": flag_by_cid(cid_all, pathways), "in_pubchemlite": flag_by_cid(cid_all, lite.keys())}
    for name in sorted(set(S.IDENTIFIER_TYPES.values())):
        row_flags[name] = flag_by_cid(cid_all, ids.get(name, set()))
    n_taxa_rows = np.zeros(len(cid_all), np.int32)
    hit = row_flags["in_taxonomy"]
    n_taxa_rows[hit] = [taxa[c] for c in cid_all[hit]]
    patent_rows = np.zeros(len(cid_all), np.int32)
    hit = row_flags["in_pubchemlite"]
    patent_rows[hit] = [lite[c]["patent"] for c in cid_all[hit]]
    pub = pub_all.take(pa.array(starts))  # the representative rows
    del pub_all
    cid = pub.column("cid").to_numpy()
    block = pub.column("inchikey14")
    pub_flags = {name: any_per_block(f, starts) for name, f in row_flags.items()}
    del row_flags
    pub_flags["in_pubchemlite"] |= pc.is_in(block, value_set=strings(lite_blocks)).to_numpy(zero_copy_only=False)
    pub_flags["in_chebi"] = pc.is_in(block, value_set=strings(chebi)).to_numpy(zero_copy_only=False)
    pub_flags["in_norman"] = pc.is_in(block, value_set=strings(norman)).to_numpy(zero_copy_only=False)
    pub_flags["in_coconut"] = np.zeros(len(cid), bool)
    pub_flags["in_library"] = np.zeros(len(cid), bool)
    n_taxa = max_per_block(n_taxa_rows, starts)
    patent = max_per_block(patent_rows, starts)
    del n_taxa_rows, patent_rows
    # a PubChem block is "in the base pool" when it equals a base row's scorer key or its plain InChIKey block (the two
    # differ for the molecules whose canonical tautomer changes the block); adding it would duplicate that molecule
    base_keys = strings(set(base.column("molecule_key").to_pylist()) | set(k for k in base.column("inchikey14").to_pylist() if k))
    in_base = pc.is_in(block, value_set=base_keys)
    counts["pubchem_blocks_already_in_base"] = int(pc.sum(in_base).as_py())
    print(f"{counts['pubchem_blocks_already_in_base']:,} PubChem blocks already in the base pool ({time.time() - t0:.0f}s)", flush=True)

    # base rows: flags by block (and by the CID of a PubChem row with the same block)
    base_block = base.column("molecule_key")
    pub_by_block = dict(zip(block.to_pylist(), range(len(cid))))  # block -> PubChem row index
    base_idx = np.array([pub_by_block.get(k, pub_by_block.get(k14, -1)) for k, k14 in zip(base_block.to_pylist(), base.column("inchikey14").to_pylist())])
    has_pub = base_idx >= 0
    base_flags = {"in_coconut": base.column("in_coconut").to_numpy(zero_copy_only=False),
                  "in_library": np.array([k in library_keys for k in base_block.to_pylist()])}
    for name in FLAGS[2:]:
        f = np.zeros(base.num_rows, bool)
        f[has_pub] = pub_flags[name][base_idx[has_pub]]
        base_flags[name] = f
    base_flags["in_chebi"] |= pc.is_in(base_block, value_set=strings(chebi)).to_numpy(zero_copy_only=False)
    base_flags["in_norman"] |= pc.is_in(base_block, value_set=strings(norman)).to_numpy(zero_copy_only=False)
    base_flags["in_pubchemlite"] |= pc.is_in(base_block, value_set=strings(lite_blocks)).to_numpy(zero_copy_only=False)
    base_cid = np.where(has_pub, cid[np.maximum(base_idx, 0)], -1)
    base_pmid = np.where(has_pub, pub.column("pmid_count").to_numpy()[np.maximum(base_idx, 0)], 0)
    base_patent = np.where(has_pub, patent[np.maximum(base_idx, 0)], 0)
    base_n_taxa = np.where(has_pub, n_taxa[np.maximum(base_idx, 0)], 0)

    def assemble(keys, smiles, mass, flags, cids, pmid, pat, ntaxa):
        any_flag = np.zeros(len(cids), bool)
        for name in FLAGS:
            any_flag |= flags[name]
        cols = {"molecule_key": pc.cast(keys, pa.large_string()), "smiles": pc.cast(smiles, pa.large_string()), "exact_mass": pc.cast(mass, pa.float64()),
                "tier": pa.array(np.where(any_flag, "A", "B")), "cid": pa.array(cids.astype(np.int64)),
                "pmid_count": pa.array(pmid.astype(np.int32)), "patent_count": pa.array(pat.astype(np.int32)), "n_taxa": pa.array(ntaxa.astype(np.int32))}
        for name in FLAGS:
            cols[name] = pa.array(flags[name])
        return pa.table(cols)

    new = pc.invert(in_base).to_numpy(zero_copy_only=False)
    pub_table = assemble(block, pub.column("smiles"), pub.column("mass"), pub_flags, cid, pub.column("pmid_count").to_numpy(), patent, n_taxa).filter(pa.array(new))
    base_table = assemble(base_block, base.column("smiles"), base.column("exact_mass"), base_flags, base_cid, base_pmid, base_patent, base_n_taxa)
    pool = pa.concat_tables([base_table, pub_table], promote_options="default")
    pool = pool.take(pc.sort_indices(pool, sort_keys=[("exact_mass", "ascending")]))
    pq.write_table(pool, OUT, compression="zstd", row_group_size=1 << 20)
    tier = pool.column("tier").to_numpy(zero_copy_only=False)
    counts["rows"] = pool.num_rows
    counts["tier_A"] = int((tier == "A").sum())
    counts["tier_B"] = int((tier == "B").sum())
    counts["flag_counts"] = {name: int(pc.sum(pool.column(name)).as_py()) for name in FLAGS}
    counts["elapsed_s"] = round(time.time() - t0)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "build_counts.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
