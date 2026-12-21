"""The index of known structures by molecular formula, built once offline (pipeline/formula_to_isomer/README.md).

Input: the list of known structures, build/pool/pool.parquet (93 M rows; it is read only as a list of structures: its
smiles, molecule_key, tier, cid, literature counts and source flags). Every entry is filed by
pipeline.formula_to_isomer.structures: parsed, its isotope labels stripped, filed under the formula of its neutral
form, given the competition's identity key, or dropped with a reason. Then, within each formula, one entry per competition key:
of the entries sharing (formula key, competition key) the index keeps one structure, preferring a biological entry,
then the larger pmid_count + patent_count, then the lowest non-negative cid, then the SMILES string; the group's
source flags are OR-ed and its counts (pmid_count, patent_count, n_taxa) take the maximum. The row's cid is the kept
entry's own; when that entry is not in PubChem and another of the group is, it is the group's lowest cid, so that a
row shows PubChem membership whenever any of its entries had it. A competition key filed under two different formula
keys keeps both rows (counted in the record).

  .venv/bin/python -I pipeline/formula_to_isomer/index.py [--list build/pool/pool.parquet]
        [--out build/formula_to_isomer/index] [--processes 28] [--chunk-rows 20000]

The work: the list's rows are cut into chunks of --chunk-rows within each row group; each chunk is filed by a worker
process, which writes its own part (parts/part-NNNNN.parquet, with its counts and CPU time in the file's metadata). The
list is sorted by mass and heavy structures cost a hundred times more to key than light ones, so the chunks are handed
out heaviest first (the last row groups first). A part is written to a temporary name and renamed when complete, so a
rerun resumes: it files only the chunks without a part. parts/plan.json pins the list and the chunking a set of parts
belongs to; a rerun with another list, chunk size or version of the filing (PARTS_VERSION, structures.VERSION)
refuses until the parts are deleted. A change to the merge alone bumps VERSION and reuses the parts. When
every part exists, the parts are merged (above), sorted by formula key, and written:

  index.arrow          the index: an uncompressed Arrow IPC file in record batches of BATCH_ROWS rows, sorted by
                       formula_key and then key, to be memory-mapped and sliced by row range
                       (pipeline/formula_to_isomer/lookup.py).
                       Columns (COLUMNS): formula_key (uint64, pipeline.formula.rules.pack_keys), key (the competition's
                       identity key), smiles (the stored SMILES), biological (a biological annotation in the list,
                       read from its column tier == "A"), cid (-1: no entry of the row is in PubChem), pmid_count, patent_count, n_taxa,
                       the source flags (FLAGS), charge (int8: the net formal charge q that was shifted) and labelled
                       (isotope labels were stripped from the stored SMILES)
  formula_keys.npy     the distinct formula keys, sorted (uint64)
  formula_starts.npy   the row where each formula's entries start, and the number of rows last (int64, one longer)
  record.json          the counts (entries read, dropped by reason, filed with a shifted charge, filed with labels
                       stripped, merged, keys under two formulas, rows, formulas), the times, the versions
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula.rules import KEY_LAYOUT  # noqa: E402
from pipeline.formula_to_isomer import INDEX_OUT, KNOWN_STRUCTURES, ROOT  # noqa: E402
from pipeline.formula_to_isomer import structures  # noqa: E402

VERSION = "2"  # 2: a merged row whose kept entry has no cid takes the group's lowest (1: kept the entry's own, -1)
PARTS_VERSION = "1"  # what file_entries writes into a part; parts/plan.json pins it (under "index", as version 1 wrote it)
CHUNK_ROWS = 20_000
BATCH_ROWS = 1_000_000
PROCESSES = 28
FLAGS = ("in_coconut", "in_library", "in_taxonomy", "in_pathway", "in_pubchemlite", "in_chebi", "in_norman", "chebi_id", "drugbank", "hmdb",
         "kegg", "lipidmaps", "metabolights", "metabolomics_workbench")
COUNTS = ("pmid_count", "patent_count", "n_taxa")
LIST_COLUMNS = ["molecule_key", "smiles", "tier", "cid", *COUNTS, *FLAGS]
SCHEMA = pa.schema([("formula_key", pa.uint64()), ("key", pa.large_string()), ("smiles", pa.large_string()), ("biological", pa.bool_()),
                    ("cid", pa.int64()), *[(c, pa.int32()) for c in COUNTS], *[(f, pa.bool_()) for f in FLAGS],
                    ("charge", pa.int8()), ("labelled", pa.bool_())])
COLUMNS = SCHEMA.names
INDEX_FILE, KEYS_FILE, STARTS_FILE, RECORD_FILE, PARTS, PLAN = "index.arrow", "formula_keys.npy", "formula_starts.npy", "record.json", "parts", "plan.json"


# --------------------------------------------------------------------------------------------------------- the parts

def plan_chunks(list_path, chunk_rows: int = CHUNK_ROWS) -> list[tuple[int, int, int]]:
    """(row group, first row, end row) of every chunk, in the list's order: each row group cut into chunks of chunk_rows."""
    md = pq.ParquetFile(list_path).metadata
    return [(g, a, min(a + chunk_rows, md.row_group(g).num_rows))
            for g in range(md.num_row_groups) for a in range(0, md.row_group(g).num_rows, chunk_rows)]


_GROUP = (None, None, None)  # the row group a worker read last: consecutive chunks of a worker usually share it


def _row_group(list_path: str, g: int) -> pa.Table:
    global _GROUP
    if _GROUP[:2] != (list_path, g):
        _GROUP = (list_path, g, pq.ParquetFile(list_path).read_row_group(g, columns=LIST_COLUMNS))
    return _GROUP[2]


def file_entries(t: pa.Table) -> tuple[pa.Table, dict]:
    """The rows of a slice of the list as the index files them (SCHEMA, before merging), and the counts: entries,
    dropped by reason (fails_the_rules also by rule), filed, filed with a shifted charge, filed with labels stripped,
    filed with a competition key other than the list's molecule_key."""
    smiles, list_keys = t.column("smiles").to_pylist(), t.column("molecule_key").to_pylist()
    keep, fkeys, keys, stored, charge, labelled = [], [], [], [], [], []
    c = Counter()
    for i, s in enumerate(smiles):
        f = structures.neutral_form(s)
        if f.drop is None:
            k = structures.competition_key(f.smiles)
            if k is None:
                f = structures.Filed("no_competition_key", 0, f.charge, f.labelled, f.smiles)
        if f.drop is not None:
            c[f"dropped:{f.drop}"] += 1
            if f.rule:
                c[f"dropped:fails_the_rules:{f.rule}"] += 1
            continue
        keep.append(i)
        fkeys.append(f.formula_key)
        keys.append(k)
        stored.append(f.smiles)
        charge.append(f.charge)
        labelled.append(f.labelled)
        c["filed_with_shifted_charge"] += f.charge != 0
        c["filed_with_labels_stripped"] += f.labelled
        c["key_differs_from_list_key"] += k != list_keys[i]
    c["entries"] = len(smiles)
    c["filed"] = len(keep)
    if any(not -128 <= q <= 127 for q in charge):
        raise ValueError(f"a filed entry's charge does not fit int8: {[q for q in charge if not -128 <= q <= 127][:5]}")
    s = t.take(pa.array(keep, pa.int64()))
    cols = {"formula_key": pa.array(fkeys, pa.uint64()), "key": pa.array(keys, pa.large_string()), "smiles": pa.array(stored, pa.large_string()),
            "biological": pc.equal(s.column("tier"), "A"), "cid": s.column("cid").cast(pa.int64())}
    for name in COUNTS:
        cols[name] = s.column(name).cast(pa.int32())
    for name in FLAGS:
        cols[name] = s.column(name).cast(pa.bool_())
    cols["charge"] = pa.array(charge, pa.int8())
    cols["labelled"] = pa.array(labelled, pa.bool_())
    return pa.table(cols, schema=SCHEMA), dict(c)


def write_part(task) -> dict:
    """One chunk: file its entries and write its part (atomically); returns its counts and times."""
    list_path, g, a, b, path = task
    t0, c0 = time.time(), time.process_time()
    t, counts = file_entries(_row_group(list_path, g).slice(a, b - a))
    counts.update({"cpu_s": time.process_time() - c0, "wall_s": time.time() - t0, "row_group": g, "rows": [a, b]})
    t = t.replace_schema_metadata({b"counts": json.dumps(counts).encode()})
    tmp = Path(str(path) + ".tmp")
    pq.write_table(t, tmp, compression="zstd", compression_level=1)
    os.replace(tmp, path)
    return counts


def part_counts(path) -> dict:
    return json.loads(pq.read_schema(path).metadata[b"counts"])


def part_path(out: Path, i: int) -> Path:
    return out / PARTS / f"part-{i:05d}.parquet"


def file_all(list_path: Path, out: Path, processes: int, chunk_rows: int, log=print) -> dict:
    """Every chunk's part, resuming: returns the time spent here and the number of chunks filed now."""
    chunks = plan_chunks(list_path, chunk_rows)
    st = list_path.stat()
    plan = {"list": str(list_path), "list_bytes": st.st_size, "list_mtime_ns": st.st_mtime_ns, "chunk_rows": int(chunk_rows), "chunks": len(chunks),
            "version": {"index": PARTS_VERSION, "structures": structures.VERSION}}
    (out / PARTS).mkdir(parents=True, exist_ok=True)
    plan_file = out / PARTS / PLAN
    if plan_file.exists():
        old = json.loads(plan_file.read_text())
        if old != plan:
            raise RuntimeError(f"{out / PARTS} holds parts of another plan ({old}); delete the directory to start over")
    else:
        plan_file.write_text(json.dumps(plan, indent=1) + "\n")
    for tmp in (out / PARTS).glob("*.tmp"):  # an interrupted write
        tmp.unlink()
    todo = [i for i in range(len(chunks)) if not part_path(out, i).exists()]
    log(f"filing {len(chunks):,} chunks of up to {chunk_rows:,} rows: {len(chunks) - len(todo):,} done before, {len(todo):,} to do on {processes} processes")
    t0 = time.time()
    tasks = [(str(list_path), *chunks[i], str(part_path(out, i))) for i in reversed(todo)]  # heaviest first
    if processes > 1 and len(tasks) > 1:
        from multiprocessing import get_context
        with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as ex:
            progress = Progress(len(tasks), t0, log)
            for fut in as_completed([ex.submit(write_part, task) for task in tasks]):
                progress.add(fut.result())
    else:
        progress = Progress(len(tasks), t0, log)
        for task in tasks:
            progress.add(write_part(task))
    return {"chunks": len(chunks), "chunks_filed_now": len(todo), "wall_s": time.time() - t0}


class Progress:
    """Logs the chunks done, the entries filed and the CPU time, at most once a minute and at the end."""
    def __init__(self, total: int, t0: float, log):
        self.total, self.t0, self.log, self.done, self.entries, self.cpu, self.last = total, t0, log, 0, 0, 0.0, time.time()

    def add(self, counts: dict) -> None:
        self.done += 1
        self.entries += counts["entries"]
        self.cpu += counts["cpu_s"]
        if time.time() - self.last > 60 or self.done == self.total:
            self.last = time.time()
            self.log(f"  {self.done:,} / {self.total:,} chunks, {self.entries:,} entries, {self.cpu / 3600:.2f} CPU-hours, "
                     f"{(time.time() - self.t0) / 60:.1f} min")


# ---------------------------------------------------------------------------------------------------------- the merge

def merge(t: pa.Table) -> tuple[pa.Table, dict]:
    """One row per (formula key, competition key), sorted by formula key and then key (module docstring); and the
    counts of the merge."""
    n = t.num_rows
    if n == 0:
        return SCHEMA.empty_table(), {"groups_with_several_entries": 0, "entries_in_those_groups": 0, "entries_merged_away": 0,
                                      "groups_whose_cid_is_another_entry's": 0, "keys_under_two_or_more_formulas": 0,
                                      "rows_of_keys_under_two_or_more_formulas": 0, "keys_under_two_or_more_formulas_examples": []}
    cid = t.column("cid").to_numpy()
    t = t.append_column("_lit", pa.array(t.column("pmid_count").to_numpy().astype(np.int64) + t.column("patent_count").to_numpy()))
    t = t.append_column("_cid_order", pa.array(np.where(cid >= 0, cid, np.iinfo(np.int64).max)))  # the lowest non-negative cid first
    order = pc.sort_indices(t, sort_keys=[("formula_key", "ascending"), ("key", "ascending"), ("biological", "descending"), ("_lit", "descending"),
                                          ("_cid_order", "ascending"), ("smiles", "ascending")]).to_numpy()
    fk = t.column("formula_key").to_numpy()[order]
    key = t.column("key").take(pa.array(order)).combine_chunks()
    new = np.ones(n, bool)
    new[1:] = (fk[1:] != fk[:-1]) | pc.not_equal(key.slice(1), key.slice(0, n - 1)).to_numpy(zero_copy_only=False)
    starts = np.flatnonzero(new)
    rep = order[starts]
    out = {"formula_key": pa.array(fk[starts]), "key": key.take(pa.array(starts))}
    kept = t.select(["smiles", "cid", "charge", "labelled"]).take(pa.array(rep))
    out["smiles"] = kept.column("smiles").combine_chunks()
    sizes = np.diff(np.r_[starts, n])
    merged = sizes > 1

    def reduce(name, fn):
        return fn.reduceat(t.column(name).to_numpy(zero_copy_only=False)[order], starts)

    out["biological"] = pa.array(reduce("biological", np.logical_or))
    kept_cid = kept.column("cid").to_numpy()
    lowest = np.minimum.reduceat(t.column("_cid_order").to_numpy()[order], starts)  # the group's lowest cid; the sentinel when it has none
    out["cid"] = pa.array(np.where(kept_cid >= 0, kept_cid, np.where(lowest == np.iinfo(np.int64).max, -1, lowest)))
    for name in COUNTS:
        out[name] = pa.array(reduce(name, np.maximum).astype(np.int32))
    for name in FLAGS:
        out[name] = pa.array(reduce(name, np.logical_or))
    out["charge"] = kept.column("charge").combine_chunks()
    out["labelled"] = kept.column("labelled").combine_chunks()
    table = pa.table(out, schema=SCHEMA)
    vc = pc.value_counts(table.column("key"))
    twice = pc.greater(vc.field("counts"), 1)
    examples = pc.filter(vc.field("values"), twice).slice(0, 20).to_pylist()
    counts = {"groups_with_several_entries": int(merged.sum()), "entries_in_those_groups": int(sizes[merged].sum()),
              "entries_merged_away": int(n - len(starts)),
              "groups_whose_cid_is_another_entry's": int(((kept_cid < 0) & (lowest != np.iinfo(np.int64).max)).sum()),
              "keys_under_two_or_more_formulas": int(pc.sum(twice).as_py() or 0),
              "rows_of_keys_under_two_or_more_formulas": int(pc.sum(pc.filter(vc.field("counts"), twice)).as_py() or 0),
              "keys_under_two_or_more_formulas_examples": examples}
    return table, counts


def write_index(table: pa.Table, out: Path) -> tuple[np.ndarray, np.ndarray]:
    """index.arrow (record batches of BATCH_ROWS rows), formula_keys.npy and formula_starts.npy; returns the last two."""
    fk = table.column("formula_key").to_numpy()
    if (fk[1:] < fk[:-1]).any():
        raise RuntimeError("the index is not sorted by formula key")
    first = np.r_[True, fk[1:] != fk[:-1]] if len(fk) else np.zeros(0, bool)
    keys = fk[first].astype(np.uint64)
    starts = np.r_[np.flatnonzero(first), len(fk)].astype(np.int64)
    tmp = out / (INDEX_FILE + ".tmp")
    with pa.OSFile(str(tmp), "wb") as sink, pa.ipc.new_file(sink, SCHEMA) as writer:
        for batch in table.to_batches(max_chunksize=BATCH_ROWS):
            writer.write_batch(batch)
    os.replace(tmp, out / INDEX_FILE)
    np.save(out / KEYS_FILE, keys)
    np.save(out / STARTS_FILE, starts)
    return keys, starts


def git_commit() -> str | None:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def build(list_path=KNOWN_STRUCTURES, out=INDEX_OUT, processes: int = PROCESSES, chunk_rows: int = CHUNK_ROWS, log=print) -> dict:
    """The index under `out` from the list at `list_path` (module docstring); returns the record."""
    import rdkit
    t0 = time.time()
    list_path, out = Path(list_path).resolve(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / RECORD_FILE).unlink(missing_ok=True)  # written last: its presence marks a complete index
    filing = file_all(list_path, out, processes, chunk_rows, log)
    n_chunks = filing["chunks"]
    t1 = time.time()
    log("merging the parts")
    paths = [part_path(out, i) for i in range(n_chunks)]
    totals, cpu, part_wall = Counter(), 0.0, []
    for p in paths:
        c = part_counts(p)
        cpu += c.pop("cpu_s")
        part_wall.append(c.pop("wall_s"))
        c.pop("row_group"), c.pop("rows")
        totals.update(c)
    parts = pa.concat_tables([pq.read_table(p).replace_schema_metadata(None) for p in paths]) if paths else SCHEMA.empty_table()
    if parts.num_rows != totals["filed"]:
        raise RuntimeError(f"the parts hold {parts.num_rows:,} rows, their counts say {totals['filed']:,}")
    table, merged = merge(parts)
    del parts
    log(f"  {table.num_rows:,} rows after merging; writing {out / INDEX_FILE}")
    keys, starts = write_index(table, out)
    per_formula = np.diff(starts)
    dropped = {r: int(totals.get(f"dropped:{r}", 0)) for r in structures.DROP_REASONS}
    record = {
        "index": "known structures by the formula of their neutral form, one row per (formula key, competition key)",
        "list": {"path": str(list_path.relative_to(ROOT)) if list_path.is_relative_to(ROOT) else str(list_path),
                 "rows": int(pq.ParquetFile(list_path).metadata.num_rows), "bytes": list_path.stat().st_size},
        "config": {"chunk_rows": int(chunk_rows), "processes": int(processes), "batch_rows": BATCH_ROWS,
                   "filing": "parse; drop several components; strip isotope labels (isotope 0, SMILES re-written) only on a labelled entry; "
                             "formula of the neutral form H' = H - q, the structure unedited; drop outside the ten elements, H' < 0, a count over the key, "
                             "failing rules.valid; the competition key of the stored SMILES (the scorer's recipe); drop without a key",
                   "merge": "one row per (formula_key, key): keep the biological entry, then the larger pmid_count + patent_count, then the lowest "
                            "non-negative cid, then the SMILES; flags OR-ed, pmid_count, patent_count and n_taxa the maximum; the kept entry's smiles, "
                            "charge and labelled; its cid, or the group's lowest cid when it has none"},
        "counts": {"entries_read": int(totals["entries"]), "dropped": dropped, "dropped_total": int(sum(dropped.values())),
                   "fails_the_rules_by_rule": {r: int(totals.get(f"dropped:fails_the_rules:{r}", 0)) for r in ("carbon", "parity", "rdbe")},
                   "filed": int(totals["filed"]), "filed_with_shifted_charge": int(totals["filed_with_shifted_charge"]),
                   "filed_with_labels_stripped": int(totals["filed_with_labels_stripped"]),
                   "key_differs_from_list_key": int(totals["key_differs_from_list_key"]),
                   "key_differs_from_list_key_share": round(totals["key_differs_from_list_key"] / max(totals["filed"], 1), 5),
                   **merged,
                   "rows": int(table.num_rows), "rows_biological": int(pc.sum(table.column("biological")).as_py() or 0),
                   "rows_with_shifted_charge": int(pc.sum(pc.not_equal(table.column("charge"), 0)).as_py() or 0),
                   "rows_labelled": int(pc.sum(table.column("labelled")).as_py() or 0),
                   "formulas": int(len(keys)),
                   "rows_per_formula": {"median": float(np.median(per_formula)) if len(keys) else None,
                                        "p90": float(np.percentile(per_formula, 90)) if len(keys) else None,
                                        "max": int(per_formula.max()) if len(keys) else None}},
        "timing": {"wall_s_total": round(time.time() - t0, 1), "wall_s_filing_this_run": round(filing["wall_s"], 1),
                   "chunks": n_chunks, "chunks_filed_this_run": filing["chunks_filed_now"],
                   "cpu_s_filing": round(cpu, 1), "cpu_hours_filing": round(cpu / 3600, 2),
                   "slowest_chunk_wall_s": round(max(part_wall), 1) if part_wall else None, "wall_s_merge": round(time.time() - t1, 1)},
        "versions": {"index": VERSION, "structures": structures.VERSION, "key_layout": KEY_LAYOUT, "rdkit": rdkit.__version__, "pyarrow": pa.__version__},
        "git_commit": git_commit(),
        "files": [INDEX_FILE, KEYS_FILE, STARTS_FILE, RECORD_FILE],
    }
    (out / RECORD_FILE).write_text(json.dumps(record, indent=1) + "\n")
    log(json.dumps(record["counts"], indent=1))
    log(f"wrote {out}: {table.num_rows:,} rows under {len(keys):,} formulas in {record['timing']['wall_s_total'] / 60:.1f} min")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list", default=str(KNOWN_STRUCTURES), help="the list of known structures (default %(default)s)")
    ap.add_argument("--out", default=str(INDEX_OUT), help="the index directory (default %(default)s: this checkout's build/, not the shared index the stage reads)")
    ap.add_argument("--processes", type=int, default=PROCESSES, help="worker processes (default %(default)s)")
    ap.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS, help="rows per chunk of work (default %(default)s)")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # the progress lines reach a log file as they are written
    build(a.list, a.out, a.processes, a.chunk_rows)


if __name__ == "__main__":
    main()
