"""The formula -> isomer stage, per query molecule: the known isomers of its best-scored formulas, read from the index
of known structures (pipeline/formula_to_isomer/index.py; design: pipeline/docs/formula-to-isomers.md).

  .venv/bin/python -I pipeline/formula_to_isomer/stage.py --scores build/formula_to_isomer/tier1/formula_rank \
        --out build/formula_to_isomer/tier1/formula_to_isomer [--cut share|top] [--min-share 1.4e-5] [--top N]
        [--index build/formula_to_isomer/index]

Input: the scoring stage's output directory (contract scores/v1, pipeline/formula_rank/README.md), read through
pipeline.formula_rank.stage.read_scores, which checks it: molecule_id, formula_key and llr of scores.parquet, and
molecules.parquet and record.json beside it.

The walk (the decisions of 10 November 2026): per molecule, the formulas with a score are walked in ORDER (llr
descending, then formula_key ascending), and those that have at least one entry in the index are handed on until the
cut ends the walk. A formula without an entry is passed over and does not count; a formula without a score (llr NaN)
is not ranked. When the scores were restricted to a list of formula keys, that list must be this index's
formula_keys.npy (compared by SHA-256): otherwise a formula with an entry could have gone unscored.

The posterior and the confidence (posterior.py; since stage version 3). Every scored formula with an entry gets a
posterior: its number of known structures times exp(A * llr), over the same summed for the molecule. The molecule's
confidence is the posterior on the formulas handed on: the probability that the answer's formula is among them, if the
answer is a known structure of a scored formula. Both are written under either cut.

The cut by share (--cut share; the default since 12 November 2026, posterior.RULE). The walk stops at the first formula
whose posterior per known structure is below --min-share; the molecule's first formula with an entry is always handed
on, and `top` (default 100 under this cut) is the most. Decisive scores give few formulas, flat scores many.

The fixed cut (--cut top; the default until then). The walk stops after `top` formulas with an entry (default 20):
exactly `top`, or every scored formula with an entry when a molecule has fewer.

Every entry filed under a formula handed on is a candidate: no mass window, no filter by source, no generated
structure, no ranking and no deduplication beyond the index's own (one row per competition key within a formula).

Output (contract candidates/v1), under --out:
  candidates.parquet  one row per (molecule, formula handed on, entry of the index under it), in molecule_id order,
                      then by formula_rank, then the index's order (competition key): molecule_id, formula_key,
                      formula_rank (int32, 1 to top: the formula's place in the cut), formula_llr, and the index's
                      other columns (index.COLUMNS: key, smiles, biological, cid, pmid_count, patent_count, n_taxa, the
                      source flags, charge, labelled). A molecule without rows has a status that says why
  formulas.parquet    one row per (molecule, formula handed on), in the same order: molecule_id, formula_key,
                      formula_rank, formula_llr, n_entries (the formula's known structures: its candidates) and
                      posterior
  molecules.parquet   one row per molecule of the scores' molecules.parquet, in its order: status (STATUSES), and as
                      there n_formulas (in the enumerator's table), n_scored (rows of scores.parquet) and n_unscored
                      (of those, llr NaN); then n_passed_over (with a score, without an entry, walked past), n_taken
                      (handed on), n_candidates; n_beyond (with a score and an entry, not handed on) and confidence
  record.json         written last: the configuration (top, the order, the cut and its rule, the posterior's A), the
                      inputs (with the spectra file the chain read and its SHA-256, from the scores' record), the
                      index, the counts (by status, scored, unscored, passed over, taken, beyond; the confidence), the
                      timing, the git commit

A reader of candidates/v1 written before stage version 3 finds no formulas.parquet and no n_beyond or confidence
column; the files and columns it knew are unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_rank import stage as scoring  # noqa: E402
from pipeline.formula_to_isomer import INDEX_DIR  # noqa: E402
from pipeline.formula_to_isomer import posterior as post  # noqa: E402
from pipeline.formula_to_isomer.index import COLUMNS, INDEX_FILE, KEYS_FILE, RECORD_FILE, SCHEMA, STARTS_FILE, git_commit  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.paths import writes  # noqa: E402 (one writer per output directory)

# 4: the cut by share is the default (posterior.RULE); --cut top is version 3's default, the fixed cut of TOP formulas
# 3: the posterior over a molecule's formulas (posterior.py): formulas.parquet, n_beyond and confidence per molecule, and the cut
#    by share as an option; candidates.parquet and the default cut are version 2's
# 2: reads the scoring stage's table and cuts over the formulas with a known structure (1: a shortlist with ranks)
VERSION = "4"
CONTRACT = "candidates/v1"
TOP = 20
ORDER = "llr descending, then formula_key ascending; a formula without a score (llr NaN) is not ranked"
CUT = ("the first `top` formulas in that order with at least one entry in the index; a formula without one is passed over "
       "and does not count; exactly `top`, or all when fewer")
CUT_SHARE = ("the same walk, which also stops at the first formula whose posterior per known structure is below `min_share`; the first "
             "formula with an entry is always handed on; at most `top`")
STATUSES = {"full": "top formulas handed on",
            "short": "fewer than top formulas handed on: every scored formula with a known structure",
            "below_share": "fewer than top formulas handed on: the cut by share stopped at a formula below min_share",
            "none_known": "no formula with a score has a known structure",
            "no_usable_spectrum": "no usable spectrum, so no formula has a score",
            "no_formula": "the enumerator wrote no formula for the molecule"}
BATCH_ROWS = 2_000_000  # candidates are written in batches of about this many rows
INDEX_NP_SCORE_FILE = "index_np_score.npy"
CANDIDATE_SCHEMA = pa.schema([("molecule_id", pa.string()), ("formula_key", pa.uint64()), ("formula_rank", pa.int32()), ("formula_llr", pa.float64()),
                              *[SCHEMA.field(c) for c in COLUMNS if c != "formula_key"]])
CANDIDATE_SCHEMA_WITH_NP = pa.schema([*CANDIDATE_SCHEMA, ("np_score", pa.float32())])
FORMULA_SCHEMA = pa.schema([("molecule_id", pa.string()), ("formula_key", pa.uint64()), ("formula_rank", pa.int32()), ("formula_llr", pa.float64()),
                            ("n_entries", pa.int64()), ("posterior", pa.float64())])
MOLECULE_SCHEMA = pa.schema([("molecule_id", pa.string()), ("status", pa.string()), ("n_formulas", pa.int64()), ("n_scored", pa.int64()),
                             ("n_unscored", pa.int64()), ("n_passed_over", pa.int64()), ("n_taken", pa.int32()), ("n_candidates", pa.int64()),
                             ("n_beyond", pa.int64()), ("confidence", pa.float64())])
OUTPUTS = ("candidates.parquet", "formulas.parquet", "molecules.parquet", "record.json")


def walk(codes: np.ndarray, known: np.ndarray, top: int | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cut over rows grouped by molecule (`codes`), each molecule's rows in ORDER: (taken, passed over, rank). A row
    is visited when fewer than `top` formulas with a known structure precede it in its molecule (`top` is an int or a
    per-row int64 array); it is taken when it has one (`known`) and passed over when it has none. `rank` is its place
    among its molecule's formulas with a known structure (meaningful where taken)."""
    k = np.asarray(known, bool).astype(np.int64)
    if len(k) == 0:
        return np.zeros(0, bool), np.zeros(0, bool), np.zeros(0, np.int64)
    cum = np.cumsum(k)
    first = np.r_[True, codes[1:] != codes[:-1]]
    base = np.maximum.accumulate(np.where(first, cum - k, 0))  # the known rows of the molecules before this one
    before = cum - k - base  # the molecule's known rows ahead of this one
    visited = before < top
    return visited & (k == 1), visited & (k == 0), before + k


def walk_share(codes: np.ndarray, known: np.ndarray, shares: np.ndarray, top: int | np.ndarray, min_share: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cut by share over the same rows: (taken, passed over, rank). It is `walk` with one more stop: the walk ends
    at the first formula with a known structure whose share (its posterior per known structure, posterior.share) is
    below `min_share`, unless that formula is the molecule's first with one. Nothing after the stop is visited."""
    taken, passed, rank = walk(codes, known, top)
    if len(rank) == 0:
        return taken, passed, rank
    fail = (taken & (np.asarray(shares, np.float64) < min_share) & (rank > 1)).astype(np.int64)
    cum = np.cumsum(fail)
    first = np.r_[True, codes[1:] != codes[:-1]]
    base = np.maximum.accumulate(np.where(first, cum - fail, 0))  # the failures of the molecules before this one
    stopped = (cum - base) > 0  # this formula, or an earlier one of its molecule, is below the share
    return taken & ~stopped, passed & ~stopped, rank


def read(scores, idx: Index) -> dict:
    """The scoring stage's output as the cut reads it: its record, its molecules, and the formulas with a score in
    ORDER (molecule ids and their codes, formula keys, llr), each with its span in the index and its entry count."""
    scores = Path(scores)
    t = scoring.read_scores(scores, ["molecule_id", "formula_key", "llr"])  # checks the contract
    s_record = json.loads((scores / "record.json").read_text())
    keys_sha = scoring.sha256(idx.path / KEYS_FILE)
    if s_record["config"]["restricted"] and s_record["input"]["restrict_to_sha256"] != keys_sha:
        raise ValueError(f"the scores in {scores} were restricted to {s_record['input']['restrict_to']}, which is not this index's {KEYS_FILE} "
                         f"({idx.path}); re-run pipeline/formula_rank/stage.py with --restrict-to {idx.path / KEYS_FILE}")
    mols = pq.read_table(scores / "molecules.parquet").to_pandas()
    llr = t.column("llr").to_numpy()
    scored = ~np.isnan(llr)
    mid = np.array(t.column("molecule_id").to_pylist(), object)[scored]
    fk = t.column("formula_key").to_numpy()[scored]
    names, code = np.unique(mid, return_inverse=True) if len(mid) else (np.zeros(0, object), np.zeros(0, np.int64))
    unknown = set(names.tolist()) - set(mols.molecule_id)
    if unknown:
        raise ValueError(f"{scores}/scores.parquet holds {len(unknown)} molecules its molecules.parquet does not list; re-run pipeline/formula_rank/stage.py")
    spans = idx.spans(fk)
    return {"record": s_record, "keys_sha256": keys_sha, "molecules": mols, "rows": int(t.num_rows), "names": names, "code": code.ravel(), "mid": mid,
            "fk": fk, "llr": llr[scored], "spans": spans, "n": spans[:, 1] - spans[:, 0]}


def cut(code: np.ndarray, n: np.ndarray, llr: np.ndarray, top: int | np.ndarray, rule: str = "top", min_share: float = post.MIN_SHARE, scale: float = post.A) -> dict:
    """The cut over the rows `read` returns: taken, passed over and rank per formula, and each formula's posterior
    (`scale`: the posterior's A; `top` an int or per-row int64 array)."""
    if rule not in post.RULES:
        raise ValueError(f"cut {rule!r}: one of {post.RULES}")
    p = post.posterior(code, llr, n, scale)
    taken, passed, rank = walk(code, n > 0, top) if rule == "top" else walk_share(code, n > 0, post.share(p, n), top, min_share)
    return {"taken": taken, "passed": passed, "rank": rank, "posterior": p}


def load_index_np_score(path: Path | str, idx: Index, keys_sha: str | None = None) -> tuple[np.ndarray, dict]:
    """Open a row-aligned precomputed `index_np_score.npy` memory-mapped and strictly validate it and its companion
    `.record.json` against `idx`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"{p}: index_np_score.npy does not exist")
    arr = np.load(p, mmap_mode="r", allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 1 or arr.dtype != np.float32:
        raise ValueError(
            f"{p}: expected 1D float32 numpy array, got type={type(arr).__name__} "
            f"shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}"
        )
    if len(arr) != idx.table.num_rows:
        raise ValueError(
            f"{p}: row count mismatch ({len(arr):,} rows in {p.name} != {idx.table.num_rows:,} rows in {idx.path})"
        )
    rec_path = p.with_name(f"{p.stem}.record.json")
    if not rec_path.is_file():
        raise FileNotFoundError(
            f"{rec_path}: companion record file is missing for {p}; "
            "build index_np_score.npy and its .record.json with pipeline/isomer_rank/build_index_np_score.py"
        )
    rec = json.loads(rec_path.read_text())
    if not isinstance(rec, dict):
        raise ValueError(f"{rec_path}: expected JSON object, got {type(rec).__name__}")
    if rec.get("source_index_rows") is None or int(rec["source_index_rows"]) != idx.table.num_rows:
        raise ValueError(
            f"{rec_path}: source_index_rows ({rec.get('source_index_rows')!r}) != index rows ({idx.table.num_rows:,})"
        )
    arrow_file = idx.path / INDEX_FILE
    if arrow_file.is_file():
        got_bytes = arrow_file.stat().st_size
        if rec.get("source_index_bytes") is None or int(rec["source_index_bytes"]) != got_bytes:
            raise ValueError(
                f"{rec_path}: source_index_bytes ({rec.get('source_index_bytes')!r}) != {arrow_file} bytes ({got_bytes:,})"
            )
    idx_rec_file = idx.path / RECORD_FILE
    if idx_rec_file.is_file():
        got_rec_sha = scoring.sha256(idx_rec_file)
        want_rec_sha = rec.get("source_index_record_sha256")
        if not want_rec_sha or want_rec_sha != got_rec_sha:
            raise ValueError(
                f"{rec_path}: source_index_record_sha256 ({str(want_rec_sha)[:12]}...) "
                f"!= {idx_rec_file} ({got_rec_sha[:12]}...)"
            )
    keys_file = idx.path / KEYS_FILE
    if keys_sha is None and keys_file.is_file():
        keys_sha = scoring.sha256(keys_file)
    if keys_sha is not None:
        want_keys_sha = rec.get("source_formula_keys_sha256")
        if not want_keys_sha or want_keys_sha != keys_sha:
            raise ValueError(
                f"{rec_path}: source_formula_keys_sha256 ({str(want_keys_sha)[:12]}...) "
                f"!= index {KEYS_FILE} ({keys_sha[:12]}...)"
            )
    starts_file = idx.path / STARTS_FILE
    if starts_file.is_file():
        got_starts_sha = scoring.sha256(starts_file)
        want_starts_sha = rec.get("source_formula_starts_sha256")
        if not want_starts_sha or want_starts_sha != got_starts_sha:
            raise ValueError(
                f"{rec_path}: source_formula_starts_sha256 ({str(want_starts_sha)[:12]}...) "
                f"!= index {STARTS_FILE} ({got_starts_sha[:12]}...)"
            )
    if rec.get("npy_bytes") is not None:
        got_npy_bytes = p.stat().st_size
        if int(rec["npy_bytes"]) != got_npy_bytes:
            raise ValueError(
                f"{rec_path}: npy_bytes ({rec['npy_bytes']:,}) != {p} bytes ({got_npy_bytes:,})"
            )
    want_npy_sha = rec.get("npy_sha256")
    got_npy_sha = scoring.sha256(p)
    if not want_npy_sha or want_npy_sha != got_npy_sha:
        raise ValueError(
            f"{rec_path}: npy_sha256 ({str(want_npy_sha)[:12]}...) != {p} ({got_npy_sha[:12]}...)"
        )
    info = {
        "path": str(p),
        "rows": int(len(arr)),
        "dtype": str(arr.dtype),
        "record_checked": True,
        "npy_sha256": got_npy_sha,
    }
    return arr, info


def slice_index_np_score(arr: np.ndarray, spans: np.ndarray) -> np.ndarray:
    """Slice row-aligned float32 `np_score` entries for `(start, stop)` spans in order."""
    parts = [arr[int(a):int(b)] for a, b in np.asarray(spans, np.int64).reshape(-1, 2) if b > a]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32, copy=False)


@writes("out")  # another run writing the same directory stops at once (pipeline/paths.py, lock)
def run(scores, out, index=INDEX_DIR, top: int | None = None, log=print, rule: str | None = None, min_share: float = post.MIN_SHARE,
        scale: float = post.A, index_np_score: Path | str | bool | None = None,
        top_high_mw: int | None = None, high_mw_threshold: float = 500.0) -> dict:
    """The stage over a scoring stage's output: candidates.parquet, formulas.parquet, molecules.parquet and record.json
    under `out`; returns the record. `index` is the index directory or an open lookup.Index; `rule` the cut ("share" or
    "top", the fixed cut; None: posterior.RULE, the default); `top` the most formulas handed on per molecule (None:
    posterior.TOP_SHARE under the cut by share, TOP under the fixed cut); `min_share` the cut by share's threshold and
    `scale` the posterior's A; `index_np_score` an optional row-aligned `index_np_score.npy` (None: auto-detect beside
    `index.arrow` if present; False: disable auto-detection); optional `top_high_mw` lifts the formula cap for molecules
    at or above `high_mw_threshold` Da (default 500.0)."""
    t0 = time.time()
    rule = post.RULE if rule is None else rule
    if rule not in post.RULES:
        raise ValueError(f"cut {rule!r}: one of {post.RULES}")
    top = (TOP if rule == "top" else post.TOP_SHARE) if top is None else top
    if isinstance(top, (bool, np.bool_)) or not isinstance(top, (int, np.integer)) or int(top) < 1:
        raise ValueError(f"top {top}: integer >= 1")
    if rule == "share" and not 0.0 <= float(min_share) <= 1.0:
        raise ValueError(f"min_share {min_share}: a probability")
    top = int(top)
    if isinstance(high_mw_threshold, (bool, np.bool_)):
        raise ValueError(f"high_mw_threshold {high_mw_threshold!r}: finite float > 0")
    try:
        hmw_thr = float(high_mw_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"high_mw_threshold {high_mw_threshold!r}: finite float > 0") from exc
    if not np.isfinite(hmw_thr) or hmw_thr <= 0.0:
        raise ValueError(f"high_mw_threshold {high_mw_threshold!r}: finite float > 0")
    if top_high_mw is not None:
        if isinstance(top_high_mw, (bool, np.bool_)) or not isinstance(top_high_mw, (int, np.integer)) or int(top_high_mw) < top:
            raise ValueError(f"top_high_mw {top_high_mw!r}: integer >= top ({top})")
        top_high_mw = int(top_high_mw)
        high_mw_threshold = hmw_thr
    elif hmw_thr != 500.0:
        raise ValueError("high_mw_threshold requires top_high_mw")
    scores, out = Path(scores), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for old in OUTPUTS:  # a previous run's outputs must not survive beside a failed one
        (out / old).unlink(missing_ok=True)
    idx = index if isinstance(index, Index) else Index(index)
    t1 = time.time()
    tbl = read(scores, idx)
    s_record, keys_sha, mols, names, code, mid, fk, llr, spans, n = (tbl[k] for k in ("record", "keys_sha256", "molecules", "names", "code", "mid", "fk", "llr", "spans", "n"))
    np_arr, np_info = None, None
    if index_np_score is True:
        raise ValueError("index_np_score: pass a path to index_np_score.npy, None (auto-detect), or False (disable)")
    if index_np_score is False:
        np_path = None
    elif index_np_score is not None:
        np_path = Path(index_np_score)
    else:
        auto_np = idx.path / INDEX_NP_SCORE_FILE
        np_path = auto_np if auto_np.is_file() else None
    if np_path is not None:
        np_arr, np_info = load_index_np_score(np_path, idx, keys_sha=keys_sha)
    per_mol_top: np.ndarray | None = None
    if top_high_mw is not None and len(code):
        from pipeline.formula import rules as frules
        first_idx = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        mol_mass = np.zeros(len(names), dtype=np.float64)
        mol_mass[code[first_idx]] = frules.mass_of(frules.unpack_keys(fk[first_idx]))
        per_mol_top = np.where(mol_mass >= high_mw_threshold, top_high_mw, top).astype(np.int64)
        top_arg: int | np.ndarray = per_mol_top[code]
    else:
        top_arg = top
    made = cut(code, n, llr, top_arg, rule, min_share, scale)
    taken, passed, rank, posterior = made["taken"], made["passed"], made["rank"], made["posterior"]
    t_lookup = time.time() - t1

    # the candidates, written in batches of whole formulas
    rows = np.flatnonzero(taken)
    cum = np.cumsum(n[rows])
    has_np = np_arr is not None
    out_schema = CANDIDATE_SCHEMA_WITH_NP if has_np else CANDIDATE_SCHEMA
    t_np = 0.0
    with pq.ParquetWriter(out / "candidates.parquet", out_schema, compression="zstd") as writer:
        a = 0
        while a < len(rows):
            b = max(a + 1, int(np.searchsorted(cum, (cum[a - 1] if a else 0) + BATCH_ROWS, "right")))
            r = rows[a:b]
            cand = idx.rows(spans[r])
            if not (np.repeat(fk[r], n[r]) == cand.column("formula_key").to_numpy()).all():
                raise RuntimeError("a candidate's formula key differs from its formula's")
            cols = {"molecule_id": pa.array(np.repeat(mid[r], n[r]).tolist(), pa.string()), "formula_key": cand.column("formula_key"),
                    "formula_rank": pa.array(np.repeat(rank[r], n[r]).astype(np.int32), pa.int32()),
                    "formula_llr": pa.array(np.repeat(llr[r], n[r]), pa.float64())}
            for c in COLUMNS:
                if c != "formula_key":
                    cols[c] = cand.column(c)
            if has_np:
                tn0 = time.time()
                cols["np_score"] = pa.array(slice_index_np_score(np_arr, spans[r]), pa.float32())
                t_np += time.time() - tn0
            writer.write_table(pa.table(cols, schema=out_schema))
            a = b
    del np_arr

    # one row per formula handed on, with its posterior
    pq.write_table(pa.table({"molecule_id": pa.array(mid[rows].tolist(), pa.string()), "formula_key": pa.array(fk[rows], pa.uint64()),
                             "formula_rank": pa.array(rank[rows].astype(np.int32), pa.int32()), "formula_llr": pa.array(llr[rows], pa.float64()),
                             "n_entries": pa.array(n[rows].astype(np.int64), pa.int64()), "posterior": pa.array(posterior[rows], pa.float64())},
                            schema=FORMULA_SCHEMA), out / "formulas.parquet", compression="zstd")

    # one row per molecule, with its status
    per = {"n_passed_over": np.bincount(code, weights=passed, minlength=len(names)),
           "n_taken": np.bincount(code, weights=taken, minlength=len(names)), "n_candidates": np.bincount(code, weights=np.where(taken, n, 0), minlength=len(names)),
           "n_beyond": np.bincount(code, weights=(n > 0) & ~taken, minlength=len(names))}
    conf = post.confidence(code, posterior, taken, len(names))
    pos = {m: i for i, m in enumerate(names.tolist())}
    out_rows = []
    for r in mols.itertuples(index=False):
        i = pos.get(r.molecule_id)
        got = {k: int(v[i]) if i is not None else 0 for k, v in per.items()}
        mol_top = int(per_mol_top[i]) if (per_mol_top is not None and i is not None) else top
        status = ("no_formula" if r.n_formulas == 0 else "no_usable_spectrum" if r.n_spectra_usable == 0 else "none_known" if got["n_taken"] == 0
                  else "full" if got["n_taken"] >= mol_top else "short" if got["n_beyond"] == 0 else "below_share")
        out_rows.append({"molecule_id": r.molecule_id, "status": status, "n_formulas": int(r.n_formulas), "n_scored": int(r.n_scored),
                         "n_unscored": int(r.n_unscored), "n_passed_over": got["n_passed_over"], "n_taken": got["n_taken"], "n_candidates": got["n_candidates"],
                         "n_beyond": got["n_beyond"], "confidence": float(conf[i]) if i is not None else 0.0})
    mt = pa.Table.from_pylist(out_rows, schema=MOLECULE_SCHEMA)
    pq.write_table(mt, out / "molecules.parquet", compression="zstd")

    status = mt.column("status").to_pylist()
    record = {
        "stage": "formula_to_isomer", "contract": CONTRACT, "version": {"stage": VERSION, "index": idx.record["versions"]},
        "config": {"top": top,
                   **({"top_high_mw": top_high_mw, "high_mw_threshold": high_mw_threshold} if top_high_mw is not None else {}),
                   "order": ORDER, "cut": CUT if rule == "top" else CUT_SHARE, "rule": rule, "min_share": float(min_share) if rule == "share" else None,
                   "posterior": {"a": float(scale), "prior": "every known structure equally likely: a formula's share is its number of entries",
                                 "confidence": "the posterior on the formulas handed on", "provenance": post.PROVENANCE},
                   "statuses": STATUSES, "window": None, "source_filter": None, "generated": None, "ranking": None},
        "input": {"scores": str(scores), "scores_git_commit": s_record.get("git_commit"), "scores_version": s_record.get("version"),
                  "scores_restricted": s_record["config"]["restricted"], "scores_restrict_to": s_record["input"]["restrict_to"],
                  # the spectra the chain read, carried forward so that the ranking stage can check it reads the same file
                  "spectra": s_record["input"].get("spectra"), "spectra_sha256": s_record["input"].get("spectra_sha256")},
        "index": {"path": str(idx.path), "rows": idx.record["counts"]["rows"],
                  "formulas": idx.record["counts"]["formulas"], "git_commit": idx.record["git_commit"], "formula_keys_sha256": keys_sha,
                  **({"index_np_score": np_info} if np_info is not None else {})},
        "counts": {"molecules": len(out_rows), "molecules_by_status": {s: status.count(s) for s in STATUSES},
                   "formulas_scored": tbl["rows"], "formulas_unscored": int(tbl["rows"] - len(fk)),
                   "formulas_passed_over": int(passed.sum()), "formulas_taken": int(taken.sum()), "formulas_beyond": int(((n > 0) & ~taken).sum()),
                   "candidates": int(n[taken].sum()), "confidence": scoring.quantiles(mt.column("confidence").to_numpy()),
                   "confidence_mean": float(np.mean(mt.column("confidence").to_numpy())) if len(out_rows) else None,
                   "formulas_taken_per_molecule": scoring.quantiles(mt.column("n_taken").to_numpy()),
                   "candidates_per_molecule": scoring.quantiles(mt.column("n_candidates").to_numpy())},
        "timing_s": {"total": round(time.time() - t0, 1), "lookup": round(t_lookup, 1),
                     **({"np_score": round(t_np, 3)} if has_np else {})},
        "git_commit": git_commit(), "outputs": list(OUTPUTS)}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    c = record["counts"]
    log(f"wrote {out}: {c['candidates']:,} candidates for {c['molecules']:,} molecules from {c['formulas_taken']:,} formulas "
        f"({c['formulas_passed_over']:,} without a known structure passed over; cut {rule}); by status {c['molecules_by_status']}; per molecule median "
        f"{c['candidates_per_molecule']['median']}, p90 {c['candidates_per_molecule']['p90']}; mean confidence {c['confidence_mean']}"
        + (f"; np_score sliced in {t_np:.3f} s" if has_np else "") + f"; {record['timing_s']['total']} s")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", required=True, help="the scoring stage's output directory (pipeline/formula_rank/stage.py --out)")
    ap.add_argument("--out", required=True, help="the output directory")
    ap.add_argument("--index", default=str(INDEX_DIR), help="the index directory (default %(default)s)")
    ap.add_argument("--top", type=int, default=None, help=f"the most formulas with a known structure handed on per molecule (default {post.TOP_SHARE}; {TOP} under --cut top)")
    ap.add_argument("--top-high-mw", type=int, default=None, help="opt-in: larger formula cap for molecules at or above --high-mw-threshold Da (default: disabled)")
    ap.add_argument("--high-mw-threshold", type=float, default=500.0, help="opt-in: neutral mass threshold in Da for --top-high-mw (default %(default)s)")
    ap.add_argument("--cut", choices=post.RULES, default=post.RULE,
                    help="share: stop at the first formula whose posterior per known structure is below --min-share; top: the first --top formulas (default %(default)s)")
    ap.add_argument("--min-share", type=float, default=post.MIN_SHARE, help="the cut by share's threshold (default %(default)s)")
    g_np = ap.add_mutually_exclusive_group()
    g_np.add_argument("--index-np-score", default=None, help="optional row-aligned index_np_score.npy for O(1) NP_Score attachment (default: auto-detect beside index.arrow)")
    g_np.add_argument("--no-index-np-score", action="store_true", help="disable auto-detection of index_np_score.npy beside index.arrow")
    a = ap.parse_args()
    run(a.scores, a.out, a.index, a.top, rule=a.cut, min_share=a.min_share, index_np_score=False if a.no_index_np_score else a.index_np_score,
        top_high_mw=a.top_high_mw, high_mw_threshold=a.high_mw_threshold)


if __name__ == "__main__":
    main()
