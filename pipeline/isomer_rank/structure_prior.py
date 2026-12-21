"""The structure columns of a candidate: Ertl's natural-product-likeness (RDKit Contrib `NP_Score`) and the
synthetic-accessibility score (RDKit Contrib `SA_Score`), the two columns of the archive's `poolstruct` selection
(legacy-pipeline/predict/scorers/poolprior.py) that read +0.031 on CASMI 2022's new molecules there. Computed per
distinct SMILES; NaN for a SMILES RDKit cannot read or a score that raises.

The ranking stage's scorer `np` (weight `np` of a set: the set ranker-glacier-fragments-analogues-nplike) is
TERM_RULE: w_np times the candidate's natural-product-likeness on the shortlisted rows only, added to the prior after the
shortlist is drawn (so the shortlist does not move), 0 on every other row (`term`).

Both models ship inside RDKit's wheel (rdkit/Contrib/NP_Score/publicnp.model.gz, rdkit/Contrib/SA_Score/fpscores.pkl.gz),
so nothing is downloaded and the Kaggle notebook's RDKit wheel carries them. The experiment that reads them as terms of
the prior: pipeline/results/isomer_rank/structure_prior.md.

  .venv/bin/python -I pipeline/isomer_rank/structure_prior.py SMILES ...     # print np and sa of each
  .venv/bin/python -I pipeline/isomer_rank/structure_prior.py build-sidecar --source FILE --out FILE [--by smiles|key] [--dtype float32|float16] [--processes N]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from pipeline.formula_to_isomer.structures import standardize_smiles  # noqa: E402,F401 (re-exported opt-in helper)

CHUNK = 2000  # SMILES per worker task
TERM_RULE = ("w_np * natural-product-likeness (RDKit Contrib NP_Score, Ertl et al. 2008) of each shortlisted candidate, added to the prior once the "
             "shortlist is drawn; a shortlisted SMILES without a value takes its molecule's mean over the shortlist; 0 on every row beyond the shortlist")
_NP = None
_SA = None


def _contrib(name: str):
    from rdkit import RDConfig
    d = os.path.join(RDConfig.RDContribDir, name)
    if not os.path.isdir(d):
        raise RuntimeError(f"RDKit's Contrib directory {d} is missing: this RDKit does not ship {name}")
    if d not in sys.path:
        sys.path.append(d)


def _models():
    global _NP, _SA
    if _NP is None:
        _contrib("NP_Score")
        _contrib("SA_Score")
        import npscorer
        import sascorer
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            _NP = (npscorer, npscorer.readNPModel())
            sascorer.readFragmentScores()
        _SA = sascorer
    return _NP, _SA


def one(smiles: str, sa: bool = True, standardize: bool = False) -> tuple[float, float]:
    """(np, sa) of one SMILES; NaN where RDKit cannot read it or a score raises (sa NaN too when not asked for).
    When `standardize=True` (opt-in), neutralizes and canonicalizes tautomers via `standardize_smiles` before scoring."""
    from rdkit import Chem, RDLogger
    (npscorer, model), sascorer = _models()
    RDLogger.DisableLog("rdApp.*")
    if standardize and isinstance(smiles, str) and smiles:
        smiles = standardize_smiles(smiles)
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return float("nan"), float("nan")
    try:
        np_ = float(npscorer.scoreMol(mol, model))
    except Exception:
        np_ = float("nan")
    s = float("nan")
    if sa:
        try:
            s = float(sascorer.calculateScore(mol))
        except Exception:
            s = float("nan")
    return np_, s


def _chunk(smiles: list[str], sa: bool = True, standardize: bool = False) -> np.ndarray:
    return np.array([one(s, sa, standardize=standardize) for s in smiles], np.float64).reshape(-1, 2)


def _chunk_np(smiles: list[str]) -> np.ndarray:
    return _chunk(smiles, False, False)


def _chunk_std(smiles: list[str]) -> np.ndarray:
    return _chunk(smiles, True, True)


def _chunk_np_std(smiles: list[str]) -> np.ndarray:
    return _chunk(smiles, False, True)


def columns(smiles, processes: int = 1, sa: bool = True, standardize: bool = False) -> np.ndarray:
    """(n, 2) float64: np and sa of each SMILES (sa NaN unless asked for: the stage reads np only), each distinct SMILES
    computed once, on `processes` spawn worker processes (safe after CUDA/thread initialization)."""
    smiles = list(smiles)
    uniq = list(dict.fromkeys(smiles))
    if processes <= 1 or len(uniq) < CHUNK:
        vals = _chunk(uniq, sa, standardize=standardize)
    else:
        parts = [uniq[i:i + CHUNK] for i in range(0, len(uniq), CHUNK)]
        fn = (_chunk_std if sa else _chunk_np_std) if standardize else (_chunk if sa else _chunk_np)
        with ProcessPoolExecutor(processes, mp_context=mp.get_context("spawn")) as ex:
            vals = np.concatenate(list(ex.map(fn, parts)))
    at = {s: i for i, s in enumerate(uniq)}
    return vals[[at[s] for s in smiles]] if smiles else np.zeros((0, 2))


def lookup_sidecar(path, keys=None, smiles=None) -> tuple[np.ndarray, np.ndarray, str]:
    """Vectorized lookup of precomputed `np_score` from a parquet sidecar keyed by `smiles` and/or `key`.
    Returns `(values_f64, found_mask, matched_by)`. Null keys/SMILES never match; stored NaN for matched entries is preserved."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: NP_Score sidecar file does not exist")
    names = pq.read_schema(path).names
    if "np_score" not in names:
        raise ValueError(f"{path}: sidecar must contain an 'np_score' column (found {names})")
    if "smiles" in names and smiles is not None:
        match_col = "smiles"
        q_raw = smiles
    elif "key" in names and keys is not None:
        match_col = "key"
        q_raw = keys
    elif "smiles" in names:
        raise ValueError(f"{path}: sidecar is keyed by 'smiles' but no smiles were provided")
    elif "key" in names:
        raise ValueError(f"{path}: sidecar is keyed by 'key' but no keys were provided")
    else:
        raise ValueError(f"{path}: sidecar must contain a 'key' or 'smiles' column (found {names})")
    q_arr = q_raw.cast(pa.large_string()) if isinstance(q_raw, (pa.Array, pa.ChunkedArray)) else pa.array(list(q_raw), pa.large_string())
    if len(q_arr) == 0:
        return np.zeros(0, np.float64), np.zeros(0, bool), match_col
    t = pq.read_table(path, columns=[match_col, "np_score"])
    ref_keys = t.column(match_col).cast(pa.large_string()).combine_chunks()
    ref_vals_col = t.column("np_score").cast(pa.float64()).combine_chunks()
    if ref_keys.null_count:
        keep_ref = pc.invert(pc.is_null(ref_keys))
        ref_keys = pc.filter(ref_keys, keep_ref)
        ref_vals_col = pc.filter(ref_vals_col, keep_ref)
    ref_vals = ref_vals_col.to_numpy(zero_copy_only=False)
    idx = pc.fill_null(pc.index_in(q_arr, value_set=ref_keys, skip_nulls=True), -1).to_numpy(zero_copy_only=False).astype(np.int64)
    q_not_null = ~pc.is_null(q_arr).to_numpy(zero_copy_only=False)
    found = (idx >= 0) & q_not_null
    values = np.full(len(idx), np.nan, np.float64)
    if found.any():
        values[found] = ref_vals[idx[found]]
    return values, found, match_col


def resolve_np_scores(candidates_path, rows: np.ndarray, keys=None, np_scores=None, processes: int = 1,
                      smiles_loader=None, standardize: bool = False) -> tuple[np.ndarray, dict]:
    """Obtain `NP_Score` values for `rows` of `candidates.parquet` in priority order:
    1. Precomputed `np_score` column directly inside `candidates.parquet`.
    2. Precomputed `--np-scores` parquet sidecar (keyed by `smiles` or `key`), computing via RDKit only for missing rows.
    3. Direct RDKit computation (identical to existing behavior when neither column nor sidecar is present)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = np.asarray(rows, np.int64)
    cand_path = Path(candidates_path) if candidates_path is not None else None
    if cand_path is not None and "np_score" in pq.read_schema(cand_path).names:
        col = pq.read_table(cand_path, columns=["np_score"]).column("np_score").cast(pa.float64()).combine_chunks()
        values = col.to_numpy(zero_copy_only=False)[rows].astype(np.float64, copy=True)
        return values, {"source": "candidates_column", "from_precomputed": int(len(rows)), "computed_rdkit": 0}
    if np_scores is not None:
        sidecar = Path(np_scores)
        if not sidecar.is_file():
            raise FileNotFoundError(f"{sidecar}: NP_Score sidecar file does not exist")
        schema_names = pq.read_schema(sidecar).names
        sm_loaded = None
        if "smiles" in schema_names:
            sm_loaded = np.asarray(smiles_loader(rows), object)
            values, found, match_col = lookup_sidecar(sidecar, keys=keys, smiles=sm_loaded)
        else:
            values, found, match_col = lookup_sidecar(sidecar, keys=keys, smiles=None)
        missing = np.flatnonzero(~found)
        if len(missing):
            sm_miss = sm_loaded[missing] if sm_loaded is not None else np.asarray(smiles_loader(rows[missing]), object)
            values[missing] = columns(sm_miss, processes, sa=False, standardize=standardize)[:, 0]
        return values, {"source": "sidecar", "sidecar": str(sidecar), "matched_by": match_col,
                        "from_precomputed": int(found.sum()), "computed_rdkit": int(len(missing))}
    sm = np.asarray(smiles_loader(rows), object)
    values = columns(sm, processes, sa=False, standardize=standardize)[:, 0]
    return values, {"source": "rdkit", "from_precomputed": 0, "computed_rdkit": int(len(rows))}


def _iter_source_batches(source: Path, need_cols: list[str]):
    """Yield `(ids_list, smiles_list)` chunks from `.arrow`/`.ipc` or `.parquet` without loading the whole file."""
    import pyarrow as pa
    import pyarrow.ipc as ipc
    import pyarrow.parquet as pq
    if source.suffix.lower() in (".arrow", ".ipc", ".feather"):
        with pa.memory_map(str(source), "r") as mm:
            reader = ipc.open_file(mm)
            schema_names = reader.schema.names
            missing = [c for c in need_cols if c not in schema_names]
            if missing:
                raise ValueError(f"{source}: missing column(s) {missing} (found {schema_names})")
            col_indices = [schema_names.index(c) for c in need_cols]
            for bi in range(reader.num_record_batches):
                batch = reader.get_batch(bi).select(col_indices)
                yield [batch.column(c).to_pylist() for c in range(len(need_cols))]
    else:
        pf = pq.ParquetFile(source)
        schema_names = pf.schema_arrow.names
        missing = [c for c in need_cols if c not in schema_names]
        if missing:
            raise ValueError(f"{source}: missing column(s) {missing} (found {schema_names})")
        for rg in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg, columns=need_cols)
            yield [tbl.column(c).to_pylist() for c in need_cols]


def build_sidecar(source, out, processes: int = 1, by: str = "smiles", dtype: str = "float32",
                  chunk_rows: int = 200_000, standardize: bool = False, deduplicate: bool = True, log=print) -> dict:
    """Build a precomputed `np_scores.parquet` sidecar table from `candidates.parquet` or `index.arrow`.

    Streams record batches / row groups directly into a zstd-compressed ParquetWriter (safe for 90M+ row `index.arrow`
    files and empty files alike), deduplicating by `by` (`"smiles"` or `"key"`) when `deduplicate=True` (keeping the
    first non-empty SMILES per key), and computing RDKit `NP_Score` in parallel across `processes`."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    if by not in ("smiles", "key"):
        raise ValueError(f"by {by!r}: must be 'smiles' or 'key'")
    pa_dtypes = {"float16": pa.float16(), "float32": pa.float32(), "float64": pa.float64()}
    np_dtypes = {"float16": np.float16, "float32": np.float32, "float64": np.float64}
    if dtype not in pa_dtypes:
        raise ValueError(f"dtype {dtype!r}: one of {list(pa_dtypes)}")
    t0 = time.time()
    source, out = Path(source), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    need_cols = ["smiles"] if by == "smiles" else ["key", "smiles"]
    chunk_limit = max(1, int(chunk_rows))
    out_schema = pa.schema([(by, pa.large_string()), ("np_score", pa_dtypes[dtype])])
    tmp = out.with_suffix(out.suffix + ".tmp")

    seen: set[str] = set()
    null_smiles_keys: set[str] = set()  # by=="key" entries seen only with empty/null SMILES so far
    buf_ids: list[str] = []
    buf_sm: list[str] = []
    total_rows = 0
    without_val = 0

    def flush(writer: pq.ParquetWriter) -> None:
        nonlocal total_rows, without_val
        if not buf_ids:
            return
        vals = columns(buf_sm, processes=processes, sa=False, standardize=standardize)[:, 0]
        without_val += int((~np.isfinite(vals)).sum())
        total_rows += len(buf_ids)
        cast_vals = vals.astype(np_dtypes[dtype])
        writer.write_table(pa.table({by: pa.array(buf_ids, pa.large_string()),
                                     "np_score": pa.array(cast_vals, pa_dtypes[dtype])}, schema=out_schema))
        buf_ids.clear()
        buf_sm.clear()
        if total_rows >= chunk_limit:
            log(f"  np_scores: {total_rows:,} written ({time.time() - t0:.1f} s)")

    try:
        with pq.ParquetWriter(tmp, out_schema, compression="zstd") as writer:
            for cols in _iter_source_batches(source, need_cols):
                if by == "smiles":
                    for s in cols[0]:
                        if not isinstance(s, str) or not s:
                            continue
                        if deduplicate:
                            if s in seen:
                                continue
                            seen.add(s)
                        buf_ids.append(s)
                        buf_sm.append(s)
                        if len(buf_ids) >= chunk_limit:
                            flush(writer)
                else:
                    for k, s in zip(cols[0], cols[1]):
                        if not isinstance(k, str) or not k:
                            continue
                        has_sm = isinstance(s, str) and len(s) > 0
                        if deduplicate:
                            if k in seen:
                                continue
                            if not has_sm:
                                null_smiles_keys.add(k)
                                continue
                            seen.add(k)
                            null_smiles_keys.discard(k)
                        buf_ids.append(k)
                        buf_sm.append(s if has_sm else "")
                        if len(buf_ids) >= chunk_limit:
                            flush(writer)
            if null_smiles_keys:
                for k in sorted(null_smiles_keys):
                    if k not in seen:
                        buf_ids.append(k)
                        buf_sm.append("")
                        if len(buf_ids) >= chunk_limit:
                            flush(writer)
            flush(writer)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    info = {"source": str(source), "out": str(out), "by": by, "dtype": dtype, "rows": int(total_rows),
            "without_a_value": int(without_val), "standardize": bool(standardize),
            "bytes": int(out.stat().st_size), "seconds": round(time.time() - t0, 2)}
    log(f"wrote {out}: {info['rows']:,} unique {by} entries ({info['dtype']}, {info['bytes'] / 1e6:.2f} MB) in {info['seconds']} s")
    return info


SHARE_RULE = ("each class's share of the prior divided among the molecule's candidates of the class in proportion to exp(w_class * NP-likeness) "
              "(w_class: np_annotated or np_pubchem_only), so that the classes keep their shares exactly; a SMILES without a value takes its "
              "molecule's mean; computed for every candidate, and read by the shortlist's score too when the set says `np_before_shortlist`")


def share_spread(mol: np.ndarray, annotated: np.ndarray, values: np.ndarray, w_annotated: float, w_pubchem_only: float) -> np.ndarray:
    """(n,) the class-share form's spread, exp(w_class * NP) per candidate (score.class_term's `spread`), centred per
    molecule and class for range (a constant per class cancels in the division); NaN values take their molecule's mean."""
    mol = np.asarray(mol, np.int64)
    v = np.asarray(values, np.float64)
    n_mol = int(mol.max()) + 1 if len(mol) else 0
    ok = np.isfinite(v)
    mean = np.divide(np.bincount(mol[ok], v[ok], n_mol), np.bincount(mol[ok], minlength=n_mol), out=np.zeros(n_mol), where=np.bincount(mol[ok], minlength=n_mol) > 0)
    v = np.where(ok, v, mean[mol])
    x = np.where(np.asarray(annotated, bool), float(w_annotated), float(w_pubchem_only)) * v
    code = mol * 2 + np.asarray(annotated, bool)
    mx = np.full(2 * n_mol, -np.inf)
    np.maximum.at(mx, code, x)
    return np.exp(x - mx[code])


def term(mol: np.ndarray, short: np.ndarray, values: np.ndarray, w) -> np.ndarray:
    """(n,) float64, TERM_RULE: `values` the natural-product-likeness of the shortlisted rows `short` (in that order),
    `w` the weight once or per molecule, `mol` each row's molecule code. A NaN value takes the mean of its molecule's
    shortlisted values (0 when none has one); rows beyond the shortlist get 0."""
    mol = np.asarray(mol, np.int64)
    short = np.asarray(short, np.int64)
    v = np.asarray(values, np.float64)
    m = mol[short]
    n_mol = int(mol.max()) + 1 if len(mol) else 0
    ok = np.isfinite(v)
    s = np.bincount(m[ok], v[ok], n_mol)
    c = np.bincount(m[ok], minlength=n_mol)
    mean = np.divide(s, c, out=np.zeros(n_mol), where=c > 0)
    v = np.where(ok, v, mean[m])
    out = np.zeros(len(mol))
    w = np.asarray(w, np.float64)
    out[short] = (float(w) if w.ndim == 0 else w[m]) * v
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "build-sidecar":
        ap = argparse.ArgumentParser(description="Build a precomputed np_scores.parquet sidecar from candidates.parquet or index.arrow")
        ap.add_argument("--source", required=True, help="input candidates.parquet or index.arrow file")
        ap.add_argument("--out", required=True, help="output parquet file path (e.g., np_scores.parquet)")
        ap.add_argument("--by", choices=("smiles", "key"), default="smiles", help="lookup key column (default %(default)s)")
        ap.add_argument("--dtype", choices=("float16", "float32", "float64"), default="float32", help="np_score float dtype (default %(default)s)")
        ap.add_argument("--processes", type=int, default=os.cpu_count() or 1, help="worker processes (default %(default)s)")
        ap.add_argument("--standardize", action="store_true", help="opt-in canonical neutral tautomer SMILES standardization before scoring")
        args = ap.parse_args(sys.argv[2:])
        build_sidecar(args.source, args.out, processes=args.processes, by=args.by, dtype=args.dtype, standardize=args.standardize)
    else:
        for s in sys.argv[1:]:
            print(s, *one(s))
