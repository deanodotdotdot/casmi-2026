"""PubChem-only isomers to simulate: per formula of the simulated training molecules, the isomers the shipped ranker
confuses most with the formula's own structures, and a few at random (pipeline/docs/isomer-synthetic-data.md).

  .venv/bin/python -I pipeline/glacier/isomers.py select [--index DIR] [--table FILE] [--ranker FILE] [--out DIR]

Per formula group (the formula of a structure of the simulated training table, `simulated_v1`, as the isomer index files
it: structures.neutral_form):

  1. the candidates: the index's structures of the formula with none of the ranking stage's annotation flags, not a
     library molecule, no charge, no isotope label, not a benchmark key or alias, not an anchor;
  2. a seeded random sample of at most SAMPLE of them, and at most ANCHORS of the formula's anchors (its structures in
     the training table) with their simulated spectra at 35 eV (the table's rows, as the trainer read them);
  3. each sampled candidate's score: the highest cosine between its structure and the sampled anchors' spectra, by the
     ranking stage's own arithmetic (isomer_rank/contrastive.cosines, the formula in place of a molecule), with the
     shipped ranker; each sampled anchor's own cosine (its structure against its own spectrum) beside it;
  4. the TOP highest-scoring candidates ("confusion") and RANDOM more at random from the rest of the sample ("random").

Writes <out>/selected.parquet (molecule_key, smiles, formula_key, score, chosen_by, place, outranks_an_anchor, order:
a seeded random order, which bulk.py simulate follows) and the record pipeline/results/glacier/isomers_selection.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.ipc as ipc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank.score import ANNOTATION_FLAGS  # noqa: E402

from pipeline.paths import INPUTS, OUT as BUILD_OUT  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INDEX = INPUTS / "formula_to_isomer" / "index"
TABLE = INPUTS / "simulated_finetune" / "simulated_v1.parquet"
RANKER = INPUTS / "isomer_rank" / "ranker" / "sim67.pt"
EXCLUDE = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "exclude_keys.txt"
ALIASES = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "exclude_alias_keys.txt"
OUT = BUILD_OUT / "glacier" / "isomers"
RECORD = ROOT / "pipeline" / "results" / "glacier" / "isomers_selection.json"
SAMPLE, ANCHORS, TOP, RANDOM, SEED, ENERGY = 256, 4, 48, 16, 0, "35"
WORKERS, THREADS, CHUNK = 8, 4, 256  # the anchors' spectra are embedded by WORKERS processes of THREADS torch threads


_RANKER = None
_NP = None
NP_MIN = 1.0  # the natural-product-likeness floor of a candidate (Ertl's score, RDKit Contrib NP_Score)


def _np_scores(smiles: list[str]) -> np.ndarray:
    """Ertl's natural-product-likeness of each SMILES (NaN when it does not parse), RDKit Contrib's NP_Score model."""
    global _NP
    import os
    from rdkit import Chem, RDConfig, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if _NP is None:
        sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
        import npscorer
        _NP = (npscorer, npscorer.readNPModel(filename=os.path.join(RDConfig.RDContribDir, "NP_Score", "publicnp.model.gz")))
    out = np.full(len(smiles), np.nan, np.float32)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            out[i] = _NP[0].scoreMol(m, _NP[1])
    return out


def np_likeness(keys: pa.ChunkedArray, smiles: pa.ChunkedArray, cache: Path, processes: int) -> np.ndarray:
    """The natural-product-likeness of every candidate, read from `cache` (key, np) where it holds the key and computed
    (and added to it) otherwise."""
    have = {}
    if cache.exists():
        t = pq.read_table(cache)
        have = dict(zip(t.column("key").to_pylist(), t.column("np").to_numpy()))
    ks = keys.to_pylist()
    out = np.array([have.get(k, np.nan) for k in ks], np.float32)
    todo = np.flatnonzero(np.array([k not in have for k in ks]))
    if len(todo):
        sm = smiles.take(pa.array(todo)).to_pylist()
        chunks = [sm[i:i + 5000] for i in range(0, len(sm), 5000)]
        with get_context("spawn").Pool(processes) as pool:
            res = pool.map(_np_scores, chunks, chunksize=1)
        out[todo] = np.concatenate(res) if res else np.zeros(0, np.float32)
        new = pa.table({"key": pa.array([ks[i] for i in todo], pa.string()), "np": pa.array(out[todo], pa.float32())})
        old = pq.read_table(cache) if cache.exists() else None
        pq.write_table(new if old is None else pa.concat_tables([old, new]), cache, compression="zstd")
    return out


def _init_ranker(path: str, threads: int) -> None:
    global _RANKER
    from pipeline.isomer_rank import contrastive
    _RANKER = contrastive.Ranker(path, threads=threads, log=lambda *a: None)


def _embed(chunk: tuple) -> np.ndarray:
    return _RANKER.embed_spectra(*chunk)


def embed_parallel(path: str, inputs: tuple, workers: int, threads: int) -> np.ndarray:
    """The ranker's spectrum embeddings of contrastive.query_inputs-style lists, by `workers` processes of `threads`
    torch threads (the embedding of one spectrum does not depend on the others in its batch beyond float rounding)."""
    n = len(inputs[0])
    chunks = [tuple(x[i:i + CHUNK] for x in inputs) for i in range(0, n, CHUNK)]
    with get_context("spawn").Pool(workers, initializer=_init_ranker, initargs=(path, threads)) as pool:
        out = pool.map(_embed, chunks, chunksize=1)
    return np.concatenate(out) if out else np.zeros((0, 1024), np.float32)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _file(smiles: str) -> int:
    from pipeline.formula_to_isomer.structures import neutral_form
    f = neutral_form(smiles)
    return 0 if f.drop else int(f.formula_key)


def formula_keys(smiles: list[str], processes: int) -> np.ndarray:
    with get_context("spawn").Pool(processes) as pool:
        return np.fromiter(pool.imap(_file, smiles, chunksize=2000), np.uint64, len(smiles))


def keys_in(path: Path) -> set[str]:
    return {x.strip() for x in path.read_text().splitlines() if x.strip()} if path.exists() else set()


def group_rank(groups: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The order that sorts by group then u, and each element's place within its group (0-based), in that order."""
    o = np.lexsort((u, groups))
    g = groups[o]
    start = np.r_[True, g[1:] != g[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(g)), 0))
    return o, np.arange(len(g)) - first


def git_commit() -> str | None:
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def select(a) -> None:
    t0 = time.time()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    # the anchors: the training table's molecules, filed under their formula
    mols = pq.read_table(Path(a.table).with_name(Path(a.table).stem + "_molecules.parquet"), columns=["molecule_key", "smiles"])
    akeys, asmiles = mols.column("molecule_key").to_pylist(), mols.column("smiles").to_pylist()
    afk = formula_keys(asmiles, a.processes)
    ok = afk > 0
    log(f"anchors: {len(akeys):,} training molecules, {int(ok.sum()):,} filed under {len(np.unique(afk[ok])):,} formulas ({time.time() - t0:.0f} s)")
    akeys, afk, asm = np.array(akeys, object)[ok], afk[ok], np.array(asmiles, object)[ok]
    formulas = np.unique(afk)
    if a.limit_formulas:  # a trial: a seeded random subset of the formulas
        formulas = np.sort(rng.choice(formulas, min(a.limit_formulas, len(formulas)), replace=False))
        m = np.isin(afk, formulas)
        akeys, afk, asm = akeys[m], afk[m], asm[m]
    anchor_set = set(akeys.tolist())
    banned = keys_in(Path(a.exclude)) | keys_in(Path(a.aliases))

    # the candidates: the index's PubChem-only structures of those formulas
    r = ipc.open_file(Path(a.index) / "index.arrow")
    fset = pa.array(formulas, pa.uint64())
    parts, scanned = [], 0
    for i in range(r.num_record_batches):
        b = r.get_batch(i)
        scanned += b.num_rows
        m = pc.is_in(b.column("formula_key"), value_set=fset)
        for f in (*ANNOTATION_FLAGS, "in_library", "labelled"):
            m = pc.and_(m, pc.invert(b.column(f)))
        m = pc.and_(m, pc.equal(b.column("charge"), 0))
        if pc.any(m).as_py():
            parts.append(pa.Table.from_batches([b.select(["formula_key", "key", "smiles"])]).filter(m))
    cand = pa.concat_tables(parts)
    out_keys = pa.array(sorted(banned | anchor_set), pa.large_string())
    drop = pc.is_in(cand.column("key"), value_set=out_keys)
    n_banned = int(pc.sum(drop).as_py() or 0)
    cand = cand.filter(pc.invert(drop))
    cfk = cand.column("formula_key").to_numpy()
    per_formula = np.bincount(np.searchsorted(formulas, cfk), minlength=len(formulas))
    log(f"candidates: {cand.num_rows:,} PubChem-only isomers of {int((per_formula > 0).sum()):,} formulas in {scanned:,} index rows "
        f"({n_banned:,} benchmark keys, aliases or anchors left out) ({time.time() - t0:.0f} s)")

    # the natural-product-likeness floor: the test's competitors are natural-product-like (results/glacier/competitors_np_likeness.json)
    t1 = time.time()
    npl = np_likeness(cand.column("key"), cand.column("smiles"), Path(a.out) / "np_likeness.parquet", a.processes)
    n_before = cand.num_rows
    keep_np = np.nan_to_num(npl, nan=-np.inf) >= a.np_min
    cand, npl = cand.filter(pa.array(keep_np)), npl[keep_np]
    cfk = cand.column("formula_key").to_numpy()
    per_formula_np = np.bincount(np.searchsorted(formulas, cfk), minlength=len(formulas))
    log(f"natural-product-likeness >= {a.np_min}: {cand.num_rows:,} of {n_before:,} candidates, of {int((per_formula_np > 0).sum()):,} formulas ({time.time() - t1:.0f} s)")

    # the samples: at most SAMPLE candidates and ANCHORS anchors per formula
    o, place = group_rank(cfk, rng.random(len(cfk)))
    s_idx = np.sort(o[place < a.sample])
    o2, place2 = group_rank(afk, rng.random(len(afk)))
    a_idx = np.sort(o2[place2 < a.anchors])
    a_idx = a_idx[np.isin(afk[a_idx], np.unique(cfk))]  # only the formulas with a candidate left need their anchors' spectra
    s_fk, a_fk = cfk[s_idx], afk[a_idx]
    s_keys = np.array(cand.column("key").take(pa.array(s_idx)).to_pylist(), object)
    s_smiles = np.array(cand.column("smiles").take(pa.array(s_idx)).to_pylist(), object)
    s_np = npl[s_idx]
    a_keys = akeys[a_idx]
    log(f"sampled: {len(s_idx):,} candidates and {len(a_idx):,} anchors ({time.time() - t0:.0f} s)")

    # the anchors' spectra at 35 eV, as the trainer read them
    t = pq.read_table(a.table, columns=["molecule_key", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "variant"],
                      filters=[("variant", "==", ENERGY)])
    pos = {k: i for i, k in enumerate(t.column("molecule_key").to_pylist())}
    rows = np.array([pos[k] for k in a_keys], np.int64)
    t = t.take(pa.array(rows))
    mz_col, it_col = t.column("ms2_mzs").combine_chunks(), t.column("ms2_normalized_intensities").combine_chunks()
    lens = np.diff(mz_col.offsets.to_numpy())
    code = {f: i for i, f in enumerate(formulas.tolist())}
    spectra = {"mol": np.array([code[f] for f in a_fk.tolist()], np.int64), "off": np.r_[0, np.cumsum(lens)].astype(np.int64),
               "mz": mz_col.flatten().to_numpy(zero_copy_only=False).astype(np.float64), "it": it_col.flatten().to_numpy(zero_copy_only=False).astype(np.float64),
               "precursor": t.column("precursor_mz").to_numpy(), "adduct": ["[M+H]+"] * len(a_keys), "instrument": ["QTOF"] * len(a_keys),
               "energies": [[float(ENERGY)]] * len(a_keys)}

    # the rows scored: the sampled candidates, then the sampled anchors themselves (their own cosine)
    row_fk = np.concatenate([s_fk, a_fk])
    row_keys = np.concatenate([s_keys, a_keys])
    row_smiles = np.concatenate([s_smiles, asm[a_idx]])
    row_np = np.concatenate([s_np, np.full(len(a_idx), np.nan, np.float32)])
    row_mol = np.array([code[f] for f in row_fk.tolist()], np.int64)
    o3 = np.argsort(row_mol, kind="stable")  # cosines() wants the rows in molecule order
    row_fk, row_keys, row_smiles, row_mol, row_np = row_fk[o3], row_keys[o3], row_smiles[o3], row_mol[o3], row_np[o3]
    is_anchor = o3 >= len(s_idx)
    uk, kc = np.unique(row_keys.astype(str), return_inverse=True)
    first = np.zeros(len(uk), np.int64)
    first[kc[::-1]] = np.arange(len(kc))[::-1]
    smiles_of = lambda codes: [row_smiles[first[c]] for c in codes]  # noqa: E731
    from pipeline.isomer_rank import contrastive
    ranker = contrastive.Ranker(a.ranker, threads=a.processes, log=log)
    t1 = time.time()
    q_path = Path(a.out) / "anchor_embeddings.npy"
    q_keys = Path(a.out) / "anchor_embeddings_keys.parquet"
    cached = q_path.exists() and q_keys.exists() and pq.read_table(q_keys).column("key").to_pylist() == list(a_keys) \
        and json.loads(pq.read_schema(q_keys).metadata[b"ranker"].decode()) == contrastive.sha256(a.ranker)
    if cached:
        q = np.load(q_path)
    else:
        q = embed_parallel(str(a.ranker), contrastive.query_inputs(spectra), a.workers, a.threads)
        np.save(q_path, q)
        pq.write_table(pa.table({"key": pa.array(list(a_keys), pa.string())}).replace_schema_metadata({"ranker": json.dumps(contrastive.sha256(a.ranker))}), q_keys)
    log(f"{len(q):,} anchor spectra embedded by {a.workers} processes of {a.threads} threads in {time.time() - t1:.0f} s")
    res = contrastive.cosines(ranker, row_mol, kc, smiles_of, spectra, len(formulas), processes=a.processes, pairs=True, query_vectors=q, log=log)
    po, pcos = res["pair_offsets"], res["pair_cosine"]
    best = np.array([np.nanmax(pcos[po[i]:po[i + 1]]) if po[i + 1] > po[i] and np.isfinite(pcos[po[i]:po[i + 1]]).any() else np.nan for i in range(len(row_mol))])
    # each anchor's own cosine: its spectrum is its place among its formula's sampled anchors (the spectra's order)
    spos = {}
    for j, (f, k) in enumerate(zip(a_fk.tolist(), a_keys.tolist())):
        spos.setdefault(f, []).append(k)
    own = np.full(len(row_mol), np.nan)
    for i in np.flatnonzero(is_anchor):
        p = spos[int(row_fk[i])].index(row_keys[i])
        own[i] = pcos[po[i] + p]
    anchor_best_own = {}
    for i in np.flatnonzero(is_anchor):
        f = int(row_fk[i])
        anchor_best_own[f] = min(anchor_best_own.get(f, np.inf), own[i])  # the weakest anchor's own cosine
    log(f"scored: {res['counts']} ({time.time() - t0:.0f} s)")

    # the choice: per formula the TOP best-scoring candidates, then RANDOM more at random from the rest
    c_i = np.flatnonzero(~is_anchor & np.isfinite(best))
    c_fk, c_score = row_fk[c_i], best[c_i]
    o4, place4 = group_rank(c_fk, -c_score)
    chosen = np.zeros(len(c_i), bool)
    by = np.full(len(c_i), "", object)
    top = o4[place4 < a.top]
    chosen[top], by[top] = True, "confusion"
    rest = o4[place4 >= a.top]
    o5, place5 = group_rank(c_fk[rest], rng.random(len(rest)))
    pick = rest[o5[place5 < a.random]]
    chosen[pick], by[pick] = True, "random"
    sel = c_i[chosen]
    out_rank = np.empty(len(c_i), np.int64)
    out_rank[o4] = place4 + 1
    outranks = np.array([best[i] > anchor_best_own.get(int(row_fk[i]), np.inf) for i in sel])
    order = rng.permutation(len(sel))
    table = pa.table({"molecule_key": pa.array(row_keys[sel].astype(str), pa.string()), "smiles": pa.array(row_smiles[sel].astype(str), pa.string()),
                      "formula_key": pa.array(row_fk[sel], pa.uint64()), "score": pa.array(best[sel], pa.float64()),
                      "chosen_by": pa.array(by[chosen].astype(str), pa.string()), "place": pa.array(out_rank[chosen], pa.int64()),
                      "outranks_an_anchor": pa.array(outranks), "np_likeness": pa.array(row_np[sel], pa.float32()), "order": pa.array(order, pa.int64())})
    table = table.take(pc.sort_indices(table, sort_keys=[("order", "ascending")]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pq.write_table(table, Path(a.out) / "selected.parquet", compression="zstd")
    # every scored row, so that the choice can be made again without scoring again
    pq.write_table(pa.table({"key": pa.array(row_keys.astype(str), pa.string()), "formula_key": pa.array(row_fk, pa.uint64()),
                             "is_anchor": pa.array(is_anchor), "score": pa.array(best, pa.float64()), "own_cosine": pa.array(own, pa.float64()),
                             "np_likeness": pa.array(row_np, pa.float32())}), Path(a.out) / "scored.parquet", compression="zstd")
    a_own = own[is_anchor]
    q = lambda x: [round(float(v), 3) for v in np.nanquantile(x, [0.1, 0.5, 0.9])] if len(x) else None  # noqa: E731
    n_sel = np.bincount(np.searchsorted(formulas, row_fk[sel]), minlength=len(formulas))
    doc = {"what": "PubChem-only isomers to simulate, chosen per formula by what the shipped ranker confuses (pipeline/glacier/isomers.py)",
           "written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "design": "pipeline/docs/isomer-synthetic-data.md",
           "settings": {"sample": a.sample, "anchors": a.anchors, "top": a.top, "random": a.random, "seed": SEED, "energy_ev": float(ENERGY), "ranker": ranker.info(),
                        "np_likeness_floor": a.np_min,
                        "spectra_embedded_by": {"workers": a.workers, "threads": a.threads}},
           "inputs": {"index": str(a.index), "table": str(a.table)},
           "counts": {"anchors": int(len(akeys)), "formulas": int(len(formulas)), "index_rows_scanned": int(scanned), "candidates_before_the_floor": int(n_before),
                      "candidates": int(cand.num_rows), "formulas_with_candidates_before_the_floor": int((per_formula > 0).sum()),
                      "formulas_with_candidates": int((per_formula_np > 0).sum()), "left_out_benchmark_aliases_anchors": n_banned,
                      "candidates_sampled": int(len(s_idx)), "anchors_sampled": int(len(a_idx)), "scored_rows": int(len(row_mol)),
                      "selected": int(len(sel)), "selected_by_confusion": int((by[chosen] == "confusion").sum()), "selected_at_random": int((by[chosen] == "random").sum()),
                      "formulas_with_a_selection": int((n_sel > 0).sum())},
           "candidates_per_formula_quantiles_10_50_90": q(per_formula_np[per_formula_np > 0].astype(float)),
           "np_likeness_quantiles_10_50_90": {"confusion": q(row_np[sel][by[chosen] == "confusion"]), "random": q(row_np[sel][by[chosen] == "random"])},
           "anchor_own_cosine_quantiles_10_50_90": q(a_own),
           "score_quantiles_10_50_90": {"confusion": q(best[sel][by[chosen] == "confusion"]), "random": q(best[sel][by[chosen] == "random"]),
                                        "all_sampled_candidates": q(best[c_i])},
           "selected_that_outrank_the_weakest_anchor_of_their_formula": round(float(outranks.mean()), 4) if len(outranks) else None,
           "file": str(Path(a.out) / "selected.parquet"), "seconds": round(time.time() - t0, 1)}
    Path(a.record).parent.mkdir(parents=True, exist_ok=True)
    Path(a.record).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    log(f"selected {len(sel):,} isomers of {int((n_sel > 0).sum()):,} formulas; record {a.record} ({doc['seconds']} s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--index", default=str(INDEX))
    s.add_argument("--table", default=str(TABLE), help="the simulated training table; <stem>_molecules.parquet beside it")
    s.add_argument("--ranker", default=str(RANKER))
    s.add_argument("--exclude", default=str(EXCLUDE))
    s.add_argument("--aliases", default=str(ALIASES))
    s.add_argument("--out", default=str(OUT))
    s.add_argument("--sample", type=int, default=SAMPLE)
    s.add_argument("--anchors", type=int, default=ANCHORS)
    s.add_argument("--top", type=int, default=TOP)
    s.add_argument("--random", type=int, default=RANDOM)
    s.add_argument("--processes", type=int, default=32)
    s.add_argument("--np-min", type=float, default=NP_MIN, help="the natural-product-likeness floor of a candidate (default %(default)s)")
    s.add_argument("--workers", type=int, default=WORKERS, help="processes embedding the anchors' spectra")
    s.add_argument("--threads", type=int, default=THREADS, help="torch threads of each of them")
    s.add_argument("--limit-formulas", type=int, default=None, help="a trial: a seeded random subset of this many formulas")
    s.add_argument("--record", default=str(RECORD))
    a = ap.parse_args()
    select(a)


if __name__ == "__main__":
    main()
