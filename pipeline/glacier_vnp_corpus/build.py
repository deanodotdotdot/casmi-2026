"""CPU build of the Track Y2 structure table: COCONUT parents -> 1-step children -> deduplicated, leak-free selection.

Stages (each resumable; outputs under build/w16b_y2_glacier_vnp_corpus/):
  parents    COCONUT rows of build/pool/pool.parquet, 150-1,200 Da, stereo-free single neutral component; minus the
             ban sets (pool key and recomputed IK14); one row per IK14; minus every parent with Morgan-2048 T >= 0.72
             to an evaluation molecule or to a pair-pack validation molecule            -> parents.parquet
  enumerate  `derivatives.enumerate_parent` over every parent, k_max ranked children each -> enum/chunk_*.parquet
  select     drop banned / protected / MA-0B children (plain IK14), children that are known molecules (any COCONUT
             IK14 or a reference-library key: they already have spectra; kept as known edges), deduplicate by child
             IK14 (best link: lowest accept rank, then family order, then highest support), drop T >= 0.72 children,
             order by (lowest accept rank over parents, stable IK14 hash) and take the first N; competition keys
             (tautomer-canonical IK14) are computed for every selected child whose formula equals a banned
             molecule's formula, and hits are replaced from the reserve           -> structures_1m.parquet,
             edges.parquet, known_edges.parquet, build_manifest.json

  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/glacier_vnp_corpus/build.py all
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.glacier_vnp_corpus import common as C
from pipeline.glacier_vnp_corpus import derivatives as D
from pipeline.glacier_vnp_corpus import leakage as L

PARENTS_PQ = C.WORK / "parents.parquet"
ENUM_DIR = C.WORK / "enum"
STRUCTURES_PQ = C.WORK / "structures_1m.parquet"
EDGES_PQ = C.WORK / "edges.parquet"
KNOWN_EDGES_PQ = C.WORK / "known_edges.parquet"
BUILD_MANIFEST = C.WORK / "build_manifest.json"
EVAL_FP_NPY = C.WORK / "exclusion_fp2048.npy"

DEFAULT_N_TARGET = 1_050_000
DEFAULT_RESERVE = 60_000
N_WORKERS = 4
PARENT_CHUNK = 1500

ENUM_SCHEMA = pa.schema([
    ("parent_row", pa.int64()), ("parent_ik14", pa.string()), ("parent_smiles", pa.string()),
    ("child_ik14", pa.string()), ("child_smiles", pa.string()), ("child_formula", pa.string()),
    ("child_formula_key", pa.uint64()), ("exact_mass", pa.float64()), ("n_heavy", pa.int16()),
    ("transform_id", pa.string()), ("family", pa.string()), ("source_type", pa.string()), ("support", pa.float32()),
    ("delta", pa.list_(pa.int16())), ("n_routes", pa.int16()), ("accept_rank", pa.int16()),
    ("tanimoto_to_parent", pa.float32()), ("fp", pa.binary(C.FP_BYTES)),
])


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _worker_init(mmp_path: str, opts: D.EnumOptions) -> None:
    import os

    try:
        os.nice(10)
    except OSError:
        pass
    D.worker_init(mmp_path, opts)


# ------------------------------------------------------------------------------------------------------- exclusion


def exclusion_fingerprints(log=_log) -> tuple[np.ndarray, dict[str, Any]]:
    """Evaluation fingerprints (peer 11,225 rows, rebuilt and verified) + pair-pack validation fingerprints."""
    efp, einfo = L.eval_fingerprints()
    vfp, vinfo = L.pair_pack_validation_fingerprints()
    allfp = np.unique(np.vstack([efp, vfp]), axis=0)
    np.save(EVAL_FP_NPY, allfp, allow_pickle=False)
    np.save(C.WORK / "eval_fp2048.npy", efp, allow_pickle=False)
    np.save(C.WORK / "pairpack_val_fp2048.npy", vfp, allow_pickle=False)
    log(f"exclusion fingerprints: eval {len(efp):,} unique (peer match {einfo['exact_multiset_match']}), "
        f"pair-pack validation {len(vfp):,}, union {len(allfp):,}")
    return allfp, {"eval": einfo, "pairpack_val": vinfo, "union_unique_rows": int(len(allfp)),
                   "eval_fp_sha256": C.sha256_file(C.WORK / "eval_fp2048.npy"),
                   "pairpack_val_fp_sha256": C.sha256_file(C.WORK / "pairpack_val_fp2048.npy"),
                   "exclusion_fp_sha256": C.sha256_file(EVAL_FP_NPY)}


# --------------------------------------------------------------------------------------------------------- parents


def _canon_parent_chunk(task: tuple[list[str], list[str]]) -> list[tuple[str, str, str, str, int, float, bytes]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

    from pipeline.formula import rules

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=C.FP_BITS, includeChirality=False)
    keys, smiles = task
    out = []
    for k, s in zip(keys, smiles):
        got = D.canonical_parent(s)
        if got is None:
            continue
        m, smi = got
        counts = D.neutral_counts(m)
        if counts is None:
            continue
        mass = float(counts @ rules.MASSES)
        if not (C.MIN_MASS <= mass <= C.MAX_MASS):
            continue
        try:
            ik = Chem.MolToInchiKey(m)[:14]
        except Exception:  # noqa: BLE001
            continue
        if not ik:
            continue
        fp = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8), bitorder="big").tobytes()
        out.append((k, ik, smi, rdMolDescriptors.CalcMolFormula(m), int(m.GetNumHeavyAtoms()), mass, fp))
    return out


def stage_parents(bans: dict[str, Any], excl_fp: np.ndarray, log=_log) -> dict[str, Any]:
    t0 = time.time()
    tbl = pq.read_table(C.POOL_PQ, columns=["molecule_key", "smiles", "exact_mass", "in_library"],
                        filters=[("in_coconut", "==", True)])
    df = tbl.to_pandas()
    n_coconut = len(df)
    df = df[df["smiles"].notna() & (df["smiles"].str.len() > 0)]
    df = df[(df["exact_mass"] >= C.MIN_MASS - 1.0) & (df["exact_mass"] <= C.MAX_MASS + 1.0)]
    n_mass = len(df)
    ban_key = df["molecule_key"].astype(str).str[:14].isin(bans["all_ik14"])
    df = df[~ban_key].reset_index(drop=True)
    log(f"COCONUT rows {n_coconut:,}; in mass window {n_mass:,}; banned pool key {int(ban_key.sum()):,}")
    keys, smis = df["molecule_key"].astype(str).tolist(), df["smiles"].astype(str).tolist()
    step = 4000
    tasks = [(keys[i : i + step], smis[i : i + step]) for i in range(0, len(keys), step)]
    rows: list[tuple] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=get_context("spawn"),
                             initializer=_worker_init, initargs=(str(C.MMP_LIB_JSON), D.EnumOptions())) as ex:
        for part in ex.map(_canon_parent_chunk, tasks):
            rows.extend(part)
    in_lib = dict(zip(df["molecule_key"].astype(str), df["in_library"].astype(bool)))
    p = pd.DataFrame(rows, columns=["parent_key", "parent_ik14", "parent_smiles", "parent_formula", "n_heavy", "exact_mass", "fp"])
    n_canon = len(p)
    ban_ik = p["parent_ik14"].isin(bans["all_ik14"])
    p = p[~ban_ik]
    p = p.sort_values(["parent_ik14", "parent_key"]).drop_duplicates("parent_ik14").reset_index(drop=True)
    n_unique = len(p)
    fp = np.frombuffer(b"".join(p["fp"].tolist()), dtype=np.uint8).reshape(-1, C.FP_BYTES)
    cong = C.congener_mask(fp, excl_fp)
    p = p[~cong].reset_index(drop=True)
    p["parent_in_library"] = p["parent_key"].map(in_lib).fillna(False).astype(bool)
    p.insert(0, "parent_row", np.arange(len(p), dtype=np.int64))
    pq.write_table(pa.Table.from_pandas(p, preserve_index=False), PARENTS_PQ, compression="zstd")
    info = {"n_coconut_rows": int(n_coconut), "n_in_mass_window": int(n_mass), "n_banned_pool_key": int(ban_key.sum()),
            "n_canonical_ok": int(n_canon), "n_banned_recomputed_ik14": int(ban_ik.sum()), "n_unique_ik14": int(n_unique),
            "n_eval_or_val_congener": int(cong.sum()), "n_parents": int(len(p)),
            "n_parents_in_library": int(p["parent_in_library"].sum()), "seconds": round(time.time() - t0, 1)}
    log(f"parents: {info}")
    return info


# ------------------------------------------------------------------------------------------------------- enumerate


def _rows_to_table(rows: list[dict[str, Any]], parents: pd.DataFrame) -> pa.Table:
    cols: dict[str, list] = {f.name: [] for f in ENUM_SCHEMA}
    for r in rows:
        for name in cols:
            cols[name].append(r[name])
    return pa.table(cols, schema=ENUM_SCHEMA)


def stage_enumerate(opts: D.EnumOptions, *, max_parents: int | None = None, log=_log) -> dict[str, Any]:
    t0 = time.time()
    ENUM_DIR.mkdir(parents=True, exist_ok=True)
    p = pq.read_table(PARENTS_PQ, columns=["parent_row", "parent_smiles"]).to_pandas()
    if max_parents is not None:
        p = p.iloc[: int(max_parents)]
    ids, smis = p["parent_row"].tolist(), p["parent_smiles"].tolist()
    tasks = []
    for ci, lo in enumerate(range(0, len(ids), PARENT_CHUNK)):
        path = ENUM_DIR / f"chunk_{ci:04d}.parquet"
        if path.is_file() and path.stat().st_size > 0:
            continue
        tasks.append((ci, ids[lo : lo + PARENT_CHUNK], smis[lo : lo + PARENT_CHUNK]))
    n_chunks = (len(ids) + PARENT_CHUNK - 1) // PARENT_CHUNK
    log(f"enumerate: {len(ids):,} parents in {n_chunks} chunks, {len(tasks)} to run (k_max={opts.k_max})")
    totals: dict[str, int] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=get_context("spawn"),
                             initializer=_worker_init, initargs=(str(C.MMP_LIB_JSON), opts)) as ex:
        futs = [ex.submit(D.enumerate_chunk, t) for t in tasks]
        for f in as_completed(futs):
            cid, rows, st = f.result()
            path = ENUM_DIR / f"chunk_{cid:04d}.parquet"
            tmp = path.with_suffix(".parquet.tmp")
            pq.write_table(_rows_to_table(rows, p), tmp, compression="zstd")
            tmp.replace(path)
            C.atomic_write_json(path.with_suffix(".json"), st)
            for k, v in st.items():
                totals[k] = totals.get(k, 0) + int(v)
            done += 1
            if done % 10 == 0 or done == len(tasks):
                el = time.time() - t0
                log(f"  {done}/{len(tasks)} chunks, {el / 60:.1f} min, eta {el / done * (len(tasks) - done) / 60:.1f} min")
    # totals over every chunk on disk (resumed runs included)
    allst: dict[str, int] = {}
    for jp in sorted(ENUM_DIR.glob("chunk_*.json")):
        import json

        for k, v in json.loads(jp.read_text()).items():
            allst[k] = allst.get(k, 0) + int(v)
    info = {"n_parents": len(ids), "n_chunks": n_chunks, "chunk_size": PARENT_CHUNK, "options": opts.__dict__,
            "counters": allst, "seconds_this_run": round(time.time() - t0, 1)}
    log(f"enumerate done: {allst}")
    return info


# ---------------------------------------------------------------------------------------------------------- select


def _competition_keys(smiles: list[str]) -> list[str]:
    from pipeline.formula_to_isomer import structures

    return [structures.competition_key(s) or "" for s in smiles]


def banned_formulas(bans: dict[str, Any], log=_log) -> tuple[set[str], dict[str, int]]:
    """Molecular formulas of the banned / protected / MA-0B keys that the public pool resolves (molecule_key or its
    IK14 prefix). A selected child whose formula is in this set gets its competition key checked."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    want = sorted(bans["all_ik14"])
    pf = pq.ParquetFile(C.POOL_PQ)
    found: dict[str, str] = {}
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["molecule_key", "smiles"])
        k14 = pc.utf8_slice_codeunits(t.column("molecule_key").cast(pa.string()), 0, 14)
        mask = pc.is_in(k14, value_set=pa.array(want, pa.string()))
        sub = t.filter(mask)
        for k, s in zip(sub.column("molecule_key").to_pylist(), sub.column("smiles").to_pylist()):
            found.setdefault(str(k)[:14], s)
    forms = set()
    for s in found.values():
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            forms.add(rdMolDescriptors.CalcMolFormula(m))
    info = {"n_banned_ik14": len(want), "n_resolved_in_pool": len(found), "n_unresolved": len(want) - len(found),
            "n_banned_formulas": len(forms)}
    log(f"banned formulas: {info}")
    return forms, info


def stage_select(bans: dict[str, Any], excl_fp: np.ndarray, *, n_target: int, reserve: int, log=_log) -> dict[str, Any]:
    t0 = time.time()
    parts = sorted(ENUM_DIR.glob("chunk_*.parquet"))
    cols = [f.name for f in ENUM_SCHEMA if f.name not in ("fp", "parent_smiles", "delta")]
    df = pa.concat_tables([pq.read_table(p, columns=cols) for p in parts]).to_pandas()
    df["row_id"] = np.arange(len(df), dtype=np.int64)
    n_rows = len(df)
    log(f"select: {n_rows:,} enumerated child rows from {len(parts)} chunks")

    # known molecules: any COCONUT IK14 (pool) or a reference-library key
    coco = pq.read_table(C.POOL_PQ, columns=["molecule_key"], filters=[("in_coconut", "==", True)])
    coco_ik = set(pc.utf8_slice_codeunits(coco.column("molecule_key").cast(pa.string()), 0, 14).to_pylist())
    parents_ik = set(pq.read_table(PARENTS_PQ, columns=["parent_ik14"]).column("parent_ik14").to_pylist())
    ref_ik = {k.decode("ascii") for k in np.load(C.REFERENCE_DIR / "keys.npy", allow_pickle=False).tolist()}
    is_banned = df["child_ik14"].isin(bans["all_ik14"])
    is_known = df["child_ik14"].isin(coco_ik | parents_ik) | df["child_ik14"].isin(ref_ik)
    known = df[is_known & ~is_banned]
    pq.write_table(pa.Table.from_pandas(known[["parent_ik14", "child_ik14", "child_smiles", "transform_id", "family",
                                               "source_type", "tanimoto_to_parent"]], preserve_index=False),
                   KNOWN_EDGES_PQ, compression="zstd")
    df = df[~is_banned & ~is_known].reset_index(drop=True)
    log(f"  banned child rows {int(is_banned.sum()):,}; known-molecule child rows {int((is_known & ~is_banned).sum()):,}; "
        f"novel rows {len(df):,}")

    # deduplicate by child IK14: best link = (accept_rank, family order, support), parent count kept
    df["fam_rank"] = df["family"].map(D.FAMILY_RANK).fillna(99).astype(np.int16)
    df["sup_key"] = np.where(df["family"].str.startswith("rxn:"), df["support"], -df["support"])
    df = df.sort_values(["child_ik14", "accept_rank", "fam_rank", "sup_key", "parent_ik14", "row_id"])
    n_par = df.groupby("child_ik14")["parent_ik14"].nunique()
    best = df.drop_duplicates("child_ik14").copy()
    best["n_parents"] = best["child_ik14"].map(n_par).astype(np.int32)
    log(f"  unique novel children {len(best):,}")

    # T >= 0.72 to any evaluation / validation molecule: read fingerprints of the best rows only
    fp = _fingerprints_for_rows(parts, best["row_id"].to_numpy())
    tmax, _ = C.max_tanimoto(fp, excl_fp, tau_stop=C.TAU_CLUSTER, lo_frac=C.TAU_CLUSTER)
    cong = tmax >= C.TAU_CLUSTER
    best = best[~cong].copy()
    fp = fp[~cong]
    log(f"  T >= {C.TAU_CLUSTER} to evaluation/validation: {int(cong.sum()):,} dropped; leak-free unique {len(best):,}")

    # selection order: lowest accept rank first (round robin over parents), then a stable hash of the IK14
    best["hash"] = [D.stable_hash(k) for k in best["child_ik14"]]
    order = np.lexsort((best["hash"].to_numpy(np.uint64), best["accept_rank"].to_numpy()))
    best = best.iloc[order].reset_index(drop=True)
    fp = fp[order]
    pool_n = min(len(best), n_target + reserve)
    if len(best) < n_target:
        raise RuntimeError(f"only {len(best):,} leak-free unique children; target {n_target:,}")
    cand = best.iloc[:pool_n].copy()
    cand_fp = fp[:pool_n]

    # competition keys for children whose formula equals a banned molecule's formula
    forms, finfo = banned_formulas(bans, log=log)
    need = cand["child_formula"].isin(forms).to_numpy()
    idx = np.flatnonzero(need)
    log(f"  competition keys for {len(idx):,} selected-or-reserve children sharing a banned formula ...")
    smis = cand["child_smiles"].to_numpy()[idx].tolist()
    step = 500
    ckeys: list[str] = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=get_context("spawn"),
                             initializer=_worker_init, initargs=(str(C.MMP_LIB_JSON), D.EnumOptions())) as ex:
        for part in ex.map(_competition_keys, [smis[i : i + step] for i in range(0, len(smis), step)]):
            ckeys.extend(part)
    cand["competition_key"] = ""
    cand.loc[cand.index[idx], "competition_key"] = ckeys
    ck_hit = cand["competition_key"].isin(bans["all_ik14"]).to_numpy()
    log(f"  competition-key ban hits: {int(ck_hit.sum())}")
    keep = ~ck_hit
    cand, cand_fp = cand[keep], cand_fp[keep]
    sel = cand.iloc[:n_target].copy()
    sel_fp = cand_fp[:n_target]
    if len(sel) < n_target:
        raise RuntimeError(f"reserve exhausted: {len(sel):,} < {n_target:,}")

    # exact maximum Tanimoto of each selected child (the full eval + validation scan, recorded per row)
    tm_exact, _ = C.max_tanimoto(sel_fp, excl_fp)
    if (tm_exact >= C.TAU_CLUSTER).any():
        raise RuntimeError("selected child with T >= 0.72 (should be impossible)")
    sel["max_tanimoto_to_eval"] = tm_exact.astype(np.float32)

    # final table, sorted by child IK14 so sharding is reproducible; parent SMILES and deltas fetched for these rows
    sel = sel.sort_values("child_ik14").reset_index(drop=True)
    extra = _take_rows(parts, sel["row_id"].to_numpy(), ["parent_smiles", "delta"])
    sel["parent_smiles"] = extra.column("parent_smiles").to_pylist()
    sel["delta"] = extra.column("delta").to_pylist()
    # the parent the enumerator used must be the parent the filter checked: same SMILES, and T < 0.72 when the
    # fingerprint is recomputed from the SMILES written to the table
    pt = pq.read_table(PARENTS_PQ, columns=["parent_ik14", "parent_smiles"]).to_pandas()
    par_smi = dict(zip(pt["parent_ik14"], pt["parent_smiles"]))
    n_par_mismatch = int((sel["parent_ik14"].map(par_smi) != sel["parent_smiles"]).sum())
    if n_par_mismatch:
        raise RuntimeError(f"{n_par_mismatch:,} selected rows carry a parent SMILES that differs from parents.parquet")
    used_par = sorted(set(sel["parent_smiles"]))
    tp, _ = C.max_tanimoto(C.morgan2048_packed(used_par, N_WORKERS), excl_fp)
    if (tp >= C.TAU_CLUSTER).any():
        raise RuntimeError(f"{int((tp >= C.TAU_CLUSTER).sum())} selected parents with T >= 0.72 (should be impossible)")
    out = pd.DataFrame({
        "child_ik14": sel["child_ik14"], "child_smiles": sel["child_smiles"], "child_formula": sel["child_formula"],
        "child_formula_key": sel["child_formula_key"].astype(np.uint64), "exact_mass": sel["exact_mass"],
        "n_heavy": sel["n_heavy"].astype(np.int16),
        "parent_ik14": sel["parent_ik14"], "parent_smiles": sel["parent_smiles"],
        "transform_id": sel["transform_id"], "family": sel["family"], "source_type": sel["source_type"],
        "support": sel["support"].astype(np.float32), "delta": sel["delta"],
        "tanimoto_to_parent": sel["tanimoto_to_parent"].astype(np.float32), "accept_rank": sel["accept_rank"].astype(np.int16),
        "n_parents": sel["n_parents"].astype(np.int32), "competition_key": sel["competition_key"],
        "max_tanimoto_to_eval": sel["max_tanimoto_to_eval"], "pos_simulable": True, "neg_simulable": True,
    })
    out.insert(0, "row", np.arange(len(out), dtype=np.int64))
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), STRUCTURES_PQ, compression="zstd", row_group_size=50_000)

    # all parent -> child edges of the selected children (every parent that produced it)
    chosen = set(out["child_ik14"])
    edges = df[df["child_ik14"].isin(chosen)][["parent_ik14", "child_ik14", "transform_id", "family", "source_type",
                                               "support", "tanimoto_to_parent", "accept_rank", "n_routes"]]
    edges = edges.sort_values(["child_ik14", "parent_ik14", "transform_id"]).reset_index(drop=True)
    pq.write_table(pa.Table.from_pandas(edges, preserve_index=False), EDGES_PQ, compression="zstd")

    info = {
        "n_enumerated_rows": int(n_rows), "n_banned_child_rows": int(is_banned.sum()),
        "n_known_child_rows": int((is_known & ~is_banned).sum()), "n_unique_novel_children": int(len(n_par)),
        "n_eval_val_congener_children": int(cong.sum()), "n_leak_free_unique": int(len(best)),
        "n_selected": int(len(out)), "n_reserve_left": int(len(cand) - len(out)),
        "banned_formula_check": {**finfo, "n_children_checked": int(len(idx)), "n_competition_key_hits": int(ck_hit.sum())},
        "max_tanimoto_to_eval_selected": float(tm_exact.max()),
        "n_parent_smiles_mismatch": n_par_mismatch, "max_tanimoto_to_eval_selected_parents": float(tp.max()),
        "n_edges": int(len(edges)), "n_known_edges": int(len(known)),
        "selected_by_family": {str(k): int(v) for k, v in out["family"].value_counts().items()},
        "selected_by_source_type": {str(k): int(v) for k, v in out["source_type"].value_counts().items()},
        "selected_by_accept_rank": {str(k): int(v) for k, v in out["accept_rank"].value_counts().sort_index().items()},
        "n_distinct_parents_selected": int(out["parent_ik14"].nunique()),
        "mass_quantiles": {q: round(float(out["exact_mass"].quantile(q)), 2) for q in (0.0, 0.1, 0.5, 0.9, 1.0)},
        "tanimoto_to_parent_quantiles": {q: round(float(out["tanimoto_to_parent"].quantile(q)), 3) for q in (0.05, 0.5, 0.95)},
        "seconds": round(time.time() - t0, 1),
    }
    log(f"select done: {len(out):,} children, max T to eval {tm_exact.max():.4f}")
    return info


def _take_rows(parts: list[Path], row_ids: np.ndarray, columns: list[str]) -> pa.Table:
    """The given columns of the given global row ids (rows numbered in chunk order), in the order of `row_ids`."""
    row_ids = np.asarray(row_ids, np.int64)
    order = np.argsort(row_ids, kind="stable")
    want = row_ids[order]
    pieces = []
    base = 0
    for p in parts:
        n = pq.ParquetFile(p).metadata.num_rows
        lo, hi = np.searchsorted(want, base), np.searchsorted(want, base + n)
        if hi > lo:
            t = pq.read_table(p, columns=columns)
            pieces.append(t.take(pa.array(want[lo:hi] - base)))
        base += n
    tab = pa.concat_tables(pieces) if pieces else pa.table({c: [] for c in columns})
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return tab.take(pa.array(inv))


def _fingerprints_for_rows(parts: list[Path], row_ids: np.ndarray) -> np.ndarray:
    """Morgan-2048 bits of the given global row ids (rows numbered in chunk order), read chunk by chunk."""
    want = np.sort(np.asarray(row_ids, np.int64))
    pos = {int(r): i for i, r in enumerate(row_ids)}
    out = np.zeros((len(row_ids), C.FP_BYTES), np.uint8)
    base = 0
    for p in parts:
        t = pq.read_table(p, columns=["fp"])
        n = t.num_rows
        lo, hi = np.searchsorted(want, base), np.searchsorted(want, base + n)
        if hi > lo:
            col = t.column("fp").combine_chunks()
            buf = np.frombuffer(col.buffers()[1], dtype=np.uint8)[col.offset * C.FP_BYTES : (col.offset + n) * C.FP_BYTES].reshape(n, C.FP_BYTES)
            for g in want[lo:hi]:
                out[pos[int(g)]] = buf[int(g) - base]
        base += n
    return out


# ------------------------------------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["parents", "enumerate", "select", "all"])
    ap.add_argument("--n-target", type=int, default=DEFAULT_N_TARGET)
    ap.add_argument("--reserve", type=int, default=DEFAULT_RESERVE)
    ap.add_argument("--k-max", type=int, default=D.DEFAULT_K_MAX)
    ap.add_argument("--max-parents", type=int, default=None, help="enumerate only the first N parents (smoke)")
    args = ap.parse_args(argv)
    C.WORK.mkdir(parents=True, exist_ok=True)
    import json

    man = json.loads(BUILD_MANIFEST.read_text()) if BUILD_MANIFEST.is_file() else {"schema_version": C.SCHEMA_VERSION}
    man["casmi_files_read"] = 0
    man["sealed_1_3_rows_selected"] = 0
    bans = L.ban_sets()
    man["ban_stats"] = bans["stats"]
    excl_fp, einfo = exclusion_fingerprints()
    man["exclusion"] = einfo
    opts = D.EnumOptions(k_max=int(args.k_max))
    if args.stage in ("parents", "all"):
        man["parents"] = stage_parents(bans, excl_fp)
        man["parents"]["sha256"] = C.sha256_file(PARENTS_PQ)
        C.atomic_write_json(BUILD_MANIFEST, man)
    if args.stage in ("enumerate", "all"):
        man["enumerate"] = stage_enumerate(opts, max_parents=args.max_parents)
        C.atomic_write_json(BUILD_MANIFEST, man)
    if args.stage in ("select", "all"):
        man["select"] = stage_select(bans, excl_fp, n_target=int(args.n_target), reserve=int(args.reserve))
        man["files"] = {p.name: {"bytes": p.stat().st_size, "sha256": C.sha256_file(p)}
                        for p in (STRUCTURES_PQ, EDGES_PQ, KNOWN_EDGES_PQ, PARENTS_PQ, EVAL_FP_NPY)}
        C.atomic_write_json(BUILD_MANIFEST, man)
    print(json.dumps({k: man[k] for k in man if k in ("parents", "select")}, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
