"""Per-spectrum agreement columns ("votes") for the quick screen (the public-comparison round, pc-votes, 7 November 2026).

For every row of the five quick-screen tables, from the per-spectrum cosine between each of the molecule's usable query
spectra (predict.merge.molecule_query's: the spectra with peaks, all of them when none has one) and the candidate's
structure embedding (tier A: the precomputed build/ranker/pool_A_embeddings; any other key, i.e. tier B: its
fingerprint through the ranker's structure tower, rounded through float16, as MergeRanker.tier_b does), with the
per-spectrum rank r_s of the candidate within its list (1 + the number of the list's rows with a strictly larger cosine
for that spectrum; independent of the rows' order):

  vote_top1      share of spectra with r_s == 1
  vote_top5      share of spectra with r_s <= 5
  vote_rank_med  median over spectra of r_s
  vote_spread    (max_s r_s - min_s r_s) / the list's size (rows with an embedding)

The cosine is the raw one (no tier prior), as the tables' ranker_max and ranker_min are; `check` compares them.
No column reads `is_answer` (it is never loaded) and none is a documentation column (the resampled tables' donor rule
does not apply). NaN only where the candidate has no embedding.

  python -I rankers/pc_votes/votes.py embed     # tier-B structure embeddings of every key the tables need
  python -I rankers/pc_votes/votes.py columns   # the five blocks and the agreement check
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BUNDLE = INPUT / "build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df"
TABLES = {
    "t2_ordinary": BUNDLE / "candidates_t2_ordinary/candidates.parquet",
    "t2_resampled": BUNDLE / "candidates_t2_resampled/candidates.parquet",
    "t1_ordinary": INPUT / "build/merge/rerank_t1_top300.parquet",
    "t1_kept": INPUT / "build/merge/rerank_t1_retier_top300.parquet",
    "t1_resampled": INPUT / "build/merge/rerank_t1_retier_resample_top300.parquet",
}
T1_CONDITIONS = ("class1", "class2")  # the conditions the quick screen reads from tier 1
KEEP_IDS = INPUT / "build/rankers/regroup/dev_glacier_clean.txt"
FINAL_SLICE = ROOT / "benchmark/frozen/final_slice_t1.txt"
CHECKPOINT = INPUT / "build/ranker/checkpoints/final/best.pt"
POOL_A = INPUT / "build/ranker/pool_A_embeddings"
FP_T1 = INPUT / "build/ranker/fingerprints/pool_B_t1.parquet"
POOL = INPUT / "build/pool/pool.parquet"
QUERIES = INPUT / "build/benchmark/tier{tier}_queries.parquet"
ANSWERS = INPUT / "build/benchmark/tier{tier}_answers.parquet"
QEMB = INPUT / "build/merge/query_embeddings_t{tier}.npy"
OUT = ROOT / "build/pc_votes"
KEY = ["condition", "molecule_id", "candidate_key"]
COLUMNS = ["vote_top1", "vote_top5", "vote_rank_med", "vote_spread"]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def keep_ids() -> set:
    """The GLACIER-clean dev molecules without the final slice (the screen's suite drops it too; never read here)."""
    keep = set(KEEP_IDS.read_text().split()) - set(FINAL_SLICE.read_text().split())
    assert keep, "no molecules"
    return keep


def table_rows(name: str, cols=KEY) -> pd.DataFrame:
    """The rows the screen reads (tier 1: class1 and class2 of the GLACIER-clean dev molecules; tier 2: every row).
    `is_answer` is never among the columns read."""
    assert "is_answer" not in cols
    df = pd.read_parquet(TABLES[name], columns=list(cols))
    df["molecule_id"] = df["molecule_id"].astype(str)
    df["candidate_key"] = df["candidate_key"].astype(str)
    if name.startswith("t1"):
        df = df[df["condition"].astype(str).isin(T1_CONDITIONS) & df["molecule_id"].isin(keep_ids())].reset_index(drop=True)
    return df


def load_model():
    from ranker.model import PairModel
    model, _ = PairModel.load(CHECKPOINT, "cpu")
    return model


def embed(a) -> None:
    from ranker.embed import PoolEmbeddings, embed_structures, structure_digest
    from ranker.structures import FingerprintSet
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    pa_emb = PoolEmbeddings.read(POOL_A, structure_digest(model))  # refused unless computed by this checkpoint
    keys = set()
    for name in TABLES:
        keys |= set(table_rows(name, ["condition", "molecule_id", "candidate_key"])["candidate_key"])
    need = sorted(k for k in keys if k not in pa_emb.index)
    log(f"{len(keys):,} keys, {len(need):,} without a tier-A embedding")
    t0 = time.time()
    have = pq.read_table(FP_T1, filters=[("molecule_key", "in", need)])
    idx, cnt = have.column("indices").combine_chunks(), have.column("counts").combine_chunks()
    fps = FingerprintSet(have.column("molecule_key").to_pylist(), idx.offsets.to_numpy().astype(np.int64), idx.values.to_numpy().astype(np.uint16),
                         cnt.values.to_numpy().astype(np.uint16), have.column("exact_mass").to_numpy())
    log(f"{len(fps):,} fingerprints from {FP_T1.name} ({time.time() - t0:.0f} s)")
    rest = [k for k in need if k not in fps.index]
    rec = {"keys": len(keys), "without_tier_A_embedding": len(need), "fingerprints_from_t1_cache": len(fps), "fingerprinted_here": len(rest)}
    if rest:
        t0 = time.time()
        import pyarrow.dataset as ds
        pool = ds.dataset(POOL).to_table(columns=["molecule_key", "smiles"], filter=ds.field("molecule_key").isin(rest)).to_pandas()
        pool = pool.drop_duplicates("molecule_key")
        log(f"{len(pool):,} of {len(rest):,} SMILES from the pool ({time.time() - t0:.0f} s)")
        t0 = time.time()
        new = FingerprintSet.compute(list(pool["molecule_key"]), list(pool["smiles"]), len(os.sched_getaffinity(0)))
        log(f"fingerprinted {len(new):,} ({len(new.failures)} failures, {time.time() - t0:.0f} s)")
        rec.update({"smiles_found": int(len(pool)), "fingerprint_failures": len(new.failures)})
        fps = fps.merge(new)
    ok = [k for k in need if k in fps.index]
    t0 = time.time()
    vec = embed_structures(model, fps, ok).astype(np.float16)
    log(f"embedded {len(ok):,} structures ({time.time() - t0:.0f} s)")
    rec.update({"embedded": len(ok), "without_embedding": len(need) - len(ok)})
    np.save(OUT / "tier_b_embeddings.npy", vec)
    pd.DataFrame({"molecule_key": ok}).to_parquet(OUT / "tier_b_embeddings_keys.parquet")
    (OUT / "embed.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(json.dumps(rec))


def query_vectors(tier: int, model) -> dict:
    """{molecule_id: (n_usable, d)}: the shared cache (rankers.regroup.read_only_query_embeddings's check: its length and
    a fresh embedding of its first 64 spectra within 1e-4), then predict.merge.molecule_query's usable spectra."""
    from ranker.score import embed_queries, load_queries
    rq = load_queries(Path(str(QUERIES).format(tier=tier)))
    ids = list(pd.read_parquet(str(ANSWERS).format(tier=tier), columns=["molecule_id"])["molecule_id"].astype(str))
    flat = [s for m in ids for s in rq[m]]
    emb = np.load(str(QEMB).format(tier=tier))
    assert len(emb) == len(flat), (len(emb), len(flat))
    diff = float(np.abs(embed_queries(model, flat[:64], "cpu") - emb[:64]).max())
    assert diff <= 1e-4, diff
    starts = np.r_[0, np.cumsum([len(rq[m]) for m in ids])].astype(int)
    out, n_all, n_use = {}, 0, 0
    for i, m in enumerate(ids):
        v = emb[starts[i]:starts[i + 1]].astype(np.float32)
        has = np.array([len(s["mz"]) > 0 for s in rq[m]])
        use = has if has.any() else np.ones(len(has), bool)
        out[m] = v[use]
        n_all += len(has)
        n_use += int(use.sum())
    log(f"tier {tier}: {len(ids)} molecules, {n_all} spectra, {n_use} usable; fresh sample agrees to {diff:.1e}")
    return out, {"spectra": n_all, "usable": n_use, "sample_max_abs_difference": diff}


def list_votes(q: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, ...]:
    """q (n_s, d) spectra, e (k, d) candidates with an embedding -> the four columns (k,) and the cosines (n_s, k)."""
    sims = q @ e.T  # float32, the merge's arithmetic (spectrum_vectors @ vectors.T)
    k = sims.shape[1]
    srt = np.sort(sims, axis=1)
    # rank = 1 + number of strictly larger values in the row
    rank = np.empty(sims.shape, np.int64)
    for s in range(sims.shape[0]):
        rank[s] = 1 + k - np.searchsorted(srt[s], sims[s], side="right")
    top1 = (rank == 1).mean(axis=0)
    top5 = (rank <= 5).mean(axis=0)
    med = np.median(rank, axis=0).astype(np.float64)
    spread = (rank.max(axis=0) - rank.min(axis=0)) / k
    return top1, top5, med, spread, sims


def columns(a) -> None:
    from ranker.embed import PoolEmbeddings, structure_digest
    model = load_model()
    pa_emb = PoolEmbeddings.read(POOL_A, structure_digest(model))
    bkeys = pq.read_table(OUT / "tier_b_embeddings_keys.parquet").column("molecule_key").to_pylist()
    bvec = np.load(OUT / "tier_b_embeddings.npy")
    bindex = {k: i for i, k in enumerate(bkeys)}
    qv, rec = {}, {"queries": {}, "tables": {}}
    for tier in (1, 2):
        qv[tier], rec["queries"][f"t{tier}"] = query_vectors(tier, model)
    (OUT / "blocks").mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        t0 = time.time()
        tier = int(name[1])
        df = table_rows(name, KEY + ["tier_b", "ranker_max", "ranker_min", "n_spectra"])
        keys = df["candidate_key"].to_numpy()
        apos = np.array([pa_emb.index.get(k, -1) for k in keys])
        bpos = np.array([bindex.get(k, -1) for k in keys])
        d = pa_emb.vectors.shape[1]
        emb = np.full((len(df), d), np.nan, np.float32)
        ina = apos >= 0
        order = np.argsort(apos[ina])
        rows_a = np.flatnonzero(ina)[order]
        emb[rows_a] = np.asarray(pa_emb.vectors[apos[ina][order]], np.float32)
        inb = ~ina & (bpos >= 0)
        emb[inb] = bvec[bpos[inb]].astype(np.float32)
        has = ina | inb
        out = {c: np.full(len(df), np.nan) for c in COLUMNS}
        smax, smin = np.full(len(df), np.nan), np.full(len(df), np.nan)
        nspec = np.zeros(len(df), np.int64)
        for (cond, mid), idx in df.groupby(["condition", "molecule_id"], sort=False, observed=True).indices.items():
            idx = idx[has[idx]]
            if len(idx) == 0:
                continue
            q = qv[tier][str(mid)]
            t1, t5, med, sp, sims = list_votes(q, emb[idx])
            for c, v in zip(COLUMNS, (t1, t5, med, sp)):
                out[c][idx] = v
            smax[idx], smin[idx] = sims.max(axis=0), sims.min(axis=0)
            nspec[idx] = len(q)
        blk = df[KEY].copy()
        for c in COLUMNS:
            blk[c] = out[c].astype(np.float64)
        assert np.isfinite(blk[COLUMNS].to_numpy()[has]).all()
        blk.to_parquet(OUT / "blocks" / f"{name}.parquet", index=False)
        dm, dn = np.abs(smax - df["ranker_max"].to_numpy()), np.abs(smin - df["ranker_min"].to_numpy())
        ok = has & np.isfinite(df["ranker_max"].to_numpy())
        tb = df["tier_b"].to_numpy().astype(bool)
        r = {"rows": int(len(df)), "lists": int(df.groupby(["condition", "molecule_id"]).ngroups), "without_embedding": int((~has).sum()),
             "tier_b_rows": int(tb.sum()), "tier_b_rows_from_tier_A_embeddings": int((tb & ina).sum()),
             "check_rows": int(ok.sum()),
             "ranker_max_abs_diff_max": float(dm[ok].max()), "ranker_max_share_within_1e-5": float((dm[ok] <= 1e-5).mean()),
             "ranker_min_abs_diff_max": float(dn[ok].max()), "ranker_min_share_within_1e-5": float((dn[ok] <= 1e-5).mean()),
             "ranker_max_share_within_1e-5_tier_b": float((dm[ok & tb] <= 1e-5).mean()) if (ok & tb).any() else None,
             "ranker_max_share_within_1e-5_tier_a": float((dm[ok & ~tb] <= 1e-5).mean()) if (ok & ~tb).any() else None,
             "n_spectra_equal_share": float((nspec[has] == df["n_spectra"].to_numpy()[has]).mean()),
             "means": {c: float(np.nanmean(out[c])) for c in COLUMNS}, "seconds": round(time.time() - t0, 1)}
        rec["tables"][name] = r
        log(f"{name}: {json.dumps(r)}")
    (OUT / "columns.json").write_text(json.dumps(rec, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["embed", "columns"])
    a = ap.parse_args()
    {"embed": embed, "columns": columns}[a.stage](a)


if __name__ == "__main__":
    main()
