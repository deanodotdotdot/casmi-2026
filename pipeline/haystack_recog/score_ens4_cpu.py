"""Deliverable 3: Immediate 0.0 CU CPU baseline — `ens4` Stage-1 Recognition K-Curve + spectrum-blind control.

Uses `pipeline.fast_chem.batch_ens4_fingerprints` (20x faster, bit-exact) + the 4 frozen production
`ens4` ranker checkpoints (`ranker_v2_v2_A_best_ema.pt`, `ranker_v2_v2_B_best_ema.pt`, `sim67.pt`,
`final30B.pt`) on CPU (`<= 6` threads) to score ALL 100 haystacks right now at 0.0 CU, plus a
spectrum-blind control (derangement of query spectra across queries) to prove zero canonicalization
or structural artifact (expected blind AUROC ~ 0.50).

Usage:
    nice -n 10 .venv/bin/python -I pipeline/haystack_recog/score_ens4_cpu.py
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.haystack_recog import analyze_haystack as AN  # noqa: E402
from pipeline.haystack_recog import common as C  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

ENS4_CKPTS = (
    ("cos_A_ema", "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt"),
    ("cos_B_ema", "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt"),
    ("cos_sim67", "isomer_rank/ranker/sim67.pt"),
    ("cos_final30B", "isomer_rank/ranker/final30B.pt"),
)


def _derangement(n: int, seed: int = C.DEFAULT_SEED) -> np.ndarray:
    """Deterministic derangement of 0..n-1 (perm[i] != i for all i when n >= 2)."""
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    for _ in range(100):
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p.astype(np.int64)
    return np.roll(np.arange(n, dtype=np.int64), 1)


def score_ens4_cpu(
    pool_path: Path | None = None,
    out_scores_path: Path | None = None,
    out_json_path: Path | None = None,
    threads: int = C.MAX_CPU_WORKERS,
    n_boot: int = C.N_BOOT,
) -> dict[str, Any]:
    from pipeline.evaluation import dev04_cube as DC
    import pipeline.fast_chem as fc
    from pipeline.isomer_rank import contrastive as CON
    from pipeline.isomer_rank import fingerprint as FP
    from pipeline.isomer_rank import scorers
    from pipeline.isomer_rank.stage import read_spectra

    t0 = time.time()
    threads = max(1, min(int(threads), C.MAX_CPU_WORKERS))
    torch.set_num_threads(threads)
    pool_path = pool_path or (C.WORK / "haystack_pool.parquet")
    out_scores_path = out_scores_path or (C.WORK / "ens4_scores.parquet")
    out_json_path = out_json_path or (C.RESULTS / "ens4_baseline_k_curves.json")

    pool = pd.read_parquet(pool_path)
    C.log(f"Loaded haystack_pool: {len(pool):,} rows across {pool['query_id'].nunique()} queries")

    # Map unique SMILES -> code and fingerprint ONCE with fast_chem
    uniq_smiles, smi_codes = np.unique(pool["smiles"].astype(str).to_numpy(), return_inverse=True)
    C.log(f"Computing exact ens4 fingerprints for {len(uniq_smiles):,} unique SMILES (fast_chem={fc.native_available()}, threads={threads})...")
    t_fp = time.time()
    if fc.native_available():
        lens, idx, cnt = fc.batch_ens4_fingerprints(uniq_smiles.tolist(), n_threads=threads)
        sp_fps = FP.Sparse(lens, idx, cnt)
    else:
        with FP.Workers(threads, strip_stereo=False) as w:
            sp_fps = w.submit(uniq_smiles.tolist()).get()
    C.log(f"Fingerprints done in {time.time() - t_fp:.2f}s (ok={int(sp_fps.ok.sum())}/{len(uniq_smiles)})")

    # Group queries by dataset and read their up_to_3_spectra
    q_meta = pool[["query_id", "dataset", "molecule_id"]].drop_duplicates("query_id").sort_values("query_id").reset_index(drop=True)
    q_ids = q_meta["query_id"].to_numpy(dtype=np.int64)
    q_idx_of = {int(q): i for i, q in enumerate(q_ids)}
    n_q = len(q_ids)

    # Load spectra per dataset and build per-query pooled query embeddings for each of the 4 checkpoints
    rankers = [CON.Ranker(INPUTS / rel, device="cpu", threads=threads, log=C.log) for _, rel in ENS4_CKPTS]

    # Pre-read spectra per dataset
    ds_specs: dict[str, tuple[list[str], dict[str, Any]]] = {}
    for ds, g in q_meta.groupby("dataset", sort=True):
        mids = g["molecule_id"].astype(str).tolist()
        spec = read_spectra(DC._spectra_parquet_for(str(ds)), mids, ranker_columns=True)
        ds_specs[str(ds)] = (mids, spec)

    # Compute pooled unit-norm query vector per (checkpoint, query_idx)
    q_vecs_per_ckpt: list[np.ndarray] = []
    q_ok_per_ckpt: list[np.ndarray] = []
    for r in rankers:
        d_model = int(r.model.spectrum_encoder.d_model)
        q_mat = np.zeros((n_q, d_model), dtype=np.float32)
        q_ok = np.zeros(n_q, dtype=bool)
        for ds, (mids, spec) in ds_specs.items():
            q_emb = np.asarray(r.embed_spectra(*CON.query_inputs(spec)), dtype=np.float32)
            finite = np.isfinite(q_emb).all(axis=1) if len(q_emb) else np.zeros(0, bool)
            has_peaks = np.diff(spec["off"]) > 0
            smol = np.asarray(spec["mol"], dtype=np.int64)
            w_all = CON.adduct_weights(spec["adduct"], None)
            dm_to_qidx = {
                str(m): q_idx_of[int(q)]
                for m, q in zip(
                    q_meta.loc[q_meta["dataset"] == ds, "molecule_id"],
                    q_meta.loc[q_meta["dataset"] == ds, "query_id"],
                )
            }
            for local_m, mid in enumerate(mids):
                sp_idx = np.flatnonzero(smol == local_m)
                if not len(sp_idx):
                    continue
                use = CON.used_spectra(has_peaks[sp_idx], finite[sp_idx])
                if not len(use):
                    continue
                sp_used = sp_idx[use]
                w = w_all[sp_used].astype(np.float32)
                w = w / max(float(w.sum()), 1e-12)
                vec = (q_emb[sp_used] * w[:, None]).sum(axis=0)
                norm = float(np.linalg.norm(vec))
                if norm > 0 and np.isfinite(norm):
                    qi = dm_to_qidx[mid]
                    q_mat[qi] = vec / norm
                    q_ok[qi] = True
        q_vecs_per_ckpt.append(q_mat)
        q_ok_per_ckpt.append(q_ok)

    # Embed all unique structures in chunks and dot with true query vector AND permuted (spectrum-blind) query vector
    row_qidx = np.array([q_idx_of[int(q)] for q in pool["query_id"]], dtype=np.int64)
    blind_perm = _derangement(n_q, seed=C.DEFAULT_SEED + 777)
    row_qidx_blind = blind_perm[row_qidx]

    parts_real: list[np.ndarray] = []
    parts_blind: list[np.ndarray] = []
    scores_df = pool[["query_id", "key"]].copy()

    batch_size = 4096
    for (col_name, _), r, q_mat, q_ok in zip(ENS4_CKPTS, rankers, q_vecs_per_ckpt, q_ok_per_ckpt):
        t_c = time.time()
        d_model = int(r.model.spectrum_encoder.d_model)
        s_emb = np.full((len(uniq_smiles), d_model), np.nan, dtype=np.float32)
        for s0 in range(0, len(uniq_smiles), batch_size):
            s1 = min(s0 + batch_size, len(uniq_smiles))
            dense_blk = sp_fps.dense(s0, s1)
            emb = np.asarray(r.embed_dense(dense_blk), dtype=np.float32)
            norms = np.linalg.norm(emb, axis=1, keepdims=True)
            emb = np.where(norms > 0, emb / np.maximum(norms, 1e-12), np.nan)
            emb[~sp_fps.ok[s0:s1]] = np.nan
            s_emb[s0:s1] = emb

        # Vectorized cosine dot product for all rows
        cos_real = np.einsum("ij,ij->i", s_emb[smi_codes], q_mat[row_qidx]).astype(np.float64)
        cos_real[~q_ok[row_qidx]] = np.nan
        cos_blind = np.einsum("ij,ij->i", s_emb[smi_codes], q_mat[row_qidx_blind]).astype(np.float64)
        cos_blind[~q_ok[row_qidx_blind]] = np.nan

        scores_df[col_name] = cos_real
        parts_real.append(cos_real)
        parts_blind.append(cos_blind)
        C.log(f"  Scored {col_name} in {time.time() - t_c:.2f}s (finite={int(np.isfinite(cos_real).sum())}/{len(cos_real)})")

    # Combine 4 checkpoints via exact production `zscore_mean`
    mol_codes = pd.factorize(pool["query_id"])[0].astype(np.int64)
    scores_df["ens4"] = scorers.combine_checkpoint_cosines(parts_real, mol_codes, mode="zscore_mean")
    scores_df["ens4_blind"] = scorers.combine_checkpoint_cosines(parts_blind, mol_codes, mode="zscore_mean")
    scores_df.to_parquet(out_scores_path, index=False)

    # Evaluate K-curves for ens4 and ens4_blind
    merged = pool.merge(scores_df[["query_id", "key", "ens4", "ens4_blind"]], on=["query_id", "key"], how="left")
    curves = AN.compute_k_curves(
        merged,
        score_cols=["ens4", "ens4_blind"],
        k_grid=C.K_GRID,
        n_draws=20,
        seed=C.BOOT_SEED,
        n_boot=n_boot,
        prefilter_col="ens4",
    )

    # Headline summary
    k1000_all = curves["scorers"]["ens4"]["random_k_curve"]["1000"]["all"]
    blind_k1000_all = curves["scorers"]["ens4_blind"]["random_k_curve"]["1000"]["all"]
    ens4_kill_at_100 = round(1.0 - float(k1000_all["hit@100"]["mean"]), 4)

    res = {
        "schema": "w16_haystack_recog_ens4_baseline/v1",
        "cu_spent": 0.0,
        "n_queries": int(n_q),
        "n_rows": int(len(pool)),
        "headline": {
            "ens4_k1000_all_hit1": k1000_all["hit@1"],
            "ens4_k1000_all_hit5": k1000_all["hit@5"],
            "ens4_k1000_all_hit25": k1000_all["hit@25"],
            "ens4_k1000_all_hit100": k1000_all["hit@100"],
            "ens4_k1000_all_mrr": k1000_all["mrr"],
            "ens4_k1000_all_auroc": k1000_all["auroc"],
            "ens4_k1000_all_median_rank": k1000_all["median_rank"],
            "ens4_prefilter_top100_kill_rate_at_k1000": ens4_kill_at_100,
            "spectrum_blind_k1000_all_auroc": blind_k1000_all["auroc"],
        },
        "curves": curves,
        "seconds": round(time.time() - t0, 1),
    }
    C.dump_json(out_json_path, res)
    C.log(
        f"0-CU ens4 baseline done in {res['seconds']}s | K=1000 all: Hit@1={k1000_all['hit@1']['mean']:.3f}, "
        f"Hit@25={k1000_all['hit@25']['mean']:.3f}, Hit@100={k1000_all['hit@100']['mean']:.3f} "
        f"(kill rate={ens4_kill_at_100:.1%}), AUROC={k1000_all['auroc']['mean']:.4f} | "
        f"spectrum-blind AUROC={blind_k1000_all['auroc']['mean']:.4f}"
    )
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, default=C.WORK / "haystack_pool.parquet")
    ap.add_argument("--out-scores", type=Path, default=C.WORK / "ens4_scores.parquet")
    ap.add_argument("--out-json", type=Path, default=C.RESULTS / "ens4_baseline_k_curves.json")
    ap.add_argument("--threads", type=int, default=C.MAX_CPU_WORKERS)
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    a = ap.parse_args(argv)
    score_ens4_cpu(
        pool_path=a.pool,
        out_scores_path=a.out_scores,
        out_json_path=a.out_json,
        threads=a.threads,
        n_boot=a.n_boot,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
