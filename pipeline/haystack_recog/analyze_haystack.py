"""Post-scoring K-curve and Stage-2 verifier analysis harness for `w16-haystack-recog`.

Computes nested recognition curves (`Hit@1`, `Hit@5`, `Hit@10`, `Hit@25`, `Hit@100`, `MRR`, `AUROC`,
`median_rank`, with 95% cluster-bootstrap CIs) across `K = 25, 50, 100, 200, 500, 1000`:
  - Curve 1 (Realistic Aggressive Search Haystack): `{gen_real, brics_blind, polish_blind}` (`is_adversarial_regio == False`)
    - Random subsampling (`20` draws per K)
    - `ens4`-prefiltered top-`K` two-stage recognition (including `ens4` pre-filter kill rate!)
  - Curve 2 (Adversarial Tight-Regioisomer Stress Slice): `truth` vs `adv_regio_only` (`0.75 <= T < 0.99`)
  - Spectrum-blind control AUROC (~0.50 confirms zero structural/canonicalization artifact)
  - Stratified by `all`, `A_t_lt_0.45`, `B_0.45_0.60`, `C_0.60_0.72`, `D_enveda`.

Usage (post-GPU or after local CPU smoke):
    .venv/bin/python -I pipeline/haystack_recog/analyze_haystack.py --run-dir <dir> --pack <pack>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.haystack_recog import common as C  # noqa: E402

PROFILE = "w15_0492_anacross"
ENS4_COLS = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
HIT_KS = (1, 5, 10, 25, 100)
SLICES = ("all", "A_t_lt_0.45", "B_0.45_0.60", "C_0.60_0.72", "D_enveda")


def profile_weights() -> dict[str, Any]:
    """Frozen Stage-2 weights of production profile `w15_0492_anacross` (never fitted; weight >= 0)."""
    from pipeline import paths

    p = json.loads((ROOT / "pipeline" / "profiles" / f"{PROFILE}.json").read_text())["options"]

    def _resolve(v: str) -> Path:
        return Path(str(v).replace("$ROOT", str(ROOT)).replace("$INPUTS", str(paths.INPUTS)))

    w = {
        "ranker_combine": p["ranker_combine"],
        "combiner": _resolve(p["spectral_combiner_v2"]),
        "w13c1_weight": float(p["subformula_ranker_weight"]),
        "w13c1_h1_frac": float(p["subformula_ranker_h1_frac"]),
        "anacross_weight": float(p["anacross_weight"]),
        "anacross_mode": p["anacross_blend_mode"],
    }
    if min(w["w13c1_weight"], w["anacross_weight"]) < 0.0:
        raise ValueError("Frozen positive-evidence weight must be >= 0")
    return w


def compute_verifier_scores(df: pd.DataFrame, w: dict[str, Any] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute frozen 0.494 Stage-2 spectral ensemble scores (`ens4`, `sp`, `sp_w13`, `verifier`)
    within each query (std ratio 1.0, 0% prior shrinkage, weight >= 0)."""
    from pipeline.isomer_rank import scorers
    from pipeline.isomer_rank import spectral_combiner_v2 as SCV2
    from pipeline.isomer_rank import virtual_np_stage as VNS
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend

    w = w or profile_weights()
    out = df.sort_values(["query_id", "key"]).reset_index(drop=True).copy()
    mol = pd.factorize(out["query_id"])[0].astype(np.int64)
    n_mol = int(mol.max()) + 1 if len(mol) else 0

    parts = [out[c].to_numpy(np.float64) for c in ENS4_COLS]
    out["ens4"] = scorers.combine_checkpoint_cosines(parts, mol, mode=w["ranker_combine"])

    cfg, digest = SCV2.load_config(w["combiner"])
    out["sp"] = VNS._raw_virtual_combiner_unshifted(
        out["ens4"].to_numpy(np.float64),
        out["glacier_v2"].to_numpy(np.float64),
        out["flare_v1"].to_numpy(np.float64),
        out["flare_v2"].to_numpy(np.float64),
        out["iceberg_bf"].to_numpy(np.float64),
        cfg,
    )

    zh2 = np.zeros(len(out), dtype=np.float64)
    zh1 = np.zeros(len(out), dtype=np.float64)
    h2 = out["w13c1_h2"].to_numpy(np.float64)
    h1 = out["w13c1_h1_bce"].to_numpy(np.float64)
    for idx in pd.Series(np.arange(len(out))).groupby(mol).groups.values():
        ix = np.asarray(idx)
        zh2[ix] = _zscore_1d(h2[ix])
        zh1[ix] = _zscore_1d(h1[ix])

    sp = out["sp"].to_numpy(np.float64)
    fin = np.isfinite(sp)
    sp_w13 = sp.copy()
    w13_stats: dict[str, Any] = {"molecules_blended": 0}
    if fin.any():
        blended, w13_stats = apply_variance_locked_blend(
            sp[fin], zh2[fin], zh1[fin], mol[fin], n_mol, weight=w["w13c1_weight"], h1_frac=w["w13c1_h1_frac"]
        )
        sp_w13[fin] = blended
    out["sp_w13"] = sp_w13

    pot = out["anacross_pot"].to_numpy(np.float64) if "anacross_pot" in out.columns else np.full(len(out), np.nan)
    cov = np.isfinite(pot) & fin
    ver = sp_w13.copy()
    ana_stats: dict[str, Any] = {"rows_covered": 0}
    if fin.any():
        v, ana_stats = PS.blend(
            sp_w13[fin],
            np.where(cov, pot, 0.0)[fin],
            mol[fin],
            w["anacross_weight"],
            mode=w["anacross_mode"],
            covered=cov[fin],
        )
        ver[fin] = v
    out["verifier"] = ver

    info = {
        "profile": PROFILE,
        "combiner_sha256": digest,
        "weights": {k: (str(v) if isinstance(v, Path) else v) for k, v in w.items()},
        "w13c1_blend": w13_stats,
        "anacross_blend": ana_stats,
        "rows": int(len(out)),
        "rows_without_sp": int((~fin).sum()),
        "rows_with_anacross": int(cov.sum()),
    }
    return out, info


# -------------------------------------------------------------------------------------- K-curve math
def _rank_and_auroc(truth_score: float, truth_key: str, decoy_scores: np.ndarray, decoy_keys: np.ndarray) -> tuple[float, float]:
    """Deterministic rank of truth (1 = best; higher score is better; non-finite scores go last; ties by key)
    and AUROC (fraction of decoys strictly below truth + 0.5 * ties)."""
    n_dec = len(decoy_scores)
    if n_dec == 0:
        return 1.0, 1.0
    t_val = float(truth_score) if np.isfinite(truth_score) else -np.inf
    d_vals = np.where(np.isfinite(decoy_scores), decoy_scores, -np.inf)

    better = (d_vals > t_val) | ((d_vals == t_val) & (decoy_keys < truth_key))
    rank = float(1 + int(np.sum(better)))
    auroc = float((np.sum(d_vals < t_val) + 0.5 * np.sum(d_vals == t_val)) / n_dec)
    return rank, auroc


def _summarize_query_metrics(
    per_q: list[dict[str, Any]], n_boot: int = C.N_BOOT, seed: int = C.BOOT_SEED
) -> dict[str, Any]:
    """Aggregate per-query metric dicts with 95% cluster-bootstrap CIs."""
    if not per_q:
        return {"n_queries": 0}
    clusters = np.array([r["cluster_id"] for r in per_q])
    out: dict[str, Any] = {"n_queries": len(per_q)}
    for hk in HIT_KS:
        vals = np.array([r[f"hit@{hk}"] for r in per_q], dtype=np.float64)
        lo, hi = C.cluster_bootstrap_ci(vals, clusters, n_boot=n_boot, seed=seed)
        out[f"hit@{hk}"] = {"mean": round(float(vals.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    for metric in ("mrr", "auroc"):
        vals = np.array([r[metric] for r in per_q], dtype=np.float64)
        lo, hi = C.cluster_bootstrap_ci(vals, clusters, n_boot=n_boot, seed=seed)
        out[metric] = {"mean": round(float(vals.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    ranks = np.array([r["rank"] for r in per_q], dtype=np.float64)
    fin_ranks = ranks[np.isfinite(ranks)]
    out["median_rank"] = round(float(np.median(fin_ranks)), 2) if len(fin_ranks) else None
    out["p90_rank"] = round(float(np.percentile(fin_ranks, 90)), 2) if len(fin_ranks) else None
    if "retained" in per_q[0]:
        ret = np.array([r["retained"] for r in per_q], dtype=np.float64)
        lo, hi = C.cluster_bootstrap_ci(ret, clusters, n_boot=n_boot, seed=seed)
        out["ens4_retention"] = {"mean": round(float(ret.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}
        out["ens4_kill_rate"] = round(float(1.0 - ret.mean()), 4)
    return out


def compute_k_curves(
    df: pd.DataFrame,
    score_cols: Sequence[str],
    *,
    k_grid: Sequence[int] = C.K_GRID,
    n_draws: int = 20,
    seed: int = C.BOOT_SEED,
    n_boot: int = C.N_BOOT,
    prefilter_col: str | None = "ens4",
) -> dict[str, Any]:
    """Compute realistic K-curves (random subsampling + optional ens4-prefiltered) and adv_regio slice
    for every column in `score_cols`, stratified by `SLICES`."""
    required = {"query_id", "key", "is_truth", "is_adversarial_regio", "stratum", "cluster_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Pre-group by query_id for speed
    by_q: dict[int, dict[str, Any]] = {}
    for qid, g in df.groupby("query_id", sort=True):
        t_rows = g[g["is_truth"].astype(bool)]
        if len(t_rows) != 1:
            continue
        t_row = t_rows.iloc[0]
        real_d = g[(~g["is_truth"].astype(bool)) & (~g["is_adversarial_regio"].astype(bool))].reset_index(drop=True)
        adv_d = g[g["is_adversarial_regio"].astype(bool)].reset_index(drop=True)
        by_q[int(qid)] = {
            "query_id": int(qid),
            "stratum": str(t_row["stratum"]),
            "cluster_id": str(t_row["cluster_id"]),
            "truth_key": str(t_row["key"]),
            "truth_scores": {c: float(t_row[c]) if c in g.columns and pd.notna(t_row[c]) else np.nan for c in score_cols},
            "real_keys": real_d["key"].astype(str).to_numpy(),
            "real_scores": {
                c: pd.to_numeric(real_d[c], errors="coerce").to_numpy(dtype=np.float64) if c in g.columns else np.full(len(real_d), np.nan)
                for c in score_cols
            },
            "adv_keys": adv_d["key"].astype(str).to_numpy(),
            "adv_scores": {
                c: pd.to_numeric(adv_d[c], errors="coerce").to_numpy(dtype=np.float64) if c in g.columns else np.full(len(adv_d), np.nan)
                for c in score_cols
            },
        }

    qids = sorted(by_q.keys())
    # Pre-generate deterministic decoy subsample indices per (qid, K, draw) so all scorers share identical draws
    subsample_idx: dict[tuple[int, int], list[np.ndarray]] = {}
    for qid in qids:
        n_real = len(by_q[qid]["real_keys"])
        for K in k_grid:
            k_eff = min(int(K), n_real)
            if k_eff == n_real:
                subsample_idx[(qid, int(K))] = [np.arange(n_real, dtype=np.int64)]
            else:
                rng = np.random.default_rng(seed + qid * 10007 + int(K) * 31)
                subsample_idx[(qid, int(K))] = [
                    rng.choice(n_real, size=k_eff, replace=False) for _ in range(n_draws)
                ]

    out: dict[str, Any] = {"k_grid": list(k_grid), "n_draws": int(n_draws), "n_queries": len(qids), "scorers": {}}

    for col in score_cols:
        # 1. Curve 1: Random subsampling K-curve
        rand_curve: dict[str, dict[str, Any]] = {}
        for K in k_grid:
            per_q_k: list[dict[str, Any]] = []
            for qid in qids:
                q = by_q[qid]
                if len(q["real_keys"]) == 0:
                    continue
                t_sc = q["truth_scores"][col]
                t_key = q["truth_key"]
                d_sc_all = q["real_scores"][col]
                d_key_all = q["real_keys"]
                draws = subsample_idx[(qid, int(K))]
                ranks, aurocs = [], []
                for idx in draws:
                    r, a = _rank_and_auroc(t_sc, t_key, d_sc_all[idx], d_key_all[idx])
                    ranks.append(r)
                    aurocs.append(a)
                r_arr = np.asarray(ranks, dtype=np.float64)
                rec: dict[str, Any] = {
                    "query_id": qid,
                    "stratum": q["stratum"],
                    "cluster_id": q["cluster_id"],
                    "rank": float(np.median(r_arr)),
                    "mrr": float(np.mean(1.0 / r_arr)),
                    "auroc": float(np.mean(aurocs)),
                }
                for hk in HIT_KS:
                    rec[f"hit@{hk}"] = float(np.mean(r_arr <= hk))
                per_q_k.append(rec)

            rand_curve[str(K)] = {
                sname: _summarize_query_metrics(
                    per_q_k if sname == "all" else [r for r in per_q_k if r["stratum"] == sname],
                    n_boot=n_boot,
                    seed=seed,
                )
                for sname in SLICES
            }

        # 2. Curve 2: Adversarial tight-regioisomer slice
        per_q_adv: list[dict[str, Any]] = []
        for qid in qids:
            q = by_q[qid]
            if len(q["adv_keys"]) == 0:
                continue
            r, a = _rank_and_auroc(q["truth_scores"][col], q["truth_key"], q["adv_scores"][col], q["adv_keys"])
            rec = {
                "query_id": qid,
                "stratum": q["stratum"],
                "cluster_id": q["cluster_id"],
                "rank": r,
                "mrr": 1.0 / r,
                "auroc": a,
            }
            for hk in HIT_KS:
                rec[f"hit@{hk}"] = float(r <= hk)
            per_q_adv.append(rec)

        adv_summary = {
            sname: _summarize_query_metrics(
                per_q_adv if sname == "all" else [r for r in per_q_adv if r["stratum"] == sname],
                n_boot=n_boot,
                seed=seed,
            )
            for sname in SLICES
        }

        # 3. ens4-prefiltered Top-K two-stage curve (from full realistic haystack)
        prefilter_curve: dict[str, dict[str, Any]] = {}
        if prefilter_col and prefilter_col in score_cols:
            for K in k_grid:
                per_q_pf: list[dict[str, Any]] = []
                for qid in qids:
                    q = by_q[qid]
                    if len(q["real_keys"]) == 0:
                        continue
                    # Rank truth + all realistic decoys by prefilter_col (ens4)
                    pf_t = q["truth_scores"][prefilter_col]
                    pf_d = q["real_scores"][prefilter_col]
                    pf_rank, _ = _rank_and_auroc(pf_t, q["truth_key"], pf_d, q["real_keys"])
                    retained = pf_rank <= K
                    if not retained:
                        rec = {
                            "query_id": qid,
                            "stratum": q["stratum"],
                            "cluster_id": q["cluster_id"],
                            "retained": 0.0,
                            "rank": np.inf,
                            "mrr": 0.0,
                            "auroc": 0.0,
                            **{f"hit@{hk}": 0.0 for hk in HIT_KS},
                        }
                    else:
                        # Top-(K-1) decoys by prefilter_col
                        n_keep = min(max(0, int(K) - 1), len(pf_d))
                        pf_safe = np.where(np.isfinite(pf_d), pf_d, -np.inf)
                        order = np.lexsort((q["real_keys"], -pf_safe))[:n_keep]
                        r, a = _rank_and_auroc(
                            q["truth_scores"][col], q["truth_key"], q["real_scores"][col][order], q["real_keys"][order]
                        )
                        rec = {
                            "query_id": qid,
                            "stratum": q["stratum"],
                            "cluster_id": q["cluster_id"],
                            "retained": 1.0,
                            "rank": r,
                            "mrr": 1.0 / r,
                            "auroc": a,
                            **{f"hit@{hk}": float(r <= hk) for hk in HIT_KS},
                        }
                    per_q_pf.append(rec)
                prefilter_curve[str(K)] = {
                    sname: _summarize_query_metrics(
                        per_q_pf if sname == "all" else [r for r in per_q_pf if r["stratum"] == sname],
                        n_boot=n_boot,
                        seed=seed,
                    )
                    for sname in SLICES
                }

        out["scorers"][col] = {
            "random_k_curve": rand_curve,
            "ens4_prefilter_k_curve": prefilter_curve,
            "adv_regio": adv_summary,
        }
    return out


# -------------------------------------------------------------------------------------- load GPU / smoke run
def load_remote_run(run_dir: Path, pack_dir: Path, pool_path: Path, tag: str = "") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify remote status + parity, join label-free GPU outputs back to local `haystack_pool.parquet`
    by `(dataset, molecule_id, key)`, and finalize F7-AnaCross potentials."""
    from pipeline.c3_placer import anacross_pack as AP
    from pipeline.c3_placer import gpu_score as G

    run = run_dir / "out" if (run_dir / "out").is_dir() else run_dir
    st = json.loads((run / "status.json").read_text())
    if not st.get("complete"):
        raise SystemExit("Remote run did not complete")
    if not st.get("parity", {}).get("passed"):
        raise SystemExit(f"Remote parity check failed: {st.get('parity')}")

    man = pd.read_parquet(pack_dir / "manifest.parquet")
    w13 = pd.concat([pd.read_parquet(f) for f in sorted((run / "w13c1").glob("*.parquet"))], ignore_index=True)
    spec = pd.concat([pd.read_parquet(f) for f in sorted((run / "spectral").glob("*.parquet"))], ignore_index=True)
    rep = G.parity_report(man, spec, w13)
    if not rep["passed"]:
        raise SystemExit(f"Local parity check failed: {json.dumps(rep)}")

    pool = pd.read_parquet(pool_path)
    # Keep only rows present in this pack (exact for both 2-query CPU smoke and full 100-query run)
    pack_nonpar = man[man["parity_kind"] == ""]
    pack_keys = set(
        zip(
            pack_nonpar["dataset"].astype(str),
            pack_nonpar["molecule_id"].astype(str),
            pack_nonpar["key"].astype(str),
        )
    )
    pool = pool[
        [
            (str(d), str(m), str(k)) in pack_keys
            for d, m, k in zip(pool["dataset"], pool["molecule_id"], pool["key"])
        ]
    ].copy()

    k = ["dataset", "molecule_id", "key", "smiles"]
    w13p = w13[w13["parity_kind"] == ""]
    specp = spec[spec["parity_kind"] == ""]
    for name, part in (("w13c1", w13p), ("spectral", specp)):
        if part.duplicated(k).any():
            raise SystemExit(f"{name} output repeats {int(part.duplicated(k).sum())} pool rows")

    df = pool.merge(w13p[k + ["w13c1_h2", "w13c1_h1_bce"]], on=k, how="left")
    df = df.merge(specp[k + list(ENS4_COLS) + ["glacier_v2", "flare_v1", "flare_v2", "iceberg_bf"]], on=k, how="left")
    if len(df) != len(pool):
        raise SystemExit(f"Joining GPU output changed row count: {len(pool)} -> {len(df)}")

    zf = sorted((run / "anacross").glob("anacross_sets__*.npz"))
    if zf:
        if len(zf) != 2:
            raise SystemExit(f"Expected 2 AnaCross z files, found {len(zf)}")
        fin = C.WORK / f"haystack_finalize{tag}"
        fin.mkdir(parents=True, exist_ok=True)
        stem = fin / "anacross_sets"
        recon_local = pack_dir.parent / f"anacross_sets{tag}.recon.json"
        for src, dst in ((pack_dir / "anacross_sets.npz", stem.with_suffix(".npz")), (recon_local, stem.with_suffix(".recon.json"))):
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(src.resolve())
        ep_of = {q: f"{d}:{m}:{C.CONDITION}" for q, d, m in zip(df["query_id"], df["dataset"], df["molecule_id"])}
        cands = df.assign(episode_id=df["query_id"].map(ep_of))
        pot = AP.finalize(stem, zf, cands)
        df = cands.merge(pot, on=["episode_id", "key"], how="left")
    return df, rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=C.WORK / "haystack_gpu_pack")
    ap.add_argument("--pool", type=Path, default=C.WORK / "haystack_pool.parquet")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    a = ap.parse_args(argv)

    t0 = time.time()
    out_json = a.out_json or (C.RESULTS / f"verifier_k_curves{a.tag}.json")
    df, parity = load_remote_run(a.run_dir, a.pack, a.pool, tag=a.tag)
    scored, info = compute_verifier_scores(df)
    score_cols = [c for c in ("ens4", "glacier_v2", "flare_v1", "flare_v2", "w13c1_h2", "anacross_pot", "sp", "sp_w13", "verifier") if c in scored.columns]
    curves = compute_k_curves(scored, score_cols, n_boot=a.n_boot)
    res = {
        "schema": "w16_haystack_recog_analysis/v1",
        "parity": parity,
        "scoring": info,
        "curves": curves,
        "seconds": round(time.time() - t0, 1),
    }
    scored.to_parquet(C.WORK / f"haystack_scored{a.tag}.parquet", index=False)
    C.dump_json(out_json, res)
    C.log(f"Saved haystack analysis to {out_json} ({len(scored):,} rows, {res['seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
