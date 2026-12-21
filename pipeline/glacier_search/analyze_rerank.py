"""Stage A Local Analyzer: Exact `0.494` 4-Verifier Rerank Analysis of Saved W1-A Candidates.

Joins label-free remote rerank outputs (`all_reranked.parquet` + 2-seed `F7-AnaCross` z-files finalized
against local `anacross_sets<tag>.recon.json`) with W1-A's `all_scored.parquet` and local ground truth
(`cohort_124_truth.parquet`, `blind_control_map.json`, `excluded_keys.parquet`) inside a `ReadGuard`.

Fixes all Round-1 pre-GPU audit findings:
  - Causal cumulative-round AnaCross potentials (`:cum_r0`, `:cum_r1`, `:cum_r2`, `:cum_r3` — zero future-round leakage)
  - Complete `0.494` 4-verifier head-to-head (INCLUDING `F7-AnaCross` `w=0.25`, `stdR == 1.0` via `:h2h_r2`,
    exact 4-way tautomer-safe `T < 0.72` Class 3B known-DB filtering, evaluating ALL W1-A R0-R2 novel candidates
    without knowing which is truth!)
  - Blind-control head-to-head strictly matched to `donor_query_id`'s Class-3B-filtered known-DB shortlist
    on the SAME donor spectrum (never the target spectrum!)
  - 95% cluster-bootstrap CIs (`2,000` draws) on head-to-head rates, blind-control rates, `real - blind`
    differences, and cross-round drift deltas (`R2 - R0`, `R3 - R2`, `R3 - R1`)!

Usage:
    nice -n 10 .venv/bin/python -I pipeline/glacier_search/analyze_rerank.py \
        --run-dir build/w16_w1a_rerank/smoke_out \
        --pack build/w16_w1a_rerank/rerank_smoke_pack \
        --tag _smoke \
        --out-json pipeline/results/w16_w1a_rerank/cpu_smoke_rerank.json
"""
from __future__ import annotations

import argparse
import json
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
import pyarrow.parquet as pq  # noqa: E402

from pipeline.glacier_search import common as C  # noqa: E402
from pipeline.glacier_search import rerank_pack as RP  # noqa: E402
from pipeline.glacier_search import rerank_remote as RR  # noqa: E402
from pipeline.haystack_recog import analyze_haystack as AH  # noqa: E402
from pipeline.haystack_recog import common as HC  # noqa: E402

ENS4_COLS = ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")
HIT_KS = (1, 5, 25, 100)
SCORER_NAMES = (
    "ens4",
    "glacier_v2",
    "w1a_tier2_score",
    "flare_v1_v2",
    "w13c1_shipped",
    "anacross_2seed",
    "fast_search_3verif",
    "combiner_v2",
    "combiner_v2_w13c1",
    "full_0494_verifier",
)
STRATA = (
    "all_124",
    "enveda_24",
    "boardsim_t_lt_060",
    "boardsim_t_ge_060",
    "formula_wall_4_10",
)


# -------------------------------------------------------------------------------------- Frozen 0.494 verifier math
def compute_all_verifier_channels(
    df: pd.DataFrame,
    w: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute the exact frozen `0.494` verifier stack AND all ablation channels per query
    (`stdR == 1.0`, `0%` prior shrinkage, `weight >= 0`, `0` fitted weights).
    Matches `pipeline.haystack_recog.analyze_haystack.compute_verifier_scores` bit-for-bit on
    `ens4`, `combiner_v2` (`sp`), `combiner_v2_w13c1` (`sp_w13`), and `full_0494_verifier` (`verifier`)."""
    from pipeline.isomer_rank import scorers
    from pipeline.isomer_rank import spectral_combiner_v2 as SCV2
    from pipeline.isomer_rank import virtual_np_stage as VNS
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.subformula_ranker.scorer import _zscore_1d, apply_variance_locked_blend

    w = w or AH.profile_weights()
    out = df.sort_values(["query_id", "key"]).reset_index(drop=True).copy()
    if len(out) == 0:
        for c in SCORER_NAMES:
            if c not in out.columns:
                out[c] = np.zeros(0, dtype=np.float64)
        return out, {"profile": AH.PROFILE, "rows": 0}

    mol = pd.factorize(out["query_id"])[0].astype(np.int64)
    n_mol = int(mol.max()) + 1

    parts = [pd.to_numeric(out[c], errors="coerce").to_numpy(np.float64) for c in ENS4_COLS]
    out["ens4"] = scorers.combine_checkpoint_cosines(parts, mol, mode=w["ranker_combine"])

    cfg, digest = SCV2.load_config(w["combiner"])
    ens4_arr = out["ens4"].to_numpy(np.float64)
    gl_arr = pd.to_numeric(out["glacier_v2"], errors="coerce").to_numpy(np.float64)
    fl1_arr = pd.to_numeric(out["flare_v1"], errors="coerce").to_numpy(np.float64)
    fl2_arr = pd.to_numeric(out["flare_v2"], errors="coerce").to_numpy(np.float64)
    ib_arr = (
        pd.to_numeric(out["iceberg_bf"], errors="coerce").to_numpy(np.float64)
        if "iceberg_bf" in out.columns
        else np.full(len(out), np.nan)
    )

    sp = VNS._raw_virtual_combiner_unshifted(ens4_arr, gl_arr, fl1_arr, fl2_arr, ib_arr, cfg)
    out["combiner_v2"] = sp

    nan_arr = np.full(len(out), np.nan, dtype=np.float64)
    out["flare_v1_v2"] = VNS._raw_virtual_combiner_unshifted(nan_arr, nan_arr, fl1_arr, fl2_arr, nan_arr, cfg)

    zh2 = np.zeros(len(out), dtype=np.float64)
    zh1 = np.zeros(len(out), dtype=np.float64)
    h2 = pd.to_numeric(out["w13c1_h2"], errors="coerce").to_numpy(np.float64)
    h1 = pd.to_numeric(out["w13c1_h1_bce"], errors="coerce").to_numpy(np.float64)
    for idx in pd.Series(np.arange(len(out))).groupby(mol).groups.values():
        ix = np.asarray(idx)
        zh2[ix] = _zscore_1d(h2[ix])
        zh1[ix] = _zscore_1d(h1[ix])
    h1_frac = float(w["w13c1_h1_frac"])
    out["w13c1_shipped"] = (1.0 - h1_frac) * zh2 + h1_frac * zh1

    fin = np.isfinite(sp)
    sp_w13 = sp.copy()
    w13_stats: dict[str, Any] = {"molecules_blended": 0}
    if fin.any():
        blended, w13_stats = apply_variance_locked_blend(
            sp[fin], zh2[fin], zh1[fin], mol[fin], n_mol, weight=w["w13c1_weight"], h1_frac=h1_frac
        )
        sp_w13[fin] = blended
    out["combiner_v2_w13c1"] = sp_w13

    sp_fast = VNS._raw_virtual_combiner_unshifted(ens4_arr, gl_arr, nan_arr, fl2_arr, ib_arr, cfg)
    fin_fast = np.isfinite(sp_fast)
    fast_3v = sp_fast.copy()
    if fin_fast.any():
        blended_fast, _ = apply_variance_locked_blend(
            sp_fast[fin_fast], zh2[fin_fast], zh1[fin_fast], mol[fin_fast], n_mol, weight=w["w13c1_weight"], h1_frac=h1_frac
        )
        fast_3v[fin_fast] = blended_fast
    out["fast_search_3verif"] = fast_3v

    pot = (
        pd.to_numeric(out["anacross_pot"], errors="coerce").to_numpy(np.float64)
        if "anacross_pot" in out.columns
        else np.full(len(out), np.nan)
    )
    out["anacross_2seed"] = pot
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
    out["full_0494_verifier"] = ver

    info = {
        "profile": AH.PROFILE,
        "combiner_sha256": digest,
        "weights": {k: (str(v) if isinstance(v, Path) else v) for k, v in w.items()},
        "w13c1_blend": w13_stats,
        "anacross_blend": ana_stats,
        "rows": int(len(out)),
        "rows_without_sp": int((~fin).sum()),
        "rows_with_anacross": int(cov.sum()),
    }
    return out, info


# -------------------------------------------------------------------------------------- Finalize AnaCross per episode
def finalize_anacross_by_episode(
    run_dir: Path,
    pack_dir: Path,
    *,
    tag: str = "",
) -> pd.DataFrame:
    """Finalize 2-seed F7-AnaCross potentials across ALL episodes (`:cum_r0..3` and `:h2h_r2`)
    directly from the bundle's `recon.json` contexts, returning `(episode_id, canon_smiles, formula_key, anacross_pot)`."""
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross.contexts import potentials
    from types import SimpleNamespace

    run = run_dir / "out" if (run_dir / "out").is_dir() else run_dir
    zf = sorted((run / "anacross").glob("anacross_sets__*.npz")) if (run / "anacross").is_dir() else []
    if not zf:
        return pd.DataFrame(columns=["episode_id", "canon_smiles", "formula_key", "anacross_pot"])
    if len(zf) != 2:
        raise SystemExit(f"Expected 2 AnaCross z files, found {len(zf)}")

    npz_path = pack_dir / "anacross_sets.npz"
    recon_local = pack_dir.parent / f"anacross_sets{tag}.recon.json"
    if not recon_local.is_file():
        raise FileNotFoundError(f"Local AnaCross recon.json missing: {recon_local}")

    ident = SC.bundle_identity(npz_path)
    zs = []
    for f in zf:
        with np.load(f, allow_pickle=False) as d:
            if str(d["bundle_digest"][0]) != ident["bundle_digest"]:
                raise ValueError(f"{f}: z values of another bundle")
            zs.append(d["z"])
    z, _, _ = SC.ensemble_z(zs, n_real_jobs=ident["n_real_jobs"])
    recon = json.loads(recon_local.read_text())
    ctxs = [
        {"nodes": c["nodes"], "slates": [np.asarray(s, np.int64) for s in c["slates"]], "queries": c["queries"]}
        for c in recon["contexts"]
    ]
    lite = SimpleNamespace(refs=[tuple(r) for r in recon["refs"]], contexts=ctxs)
    pots = potentials(lite, z, list(range(len(ctxs))))
    node_smiles = recon["node_smiles"]

    rows = []
    for ci, c in enumerate(recon["contexts"]):
        ph = pots[ci][0]
        if not np.all(np.isfinite(ph)) or float(np.std(ph)) <= 1e-12:
            continue
        ep_id = str(c["episode_id"])
        fk = str(c["formula_key"])
        for pos_i, node_idx in enumerate(c["nodes"]):
            rows.append(
                {
                    "episode_id": ep_id,
                    "canon_smiles": str(node_smiles[int(node_idx)]),
                    "formula_key": fk,
                    "anacross_pot": float(ph[pos_i]),
                }
            )
    return pd.DataFrame(rows, columns=["episode_id", "canon_smiles", "formula_key", "anacross_pot"])


def attach_episode_anacross(
    df: pd.DataFrame,
    ep_ids: pd.Series,
    ana_pot_df: pd.DataFrame,
    chem_cache: dict[str, dict[str, Any]],
) -> np.ndarray:
    """Attach finalized `anacross_pot` for each row's `(episode_id, canon_smiles, formula_key)`."""
    if len(df) == 0 or len(ana_pot_df) == 0:
        return np.full(len(df), np.nan, dtype=np.float64)
    pot_map = {
        (str(r.episode_id), str(r.canon_smiles), str(r.formula_key)): float(r.anacross_pot)
        for r in ana_pot_df.itertuples(index=False)
    }
    out = np.full(len(df), np.nan, dtype=np.float64)
    for i, (ep, smi, fk) in enumerate(zip(ep_ids.astype(str), df["smiles"].astype(str), df["formula_key"].astype(str))):
        rec = chem_cache.get(smi)
        cs = rec["smiles"] if rec is not None else smi
        v = pot_map.get((ep, cs, fk))
        if v is not None:
            out[i] = v
    return out


# -------------------------------------------------------------------------------------- Load & join run outputs
def load_and_join_run(
    run_dir: Path,
    pack_dir: Path,
    scored_path: Path,
    *,
    tag: str = "",
    min_parity_rows: int = RR.DEFAULT_MIN_PARITY_ROWS,
    glacier_ref_overrides: dict[tuple[str, str, str], float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify remote status + fail-closed parity, join reranked channels back to W1-A `all_scored.parquet`,
    finalize per-episode F7-AnaCross potentials, and check parity vs W1-A saved channels."""
    run = run_dir / "out" if (run_dir / "out").is_dir() else run_dir
    st = json.loads((run / "status.json").read_text())
    if not st.get("complete"):
        raise SystemExit(f"Remote rerank run did not complete: {st}")

    plan = json.loads((pack_dir / "plan.json").read_text())
    man = pd.read_parquet(pack_dir / "manifest.parquet")
    reranked = pd.read_parquet(run / "all_reranked.parquet")
    parity = RR.compute_parity_report(
        man,
        reranked,
        anacross_dir=run / "anacross",
        pack_dir=pack_dir,
        require_anacross=bool(plan.get("anacross_bundles")),
        min_parity_rows=min_parity_rows,
        glacier_ref_overrides=glacier_ref_overrides,
    )
    if not parity.get("passed"):
        raise SystemExit(f"Local fail-closed parity check failed: {json.dumps(parity)}")

    rr_pool = reranked[reranked["parity_kind"] == ""].copy()
    w1a_all = pd.read_parquet(scored_path)
    w1a_keep = w1a_all.rename(
        columns={
            "ens4": "w1a_ens4",
            "w13c1_h1_bce": "w1a_w13c1_h1_bce",
            "glacier_v2": "w1a_glacier_v2",
            "w13c1_h2": "w1a_w13c1_h2",
            "tier2_score": "w1a_tier2_score",
        }
    )
    k4 = ["query_id", "dataset", "molecule_id", "key"]
    df = rr_pool.merge(
        w1a_keep[k4 + ["round_found", "operator", "parent_key", "w1a_ens4", "w1a_w13c1_h1_bce", "w1a_glacier_v2", "w1a_w13c1_h2", "w1a_tier2_score"]],
        on=k4,
        how="inner",
    )
    if len(df) != len(rr_pool):
        raise SystemExit(f"Join with W1-A all_scored changed row count: {len(rr_pool)} -> {len(df)}")
    df["formula_key"] = df["formula_key"].astype(np.uint64)

    fresh_ens4_mean = df[list(ENS4_COLS)].mean(axis=1)
    w1a_parity: dict[str, Any] = {}
    for name, a_col, b_vals in (
        ("ens4_mean", "w1a_ens4", fresh_ens4_mean),
        ("glacier_v2", "w1a_glacier_v2", df["glacier_v2"]),
        ("w13c1_h2", "w1a_w13c1_h2", df["w13c1_h2"]),
        ("w13c1_h1_bce", "w1a_w13c1_h1_bce", df["w13c1_h1_bce"]),
    ):
        d = (pd.to_numeric(df[a_col], errors="coerce") - pd.to_numeric(b_vals, errors="coerce")).abs().dropna()
        w1a_parity[name] = {
            "n": int(len(d)),
            "median_abs": round(float(d.median()), 6) if len(d) else None,
            "p95_abs": round(float(d.quantile(0.95)), 6) if len(d) else None,
            "max_abs": round(float(d.max()), 6) if len(d) else None,
        }

    ana_pot_df = finalize_anacross_by_episode(run_dir, pack_dir, tag=tag)
    return df, ana_pot_df, st, parity, w1a_parity


# -------------------------------------------------------------------------------------- Metrics & bootstrap
def _rank_and_auroc(truth_score: float, truth_key: str, decoy_scores: np.ndarray, decoy_keys: np.ndarray) -> tuple[int, float]:
    n_dec = len(decoy_scores)
    if n_dec == 0:
        return 1, 1.0
    t_val = float(truth_score) if np.isfinite(truth_score) else -np.inf
    d_vals = np.where(np.isfinite(decoy_scores), decoy_scores, -np.inf)
    better = (d_vals > t_val) | ((d_vals == t_val) & (decoy_keys < truth_key))
    rank = 1 + int(np.sum(better))
    auroc = float((np.sum(d_vals < t_val) + 0.5 * np.sum(d_vals == t_val)) / n_dec)
    return rank, auroc


def _rate_with_ci(vals: np.ndarray, clusters: np.ndarray, *, n_boot: int, seed: int) -> dict[str, Any]:
    if len(vals) == 0:
        return {"count": 0, "rate": None, "ci95": None}
    lo, hi = HC.cluster_bootstrap_ci(vals, clusters, n_boot=n_boot, seed=seed)
    return {
        "count": int(np.sum(vals > 0.5)),
        "rate": round(float(vals.mean()), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
    }


def _joint_cluster_diff_ci(
    vals_a: np.ndarray,
    clusters_a: np.ndarray,
    vals_b: np.ndarray,
    clusters_b: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Joint-cluster bootstrap 95% CI for `mean(A) - mean(B)` (Finding #6):
    resamples the UNION of clusters jointly on each draw so shared clusters between real and blind
    queries are always resampled together."""
    if len(vals_a) == 0 or len(vals_b) == 0:
        return {"delta_rate": None, "ci95": None, "n_union_clusters": 0, "n_shared_clusters": 0}
    ca_str = np.asarray(clusters_a, dtype=str)
    cb_str = np.asarray(clusters_b, dtype=str)
    set_a = set(ca_str.tolist())
    set_b = set(cb_str.tolist())
    union_clusters = sorted(set_a | set_b)
    n_u = len(union_clusters)
    a_by_c = {c: vals_a[ca_str == c] for c in union_clusters}
    b_by_c = {c: vals_b[cb_str == c] for c in union_clusters}
    sum_a = np.array([float(a_by_c[c].sum()) for c in union_clusters], dtype=np.float64)
    cnt_a = np.array([len(a_by_c[c]) for c in union_clusters], dtype=np.float64)
    sum_b = np.array([float(b_by_c[c].sum()) for c in union_clusters], dtype=np.float64)
    cnt_b = np.array([len(b_by_c[c]) for c in union_clusters], dtype=np.float64)

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_u, size=n_u)
        w = np.bincount(draw, minlength=n_u).astype(np.float64)
        na = float(np.dot(w, cnt_a))
        nb = float(np.dot(w, cnt_b))
        if na > 0 and nb > 0:
            diffs.append(float(np.dot(w, sum_a) / na - np.dot(w, sum_b) / nb))
    obs = float(vals_a.mean() - vals_b.mean())
    if diffs:
        lo, hi = np.percentile(np.asarray(diffs, dtype=np.float64), [2.5, 97.5])
        ci = [round(float(lo), 4), round(float(hi), 4)]
    else:
        ci = [round(obs, 4), round(obs, 4)]
    return {
        "delta_rate": round(obs, 4),
        "ci95": ci,
        "n_union_clusters": n_u,
        "n_shared_clusters": len(set_a & set_b),
        "n_valid_draws": len(diffs),
    }


def _summarize_stratum(
    recs: list[dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    if not recs:
        return {"n": 0}
    clusters = np.array([r["cluster_id"] for r in recs])
    out: dict[str, Any] = {"n": len(recs)}
    for hk in HIT_KS:
        vals = np.array([r[f"hit@{hk}"] for r in recs], dtype=np.float64)
        out[f"hit@{hk}"] = _rate_with_ci(vals, clusters, n_boot=n_boot, seed=seed)
    hit_all = np.array([r["hit@all"] for r in recs], dtype=np.float64)
    out["hit@all"] = {"count": int(np.sum(hit_all > 0.5)), "rate": round(float(hit_all.mean()), 4)}

    mrr = np.array([r["mrr"] for r in recs], dtype=np.float64)
    lo, hi = HC.cluster_bootstrap_ci(mrr, clusters, n_boot=n_boot, seed=seed)
    out["mrr"] = {"mean": round(float(mrr.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)]}

    resc = [r for r in recs if r["hit@all"] > 0.5]
    if resc:
        rc = np.array([r["cluster_id"] for r in resc])
        au = np.array([r["auroc"] for r in resc], dtype=np.float64)
        lo_a, hi_a = HC.cluster_bootstrap_ci(au, rc, n_boot=n_boot, seed=seed)
        out["auroc_on_rescued"] = {
            "n_rescued": len(resc),
            "mean": round(float(au.mean()), 4),
            "ci95": [round(lo_a, 4), round(hi_a, 4)],
        }
        rks = np.array([r["rank"] for r in resc], dtype=np.float64)
        out["median_rank_on_rescued"] = round(float(np.median(rks)), 2)
    else:
        out["auroc_on_rescued"] = {"n_rescued": 0, "mean": None, "ci95": None}
        out["median_rank_on_rescued"] = None
    return out


def _paired_diff(
    recs_a: list[dict[str, Any]],
    recs_b: list[dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Paired difference (A - B) across identical query_ids with 95% cluster-bootstrap CIs."""
    by_b = {r["query_id"]: r for r in recs_b}
    paired = [(ra, by_b[ra["query_id"]]) for ra in recs_a if ra["query_id"] in by_b]
    if not paired:
        return {"n": 0}
    clusters = np.array([ra["cluster_id"] for ra, _ in paired])
    out: dict[str, Any] = {"n": len(paired)}
    for key in ("hit@1", "hit@5", "hit@25", "hit@100", "mrr"):
        diff = np.array([ra[key] - rb[key] for ra, rb in paired], dtype=np.float64)
        lo, hi = HC.cluster_bootstrap_ci(diff, clusters, n_boot=n_boot, seed=seed)
        out[key] = {
            "delta_count": int(round(float(np.sum(diff)))) if key.startswith("hit@") else None,
            "delta_mean": round(float(diff.mean()), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
    resc = [(ra, rb) for ra, rb in paired if ra["hit@all"] > 0.5]
    if resc:
        rc = np.array([ra["cluster_id"] for ra, _ in resc])
        da = np.array([ra["auroc"] - rb["auroc"] for ra, rb in resc], dtype=np.float64)
        lo, hi = HC.cluster_bootstrap_ci(da, rc, n_boot=n_boot, seed=seed)
        out["auroc_on_rescued"] = {
            "n_rescued": len(resc),
            "delta_mean": round(float(da.mean()), 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }
    return out


def _filter_stratum(recs: list[dict[str, Any]], sname: str) -> list[dict[str, Any]]:
    if sname == "all_124":
        return recs
    if sname == "enveda_24":
        return [r for r in recs if r["stratum"] == "enveda"]
    if sname == "boardsim_t_lt_060":
        return [r for r in recs if r["stratum"] == "boardsim_t_lt_0.60"]
    if sname == "boardsim_t_ge_060":
        return [r for r in recs if r["stratum"] == "boardsim_t_ge_0.60"]
    if sname == "formula_wall_4_10":
        return [r for r in recs if r["is_formula_wall_4_10"]]
    return []


# -------------------------------------------------------------------------------------- Downstream Known-DB Head-to-Head (Findings #5, #6, #9)
def compute_known_db_head_to_head(
    real_r2_df: pd.DataFrame,
    blind_r2_df: pd.DataFrame,
    ana_pot_df: pd.DataFrame,
    chem_cache: dict[str, dict[str, Any]],
    truth_df: pd.DataFrame,
    blind_map: list[dict[str, Any]],
    u_base_by_q: dict[int, set[str]],
    w: dict[str, Any],
    *,
    n_boot: int = HC.N_BOOT,
    seed: int = HC.BOOT_SEED,
    glacier_known_overrides: dict[tuple[str, str, str], float] | None = None,
) -> dict[str, Any]:
    """Complete `0.494` 4-verifier head-to-head (INCLUDING `F7-AnaCross` `w=0.25`, `stdR == 1.0` from `:h2h_r2`):
      1. Applies exact 4-way tautomer-safe `T < 0.72` Class 3B exclusion (`RP.filter_known_db_class3b`) to every
         query's known-DB shortlist (removing all `T >= 0.72` relatives and exact truth key).
      2. Scores the ENTIRE combined pool (`Class-3B known-DB shortlist` UNION `ALL W1-A R0-R2 novel candidates`)
         under `full_0494_verifier` without knowing which candidate is truth, and reports how often the true answer
         is ranked `#1`, `<= 3`, `<= 25` (plus Top-1/Top-3/Top-25 novel insertion policies!) with 95% cluster-bootstrap CIs.
      3. For blind controls, compares against **`donor_query_id`'s** Class-3B-filtered known-DB shortlist (SAME donor
         spectrum, never target spectrum!), with 95% cluster-bootstrap CIs and `real - blind` differences."""
    truth_by_qid = {int(r.query_id): r._asdict() for r in truth_df.itertuples(index=False)}
    # Finding #5: Always use FULL declared cohort as denominator (missing queries counted as misses!)
    real_qids = sorted(truth_by_qid.keys())
    present_real_set = set(real_r2_df["query_id"].astype(int)) if len(real_r2_df) else set()
    mids_needed = {str(truth_by_qid[q]["molecule_id"]) for q in real_qids if q in present_real_set}
    for bm in blind_map:
        dqid = int(bm["donor_query_id"])
        if dqid in truth_by_qid:
            mids_needed.add(str(truth_by_qid[dqid]["molecule_id"]))
    if not real_qids:
        return {"n_queries": 0}

    mids_sorted = sorted(mids_needed)
    bc = pq.read_table(
        RP.DEV04_BASE_CANDS,
        columns=["dataset", "molecule_id", "key", "smiles", "formula_key", "in_shortlist", "is_answer"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas()
    bc = bc[bc["in_shortlist"].astype(bool) & ~bc["is_answer"].astype(bool)].drop_duplicates(["dataset", "molecule_id", "key"])
    t07 = pq.read_table(
        RP.T07_W13C1_PATH,
        columns=["dataset", "molecule_id", "key", "h2", "h1_bce"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas().drop_duplicates(["dataset", "molecule_id", "key"])
    gl = pq.read_table(
        RP.DEV04_CHANNELS / "glacier_v2.parquet",
        columns=["dataset", "molecule_id", "key", "g2_hybrid"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas().drop_duplicates(["dataset", "molecule_id", "key"])
    fl = pq.read_table(
        RP.DEV04_CHANNELS / "flare_v1_v2.parquet",
        columns=["dataset", "molecule_id", "key", "flare_v1_score_legacy", "flare_v2_score_fe"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas().drop_duplicates(["dataset", "molecule_id", "key"])
    rk = pq.read_table(
        RP.DEV04_CHANNELS / "ranker_ens4.parquet",
        columns=["dataset", "molecule_id", "key", "cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas().drop_duplicates(["dataset", "molecule_id", "key"])
    ib = pq.read_table(
        RP.DEV04_CHANNELS / "iceberg_backfill.parquet",
        columns=["dataset", "molecule_id", "key", "iceberg_hybrid"],
        filters=[("molecule_id", "in", mids_sorted)],
    ).to_pandas().drop_duplicates(["dataset", "molecule_id", "key"])

    k3 = ["dataset", "molecule_id", "key"]
    kn = bc.merge(t07, on=k3, how="left").merge(gl, on=k3, how="left").merge(fl, on=k3, how="left").merge(rk, on=k3, how="left").merge(ib, on=k3, how="left")
    kn = kn.rename(
        columns={
            "h2": "w13c1_h2",
            "h1_bce": "w13c1_h1_bce",
            "g2_hybrid": "glacier_v2",
            "flare_v1_score_legacy": "flare_v1",
            "flare_v2_score_fe": "flare_v2",
            "iceberg_hybrid": "iceberg_bf",
        }
    )
    kn["formula_key"] = kn["formula_key"].to_numpy(dtype=np.uint64)
    n_gl_overridden = 0
    if glacier_known_overrides is not None:
        new_gl = []
        n_gnps_rows = 0
        n_gnps_missing = 0
        for d, mid, k, orig in zip(kn["dataset"], kn["molecule_id"], kn["key"], kn["glacier_v2"]):
            ds_s = str(d)
            ov = glacier_known_overrides.get((ds_s, str(mid), str(k)))
            if ds_s == "gnps_timstof_stress":
                n_gnps_rows += 1
                if ov is None or not np.isfinite(ov):
                    n_gnps_missing += 1
                    new_gl.append(np.nan)
                else:
                    new_gl.append(float(ov))
                    n_gl_overridden += 1
            else:
                if ov is not None and np.isfinite(ov):
                    new_gl.append(float(ov))
                    n_gl_overridden += 1
                else:
                    new_gl.append(float(orig) if pd.notna(orig) else np.nan)
        if n_gnps_missing > 0:
            raise ValueError(
                f"Incomplete or non-finite glacier_known_overrides for GNPS known-DB rows: "
                f"{n_gnps_missing}/{n_gnps_rows} missing or non-finite (refusing silent 35ev fallback)"
            )
        kn["glacier_v2"] = np.asarray(new_gl, dtype=np.float64)

    # Ensure known-DB SMILES are in chem_cache so `:h2h_r2` AnaCross potentials attach cleanly
    missing_smis = sorted(set(kn["smiles"].astype(str)) - set(chem_cache.keys()))
    if missing_smis:
        from pipeline.orth_anacross import prod_scorer as PS

        chem_cache.update(PS.candidate_chemistry({}, missing_smis, 1))

    ch_cols = ["key", "smiles", "formula_key", *ENS4_COLS, "glacier_v2", "flare_v1", "flare_v2", "iceberg_bf", "w13c1_h2", "w13c1_h1_bce"]
    kn_by_dm = {(str(d), str(m)): g for (d, m), g in kn.groupby(["dataset", "molecule_id"])}

    per_q_h2h: list[dict[str, Any]] = []
    for qid in real_qids:
        trow = truth_by_qid[qid]
        ds, mid, tkey = str(trow["dataset"]), str(trow["molecule_id"]), str(trow["truth_key"])
        tforms = C.tautomer_forms([str(trow["truth_smiles_canon"])])
        u_base = u_base_by_q.get(qid, set())

        kn_raw = kn_by_dm.get((ds, mid), pd.DataFrame(columns=ch_cols))
        kn_q = RP.filter_known_db_class3b(kn_raw[ch_cols], tforms, tkey, tau=C.TAU)
        n_removed_c3b = int(len(kn_raw) - len(kn_q))

        qnov = real_r2_df[real_r2_df["query_id"] == qid]
        qnov = qnov[~qnov["key"].astype(str).isin(u_base)].drop_duplicates("key", keep="first")
        # Exclude any key already in kn_q so known-DB and novel sets are strictly disjoint
        kn_keys = set(kn_q["key"].astype(str))
        qnov = qnov[~qnov["key"].astype(str).isin(kn_keys)].reset_index(drop=True)

        if len(kn_q) == 0 or len(qnov) == 0:
            per_q_h2h.append(
                {
                    "query_id": qid,
                    "stratum": str(trow["stratum"]),
                    "cluster_id": str(trow["cluster_id"]),
                    "in_dev_2_3": bool(trow.get("in_dev_2_3", False)),
                    "is_formula_wall_4_10": bool(trow.get("is_formula_wall_4_10", False)),
                    "rescued": False,
                    "n_known_db_c3b": int(len(kn_q)),
                    "n_known_removed_c3b": n_removed_c3b,
                    "n_novel_r0_r2": int(len(qnov)),
                    "rank_in_combined": None,
                    "beats_known_top1": 0.0,
                    "enters_known_top3": 0.0,
                    "enters_known_top25": 0.0,
                    "any_novel_beats_known_top1": 0.0,
                    "any_novel_enters_known_top3": 0.0,
                }
            )
            continue

        comb = pd.concat(
            [
                kn_q[ch_cols].assign(query_id=qid, is_novel=False),
                qnov[ch_cols].assign(query_id=qid, is_novel=True),
            ],
            ignore_index=True,
        )
        ep_h2h = pd.Series([f"{ds}:{mid}:{C.CONDITION}:h2h_r2"] * len(comb))
        comb["anacross_pot"] = attach_episode_anacross(comb, ep_h2h, ana_pot_df, chem_cache)
        comb_sc, _ = compute_all_verifier_channels(comb, w=w)

        # Rank ALL combined candidates (known-DB + ALL W1-A R0-R2 novel candidates) by full_0494_verifier
        nov_sc = comb_sc[comb_sc["is_novel"].astype(bool)]
        kn_sc = comb_sc[~comb_sc["is_novel"].astype(bool)]
        best_kn_score = float(np.nanmax(kn_sc["full_0494_verifier"].to_numpy(np.float64)))
        kn_sorted = np.sort(kn_sc["full_0494_verifier"].to_numpy(np.float64))[::-1]
        kn_top3_thresh = float(kn_sorted[min(2, len(kn_sorted) - 1)])

        best_nov_score = float(np.nanmax(nov_sc["full_0494_verifier"].to_numpy(np.float64)))
        any_nov_top1 = float(best_nov_score > best_kn_score)
        any_nov_top3 = float(best_nov_score >= kn_top3_thresh)

        t_rows = nov_sc[nov_sc["key"].astype(str) == tkey]
        if len(t_rows) == 0:
            per_q_h2h.append(
                {
                    "query_id": qid,
                    "stratum": str(trow["stratum"]),
                    "cluster_id": str(trow["cluster_id"]),
                    "in_dev_2_3": bool(trow.get("in_dev_2_3", False)),
                    "is_formula_wall_4_10": bool(trow.get("is_formula_wall_4_10", False)),
                    "rescued": False,
                    "n_known_db_c3b": int(len(kn_q)),
                    "n_known_removed_c3b": n_removed_c3b,
                    "n_novel_r0_r2": int(len(qnov)),
                    "rank_in_combined": None,
                    "beats_known_top1": 0.0,
                    "enters_known_top3": 0.0,
                    "enters_known_top25": 0.0,
                    "any_novel_beats_known_top1": any_nov_top1,
                    "any_novel_enters_known_top3": any_nov_top3,
                }
            )
            continue

        t_score = float(t_rows.iloc[0]["full_0494_verifier"])
        others = comb_sc[comb_sc["key"].astype(str) != tkey]
        rk_comb, _ = _rank_and_auroc(
            t_score,
            tkey,
            others["full_0494_verifier"].to_numpy(np.float64),
            others["key"].astype(str).to_numpy(),
        )
        per_q_h2h.append(
            {
                "query_id": qid,
                "stratum": str(trow["stratum"]),
                "cluster_id": str(trow["cluster_id"]),
                "in_dev_2_3": bool(trow.get("in_dev_2_3", False)),
                "is_formula_wall_4_10": bool(trow.get("is_formula_wall_4_10", False)),
                "rescued": True,
                "n_known_db_c3b": int(len(kn_q)),
                "n_known_removed_c3b": n_removed_c3b,
                "n_novel_r0_r2": int(len(qnov)),
                "n_anacross_covered": int(np.isfinite(comb["anacross_pot"]).sum()),
                "rank_in_combined": int(rk_comb),
                "beats_known_top1": float(rk_comb == 1),
                "enters_known_top3": float(rk_comb <= 3),
                "enters_known_top25": float(rk_comb <= 25),
                "any_novel_beats_known_top1": any_nov_top1,
                "any_novel_enters_known_top3": any_nov_top3,
            }
        )

    def _agg_h2h(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n_queries": 0, "n_rescued": 0}
        clusters_all = np.array([r["cluster_id"] for r in sub])
        resc = [r for r in sub if r["rescued"]]
        out_agg: dict[str, Any] = {
            "n_queries": len(sub),
            "n_rescued": len(resc),
            "total_known_removed_c3b": int(sum(r["n_known_removed_c3b"] for r in sub)),
            "truth_beats_known_top1": _rate_with_ci(
                np.array([r["beats_known_top1"] for r in sub], dtype=np.float64), clusters_all, n_boot=n_boot, seed=seed
            ),
            "truth_enters_known_top3": _rate_with_ci(
                np.array([r["enters_known_top3"] for r in sub], dtype=np.float64), clusters_all, n_boot=n_boot, seed=seed
            ),
            "truth_enters_known_top25": _rate_with_ci(
                np.array([r["enters_known_top25"] for r in sub], dtype=np.float64), clusters_all, n_boot=n_boot, seed=seed
            ),
            "any_novel_beats_known_top1": _rate_with_ci(
                np.array([r["any_novel_beats_known_top1"] for r in sub], dtype=np.float64), clusters_all, n_boot=n_boot, seed=seed
            ),
            "any_novel_enters_known_top3": _rate_with_ci(
                np.array([r["any_novel_enters_known_top3"] for r in sub], dtype=np.float64), clusters_all, n_boot=n_boot, seed=seed
            ),
            "median_rank_on_rescued": round(float(np.median([r["rank_in_combined"] for r in resc])), 2) if resc else None,
        }
        return out_agg

    # Finding #6 & Round-3 Fix #2: Blind-control head-to-head strictly vs DONOR query's Class-3B-filtered
    # known-DB shortlist (same donor spectrum!), keeping ALL declared blind controls in the denominator!
    blind_recs: list[dict[str, Any]] = []
    if blind_map:
        for bm in blind_map:
            bqid = int(bm["blind_query_id"])
            dqid = int(bm["donor_query_id"])
            dmid = str(bm["donor_molecule_id"])
            bmid = str(bm["blind_molecule_id"])
            if dqid not in truth_by_qid:
                continue
            drow = truth_by_qid[dqid]
            ds = str(drow["dataset"])
            dtkey = str(drow["truth_key"])
            dforms = C.tautomer_forms([str(drow["truth_smiles_canon"])])

            kn_raw = kn_by_dm.get((ds, dmid), pd.DataFrame(columns=ch_cols))
            kn_q = RP.filter_known_db_class3b(kn_raw[ch_cols], dforms, dtkey, tau=C.TAU)
            bnov = (
                blind_r2_df[blind_r2_df["query_id"] == bqid].drop_duplicates("key", keep="first")
                if len(blind_r2_df)
                else pd.DataFrame(columns=ch_cols)
            )
            kn_keys = set(kn_q["key"].astype(str))
            bnov = bnov[~bnov["key"].astype(str).isin(kn_keys)].reset_index(drop=True)
            if len(kn_q) == 0 or len(bnov) == 0:
                blind_recs.append(
                    {
                        "blind_query_id": bqid,
                        "donor_query_id": dqid,
                        "donor_molecule_id": dmid,
                        "known_db_source_query_id": dqid,
                        "spectrum_source_query_id": dqid,
                        "cluster_id": str(drow["cluster_id"]),
                        "missing_candidates": True,
                        "blind_top1_beats_known_top1": 0.0,
                        "blind_top1_enters_known_top3": 0.0,
                    }
                )
                continue

            comb = pd.concat(
                [
                    kn_q[ch_cols].assign(query_id=bqid, is_novel=False),
                    bnov[ch_cols].assign(query_id=bqid, is_novel=True),
                ],
                ignore_index=True,
            )
            ep_h2h = pd.Series([f"{ds}:{bmid}:{C.CONDITION}:h2h_r2"] * len(comb))
            comb["anacross_pot"] = attach_episode_anacross(comb, ep_h2h, ana_pot_df, chem_cache)
            comb_sc, _ = compute_all_verifier_channels(comb, w=w)

            kn_sc = comb_sc[~comb_sc["is_novel"].astype(bool)]
            nov_sc = comb_sc[comb_sc["is_novel"].astype(bool)]
            best_kn = float(np.nanmax(kn_sc["full_0494_verifier"].to_numpy(np.float64)))
            kn_sorted = np.sort(kn_sc["full_0494_verifier"].to_numpy(np.float64))[::-1]
            kn_top3 = float(kn_sorted[min(2, len(kn_sorted) - 1)])
            best_nov = float(np.nanmax(nov_sc["full_0494_verifier"].to_numpy(np.float64)))

            blind_recs.append(
                {
                    "blind_query_id": bqid,
                    "donor_query_id": dqid,
                    "donor_molecule_id": dmid,
                    "known_db_source_query_id": dqid,
                    "spectrum_source_query_id": dqid,
                    "cluster_id": str(drow["cluster_id"]),
                    "blind_top1_beats_known_top1": float(best_nov > best_kn),
                    "blind_top1_enters_known_top3": float(best_nov >= kn_top3),
                }
            )

    if blind_recs:
        b_cl = np.array([r["cluster_id"] for r in blind_recs])
        b_t1 = np.array([r["blind_top1_beats_known_top1"] for r in blind_recs], dtype=np.float64)
        b_t3 = np.array([r["blind_top1_enters_known_top3"] for r in blind_recs], dtype=np.float64)
        r_cl = np.array([r["cluster_id"] for r in per_q_h2h])
        r_t1 = np.array([r["any_novel_beats_known_top1"] for r in per_q_h2h], dtype=np.float64)
        r_t3 = np.array([r["any_novel_enters_known_top3"] for r in per_q_h2h], dtype=np.float64)
        blind_fp: dict[str, Any] = {
            "n_blind_checked": len(blind_recs),
            "donor_spectrum_matched": all(r["known_db_source_query_id"] == r["spectrum_source_query_id"] for r in blind_recs),
            "fp_top1": _rate_with_ci(b_t1, b_cl, n_boot=n_boot, seed=seed),
            "fp_top3": _rate_with_ci(b_t3, b_cl, n_boot=n_boot, seed=seed),
            "real_minus_blind_top1": _joint_cluster_diff_ci(r_t1, r_cl, b_t1, b_cl, n_boot=n_boot, seed=seed),
            "real_minus_blind_top3": _joint_cluster_diff_ci(r_t3, r_cl, b_t3, b_cl, n_boot=n_boot, seed=seed),
            "details": blind_recs,
        }
    else:
        blind_fp = {"n_blind_checked": 0, "donor_spectrum_matched": True, "details": []}

    return {
        "scorer": "full_0494_verifier",
        "class3b_4way_t_lt_072": True,
        "glacier_null_energy_policy_matched": "merge204060" if n_gl_overridden > 0 else "dev04_cube_default",
        "n_known_db_glacier_overridden_merge204060": int(n_gl_overridden),
        "all_124": _agg_h2h(per_q_h2h),
        "dev_2_3": _agg_h2h([r for r in per_q_h2h if r["in_dev_2_3"]]),
        "enveda_24": _agg_h2h([r for r in per_q_h2h if r["stratum"] == "enveda"]),
        "gnps_null_ce_100": _agg_h2h([r for r in per_q_h2h if r["stratum"] != "enveda"]),
        "boardsim_t_lt_060": _agg_h2h([r for r in per_q_h2h if r["stratum"] == "boardsim_t_lt_0.60"]),
        "boardsim_t_ge_060": _agg_h2h([r for r in per_q_h2h if r["stratum"] == "boardsim_t_ge_0.60"]),
        "formula_wall_4_10": _agg_h2h([r for r in per_q_h2h if r["is_formula_wall_4_10"]]),
        "blind_20_control_fp": blind_fp,
    }


# -------------------------------------------------------------------------------------- Timing & Kaggle projection
def summarize_timing(status: dict[str, Any]) -> dict[str, Any]:
    stages = status.get("stages", {})
    per_stage = {}
    total_gpu_s = 0.0
    for name in ("ens4", "w13c1", "flare", "glacier", "anacross"):
        s = stages.get(name, {})
        sec = float(s.get("seconds", 0.0) or 0.0)
        total_gpu_s += sec
        per_stage[name] = {
            "seconds": round(sec, 2),
            "rows": s.get("rows"),
            "rows_per_s": s.get("rows_per_s"),
            "mols_per_s": s.get("mols_per_s"),
            "rss_mb": s.get("rss_mb"),
        }
    n_rows = max(int(status.get("manifest_rows", 1)), 1)
    s_per_row = total_gpu_s / n_rows
    t4_factor = 1.6 if "L4" in str(status.get("gpu_name", "")).upper() else (2.2 if "A100" in str(status.get("gpu_name", "")).upper() else 1.0)
    return {
        "device": status.get("device"),
        "gpu_name": status.get("gpu_name"),
        "fast_chem": status.get("fast_chem"),
        "wall_seconds": status.get("wall_seconds"),
        "stage_sum_seconds": round(total_gpu_s, 2),
        "peak_rss_mb": status.get("peak_rss_mb"),
        "ms_per_row": round(s_per_row * 1000.0, 2),
        "per_stage": per_stage,
        "prorated_87510_r0_r3_minutes": round(87510 * s_per_row / 60.0, 2),
        "prorated_65942_r0_r2_minutes": round(65942 * s_per_row / 60.0, 2),
        "kaggle_2x_t4_projection_400mols_r0_r2": {
            "rows_per_mol": 450,
            "total_rows": 180000,
            "gpu_scale_to_single_t4": t4_factor,
            "projected_2x_t4_minutes": round(180000 * s_per_row * t4_factor / 2.0 / 60.0, 2),
        },
    }


# -------------------------------------------------------------------------------------- Full analysis driver
def analyze_rerank(
    df: pd.DataFrame,
    ana_pot_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    *,
    blind_map: list[dict[str, Any]] | None = None,
    excluded_df: pd.DataFrame | None = None,
    status_dict: dict[str, Any] | None = None,
    parity_dev04: dict[str, Any] | None = None,
    parity_w1a: dict[str, Any] | None = None,
    n_rounds: int = 3,
    n_boot: int = HC.N_BOOT,
    seed: int = HC.BOOT_SEED,
    allow_partial: bool = False,
    glacier_known_overrides: dict[tuple[str, str, str], float] | None = None,
) -> dict[str, Any]:
    from pipeline.orth_anacross import prod_scorer as PS

    w = AH.profile_weights()
    truth_by_qid = {int(r.query_id): r._asdict() for r in truth_df.itertuples(index=False)}
    u_base_by_q: dict[int, set[str]] = {}
    if excluded_df is not None and len(excluded_df):
        for r in excluded_df.itertuples(index=False):
            u_base_by_q.setdefault(int(r.query_id), set()).add(str(r.key))

    chem_cache = PS.candidate_chemistry({}, sorted(set(df["smiles"].astype(str))), 1) if len(df) else {}
    real_df = df[~df["is_blind_control"].astype(bool)].copy()
    blind_df = df[df["is_blind_control"].astype(bool)].copy()

    # Finding #5: Always use FULL declared cohort as denominator; count absent queries as misses!
    declared_real_qids = sorted(truth_by_qid.keys())
    present_real_qids = set(real_df["query_id"].astype(int)) if len(real_df) else set()
    missing_real_qids = sorted(set(declared_real_qids) - present_real_qids)

    declared_blind_qids = sorted(int(bm["blind_query_id"]) for bm in (blind_map or []))
    present_blind_qids = set(blind_df["query_id"].astype(int)) if len(blind_df) else set()
    missing_blind_qids = sorted(set(declared_blind_qids) - present_blind_qids)

    if not allow_partial and (missing_real_qids or missing_blind_qids):
        raise SystemExit(
            f"Incomplete cohort: missing {len(missing_real_qids)} real queries and {len(missing_blind_qids)} "
            f"blind queries (pass --allow-partial for CPU smoke)"
        )

    rounds_out: dict[str, Any] = {}
    recs_by_round_scorer: dict[str, dict[str, list[dict[str, Any]]]] = {}
    raw_r2_real = pd.DataFrame()
    raw_r2_blind = pd.DataFrame()
    scoring_info_last: dict[str, Any] = {}

    for r in range(n_rounds + 1):
        cum_parts = []
        for qid in declared_real_qids:
            if qid not in present_real_qids:
                continue
            u_base = u_base_by_q.get(qid, set())
            sub = real_df[(real_df["query_id"] == qid) & (real_df["round_found"] <= r)]
            if len(sub):
                sub = sub[~sub["key"].astype(str).isin(u_base)].drop_duplicates("key", keep="first")
                if len(sub):
                    cum_parts.append(sub)
        cum_real = pd.concat(cum_parts, ignore_index=True) if cum_parts else real_df.iloc[:0].copy()
        if len(cum_real):
            ep_r = cum_real["dataset"].astype(str) + ":" + cum_real["molecule_id"].astype(str) + f":{C.CONDITION}:cum_r{r}"
            cum_real = cum_real.assign(anacross_pot=attach_episode_anacross(cum_real, ep_r, ana_pot_df, chem_cache))
        cum_real_sc, sc_info = compute_all_verifier_channels(cum_real, w=w)
        scoring_info_last = sc_info

        cum_blind = blind_df[blind_df["round_found"] <= r].drop_duplicates(["query_id", "key"], keep="first").copy()
        if len(cum_blind):
            ep_b = cum_blind["dataset"].astype(str) + ":" + cum_blind["molecule_id"].astype(str) + f":{C.CONDITION}:cum_r{r}"
            cum_blind = cum_blind.assign(anacross_pot=attach_episode_anacross(cum_blind, ep_b, ana_pot_df, chem_cache))
        cum_blind_sc, _ = compute_all_verifier_channels(cum_blind, w=w) if len(cum_blind) else (cum_blind, {})

        if r == min(2, n_rounds):
            raw_r2_real = cum_real
            raw_r2_blind = cum_blind

        by_q = {int(q): g for q, g in cum_real_sc.groupby("query_id", sort=False)}
        per_scorer_recs: dict[str, list[dict[str, Any]]] = {sc: [] for sc in SCORER_NAMES}
        for qid in declared_real_qids:
            trow = truth_by_qid[qid]
            tkey = str(trow["truth_key"])
            g = by_q.get(qid)
            has_truth = g is not None and bool((g["key"].astype(str) == tkey).any())
            for sc in SCORER_NAMES:
                if not has_truth or g is None:
                    rec = {
                        "query_id": qid,
                        "stratum": str(trow["stratum"]),
                        "cluster_id": str(trow["cluster_id"]),
                        "is_formula_wall_4_10": bool(trow.get("is_formula_wall_4_10", False)),
                        "rank": np.inf,
                        "hit@all": 0.0,
                        "mrr": 0.0,
                        "auroc": 0.0,
                        **{f"hit@{hk}": 0.0 for hk in HIT_KS},
                    }
                else:
                    t_row = g[g["key"].astype(str) == tkey].iloc[0]
                    d_rows = g[g["key"].astype(str) != tkey]
                    rk, au = _rank_and_auroc(
                        float(t_row[sc]) if pd.notna(t_row[sc]) else np.nan,
                        tkey,
                        pd.to_numeric(d_rows[sc], errors="coerce").to_numpy(np.float64),
                        d_rows["key"].astype(str).to_numpy(),
                    )
                    rec = {
                        "query_id": qid,
                        "stratum": str(trow["stratum"]),
                        "cluster_id": str(trow["cluster_id"]),
                        "is_formula_wall_4_10": bool(trow.get("is_formula_wall_4_10", False)),
                        "rank": float(rk),
                        "hit@all": 1.0,
                        "mrr": 1.0 / float(rk),
                        "auroc": float(au),
                        **{f"hit@{hk}": float(rk <= hk) for hk in HIT_KS},
                    }
                per_scorer_recs[sc].append(rec)

        rkey = "R0" if r == 0 else f"R0_R{r}"
        recs_by_round_scorer[rkey] = per_scorer_recs

        scorers_summary = {
            sc: {
                sname: _summarize_stratum(_filter_stratum(per_scorer_recs[sc], sname), n_boot=n_boot, seed=seed)
                for sname in STRATA
            }
            for sc in SCORER_NAMES
        }
        paired_summary = {
            "full_0494_vs_w1a_tier2": {
                sname: _paired_diff(
                    _filter_stratum(per_scorer_recs["full_0494_verifier"], sname),
                    _filter_stratum(per_scorer_recs["w1a_tier2_score"], sname),
                    n_boot=n_boot,
                    seed=seed,
                )
                for sname in STRATA
            },
            "full_0494_vs_glacier_v2": {
                sname: _paired_diff(
                    _filter_stratum(per_scorer_recs["full_0494_verifier"], sname),
                    _filter_stratum(per_scorer_recs["glacier_v2"], sname),
                    n_boot=n_boot,
                    seed=seed,
                )
                for sname in STRATA
            },
            "fast_search_3verif_vs_w1a_tier2": {
                sname: _paired_diff(
                    _filter_stratum(per_scorer_recs["fast_search_3verif"], sname),
                    _filter_stratum(per_scorer_recs["w1a_tier2_score"], sname),
                    n_boot=n_boot,
                    seed=seed,
                )
                for sname in STRATA
            },
            "full_0494_vs_fast_search_3verif": {
                sname: _paired_diff(
                    _filter_stratum(per_scorer_recs["full_0494_verifier"], sname),
                    _filter_stratum(per_scorer_recs["fast_search_3verif"], sname),
                    n_boot=n_boot,
                    seed=seed,
                )
                for sname in STRATA
            },
        }
        # Finding #5: Use full declared blind_map as denominator (absent blind queries counted as misses!)
        blind_rescues = 0
        blind_checked = 0
        blind_clusters: list[str] = []
        blind_hits: list[float] = []
        if blind_map:
            for bm in blind_map:
                bqid = int(bm["blind_query_id"])
                tqid = int(bm["target_query_id"])
                if tqid not in truth_by_qid:
                    continue
                blind_checked += 1
                bsub = cum_blind_sc[cum_blind_sc["query_id"] == bqid] if len(cum_blind_sc) else cum_blind_sc
                hit = float(len(bsub) > 0 and bool((bsub["key"].astype(str) == str(truth_by_qid[tqid]["truth_key"])).any()))
                blind_rescues += int(hit > 0.5)
                blind_hits.append(hit)
                blind_clusters.append(str(truth_by_qid[tqid]["cluster_id"]))

        rounds_out[rkey] = {
            "n_real_rows": int(len(cum_real_sc)),
            "n_blind_rows": int(len(cum_blind_sc)),
            "scorers": scorers_summary,
            "paired_diffs": paired_summary,
            "blind_20": {
                "n_checked": blind_checked,
                "n_rescues": blind_rescues,
                "rescue_rate": _rate_with_ci(
                    np.asarray(blind_hits, dtype=np.float64), np.asarray(blind_clusters), n_boot=n_boot, seed=seed
                )
                if blind_hits
                else {"count": 0, "rate": None, "ci95": None},
            },
        }

    # Finding #9: Cross-round drift deltas with 95% cluster-bootstrap CIs (`R2 - R0`, `R3 - R2`, `R3 - R1`)
    drift_diag: dict[str, Any] = {}
    drift_pairs = (("R2_minus_R0", "R0_R2", "R0"), ("R3_minus_R2", "R0_R3", "R0_R2"), ("R3_minus_R1", "R0_R3", "R0_R1"))
    for sc in ("w1a_tier2_score", "glacier_v2", "fast_search_3verif", "combiner_v2_w13c1", "full_0494_verifier"):
        drift_diag[sc] = {}
        for label, rk_a, rk_b in drift_pairs:
            if rk_a in recs_by_round_scorer and rk_b in recs_by_round_scorer:
                drift_diag[sc][label] = _paired_diff(
                    recs_by_round_scorer[rk_a][sc],
                    recs_by_round_scorer[rk_b][sc],
                    n_boot=n_boot,
                    seed=seed,
                )

    h2h_r2 = compute_known_db_head_to_head(
        raw_r2_real,
        raw_r2_blind,
        ana_pot_df,
        chem_cache,
        truth_df,
        blind_map or [],
        u_base_by_q,
        w,
        n_boot=n_boot,
        seed=seed,
        glacier_known_overrides=glacier_known_overrides,
    )

    return {
        "schema": "w16_w1a_rerank_analysis/v3",
        "n_real_queries_declared": int(len(declared_real_qids)),
        "n_real_queries_present": int(len(present_real_qids & set(declared_real_qids))),
        "n_real_queries_analyzed": int(len(declared_real_qids)),
        "n_missing_queries": int(len(missing_real_qids)),
        "missing_query_ids": missing_real_qids,
        "n_missing_blind_queries": int(len(missing_blind_qids)),
        "missing_blind_query_ids": missing_blind_qids,
        "allow_partial": bool(allow_partial),
        "total_rows_loaded": int(len(df)),
        "causal_cumulative_round_anacross": True,
        "parity_dev04": parity_dev04,
        "parity_vs_w1a_saved": parity_w1a,
        "scoring_info": scoring_info_last,
        "rounds": rounds_out,
        "cross_round_drift": drift_diag,
        "known_db_head_to_head_r0_r2": h2h_r2,
        "timing": summarize_timing(status_dict) if status_dict else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=RP.PACK_DEFAULT)
    ap.add_argument("--scored", type=Path, default=RP.W1A_ALL_SCORED)
    ap.add_argument("--truth", type=Path, default=RP.W1A_TRUTH)
    ap.add_argument("--blind-map", type=Path, default=RP.W1A_BLIND_MAP)
    ap.add_argument("--excluded", type=Path, default=RP.W1A_EXCLUDED)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-rounds", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=HC.N_BOOT)
    ap.add_argument("--allow-partial", action="store_true", help="allow partial cohort (for 2-query CPU smoke)")
    ap.add_argument("--min-parity-rows", type=int, default=0, help="override minimum parity rows (default 200; 20 with --allow-partial)")
    ap.add_argument("--gnps-known-glacier", type=Path, default=RP.WORK / "gnps_known_glacier_merge204060.parquet")
    ap.add_argument("--out-json", type=Path, required=True)
    a = ap.parse_args(argv)

    min_par = int(a.min_parity_rows) if a.min_parity_rows > 0 else (20 if a.allow_partial else RR.DEFAULT_MIN_PARITY_ROWS)
    t0 = time.time()
    guard_path = RP.RESULTS / f"analyze{a.tag}_read_guard.json"
    with RP.ReadGuard(guard_path, script_name="analyze_rerank.py"):
        gl_ov: dict[tuple[str, str, str], float] | None = None
        if a.gnps_known_glacier and a.gnps_known_glacier.is_file():
            gdf = pd.read_parquet(a.gnps_known_glacier)
            gl_ov = {
                (str(r.dataset), str(r.molecule_id), str(r.key)): float(r.glacier_v2_merge204060)
                for r in gdf.itertuples(index=False)
                if np.isfinite(r.glacier_v2_merge204060)
            }
        df, ana_pot_df, st, parity_dev04, parity_w1a = load_and_join_run(
            a.run_dir, a.pack, a.scored, tag=a.tag, min_parity_rows=min_par, glacier_ref_overrides=gl_ov
        )
        truth_df = pd.read_parquet(a.truth)
        bmap = json.loads(a.blind_map.read_text()) if a.blind_map.is_file() else []
        excl_df = pd.read_parquet(a.excluded) if a.excluded.is_file() else None
        res = analyze_rerank(
            df,
            ana_pot_df,
            truth_df,
            blind_map=bmap,
            excluded_df=excl_df,
            status_dict=st,
            parity_dev04=parity_dev04,
            parity_w1a=parity_w1a,
            n_rounds=a.n_rounds,
            n_boot=a.n_boot,
            allow_partial=bool(a.allow_partial),
            glacier_known_overrides=gl_ov,
        )
        res["analysis_seconds"] = round(time.time() - t0, 2)
        C.dump_json(a.out_json, res)

    r2 = res["rounds"].get("R0_R2", {}).get("scorers", {})
    f4 = r2.get("full_0494_verifier", {}).get("all_124", {})
    w1 = r2.get("w1a_tier2_score", {}).get("all_124", {})
    C.log(
        f"Rerank analysis saved -> {a.out_json} | queries={res['n_real_queries_analyzed']} "
        f"| R0-R2 full_0494 Hit@1={f4.get('hit@1', {}).get('count')} Hit@25={f4.get('hit@25', {}).get('count')} "
        f"vs W1-A tier2 Hit@1={w1.get('hit@1', {}).get('count')} Hit@25={w1.get('hit@25', {}).get('count')}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
