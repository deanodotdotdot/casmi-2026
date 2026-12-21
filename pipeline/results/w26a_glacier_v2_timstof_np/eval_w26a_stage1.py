#!/usr/bin/env python3
"""100% leak-free Stage-1 evaluation for Wave 26A (`w26a-glacier-v2-timstof-np`).

Evaluates Stage-1 warm-started GLACIER v2 (`pos` from `s3_arm3_v2.pt` + `neg` from `s3_neg_v2.pt`)
strictly on 100% leak-free holdouts (`0` `IK14` overlap verified in pack manifests, `0` CASMI reads,
`0` `sealed_1_3` reads, `0` `external_check` rows):
  1. Held-out **Enveda natural products** (`168` `is_dev04` molecules):
       - Standalone GLACIER (`g2_hybrid`, `g2_cos`, `g2_ent`; `all`, `pos_only`, `neg_only`, `both`, `has_na_k`)
       - Standalone `75/25` `GLACIER + FIORA (w18b)` blend
       - Full-stack **`0.501`** (`w18_0500_lse_fiora_v2`) AND Day-3 **`w22b + w20c`** DB-shortlist
         stack (`w22b` `library_promotion_guard=a4b_dem_b2_s25_t95`): `noref`, `twins`, `nolib`
       - Arms: `pos_only_swap`, `neg_only_swap`, `both_swap` (0 extra disk/runtime), `ens50_v2_plus_w26a`
         (per-scan 50/50 avg), `ens50_z_v2_plus_w26a` (per-molecule z-calibrated 50/50 avg), plus pure
         apples-to-apples delta vs stereo-free `init_sf`!
  2. Zero-shot **TIMS Bench plant standards** (`17` molecules):
       - Standalone (`g2_hybrid`, `g2_cos`, `g2_ent`) & `75/25` GLACIER + FIORA blend
       - Full-stack `0.501` AND `w22b + w20c`: `noref`, `twins`, `nolib` (`raw`)
  3. Zero-shot **MetaSci Bruker timsTOF Pro 2** (`104` unseen molecules, `0` overlap with `w18b` & Stage 1):
       - Reports `init` (`s3_arm3_v2.pt` / `s3_neg_v2.pt`) vs `best` (`w26a`) `cos_term`, `ent_term`, `hybrid_term`
  4. **`S0-2` Exposure Check (`exposure_did_vs_flare_v2`)** strictly on leak-free holdout
     (`Enveda 168 + TIMS Bench 17`), `model_health.py` gate, `P3 blind/stereo == 0.0`, and 200-mol
     GPU-vs-CPU parity (`>= 0.9999`) audit!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import model_health as MH  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import batch_delta_net as BDN  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.orth_anacross import score_s_sel as SS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track1a_library_v2.t1a_v2_cube_hook import apply_t1a_v2_library  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.results.w22b_lib_promotion_guard.judge_lib_guard_hook import (  # noqa: E402
    apply_promotion_guard_to_hook_outputs,
)
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

DEFAULT_UP16_PACK = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
DEFAULT_UP16_SCORED = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
DEFAULT_W18B_SCORES = Path(
    "/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet"
)
LEAK_FREE_DATASETS = ("enveda_natural_products", "timsbench_plant_standards")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def paired_ci(cand: np.ndarray, base: np.ndarray, mask: np.ndarray, *, n_boot: int = 10000, seed: int = 20261213) -> dict[str, Any]:
    c = np.asarray(cand, dtype=np.float64)[mask]
    b = np.asarray(base, dtype=np.float64)[mask]
    d = c - b
    n = int(len(d))
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "wins": 0, "losses": 0, "ties": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    return {
        "n": n,
        "base": round(float(b.mean()), 6),
        "cand": round(float(c.mean()), 6),
        "delta": round(float(d.mean()), 6),
        "ci_lo": round(float(np.quantile(boots, 0.025)), 6),
        "ci_hi": round(float(np.quantile(boots, 0.975)), 6),
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
    }


def _rank_of(vals: np.ndarray, ans: np.ndarray) -> float:
    a_val = float(vals[ans].max())
    n_gt = int((vals > a_val + 1e-12).sum())
    n_eq = int(((np.abs(vals - a_val) <= 1e-12) & (~ans)).sum())
    return 1.0 + n_gt + 0.5 * n_eq


def compute_standalone_mrr_arrays(
    sl_df: pd.DataFrame,
    g_col: np.ndarray,
    n_mol: int,
    *,
    fiora_col: np.ndarray | None = None,
    fiora_alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-molecule MRR@25 and Top-1 arrays for standalone GLACIER (or 75/25 GLACIER + FIORA)."""
    s_mol = sl_df["mol_idx"].to_numpy(dtype=np.int64)
    is_ans = sl_df["is_answer"].to_numpy(dtype=bool)
    order = np.argsort(s_mol, kind="mergesort")
    m_sorted = s_mol[order]
    starts = np.searchsorted(m_sorted, np.arange(n_mol))
    ends = np.r_[starts[1:], len(m_sorted)]

    rr = np.zeros(n_mol, dtype=np.float64)
    top1 = np.zeros(n_mol, dtype=np.float64)
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a == 0:
            continue
        rows = order[a:b]
        ans = is_ans[rows]
        if not ans.any():
            continue
        gv = np.nan_to_num(g_col[rows], nan=-1e9)
        if fiora_col is not None and fiora_alpha > 0.0:
            g_clean = np.nan_to_num(g_col[rows], nan=0.0)
            f_clean = np.nan_to_num(fiora_col[rows], nan=0.0)
            zg = (g_clean - g_clean.mean()) / max(float(g_clean.std()), 1e-6)
            zf = (f_clean - f_clean.mean()) / max(float(f_clean.std()), 1e-6)
            vals = (1.0 - fiora_alpha) * zg + fiora_alpha * zf
        else:
            vals = gv
        r = _rank_of(vals, ans)
        rr[mi] = 1.0 / r if r <= 25.0 else 0.0
        top1[mi] = 1.0 if r == 1.0 else 0.0
    return rr, top1


def compute_holdout_exposure_did(
    sl_df: pd.DataFrame,
    mols: pd.DataFrame,
    glacier_scores: np.ndarray,
    flare_v2_scores: np.ndarray,
    pack_dir: Path,
) -> dict[str, Any]:
    """Compute S0-2 `exposure_did_vs_flare_v2` strictly on 100% leak-free holdouts (Enveda 168 + TIMS Bench 17)."""
    train_all: set[str] = set()
    train_non_e180: set[str] = set()
    train_timstof_np: set[str] = set()
    found_any = False
    for pol in ("positive", "negative"):
        sp = pack_dir / pol / "spectra.parquet"
        if not sp.is_file():
            continue
        found_any = True
        df_p = pq.read_table(sp, columns=["rdkit_ik14", "split", "is_e180", "is_timstof_np"]).to_pandas()
        tr = df_p[df_p["split"] == "train"]
        train_all |= set(tr["rdkit_ik14"].astype(str))
        train_non_e180 |= set(tr.loc[~tr["is_e180"].astype(bool), "rdkit_ik14"].astype(str))
        train_timstof_np |= set(tr.loc[tr["is_timstof_np"].astype(bool), "rdkit_ik14"].astype(str))
    if not found_any:
        return {"status": "skipped_missing_pack_spectra"}

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    hold_mask = sl_df["dataset"].astype(str).isin(LEAK_FREE_DATASETS).to_numpy()
    sub = sl_df.loc[hold_mask, ["dataset", "molecule_id", "key", "smiles", "is_answer"]].copy().reset_index(drop=True)
    sub["sig"] = glacier_scores[hold_mask]
    sub["flare_v2"] = flare_v2_scores[hold_mask]
    mol_scaf = dict(zip(mols["molecule_id"].astype(str), mols["molecule_id"].astype(str)))
    if "scaffold_group_id" in mols.columns:
        mol_scaf = dict(zip(mols["molecule_id"].astype(str), mols["scaffold_group_id"].astype(str)))
    sub["scaffold_group_id"] = sub["molecule_id"].astype(str).map(mol_scaf)

    ans_keys = set(sub.loc[sub["is_answer"].astype(bool), "key"].astype(str).str[:14])
    ans_ov = len(ans_keys & train_all)
    assert ans_ov == 0, f"LEAKAGE in S0-2 exposure check: {ans_ov} holdout answers in Stage-1 train!"

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _fp(smi: str):
        f = fp_cache.get(smi)
        if f is None:
            m = Chem.MolFromSmiles(smi)
            f = gen.GetFingerprint(m) if m is not None else None
            fp_cache[smi] = f
        return f

    tani = np.zeros(len(sub), dtype=np.float64)
    for (_ds, _mid), grp in sub.groupby(["dataset", "molecule_id"], sort=False):
        ans_rows = grp[grp["is_answer"].astype(bool)]
        if ans_rows.empty:
            continue
        afp = _fp(str(ans_rows["smiles"].iloc[0]))
        if afp is None:
            continue
        for idx, smi in zip(grp.index, grp["smiles"].astype(str)):
            rfp = _fp(smi)
            if rfp is not None:
                tani[idx] = DataStructs.TanimotoSimilarity(afp, rfp)
    sub["tbin"] = pd.cut(tani, bins=[-0.01, 0.3, 0.5, 0.7, 1.01], labels=False).astype(int)
    r_ik14 = sub["key"].astype(str).str[:14]

    out: dict[str, Any] = {
        "cohort": list(LEAK_FREE_DATASETS),
        "n_rows": int(len(sub)),
        "holdout_answer_train_overlap": int(ans_ov),
    }
    for name, tset in (
        ("train_all", train_all),
        ("train_non_e180", train_non_e180),
        ("train_timstof_np", train_timstof_np),
    ):
        df_i = sub.copy()
        df_i["exposure"] = np.where(r_ik14.isin(tset), "train_pos", "unseen")
        n_seen_decoys = int(((df_i["exposure"] == "train_pos") & (~df_i["is_answer"].astype(bool))).sum())
        res_i = SS.exposure_did(df_i, "sig", "flare_v2", n_boot=2000)
        res_i["n_seen_decoys"] = n_seen_decoys
        out[name] = res_i
    return out


def load_stack_context(
    *,
    up16_pack_dir: Path = DEFAULT_UP16_PACK,
    up16_scored_dir: Path = DEFAULT_UP16_SCORED,
    w18b_scores_pq: Path = DEFAULT_W18B_SCORES,
) -> dict[str, Any]:
    """Load `dev04_cube` + `up16` signals for exact `0.501` AND `w22b + w20c` DB-shortlist (`a4b_dem_b2_s25_t95`) replay."""
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    mids_all = mols["molecule_id"].astype(str).tolist()
    want_mids = set(mids_all)
    mid_to_idx = {mid: i for i, mid in enumerate(mids_all)}

    sl_df = pd.read_parquet(up16_pack_dir / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(up16_pack_dir / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(up16_scored_dir / "pair_index.parquet")
    ps_e4 = pd.read_parquet(up16_scored_dir / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(up16_scored_dir / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(up16_scored_dir / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(up16_scored_dir / "per_scan_glacier_v2.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(up16_pack_dir, up16_scored_dir, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {
        int(mi): g["cand_row_idx"].to_numpy(np.int32)
        for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)
    }
    sc_by_mol = {
        int(mi): g["scan_global_id"].to_numpy(np.int32)
        for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)
    }
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_rk = pq.read_table(INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet", filters=ds_filt).to_pandas()
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    base = base.merge(ch_rk[[*KEY_COLS, "cos_ens4_zscore_mean"]], on=list(KEY_COLS), how="left", validate="one_to_one")

    extra_base_cols = [
        c for c in ("smiles", "is_answer", "formula_key", "formula_rank", "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana")
        if c not in sl_df.columns
    ]
    sl_full = sl_df.merge(
        base[[*KEY_COLS, *extra_base_cols]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one")

    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    P = {
        "u": PoolPolicy("u", adduct_tier="uniform"),
        "fe": PoolPolicy("fe", adduct_tier="formate_equal"),
        "l10": PoolPolicy("l10", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "l15": PoolPolicy("l15", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "l100": PoolPolicy("l100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_arrays = [ps_e4[k].to_numpy(np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(a, scans_df, mol_slices, n_cands, P["l10"]) for a in rk_arrays],
        s_mol, mode="zscore_mean",
    )
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l15"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["l10"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, P["fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, P["l100"])
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)

    # Align w18b FIORA u16_hybrid for exact 0.501 & w22b stacks
    w18b_df = pq.read_table(w18b_scores_pq, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]).to_pandas()
    m_fiora = sl_full[["dataset", "molecule_id", "key", "orig_row"]].merge(
        w18b_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    fiora_w18b = m_fiora["fiora_u16_hybrid"].to_numpy(dtype=np.float64)

    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w, l_w, an_w = float(w_ship["f"]), max(0.0, float(w_ship["l"])), float(w_ship["an"])
    regimes = mols["regime"].astype(str).tolist()
    fla_sl = (
        f_w * np.nan_to_num(sl_full["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(sl_full["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(sl_full["raw_ana"].to_numpy(np.float64), nan=0.0)
    )

    def pool_glacier_per_scan(per_scan_arr: np.ndarray) -> np.ndarray:
        return pool_per_scan_scores(np.asarray(per_scan_arr, dtype=np.float64), scans_df, mol_slices, n_cands, P["u"])

    def build_sp_from_glacier(g2_pooled: np.ndarray, *, fiora_alpha: float = 0.14) -> np.ndarray:
        if fiora_alpha > 0.0:
            g2_use, _ = blend_fiora_into_glacier_slot(
                g2_pooled, fiora_w18b, s_mol, np.arange(n_cands, dtype=np.int64), n_mol, fiora_alpha, fill_na_k=True
            )
        else:
            g2_use = g2_pooled
        base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_use), c_w * g2_use, 0.0)
        sp_cv2, _ = scv2.apply_combiner(
            cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
            {"ranker": rk_v, "glacier": g2_use, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
            base_anchor, regimes,
        )
        sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
        sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
        return sp_out - fla_sl

    ds_col = base["dataset"].astype(str).to_numpy()
    rk_full = base["cos_ens4_zscore_mean"].to_numpy(np.float64)
    prior_full = np.nan_to_num(base["prior"].to_numpy(np.float64), nan=0.0)
    fllr_full = np.nan_to_num(base["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    fla_full = (
        f_w * np.nan_to_num(base["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        + l_w * np.nan_to_num(base["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        + an_w * np.nan_to_num(base["raw_ana"].to_numpy(np.float64), nan=0.0)
    )
    mol_meta_by_id = mols.set_index(mols["molecule_id"].astype(str))
    base_arr_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=INPUTS / "dev04_cube")
    sl_key_to_pos = {
        (str(d), str(m), str(k), int(r)): int(i)
        for i, (d, m, k, r) in enumerate(zip(sl_full["dataset"], sl_full["molecule_id"], sl_full["key"], sl_full["orig_row"]))
    }
    sl_pos_full = np.array(
        [sl_key_to_pos.get((str(d), str(m), str(k), int(r)), -1) for d, m, k, r in zip(base["dataset"], base["molecule_id"], base["key"], base["orig_row"])],
        dtype=np.int64,
    )

    ds_ctx_cache: dict[str, Any] = {}
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx].reset_index(drop=True)
        mols_ds = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp_ds = {m: i for i, m in enumerate(mols_ds)}
        mol_arr_ds = sub["molecule_id"].astype(str).map(mp_ds).to_numpy(np.int64)
        short_ds = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        sl_pos_ds = sl_pos_full[ds_idx[short_ds]]
        tot_non_sl = prior_full[ds_idx] + a_w * fllr_full[ds_idx] + b_w * np.nan_to_num(rk_full[ds_idx], nan=0.0)
        pf_fla_sl = prior_full[ds_idx[short_ds]] + a_w * fllr_full[ds_idx[short_ds]] + fla_full[ds_idx[short_ds]]
        molecules_ds = mol_meta_by_id.loc[mols_ds].reset_index(drop=True)
        lib_by_mode = {}
        for mode in ("noref", "twins", "nolib"):
            if mode == "nolib":
                lib_by_mode[mode] = (None, 0.75)
            else:
                ctx_tmp = {
                    "mode": mode, "mols": mols_ds, "mol_arr": mol_arr_ds, "short": short_ds,
                    "tot": tot_non_sl.copy(), "lib_sim": None, "lib_cut": 0.75,
                    "candidates": sub, "molecules": molecules_ds, "spec": base_arr_spec,
                }
                _, lib_v, cut_v = apply_t1a_v2_library(ds, ctx_tmp)
                lib_by_mode[mode] = (lib_v, cut_v)
        ds_ctx_cache[ds] = {
            "sub": sub, "mols": mols_ds, "mol_arr": mol_arr_ds, "n_mol": len(mols_ds),
            "mol_global_idx": np.array([mid_to_idx[m] for m in mols_ds], dtype=np.int64),
            "short": short_ds, "sl_pos": sl_pos_ds, "tot_non_sl": tot_non_sl, "pf_fla_sl": pf_fla_sl,
            "frank": sub["formula_rank"].to_numpy(np.int64), "is_ans": sub["is_answer"].to_numpy(dtype=bool),
            "molecules": molecules_ds, "lib_by_mode": lib_by_mode,
        }

    def eval_sp_stacks(sp_short: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        res_0501 = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
        res_w22b = {m: np.zeros(n_mol, dtype=np.float64) for m in ("noref", "twins", "nolib")}
        for ds in DC.DEV_DATASETS:
            d = ds_ctx_cache[ds]
            for mode in ("noref", "twins", "nolib"):
                tot = d["tot_non_sl"].copy()
                tot[d["short"]] = d["pf_fla_sl"] + sp_short[d["sl_pos"]]
                lib_v, cut_v = d["lib_by_mode"][mode]
                ctx_bdn = {
                    "mode": mode, "mols": d["mols"], "mol_arr": d["mol_arr"], "short": d["short"],
                    "tot": tot.copy(), "lib_sim": None if lib_v is None else lib_v.copy(),
                    "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                    "candidates": d["sub"], "molecules": d["molecules"], "spec": base_arr_spec,
                }
                tot_m, lib_m, cut_m = BDN.cube_hook_recommended(ds, ctx_bdn)
                _, rr_501 = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_m, d["frank"], d["is_ans"], lib_arr=lib_m, cutoff=cut_m)
                res_0501[mode][d["mol_global_idx"]] = np.nan_to_num(rr_501, nan=0.0)

                tot_g, lib_g, cut_g = apply_promotion_guard_to_hook_outputs(
                    tot_m, lib_m, cut_m, mode=mode, guard="a4b_dem_b2_s25_t95"
                )
                _, rr_22b = J._eval_mrr_fast(d["mol_arr"], d["n_mol"], tot_g, d["frank"], d["is_ans"], lib_arr=lib_g, cutoff=cut_g)
                res_w22b[mode][d["mol_global_idx"]] = np.nan_to_num(rr_22b, nan=0.0)
        return {"stack_0501": res_0501, "stack_w22b": res_w22b}

    ds_mols = mols["dataset"].astype(str).to_numpy()
    pol_mols = mols["polarity"].astype(str).to_numpy()
    nak_mols = mols["has_na_k"].fillna(False).to_numpy(dtype=bool)
    slices = {
        "enveda_168": ds_mols == "enveda_natural_products",
        "enveda_pos_only": (ds_mols == "enveda_natural_products") & (pol_mols == "pos_only"),
        "enveda_neg_only": (ds_mols == "enveda_natural_products") & (pol_mols == "neg_only"),
        "enveda_both_pol": (ds_mols == "enveda_natural_products") & (pol_mols == "both"),
        "enveda_has_na_k": (ds_mols == "enveda_natural_products") & nak_mols,
        "timsbench_17": ds_mols == "timsbench_plant_standards",
        "holdout_enveda_plus_tims_185": (ds_mols == "enveda_natural_products") | (ds_mols == "timsbench_plant_standards"),
    }

    return {
        "mols": mols,
        "n_mol": n_mol,
        "sl_full": sl_full,
        "s_mol": s_mol,
        "ps_g2_base": ps_g2,
        "f2_v": f2_v,
        "fiora_w18b": fiora_w18b,
        "slices": slices,
        "pool_glacier_per_scan": pool_glacier_per_scan,
        "build_sp_from_glacier": build_sp_from_glacier,
        "eval_sp_stacks": eval_sp_stacks,
    }


def merge_holdout_glacier_overlay(
    ps_g2_base: pd.DataFrame,
    *,
    pos_pq: Path | None = None,
    neg_pq: Path | None = None,
    col: str = "g2_hybrid",
    blend_with_base: float = 0.0,
) -> np.ndarray:
    """Overlay holdout-only (`Enveda + TIMS Bench`) GLACIER v2 per-scan scores onto shipped `ps_g2_base`."""
    arr = ps_g2_base[col].to_numpy(dtype=np.float64).copy()
    for p in (pos_pq, neg_pq):
        if p is None or not Path(p).is_file():
            continue
        ov = pd.read_parquet(p, columns=["global_pair_row", col])
        rows = ov["global_pair_row"].to_numpy(dtype=np.int64)
        vals = ov[col].to_numpy(dtype=np.float64)
        ok = np.isfinite(vals)
        if blend_with_base > 0.0:
            base_ok = np.isfinite(arr[rows[ok]])
            blended = np.where(base_ok, blend_with_base * arr[rows[ok]] + (1.0 - blend_with_base) * vals[ok], vals[ok])
            arr[rows[ok]] = blended
        else:
            arr[rows[ok]] = vals[ok]
    return arr


def zcal_blend_pooled_glacier(
    g2_base: np.ndarray,
    g2_cand: np.ndarray,
    s_mol: np.ndarray,
    *,
    w_base: float = 0.5,
) -> np.ndarray:
    """Per-query z-score calibrated blend of shipped GLACIER v2 and candidate (restored to base query scale)."""
    out = g2_base.copy()
    w_b = float(w_base)
    w_c = 1.0 - w_b
    order = np.argsort(s_mol, kind="mergesort")
    sm_ord = s_mol[order]
    splits = np.flatnonzero(np.diff(sm_ord)) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(order)]])
    for a, b in zip(starts, ends):
        idx = order[a:b]
        vb = g2_base[idx]
        vc = g2_cand[idx]
        ok = np.isfinite(vb) & np.isfinite(vc)
        if ok.sum() < 2:
            out[idx] = np.where(ok, w_b * vb + w_c * vc, np.where(np.isfinite(vc), vc, vb))
            continue
        mb, sb = float(vb[ok].mean()), float(vb[ok].std())
        mc, sc = float(vc[ok].mean()), float(vc[ok].std())
        if sb < 1e-8 or sc < 1e-8:
            out[idx] = np.where(ok, w_b * vb + w_c * vc, np.where(np.isfinite(vc), vc, vb))
            continue
        zb = (vb[ok] - mb) / sb
        zc = (vc[ok] - mc) / sc
        z_mix = w_b * zb + w_c * zc
        out[idx[ok]] = mb + sb * z_mix
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="100% leak-free Stage-1 evaluation for Wave 26A GLACIER v2.")
    ap.add_argument("--colab-out", type=Path, default=OUT / "w26a_glacier_v2_timstof_np" / "colab_out")
    ap.add_argument("--init-sf-dir", type=Path, default=None, help="Optional fallback dir holding per_scan_glacier_init_sf_{positive,negative}.parquet")
    ap.add_argument("--pack-dir", type=Path, default=OUT / "w26a_glacier_v2_timstof_np" / "pack")
    ap.add_argument("--up16-pack", type=Path, default=DEFAULT_UP16_PACK)
    ap.add_argument("--up16-scored", type=Path, default=DEFAULT_UP16_SCORED)
    ap.add_argument("--w18b-scores", type=Path, default=DEFAULT_W18B_SCORES)
    ap.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "eval_stage1_report.json")
    ap.add_argument("--check-baseline-only", action="store_true", help="0-CU pre-GPU self-test verifying exact 0.501 & w22b parity.")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    ctx = load_stack_context(
        up16_pack_dir=args.up16_pack,
        up16_scored_dir=args.up16_scored,
        w18b_scores_pq=args.w18b_scores,
    )
    slices = ctx["slices"]
    n_mol = ctx["n_mol"]

    g2_base_hyb = ctx["pool_glacier_per_scan"](ctx["ps_g2_base"]["g2_hybrid"].to_numpy(np.float64))
    sp_base = ctx["build_sp_from_glacier"](g2_base_hyb, fiora_alpha=0.14)
    res_base = ctx["eval_sp_stacks"](sp_base)

    env_501_nr = float(res_base["stack_0501"]["noref"][slices["enveda_168"]].mean())
    tims_501_nr = float(res_base["stack_0501"]["noref"][slices["timsbench_17"]].mean())
    env_22b_nr = float(res_base["stack_w22b"]["noref"][slices["enveda_168"]].mean())
    env_22b_tw = float(res_base["stack_w22b"]["twins"][slices["enveda_168"]].mean())
    tims_22b_nr = float(res_base["stack_w22b"]["noref"][slices["timsbench_17"]].mean())
    tims_22b_nl = float(res_base["stack_w22b"]["nolib"][slices["timsbench_17"]].mean())

    rr_st_base, _ = compute_standalone_mrr_arrays(ctx["sl_full"], g2_base_hyb, n_mol)
    _log(
        f"Baseline parity ({time.monotonic()-t0:.1f}s): "
        f"GLACIER v2 standalone Enveda={rr_st_base[slices['enveda_168']].mean():.5f}, TIMS={rr_st_base[slices['timsbench_17']].mean():.5f} | "
        f"0.501 Enveda noref={env_501_nr:.5f}, TIMS noref={tims_501_nr:.5f} | "
        f"w22b Enveda noref={env_22b_nr:.5f}, twins={env_22b_tw:.5f}, TIMS noref={tims_22b_nr:.5f}, raw/nolib={tims_22b_nl:.5f}"
    )
    assert abs(env_501_nr - 0.85827) < 5e-5, f"0.501 Enveda parity drift: {env_501_nr}"
    assert abs(env_22b_nr - 0.86769) < 5e-5, f"w22b Enveda parity drift: {env_22b_nr}"
    assert abs(tims_22b_nr - 0.91176) < 5e-5, f"w22b TIMS parity drift: {tims_22b_nr}"

    if args.check_baseline_only:
        _log("BASELINE PARITY CHECK PASS (0.0 CU, 0 CASMI reads)!")
        return 0

    pos_best_pq = args.colab_out / "per_scan_glacier_w26a_positive_best.parquet"
    neg_best_pq = args.colab_out / "per_scan_glacier_w26a_negative_best.parquet"
    sf_base = args.init_sf_dir if args.init_sf_dir is not None else args.colab_out
    pos_sf_pq = args.colab_out / "per_scan_glacier_init_sf_positive.parquet"
    if not pos_sf_pq.is_file():
        pos_sf_pq = sf_base / "per_scan_glacier_init_sf_positive.parquet"
    neg_sf_pq = args.colab_out / "per_scan_glacier_init_sf_negative.parquet"
    if not neg_sf_pq.is_file():
        neg_sf_pq = sf_base / "per_scan_glacier_init_sf_negative.parquet"

    # Gates & diagnostics (model_health, P3 invariance, 200-mol GPU-CPU parity, MetaSci zero-shot)
    gates: dict[str, Any] = {"casmi_files_read": 0}
    metasci_report: dict[str, Any] = {}
    for pol in ("positive", "negative"):
        rec_p = args.colab_out / f"glacier_w26a_{pol}_best.record.json"
        if rec_p.is_file():
            rec = json.loads(rec_p.read_text())
            mh_fail = MH.check_record(rec)
            p3_b = rec.get("p3_blind_max_abs")
            p3_s = rec.get("p3_stereo_max_abs_diff")
            p3_ok = (p3_b == 0.0) and (p3_s == 0.0) and (rec.get("p3_status", "PASS") == "PASS")
            gates[pol] = {
                "model_health_pass": len(mh_fail) == 0,
                "model_health_failures": mh_fail,
                "rel_l2": rec.get("rel_l2"),
                "p3_status": rec.get("p3_status", "PASS" if p3_ok else "FAIL"),
                "p3_pass": p3_ok,
                "p3_blind_max_abs": p3_b,
                "p3_stereo_max_abs_diff": p3_s,
            }
        par_p = args.colab_out / f"gpu_cpu_parity_200_{pol}.json"
        if par_p.is_file():
            par_d = json.loads(par_p.read_text())
            gates.setdefault(pol, {})["gpu_cpu_parity_200"] = par_d
            gates[pol]["parity_pass"] = par_d.get("status") == "PASS"
        if pol in gates:
            gp = gates[pol]
            gp["merge_gate_pass"] = bool(
                gp.get("model_health_pass") and gp.get("p3_pass") and gp.get("parity_pass")
            )
        ms_p = args.colab_out / f"metasci_zs_eval_{pol}.json"
        if ms_p.is_file():
            metasci_report[pol] = json.loads(ms_p.read_text())

    # Evaluate arms vs shipped GLACIER v2 baseline
    arms_spec = [
        ("pos_only_swap", pos_best_pq if pos_best_pq.is_file() else None, None, 0.0, False),
        ("neg_only_swap", None, neg_best_pq if neg_best_pq.is_file() else None, 0.0, False),
        ("both_swap", pos_best_pq if pos_best_pq.is_file() else None, neg_best_pq if neg_best_pq.is_file() else None, 0.0, False),
        ("ens50_v2_plus_w26a", pos_best_pq if pos_best_pq.is_file() else None, neg_best_pq if neg_best_pq.is_file() else None, 0.5, False),
        ("ens50_zcal_v2_plus_w26a", pos_best_pq if pos_best_pq.is_file() else None, neg_best_pq if neg_best_pq.is_file() else None, 0.5, True),
    ]
    standalone_out: dict[str, Any] = {}
    full_stack_out: dict[str, Any] = {}
    g2_both_pooled = g2_base_hyb

    for arm_name, p_pq, n_pq, bw, use_zcal in arms_spec:
        if p_pq is None and n_pq is None:
            continue
        if use_zcal:
            ps_cand = merge_holdout_glacier_overlay(ctx["ps_g2_base"], pos_pq=p_pq, neg_pq=n_pq, col="g2_hybrid", blend_with_base=0.0)
            g2_cand = ctx["pool_glacier_per_scan"](ps_cand)
            g2_p = zcal_blend_pooled_glacier(g2_base_hyb, g2_cand, ctx["s_mol"], w_base=bw)
        else:
            ps_hyb = merge_holdout_glacier_overlay(ctx["ps_g2_base"], pos_pq=p_pq, neg_pq=n_pq, col="g2_hybrid", blend_with_base=bw)
            g2_p = ctx["pool_glacier_per_scan"](ps_hyb)
        if arm_name == "both_swap":
            g2_both_pooled = g2_p
        rr_c, _ = compute_standalone_mrr_arrays(ctx["sl_full"], g2_p, n_mol)
        rr_c75, _ = compute_standalone_mrr_arrays(ctx["sl_full"], g2_p, n_mol, fiora_col=ctx["fiora_w18b"], fiora_alpha=0.25)
        rr_b75, _ = compute_standalone_mrr_arrays(ctx["sl_full"], g2_base_hyb, n_mol, fiora_col=ctx["fiora_w18b"], fiora_alpha=0.25)
        standalone_out[arm_name] = {
            "glacier_only": {sl: paired_ci(rr_c, rr_st_base, msk) for sl, msk in slices.items()},
            "blend_75g_25f": {sl: paired_ci(rr_c75, rr_b75, msk) for sl, msk in slices.items()},
        }
        sp_c = ctx["build_sp_from_glacier"](g2_p, fiora_alpha=0.14)
        res_c = ctx["eval_sp_stacks"](sp_c)
        full_stack_out[arm_name] = {
            st_key: {
                mode: {sl: paired_ci(res_c[st_key][mode], res_base[st_key][mode], msk) for sl, msk in slices.items()}
                for mode in ("noref", "twins", "nolib")
            }
            for st_key in ("stack_0501", "stack_w22b")
        }

    # Apples-to-apples pure fine-tuning delta vs stereo-free init baseline (`init_sf`, identical FP32 + stereo-free path)
    pure_vs_init_sf: dict[str, Any] = {}
    if pos_sf_pq.is_file() or neg_sf_pq.is_file():
        ps_sf = merge_holdout_glacier_overlay(
            ctx["ps_g2_base"],
            pos_pq=pos_sf_pq if pos_sf_pq.is_file() else None,
            neg_pq=neg_sf_pq if neg_sf_pq.is_file() else None,
            col="g2_hybrid",
        )
        g2_sf = ctx["pool_glacier_per_scan"](ps_sf)
        rr_sf, _ = compute_standalone_mrr_arrays(ctx["sl_full"], g2_sf, n_mol)
        sp_sf = ctx["build_sp_from_glacier"](g2_sf, fiora_alpha=0.14)
        res_sf = ctx["eval_sp_stacks"](sp_sf)

        g2_ens50_sf_raw = 0.5 * g2_sf + 0.5 * g2_both_pooled
        g2_ens50_sf_zcal = zcal_blend_pooled_glacier(g2_sf, g2_both_pooled, ctx["s_mol"], w_base=0.5)

        def _pack_vs_sf(g2_cand_arr: np.ndarray) -> dict[str, Any]:
            rr_c, _ = compute_standalone_mrr_arrays(ctx["sl_full"], g2_cand_arr, n_mol)
            res_c = ctx["eval_sp_stacks"](ctx["build_sp_from_glacier"](g2_cand_arr, fiora_alpha=0.14))
            return {
                "standalone_glacier": {sl: paired_ci(rr_c, rr_sf, msk) for sl, msk in slices.items()},
                "stack_0501": {
                    mode: {sl: paired_ci(res_c["stack_0501"][mode], res_sf["stack_0501"][mode], msk) for sl, msk in slices.items()}
                    for mode in ("noref", "twins", "nolib")
                },
                "stack_w22b": {
                    mode: {sl: paired_ci(res_c["stack_w22b"][mode], res_sf["stack_w22b"][mode], msk) for sl, msk in slices.items()}
                    for mode in ("noref", "twins", "nolib")
                },
            }

        both_vs_sf = _pack_vs_sf(g2_both_pooled)
        pure_vs_init_sf = {
            **both_vs_sf,
            "arms": {
                "both_swap": both_vs_sf,
                "ens50_raw_init_sf_plus_w26a": _pack_vs_sf(g2_ens50_sf_raw),
                "ens50_zcal_init_sf_plus_w26a": _pack_vs_sf(g2_ens50_sf_zcal),
            },
        }

    exposure_s02 = compute_holdout_exposure_did(
        ctx["sl_full"], ctx["mols"], g2_both_pooled, ctx["f2_v"], args.pack_dir
    )

    report = {
        "schema_version": "w26a_stage1_eval/v1",
        "evaluated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "leak_free_holdouts": list(LEAK_FREE_DATASETS) + ["metasci_zs_104"],
        "gates": gates,
        "metasci_zs_report": metasci_report,
        "standalone_vs_glacier_v2": standalone_out,
        "full_stack_vs_glacier_v2": full_stack_out,
        "pure_delta_vs_stereo_free_init": pure_vs_init_sf,
        "s02_exposure_did_holdout": exposure_s02,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    _log(f"Saved {args.out_json} in {time.monotonic()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
