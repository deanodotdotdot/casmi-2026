"""Strict Dev Folds 0-4 Top-100 Evaluation for FLARE Bidirectional Peak-to-Atom MaxSim Reranker.

STRICT EXTERNAL-CHECK LOCK:
  - Evaluates ONLY on unseen molecules (`trained_on == False`) of development folds 0-4:
    `enveda_natural_products` (171), `timsbench_plant_standards` (17),
    `public_natural_products` (867), `gnps_timstof_stress` (2,347);
    `NP pooled` (1,055), `Dev pooled` (3,402).
  - NEVER reads `casmi2022_transfer` or `casmi2017` anywhere.
  - Runs 100% locally on CPU (0 Colab/Modal CU).

Produces:
  1. Local CPU `strict=True, weights_only=True` checkpoint reload + GPU-vs-CPU parity verification.
  2. Head-to-head Top-100 Pure Spectral (ZERO priors, ZERO library):
     FLARE (Combined, MaxSim-only, P2A-only, A2P-only, Global-only) vs v2_A_clean vs t2_ens vs
     ens3_v2A_clean vs GLACIER s3_arm3/s2_neg (both best.pt and last.pt).
  3. True Orthogonality Check: within-molecule Spearman rank correlation between FLARE and
     v2_A_clean, sim67, sim67_timstof, final30B, t2_ens, GLACIER.
  4. Ensemble & Complementary Gain on Dev Folds 0-4:
     - Equal-weight & 5-fold OOF pure spectral blends.
     - Plugged into Wave 1 `W1_t2_ae_ts` fixed `0.425` weights on `nolib`, `S5 twins`, `S5 noref`
       with paired 95% bootstrap CIs (10,000 resamples).
  5. Kaggle `T4x2` runtime projection for 36,525 unique top-100 SMILES (`test.parquet`).
  6. Reusable `build/flare/dev_unseen_flare_scores.parquet` (<50 MB) + `pipeline/results/flare/flare_dev.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
import torch  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.flare.graph_data import collate_compact_graphs, featurize_compact_graph  # noqa: E402
from pipeline.flare.infer_dev import ADDUCT_WEIGHTS, DEFAULT_ADDUCT_WEIGHT, used_spectra, weighted_mean  # noqa: E402
from pipeline.flare.model import FlareMaxSimModel, score_candidates  # noqa: E402
from pipeline.flare.scorer import (  # noqa: E402
    _build_spectrum_conditions,
    _encode_conditioned_molecules_on_model,
)
from pipeline.isomer_rank import combiner, score  # noqa: E402
from pipeline.isomer_rank.featurise import query_batch  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
)
DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
SETRANK_DEV_CACHE = INPUTS / "setrank" / "dev_cache"
FLARE_BUILD = OUT / "flare"
CUT = 25
BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def verify_cpu_load_and_parity(
    ckpt_path: Path,
    parity_parquet: Path,
    dev_spectra_parquet: Path,
    n_check: int = 32,
) -> dict[str, Any]:
    """Verify strict weights_only=True CPU load AND numerical parity vs GPU inference (honoring `strip_stereo` & `condition_molecule`)."""
    t0 = time.monotonic()
    model, rec = FlareMaxSimModel.load(ckpt_path, device="cpu")
    load_s = time.monotonic() - t0
    eff_ss = bool(model.strip_stereo)
    is_cond = bool(model.is_molecule_conditioned)
    use_sim_inst = bool(model.use_simulated_inst_token)
    if not parity_parquet.is_file() or not dev_spectra_parquet.is_file():
        return {
            "strict_load_ok": True,
            "load_s": round(load_s, 2),
            "parity_checked": 0,
            "strip_stereo": eff_ss,
            "condition_molecule": is_cond,
            "use_simulated_inst_token": use_sim_inst,
        }

    p_df = pq.read_table(parity_parquet).to_pandas().head(n_check)
    s_df = pq.read_table(dev_spectra_parquet).to_pandas()
    mids = set(p_df["molecule_id"].tolist())
    ds_filter = set(p_df["dataset"].astype(str).unique().tolist()) if "dataset" in p_df.columns else {"enveda_natural_products"}
    s_df = s_df[s_df["dataset"].astype(str).isin(ds_filter) & s_df["molecule_id"].isin(mids)].copy()

    # Encode all spectra for those molecules on CPU (strict FP32, autocast off)
    itf = str(rec.get("intensity_transform", "linear"))
    alpha = float(model.scorer.alpha.item())
    gamma = float(model.scorer.gamma.item())
    d_int = int(model.spec_encoder.d_int)
    cpu_dev = torch.device("cpu")
    out_cols = (
        ("flare_score", "score"),
        ("flare_maxsim", "maxsim"),
        ("flare_p2a", "p2a"),
        ("flare_a2p", "a2p"),
        ("flare_global", "global"),
    )
    max_diffs: dict[str, list[float]] = {col: [] for col, _ in out_cols}

    grp_cols = ["dataset", "molecule_id"] if "dataset" in p_df.columns else ["molecule_id"]
    for grp_key, grp in p_df.groupby(grp_cols, sort=False):
        if isinstance(grp_key, tuple):
            ds_v, mid = str(grp_key[0]), grp_key[1]
            sp_m = s_df[(s_df["dataset"].astype(str) == ds_v) & (s_df["molecule_id"] == mid)]
        else:
            sp_m = s_df[s_df["molecule_id"] == grp_key]
        mzs = [np.asarray(x, dtype=np.float64) for x in sp_m["ms2_mzs"].tolist()]
        its = [np.asarray(x, dtype=np.float64) for x in sp_m["ms2_normalized_intensities"].tolist()]
        precs = sp_m["precursor_mz"].to_numpy(np.float64).tolist()
        adducts = [norm_adduct(a) for a in sp_m["adduct"].tolist()]
        insts = sp_m["instrument_type"].tolist() if "instrument_type" in sp_m.columns else ["timsTOF"] * len(sp_m)
        energies = sp_m["collision_energy_ev"].tolist() if "collision_energy_ev" in sp_m.columns else [None] * len(sp_m)
        qb = query_batch(mzs, its, precs, adducts, insts, energies, intensity_transform=itf)
        gs = [featurize_compact_graph(s, canonicalized=False, strip_stereo=eff_ss, fp16_x=True) for s in grp["smiles"].tolist()]
        has_p = np.array([len(m) > 0 for m in mzs], dtype=bool)
        use = used_spectra(has_p)
        w = np.array([float(ADDUCT_WEIGHTS.get(a, DEFAULT_ADDUCT_WEIGHT)) for a in adducts], dtype=np.float32)[use]
        with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
            so = model.encode_spectra(qb)
            if is_cond:
                spec_cids, u_ad, u_in, u_en = _build_spectrum_conditions(adducts, insts, energies)
                sp_u = np.flatnonzero(use)
                sp_cids_u = spec_cids[sp_u]
                uniq_cids = np.unique(sp_cids_u).tolist()
                k_r = len(gs)
                pairs = [(loc_i, int(cid_c)) for cid_c in uniq_cids for loc_i in range(k_r)]
                pairs_sorted = sorted(pairs, key=lambda pr: int(gs[pr[0]]["num_atoms"]))
                enc_cond = _encode_conditioned_molecules_on_model(
                    model, cpu_dev, gs, pairs_sorted, u_ad, u_in, u_en, batch_size=256
                )
                max_na = max(int(g["num_atoms"]) for g in gs)
                mats = {rk: np.empty((len(sp_u), k_r), dtype=np.float32) for _, rk in out_cols}
                for cid_c in uniq_cids:
                    pos_in_u = np.flatnonzero(sp_cids_u == cid_c)
                    sp_g = torch.tensor(sp_u[pos_in_u], dtype=torch.long)
                    a_t = torch.zeros((k_r, max_na, d_int), dtype=torch.float32)
                    a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                    a_g = torch.zeros((k_r, d_int), dtype=torch.float32)
                    for j in range(k_r):
                        t_a, g_a = enc_cond[(j, int(cid_c))]
                        na = int(t_a.shape[0])
                        a_t[j, :na] = t_a.float()
                        a_m[j, :na] = True
                        a_g[j] = g_a
                    res_c = score_candidates(
                        so["peak_tokens"][sp_g], so["peak_mask"][sp_g], so["peak_weights"][sp_g], so["global_vec"][sp_g],
                        a_t, a_m, a_g,
                        alpha=alpha, gamma=gamma,
                    )
                    for _, rk in out_cols:
                        mats[rk][pos_in_u] = res_c[rk].detach().cpu().numpy().astype(np.float32)
                for col, rk in out_cols:
                    cpu_v = weighted_mean(mats[rk], w, capped=False)
                    gpu_v = grp[col].to_numpy(np.float64)
                    max_diffs[col].append(float(np.max(np.abs(cpu_v - gpu_v))))
            else:
                gb = collate_compact_graphs(gs)
                mo = model.encode_molecules(gb)
                res = score_candidates(
                    so["peak_tokens"], so["peak_mask"], so["peak_weights"], so["global_vec"],
                    mo["atom_tokens"], mo["atom_mask"], mo["global_vec"],
                    alpha=alpha, gamma=gamma,
                )
                for col, rk in out_cols:
                    cpu_v = weighted_mean(res[rk].numpy()[use], w, capped=False)
                    gpu_v = grp[col].to_numpy(np.float64)
                    max_diffs[col].append(float(np.max(np.abs(cpu_v - gpu_v))))

    out = {
        "strict_load_ok": True,
        "load_s": round(load_s, 2),
        "parity_rows_checked": int(len(p_df)),
        "strip_stereo": eff_ss,
        "condition_molecule": is_cond,
        "use_simulated_inst_token": use_sim_inst,
        "max_abs_diff": {k: round(float(max(v)), 6) if v else 0.0 for k, v in max_diffs.items()},
        "scalars": model.scorer.scalar_values(),
    }
    log(f"CPU strict load & GPU-vs-CPU parity ({ckpt_path.name}): {out}")
    return out


def eval_scores_on_pack(
    df: pd.DataFrame,
    scores_all: np.ndarray,
    pop_mids: list[str],
    lib_col: str | None = None,
    cutoff: float = score.CUTOFF,
) -> tuple[pd.Series, pd.Series]:
    mols = sorted(df["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
    fr = df["formula_rank"].to_numpy(np.int64)
    is_ans = df["is_answer"].to_numpy(bool)
    lib_v = None if lib_col is None else df[lib_col].to_numpy(np.float64)

    perm, _ = score.order(mol_arr, np.nan_to_num(scores_all, nan=-1e9), fr, lib_v, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(len(mols)))
    ends = np.r_[starts[1:], len(perm)]

    place = {}
    for mi, mid in enumerate(mols):
        a, b = int(starts[mi]), int(ends[mi])
        p = np.nan
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                p = float(k_idx + 1)
                break
        place[mid] = p

    idx = pd.Index(pop_mids, name="molecule_id")
    p_ser = pd.Series(place).reindex(idx)
    rr_ser = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return p_ser, rr_ser


def eval_shortlist_pure_spectral(
    df: pd.DataFrame,
    raw_scores: np.ndarray,
    pop_mids: list[str],
) -> tuple[pd.Series, pd.Series]:
    """Pure spectral ranking restricted strictly to `in_shortlist` (ZERO priors, ZERO formula_rank tiebreak, ZERO library!)."""
    in_sl = df["in_shortlist"].to_numpy(bool)
    sub = df.loc[in_sl]
    sc_sub = np.asarray(raw_scores, dtype=np.float64)[in_sl]
    mols = sorted(sub["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = sub["molecule_id"].map(mp).to_numpy(np.int64)
    is_ans = sub["is_answer"].to_numpy(bool)

    place = {}
    order_m = np.argsort(mol_arr, kind="stable")
    starts = np.searchsorted(mol_arr[order_m], np.arange(len(mols)))
    ends = np.r_[starts[1:], len(order_m)]
    for mi, mid in enumerate(mols):
        rows = order_m[starts[mi] : ends[mi]]
        s = np.where(np.isfinite(sc_sub[rows]), sc_sub[rows], -np.inf)
        ord_r = np.argsort(-s, kind="stable")
        p = np.nan
        for k_idx, j in enumerate(ord_r[:CUT]):
            if is_ans[rows[j]]:
                p = float(k_idx + 1)
                break
        place[mid] = p
    idx = pd.Index(pop_mids, name="molecule_id")
    p_ser = pd.Series(place).reindex(idx)
    rr_ser = (1.0 / p_ser.where(p_ser <= CUT)).fillna(0.0)
    return p_ser, rr_ser


def paired_stats(
    a: np.ndarray,
    b: np.ndarray,
    pa_: np.ndarray,
    pb_: np.ndarray,
    rng: np.random.Generator,
) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = b - a
    if len(x) == 0:
        return {"n": 0}
    boot = rng.choice(x, (BOOT, len(x))).mean(axis=1)
    return {
        "n": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "diff": round(float(x.mean()), 4),
        "ci95": [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)],
        "better": int((x > 0).sum()),
        "worse": int((x < 0).sum()),
        "top1_base": round(float((pa_ == 1).mean()), 4),
        "top1_variant": round(float((pb_ == 1).mean()), 4),
    }


def summarize_by_slices(
    meta: pd.DataFrame,
    rr_base: pd.Series,
    p_base: pd.Series,
    rr_var: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_dev04 = meta["fold"].astype(str) != "external_check"
    is_np = meta["dataset"].isin(NP_DATASETS)
    is_pub = meta["pubchem_only"].astype(bool)
    slices = [
        ("enveda_natural_products", meta["dataset"] == "enveda_natural_products"),
        ("timsbench_plant_standards", meta["dataset"] == "timsbench_plant_standards"),
        ("public_natural_products", meta["dataset"] == "public_natural_products"),
        ("gnps_timstof_stress", meta["dataset"] == "gnps_timstof_stress"),
        ("np_pooled", is_np),
        ("np_folds_0_4_only", is_np & is_dev04),
        ("dev_pooled", pd.Series(True, index=meta.index)),
        ("dev_folds_0_4_only", is_dev04),
        ("dev_annotated", ~is_pub),
        ("dev_pubchem_only", is_pub),
        ("np_annotated", is_np & (~is_pub)),
        ("np_pubchem_only", is_np & is_pub),
        ("dev_pos_only", meta["polarity"] == "pos_only"),
        ("dev_both", meta["polarity"] == "both"),
        ("dev_neg_only", meta["polarity"] == "neg_only"),
        ("np_pos_only", is_np & (meta["polarity"] == "pos_only")),
        ("np_both", is_np & (meta["polarity"] == "both")),
        ("np_neg_only", is_np & (meta["polarity"] == "neg_only")),
    ]
    for name, mask in slices:
        mids = meta.loc[mask, "molecule_id"].tolist()
        out[name] = paired_stats(
            rr_base.reindex(mids).to_numpy(float),
            rr_var.reindex(mids).to_numpy(float),
            p_base.reindex(mids).to_numpy(float),
            p_var.reindex(mids).to_numpy(float),
            rng,
        )
    return out


def zscore_per_molecule(df: pd.DataFrame, vals: np.ndarray) -> np.ndarray:
    """Within-molecule z-score computed over `in_shortlist` rows, handling NaNs cleanly."""
    v = np.asarray(vals, dtype=np.float64).copy()
    in_sl = df["in_shortlist"].to_numpy(bool)
    mols = df["molecule_id"].to_numpy(object)
    out = np.zeros_like(v)
    tmp = pd.DataFrame({"m": mols, "v": v, "sl": in_sl})
    sl = tmp[tmp["sl"] & np.isfinite(tmp["v"])]
    stats = sl.groupby("m")["v"].agg(["mean", "std"])
    mu = tmp["m"].map(stats["mean"]).to_numpy(np.float64)
    sd = tmp["m"].map(stats["std"]).to_numpy(np.float64)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    z = (v - mu) / sd
    out = np.where(np.isfinite(v), z, 0.0)
    return out


def fill_missing_per_mol_mean(df: pd.DataFrame, vals: np.ndarray) -> np.ndarray:
    """Replace rare unsimulable NaNs with that molecule's shortlist mean (matching scorers.fill_missing_cosines)."""
    v = np.asarray(vals, dtype=np.float64).copy()
    if np.isfinite(v).all():
        return v
    mols = df["molecule_id"].to_numpy(object)
    in_sl = df["in_shortlist"].to_numpy(bool)
    tmp = pd.DataFrame({"m": mols, "v": v, "sl": in_sl})
    mu_map = tmp[tmp["sl"] & np.isfinite(tmp["v"])].groupby("m")["v"].mean()
    mu = tmp["m"].map(mu_map).to_numpy(np.float64)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return np.where(np.isfinite(v), v, mu)


def within_mol_spearman(df: pd.DataFrame, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute within-molecule Spearman rank correlation on `in_shortlist` rows."""
    in_sl = df["in_shortlist"].to_numpy(bool)
    sub = pd.DataFrame({
        "m": df["molecule_id"].to_numpy(object)[in_sl],
        "x": np.asarray(x, dtype=np.float64)[in_sl],
        "y": np.asarray(y, dtype=np.float64)[in_sl],
    })
    rhos = []
    for _, g in sub.groupby("m", sort=False):
        gx = g["x"].to_numpy()
        gy = g["y"].to_numpy()
        ok = np.isfinite(gx) & np.isfinite(gy)
        if ok.sum() >= 5 and np.std(gx[ok]) > 1e-12 and np.std(gy[ok]) > 1e-12:
            r, _ = spearmanr(gx[ok], gy[ok])
            if np.isfinite(r):
                rhos.append(float(r))
    if not rhos:
        return {"n_mols": 0, "mean": float("nan"), "median": float("nan")}
    arr = np.asarray(rhos)
    return {
        "n_mols": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "iqr": [round(float(np.quantile(arr, 0.25)), 4), round(float(np.quantile(arr, 0.75)), 4)],
    }


def evaluate_all(
    flare_best_parquet: Path,
    flare_last_parquet: Path | None,
    v2a_clean_parquet: Path,
    ckpt_best: Path,
    ckpt_last: Path | None,
    parity_parquet: Path,
    dev_spectra_parquet: Path,
    timing_json: Path | None,
    out_json: Path,
    out_scores_parquet: Path,
) -> dict[str, Any]:
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    if any("casmi" in str(d).lower() for d in meta["dataset"].unique()):
        raise RuntimeError("STRICT CASMI LOCK violated in meta.parquet")
    if not set(meta["dataset"].unique()).issubset(set(DEV_DATASETS)):
        raise RuntimeError(f"Unexpected non-dev dataset in meta.parquet: {meta['dataset'].unique().tolist()}")
    assert meta["molecule_id"].is_unique, "Expected unique molecule_id across dev datasets in meta.parquet"
    meta["fold_str"] = meta["fold"].astype(str)
    n_ext_dev = int((meta["fold_str"] == "external_check").sum())
    log(f"Loaded meta.parquet: {len(meta)} unseen dev molecules ({n_ext_dev} with fold=='external_check', strictly excluded from all OOF fitting)")

    # Load all 4 dev packs + v2_A_clean + FLARE best/last aligned row-for-row
    v2a_all = pq.read_table(v2a_clean_parquet).to_pandas()
    fb_all = pq.read_table(flare_best_parquet).to_pandas()
    fl_all = pq.read_table(flare_last_parquet).to_pandas() if (flare_last_parquet and flare_last_parquet.is_file()) else None

    dfs: dict[str, pd.DataFrame] = {}
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        v2_ds = v2a_all[v2a_all["dataset"] == ds].reset_index(drop=True)
        fb_ds = fb_all[fb_all["dataset"] == ds].reset_index(drop=True)
        assert len(df) == len(v2_ds) == len(fb_ds), f"row count mismatch on {ds}"
        assert (df["orig_row"].to_numpy() == fb_ds["orig_row"].to_numpy()).all(), f"orig_row mismatch on {ds}"
        assert (df["orig_row"].to_numpy() == v2_ds["orig_row"].to_numpy()).all(), f"v2a orig_row mismatch on {ds}"
        df["cos_v2A_clean"] = v2_ds["cos_v2A_clean"].to_numpy(np.float64)
        df["t2_ens"] = (df["cos_sim67"] + df["cos_sim67_timstof"] + df["cos_final30b"]) / 3.0
        df["ens3_v2A_clean"] = (df["cos_v2A_clean"] + df["cos_sim67"] + df["cos_final30b"]) / 3.0
        for col in ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global"):
            df[f"best_{col}"] = fb_ds[col].to_numpy(np.float64)
        df["simulable"] = fb_ds["simulable"].to_numpy(bool)
        if fl_all is not None:
            fl_ds = fl_all[fl_all["dataset"] == ds].reset_index(drop=True)
            assert (df["orig_row"].to_numpy() == fl_ds["orig_row"].to_numpy()).all()
            for col in ("flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global"):
                df[f"last_{col}"] = fl_ds[col].to_numpy(np.float64)
        dfs[ds] = df

    # 1. CPU strict load & GPU/CPU parity check
    parity_info: dict[str, Any] = {}
    if ckpt_best.is_file():
        parity_info["best"] = verify_cpu_load_and_parity(ckpt_best, parity_parquet, dev_spectra_parquet, n_check=32)
    if ckpt_last and ckpt_last.is_file():
        m_last, _ = FlareMaxSimModel.load(ckpt_last, device="cpu")
        parity_info["last"] = {"strict_load_ok": True, "scalars": m_last.scorer.scalar_values()}

    # 2. Head-to-head Top-100 Pure Spectral (ZERO priors, ZERO library)
    rng = np.random.default_rng(0)
    pure_models: list[tuple[str, str]] = [
        ("t2_ens", "t2_ens"),
        ("v2_A_clean", "cos_v2A_clean"),
        ("ens3_v2A_clean", "ens3_v2A_clean"),
        ("sim67_timstof", "cos_sim67_timstof"),
        ("sim67", "cos_sim67"),
        ("final30B", "cos_final30b"),
        ("glacier_hybrid", "glacier_hybrid"),
        ("flare_best", "best_flare_score"),
        ("flare_best_maxsim", "best_flare_maxsim"),
        ("flare_best_p2a", "best_flare_p2a"),
        ("flare_best_a2p", "best_flare_a2p"),
        ("flare_best_global", "best_flare_global"),
    ]
    if fl_all is not None:
        pure_models += [
            ("flare_last", "last_flare_score"),
            ("flare_last_maxsim", "last_flare_maxsim"),
            ("flare_last_p2a", "last_flare_p2a"),
            ("flare_last_a2p", "last_flare_a2p"),
            ("flare_last_global", "last_flare_global"),
        ]

    pure_eval: dict[str, tuple[pd.Series, pd.Series]] = {}
    for label, col in pure_models:
        ps, rrs = [], []
        for ds in DEV_DATASETS:
            pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
            p_s, rr_s = eval_shortlist_pure_spectral(dfs[ds], dfs[ds][col].to_numpy(np.float64), pop_mids)
            ps.append(p_s)
            rrs.append(rr_s)
        pure_eval[label] = (pd.concat(ps), pd.concat(rrs))

    # Pick winner between best.pt and last.pt strictly on dev folds 0-4 pure-spectral MRR@25 (excluding external_check)!
    dev04_mids = meta.loc[meta["fold_str"] != "external_check", "molecule_id"].tolist()
    best_dev_mrr = float(pure_eval["flare_best"][1].reindex(dev04_mids).mean())
    last_dev_mrr = float(pure_eval["flare_last"][1].reindex(dev04_mids).mean()) if "flare_last" in pure_eval else -1.0
    winner_tag = "last" if last_dev_mrr > best_dev_mrr else "best"
    log(f"Pure-spectral Dev folds 0-4 MRR@25: best.pt={best_dev_mrr:.4f}, last.pt={last_dev_mrr:.4f} -> winner={winner_tag}")
    win_col = f"{winner_tag}_flare_score"
    win_ms_col = f"{winner_tag}_flare_maxsim"
    win_glb_col = f"{winner_tag}_flare_global"

    pure_summary: dict[str, Any] = {}
    for label, (p_s, rr_s) in pure_eval.items():
        pure_summary[label] = {
            "vs_v2_A_clean": summarize_by_slices(meta, pure_eval["v2_A_clean"][1], pure_eval["v2_A_clean"][0], rr_s, p_s, rng),
            "vs_t2_ens": summarize_by_slices(meta, pure_eval["t2_ens"][1], pure_eval["t2_ens"][0], rr_s, p_s, rng),
        }

    # 3. True Orthogonality Check: within-molecule Spearman rank correlations
    orth_targets = [
        ("v2_A_clean", "cos_v2A_clean"),
        ("sim67", "cos_sim67"),
        ("sim67_timstof", "cos_sim67_timstof"),
        ("final30B", "cos_final30b"),
        ("t2_ens", "t2_ens"),
        ("glacier_hybrid", "glacier_hybrid"),
        ("flare_maxsim_vs_global", None),
    ]
    orthogonality: dict[str, Any] = {}
    all_df_concat = pd.concat([dfs[ds] for ds in DEV_DATASETS], ignore_index=True)
    np_df_concat = pd.concat([dfs[ds] for ds in NP_DATASETS], ignore_index=True)
    for tname, tcol in orth_targets:
        orthogonality[tname] = {}
        for sname, sdf in [
            ("enveda_natural_products", dfs["enveda_natural_products"]),
            ("timsbench_plant_standards", dfs["timsbench_plant_standards"]),
            ("public_natural_products", dfs["public_natural_products"]),
            ("gnps_timstof_stress", dfs["gnps_timstof_stress"]),
            ("np_pooled", np_df_concat),
            ("dev_pooled", all_df_concat),
        ]:
            if tcol is None:
                x_v = sdf[win_ms_col].to_numpy(np.float64)
                y_v = sdf[win_glb_col].to_numpy(np.float64)
            else:
                x_v = sdf[win_col].to_numpy(np.float64)
                y_v = sdf[tcol].to_numpy(np.float64)
            orthogonality[tname][sname] = within_mol_spearman(sdf, x_v, y_v)
    # Also compute baseline internal Spearman (v2_A_clean vs t2_ens, sim67 vs final30B) for reference!
    orthogonality["ref__v2_A_clean_vs_t2_ens"] = {
        "np_pooled": within_mol_spearman(np_df_concat, np_df_concat["cos_v2A_clean"], np_df_concat["t2_ens"]),
        "dev_pooled": within_mol_spearman(all_df_concat, all_df_concat["cos_v2A_clean"], all_df_concat["t2_ens"]),
    }
    orthogonality["ref__sim67_vs_final30B"] = {
        "np_pooled": within_mol_spearman(np_df_concat, np_df_concat["cos_sim67"], np_df_concat["cos_final30b"]),
        "dev_pooled": within_mol_spearman(all_df_concat, all_df_concat["cos_sim67"], all_df_concat["cos_final30b"]),
    }

    # 4. Pure-Spectral Ensembles (equal-weight + 5-fold OOF blend)
    def _eval_pure_blend(w_flare: float, base_col: str, use_z: bool = False) -> tuple[pd.Series, pd.Series]:
        ps, rrs = [], []
        for ds in DEV_DATASETS:
            df = dfs[ds]
            pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
            f_v = fill_missing_per_mol_mean(df, df[win_col].to_numpy(np.float64))
            b_v = fill_missing_per_mol_mean(df, df[base_col].to_numpy(np.float64))
            if use_z:
                f_v = zscore_per_molecule(df, f_v)
                b_v = zscore_per_molecule(df, b_v)
            sc = w_flare * f_v + (1.0 - w_flare) * b_v
            p_s, rr_s = eval_shortlist_pure_spectral(df, sc, pop_mids)
            ps.append(p_s)
            rrs.append(rr_s)
        return pd.concat(ps), pd.concat(rrs)

    w_grid = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7]
    pure_blends: dict[str, Any] = {}
    for b_label, b_col in (("v2_A_clean", "cos_v2A_clean"), ("t2_ens", "t2_ens"), ("ens3_v2A_clean", "ens3_v2A_clean")):
        # Fixed 50/50 and 25/75
        for tag_w, w_val, uz in (
            (f"raw_eq50_{b_label}", 0.50, False),
            (f"raw_25_75_{b_label}", 0.25, False),
            (f"z_eq50_{b_label}", 0.50, True),
        ):
            p_b, rr_b = _eval_pure_blend(w_val, b_col, use_z=uz)
            pure_blends[tag_w] = summarize_by_slices(meta, pure_eval[b_label][1], pure_eval[b_label][0], rr_b, p_b, rng)

        # Strict 5-fold OOF blend over folds 0..4 (STRICTLY excluding fold=='external_check' from fitting!)
        grid_res = {w: _eval_pure_blend(w, b_col, use_z=True) for w in w_grid}
        oof_p = pd.Series(index=meta["molecule_id"], dtype=float)
        oof_rr = pd.Series(index=meta["molecule_id"], dtype=float)
        fold_weights = {}
        dev_folds = ("0", "1", "2", "3", "4")
        for f in dev_folds:
            tr_mids = meta.loc[(meta["fold_str"].isin(dev_folds)) & (meta["fold_str"] != f), "molecule_id"].tolist()
            te_mids = meta.loc[meta["fold_str"] == f, "molecule_id"].tolist()
            best_w = max(w_grid, key=lambda w: float(grid_res[w][1].reindex(tr_mids).mean()))
            fold_weights[f] = best_w
            oof_p.loc[te_mids] = grid_res[best_w][0].reindex(te_mids).to_numpy()
            oof_rr.loc[te_mids] = grid_res[best_w][1].reindex(te_mids).to_numpy()
        # For the 32 dev rows marked external_check (never fitted on), apply median fold weight
        ext_mids = meta.loc[meta["fold_str"] == "external_check", "molecule_id"].tolist()
        if ext_mids:
            med_w = min(w_grid, key=lambda w: abs(w - float(np.median(list(fold_weights.values())))))
            oof_p.loc[ext_mids] = grid_res[med_w][0].reindex(ext_mids).to_numpy()
            oof_rr.loc[ext_mids] = grid_res[med_w][1].reindex(ext_mids).to_numpy()
        pure_blends[f"oof_z_{b_label}"] = {
            "fold_weights": fold_weights,
            "stats": summarize_by_slices(meta, pure_eval[b_label][1], pure_eval[b_label][0], oof_rr, oof_p, rng),
        }

    # 5. Plugged into Wave 1 `W1_t2_ae_ts` fixed 0.425 weights (`nolib`, `S5 twins`, `S5 noref`)
    #    AND `W1_spectral_only` (ZERO priors, ZERO library, ZERO analogue — WITH GLACIER + frag + formula_llr!)
    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w = float(cfg.weights["formula"])
    b_w = float(cfg.weights["cosine"])
    c_w = float(cfg.weights["glacier"])

    # Compute exact within-molecule std ratios strictly on dev folds 0-4 (excluding external_check)
    # so variance-preserving blends keep EXACT 0% spectral-weight shrinkage relative to prior!
    dev04_set = set(meta.loc[meta["fold_str"] != "external_check", "molecule_id"].tolist())
    sl04 = all_df_concat[all_df_concat["in_shortlist"].astype(bool) & all_df_concat["molecule_id"].isin(dev04_set)]
    std_by_col = {
        col: float(sl04.groupby("molecule_id")[col].std().mean())
        for col in ("t2_ens", "ens3_v2A_clean", "cos_v2A_clean", win_col, win_ms_col)
    }

    def _vp_blend_params(base_col: str, flare_col: str, w_f: float) -> tuple[float, float]:
        """Return (scale_f, renorm) fitted strictly on dev folds 0-4 so blended cos_v has EXACT same within-mol std as base_col."""
        scale_f = std_by_col[base_col] / max(std_by_col[flare_col], 1e-8)
        bl = (1.0 - w_f) * sl04[base_col] + w_f * (scale_f * sl04[flare_col])
        renorm = std_by_col[base_col] / max(float(bl.groupby(sl04["molecule_id"]).std().mean()), 1e-8)
        return float(scale_f), float(renorm)

    def _eval_w1_variant(cos_fn_per_ds, extra_fn_per_ds=None, include_prior_ana: bool = True) -> dict[str, tuple[pd.Series, pd.Series]]:
        out_c: dict[str, tuple[pd.Series, pd.Series]] = {}
        conds = ("nolib", "twins", "noref") if include_prior_ana else ("nolib",)
        for cond in conds:
            lib_col = None if cond == "nolib" else f"lib_{cond}_any"
            ps, rrs = [], []
            for ds in DEV_DATASETS:
                df = dfs[ds]
                pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
                has_gl = df["has_glacier"].to_numpy(bool)
                g_term = np.where(has_gl, c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
                cos_v = cos_fn_per_ds(ds, df)
                if include_prior_ana:
                    pfs_cur = df["prior"].to_numpy(np.float64) + a_w * df["formula_llr"].to_numpy(np.float64) + b_w * cos_v
                    tot = ((pfs_cur + g_term) + df["frag"].to_numpy(np.float64)) + df["ana"].to_numpy(np.float64)
                else:
                    tot = (a_w * df["formula_llr"].to_numpy(np.float64) + b_w * cos_v + g_term) + df["frag"].to_numpy(np.float64)
                if extra_fn_per_ds is not None:
                    tot = tot + extra_fn_per_ds(ds, df)
                p_s, rr_s = eval_scores_on_pack(df, tot, pop_mids, lib_col=lib_col)
                ps.append(p_s)
                rrs.append(rr_s)
            out_c[cond] = (pd.concat(ps), pd.concat(rrs))
        return out_c

    w1_base = _eval_w1_variant(lambda ds, df: df["t2_ens"].to_numpy(np.float64))
    w1_v2a = _eval_w1_variant(lambda ds, df: df["ens3_v2A_clean"].to_numpy(np.float64))
    w1_spec_base = _eval_w1_variant(lambda ds, df: df["t2_ens"].to_numpy(np.float64), include_prior_ana=False)
    w1_spec_v2a = _eval_w1_variant(lambda ds, df: df["ens3_v2A_clean"].to_numpy(np.float64), include_prior_ana=False)

    w1_variants: dict[str, Any] = {
        "within_mol_std_dev04": {k: round(v, 5) for k, v in std_by_col.items()},
        "W1_ens3_v2A_clean": {
            cond: summarize_by_slices(meta, w1_base[cond][1], w1_base[cond][0], w1_v2a[cond][1], w1_v2a[cond][0], rng)
            for cond in ("nolib", "twins", "noref")
        },
        "W1_spectral_only_ens3_v2A_clean": summarize_by_slices(
            meta, w1_spec_base["nolib"][1], w1_spec_base["nolib"][0], w1_spec_v2a["nolib"][1], w1_spec_v2a["nolib"][0], rng
        ),
    }

    # Test variance-preserving FLARE blends (EXACT 0% spectral weight shrinkage!) on W1_spectral_only (WITH GLACIER, ZERO prior!)
    for base_tag, base_col, base_ref in (
        ("W1_spec_t2", "t2_ens", w1_spec_base),
        ("W1_spec_ens3_v2A", "ens3_v2A_clean", w1_spec_v2a),
    ):
        for w_f in (0.25, 0.35, 0.50, 0.60):
            sc_f, rn_f = _vp_blend_params(base_col, win_col, w_f)
            v_res = _eval_w1_variant(
                lambda ds, df, _bc=base_col, _wf=w_f, _sc=sc_f, _rn=rn_f: _rn
                * ((1.0 - _wf) * df[_bc].to_numpy(np.float64) + _wf * _sc * fill_missing_per_mol_mean(df, df[win_col].to_numpy(np.float64))),
                include_prior_ana=False,
            )
            w1_variants[f"{base_tag}_vp_flare_w{int(w_f*100)}"] = {
                "scale_f": round(sc_f, 4),
                "renorm": round(rn_f, 4),
                "vs_W1_spec_t2": summarize_by_slices(meta, w1_spec_base["nolib"][1], w1_spec_base["nolib"][0], v_res["nolib"][1], v_res["nolib"][0], rng),
                f"vs_{base_tag}": summarize_by_slices(meta, base_ref["nolib"][1], base_ref["nolib"][0], v_res["nolib"][1], v_res["nolib"][0], rng),
            }

    # Test variance-preserving FLARE blends (EXACT 0% spectral weight shrinkage!) AND 5-fold OOF selection inside full W1
    vp_grid = [0.0, 0.15, 0.25, 0.35, 0.45, 0.50, 0.60, 0.70]
    for base_tag, base_col, base_ref in (
        ("W1_t2", "t2_ens", w1_base),
        ("W1_ens3_v2A_clean", "ens3_v2A_clean", w1_v2a),
    ):
        vp_evals = {}
        for w_f in vp_grid:
            if w_f == 0.0:
                vp_evals[w_f] = (1.0, 1.0, base_ref)
                continue
            sc_f, rn_f = _vp_blend_params(base_col, win_col, w_f)
            v_res = _eval_w1_variant(
                lambda ds, df, _bc=base_col, _wf=w_f, _sc=sc_f, _rn=rn_f: _rn
                * ((1.0 - _wf) * df[_bc].to_numpy(np.float64) + _wf * _sc * fill_missing_per_mol_mean(df, df[win_col].to_numpy(np.float64)))
            )
            vp_evals[w_f] = (sc_f, rn_f, v_res)
            if w_f in (0.15, 0.25, 0.35, 0.50, 0.60):
                w1_variants[f"{base_tag}_vp_flare_w{int(w_f*100)}"] = {
                    "scale_f": round(sc_f, 4),
                    "renorm": round(rn_f, 4),
                    **{
                        cond: {
                            "vs_W1_t2_ae_ts": summarize_by_slices(meta, w1_base[cond][1], w1_base[cond][0], v_res[cond][1], v_res[cond][0], rng),
                            f"vs_{base_tag}": summarize_by_slices(meta, base_ref[cond][1], base_ref[cond][0], v_res[cond][1], v_res[cond][0], rng),
                        }
                        for cond in ("nolib", "twins", "noref")
                    },
                }

        # Strict 5-fold OOF selection of variance-preserving blend weight w_f on dev folds 0..4 (excluding external_check!)
        dev_folds = ("0", "1", "2", "3", "4")
        fold_ws = {}
        for f in dev_folds:
            tr_mids = meta.loc[(meta["fold_str"].isin(dev_folds)) & (meta["fold_str"] != f), "molecule_id"].tolist()
            fold_ws[f] = max(vp_grid, key=lambda w: float(vp_evals[w][2]["nolib"][1].reindex(tr_mids).mean()))
        med_w = min(vp_grid, key=lambda w: abs(w - float(np.median(list(fold_ws.values())))))
        ext_mids = meta.loc[meta["fold_str"] == "external_check", "molecule_id"].tolist()
        oof_vp_cond = {}
        for cond in ("nolib", "twins", "noref"):
            op = pd.Series(index=meta["molecule_id"], dtype=float)
            orr = pd.Series(index=meta["molecule_id"], dtype=float)
            for f in dev_folds:
                te_mids = meta.loc[meta["fold_str"] == f, "molecule_id"].tolist()
                bw = fold_ws[f]
                op.loc[te_mids] = vp_evals[bw][2][cond][0].reindex(te_mids).to_numpy()
                orr.loc[te_mids] = vp_evals[bw][2][cond][1].reindex(te_mids).to_numpy()
            if ext_mids:
                op.loc[ext_mids] = vp_evals[med_w][2][cond][0].reindex(ext_mids).to_numpy()
                orr.loc[ext_mids] = vp_evals[med_w][2][cond][1].reindex(ext_mids).to_numpy()
            oof_vp_cond[cond] = {
                "vs_W1_t2_ae_ts": summarize_by_slices(meta, w1_base[cond][1], w1_base[cond][0], orr, op, rng),
                f"vs_{base_tag}": summarize_by_slices(meta, base_ref[cond][1], base_ref[cond][0], orr, op, rng),
            }
        w1_variants[f"{base_tag}_vp_flare_oof"] = {"fold_weights": fold_ws, **oof_vp_cond}

        # Also check MaxSim-only ablation (w=0.50 variance-preserving) to prove gains come from Peak-to-Atom MaxSim, not global skip!
        sc_ms, rn_ms = _vp_blend_params(base_col, win_ms_col, 0.50)
        ms_res = _eval_w1_variant(
            lambda ds, df, _bc=base_col, _sc=sc_ms, _rn=rn_ms: _rn
            * (0.50 * df[_bc].to_numpy(np.float64) + 0.50 * _sc * fill_missing_per_mol_mean(df, df[win_ms_col].to_numpy(np.float64)))
        )
        w1_variants[f"{base_tag}_vp_flare_maxsim_only_w50"] = {
            "scale_f": round(sc_ms, 4),
            "renorm": round(rn_ms, 4),
            **{
                cond: {
                    "vs_W1_t2_ae_ts": summarize_by_slices(meta, w1_base[cond][1], w1_base[cond][0], ms_res[cond][1], ms_res[cond][0], rng),
                    f"vs_{base_tag}": summarize_by_slices(meta, base_ref[cond][1], base_ref[cond][0], ms_res[cond][1], ms_res[cond][0], rng),
                }
                for cond in ("nolib", "twins", "noref")
            },
        }

        # Strict 5-fold OOF additive z(FLARE) term on top of W1 (select lambda strictly on dev folds 0..4 != f using nolib)
        lam_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
        lam_evals = {
            lam: _eval_w1_variant(
                lambda ds, df, _bc=base_col: df[_bc].to_numpy(np.float64),
                extra_fn_per_ds=lambda ds, df, _l=lam: _l * zscore_per_molecule(df, df[win_col].to_numpy(np.float64)),
            )
            for lam in lam_grid
        }
        oof_cond = {}
        fold_lams = {}
        dev_folds = ("0", "1", "2", "3", "4")
        for f in dev_folds:
            tr_mids = meta.loc[(meta["fold_str"].isin(dev_folds)) & (meta["fold_str"] != f), "molecule_id"].tolist()
            fold_lams[f] = max(lam_grid, key=lambda l: float(lam_evals[l]["nolib"][1].reindex(tr_mids).mean()))
        med_lam = min(lam_grid, key=lambda l: abs(l - float(np.median(list(fold_lams.values())))))
        ext_mids = meta.loc[meta["fold_str"] == "external_check", "molecule_id"].tolist()
        for cond in ("nolib", "twins", "noref"):
            op = pd.Series(index=meta["molecule_id"], dtype=float)
            orr = pd.Series(index=meta["molecule_id"], dtype=float)
            for f in dev_folds:
                te_mids = meta.loc[meta["fold_str"] == f, "molecule_id"].tolist()
                bl = fold_lams[f]
                op.loc[te_mids] = lam_evals[bl][cond][0].reindex(te_mids).to_numpy()
                orr.loc[te_mids] = lam_evals[bl][cond][1].reindex(te_mids).to_numpy()
            if ext_mids:
                op.loc[ext_mids] = lam_evals[med_lam][cond][0].reindex(ext_mids).to_numpy()
                orr.loc[ext_mids] = lam_evals[med_lam][cond][1].reindex(ext_mids).to_numpy()
            oof_cond[cond] = {
                "vs_W1_t2_ae_ts": summarize_by_slices(meta, w1_base[cond][1], w1_base[cond][0], orr, op, rng),
                f"vs_{base_tag}": summarize_by_slices(meta, base_ref[cond][1], base_ref[cond][0], orr, op, rng),
            }
        w1_variants[f"{base_tag}_plus_oof_zflare"] = {"fold_lambdas": fold_lams, **oof_cond}

    # 6. Kaggle T4x2 projection on 36,525 unique top-100 SMILES (`test.parquet`)
    kaggle_proj: dict[str, Any] = {"unique_test_smiles": 36525}
    if timing_json and timing_json.is_file():
        tj = json.loads(timing_json.read_text())
        w_t = tj["checkpoints"].get(winner_tag, next(iter(tj["checkpoints"].values())))
        gpu_name = str(tj.get("gpu_name", "unknown"))
        gpu_mols_s = float(w_t.get("mols_per_s", 1000.0))
        gpu_feat_s = float(tj.get("featurize_smiles_s", 100.0))
        n_dev_smis = int(tj.get("unique_smiles", 308993))
        # Blackwell RTX PRO 6000 is ~10-12x faster FP32/BF16 than 1x T4 (~5-6x faster than 2x T4); use conservative 6.0x!
        gpu_to_t4x2_factor = 6.0 if "Blackwell" in gpu_name else 3.0
        # infer_dev ran with 8 worker processes on Colab; Kaggle T4x2 has 4 vCPUs
        feat_per_core_s = (n_dev_smis / max(gpu_feat_s, 1e-3)) / 8.0
        t4_feat_s = 36525.0 / max(feat_per_core_s * 4.0, 200.0)
        t4x2_mol_gpu_s = (36525.0 / max(gpu_mols_s, 1.0)) * gpu_to_t4x2_factor
        t4x2_spec_s = float(w_t.get("embed_spectra_s", 5.0)) * (2000.0 / max(int(tj.get("spectra", 7045)), 1)) * gpu_to_t4x2_factor
        t4x2_score_s = float(w_t.get("score_s", 5.0)) * (36525.0 / max(n_dev_smis, 1)) * 2.0  # score_s was mostly CPU tensor packing
        kaggle_proj.update({
            "measured_gpu": gpu_name,
            "gpu_to_t4x2_conservative_factor": gpu_to_t4x2_factor,
            "measured_mols_per_s": round(gpu_mols_s, 1),
            "measured_dev_309k_total_s": tj.get("total_s"),
            "measured_dev_309k_featurize_8cpu_s": round(gpu_feat_s, 1),
            "measured_dev_309k_embed_mols_s": w_t.get("embed_mols_s"),
            "projected_t4x2_featurize_4cpu_s": round(t4_feat_s, 1),
            "projected_t4x2_gpu_encode_mols_s": round(t4x2_mol_gpu_s, 1),
            "projected_t4x2_gpu_encode_specs_s": round(t4x2_spec_s, 1),
            "projected_t4x2_score_s": round(t4x2_score_s, 1),
            "projected_t4x2_total_overlapped_s": round(max(t4_feat_s, t4x2_mol_gpu_s) + t4x2_spec_s + t4x2_score_s, 1),
            "projected_t4x2_total_serial_s": round(t4_feat_s + t4x2_mol_gpu_s + t4x2_spec_s + t4x2_score_s, 1),
        })

    # 7. Save reusable compact `dev_unseen_flare_scores.parquet` (<50 MB) for Wave 2 Zero-Identity ListNet!
    win_src = fl_all if (winner_tag == "last" and fl_all is not None) else fb_all
    save_df = win_src[["dataset", "molecule_id", "key", "orig_row", "simulable", "flare_score", "flare_maxsim", "flare_p2a", "flare_a2p", "flare_global"]].copy()
    out_scores_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(save_df, preserve_index=False), out_scores_parquet, compression="zstd")
    log(f"Saved reusable {out_scores_parquet} ({out_scores_parquet.stat().st_size / 1e6:.2f} MB, winner={winner_tag})")

    result = {
        "strict_dev_folds_0_4_only": True,
        "casmi_read": False,
        "winner_checkpoint": winner_tag,
        "cpu_parity": parity_info,
        "pure_spectral": pure_summary,
        "orthogonality_spearman": orthogonality,
        "pure_spectral_blends": pure_blends,
        "wave1_stack_fixed_0425": w1_variants,
        "kaggle_t4x2_projection": kaggle_proj,
        "reusable_scores_parquet": str(out_scores_parquet),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    log(f"Saved complete dev evaluation summary -> {out_json}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Strict Dev Folds 0-4 Top-100 Evaluation for FLARE (ZERO CASMI)")
    ap.add_argument("--flare-best", default=str(FLARE_BUILD / "dev_scores" / "dev_unseen_flare_best.parquet"))
    ap.add_argument("--flare-last", default=str(FLARE_BUILD / "dev_scores" / "dev_unseen_flare_last.parquet"))
    ap.add_argument("--v2a-clean", default=str(FLARE_BUILD / "dev_v2A_clean_cos.parquet"))
    ap.add_argument("--ckpt-best", default=str(FLARE_BUILD / "checkpoints" / "flare_v1" / "best.pt"))
    ap.add_argument("--ckpt-last", default=str(FLARE_BUILD / "checkpoints" / "flare_v1" / "last.pt"))
    ap.add_argument("--parity-sample", default=str(FLARE_BUILD / "dev_scores" / "gpu_parity_sample.parquet"))
    ap.add_argument("--dev-spectra", default=str(FLARE_BUILD / "colab" / "dev_infer_bundle" / "dev_unseen_spectra.parquet"))
    ap.add_argument("--timing-json", default=str(FLARE_BUILD / "dev_scores" / "timing_benchmark.json"))
    ap.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "flare" / "flare_dev.json"))
    ap.add_argument("--out-scores", default=str(FLARE_BUILD / "dev_unseen_flare_scores.parquet"))
    a = ap.parse_args()

    evaluate_all(
        Path(a.flare_best),
        Path(a.flare_last) if a.flare_last else None,
        Path(a.v2a_clean),
        Path(a.ckpt_best),
        Path(a.ckpt_last) if a.ckpt_last else None,
        Path(a.parity_sample),
        Path(a.dev_spectra),
        Path(a.timing_json) if a.timing_json else None,
        Path(a.out_json),
        Path(a.out_scores),
    )


if __name__ == "__main__":
    main()
