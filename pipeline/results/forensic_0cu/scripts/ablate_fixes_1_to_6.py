"""Component-by-Component Dev Folds 0-4 Ablations for Forensic 0-CU Fixes 1–6.

STRICT CASMI LOCK: evaluates strictly on dev folds 0-4 (`enveda_natural_products`,
`timsbench_plant_standards`, `public_natural_products`, and `gnps_timstof_stress` stress check).
NEVER reads `casmi2022_transfer` or `casmi2017`!

Outputs JSON summary to `/home/dean/mass-spec-exp-forensic-0cu/build/forensic_0cu/ablation_fixes_1_to_6.json`.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from clean.adducts import ADDUCTS, norm_adduct
from pipeline.flare.scorer import blend_shortlist_cosines, blend_two_flare_scores
from pipeline.formula import rules as frules, stage as fstage
from pipeline.formula_rank import score as fscore, spectra as fspectra, stage as fr_stage
from pipeline.formula_rank.stage import sha256 as file_sha256
from pipeline.isomer_rank import (
    annotation_kind,
    combiner,
    contrastive,
    cosine_cache,
    fit as ir_fit,
    score,
    scorers,
    shortlist,
    simulated,
    spectral_combiner_v2 as scv2,
    stage,
    structure_prior,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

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

SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
DEV_CANDS = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_candidates.parquet")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
GLACIER_V2_SCORES = Path("/home/dean/mass-spec-exp-spectral-combiner-v2/build/combiner_v2/glacier_v2_dev_scores.parquet")
FLARE_V1_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V2_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_ema.parquet")
ICEBERG_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1/dev_unseen_iceberg_contr_best.parquet")
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"

GLACIER_V2_DEV_POS_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_arm3_v2_from_s3v1_dev")
GLACIER_V2_DEV_NEG_STORE = Path("/home/dean/mass-spec-exp-glacier-v2/build/glacier_v2/downstream/stores/s3_neg_v2_from_v1_dev")
CKPT_G2_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_G2_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"

RV22_COSINES = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/cosines")
SIM67_COSINES = INPUTS / "evaluation_cosines" / "sim67"
FINAL30B_COSINES = Path("/home/dean/mass-spec-read-water-final30b/build/water_final30b_reading/cosines/final30B")

EVAL_RUNS = INPUTS / "evaluation_runs"
EVAL_RUNS_SIM67 = INPUTS / "evaluation_runs_sim67"
WORK_DIR = OUT / "forensic_0cu"
E180_KEYS_PATH = WORK_DIR / "e180_only_keys.npy"

ENS4_SET = "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
CUT = 25
BOOT = 10000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(names) -> None:
    bad = [x for x in names if "casmi" in str(x).lower()]
    if bad:
        raise SystemExit(f"STRICT CASMI LOCK violated: {bad}")


def paired_boot(a: np.ndarray, b: np.ndarray, pa_: np.ndarray, pb_: np.ndarray, seed: int = 20261128) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    x = b - a
    if len(x) == 0:
        return {"n": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        rng = np.random.default_rng(seed)
        boot = rng.choice(x, (BOOT, len(x))).mean(axis=1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "n": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "diff": round(float(x.mean()), 4),
        "ci95": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "top1_base": int((pa_ == 1).sum()),
        "top1_var": int((pb_ == 1).sum()),
    }


def eval_pack_mrr(
    df: pd.DataFrame,
    scores_all: np.ndarray,
    pop_mids: list[str],
    lib_arr: np.ndarray | None = None,
    cutoff: float | np.ndarray = score.CUTOFF,
) -> tuple[pd.Series, pd.Series]:
    mols = sorted(df["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
    fr = df["formula_rank"].to_numpy(np.int64)
    is_ans = df["is_answer"].to_numpy(bool)
    perm, _ = score.order(mol_arr, np.nan_to_num(scores_all, nan=-1e9), fr, lib_arr, cutoff)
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


def summarize_slices(meta: pd.DataFrame, p_base: pd.Series, rr_base: pd.Series, p_var: pd.Series, rr_var: pd.Series) -> dict[str, Any]:
    is_dev04 = meta["fold"].astype(str) != "external_check"
    is_np = meta["dataset"].isin(NP_DATASETS)
    is_pub = meta["pubchem_only"].astype(bool)
    slices = [
        ("enveda_0_4", (meta["dataset"] == "enveda_natural_products") & is_dev04),
        ("enveda_all", meta["dataset"] == "enveda_natural_products"),
        ("timsbench", (meta["dataset"] == "timsbench_plant_standards") & is_dev04),
        ("public_np_0_4", (meta["dataset"] == "public_natural_products") & is_dev04),
        ("np_folds_0_4", is_np & is_dev04),
        ("np_annotated_0_4", is_np & is_dev04 & (~is_pub)),
        ("np_pubchem_0_4", is_np & is_dev04 & is_pub),
        ("gnps_stress_0_4", (meta["dataset"] == "gnps_timstof_stress") & is_dev04),
    ]
    out = {}
    for name, mask in slices:
        mids = meta.loc[mask, "molecule_id"].tolist()
        out[name] = paired_boot(
            rr_base.reindex(mids).to_numpy(float),
            rr_var.reindex(mids).to_numpy(float),
            p_base.reindex(mids).to_numpy(float),
            p_var.reindex(mids).to_numpy(float),
        )
    return out


def fmt_line(label: str, res: dict[str, Any]) -> str:
    keys = ["np_folds_0_4", "enveda_0_4", "timsbench", "public_np_0_4", "gnps_stress_0_4"]
    parts = []
    for k in keys:
        r = res[k]
        parts.append(f"{k}={r['variant']:.4f}({r['diff']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}])")
    return f"  {label:32s} | " + " | ".join(parts)


# ---------------------------------------------------------------------------------------------------
# Load aligned dev bundle & build exact wave-d and wave-d-norefit scorers
# ---------------------------------------------------------------------------------------------------

def load_all_dev():
    assert_no_casmi(DEV_DATASETS)
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())

    # Attach spectrum-only regimes
    sp = pq.read_table(DEV_SPECTRA, columns=["molecule_id", "adduct"]).to_pandas()
    ads_by = sp.groupby("molecule_id")["adduct"].agg(list).to_dict()
    meta["regime"] = [scv2.classify_regime(ads_by.get(m, ())) for m in meta["molecule_id"].tolist()]

    rk4 = pq.read_table(WORK_DIR / "ranker_4ckpt_dev.parquet").to_pandas()
    g2 = pq.read_table(GLACIER_V2_SCORES).to_pandas()
    fl1 = pq.read_table(FLARE_V1_SCORES, columns=["dataset", "molecule_id", "key", "orig_row", "flare_score"]).to_pandas()
    fl2 = pq.read_table(FLARE_V2_SCORES, columns=["dataset", "molecule_id", "key", "orig_row", "flare_score_fe"]).to_pandas()
    ice = pq.read_table(ICEBERG_SCORES, columns=["dataset", "molecule_id", "key", "orig_row", "iceberg_hybrid"]).to_pandas()
    fv2 = pq.read_table(WORK_DIR / "frag_v2_dev.parquet").to_pandas()
    cands = pq.read_table(DEV_CANDS, columns=["orig_row", "smiles"]).to_pandas()

    dfs: dict[str, pd.DataFrame] = {}
    off = 0
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        n = len(df)
        sl = slice(off, off + n)
        assert (rk4["orig_row"].iloc[sl].to_numpy() == df["orig_row"].to_numpy()).all()
        df["smiles"] = cands["smiles"].iloc[sl].astype(str).to_numpy()
        for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "cos_ens4_mean", "cos_ens4_zscore_mean"):
            df[c] = rk4[c].iloc[sl].to_numpy(np.float64)
        df["glacier_v2_hybrid"] = g2["glacier_v2_hybrid"].iloc[sl].to_numpy(np.float64)
        df["glacier_v1_hybrid"] = df["glacier_hybrid"].to_numpy(np.float64)
        df["flare_v1"] = fl1["flare_score"].iloc[sl].to_numpy(np.float64)
        df["flare_v2"] = fl2["flare_score_fe"].iloc[sl].to_numpy(np.float64)
        df["iceberg_hybrid"] = ice["iceberg_hybrid"].iloc[sl].to_numpy(np.float64)
        df["raw_frag_v2"] = fv2["raw_frag_v2"].iloc[sl].to_numpy(np.float64)
        df["raw_loss_v2"] = fv2["raw_loss_v2"].iloc[sl].to_numpy(np.float64)
        dfs[ds] = df
        off += n
    assert off == len(rk4)
    return meta, dfs


def score_wave_d(
    meta: pd.DataFrame,
    dfs: dict[str, pd.DataFrame],
    cv2_cfg: dict[str, Any],
    w_ship: dict[str, Any],
    *,
    ranker_col: str = "cos_ens4_mean",
    glacier_override: dict[str, np.ndarray] | None = None,
    formula_llr_override: dict[str, np.ndarray] | None = None,
    frag_col: str = "raw_frag_water",
    loss_col: str = "raw_loss",
    f_w: float | None = None,
    l_w: float | None = None,
    an_w: float | None = None,
    lib_col: str | None = "lib_noref_any",
) -> tuple[pd.Series, pd.Series, dict[str, np.ndarray]]:
    """Exact reproduction of Wave D (`0.476`) scoring with clean overrides for ablations."""
    a_w = float(w_ship["a"])
    b_w = float(w_ship["b"])
    c_w = float(w_ship["c"])
    fw = float(w_ship["f"]) if f_w is None else float(f_w)
    lw = float(w_ship["l"]) if l_w is None else float(l_w)
    aw = float(w_ship["an"]) if an_w is None else float(an_w)
    reg_by_mid = dict(zip(meta["molecule_id"], meta["regime"]))

    p_parts, rr_parts = [], []
    scores_by_ds: dict[str, np.ndarray] = {}
    for ds in DEV_DATASETS:
        df = dfs[ds]
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        in_sl = df["in_shortlist"].to_numpy(bool)
        short = np.flatnonzero(in_sl)

        prior = df["prior"].to_numpy(np.float64)
        fllr = df["formula_llr"].to_numpy(np.float64) if (formula_llr_override is None or ds not in formula_llr_override) else formula_llr_override[ds]
        rk = df[ranker_col].to_numpy(np.float64)
        gl = df["glacier_v2_hybrid"].to_numpy(np.float64) if (glacier_override is None or ds not in glacier_override) else glacier_override[ds]
        frag_term = fw * df[frag_col].to_numpy(np.float64) + lw * df[loss_col].to_numpy(np.float64)
        ana_term = aw * df["raw_ana"].to_numpy(np.float64)

        base_total = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        # Base spectral anchor matching stage.py (without frag_loss_ana since combiner_v2 keeps frag_loss_ana frozen)
        base_sp_short = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
        ch_vals = {
            "ranker": rk[short],
            "glacier": gl[short],
            "flare_v1": df["flare_v1"].to_numpy(np.float64)[short],
            "flare_v2": df["flare_v2"].to_numpy(np.float64)[short],
            "iceberg": df["iceberg_hybrid"].to_numpy(np.float64)[short],
        }
        regimes = [reg_by_mid[m] for m in mols]
        new_sp_short, _ = scv2.apply_combiner(
            cv2_cfg, mol_arr, short, len(mols), ch_vals, base_sp_short, regimes
        )
        total = base_total.copy()
        total[short] = prior[short] + a_w * fllr[short] + frag_term[short] + ana_term[short] + new_sp_short
        scores_by_ds[ds] = total
        pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
        lib_arr = None if lib_col is None else df[lib_col].to_numpy(np.float64)
        ps, rrs = eval_pack_mrr(df, total, pop_mids, lib_arr=lib_arr)
        p_parts.append(ps)
        rr_parts.append(rrs)
    return pd.concat(p_parts), pd.concat(rr_parts), scores_by_ds


def score_wave_d_norefit(
    meta: pd.DataFrame,
    dfs: dict[str, pd.DataFrame],
    w_ship: dict[str, Any],
    *,
    ranker_col: str = "cos_ens4_mean",
    glacier_override: dict[str, np.ndarray] | None = None,
    formula_llr_override: dict[str, np.ndarray] | None = None,
    frag_col: str = "raw_frag_water",
    loss_col: str = "raw_loss",
    f_w: float | None = None,
    l_w: float | None = None,
    an_w: float | None = None,
    lib_col: str | None = "lib_noref_any",
) -> tuple[pd.Series, pd.Series, dict[str, np.ndarray]]:
    """Exact reproduction of Wave D-norefit (`0.476`: GLACIER v1 + FLARE v1/v2 blend + ICEBERG backfill, no combiner_v2)."""
    a_w = float(w_ship["a"])
    b_w = float(w_ship["b"])
    c_w = float(w_ship["c"])
    fw = float(w_ship["f"]) if f_w is None else float(f_w)
    lw = float(w_ship["l"]) if l_w is None else float(l_w)
    aw = float(w_ship["an"]) if an_w is None else float(an_w)

    p_parts, rr_parts = [], []
    scores_by_ds: dict[str, np.ndarray] = {}
    for ds in DEV_DATASETS:
        df = dfs[ds]
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        short = np.flatnonzero(df["in_shortlist"].to_numpy(bool))

        prior = df["prior"].to_numpy(np.float64)
        fllr = df["formula_llr"].to_numpy(np.float64) if (formula_llr_override is None or ds not in formula_llr_override) else formula_llr_override[ds]
        rk = df[ranker_col].to_numpy(np.float64)
        gl = df["glacier_v1_hybrid"].to_numpy(np.float64).copy() if (glacier_override is None or ds not in glacier_override) else glacier_override[ds].copy()
        ice = df["iceberg_hybrid"].to_numpy(np.float64)
        # ICEBERG backfill (scale=1.213)
        bf_mask = (~np.isfinite(gl[short])) & np.isfinite(ice[short])
        gl_sl = gl[short].copy()
        gl_sl[bf_mask] = 1.213 * ice[short][bf_mask]
        gl[short] = gl_sl

        # FLARE v1 + FLARE v2 blend into ranker cosines (w2=0.5, scale2=1.1695, flare_w=0.5, scale=1.4817, renorm=1.0916)
        raw_fl = blend_two_flare_scores(
            df["flare_v1"].to_numpy(np.float64)[short],
            df["flare_v2"].to_numpy(np.float64)[short],
            weight_v2=0.5, scale_v2=1.1695,
        )
        blended_rk, _ = blend_shortlist_cosines(
            rk, mol_arr, short, raw_fl, len(mols),
            weight=0.5, scale=1.4817, renorm=1.0916, preserve_shortlist_mean=True,
        )
        frag_term = fw * df[frag_col].to_numpy(np.float64) + lw * df[loss_col].to_numpy(np.float64)
        ana_term = aw * df["raw_ana"].to_numpy(np.float64)
        total = prior + a_w * fllr + b_w * np.nan_to_num(blended_rk, nan=0.0) + np.where(np.isfinite(gl), c_w * gl, 0.0) + frag_term + ana_term
        scores_by_ds[ds] = total
        pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
        lib_arr = None if lib_col is None else df[lib_col].to_numpy(np.float64)
        ps, rrs = eval_pack_mrr(df, total, pop_mids, lib_arr=lib_arr)
        p_parts.append(ps)
        rr_parts.append(rrs)
    return pd.concat(p_parts), pd.concat(rr_parts), scores_by_ds


# ---------------------------------------------------------------------------------------------------
# Fix 1: Standalone Fix 3 Formula Scoring (`window5_prior_ppm` + `timstof_ppm_offset=1.45`)
# ---------------------------------------------------------------------------------------------------

def _fix3_worker(task):
    mid, specs, uniq_fk, cons_corr = task
    tg = fspectra.Targets(fspectra.spectra_of_specs(specs))
    n_f = len(uniq_fk)
    out = np.full(n_f, np.nan, dtype=np.float64)
    if tg.n_spectra == 0 or n_f == 0:
        return mid, out
    cnts = frules.unpack_keys(uniq_fk).astype(np.int64)
    masses = cnts.astype(np.float64) @ frules.MASSES
    ppm = ((masses - cons_corr) / cons_corr * 1e6) if (np.isfinite(cons_corr) and cons_corr > 0) else np.zeros(n_f)
    cfg = fr_stage.MODE_PRESETS["window5_prior_ppm"]
    sc = fscore.formula_scores(cnts, tg, window=cfg["chance_window"], prior=cfg["density_prior"])[:, 2]
    pen = fr_stage.ppm_penalty(ppm, cfg["ppm_penalty_free"], cfg["ppm_penalty_slope"], cfg["ppm_penalty_cap"])
    out = sc - pen
    return mid, out


def compute_fix3_formula_llrs(dfs: dict[str, pd.DataFrame], cache_path: Path, processes: int = 16) -> dict[str, np.ndarray]:
    if cache_path.is_file():
        t = pq.read_table(cache_path).to_pandas()
        out = {}
        off = 0
        for ds in DEV_DATASETS:
            n = len(dfs[ds])
            out[ds] = t["fix3_formula_llr"].iloc[off : off + n].to_numpy(np.float64)
            off += n
        return out

    log("  Computing standalone Fix 3 (window5_prior_ppm + timstof_ppm_offset=1.45) formula_llr on all dev rows...")
    tasks = []
    map_info = []
    for ds in DEV_DATASETS:
        df = dfs[ds]
        mids = sorted(df["molecule_id"].unique().tolist())
        sp_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        specs = fr_stage.read_spectra(sp_p, mids)
        sp_df = pq.read_table(sp_p, columns=["molecule_id", "adduct", "precursor_mz", "instrument_type"], filters=[("molecule_id", "in", mids)]).to_pandas()
        cons_corr = {}
        for mid, g in sp_df.groupby("molecule_id", sort=False):
            nms = []
            for a, p_mz, ins in zip(g["adduct"].tolist(), g["precursor_mz"].to_numpy(float), g["instrument_type"].tolist()):
                na = norm_adduct(a)
                if na in ADDUCTS and np.isfinite(p_mz) and p_mz > 0:
                    is_ts = "timstof" in str(ins or "").lower()
                    mz_c = p_mz / (1.0 + 1.45e-6) if is_ts else p_mz
                    nms.append(fstage.neutral_mass(mz_c, na))
            if nms:
                cons_corr[mid] = float(np.median(nms))

        for mid, g in df.groupby("molecule_id", sort=False):
            ufk, inv = np.unique(g["formula_key"].to_numpy(np.uint64), return_inverse=True)
            tasks.append(((ds, mid), specs[mid], ufk, cons_corr.get(mid, np.nan)))
            map_info.append((ds, mid, g.index.to_numpy(np.int64), inv))

    res = {}
    with mp.get_context("spawn").Pool(processes) as pool:
        for k, arr in pool.imap_unordered(_fix3_worker, tasks, chunksize=8):
            res[k] = arr

    out: dict[str, np.ndarray] = {ds: dfs[ds]["formula_llr"].to_numpy(np.float64).copy() for ds in DEV_DATASETS}
    for ds, mid, idxs, inv in map_info:
        arr = res[(ds, mid)][inv]
        fin = np.isfinite(arr)
        out[ds][idxs[fin]] = arr[fin]

    all_df = pd.DataFrame({
        "dataset": np.concatenate([np.full(len(dfs[ds]), ds, dtype=object) for ds in DEV_DATASETS]),
        "fix3_formula_llr": np.concatenate([out[ds] for ds in DEV_DATASETS]),
    })
    pq.write_table(pa.Table.from_pandas(all_df, preserve_index=False), cache_path, compression="zstd")
    return out


# ---------------------------------------------------------------------------------------------------
# Fix 4: Shortlist Starvation Ablation + GLACIER Speedup Benchmark
# ---------------------------------------------------------------------------------------------------

def run_fix4_shortlist_and_speed(meta: pd.DataFrame, w_ship: dict[str, Any]) -> dict[str, Any]:
    log("=== Fix 4: Shortlist K=100 Starvation & GLACIER Speedup ===")
    aw_fe = contrastive.resolve_adduct_weights("formate_equal")
    obt_table = annotation_kind.default_table()
    # Evaluate on ALL NP dev folds 0-4 unseen molecules using exact full candidates.parquet + ens4_AB_ema
    configs = [
        ("K100_base", 100, False, False, 1.0, None),
        ("K150_base", 150, False, False, 1.0, None),
        ("K200_base", 200, False, False, 1.0, None),
        ("K250_base", 250, False, False, 1.0, None),
        ("K100_npflag1.0", 100, True, False, 1.0, None),
        ("K100_npflag0.5", 100, True, False, 0.5, None),
        ("K100_npflag+npobt", 100, True, True, 1.0, None),
        ("K100_npflag+npobt_0.5", 100, True, True, 0.5, None),
        ("K150_npflag+npobt", 150, True, True, 1.0, None),
        ("K200_npflag+npobt", 200, True, True, 1.0, None),
        ("K100_annQ50", 100, False, False, 1.0, 50),
        ("K150_annQ100", 150, False, False, 1.0, 100),
        ("K200_annQ100", 200, False, False, 1.0, 100),
    ]
    rec_rows = {c[0]: {"all": [], "ann": [], "pub": [], "sl_sizes": []} for c in configs}
    ds_break = {ds: {c[0]: [] for c in configs} for ds in NP_DATASETS}

    for ds in NP_DATASETS:
        sub_m = meta[(meta["dataset"] == ds) & (meta["fold"].astype(str) != "external_check")].copy()
        mids = sorted(sub_m["molecule_id"].tolist())
        # Answer keys from SETRANK_DEV_CACHE (or catalog)
        df_sr = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet", columns=["molecule_id", "key", "is_answer"]).to_pandas()
        ans_map = dict(zip(df_sr.loc[df_sr["is_answer"], "molecule_id"], df_sr.loc[df_sr["is_answer"], "key"]))
        pub_map = dict(zip(sub_m["molecule_id"], sub_m["pubchem_only"].astype(bool)))

        cands_dir = EVAL_RUNS_SIM67 / ds / "up_to_3_spectra" / "formula_to_isomer"
        # Read candidates + deduplicate exactly as stage.py does
        t = pq.read_table(cands_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS + ["np_score"] if "np_score" in pq.read_schema(cands_dir / "candidates.parquet").names else stage.CANDIDATE_COLUMNS)
        all_mols = sorted(pq.read_table(cands_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
        import pyarrow.compute as pc
        mol_all = pc.index_in(t.column("molecule_id"), value_set=pa.array(all_mols, pa.string())).to_numpy().astype(np.int64)
        keys_all = t.column("key").combine_chunks().cast(pa.string())
        ki_all = pc.dictionary_encode(keys_all).indices.to_numpy().astype(np.int64)
        _, first = np.unique(mol_all * (int(ki_all.max()) + 1) + ki_all, return_index=True)
        rows = np.sort(first)

        # Subset to our unseen dev folds 0-4 molecules
        want_codes = {i for i, m in enumerate(all_mols) if m in set(mids)}
        keep_mask = np.isin(mol_all[rows], list(want_codes))
        sel_rows = rows[keep_mask]
        mol_sub_old = mol_all[sel_rows]
        sub_mols_present = sorted({all_mols[i] for i in np.unique(mol_sub_old).tolist()})
        remap = {all_mols.index(m): i for i, m in enumerate(sub_mols_present)}
        mol_arr = np.array([remap[int(x)] for x in mol_sub_old], dtype=np.int64)
        n_mol = len(sub_mols_present)
        col = {c: t.column(c).to_numpy(zero_copy_only=False)[sel_rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys_sub = keys_all.take(pa.array(sel_rows))
        keys_np = keys_sub.to_numpy(zero_copy_only=False)

        # Exact ens4_AB_ema cosines on sel_rows
        c_a = cosine_cache.Cache(RV22_COSINES / "v2v2_A_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[sel_rows]
        c_b = cosine_cache.Cache(RV22_COSINES / "v2v2_B_best_ema" / ds).combine(aw_fe, pooling="weighted-mean")[sel_rows]
        c_s = cosine_cache.Cache(SIM67_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[sel_rows]
        c_f = cosine_cache.Cache(FINAL30B_COSINES / ds).combine(aw_fe, pooling="weighted-mean")[sel_rows]
        cos_ens4 = 0.25 * (c_a + c_b + c_s + c_f)
        cos_ens4, _, _ = scorers.fill_missing_cosines(cos_ens4, mol_arr, n_mol)

        ann = score.annotated(col)
        # NP_Score class-share (already before shortlist in shipped set!)
        np_vals, _ = structure_prior.resolve_np_scores(
            cands_dir / "candidates.parquet", sel_rows, keys=keys_sub, processes=8,
            smiles_loader=lambda idx: stage.smiles_of(cands_dir / "candidates.parquet", idx),
        )
        share = structure_prior.share_spread(mol_arr, ann, np_vals, float(w_ship["np_annotated"]), float(w_ship["np_pubchem_only"]))
        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, float(w_ship["npflag"]))
        ob = annotation_kind.obtainable(keys_sub, obt_table)
        flag_obt = annotation_kind.spread(ann, ob, float(w_ship["npobt"]))

        is_ans_row = np.array([keys_np[i] == ans_map.get(sub_mols_present[mol_arr[i]], None) for i in range(len(mol_arr))], dtype=bool)
        # Count molecules in sub_m (including ones missing from candidates -> 0)
        present_set = set(sub_mols_present)
        missing_mids = [m for m in mids if m not in present_set]

        for cname, k_cap, use_npf, use_npo, sc, ann_q in configs:
            sp_parts = [share]
            f_parts = []
            if use_npf:
                f_parts.append(flag_np)
            if use_npo:
                f_parts.append(flag_obt)
            if f_parts:
                f_sp = f_parts[0] if len(f_parts) == 1 else (f_parts[0] * f_parts[1])
                if sc < 1.0:
                    f_sp = f_sp ** sc
                sp_parts.append(f_sp)
            spread_tot = sp_parts[0] if len(sp_parts) == 1 else (sp_parts[0] * sp_parts[1])
            s1 = score.terms(
                ann, mol_arr, col["formula_llr"], col["pmid_count"], col["patent_count"],
                float(w_ship["a"]), float(w_ship["lambda"]), score.Q, n_mol,
                cosine=cos_ens4, b=float(w_ship["b"]), n_taxa=col["n_taxa"], spread=spread_tot,
            )["score"]
            sl_idx = shortlist.rows(
                mol_arr, s1, col["formula_rank"], k_cap,
                annotated=ann if ann_q is not None else None,
                annotated_quota=ann_q,
            )
            in_sl = np.zeros(len(mol_arr), dtype=bool)
            in_sl[sl_idx] = True
            sl_counts = np.bincount(mol_arr[sl_idx], minlength=n_mol)
            rec_rows[cname]["sl_sizes"].extend(sl_counts.tolist())
            ans_in_sl = np.bincount(mol_arr[in_sl & is_ans_row], minlength=n_mol) > 0
            for mi, mid in enumerate(sub_mols_present):
                hit = float(ans_in_sl[mi])
                rec_rows[cname]["all"].append(hit)
                ds_break[ds][cname].append(hit)
                if pub_map[mid]:
                    rec_rows[cname]["pub"].append(hit)
                else:
                    rec_rows[cname]["ann"].append(hit)
            for mid in missing_mids:
                rec_rows[cname]["all"].append(0.0)
                ds_break[ds][cname].append(0.0)
                if pub_map[mid]:
                    rec_rows[cname]["pub"].append(0.0)
                else:
                    rec_rows[cname]["ann"].append(0.0)

    shortlist_summary = {}
    base_all = np.array(rec_rows["K100_base"]["all"])
    base_ann = np.array(rec_rows["K100_base"]["ann"])
    base_pub = np.array(rec_rows["K100_base"]["pub"])
    for cname, *_ in configs:
        a = np.array(rec_rows[cname]["all"])
        an = np.array(rec_rows[cname]["ann"])
        pb = np.array(rec_rows[cname]["pub"])
        sz = np.array(rec_rows[cname]["sl_sizes"])
        shortlist_summary[cname] = {
            "np_recall": round(float(a.mean()), 4),
            "np_diff": round(float((a - base_all).mean()), 4),
            "np_rescued": int(((a > 0.5) & (base_all < 0.5)).sum()),
            "np_dropped": int(((a < 0.5) & (base_all > 0.5)).sum()),
            "ann_recall": round(float(an.mean()), 4),
            "ann_diff": round(float((an - base_ann).mean()), 4),
            "pub_recall": round(float(pb.mean()), 4),
            "pub_diff": round(float((pb - base_pub).mean()), 4),
            "mean_shortlist_size": round(float(sz.mean()), 1),
            "p95_shortlist_size": round(float(np.quantile(sz, 0.95)), 1),
            "enveda_recall": round(float(np.mean(ds_break["enveda_natural_products"][cname])), 4),
            "timsbench_recall": round(float(np.mean(ds_break["timsbench_plant_standards"][cname])), 4),
            "public_np_recall": round(float(np.mean(ds_break["public_natural_products"][cname])), 4),
        }
        log(f"  [Shortlist] {cname:22s}: NP_rec={shortlist_summary[cname]['np_recall']:.4f} ({shortlist_summary[cname]['np_diff']:+.4f}, +{shortlist_summary[cname]['np_rescued']}/-{shortlist_summary[cname]['np_dropped']}) "
            f"ann={shortlist_summary[cname]['ann_recall']:.4f}({shortlist_summary[cname]['ann_diff']:+.4f}) "
            f"pub={shortlist_summary[cname]['pub_recall']:.4f}({shortlist_summary[cname]['pub_diff']:+.4f}) mean_K={shortlist_summary[cname]['mean_shortlist_size']:.1f}")

    # GLACIER Speedup & FP32 parity benchmark on size-sorted realistic NPs from Enveda!
    import torch
    from pipeline.glacier import timstof, merge_rows, strongest
    from rdkit import Chem
    env_c = pq.read_table(DEV_CANDS, filters=[("dataset", "=", "enveda_natural_products")], columns=["smiles"]).column("smiles").to_pylist()
    uniq_s = []
    seen_s = set()
    for s in env_c:
        c = timstof.simulable_smiles(s, "[M+H]+")
        if c and c not in seen_s:
            na = Chem.MolFromSmiles(c).GetNumAtoms()
            if 22 <= na <= 38:
                seen_s.add(c)
                uniq_s.append((na, c))
        if len(uniq_s) >= 16:
            break
    uniq_s.sort()
    bench_smis = [c for _, c in uniq_s]
    energies = [20.0, 40.0, 60.0]
    glacier_bench = {}
    for label, ckpt, adduct in [("pos_v2", CKPT_G2_POS, "[M+H]+"), ("neg_v2", CKPT_G2_NEG, "[M-H]-")]:
        model = timstof.load_checkpoint(ckpt, threads=4, device="cpu")
        ii = model.inten_instruments
        feats = [timstof.features_of(s) for s in bench_smis]
        rep_f = [f for f in feats for _ in energies]
        rep_e = [e for _ in feats for e in energies]
        rep_a = [adduct] * len(rep_f)
        rep_i = ["timsTOF"] * len(rep_f)
        mol_idx = [i for i in range(len(feats)) for _ in energies]

        def _eval_b(b, fast: bool = False):
            with torch.inference_mode():
                pred = model.forward(
                    b["graphormer"], b["num_atoms"], b["adducts"], b["collision_engs"],
                    root_form_vecs=b["root_form_vecs"], masses=b["masses"],
                    adduct_mass_shifts=b["adduct_mass_shifts"], atom_form_vecs=b["atom_form_vecs"],
                    adj_matrices=b["adj_matrices"], atom_hs=b["atom_hs"], total_hs=b["total_hs"],
                    instruments=b["instruments"], inten_instruments=b.get("inten_instruments"),
                    is_timstof=b.get("is_timstof"), unique_graphormer=b.get("unique_graphormer"),
                    mol_idx=b.get("mol_idx"), fast_inference=fast,
                )
                res = model._assemble_spec_frag(pred, b["adduct_mass_shifts"])
            upper, nbins = float(model.upper_limit), int(model.num_bins)
            return [strongest(*merge_rows(res["spec"][j].numpy()[:, 0], res["spec"][j].numpy()[:, 1], upper, nbins))
                    for j in range(len(b["collision_engs"]))]

        # Warmup
        _ = _eval_b(timstof.prepare(rep_f[:1], rep_e[:1], rep_a[:1], rep_i[:1], inten_instruments=ii), fast=False)
        # Single-job sequential (old CPU path: batch_size=1, unmodified legacy ops)
        t0 = time.perf_counter()
        out_single = [_eval_b(timstof.prepare([f], [e], [a], [ins], inten_instruments=ii), fast=False)[0]
                      for f, e, a, ins in zip(rep_f, rep_e, rep_a, rep_i)]
        t_single = time.perf_counter() - t0
        # Full batch (B=48, non-dedup, unmodified legacy ops)
        t0 = time.perf_counter()
        out_full = _eval_b(timstof.prepare(rep_f, rep_e, rep_a, rep_i, inten_instruments=ii), fast=False)
        t_full = time.perf_counter() - t0
        # Dedup batch + fast_inference (U=16, B=48, prepare_dedup + fast ops)
        t0 = time.perf_counter()
        out_dedup = _eval_b(timstof.prepare_dedup(feats, mol_idx, rep_e, rep_a, rep_i, inten_instruments=ii), fast=True)
        t_dedup = time.perf_counter() - t0

        def _max_spec_diff(a_list, b_list):
            md = 0.0
            for p1, p2 in zip(a_list, b_list):
                d1 = {round(float(m), 4): float(v) for m, v in zip(p1[0], p1[1])}
                d2 = {round(float(m), 4): float(v) for m, v in zip(p2[0], p2[1])}
                md = max(md, max((abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2)), default=0.0))
            return md

        glacier_bench[label] = {
            "n_smiles": len(bench_smis),
            "n_jobs": len(rep_f),
            "t_single_s": round(t_single, 3),
            "t_full_batch_s": round(t_full, 3),
            "t_dedup_batch_s": round(t_dedup, 3),
            "speedup_vs_single": round(t_single / t_dedup, 2),
            "speedup_dedup_vs_full": round(t_full / t_dedup, 2),
            "max_abs_diff_single_vs_dedup": float(f"{_max_spec_diff(out_single, out_dedup):.3e}"),
            "max_abs_diff_full_vs_dedup": float(f"{_max_spec_diff(out_full, out_dedup):.3e}"),
        }
        log(f"  [GLACIER {label}] U={len(bench_smis)}, B={len(rep_f)}: single={t_single:.3f}s full={t_full:.3f}s -> dedup={t_dedup:.3f}s "
            f"({t_single/t_dedup:.2f}x vs single, {t_full/t_dedup:.2f}x vs full, "
            f"max_diff_full_vs_dedup={glacier_bench[label]['max_abs_diff_full_vs_dedup']:.2e})")
        del model

    return {"shortlist_recall": shortlist_summary, "glacier_benchmark": glacier_bench}


# ---------------------------------------------------------------------------------------------------
# Fix 5: e180 Library Contamination Policy (`off` vs `exclude` vs `high_gate`) on noref AND twins
# ---------------------------------------------------------------------------------------------------

def run_fix5_e180_policy(meta: pd.DataFrame, dfs: dict[str, pd.DataFrame], wave_d_scores: dict[str, np.ndarray]) -> dict[str, Any]:
    log("=== Fix 5: e180 Library Policy (off vs exclude vs high_gate) on noref & twins ===")
    ref = Reference(INPUTS / "isomer_rank" / "reference")
    excl_keys = score.load_excluded_keys(E180_KEYS_PATH)

    policies = [
        ("off", "off", 0.70, 2),
        ("exclude", "exclude", 0.70, 2),
        ("high_gate_0.85_mm3", "high_gate", 0.85, 3),
        ("high_gate_0.90_mm4", "high_gate", 0.90, 4),
        ("high_gate_0.95_mm4", "high_gate", 0.95, 4),
    ]
    out_all: dict[str, Any] = {}
    for hide_kind in ("noref", "twins"):
        p_by_pol: dict[str, list[pd.Series]] = {p[0]: [] for p in policies}
        rr_by_pol: dict[str, list[pd.Series]] = {p[0]: [] for p in policies}
        promo_stats: dict[str, dict[str, int]] = {p[0]: {"e180_true_promo": 0, "e180_false_promo": 0, "real_promo": 0} for p in policies}

        for ds in DEV_DATASETS:
            df = dfs[ds]
            mols = sorted(df["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
            keys_pa = pa.array(df["key"].astype(str).tolist(), type=pa.string())
            key_index_base = ref.key_index(keys_pa)
            e180_mask = score.mask_excluded_keys(keys_pa, excl_keys)
            is_ans = df["is_answer"].to_numpy(bool)

            spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / f"hide_{hide_kind}.parquet"
            spec = stage.read_spectra(spec_p, mols)
            hidden, _ = stage.read_hide(hide_p, mols, ref)

            # Compute library matches for min_matched=2, 3, 4 on e180 keys once
            lib_mm2, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index_base, spec, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, min_matched_peaks=2,
            )
            lib_mm3, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index_base, spec, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, min_matched_peaks=2,
                per_candidate_min_matched=np.where(e180_mask, 3, 2).astype(np.int64),
            )
            lib_mm4, _, _, _ = stage.library_matches(
                ref, mol_arr, key_index_base, spec, hidden, log=lambda *a: None,
                metric="entropy", cross_adduct=True, min_matched_peaks=2,
                per_candidate_min_matched=np.where(e180_mask, 4, 2).astype(np.int64),
            )
            lib_excl = np.where(e180_mask, np.nan, lib_mm2)
            pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
            sc_ds = wave_d_scores[ds]

            for pname, pmode, hg_cut, hg_mm in policies:
                if pmode == "off":
                    lib_v = lib_mm2
                    cut_v: float | np.ndarray = 0.70
                elif pmode == "exclude":
                    lib_v = lib_excl
                    cut_v = 0.70
                else:
                    lib_v = lib_mm3 if hg_mm == 3 else lib_mm4
                    cut_v = np.where(e180_mask, hg_cut, 0.70)

                prom = np.isfinite(lib_v) & (lib_v >= cut_v)
                promo_stats[pname]["e180_true_promo"] += int((prom & e180_mask & is_ans).sum())
                promo_stats[pname]["e180_false_promo"] += int((prom & e180_mask & (~is_ans)).sum())
                promo_stats[pname]["real_promo"] += int((prom & (~e180_mask)).sum())

                ps, rrs = eval_pack_mrr(df, sc_ds, pop_mids, lib_arr=lib_v, cutoff=cut_v)
                p_by_pol[pname].append(ps)
                rr_by_pol[pname].append(rrs)

        p_base = pd.concat(p_by_pol["off"])
        rr_base = pd.concat(rr_by_pol["off"])
        res_hk = {}
        for pname, *_ in policies:
            p_v = pd.concat(p_by_pol[pname])
            rr_v = pd.concat(rr_by_pol[pname])
            sl = summarize_slices(meta, p_base, rr_base, p_v, rr_v)
            sl["promo_counts"] = promo_stats[pname]
            res_hk[pname] = sl
            log(f"  [e180 {hide_kind:5s}] {pname:20s}: "
                f"NP={sl['np_folds_0_4']['variant']:.4f}({sl['np_folds_0_4']['diff']:+.4f}) "
                f"Env={sl['enveda_0_4']['variant']:.4f}({sl['enveda_0_4']['diff']:+.4f}) "
                f"PubNP={sl['public_np_0_4']['variant']:.4f}({sl['public_np_0_4']['diff']:+.4f}) "
                f"GNPS={sl['gnps_stress_0_4']['variant']:.4f}({sl['gnps_stress_0_4']['diff']:+.4f}) "
                f"e180_promo=(T={promo_stats[pname]['e180_true_promo']},F={promo_stats[pname]['e180_false_promo']})")
        out_all[hide_kind] = res_hk
    return out_all


# ---------------------------------------------------------------------------------------------------
# Fix 6: Negative Null-CE (`35ev` vs `merge204060`) & `ION_LOSS` Clipping Modes
# ---------------------------------------------------------------------------------------------------

def run_fix6_glacier_fixes(
    meta: pd.DataFrame,
    dfs: dict[str, pd.DataFrame],
    cv2_cfg: dict[str, Any],
    w_ship: dict[str, Any],
    p_base: pd.Series,
    rr_base: pd.Series,
) -> dict[str, Any]:
    log("=== Fix 6: GLACIER Negative Null-CE & ION_LOSS Clipping Ablations ===")
    pos_sha = file_sha256(CKPT_G2_POS)
    neg_sha = file_sha256(CKPT_G2_NEG)
    out: dict[str, Any] = {}

    # Part 6A: ION_LOSS modes (legacy vs keep_formate_mh vs precursor_only) — 0 simulation needed!
    ion_modes = ("keep_formate_mh", "precursor_only")
    out["ion_loss_modes"] = {}
    for imode in ion_modes:
        gl_ov = {}
        for ds in DEV_DATASETS:
            df = dfs[ds]
            mols = sorted(df["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
            in_sl = df["in_shortlist"].to_numpy(bool)
            smis = df["smiles"].astype(str).to_numpy()
            spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
            null_pol = "35ev" if ds == "gnps_timstof_stress" else "merge204060"
            em = False if ds == "gnps_timstof_stress" else True

            q_routed, _ = simulated.query_spectra_routed(
                spec_p, mols, null_policy=null_pol, merge_mode="bpi",
                energy_match=em, neg_mode="adduct_energy", neg_instrument="timsTOF", pos_mode="mh",
                ion_loss_mode=imode,
            )
            # Only recompute molecules that actually have an ION_LOSS adduct!
            sp_df = pq.read_table(spec_p, columns=["molecule_id", "adduct"]).to_pandas()
            sp_df["na"] = sp_df["adduct"].map(norm_adduct)
            aff_mols = set(sp_df.loc[sp_df["na"].isin(simulated.ION_LOSS), "molecule_id"].tolist())
            aff_codes = {mp[m] for m in aff_mols if m in mp and mp[m] in q_routed}
            g_arr = df["glacier_v2_hybrid"].to_numpy(np.float64).copy()
            if aff_codes:
                sel = np.flatnonzero(in_sl & np.isin(mol_arr, list(aff_codes)))
                sl_mol = mol_arr[sel]
                sl_smis = smis[sel]
                pos_need_e: dict[float, set[str]] = {}
                neg_need_k: dict[tuple[str, float, str], set[str]] = {}
                for mc, sv in zip(sl_mol.tolist(), sl_smis.tolist()):
                    for ent in q_routed.get(mc, ()):
                        if ent[4] == "N":
                            for ev, _ in ent[5]:
                                neg_need_k.setdefault((ent[6], float(ev), ent[7]), set()).add(sv)
                        else:
                            for ev, _ in ent[5]:
                                pos_need_e.setdefault(float(ev), set()).add(sv)
                pos_sims = {
                    ev: simulated.store_lookup([GLACIER_V2_DEV_POS_STORE], need, glacier_sha256=pos_sha, log=lambda *a: None,
                                               adduct="[M+H]+", energy=ev, instrument="timsTOF")
                    for ev, need in sorted(pos_need_e.items())
                }
                neg_sims = {
                    k: simulated.store_lookup([GLACIER_V2_DEV_NEG_STORE], need, glacier_sha256=neg_sha, log=lambda *a: None,
                                              adduct=k[0], energy=k[1], instrument=k[2])
                    for k, need in sorted(neg_need_k.items())
                }
                g_arr[sel] = simulated.routed_cosines(
                    sl_mol, sl_smis, q_routed, pos_sims, {},
                    neg_sims_by_key=neg_sims, metric="hybrid", entropy_weight=0.5, processes=8,
                )
            gl_ov[ds] = g_arr

        p_v, rr_v, _ = score_wave_d(meta, dfs, cv2_cfg, w_ship, glacier_override=gl_ov)
        sl = summarize_slices(meta, p_base, rr_base, p_v, rr_v)
        # Also specifically slice affected formate/Cl/NH4 molecules in dev folds 0-4!
        sp_all = pq.read_table(DEV_SPECTRA, columns=["molecule_id", "adduct"]).to_pandas()
        sp_all["na"] = sp_all["adduct"].map(norm_adduct)
        is_dev04 = meta["fold"].astype(str) != "external_check"
        for ad_label, ad_set in [("formate_only", {"[M+CH2O2-H]-"}), ("cl_only", {"[M+Cl]-"}), ("nh4_only", {"[M+NH4]+"}), ("all_ion_loss", set(simulated.ION_LOSS))]:
            m_hit = set(sp_all.loc[sp_all["na"].isin(ad_set), "molecule_id"].tolist())
            sub_mids = meta.loc[is_dev04 & meta["molecule_id"].isin(m_hit), "molecule_id"].tolist()
            sl[ad_label] = paired_boot(
                rr_base.reindex(sub_mids).to_numpy(float),
                rr_v.reindex(sub_mids).to_numpy(float),
                p_base.reindex(sub_mids).to_numpy(float),
                p_v.reindex(sub_mids).to_numpy(float),
            )
        out["ion_loss_modes"][imode] = sl
        log(f"  [ION_LOSS {imode:16s}] NP={sl['np_folds_0_4']['variant']:.4f}({sl['np_folds_0_4']['diff']:+.4f}) "
            f"formate(n={sl['formate_only']['n']})={sl['formate_only']['variant']:.4f}({sl['formate_only']['diff']:+.4f}) "
            f"all_ion_loss(n={sl['all_ion_loss']['n']})={sl['all_ion_loss']['variant']:.4f}({sl['all_ion_loss']['diff']:+.4f})")

    # Part 6B: Negative null-CE (`35ev` vs `merge204060`) on affected NP dev folds 0-4 molecules
    # Check how many SMILES are missing from GLACIER_V2_DEV_NEG_STORE at 20/40/60 eV for negative null-CE molecules!
    neg_null_cache = WORK_DIR / "neg_null_sim_cache"
    gl_ov_nn = {}
    affected_nn_mids: list[str] = []
    missing_jobs: dict[tuple[str, float, str], set[str]] = {}
    per_ds_nn = {}
    for ds in NP_DATASETS:
        df = dfs[ds]
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        in_sl = df["in_shortlist"].to_numpy(bool)
        smis = df["smiles"].astype(str).to_numpy()
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sp_df = pq.read_table(spec_p, columns=["molecule_id", "adduct", "collision_energy_ev"]).to_pandas()
        sp_df["na"] = sp_df["adduct"].map(norm_adduct)
        neg_adducts = {k for k, v in ADDUCTS.items() if v[0] < 0}
        is_neg_null = sp_df["na"].isin(neg_adducts) & sp_df["collision_energy_ev"].isna()
        nn_mids = sorted(set(sp_df.loc[is_neg_null, "molecule_id"].tolist()) & set(mols))
        affected_nn_mids.extend(nn_mids)
        if not nn_mids:
            gl_ov_nn[ds] = df["glacier_v2_hybrid"].to_numpy(np.float64).copy()
            continue
        q_routed, _ = simulated.query_spectra_routed(
            spec_p, mols, null_policy="merge204060", merge_mode="bpi",
            energy_match=True, neg_mode="adduct_energy", neg_instrument="timsTOF", pos_mode="mh",
            neg_null_policy="merge204060",
        )
        aff_codes = {mp[m] for m in nn_mids if mp[m] in q_routed}
        sel = np.flatnonzero(in_sl & np.isin(mol_arr, list(aff_codes)))
        per_ds_nn[ds] = (mol_arr, smis, q_routed, sel)
        for mc, sv in zip(mol_arr[sel].tolist(), smis[sel].tolist()):
            for ent in q_routed.get(mc, ()):
                if ent[4] == "N":
                    for ev, _ in ent[5]:
                        missing_jobs.setdefault((ent[6], float(ev), ent[7]), set()).add(sv)

    # Lookup existing + simulate any missing at 20/40/60 eV on CPU
    neg_sims_nn: dict[tuple[str, float, str], dict] = {}
    to_sim: dict[tuple[str, float, str], list[str]] = {}
    for k, need in sorted(missing_jobs.items()):
        read_dirs = [GLACIER_V2_DEV_NEG_STORE]
        c_sub = neg_null_cache / f"{k[0]}_{int(k[1])}"
        if c_sub.is_dir():
            read_dirs = [c_sub] + read_dirs
        got = simulated.store_lookup(read_dirs, need, glacier_sha256=neg_sha, log=lambda *a: None,
                                     adduct=k[0], energy=k[1], instrument=k[2])
        neg_sims_nn[k] = got
        miss = sorted(need - set(got))
        if miss:
            to_sim[k] = miss
    tot_miss = sum(len(v) for v in to_sim.values())
    log(f"  [Neg null-CE] affected_mols={len(affected_nn_mids)}, missing_sim_jobs={tot_miss:,}")
    if tot_miss > 0 and tot_miss <= 12000:
        wc_map = {k: simulated.usable_cache(neg_null_cache / f"{k[0]}_{int(k[1])}", log) for k in to_sim}
        made, _ = simulated.simulate_missing_multi(
            to_sim, CKPT_G2_NEG, neg_sha, processes=4, threads=4, log=log, caches=wc_map,
        )
        for k, d in made.items():
            neg_sims_nn[k].update(d)
    elif tot_miss > 12000:
        # Subsample up to 40 affected molecules deterministically if huge so CPU runtime stays < 2 min
        log(f"  [Neg null-CE] {tot_miss:,} jobs exceeds fast CPU cap; restricting to first 40 affected molecules for exact paired check...")
        keep_nn = set(affected_nn_mids[:40])
        affected_nn_mids = sorted(keep_nn)
        to_sim_small: dict[tuple[str, float, str], list[str]] = {}
        for ds in list(per_ds_nn):
            df = dfs[ds]
            mols = sorted(df["molecule_id"].unique().tolist())
            mp = {m: i for i, m in enumerate(mols)}
            mol_arr, smis, q_routed, _ = per_ds_nn[ds]
            aff_codes = {mp[m] for m in affected_nn_mids if m in mp and mp[m] in q_routed}
            sel = np.flatnonzero(df["in_shortlist"].to_numpy(bool) & np.isin(mol_arr, list(aff_codes)))
            per_ds_nn[ds] = (mol_arr, smis, q_routed, sel)
            for mc, sv in zip(mol_arr[sel].tolist(), smis[sel].tolist()):
                for ent in q_routed.get(mc, ()):
                    if ent[4] == "N":
                        for ev, _ in ent[5]:
                            k = (ent[6], float(ev), ent[7])
                            if sv not in neg_sims_nn.get(k, {}):
                                to_sim_small.setdefault(k, []).append(sv)
        to_sim_small = {k: sorted(set(v)) for k, v in to_sim_small.items() if v}
        wc_map = {k: simulated.usable_cache(neg_null_cache / f"{k[0]}_{int(k[1])}", log) for k in to_sim_small}
        made, _ = simulated.simulate_missing_multi(
            to_sim_small, CKPT_G2_NEG, neg_sha, processes=4, threads=4, log=log, caches=wc_map,
        )
        for k, d in made.items():
            neg_sims_nn.setdefault(k, {}).update(d)

    for ds in DEV_DATASETS:
        g_arr = dfs[ds]["glacier_v2_hybrid"].to_numpy(np.float64).copy()
        if ds in per_ds_nn:
            mol_arr, smis, q_routed, sel = per_ds_nn[ds]
            if len(sel):
                pos_need_e: dict[float, set[str]] = {}
                for mc, sv in zip(mol_arr[sel].tolist(), smis[sel].tolist()):
                    for ent in q_routed.get(mc, ()):
                        if ent[4] != "N":
                            for ev, _ in ent[5]:
                                pos_need_e.setdefault(float(ev), set()).add(sv)
                pos_sims = {
                    ev: simulated.store_lookup([GLACIER_V2_DEV_POS_STORE], need, glacier_sha256=pos_sha, log=lambda *a: None,
                                               adduct="[M+H]+", energy=ev, instrument="timsTOF")
                    for ev, need in sorted(pos_need_e.items())
                }
                g_arr[sel] = simulated.routed_cosines(
                    mol_arr[sel], smis[sel], q_routed, pos_sims, {},
                    neg_sims_by_key=neg_sims_nn, metric="hybrid", entropy_weight=0.5, processes=8,
                )
        gl_ov_nn[ds] = g_arr

    p_nn, rr_nn, _ = score_wave_d(meta, dfs, cv2_cfg, w_ship, glacier_override=gl_ov_nn)
    sl_nn = summarize_slices(meta, p_base, rr_base, p_nn, rr_nn)
    is_dev04 = meta["fold"].astype(str) != "external_check"
    nn_dev04_mids = meta.loc[is_dev04 & meta["molecule_id"].isin(set(affected_nn_mids)), "molecule_id"].tolist()
    sl_nn["neg_null_ce_affected"] = paired_boot(
        rr_base.reindex(nn_dev04_mids).to_numpy(float),
        rr_nn.reindex(nn_dev04_mids).to_numpy(float),
        p_base.reindex(nn_dev04_mids).to_numpy(float),
        p_nn.reindex(nn_dev04_mids).to_numpy(float),
    )
    out["neg_null_energy_merge204060"] = sl_nn
    log(f"  [Neg null-CE merge204060] affected(n={sl_nn['neg_null_ce_affected']['n']})="
        f"{sl_nn['neg_null_ce_affected']['variant']:.4f}({sl_nn['neg_null_ce_affected']['diff']:+.4f} "
        f"[{sl_nn['neg_null_ce_affected']['ci95'][0]:+.4f},{sl_nn['neg_null_ce_affected']['ci95'][1]:+.4f}]) "
        f"NP_pooled={sl_nn['np_folds_0_4']['variant']:.4f}({sl_nn['np_folds_0_4']['diff']:+.4f})")
    return out


# ---------------------------------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    meta, dfs = load_all_dev()
    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    w_ship = combiner.resolve(ENS4_SET)

    results: dict[str, Any] = {"strict_casmi_lock": True, "datasets": list(DEV_DATASETS)}

    # Baselines: wave-d (0.476) & wave-d-norefit (0.476)
    log("=== Baselines: wave-d & wave-d-norefit on dev folds 0-4 (S5 noref) ===")
    p_wd, rr_wd, sc_wd = score_wave_d(meta, dfs, cv2_cfg, w_ship)
    p_nr, rr_nr, sc_nr = score_wave_d_norefit(meta, dfs, w_ship)
    results["baselines"] = {
        "wave_d": summarize_slices(meta, p_wd, rr_wd, p_wd, rr_wd),
        "wave_d_norefit_vs_wave_d": summarize_slices(meta, p_wd, rr_wd, p_nr, rr_nr),
    }
    log(fmt_line("wave-d (0.476 base)", results["baselines"]["wave_d"]))
    log(fmt_line("wave-d-norefit vs wave-d", results["baselines"]["wave_d_norefit_vs_wave_d"]))

    # Fix 1: Standalone Fix 3 Formula Fixes (NO Fix 1 continuous library!)
    log("=== Fix 1: Standalone Fix 3 Formula Fixes (window5_prior_ppm + timstof_ppm_offset=1.45) ===")
    fix3_llrs = compute_fix3_formula_llrs(dfs, WORK_DIR / "fix3_formula_llr_dev.parquet", processes=16)
    p_f1_wd, rr_f1_wd, _ = score_wave_d(meta, dfs, cv2_cfg, w_ship, formula_llr_override=fix3_llrs)
    p_f1_nr, rr_f1_nr, _ = score_wave_d_norefit(meta, dfs, w_ship, formula_llr_override=fix3_llrs)
    results["fix1_standalone_formula"] = {
        "on_wave_d": summarize_slices(meta, p_wd, rr_wd, p_f1_wd, rr_f1_wd),
        "on_wave_d_norefit": summarize_slices(meta, p_nr, rr_nr, p_f1_nr, rr_f1_nr),
    }
    log(fmt_line("Fix 1 (Fix3 formula) on wave-d", results["fix1_standalone_formula"]["on_wave_d"]))
    log(fmt_line("Fix 1 (Fix3 formula) on norefit", results["fix1_standalone_formula"]["on_wave_d_norefit"]))

    # Fix 2: Negative Neutral-Loss Weight (l >= 0) & Opt-In fragments.py v2
    log("=== Fix 2: Neutral-Loss Floor (l >= 0) & fragments.py --fragment-rules-v2 ===")
    p_2a_wd, rr_2a_wd, _ = score_wave_d(meta, dfs, cv2_cfg, w_ship, l_w=0.0)
    p_2a_nr, rr_2a_nr, _ = score_wave_d_norefit(meta, dfs, w_ship, l_w=0.0)
    p_2c_wd, rr_2c_wd, _ = score_wave_d(meta, dfs, cv2_cfg, w_ship, frag_col="raw_frag_v2", loss_col="raw_loss_v2")
    p_2d_wd, rr_2d_wd, _ = score_wave_d(meta, dfs, cv2_cfg, w_ship, frag_col="raw_frag_v2", loss_col="raw_loss_v2", l_w=0.0)
    p_2d_nr, rr_2d_nr, _ = score_wave_d_norefit(meta, dfs, w_ship, frag_col="raw_frag_v2", loss_col="raw_loss_v2", l_w=0.0)

    # Also test bounded 5-fold OOF refit of (f, l, an >= 0) on unseen NP folds 0-4 via ir_fit.fit_evidence(..., non_negative=True)!
    np_dev04_meta = meta[meta["dataset"].isin(NP_DATASETS) & (meta["fold"].astype(str) != "external_check")].copy()
    oof_f, oof_l, oof_an = {}, {}, {}
    fold_fits = {}
    for use_v2, tag in [(False, "v1_bounded_refit"), (True, "v2_bounded_refit")]:
        f_col = "raw_frag_v2" if use_v2 else "raw_frag_water"
        l_col = "raw_loss_v2" if use_v2 else "raw_loss"
        # Build flat candidates for NP dev folds 0-4
        rows_list = []
        for ds in NP_DATASETS:
            df = dfs[ds]
            sub_mids = set(np_dev04_meta.loc[np_dev04_meta["dataset"] == ds, "molecule_id"].tolist())
            sub_mask = df["molecule_id"].isin(sub_mids).to_numpy() & df["in_shortlist"].to_numpy(bool)
            sub = df.loc[sub_mask].copy()
            # Base score = wave-d WITHOUT frag/loss/ana
            sc_no_fla = sc_wd[ds][sub_mask] - (
                float(w_ship["f"]) * sub["raw_frag_water"].to_numpy(float)
                + float(w_ship["l"]) * sub["raw_loss"].to_numpy(float)
                + float(w_ship["an"]) * sub["raw_ana"].to_numpy(float)
            )
            sub["base_no_fla"] = sc_no_fla
            rows_list.append(sub[["molecule_id", "is_answer", "base_no_fla", f_col, l_col, "raw_ana"]])
        all_np = pd.concat(rows_list, ignore_index=True)
        fold_map = dict(zip(np_dev04_meta["molecule_id"], np_dev04_meta["fold"].astype(int)))
        all_np["fold"] = all_np["molecule_id"].map(fold_map)

        fitted_by_fold = {}
        for hold_fold in range(5):
            tr = all_np[all_np["fold"] != hold_fold].reset_index(drop=True)
            # Keep only molecules with an answer in shortlist, sorted by molecule_id
            has_ans_mids = set(tr.loc[tr["is_answer"], "molecule_id"].tolist())
            tr = tr[tr["molecule_id"].isin(has_ans_mids)].sort_values("molecule_id", kind="stable").reset_index(drop=True)
            tr_mols = tr["molecule_id"].to_numpy()
            seg = np.flatnonzero(np.r_[True, tr_mols[1:] != tr_mols[:-1]])
            lens = np.diff(np.r_[seg, len(tr)])
            ans_rows = np.flatnonzero(tr["is_answer"].to_numpy(bool))
            assert len(ans_rows) == len(seg), "expected 1 answer per molecule"
            wt = np.full(len(seg), 1.0 / len(seg), dtype=np.float64)
            X_ev = np.column_stack([tr[f_col].to_numpy(np.float64), tr[l_col].to_numpy(np.float64), tr["raw_ana"].to_numpy(np.float64)])
            r_opt = ir_fit.Candidates.maximise(X_ev, tr["base_no_fla"].to_numpy(np.float64), ans_rows, seg, lens, wt, bounds=[(0.0, None)] * 3)
            fitted_by_fold[hold_fold] = {k: round(float(v), 4) for k, v in zip(("f", "l", "an"), r_opt.x)}
        fold_fits[tag] = fitted_by_fold
        # Evaluate OOF on NP folds 0-4
        mean_w = {k: float(np.mean([fitted_by_fold[f][k] for f in range(5)])) for k in ("f", "l", "an")}
        log(f"  [Bounded non-neg refit {tag}] mean 5-fold weights: {mean_w}")
        fold_fits[f"{tag}_mean"] = {k: round(v, 4) for k, v in mean_w.items()}

    results["fix2_loss_and_frag_v2"] = {
        "loss_floor_0_on_wave_d": summarize_slices(meta, p_wd, rr_wd, p_2a_wd, rr_2a_wd),
        "loss_floor_0_on_norefit": summarize_slices(meta, p_nr, rr_nr, p_2a_nr, rr_2a_nr),
        "frag_v2_shipped_l_on_wave_d": summarize_slices(meta, p_wd, rr_wd, p_2c_wd, rr_2c_wd),
        "frag_v2_plus_l0_on_wave_d": summarize_slices(meta, p_wd, rr_wd, p_2d_wd, rr_2d_wd),
        "frag_v2_plus_l0_on_norefit": summarize_slices(meta, p_nr, rr_nr, p_2d_nr, rr_2d_nr),
        "bounded_nonneg_5fold_fits": fold_fits,
    }
    log(fmt_line("Fix 2a (l>=0) on wave-d", results["fix2_loss_and_frag_v2"]["loss_floor_0_on_wave_d"]))
    log(fmt_line("Fix 2a (l>=0) on norefit", results["fix2_loss_and_frag_v2"]["loss_floor_0_on_norefit"]))
    log(fmt_line("Fix 2c (frag_v2, old l) wave-d", results["fix2_loss_and_frag_v2"]["frag_v2_shipped_l_on_wave_d"]))
    log(fmt_line("Fix 2d (frag_v2 + l>=0) wave-d", results["fix2_loss_and_frag_v2"]["frag_v2_plus_l0_on_wave_d"]))

    # Fix 3: --ranker-combine zscore_mean (0% shrinkage)
    log("=== Fix 3: --ranker-combine zscore_mean (fixing ens4_AB_ema 3x B_ema std skew) ===")
    p_3_wd, rr_3_wd, _ = score_wave_d(meta, dfs, cv2_cfg, w_ship, ranker_col="cos_ens4_zscore_mean")
    p_3_nr, rr_3_nr, _ = score_wave_d_norefit(meta, dfs, w_ship, ranker_col="cos_ens4_zscore_mean")
    # Also ranker-only (prior + a*fllr + b*cos) comparison
    p_rk_m, rr_rk_m, p_rk_z, rr_rk_z = [], [], [], []
    for ds in DEV_DATASETS:
        df = dfs[ds]
        pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
        s_m = df["prior"].to_numpy(float) + float(w_ship["a"]) * df["formula_llr"].to_numpy(float) + float(w_ship["b"]) * df["cos_ens4_mean"].to_numpy(float)
        s_z = df["prior"].to_numpy(float) + float(w_ship["a"]) * df["formula_llr"].to_numpy(float) + float(w_ship["b"]) * df["cos_ens4_zscore_mean"].to_numpy(float)
        pm_, rrm_ = eval_pack_mrr(df, s_m, pop_mids, lib_arr=None)
        pz_, rrz_ = eval_pack_mrr(df, s_z, pop_mids, lib_arr=None)
        p_rk_m.append(pm_); rr_rk_m.append(rrm_); p_rk_z.append(pz_); rr_rk_z.append(rrz_)
    results["fix3_zscore_mean"] = {
        "ranker_only_nolib": summarize_slices(meta, pd.concat(p_rk_m), pd.concat(rr_rk_m), pd.concat(p_rk_z), pd.concat(rr_rk_z)),
        "on_wave_d": summarize_slices(meta, p_wd, rr_wd, p_3_wd, rr_3_wd),
        "on_wave_d_norefit": summarize_slices(meta, p_nr, rr_nr, p_3_nr, rr_3_nr),
    }
    log(fmt_line("Fix 3 (zscore_mean) ranker-only", results["fix3_zscore_mean"]["ranker_only_nolib"]))
    log(fmt_line("Fix 3 (zscore_mean) on wave-d", results["fix3_zscore_mean"]["on_wave_d"]))
    log(fmt_line("Fix 3 (zscore_mean) on norefit", results["fix3_zscore_mean"]["on_wave_d_norefit"]))

    # Fix 4: Shortlist starvation + GLACIER speedup
    results["fix4_shortlist_and_glacier"] = run_fix4_shortlist_and_speed(meta, w_ship)

    # Fix 5: e180 library policy (off vs exclude vs high_gate) on noref & twins
    results["fix5_e180_policy"] = run_fix5_e180_policy(meta, dfs, sc_wd)

    # Fix 6: Negative null-CE & ION_LOSS clipping
    results["fix6_glacier_fixes"] = run_fix6_glacier_fixes(meta, dfs, cv2_cfg, w_ship, p_wd, rr_wd)

    out_json = WORK_DIR / "ablation_fixes_1_to_6.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    log(f"Saved {out_json} in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
