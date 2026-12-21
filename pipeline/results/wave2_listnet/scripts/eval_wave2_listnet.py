"""Phase 1 Dev Ablation & Model Lock Harness for Wave 2 Clean Two-Stage Zero-Identity ListNet.

STRICT PHASE 1 EXTERNAL-CHECK LOCK:
  - Evaluates ONLY unseen molecules (`trained_on == False`) of development folds 0-4:
    `enveda_natural_products` (171), `timsbench_plant_standards` (17),
    `public_natural_products` (867), `gnps_timstof_stress` (2,347);
    `NP pooled` (1,055), `Dev pooled` (3,402), `Dev folds 0-4` (3,370), `PubChem-only` (501).
  - Strictly excludes all 32 dev rows with `fold == 'external_check'` from every train & inner-val split.
  - NEVER reads `casmi2022_transfer`, `casmi2017`, or any CASMI simulation/cosine store.
  - Runs 100% on CPU (0 Colab/Modal GPU compute units).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.isomer_rank import (  # noqa: E402
    combiner,
    score,
    setrank as SR,
)
from pipeline.paths import OUT  # noqa: E402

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
FORBIDDEN_EXTERNAL: frozenset[str] = frozenset({"casmi2022_transfer", "casmi2017"})

DEFAULT_SET = "ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable"
CAPTURES = Path("/home/dean/mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture")
SETRANK_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
DIFF_DUEL_DEV = Path("/home/dean/mass-spec-exp-diff-peak-duel/build/diff_duel/dev_unseen_duel_features.parquet")
W2_BUILD = OUT / "wave2_listnet"

CUT = 25
BOOT = 10000

LODO_SPECS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "LODO1_pub_gnps_to_enveda_timsbench": (
        ("public_natural_products", "gnps_timstof_stress"),
        ("enveda_natural_products", "timsbench_plant_standards"),
    ),
    "LODO2_gnps_to_np_pooled": (
        ("gnps_timstof_stress",),
        ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"),
    ),
    "LODO3_np_to_gnps": (
        ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"),
        ("gnps_timstof_stress",),
    ),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------- Data Loading & Feature Assembly

def load_dev_inputs() -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame,
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    np.ndarray,
]:
    """Load dev cache tables, `v2_A_clean` cosines, top-15 duel features, calibrated ppm features, and e180 keys."""
    for ds in DEV_DATASETS:
        if ds in FORBIDDEN_EXTERNAL:
            raise RuntimeError(f"External-check lock violation: {ds}")

    meta = pq.read_table(SETRANK_CACHE / "meta.parquet").to_pandas()
    e180_keys = SR.load_excluded_keys(W2_BUILD / "e180_only_keys.npy")
    assert len(e180_keys) == 180650, f"Expected 180,650 e180-only keys, got {len(e180_keys)}"

    # Load Structure 2 top-15 duel features once
    duel_df = pq.read_table(
        DIFF_DUEL_DEV,
        columns=["dataset", "molecule_id", "key", "hyb_idf_w25_norm_margin", "ent_idf_w25_norm_margin"],
    ).to_pandas()
    duel_by_ds: dict[str, pd.DataFrame] = {
        ds: g.set_index(["molecule_id", "key"])[["hyb_idf_w25_norm_margin", "ent_idf_w25_norm_margin"]]
        for ds, g in duel_df.groupby("dataset", sort=False)
    }

    dfs: dict[str, pd.DataFrame] = {}
    rankers_by_ds: dict[str, dict[str, np.ndarray]] = {}
    duel_feats_by_ds: dict[str, dict[str, np.ndarray]] = {}
    ppm_feats_by_ds: dict[str, dict[str, np.ndarray]] = {}

    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_CACHE / f"{ds}.parquet").to_pandas()
        v2_cos = np.load(W2_BUILD / "v2_A_clean_dev" / f"{ds}.npy", allow_pickle=False).astype(np.float64)
        assert len(v2_cos) == len(df), f"[{ds}] v2_A_clean len {len(v2_cos)} != df len {len(df)}"

        # Apply zero-parameter enveda-180-only reference-library filter (copies to new columns; raw kept intact!)
        is_e180 = SR.mask_excluded_keys(df["key"].tolist(), e180_keys)
        df["is_e180_only"] = is_e180
        for col in ("lib_twins_exact", "lib_twins_any", "lib_noref_exact", "lib_noref_any"):
            arr = df[col].to_numpy(np.float64).copy()
            arr[is_e180] = np.nan
            df[f"{col}_e180"] = arr

        dfs[ds] = df
        rankers_by_ds[ds] = {
            "v2_a_clean": np.nan_to_num(v2_cos, nan=0.0),
            "sim67": np.nan_to_num(df["cos_sim67"].to_numpy(np.float64), nan=0.0),
            "sim67_timstof": np.nan_to_num(df["cos_sim67_timstof"].to_numpy(np.float64), nan=0.0),
            "final30b": np.nan_to_num(df["cos_final30b"].to_numpy(np.float64), nan=0.0),
        }

        # Join top-15 duel features cleanly onto shortlisted rows (0.0 outside top-15)
        d_idx = pd.MultiIndex.from_arrays([df["molecule_id"], df["key"]])
        duel_sub = duel_by_ds[ds].reindex(d_idx)
        duel_feats_by_ds[ds] = {
            "hyb_idf_w25_norm_margin": duel_sub["hyb_idf_w25_norm_margin"].fillna(0.0).to_numpy(np.float64),
            "ent_idf_w25_norm_margin": duel_sub["ent_idf_w25_norm_margin"].fillna(0.0).to_numpy(np.float64),
        }

        # Compute zero-identity calibrated MS1 precursor ppm features
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        mols = sorted(df["molecule_id"].unique().tolist())
        mp_m = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp_m).to_numpy(np.int64)
        inst_ov = "timsTOF" if ds in ("enveda_natural_products", "timsbench_plant_standards") else None
        ppm_feats_by_ds[ds] = SR.compute_calibrated_ppm_features(
            Path(inp["spectra"]), mols, mol_arr, df["formula_key"].to_numpy(np.uint64),
            dataset_instrument_override=inst_ov,
        )
        n_e180_tw = int((is_e180 & np.isfinite(df["lib_twins_any"])).sum())
        n_e180_nr = int((is_e180 & np.isfinite(df["lib_noref_any"])).sum())
        n_duel_nz = int((duel_feats_by_ds[ds]["hyb_idf_w25_norm_margin"] != 0.0).sum())
        log(
            f"  [{ds:26s}] rows={len(df):7,d} | e180_zeroed(tw/nr)={n_e180_tw:,d}/{n_e180_nr:,d} | "
            f"duel_nz={n_duel_nz:,d} | ppm_dual_rows={int(ppm_feats_by_ds[ds]['ppm_has_dual'].sum()):,d}"
        )

    return dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, e180_keys


def build_combined_shortlists(
    dfs: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    ranker_names: Sequence[str],
    rankers_by_ds: dict[str, dict[str, np.ndarray]],
    duel_feats_by_ds: dict[str, dict[str, np.ndarray]],
    ppm_feats_by_ds: dict[str, dict[str, np.ndarray]],
    include_analogue: bool = True,
    include_duel: bool = False,
    include_ppm: bool = False,
    include_library: bool = False,
    lib_mode: str = "twins",  # "twins", "noref", or "zero"
    e180_clean: bool = True,
) -> tuple[SR.PackedShortlists, pd.DataFrame, np.ndarray]:
    """Assemble strictly zero-identity packed shortlists across all 4 dev datasets."""
    sl_frames = []
    X_parts = []
    mol_ids_all: list[str] = []
    mol_ds_all: list[str] = []
    mol_fold_all: list[str] = []
    mol_code_parts = []
    is_ans_parts = []
    meta_idx = meta.set_index("molecule_id")

    mol_offset = 0
    feat_names: list[str] = []
    feat_groups: dict[str, list[str]] = {}
    sfx = "_e180" if e180_clean else ""

    for ds in DEV_DATASETS:
        df = dfs[ds]
        in_sl = df["in_shortlist"].to_numpy(bool)
        df_sl = df.loc[in_sl].copy()
        mols = sorted(df_sl["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        local_mol = df_sl["molecule_id"].map(mp).to_numpy(np.int64)

        rcos_sl = {rn: rankers_by_ds[ds][rn][in_sl] for rn in ranker_names}
        rich_sl = df_sl[list(SR.RICH_GLACIER_COLS)].to_numpy(np.float64)
        qctx_ds = {
            k: meta_idx.loc[mols, k].to_numpy(np.float64)
            for k in (
                "log1p_n_pos_spectra",
                "log1p_n_neg_spectra",
                "log1p_mean_pos_peaks",
                "log1p_mean_neg_peaks",
                "mean_query_entropy",
                "has_pos_query",
                "has_neg_query",
            )
        }
        if include_library:
            if lib_mode == "zero":
                lib_ex = np.zeros(len(df_sl), dtype=np.float64)
                lib_any = np.zeros(len(df_sl), dtype=np.float64)
            else:
                lib_ex = df_sl[f"lib_{lib_mode}_exact{sfx}"].to_numpy(np.float64)
                lib_any = df_sl[f"lib_{lib_mode}_any{sfx}"].to_numpy(np.float64)
        else:
            lib_ex = lib_any = None

        ana_v = df_sl["raw_ana"].to_numpy(np.float64) if include_analogue else None
        duel_sl = {k: v[in_sl] for k, v in duel_feats_by_ds[ds].items()} if include_duel else None
        ppm_sl = {k: v[in_sl] for k, v in ppm_feats_by_ds[ds].items()} if include_ppm else None

        X_ds, feat_names, feat_groups = SR.build_shortlist_features(
            mol_codes=local_mol,
            ranker_cosines=rcos_sl,
            rich_glacier=rich_sl,
            formula_llr=df_sl["formula_llr"].to_numpy(np.float64),
            formula_key=df_sl["formula_key"].to_numpy(np.uint64),
            frag_water=df_sl["raw_frag_water"].to_numpy(np.float64),
            loss=df_sl["raw_loss"].to_numpy(np.float64),
            query_ctx=qctx_ds,
            ranker_names=ranker_names,
            lib_exact_sim=lib_ex,
            lib_any_sim=lib_any,
            analogue_sim=ana_v,
            duel_features=duel_sl,
            ppm_features=ppm_sl,
        )

        X_parts.append(X_ds)
        mol_code_parts.append(local_mol + mol_offset)
        is_ans_parts.append(df_sl["is_answer"].to_numpy(bool))
        df_sl["dataset"] = ds
        df_sl["global_mol"] = local_mol + mol_offset
        sl_frames.append(df_sl)

        mol_ids_all.extend(mols)
        mol_ds_all.extend([ds] * len(mols))
        mol_fold_all.extend(meta_idx.loc[mols, "fold"].astype(str).tolist())
        mol_offset += len(mols)

    X_flat = np.concatenate(X_parts, axis=0)
    mol_flat = np.concatenate(mol_code_parts, axis=0)
    ans_flat = np.concatenate(is_ans_parts, axis=0)
    df_sl_all = pd.concat(sl_frames, ignore_index=True)

    packed = SR.pack_shortlists(
        X_flat=X_flat,
        mol_codes=mol_flat,
        is_answer=ans_flat,
        mol_ids=mol_ids_all,
        mol_datasets=mol_ds_all,
        mol_folds=mol_fold_all,
        feature_names=feat_names,
        feature_groups=feat_groups,
    )
    return packed, df_sl_all, mol_flat


# ---------------------------------------------------------------------------- Scoring & Paired Bootstrap

def embed_shortlist_scores_into_pack(df: pd.DataFrame, sl_scores: np.ndarray) -> np.ndarray:
    """Place shortlist scores onto full pack rows, setting non-shortlist rows strictly below shortlist min."""
    in_sl = df["in_shortlist"].to_numpy(bool)
    n = len(df)
    out = np.full(n, -1e9, dtype=np.float64)
    out[in_sl] = sl_scores
    if (~in_sl).any():
        fb = np.nan_to_num(df["pfs"].to_numpy(np.float64), nan=-1e6)
        mols = df["molecule_id"].to_numpy(object)
        sl_df = pd.DataFrame({"m": mols[in_sl], "s": sl_scores})
        min_map = sl_df.groupby("m")["s"].min().to_dict()
        non_idx = np.flatnonzero(~in_sl)
        fb_scaled = 10.0 * np.tanh(fb[non_idx] / 20.0)
        mins = np.array([min_map.get(mols[i], 0.0) for i in non_idx], dtype=np.float64)
        out[non_idx] = mins - 1000.0 + fb_scaled
    return out


def eval_scores_on_pack(
    df: pd.DataFrame,
    scores_all: np.ndarray,
    pop_mids: list[str],
    lib_cond: str = "nolib",       # "nolib", "twins", "noref"
    promo_mode: str = "legacy_cutoff",  # "continuous", "hybrid_exact", "legacy_cutoff"
    cutoff: float = score.CUTOFF,
    tie_band: float = 0.0,
    e180_clean: bool = False,
) -> tuple[pd.Series, pd.Series]:
    mols = sorted(df["molecule_id"].unique().tolist())
    mp = {m: i for i, m in enumerate(mols)}
    mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
    fr = df["formula_rank"].to_numpy(np.int64)
    is_ans = df["is_answer"].to_numpy(bool)

    if lib_cond == "nolib" or promo_mode == "continuous":
        perm, _ = score.order(mol_arr, scores_all, fr, None, cutoff)
    else:
        sfx = "_e180" if e180_clean else ""
        lib_ex = df[f"lib_{lib_cond}_exact{sfx}"].to_numpy(np.float64)
        lib_any = df[f"lib_{lib_cond}_any{sfx}"].to_numpy(np.float64)
        perm, _ = SR.order_with_library_mode(
            mol_arr, scores_all, fr, lib_ex, lib_any,
            mode=promo_mode, cutoff=cutoff, tie_band=tie_band,
        )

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


def score_flat_across_datasets(
    dfs: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    df_sl_all: pd.DataFrame,
    sl_scores_flat: np.ndarray,
    lib_cond: str = "nolib",
    promo_mode: str = "legacy_cutoff",
    cutoff: float = score.CUTOFF,
    tie_band: float = 0.0,
    e180_clean: bool = False,
    datasets: Sequence[str] = DEV_DATASETS,
) -> tuple[pd.Series, pd.Series]:
    p_parts, rr_parts = [], []
    ds_col = df_sl_all["dataset"].to_numpy(object)
    for ds in datasets:
        pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
        ds_sl_scores = sl_scores_flat[ds_col == ds]
        full_scores = embed_shortlist_scores_into_pack(dfs[ds], ds_sl_scores)
        p_s, rr_s = eval_scores_on_pack(
            dfs[ds], full_scores, pop_mids,
            lib_cond=lib_cond, promo_mode=promo_mode, cutoff=cutoff,
            tie_band=tie_band, e180_clean=e180_clean,
        )
        p_parts.append(p_s)
        rr_parts.append(rr_s)
    return pd.concat(p_parts), pd.concat(rr_parts)


def paired_summary(
    rr_base: pd.Series,
    rr_var: pd.Series,
    p_base: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
) -> dict:
    a = rr_base.to_numpy(np.float64)
    b = rr_var.to_numpy(np.float64)
    x = b - a
    if len(x) == 0:
        return {"molecules": 0}
    if np.all(np.abs(x) <= 1e-15):
        ci = [0.0, 0.0]
    else:
        boot = rng.choice(x, (BOOT, len(x))).mean(1)
        ci = [round(float(np.quantile(boot, 0.025)), 4), round(float(np.quantile(boot, 0.975)), 4)]
    return {
        "molecules": int(len(x)),
        "base": round(float(a.mean()), 4),
        "variant": round(float(b.mean()), 4),
        "difference": round(float(x.mean()), 4),
        "interval": ci,
        "better": int((x > 1e-12).sum()),
        "worse": int((x < -1e-12).sum()),
        "first_place_base": int((p_base == 1).sum()),
        "first_place_variant": int((p_var == 1).sum()),
    }


def evaluate_all_slices(
    meta: pd.DataFrame,
    rr_base: pd.Series,
    p_base: pd.Series,
    rr_var: pd.Series,
    p_var: pd.Series,
    rng: np.random.Generator,
    subset_mask: pd.Series | None = None,
) -> dict:
    m = meta.set_index("molecule_id")
    if subset_mask is not None:
        m = m[subset_mask.reindex(m.index).fillna(False).to_numpy(bool)]

    slices: dict[str, pd.Index] = {
        "dev_pooled": m.index,
        "dev_folds_0_4": m.index[m["fold"] != "external_check"],
        "np_pooled": m.index[m["dataset"].isin(NP_DATASETS)],
        "np_folds_0_4": m.index[m["dataset"].isin(NP_DATASETS) & (m["fold"] != "external_check")],
    }
    for ds in DEV_DATASETS:
        idx = m.index[m["dataset"] == ds]
        if len(idx):
            slices[ds] = idx
    for pol in ("pos_only", "both", "neg_only"):
        idx = m.index[m["polarity"] == pol]
        if len(idx):
            slices[f"dev_{pol}"] = idx
        idx_np = m.index[m["dataset"].isin(NP_DATASETS) & (m["polarity"] == pol)]
        if len(idx_np):
            slices[f"np_{pol}"] = idx_np
    slices["dev_annotated"] = m.index[~m["pubchem_only"]]
    slices["dev_pubchem_only"] = m.index[m["pubchem_only"]]
    slices["np_annotated"] = m.index[m["dataset"].isin(NP_DATASETS) & (~m["pubchem_only"])]
    slices["np_pubchem_only"] = m.index[m["dataset"].isin(NP_DATASETS) & m["pubchem_only"]]

    return {
        sname: paired_summary(rr_base.reindex(sidx), rr_var.reindex(sidx), p_base.reindex(sidx), p_var.reindex(sidx), rng)
        for sname, sidx in slices.items()
        if len(sidx) > 0
    }


# ---------------------------------------------------------------------------- L=0 Linear ListNet Training / OOF / LODO

def make_l0_config(
    lr_lin: float = 2e-2,
    weight_decay_lin: float = 1e-2,
    max_epochs: int = 40,
    patience: int = 10,
    alt_X_train: np.ndarray | None = None,
    alt_mix_prob: float = 0.0,
    alt_val_blend: bool = False,
    lib_dropout_prob: float = 0.0,
    lib_feature_indices: tuple[int, ...] = (),
) -> SR.TrainConfig:
    return SR.TrainConfig(
        loss_name="listnet_ce",
        residual_mode="linear_gated",
        n_layers=0,
        lr_lin=lr_lin,
        weight_decay_lin=weight_decay_lin,
        batch_size=128,
        max_epochs=max_epochs,
        patience=patience,
        alt_X_train=alt_X_train,
        alt_mix_prob=alt_mix_prob,
        alt_val_blend=alt_val_blend,
        lib_dropout_prob=lib_dropout_prob,
        lib_feature_indices=lib_feature_indices,
    )


def _train_predict_job(job: tuple) -> tuple:
    (
        tag, packed_X, packed_mask, packed_labels, packed_fnames,
        tr_idx, va_idx, te_idx, ext_idx, cfg_dict,
        views_te, views_ext, run_null, null_seed,
    ) = job
    torch.set_num_threads(1)
    M = packed_X.shape[0]
    packed_min = SR.PackedShortlists(
        X=packed_X, mask=packed_mask, labels=packed_labels,
        row_indices=np.zeros((M, packed_X.shape[1]), dtype=np.int64),
        mol_ids=[""] * M, datasets=np.array([""] * M, dtype=object),
        folds=np.array([""] * M, dtype=object), feature_names=packed_fnames,
    )
    cfg = SR.TrainConfig(**cfg_dict)
    model, info = SR.train_setrank_model(packed_min, tr_idx, va_idx, cfg)
    params = SR.extract_linear_listnet_params(model)
    te_out = {vn: SR.predict_setrank_padded(model, vX, vm) for vn, (vX, vm) in views_te.items()}
    ext_out = {vn: SR.predict_setrank_padded(model, vX, vm) for vn, (vX, vm) in views_ext.items()} if len(ext_idx) else {}
    nc_out = None
    if run_null:
        first_vn = next(iter(views_te.keys()))
        vX, vm = views_te[first_vn]
        sub_M = len(te_idx)
        pk_sub = SR.PackedShortlists(
            X=vX, mask=vm, labels=packed_labels[te_idx],
            row_indices=np.zeros((sub_M, vX.shape[1]), dtype=np.int64),
            mol_ids=[""] * sub_M, datasets=np.array([""] * sub_M, dtype=object),
            folds=np.array([""] * sub_M, dtype=object), feature_names=packed_fnames,
        )
        nc_out = SR.null_query_control(model, pk_sub, np.arange(sub_M), seed=null_seed)
    return tag, info, params, te_out, ext_out, nc_out


def run_oof_cv(
    packed: SR.PackedShortlists,
    n_flat_rows: int,
    base_cfg: SR.TrainConfig,
    seeds: Sequence[int] = (42, 59, 76),
    eval_packeds: dict[str, SR.PackedShortlists] | None = None,
    run_null_control: bool = True,
    workers: int = 15,
) -> tuple[dict[str, np.ndarray], dict]:
    splits = SR.make_nested_cv_splits(packed.folds)
    views = eval_packeds if eval_packeds is not None else {"default": packed}
    M, K = packed.mask.shape
    oof_by_view = {vn: np.zeros((M, K), dtype=np.float64) for vn in views}
    ext_idx = np.flatnonzero(packed.folds == "external_check")
    ext_by_view = {vn: np.zeros((len(ext_idx), K), dtype=np.float64) for vn in views}

    jobs = []
    for fk in ("0", "1", "2", "3", "4"):
        sp = splits[fk]
        tr_idx, va_idx, te_idx = sp["train"], sp["inner_val"], sp["outer_test"]
        views_te = {vn: (vp.X[te_idx], vp.mask[te_idx]) for vn, vp in views.items()}
        views_ext = {vn: (vp.X[ext_idx], vp.mask[ext_idx]) for vn, vp in views.items()} if len(ext_idx) else {}
        for si, sd in enumerate(seeds):
            cfg_dict = {**base_cfg.__dict__, "seed": int(sd) + int(fk) * 100}
            jobs.append((
                (fk, si), packed.X, packed.mask, packed.labels, packed.feature_names,
                tr_idx, va_idx, te_idx, ext_idx, cfg_dict,
                views_te, views_ext, bool(run_null_control and si == 0), 1000 + int(fk),
            ))

    if workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(min(int(workers), len(jobs))) as pool:
            job_results = pool.map(_train_predict_job, jobs)
    else:
        job_results = [_train_predict_job(j) for j in jobs]

    fold_infos = {f"fold_{fk}": {"val_fold": splits[fk]["val_fold"], "seeds": []} for fk in ("0", "1", "2", "3", "4")}
    null_controls: dict[str, dict] = {}
    te_acc = {fk: {vn: np.zeros((len(splits[fk]["outer_test"]), K), dtype=np.float64) for vn in views} for fk in ("0", "1", "2", "3", "4")}
    all_weights: list[dict[str, float]] = []
    best_epochs: list[int] = []

    for (fk, _si), info, params, te_out, ext_out, nc_out in job_results:
        fold_infos[f"fold_{fk}"]["seeds"].append(info)
        best_epochs.append(int(info["best_epoch"]))
        all_weights.append(params["weights"])
        for vn in views:
            te_acc[fk][vn] += te_out[vn] / float(len(seeds))
            if len(ext_idx):
                ext_by_view[vn] += ext_out[vn] / (5.0 * float(len(seeds)))
        if nc_out is not None:
            null_controls[f"fold_{fk}"] = nc_out

    for fk in ("0", "1", "2", "3", "4"):
        te_idx = splits[fk]["outer_test"]
        for vn in views:
            oof_by_view[vn][te_idx] = te_acc[fk][vn]

    flat_by_view: dict[str, np.ndarray] = {}
    for vn, vp in views.items():
        if len(ext_idx):
            oof_by_view[vn][ext_idx] = ext_by_view[vn]
        fl = SR.unpack_padded_scores(oof_by_view[vn], vp, n_flat_rows)
        if np.isnan(fl).any():
            raise RuntimeError(f"OOF CV view={vn} left NaN shortlist rows")
        flat_by_view[vn] = fl

    # Aggregate mean ± std of learned weights across all folds x seeds
    w_stats = {}
    for fn in packed.feature_names:
        vals = np.array([w[fn] for w in all_weights], dtype=np.float64)
        w_stats[fn] = {"mean": round(float(vals.mean()), 5), "std": round(float(vals.std()), 5)}

    summary: dict = {
        "n_params": int(len(packed.feature_names)),
        "mean_best_epoch": round(float(np.mean(best_epochs)), 2),
        "median_best_epoch": int(np.median(best_epochs)),
        "n_external_check_excluded": int(len(ext_idx)),
        "weight_stats": w_stats,
        "folds": fold_infos,
    }
    if run_null_control and null_controls:
        tot_m = sum(v["molecules"] for v in null_controls.values())
        summary["null_query_control"] = {
            "max_zeroed_logit_spread": max(v["zeroed_max_logit_spread"] for v in null_controls.values()),
            "pooled_analytic_random_mrr25": round(sum(v["analytic_random_mrr25"] * v["molecules"] for v in null_controls.values()) / max(tot_m, 1), 5),
            "pooled_zeroed_random_tie_mrr25": round(sum(v["zeroed_random_tie_mrr25"] * v["molecules"] for v in null_controls.values()) / max(tot_m, 1), 5),
            "pooled_permuted_features_mrr25": round(sum(v["permuted_features_mrr25"] * v["molecules"] for v in null_controls.values()) / max(tot_m, 1), 5),
            "all_folds_passed": all(v["passed"] for v in null_controls.values()),
        }
    return flat_by_view, summary


def run_all_lodos(
    packed: SR.PackedShortlists,
    n_flat_rows: int,
    base_cfg: SR.TrainConfig,
    seeds: Sequence[int] = (42, 59, 76),
    eval_packeds: dict[str, SR.PackedShortlists] | None = None,
    workers: int = 15,
) -> dict[str, dict[str, np.ndarray]]:
    """Run ALL 3 LODO zero-shot transfers in a single parallel batch."""
    views = eval_packeds if eval_packeds is not None else {"default": packed}
    K = packed.mask.shape[1]
    te_idx_by_lodo = {}
    jobs = []
    for lname, (tr_ds, te_ds) in LODO_SPECS.items():
        te_idx = SR.make_lodo_split(packed.datasets, packed.folds, tr_ds, te_ds, val_fold="4")["outer_test"]
        te_idx_by_lodo[lname] = te_idx
        views_te = {vn: (vp.X[te_idx], vp.mask[te_idx]) for vn, vp in views.items()}
        for vf in ("0", "1", "2", "3", "4"):
            sp = SR.make_lodo_split(packed.datasets, packed.folds, tr_ds, te_ds, val_fold=vf)
            tr_idx, va_idx = sp["train"], sp["inner_val"]
            for si, sd in enumerate(seeds):
                cfg_dict = {**base_cfg.__dict__, "seed": int(sd) + int(vf) * 100}
                jobs.append((
                    (lname, vf, si), packed.X, packed.mask, packed.labels, packed.feature_names,
                    tr_idx, va_idx, te_idx, np.zeros(0, dtype=np.int64), cfg_dict,
                    views_te, {}, False, 0,
                ))

    if workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(min(int(workers), len(jobs))) as pool:
            job_results = pool.map(_train_predict_job, jobs)
    else:
        job_results = [_train_predict_job(j) for j in jobs]

    acc = {
        lname: {vn: np.zeros((len(te_idx_by_lodo[lname]), K), dtype=np.float64) for vn in views}
        for lname in LODO_SPECS
    }
    denom = 5.0 * float(len(seeds))
    for (lname, _vf, _si), _info, _params, te_out, _, _ in job_results:
        for vn in views:
            acc[lname][vn] += te_out[vn] / denom

    out: dict[str, dict[str, np.ndarray]] = {}
    for lname in LODO_SPECS:
        out[lname] = {
            vn: SR.unpack_padded_scores(acc[lname][vn], vp, n_flat_rows, mol_indices=te_idx_by_lodo[lname])
            for vn, vp in views.items()
        }
    return out


# ---------------------------------------------------------------------------- Baselines & Shortlist Check

def compute_b0_baselines(
    dfs: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    rankers_by_ds: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, tuple[pd.Series, pd.Series]]]:
    """Compute exact B0 (`W1_t2_ae_ts`, 0.461) and `B0_e180` (isolated enveda-180 filter)."""
    cfg = combiner.configure(DEFAULT_SET, ["dummy"], score.Q, log=lambda *a: None)
    a_w = float(cfg.weights["formula"])
    b_w = float(cfg.weights["cosine"])
    c_w = float(cfg.weights["glacier"])

    out: dict[str, dict[str, tuple[pd.Series, pd.Series]]] = {"B0_W1_0461": {}, "B0_e180": {}}
    for cond in ("nolib", "twins", "noref"):
        acc_b0 = ([], [])
        acc_e180 = ([], [])
        for ds in DEV_DATASETS:
            df = dfs[ds]
            pop_mids = meta.loc[meta["dataset"] == ds, "molecule_id"].tolist()
            has_gl = df["has_glacier"].to_numpy(bool)
            g_term = np.where(has_gl, c_w * df["glacier_hybrid"].to_numpy(np.float64), 0.0)
            cos_mean = (rankers_by_ds[ds]["sim67"] + rankers_by_ds[ds]["sim67_timstof"] + rankers_by_ds[ds]["final30b"]) / 3.0
            pfs_cur = df["prior"].to_numpy(np.float64) + a_w * df["formula_llr"].to_numpy(np.float64) + b_w * cos_mean
            s_w1 = ((pfs_cur + g_term) + df["frag"].to_numpy(np.float64)) + df["ana"].to_numpy(np.float64)

            p0, rr0 = eval_scores_on_pack(df, s_w1, pop_mids, lib_cond=cond, promo_mode="legacy_cutoff", cutoff=0.7, e180_clean=False)
            p1, rr1 = eval_scores_on_pack(df, s_w1, pop_mids, lib_cond=cond, promo_mode="legacy_cutoff", cutoff=0.7, e180_clean=True)
            acc_b0[0].append(p0); acc_b0[1].append(rr0)
            acc_e180[0].append(p1); acc_e180[1].append(rr1)
        out["B0_W1_0461"][cond] = (pd.concat(acc_b0[0]), pd.concat(acc_b0[1]))
        out["B0_e180"][cond] = (pd.concat(acc_e180[0]), pd.concat(acc_e180[1]))
    return out


def check_v2_own_shortlist_recall_and_coverage() -> dict:
    """Check whether `v2_A_clean` changes the top-100 shortlist itself on Enveda (171) + TIMS Bench (17)
    where full candidate cosine caches exist for all 4 checkpoints (`sim67`, `sim67_timstof`, `final30B`, `v2_A_clean`)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    from pipeline.evaluation import catalog
    from pipeline.formula_rank.stage import sha256
    from pipeline.isomer_rank import annotation_kind, shortlist, simulated, stage, structure_prior
    from pipeline.isomer_rank.cosine_cache import Cache
    from pipeline.results.pos_energy.scripts.prepare_eval_packs import resolve_cosine_cache

    v2_cos_root = Path("/home/dean/mass-spec-exp-ranker-v2-clean/build/ranker_v2/cosines/v2_A_clean")
    s3_root = Path("/home/dean/mass-spec-exp-wave1-stack/build/wave1_stack/stores/s3_arm3/timsTOF")
    s3_sha = sha256(Path("/home/dean/mass-spec/build/glacier/s3_arm3.pt"))

    report = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        inp = json.loads((CAPTURES / ds / "capture.json").read_text())["inputs"]
        cand_dir = Path(inp["candidates"])
        mols = sorted(pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column("molecule_id").to_pylist())
        t = pq.read_table(cand_dir / "candidates.parquet", columns=stage.CANDIDATE_COLUMNS)
        mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(mols, pa.string())).to_numpy().astype(np.int64)
        keys_pa = t.column("key").combine_chunks().cast(pa.string())
        ki = pc.dictionary_encode(keys_pa).indices.to_numpy().astype(np.int64)
        _, first = np.unique(mol * (int(ki.max()) + 1 if len(ki) else 1) + ki, return_index=True)
        rows = np.sort(first)
        mol = mol[rows]
        col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in stage.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        keys_s = keys_pa.take(pa.array(rows))
        keys_list = keys_s.to_pylist()
        del t

        cfg = combiner.configure(DEFAULT_SET, mols, score.Q, log=lambda *a: None)
        ann = score.annotated(col)
        np_vals, _ = structure_prior.resolve_np_scores(
            cand_dir / "candidates.parquet", rows, keys=keys_s, np_scores=None, processes=8,
            smiles_loader=lambda idx: stage.smiles_of(cand_dir / "candidates.parquet", idx),
        )
        share = structure_prior.share_spread(mol, ann, np_vals, float(cfg.weights["np_annotated"]), float(cfg.weights["np_pubchem_only"]))
        table = cfg.ranker.get("adduct_weights_table")
        pooling = cfg.ranker["pooling"]
        c_s67 = Cache(resolve_cosine_cache("sim67", ds)).combine(table, pooling=pooling)[rows]
        c_s67t = Cache(resolve_cosine_cache("sim67_timstof", ds)).combine(table, pooling=pooling)[rows]
        c_f30b = Cache(resolve_cosine_cache("final30B", ds)).combine(table, pooling=pooling)[rows]
        c_v2 = Cache(v2_cos_root / ds).combine(table, pooling=pooling)[rows]

        accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        pop = catalog.population(ds)
        pop_ids = set(pop[pop.in_primary_denominator]["case_id"].tolist())
        m_names = np.array(mols, object)
        is_ans = np.array([k in accepted.get(m, ()) for m, k in zip(m_names[mol].tolist(), keys_list)], dtype=bool)
        sw = cfg.shortlist_weights

        sl_sets = {}
        ds_rep = {}
        for label, c_arr in (
            ("W1_3ranker", (c_s67 + c_s67t + c_f30b) / 3.0),
            ("M2b_3ranker_v2", (c_v2 + c_s67 + c_f30b) / 3.0),
            ("M2a_4ranker_v2", (c_v2 + c_s67 + c_s67t + c_f30b) / 4.0),
        ):
            s1 = score.terms(
                ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
                sw["a"], sw["lambda"], score.Q, len(mols), cosine=c_arr, b=sw["b"],
                n_taxa=col["n_taxa"], organism=0.0, spread=share,
            )["score"]
            sl = shortlist.rows(mol, s1, col["formula_rank"], cfg.shortlist, first=None)
            sl_sets[label] = set(sl.tolist())
            hit_mols = set(m_names[mol[sl[is_ans[sl]]]].tolist()) & pop_ids
            # Check offline s3_arm3 e35 store coverage on shortlisted SMILES
            smis_sl = set(stage.smiles_of(cand_dir / "candidates.parquet", rows[sl]).tolist())
            got_s3 = simulated.store_lookup([s3_root / "e35"], smis_sl, glacier_sha256=s3_sha, adduct="[M+H]+", energy=35.0, instrument="timsTOF")
            ds_rep[label] = {
                "n_shortlist_rows": int(len(sl)),
                "recall_at_100": round(len(hit_mols) / max(len(pop_ids), 1), 4),
                "hits_at_100": int(len(hit_mols)),
                "pop_mols": int(len(pop_ids)),
                "overlap_with_W1_pct": round(100.0 * len(sl_sets[label] & sl_sets["W1_3ranker"]) / max(len(sl_sets["W1_3ranker"]), 1), 2),
                "s3_arm3_e35_store_coverage_pct": round(100.0 * len(got_s3) / max(len(smis_sl), 1), 2),
            }
        report[ds] = ds_rep
    return report


# ---------------------------------------------------------------------------- Rung Evaluation Helper

def evaluate_rung(
    name: str,
    dfs: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    rankers_by_ds: dict[str, dict[str, np.ndarray]],
    duel_feats_by_ds: dict[str, dict[str, np.ndarray]],
    ppm_feats_by_ds: dict[str, dict[str, np.ndarray]],
    b0: dict,
    ranker_names: Sequence[str],
    include_analogue: bool = True,
    include_duel: bool = False,
    include_ppm: bool = False,
    include_library: bool = False,
    e180_clean: bool = False,
    delta_list: Sequence[float] = (8.0,),
    promo_modes: Sequence[tuple[str, str, float, float]] = (("legacy_cutoff", "cut70", 0.70, 0.0),),
    seeds: Sequence[int] = (42, 59, 76),
    workers: int = 15,
    rng: np.random.Generator | None = None,
) -> dict:
    """Run nested 5-fold OOF CV + ALL 3 LODO zero-shot transfers + Null-Query Collapse for one rung."""
    if rng is None:
        rng = np.random.default_rng(0)
    t0 = time.time()

    if include_library:
        pk_tw, df_sl_all, mol_flat = build_combined_shortlists(
            dfs, meta, ranker_names, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds,
            include_analogue=include_analogue, include_duel=include_duel, include_ppm=include_ppm,
            include_library=True, lib_mode="twins", e180_clean=e180_clean,
        )
        pk_nr, _, _ = build_combined_shortlists(
            dfs, meta, ranker_names, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds,
            include_analogue=include_analogue, include_duel=include_duel, include_ppm=include_ppm,
            include_library=True, lib_mode="noref", e180_clean=e180_clean,
        )
        pk_nl, _, _ = build_combined_shortlists(
            dfs, meta, ranker_names, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds,
            include_analogue=include_analogue, include_duel=include_duel, include_ppm=include_ppm,
            include_library=True, lib_mode="zero", e180_clean=e180_clean,
        )
        lib_idx = tuple(pk_tw.feature_names.index(c) for c in pk_tw.feature_groups["library"])
        cfg = make_l0_config(
            alt_X_train=pk_nr.X, alt_mix_prob=0.5, alt_val_blend=True,
            lib_dropout_prob=0.2, lib_feature_indices=lib_idx,
        )
        eval_views = {"nolib": pk_nl, "twins": pk_tw, "noref": pk_nr}
        pk_main = pk_tw
    else:
        pk_main, df_sl_all, mol_flat = build_combined_shortlists(
            dfs, meta, ranker_names, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds,
            include_analogue=include_analogue, include_duel=include_duel, include_ppm=include_ppm,
            include_library=False, e180_clean=e180_clean,
        )
        cfg = make_l0_config()
        eval_views = {"default": pk_main}

    n_flat = len(df_sl_all)
    prior_flat = df_sl_all["prior"].to_numpy(np.float64)

    oof_views, oof_info = run_oof_cv(
        pk_main, n_flat, cfg, seeds=seeds, eval_packeds=eval_views,
        run_null_control=True, workers=workers,
    )
    lodo_views = run_all_lodos(
        pk_main, n_flat, cfg, seeds=seeds, eval_packeds=eval_views, workers=workers,
    )

    def _get_view(vdict: dict[str, np.ndarray], cond: str) -> np.ndarray:
        return vdict[cond] if include_library else vdict["default"]

    # Evaluate OOF across delta_max and promo_modes
    oof_eval: dict = {}
    for dmax in delta_list:
        dkey = "inf" if math.isinf(dmax) else f"{dmax:g}"
        oof_eval[dkey] = {}
        # Always evaluate nolib first
        sa_nl = _get_view(oof_views, "nolib")
        sc_nl = SR.apply_bounded_prior(sa_nl, prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True)
        p_nl, rr_nl = score_flat_across_datasets(dfs, meta, df_sl_all, sc_nl, lib_cond="nolib")
        p_b0_nl, rr_b0_nl = b0["B0_W1_0461"]["nolib"]
        oof_eval[dkey]["nolib"] = evaluate_all_slices(meta, rr_b0_nl, p_b0_nl, rr_nl, p_nl, rng)

        sa_tw = _get_view(oof_views, "twins")
        sa_nr = _get_view(oof_views, "noref")
        sc_tw = SR.apply_bounded_prior(sa_tw, prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True)
        sc_nr = SR.apply_bounded_prior(sa_nr, prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True)
        for pmode, ptag, cut_v, tb_v in promo_modes:
            for cond, sc_c in (("twins", sc_tw), ("noref", sc_nr)):
                p_v, rr_v = score_flat_across_datasets(
                    dfs, meta, df_sl_all, sc_c,
                    lib_cond=cond, promo_mode=pmode, cutoff=cut_v, tie_band=tb_v, e180_clean=e180_clean,
                )
                p_b0_c, rr_b0_c = b0["B0_W1_0461"][cond]
                oof_eval[dkey][f"{cond}_{ptag}"] = evaluate_all_slices(meta, rr_b0_c, p_b0_c, rr_v, p_v, rng)

    # Evaluate ALL 3 LODO zero-shot transfers at primary delta_max(s)
    lodo_eval: dict = {}
    m_idx = meta.set_index("molecule_id")
    for lname, (_tr_ds, te_ds) in LODO_SPECS.items():
        te_ids = m_idx.index[m_idx["dataset"].isin(te_ds)]
        lodo_eval[lname] = {}
        for dmax in delta_list:
            dkey = "inf" if math.isinf(dmax) else f"{dmax:g}"
            lodo_eval[lname][dkey] = {}
            sa_nl = np.nan_to_num(_get_view(lodo_views[lname], "nolib"), nan=0.0)
            sc_nl = SR.apply_bounded_prior(sa_nl, prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True)
            p_nl, rr_nl = score_flat_across_datasets(dfs, meta, df_sl_all, sc_nl, lib_cond="nolib", datasets=te_ds)
            p_b0_nl, rr_b0_nl = b0["B0_W1_0461"]["nolib"]
            lodo_eval[lname][dkey]["nolib"] = paired_summary(
                rr_b0_nl.reindex(te_ids), rr_nl.reindex(te_ids), p_b0_nl.reindex(te_ids), p_nl.reindex(te_ids), rng
            )

            sa_tw = np.nan_to_num(_get_view(lodo_views[lname], "twins"), nan=0.0)
            sa_nr = np.nan_to_num(_get_view(lodo_views[lname], "noref"), nan=0.0)
            sc_tw = SR.apply_bounded_prior(sa_tw, prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True)
            sc_nr = SR.apply_bounded_prior(sa_nr, prior_flat, delta_max=dmax, mol_codes=mol_flat, center_prior=True)
            for pmode, ptag, cut_v, tb_v in promo_modes:
                for cond, sc_c in (("twins", sc_tw), ("noref", sc_nr)):
                    p_v, rr_v = score_flat_across_datasets(
                        dfs, meta, df_sl_all, sc_c,
                        lib_cond=cond, promo_mode=pmode, cutoff=cut_v, tie_band=tb_v,
                        e180_clean=e180_clean, datasets=te_ds,
                    )
                    p_b0_c, rr_b0_c = b0["B0_W1_0461"][cond]
                    lodo_eval[lname][dkey][f"{cond}_{ptag}"] = paired_summary(
                        rr_b0_c.reindex(te_ids), rr_v.reindex(te_ids), p_b0_c.reindex(te_ids), p_v.reindex(te_ids), rng
                    )

    nc = oof_info["null_query_control"]
    d_show = "8" if "8" in oof_eval else next(iter(oof_eval))
    ptag0 = promo_modes[0][1]
    nl = oof_eval[d_show]["nolib"]
    tw = oof_eval[d_show][f"twins_{ptag0}"]
    nr = oof_eval[d_show][f"noref_{ptag0}"]
    l1 = lodo_eval["LODO1_pub_gnps_to_enveda_timsbench"][d_show]
    l2 = lodo_eval["LODO2_gnps_to_np_pooled"][d_show]
    l3 = lodo_eval["LODO3_np_to_gnps"][d_show]
    log(
        f"[{name:24s}] ({time.time()-t0:4.1f}s, D={oof_info['n_params']:2d}, ep={oof_info['mean_best_epoch']:.1f}, "
        f"null_pass={nc['all_folds_passed']} spread={nc['max_zeroed_logit_spread']:.1e})\n"
        f"    OOF d={d_show} nolib: Dev={nl['dev_pooled']['variant']:.4f} ({nl['dev_pooled']['difference']:+.4f} {nl['dev_pooled']['interval']}) | "
        f"NP={nl['np_pooled']['variant']:.4f} ({nl['np_pooled']['difference']:+.4f}) | Env={nl['enveda_natural_products']['variant']:.4f} | "
        f"PubOnly={nl['dev_pubchem_only']['variant']:.4f} ({nl['dev_pubchem_only']['difference']:+.4f})\n"
        f"    OOF d={d_show} {ptag0}: tw Dev={tw['dev_pooled']['variant']:.4f} ({tw['dev_pooled']['difference']:+.4f}) NP={tw['np_pooled']['variant']:.4f} ({tw['np_pooled']['difference']:+.4f}) Env={tw['enveda_natural_products']['variant']:.4f} | "
        f"nr Dev={nr['dev_pooled']['variant']:.4f} ({nr['dev_pooled']['difference']:+.4f}) NP={nr['np_pooled']['variant']:.4f} ({nr['np_pooled']['difference']:+.4f}) Env={nr['enveda_natural_products']['variant']:.4f}\n"
        f"    LODO d={d_show} nolib: L1(Env+TB)={l1['nolib']['variant']:.4f} ({l1['nolib']['difference']:+.4f}) | "
        f"L2(NP)={l2['nolib']['variant']:.4f} ({l2['nolib']['difference']:+.4f}) | L3(GNPS)={l3['nolib']['variant']:.4f} ({l3['nolib']['difference']:+.4f})\n"
        f"    LODO d={d_show} {ptag0}: L1 tw={l1[f'twins_{ptag0}']['variant']:.4f} ({l1[f'twins_{ptag0}']['difference']:+.4f}) nr={l1[f'noref_{ptag0}']['variant']:.4f} ({l1[f'noref_{ptag0}']['difference']:+.4f}) | "
        f"L2 tw={l2[f'twins_{ptag0}']['variant']:.4f} ({l2[f'twins_{ptag0}']['difference']:+.4f}) nr={l2[f'noref_{ptag0}']['variant']:.4f} ({l2[f'noref_{ptag0}']['difference']:+.4f})"
    )

    return {
        "config": {
            "ranker_names": list(ranker_names),
            "include_analogue": include_analogue,
            "include_duel": include_duel,
            "include_ppm": include_ppm,
            "include_library": include_library,
            "e180_clean": e180_clean,
        },
        "training_info": oof_info,
        "oof": oof_eval,
        "lodo": lodo_eval,
    }


def fit_production_artifact(
    dfs: dict[str, pd.DataFrame],
    meta: pd.DataFrame,
    rankers_by_ds: dict[str, dict[str, np.ndarray]],
    duel_feats_by_ds: dict[str, dict[str, np.ndarray]],
    ppm_feats_by_ds: dict[str, dict[str, np.ndarray]],
    ranker_names: Sequence[str],
    include_analogue: bool,
    include_duel: bool,
    include_ppm: bool,
    include_library: bool,
    e180_clean: bool,
    delta_max: float,
    library_promo_mode: str,
    library_cutoff: float,
    library_tie_band: float,
    seeds: Sequence[int],
    out_path: Path,
    alt_mix_prob: float = 0.35,
    lib_dropout_prob: float = 0.0,
    alt_val_blend: bool = True,
) -> dict:
    """Fit the final locked L=0 Linear ListNet artifact strictly on all 3,370 unseen dev fold 0-4 molecules!

    Uses 5-fold inner-validation early stopping (strictly excluding `fold == 'external_check'`) across
    `5 folds x len(seeds)` models and collapses the exact linear ensemble into ONE single standardized
    parameter vector `(weights, feat_mean, feat_std, feat_active)` (mathematically exact because L=0 is linear!).
    """
    if include_library:
        pk_tw, df_sl_all, _ = build_combined_shortlists(
            dfs, meta, ranker_names, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds,
            include_analogue=include_analogue, include_duel=include_duel, include_ppm=include_ppm,
            include_library=True, lib_mode="twins", e180_clean=e180_clean,
        )
        pk_nr, _, _ = build_combined_shortlists(
            dfs, meta, ranker_names, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds,
            include_analogue=include_analogue, include_duel=include_duel, include_ppm=include_ppm,
            include_library=True, lib_mode="noref", e180_clean=e180_clean,
        )
        lib_idx = tuple(pk_tw.feature_names.index(c) for c in pk_tw.feature_groups["library"])
        cfg = make_l0_config(
            alt_X_train=pk_nr.X, alt_mix_prob=float(alt_mix_prob), alt_val_blend=bool(alt_val_blend),
            lib_dropout_prob=float(lib_dropout_prob), lib_feature_indices=lib_idx,
        )
        pk_main = pk_tw
    else:
        pk_main, df_sl_all, _ = build_combined_shortlists(
            dfs, meta, ranker_names, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds,
            include_analogue=include_analogue, include_duel=include_duel, include_ppm=include_ppm,
            include_library=False, e180_clean=e180_clean,
        )
        cfg = make_l0_config()

    # Strictly dev folds 0-4 ONLY — ZERO external_check rows!
    f_arr = np.asarray([str(x) for x in pk_main.folds], dtype=object)
    dev04_idx = np.flatnonzero(np.isin(f_arr, ["0", "1", "2", "3", "4"]))
    assert not np.any(f_arr[dev04_idx] == "external_check")

    # Compute exact global dev 0-4 standardization stats (on molecules with answer in shortlist)
    tr_has_pos = pk_main.labels[dev04_idx].sum(axis=1) > 0.5
    use_all = dev04_idx[tr_has_pos]
    valid_feats = pk_main.X[use_all][pk_main.mask[use_all]]
    global_mean = valid_feats.mean(axis=0).astype(np.float64)
    global_raw_std = valid_feats.std(axis=0).astype(np.float64)
    global_active = (global_raw_std >= 1e-6).astype(np.float64)
    global_std = np.where(global_raw_std < 1e-6, 1.0, global_raw_std).astype(np.float64)

    # Train 5 inner-val folds (each training on 4 dev folds, early-stopping on the 5th dev fold) x len(seeds)
    # and collapse exact linear weights into raw feature space, then express in global standardized space!
    D = len(pk_main.feature_names)
    w_raw_acc = np.zeros(D, dtype=np.float64)
    n_models = 0
    epochs_used = []
    null_checks = []
    for vf in ("0", "1", "2", "3", "4"):
        tr_idx = np.flatnonzero(np.isin(f_arr, ["0", "1", "2", "3", "4"]) & (f_arr != vf))
        va_idx = np.flatnonzero(f_arr == vf)
        assert not np.any(f_arr[tr_idx] == "external_check")
        assert not np.any(f_arr[va_idx] == "external_check")
        for sd in seeds:
            cfg_s = SR.TrainConfig(**{**cfg.__dict__, "seed": int(sd) + int(vf) * 100})
            model, info = SR.train_setrank_model(pk_main, tr_idx, va_idx, cfg_s)
            p = SR.extract_linear_listnet_params(model)
            w_m = np.array([p["weights"][c] for c in pk_main.feature_names], dtype=np.float64)
            s_m = np.array([p["feat_std"][c] for c in pk_main.feature_names], dtype=np.float64)
            a_m = np.array([p["feat_active"][c] for c in pk_main.feature_names], dtype=np.float64)
            # Raw-space linear coefficient: w_raw = (w_m * a_m) / s_m (constant offset cancels identically in softmax & within-molecule ranking!)
            w_raw_acc += (w_m * a_m) / s_m
            epochs_used.append(int(info["best_epoch"]))
            n_models += 1
            if sd == seeds[0]:
                null_checks.append(SR.null_query_control(model, pk_main, va_idx, seed=2000 + int(vf)))

    w_raw_avg = w_raw_acc / float(n_models)
    # Re-express in global standardized coordinates: score(x) = sum_j w_std[j] * ((x[j] - global_mean[j]) / global_std[j]) * global_active[j]
    # Note: sum_j w_std[j] * (x[j] / global_std[j]) = sum_j w_raw_avg[j] * x[j] EXACTLY (modulo per-molecule constant)!
    w_std_final = w_raw_avg * global_std * global_active

    # Verify exact null-query collapse of the collapsed pure-NumPy artifact!
    listnet_params = {
        "feature_names": list(pk_main.feature_names),
        "weights": {c: round(float(v), 6) for c, v in zip(pk_main.feature_names, w_std_final)},
        "feat_mean": {c: round(float(v), 6) for c, v in zip(pk_main.feature_names, global_mean)},
        "feat_std": {c: round(float(v), 6) for c, v in zip(pk_main.feature_names, global_std)},
        "feat_active": {c: float(v) for c, v in zip(pk_main.feature_names, global_active)},
    }
    zero_scores = SR.score_linear_listnet(np.zeros((10, D), dtype=np.float32), pk_main.feature_names, listnet_params)
    assert float(zero_scores.max() - zero_scores.min()) == 0.0, "Collapsed artifact failed zeroed spread == 0.0!"

    # Build ranker checkpoint metadata matching pipeline/isomer_rank/weight_sets/ contract!
    ckpt_map = {
        "v2_a_clean": ("ranker_v2_clean.pt", "bf35a8ae9f2caee0b73c760e3510f15387375d248817537fd21e12a5ae6865ff"),
        "sim67": ("sim67.pt", "247494853ccace05007249fe83770eb0718d8dcb40142d7f6d3355951b9c93ac"),
        "sim67_timstof": ("sim67_timstof.pt", "6cb8772c4ddc562d4d7ec4f2f323f1bcc44d27bc8263ce255784fa350f0e66db"),
        "final30b": ("final30B.pt", "947dda5f617c20d124715e15040d1e50a3e6d3b7886e48b37f1ae2abd570c763"),
    }
    from pipeline.isomer_rank import scorers as SR_SC
    from pipeline.isomer_rank import weights as W

    r_files = [ckpt_map[rn][0] for rn in ranker_names]
    r_shas = [ckpt_map[rn][1] for rn in ranker_names]
    ens_sha = SR_SC.ensemble_sha256(r_shas)

    # Include full combiner-compatible shortlist/prior/scorer header so weight_sets/ tests stay 100% green
    # AND stage.py / kaggle_upload.py can read both shortlist parameters and the `listnet` block cleanly!
    base_0425 = combiner.resolve(DEFAULT_SET)
    artifact = {
        "a": float(base_0425["a"]),
        "lambda": float(base_0425["lambda"]),
        "b": float(base_0425["b"]),
        "c": float(base_0425["c"]),
        "f": float(base_0425["f"]),
        "l": float(base_0425["l"]),
        "an": float(base_0425["an"]),
        "q": float(base_0425["q"]),
        "shortlist": int(base_0425["shortlist"]),
        "adduct": base_0425["adduct"],
        "energy_ev": float(base_0425["energy_ev"]),
        "instrument": base_0425["instrument"],
        "glacier_sha256": base_0425["glacier_sha256"],
        "eps": float(base_0425["eps"]),
        "analogue_eps": float(base_0425["analogue_eps"]),
        "power": int(base_0425["power"]),
        "centring": base_0425["centring"],
        "analogue_form": base_0425["analogue_form"],
        "np_annotated": float(base_0425["np_annotated"]),
        "np_pubchem_only": float(base_0425["np_pubchem_only"]),
        "np_before_shortlist": bool(base_0425["np_before_shortlist"]),
        "npflag": float(base_0425["npflag"]),
        "npflag_before_shortlist": bool(base_0425["npflag_before_shortlist"]),
        "npobt": float(base_0425["npobt"]),
        "fragment_water": int(base_0425["fragment_water"]),
        "adduct_weights": "legacy",
        "adduct_weights_table": None,
        "ranker_files": r_files,
        "ranker_sha256s": r_shas,
        "ranker_sha256": ens_sha,
        "ranker_combine": "mean",
        "pooling": "weighted-mean",
        "listnet": {
            "version": "wave2_listnet_v1",
            "architecture": "L0_zero_identity_linear_listnet",
            "ranker_names": list(ranker_names),
            "ranker_files": r_files,
            "ranker_sha256s": r_shas,
            "include_analogue": bool(include_analogue),
            "include_duel": bool(include_duel),
            "include_ppm": bool(include_ppm),
            "include_library": bool(include_library),
            "e180_clean": bool(e180_clean),
            "stage_b": {
                "delta_max": None if math.isinf(delta_max) else float(delta_max),
                "center_prior": True,
                "stage_a_norm": "none",
            },
            "library_promotion": {
                "mode": library_promo_mode,
                "cutoff": float(library_cutoff),
                "tie_band": float(library_tie_band),
                "metric": "entropy",
                "cross_adduct": True,
                "min_matched_peaks": 2,
            },
            "glacier_routing": {
                "pos_checkpoint": "s3_arm3.pt",
                "pos_instrument": "timsTOF",
                "neg_checkpoint": "s2_neg.pt",
                "neg_instrument": "timsTOF",
                "neg_mode": "adduct_energy",
                "energy_match": True,
                "null_energy": "merge204060",
                "merge_mode": "bpi",
                "entropy_weight": 0.5,
            },
            "params": listnet_params,
            "n_params": int(D),
            "training_summary": {
                "n_dev_folds_0_4_molecules": int(len(dev04_idx)),
                "n_molecules_with_ans_in_shortlist": int(len(use_all)),
                "n_external_check_molecules_used": 0,
                "n_casmi_molecules_used": 0,
                "n_final_slice_t1_used": 0,
                "n_ensemble_folds_x_seeds": int(n_models),
                "alt_mix_prob": float(alt_mix_prob) if include_library else 0.0,
                "lib_dropout_prob": float(lib_dropout_prob) if include_library else 0.0,
                "alt_val_blend": bool(alt_val_blend) if include_library else False,
                "mean_best_epoch": round(float(np.mean(epochs_used)), 2),
                "null_query_max_spread": max(c["zeroed_max_logit_spread"] for c in null_checks),
                "null_query_all_passed": all(c["passed"] for c in null_checks),
            },
        },
        "provenance": {
            "written_by": "pipeline/results/wave2_listnet/scripts/eval_wave2_listnet.py",
            "date": time.strftime("%Y-%m-%d"),
            "what": (
                f"Wave 2 Clean Two-Stage Zero-Identity Linear ListNet (L=0, {D} params) + Stage B soft-capped prior "
                f"(delta_max={'inf' if math.isinf(delta_max) else delta_max:g}) + e180-clean library ({library_promo_mode}@{library_cutoff}) "
                f"with rankers {list(ranker_names)}, fitted strictly on 3,370 unseen dev fold 0-4 molecules (0 external_check, 0 CASMI)"
            ),
            "e180_only_keys_count": 180650,
            "decision": "locked on dev folds 0-4 before single external check on CASMI 2022 transfer & CASMI 2017",
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=1, ensure_ascii=False) + "\n")
    log(f"Wrote locked production artifact -> {out_path} ({out_path.stat().st_size:,} bytes, D={D} params)")
    return artifact


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out-json", default=str(ROOT / "pipeline" / "results" / "wave2_listnet" / "wave2_listnet_dev.json"))
    ap.add_argument("--skip-shortlist-check", action="store_true")
    # Optional locked artifact fitting mode (run AFTER reviewing Phase 1 ablation results!)
    ap.add_argument("--fit-locked", action="store_true", help="Fit and save the locked production JSON artifact on dev folds 0-4")
    ap.add_argument("--locked-rankers", nargs="+", default=["v2_a_clean", "sim67", "sim67_timstof", "final30b"])
    ap.add_argument("--locked-duel", action="store_true")
    ap.add_argument("--locked-ppm", action="store_true")
    ap.add_argument("--locked-lib", action="store_true")
    ap.add_argument("--locked-e180", action="store_true")
    ap.add_argument("--locked-delta", type=float, default=8.0)
    ap.add_argument("--locked-promo-mode", default="hybrid_exact", choices=("continuous", "hybrid_exact", "legacy_cutoff"))
    ap.add_argument("--locked-cutoff", type=float, default=0.85)
    ap.add_argument("--locked-tie-band", type=float, default=0.05)
    ap.add_argument("--locked-alt-mix", type=float, default=0.35)
    ap.add_argument("--locked-lib-dropout", type=float, default=0.0)
    ap.add_argument("--artifact-out", default=str(ROOT / "pipeline" / "isomer_rank" / "weight_sets" / "wave2_listnet_v2clean.json"))
    args = ap.parse_args()

    t_start = time.time()
    rng = np.random.default_rng(0)
    seed_list = [42 + 17 * i for i in range(max(1, int(args.seeds)))]

    log("Loading Phase 1 dev inputs (STRICTLY dev folds 0-4, ZERO CASMI)...")
    dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, e180_keys = load_dev_inputs()

    if args.fit_locked:
        art = fit_production_artifact(
            dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds,
            ranker_names=args.locked_rankers,
            include_analogue=True,
            include_duel=args.locked_duel,
            include_ppm=args.locked_ppm,
            include_library=args.locked_lib,
            e180_clean=args.locked_e180,
            delta_max=args.locked_delta,
            library_promo_mode=args.locked_promo_mode,
            library_cutoff=args.locked_cutoff,
            library_tie_band=args.locked_tie_band,
            seeds=seed_list,
            out_path=Path(args.artifact_out),
            alt_mix_prob=args.locked_alt_mix,
            lib_dropout_prob=args.locked_lib_dropout,
            alt_val_blend=True,
        )
        print("\n=== ALL LEARNED WEIGHTS (LOCKED PRODUCTION ARTIFACT) ===")
        w_map = art["listnet"]["params"]["weights"]
        for k, v in sorted(w_map.items(), key=lambda kv: -abs(kv[1])):
            print(f"  {k:40s}: {v:+.6f}")
        return

    # 1. Exact B0 (Wave 1 Champion 0.461) parity & isolated e180 filter check
    b0 = compute_b0_baselines(dfs, meta, rankers_by_ds)
    m_idx = meta.set_index("molecule_id")
    np_ids = m_idx.index[m_idx["dataset"].isin(NP_DATASETS)]
    env_ids = m_idx.index[m_idx["dataset"] == "enveda_natural_products"]
    for btag in ("B0_W1_0461", "B0_e180"):
        nl_rr = b0[btag]["nolib"][1]
        tw_rr = b0[btag]["twins"][1]
        nr_rr = b0[btag]["noref"][1]
        log(
            f"Baseline {btag:12s}: Dev={nl_rr.mean():.4f} (nolib) / {tw_rr.mean():.4f} (S5 tw) / {nr_rr.mean():.4f} (S5 nr) | "
            f"NP={nl_rr.reindex(np_ids).mean():.4f} / {tw_rr.reindex(np_ids).mean():.4f} / {nr_rr.reindex(np_ids).mean():.4f} | "
            f"Env={nl_rr.reindex(env_ids).mean():.4f} / {tw_rr.reindex(env_ids).mean():.4f} / {nr_rr.reindex(env_ids).mean():.4f}"
        )

    # Assert exact B0 parity against 0.461 Wave 1 Champion!
    assert abs(b0["B0_W1_0461"]["nolib"][1].mean() - 0.6603) < 0.0002, "B0 Dev nolib parity mismatch!"
    assert abs(b0["B0_W1_0461"]["twins"][1].mean() - 0.6799) < 0.0002, "B0 Dev S5 tw parity mismatch!"
    assert abs(b0["B0_W1_0461"]["noref"][1].mean() - 0.6099) < 0.0002, "B0 Dev S5 nr parity mismatch!"
    assert abs(b0["B0_W1_0461"]["nolib"][1].reindex(np_ids).mean() - 0.7243) < 0.0002, "B0 NP nolib parity mismatch!"

    results: dict = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": seed_list,
        "e180_only_keys": int(len(e180_keys)),
        "b0_baselines": {},
        "b0_e180_isolated_delta": {},
        "rungs": {},
    }
    for cond in ("nolib", "twins", "noref"):
        p0, rr0 = b0["B0_W1_0461"][cond]
        p1, rr1 = b0["B0_e180"][cond]
        results["b0_baselines"][cond] = evaluate_all_slices(meta, rr0, p0, rr0, p0, rng)
        results["b0_e180_isolated_delta"][cond] = evaluate_all_slices(meta, rr0, p0, rr1, p1, rng)
    log(
        f"Isolated zero-param e180 filter on B0: "
        f"S5 tw Dev={results['b0_e180_isolated_delta']['twins']['dev_pooled']['difference']:+.4f} "
        f"NP={results['b0_e180_isolated_delta']['twins']['np_pooled']['difference']:+.4f} | "
        f"S5 nr Dev={results['b0_e180_isolated_delta']['noref']['dev_pooled']['difference']:+.4f} "
        f"NP={results['b0_e180_isolated_delta']['noref']['np_pooled']['difference']:+.4f} "
        f"Env={results['b0_e180_isolated_delta']['noref']['enveda_natural_products']['difference']:+.4f}"
    )

    if not args.skip_shortlist_check:
        log("Checking v2_A_clean own top-100 shortlist recall & GLACIER store coverage on Enveda + TIMS Bench...")
        results["v2_shortlist_check"] = check_v2_own_shortlist_recall_and_coverage()
        log(f"Shortlist check: {json.dumps(results['v2_shortlist_check'])}")

    # 2. Additive Ablation Ladder (M1 -> M2a/M2b -> M3 -> M4 -> M5)
    log("=== RUNG M1: Baseline L=0 ListNet (sim67 + sim67_timstof + final30B + rich GLACIER + frag/loss/ana) ===")
    results["rungs"]["M1_base3_noana"] = evaluate_rung(
        "M1_base3_noana", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=("sim67", "sim67_timstof", "final30b"),
        include_analogue=False, include_duel=False, include_ppm=False, include_library=False,
        e180_clean=False, delta_list=(0.0, 8.0), seeds=seed_list, workers=args.workers, rng=rng,
    )
    results["rungs"]["M1_base3"] = evaluate_rung(
        "M1_base3", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=("sim67", "sim67_timstof", "final30b"),
        include_analogue=True, include_duel=False, include_ppm=False, include_library=False,
        e180_clean=False, delta_list=(0.0, 5.0, 8.0, float("inf")), seeds=seed_list, workers=args.workers, rng=rng,
    )

    log("=== RUNG M2a & M2b: Add clean v2_A_clean (4-ranker vs 3-ranker) ===")
    results["rungs"]["M2a_4ranker_v2"] = evaluate_rung(
        "M2a_4ranker_v2", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=("v2_a_clean", "sim67", "sim67_timstof", "final30b"),
        include_analogue=True, include_duel=False, include_ppm=False, include_library=False,
        e180_clean=False, delta_list=(0.0, 5.0, 8.0, float("inf")), seeds=seed_list, workers=args.workers, rng=rng,
    )
    results["rungs"]["M2b_3ranker_v2"] = evaluate_rung(
        "M2b_3ranker_v2", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=("v2_a_clean", "sim67", "final30b"),
        include_analogue=True, include_duel=False, include_ppm=False, include_library=False,
        e180_clean=False, delta_list=(0.0, 5.0, 8.0, float("inf")), seeds=seed_list, workers=args.workers, rng=rng,
    )

    # Pick best M2 by Dev folds 0-4 + NP + LODO-1/2 (also evaluate M3/M4 on the stronger M2)
    m2a_dev = results["rungs"]["M2a_4ranker_v2"]["oof"]["8"]["nolib"]["dev_folds_0_4"]["variant"]
    m2b_dev = results["rungs"]["M2b_3ranker_v2"]["oof"]["8"]["nolib"]["dev_folds_0_4"]["variant"]
    m2a_np = results["rungs"]["M2a_4ranker_v2"]["oof"]["8"]["nolib"]["np_folds_0_4"]["variant"]
    m2b_np = results["rungs"]["M2b_3ranker_v2"]["oof"]["8"]["nolib"]["np_folds_0_4"]["variant"]
    best_m2_key = "M2a_4ranker_v2" if (m2a_dev + m2a_np) >= (m2b_dev + m2b_np) else "M2b_3ranker_v2"
    best_m2_rankers = tuple(results["rungs"][best_m2_key]["config"]["ranker_names"])
    log(f"Best M2 candidate: {best_m2_key} ({best_m2_rankers}) [M2a dev04/np04={m2a_dev:.4f}/{m2a_np:.4f} vs M2b={m2b_dev:.4f}/{m2b_np:.4f}]")

    log("=== RUNG M3: Best M2 + Structure 2 top-15 Peak Duel + fidelity-gated interaction ===")
    results["rungs"]["M3_plus_duel"] = evaluate_rung(
        "M3_plus_duel", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=best_m2_rankers,
        include_analogue=True, include_duel=True, include_ppm=False, include_library=False,
        e180_clean=False, delta_list=(0.0, 8.0), seeds=seed_list, workers=args.workers, rng=rng,
    )

    # Strict anti-overfitting gate for M3: must improve/hold on NP, Dev, LODO-1, LODO-2
    def _passes_gate(cand_r: dict, ref_r: dict, dkey: str = "8") -> tuple[bool, dict]:
        diffs = {
            "dev_04": cand_r["oof"][dkey]["nolib"]["dev_folds_0_4"]["variant"] - ref_r["oof"][dkey]["nolib"]["dev_folds_0_4"]["variant"],
            "np_04": cand_r["oof"][dkey]["nolib"]["np_folds_0_4"]["variant"] - ref_r["oof"][dkey]["nolib"]["np_folds_0_4"]["variant"],
            "lodo1": cand_r["lodo"]["LODO1_pub_gnps_to_enveda_timsbench"][dkey]["nolib"]["variant"] - ref_r["lodo"]["LODO1_pub_gnps_to_enveda_timsbench"][dkey]["nolib"]["variant"],
            "lodo2": cand_r["lodo"]["LODO2_gnps_to_np_pooled"][dkey]["nolib"]["variant"] - ref_r["lodo"]["LODO2_gnps_to_np_pooled"][dkey]["nolib"]["variant"],
            "lodo3": cand_r["lodo"]["LODO3_np_to_gnps"][dkey]["nolib"]["variant"] - ref_r["lodo"]["LODO3_np_to_gnps"][dkey]["nolib"]["variant"],
        }
        # Require positive net gain on Dev & NP AND no degradation > -0.001 on LODO-1 or LODO-2
        ok = (
            diffs["dev_04"] >= 0.0005
            and diffs["np_04"] >= 0.0
            and diffs["lodo1"] >= -0.0010
            and diffs["lodo2"] >= -0.0010
        )
        return ok, {k: round(v, 4) for k, v in diffs.items()}

    keep_duel, duel_gate = _passes_gate(results["rungs"]["M3_plus_duel"], results["rungs"][best_m2_key])
    results["m3_gate"] = {"keep_duel": keep_duel, "deltas_vs_best_m2": duel_gate}
    log(f"M3 gate vs {best_m2_key}: keep_duel={keep_duel} | deltas={duel_gate}")
    ref_for_m4_key = "M3_plus_duel" if keep_duel else best_m2_key

    log("=== RUNG M4: Best {M2, M3} + Calibrated continuous MS1 precursor ppm error ===")
    results["rungs"]["M4_plus_ppm"] = evaluate_rung(
        "M4_plus_ppm", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=best_m2_rankers,
        include_analogue=True, include_duel=keep_duel, include_ppm=True, include_library=False,
        e180_clean=False, delta_list=(0.0, 8.0), seeds=seed_list, workers=args.workers, rng=rng,
    )
    keep_ppm, ppm_gate = _passes_gate(results["rungs"]["M4_plus_ppm"], results["rungs"][ref_for_m4_key])
    results["m4_gate"] = {"keep_ppm": keep_ppm, "deltas_vs_prev": ppm_gate}
    log(f"M4 gate vs {ref_for_m4_key}: keep_ppm={keep_ppm} | deltas={ppm_gate}")

    # Isolated zero-param e180 filter on best pre-M5 ListNet (no continuous library features yet!)
    log("=== RUNG M5_e180_only_filter: Isolated e180 filter on best pre-M5 ListNet ===")
    results["rungs"]["M5_prelib_e180"] = evaluate_rung(
        "M5_prelib_e180", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=best_m2_rankers,
        include_analogue=True, include_duel=keep_duel, include_ppm=keep_ppm, include_library=False,
        e180_clean=True, delta_list=(8.0,), seeds=seed_list, workers=args.workers, rng=rng,
    )

    # Full M5: 50% noref-dropout continuous library scoring with e180-clean library (AND raw-lib comparison!)
    # Compare ALL 4 promotion modes: M5_cont, M5_hyb85 (tb=0.05), M5_hyb90 (tb=0.05), M5_cut70 + delta_max in {5, 8, inf}!
    promo_grid = (
        ("continuous", "cont", 1.0, 0.0),
        ("hybrid_exact", "hyb85", 0.85, 0.05),
        ("hybrid_exact", "hyb90", 0.90, 0.05),
        ("legacy_cutoff", "cut70", 0.70, 0.0),
    )
    log("=== RUNG M5: e180-clean + 50% noref-dropout continuous library (comparing cont, hyb85, hyb90, cut70 & d in {5,8,inf}) ===")
    results["rungs"]["M5_e180_lib_bestM2"] = evaluate_rung(
        "M5_e180_lib_bestM2", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=best_m2_rankers,
        include_analogue=True, include_duel=keep_duel, include_ppm=keep_ppm, include_library=True,
        e180_clean=True, delta_list=(5.0, 8.0, float("inf")), promo_modes=promo_grid,
        seeds=seed_list, workers=args.workers, rng=rng,
    )
    # Also run M5 on the OTHER M2 ranker set (3-ranker vs 4-ranker) AND raw-lib (without e180) so comparison is 100% complete!
    other_m2_key = "M2b_3ranker_v2" if best_m2_key == "M2a_4ranker_v2" else "M2a_4ranker_v2"
    other_m2_rankers = tuple(results["rungs"][other_m2_key]["config"]["ranker_names"])
    results["rungs"]["M5_e180_lib_otherM2"] = evaluate_rung(
        f"M5_e180_lib_{other_m2_key}", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=other_m2_rankers,
        include_analogue=True, include_duel=keep_duel, include_ppm=keep_ppm, include_library=True,
        e180_clean=True, delta_list=(5.0, 8.0, float("inf")), promo_modes=promo_grid,
        seeds=seed_list, workers=args.workers, rng=rng,
    )
    results["rungs"]["M5_rawlib_bestM2"] = evaluate_rung(
        "M5_rawlib_bestM2", dfs, meta, rankers_by_ds, duel_feats_by_ds, ppm_feats_by_ds, b0,
        ranker_names=best_m2_rankers,
        include_analogue=True, include_duel=keep_duel, include_ppm=keep_ppm, include_library=True,
        e180_clean=False, delta_list=(8.0,), promo_modes=promo_grid,
        seeds=seed_list, workers=args.workers, rng=rng,
    )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=1) + "\n")
    log(f"Phase 1 Dev Ablation complete in {time.time() - t_start:.1f}s -> {out_p}")

    # Print crisp summary table of M5 promotion modes & delta_max
    print("\n=== M5 LIBRARY PROMOTION MODE & DELTA_MAX COMPARISON (e180-clean, OOF + LODO) ===")
    for rkey in ("M5_e180_lib_bestM2", "M5_e180_lib_otherM2"):
        r = results["rungs"][rkey]
        rnames = r["config"]["ranker_names"]
        print(f"\n--- {rkey} (rankers={rnames}, D={r['training_info']['n_params']}) ---")
        for dk in ("5", "8", "inf"):
            nl = r["oof"][dk]["nolib"]
            print(
                f"  d={dk:3s} | nolib: Dev={nl['dev_pooled']['variant']:.4f} ({nl['dev_pooled']['difference']:+.4f}) "
                f"NP={nl['np_pooled']['variant']:.4f} ({nl['np_pooled']['difference']:+.4f}) "
                f"Env={nl['enveda_natural_products']['variant']:.4f} PubOnly={nl['dev_pubchem_only']['variant']:.4f}"
            )
            for _pm, ptag, _c, _tb in promo_grid:
                tw = r["oof"][dk][f"twins_{ptag}"]
                nr = r["oof"][dk][f"noref_{ptag}"]
                l1 = r["lodo"]["LODO1_pub_gnps_to_enveda_timsbench"][dk]
                l2 = r["lodo"]["LODO2_gnps_to_np_pooled"][dk]
                print(
                    f"    {ptag:6s} | S5_tw: Dev={tw['dev_pooled']['variant']:.4f} ({tw['dev_pooled']['difference']:+.4f}) "
                    f"NP={tw['np_pooled']['variant']:.4f} ({tw['np_pooled']['difference']:+.4f}) Env={tw['enveda_natural_products']['variant']:.4f} "
                    f"| S5_nr: Dev={nr['dev_pooled']['variant']:.4f} ({nr['dev_pooled']['difference']:+.4f}) "
                    f"NP={nr['np_pooled']['variant']:.4f} ({nr['np_pooled']['difference']:+.4f}) Env={nr['enveda_natural_products']['variant']:.4f} "
                    f"| L1_nr={l1[f'noref_{ptag}']['variant']:.4f} ({l1[f'noref_{ptag}']['difference']:+.4f}) "
                    f"L2_nr={l2[f'noref_{ptag}']['variant']:.4f} ({l2[f'noref_{ptag}']['difference']:+.4f})"
                )


if __name__ == "__main__":
    main()
