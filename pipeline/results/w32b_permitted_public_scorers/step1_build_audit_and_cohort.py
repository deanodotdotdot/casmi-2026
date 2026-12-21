#!/usr/bin/env python3
"""Step 1 (0.0 CU): Compliance/provenance audit of the 5 permitted public models + clean zero-shot/OOF cohort builder.

Strictly audits ONLY the 5 explicitly permitted, documented-training-code models from w18d Section 5:
  1. dmitriigluzdov/casmi26-fold-safe-fpnet
  2. taeyangg4/casmi26-fr3to25-clean
  3. sanpier/casmi-spectrum-model-v1
  4. ishankarnick/casmi-scorer-x1full
  5. popwenman/casmi26-scorer-train-v80

ZERO CASMI reads, ZERO sealed_1_3 reads, ZERO untrusted pickle loads (weights_only=True enforced).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.evaluation import organizer_identity as OI  # noqa: E402
from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, DEV_FOLDS, KEY_COLS  # noqa: E402
from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import scorers as rank_scorers  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.orth_anacross import prod_scorer as PS  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w15_ma1a_combiner_v2.eval_ma1a_combiner_v2 import _zscore_per_mol  # noqa: E402
from pipeline.results.w18_c2a_full16_w13c1.eval_up16_pooling import (  # noqa: E402
    PoolPolicy,
    pool_per_scan_scores,
    reconstruct_anacross_per_scan,
)
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DL_DIR = OUT / "w32b_permitted_public_scorers" / "downloads"
COHORT_DIR = OUT / "w32b_permitted_public_scorers" / "cohort"
OUT_RES_DIR = ROOT / "pipeline" / "results" / "w32b_permitted_public_scorers"

UP16_PACK_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
UP16_SCORED_DIR = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
FIORA_V2_PQ = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")
FIORA_G3_PQ = Path("/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out/full/dev04_scores_full_best.parquet")
METASCI_EVAL_DIR = Path("/home/dean/mass-spec-w18d-public-nb-audit/build/w18d_public_nb_audit/eval_sets/metasci")
METASCI_OURS_DIR = Path("/home/dean/mass-spec-w18d-public-nb-audit/build/w18d_public_nb_audit/preds/preds/ours/w18_c2a_full16_lse/metasci__noref")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fr_is_val_key(k: str) -> bool:
    """Exact 4% validation split hash from taeyangg4/fr_train_clean_v1.py (SEED=20261113, VAL_PCT=4)."""
    return int(hashlib.sha256(f"{20261113 + 2}:{k}".encode()).hexdigest()[:16], 16) % 100 < 4


def audit_checkpoints() -> dict[str, Any]:
    """Verify safe weights_only=True load, SHA-256, param counts, and file formats for all 5 models."""
    specs = {
        "fpnet_fold_safe": {
            "slug": "dmitriigluzdov/casmi26-fold-safe-fpnet",
            "license": "other (competition data terms non-commercial w/ attribution; training/eval scripts Apache-2.0)",
            "training_code_files": ["train_fivefold.py", "train_fpnet.py", "make_split.py"],
            "architecture_code_source": "ahmedberatozer/casmi26-v3-models/code/casmi/fpnet.py (SHA-256 0ea6e372...)",
            "checkpoints": [DL_DIR / f"fpnet/fpnet_fold{k}.pt" for k in range(5)],
            "sd_key": "model",
            "has_pickle_files": False,
            "architecture": "8-layer Pre-LN Transformer (d=512, 8 heads, 160 peaks, multi-scale sinusoidal m/z + NL + prec + CE, 60-adduct emb) -> 10,226-bit composite FP logits (ECFP4/6 + FCFP4 + RDK6 + AP + TT + MACCS) + 10-element head; linear dot-product scoring f @ z",
            "training_data": "Competition train.parquet ONLY (275,810 rows); each fold k holds out ~55.1k identity-disjoint fold-k structures AND ALL 250 enveda-np-examples natural products (panel_training_overlap=0 verified)",
        },
        "fr3to25_clean": {
            "slug": "taeyangg4/casmi26-fr3to25-clean",
            "license": "CC-BY-NC-SA-4.0",
            "training_code_files": ["fr_train_clean_v1.py", "fragfeat.py", "model.py"],
            "architecture_code_source": "Bundled fragfeat.py + model.py (from agentili/casmi26-fr-reranker-blend, architecture only)",
            "checkpoints": [DL_DIR / "fr3to25/fr_model.pt"],
            "sd_key": "state",
            "has_pickle_files": False,
            "architecture": "FRNet: 5-layer GINE GNN (d=128) over Numba 1-cut/2-cut combinatorial fragment-annotated molecular graph + 2-layer Peak Transformer (48 merged peaks) + 12 global fragment-explanation features",
            "training_data": "Competition train.parquet ONLY (254,971 train queries = 96%; 10,812 val queries = 4% held out by SHA-256 hash of metric IK14); negatives from train + public structure DBs (COCONUT/LOTUS/PubChemLite/ChEBI/LIPID MAPS/NPAtlas); includes 98.2% of enveda-np-examples and 100% of TIMS Bench train-library copies",
        },
        "sanpier_v1": {
            "slug": "sanpier/casmi-spectrum-model-v1",
            "license": "apache-2.0",
            "training_code_files": ["train.py", "prepare.py", "model.py", "features.py", "inference.py"],
            "architecture_code_source": "Bundled model.py + features.py (Apache-2.0)",
            "checkpoints": [
                DL_DIR / "sanpier_v1/casmi_spectrum_model_v1/best_validation_model.pt",
                DL_DIR / "sanpier_v1/casmi_spectrum_model_v1/final_model.pt",
            ],
            "sd_key": "state_dict",
            "has_pickle_files": False,
            "architecture": "SpectrumCandidateModel: 3-layer Pre-LN Transformer (d=192, 6 heads, 96 peaks, 10-octave Fourier m/z & NL, 11-class adduct emb) + 2-layer Morgan-2048 MLP; score = cos(Z,M)/0.1 + 2.0*(P@F)/2048",
            "training_data": "Competition train.parquet ONLY (2,430,327 accepted spectra / 273,833 identities; external_paths=[]). best_validation_model.pt: 16 epochs on 90% split (27,383 held-out val identities); final_model.pt: 16 epochs refit on 100% of train.parquet (includes 100% of enveda-np-examples & TIMS Bench train copies)",
        },
        "popwenman_v80": {
            "slug": "popwenman/casmi26-scorer-train-v80",
            "license": "Public Kaggle kernel output using sanpier/casmi-spectrum-model-v1 (Apache-2.0) + competition train.parquet",
            "training_code_files": ["casmi26-scorer-train-v80.py (reproduces kit train.py with epochs=80, early stop ep 52)"],
            "architecture_code_source": "sanpier/casmi-spectrum-model-v1 (Apache-2.0)",
            "checkpoints": [
                DL_DIR / "v80/casmi_spectrum_model_ours_v80/best_validation_model.pt",
                DL_DIR / "v80/casmi_spectrum_model_ours_v80/final_model.pt",
            ],
            "sd_key": "state_dict",
            "has_pickle_files": False,
            "architecture": "Identical to sanpier_v1 (SpectrumCandidateModel, 2.96M params), trained 52 epochs (val MRR 0.6603 vs 0.4844 for v1) then refit 52 epochs on 100% of train.parquet",
            "training_data": "Competition train.parquet ONLY (external_paths=[]). Same seed=20261023 90/10 split for best_validation_model.pt; 100% of train.parquet for final_model.pt",
        },
        "ishankarnick_x1full": {
            "slug": "ishankarnick/casmi-scorer-x1full",
            "license": "CC-BY-NC-SA-4.0",
            "training_code_files": [
                "NO .py bundled inside dataset (references deleted bgunshui/casmi26-scorer-train-public wrapper around sanpier/casmi-spectrum-model-v1; ships config_used.json + refit_history.json + training_result.json)"
            ],
            "architecture_code_source": "sanpier/casmi-spectrum-model-v1 (Apache-2.0)",
            "checkpoints": [DL_DIR / "x1full/final_model.pt"],
            "sd_key": "state_dict",
            "has_pickle_files": False,
            "architecture": "Identical to sanpier_v1 (SpectrumCandidateModel, 2.96M params), trained 210 epochs (model_seed=1) directly on 100% of train.parquet (no validation checkpoint shipped)",
            "training_data": "Competition train.parquet ONLY (external_paths=[] per config_used.json); 210 epochs on 100% of train identities (includes 100% of enveda-np-examples & TIMS Bench train copies; NO holdout checkpoint)",
        },
    }

    out: dict[str, Any] = {}
    for mkey, info in specs.items():
        ck_records = []
        total_bytes = 0
        all_safe = True
        for p in info["checkpoints"]:
            assert p.is_file(), f"Missing checkpoint: {p}"
            sz = p.stat().st_size
            total_bytes += sz
            sha = _sha256(p)
            try:
                ck = torch.load(p, map_location="cpu", weights_only=True)
                sd = ck[info["sd_key"]]
                nparams = int(sum(t.numel() for t in sd.values() if isinstance(t, torch.Tensor)))
                dtypes = sorted({str(t.dtype) for t in sd.values() if isinstance(t, torch.Tensor)})
                safe = True
                err = None
            except Exception as e:
                nparams, dtypes, safe, err = 0, [], False, repr(e)
                all_safe = False
            ck_records.append({
                "file": p.name,
                "bytes": sz,
                "mb": round(sz / 1e6, 2),
                "sha256": sha,
                "weights_only_safe": safe,
                "n_params": nparams,
                "dtypes": dtypes,
                "error": err,
            })
        out[mkey] = {
            **{k: v for k, v in info.items() if k not in ("checkpoints", "sd_key")},
            "total_checkpoint_mb": round(total_bytes / 1e6, 2),
            "all_weights_only_safe": all_safe,
            "checkpoints": ck_records,
        }
    return out


def build_base_0501_dev04() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reconstruct exact `base_0501` (`combiner_v2 + w13 + F7-AnaCross + LSE + FIORA v2`) on dev04_cube."""
    dev_ds = sorted(DEV_DATASET_HASHES.keys())
    DC.assert_no_casmi(dev_ds)
    ds_filt = [("dataset", "in", dev_ds)]

    mols = pq.read_table(
        INPUTS / "dev04_cube" / "molecules.parquet",
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS)), ("dataset", "in", dev_ds)],
    ).to_pandas().reset_index(drop=True)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    n_mol = len(mols)
    want_mids = set(mols["molecule_id"].astype(str).tolist())

    _log("Loading up16 per-scan channels + FIORA v2 + FIORA-G3...")
    sl_df = pd.read_parquet(UP16_PACK_DIR / "up16_shortlist.parquet")
    scans_df = pd.read_parquet(UP16_PACK_DIR / "up16_scans_meta.parquet").sort_values("scan_global_id").reset_index(drop=True)
    pidx = pd.read_parquet(UP16_SCORED_DIR / "pair_index.parquet")
    ps_e4 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_ens4.parquet")
    ps_fl = pd.read_parquet(UP16_SCORED_DIR / "per_scan_flare.parquet")
    ps_w13 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_w13c1.parquet")
    ps_g2 = pd.read_parquet(UP16_SCORED_DIR / "per_scan_glacier_v2.parquet")
    ana_arr, _ = reconstruct_anacross_per_scan(UP16_PACK_DIR, UP16_SCORED_DIR, pidx)
    ana_arr = ana_arr.astype(np.float64)

    sl_by_mol = {int(mi): g["cand_row_idx"].to_numpy(np.int32) for mi, g in sl_df.sort_values(["mol_idx", "cand_row_idx"]).groupby("mol_idx", sort=True)}
    sc_by_mol = {int(mi): g["scan_global_id"].to_numpy(np.int32) for mi, g in scans_df.sort_values(["mol_idx", "scan_idx"]).groupby("mol_idx", sort=True)}
    mol_slices, cur = [], 0
    for mi in sorted(set(sl_by_mol) & set(sc_by_mol)):
        c_rows, sgids = sl_by_mol[mi], sc_by_mol[mi]
        mol_slices.append((mi, cur, len(c_rows), c_rows, sgids))
        cur += len(sgids) * len(c_rows)
    n_cands = len(sl_df)

    fiora_df = pq.read_table(
        FIORA_V2_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_entropy", "fiora_u16_hybrid"],
    ).to_pandas()
    fg3_df = pq.read_table(
        FIORA_G3_PQ,
        columns=["dataset", "molecule_id", "key", "orig_row", "fg3_u16_hybrid", "fg3_u16_entropy"],
    ).to_pandas()

    base = pq.read_table(INPUTS / "dev04_cube" / "base_candidates.parquet", filters=ds_filt).to_pandas()
    base = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)
    ch_ic = pq.read_table(INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet", filters=ds_filt).to_pandas()
    ch_lib = pq.read_table(INPUTS / "dev04_cube" / "channels" / "lib_t1a.parquet", filters=ds_filt).to_pandas()

    sl_full = sl_df.merge(
        base[[*KEY_COLS, "prior", "formula_llr_fix3", "raw_frag_v2", "raw_loss_v2", "raw_ana", "lib_noref_hg", "lib_twins_hg"]],
        on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(
        ch_ic[[*KEY_COLS, "iceberg_hybrid"]], on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(
        fiora_df, on=list(KEY_COLS), how="left", validate="one_to_one",
    ).merge(
        fg3_df, on=list(KEY_COLS), how="left", validate="one_to_one",
    )

    # Also merge lib_t1a columns if available
    lib_keep = [c for c in ("lib_t1a_noref_exact", "lib_t1a_twins_exact", "lib_t1a_noref_any", "lib_t1a_twins_any") if c in ch_lib.columns]
    if lib_keep:
        sl_full = sl_full.merge(ch_lib[[*KEY_COLS, *lib_keep]], on=list(KEY_COLS), how="left", validate="one_to_one")

    s_mol = sl_full["mol_idx"].to_numpy(dtype=np.int64)
    ic_sl = sl_full["iceberg_hybrid"].to_numpy(dtype=np.float64)

    POLICIES = {
        "up16_unif": PoolPolicy("up16_unif", adduct_tier="uniform"),
        "up16_fe": PoolPolicy("up16_fe", adduct_tier="formate_equal"),
        "up16_fe_lse010": PoolPolicy("up16_fe_lse010", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.10),
        "up16_fe_lse015": PoolPolicy("up16_fe_lse015", adduct_tier="formate_equal", agg_mode="lse", lse_tau=0.15),
        "up16_fe_lse100": PoolPolicy("up16_fe_lse100", adduct_tier="formate_equal", agg_mode="lse", lse_tau=1.00),
    }
    rk_arrays = [ps_e4[k].to_numpy(np.float64) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")]
    rk_v = rank_scorers.combine_checkpoint_cosines(
        [pool_per_scan_scores(a, scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse010"]) for a in rk_arrays],
        s_mol, mode="zscore_mean",
    )
    g2_v = pool_per_scan_scores(ps_g2["g2_hybrid"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_unif"])
    f1_v = pool_per_scan_scores(ps_fl["flare_v1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse015"])
    f2_v = pool_per_scan_scores(ps_fl["flare_v2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse010"])
    wh2 = pool_per_scan_scores(ps_w13["w13_h2"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe"])
    wh1 = pool_per_scan_scores(ps_w13["w13_h1"].to_numpy(np.float64), scans_df, mol_slices, n_cands, POLICIES["up16_fe"])
    ana_v = pool_per_scan_scores(ana_arr, scans_df, mol_slices, n_cands, POLICIES["up16_fe_lse100"])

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
    zh2 = _zscore_per_mol(wh2, s_mol, n_mol)
    zh1 = _zscore_per_mol(wh1, s_mol, n_mol)
    ana_cov = np.isfinite(ana_v)
    ana_pot = np.where(ana_cov, ana_v, 0.0)

    g2_fiora, _ = blend_fiora_into_glacier_slot(
        g2_v, sl_full["fiora_u16_hybrid"].to_numpy(np.float64),
        s_mol, np.arange(n_cands, dtype=np.int64), n_mol, 0.14, fill_na_k=True,
    )
    base_anchor = b_w * np.nan_to_num(rk_v, nan=0.0) + np.where(np.isfinite(g2_fiora), c_w * g2_fiora, 0.0)
    sp_cv2, _ = scv2.apply_combiner(
        cv2_ship, s_mol, np.arange(n_cands, dtype=np.int64), n_mol,
        {"ranker": rk_v, "glacier": g2_fiora, "flare_v1": f1_v, "flare_v2": f2_v, "iceberg": ic_sl},
        base_anchor, regimes,
    )
    sp_w13, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, zh2, zh1, s_mol, n_mol, weight=0.015, h1_frac=0.25)
    sp_out, _ = PS.blend(sp_w13 + fla_sl, ana_pot, s_mol, 0.25, mode="raw", covered=ana_cov)
    sp_0501 = sp_out - fla_sl  # spectral score before fla_sl, exact match to judge_lse_fiora_hook.py!

    prior_sl = np.nan_to_num(sl_full["prior"].to_numpy(np.float64), nan=0.0)
    fllr_sl = np.nan_to_num(sl_full["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
    tot_0501_nolib = prior_sl + a_w * fllr_sl + fla_sl + sp_0501

    sl_full["sp_0501"] = sp_0501.astype(np.float64)
    sl_full["tot_0501_nolib"] = tot_0501_nolib.astype(np.float64)
    sl_full["non_sp_0501"] = (prior_sl + a_w * fllr_sl + fla_sl).astype(np.float64)
    sl_full["flare_v2"] = f2_v.astype(np.float64)
    sl_full["ranker_ens4"] = rk_v.astype(np.float64)
    sl_full["glacier_v2"] = g2_v.astype(np.float64)
    sl_full["anacross"] = ana_v.astype(np.float64)

    # Sanity-check Enveda & TIMS Bench nolib MRR@25!
    for ds_nm in ("enveda_natural_products", "timsbench_plant_standards"):
        sub = sl_full[sl_full["dataset"] == ds_nm]
        mrrs = []
        for _, g in sub.groupby("molecule_id"):
            o = np.argsort(-g["tot_0501_nolib"].to_numpy(float), kind="mergesort")
            ans_pos = np.flatnonzero(g["is_answer"].to_numpy(bool)[o])
            mrrs.append(1.0 / (ans_pos[0] + 1) if len(ans_pos) and ans_pos[0] < 25 else 0.0)
        _log(f"Sanity base_0501 nolib {ds_nm} (n={len(mrrs)}): MRR@25={np.mean(mrrs):.5f}")

    return mols, sl_full, scans_df


def main() -> None:
    t0 = time.perf_counter()
    COHORT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_RES_DIR.mkdir(parents=True, exist_ok=True)

    _log("=== 1. Auditing all 5 permitted public models ===")
    ckpt_audit = audit_checkpoints()

    # Load exact training-split reference tables
    sp_mol = pd.read_parquet(DL_DIR / "sanpier_v1/casmi_spectrum_model_v1/molecules.parquet")
    sp_all = set(sp_mol["key"].astype(str))
    sp_tr = set(sp_mol.loc[sp_mol["split"] == "train", "key"].astype(str))
    sp_val = set(sp_mol.loc[sp_mol["split"] == "validation", "key"].astype(str))

    fp_st = pd.read_parquet(DL_DIR / "fpnet/structures.parquet")
    fp_all_keys = set(fp_st["scorer_key"].dropna().astype(str)) | set(fp_st["inchikey14"].dropna().astype(str))
    fp_np_mask = fp_st["libs"].astype(str).str.contains("enveda-np-examples", na=False)
    fp_np_groups = set(fp_st.loc[fp_np_mask, "identity_group"].dropna())
    fp_np_keys = (
        set(fp_st.loc[fp_st["identity_group"].isin(fp_np_groups), "scorer_key"].dropna().astype(str))
        | set(fp_st.loc[fp_st["identity_group"].isin(fp_np_groups), "inchikey14"].dropna().astype(str))
    )
    # Non-e180 train structures (for S0-2 real_non_e180 DiD!)
    fp_non_e180_mask = fp_st["libs"].astype(str).apply(
        lambda s: any(lib.strip() and lib.strip() != "enveda-180" for lib in s.replace(";", ",").split(","))
    )
    train_real_non_e180_keys = (
        set(fp_st.loc[fp_non_e180_mask, "scorer_key"].dropna().astype(str))
        | set(fp_st.loc[fp_non_e180_mask, "inchikey14"].dropna().astype(str))
    )
    train_all_keys = fp_all_keys | sp_all

    sk_to_fold = dict(zip(fp_st["scorer_key"].astype(str), fp_st["fold_identity"].astype(int)))
    ik_to_fold = dict(zip(fp_st["inchikey14"].astype(str), fp_st["fold_identity"].astype(int)))

    # Check final_slice_t1.txt overlap (lookup only, zero eval)
    fst1_ids = {l.strip() for l in (ROOT / "legacy-pipeline/benchmark/frozen/final_slice_t1.txt").read_text().splitlines() if l.strip() and not l.startswith("#")}
    t1a = pd.read_parquet(INPUTS / "benchmark/tier1_answers.parquet")
    fst1_iks = set(t1a.loc[t1a.iloc[:, 0].astype(str).isin(fst1_ids), "inchikey14"].dropna().astype(str))
    fst1_overlap = {
        "n_final_slice_t1_keys": len(fst1_iks),
        "in_competition_train_parquet_sanpier": len(fst1_iks & sp_all),
        "in_competition_train_parquet_fpnet": len(fst1_iks & fp_all_keys),
        "note": "final_slice_t1.txt is a held-out benchmark subset of competition train.parquet itself; every public model trained on competition train.parquet includes these structures (never used for evaluation or tuning here).",
    }

    _log("=== 2. Building base_0501 on dev04_cube (ZERO CASMI) ===")
    mols, sl_full, scans_df = build_base_0501_dev04()

    # Load S_sel scaffold_group_id map for official S0-2 exposure DiD!
    U_sel = OS.load_dev04_universe(population="sel", exclude_inspected=True)
    sel_mids = set(U_sel.molecules["molecule_id"].astype(str))
    mol_scaf_map = dict(zip(U_sel.molecules["molecule_id"].astype(str), U_sel.molecules["scaffold_group_id"].astype(str)))

    # Map answer key per dev04 molecule: ALWAYS load from evaluation/*/answers.parquet first so shortlist-miss mols get their true key!
    ans_rows = sl_full[sl_full["is_answer"].astype(bool)].drop_duplicates(["dataset", "molecule_id"])
    ans_key_map = dict(zip(zip(ans_rows["dataset"], ans_rows["molecule_id"].astype(str)), ans_rows["key"].astype(str)))
    has_ans_in_sl = set(ans_key_map.keys())
    for ds_nm in sorted(DEV_DATASET_HASHES.keys()):
        aps = sorted((INPUTS / "evaluation" / ds_nm).rglob("answers.parquet"))
        if aps:
            adf = pd.read_parquet(aps[0])
            mid_col = "molecule_id" if "molecule_id" in adf.columns else "case_id"
            key_col = next(c for c in ("metric_key", "canonical_key", "key", "plain_ik14", "inchikey14") if c in adf.columns)
            for mid, k in zip(adf[mid_col], adf[key_col]):
                if (ds_nm, str(mid)) not in ans_key_map and pd.notna(k):
                    ans_key_map[(ds_nm, str(mid))] = str(k)
    mols["ans_key"] = [ans_key_map.get((d, str(m)), "") for d, m in zip(mols["dataset"], mols["molecule_id"])]
    mols["has_answer_in_shortlist"] = [(d, str(m)) in has_ans_in_sl for d, m in zip(mols["dataset"], mols["molecule_id"])]
    mols["in_shortlist_pool"] = mols["molecule_id"].astype(str).isin(set(sl_full["molecule_id"].astype(str)))
    mols["in_s_sel"] = mols["molecule_id"].astype(str).isin(sel_mids)
    mols["scaffold_group_id"] = mols["molecule_id"].astype(str).map(mol_scaf_map).fillna("mol_" + mols["molecule_id"].astype(str))

    # Tag exact per-model exposure on every dev04 molecule (only valid non-empty ans_key)
    mols["in_train_pq"] = [bool(k) and (k in train_all_keys) for k in mols["ans_key"]]
    mols["sp_is_val"] = [bool(k) and (k in sp_val) for k in mols["ans_key"]]
    mols["sp_is_unseen_val_model"] = [bool(k) and (k not in sp_tr) for k in mols["ans_key"]]
    mols["fr_is_val"] = [bool(k) and (k in train_all_keys) and fr_is_val_key(k) for k in mols["ans_key"]]
    mols["fr_is_unseen"] = [bool(k) and ((k not in train_all_keys) or fr_is_val_key(k)) for k in mols["ans_key"]]
    mols["fp_is_np_excl"] = [bool(k) and (k in fp_np_keys) for k in mols["ans_key"]]
    mols["fp_oof_fold"] = [
        -1 if (not k or k not in fp_all_keys or k in fp_np_keys) else int(sk_to_fold.get(k, ik_to_fold.get(k, 0)))
        for k in mols["ans_key"]
    ]
    # Exact OOF fold to run: if fp_oof_fold == -1 (completely unseen by ALL 5 folds!), use fold 0 as single-fold OOF and also run ens5!
    mols["fp_eval_fold"] = np.where(mols["fp_oof_fold"] >= 0, mols["fp_oof_fold"], 0)

    # Select our comprehensive, deterministic ~620-mol dev04 benchmark cohort
    rng = np.random.default_rng(20261213)
    pool_mols = mols[mols["in_shortlist_pool"] & (mols["ans_key"].str.len() > 0)].copy()
    selected_idx: set[int] = set()

    # (a) ALL Enveda (168) + ALL TIMS Bench (17)
    for ds_nm in ("enveda_natural_products", "timsbench_plant_standards"):
        selected_idx.update(pool_mols.index[pool_mols["dataset"] == ds_nm].tolist())
    # (b) ALL fr3to25 4% held-out validation molecules across PubNP + GNPS (that have answer in shortlist + full fr_val)
    selected_idx.update(pool_mols.index[pool_mols["fr_is_val"]].tolist())
    # (c) ALL molecules truly absent from train.parquet
    selected_idx.update(pool_mols.index[~pool_mols["in_train_pq"]].tolist())
    # (d) ALL PubNP in sanpier/v80 10% validation holdout (~92) + 120 stratified GNPS sp_val (60 pubchem_only + 60 annotated)
    selected_idx.update(pool_mols.index[(pool_mols["dataset"] == "public_natural_products") & pool_mols["sp_is_val"]].tolist())
    gnps_spv_pc = pool_mols.index[(pool_mols["dataset"] == "gnps_timstof_stress") & pool_mols["sp_is_val"] & pool_mols["pubchem_only"].astype(bool)].tolist()
    gnps_spv_an = pool_mols.index[(pool_mols["dataset"] == "gnps_timstof_stress") & pool_mols["sp_is_val"] & (~pool_mols["pubchem_only"].astype(bool))].tolist()
    selected_idx.update(rng.choice(sorted(gnps_spv_pc), size=min(60, len(gnps_spv_pc)), replace=False).tolist())
    selected_idx.update(rng.choice(sorted(gnps_spv_an), size=min(60, len(gnps_spv_an)), replace=False).tolist())
    # (e) Additional 200 stratified S_sel molecules across PubNP + GNPS annotated + GNPS pubchem_only for strong S0-2 DiD & pubchem_only power
    for ds_nm, pc_flag, want_n in [
        ("public_natural_products", False, 70),
        ("gnps_timstof_stress", True, 80),
        ("gnps_timstof_stress", False, 50),
    ]:
        cand_idx = sorted(
            set(pool_mols.index[(pool_mols["dataset"] == ds_nm) & (pool_mols["pubchem_only"].astype(bool) == pc_flag) & pool_mols["in_s_sel"]].tolist())
            - selected_idx
        )
        if cand_idx:
            selected_idx.update(rng.choice(cand_idx, size=min(want_n, len(cand_idx)), replace=False).tolist())

    cohort_mols = pool_mols.loc[sorted(selected_idx)].copy().reset_index(drop=True)
    cohort_mid_set = set(zip(cohort_mols["dataset"], cohort_mols["molecule_id"].astype(str)))
    cohort_sl = sl_full[
        [ (d, str(m)) in cohort_mid_set for d, m in zip(sl_full["dataset"], sl_full["molecule_id"]) ]
    ].copy().reset_index(drop=True)

    # Tag candidate-level exposure (for S0-2 exposure DiD!) + Tanimoto-to-answer bins!
    ck14 = cohort_sl["key"].astype(str).str[:14]
    cohort_sl["cand_in_train_all"] = ck14.isin(train_all_keys)
    cohort_sl["cand_in_real_non_e180"] = ck14.isin(train_real_non_e180_keys)
    cohort_sl["cand_in_sp_tr"] = ck14.isin(sp_tr)
    cohort_sl["cand_in_fp_fold0_tr"] = ck14.isin(fp_all_keys) & (~ck14.isin(fp_np_keys)) & (~ck14.isin(set(fp_st.loc[fp_st["fold_identity"] == 0, "scorer_key"].astype(str)) | set(fp_st.loc[fp_st["fold_identity"] == 0, "inchikey14"].astype(str))))
    cohort_sl["scaffold_group_id"] = cohort_sl["molecule_id"].astype(str).map(
        dict(zip(cohort_mols["molecule_id"].astype(str), cohort_mols["scaffold_group_id"]))
    )

    _log(f"Computing Tanimoto-to-answer bins for {len(cohort_sl):,} dev04 cohort candidate rows...")
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _get_fp(smi: str):
        f = fp_cache.get(smi)
        if f is None and smi not in fp_cache:
            m = Chem.MolFromSmiles(str(smi))
            f = mgen.GetFingerprint(m) if m is not None else None
            fp_cache[smi] = f
        return f

    tani = np.zeros(len(cohort_sl), dtype=np.float32)
    smis_arr = cohort_sl["smiles"].astype(str).to_numpy()
    ans_arr = cohort_sl["is_answer"].to_numpy(bool)
    for (_, _), grp in cohort_sl.groupby(["dataset", "molecule_id"], sort=False):
        idxs = grp.index.to_numpy()
        a_pos = idxs[ans_arr[idxs]]
        if not len(a_pos):
            continue
        afp = _get_fp(smis_arr[a_pos[0]])
        if afp is None:
            continue
        for r in idxs:
            rfp = _get_fp(smis_arr[r])
            if rfp is not None:
                tani[r] = DataStructs.TanimotoSimilarity(afp, rfp)
    cohort_sl["tani_to_ans"] = tani
    cohort_sl["tbin"] = pd.cut(tani, bins=[-0.01, 0.3, 0.5, 0.7, 1.01], labels=False).astype(int)

    # Filter up16_scans_full to cohort molecules
    scans_full = pd.read_parquet(UP16_PACK_DIR / "up16_scans_full.parquet")
    cohort_scans = scans_full[
        [(d, str(m)) in cohort_mid_set for d, m in zip(scans_full["dataset"], scans_full["molecule_id"])]
    ].copy().reset_index(drop=True)

    # Save dev04 cohort
    cohort_mols.to_parquet(COHORT_DIR / "dev04_cohort_mols.parquet", index=False)
    cohort_sl.to_parquet(COHORT_DIR / "dev04_cohort_cands.parquet", index=False)
    cohort_scans.to_parquet(COHORT_DIR / "dev04_cohort_scans.parquet", index=False)

    # Build MetaSci 47 zero-shot cohort (using official organizer_identity!)
    _log("=== 3. Building MetaSci 47 (45 strictly unseen) zero-shot cohort ===")
    ms_gt = pd.read_parquet(METASCI_EVAL_DIR / "ground_truth.parquet")
    ms_te = pd.read_parquet(METASCI_EVAL_DIR / "test.parquet")
    ms_rk = pd.read_parquet(METASCI_OURS_DIR / "ranked_top50.parquet")
    ms_sub = pd.read_csv(METASCI_OURS_DIR / "submission.csv")

    ms_gt["in_train_pq"] = ms_gt["metric_key"].astype(str).isin(train_all_keys) | ms_gt["plain_ik14"].astype(str).isin(train_all_keys)
    ms_gt["strict_unseen"] = ~ms_gt["in_train_pq"]
    ms_gt["fp_eval_fold"] = [
        int(sk_to_fold.get(str(mk), ik_to_fold.get(str(ik), 0))) if in_tr else 0
        for mk, ik, in_tr in zip(ms_gt["metric_key"], ms_gt["plain_ik14"], ms_gt["in_train_pq"])
    ]
    gt_accepted: dict[str, set[str]] = {}
    for r in ms_gt.itertuples(index=False):
        ks = {str(r.metric_key), str(r.plain_ik14)}
        if pd.notna(r.accepted_keys_csv):
            ks.update(x for x in str(r.accepted_keys_csv).split(";") if x)
        gt_accepted[str(r.molecule_id)] = ks

    # Canonicalize every candidate SMILES in ranked_top50 via official OI.canonicalize_smiles_to_ik14
    ms_rk["org_key"] = [OI.canonicalize_smiles_to_ik14(str(s)) or "" for s in ms_rk["smiles"]]
    ms_rk["is_answer"] = [ok in gt_accepted.get(str(m), set()) for m, ok in zip(ms_rk["molecule_id"], ms_rk["org_key"])]
    ms_rk["cand_in_train_all"] = ms_rk["org_key"].isin(train_all_keys)
    ms_rk["cand_in_real_non_e180"] = ms_rk["org_key"].isin(train_real_non_e180_keys)

    # Also build exact submission.csv top-25 table (so we can test exact RRF on official OI.score!)
    sub_rows = []
    for mid, smis_str in zip(ms_sub["molecule_id"], ms_sub["smiles"]):
        for rnk, smi in enumerate(str(smis_str).split(";")[:25], 1):
            ok = OI.canonicalize_smiles_to_ik14(smi) or ""
            sub_rows.append({
                "molecule_id": str(mid),
                "base_rank": rnk,
                "smiles": smi,
                "org_key": ok,
                "is_answer": ok in gt_accepted.get(str(mid), set()),
            })
    ms_sub_df = pd.DataFrame(sub_rows)

    ms_gt.to_parquet(COHORT_DIR / "metasci_mols.parquet", index=False)
    ms_rk.to_parquet(COHORT_DIR / "metasci_cands_top50.parquet", index=False)
    ms_sub_df.to_parquet(COHORT_DIR / "metasci_sub_top25.parquet", index=False)
    ms_te.to_parquet(COHORT_DIR / "metasci_scans.parquet", index=False)

    # Build exact full-dev04 exposure table (for Step 1 report)
    exposure_table = {}
    for name, keys in [
        ("metasci_47", list(ms_gt["metric_key"].astype(str))),
        ("enveda_168", list(pool_mols.loc[pool_mols["dataset"] == "enveda_natural_products", "ans_key"])),
        ("timsbench_17", list(pool_mols.loc[pool_mols["dataset"] == "timsbench_plant_standards", "ans_key"])),
        ("pubnp_843", list(pool_mols.loc[pool_mols["dataset"] == "public_natural_products", "ans_key"])),
        ("gnps_2330", list(pool_mols.loc[pool_mols["dataset"] == "gnps_timstof_stress", "ans_key"])),
    ]:
        n = len(keys)
        exposure_table[name] = {
            "n": n,
            "in_train_parquet": int(sum(1 for k in keys if k in train_all_keys)),
            "fpnet_all5_unseen": int(sum(1 for k in keys if (k not in fp_all_keys) or (k in fp_np_keys))),
            "fpnet_oof_unseen_available": n,
            "fr3to25_exposed_train": int(sum(1 for k in keys if (k in train_all_keys) and not fr_is_val_key(k))),
            "fr3to25_unseen_val_or_absent": int(sum(1 for k in keys if (k not in train_all_keys) or fr_is_val_key(k))),
            "sanpier_v80_val_unseen": int(sum(1 for k in keys if k not in sp_tr)),
            "sanpier_v80_x1full_final_exposed": int(sum(1 for k in keys if k in sp_all)),
            "sanpier_v80_x1full_final_unseen": int(sum(1 for k in keys if k not in sp_all)),
        }

    cohort_summary = {
        "dev04_n_mols": int(len(cohort_mols)),
        "dev04_n_cands": int(len(cohort_sl)),
        "dev04_unique_smiles": int(cohort_sl["smiles"].nunique()),
        "dev04_n_scans": int(len(cohort_scans)),
        "dev04_by_dataset": cohort_mols["dataset"].value_counts().to_dict(),
        "dev04_pubchem_only_count": int(cohort_mols["pubchem_only"].astype(bool).sum()),
        "dev04_s_sel_count": int(cohort_mols["in_s_sel"].astype(bool).sum()),
        "dev04_sp_val_count": int(cohort_mols["sp_is_val"].astype(bool).sum()),
        "dev04_fr_val_count": int(cohort_mols["fr_is_val"].astype(bool).sum()),
        "dev04_not_in_train_pq_count": int((~cohort_mols["in_train_pq"].astype(bool)).sum()),
        "metasci_n_mols": int(len(ms_gt)),
        "metasci_strict_unseen_n_mols": int(ms_gt["strict_unseen"].sum()),
        "metasci_n_cands_top50": int(len(ms_rk)),
        "metasci_n_cands_index_only": int((ms_rk["source"] == "index").sum()),
    }

    report = {
        "schema_version": "w32b_step1_audit/v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "casmi_read": False,
        "sealed_1_3_read": False,
        "models": ckpt_audit,
        "final_slice_t1_overlap": fst1_overlap,
        "full_dev04_and_metasci_exposure": exposure_table,
        "benchmark_cohort": cohort_summary,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT_RES_DIR / "step1_compliance_audit.json").write_text(json.dumps(report, indent=2))
    _log(f"Saved step1_compliance_audit.json in {report['elapsed_s']}s")
    _log(f"Cohort summary: {json.dumps(cohort_summary, indent=2)}")


if __name__ == "__main__":
    main()
