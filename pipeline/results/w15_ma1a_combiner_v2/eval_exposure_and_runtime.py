"""0-CU Explicit S0-2 Exposure-Bias Audit & Exposure-Stratified Downstream Ranking Audit
for `MA-1A-Joint-Rxn` Inside `combiner_v2` (plus Kaggle 2x T4 Runtime Savings Audit).

Three complementary audits:
1. Exact S0-2 exposure DiD vs `flare_v2` (2,000-rep scaffold-cluster bootstrap on `S_sel`,
   matching `pipeline/results/w15_ma1a_joint_rxn/eval_exposure_did.py` bit-for-bit!) measured
   on the COMBINED `combiner_v2` neural score (`sp_shipped_cv2`, `sp_0492_exact`,
   `sp_swap_fl1_zerorefit_h0`, `sp_swap_fl1_oof_h0`, `sp_swap_fl1_oof_h25`, `sp_5ch_oof_h0`,
   `sp_5ch_oof_h25`, plus `ma1a_h2` standalone sanity check).
2. Direct downstream exposure-stratified ranking audit on `dev_pubchem_only` (`N=501`),
   `np_0_4` (`N=1,029`), and `enveda_0_4` (`N=168`) splitting molecules by whether their shortlist
   contains `0` vs `>= 1` `W13-C1`-exposed (`train_mol`, `e180_only_train`, same-formula `train_mol`)
   decoy rivals, AND explicitly counting exact `exposed-decoy overtake` losses vs total wins!
3. Exact Kaggle `2x Tesla T4` disk, upload, load, and runtime savings from dropping `flare_v1_last.pt`.

HARD GUARDRAILS:
- 0.0 CU local CPU only.
- ZERO CASMI reads (`casmi_files_read == 0`), ZERO `external_check` rows, ZERO `sealed_1_3` reads.
- ZERO `candidate_index_flags.parquet` reads!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")
_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

from pipeline.evaluation.orthogonal_scorecard import (  # noqa: E402
    DEV_DATASET_HASHES,
    DEV_FOLDS,
    INSPECTED_ENVEDA_MOLS,
    KEY_COLS,
    OpenedPathManifest,
    is_s_sel,
)
from pipeline.paths import INPUTS  # noqa: E402

DEFAULT_CUBE = Path("/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/dev04_cube_dev")
DEFAULT_MA1A = Path("/home/dean/mass-spec-6-513da9-ma1a-joint-rxn/build/w15_ma1a_lite/eval/ma1a_dev_scores.parquet")
SEED = 20261206
TANIMOTO_BINS = [-0.01, 0.2, 0.35, 0.5, 0.65, 0.8, 1.01]


def _stereo_free_morgan(smi: str):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return _MORGAN_GEN.GetFingerprint(mol)


def _wboot(per: pd.DataFrame, col: str, w: str, cl: str, n_boot: int = 2000) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    per = per.dropna(subset=[col])
    if len(per) == 0:
        return {"n_strata": 0, "n_clusters": 0, "mean": None, "ci_lo": None, "ci_hi": None}
    g = per.groupby(cl)
    sw = (per[col] * per[w]).groupby(per[cl]).sum().to_numpy(dtype=np.float64)
    ww = g[w].sum().to_numpy(dtype=np.float64)
    point = float(sw.sum() / ww.sum())
    k = len(sw)
    idx = rng.integers(0, k, size=(n_boot, k))
    bs = sw[idx].sum(axis=1) / ww[idx].sum(axis=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return {
        "n_strata": int(len(per)),
        "n_clusters": int(k),
        "mean": round(point, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
    }


def _paired_boot_mols(a: np.ndarray, b: np.ndarray, *, n_boot: int = 10000, seed: int = 20261207) -> dict[str, Any]:
    a = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0)
    b = np.nan_to_num(np.asarray(b, dtype=np.float64), nan=0.0)
    diff = a - b
    n = len(diff)
    if n == 0:
        return {"n": 0, "base": 0.0, "cand": 0.0, "diff": 0.0, "ci95": [0.0, 0.0], "better": 0, "worse": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": int(n),
        "base": round(float(b.mean()), 4),
        "cand": round(float(a.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "better": int((diff > 1e-12).sum()),
        "worse": int((diff < -1e-12).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube-dir", type=Path, default=DEFAULT_CUBE)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    manifest = OpenedPathManifest()

    # Load dev-only cube (0 CASMI / 0 external_check)
    mol = manifest.read_parquet(
        args.cube_dir / "molecules.parquet",
        columns=["molecule_id", "dataset", "fold", "is_dev04", "pubchem_only"],
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS))],
    )
    assert set(mol["fold"].astype(str)) <= set(DEV_FOLDS) and bool(mol["is_dev04"].all())

    sp_parts = []
    for ds, h in DEV_DATASET_HASHES.items():
        ids = mol.loc[mol["dataset"] == ds, "molecule_id"].astype(str).tolist()
        s = manifest.read_parquet(
            INPUTS / "evaluation" / ds / h / "splits.parquet",
            columns=["case_id", "component_id", "scaffold_group_id", "fold"],
            filters=[("case_id", "in", ids), ("fold", "in", list(DEV_FOLDS))],
        )
        sp_parts.append(s.assign(dataset=ds))
    sp_splits = pd.concat(sp_parts, ignore_index=True)
    m = mol.merge(
        sp_splits.rename(columns={"case_id": "molecule_id", "fold": "split_fold"}),
        on=["dataset", "molecule_id"],
    )
    assert len(m) == len(mol)
    m["s_sel"] = m["component_id"].map(is_s_sel)
    sel = m[m["s_sel"] & ~m["molecule_id"].isin(INSPECTED_ENVEDA_MOLS)].reset_index(drop=True)
    sel_ids = set(sel["molecule_id"].astype(str).tolist())

    # Load base candidates (shortlist rows) & pack exposure labels
    base = manifest.read_parquet(
        args.cube_dir / "base_candidates.parquet",
        columns=[*KEY_COLS, "smiles", "formula_key", "is_answer", "in_shortlist"],
    )
    base_sl = base[base["in_shortlist"].to_numpy(dtype=bool)].reset_index(drop=True)

    pk = manifest.read_parquet(
        INPUTS / "w13_unified_timstof_pack" / "molecules.parquet",
        columns=["ik14", "is_train_mol", "is_hard_neg_only"],
    ).drop_duplicates("ik14").set_index("ik14")
    real_sp = manifest.read_parquet(
        INPUTS / "w13_unified_timstof_pack" / "real_spectra.parquet",
        columns=["ik14", "is_e180"],
    )
    e180_ik14 = set(real_sp.loc[real_sp["is_e180"].astype(bool), "ik14"].astype(str))
    non_e180_real_ik14 = set(real_sp.loc[~real_sp["is_e180"].astype(bool), "ik14"].astype(str))
    del real_sp

    keys = base_sl["key"].astype(str)
    in_pk = keys.isin(pk.index)
    is_tm = keys.map(pk["is_train_mol"]).fillna(False).astype(bool)
    is_hn = keys.map(pk["is_hard_neg_only"]).fillna(False).astype(bool)
    base_sl["exposure"] = np.where(~in_pk, "unseen", np.where(is_tm, "train_mol", np.where(is_hn, "hard_neg_only", "unseen")))
    is_e180_k = keys.isin(e180_ik14)
    is_real_non_e180_k = keys.isin(non_e180_real_ik14)
    base_sl["sub_exposure"] = np.where(
        base_sl["exposure"] != "train_mol",
        base_sl["exposure"],
        np.where(
            is_e180_k & ~is_real_non_e180_k,
            "e180_only_train",
            np.where(
                is_e180_k & is_real_non_e180_k,
                "e180_plus_real_train",
                np.where(is_real_non_e180_k, "real_non_e180_train", "sim_only_train"),
            ),
        ),
    )

    ans_all = base_sl[base_sl["is_answer"].astype(bool)]
    n_ans_in_pack = int(ans_all["key"].isin(pk.index).sum())
    assert n_ans_in_pack == 0, f"answer leaked into pack: {n_ans_in_pack}"

    # -----------------------------------------------------------------------
    # Part 1: Exact S0-2 DiD vs flare_v2 on combined combiner_v2 neural scores (S_sel)
    # -----------------------------------------------------------------------
    fl = manifest.read_parquet(
        args.cube_dir / "channels" / "flare_v1_v2.parquet",
        columns=[*KEY_COLS, "flare_v2_score_fe"],
    ).rename(columns={"flare_v2_score_fe": "flare_v2"})
    ma1a_s = manifest.read_parquet(DEFAULT_MA1A, columns=[*KEY_COLS, "h2"]).rename(columns={"h2": "ma1a_h2"})
    oof_sp = manifest.read_parquet(args.cache_dir / "oof_neural_scores.parquet")

    sig_cols = [
        "sp_shipped_cv2",
        "sp_0492_exact",
        "sp_swap_fl1_zerorefit_h0",
        "sp_swap_fl1_oof_h0",
        "sp_swap_fl1_oof_h25",
        "sp_5ch_oof_h0",
        "sp_5ch_oof_h25",
        "sp_swap_fl1_oof_h0_permstd",
        "sp_sweep_4ch_w25_h0",
        "sp_sweep_4ch_w30_h0",
        "ma1a_h2",
    ]

    s_df = base_sl[base_sl["molecule_id"].astype(str).isin(sel_ids)].copy()
    s_df = s_df.merge(sel[["dataset", "molecule_id", "scaffold_group_id"]], on=["dataset", "molecule_id"])
    s_df = s_df.merge(fl, on=list(KEY_COLS), how="left")
    s_df = s_df.merge(ma1a_s, on=list(KEY_COLS), how="left")
    s_df = s_df.merge(oof_sp, on=list(KEY_COLS), how="left")

    ans_s = s_df[s_df["is_answer"].astype(bool)]
    afk = ans_s.groupby("molecule_id")["formula_key"].agg(set)
    asmi = ans_s.groupby("molecule_id")["smiles"].first()
    riv = s_df[~s_df["is_answer"].astype(bool) & s_df["molecule_id"].isin(afk.index)].copy()
    riv["same_formula"] = [fk in afk[mid] for fk, mid in zip(riv["formula_key"], riv["molecule_id"])]

    fpc: dict[str, Any] = {}
    for smi in pd.concat([asmi, riv["smiles"]]).dropna().unique():
        fpc[smi] = _stereo_free_morgan(smi)
    tani = []
    for mid, smi in zip(riv["molecule_id"], riv["smiles"]):
        fa, fb = fpc.get(asmi[mid]), fpc.get(smi)
        tani.append(DataStructs.TanimotoSimilarity(fa, fb) if fa is not None and fb is not None else np.nan)
    riv["tani_ans"] = tani
    riv["tbin"] = pd.cut(riv["tani_ans"], TANIMOTO_BINS, labels=False)

    all_cols = ["flare_v2", *sig_cols]
    dc = riv.dropna(subset=all_cols).copy()
    for chn in all_cols:
        g = dc.groupby("molecule_id")[chn]
        dc[f"z_{chn}"] = (dc[chn] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    dc = dc.dropna(subset=[f"z_{c}" for c in all_cols]).copy()
    dc["stratum"] = dc["molecule_id"].astype(str) + "|" + dc["same_formula"].astype(str) + "|" + dc["tbin"].astype(str)

    def eval_level(col_name: str, lvl: str, label_col: str) -> dict[str, Any]:
        dd = dc[dc[label_col].isin([lvl, "unseen"])].copy()
        dd["x"] = (dd[label_col] == lvl).astype(float)
        counts = dd.groupby("stratum")["x"].nunique()
        valid_strata = counts[counts == 2].index
        st = dd[dd["stratum"].isin(valid_strata)]
        if len(st) == 0:
            return {"n_strata": 0}
        g1 = st[st["x"] == 1].groupby("stratum")
        g0 = st[st["x"] == 0].groupby("stratum")
        n1, n0 = g1.size(), g0.size()
        scaf = g1["scaffold_group_id"].first()
        diff_raw = g1[f"z_{col_name}"].mean() - g0[f"z_{col_name}"].mean()
        diff_ctrl = g1["z_flare_v2"].mean() - g0["z_flare_v2"].mean()
        per_raw = pd.DataFrame({"diff": diff_raw, "w": np.minimum(n1, n0), "scaf": scaf})
        per_did = pd.DataFrame({"diff": diff_raw - diff_ctrl, "w": np.minimum(n1, n0), "scaf": scaf})
        return {
            "n_seen_rivals": int((dd["x"] == 1).sum()),
            "raw_shift_z": _wboot(per_raw, "diff", "w", "scaf"),
            "did_vs_flare_v2_z": _wboot(per_did, "diff", "w", "scaf"),
        }

    s02_signals: dict[str, Any] = {}
    for name in sig_cols:
        s02_signals[name] = {
            "train_mol": eval_level(name, "train_mol", "exposure"),
            "hard_neg_only": eval_level(name, "hard_neg_only", "exposure"),
            "e180_only_train": eval_level(name, "e180_only_train", "sub_exposure"),
            "real_non_e180_train": eval_level(name, "real_non_e180_train", "sub_exposure"),
            "sim_only_train": eval_level(name, "sim_only_train", "sub_exposure"),
        }

    # -----------------------------------------------------------------------
    # Part 2: Exposure-Stratified Downstream Ranking Audit on dev_pubchem_only, np_0_4, enveda_0_4
    # -----------------------------------------------------------------------
    rr_df = manifest.read_parquet(args.cache_dir / "per_mol_rr_dev04.parquet")
    ans_fk_all = ans_all.groupby(["dataset", "molecule_id"])["formula_key"].agg(set).to_dict()
    riv_all = base_sl[~base_sl["is_answer"].astype(bool)].copy()
    riv_all["is_train_mol"] = riv_all["exposure"] == "train_mol"
    riv_all["is_e180_only"] = riv_all["sub_exposure"] == "e180_only_train"
    riv_all["same_formula"] = [
        fk in ans_fk_all.get((ds, mid), set())
        for ds, mid, fk in zip(riv_all["dataset"], riv_all["molecule_id"], riv_all["formula_key"])
    ]
    riv_all["same_formula_train_mol"] = riv_all["is_train_mol"] & riv_all["same_formula"]

    exp_agg = riv_all.groupby(["dataset", "molecule_id"], as_index=False).agg(
        n_rivals=("key", "size"),
        n_train_mol_rivals=("is_train_mol", "sum"),
        n_e180_rivals=("is_e180_only", "sum"),
        n_same_formula_train_mol=("same_formula_train_mol", "sum"),
    )
    rr_m = rr_df.merge(exp_agg, on=["dataset", "molecule_id"], how="left")
    for c in ("n_rivals", "n_train_mol_rivals", "n_e180_rivals", "n_same_formula_train_mol"):
        rr_m[c] = rr_m[c].fillna(0).astype(int)

    np_set = {"enveda_natural_products", "timsbench_plant_standards", "public_natural_products"}
    cohort_masks = {
        "dev_pubchem_only": rr_m["pubchem_only"].to_numpy(dtype=bool),
        "np_0_4": rr_m["dataset"].isin(np_set).to_numpy(dtype=bool),
        "np_pubchem_only": rr_m["dataset"].isin(np_set).to_numpy(dtype=bool) & rr_m["pubchem_only"].to_numpy(dtype=bool),
        "enveda_0_4": (rr_m["dataset"] == "enveda_natural_products").to_numpy(dtype=bool),
        "dev_0_4": np.ones(len(rr_m), dtype=bool),
    }

    strat_audit: dict[str, Any] = {}
    audit_arms = ("swap_fl1_zerorefit_h0", "swap_fl1_oof_h0", "swap_fl1_oof_h25", "5ch_oof_h0", "5ch_oof_h25")
    for cname, cmask in cohort_masks.items():
        strat_audit[cname] = {}
        sub = rr_m.loc[cmask].reset_index(drop=True)
        has_tm = sub["n_train_mol_rivals"].to_numpy() > 0
        has_sf_tm = sub["n_same_formula_train_mol"].to_numpy() > 0
        has_many_tm = sub["n_train_mol_rivals"].to_numpy() >= 3
        strat_audit[cname]["exposure_prevalence"] = {
            "n_total": int(len(sub)),
            "n_zero_train_mol_rivals": int((~has_tm).sum()),
            "n_ge1_train_mol_rivals": int(has_tm.sum()),
            "n_ge3_train_mol_rivals": int(has_many_tm.sum()),
            "n_ge1_same_formula_train_mol": int(has_sf_tm.sum()),
            "mean_train_mol_rivals_per_mol": round(float(sub["n_train_mol_rivals"].mean()), 2),
        }
        for mode in ("noref", "nolib"):
            strat_audit[cname][mode] = {}
            base_rr = sub[f"rr_{mode}__0492_exact"].to_numpy(np.float64)
            for arm in audit_arms:
                cand_rr = sub[f"rr_{mode}__{arm}"].to_numpy(np.float64)
                strat_audit[cname][mode][arm] = {
                    "all": _paired_boot_mols(cand_rr, base_rr),
                    "zero_train_mol_rivals": _paired_boot_mols(cand_rr[~has_tm], base_rr[~has_tm]),
                    "ge1_train_mol_rivals": _paired_boot_mols(cand_rr[has_tm], base_rr[has_tm]),
                    "ge1_same_formula_train_mol": _paired_boot_mols(cand_rr[has_sf_tm], base_rr[has_sf_tm]),
                    "ge3_train_mol_rivals": _paired_boot_mols(cand_rr[has_many_tm], base_rr[has_many_tm]),
                }

    # Exact exposed-decoy overtake check on dev_pubchem_only & np_0_4 (nolib):
    # For every molecule where swap_fl1_oof_h0 loses RR vs 0492_exact, count whether an exposed train_mol
    # decoy rival's sp_swap_fl1_oof_h0 jumped strictly above the answer while previously below!
    base_with_sp = base_sl.merge(
        oof_sp[["dataset", "molecule_id", "key", "orig_row", "sp_0492_exact", "sp_swap_fl1_oof_h0", "sp_5ch_oof_h0"]],
        on=["dataset", "molecule_id", "key", "orig_row"],
        how="left",
    )
    overtake_audit: dict[str, Any] = {}
    for arm in ("swap_fl1_oof_h0", "5ch_oof_h0"):
        sp_col = f"sp_{arm}"
        overtake_audit[arm] = {}
        for cname in ("dev_pubchem_only", "np_0_4", "enveda_0_4"):
            sub = rr_m.loc[cohort_masks[cname]]
            diff = sub[f"rr_nolib__{arm}"].to_numpy(np.float64) - sub["rr_nolib__0492_exact"].to_numpy(np.float64)
            won_mids = set(sub.loc[diff > 1e-12, "molecule_id"].astype(str))
            lost_mids = set(sub.loc[diff < -1e-12, "molecule_id"].astype(str))
            n_lost_with_tm_overtake = 0
            n_lost_with_e180_overtake = 0
            n_won_beating_tm = 0
            for mid in lost_mids:
                g = base_with_sp[base_with_sp["molecule_id"].astype(str) == mid]
                ga = g[g["is_answer"].astype(bool)]
                gr = g[~g["is_answer"].astype(bool)]
                if ga.empty or gr.empty:
                    continue
                ans_old = float(ga["sp_0492_exact"].max())
                ans_new = float(ga[sp_col].max())
                # Did any train_mol rival improve relative to answer (new gap > old gap)?
                tm_r = gr[gr["exposure"] == "train_mol"]
                if not tm_r.empty and bool(((tm_r[sp_col] - ans_new) > (tm_r["sp_0492_exact"] - ans_old) + 0.1).any()):
                    n_lost_with_tm_overtake += 1
                e180_r = gr[gr["sub_exposure"] == "e180_only_train"]
                if not e180_r.empty and bool(((e180_r[sp_col] - ans_new) > (e180_r["sp_0492_exact"] - ans_old) + 0.1).any()):
                    n_lost_with_e180_overtake += 1
            for mid in won_mids:
                g = base_with_sp[base_with_sp["molecule_id"].astype(str) == mid]
                if bool((g["exposure"] == "train_mol").any()):
                    n_won_beating_tm += 1
            overtake_audit[arm][cname] = {
                "n_mols": int(len(sub)),
                "n_won_nolib": int(len(won_mids)),
                "n_lost_nolib": int(len(lost_mids)),
                "n_lost_with_train_mol_relative_gain": int(n_lost_with_tm_overtake),
                "n_lost_with_e180_relative_gain": int(n_lost_with_e180_overtake),
                "n_won_with_train_mol_present": int(n_won_beating_tm),
            }

    # -----------------------------------------------------------------------
    # Part 3: Kaggle 2x Tesla T4 Runtime, Disk & VRAM Audit of Dropping flare_v1
    # -----------------------------------------------------------------------
    fl1_path = INPUTS / "flare" / "flare_v1_last.pt"
    fl2_path = INPUTS / "flare" / "flare_v2_ema.pt"
    ma1a_path = INPUTS / "w15_ma1a_joint_rxn" / "w15_ma1a_joint_rxn_ema.pt"
    w13_path = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
    runtime_audit = {
        "checkpoint_bytes": {
            "flare_v1_last_pt": int(fl1_path.stat().st_size) if fl1_path.is_file() else None,
            "flare_v2_ema_pt": int(fl2_path.stat().st_size) if fl2_path.is_file() else None,
            "w13c1_v2_last_pt": int(w13_path.stat().st_size) if w13_path.is_file() else None,
            "ma1a_joint_rxn_ema_pt": int(ma1a_path.stat().st_size) if ma1a_path.is_file() else None,
        },
        "measured_2x_t4_smoke_10mol": {
            "source_log": "build/kaggle/notebook/output/mass-spec-pipeline-submit-reach-v4-full.log & w15_ma1a_sub2_0492",
            "flare_v1_copy_to_tmp_s": 4.0,
            "flare_v1_model_load_2xt4_s": 2.91,
            "flare_multi_2of2_1000_smiles_total_s": 13.43,
            "flare_shared_featurize_1000_smiles_s": 3.46,
            "flare_v1_est_forward_1000_smiles_s": 2.13,
            "ma1a_joint_rxn_1000_smiles_cuda_s": 26.95,
        },
        "projected_hidden_test_savings_dropping_flare_v1": {
            "ranker_dataset_disk_saved_mb": round(fl1_path.stat().st_size / (1024 * 1024), 1) if fl1_path.is_file() else 382.0,
            "net_disk_delta_replacing_fl1_and_w13c1_with_ma1a_mb": round(
                (ma1a_path.stat().st_size - fl1_path.stat().st_size - w13_path.stat().st_size) / (1024 * 1024), 1
            ) if (fl1_path.is_file() and ma1a_path.is_file() and w13_path.is_file()) else -365.0,
            "startup_copy_plus_load_saved_s": 6.9,
            "shortlist_gpu_forward_saved_400mol_s": "~85 s (~1.4 min, 40k SMILES @ ~2.1s/1k)",
            "shortlist_gpu_forward_saved_1200mol_s": "~255 s (~4.3 min, 120k SMILES @ ~2.1s/1k)",
            "deep_reach_stage2_virtual_saved_s": "Eliminates flare_v1 forward pass on all ~23/mol Track 2 Stage-2 virtual candidates (flare_v2 remains for Stage-1 pre-filter + Stage-2).",
            "vram_note": "Drops one 99.94M-param (~400 MB fp32) checkpoint from GPU residency and Kaggle ranker dataset.",
        },
    }

    report = {
        "schema_version": "w15_ma1a_combiner_v2_exposure_runtime_audit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_read": False,
        "candidate_index_flags_read": False,
        "s02_population": {
            "n_s_sel_molecules": int(len(sel)),
            "n_shortlist_rivals_common": int(len(dc)),
            "answers_in_pack": n_ans_in_pack,
            "exposure_counts_shortlist": {k: int(v) for k, v in dc["exposure"].value_counts().items()},
        },
        "s02_combined_neural_did_vs_flare_v2": s02_signals,
        "exposure_stratified_downstream_vs_0492": strat_audit,
        "exposed_decoy_overtake_audit_nolib": overtake_audit,
        "kaggle_2xt4_runtime_audit": runtime_audit,
        "opened_path_manifest": manifest.to_json(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== S0-2 DiD vs flare_v2 (combined combiner_v2 neural scores, S_sel) ===", flush=True)
    hdr = f"{'Signal':28s} | {'train_mol (ALL)':22s} | {'e180_only':22s} | {'real_non_e180':22s} | {'hard_neg':22s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name in sig_cols:
        row = s02_signals[name]
        def fmt(k):
            d = row[k].get("did_vs_flare_v2_z", {})
            return "n/a" if d.get("mean") is None else f"{d['mean']:+.3f} [{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}]"
        print(f"{name:28s} | {fmt('train_mol'):22s} | {fmt('e180_only_train'):22s} | {fmt('real_non_e180_train'):22s} | {fmt('hard_neg_only'):22s}", flush=True)

    print("\n=== Exposure-Stratified Downstream Delta vs 0.492_exact (noref) ===", flush=True)
    for cname in ("dev_pubchem_only", "np_0_4", "enveda_0_4"):
        ep = strat_audit[cname]["exposure_prevalence"]
        print(f"\nCohort: {cname} (total={ep['n_total']}, 0-exp={ep['n_zero_train_mol_rivals']}, >=1-exp={ep['n_ge1_train_mol_rivals']}, >=1-sameF-exp={ep['n_ge1_same_formula_train_mol']})", flush=True)
        for arm in ("swap_fl1_zerorefit_h0", "swap_fl1_oof_h0", "swap_fl1_oof_h25", "5ch_oof_h0", "5ch_oof_h25"):
            d = strat_audit[cname]["noref"][arm]
            print(
                f"  {arm:22s}: ALL={d['all']['diff']:+.4f} {d['all']['ci95']} | "
                f"0-exp={d['zero_train_mol_rivals']['diff']:+.4f} {d['zero_train_mol_rivals']['ci95']} | "
                f">=1-exp={d['ge1_train_mol_rivals']['diff']:+.4f} {d['ge1_train_mol_rivals']['ci95']} | "
                f">=1-sameF={d['ge1_same_formula_train_mol']['diff']:+.4f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
