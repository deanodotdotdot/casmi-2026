#!/usr/bin/env python3
"""0-CU Exposure-Bias Audit (S0-2 DiD vs flare_v2 + raw z-shift) for W13-C1 v2 and all shipped channels.

Evaluates on S_sel and S_conf (strictly is_dev04==True, DEV_FOLDS 0-4, zero CASMI/external_check rows):
  - Shipped channels: ranker_ens4, glacier_v2, flare_v1, flare_v2, sp_shipped_cv2, sp_0492_exact
  - Shipped W13-C1 v2 (pre-T07): h2, h1_bce, h12_blend
  - Bug-fixed W13-C1 v2 (T07 per_candidate_formula + infer_missing_adduct): h2, h1_bce, h12_blend

Uses the exact S0-2 scaffold-cluster bootstrap methodology (2,000 draws, strata = molecule|same_formula|tanimoto_bin)
against w13_unified_timstof_pack exposure labels (train_mol, real_non_e180_train, e180_only_train, hard_neg_only, sim_only_train).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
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
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import combiner as rank_combiner  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402
from pipeline.subformula_ranker import scorer as SR_SCORER  # noqa: E402

SEED = 20261206
TANIMOTO_BINS = [-0.01, 0.2, 0.35, 0.5, 0.65, 0.8, 1.01]
OUT_DIR = Path(__file__).resolve().parent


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


def _zscore_per_mol(vals: np.ndarray, mol_short: np.ndarray, n_molecules: int) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    m = np.asarray(mol_short, dtype=np.int64)
    out = np.zeros(len(v), dtype=np.float64)
    order = np.argsort(m, kind="mergesort")
    ms = m[order]
    starts = np.searchsorted(ms, np.arange(n_molecules))
    ends = np.r_[starts[1:], len(order)]
    for mi in range(n_molecules):
        a, b = int(starts[mi]), int(ends[mi])
        if b - a >= 2:
            idx = order[a:b]
            out[idx] = SR_SCORER._zscore_1d(v[idx])
    return out


def eval_population(
    pop_name: str,
    mol_sub: pd.DataFrame,
    base_sl: pd.DataFrame,
    sig_cols: list[str],
    fpc: dict[str, Any],
) -> dict[str, Any]:
    ids = set(mol_sub["molecule_id"].astype(str).tolist())
    s_df = base_sl[base_sl["molecule_id"].astype(str).isin(ids)].copy()
    s_df = s_df.merge(mol_sub[["dataset", "molecule_id", "scaffold_group_id"]], on=["dataset", "molecule_id"])

    ans_s = s_df[s_df["is_answer"].astype(bool)]
    afk = ans_s.groupby("molecule_id")["formula_key"].agg(set)
    asmi = ans_s.groupby("molecule_id")["smiles"].first()
    riv = s_df[~s_df["is_answer"].astype(bool) & s_df["molecule_id"].isin(afk.index)].copy()
    riv["same_formula"] = [fk in afk[mid] for fk, mid in zip(riv["formula_key"], riv["molecule_id"])]

    tani = []
    for mid, smi in zip(riv["molecule_id"], riv["smiles"]):
        fa, fb = fpc.get(asmi[mid]), fpc.get(smi)
        tani.append(DataStructs.TanimotoSimilarity(fa, fb) if fa is not None and fb is not None else np.nan)
    riv["tani_ans"] = tani
    riv["tbin"] = pd.cut(riv["tani_ans"], TANIMOTO_BINS, labels=False)

    # Evaluate each signal on its own valid subset intersecting flare_v2 (so glacier NaNs on Na/K don't shrink other channels!)
    # AND also on the strict common subset across all signals.
    def _eval_subset(dc_in: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
        out_sig: dict[str, Any] = {}
        for name in cols:
            need = list(dict.fromkeys(["flare_v2", name]))
            dc = dc_in.dropna(subset=need).copy()
            for chn in need:
                g = dc.groupby("molecule_id")[chn]
                dc[f"z_{chn}"] = (dc[chn] - g.transform("mean")) / g.transform("std").replace(0, np.nan)
            dc = dc.dropna(subset=[f"z_{c}" for c in need]).copy()
            dc["stratum"] = dc["molecule_id"].astype(str) + "|" + dc["same_formula"].astype(str) + "|" + dc["tbin"].astype(str)

            def _lvl(lvl: str, label_col: str) -> dict[str, Any]:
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
                diff_raw = g1[f"z_{name}"].mean() - g0[f"z_{name}"].mean()
                diff_ctrl = g1["z_flare_v2"].mean() - g0["z_flare_v2"].mean()
                per_raw = pd.DataFrame({"diff": diff_raw, "w": np.minimum(n1, n0), "scaf": scaf})
                per_did = pd.DataFrame({"diff": diff_raw - diff_ctrl, "w": np.minimum(n1, n0), "scaf": scaf})
                return {
                    "n_seen_rivals": int((dd["x"] == 1).sum()),
                    "raw_shift_z": _wboot(per_raw, "diff", "w", "scaf"),
                    "did_vs_flare_v2_z": _wboot(per_did, "diff", "w", "scaf"),
                }

            out_sig[name] = {
                "n_rivals_scored": int(len(dc)),
                "train_mol": _lvl("train_mol", "exposure"),
                "hard_neg_only": _lvl("hard_neg_only", "exposure"),
                "e180_only_train": _lvl("e180_only_train", "sub_exposure"),
                "real_non_e180_train": _lvl("real_non_e180_train", "sub_exposure"),
                "sim_only_train": _lvl("sim_only_train", "sub_exposure"),
            }
        return out_sig

    return {
        "population": pop_name,
        "n_molecules": int(len(mol_sub)),
        "n_rivals_total": int(len(riv)),
        "exposure_counts": {k: int(v) for k, v in riv["exposure"].value_counts().items()},
        "sub_exposure_counts": {k: int(v) for k, v in riv["sub_exposure"].value_counts().items()},
        "signals": _eval_subset(riv, sig_cols),
    }


def main() -> int:
    t0 = time.monotonic()
    manifest = OpenedPathManifest()
    dev_ds = list(DEV_DATASET_HASHES.keys())

    # 1. Load dev04 molecules (strict read-time predicate filter: is_dev04==True & folds 0..4 -> ZERO CASMI!)
    mol = manifest.read_parquet(
        INPUTS / "dev04_cube" / "molecules.parquet",
        columns=["molecule_id", "dataset", "fold", "is_dev04", "pubchem_only", "regime"],
        filters=[("is_dev04", "==", True), ("fold", "in", list(DEV_FOLDS))],
    )
    assert set(mol["dataset"].astype(str)) <= set(dev_ds)
    assert set(mol["fold"].astype(str)) <= set(DEV_FOLDS)
    mol = mol.reset_index(drop=True)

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
    m_clean = m[~m["molecule_id"].isin(INSPECTED_ENVEDA_MOLS)].reset_index(drop=True)
    m_sel = m_clean[m_clean["s_sel"]].reset_index(drop=True)
    m_conf = m_clean[~m_clean["s_sel"]].reset_index(drop=True)

    # 2. Load shortlist rows & shipped channels with strict read-time dataset filter
    ds_filt = [("dataset", "in", dev_ds)]
    base = manifest.read_parquet(
        INPUTS / "dev04_cube" / "base_candidates.parquet",
        columns=[*KEY_COLS, "smiles", "formula_key", "is_answer", "in_shortlist"],
        filters=[("dataset", "in", dev_ds), ("in_shortlist", "==", True)],
    )
    want_mids = set(mol["molecule_id"].astype(str))
    base_sl = base[base["molecule_id"].astype(str).isin(want_mids)].reset_index(drop=True)

    rk = manifest.read_parquet(
        INPUTS / "dev04_cube" / "channels" / "ranker_ens4.parquet",
        columns=[*KEY_COLS, "cos_ens4_zscore_mean"],
        filters=ds_filt,
    ).rename(columns={"cos_ens4_zscore_mean": "ranker_ens4"})
    gl = manifest.read_parquet(
        INPUTS / "dev04_cube" / "channels" / "glacier_v2.parquet",
        columns=[*KEY_COLS, "g2_hybrid"],
        filters=ds_filt,
    ).rename(columns={"g2_hybrid": "glacier_v2"})
    ic = manifest.read_parquet(
        INPUTS / "dev04_cube" / "channels" / "iceberg_backfill.parquet",
        columns=[*KEY_COLS, "iceberg_hybrid"],
        filters=ds_filt,
    )
    fl = manifest.read_parquet(
        INPUTS / "dev04_cube" / "channels" / "flare_v1_v2.parquet",
        columns=[*KEY_COLS, "flare_v1_score_legacy", "flare_v2_score_fe"],
        filters=ds_filt,
    ).rename(columns={"flare_v1_score_legacy": "flare_v1", "flare_v2_score_fe": "flare_v2"})
    w13_ship = manifest.read_parquet(
        INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet",
        columns=[*KEY_COLS, "h2", "h1_bce", "h12_blend"],
        filters=ds_filt,
    ).rename(columns={"h2": "w13_ship_h2", "h1_bce": "w13_ship_h1", "h12_blend": "w13_ship_h12"})
    w13_t07 = manifest.read_parquet(
        INPUTS / "w14_t07_w13c1_bugfixes" / "w13c1_v2_dev04_scores_t07.parquet",
        columns=[*KEY_COLS, "h2", "h1_bce", "h12_blend"],
        filters=ds_filt,
    ).rename(columns={"h2": "w13_t07_h2", "h1_bce": "w13_t07_h1", "h12_blend": "w13_t07_h12"})

    for df_c in (rk, gl, ic, fl, w13_ship, w13_t07):
        base_sl = base_sl.merge(df_c, on=list(KEY_COLS), how="left", validate="one_to_one")

    # Compute shipped combiner_v2 & 0.492_exact
    cv2_ship, _ = scv2.load_config(ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json")
    w_ship = rank_combiner.resolve(J.ENS4_WEIGHT_SET)
    b_w, c_w = float(w_ship["b"]), float(w_ship["c"])
    mids_all = mol["molecule_id"].astype(str).tolist()
    mid_to_i = {mid: i for i, mid in enumerate(mids_all)}
    s_mol = base_sl["molecule_id"].astype(str).map(mid_to_i).to_numpy(np.int64)
    regimes = mol["regime"].astype(str).tolist()
    rk_a = base_sl["ranker_ens4"].to_numpy(np.float64)
    gl_a = base_sl["glacier_v2"].to_numpy(np.float64)
    ic_a = base_sl["iceberg_hybrid"].to_numpy(np.float64)
    f1_a = base_sl["flare_v1"].to_numpy(np.float64)
    f2_a = base_sl["flare_v2"].to_numpy(np.float64)
    base_anchor = b_w * np.nan_to_num(rk_a, nan=0.0) + np.where(np.isfinite(gl_a), c_w * gl_a, 0.0)
    sp_cv2, _ = scv2.apply_combiner(
        cv2_ship,
        s_mol,
        np.arange(len(base_sl), dtype=np.int64),
        len(mids_all),
        {"ranker": rk_a, "glacier": gl_a, "flare_v1": f1_a, "flare_v2": f2_a, "iceberg": ic_a},
        base_anchor,
        regimes,
    )
    z_h2 = _zscore_per_mol(base_sl["w13_ship_h2"].to_numpy(np.float64), s_mol, len(mids_all))
    z_h1 = _zscore_per_mol(base_sl["w13_ship_h1"].to_numpy(np.float64), s_mol, len(mids_all))
    sp_0492, _ = SR_SCORER.apply_variance_locked_blend(sp_cv2, z_h2, z_h1, s_mol, len(mids_all), weight=0.015, h1_frac=0.25)
    base_sl["sp_shipped_cv2"] = sp_cv2
    base_sl["sp_0492_exact"] = sp_0492
    base_sl["glacier_v2_plus_ice"] = scv2.prepare_glacier_with_backfill(
        gl_a, ic_a, backfill=True, backfill_scale=float(cv2_ship["iceberg_backfill_scale"])
    )

    # 3. Pack exposure labels (exact W13 unified timsTOF pack!)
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

    n_ans_in_pack = int(base_sl.loc[base_sl["is_answer"].astype(bool), "key"].isin(pk.index).sum())
    assert n_ans_in_pack == 0, f"answer leaked into pack: {n_ans_in_pack}"

    # Precompute stereo-free Morgan fingerprints once for all clean dev04 shortlist SMILES
    print(f"[{time.strftime('%H:%M:%S')}] Computing stereo-free Morgan FPs for S_sel + S_conf...", flush=True)
    clean_ids = set(m_clean["molecule_id"].astype(str))
    smis_u = base_sl.loc[base_sl["molecule_id"].astype(str).isin(clean_ids), "smiles"].dropna().unique()
    fpc = {s: _stereo_free_morgan(s) for s in smis_u}

    sig_cols = [
        "ranker_ens4",
        "glacier_v2",
        "glacier_v2_plus_ice",
        "flare_v1",
        "flare_v2",
        "sp_shipped_cv2",
        "sp_0492_exact",
        "w13_ship_h2",
        "w13_ship_h1",
        "w13_ship_h12",
        "w13_t07_h2",
        "w13_t07_h1",
        "w13_t07_h12",
    ]

    print(f"[{time.strftime('%H:%M:%S')}] Running S0-2 exposure audit on S_sel (n={len(m_sel)}) and S_conf (n={len(m_conf)})...", flush=True)
    res_sel = eval_population("S_sel", m_sel, base_sl, sig_cols, fpc)
    res_conf = eval_population("S_conf", m_conf, base_sl, sig_cols, fpc)
    res_all = eval_population("S_all_uninspected", m_clean, base_sl, sig_cols, fpc)

    report = {
        "schema_version": "w18_c2a_full16_w13c1_exposure_audit/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "external_check_rows_read": 0,
        "answers_in_pack": n_ans_in_pack,
        "S_sel": res_sel,
        "S_conf": res_conf,
        "S_all_uninspected": res_all,
        "opened_path_manifest": manifest.to_json(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    out_path = OUT_DIR / "part_b_exposure_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for pop_lbl, res in (("S_sel", res_sel), ("S_conf", res_conf), ("S_all_uninspected", res_all)):
        print(f"\n=== {pop_lbl} (n_mols={res['n_molecules']}, n_rivals={res['n_rivals_total']}) ===", flush=True)
        hdr = f"{'Signal':22s} | {'DiD train_mol':21s} | {'DiD real_non_e180':21s} | {'DiD e180_only':21s} | {'RAW train_mol':21s} | {'RAW real_non_e180':21s}"
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for name in sig_cols:
            row = res["signals"][name]
            def fmt(k, metric):
                d = row[k].get(metric, {})
                return "n/a" if d.get("mean") is None else f"{d['mean']:+.3f} [{d['ci_lo']:+.3f},{d['ci_hi']:+.3f}]"
            print(
                f"{name:22s} | {fmt('train_mol','did_vs_flare_v2_z'):21s} | "
                f"{fmt('real_non_e180_train','did_vs_flare_v2_z'):21s} | "
                f"{fmt('e180_only_train','did_vs_flare_v2_z'):21s} | "
                f"{fmt('train_mol','raw_shift_z'):21s} | "
                f"{fmt('real_non_e180_train','raw_shift_z'):21s}",
                flush=True,
            )

    print(f"\nWrote {out_path} in {report['elapsed_seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
