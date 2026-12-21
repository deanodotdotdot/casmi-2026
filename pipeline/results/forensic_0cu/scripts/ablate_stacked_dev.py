"""Stacked Dev-Fold (0-4) Ablation, Winning Meta-Reranker (Post-Fixes 1-5), Rescued-Molecule Shortlist Check,
and Isolated GLACIER CPU Speedup Benchmark.

STRICT CASMI LOCK: evaluates strictly on dev folds 0-4 (`enveda_natural_products`, `timsbench_plant_standards`,
`public_natural_products`, and `gnps_timstof_stress` OOD stress check). ZERO reads of CASMI 2022 / CASMI 2017!
"""
from __future__ import annotations

import json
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
from scipy.optimize import minimize

from clean.adducts import norm_adduct
from pipeline.isomer_rank import (
    combiner,
    meta_reranker as MR,
    score,
    spectral_combiner_v2 as scv2,
    stage,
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
RANKER_NAMES: tuple[str, ...] = ("A_ema", "B_ema", "sim67", "final30B")

SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")
DEV_CANDS = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_candidates.parquet")
DEV_SPECTRA = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/colab/dev_infer_bundle/dev_unseen_spectra.parquet")
FLARE_V1_SCORES = Path("/home/dean/mass-spec-exp-flare-maxsim/build/flare/dev_unseen_flare_scores.parquet")
FLARE_V2_SCORES = Path("/home/dean/mass-spec-exp-flare-v2/build/flare_v2/dev_scores/flare_v2_main/dev_unseen_flare_v2_ema.parquet")
ICEBERG_SCORES = Path("/home/dean/mass-spec-exp-iceberg-timstof/build/iceberg_timstof/dev_scores/iceberg_timstof_v1/dev_unseen_iceberg_contr_best.parquet")
COMBINER_V2_JSON = ROOT / "pipeline" / "results" / "combiner_v2" / "combiner_v2.json"
EVAL_RUNS = INPUTS / "evaluation_runs"
CKPT_G2_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_G2_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"

WORK_DIR = OUT / "forensic_0cu"
RESULTS_DIR = ROOT / "pipeline" / "results" / "forensic_0cu"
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


def eval_mrr_fast(
    mol_arr: np.ndarray,
    n_mol: int,
    scores: np.ndarray,
    formula_rank: np.ndarray,
    is_ans: np.ndarray,
    lib_arr: np.ndarray | None = None,
    cutoff: float | np.ndarray = score.CUTOFF,
) -> tuple[np.ndarray, np.ndarray]:
    perm, _ = score.order(mol_arr, np.nan_to_num(scores, nan=-1e9), formula_rank, lib_arr, cutoff)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    place = np.full(n_mol, np.nan, dtype=np.float64)
    for mi in range(n_mol):
        a, b = int(starts[mi]), int(ends[mi])
        for k_idx, r in enumerate(perm[a : min(b, a + CUT)]):
            if is_ans[r]:
                place[mi] = float(k_idx + 1)
                break
    rr = np.where(np.isfinite(place) & (place <= CUT), 1.0 / np.where(np.isfinite(place), place, 1.0), 0.0)
    return place, rr


def summarize_oof(meta: pd.DataFrame, p_base: pd.Series, rr_base: pd.Series, p_var: pd.Series, rr_var: pd.Series) -> dict[str, Any]:
    is_dev04 = meta["fold"].astype(str) != "external_check"
    is_np = meta["dataset"].isin(NP_DATASETS)
    is_pub = meta["pubchem_only"].astype(bool)
    slices = [
        ("np_folds_0_4", is_np & is_dev04),
        ("enveda_0_4", (meta["dataset"] == "enveda_natural_products") & is_dev04),
        ("timsbench", (meta["dataset"] == "timsbench_plant_standards") & is_dev04),
        ("public_np_0_4", (meta["dataset"] == "public_natural_products") & is_dev04),
        ("np_annotated_0_4", is_np & is_dev04 & (~is_pub)),
        ("np_non_mh_0_4", is_np & is_dev04 & meta["has_non_mh"]),
        ("gnps_stress_0_4", (meta["dataset"] == "gnps_timstof_stress") & is_dev04),
    ]
    return {
        name: paired_boot(
            rr_base.reindex(meta.loc[m, "molecule_id"].tolist()).to_numpy(float),
            rr_var.reindex(meta.loc[m, "molecule_id"].tolist()).to_numpy(float),
            p_base.reindex(meta.loc[m, "molecule_id"].tolist()).to_numpy(float),
            p_var.reindex(meta.loc[m, "molecule_id"].tolist()).to_numpy(float),
        )
        for name, m in slices
    }


def fmt_row(label: str, res: dict[str, Any]) -> str:
    n = res["np_folds_0_4"]
    e = res["enveda_0_4"]
    t = res["timsbench"]
    p = res["public_np_0_4"]
    g = res["gnps_stress_0_4"]
    return (
        f"  {label:38s} | NP={n['variant']:.4f}({n['diff']:+.4f} [{n['ci95'][0]:+.4f},{n['ci95'][1]:+.4f}]) | "
        f"Env={e['variant']:.4f}({e['diff']:+.4f}) | TB={t['variant']:.4f}({t['diff']:+.4f}) | "
        f"PubNP={p['variant']:.4f}({p['diff']:+.4f}) | GNPS={g['variant']:.4f}({g['diff']:+.4f})"
    )


def load_stacked_packs():
    assert_no_casmi(DEV_DATASETS)
    meta = pq.read_table(SETRANK_DEV_CACHE / "meta.parquet").to_pandas()
    assert_no_casmi(meta["dataset"].unique().tolist())

    sp = pq.read_table(DEV_SPECTRA, columns=["molecule_id", "adduct"]).to_pandas()
    ads_by = sp.groupby("molecule_id")["adduct"].agg(list).to_dict()
    sp["na"] = sp["adduct"].map(norm_adduct)
    has_non_mh = sp.groupby("molecule_id")["na"].apply(lambda s: any(a != "[M+H]+" for a in s)).to_dict()
    meta["regime"] = [MR.classify_regime(ads_by.get(m, ())) for m in meta["molecule_id"].tolist()]
    meta["has_non_mh"] = [bool(has_non_mh.get(m, False)) for m in meta["molecule_id"].tolist()]
    meta["log1p_n_spectra"] = np.log1p(np.expm1(meta["log1p_n_pos_spectra"].to_numpy(float)) + np.expm1(meta["log1p_n_neg_spectra"].to_numpy(float)))
    meta["log1p_n_peaks"] = np.maximum(meta["log1p_mean_pos_peaks"].to_numpy(float), meta["log1p_mean_neg_peaks"].to_numpy(float))

    rk4 = pq.read_table(WORK_DIR / "ranker_4ckpt_dev.parquet").to_pandas()
    g2r = pq.read_table(WORK_DIR / "glacier_v2_rich_dev.parquet").to_pandas()
    fv2 = pq.read_table(WORK_DIR / "frag_v2_dev.parquet").to_pandas()
    f3 = pq.read_table(WORK_DIR / "fix3_formula_llr_dev.parquet").to_pandas()
    fl1 = pq.read_table(FLARE_V1_SCORES, columns=["flare_score"]).to_pandas()
    fl2 = pq.read_table(FLARE_V2_SCORES, columns=["flare_score_fe"]).to_pandas()
    ice = pq.read_table(ICEBERG_SCORES, columns=["iceberg_hybrid"]).to_pandas()
    cv2_cfg, _ = scv2.load_config(COMBINER_V2_JSON)
    w_ship = combiner.resolve(ENS4_SET)

    ref = Reference(INPUTS / "isomer_rank" / "reference")
    excl_keys = score.load_excluded_keys(E180_KEYS_PATH)

    packs: dict[str, dict[str, Any]] = {}
    off = 0
    for ds in DEV_DATASETS:
        df = pq.read_table(SETRANK_DEV_CACHE / f"{ds}.parquet").to_pandas()
        n = len(df)
        sl = slice(off, off + n)
        sub_meta = meta[meta["dataset"] == ds].copy().reset_index(drop=True)
        mols = sorted(df["molecule_id"].unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = df["molecule_id"].map(mp).to_numpy(np.int64)
        short = np.flatnonzero(df["in_shortlist"].to_numpy(bool))
        n_mol = len(mols)

        # Compute exact e180-filtered library arrays on noref and twins
        keys_pa = pa.array(df["key"].astype(str).tolist(), type=pa.string())
        key_index = ref.key_index(keys_pa)
        e180_mask = score.mask_excluded_keys(keys_pa, excl_keys)
        spec_p = EVAL_RUNS / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spec = stage.read_spectra(spec_p, mols)

        lib_data = {}
        for hk in ("noref", "twins"):
            hide_p = EVAL_RUNS / ds / "up_to_3_spectra" / f"hide_{hk}.parquet"
            hidden, _ = stage.read_hide(hide_p, mols, ref)
            l_off, _, _, _ = stage.library_matches(ref, mol_arr, key_index, spec, hidden, log=lambda *a: None, metric="entropy", cross_adduct=True, min_matched_peaks=2)
            l_hg, _, _, _ = stage.library_matches(ref, mol_arr, key_index, spec, hidden, log=lambda *a: None, metric="entropy", cross_adduct=True, min_matched_peaks=2,
                                                  per_candidate_min_matched=np.where(e180_mask, 4, 2).astype(np.int64))
            lib_data[hk] = {
                "off": l_off,
                "hg_sim": l_hg,
                "hg_cut": np.where(e180_mask, 0.90, 0.70),
                "excl": np.where(e180_mask, np.nan, l_off),
            }

        reg_map = dict(zip(sub_meta["molecule_id"], sub_meta["regime"]))
        q_pk_map = dict(zip(sub_meta["molecule_id"], sub_meta["log1p_n_peaks"]))
        q_sp_map = dict(zip(sub_meta["molecule_id"], sub_meta["log1p_n_spectra"]))
        q_en_map = dict(zip(sub_meta["molecule_id"], sub_meta["mean_query_entropy"]))
        fold_map = dict(zip(sub_meta["molecule_id"], sub_meta["fold"].astype(str)))

        packs[ds] = {
            "mols": mols,
            "mol_arr": mol_arr,
            "short": short,
            "n_mol": n_mol,
            "prior": df["prior"].to_numpy(np.float64),
            "fllr_v1": df["formula_llr"].to_numpy(np.float64),
            "fllr_f3": f3["fix3_formula_llr"].iloc[sl].to_numpy(np.float64),
            "fk": df["formula_key"].to_numpy(np.uint64),
            "frank": df["formula_rank"].to_numpy(np.int64),
            "is_ans": df["is_answer"].to_numpy(bool),
            "cos_mean": rk4["cos_ens4_mean"].iloc[sl].to_numpy(np.float64),
            "cos_zmean": rk4["cos_ens4_zscore_mean"].iloc[sl].to_numpy(np.float64),
            "rk_parts": {
                "A_ema": rk4["cos_A_ema"].iloc[sl].to_numpy(np.float64),
                "B_ema": rk4["cos_B_ema"].iloc[sl].to_numpy(np.float64),
                "sim67": rk4["cos_sim67"].iloc[sl].to_numpy(np.float64),
                "final30B": rk4["cos_final30B"].iloc[sl].to_numpy(np.float64),
            },
            "g2_hyb": g2r["g2_hybrid"].iloc[sl].to_numpy(np.float64),
            "gl_rich": {
                "glacier_cos": g2r["g2_cos"].iloc[sl].to_numpy(np.float64),
                "glacier_ent": g2r["g2_ent"].iloc[sl].to_numpy(np.float64),
                "glacier_fwd_cov": g2r["g2_fwd_cov"].iloc[sl].to_numpy(np.float64),
                "glacier_rev_miss": g2r["g2_rev_miss"].iloc[sl].to_numpy(np.float64),
            },
            "f1": fl1["flare_score"].iloc[sl].to_numpy(np.float64),
            "f2": fl2["flare_score_fe"].iloc[sl].to_numpy(np.float64),
            "ic": ice["iceberg_hybrid"].iloc[sl].to_numpy(np.float64),
            "frag_v1": df["raw_frag_water"].to_numpy(np.float64),
            "loss_v1": df["raw_loss"].to_numpy(np.float64),
            "frag_v2": fv2["raw_frag_v2"].iloc[sl].to_numpy(np.float64),
            "loss_v2": fv2["raw_loss_v2"].iloc[sl].to_numpy(np.float64),
            "ana": df["raw_ana"].to_numpy(np.float64),
            "regimes": [reg_map[m] for m in mols],
            "qctx": {
                "log1p_n_peaks": np.array([q_pk_map[m] for m in mols], dtype=np.float64),
                "log1p_n_spectra": np.array([q_sp_map[m] for m in mols], dtype=np.float64),
                "query_entropy": np.array([q_en_map[m] for m in mols], dtype=np.float64),
            },
            "mol_folds": np.array([fold_map[m] for m in mols], dtype=object),
            "lib": lib_data,
        }
        off += n
    return meta, packs, cv2_cfg, w_ship


def score_step(
    meta: pd.DataFrame,
    packs: dict[str, dict[str, Any]],
    cv2_cfg: dict[str, Any],
    w_ship: dict[str, Any],
    *,
    use_fix3_formula: bool = False,
    loss_floor_zero: bool = False,
    use_frag_v2: bool = False,
    use_zscore_mean: bool = False,
    e180_policy: str = "off",
    hide_kind: str = "noref",
) -> tuple[pd.Series, pd.Series, dict[str, np.ndarray], dict[str, np.ndarray]]:
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"])) if loss_floor_zero else float(w_ship["l"])
    an_w = float(w_ship["an"])

    p_map, rr_map = {}, {}
    tot_by_ds: dict[str, np.ndarray] = {}
    sp_sl_by_ds: dict[str, np.ndarray] = {}
    for ds in DEV_DATASETS:
        pk = packs[ds]
        short = pk["short"]
        prior = pk["prior"]
        fllr = pk["fllr_f3"] if use_fix3_formula else pk["fllr_v1"]
        rk = pk["cos_zmean"] if use_zscore_mean else pk["cos_mean"]
        gl = pk["g2_hyb"]
        frag = pk["frag_v2"] if use_frag_v2 else pk["frag_v1"]
        loss = pk["loss_v2"] if use_frag_v2 else pk["loss_v1"]
        fla = f_w * frag + l_w * loss + an_w * pk["ana"]

        base_anchor = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
        new_sp, _ = scv2.apply_combiner(
            cv2_cfg, pk["mol_arr"], short, pk["n_mol"],
            {"ranker": rk[short], "glacier": gl[short], "flare_v1": pk["f1"][short], "flare_v2": pk["f2"][short], "iceberg": pk["ic"][short]},
            base_anchor, pk["regimes"],
        )
        sp_sl = fla[short] + new_sp
        tot = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot[short] = prior[short] + a_w * fllr[short] + sp_sl
        tot_by_ds[ds] = tot
        sp_sl_by_ds[ds] = sp_sl

        ld = pk["lib"][hide_kind]
        if e180_policy == "off":
            lib_v, cut_v = ld["off"], 0.70
        elif e180_policy == "exclude":
            lib_v, cut_v = ld["excl"], 0.70
        elif e180_policy == "high_gate":
            lib_v, cut_v = ld["hg_sim"], ld["hg_cut"]
        else:
            raise ValueError(e180_policy)

        pl, rr = eval_mrr_fast(pk["mol_arr"], pk["n_mol"], tot, pk["frank"], pk["is_ans"], lib_arr=lib_v, cutoff=cut_v)
        for mi, mid in enumerate(pk["mols"]):
            p_map[mid] = float(pl[mi])
            rr_map[mid] = float(rr[mi])
    idx = pd.Index(meta["molecule_id"].tolist(), name="molecule_id")
    return pd.Series(p_map).reindex(idx), pd.Series(rr_map).reindex(idx).fillna(0.0), tot_by_ds, sp_sl_by_ds


def build_features_for_stack(packs: dict[str, dict[str, Any]], *, use_fix3_formula: bool, use_frag_v2: bool, include_library: bool = False):
    X_by_ds = {}
    fnames_ref = None
    for ds in DEV_DATASETS:
        pk = packs[ds]
        short = pk["short"]
        fllr = pk["fllr_f3"] if use_fix3_formula else pk["fllr_v1"]
        frag = pk["frag_v2"] if use_frag_v2 else pk["frag_v1"]
        loss = pk["loss_v2"] if use_frag_v2 else pk["loss_v1"]
        rk_sl = {k: v[short] for k, v in pk["rk_parts"].items()}
        gl_sl = {k: v[short] for k, v in pk["gl_rich"].items()}
        lib_v = pk["lib"]["noref"]["hg_sim"][short] if include_library else None
        X_sl, fnames = MR.build_meta_features(
            mol_short=pk["mol_arr"][short],
            n_molecules=pk["n_mol"],
            ranker_parts=rk_sl,
            ranker_names=RANKER_NAMES,
            glacier_hybrid=pk["g2_hyb"][short],
            glacier_rich=gl_sl,
            flare_v1=pk["f1"][short],
            flare_v2=pk["f2"][short],
            frag=frag[short],
            loss=loss[short],
            ana=pk["ana"][short],
            iceberg=pk["ic"][short],
            formula_llr=fllr[short],
            formula_key=pk["fk"][short],
            regimes=pk["regimes"],
            query_ctx=pk["qctx"],
            lib_sim=lib_v,
            include_rich_glacier=True,
            include_library=include_library,
            rr_k=10.0,
        )
        X_by_ds[ds] = X_sl
        if fnames_ref is None:
            fnames_ref = fnames
        else:
            assert fnames == fnames_ref
    assert fnames_ref is not None
    return X_by_ds, fnames_ref


def _concat_np_train_stack(packs, X_by_ds, sp_sl_by_ds, a_w: float, use_fix3_formula: bool, train_folds: set[str]):
    X_list, mol_list, ans_list, off_list, base_sp_list, reg_list, ds_w_list = [], [], [], [], [], [], []
    mol_offset = 0
    ds_mol_weights = {"enveda_natural_products": 2.0, "timsbench_plant_standards": 2.0, "public_natural_products": 1.0}
    for ds in NP_DATASETS:
        pk = packs[ds]
        short = pk["short"]
        mol_sl = pk["mol_arr"][short]
        ans_sl = pk["is_ans"][short]
        m_folds = pk["mol_folds"]
        has_ans = np.bincount(mol_sl[ans_sl], minlength=pk["n_mol"]) > 0
        ok_m = np.array([(m_folds[i] in train_folds) and has_ans[i] for i in range(pk["n_mol"])], dtype=bool)
        ok_codes = np.flatnonzero(ok_m)
        if len(ok_codes) == 0:
            continue
        remap = np.full(pk["n_mol"], -1, dtype=np.int64)
        remap[ok_codes] = np.arange(len(ok_codes), dtype=np.int64) + mol_offset
        row_mask = ok_m[mol_sl]
        fllr = pk["fllr_f3"] if use_fix3_formula else pk["fllr_v1"]
        X_list.append(X_by_ds[ds][row_mask])
        mol_list.append(remap[mol_sl[row_mask]])
        ans_list.append(ans_sl[row_mask])
        off_list.append((pk["prior"][short] + a_w * fllr[short])[row_mask])
        base_sp_list.append(sp_sl_by_ds[ds][row_mask])
        reg_list.extend([pk["regimes"][i] for i in ok_codes.tolist()])
        ds_w_list.append(np.full(len(ok_codes), ds_mol_weights[ds], dtype=np.float64))
        mol_offset += len(ok_codes)
    return (np.vstack(X_list), np.concatenate(mol_list), np.concatenate(ans_list),
            np.concatenate(off_list), np.concatenate(base_sp_list), mol_offset, reg_list, np.concatenate(ds_w_list))


def fit_resid_linear(packs, X_by_ds, sp_sl_by_ds, fnames, a_w, use_fix3_formula, train_folds, *, l2: float = 5.0, include_library: bool = False):
    X, mol, ans, offset, base_sp, n_mol, regs, mol_w = _concat_np_train_stack(packs, X_by_ds, sp_sl_by_ds, a_w, use_fix3_formula, train_folds)
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    X_sc = (X - mu) / sd
    fixed_off = offset + base_sp
    ans_idx = np.flatnonzero(ans)
    mw_ans = mol_w[mol[ans_idx]]
    w_sum = float(np.sum(mw_ans))

    def _fg(w):
        logits = fixed_off + X_sc @ w
        mx = np.full(n_mol, -np.inf, dtype=np.float64)
        np.maximum.at(mx, mol, logits)
        sh = logits - mx[mol]
        ex = np.exp(sh)
        se = np.bincount(mol, weights=ex, minlength=n_mol)
        p = ex / se[mol]
        nll = -float(np.sum(mw_ans * (sh[ans_idx] - np.log(se[mol[ans_idx]])))) / w_sum
        coeff = (p - ans.astype(np.float64)) * (mol_w[mol] / w_sum)
        return nll + 0.5 * l2 * float(np.dot(w, w)), X_sc.T @ coeff + l2 * w

    res = minimize(_fg, np.zeros(X_sc.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 300})
    w_hat = res.x
    raw_pred = base_sp + X_sc @ w_hat
    target_std, g_renorm, _ = MR.compute_variance_lock(raw_pred, base_sp, mol, n_mol, regs)
    return MR.validate_config({
        "format_version": MR.FORMAT_VERSION,
        "family": "calibrated_linear_vp",
        "feature_names": fnames,
        "ranker_names": list(RANKER_NAMES),
        "include_rich_glacier": True,
        "include_library": include_library,
        "rr_k": 10.0,
        "scaler_mean": mu.tolist(),
        "scaler_std": sd.tolist(),
        "linear_weights": w_hat.tolist(),
        "use_base_backbone": True,
        "backbone_weight": 1.0,
        "residual_alpha": 1.0,
        "target_spectral_std": target_std,
        "global_renorm": g_renorm,
        "regime_renorm": None,
        "preserve_shortlist_mean": True,
        "provenance": {"l2": l2, "stack_backbone": True, "include_library": include_library},
    })


def fit_resid_mlp(packs, X_by_ds, sp_sl_by_ds, fnames, a_w, use_fix3_formula, train_folds, *, hidden: int = 16, l2: float = 0.10, seed: int = 20261128, include_library: bool = False):
    X, mol, ans, offset, base_sp, n_mol, regs, mol_w = _concat_np_train_stack(packs, X_by_ds, sp_sl_by_ds, a_w, use_fix3_formula, train_folds)
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    X_sc = (X - mu) / sd
    d, H = X_sc.shape[1], int(hidden)
    fixed_off = offset + base_sp
    rng = np.random.default_rng(seed)
    theta0 = np.concatenate([rng.normal(0.0, 0.05 / np.sqrt(d), size=(d, H)).ravel(), np.zeros(H), np.zeros(H)])
    ans_idx = np.flatnonzero(ans)
    mw_ans = mol_w[mol[ans_idx]]
    w_sum = float(np.sum(mw_ans))

    def _fg(th):
        W1 = th[: d * H].reshape(d, H)
        b1 = th[d * H : d * H + H]
        w2 = th[d * H + H :]
        A = np.tanh(X_sc @ W1 + b1)
        logits = fixed_off + A @ w2
        mx = np.full(n_mol, -np.inf, dtype=np.float64)
        np.maximum.at(mx, mol, logits)
        sh = logits - mx[mol]
        ex = np.exp(sh)
        se = np.bincount(mol, weights=ex, minlength=n_mol)
        p = ex / se[mol]
        nll = -float(np.sum(mw_ans * (sh[ans_idx] - np.log(se[mol[ans_idx]])))) / w_sum
        reg = 0.5 * l2 * (float(np.sum(W1 * W1)) + float(np.sum(w2 * w2)))
        coeff = (p - ans.astype(np.float64)) * (mol_w[mol] / w_sum)
        g_w2 = A.T @ coeff + l2 * w2
        g_A = np.outer(coeff, w2) * (1.0 - A * A)
        return nll + reg, np.concatenate([(X_sc.T @ g_A + l2 * W1).ravel(), np.sum(g_A, axis=0), g_w2])

    opt = minimize(_fg, theta0, method="L-BFGS-B", jac=True, options={"maxiter": 200})
    th = opt.x
    mlp_d = {"W1": th[: d * H].reshape(d, H).tolist(), "b1": th[d * H : d * H + H].tolist(), "w2": th[d * H + H :].tolist(), "b2": 0.0}
    raw_pred = base_sp + MR.eval_residual_mlp(mlp_d, X_sc)
    target_std, g_renorm, _ = MR.compute_variance_lock(raw_pred, base_sp, mol, n_mol, regs)
    return MR.validate_config({
        "format_version": MR.FORMAT_VERSION,
        "family": "residual_mlp_vp",
        "feature_names": fnames,
        "ranker_names": list(RANKER_NAMES),
        "include_rich_glacier": True,
        "include_library": include_library,
        "rr_k": 10.0,
        "scaler_mean": mu.tolist(),
        "scaler_std": sd.tolist(),
        "linear_weights": np.zeros(d).tolist(),
        "use_base_backbone": True,
        "backbone_weight": 1.0,
        "residual_alpha": 1.0,
        "mlp": mlp_d,
        "target_spectral_std": target_std,
        "global_renorm": g_renorm,
        "regime_renorm": None,
        "preserve_shortlist_mean": True,
        "provenance": {"hidden": hidden, "l2": l2, "seed": seed, "stack_backbone": True, "include_library": include_library},
    })


def eval_meta_oof_on_stack(meta, packs, X_by_ds, tot_base_by_ds, sp_sl_by_ds, fnames, a_w, use_fix3_formula, fit_fn, *, e180_policy="high_gate", hide_kind="noref"):
    p_map, rr_map = {}, {}
    shrink_vals = []
    for hold_f in range(5):
        tf = {str(f) for f in range(5) if f != hold_f}
        cfg = fit_fn(tf)
        for ds in DEV_DATASETS:
            pk = packs[ds]
            hm = pk["mol_folds"] == str(hold_f)
            if not hm.any():
                continue
            short = pk["short"]
            new_sp, st = MR.apply_meta_reranker(cfg, pk["mol_arr"][short], pk["n_mol"], X_by_ds[ds], fnames, sp_sl_by_ds[ds], regimes=pk["regimes"])
            if ds in NP_DATASETS:
                shrink_vals.append(float(st["shrinkage_pct"]))
            fllr = pk["fllr_f3"] if use_fix3_formula else pk["fllr_v1"]
            tot = tot_base_by_ds[ds].copy()
            tot[short] = pk["prior"][short] + a_w * fllr[short] + new_sp
            ld = pk["lib"][hide_kind]
            lib_v, cut_v = (ld["hg_sim"], ld["hg_cut"]) if e180_policy == "high_gate" else ((ld["excl"], 0.70) if e180_policy == "exclude" else (ld["off"], 0.70))
            pl, rr = eval_mrr_fast(pk["mol_arr"], pk["n_mol"], tot, pk["frank"], pk["is_ans"], lib_arr=lib_v, cutoff=cut_v)
            for mi in np.flatnonzero(hm).tolist():
                mid = pk["mols"][mi]
                p_map[mid] = float(pl[mi])
                rr_map[mid] = float(rr[mi])
    idx = pd.Index(meta["molecule_id"].tolist(), name="molecule_id")
    return pd.Series(p_map).reindex(idx), pd.Series(rr_map).reindex(idx).fillna(0.0), round(float(np.mean(shrink_vals)), 3)


def quiet_glacier_benchmark() -> dict[str, Any]:
    """Isolated CPU benchmark with ZERO competing processes + Kaggle 2x T4 GPU projection."""
    import torch
    from rdkit import Chem
    from pipeline.glacier import timstof, merge_rows, strongest

    log("=== Isolated GLACIER Speedup & FP32 Parity Benchmark (quiet CPU) ===")
    env_c = pq.read_table(DEV_CANDS, filters=[("dataset", "=", "enveda_natural_products")], columns=["smiles"]).column("smiles").to_pylist()
    uniq_s, seen_s = [], set()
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
    out = {}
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

        def _md(a_list, b_list):
            md = 0.0
            for p1, p2 in zip(a_list, b_list):
                d1 = {round(float(m), 4): float(v) for m, v in zip(p1[0], p1[1])}
                d2 = {round(float(m), 4): float(v) for m, v in zip(p2[0], p2[1])}
                md = max(md, max((abs(d1.get(k, 0.0) - d2.get(k, 0.0)) for k in set(d1) | set(d2)), default=0.0))
            return md

        # Warmup
        _ = _eval_b(timstof.prepare(rep_f[:3], rep_e[:3], rep_a[:3], rep_i[:3], inten_instruments=ii), fast=False)
        t0 = time.perf_counter()
        o_single = [_eval_b(timstof.prepare([f], [e], [a], [ins], inten_instruments=ii), fast=False)[0]
                    for f, e, a, ins in zip(rep_f, rep_e, rep_a, rep_i)]
        t_single = time.perf_counter() - t0

        t0 = time.perf_counter()
        o_full = _eval_b(timstof.prepare(rep_f, rep_e, rep_a, rep_i, inten_instruments=ii), fast=False)
        t_full = time.perf_counter() - t0

        t0 = time.perf_counter()
        o_dedup = _eval_b(timstof.prepare_dedup(feats, mol_idx, rep_e, rep_a, rep_i, inten_instruments=ii), fast=True)
        t_dedup = time.perf_counter() - t0

        # Memory / edge_input bytes savings
        b_full = timstof.prepare(rep_f, rep_e, rep_a, rep_i, inten_instruments=ii)
        b_ded = timstof.prepare_dedup(feats, mol_idx, rep_e, rep_a, rep_i, inten_instruments=ii)
        mb_full = b_full["graphormer"]["edge_input"].numel() * 4 / 1e6
        mb_ded = b_ded["unique_graphormer"]["edge_input"].numel() * 4 / 1e6

        out[label] = {
            "n_smiles": len(bench_smis),
            "n_jobs": len(rep_f),
            "t_single_s": round(t_single, 3),
            "t_full_batch_s": round(t_full, 3),
            "t_dedup_fast_s": round(t_dedup, 3),
            "speedup_vs_single": round(t_single / t_dedup, 2),
            "speedup_vs_full_batch": round(t_full / t_dedup, 2),
            "edge_input_mb_full": round(mb_full, 2),
            "edge_input_mb_dedup": round(mb_ded, 2),
            "edge_input_reduction": round(mb_full / mb_ded, 2),
            "max_abs_diff_full_vs_dedup": float(f"{_md(o_full, o_dedup):.3e}"),
        }
        log(f"  [GLACIER quiet {label}] single={t_single:.3f}s | full_B48={t_full:.3f}s | dedup_fast={t_dedup:.3f}s "
            f"({t_single/t_dedup:.2f}x vs single, {t_full/t_dedup:.2f}x vs full, edge_MB {mb_full:.1f}->{mb_ded:.1f}, max_diff={out[label]['max_abs_diff_full_vs_dedup']:.2e})")
        del model
    return out


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta, packs, cv2_cfg, w_ship = load_stacked_packs()
    a_w = float(w_ship["a"])

    out: dict[str, Any] = {"strict_casmi_lock": True, "stacked_noref": {}, "stacked_twins": {}}

    # Step-by-step stacked ablation (noref AND twins)
    steps = [
        ("S0_wave_d_base", dict(use_fix3_formula=False, loss_floor_zero=False, use_frag_v2=False, use_zscore_mean=False, e180_policy="off")),
        ("S1_+fix1_formula", dict(use_fix3_formula=True, loss_floor_zero=False, use_frag_v2=False, use_zscore_mean=False, e180_policy="off")),
        ("S2_+fix2_l0_fragv2", dict(use_fix3_formula=True, loss_floor_zero=True, use_frag_v2=True, use_zscore_mean=False, e180_policy="off")),
        ("S3_+fix3_zscore_mean", dict(use_fix3_formula=True, loss_floor_zero=True, use_frag_v2=True, use_zscore_mean=True, e180_policy="off")),
        ("S4_+fix5_e180_highgate", dict(use_fix3_formula=True, loss_floor_zero=True, use_frag_v2=True, use_zscore_mean=True, e180_policy="high_gate")),
        ("S4_alt_no_zscore_mean", dict(use_fix3_formula=True, loss_floor_zero=True, use_frag_v2=True, use_zscore_mean=False, e180_policy="high_gate")),
    ]

    log("=== Cumulative Stacked Ablation (Fixes 1 + 2 + 3 + 5) on Dev Folds 0-4 ===")
    s4_tot_nr = s4_sp_nr = None
    p0_nr = rr0_nr = p0_tw = rr0_tw = None
    for hk in ("noref", "twins"):
        log(f"--- Library hide mode: {hk} ---")
        for sname, kw in steps:
            p_s, rr_s, tot_s, sp_s = score_step(meta, packs, cv2_cfg, w_ship, hide_kind=hk, **kw)
            if sname == "S0_wave_d_base":
                if hk == "noref":
                    p0_nr, rr0_nr = p_s, rr_s
                else:
                    p0_tw, rr0_tw = p_s, rr_s
            if sname == "S4_+fix5_e180_highgate" and hk == "noref":
                s4_tot_nr, s4_sp_nr = tot_s, sp_s
            pb, rrb = (p0_nr, rr0_nr) if hk == "noref" else (p0_tw, rr0_tw)
            res = summarize_oof(meta, pb, rrb, p_s, rr_s)
            out[f"stacked_{hk}"][sname] = res
            log(fmt_row(f"{sname} [{hk}]", res))

    # Step 5: Stack Fix 7 Meta-Reranker ON TOP OF S4 (with v2 fragments + Fix 3 formula + l>=0 + zscore_mean + e180 high_gate!)
    log("=== Step 5: Stacked Fix 7 Meta-Reranker (5-fold OOF on S4 backbone, noref & twins) ===")
    X_nolib, fnames_nolib = build_features_for_stack(packs, use_fix3_formula=True, use_frag_v2=True, include_library=False)
    X_withlib, fnames_withlib = build_features_for_stack(packs, use_fix3_formula=True, use_frag_v2=True, include_library=True)

    meta_models = [
        ("S5_A2_linear_l2_5", X_nolib, fnames_nolib, lambda tf: fit_resid_linear(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, tf, l2=5.0, include_library=False)),
        ("S5_A2_linear_l2_10", X_nolib, fnames_nolib, lambda tf: fit_resid_linear(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, tf, l2=10.0, include_library=False)),
        ("S5_B2_mlp_h8_l2_0.10", X_nolib, fnames_nolib, lambda tf: fit_resid_mlp(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, tf, hidden=8, l2=0.10, seed=20261128, include_library=False)),
        ("S5_B2_mlp_h16_l2_0.10", X_nolib, fnames_nolib, lambda tf: fit_resid_mlp(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, tf, hidden=16, l2=0.10, seed=20261128, include_library=False)),
        ("S5_B2_mlp_h16_l2_0.10_s2", X_nolib, fnames_nolib, lambda tf: fit_resid_mlp(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, tf, hidden=16, l2=0.10, seed=42, include_library=False)),
        ("S5_B2_mlp_h16_l2_0.10_s3", X_nolib, fnames_nolib, lambda tf: fit_resid_mlp(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, tf, hidden=16, l2=0.10, seed=777, include_library=False)),
        ("S5_B2_mlp_h16_l2_0.10_withlib", X_withlib, fnames_withlib, lambda tf: fit_resid_mlp(packs, X_withlib, s4_sp_nr, fnames_withlib, a_w, True, tf, hidden=16, l2=0.10, seed=20261128, include_library=True)),
        ("S5_A2_linear_l2_5_withlib", X_withlib, fnames_withlib, lambda tf: fit_resid_linear(packs, X_withlib, s4_sp_nr, fnames_withlib, a_w, True, tf, l2=5.0, include_library=True)),
    ]

    for mname, X_m, fn_m, fit_fn in meta_models:
        for hk in ("noref", "twins"):
            p_m, rr_m, sh = eval_meta_oof_on_stack(meta, packs, X_m, s4_tot_nr, s4_sp_nr, fn_m, a_w, True, fit_fn, e180_policy="high_gate", hide_kind=hk)
            pb, rrb = (p0_nr, rr0_nr) if hk == "noref" else (p0_tw, rr0_tw)
            res = summarize_oof(meta, pb, rrb, p_m, rr_m)
            res["mean_shrinkage_pct"] = sh
            out[f"stacked_{hk}"][mname] = res
            if hk == "noref":
                log(fmt_row(f"{mname} [noref, sh={sh:+.2f}%]", res))
            else:
                log(fmt_row(f"{mname} [twins, sh={sh:+.2f}%]", res))

    # Save BOTH dev-locked winning meta-rerankers (Linear A2 l2=10 AND Residual MLP h16 l2=0.10) fitted on all NP folds 0-4!
    all_04 = {"0", "1", "2", "3", "4"}
    cfg_lin = fit_resid_linear(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, all_04, l2=10.0, include_library=False)
    cfg_mlp = fit_resid_mlp(packs, X_nolib, s4_sp_nr, fnames_nolib, a_w, True, all_04, hidden=16, l2=0.10, seed=20261128, include_library=False)
    lin_path = RESULTS_DIR / "meta_reranker_linear_dev.json"
    mlp_path = RESULTS_DIR / "meta_reranker_mlp_dev.json"
    lin_sha = MR.save_config(cfg_lin, lin_path)
    mlp_sha = MR.save_config(cfg_mlp, mlp_path)
    out["saved_artifacts"] = {
        "linear": {"path": str(lin_path), "sha256": lin_sha, "global_renorm": cfg_lin["global_renorm"]},
        "mlp": {"path": str(mlp_path), "sha256": mlp_sha, "global_renorm": cfg_mlp["global_renorm"]},
    }
    w_arr = np.asarray(cfg_lin["linear_weights"], dtype=np.float64)
    top_idx = np.argsort(-np.abs(w_arr))[:15]
    out["saved_artifacts"]["linear"]["top_weights"] = {fnames_nolib[i]: round(float(w_arr[i]), 4) for i in top_idx}
    log(f"  Saved {lin_path} ({lin_sha[:12]}) & {mlp_path} ({mlp_sha[:12]})")

    # Isolated quiet GLACIER benchmark
    out["glacier_quiet_benchmark"] = quiet_glacier_benchmark()

    out_json = WORK_DIR / "ablation_stacked_dev.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    log(f"Saved {out_json} in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
