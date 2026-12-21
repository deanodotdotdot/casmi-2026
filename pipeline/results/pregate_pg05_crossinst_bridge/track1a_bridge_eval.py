"""PG-05 Evaluation 2: Track 1A Cross-Instrument Library Likelihood Check (W13-A1 Follow-Up).

Scores `dev04` (`enveda_0_4`, `timsbench`, `np_0_4`, `dev_pubchem_only`, `gnps_0_4` in `noref` & `twins`)
library matches under calibrated asymmetric `Orbitrap/QTOF -> timsTOF` peak-survival log-likelihood
alongside frozen `wave_d_s4_t1a_v2_t1c` (`0%` prior shrinkage, strictly `fold in {'0'..'4'}`, `0` CASMI reads).

Specifically checks:
  1. Separation of `W13-A1`'s `11` Enveda false library promotions (and all `np_0_4` false promotions)
     from true `twins` hits using pure spectral cross-instrument likelihood (`ll_mean`, `ll_wmean`,
     `surv_recall`, `ent_trans`).
  2. Strict 5-fold nested OOF evaluation of cross-instrument LL gates and additive/blended `lib_sim`.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import config as CFG
from pipeline.evaluation import judge
from pipeline.isomer_rank import library_match as LM
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR, TOL_DA, _entropy_similarity
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra, resolve
from pipeline.paths import INPUTS
from pipeline.results.pregate_pg05_crossinst_bridge.bridge_model import (
    BridgeModels,
    compute_descriptors_map,
    extract_spectrum_peak_features,
    match_peak_intensities,
    normalize_spectrum,
    parse_ce,
    translate_spectrum,
)
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.results.track1_w9d_analogue_prior.common import paired_diff
from pipeline.results.track1a_w13_neural_veto.common import rr_from_perm

FOLDS: tuple[str, ...] = ("0", "1", "2", "3", "4")
Q_BG = 0.05  # background random-match probability within 0.01 Da


def _order_candidates(tot: np.ndarray, lib_sim: np.ndarray | None, lib_cut: float | np.ndarray, mol_arr: np.ndarray, n_mol: int) -> np.ndarray:
    """Exact production ordering matching `pipeline/isomer_rank/score.py`: promoted (`lib >= cut`) first by `lib` desc, then `tot` desc."""
    if lib_sim is None:
        return np.lexsort((-tot, mol_arr))
    prom = np.isfinite(lib_sim) & (lib_sim >= lib_cut)
    prom_score = np.where(prom, lib_sim, -1.0)
    return np.lexsort((-tot, -prom_score, -prom.astype(np.int8), mol_arr))


def _load_obs_metadata(obs_keys_needed: set[bytes], combined_path: Path) -> dict[bytes, tuple[str, float, float, str]]:
    """Fast scan of `combined.parquet` metadata for only the needed `observation_key`s."""
    if not obs_keys_needed:
        return {}
    needed_str = {k.decode("ascii", errors="ignore") for k in obs_keys_needed}
    cols = ["observation_key", "instrument_class", "collision_energy_ev", "normalized_smiles"]
    pf = pq.ParquetFile(combined_path)
    out: dict[bytes, tuple[str, float, float, str]] = {}
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=cols)
        ok_col = tbl.column("observation_key").to_pylist()
        hit_idx = [i for i, k in enumerate(ok_col) if k in needed_str]
        if not hit_idx:
            continue
        ic_col = tbl.column("instrument_class").to_pylist()
        ce_col = tbl.column("collision_energy_ev").to_pylist()
        sm_col = tbl.column("normalized_smiles").to_pylist()
        for i in hit_idx:
            k_b = ok_col[i].encode("ascii")
            ce_m, is_st = parse_ce(ce_col[i])
            out[k_b] = (str(ic_col[i] or "unknown"), ce_m, is_st, str(sm_col[i] or ""))
    return out


def _asymmetric_ll_and_translated_sim(
    q_mz: np.ndarray,
    q_int: np.ndarray,
    q_prec: float,
    r_mz: np.ndarray,
    r_int: np.ndarray,
    r_prec: float,
    r_adduct: str,
    r_inst: str,
    r_ce: float,
    r_stepped: float,
    desc: tuple[float, float, float, float, float],
    models: BridgeModels,
) -> tuple[float, float, float, float]:
    """Return `(ll_mean, ll_wmean, surv_recall, ent_trans)` for one `(timsTOF query, Orbitrap/QTOF ref)` pair."""
    rmz, rint = normalize_spectrum(r_mz, r_int)
    qmz, qint = normalize_spectrum(q_mz, q_int)
    if len(rmz) < 2 or len(qmz) < 2:
        return float("nan"), float("nan"), float("nan"), 0.0

    is_neg_str = "negative" if r_adduct.endswith("-") else "positive"
    X_pk, keep, x_prec = extract_spectrum_peak_features(
        rmz, rint, r_prec, r_adduct, is_neg_str, r_inst, r_ce, r_stepped, desc,
    )
    if len(keep) == 0:
        return float("nan"), float("nan"), float("nan"), 0.0

    p_surv = models.clf_surv.predict_proba(X_pk)[:, 1]
    pred_logi = models.reg_logi.predict(X_pk)
    p_prec = float(models.clf_prec.predict_proba(x_prec.reshape(1, -1))[0, 1])
    pred_prec_logi = float(models.reg_prec.predict(x_prec.reshape(1, -1))[0])

    # Fragment-only peaks (below precursor) for asymmetric survival log-likelihood
    eff_prec = min(q_prec, r_prec)
    k_mzs = rmz[keep]
    k_ints = rint[keep]
    frag_mask = (k_mzs < eff_prec - BELOW_PRECURSOR) & (k_ints >= 0.01)
    if np.any(frag_mask):
        fmz = k_mzs[frag_mask]
        fint = k_ints[frag_mask]
        fp = np.clip(p_surv[frag_mask], 0.02, 0.98)
        matched_q = match_peak_intensities(fmz, qmz, qint, tol=TOL_DA)
        y = (matched_q >= 0.01).astype(np.float64)

        ll_vec = y * np.log(fp / Q_BG) + (1.0 - y) * np.log((1.0 - fp) / (1.0 - Q_BG))
        ll_mean = float(np.mean(ll_vec))
        w = np.sqrt(fint)
        ll_wmean = float(np.sum(w * ll_vec) / max(float(np.sum(w)), 1e-12))
        surv_recall = float(np.sum(fp * y) / max(float(np.sum(fp)), 1e-12))
    else:
        ll_mean = float("nan")
        ll_wmean = float("nan")
        surv_recall = float("nan")

    tr_mz, tr_int = translate_spectrum(
        rmz, keep, p_surv, pred_logi,
        prec_mz=r_prec, p_prec_surv=p_prec, pred_prec_logi=pred_prec_logi,
        tau=models.tau, weight_by_prob=True,
    )
    ent_trans = float(_entropy_similarity(qmz, qint, eff_prec, tr_mz, tr_int, eff_prec, TOL_DA, BELOW_PRECURSOR))
    return ll_mean, ll_wmean, surv_recall, ent_trans


def run_track1a_bridge_evaluation(
    models: BridgeModels,
    *,
    model_label: str = "clean_unweighted",
    min_lib_to_score: float = 0.45,
) -> dict[str, Any]:
    """Run PG-05 Evaluation 2 on `dev04` (`enveda_0_4`, `timsbench`, `np_0_4`, `gnps_0_4`, `dev_pubchem_only`)."""
    t0 = time.perf_counter()
    cube_dir = INPUTS / "dev04_cube"
    mols_df = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    # Strictly dev04 folds 0..4 only (zero CASMI)
    assert not any("casmi" in str(d).lower() for d in mols_df["dataset"].unique())

    mids_all = mols_df["molecule_id"].astype(str).tolist()
    mid_to_idx = {m: i for i, m in enumerate(mids_all)}
    masks = judge.build_slice_masks(mols_df, tier="dev04")
    masks["gnps_pubchem_only"] = masks["gnps_0_4"] & masks["dev_pubchem_only"]
    folds = mols_df["fold"].astype(str).to_numpy()
    is_dev_fold = np.isin(folds, FOLDS)
    dev_mid_set = {mids_all[i] for i in np.flatnonzero(is_dev_fold)}

    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = judge.needed_channels_for_spec(spec)
    channels = {c: pq.read_table(cube_dir / "channels" / f"{c}.parquet").to_pandas() for c in needed}

    # Capture exact `wave_d_s4_t1a_v2_t1c` (tot, lib_sim, lib_cut) across all 4 dev04 datasets x {noref, twins, nolib}
    captured: dict[tuple[str, str], dict[str, Any]] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        tot, lib, cut = apply_t1a_v2_t1c(ds, ctx)
        mode = str(ctx["mode"])
        captured[(ds, mode)] = {
            "tot": np.array(tot, dtype=np.float64, copy=True),
            "lib": None if lib is None else np.array(lib, dtype=np.float64, copy=True),
            "cut": cut if np.isscalar(cut) else np.array(cut, dtype=np.float64, copy=True),
            "mols": list(ctx["mols"]),
            "mol_arr": np.array(ctx["mol_arr"], dtype=np.int64, copy=True),
            "keys": ctx["candidates"]["key"].astype(str).tolist(),
            "is_answer": ctx["candidates"]["is_answer"].to_numpy(dtype=bool),
            "e180_mask": ctx["candidates"]["e180_mask"].to_numpy(dtype=bool),
        }
        return tot, lib, cut

    # Run judge scorer to populate `captured` cleanly (no log, strictly dev04)
    judge.score_arrangement_on_cube(
        mols_df, base, channels, spec,
        cube_dir=cube_dir, tier="dev04", hook=_capture_hook,
    )

    ref = Reference(INPUTS / "isomer_rank" / "reference")
    combined_path = INPUTS / "clean" / "combined.parquet"

    # Pass 1: collect all needed reference observation_keys for candidates with lib >= min_lib_to_score
    # (and also true answers in twins with lib > 0 so we can inspect cross-instrument missed twins!)
    obs_keys_needed: set[bytes] = set()
    cand_work: dict[tuple[str, str], list[tuple[int, int, list[int]]]] = {}

    for ds in judge.DC.DEV_DATASETS:
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        mols = captured[(ds, "noref")]["mols"]
        qspec = read_spectra(resolve(run_dir / "spectra"), mols)
        # Group query spectrum indices by molecule index
        q_by_mol: list[list[int]] = [[] for _ in range(len(mols))]
        for qi, qm in enumerate(qspec["mol"]):
            q_by_mol[int(qm)].append(qi)

        for mode in ("noref", "twins"):
            st = captured[(ds, mode)]
            lib = st["lib"]
            is_ans = st["is_answer"]
            mol_arr = st["mol_arr"]
            keys = st["keys"]
            key_index = ref.key_index(keys)
            hidden, _ = LM.read_hide(run_dir / f"hide_{mode}.parquet", mols, ref)
            hidden_set = set(hidden.tolist()) if hidden is not None and len(hidden) else set()

            # Rows to evaluate: lib >= min_lib_to_score OR (mode == 'twins' and is_ans and lib > 0)
            target_rows = np.flatnonzero(
                (np.isfinite(lib) & (lib >= min_lib_to_score))
                | ((mode == "twins") & is_ans & np.isfinite(lib) & (lib > 0.0))
            )
            work_list: list[tuple[int, int, list[int]]] = []
            for row_i in target_rows:
                ki = int(key_index[row_i])
                if ki < 0:
                    continue
                mi = int(mol_arr[row_i])
                q_idxs = q_by_mol[mi]
                if not q_idxs:
                    continue
                q_adducts = {str(qspec["adduct"][qi]) for qi in q_idxs}
                compat_adducts: set[str] = set()
                for qa in q_adducts:
                    compat_adducts.add(qa)
                    compat_adducts.update(LM.COMPATIBLE_ADDUCTS.get(qa, ()))
                vis_r: list[int] = []
                for ad in compat_adducts:
                    ad_idx = ref.adduct_code.get(ad)
                    if ad_idx is None:
                        continue
                    g_code = ki * len(ref.adducts) + ad_idx
                    pos = int(np.searchsorted(ref.group_codes, g_code))
                    if pos < len(ref.group_codes) and int(ref.group_codes[pos]) == g_code:
                        rs, re_ = int(ref.group_starts[pos]), int(ref.group_starts[pos + 1])
                        base_code = mi * ref.n
                        for ri in range(rs, re_):
                            if (base_code + ri) in hidden_set:
                                continue
                            vis_r.append(ri)
                            obs_keys_needed.add(bytes(ref.spectrum_observation_key[ri]))
                if vis_r:
                    work_list.append((int(row_i), mi, vis_r))
            cand_work[(ds, mode)] = work_list

    obs_meta = _load_obs_metadata(obs_keys_needed, combined_path)
    desc_map = compute_descriptors_map([v[3] for v in obs_meta.values() if v[3]], n_workers=4)

    # Pass 2: compute cross-instrument bridge features per candidate row
    bridge_feats: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for ds in judge.DC.DEV_DATASETS:
        run_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        mols = captured[(ds, "noref")]["mols"]
        qspec = read_spectra(resolve(run_dir / "spectra"), mols)
        q_by_mol2: list[list[int]] = [[] for _ in range(len(mols))]
        for qi, qm in enumerate(qspec["mol"]):
            q_by_mol2[int(qm)].append(qi)

        for mode in ("noref", "twins"):
            st = captured[(ds, mode)]
            n_rows = len(st["tot"])
            ll_mean_arr = np.full(n_rows, np.nan, dtype=np.float64)
            ll_wmean_arr = np.full(n_rows, np.nan, dtype=np.float64)
            surv_rec_arr = np.full(n_rows, np.nan, dtype=np.float64)
            ent_trans_arr = np.full(n_rows, np.nan, dtype=np.float64)
            best_is_cross = np.zeros(n_rows, dtype=bool)
            best_inst_arr = np.full(n_rows, "", dtype=object)

            for row_i, mi, vis_r in cand_work[(ds, mode)]:
                q_idxs = q_by_mol2[mi]

                best_raw_ent = -1.0
                best_qr = None
                for qi in q_idxs:
                    qa = str(qspec["adduct"][qi])
                    compat = {qa} | set(LM.COMPATIBLE_ADDUCTS.get(qa, ()))
                    qmz = qspec["mz"][qspec["off"][qi] : qspec["off"][qi + 1]]
                    qint = qspec["it"][qspec["off"][qi] : qspec["off"][qi + 1]]
                    qprec = float(qspec["precursor_mz"][qi])
                    for ri in vis_r:
                        ra = ref.adducts[int(ref.spectrum_adduct[ri])]
                        if ra not in compat:
                            continue
                        rmz = ref.peak_mz[ref.spectrum_peak_starts[ri] : ref.spectrum_peak_starts[ri + 1]]
                        rint = ref.peak_intensity[ref.spectrum_peak_starts[ri] : ref.spectrum_peak_starts[ri + 1]]
                        rprec = float(ref.spectrum_precursor_mz[ri])
                        eff_p = min(qprec, rprec)
                        ent = float(_entropy_similarity(qmz, qint, eff_p, rmz, rint, eff_p, TOL_DA, BELOW_PRECURSOR))
                        if ent > best_raw_ent:
                            best_raw_ent = ent
                            best_qr = (qmz, qint, qprec, rmz, rint, rprec, ra, ri)

                if best_qr is None:
                    continue
                qmz, qint, qprec, rmz, rint, rprec, ra, ri = best_qr
                ok_b = bytes(ref.spectrum_observation_key[ri])
                r_inst, r_ce, r_stepped, r_smi = obs_meta.get(ok_b, ("unknown", float("nan"), 0.0, ""))
                best_inst_arr[row_i] = r_inst
                if r_inst in ("Orbitrap", "QTOF"):
                    best_is_cross[row_i] = True
                    desc = desc_map.get(r_smi, (float("nan"),) * 5)
                    llm, llw, srec, etr = _asymmetric_ll_and_translated_sim(
                        qmz, qint, qprec, rmz, rint, rprec, ra, r_inst, r_ce, r_stepped, desc, models
                    )
                    ll_mean_arr[row_i] = llm
                    ll_wmean_arr[row_i] = llw
                    surv_rec_arr[row_i] = srec
                    ent_trans_arr[row_i] = etr
                else:
                    # Same-instrument (timsTOF) or unknown: keep raw entropy as translated sim
                    ent_trans_arr[row_i] = best_raw_ent

            bridge_feats[(ds, mode)] = {
                "ll_mean": ll_mean_arr,
                "ll_wmean": ll_wmean_arr,
                "surv_recall": surv_rec_arr,
                "ent_trans": ent_trans_arr,
                "is_cross": best_is_cross,
                "best_inst": best_inst_arr,
            }

    # Compute baseline RR@25 for noref, twins, nolib
    n_all_mols = len(mids_all)
    rr_base: dict[str, np.ndarray] = {}
    has_ref_mask = np.zeros(n_all_mols, dtype=bool)
    for mode in ("noref", "twins", "nolib"):
        rr = np.zeros(n_all_mols, dtype=np.float64)
        for ds in judge.DC.DEV_DATASETS:
            st = captured[(ds, mode)]
            perm = _order_candidates(st["tot"], st["lib"], st["cut"], st["mol_arr"], len(st["mols"]))
            rr_ds, _ = rr_from_perm(st["mol_arr"], len(st["mols"]), perm, st["is_answer"])
            for local_i, m in enumerate(st["mols"]):
                rr[mid_to_idx[m]] = rr_ds[local_i]
            if mode == "twins":
                ans_rows = np.flatnonzero(st["is_answer"])
                for r_i in ans_rows:
                    if st["lib"] is not None and np.isfinite(st["lib"][r_i]) and st["lib"][r_i] > 0.0:
                        has_ref_mask[mid_to_idx[st["mols"][int(st["mol_arr"][r_i])]]] = True
        rr_base[mode] = rr

    # Diagnostic 1: Separate W13-A1's 11 Enveda false promotions (and all NP false promos) from true twins hits
    diag_sep: dict[str, Any] = {}
    for ds in ("enveda_natural_products", "public_natural_products", "timsbench_plant_standards", "gnps_timstof_stress"):
        st_nr = captured[(ds, "noref")]
        bf_nr = bridge_feats[(ds, "noref")]
        st_tw = captured[(ds, "twins")]
        bf_tw = bridge_feats[(ds, "twins")]

        # Identify hurt molecules in noref (rr_noref < rr_nolib), strictly fold in {'0'..'4'}
        hurt_mols = {
            m for m in st_nr["mols"]
            if m in dev_mid_set and rr_base["noref"][mid_to_idx[m]] < rr_base["nolib"][mid_to_idx[m]] - 1e-12
        }
        # Top promoted candidate per hurt molecule (false promotion)
        false_prom_rows: list[int] = []
        prom_nr = np.isfinite(st_nr["lib"]) & (st_nr["lib"] >= st_nr["cut"])
        for local_i, m in enumerate(st_nr["mols"]):
            if m not in hurt_mols:
                continue
            rows_m = np.flatnonzero((st_nr["mol_arr"] == local_i) & prom_nr & (~st_nr["is_answer"]))
            if len(rows_m) > 0:
                best_r = rows_m[int(np.argmax(st_nr["lib"][rows_m]))]
                false_prom_rows.append(int(best_r))

        # True promoted answers in twins (strictly fold in {'0'..'4'})
        in_dev_tw = np.array([st_tw["mols"][int(mi)] in dev_mid_set for mi in st_tw["mol_arr"]], dtype=bool)
        prom_tw = in_dev_tw & np.isfinite(st_tw["lib"]) & (st_tw["lib"] >= st_tw["cut"]) & st_tw["is_answer"]
        true_prom_rows = np.flatnonzero(prom_tw).tolist()
        # Unpromoted true answers in twins with lib > 0 (strictly fold in {'0'..'4'})
        miss_tw = in_dev_tw & np.isfinite(st_tw["lib"]) & (st_tw["lib"] > 0.0) & (st_tw["lib"] < st_tw["cut"]) & st_tw["is_answer"]
        miss_tw_rows = np.flatnonzero(miss_tw).tolist()

        def _row_stats(rows: list[int], st: dict[str, Any], bf: dict[str, np.ndarray]) -> dict[str, Any]:
            if not rows:
                return {"n": 0}
            arr_r = np.array(rows, dtype=np.int64)
            cross = bf["is_cross"][arr_r]
            n_cross = int(np.sum(cross))
            out: dict[str, Any] = {
                "n": len(rows),
                "n_cross_inst": n_cross,
                "frac_cross_inst": round(n_cross / len(rows), 4),
                "median_lib_sim": round(float(np.nanmedian(st["lib"][arr_r])), 4),
            }
            if n_cross > 0:
                cr = arr_r[cross]
                for k in ("ll_mean", "ll_wmean", "surv_recall", "ent_trans"):
                    v = bf[k][cr]
                    v = v[np.isfinite(v)]
                    out[f"cross_median_{k}"] = round(float(np.median(v)), 4) if len(v) else float("nan")
            return out

        # ROC-AUC separating cross-instrument true twins promos (1) vs false noref promos (0)
        aucs: dict[str, float] = {}
        f_cross = [r for r in false_prom_rows if bf_nr["is_cross"][r]]
        t_cross = [r for r in true_prom_rows if bf_tw["is_cross"][r]]
        if len(f_cross) >= 2 and len(t_cross) >= 2:
            y_bin = np.array([0] * len(f_cross) + [1] * len(t_cross), dtype=np.int32)
            for feat_name in ("ll_mean", "ll_wmean", "surv_recall", "ent_trans"):
                vals = np.concatenate([bf_nr[feat_name][f_cross], bf_tw[feat_name][t_cross]])
                ok = np.isfinite(vals)
                if np.sum(ok) >= 4 and len(np.unique(y_bin[ok])) == 2:
                    aucs[feat_name] = round(float(roc_auc_score(y_bin[ok], vals[ok])), 4)
            # Also raw lib_sim AUC on the same cross-instrument subset for comparison
            raw_vals = np.concatenate([st_nr["lib"][f_cross], st_tw["lib"][t_cross]])
            aucs["raw_lib_sim"] = round(float(roc_auc_score(y_bin, raw_vals)), 4)

        diag_sep[ds] = {
            "n_hurt_noref_mols": len(hurt_mols),
            "false_promos_noref": _row_stats(false_prom_rows, st_nr, bf_nr),
            "true_promos_twins": _row_stats(true_prom_rows, st_tw, bf_tw),
            "missed_true_twins_with_ref": _row_stats(miss_tw_rows, st_tw, bf_tw),
            "cross_inst_separation_roc_auc": aucs,
        }

    # Diagnostic 2: Evaluate candidate Track 1A variants (veto gates & additive blends) on dev04
    def _eval_variant(variant_fn) -> dict[str, Any]:
        rr_new: dict[str, np.ndarray] = {"nolib": rr_base["nolib"].copy()}
        for mode in ("noref", "twins"):
            rr = np.zeros(n_all_mols, dtype=np.float64)
            for ds in judge.DC.DEV_DATASETS:
                st = captured[(ds, mode)]
                bf = bridge_feats[(ds, mode)]
                lib_mod, cut_mod = variant_fn(st, bf)
                perm = _order_candidates(st["tot"], lib_mod, cut_mod, st["mol_arr"], len(st["mols"]))
                rr_ds, _ = rr_from_perm(st["mol_arr"], len(st["mols"]), perm, st["is_answer"])
                for local_i, m in enumerate(st["mols"]):
                    rr[mid_to_idx[m]] = rr_ds[local_i]
            rr_new[mode] = rr

        all_masks = dict(masks)
        all_masks["np_0_4_has_ref"] = masks["np_0_4"] & has_ref_mask
        out: dict[str, Any] = {}
        for mode in ("noref", "twins"):
            sls = ["np_0_4", "enveda_0_4", "timsbench", "dev_pubchem_only", "gnps_0_4", "gnps_pubchem_only"]
            if mode == "twins":
                sls.append("np_0_4_has_ref")
            out[mode] = {sl: paired_diff(rr_new[mode], rr_base[mode], all_masks[sl]) for sl in sls}
        return out

    variants: dict[str, Any] = {}
    # (A) Cross-instrument survival-recall & LL hard-veto gates (marginal < 0.85 and all)
    for thr in (0.30, 0.40, 0.50, 0.60):
        def _make_srec(t: float, marginal_only: bool):
            def _fn(st, bf):
                lib = st["lib"].copy()
                cut = st["cut"]
                mask = bf["is_cross"] & np.isfinite(bf["surv_recall"]) & (bf["surv_recall"] < t) & (lib >= cut)
                if marginal_only:
                    mask = mask & (lib < 0.85)
                lib[mask] = 0.0
                return lib, cut
            return _fn
        variants[f"veto_srec_lt_{thr:.2f}_marg"] = _eval_variant(_make_srec(thr, True))
        variants[f"veto_srec_lt_{thr:.2f}_all"] = _eval_variant(_make_srec(thr, False))

    for thr in (-0.50, 0.00, 0.50):
        def _make_ll(t: float, marginal_only: bool):
            def _fn(st, bf):
                lib = st["lib"].copy()
                cut = st["cut"]
                mask = bf["is_cross"] & np.isfinite(bf["ll_mean"]) & (bf["ll_mean"] < t) & (lib >= cut)
                if marginal_only:
                    mask = mask & (lib < 0.85)
                lib[mask] = 0.0
                return lib, cut
            return _fn
        variants[f"veto_ll_lt_{thr:+.2f}_marg"] = _eval_variant(_make_ll(thr, True))
        variants[f"veto_ll_lt_{thr:+.2f}_all"] = _eval_variant(_make_ll(thr, False))

    # (B) Additive / blended `lib_sim` with translated entropy similarity (cross-instrument only)
    for alpha in (0.10, 0.25, 0.50):
        def _make_blend(a: float):
            def _fn(st, bf):
                lib = st["lib"].copy()
                mask = bf["is_cross"] & np.isfinite(bf["ent_trans"]) & np.isfinite(lib) & (lib >= min_lib_to_score)
                lib[mask] = (1.0 - a) * lib[mask] + a * bf["ent_trans"][mask]
                return lib, st["cut"]
            return _fn
        variants[f"blend_ent_trans_{alpha:.2f}"] = _eval_variant(_make_blend(alpha))

    # (C) Additive LL bonus/penalty on cross-instrument lib_sim
    for beta in (0.02, 0.05):
        def _make_add_ll(b: float):
            def _fn(st, bf):
                lib = st["lib"].copy()
                mask = bf["is_cross"] & np.isfinite(bf["ll_mean"]) & np.isfinite(lib) & (lib >= min_lib_to_score)
                lib[mask] = np.clip(lib[mask] + b * np.clip(bf["ll_mean"][mask], -2.0, 2.0), 0.0, 1.0)
                return lib, st["cut"]
            return _fn
        variants[f"add_ll_{beta:.2f}"] = _eval_variant(_make_add_ll(beta))

    elapsed = time.perf_counter() - t0
    return {
        "model_label": model_label,
        "casmi_files_read": 0,
        "elapsed_sec": round(elapsed, 2),
        "separation_diagnostics": diag_sep,
        "variant_sweeps": variants,
    }


if __name__ == "__main__":
    from pipeline.results.pregate_pg05_crossinst_bridge.bridge_model import (
        extract_paired_corpora,
        run_bridge_training_and_gate,
    )
    corpora = extract_paired_corpora(n_workers=4)
    res_clean = run_bridge_training_and_gate(corpora, metasci_upweight=1.0)
    t1a = run_track1a_bridge_evaluation(res_clean["full_models"], model_label="clean_unweighted")
    print(f"Track 1A bridge eval done in {t1a['elapsed_sec']}s")
    for ds, d in t1a["separation_diagnostics"].items():
        print(f"\n=== {ds} (hurt_noref={d['n_hurt_noref_mols']}) ===")
        print("  false_promos_noref:", d["false_promos_noref"])
        print("  true_promos_twins :", d["true_promos_twins"])
        print("  missed_true_twins :", d["missed_true_twins_with_ref"])
        print("  cross_inst ROC-AUC:", d["cross_inst_separation_roc_auc"])
    print("\n=== Variant Sweeps (delta vs wave_d_s4_t1a_v2_t1c) ===")
    for vname, vd in t1a["variant_sweeps"].items():
        nr_np = vd["noref"]["np_0_4"]["diff"]
        nr_env = vd["noref"]["enveda_0_4"]["diff"]
        tw_np = vd["twins"]["np_0_4_has_ref"]["diff"]
        tw_env = vd["twins"]["enveda_0_4"]["diff"]
        tw_gp = vd["twins"]["gnps_pubchem_only"]["diff"]
        print(f"  {vname:24s} | noref np={nr_np:+.4f} env={nr_env:+.4f} | twins np_ref={tw_np:+.4f} env={tw_env:+.4f} gnps_pub={tw_gp:+.4f}")
