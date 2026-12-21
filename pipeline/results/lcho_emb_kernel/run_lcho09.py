"""LCHO-09 End-to-End Pipeline: Build Index -> Compute Kernel Channels -> 5-Fold OOF Fit & Dev04 Evaluation.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/lcho_emb_kernel/run_lcho09.py build-index --processes 4
  nice -n 10 .venv/bin/python -I pipeline/results/lcho_emb_kernel/run_lcho09.py evaluate --processes 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import combiner, lcho_emb_kernel as LCHO, score
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.paths import INPUTS, OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c
from pipeline.threading_guard import configure_worker_threads

RESULTS_DIR = ROOT / "pipeline" / "results" / "lcho_emb_kernel"
BUILD_DIR = OUT / "lcho_emb_kernel"

TARGET_SLICES: tuple[str, ...] = (
    "np_cho_light_le348",
    "np_cho",
    "np_cho_heavy_gt348",
    "np_0_4",
    "enveda_0_4",
    "enveda_light_le348",
    "enveda_cho",
    "timsbench",
    "np_chno",
    "dev_pubchem_only",
    "gnps_0_4",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cmd_build_index(args: argparse.Namespace) -> None:
    configure_worker_threads(1)
    LCHO.build_cho_reference_index(
        out_dir=LCHO.DEFAULT_INDEX_DIR,
        max_mass_da=LCHO.REF_MAX_MASS_DA,
        include_metasci=True,
        processes=args.processes,
        log=log,
    )
    LCHO.build_dev04_query_embeddings(
        out_dir=LCHO.DEFAULT_QUERY_DIR,
        max_mass_da=LCHO.LIGHT_CHO_MAX_MASS_DA,
        include_heavy_cho=args.include_heavy_cho,
        processes=args.processes,
        log=log,
    )


def _load_query_embeddings(query_dir: Path) -> dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]:
    """Return `{(dataset, molecule_id, polarity): (emb_A, emb_B)}` in float32."""
    meta = pq.read_table(query_dir / "q_meta.parquet").to_pandas()
    emb_a = np.load(query_dir / "q_emb_A.npy").astype(np.float32)
    emb_b = np.load(query_dir / "q_emb_B.npy").astype(np.float32)
    out: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for (ds, mid, pol), grp in meta.groupby(["dataset", "molecule_id", "polarity"], sort=False):
        idx = grp.index.to_numpy(np.int64)
        out[(str(ds), str(mid), int(pol))] = (emb_a[idx], emb_b[idx])
    return out


def compute_dev04_channels(
    base: pd.DataFrame,
    index: LCHO.DualTowerCHOIndex,
    q_embs: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]],
    *,
    max_mass_da: float = LCHO.LIGHT_CHO_MAX_MASS_DA,
    k: int = LCHO.DEFAULT_K,
    tau: float = LCHO.DEFAULT_TAU,
    eps: float = LCHO.DEFAULT_EPS,
    processes: int = 4,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute `(X_centered (N, 3), active_mask (N,), diagnostics)` across all 396,292 `dev04_cube` rows."""
    t0 = time.time()
    n_rows = len(base)
    X_centered = np.zeros((n_rows, 3), dtype=np.float64)
    active_full = np.zeros(n_rows, dtype=bool)

    ds_col = base["dataset"].astype(str).to_numpy()
    total_active_mols = 0
    mols_with_nbrs = 0
    leaked_count = 0

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        fk_arr = sub["formula_key"].to_numpy(np.uint64)
        short_arr = sub["in_shortlist"].to_numpy(dtype=bool)
        act_ds = LCHO.active_light_cho_mask(mol_arr, fk_arr, short_arr, max_mass_da=max_mass_da)
        active_full[ds_idx] = act_ds
        if not act_ds.any():
            continue

        act_sub = sub.iloc[np.flatnonzero(act_ds)]
        act_mols = sorted(act_sub["molecule_id"].astype(str).unique().tolist())
        total_active_mols += len(act_mols)

        # Build answer_keys_by_mol for leakage guard (covers new metasci keys absent from combined.parquet)
        ans_sub = sub[sub["is_answer"].to_numpy(dtype=bool)]
        ans_by_mol: dict[str, list[str]] = {}
        for mid, key in zip(ans_sub["molecule_id"].astype(str), ans_sub["key"].astype(str)):
            ans_by_mol.setdefault(mid, []).append(key)

        hid_obs_map, hid_key_map = LCHO.load_dev04_hidden_maps(ds, act_mols, answer_keys_by_mol=ans_by_mol)

        # Unique SMILES among active rows -> batch compute stereo-stripped AP/TT/Morgan FPs once
        u_smiles = sorted(set(act_sub["smiles"].dropna().astype(str).tolist()))
        fp_ap_u, fp_tt_u, fp_mg_u, fp_ok_u = LCHO.compute_fingerprints_batch(u_smiles, processes=processes)
        smi_to_i = {s: i for i, s in enumerate(u_smiles)}

        raw_ds = np.zeros((len(sub), 3), dtype=np.float64)
        # Group active local indices by molecule_id
        act_local = np.flatnonzero(act_ds)
        act_mids = sub["molecule_id"].iloc[act_local].astype(str).to_numpy()
        order_m = np.argsort(act_mids, kind="mergesort")
        s_mids = act_mids[order_m]
        bounds = np.flatnonzero(np.r_[True, s_mids[1:] != s_mids[:-1], True])

        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            loc = act_local[order_m[b0:b1]]
            mid = str(s_mids[b0])
            hid_global = index.hidden_global_rows(
                hidden_obs_keys=list(hid_obs_map.get(mid, ())),
                hidden_mol_keys=list(hid_key_map.get(mid, ())),
            )
            nbrs_by_pol: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for pol in (1, -1):
                qe = q_embs.get((ds, mid, pol))
                if qe is None:
                    continue
                nr, ns = index.retrieve_topk(qe[0], qe[1], pol, hidden_global=hid_global, k=k)
                if len(nr) > 0:
                    # Assert zero leakage
                    if len(hid_global) > 0 and np.isin(nr, hid_global).any():
                        leaked_count += int(np.isin(nr, hid_global).sum())
                    nbrs_by_pol[pol] = (nr, ns)
            if not nbrs_by_pol:
                continue
            mols_with_nbrs += 1

            c_keys = sub["key"].iloc[loc].astype(str).tolist()
            c_smis = sub["smiles"].iloc[loc].astype(str).tolist()
            n_c = len(loc)
            c_ap = np.zeros((n_c, LCHO.FP_BYTES), dtype=np.uint8)
            c_tt = np.zeros((n_c, LCHO.FP_BYTES), dtype=np.uint8)
            c_mg = np.zeros((n_c, LCHO.FP_BYTES), dtype=np.uint8)
            c_ok = np.zeros(n_c, dtype=bool)
            for j, smi in enumerate(c_smis):
                si = smi_to_i.get(smi)
                if si is not None and fp_ok_u[si]:
                    c_ap[j] = fp_ap_u[si]
                    c_tt[j] = fp_tt_u[si]
                    c_mg[j] = fp_mg_u[si]
                    c_ok[j] = True

            raw_ds[loc] = LCHO.compute_molecule_kernel_channels(
                c_keys, c_ap, c_tt, c_mg, c_ok, nbrs_by_pol, index, tau=tau, eps=eps
            )

        X_centered[ds_idx] = LCHO.center_within_formula_groups(raw_ds, mol_arr, fk_arr, act_ds)
        log(f"  {ds}: {len(act_mols):,} active mols scored ({int(act_ds.sum()):,} active rows)")

    if leaked_count > 0:
        raise RuntimeError(f"LEAKAGE DETECTED: {leaked_count} hidden reference rows entered top-k!")

    diag = {
        "max_mass_da": float(max_mass_da),
        "k": int(k),
        "tau": float(tau),
        "eps": float(eps),
        "total_active_mols": int(total_active_mols),
        "mols_with_nbrs": int(mols_with_nbrs),
        "active_rows": int(active_full.sum()),
        "leaked_rows": int(leaked_count),
        "seconds": round(time.time() - t0, 1),
    }
    log(f"Computed channels in {diag['seconds']}s: {diag}")
    return X_centered, active_full, diag


def _compute_wave_d_s4_t1a_v2_t1c_base(
    cube_dir: Path,
    base: pd.DataFrame,
    molecules: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Compute exact frozen `wave_d_s4_t1a_v2_t1c` scores (`tot_base`, `lib_v`, `cut_v`) per dataset & mode."""
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    channels = {
        cname: pq.read_table(cube_dir / "channels" / f"{cname}.parquet").to_pandas()
        for cname in judge.needed_channels_for_spec(spec)
    }
    ws = combiner.resolve(spec["weight_set"])
    cv2_cfg, _ = scv2.load_config(judge._resolve_combiner_path(spec["combiner_json"], cube_dir))

    a_w, b_w, c_w = float(ws["a"]), float(ws["b"]), float(ws["c"])
    f_w, l_w, an_w = float(ws["f"]), float(ws["l"]), float(ws["an"])
    if spec.get("loss_weight_floor") is not None:
        l_w = max(l_w, float(spec["loss_weight_floor"]))

    rk_full_parts = [judge._resolve_col(channels, base, ref) for ref in spec["ranker_cols"]]
    gl_full = judge._resolve_col(channels, base, spec["glacier_col"])
    f1_full = judge._resolve_col(channels, base, spec["flare_v1_col"])
    f2_full = judge._resolve_col(channels, base, spec["flare_v2_col"])
    ic_full = judge._resolve_col(channels, base, spec["iceberg_col"])
    lib_noref_full = judge._resolve_col(channels, base, spec["lib_noref_col"])
    lib_twins_full = judge._resolve_col(channels, base, spec["lib_twins_col"])

    ds_col = base["dataset"].astype(str).to_numpy()
    out: dict[str, dict[str, Any]] = {}

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx].reset_index(drop=True)
        mol_meta_by_id = molecules[molecules["dataset"].astype(str) == ds].set_index("molecule_id")
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))
        prior = sub["prior"].to_numpy(np.float64)
        fllr = sub["formula_llr_fix3"].to_numpy(np.float64)
        frag = sub["raw_frag_v2"].to_numpy(np.float64)
        loss = sub["raw_loss_v2"].to_numpy(np.float64)
        ana = sub["raw_ana"].to_numpy(np.float64)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)

        ds_parts = [p[ds_idx] for p in rk_full_parts]
        valid_mol_mask = np.array([str(mol_meta_by_id.at[m, "fold"]) != "external_check" for m in mols], dtype=bool)
        rk = judge._combine_ranker_parts(ds_parts, mol_arr, n_mol, "zscore_mean", valid_mol_mask=valid_mol_mask)
        gl, f1, f2, ic = gl_full[ds_idx], f1_full[ds_idx], f2_full[ds_idx], ic_full[ds_idx]
        regimes = [str(mol_meta_by_id.at[m, "regime"]) for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana
        has_fla_ch = "frag_loss_ana" in cv2_cfg["channels"]
        base_anchor = (
            b_w * np.nan_to_num(rk[short], nan=0.0)
            + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
            + (fla[short] if has_fla_ch else 0.0)
        )
        chan_dict = {"ranker": rk[short], "glacier": gl[short], "flare_v1": f1[short], "flare_v2": f2[short], "iceberg": ic[short]}
        if has_fla_ch:
            chan_dict["frag_loss_ana"] = fla[short]
        new_sp, _ = scv2.apply_combiner(cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes)
        sp_sl = new_sp if has_fla_ch else (fla[short] + new_sp)
        tot_t1a = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot_t1a[short] = prior[short] + a_w * fllr[short] + sp_sl

        ds_modes: dict[str, Any] = {}
        for mode in judge.LIB_MODES:
            if mode == "nolib":
                lib_v = None
                cut_v: float | np.ndarray = 0.75
            else:
                lib_v = (lib_noref_full if mode == "noref" else lib_twins_full)[ds_idx].astype(np.float64, copy=False)
                cut_v = np.where(e180_mask, 0.90, 0.75).astype(np.float64)
            tot_m, lib_m, cut_m = apply_t1a_v2_t1c(
                ds,
                {
                    "mode": mode,
                    "mols": mols,
                    "mol_arr": mol_arr,
                    "short": short,
                    "tot": tot_t1a.copy(),
                    "lib_sim": None if lib_v is None else lib_v.copy(),
                    "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
                    "candidates": sub,
                    "molecules": mol_meta_by_id.loc[mols].reset_index(drop=True),
                    "spec": spec,
                },
            )
            ds_modes[mode] = {"tot": tot_m, "lib_sim": lib_m, "lib_cut": cut_m}

        out[ds] = {
            "ds_idx": ds_idx,
            "mols": mols,
            "mol_arr": mol_arr,
            "frank": frank,
            "is_ans": is_ans,
            "formula_key": sub["formula_key"].to_numpy(np.uint64),
            "folds": np.array([str(mol_meta_by_id.at[m, "fold"]) for m in mols], dtype=object),
            "modes": ds_modes,
        }
    return out


def _score_delta(
    base_state: dict[str, dict[str, Any]],
    molecules: pd.DataFrame,
    delta_full: np.ndarray,
    slice_masks: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    """Evaluate `tot_base + delta_full` vs `tot_base` across `TARGET_SLICES` in `noref`, `twins`, `nolib`."""
    n_mols_all = len(molecules)
    mol_pos = {(str(d), str(m)): i for i, (d, m) in enumerate(zip(molecules["dataset"], molecules["molecule_id"]))}

    out: dict[str, dict[str, Any]] = {}
    for mode in judge.LIB_MODES:
        rr_base = np.zeros(n_mols_all, dtype=np.float64)
        pl_base = np.full(n_mols_all, np.nan, dtype=np.float64)
        rr_var = np.zeros(n_mols_all, dtype=np.float64)
        pl_var = np.full(n_mols_all, np.nan, dtype=np.float64)

        for ds, st in base_state.items():
            ds_idx = st["ds_idx"]
            mols = st["mols"]
            mol_arr = st["mol_arr"]
            frank = st["frank"]
            is_ans = st["is_ans"]
            n_mol = len(mols)
            md = st["modes"][mode]
            tot_b = md["tot"]
            tot_v = tot_b + delta_full[ds_idx]
            lib_v, cut_v = md["lib_sim"], md["lib_cut"]

            for tot_arr, rr_dst, pl_dst in ((tot_b, rr_base, pl_base), (tot_v, rr_var, pl_var)):
                perm, _ = score.order(mol_arr, np.nan_to_num(tot_arr, nan=-1e9), frank, lib_v, cut_v)
                pm = mol_arr[perm]
                starts = np.searchsorted(pm, np.arange(n_mol))
                ends = np.r_[starts[1:], len(perm)]
                for mi, mid in enumerate(mols):
                    a_p, b_p = int(starts[mi]), int(ends[mi])
                    place = np.nan
                    for k_i, r in enumerate(perm[a_p : min(b_p, a_p + judge.CUT)]):
                        if is_ans[r]:
                            place = float(k_i + 1)
                            break
                    gi = mol_pos[(ds, mid)]
                    pl_dst[gi] = place
                    rr_dst[gi] = (1.0 / place) if (np.isfinite(place) and place <= judge.CUT) else 0.0

        mode_res: dict[str, Any] = {}
        for sl in TARGET_SLICES:
            msk = slice_masks[sl]
            mode_res[sl] = judge.paired_boot(rr_base[msk], rr_var[msk], pl_base[msk], pl_var[msk])
        out[mode] = mode_res
    return out


def cmd_evaluate(args: argparse.Namespace) -> None:
    configure_worker_threads(1)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cdir = DC.resolve_cube_dir(None)
    base = pq.read_table(cdir / "base_candidates.parquet").to_pandas()
    molecules = pq.read_table(cdir / "molecules.parquet").to_pandas()
    DC.assert_no_casmi(base["dataset"].unique().tolist())

    log("Loading dual-tower CHO reference index and query embeddings...")
    index = LCHO.DualTowerCHOIndex(LCHO.DEFAULT_INDEX_DIR)
    q_embs = _load_query_embeddings(LCHO.DEFAULT_QUERY_DIR)

    # 1. Compute primary <= 350 Da centered channels [s_ap, s_tt, s_morgan]
    X_centered, active_mask, chan_diag = compute_dev04_channels(
        base, index, q_embs,
        max_mass_da=LCHO.LIGHT_CHO_MAX_MASS_DA,
        k=LCHO.DEFAULT_K,
        tau=LCHO.DEFAULT_TAU,
        eps=LCHO.DEFAULT_EPS,
        processes=args.processes,
    )

    # 2. Compute frozen wave_d_s4_t1a_v2_t1c baseline scores
    log("Computing frozen wave_d_s4_t1a_v2_t1c baseline scores...")
    base_state = _compute_wave_d_s4_t1a_v2_t1c_base(cdir, base, molecules)
    slice_masks = judge.build_slice_masks(molecules, tier="dev04")

    # Assemble stacked arrays for NP folds 0..4 (for 5-fold nested OOF CLL fit)
    tot_base_nolib = np.zeros(len(base), dtype=np.float64)
    mol_global_arr = np.zeros(len(base), dtype=np.int64)
    fold_row_arr = np.full(len(base), "", dtype=object)
    is_np_row = np.zeros(len(base), dtype=bool)
    mol_offset = 0
    for ds in DC.DEV_DATASETS:
        st = base_state[ds]
        ds_idx = st["ds_idx"]
        tot_base_nolib[ds_idx] = st["modes"]["nolib"]["tot"]
        mol_global_arr[ds_idx] = st["mol_arr"] + mol_offset
        mol_offset += len(st["mols"])
        fold_row_arr[ds_idx] = st["folds"][st["mol_arr"]]
        if ds in DC.NP_DATASETS:
            is_np_row[ds_idx] = True

    fk_full = base["formula_key"].to_numpy(np.uint64)
    ans_full = base["is_answer"].to_numpy(dtype=bool)
    valid_folds = ("0", "1", "2", "3", "4")

    # 3. Strict 5-fold nested OOF CLL fit on np_0_4 (w_ap >= 0, w_tt >= 0, w_morgan >= 0)
    log("Running strict 5-fold nested OOF CLL fit on np_0_4...")
    oof_delta = np.zeros(len(base), dtype=np.float64)
    fold_models: dict[str, dict[str, Any]] = {}
    for f in valid_folds:
        train_mask = active_mask & is_np_row & np.isin(fold_row_arr, [x for x in valid_folds if x != f])
        val_mask = active_mask & is_np_row & (fold_row_arr == f)
        fit_f = LCHO.fit_nonneg_cll(
            tot_base_nolib, X_centered, ans_full, mol_global_arr, fk_full, train_mask, l2_reg=args.l2_reg
        )
        fold_models[f] = fit_f
        oof_delta[val_mask] = LCHO.predict_from_model_dict(fit_f, X_centered[val_mask], np.ones(val_mask.sum(), dtype=bool))
        log(f"  fold {f}: weights={np.round(fit_f['weights'], 4).tolist()} (n_groups={fit_f['n_groups']}, converged={fit_f['converged']})")

    # Production model fitted on all 5 NP folds (used for gnps_0_4 evaluation & exported to model.json)
    np_all_mask = active_mask & is_np_row & np.isin(fold_row_arr, list(valid_folds))
    prod_fit = LCHO.fit_nonneg_cll(
        tot_base_nolib, X_centered, ans_full, mol_global_arr, fk_full, np_all_mask, l2_reg=args.l2_reg
    )
    log(f"  prod (folds 0-4): weights={np.round(prod_fit['weights'], 4).tolist()} (n_groups={prod_fit['n_groups']})")

    # Apply prod model to GNPS (never fit on GNPS!)
    gnps_mask = active_mask & (~is_np_row) & np.isin(fold_row_arr, list(valid_folds))
    oof_delta[gnps_mask] = LCHO.predict_from_model_dict(prod_fit, X_centered[gnps_mask], np.ones(gnps_mask.sum(), dtype=bool))

    # Build unit-scale s_centered for oof_scores.parquet (normalized weighted combination, or s_ap if w==0)
    w_prod = np.asarray(prod_fit["weights"], dtype=np.float64)
    w_sum = float(w_prod.sum())
    if w_sum > 1e-12:
        s_centered = LCHO.center_within_formula_groups(X_centered @ (w_prod / w_sum), mol_global_arr, fk_full, active_mask)
    else:
        s_centered = X_centered[:, 0].copy()

    # Export pure-JSON model artifact & verify parity < 1e-12
    model_artifact = {
        "schema": "lcho_emb_kernel_model/v1",
        "channels": list(LCHO.CHANNEL_NAMES),
        "weights": prod_fit["weights"],
        "l2_reg": float(args.l2_reg),
        "k": int(LCHO.DEFAULT_K),
        "tau": float(LCHO.DEFAULT_TAU),
        "eps": float(LCHO.DEFAULT_EPS),
        "max_mass_da": float(LCHO.LIGHT_CHO_MAX_MASS_DA),
        "ref_max_mass_da": float(LCHO.REF_MAX_MASS_DA),
        "fold_models": fold_models,
        "prod_fit": prod_fit,
        "index_record": index.record,
    }
    model_path = RESULTS_DIR / "model.json"
    LCHO.save_model_json(model_path, model_artifact)
    reloaded = LCHO.load_model_json(model_path)
    parity_diff = float(np.max(np.abs(
        LCHO.predict_from_model_dict(prod_fit, X_centered, active_mask)
        - LCHO.predict_from_model_dict(reloaded, X_centered, active_mask)
    )))
    log(f"JSON model export parity max_abs_diff = {parity_diff:.3e}")

    # Save aligned 396,292-row zstd oof_scores.parquet
    oof_df = pd.DataFrame({
        "dataset": base["dataset"].astype(str).to_numpy(),
        "molecule_id": base["molecule_id"].astype(str).to_numpy(),
        "key": base["key"].astype(str).to_numpy(),
        "orig_row": base["orig_row"].to_numpy(np.int64),
        "s_centered": s_centered.astype(np.float64),
        "oof_delta": oof_delta.astype(np.float64),
    })
    oof_path = RESULTS_DIR / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")
    log(f"Saved {len(oof_df):,}-row oof_scores.parquet to {oof_path}")

    # 4. Evaluate primary OOF delta vs wave_d_s4_t1a_v2_t1c
    log("Evaluating primary 5-fold OOF vs wave_d_s4_t1a_v2_t1c (10,000-rep bootstrap)...")
    primary_eval = _score_delta(base_state, molecules, oof_delta, slice_masks)
    for mode in judge.LIB_MODES:
        r = primary_eval[mode]
        log(
            f"  [{mode}] np_cho_light={r['np_cho_light_le348']['diff']:+.4f} {r['np_cho_light_le348']['ci95']} "
            f"(+{r['np_cho_light_le348']['better']}/-{r['np_cho_light_le348']['worse']}) | "
            f"np_cho={r['np_cho']['diff']:+.4f} {r['np_cho']['ci95']} | "
            f"enveda={r['enveda_0_4']['diff']:+.4f} {r['enveda_0_4']['ci95']} | "
            f"tims={r['timsbench']['diff']:+.4f} | np_chno={r['np_chno']['diff']:+.4f}"
        )

    # 5. Mandatory 5-seed within-(molecule_id, formula_key) shuffled-score null control
    log("Running 5-seed within-(molecule_id, formula_key) shuffled null control...")
    null_diffs_light = []
    null_diffs_np = []
    idx_act = np.flatnonzero(active_mask)
    m_sub = mol_global_arr[idx_act]
    f_sub = fk_full[idx_act]
    order_g = np.lexsort((f_sub, m_sub))
    sm, sf = m_sub[order_g], f_sub[order_g]
    bounds_g = np.flatnonzero(np.r_[True, (sm[1:] != sm[:-1]) | (sf[1:] != sf[:-1]), True])

    for seed in range(5):
        rng = np.random.default_rng(20261204 + seed)
        shuf_delta = np.zeros_like(oof_delta)
        for b0, b1 in zip(bounds_g[:-1], bounds_g[1:]):
            grp = idx_act[order_g[b0:b1]]
            shuf_delta[grp] = rng.permutation(oof_delta[grp])
        nr = _score_delta(base_state, molecules, shuf_delta, slice_masks)
        null_diffs_light.append(float(nr["noref"]["np_cho_light_le348"]["diff"]))
        null_diffs_np.append(float(nr["noref"]["np_0_4"]["diff"]))
    null_mean_light = float(np.mean(null_diffs_light))
    null_mean_np = float(np.mean(null_diffs_np))
    log(f"  Null control (5 seeds): np_cho_light mean={null_mean_light:+.5f} {null_diffs_light}; np_0_4 mean={null_mean_np:+.5f}")

    # 6. Per-channel OOF ablations (s_ap alone, s_tt alone, s_morgan alone) + fixed-weight sensitivity
    log("Running per-channel OOF & fixed-weight sensitivity ablations...")
    ablations: dict[str, Any] = {}
    for ci, cname in enumerate(LCHO.CHANNEL_NAMES):
        Xc = X_centered[:, ci : ci + 1]
        d_c = np.zeros(len(base), dtype=np.float64)
        ws_c = []
        for f in valid_folds:
            tr = active_mask & is_np_row & np.isin(fold_row_arr, [x for x in valid_folds if x != f])
            va = active_mask & is_np_row & (fold_row_arr == f)
            fc = LCHO.fit_nonneg_cll(tot_base_nolib, Xc, ans_full, mol_global_arr, fk_full, tr, l2_reg=args.l2_reg)
            ws_c.append(fc["weights"][0])
            d_c[va] = LCHO.predict_from_model_dict(fc, Xc[va], np.ones(va.sum(), dtype=bool))
        pc = LCHO.fit_nonneg_cll(tot_base_nolib, Xc, ans_full, mol_global_arr, fk_full, np_all_mask, l2_reg=args.l2_reg)
        d_c[gnps_mask] = LCHO.predict_from_model_dict(pc, Xc[gnps_mask], np.ones(gnps_mask.sum(), dtype=bool))
        ev_c = _score_delta(base_state, molecules, d_c, slice_masks)
        ablations[f"oof_{cname}"] = {
            "fold_weights": [round(float(x), 4) for x in ws_c],
            "prod_weight": round(float(pc["weights"][0]), 4),
            "noref_np_cho_light": ev_c["noref"]["np_cho_light_le348"],
            "noref_enveda_0_4": ev_c["noref"]["enveda_0_4"],
            "noref_timsbench": ev_c["noref"]["timsbench"],
            "nolib_np_cho_light": ev_c["nolib"]["np_cho_light_le348"],
        }
        log(
            f"  ablation {cname}: w_prod={pc['weights'][0]:.4f}, "
            f"noref light={ev_c['noref']['np_cho_light_le348']['diff']:+.4f} {ev_c['noref']['np_cho_light_le348']['ci95']}, "
            f"enveda={ev_c['noref']['enveda_0_4']['diff']:+.4f}"
        )

    # Fixed-weight sensitivity on equal blend of (s_ap + s_tt) / 2
    s_ap_tt = 0.5 * (X_centered[:, 0] + X_centered[:, 1])
    for w_fix in (0.5, 1.0, 2.0):
        d_fix = np.where(active_mask, w_fix * s_ap_tt, 0.0)
        ev_fix = _score_delta(base_state, molecules, d_fix, slice_masks)
        ablations[f"fixed_ap_tt_w{w_fix}"] = {
            "noref_np_cho_light": ev_fix["noref"]["np_cho_light_le348"],
            "noref_enveda_0_4": ev_fix["noref"]["enveda_0_4"],
            "noref_timsbench": ev_fix["noref"]["timsbench"],
            "nolib_np_cho_light": ev_fix["nolib"]["np_cho_light_le348"],
        }

    # 7. Save full eval_report.json
    report = {
        "experiment": "LCHO-09",
        "branch": "exp-lcho-09-emb-ring-kernel",
        "baseline": "wave_d_s4_t1a_v2_t1c",
        "channel_diagnostics": chan_diag,
        "model": model_artifact,
        "parity_max_abs_diff": parity_diff,
        "primary_eval": primary_eval,
        "null_control": {
            "n_seeds": 5,
            "np_cho_light_noref_diffs": null_diffs_light,
            "np_cho_light_noref_mean": round(null_mean_light, 5),
            "np_0_4_noref_diffs": null_diffs_np,
            "np_0_4_noref_mean": round(null_mean_np, 5),
            "pass_le_0002": bool(null_mean_light <= 0.0002 and null_mean_np <= 0.0002),
        },
        "ablations": ablations,
    }
    (RESULTS_DIR / "eval_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"Saved full evaluation report to {RESULTS_DIR / 'eval_report.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("build-index")
    p1.add_argument("--processes", type=int, default=4)
    p1.add_argument("--include-heavy-cho", action="store_true")
    p2 = sub.add_parser("evaluate")
    p2.add_argument("--processes", type=int, default=4)
    p2.add_argument("--l2-reg", type=float, default=1e-2)
    args = ap.parse_args()
    if args.cmd == "build-index":
        cmd_build_index(args)
    else:
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
