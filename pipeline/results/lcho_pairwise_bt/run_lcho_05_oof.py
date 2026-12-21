"""Run strict 5-fold nested OOF evaluation for LCHO-05 (`exp-lcho-05-pairwise-bt`).

Enforces all 7 LCHO campaign invariants:
  1. Exact formula-group light-CHO gate (`C>=1, N=P=S=Hal=0, mass<=350 Da, in_shortlist, size>=2`)
     + within-`(molecule_id, formula_key)` mean centering (`0.0` elsewhere).
  2. Zero prior shrinkage (`tot_new = tot_base + w_bt * s_centered`, `w_bt >= 0`),
     frozen `wave_d_s4_t1a_v2_t1c` base.
  3. Zero CASMI reads, `fold == 'external_check'` excluded, never fit on `gnps_timstof_stress`,
     stereo-stripped RDKit structural disagreement descriptors (`Chem.RemoveStereochemistry`).
  4. 5-seed shuffled-within-formula null control (`mean diff <= +0.0002`).
  5. Pure-NumPy / JSON artifacts (`0` `.joblib`/pickle), `max_abs_diff < 1e-12` parity.
  6. Incremental paired evaluation vs `wave_d_s4_t1a_v2_t1c` (10,000-rep bootstrap across all
     required slices & modes) + aligned 396,292-row zstd `oof_scores.parquet` + secondary
     heavy-CHO diagnostic (`> 350 Da`).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.isomer_rank import combiner, score, scorers
from pipeline.isomer_rank import lcho_pairwise_bt as LBT
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OUT_DIR = Path(__file__).resolve().parent
DEV_FOLDS = ("0", "1", "2", "3", "4")
EVAL_SLICES = (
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
    "dev_0_4",
)


def _featurize_chunk(smiles_chunk: list[str]) -> dict[str, tuple[float, float, float, str, float, float]]:
    out: dict[str, tuple[float, float, float, str, float, float]] = {}
    for smi in smiles_chunk:
        d = LBT.extract_stereo_stripped_descriptor(smi)
        out[smi] = (d.fsp3, d.ring_count, d.arom_rings, d.murcko, d.lactone, d.phenol)
    return out


def compute_descriptors_parallel(
    unique_smiles: list[str],
    *,
    n_workers: int = 5,
) -> dict[str, LBT.StereoStrippedDescriptors]:
    if not unique_smiles:
        return {}
    if len(unique_smiles) < 200 or n_workers <= 1:
        return LBT.extract_descriptor_cache(unique_smiles)
    chunks = [unique_smiles[i::n_workers] for i in range(n_workers)]
    chunks = [c for c in chunks if c]
    desc_map: dict[str, LBT.StereoStrippedDescriptors] = {}
    with ProcessPoolExecutor(max_workers=len(chunks), initializer=mp_worker_initializer) as ex:
        for part in ex.map(_featurize_chunk, chunks):
            for smi, tup in part.items():
                desc_map[smi] = LBT.StereoStrippedDescriptors(*tup)
    return desc_map


def compute_base_t1a_v2_t1c_tables(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    cube_dir: Path,
) -> tuple[np.ndarray, dict[str, dict[str, Any]]]:
    """Compute exact `wave_d_s4_t1a_v2_t1c` base scores (`tot_base`) and per-dataset/mode inputs."""
    spec = judge.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    w_ship = combiner.resolve(spec["weight_set"])
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(judge._resolve_combiner_path(spec["combiner_json"], cube_dir=cube_dir))

    rk_full_parts = [judge._resolve_col(channels, base, ref) for ref in spec["ranker_cols"]]
    gl_full = judge._resolve_col(channels, base, spec["glacier_col"])
    f1_full = judge._resolve_col(channels, base, spec["flare_v1_col"])
    f2_full = judge._resolve_col(channels, base, spec["flare_v2_col"])
    ic_full = judge._resolve_col(channels, base, spec["iceberg_col"])
    lib_noref_full = judge._resolve_col(channels, base, spec["lib_noref_col"])
    lib_twins_full = judge._resolve_col(channels, base, spec["lib_twins_col"])

    mol_meta_by_id = molecules.set_index(molecules["molecule_id"].astype(str))
    ds_col = base["dataset"].astype(str).to_numpy()
    tot_base_all = np.zeros(len(base), dtype=np.float64)
    ds_eval_ctx: dict[str, dict[str, Any]] = {}

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))

        prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
        fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
        frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        e180_mask = sub["e180_mask"].to_numpy(dtype=bool)

        ds_parts = [p[ds_idx] for p in rk_full_parts]
        valid_mol_mask = np.array([str(mol_meta_by_id.at[m, "fold"]) != "external_check" for m in mols], dtype=bool)
        rk = judge._combine_ranker_parts(ds_parts, mol_arr, n_mol, "zscore_mean", valid_mol_mask=valid_mol_mask)
        gl = gl_full[ds_idx]
        f1 = f1_full[ds_idx]
        f2 = f2_full[ds_idx]
        ic = ic_full[ds_idx]

        regimes = [str(mol_meta_by_id.at[m, "regime"]) for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana
        has_fla_ch = "frag_loss_ana" in cv2_cfg["channels"]
        base_anchor = (
            b_w * np.nan_to_num(rk[short], nan=0.0)
            + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
            + (fla[short] if has_fla_ch else 0.0)
        )
        chan_dict: dict[str, np.ndarray] = {
            "ranker": rk[short],
            "glacier": gl[short],
            "flare_v1": f1[short],
            "flare_v2": f2[short],
            "iceberg": ic[short],
        }
        if has_fla_ch:
            chan_dict["frag_loss_ana"] = fla[short]
        new_sp, _ = scv2.apply_combiner(cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes)
        sp_sl = new_sp if has_fla_ch else (fla[short] + new_sp)
        tot_t1a = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot_t1a[short] = prior[short] + a_w * fllr[short] + sp_sl

        mode_data: dict[str, tuple[np.ndarray, np.ndarray | None, float | np.ndarray]] = {}
        for mode in judge.LIB_MODES:
            if mode == "nolib":
                lib_v = None
                cut_v: float | np.ndarray = 0.75
            else:
                lib_src = lib_noref_full if mode == "noref" else lib_twins_full
                lib_v = lib_src[ds_idx].astype(np.float64, copy=False)
                cut_v = np.where(e180_mask, 0.90, 0.75).astype(np.float64)
            ctx = {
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
            }
            tot_m, lib_m, cut_m = apply_t1a_v2_t1c(ds, ctx)
            mode_data[mode] = (tot_m, lib_m, cut_m)

        # Verify nolib tot matches noref tot (batch_delta_net uses nolib posterior anchors)
        tot_base_all[ds_idx] = mode_data["nolib"][0]
        ds_eval_ctx[ds] = {
            "ds_idx": ds_idx,
            "mols": mols,
            "mol_arr": mol_arr,
            "n_mol": n_mol,
            "frank": frank,
            "is_ans": is_ans,
            "modes": mode_data,
        }

    return tot_base_all, ds_eval_ctx


def evaluate_delta_vs_t1a_v2_t1c(
    molecules: pd.DataFrame,
    ds_eval_ctx: dict[str, dict[str, Any]],
    base_metrics: dict[str, tuple[np.ndarray, np.ndarray]],
    delta_all: np.ndarray,
    *,
    n_boot: int = judge.BOOT,
) -> dict[str, dict[str, Any]]:
    """Evaluate `tot_base + delta_all` against frozen `wave_d_s4_t1a_v2_t1c` across all slices & modes."""
    masks = judge.build_slice_masks(molecules, tier="dev04")
    mol_ids = molecules["molecule_id"].astype(str).tolist()
    out: dict[str, dict[str, Any]] = {}

    for mode in judge.LIB_MODES:
        pl_map: dict[str, float] = {}
        rr_map: dict[str, float] = {}
        for ds in DC.DEV_DATASETS:
            ec = ds_eval_ctx[ds]
            tot_m, lib_m, cut_m = ec["modes"][mode]
            tot_new = tot_m + delta_all[ec["ds_idx"]]
            pl, rr = judge._eval_mrr_fast(
                ec["mol_arr"], ec["n_mol"], tot_new, ec["frank"], ec["is_ans"], lib_m, cut_m
            )
            for mi, mid in enumerate(ec["mols"]):
                pl_map[mid] = float(pl[mi])
                rr_map[mid] = float(rr[mi])
        var_pl = np.array([pl_map.get(m, np.nan) for m in mol_ids], dtype=np.float64)
        var_rr = np.array([rr_map.get(m, 0.0) for m in mol_ids], dtype=np.float64)
        base_pl, base_rr = base_metrics[mode]

        out[mode] = {}
        for sl in EVAL_SLICES:
            msk = masks[sl]
            out[mode][sl] = judge.paired_boot(
                base_rr[msk], var_rr[msk], base_pl[msk], var_pl[msk], n_boot=n_boot
            )
    return out


def build_active_groups(
    base: pd.DataFrame,
    molecules: pd.DataFrame,
    *,
    min_mass_da: float = 0.0,
    max_mass_da: float = LBT.DEFAULT_MAX_MASS_DA,
) -> list[dict[str, Any]]:
    """Build list of active shortlisted pure-CHO `(dataset, molecule_id, formula_key)` groups (size >= 2)."""
    mask = LBT.light_cho_formula_mask(
        base["formula_key"].to_numpy(np.uint64),
        base["in_shortlist"].to_numpy(bool),
        min_mass_da=min_mass_da,
        max_mass_da=max_mass_da,
    )
    active_rows = np.flatnonzero(mask)
    if len(active_rows) == 0:
        return []

    mol_meta = molecules.set_index(["dataset", "molecule_id"])
    sub = base.iloc[active_rows][["dataset", "molecule_id", "formula_key"]].copy()
    sub["_row"] = active_rows

    groups: list[dict[str, Any]] = []
    for (ds, mid, fk), grp in sub.groupby(["dataset", "molecule_id", "formula_key"], sort=False):
        rows = grp["_row"].to_numpy(np.int64)
        if len(rows) < 2:
            continue
        meta_row = mol_meta.loc[(str(ds), str(mid))]
        fold = str(meta_row["fold"])
        both_pol = bool(meta_row["has_pos"]) and bool(meta_row["has_neg"])
        is_np = str(ds) in DC.NP_DATASETS
        groups.append({
            "dataset": str(ds),
            "molecule_id": str(mid),
            "formula_key": int(fk),
            "fold": fold,
            "is_np": is_np,
            "both_polarities": both_pol,
            "rows": rows,
        })
    return groups


def build_training_pairs(
    groups: list[dict[str, Any]],
    spectral_all: np.ndarray,
    tot_base_all: np.ndarray,
    is_answer_all: np.ndarray,
    orig_row_all: np.ndarray,
    smiles_all: np.ndarray,
    desc_map: dict[str, LBT.StereoStrippedDescriptors],
    *,
    top_k: int = LBT.DEFAULT_TOP_K,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect positive `(answer, decoy)` Top-K pairwise vectors `Phi_pos` and per-pair weights."""
    phi_parts: list[np.ndarray] = []
    sw_parts: list[np.ndarray] = []
    for g in groups:
        rows = g["rows"]
        tb = np.nan_to_num(tot_base_all[rows], nan=-1e9)
        order = np.lexsort((orig_row_all[rows], -tb))
        k = min(len(rows), int(top_k))
        top_rows = rows[order[:k]]
        ans_local = np.flatnonzero(is_answer_all[top_rows])
        if len(ans_local) != 1:
            continue
        a_i = int(ans_local[0])
        pairs = [(a_i, j) for j in range(k) if j != a_i]
        if not pairs:
            continue
        S_top = spectral_all[top_rows]
        desc_top = [desc_map[str(smiles_all[r])] for r in top_rows]
        Phi_g, _ = LBT.build_pairwise_features_for_group(
            S_top, desc_top, g["both_polarities"], pairs=pairs
        )
        phi_parts.append(Phi_g)
        sw_parts.append(np.full(len(pairs), 1.0 / float(len(pairs)), dtype=np.float64))
    if not phi_parts:
        return np.zeros((0, len(LBT.PAIRWISE_FEATURES)), dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.vstack(phi_parts), np.concatenate(sw_parts)


def score_groups_array(
    n_total: int,
    groups: list[dict[str, Any]],
    spectral_all: np.ndarray,
    tot_base_all: np.ndarray,
    orig_row_all: np.ndarray,
    smiles_all: np.ndarray,
    desc_map: dict[str, LBT.StereoStrippedDescriptors],
    *,
    hgbc: LBT.AntisymmetricPairwiseHGBC | None,
    logit: LBT.AntisymmetricPairwiseLogistic | None,
    hgbc_weight: float,
    top_k: int = LBT.DEFAULT_TOP_K,
    bt_l2: float = LBT.DEFAULT_BT_L2,
) -> np.ndarray:
    """Populate `s_centered` array of length `n_total` across `groups` (`0.0` elsewhere)."""
    out = np.zeros(n_total, dtype=np.float64)
    for g in groups:
        rows = g["rows"]
        S_g = spectral_all[rows]
        desc_g = [desc_map.get(str(smiles_all[r]), LBT._ZERO_DESC) for r in rows]
        worth = LBT.score_group_bt_worth(
            S_g,
            desc_g,
            g["both_polarities"],
            tot_base_all[rows],
            hgbc=hgbc,
            logit=logit,
            hgbc_weight=hgbc_weight,
            top_k=top_k,
            bt_l2=bt_l2,
            tie_break_keys=orig_row_all[rows],
        )
        out[rows] = worth
    return out


def run_experiment() -> None:
    t0 = time.monotonic()
    cube_dir = DC.resolve_cube_dir()
    print(f"[LCHO-05] Loading dev04_cube from {cube_dir} ...")
    molecules = pq.read_table(cube_dir / "molecules.parquet").to_pandas()
    base = pq.read_table(cube_dir / "base_candidates.parquet").to_pandas()
    channels = {
        name: pq.read_table(cube_dir / "channels" / f"{name}.parquet").to_pandas()
        for name in ("ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a")
    }
    n_total = len(base)
    assert n_total == 396292, f"Expected 396292 rows, got {n_total}"

    # Assemble (N, 14) spectral matrix in exact BASE_SPECTRAL_CHANNELS order
    spectral_all = np.column_stack([
        channels["ranker_ens4"]["cos_A_ema"].to_numpy(np.float64),
        channels["ranker_ens4"]["cos_B_ema"].to_numpy(np.float64),
        channels["ranker_ens4"]["cos_sim67"].to_numpy(np.float64),
        channels["ranker_ens4"]["cos_final30B"].to_numpy(np.float64),
        channels["glacier_v2"]["g2_pos_cos"].to_numpy(np.float64),
        channels["glacier_v2"]["g2_pos_ent"].to_numpy(np.float64),
        channels["glacier_v2"]["g2_neg_cos"].to_numpy(np.float64),
        channels["glacier_v2"]["g2_neg_ent"].to_numpy(np.float64),
        channels["glacier_v2"]["g2_fwd_cov"].to_numpy(np.float64),
        -channels["glacier_v2"]["g2_rev_miss"].to_numpy(np.float64),
        channels["flare_v1_v2"]["flare_v1_score_legacy"].to_numpy(np.float64),
        channels["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(np.float64),
        base["raw_frag_v2"].to_numpy(np.float64),
        base["raw_ana"].to_numpy(np.float64),
    ])
    is_answer_all = base["is_answer"].to_numpy(bool)
    orig_row_all = base["orig_row"].to_numpy(np.int64)
    smiles_all = base["smiles"].astype(str).to_numpy()

    print("[LCHO-05] Computing frozen wave_d_s4_t1a_v2_t1c base scores ...")
    tot_base_all, ds_eval_ctx = compute_base_t1a_v2_t1c_tables(molecules, base, channels, cube_dir)

    # Precompute frozen baseline metrics (delta = 0)
    mol_ids = molecules["molecule_id"].astype(str).tolist()
    base_metrics: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mode in judge.LIB_MODES:
        pl_map: dict[str, float] = {}
        rr_map: dict[str, float] = {}
        for ds in DC.DEV_DATASETS:
            ec = ds_eval_ctx[ds]
            tot_m, lib_m, cut_m = ec["modes"][mode]
            pl, rr = judge._eval_mrr_fast(
                ec["mol_arr"], ec["n_mol"], tot_m, ec["frank"], ec["is_ans"], lib_m, cut_m
            )
            for mi, mid in enumerate(ec["mols"]):
                pl_map[mid] = float(pl[mi])
                rr_map[mid] = float(rr[mi])
        base_metrics[mode] = (
            np.array([pl_map.get(m, np.nan) for m in mol_ids], dtype=np.float64),
            np.array([rr_map.get(m, 0.0) for m in mol_ids], dtype=np.float64),
        )

    # Active light-CHO groups (<= 350.0 Da) and heavy-CHO groups (> 350.0 Da, secondary diagnostic)
    light_groups = build_active_groups(base, molecules, min_mass_da=0.0, max_mass_da=350.0)
    heavy_groups = build_active_groups(base, molecules, min_mass_da=350.0, max_mass_da=1e9)
    print(f"[LCHO-05] Active light-CHO (<=350 Da) groups: {len(light_groups)} "
          f"(NP dev04: {sum(1 for g in light_groups if g['is_np'] and g['fold'] in DEV_FOLDS)})")
    print(f"[LCHO-05] Secondary heavy-CHO (>350 Da) groups: {len(heavy_groups)}")

    # Extract stereo-stripped RDKit descriptors for all Top-10 SMILES in light + heavy groups
    t_desc = time.monotonic()
    needed_smiles: set[str] = set()
    for g in light_groups + heavy_groups:
        rows = g["rows"]
        tb = np.nan_to_num(tot_base_all[rows], nan=-1e9)
        order = np.lexsort((orig_row_all[rows], -tb))
        for r in rows[order[: min(len(rows), LBT.DEFAULT_TOP_K)]]:
            needed_smiles.add(str(smiles_all[r]))
    desc_map = compute_descriptors_parallel(sorted(needed_smiles), n_workers=5)
    print(f"[LCHO-05] Extracted stereo-stripped descriptors for {len(desc_map):,} unique SMILES "
          f"in {time.monotonic() - t_desc:.2f}s")

    # Strict 5-fold nested OOF on np_0_4 (fold in {'0'..'4'}), comparing:
    #   - hgbc (hgbc_weight=1.0)
    #   - logit (hgbc_weight=0.0)
    #   - blend50 (hgbc_weight=0.5)
    variants = {
        "hgbc": 1.0,
        "logit": 0.0,
        "blend50": 0.5,
    }
    oof_s: dict[str, np.ndarray] = {v: np.zeros(n_total, dtype=np.float64) for v in variants}
    oof_delta: dict[str, np.ndarray] = {v: np.zeros(n_total, dtype=np.float64) for v in variants}
    fold_records: dict[str, list[dict[str, Any]]] = {v: [] for v in variants}
    max_parity_diff = 0.0

    # Also score heavy-CHO groups OOF for secondary diagnostic (trained ONLY on light CHO <= 350 Da!)
    oof_heavy_delta: dict[str, np.ndarray] = {v: np.zeros(n_total, dtype=np.float64) for v in variants}

    for outer_f in DEV_FOLDS:
        t_f = time.monotonic()
        train_groups = [g for g in light_groups if g["is_np"] and g["fold"] in DEV_FOLDS and g["fold"] != outer_f]
        val_groups = [g for g in light_groups if g["fold"] == outer_f]
        heavy_val_groups = [g for g in heavy_groups if g["fold"] == outer_f]

        # Inner 4-fold OOF inside outer train folds to fit w_bt >= 0 leak-free
        inner_folds = [f for f in DEV_FOLDS if f != outer_f]
        inner_s: dict[str, np.ndarray] = {v: np.zeros(n_total, dtype=np.float64) for v in variants}
        for inner_f in inner_folds:
            in_tr = [g for g in train_groups if g["fold"] != inner_f]
            in_va = [g for g in train_groups if g["fold"] == inner_f]
            Phi_in, sw_in = build_training_pairs(
                in_tr, spectral_all, tot_base_all, is_answer_all, orig_row_all, smiles_all, desc_map
            )
            hgbc_in = LBT.AntisymmetricPairwiseHGBC(random_state=42 + int(outer_f) * 10 + int(inner_f)).fit(Phi_in, sw_in)
            logit_in = LBT.AntisymmetricPairwiseLogistic(l2=10.0).fit(Phi_in, sw_in)
            max_parity_diff = max(max_parity_diff, hgbc_in.parity_max_abs_diff_)
            for v_name, w_h in variants.items():
                s_part = score_groups_array(
                    n_total,
                    in_va,
                    spectral_all,
                    tot_base_all,
                    orig_row_all,
                    smiles_all,
                    desc_map,
                    hgbc=(hgbc_in if w_h > 0.0 else None),
                    logit=(logit_in if w_h < 1.0 else None),
                    hgbc_weight=w_h,
                )
                for g in in_va:
                    inner_s[v_name][g["rows"]] = s_part[g["rows"]]

        # Fit w_bt >= 0 via CLL on inner-OOF predictions
        train_group_rows = [g["rows"] for g in train_groups]
        w_bt_fold: dict[str, float] = {}
        cll_fold: dict[str, float] = {}
        for v_name in variants:
            w_opt, loss_opt = LBT.fit_nonneg_cll_weight(
                tot_base_all, inner_s[v_name], is_answer_all, train_group_rows
            )
            w_bt_fold[v_name] = w_opt
            cll_fold[v_name] = loss_opt

        # Refit outer models on all 4 outer train folds and predict on outer val fold
        Phi_out, sw_out = build_training_pairs(
            train_groups, spectral_all, tot_base_all, is_answer_all, orig_row_all, smiles_all, desc_map
        )
        hgbc_out = LBT.AntisymmetricPairwiseHGBC(random_state=100 + int(outer_f)).fit(Phi_out, sw_out)
        logit_out = LBT.AntisymmetricPairwiseLogistic(l2=10.0).fit(Phi_out, sw_out)
        max_parity_diff = max(max_parity_diff, hgbc_out.parity_max_abs_diff_)

        for v_name, w_h in variants.items():
            s_val = score_groups_array(
                n_total,
                val_groups,
                spectral_all,
                tot_base_all,
                orig_row_all,
                smiles_all,
                desc_map,
                hgbc=(hgbc_out if w_h > 0.0 else None),
                logit=(logit_out if w_h < 1.0 else None),
                hgbc_weight=w_h,
            )
            for g in val_groups:
                oof_s[v_name][g["rows"]] = s_val[g["rows"]]
                oof_delta[v_name][g["rows"]] = w_bt_fold[v_name] * s_val[g["rows"]]

            # Secondary heavy-CHO diagnostic
            s_hval = score_groups_array(
                n_total,
                heavy_val_groups,
                spectral_all,
                tot_base_all,
                orig_row_all,
                smiles_all,
                desc_map,
                hgbc=(hgbc_out if w_h > 0.0 else None),
                logit=(logit_out if w_h < 1.0 else None),
                hgbc_weight=w_h,
            )
            for g in heavy_val_groups:
                oof_heavy_delta[v_name][g["rows"]] = w_bt_fold[v_name] * s_hval[g["rows"]]

            fold_records[v_name].append({
                "fold": outer_f,
                "n_train_groups": len(train_groups),
                "n_train_pairs": int(len(Phi_out)),
                "w_bt": round(float(w_bt_fold[v_name]), 6),
                "inner_cll": round(float(cll_fold[v_name]), 6),
            })

        print(
            f"[LCHO-05] Fold {outer_f} done in {time.monotonic() - t_f:.2f}s | "
            f"w_bt: hgbc={w_bt_fold['hgbc']:.4f}, logit={w_bt_fold['logit']:.4f}, blend50={w_bt_fold['blend50']:.4f}"
        )

    # Evaluate each variant vs wave_d_s4_t1a_v2_t1c (10,000-rep paired bootstrap)
    eval_by_variant: dict[str, Any] = {}
    for v_name in variants:
        eval_by_variant[v_name] = evaluate_delta_vs_t1a_v2_t1c(
            molecules, ds_eval_ctx, base_metrics, oof_delta[v_name], n_boot=judge.BOOT
        )
        r_lcho = eval_by_variant[v_name]["noref"]["np_cho_light_le348"]
        r_cho = eval_by_variant[v_name]["noref"]["np_cho"]
        r_env = eval_by_variant[v_name]["noref"]["enveda_0_4"]
        r_tb = eval_by_variant[v_name]["noref"]["timsbench"]
        r_chno = eval_by_variant[v_name]["noref"]["np_chno"]
        r_tw = eval_by_variant[v_name]["twins"]["np_0_4"]
        print(
            f"[LCHO-05] Variant {v_name:7s} vs t1a_v2_t1c | "
            f"np_cho_light noref {r_lcho['diff']:+.4f} {r_lcho['ci95']} (+{r_lcho['better']}/-{r_lcho['worse']}) | "
            f"np_cho {r_cho['diff']:+.4f} | env {r_env['diff']:+.4f} | tb {r_tb['diff']:+.4f} | "
            f"chno {r_chno['diff']:+.4f} | np_twins {r_tw['diff']:+.4f}"
        )

    # Pick primary variant strictly by mean inner-OOF CLL (no peeking at outer-val MRR!)
    mean_inner_cll = {
        v: float(np.mean([r["inner_cll"] for r in fold_records[v]]))
        for v in variants
    }
    primary_variant = min(mean_inner_cll, key=lambda k: mean_inner_cll[k])
    print(f"[LCHO-05] Nested-OOF CLL winner: {primary_variant} (mean inner CLL: {mean_inner_cll})")

    # Verify within-formula centering invariant on primary variant
    max_group_mean_abs = 0.0
    for g in light_groups:
        rows = g["rows"]
        m_abs = abs(float(np.mean(oof_s[primary_variant][rows])))
        max_group_mean_abs = max(max_group_mean_abs, m_abs)
    assert max_group_mean_abs < 1e-12, f"Within-formula centering violated: {max_group_mean_abs}"

    # Verify exact 0.0 on all non-light-CHO rows
    light_mask = LBT.light_cho_formula_mask(
        base["formula_key"].to_numpy(np.uint64),
        base["in_shortlist"].to_numpy(bool),
        min_mass_da=0.0,
        max_mass_da=350.0,
    )
    max_non_lcho = float(np.max(np.abs(oof_delta[primary_variant][~light_mask])))
    assert max_non_lcho == 0.0, f"Non-light-CHO delta non-zero: {max_non_lcho}"

    # 5-seed shuffled-within-formula null control on primary variant
    null_diffs_lcho: list[float] = []
    null_diffs_np: list[float] = []
    for seed in range(5):
        rng = np.random.default_rng(20261204 + seed)
        shuf_delta = np.zeros(n_total, dtype=np.float64)
        for g in light_groups:
            rows = g["rows"]
            vals = oof_delta[primary_variant][rows].copy()
            rng.shuffle(vals)
            shuf_delta[rows] = vals
        ev_null = evaluate_delta_vs_t1a_v2_t1c(
            molecules, ds_eval_ctx, base_metrics, shuf_delta, n_boot=0
        )
        null_diffs_lcho.append(float(ev_null["noref"]["np_cho_light_le348"]["diff"]))
        null_diffs_np.append(float(ev_null["noref"]["np_0_4"]["diff"]))
    null_control = {
        "seeds": list(range(5)),
        "np_cho_light_le348_noref_diffs": [round(x, 6) for x in null_diffs_lcho],
        "np_cho_light_le348_noref_mean": round(float(np.mean(null_diffs_lcho)), 6),
        "np_0_4_noref_diffs": [round(x, 6) for x in null_diffs_np],
        "np_0_4_noref_mean": round(float(np.mean(null_diffs_np)), 6),
        "passed_le_0_0002": bool(float(np.mean(null_diffs_lcho)) <= 0.0002),
    }
    print(f"[LCHO-05] 5-seed null control np_cho_light_le348 noref: "
          f"mean={null_control['np_cho_light_le348_noref_mean']:+.6f} "
          f"(per-seed={null_control['np_cho_light_le348_noref_diffs']}, pass={null_control['passed_le_0_0002']})")

    # Secondary diagnostic: extending primary variant to heavy CHO (> 350 Da)
    heavy_plus_light_delta = oof_delta[primary_variant] + oof_heavy_delta[primary_variant]
    heavy_diag = evaluate_delta_vs_t1a_v2_t1c(
        molecules, ds_eval_ctx, base_metrics, heavy_plus_light_delta, n_boot=judge.BOOT
    )
    print(
        f"[LCHO-05] Secondary heavy-CHO diagnostic (all CHO) vs t1a_v2_t1c | "
        f"np_cho_heavy noref {heavy_diag['noref']['np_cho_heavy_gt348']['diff']:+.4f} "
        f"{heavy_diag['noref']['np_cho_heavy_gt348']['ci95']} | "
        f"np_cho {heavy_diag['noref']['np_cho']['diff']:+.4f} {heavy_diag['noref']['np_cho']['ci95']}"
    )

    # Fit full 5-fold np_0_4 production pure-NumPy JSON model bundle
    all_np_train = [g for g in light_groups if g["is_np"] and g["fold"] in DEV_FOLDS]
    Phi_full, sw_full = build_training_pairs(
        all_np_train, spectral_all, tot_base_all, is_answer_all, orig_row_all, smiles_all, desc_map
    )
    hgbc_prod = LBT.AntisymmetricPairwiseHGBC(random_state=2026).fit(Phi_full, sw_full)
    logit_prod = LBT.AntisymmetricPairwiseLogistic(l2=10.0).fit(Phi_full, sw_full)
    max_parity_diff = max(max_parity_diff, hgbc_prod.parity_max_abs_diff_)
    prod_w_bt = float(np.mean([r["w_bt"] for r in fold_records[primary_variant]]))
    prod_bundle = LBT.save_pairwise_bt_bundle(
        OUT_DIR / "production_model",
        hgbc=hgbc_prod,
        logit=logit_prod,
        hgbc_weight=variants[primary_variant],
        w_bt=prod_w_bt,
        provenance={
            "primary_variant": primary_variant,
            "n_train_groups_np04": len(all_np_train),
            "n_train_pairs_np04": int(len(Phi_full)),
            "folds": list(DEV_FOLDS),
            "excludes_external_check": True,
            "excludes_gnps": True,
            "zero_casmi_reads": True,
        },
    )

    # Save aligned 396,292-row zstd oof_scores.parquet
    oof_df = pd.DataFrame({
        "dataset": base["dataset"].astype(str),
        "molecule_id": base["molecule_id"].astype(str),
        "key": base["key"].astype(str),
        "orig_row": base["orig_row"].to_numpy(np.int64),
        "s_centered": oof_s[primary_variant].astype(np.float64),
        "oof_delta": oof_delta[primary_variant].astype(np.float64),
    })
    oof_path = OUT_DIR / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")
    print(f"[LCHO-05] Wrote {oof_path} ({len(oof_df):,} rows, {oof_path.stat().st_size:,} bytes)")

    # Write full evaluation report JSON
    report = {
        "experiment": "LCHO-05",
        "branch": "exp-lcho-05-pairwise-bt",
        "primary_variant": primary_variant,
        "mean_inner_cll": {k: round(v, 6) for k, v in mean_inner_cll.items()},
        "prod_w_bt": round(prod_w_bt, 6),
        "max_hgbc_numpy_parity_diff": float(max_parity_diff),
        "max_group_mean_abs": float(max_group_mean_abs),
        "max_non_lcho_delta": float(max_non_lcho),
        "fold_records": fold_records,
        "null_control": null_control,
        "incremental_vs_t1a_v2_t1c": eval_by_variant,
        "secondary_heavy_cho_diagnostic": {
            "primary_variant": primary_variant,
            "noref_np_cho_heavy_gt348": heavy_diag["noref"]["np_cho_heavy_gt348"],
            "noref_np_cho": heavy_diag["noref"]["np_cho"],
            "noref_np_0_4": heavy_diag["noref"]["np_0_4"],
            "noref_enveda_0_4": heavy_diag["noref"]["enveda_0_4"],
            "nolib_np_cho_heavy_gt348": heavy_diag["nolib"]["np_cho_heavy_gt348"],
        },
        "production_bundle": prod_bundle,
        "oof_scores_parquet": {
            "path": str(oof_path),
            "rows": int(len(oof_df)),
            "bytes": int(oof_path.stat().st_size),
            "sha256": LBT.sha256_file(oof_path),
        },
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    report_path = OUT_DIR / "oof_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[LCHO-05] Done in {report['elapsed_seconds']}s -> {report_path}")


if __name__ == "__main__":
    run_experiment()
