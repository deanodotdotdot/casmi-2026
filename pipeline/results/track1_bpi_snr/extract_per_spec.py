"""Extract per-spectrum scores on dev04 multi-spectrum raw-BPI molecules for all 4 wave_d_s4_t1a neural channels.

Saves compact per-dataset `.npz` caches under `OUT/track1_bpi_snr/per_spec/`:
  - `<ds>__meta.npz`: eligible molecule IDs, shortlisted candidate row indices into `dev04_cube`,
    per-molecule spectrum counts, BPIs, adducts, polarities.
  - `<ds>__ranker_ens4.npz`: per-spectrum cosines for all 4 ranker checkpoints (`A_ema`, `B_ema`, `sim67`, `final30B`).
  - `<ds>__glacier_v2.npz`: per-spectrum `g2_hybrid` similarities from main's read-only GLACIER v2 stores.
  - `<ds>__flare_v1_v2.npz`: per-spectrum `flare_score` for `flare_v1_last.pt` and `flare_v2_ema.pt`.

Verifies exact `alpha=0` parity against `INPUTS/dev04_cube/channels/*.parquet` on every extracted channel.
Strictly dev04 only (refuses any CASMI dataset).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from pipeline.evaluation import catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import bpi_snr as B
from pipeline.isomer_rank import contrastive, scorers, simulated
from pipeline.isomer_rank import stage as rank_stage
from pipeline.paths import INPUTS, OUT

RANKER_FILES = (
    ("cos_A_ema", "ranker_v2_v2_A_best_ema.pt", "1d9474e8c5ada65aaee0e3acdb05f92e2d2ac268a8dbcf6d30cd5229d2035018"),
    ("cos_B_ema", "ranker_v2_v2_B_best_ema.pt", "6aa0d7ef2b46c331ca2c885bf6542fd12270fa9ca16d32dc8de7fd90e1bd4030"),
    ("cos_sim67", "sim67.pt", "247494853ccace05007249fe83770eb0718d8dcb40142d7f6d3355951b9c93ac"),
    ("cos_final30B", "final30B.pt", "947dda5f617c20d124715e15040d1e50a3e6d3b7886e48b37f1ae2abd570c763"),
)


def _load_eligible(ds: str, base_df: pd.DataFrame, mols_df: pd.DataFrame) -> dict[str, Any]:
    """Identify eligible dev04 multi-spectrum molecules with valid raw-count BPI."""
    DC.assert_no_casmi([ds])
    dev_ids = set(mols_df.loc[(mols_df["dataset"] == ds) & (mols_df["is_dev04"]), "molecule_id"].astype(str))
    spec_p = DC._spectra_parquet_for(ds)
    sp_df = pq.read_table(
        spec_p,
        columns=["molecule_id", "spectrum_id", "adduct", "ionization_mode", "base_peak_intensity"],
    ).to_pandas()
    sp_df = sp_df[sp_df["molecule_id"].astype(str).isin(dev_ids)]

    eligible_mols: list[str] = []
    for mid, grp in sp_df.groupby("molecule_id", sort=True):
        b = grp["base_peak_intensity"].to_numpy(dtype=np.float64)
        if len(b) >= 2 and bool(B.is_valid_raw_bpi(b).all()):
            eligible_mols.append(str(mid))

    elig_set = set(eligible_mols)
    ds_mask = (base_df["dataset"] == ds) & (base_df["molecule_id"].isin(elig_set)) & (base_df["in_shortlist"])
    global_rows = np.flatnonzero(ds_mask.to_numpy(dtype=bool)).astype(np.int64)
    sub = base_df.iloc[global_rows].reset_index(drop=True)
    mp = {m: i for i, m in enumerate(eligible_mols)}
    mol_idx = sub["molecule_id"].astype(str).map(mp).to_numpy(dtype=np.int64)
    smiles = sub["smiles"].astype(str).tolist()
    keys = sub["key"].astype(str).tolist()

    # Load spectra in rank_stage format (preserves exact order of spectra for eligible_mols)
    spec_dict = rank_stage.read_spectra(spec_p, eligible_mols, ranker_columns=True)
    # Also attach BPI and ionization_mode aligned to spec_dict rows
    sp_raw = pq.read_table(
        spec_p,
        columns=["molecule_id", "base_peak_intensity", "ionization_mode", "adduct"],
    ).to_pandas()
    keep_sp = sp_raw["molecule_id"].astype(str).isin(elig_set).to_numpy(dtype=bool)
    sp_sub = sp_raw.loc[keep_sp].reset_index(drop=True)
    assert len(sp_sub) == len(spec_dict["mol"]), f"spectra len mismatch: {len(sp_sub)} vs {len(spec_dict['mol'])}"

    return {
        "ds": ds,
        "spec_path": spec_p,
        "eligible_mols": eligible_mols,
        "global_rows": global_rows,
        "mol_idx": mol_idx,
        "smiles": smiles,
        "keys": keys,
        "spec_dict": spec_dict,
        "spec_bpi": sp_sub["base_peak_intensity"].to_numpy(dtype=np.float64),
        "spec_pol": sp_sub["ionization_mode"].astype(str).to_numpy(),
        "spec_adduct": sp_sub["adduct"].astype(str).to_numpy(),
    }


def _pack_mol_matrices(
    n_mols: int,
    mol_idx: np.ndarray,
    mats: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack per-molecule `(n_spec_m, n_cand_m)` float32 arrays into flat CSR-like storage."""
    n_spec_arr = np.zeros(n_mols, dtype=np.int32)
    n_cand_arr = np.zeros(n_mols, dtype=np.int32)
    offsets = np.zeros(n_mols + 1, dtype=np.int64)
    flat_parts: list[np.ndarray] = []
    cur = 0
    for m in range(n_mols):
        mat = mats[m]
        ns, nc = mat.shape
        n_spec_arr[m] = ns
        n_cand_arr[m] = nc
        offsets[m] = cur
        flat_parts.append(mat.astype(np.float32, copy=False).ravel())
        cur += ns * nc
    offsets[n_mols] = cur
    flat = np.concatenate(flat_parts) if flat_parts else np.zeros(0, dtype=np.float32)
    return flat, offsets, n_spec_arr, n_cand_arr


def extract_ranker_ens4(
    info: dict[str, Any],
    out_path: Path,
    ref_chan: pd.DataFrame,
    *,
    threads: int = 8,
    processes: int = 8,
) -> None:
    t0 = time.monotonic()
    ds = info["ds"]
    spec = info["spec_dict"]
    mol_idx = info["mol_idx"]
    smiles = info["smiles"]
    n_mols = len(info["eligible_mols"])
    global_rows = info["global_rows"]

    # Unique SMILES
    uniq_smis, inv = np.unique(np.asarray(smiles, dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()
    print(f"[ranker_ens4] {ds}: {n_mols} mols, {len(smiles):,} rows, {len(uniq_list):,} uniq SMILES")

    # Compute fingerprints once per distinct fp kind
    from pipeline.isomer_rank.fingerprint import HybridWorkers, Workers

    rankers = [
        contrastive.Ranker(scorers.resolve_ranker_checkpoint(fn), threads=threads, expected_sha256=sha, log=lambda *a: None)
        for _, fn, sha in RANKER_FILES
    ]
    any_hybrid = any(getattr(r, "structure_kind", "fingerprint") == "hybrid" for r in rankers)
    t_fp = time.monotonic()
    cls = HybridWorkers if any_hybrid else Workers
    with cls(processes=processes, strip_stereo=False) as wk:
        fps = wk.submit(uniq_list).get()
    print(f"  fingerprinted ({'hybrid' if any_hybrid else 'morgan'}) in {time.monotonic()-t_fp:.1f}s (ok={int(fps.ok.sum()):,}/{len(uniq_list):,})")

    smol = np.asarray(spec["mol"], dtype=np.int64)
    has_peaks = np.diff(spec["off"]) > 0
    order_s = np.argsort(smol, kind="stable")
    per_s = np.bincount(smol, minlength=n_mols)
    first_s = np.r_[0, np.cumsum(per_s)]
    spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_mols)]
    w_all = contrastive.adduct_weights(spec["adduct"], "formate_equal")

    # Group row indices by molecule (preserving exact row order)
    row_by_mol = [np.flatnonzero(mol_idx == m) for m in range(n_mols)]

    save_dict: dict[str, Any] = {
        "global_rows": global_rows,
        "mol_idx": mol_idx,
        "spec_mol": smol,
        "spec_bpi": info["spec_bpi"],
        "spec_pol": info["spec_pol"],
        "spec_adduct": info["spec_adduct"],
        "w_formate_equal": w_all,
    }

    for (col_name, fn, _), r in zip(RANKER_FILES, rankers):
        q = np.asarray(r.embed_spectra(*contrastive.query_inputs(spec)), dtype=np.float32)
        finite_q = np.isfinite(q).all(axis=1)
        is_hyb = getattr(r, "structure_kind", "fingerprint") == "hybrid"
        c_emb = np.empty((len(uniq_list), q.shape[1]), dtype=np.float32)
        step = contrastive.STRUCTURE_BATCH * 4
        for s0 in range(0, len(uniq_list), step):
            s1 = min(s0 + step, len(uniq_list))
            dense_blk = fps.dense(s0, s1) if (is_hyb or not any_hybrid) else fps.dense_r2(s0, s1)
            c_emb[s0:s1] = r.embed_dense(dense_blk)
        c_emb[~fps.ok] = np.nan

        mats: list[np.ndarray] = []
        used_idx_list: list[np.ndarray] = []
        reconstructed = np.full(len(smiles), np.nan, dtype=np.float64)
        for m in range(n_mols):
            rr = row_by_mol[m]
            sp = spec_of[m]
            use = contrastive.used_spectra(has_peaks[sp], finite_q[sp])
            sp_u = sp[use]
            used_idx_list.append(sp_u.astype(np.int32))
            if len(sp_u) == 0 or len(rr) == 0:
                mats.append(np.zeros((0, len(rr)), dtype=np.float32))
                continue
            qv = q[sp_u]  # (ns, D)
            cv = c_emb[inv[rr]]  # (nc, D)
            sim_mat = (qv @ cv.T).astype(np.float32)  # (ns, nc)
            mats.append(sim_mat)
            reconstructed[rr] = B.pool_per_spectrum_scores(
                sim_mat, w_all[sp_u], info["spec_bpi"][sp_u], B.BpiSnrConfig(mode="none"), capped=False
            )

        # Parity check vs dev04_cube
        ref_vals = ref_chan[col_name].to_numpy(dtype=np.float64)[global_rows]
        both = np.isfinite(ref_vals) & np.isfinite(reconstructed)
        max_diff = float(np.max(np.abs(ref_vals[both] - reconstructed[both]))) if both.any() else 0.0
        print(f"  {col_name:14s} parity max|diff|={max_diff:.2e} (n={both.sum():,})")
        assert max_diff < 1e-4, f"{col_name} parity failed: max_diff={max_diff}"

        flat, offsets, ns_arr, nc_arr = _pack_mol_matrices(n_mols, mol_idx, mats)
        save_dict[f"{col_name}__flat"] = flat
        save_dict[f"{col_name}__offsets"] = offsets
        save_dict[f"{col_name}__ns"] = ns_arr
        save_dict[f"{col_name}__nc"] = nc_arr
        sp_u_off = np.zeros(n_mols + 1, dtype=np.int64)
        sp_u_off[1:] = np.cumsum([len(x) for x in used_idx_list])
        save_dict[f"{col_name}__spu_flat"] = np.concatenate(used_idx_list) if used_idx_list else np.zeros(0, dtype=np.int32)
        save_dict[f"{col_name}__spu_off"] = sp_u_off

    np.savez_compressed(out_path, **save_dict)
    print(f"[ranker_ens4] {ds}: saved {out_path.name} in {time.monotonic()-t0:.1f}s")


def extract_glacier_v2(
    info: dict[str, Any],
    out_path: Path,
    ref_chan: pd.DataFrame,
    *,
    processes: int = 8,
) -> None:
    t0 = time.monotonic()
    ds = info["ds"]
    spec_p = info["spec_path"]
    eligible_mols = info["eligible_mols"]
    mol_idx = info["mol_idx"]
    smiles = info["smiles"]
    global_rows = info["global_rows"]
    n_mols = len(eligible_mols)

    from clean.adducts import norm_adduct

    # Read GLACIER routed spectra exactly as wave_d_s4_t1a does
    g_spectra, _ = simulated.query_spectra_routed(
        spec_p,
        eligible_mols,
        energy_match=True,
        null_policy="merge204060",
        neg_mode="adduct_energy",
        neg_null_policy="35ev",
        neg_instrument="timsTOF",
        pos_mode="mh",
    )
    # Align BPI & polarity with exact same filter as query_spectra_routed
    sp_raw = pq.read_table(
        spec_p,
        columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "base_peak_intensity"],
    ).to_pandas()
    elig_map = {m: i for i, m in enumerate(eligible_mols)}
    sp_bpi_by_mol: dict[int, list[float]] = {i: [] for i in range(n_mols)}
    sp_pol_by_mol: dict[int, list[str]] = {i: [] for i in range(n_mols)}
    allowed_adducts = set(simulated.FAMILY)
    for row in sp_raw.itertuples(index=False):
        mi = elig_map.get(str(row.molecule_id))
        if mi is None:
            continue
        ad = norm_adduct(row.adduct)
        if ad not in allowed_adducts:
            continue
        comp = simulated.comparable(
            row.ms2_mzs,
            row.ms2_normalized_intensities,
            row.precursor_mz,
            ad,
            ion_loss_mode="legacy",
            allow_extended_adducts=False,
            strip_ion_loss=True,
        )
        if comp is not None:
            sp_bpi_by_mol[mi].append(float(row.base_peak_intensity))
            sp_pol_by_mol[mi].append(str(row.ionization_mode))

    # Verify exact length alignment with g_spectra[mi]
    for mi in range(n_mols):
        g_list = g_spectra.get(mi, [])
        if len(sp_bpi_by_mol[mi]) != len(g_list):
            raise RuntimeError(
                f"GLACIER spectrum alignment mismatch on {ds} mol {eligible_mols[mi]}: "
                f"bpi_list={len(sp_bpi_by_mol[mi])} vs g_spectra={len(g_list)}"
            )

    # Load read-only GLACIER v2 pos + neg stores from INPUTS
    pos_store = INPUTS / "glacier_v2" / "simulations_pos"
    neg_store = INPUTS / "glacier_v2" / "simulations_neg"
    pos_sha = DC.file_sha256(INPUTS / "glacier" / "s3_arm3_v2.pt")
    neg_sha = DC.file_sha256(INPUTS / "glacier" / "s3_neg_v2.pt")

    # Collect needed (ev) for pos and (ad, ev, inst) for neg
    pos_want: dict[float, set[str]] = {}
    neg_want: dict[tuple[str, float, str], set[str]] = {}
    row_by_mol = [np.flatnonzero(mol_idx == m) for m in range(n_mols)]
    for mi in range(n_mols):
        entries = g_spectra.get(mi, [])
        if not entries:
            continue
        smis_m = {smiles[r] for r in row_by_mol[mi]}
        for entry in entries:
            fam = entry[4]
            plan = entry[5]
            if fam == "N":
                neg_ad = entry[6]
                neg_inst = entry[7]
                for ev, _ in plan:
                    neg_want.setdefault((neg_ad, float(ev), neg_inst), set()).update(smis_m)
            else:
                for ev, _ in plan:
                    pos_want.setdefault(float(ev), set()).update(smis_m)

    pos_sims_by_energy: dict[float, dict] = {}
    for ev, wset in sorted(pos_want.items()):
        etag = f"e{int(round(ev))}"
        dirs = [d for d in [pos_store / "timsTOF" / etag, pos_store / etag, pos_store / "timsTOF", pos_store] if d.is_dir()]
        pos_sims_by_energy[ev] = simulated.store_lookup(
            dirs, wset, glacier_sha256=pos_sha, log=lambda *a: None,
            adduct="[M+H]+", energy=ev, instrument="timsTOF", require_sha256=True,
        )
    neg_sims_by_key: dict[tuple[str, float, str], dict] = {}
    for (ad, ev, inst), wset in sorted(neg_want.items()):
        atag = scorers._adduct_tag(ad)
        etag = f"e{int(round(ev))}"
        dirs = [d for d in [neg_store / atag / inst / etag, neg_store / atag / etag, neg_store / inst / etag, neg_store / etag, neg_store] if d.is_dir()]
        neg_sims_by_key[(ad, ev, inst)] = simulated.store_lookup(
            dirs, wset, glacier_sha256=neg_sha, log=lambda *a: None,
            adduct=ad, energy=ev, instrument=inst, require_sha256=True,
        )

    print(f"[glacier_v2] {ds}: loaded stores in {time.monotonic()-t0:.1f}s; computing per-spectrum hybrid similarities...")
    mats: list[np.ndarray] = []
    reconstructed = np.full(len(smiles), np.nan, dtype=np.float64)
    for mi in range(n_mols):
        rr = row_by_mol[mi]
        entries = g_spectra.get(mi, [])
        ns = len(entries)
        nc = len(rr)
        mat = np.full((ns, nc), np.nan, dtype=np.float32)
        if ns > 0 and nc > 0:
            for c_i, r_idx in enumerate(rr):
                smi = smiles[r_idx]
                merged_cache: dict = {}
                for s_i, entry in enumerate(entries):
                    cut, mmz, mw, shift, fam, plan = entry[:6]
                    if fam == "N":
                        neg_ad, neg_inst = entry[6], entry[7]
                        if len(plan) == 1:
                            ev = float(plan[0][0])
                            d = neg_sims_by_key.get((neg_ad, ev, neg_inst), {})
                            if smi not in d:
                                continue
                            smz, sit = d[smi]
                            smz = np.asarray(smz, np.float64)
                            sit = np.asarray(sit, np.float64)
                        else:
                            mkey = ("N", neg_ad, neg_inst, plan)
                            if mkey not in merged_cache:
                                ok_all = all(smi in neg_sims_by_key.get((neg_ad, float(ev), neg_inst), {}) for ev, _ in plan)
                                if not ok_all:
                                    continue
                                parts = [
                                    (neg_sims_by_key[(neg_ad, float(ev), neg_inst)][smi][0],
                                     neg_sims_by_key[(neg_ad, float(ev), neg_inst)][smi][1], wt)
                                    for ev, wt in plan
                                ]
                                merged_cache[mkey] = simulated.merge_energy_spectra(parts)
                            smz, sit = merged_cache[mkey]
                        val = simulated.spectrum_similarity(cut, mmz, mw, smz, sit, metric="hybrid", entropy_weight=0.5)
                        mat[s_i, c_i] = np.float32(val)
                    else:
                        if len(plan) == 1:
                            ev = float(plan[0][0])
                            d = pos_sims_by_energy.get(ev, {})
                            if smi not in d:
                                continue
                            smz, sit = d[smi]
                            smz = np.asarray(smz, np.float64)
                            sit = np.asarray(sit, np.float64)
                        else:
                            mkey = ("H", plan)
                            if mkey not in merged_cache:
                                ok_all = all(smi in pos_sims_by_energy.get(float(ev), {}) for ev, _ in plan)
                                if not ok_all:
                                    continue
                                parts = [
                                    (pos_sims_by_energy[float(ev)][smi][0],
                                     pos_sims_by_energy[float(ev)][smi][1], wt)
                                    for ev, wt in plan
                                ]
                                merged_cache[mkey] = simulated.merge_energy_spectra(parts)
                            smz, sit = merged_cache[mkey]
                        val = simulated.spectrum_similarity(cut, mmz, mw, smz, sit, metric="hybrid", entropy_weight=0.5)
                        mat[s_i, c_i] = np.float32(val)
            bpi_m = np.asarray(sp_bpi_by_mol[mi], dtype=np.float64)
            reconstructed[rr] = B.pool_per_spectrum_scores(
                mat, np.ones(ns, dtype=np.float64), bpi_m, B.BpiSnrConfig(mode="none"), capped=False
            )
        mats.append(mat)

    ref_vals = ref_chan["g2_hybrid"].to_numpy(dtype=np.float64)[global_rows]
    both = np.isfinite(ref_vals) & np.isfinite(reconstructed)
    max_diff = float(np.max(np.abs(ref_vals[both] - reconstructed[both]))) if both.any() else 0.0
    print(f"  g2_hybrid      parity max|diff|={max_diff:.2e} (n={both.sum():,}, ref_finite={np.isfinite(ref_vals).sum():,})")
    assert max_diff < 1e-4, f"g2_hybrid parity failed: max_diff={max_diff}"

    flat, offsets, ns_arr, nc_arr = _pack_mol_matrices(n_mols, mol_idx, mats)
    bpi_off = np.zeros(n_mols + 1, dtype=np.int64)
    bpi_off[1:] = np.cumsum([len(sp_bpi_by_mol[m]) for m in range(n_mols)])
    bpi_flat = np.concatenate([np.asarray(sp_bpi_by_mol[m], dtype=np.float64) for m in range(n_mols)]) if n_mols else np.zeros(0)
    pol_flat = np.concatenate([np.asarray(sp_pol_by_mol[m], dtype=object) for m in range(n_mols)]) if n_mols else np.zeros(0, dtype=object)

    np.savez_compressed(
        out_path,
        global_rows=global_rows,
        mol_idx=mol_idx,
        g2_hybrid__flat=flat,
        g2_hybrid__offsets=offsets,
        g2_hybrid__ns=ns_arr,
        g2_hybrid__nc=nc_arr,
        g_bpi_flat=bpi_flat,
        g_pol_flat=pol_flat.astype(str),
        g_bpi_off=bpi_off,
    )
    print(f"[glacier_v2] {ds}: saved {out_path.name} in {time.monotonic()-t0:.1f}s")


@torch.no_grad()
def extract_flare_v1_v2(
    info: dict[str, Any],
    out_path: Path,
    ref_chan: pd.DataFrame,
    *,
    threads: int = 8,
    processes: int = 8,
) -> None:
    from pipeline.flare import scorer as FS

    t0 = time.monotonic()
    ds = info["ds"]
    spec = info["spec_dict"]
    mol_idx = info["mol_idx"]
    smiles = info["smiles"]
    global_rows = info["global_rows"]
    n_mols = len(info["eligible_mols"])
    torch.set_num_threads(max(1, int(threads)))

    uniq_smis, inv = np.unique(np.asarray(smiles, dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()
    print(f"[flare_v1_v2] {ds}: {n_mols} mols, {len(smiles):,} rows, {len(uniq_list):,} uniq SMILES")

    t_f = time.monotonic()
    graphs = FS.featurize_unique_smiles(uniq_list, processes=processes)
    valid_local = [i for i, g in enumerate(graphs) if g is not None]
    valid_set = set(valid_local)
    valid_sorted = sorted(valid_local, key=lambda i: int(graphs[i]["num_atoms"]))
    print(f"  featurized {len(valid_local):,}/{len(uniq_list):,} SMILES in {time.monotonic()-t_f:.1f}s")

    smol = np.asarray(spec["mol"], dtype=np.int64)
    has_peaks = np.diff(spec["off"]) > 0
    order_s = np.argsort(smol, kind="stable")
    per_s = np.bincount(smol, minlength=n_mols)
    first_s = np.r_[0, np.cumsum(per_s)]
    spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_mols)]
    row_by_mol = [np.flatnonzero(mol_idx == m) for m in range(n_mols)]

    ckpts = [
        ("flare_v1_score_legacy", INPUTS / "flare" / "flare_v1_last.pt", "legacy"),
        ("flare_v2_score_fe", INPUTS / "flare" / "flare_v2_ema.pt", "formate_equal"),
    ]
    save_dict: dict[str, Any] = {
        "global_rows": global_rows,
        "mol_idx": mol_idx,
        "spec_mol": smol,
        "spec_bpi": info["spec_bpi"],
        "spec_pol": info["spec_pol"],
        "spec_adduct": info["spec_adduct"],
    }

    dev = torch.device("cpu")
    all_mzs, all_its, all_precs, all_adducts, all_insts, all_energies = contrastive.query_inputs(spec)
    n_spec = len(smol)

    for col_name, ckpt_p, aw_name in ckpts:
        t_c = time.monotonic()
        model, rec = FS.FlareMaxSimModel.load(ckpt_p, device="cpu")
        model.configure_fast_path(
            sparse_front_end=True,
            ff_fourier_bf16=False,
            use_sdpa=True,
            compile_dreams=False,
            compile_graphormer=False,
        )
        scalars = model.scorer.scalar_values()
        alpha = float(scalars["alpha"])
        gamma = float(scalars["gamma"])
        inten_tf = str(rec.get("intensity_transform", "linear"))
        d_int = int(model.spec_encoder.d_int)
        w_all = contrastive.adduct_weights(spec["adduct"], aw_name)
        save_dict[f"{col_name}__w"] = w_all

        # Embed spectra
        parts: list[dict[str, torch.Tensor]] = []
        for i in range(0, n_spec, FS.SPECTRUM_BATCH):
            sl = slice(i, i + FS.SPECTRUM_BATCH)
            qb = FS.query_batch(
                all_mzs[sl], all_its[sl], all_precs[sl], all_adducts[sl], all_insts[sl], all_energies[sl],
                intensity_transform=inten_tf,
            )
            so = model.encode_spectra(FS._move_spec_batch(qb, dev))
            parts.append({k: v.detach().cpu() for k, v in so.items()})
        max_p = max(int(p["peak_tokens"].shape[1]) for p in parts)
        pt = torch.zeros((n_spec, max_p, d_int), dtype=torch.float32)
        pm = torch.zeros((n_spec, max_p), dtype=torch.bool)
        pw = torch.zeros((n_spec, max_p), dtype=torch.float32)
        pg = torch.zeros((n_spec, d_int), dtype=torch.float32)
        cur = 0
        for p in parts:
            b, np_c, _ = p["peak_tokens"].shape
            pt[cur : cur + b, :np_c] = p["peak_tokens"]
            pm[cur : cur + b, :np_c] = p["peak_mask"]
            pw[cur : cur + b, :np_c] = p["peak_weights"]
            pg[cur : cur + b] = p["global_vec"]
            cur += b
        finite = (
            torch.isfinite(pg).all(dim=1)
            & torch.isfinite(pt).all(dim=(1, 2))
            & torch.isfinite(pw).all(dim=1)
        ).numpy()

        # Encode molecules
        enc_map = FS._encode_molecules_sharded([model], ["cpu"], graphs, valid_sorted, FS.MOLECULE_BATCH)
        atom_toks: list[torch.Tensor | None] = [None] * len(uniq_list)
        mol_globs = torch.zeros((len(uniq_list), d_int), dtype=torch.float32)
        for loc_i, (at_i, gv_i) in enc_map.items():
            atom_toks[loc_i] = at_i
            mol_globs[loc_i] = gv_i

        mats: list[np.ndarray] = []
        used_idx_list: list[np.ndarray] = []
        reconstructed = np.full(len(smiles), np.nan, dtype=np.float64)

        for m in range(n_mols):
            rr = row_by_mol[m]
            sp = spec_of[m]
            use = contrastive.used_spectra(has_peaks[sp], finite[sp])
            sp_u = sp[use]
            used_idx_list.append(sp_u.astype(np.int32))
            ns = len(sp_u)
            nc = len(rr)
            mat = np.full((ns, nc), np.nan, dtype=np.float32)
            if ns > 0 and nc > 0:
                ok_pos = [j for j, r_i in enumerate(rr) if int(inv[r_i]) in valid_set]
                if ok_pos:
                    lcs = [int(inv[rr[j]]) for j in ok_pos]
                    max_na = max(int(graphs[lc]["num_atoms"]) for lc in lcs)
                    k_r = len(lcs)
                    a_t = torch.zeros((k_r, max_na, d_int), dtype=torch.float32)
                    a_m = torch.zeros((k_r, max_na), dtype=torch.bool)
                    for jj, lc in enumerate(lcs):
                        t_a = atom_toks[lc]
                        assert t_a is not None
                        na = int(t_a.shape[0])
                        a_t[jj, :na] = t_a.float()
                        a_m[jj, :na] = True
                    a_g = mol_globs[lcs]
                    pm_u = pm[sp_u]
                    col_any = pm_u.any(dim=0)
                    last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                    res = FS.score_candidates(
                        pt[sp_u, :last_p], pm_u[:, :last_p], pw[sp_u, :last_p], pg[sp_u],
                        a_t, a_m, a_g, alpha=alpha, gamma=gamma,
                    )
                    sc_mat = res["score"].detach().cpu().numpy().astype(np.float32)
                    mat[:, ok_pos] = sc_mat
                reconstructed[rr] = B.pool_per_spectrum_scores(
                    mat, w_all[sp_u], info["spec_bpi"][sp_u], B.BpiSnrConfig(mode="none"), capped=False
                )
            mats.append(mat)

        ref_vals = ref_chan[col_name].to_numpy(dtype=np.float64)[global_rows]
        both = np.isfinite(ref_vals) & np.isfinite(reconstructed)
        max_diff = float(np.max(np.abs(ref_vals[both] - reconstructed[both]))) if both.any() else 0.0
        print(f"  {col_name:22s} parity max|diff|={max_diff:.2e} (n={both.sum():,}, {time.monotonic()-t_c:.1f}s)")
        assert max_diff < 1e-4, f"{col_name} parity failed: max_diff={max_diff}"

        flat, offsets, ns_arr, nc_arr = _pack_mol_matrices(n_mols, mol_idx, mats)
        save_dict[f"{col_name}__flat"] = flat
        save_dict[f"{col_name}__offsets"] = offsets
        save_dict[f"{col_name}__ns"] = ns_arr
        save_dict[f"{col_name}__nc"] = nc_arr
        sp_u_off = np.zeros(n_mols + 1, dtype=np.int64)
        sp_u_off[1:] = np.cumsum([len(x) for x in used_idx_list])
        save_dict[f"{col_name}__spu_flat"] = np.concatenate(used_idx_list) if used_idx_list else np.zeros(0, dtype=np.int32)
        save_dict[f"{col_name}__spu_off"] = sp_u_off
        del model

    np.savez_compressed(out_path, **save_dict)
    print(f"[flare_v1_v2] {ds}: saved {out_path.name} in {time.monotonic()-t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DC.DEV_DATASETS))
    ap.add_argument("--scorers", nargs="+", default=["ranker", "glacier", "flare"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT / "track1_bpi_snr" / "per_spec")
    args = ap.parse_args()

    DC.assert_no_casmi(args.datasets)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cube_dir = INPUTS / "dev04_cube"
    base_df = pq.read_table(
        cube_dir / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist"],
    ).to_pandas()
    mols_df = pd.read_parquet(cube_dir / "molecules.parquet")

    rk_ref = pq.read_table(cube_dir / "channels" / "ranker_ens4.parquet").to_pandas()
    g2_ref = pq.read_table(cube_dir / "channels" / "glacier_v2.parquet").to_pandas()
    fl_ref = pq.read_table(cube_dir / "channels" / "flare_v1_v2.parquet").to_pandas()

    for ds in args.datasets:
        info = _load_eligible(ds, base_df, mols_df)
        if "ranker" in args.scorers:
            p = args.out_dir / f"{ds}__ranker_ens4.npz"
            if not p.is_file():
                extract_ranker_ens4(info, p, rk_ref, threads=args.threads, processes=args.processes)
            else:
                print(f"[ranker_ens4] {ds}: already exists ({p.name})")
        if "glacier" in args.scorers:
            p = args.out_dir / f"{ds}__glacier_v2.npz"
            if not p.is_file():
                extract_glacier_v2(info, p, g2_ref, processes=args.processes)
            else:
                print(f"[glacier_v2] {ds}: already exists ({p.name})")
        if "flare" in args.scorers:
            p = args.out_dir / f"{ds}__flare_v1_v2.npz"
            if not p.is_file():
                extract_flare_v1_v2(info, p, fl_ref, threads=args.threads, processes=args.processes)
            else:
                print(f"[flare_v1_v2] {ds}: already exists ({p.name})")


if __name__ == "__main__":
    main()
