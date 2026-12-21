"""Extract per-spectrum `(ens4, FLARE v2)` scores on dev04 `K >= 2` shortlisted molecules.

Saves compact per-dataset `.npz` caches under `OUT/track3_multispec_joint_channel/per_spec/`:
  - `<ds>__ranker_ens4.npz`: per-spectrum cosines for all 4 `ens4` checkpoints
    (`cos_A_ema`, `cos_B_ema`, `cos_sim67`, `cos_final30B`) + `w_formate_equal`,
    `spec_pol`, `spec_adduct`, `spec_etag`, `spec_npeaks`.
  - `<ds>__flare_v2.npz`: per-spectrum `flare_v2_score_fe` (`flare_v2_ema.pt`, `formate_equal`).

Verifies exact `< 1e-5` parity when pooled with shipped `formate_equal` weights against
`INPUTS/dev04_cube/channels/{ranker_ens4,flare_v1_v2}.parquet`.
Strictly dev04 only (`DC.assert_no_casmi`); never reads any CASMI file.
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
import pyarrow.parquet as pq
import torch

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import contrastive, scorers
from pipeline.isomer_rank import multispec_joint_channel as MJC
from pipeline.isomer_rank import stage as rank_stage
from pipeline.paths import INPUTS, OUT

RANKER_FILES: tuple[tuple[str, str, str], ...] = (
    ("cos_A_ema", "ranker_v2_v2_A_best_ema.pt", "1d9474e8c5ada65aaee0e3acdb05f92e2d2ac268a8dbcf6d30cd5229d2035018"),
    ("cos_B_ema", "ranker_v2_v2_B_best_ema.pt", "6aa0d7ef2b46c331ca2c885bf6542fd12270fa9ca16d32dc8de7fd90e1bd4030"),
    ("cos_sim67", "sim67.pt", "247494853ccace05007249fe83770eb0718d8dcb40142d7f6d3355951b9c93ac"),
    ("cos_final30B", "final30B.pt", "947dda5f617c20d124715e15040d1e50a3e6d3b7886e48b37f1ae2abd570c763"),
)


def _load_multi_spec_mols(ds: str, base_df: pd.DataFrame, mols_df: pd.DataFrame) -> dict[str, Any]:
    """Identify ALL dev04 (`fold != 'external_check'`) molecules with `K >= 2` spectra in `ds`."""
    DC.assert_no_casmi([ds])
    dev_mols = mols_df.loc[(mols_df["dataset"] == ds) & (mols_df["is_dev04"])]
    dev_ids = set(dev_mols["molecule_id"].astype(str))
    spec_p = DC._spectra_parquet_for(ds)
    sp_df = pq.read_table(
        spec_p,
        columns=["molecule_id", "adduct", "ionization_mode", "collision_energy_ev"],
    ).to_pandas()
    sp_df["molecule_id"] = sp_df["molecule_id"].astype(str)
    sp_df = sp_df[sp_df["molecule_id"].isin(dev_ids)]

    counts = sp_df.groupby("molecule_id", sort=True).size()
    multi_mols = sorted(counts[counts >= 2].index.astype(str).tolist())
    multi_set = set(multi_mols)

    ds_mask = (base_df["dataset"] == ds) & (base_df["molecule_id"].isin(multi_set)) & (base_df["in_shortlist"])
    global_rows = np.flatnonzero(ds_mask.to_numpy(dtype=bool)).astype(np.int64)
    sub = base_df.iloc[global_rows].reset_index(drop=True)
    mp = {m: i for i, m in enumerate(multi_mols)}
    mol_idx = sub["molecule_id"].astype(str).map(mp).to_numpy(dtype=np.int64)
    smiles = sub["smiles"].astype(str).tolist()

    spec_dict = rank_stage.read_spectra(spec_p, multi_mols, ranker_columns=True)
    sp_raw = pq.read_table(
        spec_p,
        columns=["molecule_id", "adduct", "ionization_mode", "collision_energy_ev"],
    ).to_pandas()
    keep_sp = sp_raw["molecule_id"].astype(str).isin(multi_set).to_numpy(dtype=bool)
    sp_sub = sp_raw.loc[keep_sp].reset_index(drop=True)
    assert len(sp_sub) == len(spec_dict["mol"]), f"spectra len mismatch: {len(sp_sub)} vs {len(spec_dict['mol'])}"

    spec_pol = np.asarray(
        [MJC.polarity_of(a, m) for a, m in zip(sp_sub["adduct"], sp_sub["ionization_mode"])],
        dtype=object,
    ).astype(str)
    spec_etag = np.asarray([MJC.energy_tag(ev) for ev in sp_sub["collision_energy_ev"]], dtype=object).astype(str)
    spec_adduct = sp_sub["adduct"].fillna("").astype(str).to_numpy()
    spec_npeaks = np.diff(spec_dict["off"]).astype(np.int32)

    return {
        "ds": ds,
        "spec_path": str(spec_p),
        "multi_mols": np.asarray(multi_mols, dtype=str),
        "global_rows": global_rows,
        "mol_idx": mol_idx,
        "smiles": smiles,
        "spec_dict": spec_dict,
        "spec_pol": spec_pol,
        "spec_etag": spec_etag,
        "spec_adduct": spec_adduct,
        "spec_npeaks": spec_npeaks,
    }


def _pack_mol_matrices(n_mols: int, mats: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
) -> dict[str, float]:
    t0 = time.monotonic()
    ds = info["ds"]
    spec = info["spec_dict"]
    mol_idx = info["mol_idx"]
    smiles = info["smiles"]
    n_mols = len(info["multi_mols"])
    global_rows = info["global_rows"]

    uniq_smis, inv = np.unique(np.asarray(smiles, dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()
    print(f"[ranker_ens4] {ds}: {n_mols} K>=2 mols, {len(smiles):,} rows, {len(uniq_list):,} uniq SMILES", flush=True)

    from pipeline.isomer_rank.fingerprint import HybridWorkers, Workers

    rankers = [
        contrastive.Ranker(scorers.resolve_ranker_checkpoint(fn), threads=threads, expected_sha256=sha, log=lambda *a: None)
        for _, fn, sha in RANKER_FILES
    ]
    any_hybrid = any(getattr(r, "structure_kind", "fingerprint") == "hybrid" for r in rankers)
    cls = HybridWorkers if any_hybrid else Workers
    with cls(processes=processes, strip_stereo=False) as wk:
        fps = wk.submit(uniq_list).get()

    smol = np.asarray(spec["mol"], dtype=np.int64)
    has_peaks = np.diff(spec["off"]) > 0
    order_s = np.argsort(smol, kind="stable")
    per_s = np.bincount(smol, minlength=n_mols)
    first_s = np.r_[0, np.cumsum(per_s)]
    spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_mols)]
    w_all = contrastive.adduct_weights(spec["adduct"], "formate_equal")

    # Fast row grouping
    order_r = np.argsort(mol_idx, kind="stable")
    per_r = np.bincount(mol_idx, minlength=n_mols)
    first_r = np.r_[0, np.cumsum(per_r)]
    row_by_mol = [order_r[first_r[m] : first_r[m + 1]] for m in range(n_mols)]

    save_dict: dict[str, Any] = {
        "multi_mols": info["multi_mols"],
        "global_rows": global_rows,
        "mol_idx": mol_idx,
        "spec_mol": smol,
        "spec_pol": info["spec_pol"],
        "spec_etag": info["spec_etag"],
        "spec_adduct": info["spec_adduct"],
        "spec_npeaks": info["spec_npeaks"],
        "w_formate_equal": w_all,
    }
    parity_out: dict[str, float] = {}

    for (col_name, _, _), r in zip(RANKER_FILES, rankers):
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
            sim_mat = (q[sp_u] @ c_emb[inv[rr]].T).astype(np.float32)
            mats.append(sim_mat)
            reconstructed[rr] = MJC.weighted_mean_pool(sim_mat, w_all[sp_u])

        ref_vals = ref_chan[col_name].to_numpy(dtype=np.float64)[global_rows]
        both = np.isfinite(ref_vals) & np.isfinite(reconstructed)
        max_diff = float(np.max(np.abs(ref_vals[both] - reconstructed[both]))) if both.any() else 0.0
        parity_out[col_name] = max_diff
        print(f"  {col_name:14s} parity max|diff|={max_diff:.2e} (n={int(both.sum()):,})", flush=True)
        assert max_diff < 1e-5, f"{col_name} parity failed: max_diff={max_diff}"

        flat, offsets, ns_arr, nc_arr = _pack_mol_matrices(n_mols, mats)
        save_dict[f"{col_name}__flat"] = flat
        save_dict[f"{col_name}__offsets"] = offsets
        save_dict[f"{col_name}__ns"] = ns_arr
        save_dict[f"{col_name}__nc"] = nc_arr
        sp_u_off = np.zeros(n_mols + 1, dtype=np.int64)
        sp_u_off[1:] = np.cumsum([len(x) for x in used_idx_list])
        save_dict[f"{col_name}__spu_flat"] = np.concatenate(used_idx_list) if used_idx_list else np.zeros(0, dtype=np.int32)
        save_dict[f"{col_name}__spu_off"] = sp_u_off

    np.savez_compressed(out_path, **save_dict)
    print(f"[ranker_ens4] {ds}: saved {out_path.name} in {time.monotonic()-t0:.1f}s", flush=True)
    return parity_out


@torch.no_grad()
def extract_flare_v2(
    info: dict[str, Any],
    out_path: Path,
    ref_chan: pd.DataFrame,
    *,
    threads: int = 8,
    processes: int = 8,
) -> dict[str, float]:
    from pipeline.flare import scorer as FS

    t0 = time.monotonic()
    ds = info["ds"]
    spec = info["spec_dict"]
    mol_idx = info["mol_idx"]
    smiles = info["smiles"]
    global_rows = info["global_rows"]
    n_mols = len(info["multi_mols"])
    torch.set_num_threads(max(1, int(threads)))

    uniq_smis, inv = np.unique(np.asarray(smiles, dtype=object), return_inverse=True)
    uniq_list = uniq_smis.tolist()
    print(f"[flare_v2]    {ds}: {n_mols} K>=2 mols, {len(smiles):,} rows, {len(uniq_list):,} uniq SMILES", flush=True)

    t_f = time.monotonic()
    graphs = FS.featurize_unique_smiles(uniq_list, processes=processes)
    valid_local = [i for i, g in enumerate(graphs) if g is not None]
    valid_set = set(valid_local)
    valid_sorted = sorted(valid_local, key=lambda i: int(graphs[i]["num_atoms"]))
    print(f"  featurized {len(valid_local):,}/{len(uniq_list):,} SMILES in {time.monotonic()-t_f:.1f}s", flush=True)

    smol = np.asarray(spec["mol"], dtype=np.int64)
    has_peaks = np.diff(spec["off"]) > 0
    order_s = np.argsort(smol, kind="stable")
    per_s = np.bincount(smol, minlength=n_mols)
    first_s = np.r_[0, np.cumsum(per_s)]
    spec_of = [order_s[first_s[m] : first_s[m + 1]] for m in range(n_mols)]

    order_r = np.argsort(mol_idx, kind="stable")
    per_r = np.bincount(mol_idx, minlength=n_mols)
    first_r = np.r_[0, np.cumsum(per_r)]
    row_by_mol = [order_r[first_r[m] : first_r[m + 1]] for m in range(n_mols)]

    col_name = "flare_v2_score_fe"
    ckpt_p = INPUTS / "flare" / "flare_v2_ema.pt"
    dev = torch.device("cpu")
    all_mzs, all_its, all_precs, all_adducts, all_insts, all_energies = contrastive.query_inputs(spec)
    n_spec = len(smol)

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
    w_all = contrastive.adduct_weights(spec["adduct"], "formate_equal")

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

    # Encode unique molecules
    t_enc = time.monotonic()
    enc_map = FS._encode_molecules_sharded([model], ["cpu"], graphs, valid_sorted, FS.MOLECULE_BATCH)
    print(f"  encoded {len(enc_map):,} graphs in {time.monotonic()-t_enc:.1f}s", flush=True)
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
                mat[:, ok_pos] = res["score"].detach().cpu().numpy().astype(np.float32)
            reconstructed[rr] = MJC.weighted_mean_pool(mat, w_all[sp_u])
        mats.append(mat)

    ref_vals = ref_chan[col_name].to_numpy(dtype=np.float64)[global_rows]
    both = np.isfinite(ref_vals) & np.isfinite(reconstructed)
    max_diff = float(np.max(np.abs(ref_vals[both] - reconstructed[both]))) if both.any() else 0.0
    print(f"  {col_name:22s} parity max|diff|={max_diff:.2e} (n={int(both.sum()):,})", flush=True)
    assert max_diff < 2e-5, f"{col_name} parity failed: max_diff={max_diff}"

    flat, offsets, ns_arr, nc_arr = _pack_mol_matrices(n_mols, mats)
    sp_u_off = np.zeros(n_mols + 1, dtype=np.int64)
    sp_u_off[1:] = np.cumsum([len(x) for x in used_idx_list])
    np.savez_compressed(
        out_path,
        multi_mols=info["multi_mols"],
        global_rows=global_rows,
        mol_idx=mol_idx,
        spec_mol=smol,
        spec_pol=info["spec_pol"],
        spec_etag=info["spec_etag"],
        spec_adduct=info["spec_adduct"],
        spec_npeaks=info["spec_npeaks"],
        w_formate_equal=w_all,
        flare_v2_score_fe__flat=flat,
        flare_v2_score_fe__offsets=offsets,
        flare_v2_score_fe__ns=ns_arr,
        flare_v2_score_fe__nc=nc_arr,
        flare_v2_score_fe__spu_flat=np.concatenate(used_idx_list) if used_idx_list else np.zeros(0, dtype=np.int32),
        flare_v2_score_fe__spu_off=sp_u_off,
    )
    print(f"[flare_v2]    {ds}: saved {out_path.name} in {time.monotonic()-t0:.1f}s", flush=True)
    return {col_name: max_diff}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DC.NP_DATASETS))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=OUT / "track3_multispec_joint_channel" / "per_spec")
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
    fl_ref = pq.read_table(cube_dir / "channels" / "flare_v1_v2.parquet").to_pandas()

    parity_summary: dict[str, Any] = {}
    for ds in args.datasets:
        info = _load_multi_spec_mols(ds, base_df, mols_df)
        parity_summary[ds] = {"n_mols_k_ge_2": int(len(info["multi_mols"])), "n_rows": int(len(info["global_rows"]))}
        rk_p = args.out_dir / f"{ds}__ranker_ens4.npz"
        if not rk_p.is_file():
            parity_summary[ds]["ranker_ens4"] = extract_ranker_ens4(
                info, rk_p, rk_ref, threads=args.threads, processes=args.processes
            )
        else:
            print(f"[ranker_ens4] {ds}: cached ({rk_p.name})", flush=True)
        fl_p = args.out_dir / f"{ds}__flare_v2.npz"
        if not fl_p.is_file():
            parity_summary[ds]["flare_v2"] = extract_flare_v2(
                info, fl_p, fl_ref, threads=args.threads, processes=args.processes
            )
        else:
            print(f"[flare_v2]    {ds}: cached ({fl_p.name})", flush=True)

    (args.out_dir / "parity_summary.json").write_text(json.dumps(parity_summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
