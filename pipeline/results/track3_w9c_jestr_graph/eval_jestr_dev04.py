"""Evaluate trained W9-C JESTR 2D Graphormer tower on ``dev04_cube`` (0 CU CPU, ZERO CASMI reads).

Pipeline:
  1. Loads ``dev04_cube`` (read-only from ``INPUTS``) and verifies zero CASMI datasets.
  2. Embeds (or loads cached) ``dev04`` query spectra with ``ranker_v2_v2_B_best_ema.pt`` using
     exact ``formate_equal`` adduct weights and ``weighted-mean`` pooling.
  3. Encodes all unique shortlisted candidate SMILES in ``dev04_cube`` with ``JestrGraphTower``
     using length-sorted, bounded multiprocessing (<= 8 CPU cores, ``OMP_NUM_THREADS=1``):
       - primary (``strip_stereo=False``) -> ``cos_jestr_graph``
       - stereo-free ablation (``strip_stereo=True``, only re-encoding SMILES with ``@``/``/``/``\\``)
         -> ``cos_jestr_graph_nostereo``
     Computes Gate #4 score-scale calibration and orthogonality vs ``cos_B_ema``, ``cos_ens4_mean``,
     and ``flare_v2_score_fe`` (overall + ``np_cho``), plus standalone MRR@25.
  4. Copies ``dev04_cube`` into this worktree's ``build/track3_w9c_jestr_graph/dev04_cube_jestr/``
     and registers channel ``jestr_graph``.
  5. Evaluates full-stack integrations with 10k-rep paired bootstrap across ``nolib``, ``noref``,
     and ``twins`` on BOTH:
       - ``wave_d_s4_t1a`` baseline (official ``judge.py cube --tier dev04 --out-json`` for
         ``zscore_mean`` blend + strict 5-fold OOF ``w >= 0`` added channel), AND
       - ``wave_d_s4_t1a_v2_t1c`` current-best order stack (incremental ``zscore_mean`` blend AND
         strict 5-fold OOF ``w >= 0`` added channel via ``apply_t1a_v2_t1c``).

Usage:
  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I \\
      pipeline/results/track3_w9c_jestr_graph/eval_jestr_dev04.py \\
      --ckpt build/track3_w9c_jestr_graph/train_out/jestr_graph_pilot_best_ema.pt \\
      --device cpu --processes 8 --boot 10000
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.isomer_rank import contrastive as CT  # noqa: E402
from pipeline.isomer_rank import stage as IS  # noqa: E402
from pipeline.isomer_rank.jestr_graph_tower import (  # noqa: E402
    JestrGraphTower,
    collate_graphs,
    featurize_smiles,
)
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c  # noqa: E402
from pipeline.threading_guard import mp_worker_initializer  # noqa: E402


DEFAULT_RANKER_CKPT = INPUTS / "isomer_rank" / "ranker" / "ranker_v2_v2_B_best_ema.pt"
DEFAULT_OUT_DIR = OUT / "track3_w9c_jestr_graph" / "dev04_eval"
STEREO_CHARS = ("@", "/", "\\")
SLICES_REPORT = ("dev_0_4", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "np_chno", "dev_pubchem_only")

# Worker-local model for bounded CPU multiprocessing
_WORKER_MODEL: JestrGraphTower | None = None
_WORKER_BATCH_SIZE: int = 128


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _has_stereo_marks(smi: str | None) -> bool:
    return bool(smi) and any(c in str(smi) for c in STEREO_CHARS)


def _init_encode_worker(ckpt_path: str, batch_size: int) -> None:
    global _WORKER_MODEL, _WORKER_BATCH_SIZE
    mp_worker_initializer()
    torch.set_num_threads(1)
    _WORKER_MODEL, _ = JestrGraphTower.load_checkpoint(ckpt_path, device="cpu")
    _WORKER_BATCH_SIZE = int(batch_size)


def _encode_chunk_worker(args: tuple[list[str], bool]) -> tuple[np.ndarray, np.ndarray]:
    smiles_chunk, strip_stereo = args
    assert _WORKER_MODEL is not None
    n = len(smiles_chunk)
    out = np.full((n, _WORKER_MODEL.out_dim), np.nan, dtype=np.float16)
    valid = np.zeros(n, dtype=bool)
    graphs = [featurize_smiles(s, max_atoms=_WORKER_MODEL.max_atoms, strip_stereo=strip_stereo) for s in smiles_chunk]
    v_idx = [i for i, g in enumerate(graphs) if g is not None]
    if not v_idx:
        return out, valid
    with torch.no_grad():
        for start in range(0, len(v_idx), _WORKER_BATCH_SIZE):
            idxs = v_idx[start : start + _WORKER_BATCH_SIZE]
            gb = collate_graphs([graphs[i] for i in idxs])  # type: ignore[misc]
            emb = _WORKER_MODEL(gb).numpy().astype(np.float16)
            out[idxs] = emb
            valid[idxs] = True
    return out, valid


def encode_unique_smiles_parallel(
    ckpt_path: Path,
    uniq_smiles: list[str],
    *,
    strip_stereo: bool = False,
    processes: int = 8,
    batch_size: int = 128,
    chunk_size: int = 1024,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Length-sorted parallel encoding of unique SMILES into ``(N, out_dim)`` float32 (via fp16)."""
    n = len(uniq_smiles)
    if n == 0:
        return np.zeros((0, 1024), dtype=np.float32), np.zeros(0, dtype=bool)

    # Sort by SMILES length so every batch has tightly clustered heavy-atom counts (~2.5x faster!)
    order = sorted(range(n), key=lambda i: len(uniq_smiles[i]))
    sorted_smi = [uniq_smiles[i] for i in order]

    t0 = time.time()
    if device != "cpu" or processes <= 1 or n < chunk_size * 2:
        model, _ = JestrGraphTower.load_checkpoint(ckpt_path, device=device)
        embs_s, valid_s = model.encode_smiles(
            sorted_smi, batch_size=batch_size, strip_stereo=strip_stereo, processes=1, device=device
        )
        embs_s = embs_s.astype(np.float16).astype(np.float32)
    else:
        chunks = [
            (sorted_smi[i : i + chunk_size], bool(strip_stereo))
            for i in range(0, n, chunk_size)
        ]
        emb_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []
        done = 0
        next_log = 50000
        with mp.Pool(
            processes=int(processes),
            initializer=_init_encode_worker,
            initargs=(str(ckpt_path), int(batch_size)),
        ) as pool:
            for e_c, v_c in pool.imap(_encode_chunk_worker, chunks):
                emb_parts.append(e_c)
                val_parts.append(v_c)
                done += len(v_c)
                if done >= next_log or done == n:
                    el = time.time() - t0
                    print(
                        f"  [encode strip_stereo={strip_stereo}] {done}/{n} "
                        f"({100.0 * done / n:.1f}%) in {el:.1f}s ({done / max(el, 1e-6):.0f} mol/s)",
                        flush=True,
                    )
                    next_log += 50000
        embs_s = np.concatenate(emb_parts, axis=0).astype(np.float32)
        valid_s = np.concatenate(val_parts, axis=0)

    # Un-sort back to original uniq_smiles order
    embs = np.empty_like(embs_s)
    valid = np.empty_like(valid_s)
    inv_order = np.asarray(order, dtype=np.int64)
    embs[inv_order] = embs_s
    valid[inv_order] = valid_s
    return embs, valid


def compute_or_load_dev04_query_vectors(
    molecules: pd.DataFrame,
    ranker_ckpt: Path,
    cache_path: Path,
    *,
    device: str = "cpu",
    threads: int = 8,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return ``{molecule_id: (query_vecs (S, 1024) float32, weights (S,) float32)}`` for dev04."""
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        mids = data["molecule_ids"].tolist()
        offs = data["offsets"]
        vecs = data["vectors"]
        wgts = data["weights"]
        return {
            str(mids[i]): (vecs[int(offs[i]) : int(offs[i + 1])], wgts[int(offs[i]) : int(offs[i + 1])])
            for i in range(len(mids))
        }

    ranker = CT.Ranker(path=ranker_ckpt, threads=threads, device=device)
    mids_out: list[str] = []
    vec_parts: list[np.ndarray] = []
    wgt_parts: list[np.ndarray] = []
    offs_list: list[int] = [0]

    for ds in DC.DEV_DATASETS:
        DC.assert_no_casmi([ds])
        ds_mols = sorted(molecules.loc[molecules["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        if not ds_mols:
            continue
        spec_path = DC._spectra_parquet_for(ds)  # noqa: SLF001
        spectra = IS.read_spectra(spec_path, ds_mols, ranker_columns=True)
        mzs, its, precs, adds, insts, engs = CT.query_inputs(spectra)
        qvecs = ranker.embed_spectra(mzs, its, precs, adds, insts, engs)
        w_all = CT.adduct_weights(adds, table="formate_equal")
        has_peaks = np.diff(spectra["off"]) > 0
        finite = np.isfinite(qvecs).all(axis=1)
        mol_idx = spectra["mol"]

        for mi, mid in enumerate(ds_mols):
            sel = np.flatnonzero(mol_idx == mi)
            if len(sel) == 0:
                continue
            used = CT.used_spectra(has_peaks[sel], finite[sel])
            sel_used = sel[used]
            if len(sel_used) == 0:
                continue
            mids_out.append(mid)
            vec_parts.append(qvecs[sel_used].astype(np.float32))
            wgt_parts.append(w_all[sel_used].astype(np.float32))
            offs_list.append(offs_list[-1] + len(sel_used))

    del ranker
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    all_vecs = np.concatenate(vec_parts, axis=0) if vec_parts else np.zeros((0, 1024), dtype=np.float32)
    all_wgts = np.concatenate(wgt_parts, axis=0) if wgt_parts else np.zeros((0,), dtype=np.float32)
    offs_arr = np.asarray(offs_list, dtype=np.int64)
    np.savez(
        cache_path,
        molecule_ids=np.asarray(mids_out, dtype=str),
        offsets=offs_arr,
        vectors=all_vecs,
        weights=all_wgts,
    )
    return {
        mids_out[i]: (all_vecs[int(offs_arr[i]) : int(offs_arr[i + 1])], all_wgts[int(offs_arr[i]) : int(offs_arr[i + 1])])
        for i in range(len(mids_out))
    }


def pool_candidate_cosines(
    base: pd.DataFrame,
    short_idx: np.ndarray,
    u_codes: np.ndarray,
    embs_f32: np.ndarray,
    valid: np.ndarray,
    query_map: dict[str, tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute adduct-weighted mean cosine for every shortlisted row of ``dev04_cube``."""
    scores = np.full(len(base), np.nan, dtype=np.float64)
    mids = base["molecule_id"].iloc[short_idx].astype(str).to_numpy()
    order = np.argsort(mids, kind="mergesort")
    sorted_mids = mids[order]
    boundaries = np.flatnonzero(np.concatenate(([True], sorted_mids[1:] != sorted_mids[:-1], [True])))

    for b_i in range(len(boundaries) - 1):
        a, b = int(boundaries[b_i]), int(boundaries[b_i + 1])
        mid = str(sorted_mids[a])
        qv = query_map.get(mid)
        if qv is None:
            continue
        q_vecs, w = qv
        loc_idx = order[a:b]
        row_idx = short_idx[loc_idx]
        uc = u_codes[loc_idx]
        ok = valid[uc]
        if not ok.any():
            continue
        c_embs = embs_f32[uc[ok]]
        sims = q_vecs @ c_embs.T
        pooled = CT.weighted_mean(sims, w, capped=False)
        scores[row_idx[ok]] = pooled
    return scores


def per_molecule_zscore(values: np.ndarray, mol_ids: np.ndarray, short_mask: np.ndarray) -> np.ndarray:
    """Within-molecule shortlist z-score (mean 0, std 1; 0 when std < 1e-8 or NaN)."""
    out = np.zeros(len(values), dtype=np.float64)
    idx = np.flatnonzero(short_mask & np.isfinite(values))
    if len(idx) == 0:
        return out
    df = pd.DataFrame({"m": mol_ids[idx], "v": values[idx]})
    grp = df.groupby("m")["v"]
    mu = grp.transform("mean").to_numpy(dtype=np.float64)
    sd = grp.transform("std").fillna(0.0).to_numpy(dtype=np.float64)
    z = np.where(sd > 1e-8, (values[idx] - mu) / np.where(sd > 1e-8, sd, 1.0), 0.0)
    out[idx] = z
    return out


def compute_standalone_mrr(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channel_cols: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute standalone MRR@25 per channel over shortlisted candidates on dev04 slices."""
    mids = molecules["molecule_id"].astype(str).tolist()
    masks = J.build_slice_masks(molecules, tier="dev04")
    shm = base["in_shortlist"].astype(bool).to_numpy()
    mol_of = base["molecule_id"].astype(str).to_numpy()
    is_ans = base["is_answer"].astype(bool).to_numpy()

    rr_by_chan: dict[str, np.ndarray] = {}
    for cname, vals in channel_cols.items():
        df = pd.DataFrame({"m": mol_of[shm], "v": np.nan_to_num(vals[shm], nan=-1e9), "a": is_ans[shm]})
        df["r"] = df.groupby("m")["v"].rank(ascending=False, method="first")
        ar = df[df["a"]].groupby("m")["r"].min().reindex(mids)
        pl = ar.to_numpy(dtype=np.float64)
        rr_by_chan[cname] = np.where(np.isfinite(pl) & (pl <= J.CUT), 1.0 / np.where(np.isfinite(pl), pl, 1.0), 0.0)

    out: dict[str, Any] = {}
    for sl in SLICES_REPORT:
        mk = masks[sl]
        out[sl] = {
            "n": int(mk.sum()),
            **{c: round(float(rr_by_chan[c][mk].mean()), 5) for c in channel_cols},
        }
    return out


def run_oof_added_channel_eval(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    channels: dict[str, pd.DataFrame],
    base_spec: dict[str, Any],
    z_col_all: np.ndarray,
    cube_dir: Path,
    *,
    base_hook: Any = None,
    w_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """5-fold OOF 0%-shrinkage non-negative (``w >= 0``) added-channel evaluation on ``dev04_cube``."""
    row_key_to_z: dict[tuple[str, str, int], float] = {}
    ds_arr = base["dataset"].astype(str).to_numpy()
    mid_arr = base["molecule_id"].astype(str).to_numpy()
    orig_arr = base["orig_row"].to_numpy(dtype=np.int64)
    for i in range(len(base)):
        if z_col_all[i] != 0.0:
            row_key_to_z[(ds_arr[i], mid_arr[i], int(orig_arr[i]))] = float(z_col_all[i])

    def _make_hook(weight_by_mid: dict[str, float]):
        def _hook(ds: str, ctx: dict[str, Any]):
            if base_hook is not None:
                tot, lib_v, cut_v = base_hook(ds, ctx)
            else:
                tot, lib_v, cut_v = ctx["tot"], ctx["lib_sim"], ctx["lib_cut"]
            sub = ctx["candidates"]
            s_mids = sub["molecule_id"].astype(str).to_numpy()
            s_orig = sub["orig_row"].to_numpy(dtype=np.int64)
            add = np.zeros(len(sub), dtype=np.float64)
            for j in range(len(sub)):
                w = weight_by_mid.get(s_mids[j], 0.0)
                if w > 0.0:
                    add[j] = w * row_key_to_z.get((ds, s_mids[j], int(s_orig[j])), 0.0)
            return tot + add, lib_v, cut_v
        return _hook

    grid_pm: dict[float, pd.DataFrame] = {}
    all_mids = molecules["molecule_id"].astype(str).tolist()
    for w in w_grid:
        w_map = {m: float(w) for m in all_mids}
        grid_pm[w] = J.score_arrangement_on_cube(
            molecules, base, channels, base_spec, tier="dev04", modes=J.LIB_MODES,
            hook=_make_hook(w_map), cube_dir=cube_dir,
        )

    folds = molecules["fold"].astype(str).to_numpy()
    is_dev04 = folds != "external_check"
    unique_folds = sorted(f for f in set(folds[is_dev04]) if f.isdigit())
    oof_rows: dict[str, dict[str, float]] = {}
    fold_weights: dict[str, float] = {}

    for f in unique_folds:
        train_mask = is_dev04 & (folds != f)
        val_mask = folds == f
        best_w = 0.0
        best_obj = -1.0
        for w in w_grid:
            pm_w = grid_pm[w]
            r_nl = np.nan_to_num(pm_w["rr_nolib"].to_numpy(dtype=np.float64), nan=0.0)[train_mask].mean()
            r_nr = np.nan_to_num(pm_w["rr_noref"].to_numpy(dtype=np.float64), nan=0.0)[train_mask].mean()
            obj = 0.5 * (r_nl + r_nr)
            if obj > best_obj + 1e-12:
                best_obj = obj
                best_w = float(w)
        fold_weights[f] = best_w
        pm_best = grid_pm[best_w]
        for idx in np.flatnonzero(val_mask):
            mid = all_mids[idx]
            oof_rows[mid] = {
                c: float(pm_best.iloc[idx][c]) for c in pm_best.columns if c != "molecule_id"
            }

    base_pm = grid_pm[0.0].copy()
    for idx, mid in enumerate(all_mids):
        if mid in oof_rows:
            for c, val in oof_rows[mid].items():
                base_pm.iat[idx, base_pm.columns.get_loc(c)] = val

    mean_w = float(np.mean(list(fold_weights.values()))) if fold_weights else 0.0
    return base_pm, {
        "w_grid": list(w_grid),
        "fold_weights": fold_weights,
        "mean_oof_w": round(mean_w, 4),
        "any_positive_w": bool(mean_w > 0.0),
    }


def evaluate_pilot(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cube_copy = out_dir / "dev04_cube_jestr"

    device = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    _, ckpt_extra = JestrGraphTower.load_checkpoint(args.ckpt, device="cpu")
    src_cube = DC.resolve_cube_dir()
    _, molecules, base, channels = DC.load_cube(src_cube, channels=["ranker_ens4", "flare_v1_v2"])
    DC.assert_no_casmi(molecules["dataset"].unique().tolist())

    # 1. Query spectrum embeddings from ranker_v2_v2_B_best_ema.pt (cached)
    q_cache = out_dir / "dev04_rankerB_query_vectors.npz"
    print(f"[1/5] Loading/computing dev04 query vectors ({q_cache.name})...", flush=True)
    query_map = compute_or_load_dev04_query_vectors(
        molecules, Path(args.ranker_ckpt), q_cache, device=device, threads=min(8, int(args.processes))
    )

    # 2. Score dev04 shortlisted candidates (primary stereo=False AND nostereo ablation)
    short_idx = np.flatnonzero(base["in_shortlist"].astype(bool).to_numpy())
    short_smiles = base["smiles"].iloc[short_idx].astype(str).tolist()
    uniq_smiles = sorted(set(short_smiles))
    smi_to_u = {s: i for i, s in enumerate(uniq_smiles)}
    u_codes = np.array([smi_to_u[s] for s in short_smiles], dtype=np.int64)

    chan_path = out_dir / "jestr_graph_channel.parquet"
    if chan_path.exists() and not args.recompute_scores:
        print(f"[2/5] Reusing cached scores from {chan_path}", flush=True)
        chan_df = pd.read_parquet(chan_path)
        cos_main = chan_df["cos_jestr_graph"].to_numpy(dtype=np.float64)
        cos_nostereo = chan_df["cos_jestr_graph_nostereo"].to_numpy(dtype=np.float64)
    else:
        print(f"[2/5] Encoding {len(uniq_smiles)} unique shortlisted SMILES (processes={args.processes})...", flush=True)
        embs_main, valid_main = encode_unique_smiles_parallel(
            Path(args.ckpt), uniq_smiles, strip_stereo=False,
            processes=int(args.processes), batch_size=int(args.batch_size), device=device,
        )
        cos_main = pool_candidate_cosines(base, short_idx, u_codes, embs_main, valid_main, query_map)

        # Only re-encode unique SMILES that actually have stereo marks (@, /, \)!
        stereo_u_idx = [i for i, s in enumerate(uniq_smiles) if _has_stereo_marks(s)]
        print(f"[2/5] Re-encoding {len(stereo_u_idx)}/{len(uniq_smiles)} stereo-marked SMILES with strip_stereo=True...", flush=True)
        embs_ns = embs_main.copy()
        valid_ns = valid_main.copy()
        if stereo_u_idx:
            stereo_smis = [uniq_smiles[i] for i in stereo_u_idx]
            e_s, v_s = encode_unique_smiles_parallel(
                Path(args.ckpt), stereo_smis, strip_stereo=True,
                processes=int(args.processes), batch_size=int(args.batch_size), device=device,
            )
            for loc_i, u_i in enumerate(stereo_u_idx):
                embs_ns[u_i] = e_s[loc_i]
                valid_ns[u_i] = v_s[loc_i]
        cos_nostereo = pool_candidate_cosines(base, short_idx, u_codes, embs_ns, valid_ns, query_map)

        chan_df = base[list(DC.KEY_COLS)].copy()
        chan_df["cos_jestr_graph"] = cos_main
        chan_df["cos_jestr_graph_nostereo"] = cos_nostereo
        chan_df.to_parquet(chan_path, index=False)

    # 3. Gate #4 calibration & orthogonality (overall + np_cho)
    print("[3/5] Computing Gate #4 score-scale calibration, orthogonality, and standalone MRR@25...", flush=True)
    short_m = base["in_shortlist"].astype(bool).to_numpy()
    r4 = channels["ranker_ens4"]
    fl = channels["flare_v1_v2"]
    b_ema = r4["cos_B_ema"].to_numpy(dtype=np.float64)
    ens4_m = r4["cos_ens4_mean"].to_numpy(dtype=np.float64)
    ens4_z = r4["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)
    fl2 = fl["flare_v2_score_fe"].to_numpy(dtype=np.float64)

    masks = J.build_slice_masks(molecules, tier="dev04")
    cho_mids = set(molecules.loc[masks["np_cho"], "molecule_id"].astype(str).tolist())
    is_cho_row = base["molecule_id"].astype(str).isin(cho_mids).to_numpy()

    def _cal_stats(row_mask: np.ndarray) -> dict[str, Any]:
        ok = row_mask & short_m & np.isfinite(cos_main) & np.isfinite(b_ema)
        ok_fl = ok & np.isfinite(fl2)
        sd_j = float(np.std(cos_main[ok]))
        sd_b = float(np.std(b_ema[ok]))
        sd_e = float(np.std(ens4_m[ok]))
        sd_f = float(np.std(fl2[ok_fl])) if ok_fl.any() else 0.0
        return {
            "n_rows": int(ok.sum()),
            "jestr_mean": round(float(np.mean(cos_main[ok])), 5),
            "jestr_std": round(sd_j, 5),
            "cos_B_ema_std": round(sd_b, 5),
            "cos_ens4_mean_std": round(sd_e, 5),
            "flare_v2_std": round(sd_f, 5),
            "std_ratio_vs_B_ema": round(sd_j / max(sd_b, 1e-8), 4),
            "std_ratio_vs_ens4_mean": round(sd_j / max(sd_e, 1e-8), 4),
            "std_ratio_vs_flare_v2": round(sd_j / max(sd_f, 1e-8), 4) if sd_f > 0 else None,
            "pearson_vs_B_ema": round(float(np.corrcoef(cos_main[ok], b_ema[ok])[0, 1]), 5),
            "pearson_vs_ens4_mean": round(float(np.corrcoef(cos_main[ok], ens4_m[ok])[0, 1]), 5),
            "pearson_vs_flare_v2": round(float(np.corrcoef(cos_main[ok_fl], fl2[ok_fl])[0, 1]), 5) if ok_fl.sum() > 2 else None,
        }

    calibration = {
        "all_dev04_shortlist": _cal_stats(np.ones(len(base), dtype=bool)),
        "np_cho_shortlist": _cal_stats(is_cho_row),
    }
    standalone_mrr = compute_standalone_mrr(
        molecules,
        base,
        {
            "cos_jestr_graph": cos_main,
            "cos_jestr_graph_nostereo": cos_nostereo,
            "cos_B_ema": b_ema,
            "cos_ens4_mean": ens4_m,
            "cos_ens4_zscore_mean": ens4_z,
            "flare_v2_score_fe": fl2,
        },
    )

    # 4. Copy dev04_cube into worktree build/ and register channel jestr_graph
    print("[4/5] Building worktree dev04_cube copy and running official judge.py + 5-fold OOF...", flush=True)
    if cube_copy.exists():
        shutil.rmtree(cube_copy)
    shutil.copytree(src_cube, cube_copy, symlinks=False)
    for p in [cube_copy, *cube_copy.rglob("*")]:
        p.chmod(p.stat().st_mode | 0o200)
    DC.register_channel(cube_copy, "jestr_graph", chan_path, source=str(args.ckpt))
    DC.verify_cube(cube_copy)

    _, molecules_c, base_c, channels_c = DC.load_cube(cube_copy)
    frozen_t1a = pd.read_parquet(cube_copy / "baselines" / "wave_d_s4_t1a_per_mol.parquet")
    base_spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_copy)

    # Compute exact wave_d_s4_t1a_v2_t1c per-molecule baseline on this cube
    pm_t1a_v2_t1c_base = J.score_arrangement_on_cube(
        molecules_c, base_c, channels_c, base_spec, tier="dev04", modes=J.LIB_MODES,
        hook=apply_t1a_v2_t1c, cube_dir=cube_copy,
    )

    # (A) Official judge.py cube --tier dev04 --out-json records vs wave_d_s4_t1a
    spec_zblend = {
        **base_spec,
        "name": "w9c_jestr_zscore_blend",
        "ranker_combine": "zscore_mean",
        "ranker_cols": list(base_spec["ranker_cols"]) + [["jestr_graph", "cos_jestr_graph"]],
    }
    spec_zblend_ns = {
        **base_spec,
        "name": "w9c_jestr_zscore_blend_nostereo",
        "ranker_combine": "zscore_mean",
        "ranker_cols": list(base_spec["ranker_cols"]) + [["jestr_graph", "cos_jestr_graph_nostereo"]],
    }
    spec_zblend_path = out_dir / "spec_zblend.json"
    spec_zblend_ns_path = out_dir / "spec_zblend_nostereo.json"
    spec_zblend_path.write_text(json.dumps(spec_zblend, indent=2) + "\n", encoding="utf-8")
    spec_zblend_ns_path.write_text(json.dumps(spec_zblend_ns, indent=2) + "\n", encoding="utf-8")

    judge_zblend_json = out_dir / "judge_dev04_zblend.json"
    judge_zblend_ns_json = out_dir / "judge_dev04_zblend_nostereo.json"
    for sp_path, out_j in (
        (spec_zblend_path, judge_zblend_json),
        (spec_zblend_ns_path, judge_zblend_ns_json),
    ):
        cmd = [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "cube",
            "--cube", str(cube_copy),
            "--tier", "dev04",
            "--baseline", "wave_d_s4_t1a",
            "--spec", str(sp_path),
            "--track", "track3",
            "--boot", str(int(args.boot)),
            "--out-json", str(out_j),
        ]
        subprocess.check_call(cmd)

    # In-process paired 10k-rep bootstrap tables vs wave_d_s4_t1a AND vs wave_d_s4_t1a_v2_t1c
    print(f"[5/5] Running 5-fold OOF & {args.boot}-rep paired bootstraps vs t1a and t1a_v2_t1c...", flush=True)
    pm_zblend_t1a = J.score_arrangement_on_cube(molecules_c, base_c, channels_c, spec_zblend, tier="dev04", modes=J.LIB_MODES, cube_dir=cube_copy)
    pm_zblend_ns_t1a = J.score_arrangement_on_cube(molecules_c, base_c, channels_c, spec_zblend_ns, tier="dev04", modes=J.LIB_MODES, cube_dir=cube_copy)
    pm_zblend_v2t1c = J.score_arrangement_on_cube(molecules_c, base_c, channels_c, spec_zblend, tier="dev04", modes=J.LIB_MODES, hook=apply_t1a_v2_t1c, cube_dir=cube_copy)
    pm_zblend_ns_v2t1c = J.score_arrangement_on_cube(molecules_c, base_c, channels_c, spec_zblend_ns, tier="dev04", modes=J.LIB_MODES, hook=apply_t1a_v2_t1c, cube_dir=cube_copy)

    z_main = per_molecule_zscore(cos_main, base_c["molecule_id"].astype(str).to_numpy(), short_m)
    pm_oof_t1a, oof_meta_t1a = run_oof_added_channel_eval(
        molecules_c, base_c, channels_c, base_spec, z_main, cube_copy, base_hook=None
    )
    pm_oof_v2t1c, oof_meta_v2t1c = run_oof_added_channel_eval(
        molecules_c, base_c, channels_c, base_spec, z_main, cube_copy, base_hook=apply_t1a_v2_t1c
    )

    rep_zblend_t1a = J.compare_per_molecule(molecules_c, frozen_t1a, pm_zblend_t1a, n_boot=int(args.boot))
    rep_zblend_ns_t1a = J.compare_per_molecule(molecules_c, frozen_t1a, pm_zblend_ns_t1a, n_boot=int(args.boot))
    rep_oof_t1a = J.compare_per_molecule(molecules_c, frozen_t1a, pm_oof_t1a, n_boot=int(args.boot))

    rep_zblend_v2t1c = J.compare_per_molecule(molecules_c, pm_t1a_v2_t1c_base, pm_zblend_v2t1c, n_boot=int(args.boot))
    rep_zblend_ns_v2t1c = J.compare_per_molecule(molecules_c, pm_t1a_v2_t1c_base, pm_zblend_ns_v2t1c, n_boot=int(args.boot))
    rep_oof_v2t1c = J.compare_per_molecule(molecules_c, pm_t1a_v2_t1c_base, pm_oof_v2t1c, n_boot=int(args.boot))

    def _pack_rep(rep: dict[str, Any]) -> dict[str, Any]:
        return {
            "verdict": J.decide_verdict(rep, tier="dev04"),
            "slices": {m: {sl: rep[m][sl] for sl in SLICES_REPORT} for m in J.LIB_MODES},
        }

    per_cell_t1a = {
        "zblend_nolib": {"enveda_0_4": round(float(rep_zblend_t1a["nolib"]["enveda_0_4"]["diff"]), 5), "np_cho": round(float(rep_zblend_t1a["nolib"]["np_cho"]["diff"]), 5)},
        "zblend_noref": {"enveda_0_4": round(float(rep_zblend_t1a["noref"]["enveda_0_4"]["diff"]), 5), "np_cho": round(float(rep_zblend_t1a["noref"]["np_cho"]["diff"]), 5)},
        "oof_nolib": {"enveda_0_4": round(float(rep_oof_t1a["nolib"]["enveda_0_4"]["diff"]), 5), "np_cho": round(float(rep_oof_t1a["nolib"]["np_cho"]["diff"]), 5)},
        "oof_noref": {"enveda_0_4": round(float(rep_oof_t1a["noref"]["enveda_0_4"]["diff"]), 5), "np_cho": round(float(rep_oof_t1a["noref"]["np_cho"]["diff"]), 5)},
    }
    per_cell_v2t1c = {
        "zblend_nolib": {"enveda_0_4": round(float(rep_zblend_v2t1c["nolib"]["enveda_0_4"]["diff"]), 5), "np_cho": round(float(rep_zblend_v2t1c["nolib"]["np_cho"]["diff"]), 5)},
        "zblend_noref": {"enveda_0_4": round(float(rep_zblend_v2t1c["noref"]["enveda_0_4"]["diff"]), 5), "np_cho": round(float(rep_zblend_v2t1c["noref"]["np_cho"]["diff"]), 5)},
        "oof_nolib": {"enveda_0_4": round(float(rep_oof_v2t1c["nolib"]["enveda_0_4"]["diff"]), 5), "np_cho": round(float(rep_oof_v2t1c["nolib"]["np_cho"]["diff"]), 5)},
        "oof_noref": {"enveda_0_4": round(float(rep_oof_v2t1c["noref"]["enveda_0_4"]["diff"]), 5), "np_cho": round(float(rep_oof_v2t1c["noref"]["np_cho"]["diff"]), 5)},
    }

    primary_env = float(rep_zblend_v2t1c["noref"]["enveda_0_4"]["diff"])
    primary_cho = float(rep_zblend_v2t1c["noref"]["np_cho"]["diff"])
    pilot_keep = bool(primary_env >= 0.0030 and primary_cho >= 0.0100 and oof_meta_v2t1c["any_positive_w"])

    summary = {
        "schema_version": "w9c_jestr_dev04_eval/v3",
        "evaluated_utc": _utc_now(),
        "elapsed_s": round(time.time() - t0, 2),
        "ckpt": str(args.ckpt),
        "ckpt_extra": ckpt_extra,
        "casmi_files_read": 0,
        "boot_reps": int(args.boot),
        "official_judge_records": {
            "zblend_primary": str(judge_zblend_json),
            "zblend_nostereo": str(judge_zblend_ns_json),
        },
        "calibration": calibration,
        "standalone_mrr25": standalone_mrr,
        "vs_wave_d_s4_t1a": {
            "zscore_blend_with_ens4": _pack_rep(rep_zblend_t1a),
            "zscore_blend_nostereo": _pack_rep(rep_zblend_ns_t1a),
            "oof_added_channel": {"oof_meta": oof_meta_t1a, **_pack_rep(rep_oof_t1a)},
            "per_cell_deltas": per_cell_t1a,
        },
        "vs_wave_d_s4_t1a_v2_t1c": {
            "zscore_blend_with_ens4": _pack_rep(rep_zblend_v2t1c),
            "zscore_blend_nostereo": _pack_rep(rep_zblend_ns_v2t1c),
            "oof_added_channel": {"oof_meta": oof_meta_v2t1c, **_pack_rep(rep_oof_v2t1c)},
            "per_cell_deltas": per_cell_v2t1c,
        },
        "pilot_gate": {
            "primary_v2t1c_zblend_noref_enveda_0_4": round(primary_env, 5),
            "primary_v2t1c_zblend_noref_np_cho": round(primary_cho, 5),
            "oof_v2t1c_mean_w": oof_meta_v2t1c["mean_oof_w"],
            "oof_t1a_mean_w": oof_meta_t1a["mean_oof_w"],
            "thresholds": {"enveda_0_4": 0.0030, "np_cho": 0.0100, "oof_w_gt_0": True},
            "decision": "KEEP_FOR_SCALEUP" if pilot_keep else "DROP",
        },
    }
    out_json = out_dir / "dev04_eval_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary["pilot_gate"], indent=2), flush=True)
    print(f"Full report written to {out_json}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate W9-C JESTR 2D Graphormer tower on dev04_cube.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--ranker-ckpt", type=Path, default=DEFAULT_RANKER_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--recompute-scores", action="store_true")
    args = ap.parse_args(argv)
    evaluate_pilot(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
