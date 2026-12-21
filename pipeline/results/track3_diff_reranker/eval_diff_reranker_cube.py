"""Evaluate a trained `DiffRerankerNet` checkpoint on `dev04_cube` (`np_0_4` / `DEV_DATASETS`)
with strict 5-fold OOF `w >= 0` stacking, exact 0.0% spectral-to-prior variance lock,
online/offline feature-distribution parity audit, and `judge.py cube --tier dev04 --hook`.

Hard invariants:
  - STRICT CASMI LOCK: `DEV_DATASETS` only (NEVER CASMI 2022 or CASMI 2017).
  - Strict 5-fold OOF CV on `np_0_4` ONLY (never fits on GNPS).
  - Gate 5: `weight >= 0` on `diff_delta` residual evidence.
  - Exact 0.0% spectral-to-prior variance shrinkage via global scalar variance lock
    (ZERO per-query z-scoring, frozen `combiner_v2`, frozen priors, frozen `lib_t1a`).
  - Simulates missing GLACIER v2 pos/neg Top-25 spectra strictly into this worktree's
    `build/glacier_v2_cache/` (never touches `/home/dean/mass-spec/build/`).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import judge as J  # noqa: E402
from pipeline.formula_rank.stage import sha256 as file_sha256  # noqa: E402
from pipeline.isomer_rank import combiner as base_combiner  # noqa: E402
from pipeline.isomer_rank import diff_reranker as DR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import scorers  # noqa: E402
from pipeline.isomer_rank import simulated as SIM  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT  # noqa: E402
from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer  # noqa: E402

CKPT_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"
CACHE_ROOT = OUT / "glacier_v2_cache"
DEFAULT_OUT = OUT / "track3_diff_reranker" / "eval_dev04"
DEFAULT_OOF_PATH = DEFAULT_OUT / "oof_scores.parquet"
RESULTS_DIR = ROOT / "pipeline" / "results" / "track3_diff_reranker"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sim_worker(args: tuple) -> list[tuple[tuple[str, float, str], tuple]]:
    ckpt_path, mol_jobs, batch_size = args
    mp_worker_initializer()
    from pipeline.glacier.timstof import load_checkpoint as load_glacier
    model = load_glacier(ckpt_path, threads=1, device="cpu")
    return SIM._simulate_multi_buckets(
        model, mol_jobs, device="cpu", batch_size=batch_size, log=None, is_timstof=True,
    )


def _load_store_subset(dirs: list[Path], wanted_smis: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import pyarrow.compute as pc

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not dirs or not wanted_smis:
        return out
    w_arr = pa.array(sorted(wanted_smis), type=pa.string())
    for d in dirs:
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.parquet")):
            if len(out) >= len(wanted_smis):
                return out
            tbl = pq.read_table(f, columns=["smiles", "mz", "intensity", "error"])
            sub = tbl.filter(pc.is_in(tbl["smiles"], value_set=w_arr))
            if sub.num_rows == 0:
                continue
            for s, e, m, it in zip(
                sub["smiles"].to_pylist(),
                sub["error"].to_pylist(),
                sub["mz"].to_pylist(),
                sub["intensity"].to_pylist(),
            ):
                if (not e) and s not in out and m and it:
                    out[str(s)] = (np.asarray(m, dtype=np.float32), np.asarray(it, dtype=np.float32))
    return out


def _simulate_missing(
    ckpt_path: Path,
    ckpt_sha: str,
    mol_jobs: list[tuple[str, list[tuple[str, float, str]]]],
    save_dir_fn,
    *,
    processes: int = 4,
    batch_size: int = 32,
    label: str = "pos",
) -> dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    if not mol_jobs:
        return {}
    t0 = time.time()
    ordered = sorted(mol_jobs, key=lambda x: (len(x[0]), x[0]))
    n_chunks = max(1, min(len(ordered), processes * 4))
    shards = [ordered[r::n_chunks] for r in range(n_chunks)]
    wargs = [(str(ckpt_path), sh, int(batch_size)) for sh in shards if sh]
    if processes <= 1 or len(wargs) == 1:
        parts = [_sim_worker(a) for a in wargs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes) as pool:
            parts = list(pool.imap_unordered(_sim_worker, wargs, chunksize=1))

    out_by: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    rows_by: dict[tuple[str, float, str], list[tuple]] = {}
    for part in parts:
        for setting, row in part:
            smi, _gs, mz, it, _merged, _err = row
            if mz is not None and len(mz) > 0:
                out_by.setdefault(setting, {})[smi] = (mz, it)
            rows_by.setdefault(setting, []).append(row)
    for (adduct, ev, inst), rows in sorted(rows_by.items()):
        cdir = save_dir_fn(adduct, ev, inst)
        SIM.append_to_store(cdir, rows, glacier_sha256=ckpt_sha, adduct=adduct, energy=ev, instrument=inst)
    log(f"Simulated {label}: {len(mol_jobs):,} unique SMILES in {time.time() - t0:.1f}s")
    return out_by


def _extract_wave_d_s4_components(
    mols_df: pd.DataFrame,
    base_df: pd.DataFrame,
    chans: dict[str, pd.DataFrame],
    datasets: tuple[str, ...] = DC.NP_DATASETS,
) -> dict[str, np.ndarray]:
    """Reproduce exact frozen `wave_d_s4_t1a` `base_sp` and `tot_base` on `datasets`."""
    spec = J.preset_arrangement("wave_d_s4_t1a")
    w_ship = base_combiner.resolve(spec["weight_set"])
    a_w, b_w, c_w = float(w_ship["a"]), float(w_ship["b"]), float(w_ship["c"])
    f_w = float(w_ship["f"])
    l_w = max(0.0, float(w_ship["l"]))
    an_w = float(w_ship["an"])
    cv2_cfg, _ = scv2.load_config(Path(spec["combiner_json"]))

    rk_parts = [J._resolve_col(chans, base_df, ref) for ref in spec["ranker_cols"]]
    gl_full = J._resolve_col(chans, base_df, spec["glacier_col"])
    f1_full = J._resolve_col(chans, base_df, spec["flare_v1_col"])
    f2_full = J._resolve_col(chans, base_df, spec["flare_v2_col"])
    ic_full = J._resolve_col(chans, base_df, spec["iceberg_col"])

    mol_meta_by_id = mols_df.set_index(mols_df["molecule_id"].astype(str))
    ds_col = base_df["dataset"].astype(str).to_numpy()
    base_sp_all = np.full(len(base_df), np.nan, dtype=np.float64)
    tot_base_all = np.full(len(base_df), np.nan, dtype=np.float64)

    for ds in datasets:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base_df.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp_m = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp_m).to_numpy(np.int64)
        n_mol = len(mols)
        short = np.flatnonzero(sub["in_shortlist"].to_numpy(dtype=bool))

        prior = np.nan_to_num(sub["prior"].to_numpy(np.float64), nan=0.0)
        fllr = np.nan_to_num(sub["formula_llr_fix3"].to_numpy(np.float64), nan=0.0)
        frag = np.nan_to_num(sub["raw_frag_v2"].to_numpy(np.float64), nan=0.0)
        loss = np.nan_to_num(sub["raw_loss_v2"].to_numpy(np.float64), nan=0.0)
        ana = np.nan_to_num(sub["raw_ana"].to_numpy(np.float64), nan=0.0)
        rk = scorers.combine_checkpoint_cosines([p[ds_idx] for p in rk_parts], mol_arr, mode="zscore_mean")
        gl = gl_full[ds_idx]
        f1 = f1_full[ds_idx]
        f2 = f2_full[ds_idx]
        ic = ic_full[ds_idx]
        regimes = [str(mol_meta_by_id.at[m, "regime"]) for m in mols]
        fla = f_w * frag + l_w * loss + an_w * ana
        base_anchor = b_w * np.nan_to_num(rk[short], nan=0.0) + np.where(np.isfinite(gl[short]), c_w * gl[short], 0.0)
        chan_dict = {
            "ranker": rk[short],
            "glacier": gl[short],
            "flare_v1": f1[short],
            "flare_v2": f2[short],
            "iceberg": ic[short],
        }
        new_sp, _ = scv2.apply_combiner(cv2_cfg, mol_arr, short, n_mol, chan_dict, base_anchor, regimes)
        tot_base = prior + a_w * fllr + b_w * np.nan_to_num(rk, nan=0.0)
        tot_base[short] = prior[short] + a_w * fllr[short] + fla[short] + new_sp
        sp_ds = b_w * np.nan_to_num(rk, nan=0.0)
        sp_ds[short] = new_sp
        base_sp_all[ds_idx] = sp_ds
        tot_base_all[ds_idx] = tot_base

    return {"base_sp_all": base_sp_all, "tot_base_all": tot_base_all}


def _compute_mrr25_subset(
    scores: np.ndarray,
    mol_arr: np.ndarray,
    frank: np.ndarray,
    is_ans: np.ndarray,
    n_mol: int,
    mol_mask: np.ndarray | None = None,
) -> float:
    perm, _ = rank_score.order(mol_arr, np.nan_to_num(scores, nan=-1e9), frank, None, rank_score.CUTOFF)
    pm = mol_arr[perm]
    starts = np.searchsorted(pm, np.arange(n_mol))
    ends = np.r_[starts[1:], len(perm)]
    rr = np.zeros(n_mol, dtype=np.float64)
    for mi in range(n_mol):
        if mol_mask is not None and not mol_mask[mi]:
            continue
        a, b = int(starts[mi]), int(ends[mi])
        for k_idx, r in enumerate(perm[a : min(b, a + 25)]):
            if is_ans[r]:
                rr[mi] = 1.0 / float(k_idx + 1)
                break
    if mol_mask is None:
        return float(np.mean(rr)) if n_mol > 0 else 0.0
    cnt = int(np.sum(mol_mask))
    return float(np.sum(rr[mol_mask]) / cnt) if cnt > 0 else 0.0


def _apply_variance_locked_stack(
    base_sp: np.ndarray,
    diff_delta: np.ndarray,
    weight: float,
    mol_arr: np.ndarray,
    n_mol: int,
    train_mol_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Combine `base_sp + weight * diff_delta` with Gate 5 (`weight >= 0`) and exact 0.0%
    spectral-to-prior variance shrinkage via global scalar variance lock on `train_mol_mask`."""
    wf = float(weight)
    if wf < 0.0:
        raise ValueError(f"Gate 5 violation: weight={wf} < 0")
    train_rows = train_mol_mask[mol_arr]
    target_std = scv2.mean_within_mol_std(base_sp, mol_arr, n_mol, valid_mol_mask=train_mol_mask)
    target_mean = float(np.mean(base_sp[train_rows]))
    d_clean = np.nan_to_num(diff_delta, nan=0.0)
    ds_std = scv2.mean_within_mol_std(d_clean, mol_arr, n_mol, valid_mol_mask=train_mol_mask)

    comb = base_sp.copy()
    if wf > 0.0 and np.isfinite(ds_std) and ds_std > 1e-12:
        comb = comb + wf * (target_std / ds_std) * d_clean

    comb_std = scv2.mean_within_mol_std(comb, mol_arr, n_mol, valid_mol_mask=train_mol_mask)
    scale = float(target_std / comb_std) if (np.isfinite(comb_std) and comb_std > 1e-12) else 1.0
    out = comb * scale
    out = out + (target_mean - float(np.mean(out[train_rows])))
    out_std = scv2.mean_within_mol_std(out, mol_arr, n_mol, valid_mol_mask=train_mol_mask)
    shrk_pct = float((1.0 - out_std / target_std) * 100.0) if target_std > 1e-12 else 0.0
    return out, {"weight": wf, "scale": scale, "train_shrinkage_pct": shrk_pct, "target_std": float(target_std)}


def _compare_feature_parity(
    dev_pf_list: list[np.ndarray],
    dev_pm_list: list[np.ndarray],
    dev_cf_list: list[np.ndarray],
    dev_cm_list: list[np.ndarray],
    train_audit_path: Path | None,
) -> dict[str, Any]:
    """Compare dev04 feature mean/std against `train_pack.npz` stats in `leakage_audit.json`."""
    p_vals = [[] for _ in range(DR.PEAK_FEAT_DIM)]
    c_vals = [[] for _ in range(DR.CAND_FEAT_DIM)]
    for pf, pm, cf, cm in zip(dev_pf_list, dev_pm_list, dev_cf_list, dev_cm_list):
        vc = cm[:, None] & pm[None, :]
        for j in range(DR.PEAK_FEAT_DIM):
            p_vals[j].append(pf[..., j][vc])
        for j in range(DR.CAND_FEAT_DIM):
            c_vals[j].append(cf[..., j][cm])

    dev_stats = {"peak_feats": {}, "cand_feats": {}}
    for j, name in enumerate(DR.PEAK_FEAT_NAMES):
        arr = np.concatenate(p_vals[j]) if p_vals[j] else np.zeros(0)
        dev_stats["peak_feats"][name] = {
            "mean": round(float(np.mean(arr)), 5) if arr.size else 0.0,
            "std": round(float(np.std(arr)), 5) if arr.size else 0.0,
        }
    for j, name in enumerate(DR.CAND_FEAT_NAMES):
        arr = np.concatenate(c_vals[j]) if c_vals[j] else np.zeros(0)
        dev_stats["cand_feats"][name] = {
            "mean": round(float(np.mean(arr)), 5) if arr.size else 0.0,
            "std": round(float(np.std(arr)), 5) if arr.size else 0.0,
        }

    report: dict[str, Any] = {"dev04_stats": dev_stats, "max_abs_mean_z_shift": None, "shifts": {}}
    if train_audit_path is not None and train_audit_path.is_file():
        audit = json.loads(train_audit_path.read_text())
        tr_stats = audit.get("train_feature_stats", {})
        max_z = 0.0
        for grp in ("peak_feats", "cand_feats"):
            report["shifts"][grp] = {}
            for name, dv in dev_stats[grp].items():
                tv = tr_stats.get(grp, {}).get(name)
                if tv:
                    denom = max(float(tv["std"]), 1e-3)
                    z = abs(float(dv["mean"]) - float(tv["mean"])) / denom
                    max_z = max(max_z, z)
                    report["shifts"][grp][name] = {
                        "train_mean": tv["mean"],
                        "train_std": tv["std"],
                        "dev_mean": dv["mean"],
                        "dev_std": dv["std"],
                        "mean_z_shift": round(z, 3),
                    }
        report["max_abs_mean_z_shift"] = round(max_z, 3)
    return report


def score_and_eval_dev04(
    ckpt_path: Path,
    *,
    out_dir: Path,
    datasets: tuple[str, ...] = DC.NP_DATASETS,
    top_k: int = 25,
    processes: int = 4,
    max_mols: int | None = None,
    run_judge: bool = False,
    train_audit_path: Path | None = RESULTS_DIR / "leakage_audit.json",
) -> dict[str, Any]:
    DC.assert_no_casmi(datasets)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, _ckpt_meta = DR.load_checkpoint(ckpt_path, device="cpu", strict=True)
    max_peaks = int(model.config.max_peaks)

    manifest, mols_df, base_df, chans = DC.load_cube(
        channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    comps = _extract_wave_d_s4_components(mols_df, base_df, chans, datasets=datasets)
    g2_col = chans["glacier_v2"]["g2_hybrid"].to_numpy(np.float64)

    # Filter to dev04 molecules in datasets
    mols_dev04 = mols_df[mols_df["is_dev04"].astype(bool) & mols_df["dataset"].isin(datasets)].copy()
    if max_mols is not None and max_mols > 0:
        mols_dev04 = mols_dev04.head(int(max_mols))
    keep_mids = set(mols_dev04["molecule_id"].astype(str).tolist())
    log(f"Evaluating {len(keep_mids):,} dev04 molecules across {datasets} with {ckpt_path.name}...")

    # Load query spectra from evaluation_runs/<ds>/up_to_3_spectra/spectra/spectra.parquet (NEVER CASMI!)
    qspecs_by_ds: dict[str, dict[str, list[dict]]] = {}
    for ds in datasets:
        DC.assert_no_casmi([ds])
        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        sdf = pd.read_parquet(
            sp_path,
            columns=[
                "molecule_id",
                "ms2_mzs",
                "ms2_normalized_intensities",
                "adduct",
                "ionization_mode",
                "precursor_mz",
                "collision_energy_ev",
            ],
        )
        ds_map: dict[str, list[dict]] = {}
        for row in sdf.itertuples(index=False):
            mid_s = str(row.molecule_id)
            if mid_s not in keep_mids:
                continue
            ds_map.setdefault(mid_s, []).append(
                {
                    "mz": row.ms2_mzs,
                    "intensity": row.ms2_normalized_intensities,
                    "adduct": str(row.adduct),
                    "ionization_mode": str(row.ionization_mode),
                    "precursor_mz": float(row.precursor_mz),
                    "collision_energy_ev": row.collision_energy_ev,
                }
            )
        qspecs_by_ds[ds] = ds_map

    base_sub = base_df[
        base_df["dataset"].isin(datasets) & base_df["molecule_id"].astype(str).isin(keep_mids)
    ].copy()
    base_sub["base_row"] = base_sub.index.to_numpy(np.int64)
    base_sub["tot_base"] = comps["tot_base_all"][base_sub["base_row"].to_numpy()]
    base_sub["base_sp"] = comps["base_sp_all"][base_sub["base_row"].to_numpy()]
    base_sub["g2_hybrid"] = g2_col[base_sub["base_row"].to_numpy()]

    pos_needed: set[str] = set()
    neg_needed: set[str] = set()
    mol_groups: list[dict[str, Any]] = []
    for (ds, mid), g in base_sub.groupby(["dataset", "molecule_id"], sort=False):
        qlist = qspecs_by_ds[str(ds)].get(str(mid), [])
        if not qlist:
            continue
        top = g.sort_values("tot_base", ascending=False).head(top_k)
        smis = top["smiles"].astype(str).tolist()
        has_p = any(str(q.get("ionization_mode", "")).lower().startswith("pos") for q in qlist)
        has_n = any(str(q.get("ionization_mode", "")).lower().startswith("neg") for q in qlist)
        if has_p:
            pos_needed.update(smis)
        if has_n:
            neg_needed.update(smis)
        mol_groups.append(
            {
                "dataset": str(ds),
                "molecule_id": str(mid),
                "qlist": qlist,
                "smis": smis,
                "base_row": top["base_row"].to_numpy(np.int64),
                "is_answer": top["is_answer"].to_numpy(bool),
                "formula_rank": top["formula_rank"].to_numpy(np.int64),
                "tot_base": top["tot_base"].to_numpy(np.float64),
                "base_sp": top["base_sp"].to_numpy(np.float64),
                "g2_hybrid": top["g2_hybrid"].to_numpy(np.float64),
            }
        )

    pos_dirs = [d for d in (CACHE_ROOT / "pos/timsTOF/e35", GLACIER_V2_POS_STORE / "timsTOF/e35") if d.is_dir()]
    pos_map = _load_store_subset(pos_dirs, pos_needed)
    pos_miss = sorted(pos_needed - set(pos_map.keys()))
    if pos_miss:
        res_p = _simulate_missing(
            CKPT_POS,
            file_sha256(CKPT_POS),
            [(s, [("[M+H]+", 35.0, "timsTOF")]) for s in pos_miss],
            lambda ad, ev, inst: CACHE_ROOT / "pos" / inst / f"e{int(round(ev))}",
            processes=processes,
            label="pos_35eV",
        )
        pos_map.update(res_p.get(("[M+H]+", 35.0, "timsTOF"), {}))

    neg_dirs = [
        d for d in (CACHE_ROOT / "neg/MH_neg/timsTOF/e35", GLACIER_V2_NEG_STORE / "MH_neg/timsTOF/e35") if d.is_dir()
    ]
    neg_map = _load_store_subset(neg_dirs, neg_needed)
    neg_miss = sorted(neg_needed - set(neg_map.keys()))
    if neg_miss:
        res_n = _simulate_missing(
            CKPT_NEG,
            file_sha256(CKPT_NEG),
            [(s, [("[M-H]-", 35.0, "timsTOF")]) for s in neg_miss],
            lambda ad, ev, inst: CACHE_ROOT / "neg" / scorers._adduct_tag(ad) / inst / f"e{int(round(ev))}",
            processes=processes,
            label="neg_35eV",
        )
        neg_map.update(res_n.get(("[M-H]-", 35.0, "timsTOF"), {}))

    # Score Top-K candidates & collect feature stats for parity audit
    rows_records: list[dict[str, Any]] = []
    dev_pf_list, dev_pm_list, dev_cf_list, dev_cm_list = [], [], [], []
    with torch.no_grad():
        for mg in mol_groups:
            pos_qs = [q for q in mg["qlist"] if str(q.get("ionization_mode", "")).lower().startswith("pos")]
            neg_qs = [q for q in mg["qlist"] if str(q.get("ionization_mode", "")).lower().startswith("neg")]

            def _best_q(qs: list[dict]) -> tuple[np.ndarray, np.ndarray, float] | None:
                if not qs:
                    return None
                q = max(qs, key=lambda x: len(x.get("mz", ())))
                ce = q.get("collision_energy_ev", 35.0)
                if isinstance(ce, (list, tuple, np.ndarray)) and len(ce) > 0:
                    ce_v = float(np.mean(ce))
                elif ce is not None and np.isfinite(float(ce)):
                    ce_v = float(ce)
                else:
                    ce_v = 35.0
                return (np.asarray(q["mz"], dtype=np.float64), np.asarray(q["intensity"], dtype=np.float64), ce_v)

            qp_t = _best_q(pos_qs)
            qn_t = _best_q(neg_qs)
            if qp_t is None and qn_t is None:
                continue
            qp = (qp_t[0], qp_t[1]) if qp_t is not None else None
            qn = (qn_t[0], qn_t[1]) if qn_t is not None else None
            ce_p = qp_t[2] if qp_t is not None else 35.0
            ce_n = qn_t[2] if qn_t is not None else 35.0
            prec = float(mg["qlist"][0].get("precursor_mz", 300.0))
            cp = [pos_map.get(s) for s in mg["smis"]]
            cn = [neg_map.get(s) for s in mg["smis"]]
            tens = DR.extract_diff_peak_tensors(
                qp, qn, cp, cn, prec, ce_pos=ce_p, ce_neg=ce_n, max_peaks=max_peaks, max_cands=len(mg["smis"])
            )
            dev_pf_list.append(tens["peak_feats"])
            dev_pm_list.append(tens["peak_mask"])
            dev_cf_list.append(tens["cand_feats"])
            dev_cm_list.append(tens["cand_mask"])
            out = model(
                torch.from_numpy(tens["peak_feats"]).unsqueeze(0),
                torch.from_numpy(tens["cand_feats"]).unsqueeze(0),
                torch.from_numpy(tens["cand_mask"]).unsqueeze(0),
                torch.from_numpy(tens["peak_mask"]).unsqueeze(0),
                torch.from_numpy(tens["base_sp"]).unsqueeze(0),
            )
            d_np = out["delta"][0].numpy()
            for idx_k in range(len(mg["smis"])):
                rows_records.append(
                    {
                        "dataset": mg["dataset"],
                        "molecule_id": mg["molecule_id"],
                        "base_row": int(mg["base_row"][idx_k]),
                        "is_answer": bool(mg["is_answer"][idx_k]),
                        "formula_rank": int(mg["formula_rank"][idx_k]),
                        "tot_base": float(mg["tot_base"][idx_k]),
                        "base_sp": float(mg["base_sp"][idx_k]),
                        "non_sp": float(mg["tot_base"][idx_k] - mg["base_sp"][idx_k]),
                        "diff_delta": float(d_np[idx_k]),
                    }
                )

    feat_df = pd.DataFrame(rows_records)
    parity = _compare_feature_parity(dev_pf_list, dev_pm_list, dev_cf_list, dev_cm_list, train_audit_path)
    (out_dir / "feature_parity_report.json").write_text(json.dumps(parity, indent=2) + "\n")

    # Strict 5-fold OOF CV on np_0_4 ONLY (Gate 5: w >= 0, exact 0.0% variance lock)
    mols = sorted(feat_df["molecule_id"].astype(str).unique().tolist())
    mp_m = {m: i for i, m in enumerate(mols)}
    mol_arr = feat_df["molecule_id"].astype(str).map(mp_m).to_numpy(np.int64)
    n_mol = len(mols)
    mol_meta_idx = mols_df.set_index(mols_df["molecule_id"].astype(str))
    folds = np.array([str(mol_meta_idx.at[m, "fold"]) for m in mols], dtype=object)
    unique_folds = sorted(set(folds.tolist()))

    base_sp = feat_df["base_sp"].to_numpy(np.float64)
    non_sp = feat_df["non_sp"].to_numpy(np.float64)
    diff_delta = feat_df["diff_delta"].to_numpy(np.float64)
    frank = feat_df["formula_rank"].to_numpy(np.int64)
    is_ans = feat_df["is_answer"].to_numpy(bool)

    w_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 0.80]
    oof_tot = feat_df["tot_base"].to_numpy(np.float64).copy()
    fold_weights: dict[str, float] = {}
    fold_shrk: dict[str, float] = {}

    if len(unique_folds) >= 2:
        for fval in unique_folds:
            val_m = folds == fval
            tr_m = ~val_m
            best_w = 0.0
            best_mrr = -1.0
            best_info: dict[str, float] = {"train_shrinkage_pct": 0.0}
            for w in w_grid:
                sp_new, info = _apply_variance_locked_stack(base_sp, diff_delta, w, mol_arr, n_mol, tr_m)
                mrr = _compute_mrr25_subset(non_sp + sp_new, mol_arr, frank, is_ans, n_mol, tr_m)
                if mrr > best_mrr + 1e-9:
                    best_mrr = mrr
                    best_w = w
                    best_info = info
            sp_oof, _ = _apply_variance_locked_stack(base_sp, diff_delta, best_w, mol_arr, n_mol, tr_m)
            val_rows = val_m[mol_arr]
            oof_tot[val_rows] = non_sp[val_rows] + sp_oof[val_rows]
            fold_weights[str(fval)] = float(best_w)
            fold_shrk[str(fval)] = round(float(best_info["train_shrinkage_pct"]), 4)

    base_mrr_all = _compute_mrr25_subset(feat_df["tot_base"].to_numpy(np.float64), mol_arr, frank, is_ans, n_mol)
    oof_mrr_all = _compute_mrr25_subset(oof_tot, mol_arr, frank, is_ans, n_mol)

    oof_pq = out_dir / "oof_scores.parquet"
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame(
                {
                    "dataset": feat_df["dataset"].astype(str).to_numpy(),
                    "molecule_id": feat_df["molecule_id"].astype(str).to_numpy(),
                    "base_row": feat_df["base_row"].to_numpy(np.int64),
                    "diff_delta": diff_delta,
                    "new_tot": oof_tot,
                }
            ),
            preserve_index=False,
        ),
        oof_pq,
        compression="zstd",
    )

    summary: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "scored_molecules": n_mol,
        "nolib_top25_base_mrr": round(base_mrr_all, 5),
        "nolib_top25_oof_mrr": round(oof_mrr_all, 5),
        "nolib_top25_delta": round(oof_mrr_all - base_mrr_all, 5),
        "fold_weights": fold_weights,
        "fold_train_shrinkage_pct": fold_shrk,
        "max_abs_mean_z_shift_vs_train": parity["max_abs_mean_z_shift"],
        "oof_scores_parquet": str(oof_pq),
    }

    if run_judge:
        judge_out = RESULTS_DIR / "judge_cube_dev04.json"
        env = dict(os.environ)
        env["DIFF_RERANKER_OOF_PATH"] = str(oof_pq)
        cmd = [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "cube",
            "--tier",
            "dev04",
            "--baseline",
            "wave_d_s4_t1a",
            "--hook",
            "pipeline.results.track3_diff_reranker.eval_diff_reranker_cube:judge_hook",
            "--out-json",
            str(judge_out),
        ]
        subprocess.run(cmd, env=env, check=True)
        summary["judge_cube_dev04_json"] = str(judge_out)

    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(
        f"Eval done: n_mol={n_mol}, nolib_base={base_mrr_all:.4f}, nolib_oof={oof_mrr_all:.4f} "
        f"(d={oof_mrr_all - base_mrr_all:+.4f}), max_z_shift={parity['max_abs_mean_z_shift']}"
    )
    return summary


_HOOK_CACHE: dict[str, dict[tuple[str, str], float]] | None = None


def judge_hook(ds: str, ctx: dict[str, Any]):
    """`judge.py cube --hook` adapter applying strict 5-fold OOF `diff_reranker` scores
    to `np_0_4` Top-25 candidates while leaving `lib_sim`, `lib_cut`, and non-NP rows untouched."""
    global _HOOK_CACHE
    if _HOOK_CACHE is None:
        oof_path = Path(os.environ.get("DIFF_RERANKER_OOF_PATH", str(DEFAULT_OOF_PATH)))
        df = pq.read_table(oof_path).to_pandas()
        _, _, base_df, _ = DC.load_cube(channels=[])
        brows = df["base_row"].to_numpy(np.int64)
        keys = base_df["key"].astype(str).to_numpy()[brows]
        mids = base_df["molecule_id"].astype(str).to_numpy()[brows]
        dss = df["dataset"].astype(str).to_numpy()
        tots = df["new_tot"].to_numpy(np.float64)
        cache: dict[str, dict[tuple[str, str], float]] = {}
        for d, m, k, t in zip(dss, mids, keys, tots):
            cache.setdefault(d, {})[(m, k)] = float(t)
        _HOOK_CACHE = cache

    tot = ctx["tot"].copy()
    ds_map = _HOOK_CACHE.get(ds)
    if ds_map:
        sub = ctx["candidates"]
        m_col = sub["molecule_id"].astype(str).to_numpy()
        k_col = sub["key"].astype(str).to_numpy()
        for i, (m, k) in enumerate(zip(m_col, k_col)):
            v = ds_map.get((m, k))
            if v is not None:
                tot[i] = v
    return tot, ctx["lib_sim"], ctx["lib_cut"]


def main() -> None:
    configure_worker_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--max-mols", type=int, default=None)
    ap.add_argument("--run-judge", action="store_true")
    args = ap.parse_args()
    score_and_eval_dev04(
        args.ckpt,
        out_dir=args.out_dir,
        top_k=args.top_k,
        processes=args.processes,
        max_mols=args.max_mols,
        run_judge=args.run_judge,
    )


if __name__ == "__main__":
    main()
