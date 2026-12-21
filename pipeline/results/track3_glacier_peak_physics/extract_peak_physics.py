"""Simulate missing GLACIER v2 spectra for dev04 Top-K candidates on CPU (0 CU)
and extract all 42 peak-level spectral physics features.

STRICT CASMI LOCK: reads ONLY dev04 datasets (never CASMI 2022 or CASMI 2017).
Writes caches and feature tables strictly inside this worktree's `build/`.
Respects CPU budget (`<= 7` processes, `OMP_NUM_THREADS=1` via `threading_guard`).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula_rank.stage import sha256 as file_sha256
from pipeline.isomer_rank import glacier_peak_physics as GPP
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import simulated as SIM
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

CKPT_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"
CACHE_ROOT = OUT / "glacier_v2_cache"
FEAT_OUT_DIR = OUT / "track3_glacier_peak_physics"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _pos_store_dirs(ev: float) -> list[Path]:
    tag = f"e{int(round(ev))}"
    dirs = [CACHE_ROOT / "pos" / "timsTOF" / tag, GLACIER_V2_POS_STORE / "timsTOF" / tag]
    return [d for d in dirs if d.is_dir()]


def _neg_store_dirs(adduct: str, ev: float, inst: str = "timsTOF") -> list[Path]:
    ad_tag = scorers._adduct_tag(adduct)
    e_tag = f"e{int(round(ev))}"
    dirs = [CACHE_ROOT / "neg" / ad_tag / inst / e_tag, GLACIER_V2_NEG_STORE / ad_tag / inst / e_tag]
    return [d for d in dirs if d.is_dir()]


def _sim_worker(args: tuple) -> list[tuple[tuple[str, float, str], tuple]]:
    ckpt_path, mol_jobs, batch_size = args
    mp_worker_initializer()
    from pipeline.glacier.timstof import load_checkpoint
    model = load_checkpoint(ckpt_path, threads=1, device="cpu")
    return SIM._simulate_multi_buckets(
        model, mol_jobs, device="cpu", batch_size=batch_size, log=None, is_timstof=True,
    )


def _simulate_missing_parallel(
    ckpt_path: Path,
    ckpt_sha: str,
    mol_jobs: list[tuple[str, list[tuple[str, float, str]]]],
    save_dir_fn,
    *,
    processes: int = 7,
    batch_size: int = 32,
    label: str = "pos",
) -> dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Simulate missing `(smiles, [(adduct, ev, inst), ...])` jobs on CPU across `processes`
    single-threaded workers and persist shards to our worktree's `CACHE_ROOT`."""
    if not mol_jobs:
        return {}
    t0 = time.time()
    n_mols = len(mol_jobs)
    n_jobs = sum(len(s) for _, s in mol_jobs)
    _log(f"Simulating {label}: {n_mols:,} unique SMILES ({n_jobs:,} spectrum jobs) on {processes} CPU workers...")

    # Round-robin shard by SMILES length so workers finish together
    ordered = sorted(mol_jobs, key=lambda x: (len(x[0]), x[0]))
    n_chunks = max(1, min(n_mols, processes * 6))
    shards = [ordered[r::n_chunks] for r in range(n_chunks)]
    worker_args = [(str(ckpt_path), sh, int(batch_size)) for sh in shards if sh]

    out_by_setting: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    rows_by_setting: dict[tuple[str, float, str], list[tuple]] = {}

    if processes <= 1 or len(worker_args) == 1:
        all_parts = [_sim_worker(a) for a in worker_args]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes) as pool:
            all_parts = []
            done_chunks = 0
            for part in pool.imap_unordered(_sim_worker, worker_args, chunksize=1):
                all_parts.append(part)
                done_chunks += 1
                if done_chunks % max(1, len(worker_args) // 6) == 0 or done_chunks == len(worker_args):
                    dt = time.time() - t0
                    _log(f"  {label}: {done_chunks}/{len(worker_args)} shards done ({dt:.1f}s)")

    for part in all_parts:
        for setting, row in part:
            smi, _gs, mz, it, _merged, _err = row
            out_by_setting.setdefault(setting, {})[smi] = (mz, it)
            rows_by_setting.setdefault(setting, []).append(row)

    # Persist to worktree cache
    for (adduct, ev, inst), rows in sorted(rows_by_setting.items()):
        cdir = save_dir_fn(adduct, ev, inst)
        SIM.append_to_store(cdir, rows, glacier_sha256=ckpt_sha, adduct=adduct, energy=ev, instrument=inst)

    dt = time.time() - t0
    _log(f"Finished {label}: {n_mols:,} SMILES in {dt:.1f}s ({n_mols / max(dt, 1e-6):.1f} mol/s)")
    return out_by_setting


def _extract_worker(args: tuple) -> list[dict]:
    mp_worker_initializer()
    mol_tasks, pos_sub, neg_sub = args
    rows_out = []
    for ds, mid, qspecs, smis, fkeys, base_rows, ranks in mol_tasks:
        feats_k25 = GPP.extract_molecule_peak_physics(qspecs, smis, fkeys, pos_sub, neg_sub)
        # Also compute Top-10 IDF & Duel features (on top-10 candidates only; NaN for rank > 10)
        k10 = min(10, len(smis))
        feats_k10 = GPP.extract_molecule_peak_physics(qspecs, smis[:k10], fkeys[:k10], pos_sub, neg_sub)
        rec = {
            "dataset": ds,
            "molecule_id": mid,
            "base_row": base_rows,
            "rank_wds4_nolib": ranks,
            **feats_k25,
            "k10_idf_ent_invmean": np.concatenate([feats_k10["idf_ent_invmean"], np.full(len(smis) - k10, np.nan)]),
            "k10_duel_sf_net_margin": np.concatenate([feats_k10["duel_sf_net_margin"], np.full(len(smis) - k10, np.nan)]),
            "k10_duel_sf_win_rate": np.concatenate([feats_k10["duel_sf_win_rate"], np.full(len(smis) - k10, np.nan)]),
            "k10_ss_idf_ent_invmean": np.concatenate([feats_k10["ss_idf_ent_invmean"], np.full(len(smis) - k10, np.nan)]),
        }
        rows_out.append(rec)
    return rows_out


def main() -> None:
    configure_worker_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DC.NP_DATASETS))
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--processes", type=int, default=7)
    ap.add_argument("--out-name", default="np04_top25_features.parquet")
    args = ap.parse_args()

    DC.assert_no_casmi(args.datasets)
    FEAT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)

    _log(f"Loading dev04_cube for datasets={args.datasets}, top_k={args.top_k}...")
    manifest, mols_df, base_df, chans = DC.load_cube(
        channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    spec = J.preset_arrangement("wave_d_s4_t1a")
    _, ranked_tables = J._evaluate_arrangement_on_cube(
        mols_df, base_df, chans, spec,
        tier="dev04", modes=("nolib",), datasets=args.datasets, collect_ranked=True, keep=args.top_k,
    )

    # Map (dataset, molecule_id, key) -> base_df row index for exact alignment
    base_df_idx = base_df.reset_index(drop=True)
    g2_hyb_all = chans["glacier_v2"]["g2_hybrid"].to_numpy(np.float64)
    g2_cos_all = chans["glacier_v2"]["g2_cos"].to_numpy(np.float64)
    g2_ent_all = chans["glacier_v2"]["g2_ent"].to_numpy(np.float64)

    dev_mids = set(mols_df.loc[mols_df["is_dev04"].to_numpy(bool), "molecule_id"].astype(str))

    # Collect per-dataset routed query spectra and Top-K candidate lists
    ds_payloads = []
    pos_need: dict[float, set[str]] = {}
    neg_need: dict[tuple[str, float, str], set[str]] = {}

    for ds in args.datasets:
        rdf, _ = ranked_tables[(ds, "nolib")]
        rdf = rdf[rdf["molecule_id"].astype(str).isin(dev_mids)].copy()
        ds_mols = sorted(rdf["molecule_id"].astype(str).unique().tolist())

        # Exact row lookup in base_df
        sub_base = base_df_idx[base_df_idx["dataset"].astype(str) == ds]
        key_to_row = {
            (str(m), str(k)): int(idx)
            for idx, m, k in zip(sub_base.index.to_numpy(), sub_base["molecule_id"].astype(str), sub_base["key"].astype(str))
        }
        rdf["base_row"] = [key_to_row[(str(m), str(k))] for m, k in zip(rdf["molecule_id"], rdf["key"])]

        spec_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        null_pol = "35ev" if ds == "gnps_timstof_stress" else "merge204060"
        em = False if ds == "gnps_timstof_stress" else True
        q_map, q_counts = GPP.load_query_spectra_physics(
            spec_path, ds_mols,
            null_policy=null_pol, merge_mode="bpi", energy_match=em,
            neg_mode="adduct_energy", neg_instrument="timsTOF", neg_null_policy="35ev",
            ion_loss_mode="legacy",
        )
        _log(f"  {ds}: {len(ds_mols)} dev04 mols, {len(rdf):,} Top-{args.top_k} rows, spectra={q_counts['compared']}")

        mp_idx = {m: i for i, m in enumerate(ds_mols)}
        for mid, grp in rdf.groupby("molecule_id", sort=False):
            m_code = mp_idx[str(mid)]
            qspecs = q_map.get(m_code)
            if not qspecs:
                continue
            smis = grp["smiles"].astype(str).tolist()
            for qs in qspecs:
                if qs.family == "N":
                    key_base = (qs.neg_adduct or "[M-H]-", qs.neg_instrument or "timsTOF")
                    for ev, _ in qs.plan:
                        neg_need.setdefault((key_base[0], float(ev), key_base[1]), set()).update(smis)
                else:
                    for ev, _ in qs.plan:
                        pos_need.setdefault(float(ev), set()).update(smis)
        ds_payloads.append((ds, ds_mols, q_map, rdf))

    pos_sha = file_sha256(CKPT_POS)
    neg_sha = file_sha256(CKPT_NEG)

    # Load cached positive simulations & identify missing
    pos_sims: dict[float, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    pos_miss_by_smi: dict[str, list[tuple[str, float, str]]] = {}
    for ev, need in sorted(pos_need.items()):
        got = SIM.store_lookup(
            _pos_store_dirs(ev), need, glacier_sha256=pos_sha,
            adduct="[M+H]+", energy=ev, instrument="timsTOF",
        )
        pos_sims[ev] = got
        missing = need - set(got)
        _log(f"  pos e{int(ev)}: {len(got):,}/{len(need):,} cached, {len(missing):,} to simulate")
        for s in missing:
            pos_miss_by_smi.setdefault(s, []).append(("[M+H]+", float(ev), "timsTOF"))

    if pos_miss_by_smi:
        new_pos = _simulate_missing_parallel(
            CKPT_POS, pos_sha, list(pos_miss_by_smi.items()),
            save_dir_fn=lambda ad, ev, inst: CACHE_ROOT / "pos" / inst / f"e{int(round(ev))}",
            processes=args.processes, batch_size=32, label="GLACIER-v2-pos",
        )
        for (_ad, ev, _inst), d in new_pos.items():
            pos_sims.setdefault(float(ev), {}).update(d)

    # Load cached negative simulations & identify missing
    neg_sims: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    neg_miss_by_smi: dict[str, list[tuple[str, float, str]]] = {}
    for (ad, ev, inst), need in sorted(neg_need.items()):
        got = SIM.store_lookup(
            _neg_store_dirs(ad, ev, inst), need, glacier_sha256=neg_sha,
            adduct=ad, energy=ev, instrument=inst,
        )
        neg_sims[(ad, ev, inst)] = got
        missing = need - set(got)
        _log(f"  neg {ad} e{int(ev)}: {len(got):,}/{len(need):,} cached, {len(missing):,} to simulate")
        for s in missing:
            neg_miss_by_smi.setdefault(s, []).append((ad, float(ev), inst))

    if neg_miss_by_smi:
        new_neg = _simulate_missing_parallel(
            CKPT_NEG, neg_sha, list(neg_miss_by_smi.items()),
            save_dir_fn=lambda ad, ev, inst: CACHE_ROOT / "neg" / scorers._adduct_tag(ad) / inst / f"e{int(round(ev))}",
            processes=args.processes, batch_size=32, label="GLACIER-v2-neg",
        )
        for k, d in new_neg.items():
            neg_sims.setdefault(k, {}).update(d)

    # Extract peak-physics features across all molecules in parallel
    t_ext = time.time()
    all_mol_tasks = []
    for ds, ds_mols, q_map, rdf in ds_payloads:
        mp_idx = {m: i for i, m in enumerate(ds_mols)}
        for mid, grp in rdf.groupby("molecule_id", sort=False):
            m_code = mp_idx[str(mid)]
            qspecs = q_map.get(m_code)
            if not qspecs:
                continue
            grp_s = grp.sort_values("rank", kind="mergesort")
            smis = grp_s["smiles"].astype(str).tolist()
            fkeys = grp_s["formula_key"].to_numpy(np.uint64)
            brows = grp_s["base_row"].to_numpy(np.int64)
            ranks = grp_s["rank"].to_numpy(np.int32)
            all_mol_tasks.append((ds, str(mid), qspecs, smis, fkeys, brows, ranks))

    _log(f"Extracting 46 peak-physics features for {len(all_mol_tasks):,} molecules...")
    n_chunks = max(1, min(len(all_mol_tasks), args.processes * 4))
    task_chunks = [all_mol_tasks[r::n_chunks] for r in range(n_chunks)]
    worker_payloads = []
    for ch in task_chunks:
        smis_c = {s for t in ch for s in t[3]}
        pos_sub = {ev: {s: d[s] for s in smis_c if s in d} for ev, d in pos_sims.items()}
        neg_sub = {k: {s: d[s] for s in smis_c if s in d} for k, d in neg_sims.items()}
        worker_payloads.append((ch, pos_sub, neg_sub))

    if args.processes <= 1 or len(worker_payloads) == 1:
        extracted_lists = [_extract_worker(p) for p in worker_payloads]
    else:
        with mp.get_context("spawn").Pool(args.processes) as pool:
            extracted_lists = list(pool.map(_extract_worker, worker_payloads))

    dfs = []
    for lst in extracted_lists:
        for rec in lst:
            k_len = len(rec["base_row"])
            d_col = {
                "dataset": np.full(k_len, rec["dataset"], dtype=object),
                "molecule_id": np.full(k_len, rec["molecule_id"], dtype=object),
                "base_row": rec["base_row"],
                "rank_wds4_nolib": rec["rank_wds4_nolib"],
            }
            for k, v in rec.items():
                if k not in ("dataset", "molecule_id", "base_row", "rank_wds4_nolib"):
                    d_col[k] = np.asarray(v, dtype=np.float64)
            dfs.append(pd.DataFrame(d_col))

    out_df = pd.concat(dfs, ignore_index=True)
    # Exact parity check vs dev04_cube/channels/glacier_v2.parquet
    ref_hyb = g2_hyb_all[out_df["base_row"].to_numpy(np.int64)]
    ref_cos = g2_cos_all[out_df["base_row"].to_numpy(np.int64)]
    ref_ent = g2_ent_all[out_df["base_row"].to_numpy(np.int64)]
    fin = np.isfinite(ref_hyb) & np.isfinite(out_df["g2_hyb_recomp"].to_numpy(np.float64))
    max_err_hyb = float(np.max(np.abs(ref_hyb[fin] - out_df["g2_hyb_recomp"].to_numpy(np.float64)[fin])))
    max_err_cos = float(np.max(np.abs(ref_cos[fin] - out_df["g2_cos_recomp"].to_numpy(np.float64)[fin])))
    max_err_ent = float(np.max(np.abs(ref_ent[fin] - out_df["g2_ent_recomp"].to_numpy(np.float64)[fin])))
    _log(
        f"Extraction done in {time.time() - t_ext:.1f}s ({len(out_df):,} rows). "
        f"PARITY vs dev04_cube glacier_v2 ({fin.sum():,} rows): "
        f"max_err(hyb={max_err_hyb:.2e}, cos={max_err_cos:.2e}, ent={max_err_ent:.2e})"
    )

    out_path = FEAT_OUT_DIR / args.out_name
    pq.write_table(pa.Table.from_pandas(out_df, preserve_index=False), out_path, compression="zstd")
    _log(f"Saved {out_path}")


if __name__ == "__main__":
    main()
