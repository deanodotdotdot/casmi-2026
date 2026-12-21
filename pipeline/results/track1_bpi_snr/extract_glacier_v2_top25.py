"""Simulate missing GLACIER v2 spectra on CPU (0 CU) for Top-25 candidates of eligible
dev04 NP multi-spectrum raw-BPI molecules and extract per-spectrum `g2_hybrid` matrices.

Writes simulation shards strictly to `OUT/track1_bpi_snr/glacier_v2_cache/` and per-spectrum
matrices to `OUT/track1_bpi_snr/per_spec/<ds>__glacier_v2.npz`.
Verifies exact `alpha=0` parity against `INPUTS/dev04_cube/channels/glacier_v2.parquet`.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from clean.adducts import norm_adduct
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.isomer_rank import bpi_snr as B
from pipeline.isomer_rank import scorers
from pipeline.isomer_rank import simulated as SIM
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.threading_guard import configure_worker_threads, mp_worker_initializer

CKPT_POS = INPUTS / "glacier" / "s3_arm3_v2.pt"
CKPT_NEG = INPUTS / "glacier" / "s3_neg_v2.pt"
CACHE_ROOT = OUT / "track1_bpi_snr" / "glacier_v2_cache"
PER_SPEC_DIR = OUT / "track1_bpi_snr" / "per_spec"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    processes: int = 10,
    batch_size: int = 32,
    label: str = "pos",
) -> dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    if not mol_jobs:
        return {}
    t0 = time.time()
    n_mols = len(mol_jobs)
    n_jobs = sum(len(s) for _, s in mol_jobs)
    _log(f"Simulating {label}: {n_mols:,} unique SMILES ({n_jobs:,} jobs) on {processes} CPU workers...")
    ordered = sorted(mol_jobs, key=lambda x: (len(x[0]), x[0]))
    n_chunks = max(1, min(n_mols, processes * 6))
    shards = [ordered[r::n_chunks] for r in range(n_chunks)]
    worker_args = [(str(ckpt_path), sh, int(batch_size)) for sh in shards if sh]

    out_by_setting: dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    rows_by_setting: dict[tuple[str, float, str], list[tuple]] = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes) as pool:
        done = 0
        for part in pool.imap_unordered(_sim_worker, worker_args, chunksize=1):
            for setting, row in part:
                smi, _gs, mz, it, _merged, _err = row
                out_by_setting.setdefault(setting, {})[smi] = (mz, it)
                rows_by_setting.setdefault(setting, []).append(row)
            done += 1
            if done % max(1, len(worker_args) // 4) == 0 or done == len(worker_args):
                _log(f"  {label}: {done}/{len(worker_args)} shards done ({time.time()-t0:.1f}s)")

    for (adduct, ev, inst), rows in sorted(rows_by_setting.items()):
        cdir = save_dir_fn(adduct, ev, inst)
        SIM.append_to_store(cdir, rows, glacier_sha256=ckpt_sha, adduct=adduct, energy=ev, instrument=inst)
    _log(f"Finished {label}: {n_mols:,} SMILES in {time.time()-t0:.1f}s")
    return out_by_setting


def main() -> None:
    configure_worker_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DC.NP_DATASETS))
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--processes", type=int, default=10)
    args = ap.parse_args()

    DC.assert_no_casmi(args.datasets)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    PER_SPEC_DIR.mkdir(parents=True, exist_ok=True)

    cube_dir = INPUTS / "dev04_cube"
    manifest, mols_df, base_df, chans = DC.load_cube(
        cube_dir, channels=["ranker_ens4", "glacier_v2", "flare_v1_v2", "iceberg_backfill", "lib_t1a"]
    )
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    _, ranked_tables = J._evaluate_arrangement_on_cube(
        mols_df, base_df, chans, spec,
        tier="dev04", modes=("nolib",), datasets=args.datasets, collect_ranked=True, keep=args.top_k,
    )
    g2_ref = chans["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)

    # Index base_df by (dataset, molecule_id, key) -> global_row
    key_to_row: dict[tuple[str, str, str], int] = {}
    for idx, (d, m, k) in enumerate(zip(base_df["dataset"], base_df["molecule_id"], base_df["key"])):
        key_to_row[(str(d), str(m), str(k))] = idx

    dev_mids = set(mols_df.loc[mols_df["is_dev04"].to_numpy(bool), "molecule_id"].astype(str))
    pos_need: dict[float, set[str]] = {}
    neg_need: dict[tuple[str, float, str], set[str]] = {}
    ds_data: dict[str, dict] = {}

    for ds in args.datasets:
        spec_p = DC._spectra_parquet_for(ds)
        sp_df = pq.read_table(
            spec_p,
            columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "ionization_mode", "base_peak_intensity"],
        ).to_pandas()
        sp_dev = sp_df[sp_df["molecule_id"].astype(str).isin(dev_mids)]
        eligible_mols: list[str] = []
        for mid, grp in sp_dev.groupby("molecule_id", sort=True):
            b = grp["base_peak_intensity"].to_numpy(dtype=np.float64)
            if len(b) >= 2 and bool(B.is_valid_raw_bpi(b).all()):
                eligible_mols.append(str(mid))

        g_spectra, _ = SIM.query_spectra_routed(
            spec_p, eligible_mols,
            energy_match=True, null_policy="merge204060",
            neg_mode="adduct_energy", neg_null_policy="35ev",
            neg_instrument="timsTOF", pos_mode="mh",
        )
        elig_map = {m: i for i, m in enumerate(eligible_mols)}
        n_mols = len(eligible_mols)
        sp_bpi_by_mol: dict[int, list[float]] = {i: [] for i in range(n_mols)}
        sp_pol_by_mol: dict[int, list[str]] = {i: [] for i in range(n_mols)}
        allowed = set(SIM.FAMILY)
        for row in sp_dev.itertuples(index=False):
            mi = elig_map.get(str(row.molecule_id))
            if mi is None:
                continue
            ad = norm_adduct(row.adduct)
            if ad not in allowed:
                continue
            comp = SIM.comparable(
                row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, ad,
                ion_loss_mode="legacy", allow_extended_adducts=False, strip_ion_loss=True,
            )
            if comp is not None:
                sp_bpi_by_mol[mi].append(float(row.base_peak_intensity))
                sp_pol_by_mol[mi].append(str(row.ionization_mode))
        for mi in range(n_mols):
            assert len(sp_bpi_by_mol[mi]) == len(g_spectra.get(mi, []))

        rdf, _ = ranked_tables[(ds, "nolib")]
        rdf = rdf[rdf["molecule_id"].astype(str).isin(elig_map)].copy()
        global_rows: list[int] = []
        mol_idx: list[int] = []
        smiles: list[str] = []
        for mid, k in zip(rdf["molecule_id"].astype(str), rdf["key"].astype(str)):
            gr = key_to_row.get((ds, mid, k))
            if gr is None:
                continue
            mi = elig_map[mid]
            smi = str(base_df["smiles"].iloc[gr])
            global_rows.append(gr)
            mol_idx.append(mi)
            smiles.append(smi)
            for entry in g_spectra.get(mi, []):
                fam = entry[4]
                plan = entry[5]
                if fam == "N":
                    for ev, _ in plan:
                        neg_need.setdefault((entry[6], float(ev), entry[7]), set()).add(smi)
                else:
                    for ev, _ in plan:
                        pos_need.setdefault(float(ev), set()).add(smi)

        ds_data[ds] = {
            "eligible_mols": eligible_mols,
            "g_spectra": g_spectra,
            "sp_bpi_by_mol": sp_bpi_by_mol,
            "sp_pol_by_mol": sp_pol_by_mol,
            "global_rows": np.asarray(global_rows, dtype=np.int64),
            "mol_idx": np.asarray(mol_idx, dtype=np.int64),
            "smiles": smiles,
        }
        _log(f"{ds}: {n_mols} eligible mols, {len(global_rows):,} Top-{args.top_k} rows")

    pos_sha = DC.file_sha256(CKPT_POS)
    neg_sha = DC.file_sha256(CKPT_NEG)

    # Lookup existing caches + shared stores, simulate missing
    pos_sims: dict[float, dict] = {}
    pos_jobs_by_smi: dict[str, list[tuple[str, float, str]]] = {}
    for ev, wset in sorted(pos_need.items()):
        tag = f"e{int(round(ev))}"
        dirs = [d for d in [CACHE_ROOT / "pos" / "timsTOF" / tag, GLACIER_V2_POS_STORE / "timsTOF" / tag] if d.is_dir()]
        held = SIM.store_lookup(
            dirs, wset, glacier_sha256=pos_sha, log=lambda *a: None,
            adduct="[M+H]+", energy=ev, instrument="timsTOF", require_sha256=True,
        ) if dirs else {}
        pos_sims[ev] = held
        for smi in sorted(wset - set(held)):
            pos_jobs_by_smi.setdefault(smi, []).append(("[M+H]+", ev, "timsTOF"))

    if pos_jobs_by_smi:
        made = _simulate_missing_parallel(
            CKPT_POS, pos_sha, list(pos_jobs_by_smi.items()),
            lambda ad, ev, inst: CACHE_ROOT / "pos" / inst / f"e{int(round(ev))}",
            processes=args.processes, label="pos_v2",
        )
        for (_ad, ev, _inst), d in made.items():
            pos_sims.setdefault(float(ev), {}).update(d)

    neg_sims: dict[tuple[str, float, str], dict] = {}
    neg_jobs_by_smi: dict[str, list[tuple[str, float, str]]] = {}
    for (ad, ev, inst), wset in sorted(neg_need.items()):
        atag = scorers._adduct_tag(ad)
        etag = f"e{int(round(ev))}"
        dirs = [d for d in [CACHE_ROOT / "neg" / atag / inst / etag, GLACIER_V2_NEG_STORE / atag / inst / etag] if d.is_dir()]
        held = SIM.store_lookup(
            dirs, wset, glacier_sha256=neg_sha, log=lambda *a: None,
            adduct=ad, energy=ev, instrument=inst, require_sha256=True,
        ) if dirs else {}
        neg_sims[(ad, ev, inst)] = held
        for smi in sorted(wset - set(held)):
            neg_jobs_by_smi.setdefault(smi, []).append((ad, ev, inst))

    if neg_jobs_by_smi:
        made = _simulate_missing_parallel(
            CKPT_NEG, neg_sha, list(neg_jobs_by_smi.items()),
            lambda ad, ev, inst: CACHE_ROOT / "neg" / scorers._adduct_tag(ad) / inst / f"e{int(round(ev))}",
            processes=args.processes, label="neg_v2",
        )
        for key, d in made.items():
            neg_sims.setdefault(key, {}).update(d)

    # Compute per-spectrum g2_hybrid & verify parity
    for ds, info in ds_data.items():
        n_mols = len(info["eligible_mols"])
        mol_idx = info["mol_idx"]
        grows = info["global_rows"]
        smiles = info["smiles"]
        g_spectra = info["g_spectra"]
        sp_bpi = info["sp_bpi_by_mol"]
        sp_pol = info["sp_pol_by_mol"]

        row_by_mol = [np.flatnonzero(mol_idx == m) for m in range(n_mols)]
        mats: list[np.ndarray] = []
        reconstructed = np.full(len(smiles), np.nan, dtype=np.float64)
        for mi in range(n_mols):
            rr = row_by_mol[mi]
            entries = g_spectra.get(mi, [])
            ns, nc = len(entries), len(rr)
            mat = np.full((ns, nc), np.nan, dtype=np.float32)
            if ns > 0 and nc > 0:
                for c_i, r_idx in enumerate(rr):
                    smi = smiles[r_idx]
                    mcache: dict = {}
                    for s_i, entry in enumerate(entries):
                        cut, mmz, mw, shift, fam, plan = entry[:6]
                        if fam == "N":
                            neg_ad, neg_inst = entry[6], entry[7]
                            if len(plan) == 1:
                                d = neg_sims.get((neg_ad, float(plan[0][0]), neg_inst), {})
                                if smi not in d:
                                    continue
                                smz, sit = np.asarray(d[smi][0], np.float64), np.asarray(d[smi][1], np.float64)
                            else:
                                mk = ("N", neg_ad, neg_inst, plan)
                                if mk not in mcache:
                                    if not all(smi in neg_sims.get((neg_ad, float(ev), neg_inst), {}) for ev, _ in plan):
                                        continue
                                    parts = [(neg_sims[(neg_ad, float(ev), neg_inst)][smi][0], neg_sims[(neg_ad, float(ev), neg_inst)][smi][1], wt) for ev, wt in plan]
                                    mcache[mk] = SIM.merge_energy_spectra(parts)
                                smz, sit = mcache[mk]
                            mat[s_i, c_i] = np.float32(SIM.spectrum_similarity(cut, mmz, mw, smz, sit, metric="hybrid", entropy_weight=0.5))
                        else:
                            if len(plan) == 1:
                                d = pos_sims.get(float(plan[0][0]), {})
                                if smi not in d:
                                    continue
                                smz, sit = np.asarray(d[smi][0], np.float64), np.asarray(d[smi][1], np.float64)
                            else:
                                mk = ("H", plan)
                                if mk not in mcache:
                                    if not all(smi in pos_sims.get(float(ev), {}) for ev, _ in plan):
                                        continue
                                    parts = [(pos_sims[float(ev)][smi][0], pos_sims[float(ev)][smi][1], wt) for ev, wt in plan]
                                    mcache[mk] = SIM.merge_energy_spectra(parts)
                                smz, sit = mcache[mk]
                            mat[s_i, c_i] = np.float32(SIM.spectrum_similarity(cut, mmz, mw, smz, sit, metric="hybrid", entropy_weight=0.5))
                reconstructed[rr] = B.pool_per_spectrum_scores(
                    mat, np.ones(ns, dtype=np.float64), np.asarray(sp_bpi[mi], dtype=np.float64),
                    B.BpiSnrConfig(mode="none"), capped=False,
                )
            mats.append(mat)

        ref_v = g2_ref[grows]
        both = np.isfinite(ref_v) & np.isfinite(reconstructed)
        adiff = np.abs(ref_v[both] - reconstructed[both])
        r_corr = float(np.corrcoef(ref_v[both], reconstructed[both])[0, 1]) if both.sum() > 2 else 0.0
        _log(f"  {ds:26s} GLACIER v2 parity (n={both.sum():,}): r={r_corr:.6f} med|diff|={np.median(adiff):.2e} p95|diff|={np.percentile(adiff, 95):.2e}")

        # Pack & save
        ns_arr = np.array([m.shape[0] for m in mats], dtype=np.int32)
        nc_arr = np.array([m.shape[1] for m in mats], dtype=np.int32)
        offsets = np.zeros(n_mols + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(ns_arr.astype(np.int64) * nc_arr.astype(np.int64))
        flat = np.concatenate([m.ravel() for m in mats]) if mats else np.zeros(0, dtype=np.float32)
        bpi_off = np.zeros(n_mols + 1, dtype=np.int64)
        bpi_off[1:] = np.cumsum([len(sp_bpi[m]) for m in range(n_mols)])
        bpi_flat = np.concatenate([np.asarray(sp_bpi[m], dtype=np.float64) for m in range(n_mols)]) if n_mols else np.zeros(0)
        pol_flat = np.concatenate([np.asarray(sp_pol[m], dtype=object) for m in range(n_mols)]) if n_mols else np.zeros(0, dtype=object)

        out_p = PER_SPEC_DIR / f"{ds}__glacier_v2.npz"
        np.savez_compressed(
            out_p,
            global_rows=grows,
            mol_idx=mol_idx,
            g2_hybrid__flat=flat,
            g2_hybrid__offsets=offsets,
            g2_hybrid__ns=ns_arr,
            g2_hybrid__nc=nc_arr,
            g_bpi_flat=bpi_flat,
            g_pol_flat=pol_flat.astype(str),
            g_bpi_off=bpi_off,
        )
        _log(f"  Saved {out_p.name}")


if __name__ == "__main__":
    main()
