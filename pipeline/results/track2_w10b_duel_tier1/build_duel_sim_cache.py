"""Build unified CPU GLACIER v2 simulation cache for W10-B (#57 Tier-1 + #56 LocalIsomerDuel).

0-CU CPU-only; max 4 workers under nice -n 10 with OMP_NUM_THREADS=1; zero CASMI reads;
writes ONLY to this worktree's build/track2_w10b_duel_tier1/.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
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
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import GLACIER_V2_NEG_STORE, GLACIER_V2_POS_STORE, INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

WORK_DIR = OUT / "track2_w10b_duel_tier1"
SIM_CACHE_PATH = WORK_DIR / "glacier_v2_duel_sim_cache.parquet"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
N_WORKERS = 4
MODES = ("noref", "twins")
NP_DATASETS = frozenset({"enveda_natural_products", "timsbench_plant_standards", "public_natural_products"})


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sim_worker_energy(args: tuple[str, int, list[tuple[str, str]]]) -> list[tuple[str, str, int, list[float], list[float]]]:
    """Simulate a chunk of (molecule_key, smiles) for (polarity, energy_ev) on 1 CPU thread."""
    polarity, energy_ev, items = args
    import torch
    torch.set_num_threads(1)
    from pipeline.glacier import timstof as GT

    ckpt = INPUTS / "glacier" / ("s3_arm3_v2.pt" if polarity == "pos" else "s3_neg_v2.pt")
    adduct = "[M+H]+" if polarity == "pos" else "[M-H]-"
    model = GT.load_checkpoint(ckpt, threads=1, device="cpu")
    out: list[tuple[str, str, int, list[float], list[float]]] = []
    batch_sz = 16
    for i in range(0, len(items), batch_sz):
        batch = items[i : i + batch_sz]
        smis = [s for _, s in batch]
        energies = [float(energy_ev)] * len(batch)
        try:
            sims = GT.simulate_timstof(
                model, smis, energies, adduct=adduct, instrument="timsTOF", batch_size=len(batch), device="cpu"
            )
        except Exception:
            sims = [None] * len(batch)
            for j, s in enumerate(smis):
                try:
                    sims[j] = GT.simulate_timstof(
                        model, [s], [float(energy_ev)], adduct=adduct, instrument="timsTOF", batch_size=1, device="cpu"
                    )[0]
                except Exception:
                    sims[j] = None
        for (key, _), sim in zip(batch, sims):
            if sim is None or len(sim.mz) == 0:
                out.append((key, polarity, energy_ev, [], []))
            else:
                mz_p, w_p = P36._prep_spectrum(sim.mz, sim.intensity, top_n=80, floor=0.002)
                out.append((key, polarity, energy_ev, mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist()))
    return out


def load_query_polarities_and_hice() -> tuple[dict[str, set[str]], set[str]]:
    mol_pols: dict[str, set[str]] = {}
    mol_hice: set[str] = set()
    for ds in DC.DEV_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        sp = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pq.read_table(sp, columns=["molecule_id", "ionization_mode", "collision_energy_ev"]).to_pandas()
        for mid, grp in df.groupby("molecule_id", sort=False):
            m = str(mid)
            ps: set[str] = set()
            for im, ce in zip(grp["ionization_mode"], grp["collision_energy_ev"]):
                p = "pos" if str(im).lower().startswith("pos") else "neg"
                ps.add(p)
                if p == "pos" and ce is not None and len(ce) > 0 and max(ce) >= 40.0:
                    mol_hice.add(m)
            mol_pols[m] = ps
    return mol_pols, mol_hice


def main() -> int:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    mol_pols, mol_hice = load_query_polarities_and_hice()

    # Collect needed (key, polarity, energy_ev) -> smiles
    needed_e35_pkeys: set[tuple[str, str]] = set()
    needed_smiles: dict[tuple[str, str, int], str] = {}
    all_parent_keys: set[str] = set()

    for mode in MODES:
        items_raw = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        # Include both raw and e180-filtered (filtered is subset of raw, so iterating raw covers both!)
        for it in items_raw:
            mid = str(it["molecule_id"])
            ds = str(it["dataset"])
            pols = mol_pols.get(mid, set())
            if not pols:
                continue
            is_np = ds in NP_DATASETS
            hice = mid in mol_hice
            k_duel = 6 if is_np else 2

            # Known leader K_1 (Cond A and Cond B)
            for rlist in (it["rows_A"], it["rows_B"]):
                if rlist:
                    k1 = str(rlist[0]["key"])
                    s1 = str(rlist[0].get("smiles", "") or "")
                    if s1:
                        for pol in pols:
                            needed_smiles[(k1, pol, 35)] = s1
                        if hice:
                            needed_smiles[(k1, "pos", 60)] = s1

            # Generated candidates: top-12 grounded (for #36) + top-k_duel (for #56)
            for novs in (it["novA"], it["novB"]):
                if not novs:
                    continue
                sp = np.array([float(g.get("sp_plus_f", -1e9)) for g in novs], dtype=np.float64)
                order = np.argsort(-sp, kind="mergesort")
                for r_i, idx in enumerate(order):
                    if r_i >= 12:
                        break
                    g = novs[int(idx)]
                    ck = str(g["key"])
                    csmi = str(g.get("smiles", "") or "")
                    pk = g.get("best_parent_key")
                    if pk:
                        pk_s = str(pk)
                        all_parent_keys.add(pk_s)
                        for pol in pols:
                            needed_e35_pkeys.add((pk_s, pol))
                            if csmi:
                                needed_smiles[(ck, pol, 35)] = csmi
                    if r_i < k_duel and csmi:
                        for pol in pols:
                            needed_smiles[(ck, pol, 35)] = csmi
                        if hice:
                            needed_smiles[(ck, "pos", 60)] = csmi

    # Resolve parent SMILES from cleaned combined.parquet
    tbl = pq.read_table(
        INPUTS / "clean" / "combined.parquet",
        columns=["molecule_key", "normalized_smiles"],
        filters=[("molecule_key", "in", sorted(all_parent_keys))],
    )
    parent_smiles: dict[str, str] = {}
    for mk, smi in zip(tbl["molecule_key"].to_pylist(), tbl["normalized_smiles"].to_pylist()):
        if mk and smi and str(mk) not in parent_smiles:
            parent_smiles[str(mk)] = str(smi)
    for pk, pol in needed_e35_pkeys:
        if pk in parent_smiles:
            needed_smiles[(pk, pol, 35)] = parent_smiles[pk]

    _log(
        f"Total needed simulations: {len(needed_smiles):,} "
        f"(pos/35={sum(1 for _, p, e in needed_smiles if p=='pos' and e==35):,}, "
        f"neg/35={sum(1 for _, p, e in needed_smiles if p=='neg' and e==35):,}, "
        f"pos/60={sum(1 for _, p, e in needed_smiles if p=='pos' and e==60):,})"
    )

    # Load existing local cache if present
    existing: dict[tuple[str, str, int], tuple[list[float], list[float]]] = {}
    if SIM_CACHE_PATH.is_file():
        df_old = pq.read_table(SIM_CACHE_PATH).to_pandas()
        for r in df_old.itertuples(index=False):
            existing[(str(r.molecule_key), str(r.polarity), int(r.energy_ev))] = (list(r.mz), list(r.intensity))
        _log(f"Loaded {len(existing):,} existing entries from {SIM_CACHE_PATH}")

    # Harvest read-only GLACIER v2 stores
    missing = {kpe: smi for kpe, smi in needed_smiles.items() if kpe not in existing}
    if missing:
        found_store = 0
        for pol, e_ev, sdir in (
            ("pos", 35, GLACIER_V2_POS_STORE / "timsTOF" / "e35"),
            ("pos", 60, GLACIER_V2_POS_STORE / "timsTOF" / "e60"),
            ("neg", 35, GLACIER_V2_NEG_STORE / "MH_neg" / "timsTOF" / "e35"),
        ):
            want = {k for (k, p, e) in missing if p == pol and e == e_ev}
            if not want or not sdir.is_dir():
                continue
            for pf in sorted(sdir.rglob("*.parquet")):
                t = pq.read_table(pf, columns=["molecule_key", "mz", "intensity"])
                mkeys = t["molecule_key"].to_pylist()
                hit_idx = [i for i, k in enumerate(mkeys) if str(k) in want and (str(k), pol, e_ev) not in existing]
                if not hit_idx:
                    continue
                sub = t.take(hit_idx).to_pandas()
                for r in sub.itertuples(index=False):
                    k = str(r.molecule_key)
                    if (k, pol, e_ev) in existing:
                        continue
                    mz_p, w_p = P36._prep_spectrum(r.mz, r.intensity, top_n=80, floor=0.002)
                    existing[(k, pol, e_ev)] = (mz_p.astype(np.float32).tolist(), (w_p * w_p).astype(np.float32).tolist())
                    found_store += 1
        _log(f"Harvested {found_store:,} entries from read-only GLACIER v2 stores")
        missing = {kpe: smi for kpe, smi in needed_smiles.items() if kpe not in existing}

    if missing:
        by_pe: dict[tuple[str, int], list[tuple[str, str]]] = {}
        for (k, p, e), smi in sorted(missing.items()):
            by_pe.setdefault((p, e), []).append((k, smi))
        tasks: list[tuple[str, int, list[tuple[str, str]]]] = []
        for (p, e), arr in sorted(by_pe.items()):
            chunk_sz = max(32, (len(arr) + N_WORKERS * 6 - 1) // (N_WORKERS * 6))
            for i in range(0, len(arr), chunk_sz):
                tasks.append((p, e, arr[i : i + chunk_sz]))
        _log(f"Simulating {len(missing):,} missing entries across {len(tasks)} tasks on {N_WORKERS} CPU workers...")
        t_sim = time.time()
        done_n = 0
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=mp_worker_initializer) as ex:
            for part in ex.map(_sim_worker_energy, tasks):
                for k, p, e, ml, il in part:
                    existing[(k, p, e)] = (ml, il)
                done_n += len(part)
                if done_n % 2000 < len(part) or done_n == len(missing):
                    _log(f"  simulated {done_n:,}/{len(missing):,} ({time.time() - t_sim:.1f}s)")

    out_rows = [
        {"molecule_key": k, "polarity": p, "energy_ev": e, "mz": ml, "intensity": il}
        for (k, p, e), (ml, il) in sorted(existing.items())
    ]
    out_df = pd.DataFrame(out_rows)
    DC._atomic_write_parquet(SIM_CACHE_PATH, out_df)
    _log(f"Saved {len(out_df):,} simulations to {SIM_CACHE_PATH} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
