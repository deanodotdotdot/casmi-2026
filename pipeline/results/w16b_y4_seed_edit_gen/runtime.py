"""Measured live runtime of the seed-edit generator and the Kaggle projection (CPU, 0 CU).

A fixed random sample of episodes (molecule, condition) runs the live path from scratch, with no cache shared between
queries: the edits of every seed (and the B_local parent scoring), the ens4 cap, ens4, then the lazy competition-key
filter. Generation and keys are timed on one core per query. ens4 runs once over the union of every config's sampled
pools (as Kaggle would batch it), so the query spectra are embedded once.

Kaggle `2x T4` has 4 vCPUs and two GPUs. What stays on the CPU there, per query:
  generation (edits + B_local) + keys + structure fingerprints (measured: one fingerprint process, ms per structure,
  times the number of structures scored).
What moves to the GPU: the structure embeddings and the cosines (CPU-measured here as an upper bound), and the query
spectrum embeddings, which production already computes with the same 4 checkpoints for its own shortlist.
Projection for 2,000 queries (one condition each): 2000 * CPU seconds per query / 4 processes * s, with s = 1, 2, 3 the
assumed per-process slowdown of a Kaggle vCPU against this host (not measured: no Kaggle run without approval), plus
the one-off loads (B_local parent pool, ens4 checkpoints, MMP library) times s.

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16b_y4_seed_edit_gen/runtime.py [--n 120]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import run as RUN  # noqa: E402

N_QUERIES = 2000
KAGGLE_CPUS = 4
SLOWDOWNS = (1, 2, 3)
TARGET_MIN = 15.0


def main():
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.evaluation import dev04_cube as DC
    from pipeline.formula_to_isomer import structures
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.isomer_rank import combiner
    from pipeline.isomer_rank.fingerprint import HybridWorkers
    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.paths import INPUTS
    from pipeline.seed_edit_gen import edits as E
    from pipeline.seed_edit_gen import ens4 as ENS
    from pipeline.seed_edit_gen import generator as GEN
    from pipeline.seed_edit_gen import live as LIVE
    from pipeline.seed_edit_gen import parents as PA
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--configs", default=",".join(GEN.CONFIGS))
    a = ap.parse_args()
    prep = RUN.load_prep()
    rng = np.random.default_rng(20261208)
    mids = sorted(prep["queries"])
    pick = rng.choice(len(mids), size=a.n, replace=False)
    sample = [(mids[i], RUN.CONDITIONS[int(rng.integers(0, 5))]) for i in sorted(pick)]
    sm = sorted({m for m, _ in sample})
    with RUN.guard_for("read_guard_runtime.json") as guard:
        guard.dev_ids = set(sm)
        by_ds: dict[str, list[str]] = {}
        for m in sm:
            by_ds.setdefault(prep["queries"][m]["dataset"], []).append(m)
        rspec, qspec = {}, {}
        for ds, ms in by_ds.items():
            rspec[ds] = (sorted(ms), read_spectra(DC._spectra_parquet_for(ds), sorted(ms), ranker_columns=True))
            t = pq.read_table(DC._spectra_parquet_for(ds), filters=[("molecule_id", "in", sorted(ms))],
                              columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
                                       "adduct", "ionization_mode"]).to_pandas()
            for mid, g in t.groupby("molecule_id"):
                qspec[str(mid)] = PA.query_spectra(g)
    t0 = time.perf_counter()
    lib = E.load_mmp_library()
    t_lib = time.perf_counter() - t0
    t0 = time.perf_counter()
    scorer = ENS.Ens4(RUN.PROFILE, threads=1, device="cpu", log=lambda *_: None)
    t_ens_load = time.perf_counter() - t0
    configs = [c for c in a.configs.split(",") if c]
    ppool, t_pool = None, 0.0
    if any(GEN.CONFIGS[c].blocal_parents for c in configs):
        t0 = time.perf_counter()
        ppool = PA.Pool(PA.POOL_DIR)
        t_pool = time.perf_counter() - t0
    idx = Index(INPUTS / "formula_to_isomer/index")
    w = combiner.resolve(BAD.DEFAULT_WEIGHT_SET)
    a_w, b_w = float(w["a"]), float(w["b"])
    protected = set(prep["protected_keys"])
    # 1. generation per config (one core, nothing shared between queries)
    gen: dict[str, dict] = {}
    for cname in configs:
        cfg = GEN.CONFIGS[cname]
        pools, tims = {}, []
        for mid, cond in sample:
            Q = prep["queries"][mid]
            G = Q["gen"][cond]
            seeds = [GEN.Seed(int(r), str(k), str(s), int(fk)) for r, k, s, fk in G["seeds"]]
            bl = None
            if cfg.blocal_parents:
                # evaluation-side deletion (Big 1B-SYM rule); on Kaggle every parent is allowed
                truth = set(Q["eval"]["truth_keys"])
                allowed = np.ones(ppool.n, bool)
                allowed[np.isin(ppool.key, sorted(truth))] = False
                if cond == "B_tier3b":
                    q = RUN.packed_fp(Q["eval"]["primary_smiles"])
                    if q is not None:
                        allowed[RUN.tanimoto_packed(ppool.fp, q) >= 0.72] = False
                bl = (ppool, qspec.get(mid, []), allowed)
            pool, tim = LIVE.generate(seeds, G["formulas"], cfg, lib, bl)
            pools[(mid, cond)] = (pool, seeds)
            tims.append(tim)
        gen[cname] = {"pools": pools, "tims": tims}
        RUN.log(f"{cname}: generated {len(pools)} pools")
    # 2. one ens4 call per dataset over the union of every config's pools
    t_ens, parts, rz_by = 0.0, {"embed_spectra": 0.0, "embed_structures": 0.0, "cosines": 0.0, "fingerprints_wait": 0.0}, {}
    n_struct = 0
    for ds, (ms, spectra) in rspec.items():
        mi = {m: i for i, m in enumerate(ms)}
        pairs = sorted({(mid, s) for c in configs for (mid, _), (pool, _) in gen[c]["pools"].items() if mid in mi
                        for s in pool})
        if not pairs:
            continue
        rows_m = np.asarray([mi[m] for m, _ in pairs])
        rows_s = [s for _, s in pairs]
        t0 = time.perf_counter()
        cos = scorer.cosines(rows_m, rows_s, spectra, len(ms), processes=3)
        rz = ENS.ranker_z(cos, rows_m, [prep["queries"][m]["rk_stats"] for m in ms])
        t_ens += time.perf_counter() - t0
        for k in parts:
            parts[k] += scorer.last_timing.get(k, 0.0)
        n_struct += len(rows_s)
        for (m, s), z in zip(pairs, rz.tolist()):
            rz_by.setdefault(m, {})[s] = z
    # 3. fingerprints of one process, ms per structure
    allsmi = sorted({s for m in rz_by for s in rz_by[m]})
    fp_sample = [allsmi[i] for i in np.random.default_rng(1).choice(len(allsmi), size=min(4000, len(allsmi)),
                                                                      replace=False)]
    with HybridWorkers(1, strip_stereo=False) as wk:
        wk.submit(fp_sample[:50]).get()
        t0 = time.perf_counter()
        wk.submit(fp_sample).get()
        fp_ms = (time.perf_counter() - t0) / len(fp_sample) * 1e3
    out = {"host_cpu": "AMD Ryzen 9 7950X3D (this host)", "sample": {"episodes": len(sample), "molecules": len(sm),
           "by_dataset": {ds: len(ms) for ds, ms in by_ds.items()}},
           "loads_s": {"mmp_library": round(t_lib, 2), "ens4_checkpoints": round(t_ens_load, 2),
                       "blocal_parent_pool": round(t_pool, 2)},
           "ens4_union_call": {"structures": n_struct, "seconds": round(t_ens, 2),
                               "component_seconds": {k: round(v, 2) for k, v in parts.items()},
                               "structure_embedding_ms_per_structure_one_thread":
                                   round(parts["embed_structures"] / max(1, n_struct) * 1e3, 3)},
           "fingerprint_ms_per_structure_one_process": round(fp_ms, 3), "configs": {}}
    # 4. keys per config, then the projection
    for cname in configs:
        cfg = GEN.CONFIGS[cname]
        keys_s, sizes = [], []
        for (mid, cond), (pool, seeds) in gen[cname]["pools"].items():
            G = prep["queries"][mid]["gen"][cond]
            ik = {int(fk): frozenset(idx.entries(int(fk))["key"].to_pylist()) for fk, _ in G["formulas"]}
            known = RUN.known_sets(G, ik)
            _, st = LIVE.finish(pool, rz_by.get(mid, {}), G["formulas"], known, {s.key for s in seeds},
                                structures.competition_key, a_w, b_w, top_n=RUN.TOP_N, banned=protected)
            keys_s.append(st["keys_s"])
            sizes.append(len(pool))
        tims = gen[cname]["tims"]
        g = np.array([t["edits_s"] + t["blocal_s"] for t in tims])
        ks = np.array(keys_s)
        fp = np.array(sizes) * fp_ms / 1e3
        cpu = g + ks + fp
        loads = t_lib + t_ens_load + (t_pool if cfg.blocal_parents else 0.0)
        proj = {f"slowdown_{s}x_min": round((N_QUERIES * float(cpu.mean()) / KAGGLE_CPUS + loads) * s / 60, 1)
                for s in SLOWDOWNS}
        out["configs"][cname] = {
            "per_query_cpu_s_mean": {"edits": round(float(np.mean([t["edits_s"] for t in tims])), 4),
                                     "blocal": round(float(np.mean([t["blocal_s"] for t in tims])), 4),
                                     "keys": round(float(ks.mean()), 4), "fingerprints": round(float(fp.mean()), 4),
                                     "total": round(float(cpu.mean()), 4)},
            "per_query_cpu_s_p50_p90_max": [round(float(np.median(cpu)), 3), round(float(np.percentile(cpu, 90)), 3),
                                            round(float(cpu.max()), 3)],
            "scored_pool_size": {"mean": round(float(np.mean(sizes)), 1), "median": float(np.median(sizes)),
                                 "p90": float(np.percentile(sizes, 90))},
            "one_off_loads_s": round(loads, 1),
            "projection_2000_queries_4_vcpu": proj,
            "fits_15_min": {k: v <= TARGET_MIN for k, v in proj.items()},
            "gpu_side_upper_bound_s_per_query": round(float(np.mean(sizes)) * parts["embed_structures"]
                                                      / max(1, n_struct), 4)}
        RUN.log(f"{cname}: {out['configs'][cname]}")
    RUN.dump(RUN.HERE / "runtime.json", out)


if __name__ == "__main__":
    main()
