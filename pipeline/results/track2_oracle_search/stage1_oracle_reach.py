"""Stage-1 Condition B reach, disjoint rescue vs deep_reach, and runtime diagnostic for `oracle_search`.

Strictly dev folds 0-4 only (ZERO reads of CASMI 2022 transfer or CASMI 2017).
Reads `deep_reach` `*_noref_gen_v1.json` read-only for disjoint rescue accounting.
Writes candidate caches ONLY to this worktree's `build/track2_oracle_search/`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import oracle_search as OS
from pipeline.formula_to_isomer import regio_gen as RG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import stage as ir_stage
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import mp_worker_initializer

DEEP_REACH_CACHE_DIR = Path("/home/dean/mass-spec-exp-w1-t3-deep-reach/build/track3_deep_reach/score_cache")

_WORKER_ORACLE: OS.FLAREAtomOracle | None = None
_WORKER_INDEX: Index | None = None


def _init_oracle_worker() -> None:
    mp_worker_initializer()
    global _WORKER_ORACLE, _WORKER_INDEX
    _WORKER_ORACLE = OS.FLAREAtomOracle(device="cpu", threads=1)
    _WORKER_INDEX = Index()


def _run_shard(args: tuple) -> list[dict[str, Any]]:
    shard_tasks, cfg_dict = args
    global _WORKER_ORACLE, _WORKER_INDEX
    assert _WORKER_ORACLE is not None and _WORKER_INDEX is not None
    cfg = OS.OracleSearchConfig(**cfg_dict)
    out: list[dict[str, Any]] = []
    for item in shard_tasks:
        mid = item["mid"]
        mol_spec = item["mol_spec"]
        seeds = [RG.SeedCandidate(**s) for s in item["seeds"]]
        tkeys = set(item["tkeys"])
        cond_b = bool(item["cond_b"])

        fkeys = {s.formula_key for s in seeds}
        excl: set[str] = set()
        for fk in fkeys:
            excl.update(_WORKER_INDEX.entries(fk)["key"].to_pylist())
        if cond_b:
            excl -= tkeys

        qctx = _WORKER_ORACLE.encode_query(mol_spec)
        _WORKER_ORACLE.clear_mol_cache()
        cands, st = OS.run_oracle_search_molecule(seeds, qctx, _WORKER_ORACLE, exclude_keys=excl, config=cfg)
        out.append({
            "mid": mid,
            "stats": st,
            "cands": [
                {
                    "smiles": c.smiles,
                    "key": c.competition_key,
                    "formula_key": c.formula_key,
                    "oracle_score": c.oracle_score,
                    "flare_score": c.flare_score,
                    "ens4_score": c.ens4_score,
                    "round_found": c.round_found,
                    "families": list(c.families),
                    "n_routes": c.n_routes,
                    "min_seed_rank": c.min_seed_rank,
                    "best_seed_score": c.best_seed_score,
                }
                for c in cands
            ],
        })
    return out


def _build_tasks(
    ds: str,
    ds_mols: list[str],
    by_mid: dict[str, Any],
    truth: dict[str, set[str]],
    k_seed: int,
    cond_b: bool,
) -> list[dict[str, Any]]:
    spec_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    flat_spec = ir_stage.read_spectra(spec_p, ds_mols, ranker_columns=True)
    off = flat_spec["off"]
    smol = flat_spec["mol"]
    mol_to_specs: dict[int, list[int]] = {i: [] for i in range(len(ds_mols))}
    for si, mi in enumerate(smol):
        mol_to_specs[int(mi)].append(si)

    tasks: list[dict[str, Any]] = []
    for mi, mid in enumerate(ds_mols):
        s_indices = mol_to_specs[mi]
        mol_spec = {
            "mzs": [flat_spec["mz"][off[i] : off[i + 1]] for i in s_indices],
            "its": [flat_spec["it"][off[i] : off[i + 1]] for i in s_indices],
            "precursors": [flat_spec["precursor"][i] for i in s_indices],
            "adducts": [flat_spec["adduct"][i] for i in s_indices],
            "instruments": [flat_spec["instrument"][i] for i in s_indices],
            "energies": [flat_spec["energies"][i] for i in s_indices],
        }
        tkeys = set(truth.get(mid, set()))
        df_m = by_mid.get(mid)
        seeds: list[dict[str, Any]] = []
        if df_m is not None and not df_m.empty:
            df_use = df_m[~df_m["key"].astype(str).isin(tkeys)] if cond_b else df_m
            for r_i, (_, row) in enumerate(df_use.head(k_seed).iterrows(), start=1):
                seeds.append({
                    "smiles": str(row["smiles"]),
                    "formula_key": int(row["formula_key"]),
                    "rank": r_i,
                    "score": float(row["score"]),
                    "key": str(row["key"]),
                })
        tasks.append({
            "mid": mid,
            "mol_spec": mol_spec,
            "seeds": seeds,
            "tkeys": sorted(tkeys),
            "cond_b": cond_b,
        })
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="enveda_natural_products", help="Comma-separated dev04 datasets")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--n-rounds", type=int, default=3)
    ap.add_argument("--beam-width", type=int, default=12)
    ap.add_argument("--max-return", type=int, default=24)
    ap.add_argument("--only-missed", action="store_true", help="Only run on deep_reach gen_v1 missed molecules")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for d in datasets:
        if "casmi" in d.lower():
            raise ValueError(f"CASMI dataset forbidden: {d}")

    cfg = OS.OracleSearchConfig(
        n_rounds=args.n_rounds,
        beam_width=args.beam_width,
        max_return=args.max_return,
    )
    cfg_dict = {
        "k_seed": cfg.k_seed,
        "n_rounds": cfg.n_rounds,
        "beam_width": cfg.beam_width,
        "max_per_scaffold": cfg.max_per_scaffold,
        "max_children_per_parent": cfg.max_children_per_parent,
        "ens4_screen_k": cfg.ens4_screen_k,
        "diverse_new_op_k": cfg.diverse_new_op_k,
        "max_return": cfg.max_return,
        "w_flare": cfg.w_flare,
        "w_ens4": cfg.w_ens4,
        "low_support_frac": cfg.low_support_frac,
        "enable_new_operators": cfg.enable_new_operators,
        "use_flare_attribution": cfg.use_flare_attribution,
    }

    cdir = DC.resolve_cube_dir()
    _, molecules, base, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(tuple(datasets), base=base)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", tuple(datasets), ("noref",))

    cache_dir = OUT / "track2_oracle_search"
    cache_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"config": cfg_dict, "datasets": {}}
    t_all = time.time()

    for ds in datasets:
        t_ds = time.time()
        ds_mols = sorted(molecules.loc[molecules["dataset"].astype(str) == ds, "molecule_id"].astype(str).tolist())
        ds_mols = [m for m in ds_mols if truth.get(m)]

        # Read-only load of deep_reach gen_v1.json (mB)
        dr_path = DEEP_REACH_CACHE_DIR / f"{ds}_noref_gen_v1.json"
        dr_mB = json.loads(dr_path.read_text(encoding="utf-8"))["mB"] if dr_path.exists() else {}

        dr_hits_mols = {m for m in ds_mols if ({r["key"] for r in dr_mB.get(m, ())} & set(truth[m]))}
        dr_missed_mols = [m for m in ds_mols if m not in dr_hits_mols]
        run_mols = dr_missed_mols if args.only_missed else ds_mols

        bdir = base_dirs[(ds, "noref")]
        rk_df = pq.read_table(bdir / "ranked.parquet").to_pandas()
        by_mid = {str(mid): grp.sort_values("rank", kind="mergesort") for mid, grp in rk_df.groupby("molecule_id", sort=False)}

        tasks = _build_tasks(ds, run_mols, by_mid, truth, cfg.k_seed, cond_b=True)
        n_procs = max(1, min(int(args.processes), len(tasks)))
        shards = [tasks[i::n_procs] for i in range(n_procs)]

        results_list: list[dict[str, Any]] = []
        if n_procs == 1:
            _init_oracle_worker()
            results_list.extend(_run_shard((tasks, cfg_dict)))
        else:
            with ProcessPoolExecutor(
                max_workers=n_procs,
                mp_context=get_context("spawn"),
                initializer=_init_oracle_worker,
            ) as ex:
                for part in ex.map(_run_shard, [(sh, cfg_dict) for sh in shards]):
                    results_list.extend(part)

        by_res = {r["mid"]: r for r in results_list}

        # Metrics & disjoint rescue accounting
        oracle_hits = 0
        disjoint_vs_dr_genv1 = 0
        union_with_dr_genv1 = len(dr_hits_mols)
        round_hits: Counter[int] = Counter()
        fam_hits: Counter[str] = Counter()
        disjoint_round_hits: Counter[int] = Counter()
        disjoint_fam_hits: Counter[str] = Counter()
        disjoint_examples: list[dict[str, Any]] = []
        secs: list[float] = []
        total_cands = 0

        for mid in run_mols:
            r = by_res[mid]
            secs.append(float(r["stats"]["seconds"]))
            cands = r["cands"]
            total_cands += len(cands)
            tkeys = set(truth[mid])
            hit_rows = [c for c in cands if c["key"] in tkeys]
            if hit_rows:
                hc = hit_rows[0]
                oracle_hits += 1
                round_hits[int(hc["round_found"])] += 1
                for f in hc["families"]:
                    fam_hits[f] += 1
                if mid not in dr_hits_mols:
                    disjoint_vs_dr_genv1 += 1
                    union_with_dr_genv1 += 1
                    disjoint_round_hits[int(hc["round_found"])] += 1
                    for f in hc["families"]:
                        disjoint_fam_hits[f] += 1
                    disjoint_examples.append({
                        "mid": mid,
                        "rank": cands.index(hc) + 1,
                        "round": hc["round_found"],
                        "families": hc["families"],
                        "oracle_score": hc["oracle_score"],
                        "flare_score": hc["flare_score"],
                        "ens4_score": hc["ens4_score"],
                    })

        secs_arr = np.asarray(secs, dtype=np.float64) if secs else np.zeros(1)
        ds_rec = {
            "n_total": len(ds_mols),
            "n_evaluated": len(run_mols),
            "dr_genv1_hits": len(dr_hits_mols),
            "dr_genv1_missed": len(dr_missed_mols),
            "oracle_hits": oracle_hits,
            "oracle_recall_pct": round(100.0 * oracle_hits / max(len(run_mols), 1), 2),
            "disjoint_rescues_vs_dr_genv1": disjoint_vs_dr_genv1,
            "disjoint_rescue_rate_pct": round(100.0 * disjoint_vs_dr_genv1 / max(len(dr_missed_mols), 1), 2),
            "union_with_dr_genv1": union_with_dr_genv1,
            "union_recall_pct": round(100.0 * union_with_dr_genv1 / max(len(ds_mols), 1), 2),
            "round_hits": dict(sorted(round_hits.items())),
            "family_hits": dict(sorted(fam_hits.items())),
            "disjoint_round_hits": dict(sorted(disjoint_round_hits.items())),
            "disjoint_family_hits": dict(sorted(disjoint_fam_hits.items())),
            "total_novel_cands": total_cands,
            "mean_cands_per_mol": round(total_cands / max(len(run_mols), 1), 2),
            "sec_wall": round(time.time() - t_ds, 1),
            "sec_per_mol_mean": round(float(secs_arr.mean()), 3),
            "sec_per_mol_median": round(float(np.median(secs_arr)), 3),
            "sec_per_mol_p95": round(float(np.percentile(secs_arr, 95)), 3),
            "disjoint_examples": disjoint_examples[:20],
        }
        summary["datasets"][ds] = ds_rec

        # Save candidate cache in this worktree's build/
        cache_out = cache_dir / f"{ds}_noref_condB_r{args.n_rounds}.json"
        cache_out.write_text(json.dumps({r["mid"]: r["cands"] for r in results_list}), encoding="utf-8")

        print(
            f"[{ds}] n={ds_rec['n_total']} (eval={ds_rec['n_evaluated']}) | "
            f"oracle_hits={oracle_hits} ({ds_rec['oracle_recall_pct']}%) | "
            f"dr_genv1={len(dr_hits_mols)} | "
            f"DISJOINT_RESCUES=+{disjoint_vs_dr_genv1}/{len(dr_missed_mols)} ({ds_rec['disjoint_rescue_rate_pct']}%) | "
            f"UNION={union_with_dr_genv1}/{len(ds_mols)} ({ds_rec['union_recall_pct']}%) | "
            f"rounds={ds_rec['disjoint_round_hits']} fams={ds_rec['disjoint_family_hits']} | "
            f"t/mol med={ds_rec['sec_per_mol_median']}s mean={ds_rec['sec_per_mol_mean']}s wall={ds_rec['sec_wall']}s",
            flush=True,
        )

    summary["total_wall_s"] = round(time.time() - t_all, 1)
    out_p = Path(args.out_json) if args.out_json else (Path(__file__).resolve().parent / "stage1_oracle_reach.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
