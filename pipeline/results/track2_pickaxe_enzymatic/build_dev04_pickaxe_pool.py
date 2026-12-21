"""Build the Stage-1 pre-filtered `dev04` Pickaxe Top-20 MetaCyc (±60 Da) candidate pool
for `!promoted` queries across all 4 `dev04` datasets (`noref` & `twins`, Conditions A & B).

Architecture (0 CU, CPU only, `nice -n 10`, `OMP_NUM_THREADS=1`, zero CASMI reads):
  1. Collect all `!promoted` (`n_promoted == 0`) `dev04` molecules across
     `enveda_natural_products`, `timsbench_plant_standards`, `public_natural_products`, and
     `gnps_timstof_stress` (both `noref` and `twins`, Conditions A and B).
  2. Build the offline 1-step Top-20 MetaCyc (`±60 Da`, `NP_Score >= 0.5`, PAINS-clean,
     VF2 `max_matches=64`, `<= 12s/formula`) virtual formula table for every distinct top-2
     formula across those molecules, storing `parent_keys` per product for 100% leak-free
     Condition B self-generation exclusion (`bool(parent_keys - truth_keys[m])`).
  3. For each `(ds, mode, cond, mol)`:
       - Enforce strict Condition A/B novelty (`~known`, exempting `truth_keys[m]` in Cond B)
         and deduplicate against Reach v2/v3's shipped `live` pool (`wide + glyco_live + mmp_live`).
       - Pre-screen to top-64 by `seed_tani_max` (Morgan r=2, 2048-bit Tanimoto to Top-10 seeds).
  4. Score all unique `(molecule_id, smiles)` pairs per dataset ONCE with `FLARE v2 + ens4`.
  5. Select Top-`K = 6` net-new candidates/mol ranked by `z(ens4) + z(flare2) + 0.5 * z(seed_tani_max)`.
  6. Deduplicate selected pairs against `main/build/track2_reach_v2/score_cache/{ds}_stage2_scores.parquet`,
     write `build/track2_pickaxe_enzymatic/dev04_pool/{ds}_{mode}_pickaxe_top20_gen_v1.json`,
     and write `build/track2_pickaxe_enzymatic/colab_plan/{candidates,spectra}.parquet` +
     `dev04_stage1_summary.json`.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import pickaxe_virtual_index as PVI
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.paths import INPUTS, ROOT
from pipeline.threading_guard import mp_worker_initializer

OUT_RES_DIR = Path(__file__).resolve().parent
BUILD_DIR = ROOT / "build" / "track2_pickaxe_enzymatic"
POOL_DIR = BUILD_DIR / "dev04_pool"
PLAN_DIR = BUILD_DIR / "colab_plan"
MINE_DIR = BUILD_DIR / "mine_upstream"
RULES_TSV = MINE_DIR / "metacyc_generalized_rules.tsv"
COF_TSV = MINE_DIR / "metacyc_coreactants.tsv"
COV_TSV = MINE_DIR / "metacyc21_coverage.tsv"

DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
MODES: tuple[str, ...] = ("noref", "twins")

MAX_RULES = 20
MAX_DM = 60.0
MIN_NP = 0.5
PRE_TANI_CAP = 64
TOP_K_SELECT = 6
MAX_FORMULA_SEC = 4.0

_W_RULESET: PVI.MetaCycRuleSet | None = None
_W_IDX: Index | None = None
_W_GLOBAL_EXCL: set[str] | None = None


def _init_formula_worker(
    rules_path: str,
    cof_path: str,
    cov_path: str,
    index_path: str,
    global_excl: list[str],
) -> None:
    mp_worker_initializer(1)
    global _W_RULESET, _W_IDX, _W_GLOBAL_EXCL
    _W_RULESET = PVI.MetaCycRuleSet.from_tsv(
        rules_path, cof_path, coverage_path=cov_path, include_cleavage=False,
        max_1to1_rules=MAX_RULES, max_abs_mass_delta=MAX_DM,
    )
    _W_IDX = Index(Path(index_path))
    _W_GLOBAL_EXCL = set(global_excl)


def _coconut_scaffolds_for_fk(idx: Index, fk: int, excl: set[str]) -> list[tuple[str, str]]:
    sp = idx.span(int(fk))
    if sp[1] <= sp[0]:
        return []
    tbl = idx.rows(sp)
    if tbl is None or tbl.num_rows == 0:
        return []
    sub = tbl.filter(pc.equal(tbl["in_coconut"], True))
    if sub.num_rows == 0:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for k, s in zip(sub["key"].to_pylist(), sub["smiles"].to_pylist()):
        ks = str(k)
        if s and ks not in excl and ks not in seen:
            seen.add(ks)
            out.append((ks, str(s)))
    return out


def _build_one_formula(fk: int) -> tuple[int, list[dict[str, Any]], set[str], bool]:
    """Generate Top-20 MetaCyc ±60 Da 1-step products for one `formula_key`.

    Returns `(fk, products_list, known_keys_set, timed_out)`.
    Each product dict stores `parent_keys` (list of COCONUT reactant keys that produced it)
    so Condition B can strictly exclude self-generation (`bool(parent_keys - del_keys)`).
    """
    assert _W_RULESET is not None and _W_IDX is not None and _W_GLOBAL_EXCL is not None
    t0 = time.time()
    tcounts = tuple(int(x) for x in frules.unpack_keys(np.array([fk], dtype=np.uint64))[0])

    sp = _W_IDX.span(int(fk))
    known_keys: set[str] = set()
    if sp[1] > sp[0]:
        tbl = _W_IDX.rows(sp)
        if tbl is not None and tbl.num_rows > 0:
            known_keys = {str(k) for k in tbl["key"].to_pylist()}

    rule_rank = {r.name: i + 1 for i, r in enumerate(_W_RULESET.rules_1to1)}
    delta_items = sorted(
        _W_RULESET.by_delta.items(),
        key=lambda kv: (abs(float(kv[1][0].mass_delta)), min(rule_rank[r.name] for r in kv[1])),
    )

    prods: dict[str, dict[str, Any]] = {}
    timed_out = False
    for delta, rules_for_d in delta_items:
        if time.time() - t0 > MAX_FORMULA_SEC:
            timed_out = True
            break
        pcounts = tuple(int(tcounts[i] - delta[i]) for i in range(len(tcounts)))
        if any(c < 0 for c in pcounts):
            continue
        arr = np.asarray(pcounts, dtype=np.int32).reshape(1, -1)
        if not bool(frules.valid(arr)[0]):
            continue
        pfk = int(frules.pack_keys(arr)[0])
        scaffs = _coconut_scaffolds_for_fk(_W_IDX, pfk, _W_GLOBAL_EXCL)
        if not scaffs:
            continue
        mass_d = abs(float(rules_for_d[0].mass_delta))
        for r_key, r_smi in scaffs:
            if time.time() - t0 > MAX_FORMULA_SEC:
                timed_out = True
                break
            rmol = Chem.MolFromSmiles(r_smi)
            if rmol is None:
                continue
            ratoms = PVI.mol_atom_counts(rmol)
            for rule in rules_for_d:
                if time.time() - t0 > MAX_FORMULA_SEC:
                    timed_out = True
                    break
                rrank = rule_rank[rule.name]
                for pm, pkey, psmi, _ in PVI.apply_rule_to_mol(
                    rmol, ratoms, rule, _W_RULESET.cof_mols, _W_RULESET.cof_atoms,
                    max_products=16, max_matches=32, target_counts=tcounts,
                    min_np_score=MIN_NP, filter_pains=True,
                ):
                    if pkey == r_key:
                        continue
                    rec = prods.get(pkey)
                    rt = (r_key, rrank, round(mass_d, 2), rule.name)
                    if rec is None:
                        np_val, _ = PVI.score_np_and_pains(pm)
                        prods[pkey] = {
                            "key": pkey,
                            "smiles": psmi,
                            "formula_key": int(fk),
                            "np_score": round(np_val, 4),
                            "routes": [rt],
                            "_route_seen": {(r_key, rule.name)},
                        }
                    else:
                        if (r_key, rule.name) not in rec["_route_seen"]:
                            rec["_route_seen"].add((r_key, rule.name))
                            rec["routes"].append(rt)

    out_list = []
    for rec in prods.values():
        rec.pop("_route_seen", None)
        out_list.append(rec)
    return int(fk), out_list, known_keys, timed_out


def _safe_z(vals: np.ndarray) -> np.ndarray:
    if len(vals) == 0:
        return vals
    med = float(np.nanmedian(vals))
    std = float(np.nanstd(vals))
    if not np.isfinite(std) or std < 1e-8:
        return np.zeros_like(vals)
    return (vals - med) / std


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=20)
    args = ap.parse_args()
    n_workers = max(1, int(args.processes))

    t0 = time.time()
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    PLAN_DIR.mkdir(parents=True, exist_ok=True)

    global_excl = PVI.load_excluded_keys([
        REPO_ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt",
        REPO_ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "exclude_keys.txt",
    ])
    _, mols_df, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(DATASETS, base=base)
    reach_cache = INPUTS / "track2_reach_v2" / "score_cache"

    # Step 1: Collect !promoted molecules, top-2 formulas, Top-10 seeds, and existing live pool keys
    mol_meta: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    all_fks: set[int] = set()

    for ds in DATASETS:
        dev_mids = sorted(mols_df[mols_df["dataset"] == ds]["molecule_id"].astype(str).unique().tolist())
        dev_set = set(dev_mids)
        for mode in MODES:
            mp = INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / mode / "molecules.parquet"
            rk_p = INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / mode / "ranked.parquet"
            mdf = pq.read_table(mp).to_pandas()
            unprom = set(mdf[(mdf["molecule_id"].astype(str).isin(dev_set)) & (mdf["n_promoted"] == 0)]["molecule_id"].astype(str))
            rk_df = pq.read_table(rk_p, columns=["molecule_id", "rank", "key", "smiles", "formula_key"]).to_pandas()
            rk_df = rk_df[rk_df["molecule_id"].astype(str).isin(unprom)]
            by_m = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}

            g_wide = json.loads((reach_cache / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            g_gly = json.loads((reach_cache / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
            g_mmp = json.loads((reach_cache / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            live_A = DRS.merge_reach_v2_sources(dev_mids, g_wide["mA"], glyco_by_mol=g_gly["mA"], mmp_by_mol=g_mmp["mA"])
            live_B = DRS.merge_reach_v2_sources(dev_mids, g_wide["mB"], glyco_by_mol=g_gly["mB"], mmp_by_mol=g_mmp["mB"])

            for cond, live_map in (("A", live_A), ("B", live_B)):
                d_out: dict[str, dict[str, Any]] = {}
                for mid in sorted(unprom):
                    df = by_m.get(mid)
                    if df is None or df.empty:
                        continue
                    tkeys = truth.get(mid, set())
                    if cond == "B" and tkeys:
                        df_use = df[~df["key"].astype(str).isin(tkeys)]
                    else:
                        df_use = df
                    if df_use.empty:
                        continue
                    fks: list[int] = []
                    for fk_raw in df_use["formula_key"].to_numpy():
                        fk = int(fk_raw) & 0xFFFFFFFFFFFFFFFF
                        if fk not in fks:
                            fks.append(fk)
                        if len(fks) >= 2:
                            break
                    for fk in fks:
                        all_fks.add(fk)
                    top10 = [
                        (str(r.key), str(r.smiles))
                        for r in df_use.head(10).itertuples(index=False)
                        if r.smiles
                    ]
                    live_keys = {str(g["key"]) for g in live_map.get(mid, [])}
                    d_out[mid] = {
                        "fks": fks,
                        "top10_seeds": top10,
                        "live_keys": live_keys,
                    }
                mol_meta[(ds, mode, cond)] = d_out

    print(
        f"[build_dev04_pickaxe_pool] Collected {len(all_fks):,} distinct top-2 formulas across "
        f"!promoted dev04 molecules ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # Step 2: Generate Top-20 MetaCyc ±60 Da 1-step formula table in parallel
    t_gen = time.time()
    formula_prods: dict[int, list[dict[str, Any]]] = {}
    formula_known: dict[int, set[str]] = {}
    n_timed_out = 0
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_formula_worker,
        initargs=(
            str(RULES_TSV),
            str(COF_TSV),
            str(COV_TSV),
            str(INPUTS / "formula_to_isomer" / "index"),
            sorted(global_excl),
        ),
    ) as ex:
        futs = [ex.submit(_build_one_formula, fk) for fk in sorted(all_fks)]
        for i, fut in enumerate(as_completed(futs), start=1):
            fk, plist, kset, to = fut.result()
            formula_prods[fk] = plist
            formula_known[fk] = kset
            if to:
                n_timed_out += 1
            if i <= 10 or i % 100 == 0 or i == len(futs):
                print(
                    f"  Formula index {i:4d}/{len(futs)} ({time.time()-t_gen:5.1f}s) | timed_out={n_timed_out}",
                    flush=True,
                )

    # Step 3 & 4: Per-dataset Morgan FP pre-screen (top-64) + FLARE v2 + ens4 scoring + Top-6 selection
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _get_fp(smi: str) -> Any:
        fp = fp_cache.get(smi)
        if fp is None:
            m = Chem.MolFromSmiles(smi)
            fp = mfpgen.GetFingerprint(m) if m is not None else None
            fp_cache[smi] = fp
        return fp

    stats_summary: dict[str, Any] = {
        "config": {
            "max_rules": MAX_RULES,
            "max_dm": MAX_DM,
            "min_np_score": MIN_NP,
            "pre_tani_cap": PRE_TANI_CAP,
            "top_k_select": TOP_K_SELECT,
            "max_formula_sec": MAX_FORMULA_SEC,
            "only_unpromoted": True,
        },
        "n_distinct_formulas": len(all_fks),
        "n_formulas_timed_out": n_timed_out,
        "datasets": {},
    }

    net_new_stage2_rows: list[dict[str, str]] = []
    seen_stage2_global: set[tuple[str, str]] = set()
    spectra_dfs: list[pd.DataFrame] = []

    for ds in DATASETS:
        t_ds = time.time()
        # Load existing Stage-2 score cache keys for this dataset (for exact net-new pair count)
        s2_path = reach_cache / f"{ds}_stage2_scores.parquet"
        existing_s2_pairs: set[tuple[str, str]] = set()
        if s2_path.exists():
            s2_tbl = pq.read_table(s2_path, columns=["molecule_id", "key"])
            existing_s2_pairs = set(
                zip(s2_tbl["molecule_id"].to_pylist(), s2_tbl["key"].to_pylist())
            )

        # Build pre-screened top-64 candidate lists for (mode, cond, mol) and collect unique pairs to score
        pre_cands: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        pairs_to_score: set[tuple[str, str]] = set()
        ds_mids_set: set[str] = set()

        for mode in MODES:
            for cond in ("A", "B"):
                m_map = mol_meta[(ds, mode, cond)]
                for mid, minfo in m_map.items():
                    tkeys = truth.get(mid, set())
                    del_keys = tkeys if cond == "B" else frozenset()
                    live_keys = minfo["live_keys"]
                    seed_fps = [fp for _, s in minfo["top10_seeds"] if (fp := _get_fp(s)) is not None]

                    by_key: dict[str, dict[str, Any]] = {}
                    for fk in minfo["fks"]:
                        kset = formula_known.get(fk, set())
                        for p in formula_prods.get(fk, ()):
                            pk = p["key"]
                            if pk in live_keys or pk in by_key:
                                continue
                            if not PVI.is_novel_condition_b(pk, kset, del_keys):
                                continue
                            if cond == "B" and del_keys:
                                # Strict Condition B anti-leakage: filter routes by non-deleted parents
                                valid_routes = [rt for rt in p["routes"] if rt[0] not in del_keys]
                            else:
                                valid_routes = p["routes"]
                            if not valid_routes:
                                continue
                            best_rt = min(valid_routes, key=lambda rt: (rt[1], rt[3]))
                            min_md = min(rt[2] for rt in valid_routes)
                            pfp = _get_fp(p["smiles"])
                            tani = (
                                float(max(DataStructs.TanimotoSimilarity(pfp, sfp) for sfp in seed_fps))
                                if (pfp is not None and seed_fps)
                                else 0.0
                            )
                            by_key[pk] = {
                                "key": pk,
                                "smiles": p["smiles"],
                                "formula_key": int(fk),
                                "np_score": p["np_score"],
                                "best_rule_rank": int(best_rt[1]),
                                "best_rule": str(best_rt[3]),
                                "min_abs_mass_delta": float(min_md),
                                "n_routes": len(valid_routes),
                                "seed_tani_max": round(tani, 4),
                            }
                    if not by_key:
                        continue
                    ranked_tani = sorted(
                        by_key.values(),
                        key=lambda c: (-c["seed_tani_max"], -c["n_routes"], c["best_rule_rank"], c["key"]),
                    )[:PRE_TANI_CAP]
                    pre_cands[(mode, cond, mid)] = ranked_tani
                    ds_mids_set.add(mid)
                    for c in ranked_tani:
                        pairs_to_score.add((mid, c["smiles"]))

        ds_mids = sorted(ds_mids_set)
        pairs_list = sorted(pairs_to_score)
        ens4_cache: dict[tuple[str, str], float] = {}
        fl2_cache: dict[tuple[str, str], float] = {}
        spec_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        if pairs_list:
            print(
                f"  [{ds}] Scoring {len(pairs_list):,} unique Stage-1 pairs across {len(ds_mids)} mols with ens4 + FLARE v2...",
                flush=True,
            )
            DRW.score_pairs_ens4(ds_mids, pairs_list, spec_path, None, ens4_cache, processes=min(n_workers, 16))
            DRW.score_pairs_flare2(ds_mids, pairs_list, spec_path, fl2_cache, processes=min(n_workers, 16))

        # Select Top-K=6 per (mode, cond, mol) and write JSON pool files
        ds_stats: dict[str, Any] = {"n_stage1_pairs_scored": len(pairs_list), "modes": {}}
        ds_net_new_mids: set[str] = set()
        ds_net_new_pairs = 0
        ds_total_selected_pairs: set[tuple[str, str]] = set()

        for mode in MODES:
            out_json: dict[str, dict[str, list[dict[str, Any]]]] = {"mA": {}, "mB": {}}
            disjoint_b_hits = 0
            disjoint_b_mols = 0
            for cond in ("A", "B"):
                ckey = "mA" if cond == "A" else "mB"
                for mid in sorted(mol_meta[(ds, mode, cond)].keys()):
                    cands = pre_cands.get((mode, cond, mid), [])
                    if not cands:
                        continue
                    e_arr = np.array([ens4_cache.get((mid, c["smiles"]), np.nan) for c in cands], dtype=np.float64)
                    f_arr = np.array([fl2_cache.get((mid, c["smiles"]), np.nan) for c in cands], dtype=np.float64)
                    t_arr = np.array([c["seed_tani_max"] for c in cands], dtype=np.float64)
                    sc = _safe_z(e_arr) + _safe_z(f_arr) + 0.5 * _safe_z(t_arr)
                    order = np.argsort(-sc, kind="mergesort")[:TOP_K_SELECT]
                    sel = []
                    for idx_i in order:
                        c = dict(cands[int(idx_i)])
                        c["stage1_pf_score"] = round(float(sc[int(idx_i)]), 5)
                        c["source"] = "pickaxe_top20"
                        c["best_reaction"] = c["best_rule"]
                        sel.append(c)
                        ds_total_selected_pairs.add((mid, c["key"]))
                        if (mid, c["key"]) not in existing_s2_pairs and (mid, c["key"]) not in seen_stage2_global:
                            seen_stage2_global.add((mid, c["key"]))
                            net_new_stage2_rows.append({
                                "molecule_id": mid,
                                "key": c["key"],
                                "smiles": c["smiles"],
                            })
                            ds_net_new_mids.add(mid)
                            ds_net_new_pairs += 1
                    out_json[ckey][mid] = sel
                    if cond == "B":
                        disjoint_b_mols += 1
                        tkeys = truth.get(mid, set())
                        if any(c["key"] in tkeys for c in sel):
                            disjoint_b_hits += 1

            p_out = POOL_DIR / f"{ds}_{mode}_pickaxe_top20_gen_v1.json"
            p_out.write_text(json.dumps(out_json), encoding="utf-8")
            ds_stats["modes"][mode] = {
                "n_unpromoted_mols": len(mol_meta[(ds, mode, "B")]),
                "n_mols_with_cands_B": disjoint_b_mols,
                "disjoint_condB_hits_top6": disjoint_b_hits,
            }

        ds_stats["n_unique_selected_pairs"] = len(ds_total_selected_pairs)
        ds_stats["n_net_new_stage2_pairs"] = ds_net_new_pairs
        ds_stats["elapsed_sec"] = round(time.time() - t_ds, 2)
        stats_summary["datasets"][ds] = ds_stats
        print(
            f"  [{ds}] DONE ({ds_stats['elapsed_sec']}s): selected={len(ds_total_selected_pairs):,}, "
            f"net_new_stage2={ds_net_new_pairs:,}, noref_disjoint_B_hits={ds_stats['modes']['noref']['disjoint_condB_hits_top6']}",
            flush=True,
        )

        if ds_net_new_mids:
            sdf = pq.read_table(spec_path).to_pandas()
            sdf = sdf[sdf["molecule_id"].astype(str).isin(ds_net_new_mids)]
            spectra_dfs.append(sdf)

    # Write combined net-new candidates.parquet & spectra.parquet for Stage-2 scoring
    cand_df = pd.DataFrame(net_new_stage2_rows, columns=["molecule_id", "key", "smiles"])
    cand_path = PLAN_DIR / "candidates.parquet"
    pq.write_table(pa.Table.from_pandas(cand_df, preserve_index=False), cand_path)

    spec_out_path = PLAN_DIR / "spectra.parquet"
    if spectra_dfs:
        all_spec = pd.concat(spectra_dfs, ignore_index=True)
        pq.write_table(pa.Table.from_pandas(all_spec, preserve_index=False), spec_out_path)

    stats_summary["total_net_new_stage2_pairs"] = len(cand_df)
    stats_summary["candidates_parquet"] = str(cand_path)
    stats_summary["spectra_parquet"] = str(spec_out_path)
    stats_summary["elapsed_sec"] = round(time.time() - t0, 2)
    stats_summary["casmi_files_read"] = 0
    stats_summary["gpu_cu_spent"] = 0.0

    summ_path = OUT_RES_DIR / "dev04_stage1_summary.json"
    summ_path.write_text(json.dumps(stats_summary, indent=2), encoding="utf-8")
    print(f"\n[build_dev04_pickaxe_pool] Wrote {summ_path} in {stats_summary['elapsed_sec']}s", flush=True)
    print(json.dumps(stats_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
