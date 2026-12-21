"""Stage-1 Pre-Filtering Kill-Test for Wave 7 Idea #33 (Pickaxe MetaCyc 1-step COCONUT & Arm A).

Directly answers the kill-test gate exception in #20 and #36:
  - When Arm B1 (1-step MetaCyc COCONUT) or Arm A (seed/parent-grounded) generates >= 3/18
    `not_generated` answers on `a2_18` (`prof_21`) with >500 raw decoys/formula, does Stage-1
    pre-filtering (`FLARE v2 + ens4` + `seed_tani_max`) cleanly select >= 3/18 exact IK14
    answers into `K <= 6` candidates/mol on `!promoted` queries?
  - Also measures rule-subset & NP_Score sweeps (top-20 / top-50 / top-100 / all 763 rules;
    `NP_Score >= 0.5` vs `>= 1.0`) for exact per-formula decoy count vs recall.

Strictly zero CASMI reads; 0 CU (CPU only, `nice -n 10`, `OMP_NUM_THREADS=1`).
"""
from __future__ import annotations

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
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.paths import INPUTS, ROOT
from pipeline.threading_guard import mp_worker_initializer

OUT_DIR = Path(__file__).resolve().parent
MINE_DIR = ROOT / "build" / "track2_pickaxe_enzymatic" / "mine_upstream"
RULES_TSV = MINE_DIR / "metacyc_generalized_rules.tsv"
COF_TSV = MINE_DIR / "metacyc_coreactants.tsv"
COV_TSV = MINE_DIR / "metacyc21_coverage.tsv"

_W_RULESET: PVI.MetaCycRuleSet | None = None
_W_IDX: Index | None = None
_W_GLOBAL_EXCL: set[str] | None = None
_W_MFPGEN: Any = None


def _init_worker(
    rules_path: str,
    cof_path: str,
    cov_path: str,
    index_path: str,
    global_excl: list[str],
    max_rules: int | None,
    max_dm: float,
) -> None:
    mp_worker_initializer(1)
    global _W_RULESET, _W_IDX, _W_GLOBAL_EXCL, _W_MFPGEN
    _W_RULESET = PVI.MetaCycRuleSet.from_tsv(
        rules_path, cof_path, coverage_path=cov_path, include_cleavage=False,
        max_1to1_rules=max_rules, max_abs_mass_delta=max_dm,
    )
    _W_IDX = Index(Path(index_path))
    _W_GLOBAL_EXCL = set(global_excl)
    _W_MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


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


def _known_keys_for_fk(idx: Index, fk: int) -> set[str]:
    sp = idx.span(int(fk))
    if sp[1] <= sp[0]:
        return set()
    tbl = idx.rows(sp)
    if tbl is None or tbl.num_rows == 0:
        return set()
    return {str(k) for k in tbl["key"].to_pylist()}


def _gen_b1_candidates_for_mol(task: dict[str, Any]) -> dict[str, Any]:
    """Generate 1-step MetaCyc COCONUT candidates for one molecule, computing `seed_tani_max`,
    `best_rule_rank` (by MetaCyc coverage), `np_score`, `pains_clean`, and `n_routes`."""
    assert _W_RULESET is not None and _W_IDX is not None and _W_GLOBAL_EXCL is not None and _W_MFPGEN is not None
    t0 = time.time()
    mid = task["molecule_id"]
    tkeys = set(task["truth_keys"])
    tcounts = tuple(int(x) for x in task["target_counts"])
    tfk = int(task["target_fk"])
    excl = _W_GLOBAL_EXCL | tkeys
    known_keys = _known_keys_for_fk(_W_IDX, tfk)

    # Precompute Morgan FPs for Top-10 Condition B seeds
    seed_fps = []
    for _, ssmi in task["top10_seeds"]:
        sm = Chem.MolFromSmiles(ssmi)
        if sm is not None:
            seed_fps.append(_W_MFPGEN.GetFingerprint(sm))

    # Map rule name -> 1-based coverage rank
    rule_rank = {r.name: i + 1 for i, r in enumerate(_W_RULESET.rules_1to1)}

    # Sort deltas by (abs(mass_delta), best_rule_rank) so high-priority rules run first
    # Enforce <= 20s per-molecule wall-clock budget (prevents any single large polyphenol from stalling)
    MAX_MOL_SEC = 20.0
    timed_out = False
    delta_items = sorted(
        _W_RULESET.by_delta.items(),
        key=lambda kv: (abs(float(kv[1][0].mass_delta)), min(rule_rank[r.name] for r in kv[1])),
    )

    cands: dict[str, dict[str, Any]] = {}
    for delta, rules_for_d in delta_items:
        if time.time() - t0 > MAX_MOL_SEC:
            timed_out = True
            break
        pcounts = tuple(int(tcounts[i] - delta[i]) for i in range(len(tcounts)))
        if any(c < 0 for c in pcounts):
            continue
        arr = np.asarray(pcounts, dtype=np.int32).reshape(1, -1)
        if not bool(frules.valid(arr)[0]):
            continue
        pfk = int(frules.pack_keys(arr)[0])
        scaffs = _coconut_scaffolds_for_fk(_W_IDX, pfk, excl)
        if not scaffs:
            continue
        mass_d = abs(float(rules_for_d[0].mass_delta))
        for r_key, r_smi in scaffs:
            if time.time() - t0 > MAX_MOL_SEC:
                timed_out = True
                break
            rmol = Chem.MolFromSmiles(r_smi)
            if rmol is None:
                continue
            ratoms = PVI.mol_atom_counts(rmol)
            for rule in rules_for_d:
                rrank = rule_rank[rule.name]
                for pm, pkey, psmi, _ in PVI.apply_rule_to_mol(
                    rmol, ratoms, rule, _W_RULESET.cof_mols, _W_RULESET.cof_atoms,
                    max_products=24, max_matches=64, target_counts=tcounts,
                ):
                    if pkey == r_key:
                        continue
                    if not PVI.is_novel_condition_b(pkey, known_keys, tkeys):
                        continue
                    rec = cands.get(pkey)
                    if rec is None:
                        np_val, p_clean = PVI.score_np_and_pains(pm)
                        if not p_clean or np_val < 0.5:
                            continue
                        if seed_fps:
                            pfp = _W_MFPGEN.GetFingerprint(pm)
                            tani_max = float(max(DataStructs.TanimotoSimilarity(pfp, sfp) for sfp in seed_fps))
                        else:
                            tani_max = 0.0
                        cands[pkey] = {
                            "key": pkey,
                            "smiles": psmi,
                            "np_score": round(np_val, 4),
                            "seed_tani_max": round(tani_max, 4),
                            "best_rule_rank": rrank,
                            "best_rule": rule.name,
                            "min_abs_mass_delta": round(mass_d, 2),
                            "n_routes": 1,
                            "is_answer": pkey in tkeys,
                        }
                    else:
                        rec["n_routes"] += 1
                        if rrank < rec["best_rule_rank"]:
                            rec["best_rule_rank"] = rrank
                            rec["best_rule"] = rule.name
                        if mass_d < rec["min_abs_mass_delta"]:
                            rec["min_abs_mass_delta"] = round(mass_d, 2)

    return {
        "molecule_id": mid,
        "dataset": task["dataset"],
        "is_a2_18": task["is_a2_18"],
        "is_promoted_noref": task["is_promoted_noref"],
        "formula": task["formula"],
        "timed_out": timed_out,
        "candidates": list(cands.values()),
        "elapsed_sec": round(time.time() - t0, 2),
    }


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
    ap.add_argument("--max-rules", type=int, default=None)
    ap.add_argument("--max-dm", type=float, default=200.0)
    ap.add_argument("--processes", type=int, default=12)
    ap.add_argument("--out", type=str, default="stage1_prefilter_killtest.json")
    args = ap.parse_args()

    t0 = time.time()
    print(
        f"[stage1_prefilter_killtest] Building 21 timsTOF not_generated tasks "
        f"(max_rules={args.max_rules}, max_dm={args.max_dm}, processes={args.processes})...",
        flush=True,
    )
    global_excl = PVI.load_excluded_keys([
        REPO_ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt",
        REPO_ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "exclude_keys.txt",
    ])
    datasets = ("enveda_natural_products", "timsbench_plant_standards")
    _, mols_df, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(datasets, base=base)
    o18 = json.loads((REPO_ROOT / "pipeline" / "results" / "track2_mmp2_neg_grounding" / "oracle_18_diagnosis.json").read_text())

    target_mids_by_ds = {
        ds: [m["molecule_id"] for m in o18["datasets"][ds]["molecules"]]
        for ds in datasets
    }

    # Load answers + check a2_18 + check promoted_noref + top10 Condition B seeds
    b_env = base[base["dataset"] == "enveda_natural_products"]
    tasks: list[dict[str, Any]] = []
    for ds in datasets:
        mids = target_mids_by_ds[ds]
        adf = pq.read_table(sorted((INPUTS / "evaluation" / ds).glob("*/answers.parquet"))[-1]).to_pandas()
        rk_df = pq.read_table(INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "ranked.parquet").to_pandas()
        mol_df = pq.read_table(INPUTS / "frozen_baselines" / "wave_d_s4_t1a" / ds / "noref" / "molecules.parquet").to_pandas()
        prom_map = {}
        if "library_promoted" in mol_df.columns:
            prom_map = dict(zip(mol_df["molecule_id"].astype(str), mol_df["library_promoted"].astype(bool)))
        elif "promoted" in mol_df.columns:
            prom_map = dict(zip(mol_df["molecule_id"].astype(str), mol_df["promoted"].astype(bool)))

        by_m = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
        want = set(mids)
        ans_rows = {}
        for r in adf.itertuples(index=False):
            mid = str(getattr(r, "case_id", getattr(r, "molecule_id", "")))
            if mid in want:
                ans_rows[mid] = r

        for mid in mids:
            r = ans_rows[mid]
            smi = str(getattr(r, "answer_smiles", getattr(r, "smiles", "")) or "")
            m = Chem.MolFromSmiles(smi)
            cvec = PVI.mol_neutral_counts_vec(m)
            fk = PVI.counts_to_formula_key(cvec)
            tkeys = truth.get(mid, set())
            excl = global_excl | tkeys
            df = by_m.get(mid)
            top10 = []
            if df is not None and not df.empty:
                dfb = df[~df["key"].astype(str).isin(excl)].head(10)
                top10 = [(str(x.key), str(x.smiles)) for x in dfb.itertuples(index=False) if x.smiles]
            is_a2 = True
            if ds == "enveda_natural_products":
                bm = b_env[b_env["molecule_id"] == mid]
                fks_b = list(dict.fromkeys(bm.sort_values("formula_rank")["formula_key"].astype(int).tolist()))[:2]
                is_a2 = fk in fks_b
            tasks.append({
                "molecule_id": mid,
                "dataset": ds,
                "is_a2_18": is_a2,
                "is_promoted_noref": bool(prom_map.get(mid, False)),
                "formula": str(getattr(r, "formula", "") or ""),
                "truth_keys": sorted(tkeys),
                "target_counts": cvec,
                "target_fk": fk,
                "top10_seeds": top10,
            })

    n_workers = min(21, int(args.processes))
    print(f"[stage1_prefilter_killtest] Running Arm B1 on 21 mols across {n_workers} workers...", flush=True)
    gen_rows: list[dict[str, Any]] = []
    ctx = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(
            str(RULES_TSV),
            str(COF_TSV),
            str(COV_TSV),
            str(INPUTS / "formula_to_isomer" / "index"),
            sorted(global_excl),
            args.max_rules,
            float(args.max_dm),
        ),
    ) as ex:
        futs = [ex.submit(_gen_b1_candidates_for_mol, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            gen_rows.append(res)
            n_c = len(res["candidates"])
            hit = any(c["is_answer"] for c in res["candidates"])
            print(f"  {res['molecule_id']} ({res['formula']}, {res['elapsed_sec']}s): n_filt={n_c}, hit={hit}, prom={res['is_promoted_noref']}", flush=True)
    gen_rows.sort(key=lambda r: (r["dataset"], r["molecule_id"]))

    # Rule-subset & NP_Score decoy sweep (before Stage-1 neural scoring)
    sweeps = {}
    for max_rr in (20, 50, 100, 200, 763):
        for min_np in (0.5, 1.0):
            for max_dm in (60.0, 200.0):
                key_s = f"top{max_rr}_np{min_np}_dm{int(max_dm)}"
                for cohort_name, subset in [("a2_18", [r for r in gen_rows if r["is_a2_18"]]), ("prof_21", gen_rows)]:
                    hits = 0
                    decs = []
                    for r in subset:
                        sub_c = [
                            c for c in r["candidates"]
                            if c["best_rule_rank"] <= max_rr and c["np_score"] >= min_np and c["min_abs_mass_delta"] <= max_dm
                        ]
                        if any(c["is_answer"] for c in sub_c):
                            hits += 1
                        decs.append(len(sub_c))
                    arr = np.asarray(decs, dtype=np.float64)
                    sweeps.setdefault(cohort_name, {})[key_s] = {
                        "recall": hits,
                        "n": len(subset),
                        "median_decoys": round(float(np.median(arr)), 1),
                        "mean_decoys": round(float(np.mean(arr)), 1),
                        "p90_decoys": round(float(np.percentile(arr, 90)), 1),
                        "max_decoys": int(np.max(arr)),
                        "frac_le_500": round(float(np.mean(arr <= 500)), 4),
                    }

    # Now score top-256 by `seed_tani_max` (or all if <= 256) per molecule with FLARE v2 + ens4!
    # Also check how many hits survive top-64 / top-128 / top-256 by `seed_tani_max`!
    PRE_CAP = 256
    for ds in datasets:
        ds_rows = [r for r in gen_rows if r["dataset"] == ds]
        ds_mids = [r["molecule_id"] for r in ds_rows]
        pairs: list[tuple[str, str]] = []
        for r in ds_rows:
            # Sort candidates by seed_tani_max descending, keep top PRE_CAP for neural scoring
            sc = sorted(r["candidates"], key=lambda c: (-c["seed_tani_max"], -c["n_routes"], c["key"]))
            r["pre_scored_cands"] = sc[:PRE_CAP]
            for c in r["pre_scored_cands"]:
                pairs.append((r["molecule_id"], c["smiles"]))
        if not pairs:
            continue
        spec_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        ens4_cache: dict[tuple[str, str], float] = {}
        fl2_cache: dict[tuple[str, str], float] = {}
        print(f"  [{ds}] Scoring {len(pairs):,} (mol, smiles) pairs with ens4 + FLARE v2...", flush=True)
        t_sc = time.time()
        DRW.score_pairs_ens4(ds_mids, pairs, spec_path, None, ens4_cache, processes=n_workers)
        DRW.score_pairs_flare2(ds_mids, pairs, spec_path, fl2_cache, processes=n_workers)
        print(f"  [{ds}] Scored in {time.time()-t_sc:.1f}s", flush=True)
        for r in ds_rows:
            mid = r["molecule_id"]
            cands = r["pre_scored_cands"]
            if not cands:
                continue
            e_arr = np.array([ens4_cache.get((mid, c["smiles"]), np.nan) for c in cands], dtype=np.float64)
            f_arr = np.array([fl2_cache.get((mid, c["smiles"]), np.nan) for c in cands], dtype=np.float64)
            t_arr = np.array([c["seed_tani_max"] for c in cands], dtype=np.float64)
            ez = _safe_z(e_arr)
            fz = _safe_z(f_arr)
            tz = _safe_z(t_arr)
            for i, c in enumerate(cands):
                c["ens4"] = round(float(e_arr[i]), 5) if np.isfinite(e_arr[i]) else None
                c["flare2"] = round(float(f_arr[i]), 5) if np.isfinite(f_arr[i]) else None
                c["score_s1_neural"] = round(float(ez[i] + fz[i]), 5)
                c["score_s1_neural_tani"] = round(float(ez[i] + fz[i] + 0.5 * tz[i]), 5)

    # Evaluate Top-K recall across K = [1, 2, 4, 6, 10, 16, 24, 64, 256]
    ranking_modes = {
        "seed_tani_max": lambda c: (c["seed_tani_max"], c["n_routes"]),
        "flare2_plus_ens4": lambda c: (c.get("score_s1_neural", -1e9), c["seed_tani_max"]),
        "flare2_ens4_plus_0.5tani": lambda c: (c.get("score_s1_neural_tani", -1e9), c["seed_tani_max"]),
    }
    topk_summary: dict[str, Any] = {}
    for cohort_name, subset in [
        ("a2_18_all", [r for r in gen_rows if r["is_a2_18"]]),
        ("a2_18_unpromoted", [r for r in gen_rows if r["is_a2_18"] and not r["is_promoted_noref"]]),
        ("prof_21_all", gen_rows),
        ("prof_21_unpromoted", [r for r in gen_rows if not r["is_promoted_noref"]]),
    ]:
        topk_summary[cohort_name] = {"n": len(subset), "raw_b1_hits": sum(1 for r in subset if any(c["is_answer"] for c in r["candidates"]))}
        for mname, keyfn in ranking_modes.items():
            rec_at_k = {}
            for K in (1, 2, 4, 6, 10, 16, 24, 64, 256):
                hits_k = 0
                for r in subset:
                    pool = r["candidates"] if mname == "seed_tani_max" else r.get("pre_scored_cands", [])
                    ranked = sorted(pool, key=keyfn, reverse=True)[:K]
                    if any(c["is_answer"] for c in ranked):
                        hits_k += 1
                rec_at_k[f"top_{K}"] = hits_k
            topk_summary[cohort_name][mname] = rec_at_k

    # Per-hit diagnostic table
    hit_details = []
    for r in gen_rows:
        ans_all = [c for c in r["candidates"] if c["is_answer"]]
        if not ans_all:
            continue
        ans = ans_all[0]
        # Compute ranks under each mode
        ranks = {}
        for mname, keyfn in ranking_modes.items():
            pool = r["candidates"] if mname == "seed_tani_max" else r.get("pre_scored_cands", [])
            ranked = sorted(pool, key=keyfn, reverse=True)
            rk = next((i + 1 for i, c in enumerate(ranked) if c["is_answer"]), None)
            ranks[mname] = rk
        hit_details.append({
            "molecule_id": r["molecule_id"],
            "dataset": r["dataset"],
            "is_a2_18": r["is_a2_18"],
            "is_promoted_noref": r["is_promoted_noref"],
            "formula": r["formula"],
            "n_total_b1_filt": len(r["candidates"]),
            "best_rule": ans["best_rule"],
            "best_rule_rank": ans["best_rule_rank"],
            "min_abs_mass_delta": ans["min_abs_mass_delta"],
            "n_routes": ans["n_routes"],
            "np_score": ans["np_score"],
            "seed_tani_max": ans["seed_tani_max"],
            "ranks": ranks,
        })

    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "pre_cap_by_seed_tani": PRE_CAP,
        "casmi_files_read": 0,
        "gpu_cu_spent": 0.0,
        "decoy_sweeps": sweeps,
        "topk_stage1_recall": topk_summary,
        "hit_details": hit_details,
    }
    out_path = OUT_DIR / args.out
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[stage1_prefilter_killtest] Wrote {out_path} in {out['elapsed_sec']}s", flush=True)
    print(json.dumps({"topk_stage1_recall": topk_summary, "hit_details": hit_details}, indent=2), flush=True)


if __name__ == "__main__":
    main()
