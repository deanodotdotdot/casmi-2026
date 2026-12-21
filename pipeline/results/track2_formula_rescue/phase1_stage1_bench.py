"""Phase 1 of Idea #22: the Stage-1 benchmark of the parent-grounded formula rescue on dev04 (folds 0-4 only).

For each dataset of dev04 and each hide mode (`noref`, `twins`):

  Condition B (the answer deleted): run `formula_rescue_gen.run_formula_rescue_stage1` in mode `both` with wide internal
  caps, keep every candidate with its place in the rescue's own order (parent modcos, then matched peaks), and record
  where the answer is. The covered formulas are the two the Reach v2 evaluation targets (the cube's Condition-A
  `formula_rank`, as `deep_reach_wide.run_dev04_wide_plan` and `virtual_np_stage.compute_wave_d_s4_known_for_dataset`
  read them). The rank window uses the formula ranking with the answer deleted. Parents: the mode's hide list, the
  answer's keys excluded.

  Truly disjoint: for every molecule the rescue reaches, the Reach v2 Stage-1 raw union is generated in the same
  condition and mode with every Reach v2 source (vnp1, vnp2, regio + paired swaps, glyco conjugate + core recomb, mmp
  parent + seed edits), at the production parent thresholds and with raw caps at least as wide as production's (so the
  union is a superset of what Reach v2 hands to Stage 2). A rescue counts as disjoint only when that union lacks the
  answer.

  Condition A (the answer kept): the same rescue, nothing deleted, for the load it adds to every molecule.

Writes `phase1_stage1_bench.json` beside itself; pools and caches go to this checkout's `build/track2_formula_rescue/`.
Reads no CASMI file and no molecule of the `external_check` fold.

  nice -n 10 env NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1 .venv/bin/python -I pipeline/results/track2_formula_rescue/phase1_stage1_bench.py
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula_to_isomer import deep_reach_gen as DRG
from pipeline.formula_to_isomer import formula_rescue_gen as FRG
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import structures
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT

HERE = Path(__file__).resolve().parent
CACHE = OUT / "track2_formula_rescue" / "phase1"
PROCESSES = int(__import__("os").environ.get("RESCUE_PROCESSES", "4"))
CAPS = (1, 2, 3, 4, 6, 8, 12, 16)
CHUNK = 150  # molecules per call: bounds the (candidate parent x query spectrum x reference spectrum) arrays

# Wide internal caps for the benchmark: every candidate is kept and ordered, the caps are applied afterwards.
BENCH_CFG = FRG.FormulaRescueConfig(
    enabled=True, mode=FRG.MODE_BOTH, min_modcos=0.68, min_matched=3, ppm=10.0, rank_lo=3, rank_hi=8,
    families=FRG.ALL_FAMILIES, mmp_top_n_deltas=120, max_parents_per_mol=24, max_raw_per_family=32,
    max_candidates_per_mol=10_000,
)


def _log(msg: str) -> None:
    print(msg, flush=True)


def _sum_stats(acc: dict[str, Any], st: dict[str, Any]) -> None:
    """Add one chunk's stats into the running total (numbers summed, nested dicts recursed, the rest kept)."""
    for k, v in st.items():
        if isinstance(v, bool) or not isinstance(v, (int, float, dict)):
            acc.setdefault(k, v)
        elif isinstance(v, dict):
            if k == "config":
                acc.setdefault(k, v)
            else:
                _sum_stats(acc.setdefault(k, {}), v)
        else:
            acc[k] = acc.get(k, 0) + v


def _cube_top2(base: pd.DataFrame, ds: str) -> dict[str, list[int]]:
    """The cube's Condition-A top-2 formulas per molecule (the Reach v2 dev04 evaluation's `top_formulas`)."""
    b = base[base["dataset"].astype(str) == ds]
    out: dict[str, list[int]] = {}
    for mid, g in b.groupby(b["molecule_id"].astype(str), sort=False):
        seen: list[int] = []
        for fk in g.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
            if int(fk) not in seen:
                seen.append(int(fk))
                if len(seen) >= 2:
                    break
        out[str(mid)] = seen
    return out


def _formula_rankings(ds: str, mols: list[str], idx: Index, truth: dict[str, set[str]]) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Each molecule's formula ranking from `formula_rank/scores.parquet`: Condition A, and Condition B (answer deleted)."""
    sc = pq.read_table(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula_rank" / "scores.parquet",
                       columns=["molecule_id", "formula_key", "llr"]).to_pandas()
    sc["molecule_id"] = sc["molecule_id"].astype(str)
    sc = sc[sc["molecule_id"].isin(set(mols))]
    key_col = idx.table.column("key")
    rank_a: dict[str, list[int]] = {}
    rank_b: dict[str, list[int]] = {}
    for mid, g in sc.groupby("molecule_id", sort=False):
        fk = g["formula_key"].to_numpy(np.uint64)
        llr = g["llr"].to_numpy(np.float64)
        spans = idx.spans(fk)
        n = (spans[:, 1] - spans[:, 0]).astype(np.int64)
        tk = truth.get(mid, set())
        nd = np.zeros(len(n), np.int64)
        for i in np.flatnonzero((n > 0) & (n <= max(1, len(tk)))):
            ks = set(key_col.slice(int(spans[i, 0]), int(n[i])).to_pylist())
            nd[i] = len(ks & tk)
        rank_a[mid] = FRG.condition_safe_formula_ranking(fk, llr, n, None)
        rank_b[mid] = FRG.condition_safe_formula_ranking(fk, llr, n, nd)
    for m in mols:
        rank_a.setdefault(m, [])
        rank_b.setdefault(m, [])
    return rank_a, rank_b


def _seeds(by_mid: dict[str, pd.DataFrame], mols: list[str], del_map: dict[str, set[str]] | None) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for m in mols:
        df_m = by_mid.get(m)
        if df_m is None or df_m.empty:
            out[m] = []
            continue
        if del_map is not None:
            df_m = df_m[~df_m["key"].astype(str).isin(del_map.get(m, set()))]
        out[m] = [
            {"smiles": str(r["smiles"]), "formula_key": int(r["formula_key"]), "rank": i, "score": float(r["score"]), "key": str(r["key"])}
            for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
        ]
    return out


def reach_v2_raw_union_keys(mids, top2, seeds_b, del_map, fs, hidden, ref, pidx, idx, mmp_lib, ms2_ev) -> dict[str, set[str]]:
    """Competition keys of the Reach v2 Stage-1 raw union in Condition B, with raw caps at least production's.

    Production (`deep_reach_stage`, flare_v2 mode): vnp1 parents 12 at modcos 0.50 (24 raw), vnp2 8 at 0.55 (16 raw),
    regio 120 raw + 16 paired per seed, glyco conjugate parents 8 at 0.55 (4 per molecule) + core recomb 4, mmp parents
    12 at 0.50 over the top 120 deltas (4 per molecule, 8 products per parent) + seed edits 4 (12 per seed). Here the
    raw caps are 24 / 24 / 120+32 / 24+32 / 16+16, the parent thresholds are production's.
    """
    mids = list(mids)
    sub_top = {m: top2.get(m, []) for m in mids}
    sub_seed = {m: seeds_b.get(m, []) for m in mids}
    sub_del = {m: del_map[m] for m in mids}
    smis: dict[str, set[str]] = {m: set() for m in mids}
    keys: dict[str, set[str]] = {m: set() for m in mids}

    def _add(rows_by_mol):
        for m, rows in rows_by_mol.items():
            for r in rows:
                if r.get("key"):
                    keys[str(m)].add(str(r["key"]))
                if r.get("smiles"):
                    smis[str(m)].add(str(r["smiles"]))

    p1, _ = VNG.find_grounded_parents(mids, sub_top, fs, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=sub_del,
                                      max_parents_per_mol=12, min_modcos=0.50, min_matched_peaks=2)
    _add(VNG.generate_grounded_virtual_candidates(p1, idx, deleted_keys_by_mol=sub_del, max_virtual_per_mol=24, processes=PROCESSES)[0])
    p2, _ = DRG.find_grounded_2step_parents(mids, sub_top, fs, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=sub_del,
                                            max_parents_per_mol=8, min_modcos=0.55)
    _add(DRG.generate_grounded_2step_candidates(p2, idx, deleted_keys_by_mol=sub_del, max_virtual_per_mol=24, processes=PROCESSES)[0])
    _add(DRG.generate_regio_swap_candidates(sub_seed, idx, deleted_keys_by_mol=sub_del, max_candidates_per_mol=120,
                                            paired_cap_per_seed=32, include_paired=True, key_mode="exact", processes=PROCESSES)[0])
    gp, _ = GR.find_grounded_conjugate_parents(mids, sub_top, fs, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=sub_del,
                                               max_parents_per_mol=8, min_modcos=0.55)
    _add(GR.generate_conjugate_recomb_candidates(gp, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=sub_del,
                                                 max_virtual_per_mol=24, processes=PROCESSES)[0])
    _add(GR.generate_core_recomb_candidates(sub_seed, idx, deleted_keys_by_mol=sub_del, max_candidates_per_mol=32, processes=PROCESSES)[0])
    mp, _ = MEG.find_mmp_grounded_parents(mids, sub_top, fs, ref, pidx, mmp_lib, hidden=hidden, excluded_parent_keys_by_mol=sub_del,
                                          max_parents_per_mol=12, min_modcos=0.50)
    _add(MEG.generate_mmp_parent_edits(mp, idx, mmp_lib, deleted_keys_by_mol=sub_del, max_candidates_per_mol=16, max_products_per_parent=8)[0])
    _add(MEG.generate_mmp_seed_edits(sub_seed, idx, mmp_lib, deleted_keys_by_mol=sub_del, max_candidates_per_mol=16, max_products_per_seed=12)[0])
    # Keys from SMILES too, whatever key form a generator used
    for m in mids:
        for s in smis[m]:
            k = structures.competition_key(s)
            if k:
                keys[m].add(k)
    return keys


def _rows_frame(pool: dict[str, list[dict]], ds: str, cond: str, mode: str) -> pd.DataFrame:
    recs = []
    for m, rows in pool.items():
        for pos, r in enumerate(rows, start=1):
            recs.append({
                "dataset": ds, "condition": cond, "mode": mode, "molecule_id": m, "pos": pos, "key": r["key"], "smiles": r["smiles"],
                "formula_key": int(r["formula_key"]), "family": r["family"], "families": ",".join(r["families"]),
                "parent_key": r["parent_key"], "parent_modcos": float(r["parent_modcos"]), "parent_n_matched": int(r["parent_n_matched"]),
                "n_routes": int(r.get("n_routes", 1)), "best_reaction": r.get("best_reaction", ""), "rescue_mode": r.get("rescue_mode", ""),
                "prior": float(r["prior"]), "source": r["source"],
            })
    cols = ["dataset", "condition", "mode", "molecule_id", "pos", "key", "smiles", "formula_key", "family", "families", "parent_key",
            "parent_modcos", "parent_n_matched", "n_routes", "best_reaction", "rescue_mode", "prior", "source"]
    return pd.DataFrame(recs, columns=cols)


def _sub_pool(df: pd.DataFrame, which: str) -> pd.DataFrame:
    """Rows a single target mode would make: `ii` the rank window's formulas, `i` the parent-delta formulas."""
    if which == "both":
        return df
    if which == "ii":
        return df[df["rescue_mode"].isin([FRG.MODE_RANK_WINDOW, FRG.MODE_BOTH])]
    if which == "i":
        return df[df["rescue_mode"].isin([FRG.MODE_PARENT_DELTA, FRG.MODE_BOTH])]
    raise ValueError(which)


def _cap(df: pd.DataFrame, k: int) -> pd.DataFrame:
    d = df.sort_values(["molecule_id", "pos"], kind="mergesort")
    return d.groupby("molecule_id", sort=False).head(k)


def run_dataset(ds, molecules, base, truth, ref, idx, pidx, mass_index, mmp_lib, modes, log) -> dict[str, Any]:
    mols_all = set(molecules.loc[(molecules["dataset"].astype(str) == ds) & (molecules["fold"].astype(str) != "external_check"), "molecule_id"].astype(str))
    in_base = set(base.loc[base["dataset"].astype(str) == ds, "molecule_id"].astype(str))
    mols = sorted(m for m in mols_all & in_base if truth.get(m))
    if not mols:
        return {}
    del_map = {m: set(truth[m]) for m in mols}
    top2 = _cube_top2(base, ds)
    covered = {m: top2.get(m, []) for m in mols}
    windows = FRG.formula_windows_from_stage(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "formula", mols)
    rank_a, rank_b = _formula_rankings(ds, mols, idx, del_map)
    spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
    fs = VNS.load_flat_spectra(spectra_path, mols)
    ms2_ev = GR.detect_ms2_conjugate_evidence(mols, fs)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", [ds], modes)
    out: dict[str, Any] = {"n_molecules": len(mols), "modes": {}}
    ds_cache = CACHE / ds
    ds_cache.mkdir(parents=True, exist_ok=True)

    for mode in modes:
        res: dict[str, Any] = {}
        frames = {}
        for cond in ("B", "A"):
            pool_p = ds_cache / f"pool_{cond}_{mode}.parquet"
            stat_p = ds_cache / f"stats_{cond}_{mode}.json"
            if pool_p.is_file() and stat_p.is_file():
                frames[cond] = pd.read_parquet(pool_p)
                res[f"stats_{cond}"] = json.loads(stat_p.read_text())
                continue
            t0 = time.time()
            pool: dict[str, list[dict]] = {}
            st: dict[str, Any] = {}
            for c0 in range(0, len(mols), CHUNK):
                chunk = mols[c0 : c0 + CHUNK]
                hid_c, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet", chunk, ref)
                pool_c, st_c = FRG.run_formula_rescue_stage1(
                    chunk, VNS.load_flat_spectra(spectra_path, chunk), ref, pidx, idx, BENCH_CFG,
                    windows_by_mol=windows,
                    ranking_by_mol=rank_b if cond == "B" else rank_a,
                    covered_by_mol=covered,
                    hidden=hid_c,
                    excluded_parent_keys_by_mol=del_map if cond == "B" else None,
                    deleted_keys_by_mol=del_map if cond == "B" else None,
                    mass_index=mass_index, mmp_lib=mmp_lib, ms2_evidence_by_mol=ms2_ev, processes=PROCESSES,
                )
                pool.update(pool_c)
                _sum_stats(st, st_c)
                log(f"    [{ds}/{mode}/{cond}] {min(c0 + CHUNK, len(mols))}/{len(mols)} molecules ({time.time() - t0:.0f}s)")
            # Leak guard, counted: no parent of a rescue candidate is the answer
            n_answer_parent = sum(1 for m, rows in pool.items() for r in rows if cond == "B" and str(r["parent_key"]) in del_map[m])
            st["n_candidates_with_answer_as_parent"] = int(n_answer_parent)
            st["seconds_total"] = round(time.time() - t0, 1)
            df = _rows_frame(pool, ds, cond, mode)
            df.to_parquet(pool_p, index=False)
            stat_p.write_text(json.dumps(st, indent=1, default=str) + "\n")
            frames[cond] = df
            res[f"stats_{cond}"] = st
            log(f"[{ds}/{mode}/{cond}] {len(df):,} rescue candidates on {df['molecule_id'].nunique():,}/{len(mols):,} molecules "
                f"({st['seconds_total']}s; targets {st['n_targets']:,})")

        dfb = frames["B"].copy()
        dfb["is_answer"] = np.array([k in del_map.get(m, ()) for m, k in zip(dfb["molecule_id"], dfb["key"])], dtype=bool)
        hit_mols = sorted(dfb.loc[dfb["is_answer"], "molecule_id"].unique().tolist())

        # Reach v2 raw union on the reached molecules (same condition and mode)
        union_p = ds_cache / f"reach_v2_union_B_{mode}.json"
        if union_p.is_file():
            ucache = {k: set(v) for k, v in json.loads(union_p.read_text()).items()}
        else:
            ucache = {}
        need = [m for m in hit_mols if m not in ucache]
        if need:
            _, by_mid = None, None
            rk_df = pq.read_table(base_dirs[(ds, mode)] / "ranked.parquet").to_pandas()
            by_mid = {str(m): g.sort_values("rank", kind="mergesort") for m, g in rk_df.groupby("molecule_id", sort=False)}
            seeds_b = _seeds(by_mid, need, del_map)
            fs_n = VNS.load_flat_spectra(spectra_path, need)
            hid_n, _ = read_hide(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet", need, ref)
            ev_n = GR.detect_ms2_conjugate_evidence(need, fs_n)
            got = reach_v2_raw_union_keys(need, top2, seeds_b, del_map, fs_n, hid_n, ref, pidx, idx, mmp_lib, ev_n)
            ucache.update(got)
            union_p.write_text(json.dumps({k: sorted(v) for k, v in ucache.items()}) + "\n")
        in_union = {m: bool(ucache.get(m, set()) & del_map[m]) for m in hit_mols}

        # Per-molecule answer place in the rescue order, for each target mode
        per_mode: dict[str, Any] = {}
        for which in ("both", "i", "ii"):
            sub = _sub_pool(dfb, which).sort_values(["molecule_id", "pos"], kind="mergesort").copy()
            sub["pos_mode"] = sub.groupby("molecule_id", sort=False).cumcount() + 1
            ans = sub[sub["is_answer"]].groupby("molecule_id")["pos_mode"].min()
            n_mol_with = int(sub["molecule_id"].nunique())
            row: dict[str, Any] = {
                "reached_uncapped": int(len(ans)),
                "reached_uncapped_disjoint": int(sum(1 for m in ans.index if not in_union.get(m, False))),
                "molecules_with_candidates": n_mol_with,
                "candidates_uncapped": int(len(sub)),
            }
            for k in CAPS:
                reached = [m for m, p in ans.items() if p <= k]
                capped = _cap(sub, k)
                row[f"cap{k}"] = {
                    "reached": len(reached),
                    "reached_disjoint": int(sum(1 for m in reached if not in_union.get(m, False))),
                    "candidates": int(len(capped)),
                    "candidates_per_molecule": round(len(capped) / max(1, len(mols)), 3),
                }
            per_mode[which] = row
        dfa = frames["A"]
        load_a = {}
        for k in CAPS:
            capped = _cap(dfa, k)
            per_mol = capped.groupby("molecule_id").size()
            load_a[f"cap{k}"] = {
                "candidates": int(len(capped)),
                "candidates_per_molecule": round(len(capped) / max(1, len(mols)), 3),
                "molecules_with_any": int(len(per_mol)),
            }
        load_a["uncapped"] = {"candidates": int(len(dfa)), "candidates_per_molecule": round(len(dfa) / max(1, len(mols)), 3),
                              "molecules_with_any": int(dfa["molecule_id"].nunique())}
        reached_rows = []
        for m in hit_mols:
            r = dfb[(dfb["molecule_id"] == m) & dfb["is_answer"]].sort_values("pos").iloc[0]
            reached_rows.append({
                "molecule_id": m, "pos": int(r["pos"]), "family": r["family"], "families": r["families"], "rescue_mode": r["rescue_mode"],
                "parent_modcos": round(float(r["parent_modcos"]), 4), "parent_n_matched": int(r["parent_n_matched"]),
                "best_reaction": r["best_reaction"], "in_reach_v2_raw_union": bool(in_union.get(m, False)),
                "n_rescue_candidates": int((dfb["molecule_id"] == m).sum()),
            })
        res.update({"condition_B": per_mode, "condition_A_load": load_a, "reached": reached_rows,
                    "leak_answer_as_parent": int(res["stats_B"].get("n_candidates_with_answer_as_parent", 0)),
                    "leak_excluded_parent_dropped_after_finder": int(res["stats_B"].get("n_excluded_parent_dropped", 0))})
        out["modes"][mode] = res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="*", default=list(DC.DEV_DATASETS))
    ap.add_argument("--modes", nargs="*", default=["noref", "twins"])
    ap.add_argument("--out-json", type=Path, default=HERE / "phase1_stage1_bench.json")
    args = ap.parse_args(argv)
    DC.assert_no_casmi(args.datasets)
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    _, molecules, base, _ = DC.load_cube(DC.resolve_cube_dir(), channels=[])
    truth = J._load_truth_keys(tuple(args.datasets), base=base)
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    mass_index = FRG.ParentFormulaMassIndex(pidx)
    mmp_lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
    _log(f"Reference {ref.n:,}; parents {pidx.n_parents:,} on {len(mass_index):,} formulas")

    per_ds: dict[str, Any] = {}
    prev = json.loads(args.out_json.read_text()) if args.out_json.is_file() else {}
    for ds in args.datasets:
        t1 = time.time()
        per_ds[ds] = run_dataset(ds, molecules, base, truth, ref, idx, pidx, mass_index, mmp_lib, args.modes, _log)
        _log(f"[{ds}] done in {time.time() - t1:.0f}s")
        rec = dict(prev)
        rec.setdefault("datasets", {})
        rec["datasets"].update(per_ds)
        rec["bench_config"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in BENCH_CFG.__dict__.items()}
        rec["caps"] = list(CAPS)
        rec["casmi_files_read"] = 0
        rec["elapsed_sec_last_run"] = round(time.time() - t0, 1)
        args.out_json.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    _log(f"wrote {args.out_json} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
