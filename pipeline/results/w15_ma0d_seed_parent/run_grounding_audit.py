"""CPU-only measured-parent coverage for all permitted development pool rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pipeline.paths import INPUTS, OUT
from pipeline.evaluation import catalog, dev04_cube as DC
from pipeline.isomer_rank import parent_shift as PS, seed_parent_grounding as SPG
from pipeline.isomer_rank.reference import Reference
from audit_parent_coverage import DATASETS, ALLOWED_DATASETS, FOLDS, LOCKS, load_dev_molecules, read_pool

_GROUND = None


def ground_query(task):
    """One query per job; all modes stay together so spectral work is shared."""
    mid, mode_rows, qlist, truth = task
    g = _GROUND
    reuse, before_cache, output = {}, {}, {}
    for mode, rows in mode_rows.items():
        patched = []
        for row in rows:
            key = str(row["key"])
            old = str(row.get("best_parent_key") or "")
            token = (key, old)
            if token not in reuse:
                if old not in before_cache:
                    before_cache[old] = old not in g.e180_keys and any(SPG.select_measured_parent(g.ref, old, q,
                        excluded_keys=truth, spectrum_cache=g.spectrum_cache) is not None for q in qlist)
                same = g.ground(row, qlist, excluded_keys=truth)
                cross = g.ground(row, qlist, excluded_keys=truth, cross_adduct=True)
                reuse[token] = bool(before_cache[old] and old != key), same, cross
            before, same, cross = reuse[token]
            for arm, update in ((1, same), (2, cross)):
                patched.append({**row, **update, "arm": arm, "is_answer": key in truth,
                    "baseline_measured": before, "same_adduct_measured": bool(same["has_measured_parent"]),
                    "cross_only": bool(not same["has_measured_parent"] and cross["has_measured_parent"]),
                    "opposite_polarity_only": bool(not same["has_measured_parent"] and cross["has_measured_parent"] and
                        ("neg" if str(cross["selected_parent_adduct"]).endswith("-") else "pos") not in {q["polarity"] for q in qlist})})
        output[mode] = patched
    # Query-dependent spectra are small. Discard old selections to bound memory.
    g.selection_cache.clear()
    g.hash_cache.clear()
    return output


def parallel_dataset(grounder, ds, mids, qmap, truth, workers, outdir):
    global _GROUND
    _GROUND = grounder
    grouped = {mid: {} for mid in mids}
    modes = ("noref_live", "twins_live", "noref_v3")
    for mode in modes:
        df = read_pool(ds, mode, mids, "B")
        for mid, grp in df.groupby("molecule_id", sort=False):
            grouped[str(mid)][mode] = grp.to_dict("records")
    tasks = [(mid, grouped[mid], qmap.get(mid, ()), truth.get(mid, set())) for mid in mids]
    assembled = {mode: [] for mode in modes}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        for i, result in enumerate(pool.map(ground_query, tasks, chunksize=1)):
            for mode, rows in result.items():
                assembled[mode].extend(rows)
            if (i + 1) % 25 == 0:
                print(ds, "queries finished", i+1, "/", len(tasks), flush=True)
    report = {}
    for mode, rows in assembled.items():
        tbl = pa.Table.from_pylist([{**r, "dataset": ds} for r in rows])
        pq.write_table(tbl, outdir / f"{ds}_{mode}_grounded.parquet")
        before = [r for r in rows if r["arm"] == 1]
        after = [r for r in rows if r["arm"] == 2]
        c = dict(pool_rows=len(before), answer_rows=sum(r["is_answer"] for r in before))
        for name, flag, source in (("baseline_measured", "baseline_measured", before),
            ("same_adduct_measured", "has_measured_parent", before), ("cross_adduct_measured", "has_measured_parent", after)):
            c[name] = sum(bool(r[flag]) for r in source)
            c[name + "_answers"] = sum(bool(r[flag] and r["is_answer"]) for r in source)
            c[name + "_fraction"] = c[name] / max(1, c["pool_rows"])
        for flag, name in (("cross_only", "cross_only"), ("opposite_polarity_only", "opposite_polarity_only")):
            c[name + "_rows"] = sum(r[flag] for r in after)
            c[name + "_answers"] = sum(r[flag] and r["is_answer"] for r in after)
        c["MA1B_COVERAGE_GATE"] = "PASS" if c["cross_adduct_measured_fraction"] >= .65 else "FAIL"
        report[f"{ds}/{mode}"] = c
    return report


def queries(dataset, mids):
    # This file contains multiple folds. Filter the already dev-validated IDs inside the read.
    tbl = pq.read_table(DC._spectra_parquet_for(dataset), filters=[("molecule_id", "in", sorted(mids))]).to_pylist()
    out = {}
    for r in tbl:
        add = str(r["adduct"] or "")
        if SPG.carrier_shift(add) is None:
            continue
        mz, w = PS.prep_spectrum(r["ms2_mzs"], r["ms2_normalized_intensities"], precursor_mz=r["precursor_mz"])
        if len(mz):
            out.setdefault(str(r["molecule_id"]), []).append(dict(adduct=add, polarity="neg" if add.endswith("-") else "pos",
                precursor_mz=float(r["precursor_mz"]), mz=mz, w=w))
    return out


def truth_map(dataset, mids):
    ent = catalog.entry(dataset)
    t = pq.read_table(ent["answers"], filters=[("case_id", "in", sorted(mids))], columns=["case_id", "metric_key"]).to_pylist()
    out = {}
    for r in t:
        out.setdefault(str(r["case_id"]), set()).add(str(r["metric_key"]))
    return out


def load_grounder():
    ref = Reference(INPUTS / "isomer_rank/reference")
    table = pq.read_table(INPUTS / "isomer_rank/analogue/structures.parquet", columns=["molecule_key", "smiles"])
    smap = dict(zip(table["molecule_key"].to_pylist(), table["smiles"].to_pylist()))
    for rel in ("track1_w9g_metasci_timstof/metasci_clean.parquet", "w14_t27_extlib_gapfill/extlib_gapfill_0iso.parquet"):
        p = INPUTS / rel
        extra = pq.read_table(p, columns=["molecule_key", "normalized_smiles"])
        smap.update(zip(extra["molecule_key"].to_pylist(), extra["normalized_smiles"].to_pylist()))
        ref = ref.with_extra_parquet(p)
    e180 = frozenset(x.decode() if isinstance(x, bytes) else str(x) for x in np.load(INPUTS / "isomer_rank/e180_only_keys.npy", allow_pickle=False))
    return SPG.ParentGrounder(ref, smap, e180_keys=e180), smap


def main():
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-queries", type=int, default=0)
    ap.add_argument("--datasets", nargs="+", choices=ALLOWED_DATASETS, default=list(DATASETS))
    ap.add_argument("--scope", choices=("dev04", "dev_2_3"), default="dev04")
    ap.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = ap.parse_args()
    start = time.time()
    mols = load_dev_molecules(args.datasets)
    if args.scope == "dev_2_3":
        from pipeline.evaluation import boardsim_ac_data as BAD
        # Sanctioned old-manifest migration: coordinator board post #14. Only the
        # deterministic manifest builder may materialize split assignment metadata.
        manifest = BAD.filter_manifest_by_split(BAD.build_timstof_np_expanded_manifest()[0], "dev_2_3")
        allowed = set(zip(manifest.loc[manifest.in_primary_pool == True, "dataset"].astype(str),
                          manifest.loc[manifest.in_primary_pool == True, "molecule_id"].astype(str)))
        mols = mols.loc[[(str(d), str(m)) in allowed for d, m in zip(mols.dataset, mols.molecule_id)]]
    print("loading permitted measured reference libraries", flush=True)
    grounder, smap = load_grounder()
    print(f"eligible parent structures: {len(grounder.keys)} ({time.time()-start:.1f}s)", flush=True)
    outdir = OUT / "w15_ma0d_seed_parent" / args.scope
    outdir.mkdir(parents=True, exist_ok=True)
    report = {**LOCKS, "scope": args.scope, "pools": {}, "partial": bool(args.limit_queries),
        "structural_analogue_tanimoto_min": 0.5, "exact_seed_identity_available_in_old_pools": False}
    for ds in args.datasets:
        mids = sorted(mols.loc[mols.dataset == ds, "molecule_id"].astype(str))
        if args.limit_queries:
            mids = mids[:args.limit_queries]
        qmap, truth = queries(ds, mids), truth_map(ds, mids)
        if args.workers > 1:
            report["pools"].update(parallel_dataset(grounder, ds, mids, qmap, truth, args.workers, outdir))
            report["elapsed_seconds"] = time.time() - start
            (outdir / "coverage_report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(ds, report["pools"], flush=True)
            continue
        reuse, baseline_cache = {}, {}
        for mode in ("noref_live", "twins_live", "noref_v3"):
            rows = read_pool(ds, mode, mids, "B").to_dict("records")
            counts = {k: 0 for k in ("pool_rows", "answer_rows", "baseline_measured", "baseline_measured_answers",
                "same_adduct_measured", "same_adduct_measured_answers", "cross_adduct_measured", "cross_adduct_measured_answers",
                "cross_only_rows", "cross_only_answers", "opposite_polarity_only_rows", "opposite_polarity_only_answers")}
            patched = []
            for i, row in enumerate(rows):
                mid, key = str(row["molecule_id"]), str(row["key"])
                answer = key in truth.get(mid, ())
                excluded = truth.get(mid, set())
                token = (mid, key, str(row.get("best_parent_key") or ""))
                if token not in reuse:
                    old_key = str(row.get("best_parent_key") or "")
                    btoken = (mid, old_key)
                    if btoken not in baseline_cache:
                        baseline_cache[btoken] = old_key not in grounder.e180_keys and any(SPG.select_measured_parent(grounder.ref, old_key, q,
                            excluded_keys=excluded, spectrum_cache=grounder.spectrum_cache) is not None for q in qmap.get(mid, ()))
                    before = baseline_cache[btoken] and old_key != key
                    same = grounder.ground(row, qmap.get(mid, ()), excluded_keys=excluded)
                    cross = grounder.ground(row, qmap.get(mid, ()), excluded_keys=excluded, cross_adduct=True)
                    reuse[token] = before, same, cross
                before, same, cross = reuse[token]
                sh, ch = bool(same["has_measured_parent"]), bool(cross["has_measured_parent"])
                cross_only = not sh and ch
                cross_pol = "neg" if str(cross["selected_parent_adduct"]).endswith("-") else "pos"
                opposite = cross_only and cross_pol not in {q["polarity"] for q in qmap.get(mid, ())}
                counts["pool_rows"] += 1
                counts["answer_rows"] += int(answer)
                for name, flag in (("baseline_measured", before), ("same_adduct_measured", sh), ("cross_adduct_measured", ch)):
                    counts[name] += int(flag)
                    counts[name + "_answers"] += int(flag and answer)
                counts["cross_only_rows"] += int(cross_only)
                counts["cross_only_answers"] += int(cross_only and answer)
                counts["opposite_polarity_only_rows"] += int(opposite)
                counts["opposite_polarity_only_answers"] += int(opposite and answer)
                for arm, update in ((1, same), (2, cross)):
                    patched.append({**row, **update, "dataset": ds, "arm": arm, "is_answer": answer})
                if i and i % 2000 == 0:
                    print(ds, mode, i, counts, flush=True)
            for name in ("baseline_measured", "same_adduct_measured", "cross_adduct_measured"):
                counts[name + "_fraction"] = counts[name] / max(1, counts["pool_rows"])
            counts["MA1B_COVERAGE_GATE"] = "PASS" if counts["cross_adduct_measured_fraction"] >= 0.65 else "FAIL"
            report["pools"][f"{ds}/{mode}"] = counts
            pq.write_table(pa.Table.from_pylist(patched), outdir / f"{ds}_{mode}_grounded.parquet")
            print(ds, mode, counts, flush=True)
            report["elapsed_seconds"] = time.time() - start
            (outdir / "coverage_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("finished", time.time()-start, flush=True)


if __name__ == "__main__":
    main()
