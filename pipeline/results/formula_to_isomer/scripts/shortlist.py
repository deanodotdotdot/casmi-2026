"""Each dev molecule's top-20 formulas under the formula scorer: the shortlist the next stage is handed.

The formula stage's decision is that it hands on the 20 formulas the scorer's `llr` ranks first. For a molecule whose
table the scorer read in full (build/formula/scores/peaks_compiled/tier*/scores.parquet, revision 4) that is a sort.
A molecule with more than 10,000 formulas was scored on its answer and a uniform sample of 10,000, so its top 20 is
not in the scores. This script handles those two ways:

  exact      the molecule's whole table is scored here (the same scorer, pipeline/formula_rank/score.py) and the top
             20 read from it. Done where it is cheap: tier 1 below 900 Da, tier 2 below 700 Da (--exact-below).
  estimated  elsewhere (five tier-1 molecules above 900 Da; tier 2 from 700 Da) the answer and every formula of the
             table that has a known structure (pool_formulas.py) are scored exactly, and each one's rank is estimated
             from the uniform sample: 1 + (table size / sample size) x the sampled formulas scoring above it. A formula
             is taken as in the top 20 when that estimate is at most 20. The list is therefore incomplete (top-20
             formulas that are neither sampled nor known are unseen, which a lookup of known isomers does not need)
             and its membership is noisy: at a table of a million formulas one sampled formula stands for a hundred, so "no sampled formula
             above" admits ranks well past 20. --check measures that noise on the molecules scored exactly.

Ties are counted against the answer, as pipeline/results/README.md does: the answer's rank is 1 + the formulas scoring
at least as high. A molecule with no usable spectrum has no order and an empty shortlist.

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/shortlist.py --tier 1 [--processes N] [--check]

Writes build/isomers/shortlist_t<tier>.parquet (molecule_id, formula_key, llr, rank, method, in_top20, is_answer: the
rows with rank <= 20, and the answer's row whatever its rank) and pipeline/results/formula_to_isomer/shortlist_t<tier>.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula.rules import ELEMENTS, pack_keys, parse_formula  # noqa: E402

K = 20
CHUNK = 500
EXACT_BELOW = {1: 900.0, 2: 700.0}
FINAL = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
RESULTS = ROOT / "pipeline" / "results" / "formula_to_isomer"
BUILD = ROOT / "build" / "isomers"


def score_chunk(task):
    mid, j, specs, counts = task
    from pipeline.formula_rank import score as PS
    from pipeline.formula_rank import spectra as F
    tg = F.Targets(F.spectra_of_specs(specs))
    if not tg.n_spectra:
        return mid, j, np.full(len(counts), np.nan, np.float32)
    sc = PS.formula_scores(counts.astype(np.int64), tg)
    return mid, j, sc[:, PS.SCORES.index("llr")].astype(np.float32)


def specs_by_molecule(tier: int, ids: set) -> dict:
    q = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_queries.parquet",
                      columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    q = q[q.molecule_id.isin(ids)]
    return {mid: [(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(p), a)
                  for mz, it, p, a in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct)]
            for mid, g in q.groupby("molecule_id", sort=False)}


def table_rows(tier: int, exact: set, estimated: set, known_keys: np.ndarray) -> dict:
    """{molecule_id: (keys, counts)}: every row of the `exact` molecules; of the `estimated`, the rows whose formula has a known structure."""
    parts = sorted((ROOT / "build" / "formula" / f"tier{tier}" / "formulas").glob("*.parquet"))
    acc: dict = {}
    for p in parts:
        t = pq.read_table(p, columns=["molecule_id", "formula_key"] + list(ELEMENTS))
        d = t.column("molecule_id").combine_chunks().dictionary_encode()
        idx = d.indices.to_numpy()
        names = np.array(d.dictionary.to_pylist(), dtype=object)
        keys = t.column("formula_key").to_numpy().astype(np.uint64)
        counts = np.stack([t.column(e).to_numpy() for e in ELEMENTS], axis=1).astype(np.int16)
        for code in np.unique(idx):
            m = names[code]
            if m not in exact and m not in estimated:
                continue
            sel = np.flatnonzero(idx == code)
            if m in estimated:
                sel = sel[np.isin(keys[sel], known_keys)]
            acc.setdefault(m, []).append((keys[sel], counts[sel]))
    return {m: (np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v])) for m, v in acc.items()}


def rank_full(keys: np.ndarray, llr: np.ndarray, answer_key: int) -> pd.DataFrame:
    """The top K of a fully scored table, and the answer's row: rank = 1 + rows above, ties against the answer."""
    is_ans = keys == np.uint64(answer_key)
    v = np.where(np.isnan(llr), -np.inf, llr.astype(np.float64))
    if not np.isfinite(v).any():
        return pd.DataFrame({"formula_key": keys[is_ans], "llr": llr[is_ans], "rank": np.nan, "in_top20": False, "is_answer": True})
    order = np.lexsort((keys, is_ans, -v))  # by llr descending, the answer last among its ties, then the key
    rank = np.empty(len(keys), np.float64)
    rank[order] = np.arange(1, len(keys) + 1)
    keep = (rank <= K) | is_ans
    return pd.DataFrame({"formula_key": keys[keep], "llr": llr[keep], "rank": rank[keep], "in_top20": rank[keep] <= K, "is_answer": is_ans[keep]})


def rank_estimated(keys: np.ndarray, llr: np.ndarray, answer_key: int, sample_llr: np.ndarray, n_table: int) -> pd.DataFrame:
    """Ranks estimated from the uniform sample (the answer excluded from it): 1 + scale x the sampled formulas above,
    ties counted against the answer only."""
    is_ans = keys == np.uint64(answer_key)
    s = np.sort(sample_llr[~np.isnan(sample_llr)].astype(np.float64))
    if len(s) == 0 or np.isnan(llr).all():
        return pd.DataFrame({"formula_key": keys[is_ans], "llr": llr[is_ans], "rank": np.nan, "in_top20": False, "is_answer": True})
    scale = (n_table - 1) / len(sample_llr)
    v = llr.astype(np.float64)
    above = len(s) - np.searchsorted(s, v, side="right")  # strictly above
    above_or_tied = len(s) - np.searchsorted(s, v, side="left")
    rank = 1.0 + scale * np.where(is_ans, above_or_tied, above)
    rank[np.isnan(v)] = np.inf
    keep = (rank <= K) | is_ans
    return pd.DataFrame({"formula_key": keys[keep], "llr": llr[keep], "rank": rank[keep], "in_top20": rank[keep] <= K, "is_answer": is_ans[keep]})


def git_commit() -> str | None:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=int, required=True, choices=(1, 2))
    ap.add_argument("--processes", type=int, default=max(1, len(os.sched_getaffinity(0)) - 2))
    ap.add_argument("--exact-below", type=float, default=None, help="score a sampled molecule's whole table below this mass (Da)")
    ap.add_argument("--check", action="store_true", help="also run the estimate on the molecules scored exactly and compare")
    args = ap.parse_args()
    tier, t0 = args.tier, time.time()
    exact_below = EXACT_BELOW[tier] if args.exact_below is None else args.exact_below
    sdir = ROOT / "build" / "formula" / "scores" / "peaks_compiled" / f"tier{tier}"
    scores = pq.read_table(sdir / "scores.parquet", columns=["molecule_id", "formula_key", "llr", "is_answer"]).to_pandas()
    mols = pd.read_parquet(sdir / "molecules.parquet").set_index("molecule_id")
    ans = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecular_formula", "exact_mass"]).set_index("molecule_id")
    if tier == 1 and set(mols.index) & set(FINAL.read_text().split()):
        raise RuntimeError("the scores hold final-slice molecules")
    answer_key = {m: int(pack_keys(parse_formula(ans.molecular_formula[m]))[0]) for m in mols.index}
    sampled = [m for m in mols.index if mols.sampled[m]]
    exact = {m for m in sampled if ans.exact_mass[m] < exact_below}
    estimated = set(sampled) - exact
    print(f"tier {tier}: {len(mols):,} scored molecules, {len(sampled)} sampled: {len(exact)} scored in full here (below {exact_below:g} Da), "
          f"{len(estimated)} estimated", flush=True)

    out, by_mol = [], {m: g for m, g in scores.groupby("molecule_id", sort=False)}
    for m in mols.index:
        if m in exact or m in estimated:
            continue
        g = by_mol[m]
        r = rank_full(g.formula_key.to_numpy(np.uint64), g.llr.to_numpy(np.float32), answer_key[m])
        r.insert(0, "molecule_id", m)
        r["method"] = "scored"
        out.append(r)

    check = {}
    if sampled:
        pf = pq.read_table(BUILD / "pool_formulas.parquet", columns=["formula_key", "status"])
        known_keys = np.unique(pf.column("formula_key").to_numpy()[pf.column("status").to_numpy() == 0])
        del pf
        print(f"  {len(known_keys):,} distinct formulas with a known structure [{time.time() - t0:.0f}s]", flush=True)
        rows = table_rows(tier, exact, estimated if not args.check else estimated, known_keys)
        for m in estimated:  # the answer is scored whether or not its formula has a known structure
            k, c = rows.get(m, (np.zeros(0, np.uint64), np.zeros((0, len(ELEMENTS)), np.int16)))
            if np.uint64(answer_key[m]) not in k:
                k = np.r_[k, np.uint64(answer_key[m])]
                c = np.vstack([c, np.asarray(parse_formula(ans.molecular_formula[m]), np.int16)[None, :]])
            rows[m] = (k, c)
        print(f"  rows to score: {sum(len(rows[m][0]) for m in exact):,} (exact), {sum(len(rows[m][0]) for m in estimated):,} (estimated) "
              f"[{time.time() - t0:.0f}s]", flush=True)
        specs = specs_by_molecule(tier, set(sampled))
        tasks = [(m, j, specs.get(m, []), rows[m][1][j:j + CHUNK]) for m in sorted(rows, key=lambda m: -len(rows[m][0]))
                 for j in range(0, len(rows[m][0]), CHUNK)]
        llr = {m: np.full(len(rows[m][0]), np.nan, np.float32) for m in rows}
        with mp.get_context("spawn").Pool(args.processes, maxtasksperchild=200) as pool:
            for n, (m, j, v) in enumerate(pool.imap_unordered(score_chunk, tasks, chunksize=1), 1):
                llr[m][j:j + len(v)] = v
                if n % 500 == 0 or n == len(tasks):
                    print(f"  {n:,}/{len(tasks):,} tasks [{time.time() - t0:.0f}s]", flush=True)
        worst = 0.0  # the stored scores must be reproduced: compare on the stored sample's rows
        for m in exact:
            g = by_mol[m]
            pos = pd.Series(np.arange(len(rows[m][0])), index=rows[m][0])
            mine = llr[m][pos.loc[g.formula_key.to_numpy(np.uint64)].to_numpy()]
            both = ~np.isnan(mine) & ~np.isnan(g.llr.to_numpy())
            if both.any():
                worst = max(worst, float(np.abs(mine[both] - g.llr.to_numpy()[both]).max()))
        check["max_abs_llr_difference_from_stored_scores"] = worst
        for m in exact:
            r = rank_full(rows[m][0], llr[m], answer_key[m])
            r.insert(0, "molecule_id", m)
            r["method"] = "exact"
            out.append(r)
        for m in estimated:
            g = by_mol[m]
            r = rank_estimated(rows[m][0], llr[m], answer_key[m], g.llr.to_numpy(np.float32)[~g.is_answer.to_numpy()], int(mols.n_formulas[m]))
            r.insert(0, "molecule_id", m)
            r["method"] = "estimated"
            out.append(r)
        if args.check and exact:  # the estimate on the molecules whose top 20 is exact: its members that have a known structure, exact against estimated
            agree = []
            for m in exact:
                g = by_mol[m]
                k, v = rows[m][0], llr[m]
                is_known = np.isin(k, known_keys) | (k == np.uint64(answer_key[m]))
                full = rank_full(k, v, answer_key[m])
                est = rank_estimated(k[is_known], v[is_known], answer_key[m], g.llr.to_numpy(np.float32)[~g.is_answer.to_numpy()], int(mols.n_formulas[m]))
                truth = set(full.formula_key[full.in_top20]) & set(k[is_known])
                guess = set(est.formula_key[est.in_top20])
                agree.append({"molecule_id": m, "n_formulas": int(mols.n_formulas[m]), "known_in_exact_top20": len(truth),
                              "known_in_estimated_top20": len(guess), "both": len(truth & guess),
                              "answer_exact": bool(full.in_top20[full.is_answer].any()), "answer_estimated": bool(est.in_top20[est.is_answer].any())})
            a = pd.DataFrame(agree)
            check["estimate_against_exact"] = {
                "molecules": len(a), "table_size_median": float(a.n_formulas.median()), "table_size_max": int(a.n_formulas.max()),
                "known_in_exact_top20_total": int(a.known_in_exact_top20.sum()),
                "known_in_estimated_top20_total": int(a.known_in_estimated_top20.sum()), "in_both_total": int(a.both.sum()),
                "answer_in_top20_exact": int(a.answer_exact.sum()), "answer_in_top20_estimated": int(a.answer_estimated.sum()),
                "answer_calls_agree": int((a.answer_exact == a.answer_estimated).sum())}
            a.to_csv(RESULTS / f"shortlist_check_t{tier}.csv", index=False)

    table = pd.concat(out, ignore_index=True)
    table["formula_key"] = table.formula_key.astype(np.uint64)
    BUILD.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(table, preserve_index=False), BUILD / f"shortlist_t{tier}.parquet", compression="zstd")
    a = table[table.is_answer]
    per = table.groupby("molecule_id").in_top20.sum()
    record = {
        "tier": tier, "k": K, "scores": str(sdir.relative_to(ROOT)), "molecules": int(len(mols)),
        "methods": {k: int(v) for k, v in table.drop_duplicates("molecule_id").method.value_counts().items()},
        "exact_below_da": exact_below, "answer_in_top20": int(a.in_top20.sum()),
        "answer_in_top20_by_method": {k: [int(v.in_top20.sum()), int(len(v))] for k, v in a.groupby("method")},
        "molecules_without_an_order": int((per == 0).sum()), "check": check,
        "seconds_wall": round(time.time() - t0, 1), "processes": args.processes, "git_commit": git_commit(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"shortlist_t{tier}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
