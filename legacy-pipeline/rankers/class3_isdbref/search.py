"""The analogue searches of this track, written to build/isdbref/:

  measured   tier 2's measured analogues under its class-3 mask, as rankers/class3/dump.py runs them
             (AnalogueScorer.find unchanged, N_ANALOGUES 100): analogues_t2_class3.parquet; with --class1 also tier 1's
             dev molecules under the class-1 mask (the cost proxy): analogues_t1_class1.parquet
  isdb       each molecule's ISDB analogues: predict.scorers.analogue's own kernels (_search, query_bins) and constants on
             the ISDB references (references.Refs through AnalogueIndex), under each molecule's own visible rows
             (hiding.visible_rows), each query spectrum against its own polarity, per ISDB structure its best row over
             the molecule's spectra (AnalogueScorer.analogues' arithmetic), the best ISDB_DEPTH kept:
             isdb_t{tier}_{condition}.parquet (molecule_id, rank, key, sim, cos, ent, dm) and a hiding audit
             isdb_t{tier}_{condition}.json (every list checked against the molecule's hidden keys and radius)

  python -I rankers/class3_isdbref/search.py measured [--class1]
  python -I rankers/class3_isdbref/search.py isdb --tier 2 --condition class3
  python -I rankers/class3_isdbref/search.py isdb --tier 1 --condition exact|r0.7|class1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_isdbref import BUILD, ISDB_DEPTH, cpus, inp  # noqa: E402

COLUMNS = ["molecule_id", "rank", "key", "sim", "cos", "ent", "dm"]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def frame(found: dict) -> pd.DataFrame:
    recs = [(mid, r + 1, k, *v) for mid, an in found.items() for r, (k, v) in enumerate(an.items())]
    return pd.DataFrame(recs, columns=COLUMNS)


def read_lists(path) -> dict:
    """{molecule_id: {key: (sim, cos, ent, dm)} best first} of a list file."""
    d = pd.read_parquet(path).sort_values(["molecule_id", "rank"], kind="stable")
    return {mid: {k: (s, c, e, m) for k, s, c, e, m in zip(g["key"], g["sim"], g["cos"], g["ent"], g["dm"])}
            for mid, g in d.groupby("molecule_id", sort=False)}


# --------------------------------------------------------------------------------------------- the search on any index

def search_one(index, vis: dict, spec: tuple) -> tuple:
    """AnalogueScorer.search with an explicit visibility ({sign: bool over the polarity's sorted rows})."""
    import predict.scorers.analogue as AN
    mz, it, prec, mass, sign = spec
    pol, v = index.pol[sign], vis[sign]
    lo, hi = pol.window(mass)
    if hi <= lo:
        e = np.zeros(0)
        return np.zeros(0, np.int64), e, e, np.zeros(0, np.int64), e
    fb, fw, nb, nw = AN.query_bins(mz, it, prec)
    fb_ok, nb_ok = (fb >= 0) & (fb < pol.n_bins - 1), (nb >= 0) & (nb < pol.n_bins - 1)
    lib = index.lib
    pos, cos, ent, m = AN._search(mz, it, prec, fb[fb_ok], fw[fb_ok].astype(np.float32), nb[nb_ok], nw[nb_ok].astype(np.float32), lo, hi, v,
                                  *pol.f, *pol.nl, pol.rows, pol.prec, lib.off, lib.fm, lib.fi, AN.EXACT_K, AN.MIN_PREFILTER, AN.TOL_DA, AN.LOSS_MIN)
    return pol.rows[pos], cos, ent, m, mass - pol.mass[pos]


def aggregate(index, results: list[tuple], depth: int) -> dict:
    """AnalogueScorer.analogues' arithmetic with `depth` in place of N_ANALOGUES."""
    import predict.scorers.analogue as AN
    if not results:
        return {}
    rows, cos, ent, m, dm = (np.concatenate(v) for v in zip(*results))
    ok = m >= AN.MIN_MATCHED
    rows, cos, ent, dm = rows[ok], cos[ok], ent[ok], dm[ok]
    if len(rows) == 0:
        return {}
    sim = cos if AN.SIM == "cos" else ent
    codes = index.mol_code[rows]
    o = np.lexsort((codes, np.abs(dm), -sim))
    _, first = np.unique(codes[o], return_index=True)
    sel = o[np.sort(first)[:depth]]
    keys = index.mol_keys[codes[sel]]
    return {k: (float(sim[i]), float(cos[i]), float(ent[i]), float(dm[i])) for k, i in zip(keys, sel)}


# ------------------------------------------------------------------------------------------------------------- ISDB

def isdb_lists(refs, index, molecules: dict, visible_of, depth: int = ISDB_DEPTH, threads: int | None = None) -> dict:
    """{molecule_id: its ISDB analogues} for {molecule_id: query spectra (analogue.query_spectra)}, each molecule
    searched under visible_of(molecule_id) (bool over the ISDB rows)."""
    def one(mid):
        v = visible_of(mid)
        vis = {s: np.ascontiguousarray(v[p.rows]) for s, p in index.pol.items()}
        return mid, aggregate(index, [search_one(index, vis, s) for s in molecules[mid]], depth)
    threads = threads or cpus()
    with ThreadPoolExecutor(threads) as ex:
        return dict(ex.map(one, list(molecules)))


def audit(lists: dict, refs, hidden: frozenset, answers: pd.DataFrame, t: float | None) -> dict:
    """Every list against what its molecule must not see: a hidden key, a key whose ISDB row's own InChIKey block is
    hidden, the answer's own metric key, and at a radius any structure at Tanimoto >= t to the answer."""
    from benchmark.class3_radius.core import fp64, tanimoto_one
    ik_of = {}
    for k, ik in zip(refs.molecule_key, refs.ik14):
        ik_of.setdefault(k, set()).add(ik)
    a = answers.set_index("molecule_id")
    bad = {"hidden_key": 0, "hidden_ik14": 0, "own_answer_key": 0, "within_radius": 0}
    for mid, an in lists.items():
        keys = list(an)
        bad["hidden_key"] += sum(k in hidden for k in keys)
        bad["hidden_ik14"] += sum(any(i in hidden for i in ik_of.get(k, ())) for k in keys)
        if mid in a.index:
            bad["own_answer_key"] += sum(k == a.at[mid, "molecule_key"] for k in keys)
            if t is not None and a.at[mid, "fp"] is not None and keys:
                rows = [refs.key_row[k] for k in keys]
                sim = tanimoto_one(fp64(a.at[mid, "fp"][None, :])[0], fp64(refs.fp[rows]))
                bad["within_radius"] += int((sim >= t).sum())
    own = answers["molecule_key"].isin(set(refs.key_smiles)).sum()
    return {"violations": bad, "molecules_whose_answer_has_an_isdb_spectrum": int(own), "pass": not any(bad.values())}


def run_isdb(tier: int, condition: str, depth: int) -> dict:
    from benchmark.baselines import raw_query_rows
    from benchmark.class3_radius.core import fp64, popcount64
    from predict.scorers.analogue import AnalogueIndex, query_spectra
    from rankers.class3_isdbref.hiding import class3_hidden_rows, hidden_keys, visible_rows
    from rankers.class3_isdbref.references import Refs
    t0 = time.time()
    refs = Refs()
    index = AnalogueIndex(refs, log=log)
    if tier == 1:
        from benchmark.class3_radius.structures import answers_t1
        ans = answers_t1()
    else:
        ans = pd.read_parquet(inp(f"build/benchmark/tier{tier}_answers.parquet"), columns=["molecule_id", "molecule_key", "smiles"])
        ans["molecule_id"] = ans["molecule_id"].astype(str)
        ans["fp"] = None
    rows_of = raw_query_rows(tier)
    mols = {m: query_spectra(rows_of.get(m)) for m in ans["molecule_id"]}
    if condition == "class1":
        hidden = frozenset()
        base = np.zeros(refs.n, bool)
    else:
        hidden = hidden_keys(tier)
        base = class3_hidden_rows(refs.molecule_key, refs.ik14, hidden)
    t = float(condition[1:]) if condition.startswith("r") else None
    B = fp64(refs.fp)
    pop = popcount64(B)
    fp_of = dict(zip(ans["molecule_id"], ans["fp"]))
    if t is None:
        vis0 = ~base
        visible_of = lambda mid: vis0  # noqa: E731
    else:
        visible_of = lambda mid: visible_rows(refs, base, fp_of[mid], t, pop, B)  # noqa: E731
    t1 = time.time()
    lists = isdb_lists(refs, index, mols, visible_of, depth)
    df = frame(lists)
    stem = f"isdb_t{tier}_{condition}"
    df.to_parquet(BUILD / f"{stem}.parquet", index=False)
    n = df.groupby("molecule_id").size().reindex(list(mols)).fillna(0)
    rec = {"tier": tier, "condition": condition, "molecules": len(mols), "spectra": int(sum(len(v) for v in mols.values())), "depth": depth,
           "hidden_rows_class3": int(base.sum()), "search_s": round(time.time() - t1, 1),
           "lists": {"median": float(n.median()), "at_depth": int((n >= depth).sum()), "without": int((n == 0).sum())},
           "audit": audit(lists, refs, hidden, ans, t) if condition != "class1" else None, "seconds": round(time.time() - t0, 1)}
    (BUILD / f"{stem}.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(f"{stem}: {json.dumps(rec)}")
    return rec


# --------------------------------------------------------------------------------------------------------- measured

def run_measured(class1: bool) -> dict:
    """Tier 2's measured analogues under its class-3 mask (rankers/class3/dump.py's call), and optionally tier 1's dev
    molecules under the class-1 mask."""
    from benchmark import COMBINED
    from benchmark.baselines import raw_query_rows
    from benchmark.conditions import library_mask
    from predict.scorers import Context, MoleculeInput
    from predict.scorers.analogue import SCORER as ANALOGUE
    from predict.search import Library
    t0 = time.time()
    lib = Library(COMBINED)
    rec = {"library_rows": int(lib.n), "processes": cpus()}
    runs = [(2, "class3", None)]
    if class1:
        from benchmark.class3_radius.structures import answers_t1
        runs.append((1, "class1", list(answers_t1()["molecule_id"])))
    for tier, condition, ids in runs:
        t1 = time.time()
        rows_of = raw_query_rows(tier)
        mols = [MoleculeInput(m, rows_of[m], [], []) for m in (ids if ids is not None else rows_of)]
        visible = library_mask(lib.molecule_key, lib.observation_key, tier, condition)
        ctx = Context("benchmark", library=lib, index=None, visible=visible, processes=cpus(), log=log, key=(tier, condition))
        found = ANALOGUE.find(mols, ctx)
        df = frame(found)
        df.to_parquet(BUILD / f"analogues_t{tier}_{condition}.parquet", index=False)
        rec[f"t{tier}_{condition}"] = {"molecules": len(mols), "visible_rows": int(visible.sum()), "molecules_with_analogues": int(df["molecule_id"].nunique()),
                                       "analogues_median": float(df.groupby("molecule_id").size().median()), "seconds": round(time.time() - t1, 1)}
        log(f"measured t{tier} {condition}: {rec[f't{tier}_{condition}']}")
    rec["seconds"] = round(time.time() - t0, 1)
    (BUILD / "measured.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("measured", "isdb"))
    ap.add_argument("--tier", type=int, default=1)
    ap.add_argument("--condition", nargs="+", default=["exact"])
    ap.add_argument("--class1", action="store_true")
    ap.add_argument("--depth", type=int, default=ISDB_DEPTH)
    a = ap.parse_args()
    BUILD.mkdir(parents=True, exist_ok=True)
    if a.what == "measured":
        run_measured(a.class1)
    else:
        for c in a.condition:
            run_isdb(a.tier, "class3" if (a.tier == 2 or c == "exact") else c, a.depth)


if __name__ == "__main__":
    main()
