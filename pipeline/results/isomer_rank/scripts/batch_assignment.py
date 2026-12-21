"""Each structure is the answer of at most one molecule of a run (the experiment of 18 November 2026, branch
exp-batch-assignment): the counts of query molecules that share their first structure with another query of the same
run, and a second pass over the run's final scores that uses the rule, off by default.

The base is the vendor set (ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable), library off,
its first 100 candidates per molecule with their final scores; the board-like order puts formula-only's library hits
(twins hidden, or every reference of the answer hidden for "no reference left") first, then the library-off order, as
pipeline_readings.py assembles every set. A key is the first block of the InChIKey.

    count                 the conflicts per dataset (step 1)
    dev                   the variants on the development folds (step 3)
    guard                 the chosen variant on GNPS timsTOF stress's guard sample (read, never fitted on)
    external              the chosen variant on CASMI 2022 transfer and CASMI 2017, once (step 4); --check reads only the
                          default and the vendor set, to check the harness against the recorded readings
    premise-false         the chosen variant on runs that hold a tenth of their molecules twice (step 5)
    run-size              the share of molecules in a conflict against the size of the run, and the pass's seconds (step 5)

Page: pipeline/results/isomer_rank/batch_assignment.md. Record: batch_assignment.json beside it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

VIEW = "up_to_3_spectra"
CUT = 25
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
DEFAULT = "ranker-glacier-fragments-analogues"
BASE_TREE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")  # the default's runs
COMBINED_TREE = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")  # the vendor set's external runs
OWN_RUNS = ROOT / "build" / "batch_assignment" / "runs"  # the vendor set's development runs (batch_assignment_runs.py)
OUT = ROOT / "build" / "batch_assignment"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
VENDOR_DIR = "isomer_rank_ranker_mean_of_three_glacier_fragments_substructure_npshare_before_obtainable__set_nolib"
DEFAULT_DIR = "isomer_rank_ranker_glacier_fragments_analogues_nolib"


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def vendor_ranked(ds: str) -> pd.DataFrame:
    p = COMBINED_TREE / ds / VIEW / VENDOR_DIR / "ranked.parquet" if ds in EXTERNAL else OWN_RUNS / ds / "ranked.parquet"
    return pq.read_table(p, columns=["molecule_id", "rank", "key", "formula_key", "score"]).to_pandas().sort_values(["molecule_id", "rank"])


def default_ranked(ds: str) -> pd.DataFrame:
    p = BASE_TREE / ds / VIEW / DEFAULT_DIR / "ranked.parquet"
    return pq.read_table(p, columns=["molecule_id", "rank", "key", "formula_key", "score"]).to_pandas().sort_values(["molecule_id", "rank"])


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(BASE_TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id")}


def molecules(ds: str) -> pd.DataFrame:
    """The reading's molecules with the strata's flags (combined.py's definitions)."""
    d = pd.read_parquet(BASE_TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def answers(ds: str) -> dict:
    from pipeline.evaluation import catalog
    return catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()


class Run:
    """One dataset's run: per molecule its library-off keys and scores (first 100), and its promoted keys under a condition."""

    def __init__(self, ds: str, ranked: pd.DataFrame, cond: str = "twins", members=None):
        self.ds = ds
        if members is not None:
            ranked = ranked[ranked.molecule_id.isin(set(members))]
        self.mols = list(dict.fromkeys(ranked.molecule_id))
        g = ranked.groupby("molecule_id", sort=False)
        self.keys = {m: x.key.to_numpy() for m, x in g}
        self.scores = {m: x.score.to_numpy(float) for m, x in g}
        self.formula = {m: x.formula_key.to_numpy() for m, x in g}
        self.prom = {} if cond == "nolib" else {m: v for m, v in promoted(ds, cond).items() if m in self.keys}

    def board(self, order: dict) -> dict:
        """Board-like lists: promoted keys first, then the given library-off order (a list of keys per molecule)."""
        out = {}
        for m in self.mols:
            p = self.prom.get(m, [])
            ps = set(p)
            out[m] = p + [k for k in order[m] if k not in ps]
        return out

    def base_order(self) -> dict:
        return {m: list(self.keys[m]) for m in self.mols}


def places(lists: dict, acc: dict, mols) -> np.ndarray:
    out = []
    for m in mols:
        a = acc.get(m, set())
        L = lists.get(m, [])
        j = next((i for i, k in enumerate(L) if k in a), None)
        out.append(j + 1 if j is not None else np.inf)
    return np.asarray(out, float)


def rr(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(p <= CUT, 1.0 / np.where(np.isfinite(p), p, 1), 0.0)


def boot(diff, n=2000, seed=0):
    diff = np.asarray(diff, float)
    if len(diff) == 0:
        return (np.nan, np.nan)
    g = np.random.default_rng(seed)
    m = diff[g.integers(0, len(diff), (n, len(diff)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------------------------------------------ step 1: count

def conflicts(run: Run, lists: dict, acc: dict) -> dict:
    """The run's molecules that share their first key with another molecule, and that share their first formula; for
    the groups that share a first key, how many of each group hold the answer first."""
    first = {m: L[0] for m, L in lists.items() if L}
    ff = {m: run.formula[m][0] for m in run.mols if len(run.formula[m])}
    by_key, by_f = {}, {}
    for m, k in first.items():
        by_key.setdefault(k, []).append(m)
    for m, f in ff.items():
        by_f.setdefault(f, []).append(m)
    in_key = {m for g in by_key.values() if len(g) > 1 for m in g}
    in_f = {m for g in by_f.values() if len(g) > 1 for m in g}
    groups = [g for g in by_key.values() if len(g) > 1]
    right = [sum(1 for m in g if first[m] in acc.get(m, set())) for g in groups]
    sizes = [len(g) for g in groups]
    pairs = [(s, r) for s, r in zip(sizes, right) if s == 2]
    return {"molecules": len(run.mols), "share_first_key": len(in_key), "share_first_key_pct": round(100 * len(in_key) / max(1, len(run.mols)), 1),
            "share_first_formula": len(in_f), "share_first_formula_pct": round(100 * len(in_f) / max(1, len(run.mols)), 1),
            "groups": len(groups), "group_sizes": dict(pd.Series(sizes).value_counts().sort_index().astype(int)) if sizes else {},
            "pairs_exactly_one_right": sum(1 for s, r in pairs if r == 1), "pairs_both_right": sum(1 for s, r in pairs if r == 2),
            "pairs_neither_right": sum(1 for s, r in pairs if r == 0),
            "groups_none_right": sum(1 for r in right if r == 0), "groups_one_right": sum(1 for r in right if r == 1),
            "groups_two_or_more_right": sum(1 for r in right if r >= 2), "molecules_in_groups_right": int(sum(right)),
            "in_key": sorted(in_key)}


def duplicates(ds: str, mols) -> dict:
    """Answers held by more than one molecule id of the run: then the rule is false there."""
    from pipeline.evaluation import catalog
    a = catalog.answers(ds)
    a = a[a.case_id.isin(set(mols))]
    k = a.groupby("metric_key").case_id.nunique()
    dup = k[k > 1]
    return {"answer_keys": int(len(k)), "keys_held_by_two_or_more_ids": int(len(dup)), "ids_with_a_shared_answer": int(dup.sum()),
            "examples": [{"key": key, "ids": sorted(a[a.metric_key == key].case_id.unique().tolist())} for key in dup.index[:5]]}


def count(a) -> None:
    res = {}
    for ds in a.datasets:
        d = molecules(ds)
        acc = answers(ds)
        ranked = vendor_ranked(ds)
        scopes = [("all molecules of the run", None)]
        if ds == "public_natural_products":
            never = d.index[~d.trained_on & d.fold.isin([str(i) for i in range(5)])].tolist()
            scopes.append(("never-seen molecules as their own run", never))
        for (lab, members), cond in [(s, c) for s in scopes for c in ("twins", "noref", "nolib")]:
            lab = f"{lab} | {cond}"
            run = Run(ds, ranked, cond, members)
            lists = run.board(run.base_order())
            c = conflicts(run, lists, acc)
            c["duplicates"] = duplicates(ds, run.mols)
            if ds == "public_natural_products" and members is None:
                nv = set(d.index[~d.trained_on & d.fold.isin([str(i) for i in range(5)])])
                ink = set(c["in_key"])
                c["never_seen_in_this_run"] = {"molecules": len(nv & set(run.mols)), "share_first_key": len(nv & ink),
                                               "pct": round(100 * len(nv & ink) / max(1, len(nv & set(run.mols))), 1)}
            c.pop("in_key")
            res[f"{ds} | {lab}"] = c
            log(f"{ds} | {lab}: {json.dumps({k: v for k, v in c.items() if k != 'duplicates'}, default=int)}")
            log(f"   duplicates: {json.dumps(c['duplicates'], default=int)}")
    (OUT / "count.json").write_text(json.dumps(res, indent=1, default=int) + "\n")


# ------------------------------------------------------------------------------------- step 3: the second pass

def _promoted_first(run: Run, m) -> str | None:
    p = run.prom.get(m)
    return p[0] if p else None


def greedy(run: Run, delta: float, rounds: int = 20) -> dict:
    """(a) Where several molecules share a first key, the molecule with the largest lead (its first score minus its
    second; a promoted library hit leads without limit) keeps it, and every other one has that key's score lowered by
    delta (inf: put last), each (molecule, key) at most once; repeated until no first key is shared."""
    S = {m: run.scores[m].copy() for m in run.mols}
    K = run.keys
    done = set()
    for _ in range(rounds):
        first, lead = {}, {}
        for m in run.mols:
            pf = _promoted_first(run, m)
            if pf is not None:
                first[m], lead[m] = pf, np.inf
                continue
            if len(S[m]) == 0:
                continue
            o = np.argsort(-S[m], kind="stable")
            first[m] = K[m][o[0]]
            lead[m] = S[m][o[0]] - S[m][o[1]] if len(o) > 1 else np.inf
        by = {}
        for m, k in first.items():
            by.setdefault(k, []).append(m)
        changed = False
        for k, g in by.items():
            if len(g) < 2:
                continue
            owner = max(g, key=lambda m: lead[m])  # ties: the first in the run's order
            for m in g:
                if m == owner or _promoted_first(run, m) is not None or (m, k) in done:
                    continue
                i = np.flatnonzero(K[m] == k)
                S[m][i] = -np.inf if not np.isfinite(delta) else S[m][i] - delta
                done.add((m, k))
                changed = True
        if not changed:
            break
    return {m: [K[m][i] for i in np.argsort(-S[m], kind="stable")] for m in run.mols}


def posteriors(run: Run, S: dict, T: float = 1.0) -> dict:
    out = {}
    for m in run.mols:
        s = S[m]
        if len(s) == 0:
            out[m] = s
            continue
        pf = _promoted_first(run, m)
        if pf is not None:
            out[m] = (run.keys[m] == pf).astype(float)
            continue
        z = np.exp((s - s.max()) / T)
        out[m] = z / z.sum()
    return out


def soft(run: Run, w: float, rounds: int = 1, T: float = 1.0) -> dict:
    """(b) Each key's score for a molecule lowered by w times the posterior that another molecule of the run owns it,
    1 - prod over the others of (1 - p_other(key)), each molecule's posterior a softmax over its first 100 scores (a
    promoted library hit: 1 on that key); `rounds` times, each round's posteriors from the last round's scores, the
    lowering applied to the original scores."""
    S0 = run.scores
    S = S0
    for _ in range(rounds):
        P = posteriors(run, S, T)
        tot = {}
        for m in run.mols:
            for k, p in zip(run.keys[m], P[m]):
                tot[k] = tot.get(k, 0.0) + np.log1p(-min(p, 1 - 1e-12))
        S = {}
        for m in run.mols:
            own = np.log1p(-np.minimum(P[m], 1 - 1e-12))
            other = 1.0 - np.exp(np.array([tot[k] for k in run.keys[m]]) - own) if len(own) else own
            S[m] = S0[m] - w * other
    return {m: [run.keys[m][i] for i in np.argsort(-S[m], kind="stable")] for m in run.mols}


def hungarian(run: Run, k: int, T: float = 1.0) -> dict:
    """(c) An assignment over each molecule's first k keys that maximises the sum of the log posteriors, each key to at
    most one molecule (a promoted library hit: its molecule's key, fixed); the assigned key first, the rest in the
    library-off order. Molecules joined by a shared key among their first k are solved together."""
    from scipy.optimize import linear_sum_assignment
    P = posteriors(run, run.scores, T)
    top = {}
    for m in run.mols:
        if len(run.keys[m]) == 0:
            continue
        pf = _promoted_first(run, m)
        if pf is not None:
            top[m] = [(pf, 0.0)]
        else:
            top[m] = [(run.keys[m][i], float(np.log(max(P[m][i], 1e-300)))) for i in range(min(k, len(run.keys[m])))]
    # components by shared keys (union-find)
    parent = {m: m for m in top}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    holder = {}
    for m, lst in top.items():
        for key, _ in lst:
            if key in holder:
                ra, rb = find(m), find(holder[key])
                if ra != rb:
                    parent[ra] = rb
            else:
                holder[key] = m
    comps = {}
    for m in top:
        comps.setdefault(find(m), []).append(m)
    assigned = {}
    for g in comps.values():
        if len(g) == 1:
            assigned[g[0]] = top[g[0]][0][0]
            continue
        keys = sorted({key for m in g for key, _ in top[m]})
        ki = {key: j for j, key in enumerate(keys)}
        BIG = 1e6
        C = np.full((len(g), len(keys) + len(g)), BIG)  # a dummy column per molecule: no key (cost BIG / 2)
        for i, m in enumerate(g):
            for key, lp in top[m]:
                C[i, ki[key]] = -lp
            C[i, len(keys) + i] = BIG / 2
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            assigned[g[i]] = keys[j] if j < len(keys) else None
    out = {}
    for m in run.mols:
        base = list(run.keys[m])
        a = assigned.get(m)
        out[m] = base if a is None or a not in base else [a] + [x for x in base if x != a]
    return out


def variants() -> dict:
    """The variants, fixed before any metric: name -> (family, free number's grid). The number is chosen out of fold."""
    return {"a_greedy": ("greedy", [0.5, 1.0, 2.0, 4.0, 8.0, np.inf]),
            "b_soft_1round": ("soft1", [0.5, 1.0, 2.0, 4.0, 8.0]),
            "b_soft_2rounds": ("soft2", [0.5, 1.0, 2.0, 4.0, 8.0]),
            "c_hungarian": ("hungarian", [2, 5, 25])}


def apply(run: Run, family: str, x) -> dict:
    if family == "greedy":
        return greedy(run, x)
    if family == "soft1":
        return soft(run, x, 1)
    if family == "soft2":
        return soft(run, x, 2)
    if family == "hungarian":
        return hungarian(run, int(x))
    raise ValueError(family)


def partitions(mols: list, size: int, seed: int) -> list:
    g = np.random.default_rng(seed)
    m = np.array(mols, dtype=object)[g.permutation(len(mols))]
    n = max(1, round(len(m) / size))
    return [list(x) for x in np.array_split(m, n)]


def dev_runs(ds: str, ranked: pd.DataFrame, cond: str, run_size: int | None, seeds: int) -> list:
    """The runs a development dataset is read as: the whole dataset as one run, or random runs of about run_size
    molecules (seeds partitions; each molecule's reading averaged over them)."""
    if run_size is None:
        return [[Run(ds, ranked, cond)]]
    allm = list(dict.fromkeys(ranked.molecule_id))
    return [[Run(ds, ranked, cond, part) for part in partitions(allm, run_size, s)] for s in range(seeds)]


def read_lists(ds, partitions_runs, family, x, acc, mols) -> np.ndarray:
    """Each molecule's reciprocal rank, averaged over the partitions; x None: the base order."""
    rrs = []
    for runs in partitions_runs:
        lists = {}
        for run in runs:
            order = run.base_order() if x is None else apply(run, family, x)
            lists.update(run.board(order))
        rrs.append(rr(places(lists, acc, mols)))
    return np.mean(rrs, axis=0)


def dev(a) -> None:
    """Step 3 on the development folds: Enveda natural products (one run of 171), TIMS Bench plant standards (one run of
    17), Public natural products (its never-seen molecules of folds 0 to 4 read; the run is either the whole dataset or
    random runs of about 400 molecules, five partitions). Conditions: twins hidden (board-like) and noref (every reference
    of the answer hidden). The grid's number chosen out of fold (fold f read at the number that is best on the other
    folds, pooled over the datasets, noref)."""
    t0 = time.time()
    cache = {}
    mols, accs = {}, {}
    for ds in DEV:
        d = molecules(ds)
        keep = d.fold.isin([str(i) for i in range(5)])
        if ds == "public_natural_products":
            keep &= ~d.trained_on
        mols[ds] = d.index[keep].tolist()
        accs[ds] = answers(ds)
    folds = pd.concat([molecules(ds).loc[mols[ds], "fold"].rename("fold").to_frame().assign(dataset=ds) for ds in DEV])
    res = {"run_size_public_natural_products": a.run_size, "seeds": a.seeds, "variants": {}}
    per = []
    for cond in ("noref", "twins"):
        prs = {}
        for ds in DEV:
            ranked = vendor_ranked(ds)
            rs = a.run_size if ds == "public_natural_products" else None
            prs[ds] = dev_runs(ds, ranked, cond, rs, a.seeds)
        base = np.concatenate([read_lists(ds, prs[ds], None, None, accs[ds], mols[ds]) for ds in DEV])
        per.append(pd.DataFrame({"dataset": folds.dataset.to_numpy(), "molecule_id": folds.index, "fold": folds.fold.to_numpy(),
                                 "cond": cond, "variant": "vendor", "x": "", "rr": base}))
        for name, (family, grid) in variants().items():
            for x in grid:
                v = np.concatenate([read_lists(ds, prs[ds], family, x, accs[ds], mols[ds]) for ds in DEV])
                per.append(pd.DataFrame({"dataset": folds.dataset.to_numpy(), "molecule_id": folds.index, "fold": folds.fold.to_numpy(),
                                         "cond": cond, "variant": name, "x": str(x), "rr": v}))
                log(f"[{cond}] {name} x={x}: {v.mean():.4f} vs {base.mean():.4f} ({v.mean() - base.mean():+.4f}) {time.time() - t0:.0f} s")
    per = pd.concat(per, ignore_index=True)
    per.to_parquet(OUT / f"dev_per_molecule_run{a.run_size}.parquet")
    # out of fold: fold f at the number best on the other folds (pooled, noref); the same number read under twins
    for name, (family, grid) in variants().items():
        r = {}
        chosen = {}
        for f in map(str, range(5)):
            tr = per[(per.cond == "noref") & (per.variant == name) & (per.fold != f)].groupby("x").rr.mean()
            chosen[f] = tr.idxmax()
        r["chosen_by_fold"] = chosen
        for cond in ("noref", "twins"):
            b = per[(per.cond == cond) & (per.variant == "vendor")].set_index(["dataset", "molecule_id"])
            v = per[(per.cond == cond) & (per.variant == name)]
            v = pd.concat([v[(v.fold == f) & (v.x == chosen[f])] for f in chosen]).set_index(["dataset", "molecule_id"]).reindex(b.index)
            for scope in ("pooled",) + DEV:
                sel = np.ones(len(b), bool) if scope == "pooled" else (b.index.get_level_values(0) == scope)
                dl = (v.rr.to_numpy() - b.rr.to_numpy())[sel]
                lo, hi = boot(dl)
                r[f"{cond} | {scope}"] = {"n": int(sel.sum()), "vendor": round(float(b.rr.to_numpy()[sel].mean()), 4),
                                          "variant": round(float(v.rr.to_numpy()[sel].mean()), 4), "diff": round(float(dl.mean()), 4),
                                          "lo": round(lo, 4), "hi": round(hi, 4), "up": int((dl > 1e-12).sum()), "down": int((dl < -1e-12).sum())}
            log(f"{name} [{cond}] pooled out of fold: {r[f'{cond} | pooled']} chosen {chosen}")
        # in-sample grid, for the record
        r["grid_noref_pooled"] = per[(per.cond == "noref") & (per.variant == name)].groupby("x").rr.mean().round(4).to_dict()
        r["grid_twins_pooled"] = per[(per.cond == "twins") & (per.variant == name)].groupby("x").rr.mean().round(4).to_dict()
        res["variants"][name] = r
    (OUT / f"dev_run{a.run_size}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    log(f"dev done ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------------------------------ step 4: the external check

def rows_of(ds: str, d: pd.DataFrame) -> list:
    never = ~d.trained_on & d.reachable & d.no_reference_left
    if ds == "casmi2022_transfer":
        return [("key row: never seen, no reference spectrum left, annotated answer", never & d.klass.eq("annotated")),
                ("PubChem-only answers of the same stratum", never & d.klass.eq("pubchem_only")),
                ("the whole stratum (never seen, no reference spectrum left)", never), ("whole dataset", d.index == d.index)]
    return [("whole dataset", d.index == d.index), ("never seen, no reference spectrum left", never),
            ("the same, annotated answer", never & d.klass.eq("annotated")), ("the same, PubChem-only answer", never & d.klass.eq("pubchem_only"))]


def paired(x, y, reach) -> dict:
    x, y = np.where(reach, x, 0.0), np.where(reach, y, 0.0)
    lo, hi = boot(x - y)
    return {"a": round(float(x.mean()), 4), "b": round(float(y.mean()), 4), "diff": round(float((x - y).mean()), 4), "lo": round(lo, 4),
            "hi": round(hi, 4), "up": int((x > y + 1e-12).sum()), "down": int((x < y - 1e-12).sum())}


def external(a) -> None:
    """The chosen variant, once, on CASMI 2022 transfer and CASMI 2017 (each dataset one run), board-like (twins hidden),
    paired by molecule against the default set and against the vendor set. --check reads only the default and the vendor
    set (the harness against the recorded readings), not the variant."""
    res = {"variant": a.variant, "x": a.x, "check_only": a.check, "datasets": {}}
    for ds in EXTERNAL:
        d = molecules(ds)
        acc = answers(ds)
        mols = d.index.tolist()
        reach = d.reachable.to_numpy(bool)
        vr = Run(ds, vendor_ranked(ds), "twins")
        dr = Run(ds, default_ranked(ds), "twins")
        pv = places(vr.board(vr.base_order()), acc, mols)
        pd_ = places(dr.board(dr.base_order()), acc, mols)
        out = {"conflicts_vendor": {k: v for k, v in conflicts(vr, vr.board(vr.base_order()), acc).items() if k != "in_key"}}
        if not a.check:
            fam = variants()[a.variant][0]
            x = float(a.x) if fam != "hungarian" else int(float(a.x))
            lists = vr.board(apply(vr, fam, x))
            pt = places(lists, acc, mols)
            out["conflicts_after"] = {k: v for k, v in conflicts(vr, lists, acc).items() if k != "in_key"}
        rows = []
        for lab, sel in rows_of(ds, d):
            s = np.asarray(sel, bool)
            r = {"row": lab, "n": int(s.sum()), "vendor_minus_default": paired(rr(pv[s]), rr(pd_[s]), reach[s])}
            if not a.check:
                r["variant_minus_default"] = paired(rr(pt[s]), rr(pd_[s]), reach[s])
                r["variant_minus_vendor"] = paired(rr(pt[s]), rr(pv[s]), reach[s])
            rows.append(r)
            log(f"[{ds}] {lab[:60]:60s} n {r['n']:4d} " + " | ".join(f"{k} {v['b']:.4f}->{v['a']:.4f} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] up {v['up']} down {v['down']}"
                                                                       for k, v in r.items() if isinstance(v, dict)))
        out["rows"] = rows
        res["datasets"][ds] = out
    if not a.check:
        key = res["datasets"]["casmi2022_transfer"]["rows"][0]
        g = key["variant_minus_default"]["diff"]
        res["forecast_from_0.409"] = {"low": round(0.409 + 0.26 * g, 3), "high": round(0.409 + 0.57 * g, 3),
                                      "rule": "the board has moved by 0.26 to 0.57 of the key row's gain against the default (board 0.409)"}
        gv = key["variant_minus_vendor"]["diff"]
        res["what_the_variant_adds_to_the_vendor_set_on_the_board"] = {"low": round(0.26 * gv, 4), "high": round(0.57 * gv, 4)}
        log(f"forecast {res['forecast_from_0.409']}; added to the vendor set {res['what_the_variant_adds_to_the_vendor_set_on_the_board']}")
    (OUT / ("external_check_harness.json" if a.check else "external.json")).write_text(json.dumps(res, indent=1, default=int) + "\n")


GUARD_ROWS = Path("/home/dean/mass-spec-exp-combined/build/combined/final/gnps_timstof_stress/rows.parquet")


def guard(a) -> None:
    """The protocol's guard (read, never fitted on): GNPS timsTOF stress's never-seen molecules of folds 0 to 4, the
    sample of 150 PubChem-only and 150 annotated answers (297 molecules) that combined.py's guard read, as one run. The
    base is that capture's final score, the first set's (ranker-mean-of-three-glacier-fragments-substructure-npshare-before:
    the vendor set without npobt; no vendor-set run of this dataset exists), its first 100 shortlisted candidates."""
    ds = "gnps_timstof_stress"
    fam = variants()[a.variant][0]
    x = float(a.x) if fam != "hungarian" else int(float(a.x))
    r = pd.read_parquet(GUARD_ROWS, columns=["molecule_id", "row", "key", "formula_key", "formula_rank", "total", "shortlisted", "accepted"])
    r = r[r.shortlisted].sort_values(["molecule_id", "total", "formula_rank", "row"], ascending=[True, False, True, True])
    r["rank"] = r.groupby("molecule_id").cumcount() + 1
    acc = r[r.accepted].groupby("molecule_id").key.agg(set).to_dict()
    d = molecules(ds).loc[sorted(r.molecule_id.unique())]
    ranked = r.rename(columns={"total": "score"})[["molecule_id", "rank", "key", "formula_key", "score"]]
    res = {"variant": a.variant, "x": a.x, "molecules": int(len(d)), "rows": {}}
    for cond in ("twins", "noref"):
        run = Run(ds, ranked, cond)
        mols = d.index.tolist()
        c = conflicts(run, run.board(run.base_order()), acc)
        p0 = places(run.board(run.base_order()), acc, mols)
        p1 = places(run.board(apply(run, fam, x)), acc, mols)
        res["rows"][f"{cond} | conflicts"] = {k: v for k, v in c.items() if k != "in_key"}
        for lab, sel in (("PubChem-only answers", d.klass.eq("pubchem_only")), ("annotated answers", d.klass.eq("annotated")), ("all", d.index == d.index)):
            s = np.asarray(sel, bool)
            dl = rr(p1[s]) - rr(p0[s])
            lo, hi = boot(dl)
            res["rows"][f"{cond} | {lab}"] = {"n": int(s.sum()), "base": round(float(rr(p0[s]).mean()), 4), "variant": round(float(rr(p1[s]).mean()), 4),
                                              "diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                                              "up": int((dl > 1e-12).sum()), "down": int((dl < -1e-12).sum())}
            log(f"guard [{cond}] {lab}: {res['rows'][f'{cond} | {lab}']}")
        log(f"guard [{cond}] conflicts: {res['rows'][f'{cond} | conflicts']}")
    (OUT / "guard.json").write_text(json.dumps(res, indent=1, default=int) + "\n")


def premise_false(a) -> None:
    """Step 5: a run where the rule is false. Each development dataset's run with a share of its molecules entered twice
    (the same spectra under a second id: the same scores and the same answer), the chosen variant applied; the change of
    the copies' reciprocal rank (both copies), noref and twins."""
    fam = variants()[a.variant][0]
    x = float(a.x) if fam != "hungarian" else int(float(a.x))
    res = {}
    for cond in ("twins", "noref"):
        for ds in ("enveda_natural_products", "timsbench_plant_standards"):
            acc = dict(answers(ds))
            ranked = vendor_ranked(ds)
            mols = list(dict.fromkeys(ranked.molecule_id))
            g = np.random.default_rng(0)
            dup = list(g.choice(mols, size=max(1, int(round(a.share * len(mols)))), replace=False))
            extra = ranked[ranked.molecule_id.isin(set(dup))].copy()
            extra["molecule_id"] = extra.molecule_id + "#copy"
            run = Run(ds, pd.concat([ranked, extra], ignore_index=True), cond)
            for m in dup:
                if m in run.prom:
                    run.prom[m + "#copy"] = run.prom[m]
                acc[m + "#copy"] = acc.get(m, set())
            both = dup + [m + "#copy" for m in dup]
            p0 = places(run.board(run.base_order()), acc, both)
            p1 = places(run.board(apply(run, fam, x)), acc, both)
            dl = rr(p1) - rr(p0)
            lo, hi = boot(dl)
            res[f"{cond} | {ds}"] = {"copies": len(dup), "rr_before": round(float(rr(p0).mean()), 4), "rr_after": round(float(rr(p1).mean()), 4),
                                     "diff": round(float(dl.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "down": int((dl < -1e-12).sum())}
            log(f"premise false [{cond}] {ds}: {res[f'{cond} | {ds}']}")
    (OUT / "premise_false.json").write_text(json.dumps(res, indent=1) + "\n")


def run_size(a) -> None:
    """Step 5: the share of molecules in a conflict (board-like, twins hidden) against the size of the run, Public natural
    products cut into random runs (five partitions each), all its molecules and its never-seen ones; and the seconds the
    chosen variant takes over the whole dataset as one run."""
    ds = "public_natural_products"
    d = molecules(ds)
    never = set(d.index[~d.trained_on & d.fold.isin([str(i) for i in range(5)])])
    ranked = vendor_ranked(ds)
    acc = answers(ds)
    allm = list(dict.fromkeys(ranked.molecule_id))
    res = {}
    for size in (17, 171, 400, 843, 1666, 3331):
        tot = nv = cn = cnv = 0
        for s in range(5 if size < len(allm) else 1):
            for part in partitions(allm, size, s):
                run = Run(ds, ranked, "twins", part)
                c = conflicts(run, run.board(run.base_order()), acc)
                ink = set(c["in_key"])
                tot += len(run.mols)
                cn += len(ink)
                nv += len(never & set(run.mols))
                cnv += len(never & ink)
        res[str(size)] = {"pct_all": round(100 * cn / tot, 1), "pct_never_seen": round(100 * cnv / nv, 1)}
        log(f"run size {size}: {res[str(size)]}")
    fam = variants()[a.variant][0]
    run = Run(ds, ranked, "twins")
    t = time.time()
    apply(run, fam, float(a.x))
    sec = time.time() - t
    res["seconds_whole_run"] = {"molecules": len(run.mols), "seconds": round(sec, 3), "per_400_molecules": round(sec * 400 / len(run.mols), 3)}
    log(f"timing: {res['seconds_whole_run']}")
    (OUT / "run_size.json").write_text(json.dumps(res, indent=1) + "\n")



def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--datasets", nargs="+", default=list(DEV + EXTERNAL))
    d = sub.add_parser("dev")
    d.add_argument("--run-size", type=int, default=None, help="Public natural products read as random runs of about this many molecules (default: one run)")
    d.add_argument("--seeds", type=int, default=5)
    e = sub.add_parser("external")
    e.add_argument("--variant", default=None)
    e.add_argument("--x", default=None)
    e.add_argument("--check", action="store_true", help="read only the default and the vendor set (the harness against the recorded readings)")
    p = sub.add_parser("premise-false")
    p.add_argument("--variant", required=True)
    p.add_argument("--x", required=True)
    p.add_argument("--share", type=float, default=0.1)
    gd = sub.add_parser("guard")
    gd.add_argument("--variant", required=True)
    gd.add_argument("--x", required=True)
    rz = sub.add_parser("run-size")
    rz.add_argument("--variant", required=True)
    rz.add_argument("--x", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"count": count, "dev": dev, "external": external, "premise-false": premise_false, "guard": guard, "run-size": run_size}[a.cmd](a)


if __name__ == "__main__":
    main()
