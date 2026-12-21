"""The merge's documentation prior (docs/merges/merge_prior.md, item 2): the window ordered by z(score) + λ·pop instead of the
ranker's score, λ chosen on tier 2 and read on tier 1 from the feature tables, plus the readings that check them.

  .venv/bin/python -I benchmark/merge_prior.py              # the sweep: results/merge/prior.json
  .venv/bin/python -I benchmark/merge_prior.py --end-to-end # S4's end-to-end run next to S0 (prior.json, end_to_end)
  .venv/bin/python -I benchmark/merge_prior.py --tables     # the README tables, from prior.json

pop = log1p(pmid_count) + log1p(patent_count) of the candidate's pool row (predict.merge.PoolCounts, from
build/pool/pool.parquet; a key without counts is 0); z standardises the candidate's score over the molecule's whole
window (predict.merge.standardise: the sample standard deviation, z = 0 for a window of one or a flat one); ties by key,
as predict.merge.best_first breaks them. MRR@25 from the tables' `is_answer` (the scorer's rule), as in
benchmark/merge_experiments.py; a mix is the per-molecule w1 rr(class1) + w2 rr(class2) with class 3 as 0 (the first
round's convention), its interval a bootstrap over molecules; paired differences by benchmark.scorer.paired_difference.

The readings:
  A          the first round's tier-A tables (build/merge/features_t{1,2}.parquet) in sweeps H's configuration "library
             mean + S1 adduct weights": S1 without its 10 ppm fill. R1 at the method's cutoff (0.7) with the window
             (every tier-A candidate within 5 ppm with an embedding) ordered by z(S1-weighted mean) + λ·pop; λ = 0 is the
             configuration as it stands (z is a monotone map of the score). In every reading the λ of the grid with
             the best tier-2 mix at 20/40/40 (class 1 from `class1`, class 2 from `class2`) is chosen, and beside it
             the even mix's; tier 1 is read at both (the five conditions, the np slice, the linked subset, paired
             against λ = 0). "prior alone" orders the window by pop, ties by the score.
  AB         S0's configuration on the tier-A-plus-B windows: every candidate of the 5 ppm windows of both tiers with its
             S1-weighted mean (build/merge/windows_t{tier}_AB.parquet), tier-B scores times the prior 0.6 before z, the
             library's hits from build/merge/features_t{tier}_AB.parquet; the plain pool tiers (the 346 would-be-B answers
             stay tier-A rows, as in the end-to-end run). λ = 0 is S0 without its fill (which S0 never reaches), checked
             against the end-to-end merge@poolAB molecule by molecule. A window row the prior brings into the first 25
             that merge_features_ab.py never scored is scored here with the scorer's key (benchmark.scorer).
  AB fill    the same with tier A at 10 ppm and tier B at 5 ppm in one window (the fill fix of docs/merges/merge_prior.md:
             S0's 10 ppm tier-A fill scored inside the order).
  the method the reading of the method as built decides (method_choice): the fill fix is kept when its tier-2 20/40/40
             mix at its chosen λ is at least the plain AB window's at its own, and λ is that reading's tier-2 choice;
             read against S0 (the plain AB window at λ = 0), paired per condition and mix on both tiers.
  brief      docs/merges/merge_prior.md's table recomputed with its own definition (the class-2 window alone, the plain mean,
             MRR over the molecules with a window row, z with the sample standard deviation; on features_t1_AB.parquet,
             whose deep rows are truncated, tier B times 0.6), so that the page's numbers have a committed source.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from benchmark import BUILD as BENCH_BUILD, RESULTS as BENCH_RESULTS, ROOT  # noqa: E402
from benchmark.merge_experiments import CONDITIONS, SpectrumScores, Table, interval, load_tier, mrr_of, paired, rr_from_rank  # noqa: E402
from benchmark.merge_features_ab import ranks_within  # noqa: E402
from benchmark.merge_sweeps import with_library_score, with_ranker_score  # noqa: E402
from benchmark.run import MIXES  # noqa: E402
from predict import POOL  # noqa: E402
from predict.merge import SD_MIN, PoolCounts, load_params  # noqa: E402

MERGE_BUILD = ROOT / "build" / "merge"
RESULTS = ROOT / "results" / "merge"
OUT = RESULTS / "prior.json"
FIRST_ROUND = RESULTS / "experiments.json"
LINKED = ROOT / "build" / "ranker" / "linked_answers_t{tier}.txt"
LAMBDAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50)  # the brief's grid
POINTS = (0.0,) + LAMBDAS + ("prior alone",)
SELECT = {"20/40/40": "mostly new (20/40/40)", "even": "even"}  # the selection mix first
TOP = 25
CHOICE_CONDITIONS = ("class1", "class2")
S0_LABEL = "merge@poolAB"
WINDOWS = ("AB 5 ppm", "A 10 ppm + B 5 ppm")  # S0's window, and the fill fix
READINGS = ("A",) + WINDOWS


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def point_name(p) -> str:
    return p if isinstance(p, str) else f"{p:.2f}"


# ------------------------------------------------------------------------------------------------------------- z and pop

def zscores(mol: np.ndarray, score: np.ndarray, mask: np.ndarray, n_mol: int) -> np.ndarray:
    """Per row z of `score` over its molecule's masked rows (predict.merge.standardise, vectorised: the sample standard
    deviation; 0 where the window holds one row or its scores vary by at most SD_MIN); 0 outside `mask`."""
    m, s = mol[mask], score[mask].astype(np.float64)
    n = np.bincount(m, minlength=n_mol).astype(np.float64)
    mean = np.bincount(m, weights=s, minlength=n_mol) / np.maximum(n, 1)
    ss = np.bincount(m, weights=(s - mean[m]) ** 2, minlength=n_mol)
    sd = np.sqrt(ss / np.maximum(n - 1, 1))
    ok = (n >= 2) & (sd > SD_MIN)
    z = np.zeros(len(mol))
    zm = np.where(ok[m], (s - mean[m]) / np.where(ok, sd, 1.0)[m], 0.0)
    z[np.flatnonzero(mask)] = zm
    return z


def order_score(point, z: np.ndarray, pop: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """(primary score, secondary score or None) of a grid point: z + λ pop, or pop with z breaking its ties."""
    if point == "prior alone":
        return pop, z
    return z + float(point) * pop, None


def rank_window(mol, key, primary, secondary, mask) -> np.ndarray:
    """1-based rank within the molecule by `primary` descending, then `secondary` descending, then key; 0 outside."""
    if secondary is None:
        return ranks_within(mol, primary, key, mask)
    idx = np.flatnonzero(mask)
    o = idx[np.lexsort((key[idx], -secondary[idx], -primary[idx].astype(np.float64), mol[idx]))]
    m = mol[o]
    new = np.r_[True, m[1:] != m[:-1]] if len(m) else np.zeros(0, bool)
    first = np.flatnonzero(new)
    r = np.zeros(len(mol), np.int64)
    r[o] = np.arange(len(o)) - first[np.cumsum(new) - 1] + 1
    return r


# ---------------------------------------------------------------------------------------------------------- reading A

def tables_a(tier: int, weights: dict, counts: PoolCounts) -> tuple[dict[str, Table], dict[str, np.ndarray]]:
    """sweeps H's "library mean + S1 adduct weights" tables of a tier and, per condition, the rows' pop."""
    T = load_tier(tier)
    T = with_library_score(with_ranker_score(T, SpectrumScores(tier, T["class2"]), "weighted", weights), "mean")
    keys = np.sort(pd.read_parquet(MERGE_BUILD / f"features_t{tier}.parquet", columns=["candidate_key"])["candidate_key"].astype(str).unique())
    pop_of_code = counts.pop(keys)  # load_tier codes keys by pd.factorize(sort=True): code i is the i-th key in sorted order
    return T, {c: pop_of_code[t.key] for c, t in T.items()}


def evaluate_a(T: dict[str, Table], pops: dict[str, np.ndarray], point, cutoff: float) -> dict[str, dict]:
    """R1 at `cutoff` with the window ordered at `point`, per condition; plus the class-2 window alone (R0)."""
    out = {}
    for c, t in T.items():
        z = zscores(t.mol, t.r_mean, t.in_window, t.n_mol)
        primary, secondary = order_score(point, z, pops[c])
        r = rank_window(t.mol, t.key, primary, secondary, t.in_window)
        t2 = t.copy(r_rank=np.where(t.in_window, r, 0))
        promoted = t2.hit & (t2.cos >= cutoff)
        k = np.where(promoted, t2.lib_rank, np.where(t2.in_window, 1e6 + t2.r_rank, np.where(t2.hit, 2e6 + t2.lib_rank, np.inf)))
        out[c] = mrr_of(t2, (k.astype(np.float64),))
        if c == "class2":
            out["class2_window_alone"] = mrr_of(t2, (np.where(t2.in_window, t2.r_rank, np.inf).astype(np.float64),))
    return out


# --------------------------------------------------------------------------------------------------------- reading AB

class WindowsAB:
    """The whole tier-A-plus-B windows of a tier (build/merge/windows_t{tier}_AB.parquet, 10 ppm union with the 3, 5
    and 10 ppm memberships), with the scores the method orders: the S1-weighted mean, tier B times the prior."""

    def __init__(self, tier: int, ids: np.ndarray, counts: PoolCounts, tier_prior: float):
        t = pq.read_table(MERGE_BUILD / f"windows_t{tier}_AB.parquet",
                          columns=["molecule_id", "union_row", "candidate_key", "pool_tier", "ranker_s1", "scored", "is_answer", "in_5ppm", "in_10ppm"]).to_pandas()
        code = pd.Series(np.arange(len(ids)), index=pd.Index(ids))
        self.tier, self.n_mol, self.ids = tier, len(ids), ids
        self.mol = code.reindex(t["molecule_id"].astype(str)).to_numpy(np.int64)
        self.urow = t["union_row"].to_numpy(np.int64)
        self.keys = t["candidate_key"].astype(str).to_numpy(object)
        self.key_code = pd.factorize(self.keys, sort=True)[0].astype(np.int64)
        self.is_b = (t["pool_tier"].astype(str) == "B").to_numpy()
        s1 = t["ranker_s1"].to_numpy(np.float32).astype(np.float64)
        self.score = np.where(self.is_b, s1 * tier_prior, s1)
        self.scored = t["scored"].to_numpy(bool).copy()
        self.is_answer = t["is_answer"].to_numpy(bool).copy()
        in5, in10 = t["in_5ppm"].to_numpy(bool), t["in_10ppm"].to_numpy(bool)
        self.windows = {"AB 5 ppm": in5, "A 10 ppm + B 5 ppm": (in10 & ~self.is_b) | (in5 & self.is_b)}
        self.pop = counts.pop(self.keys)
        self.z = {name: zscores(self.mol, self.score, w, self.n_mol) for name, w in self.windows.items()}
        self.newly_scored = self.newly_accepted = 0
        self._smiles = None

    def top(self, window: str, point) -> pd.DataFrame:
        """The first 25 window rows per molecule at `point`: mol, key, rank, union_row, scored, is_answer."""
        primary, secondary = order_score(point, self.z[window], self.pop)
        r = rank_window(self.mol, self.key_code, primary, secondary, self.windows[window])
        sel = np.flatnonzero((r >= 1) & (r <= TOP))
        return pd.DataFrame({"mol": self.mol[sel], "key": self.keys[sel], "rank": r[sel], "row": sel})

    def score_rows(self, rows: np.ndarray, accepted: dict) -> None:
        """is_answer for window rows merge_features_ab.py never scored: the scorer's key of their SMILES (from the
        union cache build/merge/pool_AB_windows_t{tier}.parquet) against the molecule's accepted structures."""
        todo = rows[~self.scored[rows]]
        if len(todo) == 0:
            return
        from benchmark.scorer import keys_and_compositions
        if self._smiles is None:
            self._smiles = pq.read_table(MERGE_BUILD / f"pool_AB_windows_t{self.tier}.parquet", columns=["molecule_key", "smiles"])
        union = self._smiles.take(self.urow[todo])
        if union.column("molecule_key").to_pylist() != list(self.keys[todo]):
            raise ValueError(f"tier {self.tier}: union_row does not point at the window row's key in the union cache")
        smi = union.column("smiles").to_pylist()
        kc = keys_and_compositions(smi)
        for j, s in zip(todo, smi):
            self.is_answer[j] = kc[s][0] is not None and kc[s] in accepted[self.ids[self.mol[j]]]
            self.scored[j] = True
        self.newly_scored += len(todo)
        self.newly_accepted += int(self.is_answer[todo].sum())
        log(f"tier {self.tier}: scored {len(todo):,} window rows the tables had not scored ({int(self.is_answer[todo].sum())} accepted)")


def accepted_sets(tier: int) -> dict:
    from benchmark.merge_features import answer_sets
    from benchmark.scorer import keys_and_compositions, split_guesses
    a = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "smiles"])
    a["molecule_id"] = a["molecule_id"].astype(str)
    kc = keys_and_compositions([s for v in a["smiles"] for s in split_guesses(v)])
    return answer_sets(a, kc)


def hits_ab(tier: int, ids: np.ndarray) -> dict[str, pd.DataFrame]:
    """Per condition the library hits of the AB table: mol, key, mean cosine, is_answer."""
    f = pd.read_parquet(MERGE_BUILD / f"features_t{tier}_AB.parquet",
                        columns=["condition", "molecule_id", "candidate_key", "is_library_hit", "sum_cosine", "n_spectra_rows", "is_answer"])
    f = f[f["is_library_hit"].astype(bool)]
    code = pd.Series(np.arange(len(ids)), index=pd.Index(ids))
    out = {}
    for c, g in f.groupby("condition", sort=False):
        out[str(c)] = pd.DataFrame({"mol": code.reindex(g["molecule_id"].astype(str)).to_numpy(np.int64), "key": g["candidate_key"].astype(str).to_numpy(object),
                                    "mean": (g["sum_cosine"] / g["n_spectra_rows"].clip(lower=1)).to_numpy(np.float64),
                                    "is_answer": g["is_answer"].astype(bool).to_numpy()})
    return out


def merged_rr(hits: pd.DataFrame, top: pd.DataFrame, is_answer: np.ndarray, cutoff: float, n_mol: int) -> dict:
    """predict.merge.merge_list on the tables: the promoted hits by mean cosine (ties by key), the window's first 25,
    the other hits; each key once at its first position; the first accepted position within 25."""
    h = hits.sort_values(["mol", "mean", "key"], ascending=[True, False, True], kind="stable")
    h_rank = h.groupby("mol").cumcount().to_numpy() + 1
    promoted = h["mean"].to_numpy() >= cutoff
    items = pd.DataFrame({"mol": np.r_[h["mol"].to_numpy(), top["mol"].to_numpy()],
                          "key": np.r_[h["key"].to_numpy(object), top["key"].to_numpy(object)],
                          "order": np.r_[np.where(promoted, 0, 2e6) + h_rank, 1e6 + top["rank"].to_numpy()],
                          "is_answer": np.r_[h["is_answer"].to_numpy(bool), is_answer[top["row"].to_numpy()]]})
    items = items.sort_values(["mol", "order"], kind="stable").drop_duplicates(["mol", "key"], keep="first")
    pos = items.groupby("mol").cumcount().to_numpy() + 1
    ok = items["is_answer"].to_numpy(bool) & (pos <= TOP)
    best = np.full(n_mol, TOP + 1)
    np.minimum.at(best, items["mol"].to_numpy()[ok], pos[ok])
    rank = np.where(best <= TOP, best, 0)
    return {"rr": rr_from_rank(rank), "rank": rank}


def evaluate_ab(W: WindowsAB, hits: dict[str, pd.DataFrame], accepted: dict, window: str, point, cutoff: float) -> dict[str, dict]:
    top = W.top(window, point)
    W.score_rows(top["row"].to_numpy(), accepted)
    out = {}
    for c in CONDITIONS:
        r = merged_rr(hits[c], top, W.is_answer, cutoff, W.n_mol)
        out[c] = {"mrr": float(r["rr"].mean()), **r}
    # the class-2 window alone
    best = np.full(W.n_mol, TOP + 1)
    acc = W.is_answer[top["row"].to_numpy()]
    np.minimum.at(best, top["mol"].to_numpy()[acc], top["rank"].to_numpy()[acc])
    rank = np.where(best <= TOP, best, 0)
    out["class2_window_alone"] = {"mrr": float(rr_from_rank(rank).mean()), "rr": rr_from_rank(rank), "rank": rank}
    return out


# ------------------------------------------------------------------------------------------------------------- readings

def mix(ev: dict, name: str) -> np.ndarray:
    w1, w2, _ = MIXES[name]
    return w1 * ev["class1"]["rr"] + w2 * ev["class2"]["rr"]


def point_record(ev: dict, ids, subsets: dict | None = None, base: dict | None = None) -> dict:
    """One grid point's reading: the conditions, the window alone, the two mixes (with intervals), the subsets and the
    paired differences against `base` (the λ = 0 reading)."""
    rec = {"conditions": {c: round(ev[c]["mrr"], 4) for c in CONDITIONS}, "class2_window_alone": round(ev["class2_window_alone"]["mrr"], 4), "mixes": {}}
    for short, name in SELECT.items():
        v = mix(ev, name)
        rec["mixes"][short] = {"value": round(float(v.mean()), 4), "ci95": interval(v)}
    for gname, keep in (subsets or {}).items():
        g = {"n": int(keep.sum()), "conditions": {c: round(float(ev[c]["rr"][keep].mean()), 4) for c in CONDITIONS},
             "class2_window_alone": round(float(ev["class2_window_alone"]["rr"][keep].mean()), 4), "mixes": {}}
        for short, name in SELECT.items():
            v = mix(ev, name)[keep]
            g["mixes"][short] = {"value": round(float(v.mean()), 4), "ci95": interval(v)}
        rec[gname] = g
    if base is not None:
        d = {c: paired(ev[c]["rr"], base[c]["rr"], ids) for c in ("class1", "class1_k1", "class2")}
        d.update({short: paired(mix(ev, name), mix(base, name), ids) for short, name in SELECT.items()})
        for gname, keep in (subsets or {}).items():
            d[gname] = {short: paired(mix(ev, name)[keep], mix(base, name)[keep], ids[keep]) for short, name in SELECT.items()}
            d[gname]["class2"] = paired(ev["class2"]["rr"][keep], base["class2"]["rr"][keep], ids[keep])
        rec["paired_vs_lambda_0"] = d
    return rec


def tier_subsets(tier: int, ids: np.ndarray) -> dict[str, np.ndarray]:
    if tier != 1:
        return {}
    a = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "slice"])
    sl = dict(zip(a["molecule_id"].astype(str), a["slice"]))
    linked = set(Path(str(LINKED).format(tier=tier)).read_text().split())
    return {"np": np.array([sl[m] == "np" for m in ids]), "linked": np.array([m in linked for m in ids])}


def sweep(evaluate, ids: dict[int, np.ndarray]) -> dict:
    """Every grid point on both tiers; the λ chosen on tier 2 by each mix; tier 1 read at every point, paired against λ = 0."""
    res = {"points": {}, "choice": {}}
    evs = {}
    for p in POINTS:
        t0 = time.time()
        evs[p] = {tier: evaluate(tier, p) for tier in (1, 2)}
        res["points"][point_name(p)] = {"t2": point_record(evs[p][2], ids[2]), "seconds": None}
        log(f"  {point_name(p)}: t2 20/40/40 {res['points'][point_name(p)]['t2']['mixes']['20/40/40']['value']:.4f} "
            f"even {res['points'][point_name(p)]['t2']['mixes']['even']['value']:.4f} ({time.time() - t0:.1f} s)")
        res["points"][point_name(p)]["seconds"] = round(time.time() - t0, 1)
    subsets = tier_subsets(1, ids[1])
    for p in POINTS:
        res["points"][point_name(p)]["t1"] = point_record(evs[p][1], ids[1], subsets, base=evs[0.0][1])
        res["points"][point_name(p)]["t2_paired_vs_lambda_0"] = {short: paired(mix(evs[p][2], name), mix(evs[0.0][2], name), ids[2]) for short, name in SELECT.items()}
    for short, name in SELECT.items():
        vals = {p: float(mix(evs[p][2], name).mean()) for p in LAMBDAS}  # unrounded
        best = max(LAMBDAS, key=lambda p: (vals[p], -p))  # the first best point: the smaller λ on an exact tie
        res["choice"][short] = {"lambda": best, "t2_mix": round(vals[best], 5), "t1_mix": res["points"][point_name(best)]["t1"]["mixes"][short]["value"],
                                "t2_mix_by_lambda": {point_name(p): round(v, 5) for p, v in vals.items()}}
    return res


def method_choice(doc: dict, caches: dict, ids: dict[int, np.ndarray]) -> dict:
    """The method's window and λ: the fill fix (tier A at 10 ppm inside the order) is kept when, each at its own λ chosen
    on tier 2 at 20/40/40, it reads at least the plain 5 ppm window's tier-2 mix; λ is then that reading's choice. Read
    against S0 (the plain window at λ = 0) and against the plain window at the same λ, paired, on both tiers."""
    plain, fix = WINDOWS
    lp, lf = doc[plain]["choice"]["20/40/40"]["lambda"], doc[fix]["choice"]["20/40/40"]["lambda"]
    vp, vf = float(mix(caches[plain][(2, lp)], SELECT["20/40/40"]).mean()), float(mix(caches[fix][(2, lf)], SELECT["20/40/40"]).mean())
    window, lam = (fix, lf) if vf >= vp else (plain, lp)
    out = {"window": window, "lambda": lam, "rule": "the fill fix when its tier-2 20/40/40 mix at its chosen λ is at least the plain window's at its own",
           "tier2_20/40/40": {plain: {"lambda": lp, "value": round(vp, 5)}, fix: {"lambda": lf, "value": round(vf, 5)}}, "paired": {}}
    for tier in (1, 2):
        m, s0, same = caches[window][(tier, lam)], caches[plain][(tier, 0.0)], caches[plain][(tier, lam)]
        rec = {}
        for ref_name, ref in (("vs S0 (plain window, λ = 0)", s0), ("vs the plain window at the same λ", same)):
            d = {c: paired(m[c]["rr"], ref[c]["rr"], ids[tier]) for c in CONDITIONS}
            d.update({short: paired(mix(m, name), mix(ref, name), ids[tier]) for short, name in SELECT.items()})
            rec[ref_name] = d
        out["paired"][f"t{tier}"] = rec
    return out


def s0_check(ab: dict, ids: dict[int, np.ndarray]) -> dict:
    """λ = 0 on the AB tables against the end-to-end S0 (merge@poolAB), molecule by molecule per condition."""
    out = {}
    for tier in (1, 2):
        for c in CONDITIONS:
            p = BENCH_RESULTS / f"{S0_LABEL}_t{tier}_{c}.per_molecule.csv"
            if not p.exists():
                continue
            e = pd.read_csv(p, dtype={"molecule_id": str}).set_index("molecule_id")["rr"].reindex(ids[tier]).to_numpy(np.float64)
            t = ab[tier][c]["rr"]
            out[f"t{tier} {c}"] = {"end_to_end": round(float(e.mean()), 4), "table": round(float(t.mean()), 4),
                                   "difference": round(float(e.mean() - t.mean()), 4), "molecules_differing": int((np.abs(e - t) > 1e-9).sum())}
    return out


def brief_table() -> dict:
    """docs/merges/merge_prior.md's table with its own definition: the class-2 rows in the window, the plain mean (tier B
    times 0.6 on the AB table), z with the sample standard deviation, MRR over the molecules that have a window row."""
    counts = PoolCounts.read(POOL, "AB")
    out = {}
    for name in ("features_t1.parquet", "features_t2.parquet", "features_t1_AB.parquet"):
        cols = ["condition", "molecule_id", "candidate_key", "in_window", "ranker_mean", "is_answer", "slice"] + (["candidate_tier"] if "_AB" in name else [])
        t = pd.read_parquet(MERGE_BUILD / name, columns=cols)
        t = t[(t["condition"].astype(str) == "class2") & t["in_window"].astype(bool)].copy()
        t["molecule_id"] = t["molecule_id"].astype(str)
        mol = pd.factorize(t["molecule_id"], sort=True)[0]
        n_mol = int(mol.max()) + 1
        s = t["ranker_mean"].to_numpy(np.float64)
        if "candidate_tier" in t:
            s = np.where(t["candidate_tier"].astype(str) == "B", s * 0.6, s)
        key = pd.factorize(t["candidate_key"].astype(str), sort=True)[0]
        z = zscores(mol, s, np.ones(len(t), bool), n_mol)
        pop = counts.pop(t["candidate_key"].astype(str).to_numpy(object))
        ans = t["is_answer"].to_numpy(bool)
        is_np = (t.drop_duplicates("molecule_id").set_index("molecule_id")["slice"].astype(str) == "np").reindex(sorted(t["molecule_id"].unique())).to_numpy()
        rows = {}
        for label, (prim, sec) in {"ranker alone": (s, None), "prior alone": (pop, z), "z + 0.15 prior": (z + 0.15 * pop, None)}.items():
            r = rank_window(mol, key, prim, sec, np.ones(len(t), bool))
            ok = ans & (r <= TOP)
            best = np.full(n_mol, TOP + 1)
            np.minimum.at(best, mol[ok], r[ok])
            rr = rr_from_rank(np.where(best <= TOP, best, 0))
            rows[label] = {"all": round(float(rr.mean()), 3), "np": round(float(rr[is_np].mean()), 3) if is_np.any() else None}
        out[name] = {"molecules": n_mol, "np_molecules": int(is_np.sum()), "readings": rows}
    return out


# ---------------------------------------------------------------------------------------------------- the end to end

S4_LABEL = "merge_prior@poolAB"


def end_to_end(doc: dict) -> dict:
    """S4 (merge_prior@poolAB) from benchmark/baselines.py's run, next to S0 (merge@poolAB): per tier and condition the
    MRR@25 with its interval, the four mixes (class 3 as measured, as results/merge/build.json reads them), the np slice
    and the linked subset on tier 1, the paired differences S4 - S0, and the check against the feature tables' reading
    of the method (doc["method"]: its window at its λ)."""
    from benchmark.conditions import CONDITIONS as ALL_CONDITIONS
    from benchmark.merge_build_report import mix_values as mixes_with_class3, paired as paired_series, reading, rr_table, scores, subsets
    out = {"labels": {"S4": S4_LABEL, "S0": S0_LABEL}, "tiers": {}}
    m = doc["method"]
    table_points = doc[m["window"]]["points"][f"{m['lambda']:.2f}"]
    for tier in (1, 2):
        r4, r0 = rr_table(S4_LABEL, tier), rr_table(S0_LABEL, tier)
        td = {"methods": {}, "paired": {}, "check_against_tables": {}}
        for name, label, r in (("S4", S4_LABEL, r4), ("S0", S0_LABEL, r0)):
            rec = {"conditions": {}, "mixes": {k: reading(v) for k, v in mixes_with_class3(r).items()}, "subsets": {}}
            for c in ALL_CONDITIONS:
                sc = scores(label, tier, c)
                rec["conditions"][c] = {"mrr": sc["mrr"], "ci95": sc["mrr_ci95"], "hit@1": round(float(sc["hit@1"]), 4), "hit@25": round(float(sc["hit@25"]), 4)}
            for gname, ids in subsets(tier).items():
                if gname in ("np", "linked"):
                    sub = r.loc[r.index.isin(ids)]
                    rec["subsets"][gname] = {"n": int(len(sub)), "conditions": {c: round(float(sub[c].mean()), 4) for c in ALL_CONDITIONS},
                                             "mixes": {k: reading(v) for k, v in mixes_with_class3(sub).items()}}
            td["methods"][name] = rec
        d = {c: paired_series(r4[c], r0[c]) for c in ALL_CONDITIONS}
        m4, m0 = mixes_with_class3(r4), mixes_with_class3(r0)
        d.update({k: paired_series(m4[k], m0[k]) for k in m4})
        if tier == 1:
            for gname, ids in subsets(1).items():
                if gname in ("np", "linked"):
                    a, b = r4.loc[r4.index.isin(ids)], r0.loc[r0.index.isin(ids)]
                    d[gname] = {"class1": paired_series(a["class1"], b["class1"]), "class2": paired_series(a["class2"], b["class2"]),
                                "20/40/40": paired_series(mixes_with_class3(a)["20/40/40"], mixes_with_class3(b)["20/40/40"])}
        td["paired"]["S4 - S0"] = d
        for c in CONDITIONS:
            table = table_points[f"t{tier}"]["conditions"][c]
            e2e = float(r4[c].mean())
            td["check_against_tables"][c] = {"end_to_end": round(e2e, 4), "table": table, "difference": round(e2e - table, 4)}
        e2e_mix = float((0.2 * r4["class1"] + 0.4 * r4["class2"]).mean())
        td["check_against_tables"]["20/40/40 (class 3 as 0)"] = {"end_to_end": round(e2e_mix, 4), "table": table_points[f"t{tier}"]["mixes"]["20/40/40"]["value"],
                                                                 "difference": round(e2e_mix - table_points[f"t{tier}"]["mixes"]["20/40/40"]["value"], 4)}
        out["tiers"][f"t{tier}"] = td
    out["class3_molecules_found"] = {f"t{tier}": int((rr_table(S4_LABEL, tier)["class3"] > 0).sum()) for tier in (1, 2)}
    runs = ROOT / "results" / "merge" / "prior_runs.json"
    out["runs"] = {k: v for k, v in json.loads(runs.read_text()).items() if k.startswith("t")} if runs.exists() else {}
    return out


def end_to_end_tables(e: dict) -> str:
    from benchmark.conditions import CONDITIONS as ALL_CONDITIONS
    out = []
    names = {"S4": "S4 `merge_prior` (A 10 ppm + B 5 ppm, λ 0.15)", "S0": "S0 `merge` (A+B)"}
    mixes = ("even", "50/30/20", "20/40/40", "60/40/0")
    for tier in (1, 2):
        td = e["tiers"][f"t{tier}"]
        out.append(f"**Tier {tier}** (MRR@25 with the 95 % bootstrap interval; the mixes with class 3 as measured):\n")
        out.append("| method | " + " | ".join(ALL_CONDITIONS) + " | " + " | ".join(mixes) + " |")
        out.append("|---|" + "---|" * (len(ALL_CONDITIONS) + len(mixes)))
        for s in ("S4", "S0"):
            m = td["methods"][s]
            out.append(f"| {names[s]} | " + " | ".join(f"{m['conditions'][c]['mrr']:.3f} [{m['conditions'][c]['ci95'][0]:.3f}, {m['conditions'][c]['ci95'][1]:.3f}]" for c in ALL_CONDITIONS)
                       + " | " + " | ".join(f"{m['mixes'][k]['mrr']:.3f} [{m['mixes'][k]['ci95'][0]:.3f}, {m['mixes'][k]['ci95'][1]:.3f}]" for k in mixes) + " |")
        d = td["paired"]["S4 - S0"]
        out.append("| S4 − S0, paired | " + " | ".join(f"{d[c]['difference']:+.3f} [{d[c]['ci95'][0]:+.3f}, {d[c]['ci95'][1]:+.3f}]" for c in ALL_CONDITIONS)
                   + " | " + " | ".join(f"{d[k]['difference']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]" for k in mixes) + " |")
        out.append("")
    t1 = e["tiers"]["t1"]
    out.append("Tier 1, the np slice and the biology-linked subset:\n")
    out.append("| subset | method | class1 | class1_k1 | class2 | class3 | 20/40/40 | even |")
    out.append("|---|---|---|---|---|---|---|---|")
    for g in ("np", "linked"):
        for s in ("S4", "S0"):
            v = t1["methods"][s]["subsets"][g]
            out.append(f"| {g} ({v['n']}) | {s} | " + " | ".join(f"{v['conditions'][c]:.3f}" for c in ("class1", "class1_k1", "class2", "class3"))
                       + f" | {v['mixes']['20/40/40']['mrr']:.3f} [{v['mixes']['20/40/40']['ci95'][0]:.3f}, {v['mixes']['20/40/40']['ci95'][1]:.3f}] | {v['mixes']['even']['mrr']:.3f} |")
        d = t1["paired"]["S4 - S0"][g]
        out.append(f"| {g} | S4 − S0 | {fd2(d['class1'])} | - | {fd2(d['class2'])} | - | {fd2(d['20/40/40'])} | - |")
    out.append("")
    out.append("The end-to-end S4 against the feature tables' reading of the method (results/merge/prior.json, `method`; the mix with class 3 as 0):\n")
    out.append("| tier | " + " | ".join(list(CONDITIONS) + ["20/40/40"]) + " |")
    out.append("|---|" + "---|" * (len(CONDITIONS) + 1))
    for tier in (1, 2):
        ch = e["tiers"][f"t{tier}"]["check_against_tables"]
        out.append(f"| {tier} | " + " | ".join(f"{v['end_to_end']:.4f} / {v['table']:.4f} ({v['difference'] + 0.0:+.4f})" for v in ch.values()) + " |")
    return "\n".join(out)


def fd2(v: dict) -> str:
    return f"{v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--end-to-end", action="store_true", help="read S4's end-to-end run next to S0 into prior.json (`end_to_end`)")
    args = ap.parse_args()
    if args.end_to_end:
        doc = json.loads(OUT.read_text())
        doc["end_to_end"] = end_to_end(doc)
        OUT.write_text(json.dumps(doc, indent=1) + "\n")
        print(end_to_end_tables(doc["end_to_end"]))
        return
    if args.tables:
        doc = json.loads(OUT.read_text())
        print(tables(doc))
        if "end_to_end" in doc:
            print("\n" + end_to_end_tables(doc["end_to_end"]))
        return
    t_all = time.time()
    params = load_params()
    cutoff, tier_prior = float(params["cutoff"]), float(params["tier_prior"])
    weights = json.loads(FIRST_ROUND.read_text())["secondary"]["S1"]["weights"]
    counts = PoolCounts.read(POOL, "AB", log=log)
    doc = {"definition": {"pop": "log1p(pmid_count) + log1p(patent_count) of build/pool/pool.parquet (missing as 0)",
                          "z": "over the molecule's whole window, sample standard deviation, 0 for a window of one or a flat one", "ties": "by key",
                          "cutoff": cutoff, "tier_prior": tier_prior, "adduct_weights": weights, "lambdas": list(LAMBDAS),
                          "selection": "tier 2, the 20/40/40 mix of class1 and class2 (class 3 as 0); the even mix beside it"},
           "pool_counts_keys": len(counts)}
    # reading A
    t0 = time.time()
    TA = {tier: tables_a(tier, weights, counts) for tier in (1, 2)}
    ids = {tier: TA[tier][0]["class2"].molecule_ids for tier in (1, 2)}
    log(f"tier-A tables loaded ({time.time() - t0:.0f} s)")
    doc["A"] = sweep(lambda tier, p: evaluate_a(TA[tier][0], TA[tier][1], p, cutoff), ids)
    log(f"A: chosen {doc['A']['choice']}")
    # reading AB
    t0 = time.time()
    W = {tier: WindowsAB(tier, ids[tier], counts, tier_prior) for tier in (1, 2)}
    H = {tier: hits_ab(tier, ids[tier]) for tier in (1, 2)}
    acc = {tier: accepted_sets(tier) for tier in (1, 2)}
    log(f"AB windows loaded: {', '.join(f't{t} {len(W[t].mol):,} rows' for t in W)} ({time.time() - t0:.0f} s)")
    caches: dict[str, dict] = {}
    for window in WINDOWS:
        cache = caches.setdefault(window, {})

        def ev(tier, p, window=window, cache=cache):
            cache[(tier, p)] = evaluate_ab(W[tier], H[tier], acc[tier], window, p, cutoff)
            return cache[(tier, p)]
        doc[window] = sweep(ev, ids)
        log(f"{window}: chosen {doc[window]['choice']}")
        if window == "AB 5 ppm":
            doc[window]["check_lambda_0_against_S0"] = s0_check({tier: cache[(tier, 0.0)] for tier in (1, 2)}, ids)
            log(f"S0 check: {doc[window]['check_lambda_0_against_S0']}")
    doc["method"] = method_choice(doc, caches, ids)
    log(f"the method: {doc['method']['window']}, λ {doc['method']['lambda']}")
    doc["newly_scored_rows"] = {f"t{t}": {"scored": W[t].newly_scored, "accepted": W[t].newly_accepted} for t in W}
    doc["brief_table"] = brief_table()
    doc["seconds"] = round(time.time() - t_all, 1)
    if OUT.exists() and "end_to_end" in (old := json.loads(OUT.read_text())):  # the end-to-end reading is --end-to-end's
        doc["end_to_end"] = old["end_to_end"]
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"wrote {OUT} ({doc['seconds']} s)")


# --------------------------------------------------------------------------------------------------------------- tables

def fci(v: dict) -> str:
    return f"{v['value']:.4f} [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]"


def fd(v: dict) -> str:
    return f"{v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"


def tables(doc: dict) -> str:
    out = []
    for reading, title in zip(READINGS, ("tier A (the first round's tables, S1 without its fill)", "tiers A and B at 5 ppm (S0's configuration)",
                                          "tier A at 10 ppm, tier B at 5 ppm (the fill fix)")):
        r = doc[reading]
        out.append(f"**Reading {reading}**: {title}. Tier 2 chooses λ = {r['choice']['20/40/40']['lambda']:.2f} at 20/40/40 and "
                   f"λ = {r['choice']['even']['lambda']:.2f} at the even mix.\n")
        out.append("| λ | t2 class1 | t2 class2 | t2 20/40/40 | t2 even | t1 class1 | t1 class1_k1 | t1 class2 | t1 class2 window alone | t1 20/40/40 | t1 even | t1 np 20/40/40 | t1 np class2 | t1 linked 20/40/40 |")
        out.append("|---|" + "---|" * 13)
        for p, v in r["points"].items():
            t2, t1 = v["t2"], v["t1"]
            mark = " (chosen)" if p == f"{r['choice']['20/40/40']['lambda']:.2f}" else (" (even's)" if p == f"{r['choice']['even']['lambda']:.2f}" else "")
            out.append(f"| {p}{mark} | {t2['conditions']['class1']:.4f} | {t2['conditions']['class2']:.4f} | {t2['mixes']['20/40/40']['value']:.4f} | "
                       f"{t2['mixes']['even']['value']:.4f} | {t1['conditions']['class1']:.4f} | {t1['conditions']['class1_k1']:.4f} | {t1['conditions']['class2']:.4f} | "
                       f"{t1['class2_window_alone']:.4f} | {t1['mixes']['20/40/40']['value']:.4f} | {t1['mixes']['even']['value']:.4f} | "
                       f"{t1['np']['mixes']['20/40/40']['value']:.4f} | {t1['np']['conditions']['class2']:.4f} | {t1['linked']['mixes']['20/40/40']['value']:.4f} |")
        out.append("")
    out.append("Tier 1 at each reading's chosen λ (by the tier-2 mix named), the k conditions, the mixes with their intervals:\n")
    out.append("| reading | choice | λ | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 | even | np 20/40/40 | np class2 | linked 20/40/40 | linked class2 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = [(reading, short, f"{doc[reading]['choice'][short]['lambda']:.2f}") for reading in READINGS for short in ("20/40/40", "even")]
    for reading, short, lam in rows:
        t1 = doc[reading]["points"][lam]["t1"]
        out.append(f"| {reading} | {short} | {lam} | " + " | ".join(f"{t1['conditions'][c]:.4f}" for c in CONDITIONS) + f" | {fci(t1['mixes']['20/40/40'])} | "
                   f"{fci(t1['mixes']['even'])} | {t1['np']['mixes']['20/40/40']['value']:.4f} | {t1['np']['conditions']['class2']:.4f} | "
                   f"{t1['linked']['mixes']['20/40/40']['value']:.4f} | {t1['linked']['conditions']['class2']:.4f} |")
    out.append("")
    out.append("The same points paired against λ = 0 of the same reading (tier 1; the last column tier 2):\n")
    out.append("| reading | choice | λ | class1 | class1_k1 | class2 | 20/40/40 | even | np 20/40/40 | np class2 | linked 20/40/40 | linked class2 | tier 2 20/40/40 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for reading, short, lam in rows:
        v = doc[reading]["points"][lam]
        d = v["t1"]["paired_vs_lambda_0"]
        out.append(f"| {reading} | {short} | {lam} | {fd(d['class1'])} | {fd(d['class1_k1'])} | {fd(d['class2'])} | {fd(d['20/40/40'])} | {fd(d['even'])} | "
                   f"{fd(d['np']['20/40/40'])} | {fd(d['np']['class2'])} | {fd(d['linked']['20/40/40'])} | {fd(d['linked']['class2'])} | "
                   f"{fd(v['t2_paired_vs_lambda_0']['20/40/40'])} |")
    out.append("")
    m = doc["method"]
    out.append(f"**The method**: {m['window']} at λ = {m['lambda']:.2f} (tier 2 at 20/40/40: "
               + ", ".join(f"{k} {v['value']:.4f} at λ {v['lambda']:.2f}" for k, v in m["tier2_20/40/40"].items()) + ").\n")
    out.append("| paired | tier | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | 20/40/40 | even |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for tier in (1, 2):
        for ref, d in m["paired"][f"t{tier}"].items():
            out.append(f"| the method {ref} | {tier} | " + " | ".join(fd(d[c]) for c in CONDITIONS) + f" | {fd(d['20/40/40'])} | {fd(d['even'])} |")
    out.append("")
    c = doc["AB 5 ppm"].get("check_lambda_0_against_S0", {})
    if c:
        out.append("The AB reading at λ = 0 against the end-to-end S0 (`merge@poolAB`):\n")
        out.append("| tier, condition | end to end | table | difference | molecules differing |")
        out.append("|---|---|---|---|---|")
        for k, v in c.items():
            out.append(f"| {k} | {v['end_to_end']:.4f} | {v['table']:.4f} | {v['difference']:+.4f} | {v['molecules_differing']} |")
        out.append("")
    b = doc["brief_table"]
    out.append("docs/merges/merge_prior.md's table recomputed with its definition (class-2 window alone, plain mean, molecules with a window row):\n")
    out.append("| table | molecules | ranker alone | prior alone | z + 0.15 prior | np: ranker alone | np: prior alone | np: z + 0.15 prior |")
    out.append("|---|---|---|---|---|---|---|---|")
    for name, v in b.items():
        r = v["readings"]
        npv = [r[k]["np"] for k in ("ranker alone", "prior alone", "z + 0.15 prior")]
        out.append(f"| {name} | {v['molecules']:,} | {r['ranker alone']['all']:.3f} | {r['prior alone']['all']:.3f} | {r['z + 0.15 prior']['all']:.3f} | "
                   + " | ".join(f"{x:.3f}" if x is not None else "-" for x in npv) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    main()
