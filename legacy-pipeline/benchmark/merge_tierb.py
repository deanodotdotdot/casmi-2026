"""The tier-B evaluation of the merge (docs/merges/merge_tierb_experiments.md, section 3): T0 to T7 read from the tables of
benchmark/merge_features_ab.py (the windows over tiers A and B) and of benchmark/merge_features.py (tier A, the first
round), with the would-be-B molecules' answers re-tiered out of tier A.

  .venv/bin/python -I benchmark/merge_tierb.py [--tables]
  .venv/bin/python -I benchmark/merge_tierb.py --tag TAG [--tables]   # another checkpoint: T1 and T6 against final30

Writes results/merge/tierb/experiments.json; `--tables` prints the README's tables from it and the counts file
(results/merge/tierb/features_counts.json).

`--tag TAG` reads the tables of another ranker checkpoint (benchmark/merge_features_ab.py --checkpoint CKPT
--pool-embeddings STEM --tag TAG: windows_t{tier}_AB_TAG.parquet, features_t{tier}_AB_TAG.parquet and
features_counts_TAG.json) next to final30's untagged ones, on the same molecules and groups, and writes
results/merge/tierb/experiments_TAG.json: T1 (the ranker alone, mean / max / s1, A re-tiered and AB, every group) and T6
(the top score and the margin, the share of AB windows topped by a tier-B row, hit@1 / hit@25 per decile of the top
score with the edges from the checkpoint's own A windows) for TAG and for final30, the paired differences TAG − final30
per tier, combination, pool and group (benchmark.scorer.paired_difference, 1,000 resamples, seed 0), and the checks
(the same window rows, the same would-be tiers, final30's readings equal to experiments.json's). `--tag TAG --tables`
prints its tables. final30's untagged tables are the 10 ppm build's; a build at 5 ppm differs from them by float32
rounding only (the window widths change the shapes of the cosine products), which can reorder exact ties: final30 rebuilt
through the tagged path at 10 ppm reproduces the untagged tables byte for byte (every paired difference 0), at 5 ppm
every T1 and T6 reading but one tier-2 molecule under s1, whose answer shares its structure vector with three other
candidates (−0.0001).

The two readings (the page's section 1):
  A    the first round's tier-A table; on tier 1 under class 2 the accepted answers of the 346 would-be-B molecules are
       removed from their windows (they would not be in tier A on the hidden test), so those molecules score 0
  AB   the tier-A-plus-B table; those answers stay in their windows (as tier-B rows, `candidate_tier`)
Under the class-1 conditions nothing is re-tiered. Every tier-1 class-2 number is read on three groups: the would-be-A
molecules (1,278: the crowding cost, paired), the would-be-B ones (346: the coverage gain, from 0) and all 2,634.

Experiments: T0 coverage (from the counts file), T1 the ranker alone (mean, max, the S1-weighted mean) on A and AB
from the whole windows, T2 the share curve and the breakeven, T3 the ladder (R0, R1 with the best and the mean cosine,
R2, R5d) chosen on tier 2 and read on tier 1 for both pools, T4 the two-stage variants, T4b (an addition) the T4 window
orders inside R1 and R1_mean, T5 the window at 3, 5 and 10 ppm, T6 the ranker's confidence across pools, T7 the
feasibility timing (from the counts file); and the checks: the kept rows against the whole windows
(truncation_check), the re-tiering, and the windowed reader against results/pool/coverage.json (reader_check;
`--reader-check` adds it to an existing record).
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

from benchmark import ROOT  # noqa: E402
from benchmark.merge_experiments import (COARSE_RANK, CONDITIONS, DEMOTE_F, DEMOTE_X, FINE_RANK, K_GRID, R1_GRID, SETTINGS, TOP, Table, fit_r5,  # noqa: E402
                                         first_answer, interval, load_tier, margin_bins, mix_values, paired, positions, rank_bins, rr_from_rank,
                                         rule_order, table_rates)
from benchmark.merge_sweeps import with_library_score  # noqa: E402
from benchmark.run import MIXES  # noqa: E402

MERGE_BUILD = ROOT / "build" / "merge"
RESULTS = ROOT / "results" / "merge" / "tierb"
OUT = RESULTS / "experiments.json"
COUNTS = RESULTS / "features_counts.json"
FIRST_ROUND = ROOT / "results" / "merge" / "experiments.json"
FINAL30 = ROOT / "results" / "ranker" / "final30.json"
LINKED = ROOT / "build" / "ranker" / "linked_answers_t{tier}.txt"
SHARES = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
SPREADS = {"t2": 0.004, "t1": 0.011, "np": 0.056}
COMBINES = ("mean", "max", "s1")
PPMS = (3.0, 5.0, 10.0)
LADDER = ("R1", "R1_mean", "R2", "R5d")  # the selection's order, simplest first (R0 is read, not selectable)
FINE_STEPS = (-0.04, -0.03, -0.02, -0.01, 0.01, 0.02, 0.03, 0.04)
GATE_QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PRIOR_G = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CAP_M = (5, 10, 15, 25)
N_BOOT = 1000
BIG = 1e9


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- the re-tiering

def drop_rows(t: Table, drop: np.ndarray) -> Table:
    """The table without the rows where `drop` is true (molecules and their per-molecule arrays unchanged)."""
    keep = ~drop
    d = {k: (v[keep] if k in Table.ROW else v) for k, v in t.__dict__.items()}
    for k, v in t.__dict__.items():  # per-row extras added by this module
        if k.startswith("row_"):
            d[k] = v[keep]
    out = Table(**d)
    aiw = np.zeros(t.n_mol, bool)
    aiw[out.mol[out.in_window & out.is_answer]] = True
    out.mol_aiw = aiw
    return out


def retier_a(t: Table, would_be_b: np.ndarray) -> Table:
    """The A reading of one class-2 table: the accepted answers of the would-be-B molecules (one flag per molecule)
    removed from the table, so those molecules score 0; every other row is untouched."""
    return drop_rows(t, t.is_answer & would_be_b[t.mol])


# --------------------------------------------------------------------------------------------- the share curve

def share_score(a: float, b: float, s: float) -> float:
    """The class-2 score at tier-B share s: (1 - s) MRR(would-be-A) + s MRR(would-be-B)."""
    return (1.0 - s) * a + s * b


def breakeven(d0: float, d1: float) -> dict:
    """Where a pool choice X overtakes the reference A, from the differences X - A at share 0 (`d0`) and at share 1
    (`d1`), the difference being linear in the share. `share`: the breakeven in [0, 1]; `kind`: "always" (X at least A
    at every share), "never" (X below A at every share), "above" (X better above the share), "below" (X better below)."""
    if d0 >= 0 and d1 >= 0:
        return {"share": 0.0, "kind": "always"}
    if d0 < 0 and d1 <= 0:
        return {"share": None, "kind": "never"}
    s = d0 / (d0 - d1)
    return {"share": float(s), "kind": "above" if d0 < 0 else "below"}


def curve(a_ref: float, b_ref: float, a_x: float, b_x: float, c1_ref: float = 0.0, c1_x: float = 0.0, w: tuple[float, float] = (0.0, 1.0), shares=SHARES) -> dict:
    """The curve of the reference and of X over the shares, for the class-2 score (w = (0, 1)) or a mix
    w1 class1 + w2 class2(s) with class 3 at 0, and the breakeven of X against the reference."""
    w1, w2 = w
    ref = [w1 * c1_ref + w2 * share_score(a_ref, b_ref, s) for s in shares]
    x = [w1 * c1_x + w2 * share_score(a_x, b_x, s) for s in shares]
    d0 = w1 * (c1_x - c1_ref) + w2 * (a_x - a_ref)
    d1 = w1 * (c1_x - c1_ref) + w2 * (b_x - b_ref)
    return {"shares": list(shares), "reference": [round(v, 4) for v in ref], "x": [round(v, 4) for v in x], "breakeven": breakeven(d0, d1)}


def breakeven_interval(rr_ref: dict, rr_x: dict, groups: dict, w: tuple[float, float] = (0.0, 1.0), n: int = N_BOOT, seed: int = 0) -> list:
    """A 95 % bootstrap interval of the breakeven: the would-be-A and would-be-B molecules resampled separately (and
    all molecules for the class-1 term), the same resample for both pools. rr_*: {"c1": per molecule, "c2": per
    molecule}; groups: {"A": mask, "B": mask, "all": mask}. A resample where X never overtakes counts as 1."""
    rng = np.random.default_rng(seed)
    ia, ib, iall = np.flatnonzero(groups["A"]), np.flatnonzero(groups["B"]), np.flatnonzero(groups["all"])
    w1, w2 = w
    out = []
    for _ in range(n):
        sa, sb = rng.choice(ia, len(ia)), rng.choice(ib, len(ib))
        sc = rng.choice(iall, len(iall)) if w1 else None
        dc1 = (rr_x["c1"][sc].mean() - rr_ref["c1"][sc].mean()) if w1 else 0.0
        d0 = w1 * dc1 + w2 * (rr_x["c2"][sa].mean() - rr_ref["c2"][sa].mean())
        d1 = w1 * dc1 + w2 * (rr_x["c2"][sb].mean() - rr_ref["c2"][sb].mean())
        b = breakeven(d0, d1)
        out.append(1.0 if b["share"] is None else b["share"])
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]


# ------------------------------------------------------------------------------------------------ whole windows

class Windows:
    """The whole windows of one tier (build/merge/windows_t{tier}_AB.parquet, or a checkpoint's windows_t{tier}_AB_TAG
    .parquet) as arrays: one entry per window row at the build ppm, molecules coded in molecule_id order. `n_mol`: the
    tier's molecule count when the last molecules may have no window row (a 5 ppm build); else the largest code + 1."""

    def __init__(self, tier: int, tag: str | None = None, n_mol: int | None = None):
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        from benchmark.merge_features_ab import windows_ab_path
        t = pq.read_table(windows_ab_path(tier, tag), columns=None)
        self.tier = tier
        self.mol = t.column("mol").to_numpy().astype(np.int64)
        self.urow = t.column("union_row").to_numpy()
        self.is_b = pc.equal(t.column("pool_tier").cast(pa.string()), "B").to_numpy(zero_copy_only=False)
        self.retier_b = t.column("retier_b").to_numpy(zero_copy_only=False)
        self.score = {"mean": t.column("ranker_mean").to_numpy(), "max": t.column("ranker_max").to_numpy(), "s1": t.column("ranker_s1").to_numpy()}
        self.scored = t.column("scored").to_numpy(zero_copy_only=False)
        self.is_answer = t.column("is_answer").to_numpy(zero_copy_only=False)
        self.is_answer_key = t.column("is_answer_key").to_numpy(zero_copy_only=False)
        self.in_ppm = {p: t.column(f"in_{p:g}ppm").to_numpy(zero_copy_only=False) for p in PPMS if f"in_{p:g}ppm" in t.column_names}
        self.n_mol = int(self.mol.max()) + 1 if len(self.mol) else 0
        if n_mol is not None:
            if self.n_mol > n_mol:
                raise ValueError(f"tier {tier}: a window row of molecule {self.n_mol - 1} for {n_mol} molecules")
            self.n_mol = int(n_mol)

    def tier_b(self) -> np.ndarray:
        """The class-2 candidate tier: tier-B rows and the would-be-B molecules' accepted answers."""
        return self.is_b | self.retier_b

    def mask(self, pool: str, ppm: float) -> np.ndarray:
        win = self.in_ppm[ppm]
        if pool == "AB":
            return win
        if pool == "A":  # re-tiered
            return win & ~self.tier_b()
        if pool == "A_first_round":
            return win & ~self.is_b
        if pool == "B":
            return win & self.tier_b()
        raise ValueError(pool)


def ranks_within(mol: np.ndarray, score: np.ndarray, tie: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """1-based rank within the molecule by score descending, ties by `tie`; 0 outside `mask`."""
    from benchmark.merge_features_ab import ranks_within as rw
    return rw(mol, score, tie, mask)


def first_rank(w: Windows, rank: np.ndarray, n_mol: int) -> np.ndarray:
    """Per molecule the first accepted position within the 25 (0 = a miss), from a per-row position (0 = not listed).
    Every listed row within the 25 must have been scored."""
    top = (rank >= 1) & (rank <= TOP)
    if not w.scored[top].all():
        raise ValueError(f"tier {w.tier}: {int((~w.scored[top]).sum())} unscored rows within the first 25")
    best = np.full(n_mol, TOP + 1)
    np.minimum.at(best, w.mol[top & w.is_answer], rank[top & w.is_answer])
    return np.where(best <= TOP, best, 0)


def r0_rank(w: Windows, pool: str, combine: str = "mean", ppm: float = 5.0) -> np.ndarray:
    return first_rank(w, ranks_within(w.mol, w.score[combine], w.urow, w.mask(pool, ppm)), w.n_mol)


def two_stage_positions(mol, tier_b, rank_ab, rank_a, rank_b, n_a, variant: str, param=None, top_a=None, score=None, tie=None, win=None) -> np.ndarray:
    """The per-row list position of a two-stage variant (0 = not listed) on one window, from the ranks over the whole
    window (rank_ab), among its tier-A rows (rank_a) and among its tier-B rows (rank_b), with n_a the tier-A rows per
    molecule:
      a        the tier-A list first, then the tier-B candidates in their order in the slots left
      b        the whole window in the ranker's order where the tier-A window is empty or its top score (top_a, per
               molecule) is below `param`, else (a)
      c        a tier prior: the tier-B scores multiplied by g = `param` before the sort (`score`, ties by `tie`)
      d        a cap: at most m = `param` tier-B candidates among the first places; the others after every tier-A one
    """
    listed = (rank_ab >= 1) if win is None else win
    if variant == "a":
        key = np.where(tier_b, n_a[mol] + rank_b, rank_a).astype(np.float64)
    elif variant == "b":
        fire = (n_a == 0) | (top_a < param)
        key = np.where(fire[mol], rank_ab, np.where(tier_b, n_a[mol] + rank_b, rank_a)).astype(np.float64)
    elif variant == "c":
        s = np.where(tier_b, score * param, score)
        return ranks_within(mol, s, tie, listed)
    elif variant == "d":
        key = np.where(~tier_b | (rank_b <= param), rank_ab, BIG + rank_b).astype(np.float64)
    else:
        raise ValueError(variant)
    key = np.where(listed, key, np.inf)
    return ranks_within(mol, -key, np.zeros(len(mol), np.int64), np.isfinite(key))


# ----------------------------------------------------------------------------------------------------- the tables

def load_ab(tier: int, ppm: float = 5.0, tag: str | None = None) -> dict[str, Table]:
    """The AB features table of a tier (a checkpoint's with `tag`) as {condition: Table}, with the per-molecule
    `mol_would_be` and `mol_n_dropped` and the per-row `row_tier_b` (the class-2 candidate tier)."""
    from benchmark.merge_features_ab import features_ab_path
    path = features_ab_path(tier, ppm, tag)
    T = load_tier(tier, path)
    df = pd.read_parquet(path, columns=["condition", "molecule_id", "candidate_tier", "would_be", "n_dropped", "top_score", "window_size_A", "window_size_B", "union_row"])
    u = df[["condition", "union_row"]]
    for cond, t in T.items():
        g = df[df["condition"] == cond]
        per = g.drop_duplicates("molecule_id").set_index("molecule_id").reindex(t.molecule_ids)
        t.mol_would_be = per["would_be"].fillna("?").to_numpy(dtype=object)
        t.mol_n_dropped = per["n_dropped"].fillna(0).to_numpy(np.int64)
        t.mol_top_score = per["top_score"].to_numpy(np.float64)
        t.row_tier_b = (g["candidate_tier"] == "B").to_numpy()
        t.row_union = u[(u["condition"] == cond).to_numpy()]["union_row"].to_numpy(np.int64)
    return T


def load_a(tier: int, would_be: np.ndarray) -> dict[str, Table]:
    """The first round's tier-A tables, class 2 re-tiered (tier 1: the would-be-B answers removed)."""
    T = load_tier(tier)
    for t in T.values():
        t.mol_would_be = would_be
        t.mol_n_dropped = np.zeros(t.n_mol, np.int64)
    T["class2"] = retier_a(T["class2"], would_be == "B")
    T["class2"].mol_would_be = would_be
    T["class2"].mol_n_dropped = np.zeros(T["class2"].n_mol, np.int64)
    return T


def fit_r5_ab(tables2: dict[str, Table], ratio: float, **kw) -> dict:
    """R5's fit (benchmark.merge_experiments.fit_r5) with the window rows the AB table leaves out counted back: every
    dropped row ranks below 25 and is not an answer, so it adds weight, and no answers, to the "> 25" rank bin of its
    molecule's margin bin. On a whole-window table (n_dropped 0) this is fit_r5 itself."""
    model = fit_r5(tables2, ratio, **kw)
    t = tables2["class2"]
    nd = getattr(t, "mol_n_dropped", None)
    if nd is None or not nd.any():
        return model
    rank_edges = FINE_RANK if model["fine"] else COARSE_RANK
    edges = model["margin_edges"] if model["use_margin"] else None
    wv = t.in_window
    d = nd > 0
    rb = np.concatenate([rank_bins(t.r_rank[wv], rank_edges), np.full(int(d.sum()), len(rank_edges) - 1)])
    mb = np.concatenate([margin_bins(t.margin[wv], edges), margin_bins(t.mol_margin[d], edges)])
    y = np.concatenate([t.is_answer[wv].astype(float), np.zeros(int(d.sum()))])
    mw = kw.get("mol_weight")
    wts = np.concatenate([np.ones(int(wv.sum())) if mw is None else mw[t.mol[wv]], nd[d].astype(float) * (1.0 if mw is None else mw[d])])
    nm = (len(edges) + 2) if edges is not None else 1
    p_win, n_win = table_rates(rb, mb, y, wts, len(rank_edges), nm, model["alpha"])
    model["p_window"], model["p_window_count"] = p_win.tolist(), n_win.round(3).tolist()
    model["dropped_rows_added"] = int(nd.sum())
    return model


# ------------------------------------------------------------------------------------------------------ readings

def groups_of(t: Table, tier: int) -> dict[str, np.ndarray]:
    wb = t.mol_would_be
    g = {"all": np.ones(t.n_mol, bool)}
    if tier == 1:
        g.update({"would_be_A": wb == "A", "would_be_B": wb == "B", "would_be_3": wb == "3", "np": t.mol_slice == "np", "linked": t.mol_linked})
        for s in sorted(set(t.mol_slice)):
            g[f"slice_{s}"] = t.mol_slice == s
    return g


def group_reading(rank: np.ndarray, masks: dict[str, np.ndarray]) -> dict:
    rr = rr_from_rank(rank)
    return {g: {"n": int(m.sum()), "mrr": round(float(rr[m].mean()), 4) if m.any() else None, "ci95": interval(rr[m]) if m.any() else None,
                "hit@1": round(float((rank[m] == 1).mean()), 4) if m.any() else None, "hit@25": round(float((rank[m] >= 1).mean()), 4) if m.any() else None}
            for g, m in masks.items()}


def paired_groups(rank_x: np.ndarray, rank_ref: np.ndarray, masks: dict[str, np.ndarray], ids) -> dict:
    a, b = rr_from_rank(rank_x), rr_from_rank(rank_ref)
    return {g: paired(a[m], b[m], ids[m]) for g, m in masks.items() if m.any()}


def rule_eval(T: dict[str, Table], rule: str, params: dict, model=None, conditions=CONDITIONS) -> dict[str, np.ndarray]:
    """Per condition the first-answer rank of a ladder rule at a point."""
    if rule == "R1_mean":
        T = {c: T[c] for c in conditions}
        T = with_library_score(T, "mean")
        rule = "R1"
    kw = dict(params)
    if rule == "R5d":
        kw = {"model": model, "demote": tuple(params["demote"])}
        rule = "R5"
    return {c: first_answer(T[c], positions(T[c], rule_order(T[c], rule, **kw))) for c in conditions}


def mixes_of(ranks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    rr = {c: rr_from_rank(ranks[c]) for c in ("class1", "class2")}
    return {m: mix_values(rr, m) for m in MIXES}


def choose_point(T2: dict[str, Table], rule: str, points: list[dict], mix: str, model=None) -> tuple[dict, float, list]:
    """The best point by the mix on tier 2 (the first of equals), and every point's tier-2 value."""
    vals = []
    for p in points:
        r = rule_eval(T2, rule, p, model, ("class1", "class2"))
        vals.append(float(mix_values({c: rr_from_rank(r[c]) for c in r}, mix).mean()))
    i = int(np.argmax(vals))
    return points[i], vals[i], vals


def ladder_points(rule: str, T2, mix: str, model=None) -> tuple[dict, float, list]:
    """A rule's grid on tier 2 and its chosen point; R1 and R1_mean are refined by 0.01 around the 0.05-grid optimum."""
    if rule in ("R1", "R1_mean"):
        pts = [{"c": c} for c in R1_GRID]
        best, v, vals = choose_point(T2, rule, pts, mix)
        fine = sorted({round(best["c"] + s, 2) for s in FINE_STEPS if 0.3 <= best["c"] + s <= 1.0} - {p["c"] for p in pts})
        pts2 = pts + [{"c": c} for c in fine]
        best, v, vals = choose_point(T2, rule, sorted(pts2, key=lambda p: p["c"]), mix)
        return best, v, [{"c": p["c"], "value": round(x, 5)} for p, x in zip(sorted(pts2, key=lambda p: p["c"]), vals)]
    if rule == "R2":
        pts = [{"c": c, "k": k} for c in R1_GRID for k in K_GRID]
    elif rule == "R5d":
        pts = [{"demote": [x, f]} for x in DEMOTE_X for f in DEMOTE_F]
    else:
        raise ValueError(rule)
    best, v, vals = choose_point(T2, rule, pts, mix, model)
    return best, v, [{**p, "value": round(x, 5)} for p, x in zip(pts, vals)]


def tier1_rule_reading(T1: dict[str, Table], ranks: dict[str, np.ndarray], ref_ranks: dict[str, dict[str, np.ndarray]]) -> dict:
    """A rule's tier-1 reading: every condition (all molecules), class 2 on the groups, the four mixes with intervals,
    and the paired differences against the reference rules (`ref_ranks`: name -> per-condition ranks)."""
    t2 = T1["class2"]
    ids = t2.molecule_ids
    masks = groups_of(t2, 1)
    out = {"conditions": {c: {"mrr": round(float(rr_from_rank(ranks[c]).mean()), 4), "ci95": interval(rr_from_rank(ranks[c]))} for c in CONDITIONS},
           "class2_groups": group_reading(ranks["class2"], {g: masks[g] for g in ("would_be_A", "would_be_B", "all", "np", "linked")}),
           "class1_groups": group_reading(ranks["class1"], {g: masks[g] for g in ("would_be_A", "would_be_B", "all", "np", "linked")})}
    mv = mixes_of(ranks)
    out["mixes"] = {m: {"value": round(float(v.mean()), 4), "ci95": interval(v)} for m, v in mv.items()}
    for name, ref in ref_ranks.items():
        rm = mixes_of(ref)
        d = {c: paired(rr_from_rank(ranks[c]), rr_from_rank(ref[c]), ids) for c in ("class1", "class1_k1", "class2")}
        d.update({f"class2_{g}": paired(rr_from_rank(ranks["class2"])[masks[g]], rr_from_rank(ref["class2"])[masks[g]], ids[masks[g]]) for g in ("would_be_A", "would_be_B")})
        d.update({m: paired(mv[m], rm[m], ids) for m in MIXES})
        out[f"paired_vs_{name}"] = d
    return out


# ------------------------------------------------------------------------------------------------- the experiments

def t1_ranker(W: dict[int, Windows], groups: dict[int, dict], ids: dict[int, np.ndarray]) -> tuple[dict, dict]:
    """T1: the ranker alone on the whole 5 ppm windows, A (re-tiered) against AB, for the three combinations."""
    out, ranks = {}, {}
    for tier, w in W.items():
        res = {}
        for c in COMBINES:
            ra, rab = r0_rank(w, "A", c), r0_rank(w, "AB", c)
            ranks[(tier, c, "A")], ranks[(tier, c, "AB")] = ra, rab
            res[c] = {"A": group_reading(ra, groups[tier]), "AB": group_reading(rab, groups[tier]), "AB_minus_A": paired_groups(rab, ra, groups[tier], ids[tier])}
        if tier == 1:
            res["A_first_round"] = group_reading(r0_rank(w, "A_first_round", "mean"), groups[tier])
        out[f"t{tier}"] = res
        log(f"T1 tier {tier}: " + "; ".join(f"{c} A {res[c]['A']['all']['mrr']} AB {res[c]['AB']['all']['mrr']}" for c in COMBINES))
    return out, ranks


def t4_two_stage(W: dict[int, Windows], groups: dict[int, dict], ids: dict[int, np.ndarray], r0: dict) -> dict:
    """T4: the two-stage variants on the whole 5 ppm windows (the ranker alone, mean), each against plain AB and A."""
    out = {}
    thresholds = None
    for tier in (2, 1):
        w = W[tier]
        win = w.in_ppm[5.0]
        tb = w.tier_b()
        score, mol, n = w.score["mean"], w.mol, w.n_mol
        r_ab = ranks_within(mol, score, w.urow, win)
        r_a = ranks_within(mol, score, w.urow, win & ~tb)
        r_b = ranks_within(mol, score, w.urow, win & tb)
        n_a = np.bincount(mol[win & ~tb], minlength=n)
        top_a = np.full(n, -np.inf)
        np.maximum.at(top_a, mol[win & ~tb], score[win & ~tb])
        if thresholds is None:  # the gate's grid: quantiles of tier 2's top tier-A score over its non-empty tier-A windows
            thresholds = [round(float(x), 5) for x in np.quantile(top_a[n_a > 0], GATE_QUANTILES)]
        variants = [("a", None)] + [("b", th) for th in [-np.inf] + thresholds] + [("c", g) for g in PRIOR_G] + [("d", m) for m in CAP_M]
        res = {"A": group_reading(r0[(tier, "mean", "A")], groups[tier]), "AB": group_reading(r0[(tier, "mean", "AB")], groups[tier]), "variants": []}
        neg = win & (r_ab <= 50)
        res["negative_scores_in_first_50"] = {"rows": int(neg.sum()), "negative": int((score[neg] < 0).sum())}
        for v, p in variants:
            pos = two_stage_positions(mol, tb, r_ab, r_a, r_b, n_a, v, p, top_a=top_a, score=score, tie=w.urow, win=win)
            rk = first_rank(w, pos, n)
            rec = {"variant": v, "param": (None if p is None else ("empty only" if p == -np.inf else p)), "groups": group_reading(rk, groups[tier]),
                   "minus_AB": paired_groups(rk, r0[(tier, "mean", "AB")], groups[tier], ids[tier]),
                   "minus_A": paired_groups(rk, r0[(tier, "mean", "A")], groups[tier], ids[tier])}
            if v == "b":
                fire = (n_a == 0) | (top_a < p)
                rec["gate_fires"] = {g: int(fire[m].sum()) for g, m in groups[tier].items() if g in ("all", "would_be_A", "would_be_B")}
                rec["quantile"] = None if p == -np.inf else GATE_QUANTILES[thresholds.index(p)]
            res["variants"].append(rec)
        out[f"t{tier}"] = res
    out["gate_thresholds"] = {"quantiles": list(GATE_QUANTILES), "values": thresholds, "of": "the top tier-A ranker score (mean) of tier 2's molecules with a non-empty tier-A window"}
    return out


def t2_share(t1: dict, t4: dict, ladder: dict, rr: dict, groups1: dict) -> dict:
    """T2: the class-2 score of A and of AB (and of the two-stage variants) as a function of the share s, and the
    breakeven; the mixes with the merge's (R1 at each pool's chosen point) class-1 and class-2 scores. Tier 2 has no
    would-be-B molecules: its curve takes tier 1's would-be-B reading as the B term."""
    out = {"shares": list(SHARES), "class2": {}, "mixes": {}}
    g = {"A": groups1["would_be_A"], "B": groups1["would_be_B"], "all": groups1["all"]}
    for c in COMBINES:
        a1, ab1 = t1["t1"][c]["A"], t1["t1"][c]["AB"]
        res = {}
        for tier in (1, 2):
            ref, x = t1[f"t{tier}"][c]["A"], t1[f"t{tier}"][c]["AB"]
            key_a = "would_be_A" if tier == 1 else "all"
            res[f"t{tier}"] = curve(ref[key_a]["mrr"], 0.0, x[key_a]["mrr"], ab1["would_be_B"]["mrr"])
            res[f"t{tier}"]["terms"] = {"a_A": ref[key_a]["mrr"], "a_AB": x[key_a]["mrr"], "b_A": 0.0, "b_AB": ab1["would_be_B"]["mrr"],
                                        "b_source": "tier 1 (would-be-B)" if tier == 2 else "tier 1"}
        res["t1"]["breakeven_ci95"] = breakeven_interval({"c2": rr_from_rank(rr[(1, c, "A")])}, {"c2": rr_from_rank(rr[(1, c, "AB")])}, g)
        assert a1["would_be_B"]["mrr"] == 0.0
        out["class2"][c] = res
    # the two-stage variants against A, tier 1 (and tier 2 with tier 1's B term)
    out["two_stage"] = []
    for i, v in enumerate(t4["t1"]["variants"]):
        v2 = t4["t2"]["variants"][i]
        a_ref1, a_ref2 = t4["t1"]["A"]["would_be_A"]["mrr"], t4["t2"]["A"]["all"]["mrr"]
        rec = {"variant": v["variant"], "param": v["param"],
               "t1": curve(a_ref1, 0.0, v["groups"]["would_be_A"]["mrr"], v["groups"]["would_be_B"]["mrr"]),
               "t2": curve(a_ref2, 0.0, v2["groups"]["all"]["mrr"], v["groups"]["would_be_B"]["mrr"])}
        out["two_stage"].append(rec)
    cands = [{"variant": "A", "param": None, "curve": curve(t4["t1"]["A"]["would_be_A"]["mrr"], 0.0, t4["t1"]["A"]["would_be_A"]["mrr"], 0.0)},
             {"variant": "AB", "param": None, "curve": out["class2"]["mean"]["t1"]}] + [{"variant": r["variant"], "param": r["param"], "curve": r["t1"]} for r in out["two_stage"]]
    out["two_stage_best_by_share_t1"] = best_by_share(cands, "curve")
    # the mixes with the merge: R1 at each pool's chosen point under each setting
    for sname, setting in SETTINGS.items():
        mix = setting["mix"]
        w1, w2, _ = MIXES[mix]
        res = {}
        for tier in (1, 2):
            pa, pab = ladder["A"][sname]["R1"], ladder["AB"][sname]["R1"]
            ra, rab = ladder["A"][sname]["R1"][f"_ranks_t{tier}"], ladder["AB"][sname]["R1"][f"_ranks_t{tier}"]
            key = "would_be_A" if tier == 1 else "all"
            m = groups1[key] if tier == 1 else np.ones(len(ra["class2"]), bool)
            c1a, c1ab = float(rr_from_rank(ra["class1"]).mean()), float(rr_from_rank(rab["class1"]).mean())
            aa, aab = float(rr_from_rank(ra["class2"])[m].mean()), float(rr_from_rank(rab["class2"])[m].mean())
            bab = float(rr_from_rank(ladder["AB"][sname]["R1"]["_ranks_t1"]["class2"])[groups1["would_be_B"]].mean())
            res[f"t{tier}"] = curve(aa, 0.0, aab, bab, c1a, c1ab, (w1, w2))
            res[f"t{tier}"]["terms"] = {"class1_A": round(c1a, 4), "class1_AB": round(c1ab, 4), "a_A": round(aa, 4), "a_AB": round(aab, 4), "b_AB": round(bab, 4),
                                        "rule_A": pa["params"], "rule_AB": pab["params"]}
        ra1, rab1 = ladder["A"][sname]["R1"]["_ranks_t1"], ladder["AB"][sname]["R1"]["_ranks_t1"]
        res["t1"]["breakeven_ci95"] = breakeven_interval({"c1": rr_from_rank(ra1["class1"]), "c2": rr_from_rank(ra1["class2"])},
                                                         {"c1": rr_from_rank(rab1["class1"]), "c2": rr_from_rank(rab1["class2"])}, g, (w1, w2))
        out["mixes"][sname] = {"mix": mix, "weights": [w1, w2], **res}
    return out


def t3_ladder(TA: dict[int, dict], TB: dict[int, dict]) -> dict:
    """T3: the ladder on AB and on A (re-tiered), chosen on tier 2 under each setting, read on tier 1; the R1 curve on
    both pools; the selection rule."""
    pools = {"A": TA, "AB": TB}
    out = {"A": {}, "AB": {}, "r1_curve": {}, "selection": {}}
    for pname, T in pools.items():
        r0 = {tier: rule_eval(T[tier], "R0", {}) for tier in (1, 2)}
        for sname, setting in SETTINGS.items():
            mix, ratio = setting["mix"], setting["ratio"]
            res = {}
            model = fit_r5_ab(T[2], ratio)
            for rule in ("R0",) + LADDER:
                if rule == "R0":
                    p, v2, grid_vals, ranks1, ranks2 = {}, float(mix_values({c: rr_from_rank(r0[2][c]) for c in ("class1", "class2")}, mix).mean()), [], r0[1], r0[2]
                else:
                    p, v2, grid_vals = ladder_points(rule, T[2], mix, model)
                    ranks1, ranks2 = rule_eval(T[1], rule, p, model), rule_eval(T[2], rule, p, model)
                rec = {"params": p, "tier2_mix": round(v2, 5), "grid": grid_vals,
                       "tier2": {c: round(float(rr_from_rank(ranks2[c]).mean()), 4) for c in CONDITIONS},
                       "tier1": tier1_rule_reading(T[1], ranks1, {"R0": r0[1]}), "_ranks_t1": ranks1, "_ranks_t2": ranks2}
                rec["tier2_mixes"] = {m: round(float(v.mean()), 4) for m, v in mixes_of(ranks2).items()}
                res[rule] = rec
            res["r5_fit"] = {"margin_edges": model["margin_edges"], "p_window": model["p_window"], "p_window_count": model["p_window_count"],
                             "dropped_rows_added": model.get("dropped_rows_added", 0)}
            res["_model_full"] = model
            out[pname][sname] = res
            log(f"T3 {pname} {sname}: " + "; ".join(f"{r} {res[r]['params']} t1 {res[r]['tier1']['mixes'][mix]['value']}" for r in ("R0",) + LADDER))
        # the R1 curve
        cur = []
        for c in R1_GRID:
            row = {"c": c}
            for tier in (1, 2):
                rk = rule_eval(T[tier], "R1", {"c": c})
                masks = groups_of(T[tier]["class2"], tier)
                rr2 = rr_from_rank(rk["class2"])
                row[f"t{tier}"] = {"class1": round(float(rr_from_rank(rk["class1"]).mean()), 4), "class1_k1": round(float(rr_from_rank(rk["class1_k1"]).mean()), 4),
                                   "class2": round(float(rr2.mean()), 4), **({"class2_would_be_A": round(float(rr2[masks["would_be_A"]].mean()), 4),
                                                                            "class2_would_be_B": round(float(rr2[masks["would_be_B"]].mean()), 4)} if tier == 1 else {}),
                                   **{m: round(float(v.mean()), 4) for m, v in mixes_of(rk).items()}}
            cur.append(row)
        out["r1_curve"][pname] = cur
    # the selection on AB (and on A for comparison), and AB against A rule by rule
    for pname in pools:
        out["selection"][pname] = {}
        for sname, setting in SETTINGS.items():
            mix = setting["mix"]
            res = out[pname][sname]
            vals = {r: res[r]["tier1"]["mixes"][mix] for r in LADDER}
            best = max(LADDER, key=lambda r: vals[r]["value"])
            lo = vals[best]["ci95"][0]
            pick = next(r for r in LADDER if vals[r]["value"] >= lo)
            ids = TA[1]["class2"].molecule_ids
            mv = {r: mix_values({c: rr_from_rank(res[r]["_ranks_t1"][c]) for c in ("class1", "class2")}, mix) for r in ("R0",) + LADDER}
            out["selection"][pname][sname] = {"mix": mix, "best_rule": best, "best_value": vals[best]["value"], "best_ci95": vals[best]["ci95"],
                                              "selected": pick, "selected_params": res[pick]["params"], "selected_value": vals[pick]["value"],
                                              "within_interval": [r for r in LADDER if vals[r]["value"] >= lo],
                                              "paired_vs_R1": {r: paired(mv[r], mv["R1"], ids) for r in ("R0",) + LADDER if r != "R1"},
                                              "beats_R1_by_more_than_spread": [r for r in LADDER if r != "R1" and paired(mv[r], mv["R1"], ids)["difference"] > SPREADS["t1"]]}
    # AB against A for each rule at its own chosen point, paired on tier 1 and tier 2
    out["AB_minus_A"] = {}
    for sname, setting in SETTINGS.items():
        mix = setting["mix"]
        rec = {}
        for rule in ("R0",) + LADDER:
            ra, rb = out["A"][sname][rule], out["AB"][sname][rule]
            ids1, ids2 = TA[1]["class2"].molecule_ids, TA[2]["class2"].molecule_ids
            m1 = groups_of(TB[1]["class2"], 1)
            ma, mb = mixes_of(ra["_ranks_t1"]), mixes_of(rb["_ranks_t1"])
            rec[rule] = {"t1_" + k: v for k, v in {"class1": paired(rr_from_rank(rb["_ranks_t1"]["class1"]), rr_from_rank(ra["_ranks_t1"]["class1"]), ids1),
                                                    "class2_would_be_A": paired(rr_from_rank(rb["_ranks_t1"]["class2"])[m1["would_be_A"]], rr_from_rank(ra["_ranks_t1"]["class2"])[m1["would_be_A"]], ids1[m1["would_be_A"]]),
                                                    "class2_would_be_B": paired(rr_from_rank(rb["_ranks_t1"]["class2"])[m1["would_be_B"]], rr_from_rank(ra["_ranks_t1"]["class2"])[m1["would_be_B"]], ids1[m1["would_be_B"]]),
                                                    "mix": paired(mb[mix], ma[mix], ids1)}.items()}
            rec[rule]["t2_class2"] = paired(rr_from_rank(rb["_ranks_t2"]["class2"]), rr_from_rank(ra["_ranks_t2"]["class2"]), ids2)
            rec[rule]["t2_class1"] = paired(rr_from_rank(rb["_ranks_t2"]["class1"]), rr_from_rank(ra["_ranks_t2"]["class1"]), ids2)
        out["AB_minus_A"][sname] = rec
    return out


def t5_window(W: dict[int, Windows], groups: dict[int, dict], ids: dict[int, np.ndarray], counts: dict) -> dict:
    """T5: the ranker alone (mean) on A and AB at 3, 5 and 10 ppm, paired against 5 ppm, with the coverage and the
    window sizes of T0."""
    out = {}
    for tier, w in W.items():
        res = {}
        base = {pool: r0_rank(w, pool, "mean", 5.0) for pool in ("A", "AB")}
        for p in PPMS:
            if p not in w.in_ppm:
                continue
            for pool in ("A", "AB"):
                rk = base[pool] if p == 5.0 else r0_rank(w, pool, "mean", p)
                rec = {"groups": group_reading(rk, groups[tier])}
                if p != 5.0:
                    rec["minus_5ppm"] = paired_groups(rk, base[pool], groups[tier], ids[tier])
                if pool == "AB":
                    rec["minus_A_5ppm"] = paired_groups(rk, base["A"], groups[tier], ids[tier])
                cov = counts[f"t{tier}"]["t0"].get(f"{p:g}ppm", {}).get(pool, {})
                rec["coverage"] = {g: cov[g] for g in ("all", "would_be_A", "would_be_B") if g in cov}
                res[f"{pool}_{p:g}ppm"] = rec
        out[f"t{tier}"] = res
    return out


def t6_confidence(W: dict[int, Windows], groups: dict[int, dict], r0: dict) -> dict:
    """T6: the top ranker score (mean) and the margin per molecule on A (re-tiered) and AB windows at 5 ppm: their
    quantiles, and hit@1, hit@25 and MRR per decile of the top score (the decile edges of the A windows' top score on
    the same molecules, so that both pools share the bins)."""
    out = {}
    for tier, w in W.items():
        res = {}
        top, second = {}, {}
        for pool in ("A", "AB"):
            mask = w.mask(pool, 5.0)
            r = ranks_within(w.mol, w.score["mean"], w.urow, mask)
            t1v = np.full(w.n_mol, np.nan)
            t2v = np.full(w.n_mol, np.nan)
            t1v[w.mol[r == 1]] = w.score["mean"][r == 1]
            t2v[w.mol[r == 2]] = w.score["mean"][r == 2]
            top[pool], second[pool] = t1v, t2v
        sets = {"t2": ("all",)} if tier == 2 else {"t1": ("would_be_A", "would_be_B", "all")}
        for gname in sets[f"t{tier}"]:
            m = groups[tier][gname]
            rec = {}
            ok = m & np.isfinite(top["A"])
            edges = np.quantile(top["A"][ok], np.linspace(0.1, 0.9, 9)) if ok.any() else None
            for pool in ("A", "AB"):
                tv, mv = top[pool], top[pool] - second[pool]
                fin = m & np.isfinite(tv)
                rk = r0[(tier, "mean", pool)]
                q = lambda v: [round(float(x), 4) for x in np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])] if len(v) else None  # noqa: E731
                mfin = fin & np.isfinite(mv)
                rec[pool] = {"n": int(fin.sum()), "top_score_quantiles": q(tv[fin]), "margin_quantiles": q(mv[mfin]),
                             "top_score_mean": round(float(tv[fin].mean()), 4) if fin.any() else None}
                if edges is not None:
                    dec = np.searchsorted(edges, tv, side="right")
                    rec[pool]["by_decile_of_A_top_score"] = [{"decile": int(d + 1), "n": int((fin & (dec == d)).sum()),
                                                              "hit@1": round(float((rk[fin & (dec == d)] == 1).mean()), 4) if (fin & (dec == d)).any() else None,
                                                              "hit@25": round(float((rk[fin & (dec == d)] >= 1).mean()), 4) if (fin & (dec == d)).any() else None,
                                                              "mrr": round(float(rr_from_rank(rk[fin & (dec == d)]).mean()), 4) if (fin & (dec == d)).any() else None}
                                                             for d in range(10)]
            rec["decile_edges"] = [round(float(x), 4) for x in edges] if edges is not None else None
            both = m & np.isfinite(top["A"]) & np.isfinite(top["AB"])
            rec["top_score_AB_minus_A"] = {"n": int(both.sum()), "mean": round(float((top["AB"][both] - top["A"][both]).mean()), 4) if both.any() else None,
                                           "share_top_from_tier_B": None}
            ab_top_b = np.zeros(w.n_mol, bool)
            r_ab = ranks_within(w.mol, w.score["mean"], w.urow, w.mask("AB", 5.0))
            ab_top_b[w.mol[(r_ab == 1) & w.tier_b()]] = True
            rec["top_score_AB_minus_A"]["share_top_from_tier_B"] = round(float(ab_top_b[m & np.isfinite(top["AB"])].mean()), 4)
            res[gname] = rec
        out[f"t{tier}"] = res
    return out


def truncation_check(W: dict[int, Windows], TB: dict[int, dict], ladder: dict) -> dict:
    """The kept-rows claim of merge_features_ab.py, checked: the tier's class-2 (and on tier 1 class-1) table rebuilt
    over every window row from the whole windows and the same hits, and R0, R1, R1_mean, R2 and R5d (at the AB chosen
    points, the R5 fit of the truncated tables) compared molecule by molecule; and R5's window fit on the whole tier-2
    class-2 table against the truncated fit with the dropped rows added back."""
    out = {}
    for tier, conds in ((1, ("class2", "class1")), (2, ("class2",))):
        w = W[tier]
        for cond in conds:
            t = TB[tier][cond]
            full = full_table(w, t)
            res = {}
            checks = [("R0", {}, None), ("R1", {"c": 0.7}, None), ("R1", {"c": 0.95}, None), ("R1_mean", {"c": 0.7}, None), ("R2", {"c": 0.85, "k": "window"}, None)]
            for sname in SETTINGS:
                rec = ladder["AB"][sname]["R5d"]
                checks.append(("R5d", rec["params"], ladder["AB"][sname]["_model_full"]))
            for rule, p, model in checks:
                a = rule_eval({cond: t}, rule, p, model, (cond,))[cond]
                b = rule_eval({cond: full}, rule, p, model, (cond,))[cond]
                res[f"{rule} {json.dumps(p)}"] = {"molecules_differing": int((a != b).sum()), "truncated_mrr": round(float(rr_from_rank(a).mean()), 5),
                                                  "whole_mrr": round(float(rr_from_rank(b).mean()), 5)}
            out[f"t{tier}_{cond}"] = res
            if tier == 2 and cond == "class2":
                m_trunc = ladder["AB"]["20/40/40"]["_model_full"]
                m_whole = fit_r5({**TB[2], "class2": full}, SETTINGS["20/40/40"]["ratio"])
                out["r5_window_fit_t2"] = {"max_abs_difference": float(np.max(np.abs(np.asarray(m_trunc["p_window"]) - np.asarray(m_whole["p_window"])))),
                                           "max_abs_difference_p_hit": float(np.max(np.abs(np.asarray(m_trunc["p_hit"]) - np.asarray(m_whole["p_hit"]))))}
    out["pass"] = all(v["molecules_differing"] == 0 for k, r in out.items() if k.startswith("t") for v in r.values()) and out["r5_window_fit_t2"]["max_abs_difference"] < 1e-9
    return out


def full_table(w: Windows, t: Table) -> Table:
    """One condition's table over every 5 ppm window row (from the whole windows) plus the truncated table's hits
    outside the window, with the truncated table's library columns; is_answer where the row was scored."""
    win = w.in_ppm[5.0]
    idx = np.flatnonzero(win)
    mol = w.mol[idx]
    rank = ranks_within(w.mol, w.score["mean"], w.urow, win)[idx]
    # the library columns of the truncated table's rows, matched by (molecule, union row); hits outside the window appended
    tw = np.flatnonzero(t.in_window)
    pos = pd.Series(np.arange(len(tw)), index=pd.MultiIndex.from_arrays([t.mol[tw], t.row_union[tw]]))
    j = pos.reindex(pd.MultiIndex.from_arrays([mol, w.urow[idx]])).to_numpy()
    has = ~np.isnan(j.astype(float))
    src = np.where(has, tw[np.nan_to_num(j, nan=0).astype(np.int64)], -1)
    def col(name, fill):
        v = getattr(t, name)
        return np.where(has, v[np.maximum(src, 0)], fill)
    out_hits = np.flatnonzero(t.hit & ~t.in_window)
    n_win = len(idx)
    key_codes = np.where(has, t.key[np.maximum(src, 0)], -1 - np.arange(n_win))  # unseen rows: unique negative codes
    size = np.bincount(mol, minlength=t.n_mol)
    mol_nq = np.ones(t.n_mol, np.int64)
    mol_nq[t.mol] = t.n_q
    d = {"tier": t.tier, "condition": t.condition, "n_mol": t.n_mol, "molecule_ids": t.molecule_ids}
    for k, v in t.__dict__.items():
        if k.startswith("mol_"):
            d[k] = v
    rows = {"mol": mol, "key": key_codes, "in_window": np.ones(n_win, bool), "hit": col("hit", False), "visible": col("visible", False),
            "is_answer": w.is_answer[idx], "cos": col("cos", 0.0), "sum_cos": col("sum_cos", 0.0), "n_rows": col("n_rows", 0), "n_match": col("n_match", 0),
            "n_q": mol_nq[mol], "lib_rank": col("lib_rank", 0), "r_rank": rank, "r_mean": w.score["mean"][idx].astype(np.float64),
            "r_max": w.score["max"][idx].astype(np.float64), "margin": t.mol_margin[mol], "window_size": size[mol], "comp": col("comp", -1),
            "window_index": col("window_index", -1)}
    for k in Table.ROW:
        rows[k] = np.concatenate([rows[k], getattr(t, k)[out_hits]])
    o = np.lexsort((rows["key"], rows["mol"]))
    for k in Table.ROW:
        d[k] = rows[k][o]
    return Table(**d)


# ----------------------------------------------------------------------------- T4b (an addition): two-stage in the merge

T4B_VARIANTS = (("A", None), ("AB", None), ("a", None), ("c", 0.5), ("c", 0.6), ("c", 0.7), ("c", 0.8), ("c", 0.9))
T4B_RULES = ("R1", "R1_mean")
T4B_CONDITIONS = ("class1", "class1_k1", "class2")


def variant_positions(w: Windows, condition: str, variant: str, param=None) -> np.ndarray:
    """The per-row window position (0 = not listed) of a window order on the 5 ppm windows: "A" (the tier-A rows
    only), "AB" (the whole window), or a two-stage variant of T4. Under class 2 the would-be-B answers are tier B;
    under the class-1 conditions every row keeps its pool tier."""
    win = w.in_ppm[5.0]
    tb = w.tier_b() if condition == "class2" else w.is_b
    score, mol = w.score["mean"], w.mol
    if variant == "A":
        return ranks_within(mol, score, w.urow, win & ~tb)
    r_ab = ranks_within(mol, score, w.urow, win)
    if variant == "AB":
        return r_ab
    r_a = ranks_within(mol, score, w.urow, win & ~tb)
    r_b = ranks_within(mol, score, w.urow, win & tb)
    n_a = np.bincount(mol[win & ~tb], minlength=w.n_mol)
    top_a = np.full(w.n_mol, -np.inf)
    np.maximum.at(top_a, mol[win & ~tb], score[win & ~tb])
    return two_stage_positions(mol, tb, r_ab, r_a, r_b, n_a, variant, param, top_a=top_a, score=score, tie=w.urow, win=win)


class RowIndex:
    """The whole windows' row of a (molecule, union row) pair."""

    def __init__(self, w: Windows):
        self.key = w.mol.astype(np.int64) * (1 << 34) + w.urow.astype(np.int64)
        self.order = np.argsort(self.key, kind="stable")
        self.sorted = self.key[self.order]

    def rows(self, mol: np.ndarray, urow: np.ndarray) -> np.ndarray:
        q = mol.astype(np.int64) * (1 << 34) + urow.astype(np.int64)
        j = np.searchsorted(self.sorted, q)
        j = np.minimum(j, len(self.sorted) - 1)
        if not (self.sorted[j] == q).all():
            raise ValueError("a table row missing from the whole windows")
        return self.order[j]


def variant_table(w: Windows, ri: RowIndex, t: Table, pos: np.ndarray) -> Table:
    """One condition's table for a window order: the window rows the order lists within the first 25, the library
    hits of the AB table `t` (in the window: at their position in this order, or out of the list when the order does
    not list them; outside: as in `t`), every library column from `t`. Exact for R1 and R1_mean, whose lists hold the
    promoted hits, then the window in this order, then the other hits."""
    tw = np.flatnonzero(t.in_window)
    wrow_of_t = ri.rows(t.mol[tw], t.row_union[tw])
    src = np.full(len(w.mol), -1, np.int64)
    src[wrow_of_t] = tw
    sel = ((pos >= 1) & (pos <= TOP)) | ((src >= 0) & t.hit[np.maximum(src, 0)])
    idx = np.flatnonzero(sel)
    top = idx[(pos[idx] >= 1) & (pos[idx] <= TOP)]
    if not w.scored[top].all():
        raise ValueError("an unscored row within the first 25 of a window order")
    has = src[idx] >= 0
    s = np.maximum(src[idx], 0)
    col = lambda name, fill: np.where(has, getattr(t, name)[s], fill)  # noqa: E731
    n = len(idx)
    rows = {"mol": w.mol[idx], "key": np.where(has, t.key[s], -1 - np.arange(n)), "in_window": pos[idx] >= 1, "hit": col("hit", False),
            "visible": col("visible", False), "is_answer": w.is_answer[idx], "cos": col("cos", 0.0), "sum_cos": col("sum_cos", 0.0), "n_rows": col("n_rows", 0),
            "n_match": col("n_match", 0), "n_q": np.ones(n, np.int64), "lib_rank": col("lib_rank", 0), "r_rank": pos[idx].astype(np.int64),
            "r_mean": w.score["mean"][idx].astype(np.float64), "r_max": w.score["max"][idx].astype(np.float64), "margin": t.mol_margin[w.mol[idx]],
            "window_size": t.mol_window_size[w.mol[idx]], "comp": col("comp", -1), "window_index": col("window_index", -1)}
    out_hits = np.flatnonzero(t.hit & ~t.in_window)
    for k in Table.ROW:
        rows[k] = np.concatenate([rows[k], getattr(t, k)[out_hits]])
    o = np.lexsort((rows["key"], rows["mol"]))
    d = {"tier": t.tier, "condition": t.condition, "n_mol": t.n_mol, "molecule_ids": t.molecule_ids}
    d.update({k: v for k, v in t.__dict__.items() if k.startswith("mol_")})
    d.update({k: rows[k][o] for k in Table.ROW})
    return Table(**d)


def t4b_merge(W: dict[int, Windows], TB: dict[int, dict], groups: dict[int, dict], ladder: dict) -> dict:
    """T4b, an addition: the window orders of T4 inside the merge's first two rungs (R1 and R1_mean), the cutoff
    chosen on tier 2 for each order under each setting and read on tier 1; the mixes' share curves against the tier-A
    order, and a check that the "A" and "AB" orders reproduce T3's readings at T3's points."""
    tabs = {}
    for tier in (1, 2):
        ri = RowIndex(W[tier])
        for v, p in T4B_VARIANTS:
            pos = {lab: variant_positions(W[tier], lab, v, p) for lab in ("class1", "class2")}  # the class-1 conditions share their tiers
            tabs[(tier, v, p)] = {c: variant_table(W[tier], ri, TB[tier][c], pos["class2" if c == "class2" else "class1"]) for c in T4B_CONDITIONS}
        del ri
    g1 = groups[1]
    gm = {"A": g1["would_be_A"], "B": g1["would_be_B"], "all": g1["all"]}
    out = {"variants": [{"variant": v, "param": p} for v, p in T4B_VARIANTS], "rules": list(T4B_RULES), "settings": {}}
    for sname, setting in SETTINGS.items():
        mix = setting["mix"]
        w1, w2, _ = MIXES[mix]
        res = {}
        for rule in T4B_RULES:
            recs = []
            ref = None
            for v, p in T4B_VARIANTS:
                T2, T1 = tabs[(2, v, p)], tabs[(1, v, p)]
                best, v2, grid_vals = ladder_points(rule, T2, mix)
                r1 = rule_eval(T1, rule, best, conditions=T4B_CONDITIONS)
                r2 = rule_eval(T2, rule, best, conditions=T4B_CONDITIONS)
                rr1 = {c: rr_from_rank(r1[c]) for c in T4B_CONDITIONS}
                rr2 = {c: rr_from_rank(r2[c]) for c in T4B_CONDITIONS}
                rec = {"variant": v, "param": p, "params": best, "tier2_mix": round(v2, 5),
                       "t1": {"class1": round(float(rr1["class1"].mean()), 4), "class1_k1": round(float(rr1["class1_k1"].mean()), 4),
                              **{f"class2_{k}": round(float(rr1["class2"][m].mean()), 4) for k, m in gm.items()},
                              "mix": round(float((w1 * rr1["class1"] + w2 * rr1["class2"]).mean()), 4)},
                       "t2": {"class1": round(float(rr2["class1"].mean()), 4), "class2": round(float(rr2["class2"].mean()), 4),
                              "mix": round(float((w1 * rr2["class1"] + w2 * rr2["class2"]).mean()), 4)},
                       "_rr1": rr1, "_rr2": rr2}
                if v == "A":
                    ref = rec
                recs.append(rec)
            ids1, ids2 = TB[1]["class2"].molecule_ids, TB[2]["class2"].molecule_ids
            for rec in recs:
                a, b = ref["_rr1"], rec["_rr1"]
                rec["t1_minus_A"] = {"class1": paired(b["class1"], a["class1"], ids1), "class2_would_be_A": paired(b["class2"][gm["A"]], a["class2"][gm["A"]], ids1[gm["A"]]),
                                     "class2_would_be_B": paired(b["class2"][gm["B"]], a["class2"][gm["B"]], ids1[gm["B"]])}
                rec["t2_minus_A"] = {"class1": paired(rec["_rr2"]["class1"], ref["_rr2"]["class1"], ids2), "class2": paired(rec["_rr2"]["class2"], ref["_rr2"]["class2"], ids2)}
                rec["curve_t1"] = curve(ref["t1"]["class2_A"], 0.0, rec["t1"]["class2_A"], rec["t1"]["class2_B"], ref["t1"]["class1"], rec["t1"]["class1"], (w1, w2))
                rec["curve_t2"] = curve(ref["t2"]["class2"], 0.0, rec["t2"]["class2"], rec["t1"]["class2_B"], ref["t2"]["class1"], rec["t2"]["class1"], (w1, w2))
                rec["curve_t1"]["breakeven_ci95"] = breakeven_interval({"c1": a["class1"], "c2": a["class2"]}, {"c1": b["class1"], "c2": b["class2"]}, gm, (w1, w2)) if rec is not ref else None
            res[rule] = recs
            res[f"{rule}_best_by_share"] = best_by_share(recs, "curve_t1")
        # the check: the "A" and "AB" orders at T3's points reproduce T3
        chk = {}
        for v, pool in (("A", "A"), ("AB", "AB")):
            pt = ladder[pool][sname]["R1"]["params"]
            r1 = rule_eval(tabs[(1, v, None)], "R1", pt, conditions=T4B_CONDITIONS)
            t3 = ladder[pool][sname]["R1"]["_ranks_t1"]
            chk[pool] = {c: int((r1[c] != t3[c]).sum()) for c in T4B_CONDITIONS}
        res["reproduces_t3_R1"] = {"molecules_differing": chk, "pass": all(x == 0 for d in chk.values() for x in d.values())}
        out["settings"][sname] = {"mix": mix, **res}
        log(f"T4b {sname}: " + "; ".join(f"{r['variant']}{'' if r['param'] is None else r['param']} {r['params']} t1 mix {r['t1']['mix']}" for r in res["R1"]))
    return out


def best_by_share(recs: list[dict], key: str) -> list[dict]:
    """Per share, the variant with the highest curve value (the first of equals, in the variants' order)."""
    out = []
    for i, s in enumerate(SHARES):
        vals = [r[key]["x"][i] for r in recs]
        j = int(np.argmax(vals))
        out.append({"share": s, "variant": recs[j]["variant"], "param": recs[j]["param"], "value": vals[j]})
    return out


# ------------------------------------------------------------------------------------------------------- README tables

SHORT = {"even": "even", "mostly known (50/30/20)": "50/30/20", "mostly new (20/40/40)": "20/40/40", "classes 1 and 2 only (60/40/0)": "60/40/0"}
GROUPS3 = ("would_be_A", "would_be_B", "all")
GNAME = {"would_be_A": "would-be A", "would_be_B": "would-be B", "would_be_3": "would-be 3", "all": "all", "np": "np", "linked": "linked",
         "slice_gnps": "gnps", "slice_np": "np slice", "slice_tb": "tb"}


def f3(x) -> str:
    return "-" if x is None else f"{x:.3f}"


def f4(x) -> str:
    return "-" if x is None else f"{x:.4f}"


def fd(d: dict, nd: int = 3) -> str:
    if d is None:
        return "-"
    return f"{d['difference']:+.{nd}f} [{d['ci95'][0]:+.{nd}f}, {d['ci95'][1]:+.{nd}f}]"


def fci(v: dict) -> str:
    return f"{v['mrr']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"


def fbe(b: dict) -> str:
    if b["kind"] == "never":
        return "never"
    if b["kind"] == "always":
        return "0 (always)"
    return f"{b['share']:.3f}" + (" (better below)" if b["kind"] == "below" else "")


def fparams(p) -> str:
    if not p:
        return "-"
    out = []
    for k, v in p.items():
        out.append(f"{k} ({', '.join(f'{x:g}' for x in v)})" if isinstance(v, list) else f"{k} {v}")
    return ", ".join(out)


def readme_tables(doc: dict, counts: dict) -> str:
    """The README's tables, from experiments.json and features_counts.json only."""
    L = []
    mixes = list(MIXES)
    # ---- counts and sanity
    L.append("### The build\n")
    L.append("| tier | molecules | spectra | union of the 10 ppm windows (rows read) | build ppm | window rows | tier-B fingerprints computed by this build | tier-B rows without a fingerprint | tier-A rows without an embedding | rows scored | per-spectrum rows (5 ppm) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for t in (1, 2):
        c = counts[f"t{t}"]
        tm = c["timing_s"]
        L.append(f"| {t} | {c['molecules']:,} | {c['spectra']:,} | {c['reader']['rows_kept']:,} | {c['build_ppm']:g} | {c['window_rows']:,} | {tm['fingerprints_computed']:,} | "
                 f"{c['tier_B_rows_without_fingerprint']:,} | {c['tier_A_rows_without_embedding']:,} | {tm['scored_rows']:,} | {c['spectrum_score_rows']:,} |")
    L.append("\n| tier, table | rows (5 conditions) | window rows | kept window rows | window size median / p90 / mean | empty windows | answer in window: key / scorer |")
    L.append("|---|---|---|---|---|---|---|")
    for t in (1, 2):
        for name, v in counts[f"t{t}"]["tables"].items():
            L.append(f"| t{t} AB {name} | {v['rows']:,} | {v['window_rows']:,} | {v['kept_window_rows']:,} | {v['window_size_median']:g} / {v['window_size_p90']:g} / {v['window_size_mean']:g} | "
                     f"{v['empty_windows']} | {v['answer_key_in_window']:,} / {v['answer_in_window_scorer']:,} |")
    L.append("\n### Sanity checks\n")
    b = counts["b_path_check"]
    L.append("| check | reading | rule | pass |")
    L.append("|---|---|---|---|")
    L.append(f"| tier-B path on {b['sample']:,} tier-A keys against their precomputed vectors | max abs difference {b['max_abs_difference']:.2e}; identical {b['share_identical_vectors']:.4f}; "
             f"min cosine {b['min_cosine_to_precomputed']:.6f} | {b['rule']} | {'yes' if b['pass'] else 'no'} |")
    for t in (1, 2):
        wb = counts["would_be"][f"t{t}"]
        L.append(f"| t{t} would-be tiers against results/merge/estimate.json | {', '.join(f'{k} {v:,}' for k, v in sorted(wb['counts'].items()))} | equal | {'yes' if wb['pass'] else 'no'} |")
    for t in (1, 2):
        s = counts[f"t{t}"]["sanity"]
        a = s["tier_A_rows_vs_first_round"]
        L.append(f"| t{t} tier-A rows of the 5 ppm AB windows against the first round's windows | {a['matched']:,} of {a['first_round_window_rows']:,} matched "
                 f"({a['only_in_ab']} / {a['only_in_first_round']} unmatched); ranker_mean max abs difference {a['ranker_mean_max_abs_difference']:.1e}; "
                 f"rank among tier A differs for {a['rank_among_tier_A_differs']} | {a['rule']} | {'yes' if a['pass'] else 'no'} |")
        c = s["answer_in_window_would_be_A"]
        L.append(f"| t{t} answer in the window, would-be-A molecules | first round {c['first_round_A_key']:,}; A {c['A_key']:,}; AB {c['AB_key']:,} (by the scorer: A {c['A_scorer']:,}, AB {c['AB_scorer']:,}) | "
                 f"{c.get('rule', 'unchanged')} | {'yes' if c['pass'] else 'no'} |")
        w = s["window_size_5ppm"]
        L.append(f"| t{t} window size at 5 ppm (AB) | median {w['median']:g}, p90 {w['p90']:g}, mean {w['mean']:g} | {w['expected_median']} | see text |")
        r = s["R0_tier_A_rows_vs_first_round"]
        L.append(f"| t{t} ranker alone on the tier-A rows of the AB windows (no re-tiering) | {r['from_ab_windows']:.4f} against {r['first_round_table']:.4f} ({r['molecules_differing']} molecules differ) | within 0.002 | {'yes' if r['pass'] else 'no'} |")
        for name, v in counts[f"t{t}"].get("rebuild_consistency", {}).items():
            L.append(f"| t{t} AB {name} table: the 5 ppm build against the 10 ppm build | rows {v['rows_old']:,} / {v['rows_new']:,} ({v['only_old']} / {v['only_new']} unmatched); ranker_mean max abs difference "
                     f"{v['ranker_mean_max_abs_difference']:.1e}; ranks differ {v['ranker_rank_differs']}, answers differ {v['is_answer_differs']} | same rows, scores within 5e-4 | {'yes' if v['pass'] else 'no'} |")
    tc = doc["truncation_check"]
    worst = max(v["molecules_differing"] for k, r in tc.items() if k.startswith("t") for v in r.values())
    n_checks = sum(len(r) for k, r in tc.items() if k.startswith("t"))
    L.append(f"| the kept rows against the whole windows ({n_checks} rule readings on t1 class2, t1 class1, t2 class2) | at most {worst} molecules differ; R5's window fit max abs difference "
             f"{tc['r5_window_fit_t2']['max_abs_difference']:.1e} | identical | {'yes' if tc['pass'] else 'no'} |")
    if "reader_check" in doc:
        r = doc["reader_check"]
        L.append(f"| the reader at the tier-1 answers' exact masses (5 ppm) against results/pool/coverage.json | AB median / p90 / max {r['tier A + B']['reader']['median']:g} / "
                 f"{r['tier A + B']['reader']['p90']:g} / {r['tier A + B']['reader']['max']:,}; tier A {r['tier A']['reader']['median']:g} / {r['tier A']['reader']['p90']:g} / "
                 f"{r['tier A']['reader']['max']:,} | equal | {'yes' if r['pass'] else 'no'} |")
    rc = doc["retier_check"]
    L.append(f"| the re-tiering on tier 1, class 2 | A: {rc['would_be_B_answer_rows_in_A_window']} would-be-B answer rows in the window ({rc['A_rows_removed']} rows removed); "
             f"AB: {rc['would_be_B_answer_rows_in_AB_window']} rows for {rc['would_be_B_molecules_with_answer_in_AB_window']} molecules, {rc['would_be_B_answer_rows_labelled_B_in_AB']} labelled tier B | "
             f"none in A; all in AB as tier B | {'yes' if rc['would_be_B_answer_rows_in_A_window'] == 0 and rc['would_be_B_answer_rows_labelled_B_in_AB'] == rc['would_be_B_answer_rows_in_AB_window'] else 'no'} |")
    # ---- T0
    L.append("\n### T0: coverage\n")
    L.append("The answer in the window by the answer's pool key (by the scorer's rule where it differs); A is re-tiered (the would-be-B answers are not in tier A).\n")
    ppms = [p for p in ("3ppm", "5ppm", "10ppm") if p in counts["t1"]["t0"]]
    L.append("| tier, group | n | " + " | ".join(f"A {p}" for p in ppms) + " | " + " | ".join(f"AB {p}" for p in ppms) + " | window size A median / p90 at 5 ppm | AB median / p90 at 5 ppm |")
    L.append("|---|---|" + "---|" * (2 * len(ppms)) + "---|---|")
    for t in (1, 2):
        t0 = counts[f"t{t}"]["t0"]
        gs = ("all", "would_be_A", "would_be_B", "would_be_3", "slice_gnps", "slice_np", "slice_tb") if t == 1 else ("all",)
        for g in gs:
            cells = []
            for pool in ("A", "AB"):
                for p in ppms:
                    v = t0[p][pool][g]
                    cells.append(f"{v['answer_key_in_window']:,}" + (f" ({v['answer_in_window_scorer']:,})" if v["answer_in_window_scorer"] != v["answer_key_in_window"] else ""))
            a5, b5 = t0["5ppm"]["A"][g], t0["5ppm"]["AB"][g]
            L.append(f"| t{t} {GNAME[g]} | {a5['n']:,} | " + " | ".join(cells) + f" | {a5['window_size_median']:g} / {a5['window_size_p90']:g} | {b5['window_size_median']:g} / {b5['window_size_p90']:g} |")
    # ---- T1
    L.append("\n### T1: the ranker alone, A against AB (5 ppm, whole windows)\n")
    L.append("| combine | tier, group | n | A | AB | AB − A (paired) |")
    L.append("|---|---|---|---|---|---|")
    for c in COMBINES:
        for t in (1, 2):
            r = doc["t1_ranker"][f"t{t}"][c]
            gs = ("would_be_A", "would_be_B", "all", "would_be_3", "np", "linked", "slice_gnps", "slice_tb") if t == 1 else ("all",)
            for g in gs:
                L.append(f"| {c} | t{t} {GNAME[g]} | {r['A'][g]['n']:,} | {fci(r['A'][g])} | {fci(r['AB'][g])} | {fd(r['AB_minus_A'].get(g))} |")
    fr = doc["t1_ranker"]["t1"]["A_first_round"]
    lf = doc["meta"]["library_first_anchor_t1"]
    L.append(f"\nThe first round's tier-A table without the re-tiering (mean): would-be A {fr['would_be_A']['mrr']:.3f}, would-be B {fr['would_be_B']['mrr']:.3f}, all {fr['all']['mrr']:.3f}. "
             f"The library-first anchor on tier 1 ({lf['source']}): {lf['mrr']:.3f}.")
    L.append("\nhit@1 and hit@25 (mean combine):\n")
    L.append("| tier, group | A hit@1 | AB hit@1 | A hit@25 | AB hit@25 |")
    L.append("|---|---|---|---|---|")
    for t in (1, 2):
        r = doc["t1_ranker"][f"t{t}"]["mean"]
        for g in (GROUPS3 if t == 1 else ("all",)):
            L.append(f"| t{t} {GNAME[g]} | {r['A'][g]['hit@1']:.3f} | {r['AB'][g]['hit@1']:.3f} | {r['A'][g]['hit@25']:.3f} | {r['AB'][g]['hit@25']:.3f} |")
    # ---- T2
    sh = doc["t2_share"]
    L.append("\n### T2: the share curve\n")
    L.append("Class-2 MRR@25 at tier-B share s: (1 − s) · MRR(would-be A) + s · MRR(would-be B); tier A scores 0 on the would-be-B molecules. "
             "Tier 2 has no would-be-B molecule: its curve takes tier 1's would-be-B reading.\n")
    L.append("| combine | tier | pool | " + " | ".join(f"s {x:g}" for x in sh["shares"]) + " | breakeven (AB overtakes A) |")
    L.append("|---|---|---|" + "---|" * len(sh["shares"]) + "---|")
    for c in COMBINES:
        for t in (1, 2):
            v = sh["class2"][c][f"t{t}"]
            ci = v.get("breakeven_ci95")
            L.append(f"| {c} | t{t} | A | " + " | ".join(f"{x:.3f}" for x in v["reference"]) + " | |")
            L.append(f"| {c} | t{t} | AB | " + " | ".join(f"{x:.3f}" for x in v["x"]) + f" | {fbe(v['breakeven'])}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "") + " |")
    L.append("\nThe mixes, with the merge (R1 at each pool's cutoff chosen on tier 2) giving class 1 and class 2, class 3 at 0:\n")
    L.append("| setting (mix) | tier | pool | R1 cutoff | class 1 | " + " | ".join(f"s {x:g}" for x in sh["shares"]) + " | breakeven |")
    L.append("|---|---|---|---|---|" + "---|" * len(sh["shares"]) + "---|")
    for sname, v in sh["mixes"].items():
        for t in (1, 2):
            r = v[f"t{t}"]
            ci = r.get("breakeven_ci95")
            L.append(f"| {sname} | t{t} | A | {fparams(r['terms']['rule_A'])} | {r['terms']['class1_A']:.3f} | " + " | ".join(f"{x:.3f}" for x in r["reference"]) + " | |")
            L.append(f"| {sname} | t{t} | AB | {fparams(r['terms']['rule_AB'])} | {r['terms']['class1_AB']:.3f} | " + " | ".join(f"{x:.3f}" for x in r["x"]) + f" | {fbe(r['breakeven'])}"
                     + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "") + " |")
    # ---- T3
    L.append("\n### T3: the ladder on AB next to the ladder on A\n")
    lad = doc["t3_ladder"]
    for sname, setting in SETTINGS.items():
        mix = setting["mix"]
        L.append(f"\n**{sname} setting** (points chosen on tier 2 by the {SHORT[mix]} mix; tier-1 readings; class 2 on the three groups):\n")
        L.append("| pool | rule | chosen point | class1 | class1_k1 | class1_k3 | class1_k10 | class2 would-be A | class2 would-be B | class2 all | " + " | ".join(SHORT[m] for m in mixes) + f" | {SHORT[mix]} interval | tier-2 {SHORT[mix]} |")
        L.append("|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(mixes) + "---|---|")
        for pool in ("A", "AB"):
            for rule in ("R0",) + LADDER:
                v = lad[pool][sname][rule]
                t1 = v["tier1"]
                c, g2 = t1["conditions"], t1["class2_groups"]
                L.append(f"| {pool} | {rule} | {fparams(v['params'])} | " + " | ".join(f"{c[k]['mrr']:.3f}" for k in CONDITIONS[:4]) + " | "
                         + " | ".join(f"{g2[g]['mrr']:.3f}" for g in GROUPS3) + " | " + " | ".join(f"{t1['mixes'][m]['value']:.3f}" for m in mixes)
                         + f" | [{t1['mixes'][mix]['ci95'][0]:.3f}, {t1['mixes'][mix]['ci95'][1]:.3f}] | {v['tier2_mixes'][mix]:.3f} |")
        L.append(f"\nAB − A for each rule at its own chosen point, paired (tier 1, and tier 2's class 2 and class 1):\n")
        L.append(f"| rule | t1 class1 | t1 class2 would-be A | t1 class2 would-be B | t1 {SHORT[mix]} | t2 class1 | t2 class2 |")
        L.append("|---|---|---|---|---|---|---|")
        for rule in ("R0",) + LADDER:
            d = lad["AB_minus_A"][sname][rule]
            L.append(f"| {rule} | {fd(d['t1_class1'])} | {fd(d['t1_class2_would_be_A'])} | {fd(d['t1_class2_would_be_B'])} | {fd(d['t1_mix'])} | {fd(d['t2_class1'])} | {fd(d['t2_class2'])} |")
    L.append("\nThe selection rule on each pool (the simplest rule within the interval of the best at the mix, tier 1):\n")
    L.append("| pool | setting | best rule (value, interval) | within the interval | selected (point, value) | beats R1 by more than 0.011 | " + " | ".join(f"{r} − R1" for r in ("R0",) + LADDER[1:]) + " |")
    L.append("|---|---|---|---|---|---|" + "---|" * len(("R0",) + LADDER[1:]))
    for pool in ("A", "AB"):
        for sname in SETTINGS:
            s = lad["selection"][pool][sname]
            L.append(f"| {pool} | {sname} | {s['best_rule']} ({s['best_value']:.4f}, [{s['best_ci95'][0]:.4f}, {s['best_ci95'][1]:.4f}]) | {', '.join(s['within_interval'])} | "
                     f"{s['selected']} ({fparams(s['selected_params'])}, {s['selected_value']:.4f}) | {', '.join(s['beats_R1_by_more_than_spread']) or 'none'} | "
                     + " | ".join(fd(s["paired_vs_R1"][r]) for r in ("R0",) + LADDER[1:]) + " |")
    L.append("\nThe R1 curve on both pools (tier 1 class 2 on the groups; the mixes over all molecules):\n")
    L.append("| c | pool | t1 class1 | t1 class1_k1 | t1 class2 would-be A | t1 class2 would-be B | t1 class2 | t1 20/40/40 | t1 even | t2 class1 | t2 class2 | t2 20/40/40 | t2 even |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ra, rb in zip(lad["r1_curve"]["A"], lad["r1_curve"]["AB"]):
        for pool, r in (("A", ra), ("AB", rb)):
            a, b = r["t1"], r["t2"]
            L.append(f"| {r['c']:.2f} | {pool} | {a['class1']:.3f} | {a['class1_k1']:.3f} | {a['class2_would_be_A']:.3f} | {a['class2_would_be_B']:.3f} | {a['class2']:.3f} | "
                     f"{a['mostly new (20/40/40)']:.3f} | {a['even']:.3f} | {b['class1']:.3f} | {b['class2']:.3f} | {b['mostly new (20/40/40)']:.3f} | {b['even']:.3f} |")
    # ---- T4
    t4 = doc["t4_two_stage"]
    L.append("\n### T4: two-stage variants (the ranker alone, mean, 5 ppm)\n")
    L.append(f"Gate thresholds (b): the {', '.join(f'{q:g}' for q in t4['gate_thresholds']['quantiles'])} quantiles of {t4['gate_thresholds']['of']}: "
             + ", ".join(f"{x:.4f}" for x in t4["gate_thresholds"]["values"]) + ".\n")
    L.append("| variant | t1 would-be A | t1 would-be B | t1 all | t2 all | t1 would-be A − A | t2 − A | t1 would-be A − AB | t1 would-be B − AB | t2 − AB | breakeven against A (t1) | against A (t2 with t1's B term) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    a1, ab1, a2, ab2 = t4["t1"]["A"], t4["t1"]["AB"], t4["t2"]["A"], t4["t2"]["AB"]
    L.append(f"| A (re-tiered) | {a1['would_be_A']['mrr']:.3f} | {a1['would_be_B']['mrr']:.3f} | {a1['all']['mrr']:.3f} | {a2['all']['mrr']:.3f} | - | - | | | | | |")
    L.append(f"| AB | {ab1['would_be_A']['mrr']:.3f} | {ab1['would_be_B']['mrr']:.3f} | {ab1['all']['mrr']:.3f} | {ab2['all']['mrr']:.3f} | | | - | - | - | "
             f"{fbe(sh['class2']['mean']['t1']['breakeven'])} | {fbe(sh['class2']['mean']['t2']['breakeven'])} |")
    for v1, v2, cv in zip(t4["t1"]["variants"], t4["t2"]["variants"], sh["two_stage"]):
        name = {"a": "(a) A first", "b": "(b) gate", "c": "(c) prior g", "d": "(d) cap m"}[v1["variant"]]
        par = "" if v1["param"] is None else (f" {v1['param']}" if isinstance(v1["param"], str) else f" {v1['param']:g}") + (f" (q {v1['quantile']:g})" if v1.get("quantile") else "")
        g1, g2 = v1["groups"], v2["groups"]
        L.append(f"| {name}{par} | {g1['would_be_A']['mrr']:.3f} | {g1['would_be_B']['mrr']:.3f} | {g1['all']['mrr']:.3f} | {g2['all']['mrr']:.3f} | {fd(v1['minus_A']['would_be_A'])} | "
                 f"{fd(v2['minus_A']['all'])} | {fd(v1['minus_AB']['would_be_A'])} | {fd(v1['minus_AB']['would_be_B'])} | {fd(v2['minus_AB']['all'])} | {fbe(cv['t1']['breakeven'])} | {fbe(cv['t2']['breakeven'])} |")
    L.append("\nThe best order at each share (tier 1, class 2; A, AB and every variant above):\n")
    L.append("| share | " + " | ".join(f"{b['share']:g}" for b in sh["two_stage_best_by_share_t1"]) + " |")
    L.append("|---|" + "---|" * len(sh["two_stage_best_by_share_t1"]))
    vname = lambda b: b["variant"] + ("" if b["param"] is None else (f" {b['param']}" if isinstance(b["param"], str) else f" {b['param']:g}"))  # noqa: E731
    L.append("| best | " + " | ".join(f"{vname(b)} ({b['value']:.3f})" for b in sh["two_stage_best_by_share_t1"]) + " |")
    # ---- T4b
    t4b = doc.get("t4b_merge")
    if t4b:
        L.append("\n### T4b (an addition): the window orders inside the merge\n")
        L.append("R1 and R1_mean with the window in each order, the cutoff chosen on tier 2 for each order; tier-1 readings, paired against the tier-A order; "
                 "the mix's share curve against the tier-A order (tier 2 with tier 1's B term).\n")
        for sname, v in t4b["settings"].items():
            for rule in t4b["rules"]:
                L.append(f"\n**{sname} setting, {rule}** ({SHORT[v['mix']]} mix):\n")
                L.append("| order | cutoff | t1 class1 | t1 class1_k1 | t1 class2 would-be A | t1 class2 would-be B | t1 mix | t2 class1 | t2 class2 | t2 mix | class1 − A | would-be A − A | would-be B − A | "
                         "t2 class2 − A | mix at s 0 / 0.1 / 0.25 / 0.5 (t1) | breakeven t1 | breakeven t2 |")
                L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
                for r in v[rule]:
                    name = {"A": "A", "AB": "AB", "a": "(a) A first", "c": "(c) prior"}[r["variant"]] + ("" if r["param"] is None else f" g {r['param']:g}")
                    t1, t2, c = r["t1"], r["t2"], r["curve_t1"]
                    ci = c.get("breakeven_ci95")
                    curve_cells = " / ".join(f"{c['x'][i]:.3f}" for i in range(4))
                    is_ref = r["variant"] == "A"
                    L.append(f"| {name} | {fparams(r['params'])} | {t1['class1']:.3f} | {t1['class1_k1']:.3f} | {t1['class2_A']:.3f} | {t1['class2_B']:.3f} | {t1['mix']:.4f} | "
                             f"{t2['class1']:.3f} | {t2['class2']:.3f} | {t2['mix']:.4f} | "
                             + ("- | - | - | - | " if is_ref else f"{fd(r['t1_minus_A']['class1'])} | {fd(r['t1_minus_A']['class2_would_be_A'])} | {fd(r['t1_minus_A']['class2_would_be_B'])} | {fd(r['t2_minus_A']['class2'])} | ")
                             + f"{curve_cells} | " + ("-" if is_ref else fbe(c["breakeven"]) + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")) + " | "
                             + ("-" if is_ref else fbe(r["curve_t2"]["breakeven"])) + " |")
                bb = v[f"{rule}_best_by_share"]
                L.append("\nBest order at each share (tier-1 mix): " + "; ".join(f"s {b['share']:g}: {vname(b)} ({b['value']:.3f})" for b in bb) + ".")
            chk = v["reproduces_t3_R1"]
            L.append(f"\nThe tier-A and AB orders reproduce T3's R1 at T3's points ({sname}): {'yes' if chk['pass'] else 'no'}.")
    # ---- T5
    t5 = doc["t5_window"]
    L.append("\n### T5: the window (the ranker alone, mean)\n")
    L.append("| pool, ppm | t1 answer in window (all / would-be A / would-be B) | t1 window size median | t2 answer in window | t2 window size median | t1 would-be A | t1 would-be B | t1 all | t2 all | − 5 ppm, same pool (would-be A / would-be B / t2) | − A at 5 ppm (would-be A / would-be B / t2) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in t5["t1"]:
        v1 = t5["t1"][key]
        v2 = t5["t2"].get(key)
        cov = v1["coverage"]
        d5 = v1.get("minus_5ppm")
        dA = v1.get("minus_A_5ppm")
        d52 = v2.get("minus_5ppm") if v2 else None
        dA2 = v2.get("minus_A_5ppm") if v2 else None
        cov2 = v2["coverage"]["all"]
        L.append(f"| {key.replace('_', ', ')} | {cov['all']['answer_key_in_window']:,} / {cov['would_be_A']['answer_key_in_window']:,} / {cov['would_be_B']['answer_key_in_window']:,} | {cov['all']['window_size_median']:g} | "
                 f"{cov2['answer_key_in_window']:,} | {cov2['window_size_median']:g} | "
                 f"{v1['groups']['would_be_A']['mrr']:.3f} | {v1['groups']['would_be_B']['mrr']:.3f} | {v1['groups']['all']['mrr']:.3f} | {v2['groups']['all']['mrr']:.3f} | "
                 + (f"{fd(d5['would_be_A'])} / {fd(d5.get('would_be_B'))} / {fd(d52['all'])}" if d5 else "-") + " | "
                 + (f"{fd(dA['would_be_A'])} / {fd(dA.get('would_be_B'))} / {fd(dA2['all'])}" if dA else "-") + " |")
    # ---- T6
    t6 = doc["t6_confidence"]
    L.append("\n### T6: the ranker's confidence across pools (mean, 5 ppm)\n")
    L.append("| tier, group, pool | n | top score p10 / p25 / p50 / p75 / p90 | margin p10 / p25 / p50 / p75 / p90 | top from tier B |")
    L.append("|---|---|---|---|---|")
    for t, gs in ((2, ("all",)), (1, ("would_be_A", "would_be_B", "all"))):
        for g in gs:
            r = t6[f"t{t}"][g]
            for pool in ("A", "AB"):
                v = r[pool]
                q = lambda x: " / ".join(f"{y:.3f}" for y in x) if x else "-"  # noqa: E731
                L.append(f"| t{t} {GNAME[g]} {pool} | {v['n']:,} | {q(v['top_score_quantiles'])} | {q(v['margin_quantiles'])} | {r['top_score_AB_minus_A']['share_top_from_tier_B']:.3f} |" if pool == "AB" else
                         f"| t{t} {GNAME[g]} {pool} | {v['n']:,} | {q(v['top_score_quantiles'])} | {q(v['margin_quantiles'])} | - |")
    for t, g in ((2, "all"), (1, "would_be_A")):
        r = t6[f"t{t}"][g]
        L.append(f"\nhit@1 / hit@25 per decile of the top score, t{t} {GNAME[g]} (decile edges from the A windows: {', '.join(f'{x:.3f}' for x in r['decile_edges'])}):\n")
        L.append("| decile | A n | A hit@1 | A hit@25 | AB n | AB hit@1 | AB hit@25 |")
        L.append("|---|---|---|---|---|---|---|")
        for da, db in zip(r["A"]["by_decile_of_A_top_score"], r["AB"]["by_decile_of_A_top_score"]):
            L.append(f"| {da['decile']} | {da['n']} | {f3(da['hit@1'])} | {f3(da['hit@25'])} | {db['n']} | {f3(db['hit@1'])} | {f3(db['hit@25'])} |")
    # ---- T7
    t7 = doc.get("t7_feasibility")
    if t7:
        L.append("\n### T7: Kaggle feasibility of the tier-B path (this laptop, 4 processes)\n")
        L.append("| stage | seconds | per molecule | for 400 molecules |")
        L.append("|---|---|---|---|")
        for k in ("reader", "fingerprints", "encoder", "cosines", "total"):
            L.append(f"| {k} | {t7[f'{k}_s']} | {t7['seconds_per_molecule'][k]:.3f} | {t7['extrapolated_to_400_s'][k]} |")
        b = t7["bytes"]
        L.append(f"\n{t7['molecules']} tier-1 molecules (seed 0), {t7['tier_B_window_rows']:,} tier-B window rows ({t7['tier_B_union_rows']:,} distinct), {t7['fingerprint_failures']} unparsed; "
                 f"the reader opened {t7['reader']['row_groups_opened']} of {t7['reader']['row_groups']} row groups. Bytes: the pool file {b['pool_file']:,}; the four columns the reader needs "
                 f"{b['columns_needed_total']:,} (" + ", ".join(f"{k} {v:,}" for k, v in b["columns_needed"].items()) + ").")
    # ---- seconds
    L.append("\n### Seconds per stage\n")
    L.append("| stage | seconds |")
    L.append("|---|---|")
    L.append(f"| build: loading the model and the tier-A embeddings | {counts['setup_s']} |")
    L.append(f"| build: the would-be tiers (windowed read of the answers' rows) | {counts['would_be_s']} |")
    L.append(f"| build: the tier-B path check | {counts['b_path_check']['seconds']} |")
    for key in sorted(k for k in counts if k[:1] == "t" and k[1:2].isdigit() and isinstance(counts[k], dict) and "timing_s" in counts[k]):
        c = counts[key]
        for k, v in c["timing_s"].items():
            if k.endswith("_s"):
                L.append(f"| build {key} ({c['build_ppm']:g} ppm): {k[:-2]} | {v} |")
    for k, v in doc["timing_s"].items():
        L.append(f"| experiments: {k[:-2]} | {v} |")
    if "reader_check" in doc:
        L.append(f"| experiments: the reader check (a windowed read at 2,634 masses) | {doc['reader_check']['seconds']} |")
    if t7:
        L.append(f"| T7 (4 processes, 400 molecules): loading the model / the tier-B path | {t7['load_model_s']} / {t7['total_s']} |")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ the reader, checked

def reader_check() -> dict:
    """The windowed reader against the pool's own crowding record (results/pool/coverage.json, pool/coverage.py: 5 ppm
    windows at the tier-1 answers' exact masses over the whole pool and over tier A): the same window sizes."""
    from pool.windows import WindowedPool, read_windows
    from benchmark import BUILD as BENCH_BUILD
    pool_path = ROOT / "build" / "pool" / "pool.parquet"
    ref = json.loads((ROOT / "results" / "pool" / "coverage.json").read_text())["crowding"]
    m = pd.read_parquet(BENCH_BUILD / "tier1_answers.parquet", columns=["exact_mass"])["exact_mass"].to_numpy()
    t0 = time.time()
    wp = WindowedPool(read_windows(pool_path, m, 5.0, "AB"))
    secs = round(time.time() - t0, 1)
    lo, hi = wp.window_bounds(m, 5.0)
    n_ab = hi - lo
    a = np.cumsum(np.r_[0, wp.tier == "A"])
    n_a = a[hi] - a[lo]
    out = {"seconds": secs}
    for label, n in (("tier A", n_a), ("tier A + B", n_ab)):
        r = ref[label]
        mine = {"median": float(np.median(n)), "p90": float(np.percentile(n, 90)), "max": int(n.max())}
        out[label] = {"reader": mine, "pool_coverage_json": {k: r[k] for k in mine}, "pass": all(abs(mine[k] - r[k]) < 1e-6 for k in mine)}
    out["pass"] = all(v["pass"] for k, v in out.items() if isinstance(v, dict))
    return out


# ------------------------------------------------------------------------------------ another checkpoint against final30

CHECKPOINT_GROUPS_T1 = ("would_be_A", "would_be_B", "all", "would_be_3", "np", "linked", "slice_gnps", "slice_tb")  # T1's README rows
POOLS = ("A", "AB")


def experiments_path(tag: str | None = None) -> Path:
    """results/merge/tierb/experiments.json, or experiments_TAG.json for another checkpoint."""
    from benchmark.merge_features_ab import tag_suffix
    return RESULTS / f"experiments{tag_suffix(tag)}.json"


def _row_order(w: Windows, rows: np.ndarray) -> np.ndarray:
    """`rows` sorted by (molecule, union row)."""
    key = w.mol[rows].astype(np.int64) * (1 << 34) + w.urow[rows].astype(np.int64)
    return rows[np.argsort(key, kind="stable")]


def window_checks(W: dict[int, Windows], W_ref: dict[int, Windows], ppm: float = 5.0) -> dict:
    """Per tier, a checkpoint's whole windows at `ppm` against final30's: the same (molecule, union row) pairs, and on
    them the largest and mean absolute score difference per combination, the rows whose class-2 tier differs and the
    rows whose is_answer differs where both builds ran the scorer."""
    out = {}
    for tier in W:
        a, b = W[tier], W_ref[tier]
        ia, ib = _row_order(a, np.flatnonzero(a.in_ppm[ppm])), _row_order(b, np.flatnonzero(b.in_ppm[ppm]))
        same = len(ia) == len(ib) and a.n_mol == b.n_mol and bool((a.mol[ia] == b.mol[ib]).all() and (a.urow[ia] == b.urow[ib]).all())
        rec = {"molecules": int(a.n_mol), "window_rows": int(len(ia)), "final30_window_rows": int(len(ib)), "same_rows": same}
        if same:
            for c in COMBINES:
                d = np.abs(a.score[c][ia].astype(np.float64) - b.score[c][ib].astype(np.float64))
                rec[f"{c}_max_abs_difference"] = float(d.max()) if len(d) else 0.0
                rec[f"{c}_mean_abs_difference"] = float(d.mean()) if len(d) else 0.0
            both = a.scored[ia] & b.scored[ib]
            rec["rows_scored_by_both"] = int(both.sum())
            rec["is_answer_differs_where_both_scored"] = int((a.is_answer[ia][both] != b.is_answer[ib][both]).sum())
            rec["tier_b_differs"] = int((a.tier_b()[ia] != b.tier_b()[ib]).sum())
        out[f"t{tier}"] = rec
    return out


def checkpoint_readings(W: dict[int, Windows], W_ref: dict[int, Windows], groups: dict[int, dict], ids: dict[int, np.ndarray], timing: dict | None = None) -> dict:
    """T1 and T6 of a checkpoint's windows `W` and of final30's `W_ref` (the same molecules, coded alike, and the same
    groups), and the paired differences checkpoint − final30 of the ranker alone per tier, combination, pool (A
    re-tiered, AB) and group, with the number of molecules whose first-answer rank differs."""
    timing = {} if timing is None else timing
    t0 = time.time()
    t1_new, r0_new = t1_ranker(W, groups, ids)
    t1_ref, r0_ref = t1_ranker(W_ref, groups, ids)
    timing["t1_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    t6_new, t6_ref = t6_confidence(W, groups, r0_new), t6_confidence(W_ref, groups, r0_ref)
    timing["t6_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    minus = {f"t{tier}": {c: {pool: paired_groups(r0_new[(tier, c, pool)], r0_ref[(tier, c, pool)], groups[tier], ids[tier]) for pool in POOLS} for c in COMBINES} for tier in W}
    differ = {f"t{tier}": {c: {pool: int((r0_new[(tier, c, pool)] != r0_ref[(tier, c, pool)]).sum()) for pool in POOLS} for c in COMBINES} for tier in W}
    timing["paired_s"] = round(time.time() - t0, 1)
    for tier in W:
        d = minus[f"t{tier}"]["mean"]
        log(f"tier {tier} (mean), checkpoint − final30: " + "; ".join(f"{pool} {g} {d[pool][g]['difference']:+.4f} {d[pool][g]['ci95']}" for pool in POOLS
                                                                         for g in (("would_be_A", "would_be_B") if tier == 1 else ("all",)) if g in d[pool]))
    return {"t1_ranker": t1_new, "t6_confidence": t6_new, "final30": {"t1_ranker": t1_ref, "t6_confidence": t6_ref}, "minus_final30": minus,
            "molecules_whose_rank_differs": differ}


def record_differences(a, b, path: str = "", tol: float = 0.0) -> list[str]:
    """The paths at which two JSON records differ (numbers by more than `tol`; NaN equals NaN)."""
    import math
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += [f"{path}/{k} (missing)"] if (k not in a or k not in b) else record_differences(a[k], b[k], f"{path}/{k}", tol)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} (length {len(a)} against {len(b)})"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in record_differences(x, y, f"{path}/{i}", tol)]
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)  # noqa: E731
    if num(a) and num(b):
        same = a == b or abs(a - b) <= tol or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
        return [] if same else [path]
    return [] if a == b else [path]


def jsonable(x):
    """A record as it reads back from its JSON file."""
    return json.loads(json.dumps(strip_private(x), default=float))


def main_tag(tag: str) -> None:
    """The checkpoint `tag` against final30: T1, T6, the paired differences and the checks, written to
    results/merge/tierb/experiments_TAG.json."""
    from benchmark.merge_features_ab import check_tag, counts_path, features_ab_path, rel, windows_ab_path
    check_tag(tag)
    t_start = time.time()
    timing = {}
    counts = json.loads(counts_path(tag).read_text())
    t0 = time.time()
    T2 = {tier: load_ab(tier, tag=tag)["class2"] for tier in (1, 2)}
    groups = {tier: groups_of(T2[tier], tier) for tier in (1, 2)}
    ids = {tier: T2[tier].molecule_ids for tier in (1, 2)}
    would_be = {}
    for tier in (1, 2):  # the groups are final30's: the untagged AB table's would-be tiers on the same molecules
        ref = pd.read_parquet(features_ab_path(tier), columns=["condition", "molecule_id", "would_be"])
        ref = ref[ref["condition"] == "class2"].drop_duplicates("molecule_id").set_index("molecule_id")["would_be"].reindex(ids[tier]).fillna("?").to_numpy(dtype=object)
        would_be[f"t{tier}"] = {"molecules": int(len(ids[tier])), "differ_from_final30": int((ref != T2[tier].mol_would_be).sum())}
    W = {tier: Windows(tier, tag, T2[tier].n_mol) for tier in (1, 2)}
    W_ref = {tier: Windows(tier, None, T2[tier].n_mol) for tier in (1, 2)}
    timing["load_s"] = round(time.time() - t0, 1)
    log(f"tables of {tag} and of final30 loaded ({timing['load_s']} s)")
    doc = {"meta": {"tag": tag, "checkpoint": counts.get("checkpoint"), "embeddings": counts.get("embeddings"), "model_digest": counts.get("model_digest"),
                    "same_checkpoint_as_first_round": counts.get("same_checkpoint_as_first_round"), "build_ppm": {f"t{t}": counts[f"t{t}"]["build_ppm"] for t in (1, 2)},
                    "windows": [rel(windows_ab_path(t, tag)) for t in (1, 2)], "groups_from": [rel(features_ab_path(t, 5.0, tag)) for t in (1, 2)],
                    "final30": {"windows": [rel(windows_ab_path(t)) for t in (1, 2)], "record": rel(OUT)},
                    "ppm": 5.0, "n_boot": N_BOOT, "seed": 0,
                    "paired": "benchmark.scorer.paired_difference (1,000 resamples, seed 0): the checkpoint − final30 on the same molecules",
                    "intervals": "benchmark.scorer.bootstrap_ci (1,000 resamples, seed 0)",
                    "t6_decile_edges": "each checkpoint's own A windows (re-tiered), as T6"},
           "groups": {f"t{t}": {g: int(m.sum()) for g, m in groups[t].items()} for t in (1, 2)}}
    doc["checks"] = {"would_be": would_be, "windows": window_checks(W, W_ref)}
    log(f"checks: {json.dumps(doc['checks'])}")
    doc.update(checkpoint_readings(W, W_ref, groups, ids, timing))
    if OUT.exists():
        rec = json.loads(OUT.read_text())
        mine = jsonable(doc["final30"])
        diffs = {k: record_differences(mine[k], rec.get(k)) for k in ("t1_ranker", "t6_confidence")}
        doc["checks"]["final30_equals_experiments_json"] = {"record": rel(OUT), "n_differences": {k: len(v) for k, v in diffs.items()},
                                                            "differences": {k: v[:20] for k, v in diffs.items()}, "pass": not any(diffs.values())}
        log(f"final30's T1 and T6 against {rel(OUT)}: {doc['checks']['final30_equals_experiments_json']['n_differences']}")
    timing["total_s"] = round(time.time() - t_start, 1)
    doc["timing_s"] = timing
    path = experiments_path(tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(strip_private(doc), indent=1, default=float) + "\n")
    log(f"written to {path} ({timing['total_s']} s)")


def _fci(v: dict) -> str:
    return "-" if v is None or v.get("mrr") is None else fci(v)


def checkpoint_tables(doc: dict, counts: dict | None = None) -> str:
    """The tables of a checkpoint's experiments_TAG.json (and its features_counts_TAG.json for the build's checks and
    seconds), each next to final30's."""
    tag = doc["meta"]["tag"]
    new, ref, dif = doc["t1_ranker"], doc["final30"]["t1_ranker"], doc["minus_final30"]
    L = [f"### {tag} against final30: the ranker alone, A against AB (T1, 5 ppm, whole windows)\n",
         f"{tag}: checkpoint {doc['meta']['checkpoint']}, tier-A embeddings {doc['meta']['embeddings']}; final30: the untagged tables "
         f"({', '.join(doc['meta']['final30']['windows'])}). MRR@25 [95 % interval]; {tag} − final30 paired on the same molecules (1,000 resamples, seed 0).\n",
         f"| combine | tier, group | n | final30 A | {tag} A | {tag} − final30, A | final30 AB | {tag} AB | {tag} − final30, AB | {tag} AB − A |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in COMBINES:
        for t in (1, 2):
            r, f, d = new[f"t{t}"][c], ref[f"t{t}"][c], dif[f"t{t}"][c]
            for g in (CHECKPOINT_GROUPS_T1 if t == 1 else ("all",)):
                if g not in r["A"]:
                    continue
                L.append(f"| {c} | t{t} {GNAME.get(g, g)} | {r['A'][g]['n']:,} | {_fci(f['A'][g])} | {_fci(r['A'][g])} | {fd(d['A'].get(g))} | {_fci(f['AB'][g])} | "
                         f"{_fci(r['AB'][g])} | {fd(d['AB'].get(g))} | {fd(r['AB_minus_A'].get(g))} |")
    L.append("\nThe decision rule's readings (docs/rankers/ranker_tierb_negatives.md, section 4; mean, 5 ppm):\n")
    L.append(f"| reading | n | final30 | {tag} | {tag} − final30 [95 % interval] | resamples > 0 |")
    L.append("|---|---|---|---|---|---|")
    for t, g, pool in ((1, "would_be_A", "AB"), (1, "would_be_B", "AB"), (1, "all", "AB"), (2, "all", "AB"), (1, "would_be_A", "A"), (2, "all", "A")):
        r, f, d = new[f"t{t}"]["mean"][pool].get(g), ref[f"t{t}"]["mean"][pool].get(g), dif[f"t{t}"]["mean"][pool].get(g)
        if r is None:
            continue
        L.append(f"| t{t} {GNAME.get(g, g)}, {pool} | {r['n']:,} | {f3(f['mrr'])} | {f3(r['mrr'])} | {fd(d)} | {'-' if d is None else format(d['share_positive'], '.3f')} |")
    L.append("\nhit@1 and hit@25 (mean):\n")
    L.append(f"| tier, group | final30 A hit@1 | {tag} A hit@1 | final30 AB hit@1 | {tag} AB hit@1 | final30 A hit@25 | {tag} A hit@25 | final30 AB hit@25 | {tag} AB hit@25 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for t in (1, 2):
        r, f = new[f"t{t}"]["mean"], ref[f"t{t}"]["mean"]
        for g in (GROUPS3 if t == 1 else ("all",)):
            if g not in r["A"]:
                continue
            L.append(f"| t{t} {GNAME.get(g, g)} | " + " | ".join(f"{f3(src[pool][g][h])}" for h in ("hit@1", "hit@25") for pool in POOLS for src in (f, r)) + " |")
    # ---- T6
    n6, f6 = doc["t6_confidence"], doc["final30"]["t6_confidence"]
    q = lambda x: " / ".join(f"{y:.3f}" for y in x) if x else "-"  # noqa: E731
    L.append(f"\n### {tag} against final30: the ranker's confidence across pools (T6, mean, 5 ppm)\n")
    L.append("| tier, group, pool | ranker | n | top score p10 / p25 / p50 / p75 / p90 | margin p10 / p25 / p50 / p75 / p90 | top from tier B |")
    L.append("|---|---|---|---|---|---|")
    for t, gs in ((2, ("all",)), (1, ("would_be_A", "would_be_B", "all"))):
        for g in gs:
            for pool in POOLS:
                for name, src in (("final30", f6), (tag, n6)):
                    r = src[f"t{t}"].get(g)
                    if r is None:
                        continue
                    v = r[pool]
                    share = f"{r['top_score_AB_minus_A']['share_top_from_tier_B']:.3f}" if pool == "AB" else "-"
                    L.append(f"| t{t} {GNAME.get(g, g)} {pool} | {name} | {v['n']:,} | {q(v['top_score_quantiles'])} | {q(v['margin_quantiles'])} | {share} |")
    for t, g in ((2, "all"), (1, "would_be_A")):
        rn, rf = n6[f"t{t}"].get(g), f6[f"t{t}"].get(g)
        if rn is None or rn.get("decile_edges") is None:
            continue
        edges = lambda r: ", ".join(f"{x:.3f}" for x in r["decile_edges"]) if r.get("decile_edges") else "-"  # noqa: E731
        L.append(f"\nhit@1 / hit@25 per decile of the top score, t{t} {GNAME.get(g, g)}; each ranker's decile edges come from its own A windows "
                 f"({tag}: {edges(rn)}; final30: {edges(rf)}):\n")
        L.append(f"| decile | {tag} A n | {tag} A hit@1 | {tag} A hit@25 | {tag} AB n | {tag} AB hit@1 | {tag} AB hit@25 | final30 A n | final30 A hit@1 | final30 A hit@25 | "
                 "final30 AB n | final30 AB hit@1 | final30 AB hit@25 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        rows = zip(rn["A"]["by_decile_of_A_top_score"], rn["AB"]["by_decile_of_A_top_score"], rf["A"]["by_decile_of_A_top_score"], rf["AB"]["by_decile_of_A_top_score"])
        for a, b, fa, fb in rows:
            L.append(f"| {a['decile']} | " + " | ".join(f"{x['n']} | {f3(x['hit@1'])} | {f3(x['hit@25'])}" for x in (a, b, fa, fb)) + " |")
    # ---- checks
    ch = doc["checks"]
    L.append("\n### Checks\n")
    L.append("| check | t1 | t2 |")
    L.append("|---|---|---|")
    wc = ch["windows"]
    cell = lambda t, fmt: fmt(wc[f"t{t}"]) if f"t{t}" in wc else "-"  # noqa: E731
    L.append("| window rows at 5 ppm: this checkpoint / final30 (the same rows) | "
             + " | ".join(cell(t, lambda v: f"{v['window_rows']:,} / {v['final30_window_rows']:,} ({'yes' if v['same_rows'] else 'no'})") for t in (1, 2)) + " |")
    L.append("| score max abs difference from final30 (mean / max / s1) | "
             + " | ".join(cell(t, lambda v: " / ".join(f"{v[f'{c}_max_abs_difference']:.1e}" for c in COMBINES) if v["same_rows"] else "-") for t in (1, 2)) + " |")
    L.append("| rows whose is_answer differs where both builds scored them; rows whose class-2 tier differs | "
             + " | ".join(cell(t, lambda v: f"{v['is_answer_differs_where_both_scored']} of {v['rows_scored_by_both']:,}; {v['tier_b_differs']}" if v["same_rows"] else "-") for t in (1, 2)) + " |")
    L.append("| molecules whose would-be tier differs from final30's table | " + " | ".join(f"{ch['would_be'][f't{t}']['differ_from_final30']} of {ch['would_be'][f't{t}']['molecules']:,}" for t in (1, 2)) + " |")
    md = doc["molecules_whose_rank_differs"]
    L.append("| molecules whose first-answer rank differs from final30's (mean / max / s1; A, AB) | "
             + " | ".join("; ".join(f"{md[f't{t}'][c]['A']}, {md[f't{t}'][c]['AB']}" for c in COMBINES) for t in (1, 2)) + " |")
    if counts:
        verdict = lambda p: "n/a" if p is None else ("pass" if p else "fail")  # noqa: E731
        cells = {}
        for t in (1, 2):
            s = counts.get(f"t{t}", {}).get("sanity")
            if s:
                a, c, r = s["tier_A_rows_vs_first_round"], s["answer_in_window_would_be_A"], s["R0_tier_A_rows_vs_first_round"]
                cells[t] = [f"{a['matched']:,} of {a['first_round_window_rows']:,} matched, ranker_mean max abs difference {a['ranker_mean_max_abs_difference']:.1e} ({verdict(a['pass'])})",
                            f"key in window {c['AB_key']:,} against {c['first_round_A_key']:,} ({verdict(c['pass'])})",
                            f"{r['from_ab_windows']:.4f} against {r['first_round_table']:.4f} ({verdict(r['pass'])})"]
                qe = counts[f"t{t}"].get("query_embeddings_vs_first_round")
                cells[t].append("-" if not qe or qe.get("max_abs_difference") is None else f"max abs difference {qe['max_abs_difference']:.1e}")
        names = ("build: the tier-A rows of the AB windows against the first round's (final30) table", "build: would-be-A answers in the window, AB against the first round",
                 "build: the ranker alone on the tier-A rows against the first round's table", "build: the re-embedded query spectra against the first round's file (final30 only)")
        for i, name in enumerate(names):
            if cells:
                L.append(f"| {name} | " + " | ".join(cells[t][i] if t in cells else "-" for t in (1, 2)) + " |")
        b = counts.get("b_path_check")
        if b:
            L.append(f"| build: the tier-B path on {b['sample']:,} tier-A keys against the checkpoint's tier-A embeddings | max abs difference {b['max_abs_difference']:.2e} "
                     f"({'pass' if b['pass'] else 'fail'}) | |")
    fe = ch.get("final30_equals_experiments_json")
    if fe:
        L.append(f"| final30's T1 and T6 recomputed here against {fe['record']} | " + ("equal" if fe["pass"] else f"{fe['n_differences']} differences") + " | |")
    # ---- seconds
    L.append("\n### Seconds per stage\n")
    L.append("| stage | seconds |")
    L.append("|---|---|")
    if counts:
        for k in ("setup_s", "would_be_s"):
            if k in counts:
                L.append(f"| build: {k[:-2]} | {counts[k]} |")
        if "b_path_check" in counts:
            L.append(f"| build: the tier-B path check | {counts['b_path_check']['seconds']} |")
        for t in (1, 2):
            c = counts.get(f"t{t}")
            if c:
                for k, v in c["timing_s"].items():
                    if k.endswith("_s"):
                        L.append(f"| build t{t} ({c['build_ppm']:g} ppm): {k[:-2]} | {v} |")
    for k, v in doc["timing_s"].items():
        L.append(f"| experiments: {k[:-2]} | {v} |")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------- run

def strip_private(x):
    """The record without the in-memory entries (keys starting with "_")."""
    if isinstance(x, dict):
        return {k: strip_private(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, list):
        return [strip_private(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def main() -> None:
    t_start = time.time()
    timing = {}
    counts = json.loads(COUNTS.read_text())
    t0 = time.time()
    TB = {tier: load_ab(tier) for tier in (1, 2)}
    would_be = {tier: TB[tier]["class2"].mol_would_be for tier in (1, 2)}
    TA = {tier: load_a(tier, would_be[tier]) for tier in (1, 2)}
    for tier in (1, 2):
        if not (TA[tier]["class2"].molecule_ids == TB[tier]["class2"].molecule_ids).all():
            raise ValueError("the A and AB tables list different molecules")
    W = {tier: Windows(tier) for tier in (1, 2)}
    timing["load_s"] = round(time.time() - t0, 1)
    log(f"tables loaded ({timing['load_s']} s)")
    groups = {tier: groups_of(TB[tier]["class2"], tier) for tier in (1, 2)}
    ids = {tier: TB[tier]["class2"].molecule_ids for tier in (1, 2)}
    final30 = json.loads(FINAL30.read_text())["benchmark"]
    doc = {"meta": {"spreads": SPREADS, "shares": list(SHARES), "settings": {k: dict(v) for k, v in SETTINGS.items()}, "mixes": {k: list(v) for k, v in MIXES.items()},
                    "library_first_anchor_t1": {"mrr": round(final30["t1_class2_library_first"]["mrr"], 4), "source": "results/ranker/final30.json, t1_class2_library_first"},
                    "ranker_alone_record": {f"t{t}": round(final30[f"t{t}_class2_mean"]["mrr"], 4) for t in (1, 2)},
                    "ladder_order": list(LADDER), "gate_quantiles": list(GATE_QUANTILES), "prior_g": list(PRIOR_G), "cap_m": list(CAP_M),
                    "build_ppm": {f"t{t}": counts[f"t{t}"]["build_ppm"] for t in (1, 2)}},
           "groups": {f"t{t}": {g: int(m.sum()) for g, m in groups[t].items()} for t in (1, 2)}}
    # the re-tiering, checked
    t1a, t1b = TA[1]["class2"], TB[1]["class2"]
    wbb = would_be[1] == "B"
    doc["retier_check"] = {"would_be_B_answer_rows_in_A_window": int((t1a.in_window & t1a.is_answer & wbb[t1a.mol]).sum()),
                           "would_be_B_answer_rows_in_AB_window": int((t1b.in_window & t1b.is_answer & wbb[t1b.mol]).sum()),
                           "would_be_B_molecules_with_answer_in_AB_window": int(np.unique(t1b.mol[t1b.in_window & t1b.is_answer & wbb[t1b.mol]]).size),
                           "would_be_B_answer_rows_labelled_B_in_AB": int((t1b.in_window & t1b.is_answer & wbb[t1b.mol] & t1b.row_tier_b).sum()),
                           "A_rows_removed": int(len(load_tier(1)["class2"].mol) - len(t1a.mol))}
    t0 = time.time()
    doc["t1_ranker"], r0 = t1_ranker(W, groups, ids)
    timing["t1_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    doc["t4_two_stage"] = t4_two_stage(W, groups, ids, r0)
    timing["t4_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    ladder = t3_ladder(TA, TB)
    timing["t3_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    doc["t2_share"] = t2_share(doc["t1_ranker"], doc["t4_two_stage"], ladder, r0, groups[1])
    timing["t2_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    doc["t4b_merge"] = t4b_merge(W, TB, groups, ladder)
    timing["t4b_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    doc["t5_window"] = t5_window(W, groups, ids, counts)
    timing["t5_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    doc["t6_confidence"] = t6_confidence(W, groups, r0)
    timing["t6_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    doc["truncation_check"] = truncation_check(W, TB, ladder)
    timing["truncation_check_s"] = round(time.time() - t0, 1)
    log(f"truncation check: pass {doc['truncation_check']['pass']}")
    doc["reader_check"] = reader_check()
    doc["t3_ladder"] = ladder
    doc["t0_coverage"] = {f"t{t}": counts[f"t{t}"]["t0"] for t in (1, 2)}
    doc["t7_feasibility"] = counts.get("t7")
    timing["total_s"] = round(time.time() - t_start, 1)
    doc["timing_s"] = timing
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(strip_private(doc), indent=1, default=float) + "\n")
    log(f"written to {OUT} ({timing['total_s']} s)")


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", action="store_true", help="print the tables from the written record (experiments.json, or experiments_TAG.json with --tag)")
    ap.add_argument("--reader-check", action="store_true", help="add the reader check to experiments.json without rerunning the experiments")
    ap.add_argument("--tag", default=None, help="another checkpoint's tables (benchmark/merge_features_ab.py --tag TAG): T1 and T6 against final30, "
                                                "written to results/merge/tierb/experiments_TAG.json")
    args = ap.parse_args(argv)
    if args.tag is not None:
        from benchmark.merge_features_ab import check_tag
        try:
            check_tag(args.tag)
        except ValueError as e:
            ap.error(str(e))
        if args.reader_check:
            ap.error("--reader-check reads final30's record; it takes no --tag")
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.tag is not None:
        from benchmark.merge_features_ab import counts_path
        if args.tables:
            cp = counts_path(args.tag)
            print(checkpoint_tables(json.loads(experiments_path(args.tag).read_text()), json.loads(cp.read_text()) if cp.exists() else None))
        else:
            main_tag(args.tag)
    elif args.reader_check:  # add the reader check to an existing record without rerunning the experiments
        rec = json.loads(OUT.read_text())
        rec["reader_check"] = reader_check()
        OUT.write_text(json.dumps(rec, indent=1, default=float) + "\n")
        print(rec["reader_check"])
    elif args.tables:
        print(readme_tables(json.loads(OUT.read_text()), json.loads(COUNTS.read_text())))
    else:
        main()
