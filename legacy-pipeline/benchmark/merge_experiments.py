"""The merge's score-combination experiments (docs/merges/merge_experiments.md, section 4): the rule ladder R0 to R6 with the
margin variants, fitted or chosen on tier 2 and read on tier 1, the R1 cutoff curve, the selection rule, and the
secondary experiments S1 to S4, all from the feature tables of benchmark/merge_features.py.

  .venv/bin/python -I benchmark/merge_experiments.py [--tables]

Writes results/merge/experiments.json; `--tables` prints the README tables from it. Every list is built from the tables alone and
scored by the tables' `is_answer` (the scorer's rule, precomputed): the first accepted candidate within the first 25
positions gives the reciprocal rank, a molecule with no candidate scores 0.

The list order every promoting rule shares (section 4): the hits a rule places first, in cosine order (best cosine
descending, ties by key, which is `lib_rank`); then the window candidates in `ranker_mean` order (`ranker_rank`); a
hit that is also a window candidate appears once, at the better of its two positions; the hits not placed first and
not in the window after the window candidates, in cosine order; the cut at 25. The probability rules (R5, R6) sort by
the probability, ties by the ranker's rank, then the cosine order, then the key.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark import BUILD as BENCH_BUILD, ROOT  # noqa: E402
from benchmark.run import MIXES  # noqa: E402
from benchmark.scorer import bootstrap_ci, paired_difference  # noqa: E402

CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")
CLASS1_CONDITIONS = CONDITIONS[:4]
MERGE_BUILD = ROOT / "build" / "merge"
RESULTS = ROOT / "results" / "merge"
OUT = RESULTS / "experiments.json"
LINKED = ROOT / "build" / "ranker" / "linked_answers_t{tier}.txt"
TOP = 25
BIG = 1e9
# the two calibration settings: the class-2 weight against class 1 in the fits, and the mix that picks a grid point
SETTINGS = {"20/40/40": {"ratio": 2.0, "mix": "mostly new (20/40/40)"}, "even": {"ratio": 1.0, "mix": "even"}}
LADDER = ("R1", "R2", "R2m", "R3", "R4", "R5", "R5d", "R6")  # the selection rule's order, simplest first
R1_GRID = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
K_GRID = (1, 3, 5, 10, 25, "window")
R4_W, R4_K0 = (0.5, 1.0, 2.0, 4.0), (1, 5, 20, 60)
DEMOTE_X, DEMOTE_F = (0.3, 0.5, 0.7), (0.1, 0.3, 0.5, 1.0)
MARGIN_C2 = (0.5, 0.6)
COARSE_RANK = (1, 2, 3, 6, 11, 26)  # rank bins 1, 2, 3-5, 6-10, 11-25, >25
FINE_RANK = (1, 2, 3, 4, 5, 6, 11, 26)  # 1, 2, 3, 4, 5, 6-10, 11-25, >25
COARSE_AGREEMENT = (1, 2, 4, 11, 26)  # 1, 2-3, 4-10, 11-25, >25 (in the window), and a last bin for "not in the window"
R6_FEATURES = ("cos", "inv_rank", "match_share")
HEDGE_K = (3, 5, 10)
S1_START = {"[M+H]+": 1.0, "[M-H]-": 0.9, "[M+NH4]+": 0.9, "[M-H2O+H]+": 0.9, "[M+CH2O2-H]-": 0.8, "[M+Na]+": 0.6, "[M+K]+": 0.6, "[M+Cl]-": 0.6,
            "[M-2H2O+H]+": 0.9, "[M-H2O-H]-": 0.9}  # the last two are not in the page's list: their parent adduct's weight
S1_GRID = tuple(round(0.2 + 0.1 * i, 1) for i in range(9))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- tables

class Table:
    """One tier and condition of the feature table as arrays: one entry per row (molecule, candidate), plus per-molecule
    arrays over every molecule of the tier (`molecule_ids`, sorted; rows are grouped by molecule in that order)."""

    ROW = ("mol", "key", "in_window", "hit", "visible", "is_answer", "cos", "sum_cos", "n_rows", "n_match", "n_q", "lib_rank", "r_rank", "r_mean",
           "r_max", "margin", "window_size", "comp", "window_index")

    def __init__(self, **arrays):
        self.__dict__.update(arrays)

    def copy(self, **overrides) -> "Table":
        d = dict(self.__dict__)
        d.update(overrides)
        return Table(**d)

    def __getitem__(self, name):
        return {"molecule_ids": self.molecule_ids, "answer_key_in_window": self.mol_aiw_key, "answer_in_window_scorer": self.mol_aiw,
                "mol_confident": self.mol_confident}[name]

    def subset_molecules(self, keep_mol: np.ndarray) -> "Table":
        """The rows of the molecules where `keep_mol` (one flag per molecule) is true, molecules renumbered."""
        new_code = np.cumsum(keep_mol) - 1
        rows = keep_mol[self.mol]
        d = {k: (v[rows] if k in Table.ROW else v) for k, v in self.__dict__.items()}
        d["mol"] = new_code[self.mol[rows]]
        for k, v in self.__dict__.items():
            if k.startswith("mol_") or k == "molecule_ids":
                d[k] = v[keep_mol]
        d["n_mol"] = int(keep_mol.sum())
        return Table(**d)


def load_tier(tier: int, path=None) -> dict[str, Table]:
    """{condition: Table} from build/merge/features_t{tier}.parquet (or `path`)."""
    df = pd.read_parquet(path or MERGE_BUILD / f"features_t{tier}.parquet")
    answers = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "slice", "ion_modes", "adducts", "refs"])
    answers["molecule_id"] = answers["molecule_id"].astype(str)
    answers = answers.sort_values("molecule_id").reset_index(drop=True)
    ids = answers["molecule_id"].to_numpy(dtype=object)
    code_of = {m: i for i, m in enumerate(ids)}
    key_code = pd.Series(pd.factorize(df["candidate_key"], sort=True)[0], index=df.index)
    comp_code = pd.factorize(df["composition"].fillna("?"), sort=True)
    comp = np.where(df["composition"].isna().to_numpy(), -1, comp_code[0])
    linked_path = Path(str(LINKED).format(tier=tier))
    linked = set(linked_path.read_text().split()) if linked_path.exists() else set()
    out = {}
    for cond, g in df.groupby("condition", sort=False):
        idx = g.index.to_numpy()
        mol = g["molecule_id"].map(code_of).to_numpy(np.int64)
        if (np.diff(mol) < 0).any():
            raise ValueError("rows are not grouped by molecule in molecule_id order")
        n = len(ids)
        per_mol = g.drop_duplicates("molecule_id").set_index("molecule_id")
        mol_margin = per_mol["margin"].reindex(ids).to_numpy(np.float64)
        mol_wsize = per_mol["window_size"].reindex(ids).fillna(0).to_numpy(np.int64)
        hit = g["is_library_hit"].to_numpy(bool)
        best = np.zeros(n)
        np.maximum.at(best, mol[hit], g["best_cosine"].to_numpy()[hit])
        aiw = np.zeros(n, bool)
        aiw[mol[(g["in_window"] & g["is_answer"]).to_numpy()]] = True
        aiw_key = per_mol["answer_key_in_window"].reindex(ids).fillna(False).to_numpy(bool) if "answer_key_in_window" in g else aiw
        out[cond] = Table(
            tier=tier, condition=cond, n_mol=n, molecule_ids=ids,
            mol=mol, key=key_code.loc[idx].to_numpy(np.int64), in_window=g["in_window"].to_numpy(bool), hit=hit, visible=g["library_visible"].to_numpy(bool),
            is_answer=g["is_answer"].to_numpy(bool), cos=g["best_cosine"].to_numpy(np.float64),
            sum_cos=g["sum_cosine"].to_numpy(np.float64) if "sum_cosine" in g else g["best_cosine"].to_numpy(np.float64),
            n_rows=g["n_spectra_rows"].to_numpy(np.int64), n_match=g["n_spectra_matching"].to_numpy(np.int64), n_q=g["n_query_spectra"].to_numpy(np.int64),
            lib_rank=g["lib_rank"].to_numpy(np.int64), r_rank=g["ranker_rank"].to_numpy(np.int64), r_mean=g["ranker_mean"].to_numpy(np.float64),
            r_max=g["ranker_max"].to_numpy(np.float64), margin=g["margin"].to_numpy(np.float64), window_size=g["window_size"].to_numpy(np.int64),
            comp=comp[idx], window_index=g["window_index"].to_numpy(np.int64),
            mol_slice=answers["slice"].to_numpy(dtype=object), mol_ion_modes=answers["ion_modes"].to_numpy(dtype=object),
            mol_n_adducts=answers["adducts"].str.count(",").to_numpy() + 1, mol_linked=np.array([m in linked for m in ids]),
            mol_margin=mol_margin, mol_window_size=mol_wsize, mol_aiw=aiw, mol_aiw_key=aiw_key, mol_confident=best >= 0.7, mol_best=best)
    return out


# ---------------------------------------------------------------------------------------------------------- list scoring

def positions(t: Table, keys: tuple) -> np.ndarray:
    """1-based position of every row in its molecule's list sorted by `keys` (primary first, then tie-breaks, then the
    candidate key); 0 for rows whose primary key is infinite (not in the list)."""
    primary = keys[0]
    idx = np.flatnonzero(np.isfinite(primary))
    sort_keys = [t.key[idx]] + [k[idx] for k in reversed(keys)] + [t.mol[idx]]
    order = idx[np.lexsort(sort_keys)]
    m = t.mol[order]
    new = np.r_[True, m[1:] != m[:-1]] if len(m) else np.zeros(0, bool)
    starts = np.flatnonzero(new)
    grp = np.cumsum(new) - 1
    pos = np.zeros(len(t.mol), np.int64)
    pos[order] = np.arange(len(order)) - starts[grp] + 1
    return pos


def first_answer(t: Table, pos: np.ndarray) -> np.ndarray:
    """Per molecule the position of its first accepted candidate within the cut (0 = a miss)."""
    ok = t.is_answer & (pos >= 1) & (pos <= TOP)
    best = np.full(t.n_mol, TOP + 1)
    np.minimum.at(best, t.mol[ok], pos[ok])
    return np.where(best <= TOP, best, 0)


def rr_from_rank(rank: np.ndarray) -> np.ndarray:
    return np.where(rank > 0, 1.0 / np.maximum(rank, 1), 0.0)


def mrr_of(t: Table, keys: tuple) -> dict:
    rank = first_answer(t, positions(t, keys))
    rr = rr_from_rank(rank)
    return {"mrr": float(rr.mean()), "rr": rr, "rank": rank}


# ----------------------------------------------------------------------------------------------------------------- rules

def shared_order(t: Table, promoted: np.ndarray) -> tuple:
    """Section 4's shared order: promoted hits by cosine, then window candidates by the ranker, then the other hits."""
    k = np.where(promoted & t.hit, t.lib_rank, np.where(t.in_window, 1e6 + t.r_rank, np.where(t.hit, 2e6 + t.lib_rank, np.inf)))
    return (k.astype(np.float64),)


def ranker_rank_or_big(t: Table) -> np.ndarray:
    return np.where(t.in_window, t.r_rank, BIG).astype(np.float64)


def lib_rank_or_big(t: Table) -> np.ndarray:
    return np.where(t.hit, t.lib_rank, BIG).astype(np.float64)


def k_limit(k) -> float:
    return np.inf if k == "window" else float(k)


def rule_order(t: Table, rule: str, **p) -> tuple:
    """The sort keys of one rule at one parameter point (see the module docstring and the page's table)."""
    if rule == "R0":
        return (np.where(t.in_window, t.r_rank, np.inf).astype(np.float64),)
    if rule == "R1":
        return shared_order(t, t.hit & (t.cos >= p["c"]))
    if rule in ("R2", "R2m"):
        promoted = t.hit & (t.cos >= p["c"]) & t.in_window & (t.r_rank >= 1) & (t.r_rank <= k_limit(p["k"]))
        if rule == "R2m":
            with np.errstate(invalid="ignore"):
                unsure = np.nan_to_num(t.margin, nan=np.inf) < p["m"]
            promoted |= t.hit & unsure & (t.cos >= p["c2"])
        return shared_order(t, promoted)
    if rule == "R3":
        pos1, pos2, pos3 = p.get("positions", (1, 2, 4))
        after = p.get("after", 10)  # None: a hit below the lowest threshold is not inserted
        slot = np.where(t.cos >= p["a"], pos1, np.where(t.cos >= p["b"], pos2, np.where(t.cos >= p["c"], pos3, (after + 1) if after is not None else np.inf)))
        eligible = t.hit.copy()
        if p.get("variant"):
            eligible &= t.in_window & (t.r_rank >= 1) & (t.r_rank <= TOP)
        hit_key = np.where(eligible, slot - 0.5, np.inf)
        window_key = np.where(t.in_window, t.r_rank, np.inf)
        tail = np.where(t.hit, 2e6 + t.lib_rank, np.inf)
        k = np.minimum(np.minimum(hit_key, window_key), tail)
        return (k.astype(np.float64), lib_rank_or_big(t))
    if rule == "R4":
        lib = np.minimum(np.where(t.hit, t.lib_rank, TOP + 1), TOP + 1)
        rnk = np.minimum(np.where(t.in_window, t.r_rank, TOP + 1), TOP + 1)
        score = p["w"] / (p["k0"] + lib) + 1.0 / (p["k0"] + rnk)
        return (np.where(t.hit | t.in_window, -score, np.inf), ranker_rank_or_big(t), lib_rank_or_big(t))
    if rule in ("R5", "R5d", "R6", "S4"):
        prob = probability(t, p["model"], p.get("demote"), window_only=(rule == "S4"))
        return (np.where(np.isfinite(prob), -prob, np.inf), ranker_rank_or_big(t), lib_rank_or_big(t))
    raise ValueError(rule)


# ------------------------------------------------------------------------------------------------------- the calibration

def calibration_weights(tables: dict[str, Table], ratio: float) -> dict[str, float]:
    """Per-row weight of each condition when a fit pools them: class 2 weighted `ratio` times class 1, class 1 split
    equally over its four conditions; normalised so that the mean weight over the pooled hit rows is 1."""
    raw = {c: (ratio if c == "class2" else 1.0 / len(CLASS1_CONDITIONS)) for c in CONDITIONS}
    total = sum(raw[c] * int(tables[c].hit.sum()) for c in CONDITIONS)
    n = sum(int(tables[c].hit.sum()) for c in CONDITIONS)
    return {c: raw[c] * n / total for c in CONDITIONS}


def cos_bins(cos: np.ndarray, width: float) -> np.ndarray:
    """0: a hit with no row passing the bound (cosine 0, the "no hit" bin); then bins of `width` from 0."""
    nb = int(round(1.0 / width))
    return np.where(cos <= 0, 0, 1 + np.minimum(np.floor(cos / width).astype(np.int64), nb - 1))


def rank_bins(r_rank: np.ndarray, edges) -> np.ndarray:
    return np.searchsorted(np.asarray(edges), r_rank, side="right") - 1


def agreement_bins(t: Table, edges) -> np.ndarray:
    """The hit's ranker rank in bins (`edges`), and a last bin for a hit outside the window."""
    return np.where(t.in_window & (t.r_rank >= 1), rank_bins(np.maximum(t.r_rank, 1), edges), len(edges))


def margin_bins(margin: np.ndarray, edges) -> np.ndarray:
    """Margin quartile bins (`edges`: the three tier-2 quartiles); NaN (a window of one or none) in a last bin."""
    if edges is None:
        return np.zeros(len(margin), np.int64)
    b = np.searchsorted(np.asarray(edges), np.nan_to_num(margin, nan=0.0), side="right")
    return np.where(np.isnan(margin), len(edges) + 1, b)


def smoothed_rates(pos: np.ndarray, tot: np.ndarray, parent: np.ndarray, alpha: float) -> np.ndarray:
    """(pos + alpha * parent) / (tot + alpha), and the parent's rate where a bin holds nothing."""
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (pos + alpha * parent) / (tot + alpha)
    return np.where(tot + alpha > 0, r, parent)


def table_rates(bins_a: np.ndarray, bins_b: np.ndarray, y: np.ndarray, w: np.ndarray, na: int, nb: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """A two-way table of weighted answer shares, smoothed toward the first dimension's marginal, which is smoothed toward
    the overall share. Returns (rates (na, nb), weighted counts (na, nb))."""
    pos = np.zeros((na, nb)); tot = np.zeros((na, nb))
    np.add.at(pos, (bins_a, bins_b), w * y)
    np.add.at(tot, (bins_a, bins_b), w)
    overall = pos.sum() / tot.sum() if tot.sum() > 0 else 0.0
    marg = smoothed_rates(pos.sum(1), tot.sum(1), np.full(na, overall), alpha)
    return smoothed_rates(pos, tot, np.repeat(marg[:, None], nb, 1), alpha), tot


def margin_edges(tables2: dict[str, Table]) -> list[float]:
    m = tables2["class2"].mol_margin
    m = m[np.isfinite(m)]
    return [float(x) for x in np.percentile(m, [25, 50, 75])]


def fit_r5(tables2: dict[str, Table], ratio: float, cos_width: float = 0.1, fine: bool = False, alpha: float = 0.0, use_margin: bool = True,
           mol_weight: np.ndarray | None = None) -> dict:
    """R5's two tables on tier 2. p_hit: the weighted share of library hits that are the answer per (cosine bin,
    agreement bin), over the five conditions under the calibration weights; p_window: the share of window candidates
    that are the answer per (rank bin, margin bin) on class 2. `mol_weight` (per molecule) weights molecules (bootstrap)."""
    rank_edges = FINE_RANK if fine else COARSE_RANK
    agr_edges = FINE_RANK if fine else COARSE_AGREEMENT
    w_cond = calibration_weights(tables2, ratio)
    nc, na = int(round(1 / cos_width)) + 1, len(agr_edges) + 1
    cb, ab, ys, ws = [], [], [], []
    for c in CONDITIONS:
        t = tables2[c]
        h = t.hit
        cb.append(cos_bins(t.cos[h], cos_width)); ab.append(agreement_bins(t, agr_edges)[h]); ys.append(t.is_answer[h].astype(float))
        ws.append(np.full(int(h.sum()), w_cond[c]) * (mol_weight[t.mol[h]] if mol_weight is not None else 1.0))
    p_hit, n_hit = table_rates(np.concatenate(cb), np.concatenate(ab), np.concatenate(ys), np.concatenate(ws), nc, na, alpha)
    t = tables2["class2"]
    edges = margin_edges(tables2) if use_margin else None
    wv = t.in_window
    nr, nm = len(rank_edges), (len(edges) + 2) if edges is not None else 1
    ww = mol_weight[t.mol[wv]] if mol_weight is not None else np.ones(int(wv.sum()))
    p_win, n_win = table_rates(rank_bins(t.r_rank[wv], rank_edges), margin_bins(t.margin[wv], edges), t.is_answer[wv].astype(float), ww, nr, nm, alpha)
    return {"kind": "R5", "ratio": ratio, "cos_width": cos_width, "fine": fine, "alpha": alpha, "use_margin": use_margin, "margin_edges": edges,
            "p_hit": p_hit.tolist(), "p_hit_weight": n_hit.round(3).tolist(), "p_window": p_win.tolist(), "p_window_count": n_win.round(3).tolist()}


def r6_features(t: Table, names) -> np.ndarray:
    cols = []
    for n in names:
        if n == "cos":
            cols.append(t.cos)
        elif n == "inv_rank":
            cols.append(np.where(t.in_window & (t.r_rank >= 1), 1.0 / np.maximum(t.r_rank, 1), 0.0))
        elif n == "score":
            cols.append(np.where(t.in_window, np.nan_to_num(t.r_mean), 0.0))
        elif n == "in_window":
            cols.append(t.in_window.astype(float))
        elif n == "match_share":
            cols.append(t.n_match / np.maximum(t.n_q, 1))
        elif n == "margin":
            cols.append(np.nan_to_num(t.margin, nan=0.0))
        elif n == "log_window":
            cols.append(np.log1p(t.window_size))
        else:
            raise ValueError(n)
    return np.column_stack(cols) if cols else np.zeros((len(t.mol), 0))


def fit_logistic(x: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 0.0) -> tuple[np.ndarray, float]:
    """Weighted logistic regression by maximum likelihood (scipy L-BFGS): mean weighted negative log-likelihood plus
    l2 * |coef|^2 (the intercept is not penalised)."""
    from scipy.optimize import minimize
    from scipy.special import expit
    x1 = np.column_stack([x, np.ones(len(x))])
    wn = w / w.sum()

    def f(beta):
        z = x1 @ beta
        nll = np.sum(wn * (np.logaddexp(0, z) - y * z))
        g = x1.T @ (wn * (expit(z) - y))
        pen = l2 * np.sum(beta[:-1] ** 2)
        g[:-1] += 2 * l2 * beta[:-1]
        return nll + pen, g
    res = minimize(f, np.zeros(x1.shape[1]), jac=True, method="L-BFGS-B")
    return res.x[:-1], float(res.x[-1])


def group_softmax(t: Table, score: np.ndarray, temperature: float) -> np.ndarray:
    """softmax(score / T) over each molecule's window rows; NaN outside the window."""
    v = np.where(t.in_window, score / temperature, -np.inf)
    mx = np.full(t.n_mol, -np.inf)
    np.maximum.at(mx, t.mol, v)
    with np.errstate(invalid="ignore"):  # rows outside the window of a molecule with an empty window: -inf - -inf, masked below
        e = np.where(t.in_window, np.exp(v - mx[t.mol]), 0.0)
    s = np.bincount(t.mol, weights=e, minlength=t.n_mol)
    return np.where(t.in_window, e / np.where(s[t.mol] > 0, s[t.mol], 1.0), np.nan)


def fit_temperature(t: Table, mol_weight: np.ndarray | None = None) -> float:
    """The softmax temperature maximising the likelihood of the answer among the window candidates, over the class-2
    molecules whose window holds it (all answer rows of a molecule counted together)."""
    from scipy.optimize import minimize_scalar
    has = t.mol_aiw
    w = mol_weight if mol_weight is not None else np.ones(t.n_mol)

    def nll(log_t):
        p = group_softmax(t, t.r_mean, float(np.exp(log_t)))
        pa = np.bincount(t.mol, weights=np.where(t.in_window & t.is_answer, p, 0.0), minlength=t.n_mol)
        return -np.sum(w[has] * np.log(np.maximum(pa[has], 1e-300))) / np.sum(w[has])
    res = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def window_coverage(t: Table, mol_weight: np.ndarray | None = None) -> float:
    """The share of molecules with a non-empty window whose window holds the answer (tier 2): the scale of p_window."""
    w = mol_weight if mol_weight is not None else np.ones(t.n_mol)
    ne = t.mol_window_size > 0
    return float(np.sum(w[ne & t.mol_aiw]) / np.sum(w[ne]))


def fit_r6(tables2: dict[str, Table], ratio: float, features=R6_FEATURES, l2: float = 0.0, temperature: float | None = None, window_model: str = "softmax",
           mol_weight: np.ndarray | None = None) -> dict:
    """R6 on tier 2: p_hit a logistic model of the hit features under the calibration weights; p_window the coverage times a
    softmax of ranker_mean at a temperature fit on class 2 (or given), or R5's binned p_window (`window_model` "r5")."""
    w_cond = calibration_weights(tables2, ratio)
    xs, ys, ws = [], [], []
    for c in CONDITIONS:
        t = tables2[c]
        h = t.hit
        xs.append(r6_features(t, features)[h]); ys.append(t.is_answer[h].astype(float))
        ws.append(np.full(int(h.sum()), w_cond[c]) * (mol_weight[t.mol[h]] if mol_weight is not None else 1.0))
    coef, intercept = fit_logistic(np.concatenate(xs), np.concatenate(ys), np.concatenate(ws), l2)
    t2 = tables2["class2"]
    model = {"kind": "R6", "ratio": ratio, "features": list(features), "coef": coef.tolist(), "intercept": intercept, "l2": l2, "window_model": window_model}
    if window_model == "softmax":
        model["temperature"] = float(temperature) if temperature is not None else fit_temperature(t2, mol_weight)
        model["temperature_fitted"] = temperature is None
        model["coverage"] = window_coverage(t2, mol_weight)
    else:
        model["r5_window"] = fit_r5(tables2, ratio, mol_weight=mol_weight)
    return model


def p_window_of(t: Table, model: dict) -> np.ndarray:
    """The window probability of every row (NaN outside the window)."""
    if model["kind"] == "R6" and model["window_model"] == "softmax":
        return model["coverage"] * group_softmax(t, t.r_mean, model["temperature"])
    m = model if model["kind"] == "R5" else model["r5_window"]
    rank_edges = FINE_RANK if m["fine"] else COARSE_RANK
    pw = np.asarray(m["p_window"])
    rb = rank_bins(np.maximum(t.r_rank, 1), rank_edges)
    mb = margin_bins(t.margin, m["margin_edges"]) if m["use_margin"] else np.zeros(len(t.mol), np.int64)
    return np.where(t.in_window, pw[rb, mb], np.nan)


def p_hit_of(t: Table, model: dict) -> np.ndarray:
    """The hit probability of every row (NaN for rows that are not library hits)."""
    if model["kind"] == "R5":
        ph = np.asarray(model["p_hit"])
        agr = FINE_RANK if model["fine"] else COARSE_AGREEMENT
        return np.where(t.hit, ph[cos_bins(t.cos, model["cos_width"]), agreement_bins(t, agr)], np.nan)
    from scipy.special import expit
    z = r6_features(t, model["features"]) @ np.asarray(model["coef"]) + model["intercept"]
    return np.where(t.hit, expit(z), np.nan)


def probability(t: Table, model: dict, demote=None, window_only: bool = False) -> np.ndarray:
    """One probability per candidate: the larger of p_hit and p_window for a hit in the window; `demote` (x, f) multiplies
    p_window by f for window candidates with visible library spectra and a best cosine below x; `window_only` leaves the
    hits outside the window out (S4). NaN for rows outside the list."""
    pw = p_window_of(t, model)
    if demote is not None:
        x, f = demote
        pw = np.where(t.in_window & t.visible & (t.cos < x), pw * f, pw)
    if window_only:
        return pw
    ph = p_hit_of(t, model)
    return np.fmax(ph, pw)


# --------------------------------------------------------------------------------------------------------------- readings

def mix_values(rr: dict[str, np.ndarray], mix: str) -> np.ndarray:
    """Per molecule w1 * rr(class1) + w2 * rr(class2) (+ w3 * 0 for class 3): the mix as a per-molecule value."""
    w1, w2, _ = MIXES[mix]
    return w1 * rr["class1"] + w2 * rr["class2"]


def rr_table(ids, rr) -> pd.DataFrame:
    return pd.DataFrame({"molecule_id": ids, "rr": rr})


def evaluate(tables: dict[str, Table], rule: str, conditions=CONDITIONS, **p) -> dict[str, dict]:
    return {c: mrr_of(tables[c], rule_order(tables[c], rule, **p)) for c in conditions}


def summary(ev: dict[str, dict]) -> dict:
    """Per-condition MRR@25 and the four mixes (no intervals): a grid point's record."""
    out = {"conditions": {c: round(v["mrr"], 5) for c, v in ev.items()}}
    if "class1" in ev and "class2" in ev:
        out["mixes"] = {m: round(float(mix_values({c: ev[c]["rr"] for c in ("class1", "class2")}, m).mean()), 5) for m in MIXES}
    return out


def objective(ev: dict[str, dict], mix: str, mol_weight: np.ndarray | None = None) -> float:
    v = mix_values({c: ev[c]["rr"] for c in ("class1", "class2")}, mix)
    return float(np.average(v, weights=mol_weight)) if mol_weight is not None else float(v.mean())


def interval(values: np.ndarray) -> list[float]:
    return [round(x, 4) for x in bootstrap_ci(values)]


def paired(a: np.ndarray, b: np.ndarray, ids) -> dict:
    d = paired_difference(rr_table(ids, a), rr_table(ids, b))
    return {"n": d["n"], "difference": round(d["difference"], 4), "ci95": [round(x, 4) for x in d["ci95"]], "share_positive": round(d["share_positive"], 3)}


def reading(tables: dict[str, Table], ev: dict[str, dict], refs: dict[str, dict[str, dict]] | None = None, params=None) -> dict:
    """The full reading of one list rule on one tier: per condition MRR@25 with its interval, hit@1 and hit@25; the four
    mixes with intervals; the np slice and the linked subset; class 1 and class 2 by slice; the paired differences against
    the reference rules (`refs`: name -> evaluation) per condition and per mix."""
    t0 = tables["class2"]
    ids = t0.molecule_ids
    out = {"params": params, "conditions": {}, "mixes": {}}
    for c, v in ev.items():
        rank = v["rank"]
        out["conditions"][c] = {"n": int(len(rank)), "mrr": round(v["mrr"], 4), "ci95": interval(v["rr"]), "hit@1": round(float((rank == 1).mean()), 4),
                                "hit@25": round(float((rank >= 1).mean()), 4)}
    rr = {c: ev[c]["rr"] for c in ev}
    for m in MIXES:
        mv = mix_values(rr, m)
        out["mixes"][m] = {"value": round(float(mv.mean()), 4), "ci95": interval(mv)}
    subsets = {"np": t0.mol_slice == "np", "linked": t0.mol_linked} if t0.tier == 1 else {}
    for name, keep in subsets.items():
        out[name] = {"n": int(keep.sum()), "conditions": {c: {"mrr": round(float(rr[c][keep].mean()), 4), "ci95": interval(rr[c][keep])} for c in rr},
                     "mixes": {m: round(float(mix_values(rr, m)[keep].mean()), 4) for m in MIXES}}
    for c in ("class1", "class2"):
        out[f"{c}_by_slice"] = {s: {"n": int((t0.mol_slice == s).sum()), "mrr": round(float(rr[c][t0.mol_slice == s].mean()), 4),
                                    "ci95": interval(rr[c][t0.mol_slice == s])} for s in sorted(set(t0.mol_slice))}
    for ref_name, ref in (refs or {}).items():
        rref = {c: ref[c]["rr"] for c in ref}
        d = {c: paired(rr[c], rref[c], ids) for c in rr}
        d.update({m: paired(mix_values(rr, m), mix_values(rref, m), ids) for m in MIXES})
        out[f"paired_vs_{ref_name}"] = d
    return out


# ------------------------------------------------------------------------------------------------------------------ grids

def grid(rule: str, tables2: dict[str, Table] | None = None) -> list[dict]:
    """Every parameter point of a rule's section-4 grid, in the order the tie-break keeps (the first best point wins)."""
    if rule == "R1":
        return [{"c": c} for c in R1_GRID]
    if rule == "R2":
        return [{"c": c, "k": k} for c in R1_GRID for k in K_GRID]
    if rule == "R2m":
        edges = margin_edges(tables2)
        return [{"c": c, "k": k, "m": m, "c2": c2} for c in R1_GRID for k in K_GRID for m in edges for c2 in MARGIN_C2]
    if rule == "R3":
        return [{"a": a, "b": b, "c": c, "variant": v} for v in (False, True) for a, b, c in itertools.combinations(sorted(R1_GRID, reverse=True), 3)]
    if rule == "R4":
        return [{"w": w, "k0": k0} for w in R4_W for k0 in R4_K0]
    if rule == "R5d":
        return [{"demote": (x, f)} for x in DEMOTE_X for f in DEMOTE_F]
    raise ValueError(rule)


def run_grid(tables2: dict[str, Table], rule: str, points: list[dict], model: dict | None = None, rule_name: str | None = None) -> list[dict]:
    """Every point on tier 2: per-condition MRR, the mixes, and the per-molecule class-1 and class-2 reciprocal ranks
    (kept in memory for the choice, not written)."""
    out = []
    for p in points:
        kw = dict(p)
        if model is not None:
            kw["model"] = model
        ev = evaluate(tables2, rule if rule != "R5d" else "R5", **kw)
        rec = {"params": jsonable(p), **summary(ev)}
        rec["_rr"] = {c: ev[c]["rr"] for c in ("class1", "class2")}
        out.append(rec)
    return out


def choose(points: list[dict], mix: str) -> int:
    """The index of the best point by the mix on tier 2 (the first of equals)."""
    vals = [objective({c: {"rr": p["_rr"][c]} for c in ("class1", "class2")}, mix) for p in points]
    return int(np.argmax(vals))


def jsonable(p: dict) -> dict:
    out = {}
    for k, v in p.items():
        if k == "model":
            continue
        out[k] = list(v) if isinstance(v, tuple) else v
    return out


def strip(points: list[dict]) -> list[dict]:
    return [{k: v for k, v in p.items() if not k.startswith("_")} for p in points]


# -------------------------------------------------------------------------------------------------------------- secondary

def hedged_rank(t: Table, keys: tuple, k: int) -> np.ndarray:
    """S3: the rule's list with formula hedging: after the k-th guess of the top guess's composition, the best remaining
    candidate of each other composition present among the window candidates is inserted (in list order), then the rest.
    Returns the per-molecule first-answer position within the cut."""
    pos = positions(t, keys)
    idx = np.flatnonzero(pos > 0)
    idx = idx[np.lexsort((pos[idx], t.mol[idx]))]
    m = t.mol[idx]
    bounds = np.flatnonzero(np.r_[True, m[1:] != m[:-1], True])
    out = np.zeros(t.n_mol, np.int64)
    for s, e in zip(bounds[:-1], bounds[1:]):
        rows = idx[s:e]
        comps = t.comp[rows]
        ans = t.is_answer[rows]
        lead = comps[0]
        hits_lead = np.flatnonzero(comps == lead)
        new = np.arange(len(rows))
        if len(hits_lead) >= k and lead >= 0:
            j = hits_lead[k - 1]
            win_comps = set(comps[t.in_window[rows]].tolist()) - {lead, -1}
            inserted, seen = [], set()
            for i in range(j + 1, len(rows)):
                c = comps[i]
                if c in win_comps and c not in seen:
                    inserted.append(i); seen.add(c)
                    if len(seen) == len(win_comps):
                        break
            if inserted:
                rest = [i for i in range(j + 1, len(rows)) if i not in set(inserted)]
                new = np.array(list(range(j + 1)) + inserted + rest)
        a = np.flatnonzero(ans[new][:TOP])
        out[t.mol[rows[0]]] = (a[0] + 1) if len(a) else 0
    return out


class SpectrumScores:
    """The per-spectrum cosines of one tier (S1), aligned to the class-2 table's window rows."""

    def __init__(self, tier: int, t: Table):
        s = pd.read_parquet(MERGE_BUILD / f"spectrum_scores_t{tier}.parquet", columns=["molecule_id", "window_index", "cosine", "adduct"])
        code_of = {m: i for i, m in enumerate(t.molecule_ids)}
        mol = s["molecule_id"].map(code_of).to_numpy(np.int64)
        wrow = np.flatnonzero(t.in_window)
        lookup = pd.Series(np.arange(len(wrow)), index=pd.MultiIndex.from_arrays([t.mol[wrow], t.window_index[wrow]]))
        self.group = lookup.reindex(pd.MultiIndex.from_arrays([mol, s["window_index"].to_numpy()])).to_numpy()
        if np.isnan(self.group.astype(float)).any():
            raise ValueError("per-spectrum rows without a window row")
        self.group = self.group.astype(np.int64)
        self.cos = s["cosine"].to_numpy(np.float64)
        self.adducts = sorted(s["adduct"].unique())
        self.adduct = pd.Categorical(s["adduct"], categories=self.adducts).codes
        self.wrow = wrow
        self.t = t

    def scores(self, weights: dict[str, float]) -> np.ndarray:
        w = np.array([weights.get(a, 1.0) for a in self.adducts])[self.adduct]
        num = np.bincount(self.group, weights=w * self.cos, minlength=len(self.wrow))
        den = np.bincount(self.group, weights=w, minlength=len(self.wrow))
        return num / den

    def rr(self, weights: dict[str, float]) -> np.ndarray:
        t = self.t
        score = np.full(len(t.mol), np.nan)
        score[self.wrow] = self.scores(weights)
        keys = (np.where(t.in_window, -score, np.inf), np.where(t.in_window, t.window_index, BIG).astype(float))
        return rr_from_rank(first_answer(t, positions(t, keys)))


def s1_adduct_weights(t1: Table, t2: Table, log=log) -> dict:
    """S1: the coordinate search for per-adduct weights on tier 2's molecules with several adducts, read on tier 1."""
    s2, s1 = SpectrumScores(2, t2), SpectrumScores(1, t1)
    multi2 = t2.mol_n_adducts > 1
    uniform = {a: 1.0 for a in s2.adducts}
    base2 = s2.rr(uniform)
    r0_2 = mrr_of(t2, rule_order(t2, "R0"))["rr"]
    w = {a: S1_START.get(a, 1.0) for a in s2.adducts}
    best = float(s2.rr(w)[multi2].mean())
    start_value = best
    trace = [{"pass": 0, "weights": dict(w), "mrr_multi": round(best, 5)}]
    order = sorted(s2.adducts, key=lambda a: -int((s2.adduct == s2.adducts.index(a)).sum()))
    for it in range(1, 11):
        changed = False
        for a in order:
            for v in S1_GRID:
                if v == w[a]:
                    continue
                trial = dict(w); trial[a] = v
                val = float(s2.rr(trial)[multi2].mean())
                if val > best + 1e-12:
                    best, w, changed = val, trial, True
        trace.append({"pass": it, "weights": dict(w), "mrr_multi": round(best, 5)})
        if not changed:
            break
    log(f"S1: tier-2 multi-adduct MRR {base2[multi2].mean():.4f} (plain mean) -> {start_value:.4f} (start) -> {best:.4f} (searched)")
    plain1, weighted1, start1 = s1.rr({a: 1.0 for a in s1.adducts}), s1.rr(w), s1.rr({a: S1_START.get(a, 1.0) for a in s1.adducts})
    r0_1 = mrr_of(t1, rule_order(t1, "R0"))["rr"]
    multi1, both1 = t1.mol_n_adducts > 1, t1.mol_ion_modes == "negative+positive"
    ids1 = t1.molecule_ids
    out = {"tier2": {"n_multi": int(multi2.sum()), "plain_mean_multi": round(float(base2[multi2].mean()), 4), "start_multi": round(start_value, 4),
                     "searched_multi": round(best, 4), "plain_mean_equals_R0": bool(np.allclose(base2, r0_2)),
                     "searched_minus_plain_multi": paired(s2.rr(w)[multi2], base2[multi2], t2.molecule_ids[multi2])},
           "weights": w, "start_weights": {a: S1_START.get(a, 1.0) for a in s2.adducts}, "grid": list(S1_GRID), "trace": trace,
           "tier1": {"plain_mean_equals_R0": bool(np.allclose(plain1, r0_1))}}
    for name, keep in (("multi_adduct", multi1), ("both_mode", both1), ("all", np.ones(t1.n_mol, bool))):
        out["tier1"][name] = {"n": int(keep.sum()), "plain": round(float(plain1[keep].mean()), 4), "weighted": round(float(weighted1[keep].mean()), 4),
                              "weighted_minus_plain": paired(weighted1[keep], plain1[keep], ids1[keep]),
                              "start_minus_plain": paired(start1[keep], plain1[keep], ids1[keep])}
    d = out["tier1"]["multi_adduct"]["weighted_minus_plain"]
    out["proposed"] = bool(d["ci95"][0] > 0)
    return out


# -------------------------------------------------------------------------------------------------------------------- run

def fitted_model(name: str, tables2, ratio: float) -> dict | None:
    if name in ("R5", "R5d"):
        return fit_r5(tables2, ratio)
    if name == "R5_nomargin":
        return fit_r5(tables2, ratio, use_margin=False)
    if name == "R6":
        return fit_r6(tables2, ratio)
    return None


def rule_and_kwargs(name: str, params: dict, model: dict | None) -> tuple[str, dict]:
    """(the rule_order name, its keyword arguments) for a ladder entry at a parameter point."""
    kw = {k: (tuple(v) if k == "demote" and v is not None else v) for k, v in params.items()}
    if name in ("R5", "R5_nomargin", "R6"):
        return ("R5" if name != "R6" else "R6"), {"model": model}
    if name == "R5d":
        return "R5", {"model": model, **kw}
    return name, kw


def main() -> None:
    t_start = time.time()
    timing = {}
    t0 = time.time()
    T = {tier: load_tier(tier) for tier in (1, 2)}
    timing["load_s"] = round(time.time() - t0, 1)
    log(f"tables loaded ({timing['load_s']} s): " + ", ".join(f"t{tier} {sum(len(t.mol) for t in T[tier].values()):,} rows" for tier in T))
    t1, t2 = T[1], T[2]
    doc: dict = {"settings": {k: dict(v) for k, v in SETTINGS.items()}, "mixes": {k: list(v) for k, v in MIXES.items()}, "ladder_order": list(LADDER),
                 "grids": {"R1": list(R1_GRID), "R2_k": [str(k) for k in K_GRID], "R2m_m": margin_edges(t2), "R2m_c2": list(MARGIN_C2), "R3": "a > b > c from the R1 grid, x variant",
                           "R4_w": list(R4_W), "R4_k0": list(R4_K0), "R5d_x": list(DEMOTE_X), "R5d_f": list(DEMOTE_F)}}
    # references: R0 and R1 at 0.7 on both tiers
    refs = {tier: {"R0": evaluate(T[tier], "R0"), "R1_0.7": evaluate(T[tier], "R1", c=0.7)} for tier in (1, 2)}
    doc["references"] = {f"t{tier}": {name: reading(T[tier], ev, {"R0": refs[tier]["R0"]} if name != "R0" else None, params={"c": 0.7} if name != "R0" else None)
                                      for name, ev in refs[tier].items()} for tier in (1, 2)}
    # the R1 curve on both tiers
    t0 = time.time()
    doc["r1_curve"] = {f"t{tier}": [{"c": c, **summary(evaluate(T[tier], "R1", c=c))} for c in R1_GRID] for tier in (1, 2)}
    timing["r1_curve_s"] = round(time.time() - t0, 1)
    # the tier-2 grids (one run serves both settings) and the fits (once per setting)
    doc["tier2_grids"], doc["fits"], doc["chosen"], doc["tier1"], doc["tier2_chosen"] = {}, {}, {}, {}, {}
    grids = {}
    for rule in ("R1", "R2", "R2m", "R3", "R4"):
        t0 = time.time()
        grids[rule] = run_grid(t2, rule, grid(rule, t2))
        timing[f"grid_{rule}_s"] = round(time.time() - t0, 1)
        log(f"{rule}: {len(grids[rule])} tier-2 points ({timing[f'grid_{rule}_s']} s)")
        doc["tier2_grids"][rule] = strip(grids[rule])
    for sname, setting in SETTINGS.items():
        ratio, mix = setting["ratio"], setting["mix"]
        t0 = time.time()
        models = {n: fitted_model(n, t2, ratio) for n in ("R5", "R5_nomargin", "R6")}
        timing[f"fits_{sname}_s"] = round(time.time() - t0, 1)
        doc["fits"][sname] = models
        r5d_grid = run_grid(t2, "R5d", grid("R5d"), model=models["R5"])
        doc["tier2_grids"][f"R5d_{sname}"] = strip(r5d_grid)
        chosen = {}
        for rule in ("R1", "R2", "R2m", "R3", "R4"):
            i = choose(grids[rule], mix)
            chosen[rule] = {"params": grids[rule][i]["params"], "tier2": {k: grids[rule][i][k] for k in ("conditions", "mixes")}, "grid_index": i}
        i = choose(r5d_grid, mix)
        chosen["R5d"] = {"params": r5d_grid[i]["params"], "tier2": {k: r5d_grid[i][k] for k in ("conditions", "mixes")}, "grid_index": i}
        for n in ("R5", "R5_nomargin", "R6"):
            rule, kw = rule_and_kwargs(n, {}, models[n])
            chosen[n] = {"params": {}, "tier2": summary(evaluate(t2, rule, **kw))}
        doc["chosen"][sname] = chosen
        # the tier-1 reading of each chosen point, and tier 2's for reference
        doc["tier1"][sname], doc["tier2_chosen"][sname] = {}, {}
        ev1_of = {}
        for n in ("R0",) + LADDER + ("R5_nomargin",):
            if n == "R0":
                ev1, ev2 = refs[1]["R0"], refs[2]["R0"]
                params = None
            else:
                model = models.get("R5" if n == "R5d" else n)
                rule, kw = rule_and_kwargs(n, chosen[n]["params"], model)
                ev1, ev2 = evaluate(t1, rule, **kw), evaluate(t2, rule, **kw)
                params = chosen[n]["params"]
            ev1_of[n] = ev1
            doc["tier1"][sname][n] = reading(t1, ev1, {"R0": refs[1]["R0"], "R1_0.7": refs[1]["R1_0.7"]}, params)
            doc["tier2_chosen"][sname][n] = reading(t2, ev2, {"R0": refs[2]["R0"], "R1_0.7": refs[2]["R1_0.7"]}, params)
        log(f"setting {sname}: " + "; ".join(f"{n} {doc['tier1'][sname][n]['mixes'][mix]['value']:.4f}" for n in ("R0",) + LADDER))
        # the selection rule
        vals = {n: doc["tier1"][sname][n]["mixes"][mix] for n in LADDER}
        best = max(LADDER, key=lambda n: vals[n]["value"])
        lo = vals[best]["ci95"][0]
        pick = next(n for n in LADDER if vals[n]["value"] >= lo)
        doc.setdefault("selection", {})[sname] = {"mix": mix, "best_rule": best, "best_value": vals[best]["value"], "best_ci95": vals[best]["ci95"],
                                                  "selected": pick, "selected_value": vals[pick]["value"], "selected_params": chosen[pick]["params"],
                                                  "within_interval": [n for n in LADDER if vals[n]["value"] >= lo],
                                                  "R0_value": doc["tier1"][sname]["R0"]["mixes"][mix]["value"],
                                                  "R0_within_interval": doc["tier1"][sname]["R0"]["mixes"][mix]["value"] >= lo}
        mv = {n: mix_values({c: ev1_of[n][c]["rr"] for c in ("class1", "class2")}, mix) for n in ev1_of}
        doc["selection"][sname]["paired_vs_selected"] = {n: paired(mv[n], mv[pick], t1["class2"].molecule_ids) for n in ("R0",) + LADDER if n != pick}
    sel = doc["selection"]
    doc["selection"]["agree"] = sel["20/40/40"]["selected"] == sel["even"]["selected"] and sel["20/40/40"]["selected_params"] == sel["even"]["selected_params"]
    doc["selection"]["agree_on_rule"] = sel["20/40/40"]["selected"] == sel["even"]["selected"]
    # secondary experiments
    t0 = time.time()
    doc["secondary"] = {"S1": s1_adduct_weights(t1["class2"], t2["class2"])}
    timing["S1_s"] = round(time.time() - t0, 1)
    counts = json.loads((RESULTS / "features_counts.json").read_text())
    doc["secondary"]["S2"] = {f"t{tier}": counts[f"t{tier}"]["s2_window_coverage"] for tier in (1, 2)}
    t0 = time.time()
    doc["secondary"]["S3"] = s3_hedging(T, doc)
    timing["S3_s"] = round(time.time() - t0, 1)
    t0 = time.time()
    doc["secondary"]["S4"] = s4_demotion(T, doc)
    timing["S4_s"] = round(time.time() - t0, 1)
    timing["total_s"] = round(time.time() - t_start, 1)
    doc["timing_s"] = timing
    if OUT.exists():  # keep the sweeps written by benchmark/merge_sweeps.py
        old = json.loads(OUT.read_text())
        if "sweeps" in old:
            doc["sweeps"] = old["sweeps"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, indent=1, default=float) + "\n")
    log(f"written to {OUT} ({timing['total_s']} s)")


def chosen_list(T, doc, sname: str, name: str, tier: int):
    """(rule_order name, kwargs) of a ladder entry at its chosen point under a setting (models refit as in main)."""
    params = doc["chosen"][sname][name]["params"] if name != "R0" else {}
    model = doc["fits"][sname].get("R5" if name == "R5d" else name) if name in ("R5", "R5d", "R6", "R5_nomargin") else None
    return rule_and_kwargs(name, params, model) if name != "R0" else ("R0", {})


def s3_hedging(T, doc) -> dict:
    """S3 on the selected rule of each setting (the best rule's list when the selection picked nothing distinct)."""
    out = {}
    for sname in SETTINGS:
        name = doc["selection"][sname]["selected"]
        res = {"rule": name, "params": doc["chosen"][sname][name]["params"]}
        for tier in (2, 1):
            rule, kw = chosen_list(T, doc, sname, name, tier)
            per = {}
            for c in CONDITIONS:
                t = T[tier][c]
                keys = rule_order(t, rule, **kw)
                base_rr = rr_from_rank(first_answer(t, positions(t, keys)))
                per[c] = {"none": round(float(base_rr.mean()), 4)}
                for k in HEDGE_K:
                    rr = rr_from_rank(hedged_rank(t, keys, k))
                    per[c][f"k{k}"] = {"mrr": round(float(rr.mean()), 4), "minus_none": paired(rr, base_rr, t.molecule_ids)}
            mixes = {}
            for k in HEDGE_K:
                rr_k = {c: rr_from_rank(hedged_rank(T[tier][c], rule_order(T[tier][c], rule, **kw), k)) for c in ("class1", "class2")}
                rr_0 = {c: rr_from_rank(first_answer(T[tier][c], positions(T[tier][c], rule_order(T[tier][c], rule, **kw)))) for c in ("class1", "class2")}
                mix = SETTINGS[sname]["mix"]
                mixes[f"k{k}"] = paired(mix_values(rr_k, mix), mix_values(rr_0, mix), T[tier]["class2"].molecule_ids)
            res[f"t{tier}"] = {"conditions": per, "mix_minus_none": mixes}
        out[sname] = res
    return out


def s4_demotion(T, doc) -> dict:
    """S4: R0 with the R5d demotion and no hit promoted. The window probability is R5's by rank bins alone (the
    `R5_nomargin` fit), which falls with the rank, so that f = 1 reproduces R0's order exactly (checked per condition);
    R5's own table, whose low-margin bin puts rank 2 above rank 1, would reorder the window even without a demotion.
    At R5d's chosen (x, f) under each setting and over R5d's grid, paired against R0 on both tiers."""
    out = {}
    for sname in SETTINGS:
        model = doc["fits"][sname]["R5_nomargin"]
        x, f = doc["chosen"][sname]["R5d"]["params"]["demote"]
        res = {"chosen_demote": [x, f], "window_probability": "R5_nomargin"}
        for tier in (2, 1):
            r0 = {c: mrr_of(T[tier][c], rule_order(T[tier][c], "R0")) for c in CONDITIONS}
            same = {c: bool(np.allclose(mrr_of(T[tier][c], rule_order(T[tier][c], "S4", model=model, demote=(x, 1.0)))["rr"], r0[c]["rr"])) for c in CONDITIONS}
            pts = []
            for xx, ff in [(x, f)] + [(a, b) for a in DEMOTE_X for b in DEMOTE_F if (a, b) != (x, f)]:
                ev = {c: mrr_of(T[tier][c], rule_order(T[tier][c], "S4", model=model, demote=(xx, ff))) for c in CONDITIONS}
                pts.append({"demote": [xx, ff], **summary(ev),
                            "minus_R0": {c: paired(ev[c]["rr"], r0[c]["rr"], T[tier][c].molecule_ids) for c in ("class2", "class1_k1", "class1_k3", "class1")}})
            res[f"t{tier}"] = {"f1_reproduces_R0": same, "points": pts}
        out[sname] = res
    return out


# ------------------------------------------------------------------------------------------------------- README tables

def fmt_ci(v: dict) -> str:
    return f"{v['mrr']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"


def fmt_params(p) -> str:
    if not p:
        return "fitted"
    parts = []
    for k, v in p.items():
        if k == "m":
            parts.append(f"m {v:.4f}")
        elif isinstance(v, list):
            parts.append(f"{k} ({', '.join(f'{x:g}' if isinstance(x, (int, float)) else str(x) for x in v)})")
        else:
            parts.append(f"{k} {v}")
    return ", ".join(parts)


def fmt_d(d: dict) -> str:
    return f"{d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def readme_tables(doc: dict, counts: dict) -> str:
    """The README's tables, from experiments.json and features_counts.json only."""
    L = []
    mixes = list(MIXES)
    short = {"even": "even", "mostly known (50/30/20)": "50/30/20", "mostly new (20/40/40)": "20/40/40", "classes 1 and 2 only (60/40/0)": "60/40/0"}
    L.append("### Counts\n")
    L.append("| tier | molecules | spectra | window rows | empty windows | windows of one | answer in window (key / scorer) | table rows | per-spectrum rows |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for tier in (1, 2):
        c = counts[f"t{tier}"]
        L.append(f"| {tier} | {c['molecules']:,} | {c['spectra']:,} | {c['window_rows']:,} | {c['empty_windows']} | {c['windows_of_one']} | "
                 f"{c['answer_key_in_window']:,} / {c['answer_in_window_scorer']:,} | {c['features_rows']:,} | {c['spectrum_score_rows']:,} |")
    L.append("\n| tier, condition | rows | library hits | hits in the window | molecules with a hit | best hit at or above 0.7 | window rows with visible library spectra |")
    L.append("|---|---|---|---|---|---|---|")
    for tier in (1, 2):
        for cond, c in counts[f"t{tier}"]["conditions"].items():
            L.append(f"| t{tier} {cond} | {c['rows']:,} | {c['library_hits']:,} | {c['hits_in_window']:,} | {c['molecules_with_hit']:,} | {c['confident_0.7']:,} | "
                     f"{c['window_rows_library_visible']:,} |")
    L.append("\n### Sanity checks\n")
    L.append("| tier | ranker alone: table / record (difference; molecules differing) | answer in window: table / expected | pass |")
    L.append("|---|---|---|---|")
    for tier in (1, 2):
        s = counts["sanity"][f"t{tier}"]
        r, a = s["ranker_alone"], s["answer_in_window"]
        L.append(f"| {tier} | {r['table']:.4f} / {r['recorded']:.4f} ({r['difference']:+.4f}; {r['molecules_whose_rr_differs_from_the_record']}) | "
                 f"{a['table_key']:,} / {a['expected']:,} | {'yes' if r['pass'] and a['pass'] else 'no'} |")
    L.append("\n| tier, condition | best hit at or above 0.7: table | anchors' code | estimate | estimate only: base-pool window empty / only library hits / random order | R1 at 0.7 (table) | estimate's gate | R1 at least the gate |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tier in (1, 2):
        s = counts["sanity"][f"t{tier}"]
        for cond, v in s["confident_0.7"].items():
            k = v["decomposition"]["estimate_only_by_cause"]
            g = s["cutoff_0.7_vs_estimate"][cond]
            L.append(f"| t{tier} {cond} | {v['table']:,} | {v['anchor_code_count']['count']:,} | {v['estimate']:,} | {k['base_pool_window_empty']} / "
                     f"{k['base_pool_window_only_library_hits']} / {k['random_order_coincidence']} | {g['table_R1_0.7']:.4f} | {g['estimate']:.3f} | {'yes' if g['pass'] else 'no'} |")
    for sname, setting in SETTINGS.items():
        mix = setting["mix"]
        L.append(f"\n### The ladder on tier 1, chosen on tier 2 under the {sname} setting (class-2 weight {setting['ratio']:g})\n")
        L.append("| rule | chosen point | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | " + " | ".join(short[m] for m in mixes) + f" | {short[mix]} interval |")
        L.append("|---|---|---|---|---|---|---|" + "---|" * len(mixes) + "---|")
        for n in ("R0",) + LADDER + ("R5_nomargin",):
            v = doc["tier1"][sname][n]
            c = v["conditions"]
            L.append(f"| {n} | {fmt_params(v['params']) if n != 'R0' else '-'} | " + " | ".join(f"{c[k]['mrr']:.3f}" for k in CONDITIONS) + " | "
                     + " | ".join(f"{v['mixes'][m]['value']:.3f}" for m in mixes) + f" | [{v['mixes'][mix]['ci95'][0]:.3f}, {v['mixes'][mix]['ci95'][1]:.3f}] |")
        L.append(f"\nPaired against R0 and against R1 at 0.7 on tier 1 (first minus second, 95 % interval):\n")
        L.append(f"| rule | class1 − R0 | class1_k1 − R0 | class2 − R0 | {short[mix]} − R0 | class1 − R1@0.7 | class2 − R1@0.7 | {short[mix]} − R1@0.7 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for n in LADDER + ("R5_nomargin",):
            v = doc["tier1"][sname][n]
            a, b = v["paired_vs_R0"], v["paired_vs_R1_0.7"]
            L.append(f"| {n} | {fmt_d(a['class1'])} | {fmt_d(a['class1_k1'])} | {fmt_d(a['class2'])} | {fmt_d(a[mix])} | {fmt_d(b['class1'])} | {fmt_d(b['class2'])} | {fmt_d(b[mix])} |")
        L.append(f"\nSlices on tier 1 (np: {doc['tier1'][sname]['R0']['np']['n']} molecules; linked: {doc['tier1'][sname]['R0']['linked']['n']}):\n")
        L.append(f"| rule | np class1 | np class1_k1 | np class2 | np {short[mix]} | linked class1 | linked class2 | linked {short[mix]} | class2 gnps | class2 np | class2 tb |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for n in ("R0",) + LADDER + ("R5_nomargin",):
            v = doc["tier1"][sname][n]
            npc, lc, sl = v["np"]["conditions"], v["linked"]["conditions"], v["class2_by_slice"]
            L.append(f"| {n} | {npc['class1']['mrr']:.3f} | {npc['class1_k1']['mrr']:.3f} | {npc['class2']['mrr']:.3f} | {v['np']['mixes'][mix]:.3f} | "
                     f"{lc['class1']['mrr']:.3f} | {lc['class2']['mrr']:.3f} | {v['linked']['mixes'][mix]:.3f} | {sl['gnps']['mrr']:.3f} | {sl['np']['mrr']:.3f} | {sl['tb']['mrr']:.3f} |")
        L.append(f"\nTier 2 at the same points (in-sample: the points were chosen there):\n")
        L.append("| rule | class1 | class1_k1 | class2 | " + " | ".join(short[m] for m in mixes) + " |")
        L.append("|---|---|---|---|" + "---|" * len(mixes))
        for n in ("R0",) + LADDER + ("R5_nomargin",):
            v = doc["tier2_chosen"][sname][n]
            c = v["conditions"]
            L.append(f"| {n} | {c['class1']['mrr']:.3f} | {c['class1_k1']['mrr']:.3f} | {c['class2']['mrr']:.3f} | " + " | ".join(f"{v['mixes'][m]['value']:.3f}" for m in mixes) + " |")
    L.append("\n### The two references on both tiers (R0, the ranker alone; R1 at 0.7, the router's cutoff as a candidate-level rule)\n")
    L.append("| tier, rule | class1 | class1_k1 | class1_k3 | class1_k10 | class2 | " + " | ".join(short[m] for m in mixes) + " | 20/40/40 − R0 | even − R0 |")
    L.append("|---|---|---|---|---|---|" + "---|" * len(mixes) + "---|---|")
    for tier in ("t1", "t2"):
        for n, v in doc["references"][tier].items():
            c = v["conditions"]
            pr = v.get("paired_vs_R0")
            L.append(f"| {tier} {n} | " + " | ".join(f"{c[k]['mrr']:.3f}" for k in CONDITIONS) + " | " + " | ".join(f"{v['mixes'][m]['value']:.3f}" for m in mixes)
                     + (f" | {fmt_d(pr['mostly new (20/40/40)'])} | {fmt_d(pr['even'])} |" if pr else " | - | - |"))
    L.append("\n### Tier-2 grids: the best and the worst point of each rule by each setting's mix\n")
    L.append("| rule | points | best by 20/40/40 (value) | worst by 20/40/40 | best by even (value) | worst by even |")
    L.append("|---|---|---|---|---|---|")
    for rule, pts in doc["tier2_grids"].items():
        cells = []
        for sname in SETTINGS:
            mix = SETTINGS[sname]["mix"]
            vals = [p["mixes"][mix] for p in pts]
            b, w = int(np.argmax(vals)), int(np.argmin(vals))
            cells += [f"{fmt_params(pts[b]['params'])} ({vals[b]:.4f})", f"{fmt_params(pts[w]['params'])} ({vals[w]:.4f})"]
        L.append(f"| {rule} | {len(pts)} | " + " | ".join(cells) + " |")
    L.append("\n### The R1 cutoff curve\n")
    L.append("| c | t1 class1 | t1 class1_k1 | t1 class2 | t1 20/40/40 | t1 even | t2 class1 | t2 class1_k1 | t2 class2 | t2 20/40/40 | t2 even |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for p1, p2 in zip(doc["r1_curve"]["t1"], doc["r1_curve"]["t2"]):
        row = [f"{p1['c']:.2f}"]
        for p in (p1, p2):
            row += [f"{p['conditions']['class1']:.3f}", f"{p['conditions']['class1_k1']:.3f}", f"{p['conditions']['class2']:.3f}",
                    f"{p['mixes']['mostly new (20/40/40)']:.3f}", f"{p['mixes']['even']:.3f}"]
        L.append("| " + " | ".join(row) + " |")
    L.append("\n### The fits\n")
    for sname in SETTINGS:
        r6 = doc["fits"][sname]["R6"]
        L.append(f"- {sname}: R6 p_hit = σ({r6['coef'][0]:.3f}·cosine + {r6['coef'][1]:.3f}·1/rank + {r6['coef'][2]:.3f}·matching share {r6['intercept']:+.3f}); "
                 f"temperature {r6['temperature']:.4f}, window coverage {r6['coverage']:.4f}; R5 margin quartiles "
                 + ", ".join(f"{x:.4f}" for x in doc["fits"][sname]["R5"]["margin_edges"]))
    L.append("\n### The selection rule\n")
    L.append("| setting | mix | best rule (tier-1 value, interval) | rules within the interval, in ladder order | selected | its point | its value | R0 within the interval |")
    L.append("|---|---|---|---|---|---|---|---|")
    for sname in SETTINGS:
        s = doc["selection"][sname]
        L.append(f"| {sname} | {short[s['mix']]} | {s['best_rule']} ({s['best_value']:.4f}, [{s['best_ci95'][0]:.4f}, {s['best_ci95'][1]:.4f}]) | {', '.join(s['within_interval'])} | "
                 f"{s['selected']} | {fmt_params(s['selected_params'])} | {s['selected_value']:.4f} | {'yes' if s['R0_within_interval'] else 'no'} ({s['R0_value']:.4f}) |")
    L.append("\nEach rule's tier-1 mix against the selected rule's, paired (first minus second, 95 % interval):\n")
    L.append("| rule | " + " | ".join(f"{s} mix − {doc['selection'][s]['selected']} ({fmt_params(doc['selection'][s]['selected_params'])})" for s in SETTINGS) + " |")
    L.append("|---|" + "---|" * len(SETTINGS))
    for n in ("R0",) + LADDER:
        L.append(f"| {n} | " + " | ".join(fmt_d(doc["selection"][s]["paired_vs_selected"][n]) if n in doc["selection"][s]["paired_vs_selected"] else "selected"
                                         for s in SETTINGS) + " |")
    sec = doc["secondary"]
    s1 = sec["S1"]
    L.append("\n### S1: adduct weights\n")
    L.append("| adduct | start | searched |")
    L.append("|---|---|---|")
    for a in sorted(s1["weights"]):
        L.append(f"| {a} | {s1['start_weights'][a]:g} | {s1['weights'][a]:g} |")
    t2 = s1["tier2"]
    L.append(f"\nTier 2, {t2['n_multi']:,} molecules with several adducts: plain mean {t2['plain_mean_multi']:.4f}, start {t2['start_multi']:.4f}, searched "
             f"{t2['searched_multi']:.4f} (searched − plain {fmt_d(t2['searched_minus_plain_multi'])}).\n")
    L.append("| tier-1 subset | n | plain mean | searched weights | searched − plain | start − plain |")
    L.append("|---|---|---|---|---|---|")
    for k in ("multi_adduct", "both_mode", "all"):
        v = s1["tier1"][k]
        L.append(f"| {k} | {v['n']:,} | {v['plain']:.4f} | {v['weighted']:.4f} | {fmt_d(v['weighted_minus_plain'])} | {fmt_d(v['start_minus_plain'])} |")
    L.append("\n### S2: window coverage (the answer's key in the window)\n")
    L.append("| tier, slice | n | 5 ppm | 10 ppm | union of per-spectrum 5 ppm windows | window size mean / median at 5 ppm | at 10 ppm | union |")
    L.append("|---|---|---|---|---|---|---|---|")
    for tier in (1, 2):
        s2 = sec["S2"][f"t{tier}"]
        for name, v in [("all", s2["overall"])] + list(s2["by_slice"].items()):
            if tier == 2 and name != "all":
                continue
            L.append(f"| t{tier} {name} | {v['n']:,} | {v['5ppm']['answer_in_window']:,} | {v['10ppm']['answer_in_window']:,} | {v['union']['answer_in_window']:,} | "
                     f"{v['5ppm']['window_size_mean']:.1f} / {v['5ppm']['window_size_median']:g} | {v['10ppm']['window_size_mean']:.1f} / {v['10ppm']['window_size_median']:g} | "
                     f"{v['union']['window_size_mean']:.1f} / {v['union']['window_size_median']:g} |")
    L.append("\n### S3: formula hedging on the selected rule (mix difference against no hedging, paired)\n")
    L.append("| setting | rule | tier | k 3 | k 5 | k 10 | class2 none / k3 |")
    L.append("|---|---|---|---|---|---|---|")
    for sname, v in sec["S3"].items():
        for tier in ("t2", "t1"):
            m = v[tier]["mix_minus_none"]
            c2 = v[tier]["conditions"]["class2"]
            L.append(f"| {sname} | {v['rule']} ({fmt_params(v['params'])}) | {tier} | {fmt_d(m['k3'])} | {fmt_d(m['k5'])} | {fmt_d(m['k10'])} | {c2['none']:.4f} / {c2['k3']['mrr']:.4f} |")
    L.append("\n### S4: the demotion alone (R0 plus the demotion at R5d's chosen point; paired against R0)\n")
    L.append("| setting | demotion (x, f) | tier | f = 1 reproduces R0 | class2 | class1_k1 | class1_k3 | class1 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for sname, v in sec["S4"].items():
        for tier in ("t2", "t1"):
            p = v[tier]["points"][0]["minus_R0"]
            L.append(f"| {sname} | ({v['chosen_demote'][0]:g}, {v['chosen_demote'][1]:g}) | {tier} | {'yes' if all(v[tier]['f1_reproduces_R0'].values()) else 'no'} | "
                     f"{fmt_d(p['class2'])} | {fmt_d(p['class1_k1'])} | {fmt_d(p['class1_k3'])} | {fmt_d(p['class1'])} |")
    L.append("\n### Seconds per stage\n")
    L.append("| stage | seconds |")
    L.append("|---|---|")
    for tier in (1, 2):
        for k, v in counts[f"t{tier}"]["timing_s"].items():
            L.append(f"| table build t{tier}: {k[:-2]} | {v} |")
    L.append(f"| table build: loading the ranker, embeddings, pool and library | {counts['setup_s']} |")
    L.append(f"| sanity checks (both tiers, with the anchors' code per condition) | {counts['sanity_s']} |")
    for k, v in doc["timing_s"].items():
        L.append(f"| experiments: {k[:-2]} | {v} |")
    return "\n".join(L)


if __name__ == "__main__":
    if "--tables" in sys.argv[1:]:
        print(readme_tables(json.loads(OUT.read_text()), json.loads((RESULTS / "features_counts.json").read_text())))
    else:
        main()
