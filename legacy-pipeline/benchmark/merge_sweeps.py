"""The merge's hyperparameter sweeps (docs/merges/merge_experiments.md, section 4b): the structure's other settings and the
fits' own settings varied one at a time around the ladder's chosen rules, each refit or re-chosen on tier 2 and read on
tier 1, so that the selection of benchmark/merge_experiments.py is read with its sensitivity.

  .venv/bin/python -I benchmark/merge_features.py --variants 3:10 7.5:10 10:10 5:5 5:20   # sweep A's tables, once
  .venv/bin/python -I benchmark/merge_sweeps.py [--only A B ...] [--summarise] [--tables]

Reads results/merge/experiments.json (the selection and the chosen points) and the feature tables; writes the `sweeps`
key of results/merge/experiments.json.

  A tolerances       the ranker's window at 3, 5, 7.5 and 10 ppm; the library's at 5, 10 and 20 ppm (rebuilt tables)
  B combination      the ranker's score over spectra: max, mean, mean of the best k spectra (k 1, 2, 3), trimmed mean
                     (the highest and the lowest spectrum dropped when there are at least three); the library's score:
                     the best cosine, the mean over the spectra with rows, the best times the share of spectra matching
  C wider grids      R1 by 0.025; R2 with k 2 and 50; R3 positions x "after the ranker's top N"; R4 w 0.25..8, k0 0.5..100
  D calibration      R5 cosine bins, fine rank bins, smoothing; R6 features, L2, fixed temperatures, R5's window bins
  E calibration mix  the class-2 weight 0.5, 1, 2, 4, 8 for every ladder rule's fit or grid choice
  F stability        20 bootstrap resamples of tier 2's molecules (refit, re-chosen, read on tier 1); the reversed read
  G finer grids      demotion x 0.2..0.8 by 0.1 and f 0..1 (R5d and S4); hedging k 1, 2, 3, 5, 10, 15 (S3)
  H joint            (an addition) the selected rule with the settings that moved it, together: the library's mean
                     cosine, with S1's adduct weights, with the 10 ppm ranker window

A sweep setting "moves" a rule when its tier-1 score at the setting's mix differs from the base reading by more than
the spread, 0.011 (results/ranker/README.md).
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

from benchmark.merge_experiments import (CONDITIONS, DEMOTE_F, DEMOTE_X, K_GRID, LADDER, MERGE_BUILD, OUT, R1_GRID, SETTINGS, SpectrumScores, Table,  # noqa: E402
                                         evaluate, first_answer, fit_r5, fit_r6, grid, hedged_rank, interval, load_tier, log, margin_edges, mix_values,
                                         mrr_of, paired, positions, rr_from_rank, rule_order)

SPREAD = 0.011
GRID_RULES = ("R1", "R2", "R2m", "R3", "R4")
CHOICE_CONDITIONS = ("class1", "class2")
RATIOS = (0.5, 1.0, 2.0, 4.0, 8.0)
RANKER_PPM = (3.0, 5.0, 7.5, 10.0)
LIBRARY_PPM = (5.0, 10.0, 20.0)
N_BOOT = 20


def mix_weights_for_ratio(ratio: float) -> tuple[float, float]:
    """(w1, w2) of a class-1 and class-2 objective with class 2 weighted `ratio` times class 1 (class 3 is a constant 0)."""
    return 1.0 / (1.0 + ratio), ratio / (1.0 + ratio)


def objective(rr1: np.ndarray, rr2: np.ndarray, w: tuple[float, float], mol_weight=None) -> float:
    v = w[0] * rr1 + w[1] * rr2
    return float(np.average(v, weights=mol_weight)) if mol_weight is not None else float(v.mean())


def setting_weights(sname: str) -> tuple[float, float]:
    from benchmark.run import MIXES
    w1, w2, _ = MIXES[SETTINGS[sname]["mix"]]
    return w1, w2


class Grid:
    """A grid rule's points evaluated once on a tier-2 table set: per point the class-1 and class-2 reciprocal ranks, so
    that any objective (a mix, a ratio, molecule weights) picks a point without re-ranking."""

    def __init__(self, tables2: dict[str, Table], rule: str, points: list[dict]):
        self.rule, self.points = rule, points
        self.rr = [{c: mrr_of(tables2[c], rule_order(tables2[c], rule, **p))["rr"] for c in CHOICE_CONDITIONS} for p in points]

    def choose(self, w: tuple[float, float], mol_weight=None) -> tuple[dict, float]:
        vals = [objective(r["class1"], r["class2"], w, mol_weight) for r in self.rr]
        i = int(np.argmax(vals))
        return self.points[i], vals[i]


def tier1_reading(T1: dict[str, Table], rule: str, kw: dict, w: tuple[float, float]) -> dict:
    ev = {c: mrr_of(T1[c], rule_order(T1[c], rule, **kw)) for c in CONDITIONS}
    rr = {c: ev[c]["rr"] for c in CONDITIONS}
    mix = w[0] * rr["class1"] + w[1] * rr["class2"]
    return {"conditions": {c: round(ev[c]["mrr"], 4) for c in CONDITIONS}, "mix": round(float(mix.mean()), 4), "_mix_rr": mix, "_rr": rr}


def fit_and_choose(name: str, T2: dict[str, Table], ratio: float, w: tuple[float, float], mol_weight=None, grids: dict | None = None,
                   r5_kw: dict | None = None, r6_kw: dict | None = None, demote_points=None) -> tuple[str, dict, dict, float]:
    """(rule_order name, kwargs, the chosen parameters for the record, the tier-2 objective) of a ladder entry fit or
    chosen on tier 2 under class-2 weight `ratio` (the fits) and objective weights `w` (the grid choice)."""
    if name == "R0":
        ev = {c: mrr_of(T2[c], rule_order(T2[c], "R0"))["rr"] for c in CHOICE_CONDITIONS}
        return "R0", {}, {}, objective(ev["class1"], ev["class2"], w, mol_weight)
    if name in GRID_RULES:
        g = (grids or {}).get(name) or Grid(T2, name, grid(name, T2))
        p, v = g.choose(w, mol_weight)
        return name, dict(p), dict(p), v
    if name in ("R5", "R5d"):
        model = fit_r5(T2, ratio, mol_weight=mol_weight, **(r5_kw or {}))
        if name == "R5":
            rr = {c: mrr_of(T2[c], rule_order(T2[c], "R5", model=model))["rr"] for c in CHOICE_CONDITIONS}
            return "R5", {"model": model}, {}, objective(rr["class1"], rr["class2"], w, mol_weight)
        best, bv = None, -np.inf
        for d in demote_points or [(x, f) for x in DEMOTE_X for f in DEMOTE_F]:
            rr = {c: mrr_of(T2[c], rule_order(T2[c], "R5", model=model, demote=d))["rr"] for c in CHOICE_CONDITIONS}
            v = objective(rr["class1"], rr["class2"], w, mol_weight)
            if v > bv + 1e-12:
                best, bv = d, v
        return "R5", {"model": model, "demote": best}, {"demote": list(best)}, bv
    if name == "R6":
        model = fit_r6(T2, ratio, mol_weight=mol_weight, **(r6_kw or {}))
        rr = {c: mrr_of(T2[c], rule_order(T2[c], "R6", model=model))["rr"] for c in CHOICE_CONDITIONS}
        params = {"coef": [round(x, 4) for x in model["coef"]], "intercept": round(model["intercept"], 4)}
        if "temperature" in model:
            params["temperature"] = round(model["temperature"], 5)
        return "R6", {"model": model}, params, objective(rr["class1"], rr["class2"], w, mol_weight)
    raise ValueError(name)


def run_setting(name: str, sname: str, T2, T1, base_mix_rr: np.ndarray, base_value: float, **kw) -> dict:
    """One sweep setting for one rule under one calibration setting: fit or choose on tier 2, read on tier 1, and the
    paired difference against the base reading of the same rule."""
    ratio, w = SETTINGS[sname]["ratio"], setting_weights(sname)
    rule, rkw, params, v2 = fit_and_choose(name, T2, ratio, w, **kw)
    r1 = tier1_reading(T1, rule, rkw, w)
    d = paired(r1["_mix_rr"], base_mix_rr, T1["class2"].molecule_ids)
    return {"params": jsonable(params), "tier2_mix": round(v2, 4), "tier1": r1["conditions"], "tier1_mix": r1["mix"], "tier1_mix_minus_base": d,
            "moves": abs(r1["mix"] - base_value) > SPREAD}


def jsonable(p):
    if isinstance(p, dict):
        return {k: jsonable(v) for k, v in p.items() if k != "model"}
    if isinstance(p, (list, tuple)):
        return [jsonable(v) for v in p]
    if isinstance(p, (np.floating, np.integer)):
        return p.item()
    return p


def summarise(settings: dict[str, dict]) -> dict:
    """The best and worst tier-2 setting, their tier-1 values, and the largest tier-1 move."""
    names = list(settings)
    t2 = [settings[n]["tier2_mix"] for n in names]
    best, worst = names[int(np.argmax(t2))], names[int(np.argmin(t2))]
    moves = [abs(settings[n]["tier1_mix_minus_base"]["difference"]) for n in names]
    return {"best_tier2": best, "best_tier2_value": settings[best]["tier2_mix"], "best_tier2_tier1": settings[best]["tier1_mix"],
            "worst_tier2": worst, "worst_tier2_value": settings[worst]["tier2_mix"], "worst_tier2_tier1": settings[worst]["tier1_mix"],
            "largest_tier1_move": names[int(np.argmax(moves))], "largest_tier1_move_value": round(max(moves), 4),
            "settings_moving_more_than_spread": [n for n in names if settings[n]["moves"]]}


# ------------------------------------------------------------------------------------------------------- table variants

def with_ranker_score(T: dict[str, Table], spec: SpectrumScores, how: str, weights: dict | None = None) -> dict[str, Table]:
    """The tables with the ranker's candidate score recombined over spectra (`how`; "weighted" is S1's weighted mean with
    `weights` per adduct), its rank and margin recomputed."""
    t0 = spec.t
    g, cos = spec.group, spec.cos
    n = len(spec.wrow)
    if how == "weighted":
        score = spec.scores(weights)
    elif how == "mean":
        score = np.bincount(g, weights=cos, minlength=n) / np.bincount(g, minlength=n)
    elif how == "max":
        score = np.full(n, -np.inf); np.maximum.at(score, g, cos)
    elif how.startswith("best"):
        k = int(how[4:])
        o = np.lexsort((-cos, g))
        gs = g[o]
        start = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
        rank_in = np.arange(len(gs)) - np.repeat(start, np.diff(np.r_[start, len(gs)]))
        keep = rank_in < k
        score = np.bincount(gs[keep], weights=cos[o][keep], minlength=n) / np.bincount(gs[keep], minlength=n)
    elif how == "trimmed":
        cnt = np.bincount(g, minlength=n)
        s = np.bincount(g, weights=cos, minlength=n)
        mx = np.full(n, -np.inf); np.maximum.at(mx, g, cos)
        mn = np.full(n, np.inf); np.minimum.at(mn, g, cos)
        score = np.where(cnt >= 3, (s - mx - mn) / np.maximum(cnt - 2, 1), s / cnt)
    else:
        raise ValueError(how)
    # rank within the molecule (ties by window order), margin per molecule
    mol = t0.mol[spec.wrow]
    o = np.lexsort((t0.window_index[spec.wrow], -score, mol))
    ms = mol[o]
    start = np.r_[0, np.flatnonzero(np.diff(ms)) + 1]
    rk = np.empty(n, np.int64)
    rk[o] = np.arange(n) - np.repeat(start, np.diff(np.r_[start, n])) + 1
    top = np.full(t0.n_mol, np.nan); second = np.full(t0.n_mol, np.nan)
    top[mol[rk == 1]] = score[rk == 1]
    second[mol[rk == 2]] = score[rk == 2]
    mol_margin = top - second
    by_row = pd.Series(np.arange(n), index=pd.MultiIndex.from_arrays([mol, t0.window_index[spec.wrow]]))
    out = {}
    for c, t in T.items():
        pos = by_row.reindex(pd.MultiIndex.from_arrays([t.mol, t.window_index])).to_numpy()
        inw = t.in_window
        p = np.where(inw, np.nan_to_num(pos, nan=0), 0).astype(np.int64)
        out[c] = t.copy(r_mean=np.where(inw, score[p], np.nan), r_rank=np.where(inw, rk[p], 0), margin=mol_margin[t.mol], mol_margin=mol_margin)
    return out


def with_library_score(T: dict[str, Table], how: str) -> dict[str, Table]:
    """The tables with the library's candidate score replaced (`how`), lib_rank recomputed (descending, ties by key)."""
    out = {}
    for c, t in T.items():
        if how == "best":
            s = t.cos
        elif how == "mean":
            s = np.where(t.hit, t.sum_cos / np.maximum(t.n_rows, 1), 0.0)
        elif how == "best_x_share":
            s = np.where(t.hit, t.cos * t.n_match / np.maximum(t.n_q, 1), 0.0)
        else:
            raise ValueError(how)
        h = np.flatnonzero(t.hit)
        o = h[np.lexsort((t.key[h], -s[h], t.mol[h]))]
        ms = t.mol[o]
        start = np.r_[0, np.flatnonzero(np.diff(ms)) + 1] if len(ms) else np.zeros(0, int)
        lr = np.zeros(len(t.mol), np.int64)
        lr[o] = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)])) + 1
        out[c] = t.copy(cos=s, lib_rank=lr)
    return out


# ------------------------------------------------------------------------------------------------------------- the sweeps

def sweep_h(doc, T1, T2) -> dict:
    """An addition to the page: the selected rule with the sweep settings that moved it or came close, together, each
    combination re-chosen on tier 2 and read on tier 1 against the base reading: the library's mean cosine (sweep B),
    with S1's adduct weights for the ranker (5 ppm, where the per-spectrum cosines are), and with the 10 ppm ranker
    window (sweep A)."""
    s1, s2 = SpectrumScores(1, T1["class2"]), SpectrumScores(2, T2["class2"])
    w = doc["secondary"]["S1"]["weights"]
    combos = {"library mean": (lambda: (with_library_score(T1, "mean"), with_library_score(T2, "mean"))),
              "library mean + S1 adduct weights": (lambda: (with_library_score(with_ranker_score(T1, s1, "weighted", w), "mean"),
                                                            with_library_score(with_ranker_score(T2, s2, "weighted", w), "mean"))),
              "S1 adduct weights": (lambda: (with_ranker_score(T1, s1, "weighted", w), with_ranker_score(T2, s2, "weighted", w))),
              "library mean + ranker 10 ppm": (lambda: (with_library_score(load_tier(1, MERGE_BUILD / "features_t1_w10_l10.parquet"), "mean"),
                                                        with_library_score(load_tier(2, MERGE_BUILD / "features_t2_w10_l10.parquet"), "mean")))}
    out = {}
    for label, make in combos.items():
        a1, a2 = make()
        res = {"R0_tier1_class2": round(mrr_of(a1["class2"], rule_order(a1["class2"], "R0"))["mrr"], 4)}
        for sname in SETTINGS:
            name = doc["selection"][sname]["selected"]
            res[f"{name}|{sname}"] = run_setting(name, sname, a2, a1, *base_of(doc, T1, name, sname))
        out[label] = res
        log(f"H {label}: " + "; ".join(f"{k} {v['params']} t2 {v['tier2_mix']} t1 {v['tier1_mix']} ({v['tier1_mix_minus_base']['difference']:+.4f})"
                                       for k, v in res.items() if isinstance(v, dict)))
    return out


def targets(doc: dict) -> list[tuple[str, str]]:
    """(rule, setting) pairs the sweeps qualify: the selected rule of each setting and, when different, its best rule."""
    out = []
    for sname in SETTINGS:
        sel = doc["selection"][sname]
        for n in dict.fromkeys([sel["selected"], sel["best_rule"]]):
            out.append((n, sname))
    return out


def base_of(doc, T1, name: str, sname: str) -> tuple[np.ndarray, float]:
    """The base tier-1 per-molecule mix values and score of a rule at its chosen point (recomputed from the tables)."""
    from benchmark.merge_experiments import rule_and_kwargs
    model = doc["fits"][sname].get("R5" if name == "R5d" else name) if name in ("R5", "R5d", "R6") else None
    rule, kw = rule_and_kwargs(name, doc["chosen"][sname][name]["params"], model) if name != "R0" else ("R0", {})
    r = tier1_reading(T1, rule, kw, setting_weights(sname))
    return r["_mix_rr"], r["mix"]


def sweep_a(doc, tg, base) -> dict:
    out = {}
    for label, rppm, lppm in [(f"ranker {r:g} ppm", r, 10.0) for r in RANKER_PPM] + [(f"library {l:g} ppm", 5.0, l) for l in LIBRARY_PPM if l != 10.0]:
        stem = "" if (rppm, lppm) == (5.0, 10.0) else f"_w{rppm:g}_l{lppm:g}"
        T2 = load_tier(2, MERGE_BUILD / f"features_t2{stem}.parquet")
        T1 = load_tier(1, MERGE_BUILD / f"features_t1{stem}.parquet")
        res = {"answer_in_window_t1": int(T1["class2"].mol_aiw.sum()), "answer_in_window_t2": int(T2["class2"].mol_aiw.sum()),
               "R0_tier1": round(mrr_of(T1["class2"], rule_order(T1["class2"], "R0"))["mrr"], 4)}
        for name, sname in tg:
            res[f"{name}|{sname}"] = run_setting(name, sname, T2, T1, *base[(name, sname)])
        out[label] = res
        log(f"A {label}: " + "; ".join(f"{k} t1 {v['tier1_mix']}" for k, v in res.items() if isinstance(v, dict)))
    return out


def sweep_b(doc, tg, base, T1, T2) -> dict:
    out = {}
    s1, s2 = SpectrumScores(1, T1["class2"]), SpectrumScores(2, T2["class2"])
    for how in ("mean", "max", "best1", "best2", "best3", "trimmed"):
        a1, a2 = with_ranker_score(T1, s1, how), with_ranker_score(T2, s2, how)
        res = {"R0_tier1_class2": round(mrr_of(a1["class2"], rule_order(a1["class2"], "R0"))["mrr"], 4),
               "R0_tier2_class2": round(mrr_of(a2["class2"], rule_order(a2["class2"], "R0"))["mrr"], 4)}
        for name, sname in tg:
            res[f"{name}|{sname}"] = run_setting(name, sname, a2, a1, *base[(name, sname)])
        out[f"ranker {how}"] = res
        log(f"B ranker {how}: R0 t1 {res['R0_tier1_class2']}")
    for how in ("best", "mean", "best_x_share"):
        a1, a2 = with_library_score(T1, how), with_library_score(T2, how)
        res = {}
        for name, sname in tg:
            res[f"{name}|{sname}"] = run_setting(name, sname, a2, a1, *base[(name, sname)])
        out[f"library {how}"] = res
        log(f"B library {how} done")
    return out


def wider_grid(rule: str, T2) -> list[dict]:
    if rule == "R1":
        return [{"c": round(0.30 + 0.025 * i, 3)} for i in range(28)]
    if rule == "R2":
        return [{"c": c, "k": k} for c in R1_GRID for k in (1, 2, 3, 5, 10, 25, 50, "window")]
    if rule == "R2m":
        edges = margin_edges(T2)
        return [{"c": c, "k": k, "m": m, "c2": c2} for c in R1_GRID for k in (1, 2, 3, 5, 10, 25, 50, "window") for m in edges for c2 in (0.5, 0.6)]
    if rule == "R3":
        pts = []
        for positions_, after in itertools.product(((1, 2, 4), (1, 2, 3), (1, 3, 6), (1, 5, 10)), (5, 10, 25, None)):
            for v in (False, True):
                for a, b, c in itertools.combinations(sorted(R1_GRID, reverse=True), 3):
                    pts.append({"a": a, "b": b, "c": c, "variant": v, "positions": positions_, "after": after})
        return pts
    if rule == "R4":
        return [{"w": w, "k0": k0} for w in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0) for k0 in (0.5, 1, 2, 5, 10, 20, 60, 100)]
    raise ValueError(rule)


def sweep_c(doc, tg, base, T1, T2) -> dict:
    out = {}
    for rule in GRID_RULES:
        t0 = time.time()
        g = Grid(T2, rule, wider_grid(rule, T2))
        res = {"points": len(g.points)}
        for sname in SETTINGS:
            w = setting_weights(sname)
            p, v = g.choose(w)
            r1 = tier1_reading(T1, rule, dict(p), w)
            bmix, bval = base_of(doc, T1, rule, sname)
            res[sname] = {"params": jsonable(p), "tier2_mix": round(v, 4), "tier1": r1["conditions"], "tier1_mix": r1["mix"],
                          "base_tier1_mix": bval, "tier1_mix_minus_base": paired(r1["_mix_rr"], bmix, T1["class2"].molecule_ids),
                          "moves": abs(r1["mix"] - bval) > SPREAD}
        out[rule] = res
        log(f"C {rule}: {len(g.points)} points ({time.time() - t0:.0f} s): " + "; ".join(f"{s} {res[s]['params']} t1 {res[s]['tier1_mix']}" for s in SETTINGS))
    return out


def sweep_d(doc, tg, base, T1, T2) -> dict:
    variants = {"R5": [("cos bins 0.05", {"cos_width": 0.05}), ("cos bins 0.1 (base)", {}), ("cos bins 0.2", {"cos_width": 0.2}),
                       ("fine rank bins", {"fine": True}), ("smoothing 1", {"alpha": 1.0}), ("smoothing 5", {"alpha": 5.0}), ("smoothing 20", {"alpha": 20.0})],
                "R6": [("cosine only", {"features": ("cos",)}), ("cos + 1/rank", {"features": ("cos", "inv_rank")}),
                       ("cos + ranker score", {"features": ("cos", "score", "in_window")}), ("cos + 1/rank + matching share (base)", {}),
                       ("+ margin", {"features": ("cos", "inv_rank", "match_share", "margin")}),
                       ("+ margin + log window size", {"features": ("cos", "inv_rank", "match_share", "margin", "log_window")}),
                       *[(f"L2 {l}", {"l2": l}) for l in (0.01, 0.1, 1.0)],
                       *[(f"temperature {tv}", {"temperature": tv}) for tv in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)],
                       ("R5 rank bins for the window", {"window_model": "r5"})]}
    out = {}
    names = {n for n, _ in tg}
    for rule in ("R5", "R6") + (("R5d",) if "R5d" in names else ()):
        for sname in SETTINGS:
            bmix, bval = base_of(doc, T1, rule, sname)
            res = {}
            for label, kw in variants["R5" if rule == "R5d" else rule]:
                key = "r5_kw" if rule in ("R5", "R5d") else "r6_kw"
                res[label] = run_setting(rule, sname, T2, T1, bmix, bval, **{key: kw})
            out[f"{rule}|{sname}"] = {"settings": res, "summary": summarise(res)}
            log(f"D {rule} {sname}: " + "; ".join(f"{k} {v['tier1_mix']}" for k, v in res.items()))
    return out


def sweep_e(doc, T1, T2, grids) -> dict:
    """Every ladder rule's choice or fit at class-2 weights 0.5 to 8, read on tier 1 (class 1, class 2 and both mixes)."""
    from benchmark.run import MIXES
    out = {}
    for name in ("R0",) + LADDER:
        res = {}
        for ratio in RATIOS:
            w = mix_weights_for_ratio(ratio)
            rule, kw, params, v2 = fit_and_choose(name, T2, ratio, w, grids=grids)
            ev = {c: mrr_of(T1[c], rule_order(T1[c], rule, **kw)) for c in CONDITIONS}
            rr = {c: ev[c]["rr"] for c in ("class1", "class2")}
            res[f"{ratio:g}"] = {"params": jsonable(params), "tier2_objective": round(v2, 4), "tier1": {c: round(ev[c]["mrr"], 4) for c in CONDITIONS},
                                 "tier1_mixes": {s: round(float(mix_values(rr, SETTINGS[s]["mix"]).mean()), 4) for s in SETTINGS}}
        out[name] = res
        log(f"E {name}: " + "; ".join(f"{r} c1 {v['tier1']['class1']} c2 {v['tier1']['class2']}" for r, v in res.items()))
    return out


def sweep_f(doc, T1, T2, grids) -> dict:
    """20 bootstrap resamples of tier 2's molecules: every ladder rule refit or re-chosen per resample and read on tier 1;
    the spread of the tier-1 mix and how often each point is chosen. Then the reversed read: fit and choose on tier 1,
    read on tier 2, and the rules' order on each tier."""
    rng = np.random.default_rng(0)
    n2 = T2["class2"].n_mol
    weights = [np.bincount(rng.integers(0, n2, n2), minlength=n2).astype(float) for _ in range(N_BOOT)]
    out = {"resamples": N_BOOT, "seed": 0, "rules": {}}
    for name in LADDER:
        res = {}
        for sname in SETTINGS:
            ratio, w = SETTINGS[sname]["ratio"], setting_weights(sname)
            vals, picks = [], []
            for mw in weights:
                rule, kw, params, _ = fit_and_choose(name, T2, ratio, w, mol_weight=mw, grids=grids)
                vals.append(tier1_reading(T1, rule, kw, w)["mix"])
                picks.append(json.dumps(jsonable(params) if name not in ("R6",) else {}, sort_keys=True))
            counts = pd.Series(picks).value_counts()
            res[sname] = {"tier1_mix_mean": round(float(np.mean(vals)), 4), "tier1_mix_sd": round(float(np.std(vals, ddof=1)), 4),
                          "tier1_mix_min": round(float(np.min(vals)), 4), "tier1_mix_max": round(float(np.max(vals)), 4),
                          "base_tier1_mix": doc["tier1"][sname][name]["mixes"][SETTINGS[sname]["mix"]]["value"],
                          "chosen_points": {k: int(v) for k, v in counts.items()} if name != "R6" else None}
        out["rules"][name] = res
        log(f"F {name}: " + "; ".join(f"{s} sd {v['tier1_mix_sd']} [{v['tier1_mix_min']}, {v['tier1_mix_max']}]" for s, v in res.items()))
    # the reversed read
    rev_grids = {r: Grid(T1, r, grid(r, T1)) for r in GRID_RULES}
    rev = {}
    for sname in SETTINGS:
        ratio, w = SETTINGS[sname]["ratio"], setting_weights(sname)
        rows = {}
        for name in ("R0",) + LADDER:
            rule, kw, params, v1 = fit_and_choose(name, T1, ratio, w, grids=rev_grids)
            rows[name] = {"params": jsonable(params), "tier1_fit_value": round(v1, 4), "tier2_read": tier1_reading(T2, rule, kw, w)["mix"]}
        forward = {n: doc["tier1"][sname][n]["mixes"][SETTINGS[sname]["mix"]]["value"] for n in ("R0",) + LADDER}
        rev[sname] = {"rules": rows, "order_reversed_read": sorted(rows, key=lambda n: -rows[n]["tier2_read"]),
                      "order_forward_read": sorted(forward, key=lambda n: -forward[n])}
        log(f"F reversed {sname}: tier-2 order {rev[sname]['order_reversed_read']}; forward tier-1 order {rev[sname]['order_forward_read']}")
    out["reversed"] = rev
    return out


def sweep_g(doc, tg, T1, T2) -> dict:
    """The finer demotion grid on R5d (chosen on tier 2, read on tier 1) and on S4 (both tiers against R0), and the finer
    hedging grid on the selected rules."""
    from benchmark.merge_experiments import chosen_list
    xs, fs = tuple(round(0.2 + 0.1 * i, 1) for i in range(7)), (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
    out = {"demotion_x": list(xs), "demotion_f": list(fs), "R5d": {}, "S4": {}, "S3": {}}
    for sname in SETTINGS:
        bmix, bval = base_of(doc, T1, "R5d", sname)
        out["R5d"][sname] = run_setting("R5d", sname, T2, T1, bmix, bval, demote_points=[(x, f) for x in xs for f in fs])
        model = doc["fits"][sname]["R5_nomargin"]  # as S4: a window probability that falls with the rank, so f = 1 is R0
        s4 = {}
        for tier, T in ((2, T2), (1, T1)):
            r0 = {c: mrr_of(T[c], rule_order(T[c], "R0"))["rr"] for c in ("class2", "class1_k1", "class1_k3")}
            pts = []
            for x in xs:
                for f in fs:
                    ev = {c: mrr_of(T[c], rule_order(T[c], "S4", model=model, demote=(x, f)))["rr"] for c in r0}
                    pts.append({"demote": [x, f], **{c: round(float(ev[c].mean() - r0[c].mean()), 4) for c in r0}})
            s4[f"t{tier}"] = pts
        best2 = max(s4["t2"], key=lambda p: p["class2"])
        out["S4"][sname] = {"points": s4, "best_tier2_class2_gain": best2}
        log(f"G {sname}: R5d finer {out['R5d'][sname]['params']} t1 {out['R5d'][sname]['tier1_mix']}; S4 best tier-2 class-2 gain {best2}")
    for name, sname in tg:
        rule, kw = chosen_list(None, doc, sname, name, 1)
        res = {}
        w = setting_weights(sname)
        for tier, T in ((2, T2), (1, T1)):
            base_rr = {c: rr_from_rank(first_answer(T[c], positions(T[c], rule_order(T[c], rule, **kw)))) for c in CHOICE_CONDITIONS}
            row = {}
            for k in (1, 2, 3, 5, 10, 15):
                rr = {c: rr_from_rank(hedged_rank(T[c], rule_order(T[c], rule, **kw), k)) for c in CHOICE_CONDITIONS}
                row[f"k{k}"] = {c: round(float(rr[c].mean()), 4) for c in CHOICE_CONDITIONS}
                row[f"k{k}"]["mix_minus_none"] = paired(w[0] * rr["class1"] + w[1] * rr["class2"], w[0] * base_rr["class1"] + w[1] * base_rr["class2"],
                                                        T["class2"].molecule_ids)
            row["none"] = {c: round(float(base_rr[c].mean()), 4) for c in CHOICE_CONDITIONS}
            res[f"t{tier}"] = row
        out["S3"][f"{name}|{sname}"] = res
        log(f"G hedging {name} {sname}: t1 " + "; ".join(f"{k} {v['mix_minus_none']['difference']:+.4f}" for k, v in res["t1"].items() if k != "none"))
    return out


def sensitivity_table(sweeps: dict, tg, doc: dict) -> list[dict]:
    """One row per sweep setting and target (rule|setting): the tier-1 score at the setting's mix, its move against the
    base reading, and whether the move exceeds the spread (0.011)."""
    rows = []

    def add(sweep, setting, target, v):
        rows.append({"sweep": sweep, "setting": setting, "target": target, "tier2_mix": v.get("tier2_mix"), "tier1_mix": v["tier1_mix"],
                     "move": v["tier1_mix_minus_base"]["difference"], "move_ci95": v["tier1_mix_minus_base"]["ci95"], "moves": v["moves"]})
    for sweep in ("A", "B", "H"):
        for label, res in sweeps.get(sweep, {}).items():
            for key, v in res.items():
                if isinstance(v, dict) and "tier1_mix" in v:
                    add(sweep, label, key, v)
    for rule, res in sweeps["C"].items():
        for sname in SETTINGS:
            add("C", f"{rule} wider grid", f"{rule}|{sname}", res[sname])
    for target, res in sweeps["D"].items():
        for label, v in res["settings"].items():
            add("D", label, target, v)
    targets_ = [f"{n}|{s}" for n, s in tg]
    for name, res in sweeps["E"].items():
        for sname in SETTINGS:
            if f"{name}|{sname}" not in targets_:
                continue
            base = doc["tier1"][sname][name]["mixes"][SETTINGS[sname]["mix"]]["value"]
            for ratio, v in res.items():
                val = v["tier1_mixes"][sname]
                rows.append({"sweep": "E", "setting": f"class-2 weight {ratio}", "target": f"{name}|{sname}", "tier2_mix": None, "tier1_mix": val,
                             "move": round(val - base, 4), "move_ci95": None, "moves": abs(val - base) > SPREAD})
    for name, res in sweeps["F"]["rules"].items():
        for sname, v in res.items():
            if f"{name}|{sname}" not in targets_:
                continue
            far = max(abs(v["tier1_mix_min"] - v["base_tier1_mix"]), abs(v["tier1_mix_max"] - v["base_tier1_mix"]))
            rows.append({"sweep": "F", "setting": f"{sweeps['F']['resamples']} bootstrap refits on tier 2", "target": f"{name}|{sname}", "tier2_mix": None,
                         "tier1_mix": v["tier1_mix_mean"], "tier1_sd": v["tier1_mix_sd"], "move": round(far, 4), "move_ci95": [v["tier1_mix_min"], v["tier1_mix_max"]],
                         "moves": far > SPREAD})
    for sname in SETTINGS:
        add("G", "R5d finer demotion grid", f"R5d|{sname}", sweeps["G"]["R5d"][sname])
    return rows


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="+", default=list("ABCDEFGH"), help="run these sweeps; the others are kept from experiments.json")
    ap.add_argument("--tables", action="store_true", help="print the README's Sensitivity tables from experiments.json")
    ap.add_argument("--summarise", action="store_true", help="recompute the sensitivity rows from the stored sweeps")
    args = ap.parse_args()
    doc = json.loads(OUT.read_text())
    if args.tables:
        print(readme_tables(doc))
        return
    if args.summarise:
        doc["sweeps"]["sensitivity"] = sensitivity_table(doc["sweeps"], [tuple(t.split("|")) for t in doc["sweeps"]["targets"]], doc)
        OUT.write_text(json.dumps(doc, indent=1, default=float) + "\n")
        return
    t_start = time.time()
    T1, T2 = load_tier(1), load_tier(2)
    tg = targets(doc)
    log(f"targets: {tg}")
    base = {(n, s): base_of(doc, T1, n, s) for n, s in tg}
    for (n, s), (_, v) in base.items():
        ref = doc["tier1"][s][n]["mixes"][SETTINGS[s]["mix"]]["value"]
        if abs(v - ref) > 1e-4:
            raise ValueError(f"{n} {s}: base reading {v} differs from the recorded {ref}")
    sweeps = dict(doc.get("sweeps", {}))
    timing = dict(sweeps.get("timing_s", {}))
    sweeps.update({"targets": [f"{n}|{s}" for n, s in tg], "spread": SPREAD})
    grids = None
    if {"E", "F"} & set(args.only):
        t0 = time.time()
        grids = {r: Grid(T2, r, grid(r, T2)) for r in GRID_RULES}
        timing["base_grids_s"] = round(time.time() - t0, 1)
    runs = {"A": lambda: sweep_a(doc, tg, base), "B": lambda: sweep_b(doc, tg, base, T1, T2), "C": lambda: sweep_c(doc, tg, base, T1, T2),
            "D": lambda: sweep_d(doc, tg, base, T1, T2), "E": lambda: sweep_e(doc, T1, T2, grids), "F": lambda: sweep_f(doc, T1, T2, grids),
            "G": lambda: sweep_g(doc, tg, T1, T2), "H": lambda: sweep_h(doc, T1, T2)}
    for key in args.only:
        t0 = time.time()
        sweeps[key] = runs[key]()
        timing[f"{key}_s"] = round(time.time() - t0, 1)
        log(f"sweep {key} done ({timing[f'{key}_s']} s)")
        doc["sweeps"] = {**sweeps, "timing_s": timing}
        OUT.write_text(json.dumps(doc, indent=1, default=float) + "\n")
    if all(k in sweeps for k in "ABCDEFG"):
        sweeps["sensitivity"] = sensitivity_table(sweeps, tg, doc)
    timing["last_run_total_s"] = round(time.time() - t_start, 1)
    doc["sweeps"] = {**sweeps, "timing_s": timing}
    OUT.write_text(json.dumps(doc, indent=1, default=float) + "\n")
    log(f"sweeps written to {OUT} ({timing['last_run_total_s']} s)")


def fmt_move(v: dict) -> str:
    d = v["tier1_mix_minus_base"]
    return f"{v['tier1_mix']:.4f} ({d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]){' **moves**' if v['moves'] else ''}"


def fmt_p(p) -> str:
    if not p:
        return "fitted"
    out = []
    for k, v in p.items():
        if k in ("coef",):
            out.append("coef (" + ", ".join(f"{x:.2f}" for x in v) + ")")
        elif k == "m":
            out.append(f"m {v:.4f}")
        elif isinstance(v, list):
            out.append(f"{k} ({', '.join(str(x) for x in v)})")
        elif isinstance(v, float):
            out.append(f"{k} {v:g}")
        else:
            out.append(f"{k} {v}")
    return ", ".join(out)


def readme_tables(doc: dict) -> str:
    """The README's Sensitivity tables, from experiments.json only."""
    sw = doc["sweeps"]
    tg = sw["targets"]
    L = []
    L.append("### The summary: what moves the selected rule\n")
    sel = {s: doc["selection"][s]["selected"] for s in SETTINGS}
    cols = [f"{sel[s]}|{s}" for s in SETTINGS]
    L.append("Tier-1 score at the setting's mix after the sweep setting is refit or re-chosen on tier 2, its paired move against the base reading, "
             f"and **moves** where the move exceeds the spread ({sw['spread']}). Base: " + "; ".join(
                 f"{c} {doc['tier1'][c.split('|')[1]][c.split('|')[0]]['mixes'][SETTINGS[c.split('|')[1]]['mix']]['value']:.4f}" for c in cols) + ".\n")
    L.append("| sweep | setting | " + " | ".join(cols) + " |")
    L.append("|---|---|" + "---|" * len(cols))
    rows = {}
    for r in sw["sensitivity"]:
        if r["target"] in cols:
            rows.setdefault((r["sweep"], r["setting"]), {})[r["target"]] = r
    for (sweep, setting), cells in rows.items():
        out = []
        for c in cols:
            r = cells.get(c)
            if r is None:
                out.append("-")
            elif r["move_ci95"] is None:
                out.append(f"{r['tier1_mix']:.4f} ({r['move']:+.4f}){' **moves**' if r['moves'] else ''}")
            elif sweep == "F":
                out.append(f"mean {r['tier1_mix']:.4f}, sd {r['tier1_sd']:.4f}, range [{r['move_ci95'][0]:.4f}, {r['move_ci95'][1]:.4f}] (largest move {r['move']:.4f})"
                           + (" **moves**" if r["moves"] else ""))
            else:
                out.append(f"{r['tier1_mix']:.4f} ({r['move']:+.4f} [{r['move_ci95'][0]:+.4f}, {r['move_ci95'][1]:+.4f}]){' **moves**' if r['moves'] else ''}")
        L.append(f"| {sweep} | {setting} | " + " | ".join(out) + " |")
    others = [t for t in tg if t not in cols]
    if others:
        n_other = sum(r["target"] not in cols for r in sw["sensitivity"])
        L.append(f"\nThe best rules of the ladder ({'; '.join(others)}) and the fitted rules of sweeps D and G: the rows that move (of {n_other}; every row is "
                 "in `experiments.json`, `sweeps.sensitivity`, and in the per-sweep tables below):\n")
        L.append("| sweep | setting | target | tier-2 mix | tier-1 mix (move [interval]) |")
        L.append("|---|---|---|---|---|")
        for r in sw["sensitivity"]:
            if r["target"] in cols or not r["moves"]:
                continue
            if r["sweep"] == "F":
                mv = f"mean {r['tier1_mix']:.4f}, sd {r['tier1_sd']:.4f}, range [{r['move_ci95'][0]:.4f}, {r['move_ci95'][1]:.4f}] (largest move {r['move']:.4f})"
            elif r["move_ci95"] is not None:
                mv = f"{r['tier1_mix']:.4f} ({r['move']:+.4f} [{r['move_ci95'][0]:+.4f}, {r['move_ci95'][1]:+.4f}])"
            else:
                mv = f"{r['tier1_mix']:.4f} ({r['move']:+.4f})"
            L.append(f"| {r['sweep']} | {r['setting']} | {r['target']} | {r['tier2_mix'] if r['tier2_mix'] is not None else '-'} | {mv}{' **moves**' if r['moves'] else ''} |")
    # per sweep: best and worst tier-2 setting and their tier-1 values
    L.append("\n### Per sweep: the best and the worst tier-2 setting, and the tier-1 value at each\n")
    L.append("| sweep | target | best tier-2 setting (tier-2 / tier-1) | worst tier-2 setting (tier-2 / tier-1) | base tier-1 |")
    L.append("|---|---|---|---|---|")
    for sweep in ("A", "B"):
        for t in tg:
            vals = {lab: res[t] for lab, res in sw[sweep].items() if t in res}
            b = max(vals, key=lambda k: vals[k]["tier2_mix"]); w = min(vals, key=lambda k: vals[k]["tier2_mix"])
            base = doc["tier1"][t.split("|")[1]][t.split("|")[0]]["mixes"][SETTINGS[t.split("|")[1]]["mix"]]["value"]
            L.append(f"| {sweep} | {t} | {b} ({vals[b]['tier2_mix']:.4f} / {vals[b]['tier1_mix']:.4f}) | {w} ({vals[w]['tier2_mix']:.4f} / {vals[w]['tier1_mix']:.4f}) | {base:.4f} |")
    for t, res in sw["D"].items():
        sm = res["summary"]
        base = doc["tier1"][t.split("|")[1]][t.split("|")[0]]["mixes"][SETTINGS[t.split("|")[1]]["mix"]]["value"]
        L.append(f"| D | {t} | {sm['best_tier2']} ({sm['best_tier2_value']:.4f} / {sm['best_tier2_tier1']:.4f}) | {sm['worst_tier2']} ({sm['worst_tier2_value']:.4f} / "
                 f"{sm['worst_tier2_tier1']:.4f}) | {base:.4f} |")
    # A
    L.append("\n### A: tolerances\n")
    L.append("| setting | answer in window t1 / t2 | R0 tier-1 class 2 | " + " | ".join(f"{t}: tier-2 / tier-1 (move)" for t in tg) + " |")
    L.append("|---|---|---|" + "---|" * len(tg))
    for lab, res in sw["A"].items():
        L.append(f"| {lab} | {res['answer_in_window_t1']:,} / {res['answer_in_window_t2']:,} | {res['R0_tier1']:.4f} | "
                 + " | ".join(f"{res[t]['tier2_mix']:.4f} / {res[t]['tier1_mix']:.4f} ({res[t]['tier1_mix_minus_base']['difference']:+.4f})" for t in tg) + " |")
    L.append("\nThe points chosen on tier 2 at each tolerance:\n")
    L.append("| setting | " + " | ".join(tg) + " |")
    L.append("|---|" + "---|" * len(tg))
    for lab, res in sw["A"].items():
        L.append(f"| {lab} | " + " | ".join(fmt_p(res[t]["params"]) if res[t]["params"] or not t.startswith("R5") else "fitted" for t in tg) + " |")
    # B
    L.append("\n### B: the combination over spectra\n")
    L.append("| setting | R0 class 2 t1 / t2 | " + " | ".join(f"{t}: tier-2 / tier-1 (move)" for t in tg) + " |")
    L.append("|---|---|" + "---|" * len(tg))
    for lab, res in sw["B"].items():
        r0 = f"{res['R0_tier1_class2']:.4f} / {res['R0_tier2_class2']:.4f}" if "R0_tier1_class2" in res else "-"
        L.append(f"| {lab} | {r0} | " + " | ".join(f"{res[t]['tier2_mix']:.4f} / {res[t]['tier1_mix']:.4f} ({res[t]['tier1_mix_minus_base']['difference']:+.4f})" for t in tg) + " |")
    # C
    L.append("\n### C: wider rule grids\n")
    L.append("| rule | points | setting | chosen point | tier-2 mix | tier-1 mix | base tier-1 | move |")
    L.append("|---|---|---|---|---|---|---|---|")
    for rule, res in sw["C"].items():
        for sname in SETTINGS:
            v = res[sname]
            d = v["tier1_mix_minus_base"]
            L.append(f"| {rule} | {res['points']} | {sname} | {fmt_p(v['params'])} | {v['tier2_mix']:.4f} | {v['tier1_mix']:.4f} | {v['base_tier1_mix']:.4f} | "
                     f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]{' **moves**' if v['moves'] else ''} |")
    # D
    L.append("\n### D: calibration settings (tier-2 mix / tier-1 mix, move against the base fit)\n")
    targets_d = list(sw["D"])
    labels = list(dict.fromkeys(l for t in targets_d for l in sw["D"][t]["settings"]))
    L.append("| setting | " + " | ".join(targets_d) + " |")
    L.append("|---|" + "---|" * len(targets_d))
    for lab in labels:
        cells = []
        for t in targets_d:
            v = sw["D"][t]["settings"].get(lab)
            cells.append("-" if v is None else f"{v['tier2_mix']:.4f} / {v['tier1_mix']:.4f} ({v['tier1_mix_minus_base']['difference']:+.4f}){' **moves**' if v['moves'] else ''}")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    # E
    L.append("\n### E: the calibration mix (class-2 weight against class 1 in the fit and the grid choice; read on tier 1)\n")
    ratios = list(next(iter(sw["E"].values())))
    L.append("| rule | " + " | ".join(f"weight {r}: point; class1 / class2" for r in ratios) + " |")
    L.append("|---|" + "---|" * len(ratios))
    for rule, res in sw["E"].items():
        L.append(f"| {rule} | " + " | ".join(f"{fmt_p(res[r]['params']) if rule not in ('R0', 'R5', 'R6') else '-'}; {res[r]['tier1']['class1']:.3f} / {res[r]['tier1']['class2']:.3f}"
                                            for r in ratios) + " |")
    L.append("\nThe same points' tier-1 mixes (20/40/40 / even):\n")
    L.append("| rule | " + " | ".join(f"weight {r}" for r in ratios) + " |")
    L.append("|---|" + "---|" * len(ratios))
    for rule, res in sw["E"].items():
        L.append(f"| {rule} | " + " | ".join(f"{res[r]['tier1_mixes']['20/40/40']:.4f} / {res[r]['tier1_mixes']['even']:.4f}" for r in ratios) + " |")
    # F
    f = sw["F"]
    L.append(f"\n### F: fit stability ({f['resamples']} bootstrap resamples of tier 2's molecules, seed {f['seed']})\n")
    L.append("| rule | setting | base tier-1 mix | resampled mean | sd | min | max | points chosen (count) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for rule, res in f["rules"].items():
        for sname, v in res.items():
            pts = "; ".join(f"{k} ×{n}" for k, n in v["chosen_points"].items()) if v["chosen_points"] else "fitted"
            L.append(f"| {rule} | {sname} | {v['base_tier1_mix']:.4f} | {v['tier1_mix_mean']:.4f} | {v['tier1_mix_sd']:.4f} | {v['tier1_mix_min']:.4f} | {v['tier1_mix_max']:.4f} | {pts} |")
    L.append("\nThe reversed read (chosen or fit on tier 1, read on tier 2):\n")
    L.append("| setting | rule | point chosen on tier 1 | tier-1 value (in-sample) | tier-2 read |")
    L.append("|---|---|---|---|---|")
    for sname, v in f["reversed"].items():
        for rule, r in v["rules"].items():
            L.append(f"| {sname} | {rule} | {fmt_p(r['params']) if rule not in ('R0',) else '-'} | {r['tier1_fit_value']:.4f} | {r['tier2_read']:.4f} |")
    for sname, v in f["reversed"].items():
        L.append(f"\n{sname}: the rules by their tier-2 read after a tier-1 fit: {', '.join(v['order_reversed_read'])}; by their tier-1 read after the tier-2 fit: "
                 f"{', '.join(v['order_forward_read'])}.")
    # G
    g = sw["G"]
    L.append("\n### G: finer demotion and hedging grids\n")
    L.append("| setting | R5d chosen on the finer grid | tier-2 mix | tier-1 mix (move) | S4: best tier-2 class-2 gain (x, f) | its class2 / class1_k1 / class1_k3 change, tier 2 |")
    L.append("|---|---|---|---|---|---|")
    for sname in SETTINGS:
        v, s4 = g["R5d"][sname], g["S4"][sname]["best_tier2_class2_gain"]
        L.append(f"| {sname} | {fmt_p(v['params'])} | {v['tier2_mix']:.4f} | {fmt_move(v)} | ({s4['demote'][0]}, {s4['demote'][1]}) | "
                 f"{s4['class2']:+.4f} / {s4['class1_k1']:+.4f} / {s4['class1_k3']:+.4f} |")
    L.append("\nHedging, finer k (tier-1 mix against no hedging, paired):\n")
    ks = [k for k in next(iter(g["S3"].values()))["t1"] if k != "none"]
    L.append("| target | " + " | ".join(ks) + " |")
    L.append("|---|" + "---|" * len(ks))
    for t, v in g["S3"].items():
        L.append(f"| {t} | " + " | ".join(f"{v['t1'][k]['mix_minus_none']['difference']:+.4f} [{v['t1'][k]['mix_minus_none']['ci95'][0]:+.4f}, {v['t1'][k]['mix_minus_none']['ci95'][1]:+.4f}]"
                                         for k in ks) + " |")
    if "H" in sw:
        L.append("\n### H (an addition): the selected rule with the settings that moved it, together\n")
        hk = [k for k in next(iter(sw["H"].values())) if "|" in k]
        L.append("| combination | R0 tier-1 class 2 | " + " | ".join(f"{t}: point; tier-2 / tier-1 (move [interval])" for t in hk) + " |")
        L.append("|---|---|" + "---|" * len(hk))
        for lab, res in sw["H"].items():
            L.append(f"| {lab} | {res['R0_tier1_class2']:.4f} | " + " | ".join(
                f"{fmt_p(res[t]['params'])}; {res[t]['tier2_mix']:.4f} / {fmt_move(res[t])}" for t in hk) + " |")
    L.append("\n### Seconds per sweep\n")
    L.append("| sweep | seconds |")
    L.append("|---|---|")
    for k, v in sw["timing_s"].items():
        if k != "last_run_total_s":
            L.append(f"| {k[:-2].replace('_', ' ')} | {v} |")
    counts_path = OUT.parent / "features_counts.json"
    if counts_path.exists():
        for name, v in json.loads(counts_path.read_text()).get("sweep_a_variants", {}).items():
            L.append(f"| A: building the {name} tables (tier 1 / tier 2) | {v['t1']['timing_s']['tier_total_s']} / {v['t2']['timing_s']['tier_total_s']} |")
    import re
    return re.sub(r"(R\d\w*)\|(?=\S)", r"\1, ", "\n".join(L))  # "R1|even" -> "R1, even": a bare "|" would split a table cell


if __name__ == "__main__":
    main()
