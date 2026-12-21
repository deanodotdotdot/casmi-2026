"""The follow-up of the MIST term (17 November 2026, the manager's questions): why a term that alone places the answer as
well as the ranker's cosine, inside the answer's formula, on the development molecules MIST never saw, does not add to
the default score there. Reads the harness's development population (mist_term.py); fits nothing that is shipped.

  1. alone and in pairs: on the same MIST-unseen molecules and the same candidates (the shortlisted candidates of the
     answer's formula), the answer's place by each term alone, by sums of terms standardised within the set, and by the
     default score with and without MIST's term
  2. dose-response: the default score plus w times the term at fixed w, no fitting, on the MIST-unseen molecules
  3. why the fitted weight is negative: the comparison sets, the centring, the offset, the offset's scale, the sample

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/mist_term_followup.py

Writes pipeline/results/isomer_rank/mist_term_followup.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from pipeline.results.isomer_rank.scripts import mist_term as T  # noqa: E402

OUT = ROOT / "pipeline" / "results" / "isomer_rank" / "mist_term_followup.json"
V, VS = "tani19|score|raw", "tani19|score|std"
W_RAW = (0.5, 1.0, 2.0, 3.0, 5.0, 7.5708)
RATIO = 0.910 / 7.571  # the all-fit w of the standardised variant over the raw one (mist_term.json): the grid scaled
SEED = 0


def place(v: np.ndarray, a: int) -> float:
    v = np.nan_to_num(v, nan=-np.inf)
    return 1.0 + float((v > v[a]).sum()) + 0.5 * float((v == v[a]).sum() - 1)


def z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    ok = np.isfinite(v)
    out = np.zeros_like(v)
    if ok.sum() >= 2 and v[ok].std() > 1e-12:
        out[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
        out[~ok] = (v[ok].min() - v[ok].mean()) / v[ok].std()  # a candidate without the term: as the set's lowest
    return out


def boot(x: np.ndarray, n: int = 4000) -> list:
    if len(x) == 0:
        return [None, None]
    idx = np.random.default_rng(SEED).integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return [round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def fit(sets: list, cols, offset, free_scale: bool = False, l2: float = T.L2) -> dict:
    """fit.py's conditional log likelihood over the sets: each set a dict of arrays; `cols` names the columns of X,
    `offset` a function of the set; with `free_scale` the offset is a column of X too (its multiplier fitted)."""
    Xs, offs, ans, lens = [], [], [], []
    for s in sets:
        X = np.stack([s[c] for c in cols], 1)
        off = offset(s)
        if free_scale:
            X = np.column_stack([off, X])
            off = np.zeros_like(off)
        Xs.append(np.nan_to_num(X)), offs.append(np.nan_to_num(off)), ans.append(s["a"]), lens.append(len(off))
    X, off = np.concatenate(Xs), np.concatenate(offs)
    lens = np.array(lens)
    seg = np.r_[0, np.cumsum(lens)[:-1]]
    ai = seg + np.array(ans)
    wt = np.full(len(seg), 1.0 / len(seg))
    row_w = np.repeat(wt, lens)
    target = (X[ai] * wt[:, None]).sum(0)

    def loss(w):
        zz = X @ w + off
        top = np.maximum.reduceat(zz, seg)
        e = np.exp(zz - np.repeat(top, lens))
        total = np.add.reduceat(e, seg)
        ll = (wt * (zz[ai] - top - np.log(total))).sum()
        grad = target - X.T @ (row_w * e / np.repeat(total, lens))
        return -ll + l2 * (w @ w), -grad + 2 * l2 * w

    x0 = np.zeros(X.shape[1])
    if free_scale:
        x0[0] = 1.0
    r = minimize(loss, x0, jac=True, method="L-BFGS-B")
    names = (["scale"] if free_scale else []) + list(cols)
    return {**{n: round(float(x), 4) for n, x in zip(names, r.x)}, "sets": int(len(seg)), "mean_log_probability": round(-float(loss(r.x)[0]), 4)}


def main() -> None:
    t0 = time.time()
    data, _ = T.dev_population()
    rec = {"variant": V, "population": {}}
    unseen = [(ds, m) for ds, (d, mols) in data.items() for m in mols if not d.at[m.id, "mist_seen"]]
    dmap = {ds: d for ds, (d, _) in data.items()}
    pos = [(ds, m) for ds, m in unseen if dmap[ds].at[m.id, "positive_capable"]]
    has = [(ds, m) for ds, m in unseen if isinstance(m, T.Molecule) and m.has_term]
    rec["population"] = {"MIST never saw": len(unseen), "with a positive spectrum": len(pos), "with the term (a prediction under a shortlisted formula)": len(has)}

    # ---- 1. the same molecules, the same candidates: the shortlisted candidates of the answer's formula
    rows, sets_formula, sets_cmp = [], [], []
    for ds, m in has:
        a = np.flatnonzero(m.acc & m.short)
        if len(a) != 1:
            continue
        a = int(a[0])
        s = np.flatnonzero(m.short & (m.fk == m.fk[a]))
        if len(s) < 2:
            continue
        ai = int(np.flatnonzero(s == a)[0])
        mist = m.term(V)[s]
        terms = {"MIST": mist, "ranker cosine": m.raw["raw_cosine"][s], "GLACIER cosine": m.raw["raw_glacier"][s],
                 "analogue": m.raw["raw_ana"][s], "fragment": m.raw["raw_frag"][s], "default score": m.score[s],
                 "ranker set's score (prior, formula, ranker)": (m.score - np.nan_to_num(m.raw["simulated"]) - np.nan_to_num(m.raw["fragment"])
                                                                  - np.nan_to_num(m.raw["analogue"]))[s],
                 "prior": m.raw["prior"][s]}
        Z = {k: z(v) for k, v in terms.items()}
        combos = {"ranker + MIST": Z["ranker cosine"] + Z["MIST"], "ranker + GLACIER": Z["ranker cosine"] + Z["GLACIER cosine"],
                  "GLACIER + MIST": Z["GLACIER cosine"] + Z["MIST"], "ranker + GLACIER + MIST": Z["ranker cosine"] + Z["GLACIER cosine"] + Z["MIST"],
                  "ranker + GLACIER + analogue": Z["ranker cosine"] + Z["GLACIER cosine"] + Z["analogue"],
                  "ranker + GLACIER + analogue + MIST": Z["ranker cosine"] + Z["GLACIER cosine"] + Z["analogue"] + Z["MIST"],
                  "default score (z) + MIST (z)": Z["default score"] + Z["MIST"]}
        row = {"dataset": ds, "molecule_id": m.id, "n": len(s), **{k: place(v, ai) for k, v in terms.items()}, **{k: place(v, ai) for k, v in combos.items()}}
        for k in ("ranker cosine", "GLACIER cosine", "analogue", "fragment", "default score", "prior"):
            x, y = mist, terms[k]
            ok = np.isfinite(y)
            row["rho " + k] = spearmanr(x[ok], y[ok]).statistic if ok.sum() >= 3 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0 else np.nan
        rows.append(row)
        sets_formula.append(s)
        cs = T.comparison_set(m)
        if cs is not None:
            sc, aa = cs
            sets_cmp.append({"a": aa, "mist": m.term(V)[sc], "mist_std": m.term(VS)[sc], "mist_uncentred": m.term_raw["tani19|score"][sc],
                             "score": m.score[sc], "fragment": np.nan_to_num(m.raw["fragment"][sc]), "analogue": np.nan_to_num(m.raw["analogue"][sc]),
                             "simulated": np.nan_to_num(m.raw["simulated"][sc]), "raw_frag": m.raw["raw_frag"][sc], "raw_loss": m.raw["raw_loss"][sc],
                             "raw_ana": m.raw["raw_ana"][sc], "fold": dmap[ds].at[m.id, "fold"]})
    t = pd.DataFrame(rows)
    rec["alone_and_pairs"] = {"molecules": len(t), "candidates_in_the_formula_median": float(t.n.median()), "by_term": {}}
    keys = [k for k in t.columns if k not in ("dataset", "molecule_id", "n") and not k.startswith("rho ")]
    for k in keys:
        rec["alone_and_pairs"]["by_term"][k] = {"median_place": float(t[k].median()), "share_first": round(float((t[k] == 1).mean()), 3),
                                                "mean_reciprocal_place": round(float((1 / t[k]).mean()), 4)}
    for a_, b_ in (("ranker + MIST", "ranker cosine"), ("ranker + GLACIER", "ranker cosine"), ("ranker + GLACIER + MIST", "ranker + GLACIER"),
                   ("ranker + GLACIER + analogue + MIST", "ranker + GLACIER + analogue"), ("default score (z) + MIST (z)", "default score")):
        d = (1 / t[a_] - 1 / t[b_]).to_numpy()
        rec["alone_and_pairs"].setdefault("paired_reciprocal_place", {})[f"{a_} vs {b_}"] = {"difference": round(float(d.mean()), 4), "interval": boot(d),
                                                                                               "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
    rec["alone_and_pairs"]["spearman_with_MIST_median"] = {k[4:]: round(float(t[k].median()), 3) for k in t.columns if k.startswith("rho ")}
    T.log(json.dumps(rec["alone_and_pairs"], indent=0)[:3000])

    # ---- 2. dose-response on the MIST-unseen molecules, no fitting
    base = {ds: T.reading([m for d_, m in unseen if d_ == ds], dmap[ds], None, 0.0) for ds in data}
    b = pd.concat(base.values())
    posset = {m.id for _, m in pos}
    sel = {"MIST never saw": np.ones(len(b), bool), "MIST never saw, with a positive spectrum": b.index.isin(posset)}
    rec["dose_response"] = {}
    for variant, grid in ((V, W_RAW), (VS, tuple(round(w * RATIO, 4) for w in W_RAW))):
        out = {}
        for w in grid:
            n = pd.concat([T.reading([m for d_, m in unseen if d_ == ds], dmap[ds], variant, w) for ds in data]).loc[b.index]
            out[str(w)] = {lab: {c: T.paired(b[c].to_numpy()[s], n[c].to_numpy()[s]) for c in ("noref", "twins")} for lab, s in sel.items()}
        rec["dose_response"][variant] = out
        T.log(variant + " " + "; ".join(f"w {w}: noref {x['MIST never saw']['noref']['difference']:+.4f} {x['MIST never saw']['noref']['interval']} "
                                        f"twins {x['MIST never saw']['twins']['difference']:+.4f}" for w, x in out.items()))

    # ---- 3. the fitted weight
    lens = np.array([len(s["score"]) for s in sets_cmp])
    ex = {"comparison_sets": {"sets": len(sets_cmp), "candidates_median": float(np.median(lens)), "candidates_min": int(lens.min()), "candidates_max": int(lens.max()),
                              "sets_with_the_answer_first_by_the_default_score": int(sum(place(s["score"], s["a"]) == 1 for s in sets_cmp)),
                              "answer_place_by_the_default_score_median": float(np.median([place(s["score"], s["a"]) for s in sets_cmp])),
                              "answer_place_by_MIST_median": float(np.median([place(s["mist"], s["a"]) for s in sets_cmp]))}}
    full = lambda s: s["score"]
    ex["fits"] = {
        "w, offset the default score (as fitted)": fit(sets_cmp, ["mist"], full),
        "w on the uncentred term, offset the default score": fit(sets_cmp, ["mist_uncentred"], full),
        "w, offset without the analogue term": fit(sets_cmp, ["mist"], lambda s: s["score"] - s["analogue"]),
        "w, offset without the analogue, fragment and loss terms": fit(sets_cmp, ["mist"], lambda s: s["score"] - s["analogue"] - s["fragment"]),
        "w, offset the ranker set's score (no GLACIER, fragment, analogue)": fit(sets_cmp, ["mist"], lambda s: s["score"] - s["analogue"] - s["fragment"] - s["simulated"]),
        "w alone (no offset)": fit(sets_cmp, ["mist"], lambda s: np.zeros_like(s["score"])),
        "the offset's scale and w together": fit(sets_cmp, ["mist"], full, free_scale=True),
    }
    # the offset's scale alone (no MIST): X = [offset]
    ex["fits"]["the offset's scale alone"] = fit([{**s, "zero": np.zeros_like(s["score"])} for s in sets_cmp], ["zero"], full, free_scale=True)
    rng = np.random.default_rng(SEED)
    bw = []
    for _ in range(200):
        idx = rng.integers(0, len(sets_cmp), len(sets_cmp))
        bw.append(fit([sets_cmp[i] for i in idx], ["mist"], full)["mist"])
    ex["bootstrap_w"] = {"resamples": 200, "interval": [round(float(np.quantile(bw, 0.025)), 3), round(float(np.quantile(bw, 0.975)), 3)],
                         "share_negative": round(float((np.array(bw) < 0).mean()), 3)}
    ex["by_fold"] = {f: fit([s for s in sets_cmp if s["fold"] != f], ["mist"], full)["mist"] for f in T.FOLDS}
    rec["fitted_weight"] = ex
    T.log(json.dumps(ex, indent=0)[:3000])
    OUT.write_text(json.dumps(rec, indent=1, default=float))
    T.log(f"wrote {OUT} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
