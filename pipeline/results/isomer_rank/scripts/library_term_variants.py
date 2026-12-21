"""The variants of the library rule on the development folds (and, with --external, on the external check once)."""
import sys, json, argparse
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np, pandas as pd
import library_term as L

DEV = {"enveda_natural_products": "all", "timsbench_plant_standards": "all", "public_natural_products": "never_seen"}
FOLDS = ("0", "1", "2", "3", "4")
EDGES = np.array([0, .1, .2, .3, .4, .5, .6, .65, .7, .75, .8, .85, .9, .95, 1.0001])
MIXES = (0.10, 0.25, 0.50)
RNG = np.random.default_rng(0)
B = 2000

def fold_of(pm):
    f = pm.fold.astype(str).str.replace(".0", "", regex=False)
    return f.to_numpy()

def dev_mask(pm, which):
    ok = np.isin(fold_of(pm), FOLDS)
    if which == "never_seen":
        ok &= ~pm.trained_on.astype(bool).to_numpy()
    return ok

def load():
    data = {}
    for ds, which in DEV.items():
        tb = L.table(ds)
        pm = tb["molecules"]
        dev = dev_mask(pm, which)
        data[ds] = {"pm": pm, "dev": dev, "R": dev & pm.answer_has_reference.to_numpy(), "fold": fold_of(pm), **{c: tb[c] for c in L.CONDITIONS}}
    return data

def calibrate(rows, feature="lib_mean", alpha=1.0):
    """g: the binned log-likelihood ratio of the feature, answer against non-answer, among candidates with a library
    cosine (twins hidden), made non-decreasing."""
    x = rows[feature].to_numpy(); a = rows.answer.to_numpy()
    ha = np.histogram(x[a], EDGES)[0].astype(float); hn = np.histogram(x[~a], EDGES)[0].astype(float)
    pa_ = (ha + alpha) / (ha.sum() + alpha * len(ha)); pn = (hn + alpha) / (hn.sum() + alpha * len(hn))
    llr = np.log(pa_ / pn)
    llr = np.maximum.accumulate(llr)
    return llr

def g_of(llr, x):
    b = np.clip(np.searchsorted(EDGES, np.nan_to_num(x, nan=0.0), side="right") - 1, 0, len(llr) - 1)
    return np.where(np.isfinite(x), llr[b], 0.0)

# ----- the variants: f(t, ctx) -> (promoted, pkey, s); ctx holds per-row fitted g and w when the variant has them
def hard(feature="lib_mean", cut=0.7, k=None, margin=None, term=False, order_term=False, hi=None, lo=None):
    def f(t, ctx):
        x = t[feature].to_numpy()
        prom = np.nan_to_num(x, nan=-np.inf) >= cut
        s = t.score.to_numpy().copy()
        if k is not None:
            prom &= t["rank"].to_numpy() <= k
        if margin is not None:
            top = t.groupby("m").score.transform("max").to_numpy()
            prom &= s >= top - margin
        pkey = x
        if term or order_term:
            gw = ctx["gw"]  # w * g(lib), per row
            if term:
                s = s + gw
            if order_term:
                pkey = t.score.to_numpy() + gw
        return prom, np.nan_to_num(pkey, nan=0.0), s
    return f

def term_only(hi=None):
    def f(t, ctx):
        s = t.score.to_numpy() + ctx["gw"]
        x = t.lib_mean.to_numpy()
        prom = (np.nan_to_num(x, nan=-np.inf) >= hi) if hi is not None else np.zeros(len(t), bool)
        return prom, np.nan_to_num(x, nan=0.0), s
    return f

def evaluate(data, variant, needs_term=False, feature="lib_mean", wgrid=(0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8), fit_mix=0.25, fixed_w=None):
    """Per dataset and condition, each molecule's reciprocal rank; with needs_term the term w * g is cross-fitted:
    for each fold, g and w on the other development folds of the three datasets."""
    out = {ds: {} for ds in data}
    fitted = {}
    if needs_term:
        for f in FOLDS:
            tr = []
            for ds, d in data.items():
                t = d["twins"]; m = t.m.to_numpy()
                keep = d["dev"][m] & (d["fold"][m] != f) & t[feature].notna().to_numpy()
                tr.append(t[keep])
            llr = calibrate(pd.concat(tr), feature)
            best = None
            for w in (wgrid if fixed_w is None else (fixed_w,)):
                tot, n = 0.0, 0
                for ds, d in data.items():
                    sel = d["R"] & (d["fold"] != f)
                    rrs = {}
                    for cond in L.CONDITIONS:
                        t = d[cond]
                        ctx = {"gw": w * g_of(llr, t[feature].to_numpy())}
                        rrs[cond] = L.rr(L.places(t, len(d["pm"]), *variant(t, ctx)))
                    tot += (fit_mix * rrs["twins"][sel] + (1 - fit_mix) * rrs["noref"][sel]).sum(); n += sel.sum()
                if best is None or tot / n > best[0] + 1e-12:
                    best = (tot / n, w)
            fitted[f] = (llr, best[1])
    for ds, d in data.items():
        for cond in L.CONDITIONS:
            t = d[cond]
            ctx = {"gw": np.zeros(len(t))}
            if needs_term:
                m = t.m.to_numpy(); fo = d["fold"][m]
                gw = np.zeros(len(t))
                for f, (llr, w) in fitted.items():
                    r = fo == f
                    gw[r] = w * g_of(llr, t[feature].to_numpy()[r])
                ctx["gw"] = gw
            out[ds][cond] = L.rr(L.places(t, len(d["pm"]), *variant(t, ctx)))
    return out, {f: {"w": w, "llr": [round(float(v), 3) for v in llr]} for f, (llr, w) in fitted.items()}

def boot(x):
    if len(x) == 0: return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), (B, len(x)))
    mm = x[idx].mean(1)
    return (round(float(np.quantile(mm, 0.025)), 3), round(float(np.quantile(mm, 0.975)), 3))

def summarise(data, res, base):
    rows = {}
    for ds, d in data.items():
        R, dev = d["R"], d["dev"]
        r = {"n_R": int(R.sum()), "n_dev": int(dev.sum())}
        for cond in L.CONDITIONS:
            r[f"{cond}_R"] = round(float(res[ds][cond][R].mean()), 4)
            dd = res[ds][cond][R] - base[ds][cond][R]
            r[f"d_{cond}_R"] = round(float(dd.mean()), 4)
            r[f"d_{cond}_R_ci"] = boot(dd)
        dd = res[ds]["noref"][dev] - base[ds]["noref"][dev]
        r["d_noref_dev"] = round(float(dd.mean()), 4)
        dd = res[ds]["twins"][dev] - base[ds]["twins"][dev]
        r["d_twins_dev"] = round(float(dd.mean()), 4)
        for x in MIXES:
            dm = x * (res[ds]["twins"][R] - base[ds]["twins"][R]) + (1 - x) * (res[ds]["noref"][R] - base[ds]["noref"][R])
            r[f"d_mix{int(x*100)}"] = round(float(dm.mean()), 4)
            r[f"d_mix{int(x*100)}_ci"] = boot(dm)
        rows[ds] = r
    return rows

def passes(rows):
    ok = True
    for ds in ("enveda_natural_products", "public_natural_products"):
        r = rows[ds]
        ok &= r["d_noref_R"] > 0 and r["d_twins_R"] >= -r["d_noref_R"] / 3
    return bool(ok)

VARIANTS = {
    "baseline (mean >= 0.7)": (hard(), False),
    **{f"a: mean >= {c}": (hard(cut=c), False) for c in (0.8, 0.85, 0.9, 0.95)},
    **{f"b: best spectrum >= {c}": (hard("lib_max", c), False) for c in (0.7, 0.8, 0.9, 0.95)},
    **{f"b: mean, {k}+ matched peaks, >= {c}": (hard(f"mean_k{k}", c), False) for k in (3, 5) for c in (0.7, 0.8)},
    **{f"c: mean >= 0.7 and library-off rank <= {k}": (hard(k=k), False) for k in (1, 3, 5, 25, 100)},
    **{f"c: mean >= 0.7 and score within {mg} of the first": (hard(margin=mg), False) for mg in (0.5, 1, 2, 4)},
    "d: term w*g(mean), no promotion": (term_only(), True),
    **{f"e: term, promotion at mean >= {h}": (term_only(hi=h), True) for h in (0.85, 0.9, 0.95)},
    "f: mean >= 0.7, promoted ordered by score + term": (hard(order_term=True), True),
    "f+term: mean >= 0.7, promoted by score + term, the rest score + term": (hard(order_term=True, term=True), True),
    **{f"c2: mean >= 0.7 and score within {mg} of the first": (hard(margin=mg), False) for mg in (3, 5, 6, 8)},
    **{f"b+c: best spectrum >= {c} and score within {mg} of the first": (hard("lib_max", c, margin=mg), False) for c in (0.7, 0.8, 0.9) for mg in (2, 3, 4, 6)},
    **{f"a+c: mean >= {c} and score within {mg} of the first": (hard("lib_mean", c, margin=mg), False) for c in (0.6, 0.65) for mg in (3, 4, 6)},
    "d2: term w*g(mean), w grid low": (term_only(), "low"),
    **{f"d3: term w*g(best spectrum), w fixed {w}": (term_only(), ("fixed_max", w)) for w in (0.5, 1, 2, 4)},
    **{f"b+c2: best spectrum >= {c} and score within {mg} of the first": (hard("lib_max", c, margin=mg), False) for c in (0.75, 0.85) for mg in (4, 5)},
    **{f"b+c2: best spectrum >= 0.8 and score within {mg} of the first": (hard("lib_max", 0.8, margin=mg), False) for mg in (3.5, 4.5, 5)},
    "d2: term w*g(best spectrum), w grid low": (term_only(), "low_max"),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--out")
    a = ap.parse_args()
    data = load()
    base, _ = evaluate(data, hard())
    allrows = {}
    for name, (v, nt) in VARIANTS.items():
        if a.only and not any(o in name for o in a.only): continue
        if nt == "low":
            res, fit = evaluate(data, v, True, wgrid=(0.02, 0.05, 0.1, 0.15, 0.2, 0.25))
        elif isinstance(nt, tuple):
            res, fit = evaluate(data, v, True, feature="lib_max", fixed_w=nt[1])
        elif nt == "low_max":
            res, fit = evaluate(data, v, True, feature="lib_max", wgrid=(0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1))
        else:
            res, fit = evaluate(data, v, nt)
        rows = summarise(data, res, base)
        allrows[name] = {"rows": rows, "passes": passes(rows), "fit": fit}
        e, p, tbs = rows["enveda_natural_products"], rows["public_natural_products"], rows["timsbench_plant_standards"]
        ws = sorted({f["w"] for f in fit.values()}) if fit else ""
        print(f"{name:66s} | EN T {e['twins_R']:.3f} {e['d_twins_R']:+.3f} N {e['noref_R']:.3f} {e['d_noref_R']:+.3f} m25 {e['d_mix25']:+.3f} "
              f"| PNP T {p['twins_R']:.3f} {p['d_twins_R']:+.3f} N {p['noref_R']:.3f} {p['d_noref_R']:+.3f} m25 {p['d_mix25']:+.3f} "
              f"| TB m25 {tbs['d_mix25']:+.3f} | {'PASS' if allrows[name]['passes'] else '-'} {ws}", flush=True)
    if a.out:
        json.dump(allrows, open(a.out, "w"), indent=1, default=str)
