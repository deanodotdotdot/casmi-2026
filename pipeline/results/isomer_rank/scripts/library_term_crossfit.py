"""The choice itself cross-fitted: for each development fold, the rule of library_term.md applied to the other four
folds over the variants without a fitted part, and the chosen variant read on the held-out fold. How optimistic the
development reading of the chosen variant is.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term_crossfit.py OUT.json
"""
import sys, json
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np
import library_term as L
from library_term_variants import VARIANTS, FOLDS, load, evaluate, boot

ELIGIBLE_DS = ("enveda_natural_products", "public_natural_products")


def main():
    data = load()
    base, _ = evaluate(data, VARIANTS["baseline (mean >= 0.7)"][0])
    res = {name: evaluate(data, v)[0] for name, (v, nt) in VARIANTS.items() if nt is False}
    picks, out = {}, {ds: {c: np.zeros(len(d["pm"])) for c in L.CONDITIONS} for ds, d in data.items()}
    for f in FOLDS:
        best = None
        for name, r in res.items():
            ok, m25 = True, []
            for ds in ELIGIBLE_DS:
                d = data[ds]
                sel = d["R"] & (d["fold"] != f)
                dT = (r[ds]["twins"][sel] - base[ds]["twins"][sel]).mean()
                dN = (r[ds]["noref"][sel] - base[ds]["noref"][sel]).mean()
                ok &= dN > 0 and dT >= -dN / 3
                m25.append(0.25 * dT + 0.75 * dN)
            if ok and (best is None or np.mean(m25) > best[0]):
                best = (float(np.mean(m25)), name)
        picks[f] = best[1] if best else "baseline (mean >= 0.7)"
        for ds, d in data.items():
            r = res[picks[f]]
            held = d["fold"] == f
            for c in L.CONDITIONS:
                out[ds][c][held] = r[ds][c][held]
    summary = {"picks": picks}
    for ds, d in data.items():
        R = d["R"]
        s = {"n_R": int(R.sum())}
        for c in L.CONDITIONS:
            dd = out[ds][c][R] - base[ds][c][R]
            s[c] = {"difference": round(float(dd.mean()), 4), "ci": boot(dd)}
        dm = 0.25 * (out[ds]["twins"][R] - base[ds]["twins"][R]) + 0.75 * (out[ds]["noref"][R] - base[ds]["noref"][R])
        s["mix25"] = {"difference": round(float(dm.mean()), 4), "ci": boot(dm)}
        summary[ds] = s
        print(ds, json.dumps(s))
    print(json.dumps(picks, indent=1))
    json.dump(summary, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
