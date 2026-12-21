"""The second choice (17 November 2026, after the first external reading; library_term.md, "The second reading"): the
default's cutoff kept exactly (the mean cosine of 0.7 or more, as the stage computes it) and only a gate on the
library-off score added: a promoted candidate keeps its promotion when its score is within m of its molecule's best
score, or when it is inside the score's first K. With the gate on the score without the analogue term (Enveda natural
products and Public natural products only: the loss decomposition's per-candidate tables hold that term), and the
promoted candidates ordered by cosine (the default) or by score.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term_gate.py OUT.json
"""
import sys, json
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np, pandas as pd
import library_term as L
from library_term_variants import FOLDS, load, boot, MIXES

LOSS = Path("/tmp/claude-1001/-home-dean-mass-spec/aad20408-a4ae-4883-aa43-4fe5c59ed357/scratchpad/loss/runs")  # read-only: the loss decomposition's tables
MAIN = ("enveda_natural_products", "public_natural_products")


def gate(margin=None, k=None, by="cosine", score_col="score"):
    def f(t, ctx=None):
        lib = t.lib_mean.to_numpy()
        prom = np.nan_to_num(lib, nan=-np.inf) >= L.CUTOFF
        g = t[score_col].to_numpy()
        if margin is not None:
            top = t.assign(_g=g).groupby("m")._g.transform("max").to_numpy()
            prom &= g >= top - margin
        if k is not None:
            if score_col == "score":
                r = t["rank"].to_numpy()
            else:
                r = t.assign(_g=-g).groupby("m")._g.rank(method="first").to_numpy()
            prom &= r <= k
        s = t.score.to_numpy()
        pkey = np.nan_to_num(lib, nan=0.0) if by == "cosine" else s
        return prom, pkey, s
    return f


def no_analogue(data):
    """score_noana = score - the analogue column, from the loss decomposition's tables (every candidate's terms)."""
    for ds in MAIN:
        a = pd.read_parquet(LOSS / f"{ds}_all.parquet", columns=["molecule_id", "key", "analogue", "score"])
        for cond in L.CONDITIONS:
            t = data[ds][cond]
            j = t[["molecule_id", "key", "score"]].merge(a, on=["molecule_id", "key"], how="left", suffixes=("", "_loss"))
            have = j.score_loss.notna().to_numpy()
            if not np.allclose(j.score.to_numpy()[have], j.score_loss.to_numpy()[have]):
                raise SystemExit(f"{ds}: the loss tables' scores differ from the capture's")
            # a row the loss table does not hold (a Public NP molecule outside its never-seen list) keeps its score
            data[ds][cond] = t.assign(score_noana=np.where(have, j.score.to_numpy() - np.nan_to_num(j.analogue.to_numpy()), t.score.to_numpy()))
            data[ds][cond + "_noana_ok"] = have


def low_cosine_true_hits(data, ds, res_twins):
    """Development molecules whose answer the default promotes (twins hidden) at a mean cosine under 0.8: how many,
    and how many of them the variant still promotes."""
    d = data[ds]
    t = d["twins"]
    m = t.m.to_numpy()
    sel = t.answer.to_numpy() & (t.lib_mean.fillna(-1).to_numpy() >= L.CUTOFF) & (t.lib_mean.fillna(-1).to_numpy() < 0.8) & d["dev"][m]
    mols = np.unique(m[sel])
    return mols


def main():
    data = load()
    rows = {}
    base = gate()
    variants = {"default (mean >= 0.7, by cosine)": gate(), "default cutoff, promoted by score": gate(by="score")}
    for mg in (1, 2, 3, 4, 5, 6, 8, 10):
        variants[f"within {mg} of the best score"] = gate(margin=mg)
        variants[f"within {mg} of the best score, promoted by score"] = gate(margin=mg, by="score")
    for k in (1, 2, 3, 5, 10, 25, 50, 100):
        variants[f"inside the score's first {k}"] = gate(k=k)
        variants[f"inside the score's first {k}, promoted by score"] = gate(k=k, by="score")
    no_analogue(data)
    for mg in (2, 3, 4, 5, 6, 8):
        variants[f"within {mg} of the best score without the analogue term"] = gate(margin=mg, score_col="score_noana")
    for k in (3, 5, 10, 25):
        variants[f"inside the first {k} by the score without the analogue term"] = gate(k=k, score_col="score_noana")
    low = {ds: low_cosine_true_hits(data, ds, None) for ds in data}
    rb = {ds: {c: L.rr(L.places(data[ds][c], len(data[ds]["pm"]), *base(data[ds][c]))) for c in L.CONDITIONS} for ds in data}
    for name, v in variants.items():
        noana = "analogue" in name
        r, ok_all, m25s = {}, True, []
        kept_low = {}
        for ds, d in data.items():
            if noana and ds not in MAIN:
                continue
            res = {}
            prom_answer = None
            for c in L.CONDITIONS:
                t = d[c]
                p, k_, s = v(t)
                res[c] = L.rr(L.places(t, len(d["pm"]), p, k_, s))
                if c == "twins":
                    m = t.m.to_numpy()
                    pa = np.zeros(len(d["pm"]), bool)
                    np.logical_or.at(pa, m[t.answer.to_numpy() & p], True)
                    prom_answer = pa
            R = d["R"]
            x = {"n_R": int(R.sum())}
            for c in L.CONDITIONS:
                dd = res[c][R] - rb[ds][c][R]
                x[f"d_{c}"] = round(float(dd.mean()), 4)
                x[f"d_{c}_ci"] = boot(dd)
                x[c] = round(float(res[c][R].mean()), 4)
            for mix in MIXES:
                x[f"d_mix{int(mix * 100)}"] = round(float((mix * (res['twins'][R] - rb[ds]['twins'][R]) + (1 - mix) * (res['noref'][R] - rb[ds]['noref'][R])).mean()), 4)
            lm = low[ds]
            x["low_cosine_true_hits"] = int(len(lm))
            x["low_cosine_true_hits_kept"] = int(prom_answer[lm].sum())
            kept_low[ds] = (int(prom_answer[lm].sum()), int(len(lm)))
            if ds in MAIN:
                ok_all &= x["d_noref"] > 0 and x["d_twins"] >= -x["d_noref"] / 3
                m25s.append(x["d_mix25"])
            r[ds] = x
        kept = sum(a for a, b in kept_low.values()) / max(1, sum(b for a, b in kept_low.values()))
        r["low_cosine_kept_share"] = round(kept, 4)
        r["passes"] = bool(ok_all and kept >= 0.9)
        r["mean_mix25"] = round(float(np.mean(m25s)), 5)
        rows[name] = r
        e, p = r["enveda_natural_products"], r["public_natural_products"]
        print(f"{name:62s} | EN T {e['d_twins']:+.3f} N {e['d_noref']:+.3f} m25 {e['d_mix25']:+.3f} | PNP T {p['d_twins']:+.3f} N {p['d_noref']:+.3f} m25 {p['d_mix25']:+.3f} "
              f"| low-cos kept {kept:.2f} | {'PASS' if r['passes'] else '-'} {r['mean_mix25']:+.4f}", flush=True)
    print("low-cosine true hits (development molecules):", {ds: int(len(v)) for ds, v in low.items()})
    json.dump(rows, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
