"""Characterise the library rule's promotions on the development folds."""
import sys, json
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np, pandas as pd
import library_term as L

DEV = {"enveda_natural_products": "all", "timsbench_plant_standards": "all", "public_natural_products": "never_seen"}

def dev_molecules(pm, which):
    ok = pm.fold.astype(str).isin(["0", "1", "2", "3", "4", "0.0", "1.0", "2.0", "3.0", "4.0"])
    if which == "never_seen":
        ok &= ~pm.trained_on.astype(bool)
    return ok.to_numpy()

q = lambda x: [round(float(v), 3) for v in np.nanquantile(x, [0.1, 0.25, 0.5, 0.75, 0.9])] if len(x) else None
for ds, which in DEV.items():
    tb = L.table(ds)
    pm = tb["molecules"]
    dev = dev_molecules(pm, which)
    print(f"== {ds}: {dev.sum()} dev molecules; answer with a reference under twins hidden: {int(pm.answer_has_reference[dev].sum())}")
    for cond in L.CONDITIONS:
        t = tb[cond]
        t = t[dev[t.m.to_numpy()]]
        prom = t.lib_mean.fillna(-1) >= 0.7
        P = t[prom]
        a, w = P[P.answer], P[~P.answer]
        print(f" [{cond}] promoted rows {len(P)} (answers {len(a)}, wrong {len(w)}); molecules with a promotion {P.m.nunique()}, with a wrong one {w.m.nunique()}")
        for nm, x in (("answer", a), ("wrong", w)):
            if len(x) == 0: continue
            print(f"   {nm}: lib_mean q10..q90 {q(x.lib_mean)} lib_max {q(x.lib_max)} n_items {q(x.n_items)} n_refs {q(x.n_refs)} matched {q(x.matched)} "
                  f"nolib rank {q(x['rank'])} shortlisted {x.shortlisted.mean():.2f}")
        npm = P.groupby("m").size()
        print(f"   promoted per molecule: {npm.value_counts().sort_index().to_dict()}")
        # the answer's library-off rank in molecules with a wrong promotion; the wrong one's rank vs the answer's
        ans_rank = t[t.answer].groupby("m")["rank"].min()
        wm = w.groupby("m")["rank"].min()
        j = pd.DataFrame({"wrong_rank": wm, "answer_rank": ans_rank.reindex(wm.index)})
        print(f"   molecules with a wrong promotion: best wrong promoted's library-off rank {q(j.wrong_rank)}; answer's {q(j.answer_rank.fillna(999))}; "
              f"wrong above answer by score {float((j.wrong_rank < j.answer_rank.fillna(9999)).mean()):.2f}; answer in first 1 by score {float((j.answer_rank == 1).mean()):.2f}")
        # all candidates with a library cosine: answer vs non-answer distribution of lib_mean
        H = t[t.lib_mean.notna()]
        bins = [0, .3, .5, .6, .7, .8, .85, .9, .95, 1.0001]
        ha = np.histogram(H[H.answer].lib_mean, bins)[0]; hn = np.histogram(H[~H.answer].lib_mean, bins)[0]
        print(f"   with a library cosine: answers {int(H.answer.sum())}, others {int((~H.answer).sum())}; by lib_mean bins {bins[1:]}: answers {ha.tolist()} others {hn.tolist()}")
