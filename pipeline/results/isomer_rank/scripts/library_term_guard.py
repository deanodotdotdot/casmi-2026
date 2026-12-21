"""The protocol's guard for the second choice (library_term.md, "The second reading"): GNPS timsTOF stress, the
molecules the ranker never saw, folds 0 to 4, both conditions, annotated and PubChem-only answers. Assembled as
pipeline_readings.py assembles a condition (formula-only's promoted candidates of the condition, then the default's
library-off order without them), with the gate: a promoted candidate keeps its promotion when its library-off score
(the default's first 100) is within the margin of the molecule's best. A promoted candidate outside the first 100 has
a score at most the 100th's: it is gated out, certainly when the 100th is more than the margin below the best, and
otherwise counted as undecided (and gated out).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_term_guard.py OUT.json [MARGIN]
"""
import sys, json
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np, pandas as pd, pyarrow.parquet as pq
import library_term as L
from library_term_variants import boot

DS = "gnps_timstof_stress"


def main():
    margin = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
    run = L.RUNS / DS / L.VIEW
    pm = pd.read_csv(L.PER_MOLECULE)
    pm = pm[(pm.dataset == DS) & (pm.view == L.VIEW)]
    pm = pm[(~pm.trained_on.astype(bool)) & pm.fold.astype(str).str.replace(".0", "", regex=False).isin(list("01234"))].set_index("case_id")
    acc = L.answers(DS)
    nolib = pq.read_table(run / f"isomer_rank_{L.label(L.SET)}_nolib" / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    nolib = nolib[nolib.molecule_id.isin(pm.index)].sort_values(["molecule_id", "rank"])
    lists = {m: g for m, g in nolib.groupby("molecule_id", sort=False)}
    out = {"margin": margin}
    places = {}
    for cond in L.CONDITIONS:
        fo = pq.read_table(run / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted", "library_cosine"]).to_pandas()
        fo = fo[fo.promoted & fo.molecule_id.isin(pm.index)].sort_values(["molecule_id", "rank"])
        prom = {m: g.key.tolist() for m, g in fo.groupby("molecule_id", sort=False)}
        base, new = {}, {}
        undecided = gated_out = kept = 0
        for m in pm.index:
            g = lists.get(m)
            keys = [] if g is None else g.key.tolist()
            sc = {} if g is None else dict(zip(g.key, g.score))
            top = None if g is None else float(g.score.iloc[0])
            last = None if g is None else float(g.score.iloc[-1])
            p = prom.get(m, [])
            pk = []
            for k in p:
                if k in sc:
                    ok = sc[k] >= top - margin
                else:
                    ok = False
                    if last is not None and last >= top - margin:
                        undecided += 1
                pk.append(k) if ok else None
                kept += ok
                gated_out += not ok
            a = acc.get(m, set())
            for dest, first in ((base, p), (new, pk)):
                seen = set(first)
                order = first + [k for k in keys if k not in seen]
                dest[m] = next((i + 1 for i, k in enumerate(order) if k in a), np.inf)
        b = pd.Series(base)
        chk = pm[f"place_{L.label(L.SET)}_{cond}"].fillna(np.inf)
        same = int((np.minimum(b.reindex(pm.index).to_numpy(), 101) == np.minimum(chk.to_numpy(), 101)).sum())
        places[cond] = (L.rr(b.reindex(pm.index).to_numpy()), L.rr(pd.Series(new).reindex(pm.index).to_numpy()))
        out[cond] = {"molecules": int(len(pm)), "baseline_same_place_as_the_reading": same, "promotions_kept": int(kept), "promotions_gated_out": int(gated_out),
                     "gated_out_undecided": int(undecided)}
    po = pm.pubchem_only.fillna(False).astype(bool).to_numpy()
    for name, sel in (("all", np.ones(len(pm), bool)), ("annotated answer", ~po), ("PubChem-only answer", po)):
        r = {"molecules": int(sel.sum())}
        for cond in L.CONDITIONS:
            b, n = places[cond]
            d = n[sel] - b[sel]
            r[cond] = {"default": round(float(b[sel].mean()), 4), "gate": round(float(n[sel].mean()), 4), "difference": round(float(d.mean()), 4), "ci": boot(d)}
        out[name] = r
        print(name, json.dumps(r), flush=True)
    print({c: out[c] for c in L.CONDITIONS})
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
