"""The second external reading (library_term.md, "The second reading"): the default cutoff kept, gated within 4 of the best score."""
import sys, json
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np, pandas as pd
import library_term as L
from library_term_variants import boot
from library_term_gate import gate

CHOSEN = gate(margin=4)
out = {}
for ds in ("casmi2022_transfer", "casmi2017", "enveda_natural_products", "timsbench_plant_standards", "public_natural_products"):
    tb = L.table(ds)
    pm = tb["molecules"]
    rr = {}
    for cond in L.CONDITIONS:
        t = tb[cond]
        rr[("base", cond)] = L.rr(L.places(t, len(pm), *L.baseline(t)))
        rr[("new", cond)] = L.rr(L.places(t, len(pm), *CHOSEN(t)))
    t = tb["twins"]
    rr[("nolib", "-")] = L.rr(L.places(t, len(pm), np.zeros(len(t), bool), np.zeros(len(t)), t.score.to_numpy()))
    ns = ~pm.trained_on.astype(bool).to_numpy()
    board = ns & pm.reachable.astype(bool).to_numpy() & (pm.n_target_references_surviving.fillna(0) == 0).to_numpy()
    po = pm.pubchem_only.fillna(False).astype(bool).to_numpy()
    fold = pm.fold.astype(str).str.replace(".0", "", regex=False).to_numpy()
    R = pm.answer_has_reference.to_numpy()
    sets = {"whole": np.ones(len(pm), bool), "answer has a reference (twins hidden)": R, "never seen": ns,
            "never seen, no reference left": board, "never seen, no reference left, annotated answer": board & ~po,
            "never seen, no reference left, PubChem-only answer": board & po}
    if not ds.startswith("casmi"):
        dev = np.isin(fold, list("01234"))
        sets = {"dev folds" + (", never seen" if ds == "public_natural_products" else ""): dev & (ns if ds == "public_natural_products" else True),
                "dev folds, answer has a reference" + (", never seen" if ds == "public_natural_products" else ""): dev & R & (ns if ds == "public_natural_products" else True)}
    out[ds] = {}
    for name, sel in sets.items():
        r = {"molecules": int(sel.sum())}
        for cond in L.CONDITIONS:
            d = rr[("new", cond)][sel] - rr[("base", cond)][sel]
            r[cond] = {"default": round(float(rr[("base", cond)][sel].mean()), 4), "variant": round(float(rr[("new", cond)][sel].mean()), 4),
                       "difference": round(float(d.mean()), 4), "ci": boot(d)}
        r["library_off"] = round(float(rr[("nolib", "-")][sel].mean()), 4)
        out[ds][name] = r
        print(f"{ds:28s} {name:52s} n {r['molecules']:4d} | twins {r['twins']['default']:.3f} -> {r['twins']['variant']:.3f} {r['twins']['difference']:+.4f} {r['twins']['ci']} "
              f"| noref {r['noref']['default']:.3f} -> {r['noref']['variant']:.3f} {r['noref']['difference']:+.4f} {r['noref']['ci']} | lib off {r['library_off']:.3f}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
