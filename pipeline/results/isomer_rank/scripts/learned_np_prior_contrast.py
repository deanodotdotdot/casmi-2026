"""After the external check of pipeline/results/isomer_rank/learned_np_prior.md: (1) the paired contrast of the two
variants already read (xgboost's log-odds at 1.25 against the other branch's NP-likeness at 2.47, both after the
shortlist): development (every-candidate views) and the external rows (the same two readings, molecule by molecule; no
new variant); (2) a property of the answers, no rank: each answer's place among its molecule's PubChem-only candidates
by NP-likeness and by each classifier's log-odds.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/learned_np_prior_contrast.py
"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline/results/isomer_rank/scripts"))
import numpy as np
import pandas as pd
import learned_np_prior as L

H = L.harness()
st = H.strata()
rng = np.random.default_rng(0)
w2 = json.loads((L.SPB / "develop2.json").read_text())
out = {"development": {}, "external": {}}
FullMine = L.full_views(H)
for form in ("B", "C"):
    d = {v: [] for v in ("real", "pseudo")}
    for ds in ("enveda_natural_products", "public_natural_products"):
        ms = st[(st.dataset == ds) & st.fold.isin(H.FOLDS) & ~st.trained_on]
        f = FullMine(ds, ms)
        w_ann = np.array([w2["weights_by_held_out_fold"][str(k)]["w_annotated"] for k in f.fold])
        for v, lab in ((False, "real"), (True, "pseudo")):
            f.use("xgb"); a = f.read(v, form, w_ann, 1.25)["rr"]
            f.use("np"); b = f.read(v, form, w_ann, 2.47)["rr"]
            d[lab].append(a - b)
    for lab in d:
        out["development"][f"{form}, {lab} view: xgb 1.25 minus NP 2.47"] = H.mean_ci(np.concatenate(d[lab]), rng)
    print(form, out["development"], flush=True)
w_ann = w2["weights_all_folds"]["w_annotated"]
for ds in L.EXT:
    th = H.Norm(ds)
    mi = L.Mine(ds, "all")
    r = H.with_cls(H.load(ds), th)
    ms = st[st.dataset == ds]
    a = H.rr(H.places(r, r.score.to_numpy() + L.share_delta2(r, th, mi, w_ann, 1.25, "xgb")), ms)
    b = H.rr(H.places(r, r.score.to_numpy() + L.share_delta2(r, th, mi, w_ann, 2.4665, "np_full")), ms)
    stratum = ~ms.trained_on & ms.reachable & ms.noref
    rows = {"whole dataset": np.ones(len(ms), bool), "stratum": stratum.to_numpy(), "key row": (stratum & ~ms.pubchem_only).to_numpy(),
            "PubChem-only row": (stratum & ms.pubchem_only).to_numpy()}
    out["external"][ds] = {lab: H.mean_ci((a - b)[sel], rng) for lab, sel in rows.items()}
    print(ds, out["external"][ds], flush=True)
(L.OUT / "contrast_xgb_np.json").write_text(json.dumps(out, indent=1))

from pipeline.evaluation import catalog  # noqa: E402
res = {}


def within(ds, ids, label):
    t = pd.read_parquet(L.OUT / "all" / f"{ds}.parquet")
    t = t[t.molecule_id.isin(set(ids))]
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    t["ans"] = [k in acc.get(m, ()) for m, k in zip(t.molecule_id, t.key)]
    rows = []
    for m, x in t.groupby("molecule_id"):
        a, p = x[x.ans], x[~x.annotated & ~x.ans]
        if not len(a) or not len(p):
            continue
        r = {"n": len(p)}
        for c in ("np", "lr", "xgb"):
            v = a[c].max()
            r[c + "_above"] = (p[c] > v).mean()
            r[c + "_place"] = 1 + (p[c] > v).sum()
        rows.append(r)
    o = pd.DataFrame(rows)
    res[label] = {"answers": len(o), "median PubChem-only candidates": float(o.n.median()),
                  **{c: {"median share of PubChem-only candidates above": round(float(o[c + "_above"].median()), 4),
                         "mean share above": round(float(o[c + "_above"].mean()), 4), "median place": float(o[c + "_place"].median()),
                         "share first": round(float((o[c + "_place"] == 1).mean()), 3)} for c in ("np", "lr", "xgb")}}
    print(label, json.dumps(res[label]), flush=True)


c = st[st.dataset == "casmi2022_transfer"]
s = ~c.trained_on & c.reachable & c.noref
within("casmi2022_transfer", c.index[s & c.pubchem_only], "CASMI 2022 transfer, stratum, PubChem-only answers")
within("casmi2022_transfer", c.index[s & ~c.pubchem_only], "CASMI 2022 transfer, stratum, annotated answers")
for ds in ("enveda_natural_products", "public_natural_products"):
    c = st[(st.dataset == ds) & st.fold.isin(H.FOLDS) & ~st.trained_on]
    within(ds, c.index, ds + " never seen folds 0-4 (annotated answers)")
(L.OUT / "answers_within.json").write_text(json.dumps(res, indent=1))
