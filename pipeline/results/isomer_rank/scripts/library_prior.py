"""A prior on the library flag (`in_library`) in the class-share form, its weight derived from base rates, not fitted:
the follow-up of pipeline/results/isomer_rank/annotated_subclass.md.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_prior.py prepare     # flags and class counts
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_prior.py derive      # the weights from base rates
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_prior.py develop     # development, both conditions
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_prior.py guard
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_prior.py external    # once

The form: inside each class, the class's share divided in proportion to exp(w_class * in_library) (stacked on the set
-npflag: exp(log 30 * npflag + w_annotated * in_library) inside the annotated class). w_class = log(odds(p_class) /
odds(f_class)): p_class the assumed share of the class's answers that are library molecules, f_class the share of the
class's wrong candidates that carry the flag (derive).

The answer's own flag follows the condition, not the index: the index's in_library is built from the whole cleaned
library, so it is set for every development answer whatever is hidden. Under `twins` (the board-like condition) the
answer's flag is true only when a reference of it survives (n_target_references_surviving > 0); under `noref` it is
false. Every other candidate keeps the index's flag. The class sums run over every candidate of the molecule.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import annotated_subclass as A  # noqa: E402
import structure_prior as H  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.isomer_rank import score as S  # noqa: E402

OUT = ROOT / "build/library_prior"
RECORD = ROOT / "pipeline/results/isomer_rank/library_prior.json"
SHARES = (0.15, 0.20, 0.30)  # the assumed share of test answers that are library molecules; 0.20 the registered choice
CHOSEN = 0.20
DERIVE_ON = ("casmi2022_transfer", "enveda_natural_products")
NPFLAG = float(np.log(30))
DATASETS = ("enveda_natural_products", "public_natural_products", "casmi2022_transfer", "casmi2017", H.GUARD)


def mols_of(st, ds):
    ms = st[st.dataset == ds]
    if ds in H.DEV:
        ms = ms[ms.fold.isin(H.FOLDS) & ~ms.trained_on]
    if ds == H.GUARD:
        ms = H.guard_mols(st)
    return ms


def prepare(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    st = H.strata()
    info = {}
    for ds in a.datasets:
        t0 = time.time()
        ms = mols_of(st, ds)
        c = pq.read_table(H.RUNS / ds / H.VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "in_library", *S.ANNOTATION_FLAGS],
                          filters=pc.field("molecule_id").isin(list(ms.index))).to_pandas().drop_duplicates(["molecule_id", "key"])
        c["ann"] = S.annotated({f: c[f].fillna(False).to_numpy(bool) for f in S.ANNOTATION_FLAGS})
        c["npf"] = (c.in_coconut.fillna(False) | c.in_taxonomy.fillna(False)).to_numpy(bool)
        c["lib"] = c.in_library.fillna(False).to_numpy(bool)
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        c["ans"] = [k in acc.get(m, ()) for m, k in zip(c.molecule_id, c.key)]
        counts = c.groupby(["molecule_id", "ann", "npf", "lib", "ans"]).size().rename("n").reset_index()
        counts.to_parquet(OUT / f"{ds}_counts.parquet")
        k = pd.read_parquet(A.OUT / f"{ds}_kept.parquet")
        k = k[k.molecule_id.isin(ms.index)].reset_index(drop=True)
        k = k.merge(c[["molecule_id", "key", "lib"]], on=["molecule_id", "key"], how="left", validate="many_to_one")
        k["lib"] = k.lib.fillna(False).astype(bool)
        # the noref condition's library hits (formula-only with every reference of the molecule hidden)
        nr = pq.read_table(H.RUNS / ds / H.VIEW / "isomer_rank_formula_only_noref" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
        nr = nr[nr.promoted & nr.molecule_id.isin(ms.index)].sort_values(["molecule_id", "rank"])
        nr["order"] = nr.groupby("molecule_id").cumcount()
        have = set(zip(k.molecule_id, k.key))
        extra = nr[[(m, kk) not in have for m, kk in zip(nr.molecule_id, nr.key)]]
        if len(extra):
            x = extra[["molecule_id", "key"]].assign(rank=10_000, formula_rank=10_000, score=-np.inf, annotated=True, shortlisted=False, promoted=False,
                                                     promoted_order=-1, np=0.0, lib=False, coco=0.0, tax=0.0, npf=0.0, other=0.0, taxpos=0.0, ltaxa=0.0, lpmid=0.0)
            x["is_answer"] = [kk in acc.get(m, ()) for m, kk in zip(x.molecule_id, x.key)]
            k = pd.concat([k, x], ignore_index=True)
        o = nr.set_index(["molecule_id", "key"]).order
        idx = pd.MultiIndex.from_arrays([k.molecule_id, k.key])
        k["promoted_noref"] = idx.isin(o.index)
        k["promoted_order_noref"] = o.reindex(idx).fillna(-1).to_numpy()
        k.to_parquet(OUT / f"{ds}_kept.parquet")
        ans = c[c.ans]
        info[ds] = {"molecules": int(len(ms)), "candidates": int(len(c)), "answers_flagged_in_the_index": round(float(ans.groupby("molecule_id").lib.any().mean()), 4),
                    "answers_with_a_surviving_reference": round(float((ms.n_target_references_surviving.fillna(0) > 0).mean()), 4),
                    "noref_extra_rows": int(len(extra)), "seconds": round(time.time() - t0, 1)}
        print(ds, info[ds], flush=True)
    f = OUT / "prepare.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **info}, indent=1))


# ------------------------------------------------------------------------------------------------- the derivation

def odds(p):
    return p / (1 - p)


def derive(a) -> None:
    """Composition facts of the candidate lists (the wrong candidates: the answers left out), and the weights."""
    st = H.strata()
    rows = []
    for ds in DERIVE_ON:
        c = pd.read_parquet(OUT / f"{ds}_counts.parquet")
        c = c[~c.ans]
        g = c.groupby(["molecule_id", "ann"]).apply(lambda x: pd.Series({"n": x.n.sum(), "lib": x.n[x.lib].sum()}), include_groups=False).reset_index()
        g["dataset"] = ds
        rows.append(g)
    g = pd.concat(rows, ignore_index=True)
    out = {"derived_on": list(DERIVE_ON), "molecules": int(g.molecule_id.nunique()), "classes": {}}
    lib_all = g.lib.sum()
    a_share = float(g.lib[g.ann].sum() / lib_all)  # the share of library-flagged candidates that are annotated
    out["library_candidates_annotated_share"] = round(a_share, 4)
    per_mol = g.groupby("molecule_id").agg(n=("n", "sum"), lib=("lib", "sum"))
    out["library_candidates_per_molecule"] = {"median": float(per_mol.lib.median()), "p90": float(per_mol.lib.quantile(0.9)),
                                              "candidates_median": float(per_mol.n.median()), "pooled_share": round(float(per_mol.lib.sum() / per_mol.n.sum()), 5)}
    for cls, sel, share in (("annotated", g.ann, 1 - S.Q), ("pubchem_only", ~g.ann, S.Q)):
        x = g[sel]
        f_pooled = float(x.lib.sum() / x.n.sum())
        with_lib = x[x.lib > 0]
        f_med = float((with_lib.lib / with_lib.n).median()) if len(with_lib) else float("nan")
        part = a_share if cls == "annotated" else 1 - a_share
        d = {"class_share_of_the_prior": round(share, 4), "candidates": int(x.n.sum()), "library_candidates": int(x.lib.sum()),
             "molecules": int(len(x)), "molecules_with_a_library_candidate": int(len(with_lib)),
             "f_pooled": round(f_pooled, 6), "f_median_over_molecules_with_one": round(f_med, 6), "weights": {}}
        for p in SHARES:
            p_k = min(p * part / share, 0.99)
            d["weights"][str(p)] = {"p_class": round(p_k, 4), "w": round(float(np.log(odds(p_k) / odds(f_med))), 4),
                                    "w_from_the_pooled_share": round(float(np.log(odds(p_k) / odds(f_pooled))), 4)}
        out["classes"][cls] = d
    # the registered form: the annotated class only, every library answer annotated (the premise "most library molecules are
    # annotated" taken for the answers; it does not hold for the candidates: a_share above), the PubChem-only class untouched
    f_med = out["classes"]["annotated"]["f_median_over_molecules_with_one"]
    out["annotated_only"] = {str(p): {"p_class": round(p / (1 - S.Q), 4), "w": round(float(np.log(odds(p / (1 - S.Q)) / odds(f_med))), 4)} for p in SHARES}
    out["rule"] = ("p_class = p * (the share of library-flagged candidates in the class) / (the class's share of the prior); f_class = the median, over "
                   "the molecules whose class holds a library candidate, of the share of the class's wrong candidates that carry the flag; "
                   "w_class = log(odds(p_class) / odds(f_class)): the flagged candidates of the class then hold p_class of the class's share in a "
                   "molecule at the median")
    (OUT / "derive.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def weights_for(p: float, form: str = "annotated") -> tuple[float, float]:
    """(w_annotated, w_pubchem_only): "annotated", the registered form (the annotated class only, every library answer
    annotated); "both", each class by the class mix of the library-flagged candidates."""
    d = json.loads((OUT / "derive.json").read_text())
    if form == "annotated":
        return d["annotated_only"][str(p)]["w"], 0.0
    c = d["classes"]
    return c["annotated"]["weights"][str(p)]["w"], c["pubchem_only"]["weights"][str(p)]["w"]


# ------------------------------------------------------------------------------------------------- the reading

class Lib:
    def __init__(self, ds: str, ms: pd.DataFrame):
        self.k = pd.read_parquet(OUT / f"{ds}_kept.parquet")
        self.c = pd.read_parquet(OUT / f"{ds}_counts.parquet")
        self.ms = ms
        self.surv = (ms.n_target_references_surviving.fillna(0) > 0)

    def answer_flag(self, cond: str, mol_ids) -> np.ndarray:
        if cond == "noref":
            return np.zeros(len(mol_ids), bool)
        return self.surv.reindex(mol_ids).fillna(False).to_numpy(bool)

    def score(self, cond: str, w_ann: float, w_pub: float, npflag: float = 0.0) -> np.ndarray:
        """The kept rows' new score: the default's plus the change of the class term (each class divided in proportion
        to exp(npflag * npf [annotated only] + w_class * lib)), the answer's flag by the condition."""
        k, c = self.k, self.c
        cl = np.where(c.lib.to_numpy(bool) & ~c.ans.to_numpy(bool), True, False)
        cl = np.where(c.ans.to_numpy(bool), self.answer_flag(cond, c.molecule_id.to_numpy()), cl)
        ann = c.ann.to_numpy(bool)
        f = np.where(ann, npflag * c.npf.to_numpy(float) + w_ann * cl, w_pub * cl)
        g = pd.DataFrame({"m": c.molecule_id.to_numpy(), "ann": ann, "e": c.n.to_numpy() * np.exp(f), "n": c.n.to_numpy()}).groupby(["m", "ann"])[["e", "n"]].sum()
        lme = np.log(g.e) - np.log(g.n)
        kl = np.where(k.is_answer.to_numpy(bool), self.answer_flag(cond, k.molecule_id.to_numpy()), k.lib.to_numpy(bool))
        kann = k.annotated.to_numpy(bool)
        fk = np.where(kann, npflag * k.npf.to_numpy(float) + w_ann * kl, w_pub * kl)
        d = fk - lme.reindex(pd.MultiIndex.from_arrays([k.molecule_id, kann])).to_numpy()
        d = np.where(np.isfinite(k.score.to_numpy()), np.nan_to_num(d), 0.0)
        return k.score.to_numpy() + d

    def rr(self, s: np.ndarray, cond: str) -> pd.Series:
        k = self.k.assign(ns=s)
        if cond == "noref":
            k = k.assign(promoted=k.promoted_noref, promoted_order=k.promoted_order_noref)
        k = k.sort_values(["molecule_id", "promoted", "promoted_order", "ns", "formula_rank", "rank"], ascending=[True, False, True, False, True, True])
        k["place"] = k.groupby("molecule_id").cumcount() + 1
        return H.rr(k[k.is_answer].groupby("molecule_id").place.min(), self.ms)

    def check(self, cond: str) -> int:
        got = self.rr(self.k.score.to_numpy(), cond)
        p = self.ms[f"place_{H.D}_{cond}"]
        want = (1 / p.where(p <= H.CUT)).fillna(0.0).where(self.ms.reachable, 0.0)
        return int((np.abs(got - want) > 1e-12).sum())


def variants() -> dict:
    out = {}
    for p in SHARES:
        out[f"library p={p}"] = (p, "annotated", 0.0)
        out[f"library p={p} + npflag"] = (p, "annotated", NPFLAG)
    out["library p=0.2, both classes"] = (0.2, "both", 0.0)
    return out


def develop(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    rec = {}
    data = {}
    for ds in ("enveda_natural_products", "public_natural_products"):
        ms = mols_of(st, ds)
        L = Lib(ds, ms)
        for cond in ("twins", "noref"):
            bad = L.check(cond)
            print(f"{ds} {cond}: the default reproduced, {bad} of {len(ms)} differ", flush=True)
            if bad:
                raise SystemExit("the harness does not reproduce the default")
        data[ds] = L
    for name, (p, form, npf) in {**variants(), "npflag alone": (None, None, NPFLAG)}.items():
        wa, wp = weights_for(p, form) if p is not None else (0.0, 0.0)
        rec[name] = {"w_annotated": wa, "w_pubchem_only": wp, "npflag": npf}
        for cond in ("twins", "noref"):
            diffs, surv = [], []
            for ds, L in data.items():
                base = L.rr(L.k.score.to_numpy(), cond)
                got = L.rr(L.score(cond, wa, wp, npf), cond)
                d = got - base
                rec[name][f"{ds} {cond}"] = H.mean_ci(d, rng)
                diffs.append(d)
                surv.append(L.surv.reindex(d.index).fillna(False))
            d, sv = pd.concat(diffs), pd.concat(surv)
            rec[name][f"pooled {cond}"] = H.mean_ci(d, rng)
            rec[name][f"pooled {cond}, answer with a surviving reference"] = H.mean_ci(d[sv.to_numpy()], rng)
            rec[name][f"_mean {cond} surv"] = float(d[sv.to_numpy()].mean())
            rec[name][f"_mean {cond}"] = float(d.mean())
        rec[name]["mix at 20 % with references"] = round(0.2 * rec[name]["_mean twins surv"] + 0.8 * rec[name]["_mean noref"], 4)
        r = rec[name]
        print(f"{name:26s} w_ann {wa:+.3f} w_pub {wp:+.3f}  twins {r['pooled twins']['mean']:+.4f} (surv {r['pooled twins, answer with a surviving reference']['mean']:+.4f}, "
              f"n {r['pooled twins, answer with a surviving reference']['n']})  noref {r['pooled noref']['mean']:+.4f} [{r['pooled noref']['lo']:+.4f}, {r['pooled noref']['hi']:+.4f}]  "
              f"mix20 {r['mix at 20 % with references']:+.4f}", flush=True)
    (OUT / "develop.json").write_text(json.dumps(rec, indent=1))


def rows_of(ms: pd.DataFrame, L: Lib) -> dict:
    stratum = ~ms.trained_on & ms.reachable & ms.noref
    surv = L.surv.reindex(ms.index).fillna(False)
    promoted_answer = L.k[L.k.is_answer & L.k.promoted].molecule_id.unique()
    not_promoted = ~ms.index.isin(promoted_answer)
    return {"whole dataset": np.ones(len(ms), bool), "never seen, no reference left (stratum)": stratum.to_numpy(),
            "key row: stratum, annotated answer": (stratum & ~ms.pubchem_only).to_numpy(), "stratum, PubChem-only answer": (stratum & ms.pubchem_only).to_numpy(),
            "answer with a surviving reference": surv.to_numpy(), "surviving reference, answer not promoted by the library rule": (surv & not_promoted).to_numpy()}


def guard(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    gm = mols_of(st, H.GUARD)
    L = Lib(H.GUARD, gm)
    print("guard: the default reproduced,", L.check("twins"), "differ", flush=True)
    base = L.rr(L.k.score.to_numpy(), "twins")
    out = {}
    for name, (p, form, npf) in variants().items():
        wa, wp = weights_for(p, form)
        d = L.rr(L.score("twins", wa, wp, npf), "twins") - base
        out[name] = {lab: H.mean_ci(d[sel.to_numpy()], rng) for lab, sel in (("annotated answers", ~gm.pubchem_only), ("PubChem-only answers", gm.pubchem_only),
                                                                              ("answer with a surviving reference", L.surv.reindex(gm.index).fillna(False)))}
        print(name, json.dumps({k: (v.get("mean"), v.get("lo"), v.get("hi"), v["n"]) for k, v in out[name].items()}), flush=True)
    (OUT / "guard.json").write_text(json.dumps(out, indent=1))


def external(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    out = {}
    for ds in H.EXT:
        ms = st[st.dataset == ds]
        L = Lib(ds, ms)
        bad = L.check("twins")
        print(f"{ds}: the default reproduced, {bad} of {len(ms)} differ", flush=True)
        if bad:
            raise SystemExit("the harness does not reproduce the default")
        base = L.rr(L.k.score.to_numpy(), "twins")
        rows = rows_of(ms, L)
        for name, (p, form, npf) in {**variants(), "npflag alone": (None, None, NPFLAG)}.items():
            wa, wp = weights_for(p, form) if p is not None else (0.0, 0.0)
            d = L.rr(L.score("twins", wa, wp, npf), "twins") - base
            o = out.setdefault(name, {"w_annotated": wa, "w_pubchem_only": wp, "npflag": npf})
            o[ds] = {lab: {"default": round(float(base[sel].mean()), 4), "variant": round(float((base + d)[sel].mean()), 4), "difference": H.mean_ci(d[sel], rng)}
                     for lab, sel in rows.items()}
            if ds == "casmi2022_transfer":
                key, pub = rows["key row: stratum, annotated answer"], rows["stratum, PubChem-only answer"]
                o["manager_regression"] = round(float(0.44 * d[key].mean() + 0.63 * d[pub].mean()), 4)
            print(f"{ds} {name}: " + "  ".join(f"{lab[:28]} {v['difference']['mean']:+.4f} [{v['difference']['lo']:+.4f}, {v['difference']['hi']:+.4f}] "
                                               f"({v['difference']['up']}/{v['difference']['down']}, n {v['difference']['n']})" for lab, v in o[ds].items()), flush=True)
    (OUT / "external.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    for n in ("derive", "develop", "guard", "external"):
        sub.add_parser(n)
    a = ap.parse_args()
    {"prepare": prepare, "derive": derive, "develop": develop, "guard": guard, "external": external}[a.cmd](a)


if __name__ == "__main__":
    main()
