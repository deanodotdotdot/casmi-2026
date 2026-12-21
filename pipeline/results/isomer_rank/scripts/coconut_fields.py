"""COCONUT's own per-compound fields as columns of the annotated class's division, on top of the set -npflag: the
second follow-up of pipeline/results/isomer_rank/annotated_subclass.md.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/coconut_fields.py table          # COCONUT's fields by key
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/coconut_fields.py composition    # answer-only / winner-only shares
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/coconut_fields.py develop        # the fit on the answers without a PubMed record

The table: data/coconut/coconut_csv-10-2026.csv read with pandas (nothing in data/ is executed). The join: the index's
key is the competition's identity key (the first InChIKey block of the stereo-free canonical tautomer, computed from the
SMILES); COCONUT's rows are joined by the first block of their standard InChIKey, which equals it unless RDKit's
canonical tautomer changes the InChI's connectivity. The share of in_coconut candidates matched is reported. A key held by
several COCONUT rows (stereoisomers) takes the union of their collections, organisms and DOIs, any CAS number, any
vendor-like synonym and the highest annotation level.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import annotated_subclass as A  # noqa: E402
import structure_prior as H  # noqa: E402

COCONUT = Path("/home/dean/mass-spec/data/coconut/coconut_csv-10-2026.csv")
OUT = ROOT / "build/coconut_fields"
RECORD = ROOT / "pipeline/results/isomer_rank/coconut_fields.json"
NPFLAG = float(np.log(30))
# a vendor-like synonym: catalogue numbers of compound vendors and screening libraries (AKos, MDL numbers of catalogue
# compounds, MedChemExpress, ChemScene, Vitas-M, the NIH screening library)
VENDOR = re.compile(r"^(AKOS\d{6,}|MFCD\d{8}|HY-[A-Z]?\d+[A-Z]?|CS-\d{4,}|STK\d{6}|SMR\d{6}|MLS\d{9})$")
VENDOR_COLLECTIONS = {"InterBioScreen Ltd", "AnalytiCon Discovery NPs", "PhytoLab phyproof® Reference Substances", "Specs Natural Products",
                      "Indofine Chemical Company"}  # the collections that are vendors' catalogues
NAMED = {"vendor_coll": VENDOR_COLLECTIONS, "phytolab": {"PhytoLab phyproof® Reference Substances"},
         "spectra_coll": {"GNPS (Global Natural Products Social Molecular Networking)", "ReSpect", "Spektraris NMR"}}  # spectral collections: a library flag
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "casmi2022_transfer", "casmi2017", H.GUARD)


def split(s) -> list[str]:
    return [x for x in str(s).split("|") if x and x != "nan"] if isinstance(s, str) else []


def table(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cols = ["identifier", "standard_inchi_key", "annotation_level", "organisms", "collections", "dois", "synonyms", "cas", "contains_sugar",
            "np_classifier_pathway"]
    d = pd.read_csv(COCONUT, usecols=cols, dtype=str, keep_default_na=False)
    print(f"{len(d):,} COCONUT rows read in {time.time() - t0:.0f} s", flush=True)
    d["key"] = d.standard_inchi_key.str.slice(0, 14)
    d = d[d.key.str.len() == 14]
    coll = d.collections.map(split)
    counts = pd.Series([c for cs in coll for c in set(cs)]).value_counts()
    counts.to_csv(OUT / "collections.csv", header=["rows"])
    d["vendor"] = d.synonyms.map(lambda s: any(VENDOR.match(x.strip()) for x in split(s)))
    d["cas"] = d.cas.str.strip().ne("")
    d["level"] = pd.to_numeric(d.annotation_level, errors="coerce").fillna(0)
    d["sugar"] = d.contains_sugar.str.lower().eq("true")
    g = pd.DataFrame({"key": d.key, "coll": coll, "org": d.organisms.map(lambda s: set(split(s))), "doi": d.dois.map(lambda s: set(split(s)))})
    agg = g.groupby("key").agg(coll=("coll", lambda x: set().union(*map(set, x))), org=("org", lambda x: set().union(*x)), doi=("doi", lambda x: set().union(*x)))
    out = pd.DataFrame({"key": agg.index, "n_collections": agg.coll.map(len).to_numpy(), "n_organisms": agg.org.map(len).to_numpy(),
                        "n_dois": agg.doi.map(len).to_numpy()})
    top = list(counts.index[:12])
    for i, c in enumerate(top):
        out[f"coll_{i}"] = agg.coll.map(lambda s, c=c: c in s).to_numpy()
    for name, members in NAMED.items():
        out[name] = agg.coll.map(lambda s, m=members: bool(s & m)).to_numpy()
    flags = d.groupby("key").agg(cas=("cas", "any"), vendor=("vendor", "any"), level=("level", "max"), sugar=("sugar", "any"),
                                 rows=("identifier", "size"))
    out = out.merge(flags, left_on="key", right_index=True)
    out.to_parquet(OUT / "coconut_by_key.parquet")
    meta = {"rows": int(len(d)), "keys": int(len(out)), "collections": {c: int(n) for c, n in counts.items()}, "top_collections": top,
            "vendor_rule": VENDOR.pattern, "vendor_rows": int(d.vendor.sum()), "cas_rows": int(d.cas.sum()),
            "annotation_level": {str(k): int(v) for k, v in d.level.value_counts().sort_index().items()}, "seconds": round(time.time() - t0, 1)}
    (OUT / "table.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "collections"}, indent=1))
    print(counts.head(40).to_string())


# -------------------------------------------------------------------------------------------- the binary columns

def columns(t: pd.DataFrame, top: list[str]) -> pd.DataFrame:
    """The binary columns of a candidate from COCONUT's fields (0 where the key is not in COCONUT)."""
    f = pd.DataFrame(index=t.index)
    f["coll2"] = (t.n_collections >= 2).astype(float)
    f["coll3"] = (t.n_collections >= 3).astype(float)
    f["coll5"] = (t.n_collections >= 5).astype(float)
    f["cas"] = t.cas.astype(float)
    f["vendor"] = t.vendor.astype(float)
    f["level4"] = (t.level >= 4).astype(float)
    f["doi"] = (t.n_dois >= 1).astype(float)
    f["org2"] = (t.n_organisms >= 2).astype(float)
    f["sugar"] = t.sugar.astype(float)
    for i, c in enumerate(top):
        f[f"coll_{i}"] = t[f"coll_{i}"].astype(float)
    for name in NAMED:
        f[name] = t[name].astype(float)
    f["obtainable"] = (t.vendor.astype(bool) | t.vendor_coll.astype(bool)).astype(float)
    f["coll2_and_obtainable"] = ((t.n_collections >= 2) & (t.vendor.astype(bool) | t.vendor_coll.astype(bool))).astype(float)
    return f.fillna(0.0)


def by_key() -> tuple[pd.DataFrame, list[str]]:
    c = pd.read_parquet(OUT / "coconut_by_key.parquet")
    top = json.loads((OUT / "table.json").read_text())["top_collections"]
    f = columns(c.fillna({"cas": False, "vendor": False, "sugar": False}), top)
    f.insert(0, "key", c.key.to_numpy())
    return f.assign(in_table=1.0), top


def attach(t: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """The table's columns by key on the rows of t (0 where not in COCONUT's table)."""
    x = t[["key"]].merge(f, on="key", how="left")
    cols = [c for c in f.columns if c != "key"]
    return pd.concat([t.reset_index(drop=True), x[cols].fillna(0.0).reset_index(drop=True)], axis=1)


def match(a) -> None:
    """The share of in_coconut candidates (annotated tables) whose key is in COCONUT's table, per dataset."""
    f, _ = by_key()
    keys = set(f.key)
    out = {}
    for ds in DATASETS:
        an = pd.read_parquet(A.OUT / f"{ds}_annotated.parquet", columns=["molecule_id", "key", "coco"])
        co = an[an.coco == 1]
        out[ds] = {"in_coconut_candidates": int(len(co)), "matched": round(float(co.key.isin(keys).mean()), 4),
                   "not_in_coconut_but_in_the_table": int((~an.coco.astype(bool) & an.key.isin(keys)).sum())}
        print(ds, out[ds], flush=True)
    (OUT / "match.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------- composition

def pairs(ds: str, ms: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Per molecule whose answer is at places 2 to 100 of the default's kept list (library off, by the default's
    score): the answer's and the first-placed annotated candidate's columns."""
    k = pd.read_parquet(A.OUT / f"{ds}_kept.parquet")
    k = k[k.molecule_id.isin(ms.index) & np.isfinite(k.score)]
    k = k.sort_values(["molecule_id", "score", "formula_rank", "rank"], ascending=[True, False, True, True])
    k["pos"] = k.groupby("molecule_id").cumcount() + 1
    ans = k[k.is_answer].drop_duplicates("molecule_id").set_index("molecule_id")
    ans = ans[(ans.pos >= 2) & (ans.pos <= 100) & ans.annotated]
    w = k[k.annotated & ~k.is_answer].drop_duplicates("molecule_id").set_index("molecule_id")
    w = w[w.index.isin(ans.index)]
    w = w[w.pos < ans.pos.reindex(w.index)]  # the first annotated candidate placed above the answer
    a_ = attach(ans.loc[w.index].reset_index()[["molecule_id", "key", "npf"]], f).set_index("molecule_id")
    w_ = attach(w.reset_index()[["molecule_id", "key", "npf"]], f).set_index("molecule_id")
    return a_.join(w_, lsuffix="_a", rsuffix="_w")


def composition(a) -> None:
    st = H.strata()
    f, top = by_key()
    cols = [c for c in f.columns if c != "key"]
    pops = {}
    dev = []
    for ds in H.DEV:
        ms = st[(st.dataset == ds) & st.fold.isin(H.FOLDS) & ~st.trained_on]
        dev.append(pairs(ds, ms[ms.pm == "0"], f))
    pops["development answers without a PubMed record"] = pd.concat(dev)
    c = st[st.dataset == "casmi2022_transfer"]
    key = c[~c.trained_on & c.reachable & c.noref & ~c.pubchem_only]
    pops["CASMI 2022 transfer key row"] = pairs("casmi2022_transfer", key, f)
    out = {"columns": {c: (top[int(c[5:])] if c.startswith("coll_") else c) for c in cols}, "populations": {}}
    for name, p in pops.items():
        both_np = (p.in_table_a == 1) & (p.in_table_w == 1)  # both keys found in COCONUT's table
        r = {"pairs": int(len(p)), "pairs_both_in_the_table": int(both_np.sum()), "answer_in_the_table": round(float(p.in_table_a.mean()), 3),
             "winner_in_the_table": round(float(p.in_table_w.mean()), 3), "both_flagged": round(float(((p.npf_a == 1) & (p.npf_w == 1)).mean()), 3)}
        for col in cols:
            ao = ((p[f"{col}_a"] == 1) & (p[f"{col}_w"] == 0))
            wo = ((p[f"{col}_a"] == 0) & (p[f"{col}_w"] == 1))
            r[col] = {"answer_only": round(float(ao.mean()), 3), "winner_only": round(float(wo.mean()), 3),
                      "answer_only_both_in_the_table": round(float(ao[both_np].mean()), 3) if both_np.any() else None,
                      "winner_only_both_in_the_table": round(float(wo[both_np].mean()), 3) if both_np.any() else None}
        out["populations"][name] = r
    cols = [c for c in cols if c != "in_table"]
    favour = [c for c in cols if all(out["populations"][n][c]["answer_only"] > out["populations"][n][c]["winner_only"] for n in pops)]
    out["favour_the_answer_in_both_both_in_the_table"] = [c for c in cols if all(
        out["populations"][n][c]["answer_only_both_in_the_table"] > out["populations"][n][c]["winner_only_both_in_the_table"] for n in pops)]
    out["favour_the_answer_in_both"] = favour
    (OUT / "composition.json").write_text(json.dumps(out, indent=1))
    names = list(pops)
    print(json.dumps({n: {k: v for k, v in out["populations"][n].items() if not isinstance(v, dict)} for n in names}))
    for col in cols:
        print(f"{out['columns'][col][:40]:40s} " + "   ".join(
            f"{out['populations'][n][col]['answer_only']:.3f}/{out['populations'][n][col]['winner_only']:.3f} "
            f"(in table {out['populations'][n][col]['answer_only_both_in_the_table']:.3f}/{out['populations'][n][col]['winner_only_both_in_the_table']:.3f})" for n in names)
              + ("   BOTH" if col in favour else "") + ("   BOTH-IN-TABLE" if col in out["favour_the_answer_in_both_both_in_the_table"] else ""))


CANDIDATES = {"coll2": ("coll2",), "coll3": ("coll3",), "vendor": ("vendor",), "obtainable": ("obtainable",), "Super Natural II": ("coll_0",),
              "Supernatural3": ("coll_2",), "ZINC NP": ("coll_4",), "coll2+obtainable": ("coll2", "obtainable")}
CAPS = ("3", "10", "30", "none")
LAST = {"coll2 AND obtainable": ("coll2_and_obtainable",)}  # the last reading's single variant (cap 3), its rule in the record
PMS = ("0", "1-9", "10-99", "100+")


def with_columns(d: "A.Data", f: pd.DataFrame) -> "A.Data":
    cols = [c for c in f.columns if c != "key"]
    xk = d.k[["key"]].merge(f, on="key", how="left")[cols].fillna(0.0)
    xa = d.a[["key"]].merge(f, on="key", how="left")[cols].fillna(0.0)
    for c in cols:
        d.k[c] = xk[c].to_numpy()
        d.a[c] = xa[c].to_numpy()
    return d


def offset_copy(d: "A.Data") -> "A.Data":
    """The same rows with the offset the default's score + log 30 * npflag (inside the annotated class npflag's division is
    that, a constant per molecule apart)."""
    import copy
    e = copy.copy(d)
    e.k = d.k.assign(score=d.k.score + NPFLAG * d.k.npf)
    return e


def develop(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    f, top = by_key()
    data = {}
    for ds in H.DEV:
        ms = st[(st.dataset == ds) & st.fold.isin(H.FOLDS) & ~st.trained_on]
        data[ds] = (with_columns(A.Data(ds, ms), f), ms)
    allm = pd.concat([m for _, m in data.values()])
    newcols = sorted({c for v in (*CANDIDATES.values(), *LAST.values()) for c in v})
    A.BIN = tuple(A.BIN) + tuple(newcols)  # the cap bounds these weights too
    fold_of = {ds: d.k.molecule_id.map(ms.fold).to_numpy() for ds, (d, ms) in data.items()}
    base = pd.concat([A.baseline_rr(d, ms) for d, ms in data.values()])
    npf = pd.concat([H.rr(H.places(d.k, d.k.score.to_numpy() + d.delta(("npf",), [NPFLAG])), ms) for d, ms in data.values()])
    wmol = (allm.pm == "0").astype(float)
    # the pseudo-PubChem-only view (structure_prior.Full: Enveda natural products and Public natural products)
    full = {}
    if not a.no_pseudo:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
        for ds in ("enveda_natural_products", "public_natural_products"):
            ms = data[ds][1]
            fu = H.Full(ds, ms)
            keys = pq.read_table(H.CAPTURE / f"{ds}_all.parquet", columns=["molecule_id", "key"], filters=pc.field("molecule_id").isin(list(ms.index))).to_pandas()
            c = pq.read_table(H.RUNS / ds / H.VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "in_coconut", "in_taxonomy"],
                              filters=pc.field("molecule_id").isin(list(ms.index))).to_pandas().drop_duplicates(["molecule_id", "key"])
            c["npf"] = (c.in_coconut.fillna(False) | c.in_taxonomy.fillna(False)).astype(float)
            x = keys.merge(c[["molecule_id", "key", "npf"]], on=["molecule_id", "key"], how="left").fillna({"npf": 0.0})
            x = attach(x, f)
            fu.np = NPFLAG * x.npf.to_numpy(np.float64)
            p0 = fu.read(True, "B", 1.0, 0.0)["rr"]
            full[ds] = (fu, x, p0, fu.read(True, "default")["rr"])
            print(f"{ds}: pseudo view, npflag against the default {np.mean(p0 - full[ds][3]):+.4f}", flush=True)
    rec = {"against": "npflag alone (the set -npflag), and the default", "npflag_vs_default": H.mean_ci(npf - base, rng), "variants": {}}
    variants = LAST if a.last else CANDIDATES
    for name, cols in variants.items():
        for cap in (("3",) if a.last else CAPS):
            byf = {k: A.fit([(offset_copy(d), fold_of[ds] != k) for ds, (d, _) in data.items()], cols, cap, wmol) for k in H.FOLDS}
            full_w = A.fit([(offset_copy(d), np.ones(len(d.k), bool)) for d, _ in data.values()], cols, cap, wmol)
            new = []
            for ds, (d, ms) in data.items():
                fold_m = pd.Series(d.ids).map(ms.fold).to_numpy()
                beta = np.zeros((d.m, 1 + len(cols)))
                beta[:, 0] = NPFLAG
                for k in H.FOLDS:
                    beta[fold_m == k, 1:] = byf[k]
                new.append(H.rr(H.places(d.k, d.k.score.to_numpy() + d.delta(("npf",) + cols, beta)), ms))
            got = pd.concat(new)
            dn, dd = got - npf, got - base
            W = np.array([byf[k] for k in H.FOLDS])
            r = {"columns": list(cols), "cap": cap, "weights_all_folds": [round(float(x), 4) for x in full_w],
                 "weights_fold_range": [[round(float(W[:, j].min()), 4), round(float(W[:, j].max()), 4)] for j in range(len(cols))],
                 "vs_npflag": {"pooled": H.mean_ci(dn, rng), **{pm: H.mean_ci(dn[allm.pm.reindex(dn.index) == pm], rng) for pm in PMS},
                               **{ds: H.mean_ci(dn[allm.dataset.reindex(dn.index) == ds], rng) for ds in H.DEV}},
                 "vs_default": {"pooled": H.mean_ci(dd, rng), **{pm: H.mean_ci(dd[allm.pm.reindex(dd.index) == pm], rng) for pm in PMS}},
                 "_pm0": float(dn[allm.pm.reindex(dn.index) == "0"].mean()), "_pooled": float(dn.mean())}
            if full:
                ps = []
                for ds, (fu, x, p0, pdef) in full.items():
                    ms = data[ds][1]
                    fold_m = pd.Series(fu.mol_ids).map(ms.fold).to_numpy()
                    wrow = np.zeros((len(x), len(cols)))
                    for k in H.FOLDS:
                        sel = fold_m[fu.mol] == k
                        wrow[sel] = byf[k]
                    fu.np = NPFLAG * x.npf.to_numpy(np.float64) + (x[list(cols)].to_numpy(np.float64) * wrow).sum(1)
                    ps.append(fu.read(True, "B", 1.0, 0.0)["rr"] - p0)
                r["pseudo_vs_npflag"] = H.mean_ci(np.concatenate(ps), rng)
            rec["variants"][f"{name}|cap{cap}"] = r
            v = r["vs_npflag"]
            print(f"{name:18s} cap {cap:4s} w={r['weights_all_folds']} range={r['weights_fold_range']}  vs npflag: pooled {v['pooled']['mean']:+.4f} "
                  f"[{v['pooled']['lo']:+.4f}, {v['pooled']['hi']:+.4f}] ({v['pooled']['up']}/{v['pooled']['down']})  "
                  + " ".join(f"{pm}:{v[pm]['mean']:+.4f}" for pm in PMS)
                  + (f"  pseudo {r['pseudo_vs_npflag']['mean']:+.4f} [{r['pseudo_vs_npflag']['lo']:+.4f}, {r['pseudo_vs_npflag']['hi']:+.4f}]" if full else ""), flush=True)
    (OUT / ("develop_last.json" if a.last else "develop.json")).write_text(json.dumps(rec, indent=1))


def choose(a) -> None:
    rec = json.loads((OUT / "develop.json").read_text())["variants"]
    ok = {k: v for k, v in rec.items() if v["_pooled"] >= 0 and v.get("pseudo_vs_npflag", {"hi": 1})["hi"] >= 0}
    best = max(v["_pm0"] for v in ok.values())
    out = {"best_on_answers_without_a_pubmed_record": round(best, 6), "excluded": sorted(set(rec) - set(ok))}
    if best <= 0:
        out["chosen"] = None
    else:
        tied = {k: v for k, v in ok.items() if v["_pm0"] >= best - 0.001}
        fewest = min(len(v["columns"]) for v in tied.values())
        tied = {k: v for k, v in tied.items() if len(v["columns"]) == fewest}
        capv = {"3": 3, "10": 10, "30": 30, "none": 1e9}
        out["tied"] = {k: {"pm0": round(v["_pm0"], 6), "pooled": round(v["_pooled"], 6)} for k, v in tied.items()}
        out["chosen"] = sorted(tied, key=lambda k: (-round(tied[k]["_pooled"], 6), capv[tied[k]["cap"]]))[0]
        out["columns"] = tied[out["chosen"]]["columns"]
    (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


LAST_RUN = False


def chosen_weights(st, data) -> tuple[tuple, np.ndarray]:
    if LAST_RUN:
        v = json.loads((OUT / "develop_last.json").read_text())["variants"]["coll2 AND obtainable|cap3"]
        return tuple(v["columns"]), np.array(v["weights_all_folds"])
    ch = json.loads((OUT / "choice.json").read_text())
    v = json.loads((OUT / "develop.json").read_text())["variants"][ch["chosen"]]
    return tuple(v["columns"]), np.array(v["weights_all_folds"])


def guard(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    f, _ = by_key()
    cols, w = chosen_weights(st, None)
    gm = H.guard_mols(st)
    d = with_columns(A.Data(H.GUARD, gm), f)
    base = A.baseline_rr(d, gm)
    npf = H.rr(H.places(d.k, d.k.score.to_numpy() + d.delta(("npf",), [NPFLAG])), gm)
    got = H.rr(H.places(d.k, d.k.score.to_numpy() + d.delta(("npf",) + cols, np.r_[NPFLAG, w])), gm)
    out = {"columns": list(cols), "weights": w.tolist()}
    for lab, sel in (("annotated answers", ~gm.pubchem_only), ("PubChem-only answers", gm.pubchem_only)):
        sel = sel.to_numpy()
        out[lab] = {"vs_default": H.mean_ci((got - base)[sel], rng), "vs_npflag": H.mean_ci((got - npf)[sel], rng)}
        print(lab, json.dumps(out[lab]), flush=True)
    (OUT / ("guard_last.json" if LAST_RUN else "guard.json")).write_text(json.dumps(out, indent=1))


def external(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    f, _ = by_key()
    cols, w = chosen_weights(st, None)
    print("columns", cols, "weights", w, flush=True)
    out = {"columns": list(cols), "weights": w.tolist(), "rows": {}}
    for ds in H.EXT:
        ms = st[st.dataset == ds]
        d = with_columns(A.Data(ds, ms), f)
        base = A.baseline_rr(d, ms)
        npf = H.rr(H.places(d.k, d.k.score.to_numpy() + d.delta(("npf",), [NPFLAG])), ms)
        got = H.rr(H.places(d.k, d.k.score.to_numpy() + d.delta(("npf",) + cols, np.r_[NPFLAG, w])), ms)
        stratum = ~ms.trained_on & ms.reachable & ms.noref
        rows = {"whole dataset": np.ones(len(ms), bool), "never seen, no reference left (stratum)": stratum.to_numpy(),
                "key row: stratum, annotated answer": (stratum & ~ms.pubchem_only).to_numpy(), "stratum, PubChem-only answer": (stratum & ms.pubchem_only).to_numpy()}
        out["rows"][ds] = {}
        for lab, sel in rows.items():
            o = {"default": round(float(base[sel].mean()), 4), "npflag": round(float(npf[sel].mean()), 4), "variant": round(float(got[sel].mean()), 4),
                 "vs_default": H.mean_ci((got - base)[sel], rng), "vs_npflag": H.mean_ci((got - npf)[sel], rng)}
            out["rows"][ds][lab] = o
            print(f"{ds[:10]} {lab:42s} n={sel.sum():4d} {o['default']:.4f} / npflag {o['npflag']:.4f} -> {o['variant']:.4f}  vs default "
                  f"{o['vs_default']['mean']:+.4f} [{o['vs_default']['lo']:+.4f}, {o['vs_default']['hi']:+.4f}] ({o['vs_default']['up']}/{o['vs_default']['down']})  "
                  f"vs npflag {o['vs_npflag']['mean']:+.4f} [{o['vs_npflag']['lo']:+.4f}, {o['vs_npflag']['hi']:+.4f}] ({o['vs_npflag']['up']}/{o['vs_npflag']['down']})", flush=True)
        if ds == "casmi2022_transfer":
            r = out["rows"][ds]
            k, p = r["key row: stratum, annotated answer"], r["stratum, PubChem-only answer"]
            out["forecasts"] = {"key_row_rule_vs_default": [round(0.26 * k["vs_default"]["mean"], 4), round(0.57 * k["vs_default"]["mean"], 4)],
                                "manager_regression_vs_default": round(0.44 * k["vs_default"]["mean"] + 0.63 * p["vs_default"]["mean"], 4),
                                "manager_regression_vs_npflag": round(0.44 * k["vs_npflag"]["mean"] + 0.63 * p["vs_npflag"]["mean"], 4)}
            print(json.dumps(out["forecasts"]), flush=True)
    (OUT / ("external_last.json" if LAST_RUN else "external.json")).write_text(json.dumps(out, indent=1))


NEW_SET = "ranker-glacier-fragments-analogues-npflag-obtainable"


def obtainable_table(a) -> None:
    """The table the stage reads: every key COCONUT holds in two or more collections that a vendor sells (this
    checkout's build/isomer_rank/coconut_obtainable.parquet; the main checkout's build would hold the shared one)."""
    from pipeline import paths
    from pipeline.isomer_rank import annotation_kind as AK
    f, _ = by_key()
    keys = f.key[f.coll2_and_obtainable == 1].sort_values().reset_index(drop=True)
    out = paths.OUT / AK.TABLE
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"key": keys}).to_parquet(out, index=False)
    print(f"wrote {out}: {len(keys):,} keys, {out.stat().st_size:,} bytes")


def write_set(a) -> None:
    """weight_sets/<NEW_SET>.json: the set -npflag's block (the default's and npflag) and npobt, the last reading's weight
    from the record. No number is typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    r = json.loads(RECORD.read_text())
    v = r["last_reading"]["development"]["variants"]["coll2 AND obtainable|cap3"]
    if v["columns"] != ["coll2_and_obtainable"] or r["last_reading"]["external"]["columns"] != ["coll2_and_obtainable"]:
        raise SystemExit("the record's last reading is not the column 2+ collections AND obtainable")
    w = float(np.log(3)) if abs(v["weights_all_folds"][0] - np.log(3)) < 1e-3 else float(v["weights_all_folds"][0])
    base = json.loads(W.set_file("ranker-glacier-fragments-analogues-npflag").read_text())
    block = {k: x for k, x in base.items() if k != "provenance"}
    block["npobt"] = w
    block["provenance"] = {
        "fitted_by": ("pipeline/results/isomer_rank/scripts/coconut_fields.py develop --last: the conditional log-likelihood of the answer among its "
                      "molecule's annotated kept candidates, npflag fixed, the development answers without a PubMed record, every fold; at its cap, log 3"),
        "written_by": "pipeline/results/isomer_rank/scripts/coconut_fields.py write-set (from the record: no number typed)",
        "record": str(RECORD.relative_to(ROOT)), "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "the_npflag_set": "every other entry is ranker-glacier-fragments-analogues-npflag's own block, which is the default's and npflag",
        "table": "build inputs' isomer_rank/coconut_obtainable.parquet (coconut_fields.py obtainable-table)",
        "rule": "pipeline/isomer_rank/annotation_kind.py OBTAINABLE_RULE", "decision": "not the default: a candidate set (pipeline/results/isomer_rank/annotated_subclass.md)"}
    W.set_file(NEW_SET).write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {W.set_file(NEW_SET)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("table", "match", "composition"):
        sub.add_parser(n)
    p = sub.add_parser("develop")
    p.add_argument("--no-pseudo", action="store_true")
    p.add_argument("--last", action="store_true")
    sub.add_parser("obtainable-table")
    sub.add_parser("diagnostic")
    sub.add_parser("write-set")
    for n in ("choose", "guard", "external"):
        q = sub.add_parser(n)
        q.add_argument("--last", action="store_true")
    a = ap.parse_args()
    global LAST_RUN
    LAST_RUN = bool(getattr(a, "last", False))
    {"table": table, "match": match, "composition": composition, "develop": develop, "choose": choose, "guard": guard, "external": external,
     "obtainable-table": obtainable_table, "write-set": write_set, "diagnostic": lambda a: diagnostic()}[a.cmd](a)



# ------------------------------------- the diagnostic made after the last reading: the AnalytiCon collection's share

ANALYTICON = "AnalytiCon Discovery NPs"


def diagnostic() -> None:
    """How much of the column '2+ collections AND obtainable' reaches CASMI 2022 transfer's answers through the
    AnalytiCon collection (CASMI 2022's natural products were bought from AnalytiCon), and the reading with that collection
    not counted as a vendor (same weight, log 3). Made after the reading; not a choice."""
    st = H.strata()
    rng = np.random.default_rng(0)
    d = pd.read_csv(COCONUT, usecols=["standard_inchi_key", "collections"], dtype=str, keep_default_na=False)
    d["key"] = d.standard_inchi_key.str.slice(0, 14)
    d["ana"] = d.collections.map(lambda s: ANALYTICON in split(s))
    d["other_vc"] = d.collections.map(lambda s: bool(set(split(s)) & (VENDOR_COLLECTIONS - {ANALYTICON})))
    g = d.groupby("key").agg(ana=("ana", "any"), other_vc=("other_vc", "any"))
    c = pd.read_parquet(OUT / "coconut_by_key.parquet").set_index("key")
    c = c.join(g)
    coll2 = c.n_collections >= 2
    t = pd.DataFrame({"key": c.index, "flag": (coll2 & (c.vendor | c.vendor_coll)).astype(float).to_numpy(),
                      "flag_noA": (coll2 & (c.vendor | c.other_vc)).astype(float).to_numpy(),
                      "via_synonym": (coll2 & c.vendor).astype(float).to_numpy(), "via_other_vendor_coll": (coll2 & c.other_vc).astype(float).to_numpy(),
                      "via_analyticon": (coll2 & c.ana).astype(float).to_numpy()})
    out = {"keys_with_the_flag": int(t.flag.sum()), "keys_without_analyticon": int(t.flag_noA.sum()), "counts": {}, "readings": {}}

    def count(keys: pd.Series) -> dict:
        x = pd.DataFrame({"key": keys.to_numpy()}).merge(t, on="key", how="left").fillna(0.0)
        f = x.flag == 1
        return {"n": int(len(x)), "flag": int(f.sum()), "only_because_of_analyticon": int((f & (x.flag_noA == 0)).sum()),
                "through_a_vendor_synonym": int((f & (x.via_synonym == 1)).sum()), "through_another_vendor_collection": int((f & (x.via_other_vendor_coll == 1)).sum()),
                "in_the_analyticon_collection": int((f & (x.via_analyticon == 1)).sum())}

    m = st[st.dataset == "casmi2022_transfer"]
    key = m[~m.trained_on & m.reachable & m.noref & ~m.pubchem_only]
    ans = catalog_answers("casmi2022_transfer", key.index)
    out["counts"]["CASMI 2022 transfer key row: answers"] = count(ans)
    f0, _ = by_key()
    p = pairs("casmi2022_transfer", key, f0)
    out["counts"]["CASMI 2022 transfer key row: first-placed annotated rival (answer at places 2 to 100)"] = count(p.key_w)
    out["counts"]["CASMI 2022 transfer key row: the answers of those pairs"] = count(p.key_a)
    devm = st[st.dataset.isin(H.DEV) & st.fold.isin(H.FOLDS) & ~st.trained_on & (st.pm == "0")]
    out["counts"]["development answers without a PubMed record"] = count(pd.concat([catalog_answers(ds, devm.index[devm.dataset == ds]) for ds in H.DEV]))
    dp = pd.concat([pairs(ds, devm[devm.dataset == ds], f0) for ds in H.DEV])
    out["counts"]["development, no PubMed record: first-placed annotated rival"] = count(dp.key_w)
    for k, v in out["counts"].items():
        print(k, v, flush=True)
    W = float(np.log(3))
    tab = t[["key", "flag", "flag_noA"]]
    for ds in (*H.DEV, *H.EXT):
        ms = st[st.dataset == ds]
        if ds in H.DEV:
            ms = ms[ms.fold.isin(H.FOLDS) & ~ms.trained_on]
        dd = with_columns(A.Data(ds, ms), tab)
        base = A.baseline_rr(dd, ms)
        npf = H.rr(H.places(dd.k, dd.k.score.to_numpy() + dd.delta(("npf",), [NPFLAG])), ms)
        res = {}
        for col in ("flag", "flag_noA"):
            res[col] = H.rr(H.places(dd.k, dd.k.score.to_numpy() + dd.delta(("npf", col), np.array([NPFLAG, W]))), ms)
        out["readings"][ds] = {"ms": ms, "base": base, "npf": npf, **res}
    rec = {}
    for ds in H.EXT:
        r = out["readings"][ds]
        ms = r["ms"]
        stratum = ~ms.trained_on & ms.reachable & ms.noref
        rows = {"whole dataset": np.ones(len(ms), bool), "key row": (stratum & ~ms.pubchem_only).to_numpy(), "PubChem-only row": (stratum & ms.pubchem_only).to_numpy()}
        for lab, sel in rows.items():
            for col in ("flag", "flag_noA"):
                rec[f"{ds} | {lab} | {col}"] = {"vs_default": H.mean_ci((r[col] - r["base"])[sel], rng), "vs_npflag": H.mean_ci((r[col] - r["npf"])[sel], rng)}
    dv = [out["readings"][ds] for ds in H.DEV]
    for col in ("flag", "flag_noA"):
        dn = pd.concat([x[col] - x["npf"] for x in dv])
        db = pd.concat([x[col] - x["base"] for x in dv])
        pm = pd.concat([x["ms"].pm for x in dv]).reindex(dn.index)
        rec[f"development | pooled | {col}"] = {"vs_default": H.mean_ci(db, rng), "vs_npflag": H.mean_ci(dn, rng)}
        rec[f"development | no PubMed record | {col}"] = {"vs_default": H.mean_ci(db[pm == "0"], rng), "vs_npflag": H.mean_ci(dn[pm == "0"], rng)}
    for k, v in rec.items():
        a, b = v["vs_default"], v["vs_npflag"]
        print(f"{k:58s} vs default {a['mean']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}] ({a['up']}/{a['down']})  vs npflag {b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] ({b['up']}/{b['down']})", flush=True)
    del out["readings"]
    out["rows"] = rec
    (OUT / "diagnostic_analyticon.json").write_text(json.dumps(out, indent=1))


def catalog_answers(ds: str, ids) -> pd.Series:
    from pipeline.evaluation import catalog
    a = catalog.answers(ds)
    a = a[a.case_id.isin(list(ids))].drop_duplicates("case_id")
    return a.metric_key


if __name__ == "__main__":
    main()
