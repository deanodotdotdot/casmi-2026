"""The annotated class's share divided by the kind of annotation a candidate has: the experiment of
pipeline/results/isomer_rank/annotated_subclass.md.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py prepare      # the tables (needs build/structure_prior)
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py develop      # the development reading
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py guard --variant KEY
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/annotated_subclass.py external --variant KEY   # once

The form (the class-share form of structure_prior.md's follow-up, inside the annotated class only): the annotated class
keeps its two thirds of the prior, and divides them among the molecule's annotated candidates in proportion to
exp(sum of w_j * x_j(c)), x_j binary columns of the candidate's sources (and, as a second factor, w_np * its
natural-product-likeness); the PubChem-only class keeps its third, divided equally as before. The change of an annotated
candidate's prior is f(c) - log(mean over the molecule's annotated candidates of exp(f)); a PubChem-only candidate's is 0.

It builds on the harness of branch exp-structure-prior (scripts/structure_prior.py, imported): its kept-100 tables of
the default set's library-off runs (build/structure_prior/<dataset>.parquet, the default reproduced exactly) and every
candidate's natural-product-likeness (build/structure_prior/np_all/). This script adds each candidate's source flags,
n_taxa and PubMed count from the isomer stage's candidates, and the annotated class's normaliser over every annotated
candidate of the molecule (the guard's: the sample of np_all, each candidate standing for its share of the class).

The fit: the conditional log-likelihood of the answer among its molecule's annotated kept candidates (the class term
cancels inside the class; the default's score the offset), L2 1e-4, the binary weights bounded by a cap
(log 3, log 10, log 30, or 15: "none"), cross-fitted over folds 0 to 4 on the never-seen development molecules, each
molecule weighted flat, by whether its answer has no PubMed record (pm0: only those), or to CASMI 2022 transfer's
documentation mix (mix).
"""
from __future__ import annotations

import argparse
import itertools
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
from scipy.optimize import minimize  # noqa: E402

import structure_prior as H  # noqa: E402  (the other branch's harness)
from pipeline.isomer_rank import score as S  # noqa: E402

OUT = ROOT / "build/annotated_subclass"
RECORD = ROOT / "pipeline/results/isomer_rank/annotated_subclass.json"
DEV, EXT, GUARD, FOLDS = H.DEV, H.EXT, H.GUARD, H.FOLDS
L2 = 1e-4
BIN = ("coco", "tax", "npf", "other", "taxpos")  # the binary columns (the cap bounds their weights)
COLS = {"coco": "in_coconut", "tax": "in_taxonomy", "npf": "in_coconut or in_taxonomy", "other": "annotated by other flags only (neither)",
        "taxpos": "n_taxa > 0 (in the index the same as in_taxonomy on every candidate read, so not run apart)", "ltaxa": "log1p(n_taxa) (control: a count)", "lpmid": "log1p(pmid_count) (control: a count)",
        "np": "natural-product-likeness (the second factor)"}
BASE_VARIANTS = {"coco": ("coco",), "tax": ("tax",), "npf": ("npf",), "coco+tax": ("coco", "tax"), "coco+tax+other": ("coco", "tax", "other"),
                 "npf+tax": ("npf", "tax"), "ctl_ltaxa": ("ltaxa",), "ctl_lpmid": ("lpmid",)}
CAPS = {"none": 15.0, "3": float(np.log(3)), "10": float(np.log(10)), "30": float(np.log(30))}
WEIGHTINGS = ("flat", "pm0", "mix")
PMS = ("0", "1-9", "10-99", "100+")


def variants() -> dict:
    out = {}
    for name, cols in BASE_VARIANTS.items():
        for with_np in (False, True):
            c = cols + (("np",) if with_np else ())
            for cap in CAPS:
                if cap != "none" and not ({"coco", "npf"} & set(cols)):
                    continue  # the caps are for the natural-product flags, whose weights may run off
                out[f"{name}{'+np' if with_np else ''}|cap{cap}"] = (c, cap)
    return out


# ---------------------------------------------------------------------------------------------------------- prepare

def feats(t: pd.DataFrame) -> pd.DataFrame:
    coco = t.in_coconut.fillna(False).to_numpy(bool)
    tax = t.in_taxonomy.fillna(False).to_numpy(bool)
    nt = np.maximum(t.n_taxa.fillna(0).to_numpy(np.float64), 0)
    pm = np.maximum(t.pmid_count.fillna(0).to_numpy(np.float64), 0)
    return pd.DataFrame({"coco": coco.astype(float), "tax": tax.astype(float), "npf": (coco | tax).astype(float), "other": (~(coco | tax)).astype(float),
                         "taxpos": (nt > 0).astype(float), "ltaxa": np.log1p(nt), "lpmid": np.log1p(pm)}, index=t.index)


def prepare(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    st = H.strata()
    info = {}
    for ds in a.datasets:
        t0 = time.time()
        r = H.load(ds)
        keep = list(r.molecule_id.unique())
        c = pq.read_table(H.RUNS / ds / H.VIEW / "formula_to_isomer" / "candidates.parquet",
                          columns=["molecule_id", "key", "n_taxa", "pmid_count", *S.ANNOTATION_FLAGS], filters=pc.field("molecule_id").isin(keep)).to_pandas()
        c = c.drop_duplicates(["molecule_id", "key"])
        c["annotated"] = S.annotated({f: c[f].fillna(False).to_numpy(bool) for f in S.ANNOTATION_FLAGS})
        c = c[c.annotated].reset_index(drop=True)
        f = feats(c)
        ann = pd.concat([c[["molecule_id", "key"]], f], axis=1)
        npa = pd.read_parquet(H.OUT / "np_all" / f"{ds}.parquet")
        npa = npa[["molecule_id", "key", "annotated", "np"]].assign(weight=npa.weight if "weight" in npa else 1.0)
        npa = npa[npa.annotated].drop(columns="annotated")
        sampled = bool((npa.weight != 1).any())
        ann = ann.merge(npa, on=["molecule_id", "key"], how="inner" if sampled else "left", validate="one_to_one")
        ann["weight"] = ann.weight.fillna(1.0)
        ann["np"] = ann.np.fillna(ann.groupby("molecule_id").np.transform("mean")).fillna(0.0)
        ann.to_parquet(OUT / f"{ds}_annotated.parquet")
        # the kept rows with their own columns
        kf = r[["molecule_id", "key"]].merge(pd.concat([c[["molecule_id", "key"]], f], axis=1), on=["molecule_id", "key"], how="left", validate="many_to_one")
        k = r[["molecule_id", "key", "rank", "formula_rank", "score", "annotated", "shortlisted", "promoted", "promoted_order", "is_answer", "np"]].copy()
        for col in f.columns:
            k[col] = kf[col].fillna(0.0).to_numpy()
        bad = int((k.annotated & np.isfinite(k.score) & kf.coco.isna().to_numpy()).sum())
        k.to_parquet(OUT / f"{ds}_kept.parquet")
        info[ds] = {"molecules": len(keep), "kept_rows": len(k), "annotated_candidates": len(ann), "sampled": sampled,
                    "annotated_kept_rows_without_flags": bad, "taxpos_equals_tax": round(float((f.taxpos == f.tax).mean()), 4)}
        print(ds, info[ds], f"{time.time() - t0:.0f} s", flush=True)
    old = json.loads((OUT / "prepare.json").read_text()) if (OUT / "prepare.json").exists() else {}
    (OUT / "prepare.json").write_text(json.dumps({**old, **info}, indent=1))


# -------------------------------------------------------------------------------------------------------- the form

class Data:
    def __init__(self, ds: str, mols: pd.DataFrame | None = None):
        k = pd.read_parquet(OUT / f"{ds}_kept.parquet")
        a = pd.read_parquet(OUT / f"{ds}_annotated.parquet")
        if mols is not None:
            k = k[k.molecule_id.isin(mols.index)].reset_index(drop=True)
            a = a[a.molecule_id.isin(mols.index)].reset_index(drop=True)
        self.k, self.a = k, a
        self.ids = pd.Index(pd.unique(pd.concat([k.molecule_id, a.molecule_id])))
        self.km = self.ids.get_indexer(k.molecule_id)
        self.am = self.ids.get_indexer(a.molecule_id)
        self.aw = a.weight.to_numpy(np.float64)
        self.m = len(self.ids)
        self.kann = (k.annotated.to_numpy(bool) & np.isfinite(k.score.to_numpy()))

    def X(self, which: str, cols) -> np.ndarray:
        t = self.k if which == "k" else self.a
        return np.stack([t[c].to_numpy(np.float64) for c in cols], 1)

    def demote(self, col: str, w) -> np.ndarray:
        """The demotion form: each annotated kept row without the flag lowered by w (once or per molecule), no row
        raised; inside the annotated class it orders as the class-share form (a constant per molecule apart)."""
        w = np.asarray(w, np.float64)
        wk = w if w.ndim == 0 else w[self.km]
        return np.where(self.kann, -wk * (1.0 - self.k[col].to_numpy(np.float64)), 0.0)

    def change(self, cols, beta, form: str) -> np.ndarray:
        if form == "share":
            return self.delta(cols, beta)
        if len(cols) != 1 or cols[0] not in BIN:
            raise ValueError("the demotion form takes one binary column")
        beta = np.asarray(beta, np.float64)
        return self.demote(cols[0], beta[..., 0])

    def delta(self, cols, beta) -> np.ndarray:
        """Each kept row's change of the prior: f(c) - log(mean over the molecule's annotated candidates of exp(f)) on
        the annotated rows, 0 elsewhere; beta once or per molecule (rows of a (m, k) array)."""
        beta = np.asarray(beta, np.float64)
        bk = beta if beta.ndim == 1 else beta[self.km]
        ba = beta if beta.ndim == 1 else beta[self.am]
        fa = (self.X("a", cols) * ba).sum(1)
        mx = np.full(self.m, -np.inf)
        np.maximum.at(mx, self.am, fa)
        e = np.bincount(self.am, self.aw * np.exp(fa - mx[self.am]), self.m)
        n = np.bincount(self.am, self.aw, self.m)
        with np.errstate(divide="ignore", invalid="ignore"):
            lme = mx + np.log(e) - np.log(n)
        fk = (self.X("k", cols) * bk).sum(1)
        d = fk - lme[self.km]
        return np.where(self.kann, np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


def fit(datas: list[tuple[Data, np.ndarray]], cols, cap: str, wmol: pd.Series) -> np.ndarray:
    """The weights by the weighted conditional log-likelihood of the answer among its molecule's annotated kept
    candidates (the default's score the offset), L2 1e-4; the binary weights bounded by +-cap. `datas`: (Data, a
    boolean per kept row selecting the training rows)."""
    F, off, mol, ans, wm = [], [], [], [], []
    base = 0
    for d, sel in datas:
        k = d.k
        s = sel & d.kann
        has = pd.Series(k.is_answer.to_numpy() & s).groupby(k.molecule_id.to_numpy()).transform("any").to_numpy()
        s = s & has
        if not s.any():
            continue
        codes, uniq = pd.factorize(k.molecule_id[s])
        F.append(d.X("k", cols)[s])
        off.append(k.score.to_numpy()[s])
        mol.append(codes + base)
        ans.append(k.is_answer.to_numpy()[s])
        wm.append(wmol.reindex(uniq).fillna(0.0).to_numpy(np.float64))
        base += len(uniq)
    F, off, mol, ans, wm = np.concatenate(F), np.concatenate(off), np.concatenate(mol), np.concatenate(ans), np.concatenate(wm)
    keep = wm[mol] > 0
    m = base
    wm = wm / wm[wm > 0].mean()
    F, off, mol, ans = F[keep], off[keep], mol[keep], ans[keep]

    def f(beta):
        s = off + F @ beta
        mx = np.full(m, -np.inf)
        np.maximum.at(mx, mol, s)
        e = np.exp(s - mx[mol])
        z = np.bincount(mol, e, m)
        za = np.bincount(mol, e * ans, m)
        ok = za > 0
        ll = np.where(ok, np.log(np.where(ok, za, 1)) - np.log(np.where(z > 0, z, 1)), 0.0)
        p = e / np.where(z > 0, z, 1)[mol]
        pa = np.where(ans, e / np.where(za > 0, za, 1)[mol], 0.0)
        g = -((pa - p)[:, None] * F * wm[mol][:, None]).sum(0) / m + 2 * L2 * beta
        return -(wm * ll).sum() / m + L2 * beta @ beta, g

    bounds = [(-CAPS[cap], CAPS[cap]) if c in BIN else (-15, 15) for c in cols]
    return minimize(f, np.zeros(len(cols)), jac=True, method="L-BFGS-B", bounds=bounds).x


def mol_weights(st: pd.DataFrame, mols: pd.DataFrame, how: str) -> pd.Series:
    if how == "flat":
        return pd.Series(1.0, index=mols.index)
    if how == "pm0":
        return (mols.pm == "0").astype(float)
    return H.mix_weights(st, mols.index)


def baseline_rr(d: Data, mols: pd.DataFrame) -> pd.Series:
    return H.rr(H.places(d.k, d.k.score.to_numpy()), mols)


def dev_data(st):
    out = {}
    for ds in DEV:
        ms = st[(st.dataset == ds) & st.fold.isin(FOLDS) & ~st.trained_on]
        out[ds] = (Data(ds, ms), ms)
    return out


def develop(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    data = dev_data(st)
    allm = pd.concat([m for _, m in data.values()])
    for ds, (d, ms) in data.items():  # the check: no weight gives the default
        got = baseline_rr(d, ms)
        want = (1 / ms[f"place_{H.D}_twins"].where(ms[f"place_{H.D}_twins"] <= H.CUT)).fillna(0.0).where(ms.reachable, 0.0)
        bad = int((np.abs(got - want) > 1e-12).sum())
        print(f"{ds}: {len(ms)} molecules, default {got.mean():.4f} against the reading's {want.mean():.4f}, {bad} differ", flush=True)
        if bad:
            raise SystemExit("the harness does not reproduce the default")
    base = pd.concat([baseline_rr(d, ms) for d, ms in data.values()])
    mixw = H.mix_weights(st, allm.index)
    fold_of = {ds: d.k.molecule_id.map(ms.fold).to_numpy() for ds, (d, ms) in data.items()}
    rec = {"columns": COLS, "caps": CAPS, "variants": {}}
    per_mol = {}
    V = variants() if not a.only else {k: v for k, v in variants().items() if k.split("|")[0] in a.only}
    t0 = time.time()
    for key, (cols, cap) in V.items():
        for how in WEIGHTINGS:
            wmol = mol_weights(st, allm, how)
            full = fit([(d, np.ones(len(d.k), bool)) for d, _ in data.values()], cols, cap, wmol)
            byf = {}
            new = []
            for k in FOLDS:
                byf[k] = fit([(d, fold_of[ds] != k) for ds, (d, _) in data.items()], cols, cap, wmol)
            for ds, (d, ms) in data.items():
                beta_m = np.zeros((d.m, len(cols)))
                fold_m = pd.Series(d.ids).map(ms.fold).to_numpy()
                for k in FOLDS:
                    beta_m[fold_m == k] = byf[k]
                s = d.k.score.to_numpy() + d.delta(cols, beta_m)
                new.append(H.rr(H.places(d.k, s), ms))
            diff = pd.concat(new) - base
            vk = f"{key}|{how}"
            per_mol[vk] = diff
            wm = mixw.reindex(diff.index).fillna(0).to_numpy()
            W = np.array([byf[k] for k in FOLDS])
            rec["variants"][vk] = {
                "columns": list(cols), "cap": cap, "weighting": how,
                "weights_all_folds": [round(float(x), 4) for x in full],
                "weights_by_held_out_fold": {k: [round(float(x), 4) for x in v] for k, v in byf.items()},
                "weights_fold_range": [[round(float(W[:, j].min()), 4), round(float(W[:, j].max()), 4)] for j in range(len(cols))],
                "pooled": H.mean_ci(diff, rng),
                "weighted_to_the_mix": round(float((diff.to_numpy() * wm).sum() / wm.sum()), 4),
                **{ds: H.mean_ci(diff[allm.dataset.reindex(diff.index) == ds], rng) for ds in DEV},
                "by_pubmed_records": {pm: H.mean_ci(diff[allm.pm.reindex(diff.index) == pm], rng) for pm in PMS}}
            v = rec["variants"][vk]
            print(f"{vk:34s} w={v['weights_all_folds']} pooled {v['pooled']['mean']:+.4f} [{v['pooled']['lo']:+.4f}, {v['pooled']['hi']:+.4f}] "
                  f"mix {v['weighted_to_the_mix']:+.4f} " + " ".join(f"{pm}:{v['by_pubmed_records'][pm]['mean']:+.4f}" for pm in PMS)
                  + f"  ({time.time() - t0:.0f} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""
    (OUT / f"develop{tag}.json").write_text(json.dumps(rec, indent=1))
    pd.DataFrame(per_mol).join(allm[["dataset", "pm", "pubchem_only", "fold"]]).to_parquet(OUT / f"develop_per_molecule{tag}.parquet")


# ----------------------------------------------------------------------------------- the guard and the external check

def full_weights(st, key: str) -> tuple[tuple, np.ndarray]:
    name, how = key.rsplit("|", 1)
    cols, cap = variants()[name]
    data = dev_data(st)
    allm = pd.concat([m for _, m in data.values()])
    beta = fit([(d, np.ones(len(d.k), bool)) for d, _ in data.values()], cols, cap, mol_weights(st, allm, how))
    return cols, beta


def guard(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    cols, beta = full_weights(st, a.variant)
    gm = H.guard_mols(st)
    d = Data(GUARD, gm)
    base = baseline_rr(d, gm)
    got = H.rr(H.places(d.k, d.k.score.to_numpy() + d.change(cols, beta, a.form)), gm)
    out = {"variant": a.variant, "form": a.form, "columns": list(cols), "weights": [round(float(x), 4) for x in beta]}
    for lab, sel in (("annotated answers", ~gm.pubchem_only), ("PubChem-only answers", gm.pubchem_only)):
        out[lab] = H.mean_ci((got - base)[sel.to_numpy()], rng)
        print(f"guard {a.variant}: {lab} {out[lab]}", flush=True)
    f = OUT / "guard.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old[a.variant + ("" if a.form == "share" else f" ({a.form})")] = out
    f.write_text(json.dumps(old, indent=1))


def external(a) -> None:
    st = H.strata()
    rng = np.random.default_rng(0)
    cols, beta = full_weights(st, a.variant)
    print(f"{a.variant}: columns {cols}, weights {np.round(beta, 4).tolist()}", flush=True)
    out = {"variant": a.variant, "form": a.form, "columns": list(cols), "weights": [float(x) for x in beta], "rows": {}}
    for ds in EXT:
        ms = st[st.dataset == ds]
        d = Data(ds, ms)
        base = baseline_rr(d, ms)
        want = (1 / ms[f"place_{H.D}_twins"].where(ms[f"place_{H.D}_twins"] <= H.CUT)).fillna(0.0).where(ms.reachable, 0.0)
        bad = int((np.abs(base - want) > 1e-12).sum())
        print(f"{ds}: the default reproduced, {bad} of {len(ms)} differ", flush=True)
        if bad:
            raise SystemExit("the harness does not reproduce the default")
        got = H.rr(H.places(d.k, d.k.score.to_numpy() + d.change(cols, beta, a.form)), ms)
        stratum = ~ms.trained_on & ms.reachable & ms.noref
        rows = {"whole dataset": np.ones(len(ms), bool), "never seen, no reference left (stratum)": stratum,
                "key row: stratum, annotated answer": stratum & ~ms.pubchem_only, "stratum, PubChem-only answer": stratum & ms.pubchem_only}
        out["rows"][ds] = {}
        diff = got - base
        for lab, sel in rows.items():
            sel = np.asarray(sel, bool)
            c = H.mean_ci(diff[sel], rng)
            out["rows"][ds][lab] = {"default": round(float(base[sel].mean()), 4), "variant": round(float(got[sel].mean()), 4), "difference": c}
            print(f"  {lab:44s} n={c['n']:4d} {base[sel].mean():.4f} -> {got[sel].mean():.4f} {c['mean']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] ({c['up']} up, {c['down']} down)",
                  flush=True)
        if ds == "casmi2022_transfer":  # the manager's regression over the ten scored pipelines (not the repository's rule)
            key = stratum & ~ms.pubchem_only
            pub = stratum & ms.pubchem_only
            idx = np.arange(len(ms))
            b = [0.44 * diff.to_numpy()[rng.choice(idx[key.to_numpy()], key.sum())].mean() + 0.63 * diff.to_numpy()[rng.choice(idx[pub.to_numpy()], pub.sum())].mean()
                 for _ in range(H.BOOT)]
            v = 0.44 * diff[key.to_numpy()].mean() + 0.63 * diff[pub.to_numpy()].mean()
            out["manager_regression"] = {"value": round(float(v), 4), "lo": round(float(np.quantile(b, 0.025)), 4), "hi": round(float(np.quantile(b, 0.975)), 4)}
            print(f"  0.44 x key row + 0.63 x PubChem-only row (the manager's regression): {out['manager_regression']}", flush=True)
            out["per_molecule"] = {m: round(float(x), 4) for m, x in diff[stratum.to_numpy()].items() if abs(x) > 1e-12}
    (OUT / f"external_{a.tag or 'first'}.json").write_text(json.dumps(out, indent=1))


def before(a) -> None:
    """The form before the shortlist (and after it, on every candidate) on the development molecules of Enveda natural
    products and Public natural products (the capture of every candidate's scorer values, structure_prior.Full): the
    shortlist drawn again with the form in the ranker's score. A candidate that enters a shortlist the default did not
    give it has no GLACIER, fragment or analogue term (it was not simulated): an approximation, not the stage's run.
    The weights: develop's, fitted on the other folds (`--variants`, one binary column each)."""
    st = H.strata()
    rng = np.random.default_rng(0)
    dev = json.loads((OUT / "develop.json").read_text())["variants"]
    for vk in a.variants:
        v = dev[vk]
        if len(v["columns"]) != 1 or v["columns"][0] not in BIN:
            raise SystemExit(f"{vk}: one binary column only")
    out = {vk: {} for vk in a.variants}
    base_all, res = {}, {vk: {"B": [], "C": [], "ins_B": [], "ins_C": [], "ent": 0} for vk in a.variants}
    pms = []
    for ds in ("enveda_natural_products", "public_natural_products"):
        ms = st[(st.dataset == ds) & st.fold.isin(FOLDS) & ~st.trained_on]
        f = H.Full(ds, ms)
        keys = pq.read_table(H.CAPTURE / f"{ds}_all.parquet", columns=["molecule_id", "key"], filters=pc.field("molecule_id").isin(list(ms.index))).to_pandas()
        c = pq.read_table(H.RUNS / ds / H.VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "n_taxa", "pmid_count", "in_coconut", "in_taxonomy"],
                          filters=pc.field("molecule_id").isin(list(ms.index))).to_pandas().drop_duplicates(["molecule_id", "key"])
        x = keys.merge(pd.concat([c[["molecule_id", "key"]], feats(c)], axis=1), on=["molecule_id", "key"], how="left", validate="one_to_one")
        r0 = f.read(False, "default")
        want = (1 / ms[f"place_{H.D}_twins"].where(ms[f"place_{H.D}_twins"] <= H.CUT)).fillna(0.0).where(ms.reachable, 0.0).reindex(f.mol_ids).to_numpy()
        print(f"{ds}: {f.n_mol} molecules, {len(f.mol):,} candidates; default reproduced: {int((np.abs(r0['rr'] - want) > 1e-12).sum())} differ; "
              f"answers in the shortlist {r0['in_shortlist'].mean():.3f}", flush=True)
        base_all[ds] = r0
        pms.append(ms.pm.reindex(f.mol_ids).to_numpy())
        for vk in a.variants:
            col = dev[vk]["columns"][0]
            f.np = x[col].fillna(0.0).to_numpy(np.float64)  # Full.delta's column: w_annotated * column inside the annotated class, 0 for PubChem-only
            w = np.array([dev[vk]["weights_by_held_out_fold"][str(k)][0] for k in f.fold])
            for form in ("B", "C"):
                g = f.read(False, form, w, 0.0)
                res[vk][form].append(g["rr"] - r0["rr"])
                res[vk]["ins_" + form].append(g["in_shortlist"])
                if form == "C":
                    res[vk]["ent"] += g["new_entrants"]
        del f
    pm = np.concatenate(pms)
    ins0 = np.concatenate([b["in_shortlist"] for b in base_all.values()])
    for vk in a.variants:
        for form in ("B", "C"):
            dd = np.concatenate(res[vk][form])
            out[vk][form] = {"pooled": H.mean_ci(dd, rng), "by_pubmed_records": {p: H.mean_ci(dd[pm == p], rng) for p in PMS},
                             "answers_in_the_shortlist": round(float(np.concatenate(res[vk]["ins_" + form]).mean()), 4), "default_in_the_shortlist": round(float(ins0.mean()), 4)}
            if form == "C":
                out[vk][form]["new_entrants_without_glacier"] = res[vk]["ent"]
            o = out[vk][form]
            print(f"{vk:22s} {form}: pooled {o['pooled']['mean']:+.4f} [{o['pooled']['lo']:+.4f}, {o['pooled']['hi']:+.4f}] ({o['pooled']['up']}/{o['pooled']['down']}) "
                  + " ".join(f"{p}:{o['by_pubmed_records'][p]['mean']:+.4f}" for p in PMS) + f"  in shortlist {ins0.mean():.3f} -> {o['answers_in_the_shortlist']:.3f}"
                  + (f"  new entrants {res[vk]['ent']:,}" if form == "C" else ""), flush=True)
    (OUT / "before.json").write_text(json.dumps(out, indent=1))


def develop_form(a) -> None:
    """The development reading of a variant in another form (`--form demote`), with develop's weights fitted on the
    other folds (inside the annotated class both forms order alike, so the fit is the same)."""
    st = H.strata()
    rng = np.random.default_rng(0)
    dev = json.loads((OUT / "develop.json").read_text())["variants"][a.variant]
    cols = tuple(dev["columns"])
    data = dev_data(st)
    allm = pd.concat([m for _, m in data.values()])
    base = pd.concat([baseline_rr(d, ms) for d, ms in data.values()])
    new = []
    for ds, (d, ms) in data.items():
        beta_m = np.zeros((d.m, len(cols)))
        fold_m = pd.Series(d.ids).map(ms.fold).to_numpy()
        for k in FOLDS:
            beta_m[fold_m == k] = dev["weights_by_held_out_fold"][k]
        new.append(H.rr(H.places(d.k, d.k.score.to_numpy() + d.change(cols, beta_m, a.form)), ms))
    diff = pd.concat(new) - base
    mixw = H.mix_weights(st, allm.index)
    wm = mixw.reindex(diff.index).fillna(0).to_numpy()
    out = {"variant": a.variant, "form": a.form, "pooled": H.mean_ci(diff, rng), "weighted_to_the_mix": round(float((diff.to_numpy() * wm).sum() / wm.sum()), 4),
           **{ds: H.mean_ci(diff[allm.dataset.reindex(diff.index) == ds], rng) for ds in DEV},
           "by_pubmed_records": {pm: H.mean_ci(diff[allm.pm.reindex(diff.index) == pm], rng) for pm in PMS},
           "answers_without_a_pubmed_record_unrounded": float(diff[allm.pm.reindex(diff.index) == "0"].mean()), "pooled_unrounded": float(diff.mean())}
    print(json.dumps(out), flush=True)
    f = OUT / "develop_forms.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old[f"{a.variant} ({a.form})"] = out
    f.write_text(json.dumps(old, indent=1))


CHOICE_RULE = ("written before the guard and the external check. The variant: among the after-the-shortlist variants whose pooled development "
               "reading does not lose (mean >= 0), the best reading on the answers without a PubMed record (pooled, cross-fitted); readings within "
               "0.001 of the best are tied; among the tied, the fewest weights, then the largest pooled reading, then the lowest cap whose pooled "
               "reading is within 0.001 of that largest (a hedge for annotated answers without the flags, which the development folds do not hold). "
               "The form: after the shortlist, unless the form before it reads better on the answers without a PubMed record by more than 0.001 at "
               "the chosen weights (before.json; Enveda natural products and Public natural products)")


def choose(a) -> None:
    dev = json.loads((OUT / "develop.json").read_text())["variants"]
    pm = pd.read_parquet(OUT / "develop_per_molecule.parquet")
    z = {k: float(pm[k][pm.pm == "0"].mean()) for k in dev}
    pooled = {k: float(pm[k].mean()) for k in dev}
    ok = [k for k in dev if pooled[k] >= 0]
    best = max(z[k] for k in ok)
    tied = [k for k in ok if z[k] >= best - 0.001]
    fewest = min(len(dev[k]["columns"]) for k in tied)
    tied = [k for k in tied if len(dev[k]["columns"]) == fewest]
    top = max(pooled[k] for k in tied)
    near = [k for k in tied if pooled[k] >= top - 0.001]
    capv = lambda k: CAPS[dev[k]["cap"]]  # noqa: E731
    low = min(capv(k) for k in near)
    pick = sorted([k for k in near if capv(k) == low], key=lambda k: (-pooled[k], k))
    chosen = pick[0]
    form = "after the shortlist"
    b = json.loads((OUT / "before.json").read_text()) if (OUT / "before.json").exists() else {}
    if chosen in b and b[chosen]["C"]["by_pubmed_records"]["0"]["mean"] > b[chosen]["B"]["by_pubmed_records"]["0"]["mean"] + 0.001:
        form = "before the shortlist"
    out = {"rule": CHOICE_RULE, "best_on_answers_without_a_pubmed_record": round(best, 6),
           "tied": {k: {"answers_without_a_pubmed_record": round(z[k], 6), "pooled": round(pooled[k], 6), "weights": dev[k]["weights_all_folds"]} for k in near},
           "chosen": chosen, "same_reading": pick, "columns": dev[chosen]["columns"], "weights_all_folds": dev[chosen]["weights_all_folds"], "form": form,
           "before_the_shortlist": b.get(chosen), "date": time.strftime("%Y-%m-%d %H:%M")}
    (OUT / "choice.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


NEW_SET = "ranker-glacier-fragments-analogues-npflag"


def record(a) -> None:
    """The committed record: the development reading, the choice and the guard (written before the external check),
    then the external check read once with the choice."""
    from pipeline.isomer_rank.reference import git_commit
    r = json.loads(RECORD.read_text())
    r["guard"] = json.loads((OUT / "guard.json").read_text())
    r["development_forms"] = json.loads((OUT / "develop_forms.json").read_text())
    r["guard_warning_rule"]["outcome"] = ("the demotion form loses on the guard's PubChem-only answers too (-0.0089), so the class-share form stays the "
                                          "choice; the losses are answers the evaluation build calls PubChem-only and the stage's index annotates by "
                                          "other flags only")
    r["external"] = json.loads((OUT / "external_first.json").read_text())
    r["git_commit"] = git_commit()
    RECORD.write_text(json.dumps(r, indent=1))
    print(f"wrote {RECORD}")


def write_set(a) -> None:
    """weight_sets/<NEW_SET>.json: the default set's own block and npflag, the chosen cap's weight (log 30), read from
    the record; npflag_before_shortlist false (the choice's form). No number is typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    r = json.loads(RECORD.read_text())
    ch = r["choice"]
    v = r["development"]["variants"][ch["chosen"]]
    if v["columns"] != ["npf"] or ch["form"] != "after the shortlist" or r["external"]["variant"] != ch["chosen"]:
        raise SystemExit(f"{RECORD}: the choice is {ch['chosen']} {ch['form']}, not the flag after the shortlist")
    w = float(CAPS[v["cap"]]) if all(abs(x - CAPS[v["cap"]]) < 1e-3 for x in v["weights_all_folds"]) else float(v["weights_all_folds"][0])
    base = json.loads(W.set_file(W.DEFAULT).read_text())
    block = {k: v for k, v in base.items() if k != "provenance"}
    block.update({"npflag": w, "npflag_before_shortlist": False})
    block["provenance"] = {
        "fitted_by": ("pipeline/results/isomer_rank/scripts/annotated_subclass.py develop: the conditional log-likelihood of the answer among its "
                      f"molecule's annotated kept candidates, every development fold; the weight at its cap (log {v['cap']})"),
        "written_by": "pipeline/results/isomer_rank/scripts/annotated_subclass.py write-set (from the record: no number typed)",
        "record": str(RECORD.relative_to(ROOT)), "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "the_default_set": f"every other entry is {W.DEFAULT}'s own block, copied from weight_sets/{W.DEFAULT}.json",
        "rule": "pipeline/isomer_rank/annotation_kind.py RULE", "decision": "not the default: a candidate set (pipeline/results/isomer_rank/annotated_subclass.md)"}
    W.set_file(NEW_SET).write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {W.set_file(NEW_SET)}")


def stage_run(a) -> None:
    """The ranking stage end to end with the set, the library off, on the baseline's candidates and inputs (as
    structure_prior.py stage runs it), read board-like against the default and against the harness's reading."""
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.isomer_rank import stage as isomer_rank
    st = H.strata()
    rng = np.random.default_rng(0)
    r = json.loads(RECORD.read_text())
    out_rec = {}
    for ds in a.datasets:
        base = H.RUNS / ds / H.VIEW
        o = OUT / "stage" / ds / f"isomer_rank_{a.weights.replace('-', '_')}_nolib"
        t0 = time.time()
        if not (o / "record.json").exists():
            isomer_rank.run(base / "formula_to_isomer", H.SPECTRA_RUNS / ds / H.VIEW / "spectra", o, reference=None, weights=a.weights,
                            cosines=H.COSINES / ds, analogue_reference=REFERENCE_DIR, analogue_hide=base / "hide_noref.parquet",
                            threads=a.processes, processes=a.processes, log=lambda *x: None)
        rec = json.loads((o / "record.json").read_text())
        got = pq.read_table(o / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
        tw = pq.read_table(base / "isomer_rank_formula_only_twins" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
        tw = tw[tw.promoted].sort_values(["molecule_id", "rank"])
        first = tw.groupby("molecule_id").key.agg(list).to_dict()
        from pipeline.evaluation import catalog
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        place = {}
        for m, g in got.sort_values(["molecule_id", "rank"]).groupby("molecule_id"):
            f = first.get(m, [])
            keys = f + [k for k in g.key if k not in set(f)]
            place[m] = next((i + 1 for i, k in enumerate(keys) if k in acc.get(m, ())), np.nan)
        ms = st[st.dataset == ds]
        if ds in DEV:
            ms = ms[ms.fold.isin(FOLDS) & ~ms.trained_on]
        new = H.rr(pd.Series(place, dtype=float), ms)
        default = (1 / ms[f"place_{H.D}_twins"].where(ms[f"place_{H.D}_twins"] <= H.CUT)).fillna(0.0).where(ms.reachable, 0.0)
        line = {"weights": a.weights, "molecules": int(len(ms)), "default": round(float(default.mean()), 4), "stage": round(float(new.mean()), 4),
                "difference": H.mean_ci(new - default, rng), "seconds": rec["timing_s"]["total"], "wall_seconds": round(time.time() - t0, 1),
                "natural_product_flags": rec["config"].get("natural_product_flags")}
        if a.weights == NEW_SET:
            d = Data(ds, ms)
            h = H.rr(H.places(d.k, d.k.score.to_numpy() + d.delta(("npf",), [json.loads(W_SET().read_text())["npflag"]])), ms)
            line["harness"] = round(float(h.mean()), 4)
            line["molecules_whose_place_differs_from_the_harness"] = int((np.abs(new - h) > 1e-12).sum())
        out_rec[ds] = line
        print(ds, json.dumps(line), flush=True)
    f = OUT / "stage.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update({f"{ds} {a.weights}": v for ds, v in out_rec.items()})
    f.write_text(json.dumps(old, indent=1))


def W_SET() -> Path:
    from pipeline.isomer_rank import weights as W
    return W.set_file(NEW_SET)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--datasets", nargs="+", default=[*DEV, *EXT, GUARD])
    p = sub.add_parser("develop")
    p.add_argument("--only", nargs="*")
    p.add_argument("--tag", default="")
    for name in ("guard", "external"):
        p = sub.add_parser(name)
        p.add_argument("--variant", required=True)
        p.add_argument("--form", choices=("share", "demote"), default="share")
        p.add_argument("--tag", default="")
    p = sub.add_parser("before")
    p.add_argument("--variants", nargs="+", default=["npf|cap3|flat", "npf|cap10|flat", "npf|cap30|flat", "npf|capnone|flat"])
    sub.add_parser("choose")
    sub.add_parser("record")
    sub.add_parser("write-set")
    p = sub.add_parser("stage")
    p.add_argument("--datasets", nargs="+", default=["enveda_natural_products"])
    p.add_argument("--weights", default=NEW_SET)
    p.add_argument("--processes", type=int, default=4)
    p = sub.add_parser("develop-form")
    p.add_argument("--variant", required=True)
    p.add_argument("--form", choices=("share", "demote"), default="demote")
    a = ap.parse_args()
    {"prepare": prepare, "develop": develop, "guard": guard, "external": external, "before": before, "choose": choose, "develop-form": develop_form, "record": record, "write-set": write_set,
     "stage": stage_run}[a.cmd](a)


if __name__ == "__main__":
    main()
