"""Variants of the fragment term that discriminate inside the formula, read from the default set's runs (17 November 2026).

The default set (ranker-glacier-fragments-analogues) adds f * frag + l * loss + an * ana to the ranker's score plus
GLACIER's term, on each molecule's first 100 candidates by the ranker's score (the shortlist), the equal centring. This
harness recomputes the fragment term from each shortlisted candidate's explanation of the query's peaks
(fragments.py), replaces it by a variant, refits f, l and an as fit.py --fit fragments --glacier-runs does (a softmax
over the answer's formula and class among the shortlist, the offset the ranker's score plus GLACIER's term, the
natural-product development molecules of folds 0 to 4 that neither the ranker nor GLACIER saw, L2 1e-4), re-orders
each molecule's candidates and assembles the library conditions as pipeline_readings.py does.

The tables it reads (fragment_variants_extract.py): per dataset, the default set's library-off run with every raw
scorer value, the shortlisted rows and the first 100.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py explain DATASET [--processes 4]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py diagnose
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py development
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py external --variant NAME
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import fragments as F  # noqa: E402
from pipeline.isomer_rank import fragment_term as FT  # noqa: E402
from pipeline.results.isomer_rank.scripts.evaluation_refit import paired  # noqa: E402

TREE = Path(os.environ.get("FRAGMENT_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
TABLES = Path(os.environ.get("FRAGMENT_TABLES", ROOT / "build" / "isomer_rank" / "fragment_variants" / "tables"))
CACHE = ROOT / "build" / "isomer_rank" / "fragment_variants"
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "fragment_variants.json"
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
CUT = 25
CONDS = ("nolib", "twins", "noref")
SHIPPED = {"f": 3.0212, "l": -0.1639, "an": 2.2037}
L2 = 1e-4
KINDS = (1, 2, 3)  # one acyclic cut, a ring opening (two bonds of one ring), two acyclic cuts
SHIFT = (0, 1)  # |hydrogen shift|


TOL_TAG = os.environ.get("FRAGMENT_TOL")  # "DA,PPM": explanations at another peak tolerance (a variant), cached apart
if TOL_TAG:
    F.TOL_DA, F.TOL_PPM = (float(x) for x in TOL_TAG.split(","))
TOLERANCES = {"2.5mDa_5ppm": (0.0025, 5.0)}


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------ explanations

def ion_table_kinds(structs: list, carrier: float):
    """All candidates' fragment ions for one carrier: (m/z sorted, candidate, slot) with slot = 2 * (kind - 1) + |shift|."""
    mz, cand, slot = [], [], []
    for i, s in enumerate(structs):
        if s is None or len(s.frag) == 0:
            continue
        for k in F.SHIFTS:
            mz.append(s.frag + k * F.H_ATOM + carrier)
            cand.append(np.full(len(s.frag), i, np.int64))
            slot.append(2 * (s.frag_kind.astype(np.int64) - 1) + abs(int(k)))
    if not mz:
        return np.zeros(0), np.zeros(0, np.int64), np.zeros(0, np.int64)
    mz, cand, slot = np.concatenate(mz), np.concatenate(cand), np.concatenate(slot)
    o = np.argsort(mz, kind="stable")
    return mz[o], cand[o], slot[o]


def explain_slots(tables: dict, n: int, sp) -> np.ndarray:
    """(6, n, n_peaks) bool: candidate c explains peak p by an ion of that slot (kind, |shift|), over the carriers."""
    B = np.zeros((6, n, len(sp.mz)), bool)
    tol = F.tolerance(sp.mz)
    for c in sp.carriers:
        ion_mz, ion_c, ion_s = tables[c]
        if len(ion_mz) == 0:
            continue
        lo = np.searchsorted(ion_mz, sp.mz - tol, "left")
        hi = np.searchsorted(ion_mz, sp.mz + tol, "right")
        cnt = hi - lo
        if cnt.sum() == 0:
            continue
        peak = np.repeat(np.arange(len(sp.mz)), cnt)
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
        B[ion_s[idx], ion_c[idx], peak] = True
    return B


def molecule_explanations(item):
    """One molecule's shortlisted candidates (rows in rank order) explained: per usable spectrum the slot tensor."""
    mid, smiles, spectra = item
    t0 = time.time()
    structs = [F.structure(s) for s in smiles]
    t1 = time.time()
    prepared = FT.prepared(spectra)
    out = []
    tables: dict = {}
    for sp, adduct in prepared:
        for c in sp.carriers:
            if c not in tables:
                tables[c] = ion_table_kinds(structs, c)
        out.append({"B": np.packbits(explain_slots(tables, len(structs), sp), axis=-1), "n_peaks": len(sp.mz), "mz": sp.mz, "w": sp.w, "rel": sp.rel,
                    "adduct": adduct})
    valid = np.array([s is not None for s in structs], bool)
    n_frag = np.array([len(s.frag) if s is not None else 0 for s in structs])
    return mid, {"spectra": out, "valid": valid, "n_frag": n_frag, "t_struct": t1 - t0, "t_explain": time.time() - t1}


def molecule_explanations_sets(item):
    """The same with the atom sets (fragment_sets.py): kinds 1 to 4 (4: one cut deeper), per usable spectrum the
    (8, n, P) slot tensor and per candidate the nested peak pairs; the check of the masses against fragments.structure."""
    from pipeline.results.isomer_rank.scripts import fragment_sets as FS
    mid, smiles, spectra = item
    t0 = time.time()
    sets = [FS.structure_sets(s, deep=True) for s in smiles]
    t1 = time.time()
    mismatch = 0
    for smi, s in zip(smiles, sets):
        ref = F.structure(smi)
        if (ref is None) != (s is None):
            mismatch += 1
        elif s is not None:
            m, k = FS.as_structure_masses(s)
            mismatch += not (len(m) == len(ref.frag) and np.array_equal(m, ref.frag) and np.array_equal(k, ref.frag_kind))
    t2 = time.time()
    prepared = FT.prepared(spectra)
    out = []
    for sp, adduct in prepared:
        B, matches = FS.explain_sets(sets, sp)
        nested = np.zeros((len(sets), len(sp.mz), len(sp.mz)), bool)
        nested3 = np.zeros((len(sets), len(sp.mz), len(sp.mz)), bool)
        for c, s in enumerate(sets):
            if s is not None and matches[c]:
                nested[c] = FS.nested_pairs(s, matches[c], len(sp.mz), sp.mz)
                m3 = [x for x in matches[c] if s.kind[x[1]] <= 3]
                nested3[c] = FS.nested_pairs(s, m3, len(sp.mz), sp.mz)
        out.append({"B": np.packbits(B, axis=-1), "N": np.packbits(nested, axis=-1), "N3": np.packbits(nested3, axis=-1), "n_peaks": len(sp.mz)})
    n_frag = np.array([[(s.kind <= 3).sum(), (s.kind == 4).sum()] if s is not None else [0, 0] for s in sets])
    return mid, {"spectra": out, "n_frag": n_frag, "mismatch": mismatch, "t_sets": t1 - t0, "t_explain": time.time() - t2}


def cmd_explain(a) -> None:
    from multiprocessing import get_context

    from pipeline.isomer_rank.stage import read_spectra
    from pipeline.spectra import resolve
    CACHE.mkdir(parents=True, exist_ok=True)
    work = molecule_explanations_sets if a.sets else molecule_explanations
    for ds in a.datasets:
        out = CACHE / f"explain{'_sets' if a.sets else ''}{'_tol' + TOL_TAG.replace(',', '_') if TOL_TAG else ''}_{ds}.pkl"
        if out.exists():
            log(f"{ds}: {out} exists")
            continue
        t = pd.read_parquet(TABLES / f"{ds}.parquet", columns=["molecule_id", "smiles", "shortlisted", "ranker_rank"])
        t = t[t.shortlisted].sort_values(["molecule_id", "ranker_rank"], kind="stable")
        rec = json.loads((TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib" / "record.json").read_text())
        molecules = sorted(t.molecule_id.unique())
        spec = read_spectra(resolve(rec["input"]["spectra"]), molecules, ranker_columns=True)
        off = spec["off"]
        of_mol: dict = {}
        for i, m in enumerate(spec["mol"]):
            of_mol.setdefault(int(m), []).append(i)
        items = []
        for i, (m, g) in enumerate(t.groupby("molecule_id", sort=True)):
            assert molecules[i] == m
            sps = [(spec["mz"][off[j]:off[j + 1]], spec["it"][off[j]:off[j + 1]], spec["precursor"][j], spec["adduct"][j]) for j in of_mol.get(i, [])]
            items.append((m, g.smiles.tolist(), sps))
        t0 = time.time()
        with get_context("spawn").Pool(a.processes) as p:
            res = dict(p.imap_unordered(work, items, chunksize=4))
        ts = sum(r.get("t_struct", r.get("t_sets", 0.0)) for r in res.values())
        te = sum(r["t_explain"] for r in res.values())
        with open(out, "wb") as fh:
            pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
        extra = ""
        if a.sets:
            nf = np.vstack([r["n_frag"] for r in res.values()])
            extra = (f"; structures whose kinds 1 to 3 differ from fragments.structure: {sum(r['mismatch'] for r in res.values())}; fragments per structure "
                     f"{nf[:, 0].mean():.0f} (kinds 1 to 3), {nf[:, 1].mean():.0f} (kind 4)")
        log(f"{ds}: {len(items)} molecules, {len(t):,} candidates, {time.time() - t0:.0f} s wall; per candidate {1000 * ts / len(t):.2f} ms structures, "
            f"{1000 * te / len(t):.3f} ms explanations (process time){extra}")


# ------------------------------------------------------------------------------------------------- molecules

def molecules(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["glacier_seen"] = d.in_massspecgym_any_split.fillna(False).astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


class Molecule:
    """One molecule's rows (the shortlist and the default set's first 100) in the default set's order, with the
    explanations of its shortlisted rows."""

    def __init__(self, mid, g: pd.DataFrame, acc: set, prom: dict, ex: dict | None, ex_sets: dict | None = None):
        g = g.sort_values("rank", kind="stable")
        self.id = mid
        self.n = len(g)
        self.score = g.score.to_numpy(np.float64)
        frag_col = np.nan_to_num(g.fragment.to_numpy(np.float64))
        ana_col = np.nan_to_num(g.analogue.to_numpy(np.float64))
        self.offset = self.score - frag_col - ana_col  # the ranker's score plus GLACIER's term
        self.short = g.shortlisted.to_numpy(bool)
        self.fk = g.formula_key.to_numpy()
        self.ann = g.annotated.to_numpy(bool)
        self.raw = {k: np.nan_to_num(g[f"raw_{k}"].to_numpy(np.float64)) for k in ("frag", "loss", "ana")}
        keys = g.key.to_numpy(object)
        self.acc = np.array([k in acc for k in keys], bool)
        self.prom = {}
        for c in ("twins", "noref"):
            first = prom[c].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            self.prom[c] = (len(first), pa_, np.array([k in set(first) for k in keys], bool))
        # the shortlisted rows in the order the explanations were made (the ranker's order)
        rr = g.ranker_rank.to_numpy()
        si = np.flatnonzero(self.short)
        self.si = si[np.argsort(rr[si], kind="stable")]
        self.ex = ex
        if ex is not None:
            self.spectra = [{**s, "B": np.unpackbits(s["B"], axis=-1, count=s["n_peaks"]).astype(bool)} for s in ex["spectra"]]
            self.valid = ex["valid"]
        else:
            self.spectra, self.valid = [], np.zeros(len(self.si), bool)
        if ex_sets is not None:  # kinds 1 to 4 and the nested pairs, aligned with self.spectra
            assert len(ex_sets["spectra"]) == len(self.spectra)
            for s, x in zip(self.spectra, ex_sets["spectra"]):
                P = x["n_peaks"]
                s["B8"] = np.unpackbits(x["B"], axis=-1, count=P).astype(bool)
                s["N"] = np.unpackbits(x["N"], axis=-1, count=P).astype(bool)
                s["N3"] = np.unpackbits(x["N3"], axis=-1, count=P).astype(bool)
        fs = self.fk[self.si]
        self.groups = []
        for k in np.unique(fs):
            v = np.flatnonzero((fs == k) & self.valid)
            if len(v):
                self.groups.append(v)
        a = np.flatnonzero(self.acc)
        self.answer = int(a[0]) if len(a) else None  # the best-placed accepted row

    def places(self, new: np.ndarray) -> dict:
        out = {}
        idx = np.arange(self.n)
        for cond in CONDS:
            if cond == "nolib":
                P, pa_, mask = 0, None, np.zeros(self.n, bool)
            else:
                P, pa_, mask = self.prom[cond]
            if pa_ is not None:
                out[cond] = float(pa_)
                continue
            cand = np.flatnonzero(self.acc & ~mask)
            if len(cand) == 0:
                out[cond] = np.nan
                continue
            keep = ~mask
            best = np.inf
            for a in cand:
                ahead = keep & ((new > new[a]) | ((new == new[a]) & (idx < a)))
                best = min(best, int(ahead.sum()))
            out[cond] = float(P + 1 + best)
        return out


class Empty:
    def __init__(self, mid):
        self.id = mid

    def places(self, new) -> dict:
        return {c: np.nan for c in CONDS}


def load(ds: str, only=None) -> tuple[pd.DataFrame, list]:
    from pipeline.evaluation import catalog
    d = molecules(ds)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c) for c in ("twins", "noref")}
    t = pd.read_parquet(TABLES / f"{ds}.parquet")
    with open(CACHE / f"explain_{ds}.pkl", "rb") as fh:
        ex = pickle.load(fh)
    ex_sets = {}
    if (CACHE / f"explain_sets_{ds}.pkl").exists():
        with open(CACHE / f"explain_sets_{ds}.pkl", "rb") as fh:
            ex_sets = pickle.load(fh)
    ex_tol = {}
    for tag, (da, ppm) in TOLERANCES.items():
        f = CACHE / f"explain_tol{da:g}_{ppm:g}_{ds}.pkl"
        if f.exists():
            with open(f, "rb") as fh:
                ex_tol[tag] = pickle.load(fh)
    mols = []
    for m, g in t.groupby("molecule_id", sort=True):
        if only is not None and m not in only:
            continue
        mol = Molecule(m, g, acc.get(m, set()), prom, ex.get(m), ex_sets.get(m))
        for tag, x in ex_tol.items():
            if m in x:
                for sp, y in zip(mol.spectra, x[m]["spectra"]):
                    sp["B_" + tag] = np.unpackbits(y["B"], axis=-1, count=y["n_peaks"]).astype(bool)
        mols.append(mol)
    seen = set(t.molecule_id)
    for m in d.index:
        if m not in seen and (only is None or m in only):
            mols.append(Empty(m))
    return d, mols


# ---------------------------------------------------------------------------------------------------- the terms

def slot_weights(kind_w=(1.0, 1.0, 0.5), shift_w=1.0) -> np.ndarray:
    return np.array([kind_w[k // 2] * (shift_w if k % 2 else 1.0) for k in range(6)])


BASE_TERM = {"form": "ratio", "kind_w": (1.0, 1.0, 0.5), "shift_w": 1.0, "eps": FT.EPS, "power": 0.5, "floor": 0.0, "idf_scope": "formula",
             "pool": "mean", "deep": False}


def term(m: Molecule, v: dict) -> np.ndarray:
    """The variant's term for the molecule's shortlisted rows (in m.si order); 0 for an unreadable structure."""
    n = len(m.si)
    out = np.zeros(n)
    if not m.spectra or not m.groups:
        return out
    deep = v.get("kind4", 0.0) > 0
    sw = slot_weights(v["kind_w"], v["shift_w"])
    if deep:
        sw = np.r_[sw, v["kind4"], v["kind4"] * v["shift_w"]]
    used = 0
    for s in m.spectra:
        if s["adduct"] in v.get("skip_adducts", ()):
            continue
        B = s["B8"] if deep else s[v.get("B", "B")]  # (6 or 8, n, P)
        E = (B * sw[:, None, None]).max(0)  # best explanation weight
        anyB = B.any(0)
        inten = s["rel"] ** 2  # intensity over the base peak's
        keep = inten >= v["floor"]
        if not keep.any():
            continue
        used += 1
        wp = inten ** v["power"]
        wp = np.where(keep, wp, 0.0)
        wp = wp / wp.sum()
        form = v["form"]
        if form == "ratio":
            logE = np.log(v["eps"] + E)
            for g in m.groups:
                out[g] += (logE[g] - np.log(v["eps"] + E[g].mean(0))) @ wp
        elif form == "idf":
            if v["idf_scope"] == "molecule":
                allv = np.flatnonzero(m.valid)
                npk = anyB[allv].sum(0)
                N = len(allv)
                idf = np.where(npk > 0, np.log((N + 1) / (npk + 0.5)), 0.0)
                for g in m.groups:
                    x = (E[g] * idf) @ wp
                    out[g] += x - x.mean()
            else:
                for g in m.groups:
                    npk = anyB[g].sum(0)
                    idf = np.where(npk > 0, np.log((len(g) + 1) / (npk + 0.5)), 0.0)
                    x = (E[g] * idf) @ wp
                    out[g] += x - x.mean()
        elif form == "explained":  # the share of the (weighted) intensity explained
            for g in m.groups:
                x = E[g] @ wp
                out[g] += x - x.mean()
        elif form == "unexplained_intense":  # minus the intense peaks left unexplained (rel^2 >= 0.1) that another isomer explains or not
            hot = inten >= v.get("hot", 0.1)
            for g in m.groups:
                x = -(((~anyB[g]) & hot[None, :]).astype(np.float64) @ wp)
                out[g] += x - x.mean()
        elif form in ("nested_pairs", "nested_share"):  # neutral losses between explained peaks whose fragments are nested
            N = s[v.get("nested", "N")]  # (n, P, P): lighter p inside heavier q
            if form == "nested_pairs":
                x_all = np.einsum("cpq,p,q->c", N.astype(np.float64), np.sqrt(wp), np.sqrt(wp))
            else:
                x_all = (N.any(2) | N.any(1)).astype(np.float64) @ wp
            for g in m.groups:
                x = x_all[g]
                out[g] += x - x.mean()
        elif form == "ratio_idf":  # the log ratio, each peak weighted by its rarity among the formula's isomers
            logE = np.log(v["eps"] + E)
            for g in m.groups:
                npk = anyB[g].sum(0)
                idf = np.where(npk > 0, np.log((len(g) + 1) / (npk + 0.5)), 0.0)
                out[g] += (logE[g] - np.log(v["eps"] + E[g].mean(0))) @ (wp * idf)
        else:
            raise ValueError(form)
    if v["pool"] == "mean" and used:
        out /= used
    return out


def base_term_check(mols) -> dict:
    """The base term recomputed against the run's raw frag (the shortlisted rows)."""
    worst, n = 0.0, 0
    for m in mols:
        if not isinstance(m, Molecule) or not len(m.si):
            continue
        x = term(m, BASE_TERM)
        worst = max(worst, float(np.abs(x - m.raw["frag"][m.si]).max()))
        n += len(m.si)
    return {"candidates": n, "max_abs_difference": worst}


# ------------------------------------------------------------------------------------------- inside the formula

def inside_formula(mols, v: dict | None, column: str | None = None) -> dict:
    """The answer's place among the shortlisted candidates of its formula by the term alone (mid-rank for ties) and the
    share placed first alone; molecules whose answer is shortlisted with at least one other candidate of its formula."""
    places, firsts, sizes = [], [], []
    for m in mols:
        if not isinstance(m, Molecule) or m.answer is None or not m.short[m.answer]:
            continue
        pos = np.flatnonzero(m.si == m.answer)[0]
        same = np.flatnonzero(m.fk[m.si] == m.fk[m.answer])
        if len(same) < 2:
            continue
        x = term(m, v) if v is not None else m.raw[column][m.si]
        xa = x[pos]
        others = same[same != pos]
        above = (x[others] > xa).sum()
        tie = (x[others] == xa).sum()
        places.append(1 + above + 0.5 * tie)
        firsts.append(above == 0 and tie == 0)
        sizes.append(len(same))
    places = np.array(places)
    return {"molecules": len(places), "candidates_median": float(np.median(sizes)) if sizes else None,
            "median_place": float(np.median(places)) if len(places) else None, "mean_place": round(float(places.mean()), 2) if len(places) else None,
            "share_first": round(float(np.mean(firsts)), 4) if firsts else None,
            "random_median_place": float(np.median((np.array(sizes) + 1) / 2)) if sizes else None}


# ---------------------------------------------------------------------------------------------------- the fit

def sets_of(mols, d: pd.DataFrame, ds: str, fit_mask) -> list:
    """The comparison sets (fit.py comparison_sets): the shortlisted rows of the answer's formula and class, when the
    answer is shortlisted with at least one other; per set (molecule, fold, rows in m.si positions, answer position)."""
    out = []
    for m in mols:
        if not isinstance(m, Molecule) or m.answer is None or not m.short[m.answer] or not fit_mask(m.id):
            continue
        a = m.answer
        fs, cl = m.fk[m.si], m.ann[m.si]
        rows = np.flatnonzero((fs == m.fk[a]) & (cl == m.ann[a]) & ~(m.acc[m.si] & (m.si != a)))
        if len(rows) < 2:
            continue
        out.append((m, str(d.at[m.id, "fold"]), rows, int(np.flatnonzero(m.si[rows] == a)[0])))
    return out


def fit_weights(sets: list, terms: dict) -> dict:
    """The weights of the term columns (the fragment term's variant, the loss column, any extra) and an, maximising the
    mean log-probability of the answer within its set (the offset the ranker's score plus GLACIER's term), as fit.py
    --fit fragments --glacier-runs."""
    from pipeline.isomer_rank.fit import Candidates
    X, off, ans, seg, lens = [], [], [], [], []
    pos = 0
    for m, _, rows, ai in sets:
        r = m.si[rows]
        X.append(np.column_stack([terms[m.id][rows], m.raw["ana"][r]]))
        off.append(m.offset[r])
        ans.append(pos + ai)
        seg.append(pos)
        lens.append(len(rows))
        pos += len(rows)
    X, off = np.vstack(X), np.concatenate(off)
    r = Candidates.maximise(X, off, np.array(ans), np.array(seg), np.array(lens), np.full(len(seg), 1.0 / len(seg)))
    w = [float(x) for x in r.x]
    return {"f": w[0], "l": w[1], "x": w[2:-1], "an": w[-1], "sets": len(seg), "mlp": -float(r.fun)}


def new_score(m: Molecule, t: np.ndarray, w: dict) -> np.ndarray:
    s = m.offset.copy()
    s[m.si] += t @ np.array([w["f"], w["l"], *w["x"]]) + w["an"] * m.raw["ana"][m.si]
    return s


def columns(m: Molecule, v: dict) -> np.ndarray:
    """(n_shortlisted, 2 + extras): the fragment term's variant, the loss column (as built, off, or a variant), extras."""
    main = term(m, v)
    lv = v.get("loss")
    loss = m.raw["loss"][m.si] if lv is None else (np.zeros(len(m.si)) if lv == "off" else term(m, {**BASE_TERM, **lv}))
    extra = [term(m, {**BASE_TERM, **x}) for x in v.get("extra", [])]
    return np.column_stack([main, loss, *extra]) if len(m.si) else np.zeros((0, 2 + len(extra)))


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


def reading(mols, d: pd.DataFrame, terms: dict, w_of) -> pd.DataFrame:
    """Reciprocal ranks per molecule under the conditions; w_of(molecule) the weights (None: the default set's own
    score)."""
    rows = []
    for m in mols:
        reach = bool(d.at[m.id, "reachable"])
        if isinstance(m, Molecule):
            w = w_of(m)
            s = m.score if w is None else new_score(m, terms[m.id], w)
            pl = m.places(s)
        else:
            pl = m.places(None)
        rows.append((m.id, *[rr(pl[x]) if (reach or x == "nolib") else 0.0 for x in CONDS], pl["nolib"]))
    return pd.DataFrame(rows, columns=["molecule_id", *CONDS, "place_nolib"]).set_index("molecule_id")


def check_reproduction(d: pd.DataFrame, mols: list) -> dict:
    diff = 0
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        pl = m.places(m.score)
        for c in CONDS:
            ref = d.at[m.id, f"place_{BASE}_{c}"]
            mine = pl[c]
            if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref or (mine > 100 and (pd.isna(ref) or ref > 100))):
                diff += 1
    return {"molecules": len(mols), "places_that_differ": diff}


# ------------------------------------------------------------------------------------------------ the variants

VARIANTS = {
    "base (the term as built)": {},
    "a: idf over the formula, intensity^0": {"form": "idf", "power": 0.0},
    "a: idf over the formula, intensity^0.5": {"form": "idf", "power": 0.5},
    "a: idf over the formula, intensity^1": {"form": "idf", "power": 1.0},
    "a: idf over the molecule's shortlist, intensity^0.5": {"form": "idf", "power": 0.5, "idf_scope": "molecule"},
    "a: log ratio weighted by idf": {"form": "ratio_idf"},
    "b: bonds broken (two-bond fragments 0.5)": {"kind_w": (1.0, 0.5, 0.5)},
    "b: ring opening 0.5, two acyclic cuts 0.25": {"kind_w": (1.0, 0.5, 0.25)},
    "b: hydrogen shift 0.5": {"shift_w": 0.5},
    "b: bonds and hydrogen shift (MetFrag-like counts)": {"kind_w": (1.0, 0.5, 0.5), "shift_w": 0.5},
    "b: two-bond fragments 1 (no cost)": {"kind_w": (1.0, 1.0, 1.0)},
    "d: share of intensity explained": {"form": "explained"},
    "d: intense peaks unexplained (penalty)": {"form": "unexplained_intense"},
    "f: summed over spectra": {"pool": "sum"},
    "g: peaks above 5 % of the base peak": {"floor": 0.05},
    "g: peaks above 10 % of the base peak": {"floor": 0.10},
    "eps 0.05": {"eps": 0.05},
    "eps 0.5": {"eps": 0.5},
    "intensity^1 weights": {"power": 1.0},
    "intensity^0 weights": {"power": 0.0},
    "peak tolerance 2.5 mDa or 5 ppm": {"B": "B_2.5mDa_5ppm"},
    "peak tolerance 2.5 mDa or 5 ppm, ring opening 0.5, two acyclic cuts 0.25": {"B": "B_2.5mDa_5ppm", "kind_w": (1.0, 0.5, 0.25)},
    "b and c: ring opening 0.5, two acyclic cuts 0.25, one cut deeper 0.125": {"kind_w": (1.0, 0.5, 0.25), "kind4": 0.125},
    "f: without the [M+Na]+ and [M+K]+ spectra": {"skip_adducts": ("[M+Na]+", "[M+K]+")},
    "f: [M+H]+ and [M-H]- spectra only": {"skip_adducts": ("[M+Na]+", "[M+K]+", "[M+NH4]+", "[M+CH2O2-H]-", "[M+Cl]-", "[M+H-H2O]+", "[M+CH3COO]-")},
    "c: one cut deeper, weight 0.25": {"kind4": 0.25},
    "c: one cut deeper, weight 0.5": {"kind4": 0.5},
    "c: one cut deeper, weight 1": {"kind4": 1.0},
    "e: loss term off": {"loss": "off"},
    "e: nested peak pairs in place of the loss term": {"loss": {"form": "nested_pairs"}},
    "e: nested peak share in place of the loss term": {"loss": {"form": "nested_share"}},
    "e: nested pairs (kinds 1 to 3) in place of the loss term": {"loss": {"form": "nested_pairs", "nested": "N3"}},
    "e: nested peak pairs added to the loss term": {"extra": [{"form": "nested_pairs"}]},
    "a+d: idf and explained share added": {"extra": [{"form": "idf", "power": 0.0}, {"form": "explained"}]},
}


def dev_population() -> dict:
    data = {}
    for ds in DEV:
        d = molecules(ds)
        sel = d.fold.isin(["0", "1", "2", "3", "4"])
        if ds == "public_natural_products":
            sel &= ~d.trained_on
        d, mols = load(ds, only=set(d.index[sel]))
        data[ds] = (d, mols)
    return data


def fit_mask_of(d: pd.DataFrame):
    return lambda mid: (not bool(d.at[mid, "trained_on"])) and (not bool(d.at[mid, "glacier_seen"])) and d.at[mid, "fold"] in ("0", "1", "2", "3", "4")


def cmd_diagnose(a) -> None:
    data = dev_population()
    rec = load_record()
    out = {}
    for ds, (d, mols) in data.items():
        out[ds] = {"reproduction": check_reproduction(d, mols), "base_term": base_term_check(mols), **diagnose(mols)}
        log(f"{ds}: {json.dumps(out[ds])}")
    rec["diagnosis"] = out
    save_record(rec)


def diagnose(mols) -> dict:
    """For the answer against the same-formula shortlisted candidates the default set places above it (pairs): peaks
    explained, the share of intensity explained, identical explanations; over the answer's peaks: the depth and the
    hydrogen shift of its best explanation; over every peak: those no isomer explains (also one cut deeper) and those
    the answer alone explains."""
    pairs, ident, n_ans, n_comp, i_ans, i_comp = 0, 0, [], [], [], []
    all_same, mols_n = 0, 0
    depth = np.zeros(3)
    shift = np.zeros(2)
    no_one, no_one_deep, peaks_w, deep_w = 0.0, 0.0, 0.0, 0.0
    answer_alone_w = 0.0
    no_answer_peak = 0
    for m in mols:
        if not isinstance(m, Molecule) or m.answer is None or not m.short[m.answer] or not m.spectra:
            continue
        pos = np.flatnonzero(m.si == m.answer)[0]
        same = np.flatnonzero((m.fk[m.si] == m.fk[m.answer]) & m.valid)
        if len(same) < 2 or not m.valid[pos]:
            continue
        mols_n += 1
        expl = np.concatenate([s["B"].any(0) for s in m.spectra], axis=1)  # (n, all peaks)
        w = np.concatenate([s["w"] for s in m.spectra]) / len(m.spectra)
        no_answer_peak += not expl[pos].any()
        if (expl[same] == expl[same[0]]).all():
            all_same += 1
        above = [j for j in same if j != pos and m.score[m.si[j]] > m.score[m.answer]]
        for j in above:
            pairs += 1
            ident += bool((expl[j] == expl[pos]).all())
            n_comp.append(expl[j].sum())
            i_comp.append(expl[j] @ w)
            n_ans.append(expl[pos].sum())
            i_ans.append(expl[pos] @ w)
        a = np.flatnonzero(same == pos)[0]
        for s in m.spectra:
            B = s["B"][:, same]
            k = np.stack([B[2 * i:2 * i + 2].any(0) for i in range(3)])  # (3, n, P)
            best = np.where(k[0, a], 0, np.where(k[1, a], 1, np.where(k[2, a], 2, -1)))
            for i in range(3):
                depth[i] += s["w"][best == i].sum()
            s0 = B[0::2, a].any(0)
            s1 = B[1::2, a].any(0) & ~s0
            shift += [s["w"][s0].sum(), s["w"][s1].sum()]
            anyb = B.any(0)
            no_one += s["w"][~anyb.any(0)].sum() / len(m.spectra)
            answer_alone_w += s["w"][anyb[a] & (anyb.sum(0) == 1)].sum() / len(m.spectra)
            peaks_w += 1.0 / len(m.spectra)
            if "B8" in s:
                no_one_deep += s["w"][~s["B8"][:, same].any(0).any(0)].sum() / len(m.spectra)
                deep_w += 1.0 / len(m.spectra)
    n_ans, n_comp, i_ans, i_comp = map(np.array, (n_ans, n_comp, i_ans, i_comp))
    return {"molecules": mols_n, "pairs_answer_vs_same_formula_above": pairs,
            "share_of_pairs_with_identical_explained_peaks": round(ident / max(pairs, 1), 4),
            "share_of_molecules_where_every_isomer_explains_the_same_peaks": round(all_same / max(mols_n, 1), 4),
            "share_of_molecules_whose_answer_explains_no_peak": round(no_answer_peak / max(mols_n, 1), 4),
            "pairs: share where the candidate above explains as many peaks or more": round(float((n_comp >= n_ans).mean()), 4) if pairs else None,
            "pairs: peaks explained, answer and candidate above (medians)": [float(np.median(n_ans)), float(np.median(n_comp))] if pairs else None,
            "pairs: share of intensity explained, answer and candidate above (means)": [round(float(i_ans.mean()), 4), round(float(i_comp.mean()), 4)] if pairs else None,
            "answer_explained_intensity_by_depth (one acyclic cut, ring opening, two acyclic cuts)": [round(float(x), 4) for x in depth / max(depth.sum(), 1e-12)],
            "answer_explained_intensity_by_hydrogen_shift (0, 1)": [round(float(x), 4) for x in shift / max(shift.sum(), 1e-12)],
            "share_of_intensity_no_isomer_explains": round(no_one / max(peaks_w, 1e-12), 4),
            "share_of_intensity_no_isomer_explains_one_cut_deeper": round(no_one_deep / deep_w, 4) if deep_w else None,
            "share_of_intensity_only_the_answer_explains": round(answer_alone_w / max(peaks_w, 1e-12), 4)}


def load_record() -> dict:
    return json.loads(RECORD.read_text()) if RECORD.exists() else {}


def save_record(rec: dict) -> None:
    RECORD.write_text(json.dumps(rec, indent=1, default=float) + "\n")


def evaluate_variant(data: dict, v: dict) -> tuple[dict, dict, dict]:
    """Inside the formula, the fit on every development fold and cross-fitted by fold, the per-molecule readings."""
    terms = {}
    for ds, (d, mols) in data.items():
        for m in mols:
            if isinstance(m, Molecule):
                terms[m.id] = columns(m, v)
    sets = []
    for ds, (d, mols) in data.items():
        sets += sets_of(mols, d, ds, fit_mask_of(d))
    full = fit_weights(sets, terms)
    folds = sorted({f for _, f, _, _ in sets})
    by_fold = {f: fit_weights([s for s in sets if s[1] != f], terms) for f in folds}
    return terms, full, by_fold


def cmd_development(a) -> None:
    data = dev_population()
    rec = load_record()
    rec.setdefault("variants", {})
    names = ["base (the term as built)"] + [n for n in (a.only or list(VARIANTS)) if n != "base (the term as built)"]
    per = {}
    base_tab = None
    for name in names:
        t0 = time.time()
        v = {**BASE_TERM, **VARIANTS[name]}
        terms, full, by_fold = evaluate_variant(data, v)
        inside = {ds: inside_formula(mols, v) for ds, (d, mols) in data.items()}
        if isinstance(v.get("loss"), dict):
            inside = {"the fragment term": inside, "the term in place of the loss term": {ds: inside_formula(mols, {**BASE_TERM, **v["loss"]}) for ds, (d, mols) in data.items()}}
        frames = []
        for ds, (d, mols) in data.items():
            cross = reading(mols, d, terms, lambda m, d=d: by_fold.get(d.at[m.id, "fold"], full))
            shipped = reading(mols, d, terms, lambda m: None)
            frames.append(pd.concat({"cross": cross, "shipped": shipped}, axis=1).assign(dataset=ds, klass=d.klass.reindex(cross.index).to_numpy(),
                                                                                        fold=d.fold.reindex(cross.index).to_numpy()))
        tab = pd.concat(frames)
        per[name] = tab
        if name == "base (the term as built)":
            base_tab = tab
        res = {"variant": v, "inside_formula": inside, "fit_all_folds": full, "fit_by_fold": by_fold, "readings": {}}
        for ds in (*DEV, "pooled"):
            sel = np.ones(len(tab), bool) if ds == "pooled" else (tab.dataset == ds).to_numpy()
            res["readings"][ds] = {}
            for c in ("noref", "twins"):
                x = {"against the shipped default": paired(tab[("shipped", c)].to_numpy()[sel], tab[("cross", c)].to_numpy()[sel])}
                if base_tab is not None and name != "base (the term as built)":
                    x["against the base term refitted the same way"] = paired(base_tab[("cross", c)].to_numpy()[sel], tab[("cross", c)].to_numpy()[sel])
                res["readings"][ds][c] = x
        rec["variants"][name] = res
        save_record(rec)
        pr = res["readings"]["pooled"]["noref"]
        ins = inside.get("the term in place of the loss term", inside)
        log(f"{name}: inside the formula {[(ds[:6], x['median_place'], x['share_first']) for ds, x in ins.items()]}; f {full['f']:.3f} l {full['l']:.3f} x {[round(x, 3) for x in full['x']]} an {full['an']:.3f}; "
            f"pooled noref vs shipped {pr['against the shipped default']['difference']:+.4f} {pr['against the shipped default']['interval']}"
            + (f", vs base {pr['against the base term refitted the same way']['difference']:+.4f} {pr['against the base term refitted the same way']['interval']}"
               if "against the base term refitted the same way" in pr else "") + f" ({time.time() - t0:.0f} s)")
    pd.concat({k: v for k, v in per.items()}, names=["variant"]).to_parquet(CACHE / "development_per_molecule.parquet")


def fitted(name: str) -> tuple[dict, dict]:
    """The variant and its weights fitted on every development fold (the development molecules re-read)."""
    v = {**BASE_TERM, **VARIANTS[name]}
    data = dev_population()
    _, full, _ = evaluate_variant(data, v)
    return v, full


def class_reading(d: pd.DataFrame, mols: list, v: dict, w: dict, strata: dict) -> dict:
    terms = {m.id: columns(m, v) for m in mols if isinstance(m, Molecule)}
    new = reading(mols, d, terms, lambda m: w)
    base = reading(mols, d, terms, lambda m: None)
    out = {}
    for c, lab in (("twins", "board-like (twins hidden)"), ("noref", "no reference")):
        out[lab] = {}
        for sname, ids in strata.items():
            ids = [i for i in ids if i in base.index]
            out[lab][sname] = paired(base.loc[ids, c].to_numpy(), new.loc[ids, c].to_numpy())
    return out


def cmd_stress(a) -> None:
    """The guard (the protocol's section of 13:40): GNPS timsTOF stress, never seen, folds 0 to 4, by the answer's class;
    read, never fitted on."""
    rec = load_record()
    v, w = fitted(a.variant)
    d = molecules(STRESS)
    sel = d.fold.isin(["0", "1", "2", "3", "4"]) & ~d.trained_on
    d, mols = load(STRESS, only=set(d.index[sel]))
    chk = check_reproduction(d, mols)
    ids = d.index[sel]
    strata = {"every answer": list(ids), "annotated answers": list(ids[d.loc[ids, "klass"].eq("annotated")]),
              "PubChem-only answers": list(ids[d.loc[ids, "klass"].eq("pubchem_only")])}
    out = {"variant": a.variant, "weights": w, "reproduction": chk, **class_reading(d, mols, v, w, strata)}
    rec.setdefault("stress_guard", {})[a.variant] = out
    save_record(rec)
    log(json.dumps(out, default=float))


def cmd_external(a) -> None:
    """Once: the chosen variant, fitted on every development fold, on CASMI 2022 transfer and CASMI 2017."""
    rec = load_record()
    if rec.get("external") and rec["external"]["variant"] != a.variant:
        raise SystemExit(f"the external check was read already with {rec['external']['variant']!r}: the first reading counts")
    v, w = fitted(a.variant)
    rec["external"] = {"variant": a.variant, "weights": w, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_record(rec)
    for ds in EXTERNAL:
        d, mols = load(ds)
        dd = d
        never = ~dd.trained_on & dd.reachable & dd.no_reference_left
        strata = {"whole dataset": list(dd.index)}
        if ds == "casmi2022_transfer":
            strata = {"key row: never seen, no reference spectrum left, annotated answer": list(dd.index[never & (dd.klass == "annotated")]),
                      "PubChem-only answers of the same stratum": list(dd.index[never & (dd.klass == "pubchem_only")]),
                      "the whole stratum (never seen, no reference spectrum left)": list(dd.index[never]), **strata}
        rec["external"][ds] = {"reproduction": check_reproduction(d, mols), **class_reading(d, mols, v, w, strata)}
        save_record(rec)
        log(f"{ds}: {json.dumps(rec['external'][ds]['board-like (twins hidden)'])}")
    key = rec["external"]["casmi2022_transfer"]["board-like (twins hidden)"]["key row: never seen, no reference spectrum left, annotated answer"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key["difference"], 4), round(0.409 + 0.57 * key["difference"], 4)]}
    save_record(rec)


PAGE = ROOT / "pipeline" / "results" / "isomer_rank" / "fragment_variants.md"
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products, never seen", "pooled": "the three, pooled"}


def fmt(x: dict) -> str:
    if not x or not x.get("n"):
        return "no molecule"
    lo, hi = x["interval"]
    return f"{x['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def cmd_page(a) -> None:
    rec = load_record()
    B = "base (the term as built)"
    vs = "against the base term refitted the same way"
    ch = rec["chosen"]
    ex = rec["external"]
    c22 = ex["casmi2022_transfer"]["board-like (twins hidden)"]
    key = c22["key row: never seen, no reference spectrum left, annotated answer"]
    pub = c22["PubChem-only answers of the same stratum"]
    st = rec["stress_guard"][ch["variant"]]
    best = max((k for k in rec["variants"] if k != B), key=lambda k: rec["variants"][k]["readings"]["pooled"]["noref"][vs]["difference"])
    worst = min((k for k in rec["variants"] if k != B), key=lambda k: rec["variants"][k]["readings"]["pooled"]["noref"][vs]["difference"])
    dg = rec["diagnosis"]
    L = ["# Fragment-term variants inside the formula: read, none adopted (17 November 2026)", "",
         "**The result.** None of the variants of the fragment term makes it separate the answer from its isomers better than the term as built, "
         f"and none moves the default set's reading beyond the noise. On the development folds the best variant ({best!r}) gains "
         f"{fmt(rec['variants'][best]['readings']['pooled']['noref'][vs])} under no reference, pooled, against the term as built refitted the same way, "
         f"and the worst ({worst!r}) {fmt(rec['variants'][worst]['readings']['pooled']['noref'][vs])}. Inside the answer's formula, by the term "
         "alone, the term as built places the answer at a median of 18.75 (Enveda natural products) and 16.5 (Public natural products, never "
         "seen) among about 100 shortlisted isomers, and the variants at 17 to 25 (chance: about 50). The external check, read once with the "
         "variant chosen on the development folds, moves CASMI 2022 transfer's key row by "
         f"{fmt(key)} ({key['n']} molecules) and its PubChem-only answers by {fmt(pub)}: a forecast of {ex['forecast']['range'][0]:.4f} to "
         f"{ex['forecast']['range'][1]:.4f} against 0.409. Nothing is shipped; the default set and its output are unchanged.", "",
         "**Why.** The answer explains no peak that its isomers do not: of the intensity of the query's peaks, "
         f"{dg['enveda_natural_products']['share_of_intensity_only_the_answer_explains']:.1%} (Enveda natural products) and "
         f"{dg['public_natural_products']['share_of_intensity_only_the_answer_explains']:.2%} (Public natural products) is explained by the answer "
         "alone among the shortlisted candidates of its formula. Against each isomer the default set places above the answer, the isomer explains as "
         f"many peaks or more in {dg['enveda_natural_products']['pairs: share where the candidate above explains as many peaks or more']:.0%} and "
         f"{dg['public_natural_products']['pairs: share where the candidate above explains as many peaks or more']:.0%} of the pairs, and exactly the same "
         f"peaks in {dg['enveda_natural_products']['share_of_pairs_with_identical_explained_peaks']:.0%} and "
         f"{dg['public_natural_products']['share_of_pairs_with_identical_explained_peaks']:.0%}. A fragment of the answer is a fragment of most of its "
         "isomers, so weighting the peaks (by rarity, intensity or a floor), costing the explanations (bonds, rings, hydrogen shifts), cutting one bond "
         "deeper or reading nested fragments re-weights the same shared evidence.", "",
         "## The harness", "",
         "`scripts/fragment_variants.py` reads the default set's library-off run of each dataset with every raw scorer value "
         "(`scripts/fragment_variants_extract.py`: the shortlist, the first 100 and the SMILES), explains each shortlisted candidate's peaks with "
         "`fragments.py` (which kind of fragment and which hydrogen shift explains each peak; `scripts/fragment_sets.py` adds each fragment's atoms, "
         "one cut deeper and the nested peak pairs), computes a variant of the term, refits f, l and an as `fit.py --fit fragments --glacier-runs` "
         "does (a softmax over the answer's formula and class among the shortlist, the offset the ranker's score plus GLACIER's term, the "
         "development molecules of folds 0 to 4 that neither the ranker nor GLACIER saw, L2 1e-4), re-orders and assembles the library conditions "
         "as `pipeline_readings.py` does. Checks: the term as built is recomputed to 1e-15 on every shortlisted candidate; its refit on every fold "
         "gives the shipped f 3.0212, l -0.1639, an 2.2037; with the run's own score every place of the reading in the branch `pubchem-only-share` "
         "up to 100 is reproduced (0 differ on the 1,029 development molecules, the 2,341 molecules of GNPS timsTOF stress read and the 632 of the external "
         "check). The development readings are cross-fitted (weights fitted without the molecule's fold) and paired with the term as built "
         "refitted the same way.", "",
         "## The diagnosis (development folds)", "",
         "| | Enveda natural products | TIMS Bench plant standards | Public natural products, never seen |", "|---|---|---|---|"]
    rows = [("molecules (answer shortlisted with an isomer)", "molecules", "{}"),
            ("pairs: answer against an isomer placed above it", "pairs_answer_vs_same_formula_above", "{}"),
            ("pairs with exactly the same explained peaks", "share_of_pairs_with_identical_explained_peaks", "{:.1%}"),
            ("pairs where the isomer above explains as many peaks or more", "pairs: share where the candidate above explains as many peaks or more", "{:.1%}"),
            ("pairs: peaks explained, answer / isomer above (medians)", "pairs: peaks explained, answer and candidate above (medians)", "{0[0]:g} / {0[1]:g}"),
            ("pairs: share of intensity explained, answer / isomer above", "pairs: share of intensity explained, answer and candidate above (means)", "{0[0]:.3f} / {0[1]:.3f}"),
            ("molecules whose isomers all explain the same peaks", "share_of_molecules_where_every_isomer_explains_the_same_peaks", "{:.1%}"),
            ("molecules whose answer explains no peak", "share_of_molecules_whose_answer_explains_no_peak", "{:.1%}"),
            ("answer's explained intensity by its best explanation: one acyclic cut / ring opening / two acyclic cuts",
             "answer_explained_intensity_by_depth (one acyclic cut, ring opening, two acyclic cuts)", "{0[0]:.0%} / {0[1]:.0%} / {0[2]:.0%}"),
            ("answer's explained intensity: no hydrogen shift / one", "answer_explained_intensity_by_hydrogen_shift (0, 1)", "{0[0]:.0%} / {0[1]:.0%}"),
            ("intensity no isomer of the formula explains", "share_of_intensity_no_isomer_explains", "{:.1%}"),
            ("the same, one cut deeper", "share_of_intensity_no_isomer_explains_one_cut_deeper", "{:.1%}"),
            ("intensity the answer alone explains", "share_of_intensity_only_the_answer_explains", "{:.2%}")]
    for lab, k, f in rows:
        L.append(f"| {lab} | " + " | ".join(f.format(dg[ds][k]) for ds in DEV) + " |")
    L += ["", "The term as built gives a peak no isomer explains 0 (its log ratio is log(0.2 / 0.2)), so those peaks already count for nothing.", "",
          "## The variants (development folds)", "",
          "Inside the formula: the answer's median place among the shortlisted candidates of its formula by the term alone (mid-rank for ties), "
          "Enveda natural products / Public natural products never seen; for a variant of the loss term, that term's. The readings: MRR@25, "
          "cross-fitted, paired with the term as built refitted the same way, 95 % bootstrap interval; (no ref.) hides every reference spectrum of "
          "the molecule, (board-like) hides the twins. TIMS Bench plant standards holds 17 molecules: its column counts the molecules that rise and fall.", "",
          "| variant | inside the formula | f (all folds) | pooled, no ref. | pooled, board-like | Enveda, no ref. | Enveda, board-like | TIMS Bench, no ref.: rise / fall | Public NP never seen, no ref. |",
          "|---|---|---:|---|---|---|---|---|---|"]
    def tims(r):
        x = r["timsbench_plant_standards"]["noref"].get(vs) or r["timsbench_plant_standards"]["noref"]["against the shipped default"]
        return f"{x['higher']} / {x['lower']}"

    for name, v in rec["variants"].items():
        ins = v["inside_formula"].get("the term in place of the loss term", v["inside_formula"])
        r = v["readings"]
        g = (lambda ds, c: fmt(r[ds][c].get(vs) or r[ds][c]["against the shipped default"]))
        L.append(f"| {name}{' (chosen)' if name == ch['variant'] else ''} | {ins['enveda_natural_products']['median_place']:g} / {ins['public_natural_products']['median_place']:g} | "
                 f"{v['fit_all_folds']['f']:.2f} | {g('pooled', 'noref')} | {g('pooled', 'twins')} | {g('enveda_natural_products', 'noref')} | "
                 f"{g('enveda_natural_products', 'twins')} | {tims(r)} | {g('public_natural_products', 'noref')} |")
    L += ["", "The first row reads the term as built cross-fitted against the shipped default set (fitted on every fold).", "",
          "The variants: (a) each explained peak weighted by log((n + 1) / (k + 0.5)), k of the formula's n shortlisted isomers explaining it, "
          "with intensity to the power 0, 0.5 or 1; (b) the explanation's weight by its cost: kinds 1, 2, 3 are one acyclic cut, a ring opening "
          "(two bonds of one ring) and two acyclic cuts (no aromatic bond is ever cut); (c) a kind-2 or kind-3 fragment cut once more at an acyclic "
          "bond (a ring opening and a cut, or three cuts), weighted 0.125 to 1; (d) the share of intensity explained, or a penalty for intense peaks "
          "(10 % of the base peak) left unexplained; (e) the loss term off, or in its place (or beside it) a credit for pairs of explained peaks whose "
          "fragments are nested (the lighter a proper substructure of the heavier: a neutral loss between two fragment ions; fragments of kinds 1 "
          "to 4, or of kinds 1 to 3), as the sum over such pairs of the square root of the product of the two peaks' weights, or as the share of the weight in peaks "
          "of such a pair; (f) the spectra summed, not "
          "averaged, or only some adducts' spectra; (g) peaks below 5 or 10 % of the base peak dropped; and the smoothing eps and a tighter peak "
          "tolerance (2.5 mDa or 5 ppm). The archive's frag3 and bond-dissociation-energy scorers were not repeated.", "",
          "## The choice, the guard and the external check", "",
          f"Chosen: **{ch['variant']}**. Why: {ch['why']}. Its weights on every development fold: f {st['weights']['f']:.4f}, l {st['weights']['l']:.4f}, "
          f"an {st['weights']['an']:.4f}.", "",
          "The guard (the protocol's section of 13:40), read before the external check: GNPS timsTOF stress, the molecules the ranker never saw, "
          "folds 0 to 4, paired with the default set:", "",
          "| GNPS timsTOF stress, never seen | n | no reference | board-like |", "|---|---:|---|---|"]
    for k in ("every answer", "annotated answers", "PubChem-only answers"):
        L.append(f"| {k} | {st['no reference'][k]['n']} | {fmt(st['no reference'][k])} | {fmt(st['board-like (twins hidden)'][k])} |")
    L += ["", "The external check, read once, board-like (twins hidden), paired by molecule with the default set:", "",
          "| | n | default set | the variant | difference | rise / fall |", "|---|---:|---:|---:|---|---|"]
    for lab, x in c22.items():
        L.append(f"| CASMI 2022 transfer: {lab} | {x['n']} | {x['base']:.4f} | {x['new']:.4f} | {fmt(x)} | {x['higher']} / {x['lower']} |")
    x = ex["casmi2017"]["board-like (twins hidden)"]["whole dataset"]
    L += [f"| CASMI 2017, whole dataset | {x['n']} | {x['base']:.4f} | {x['new']:.4f} | {fmt(x)} | {x['higher']} / {x['lower']} |", "",
          f"The forecast (the board has moved by 0.26 to 0.57 of the key row's gain): {ex['forecast']['range'][0]:.4f} to {ex['forecast']['range'][1]:.4f} "
          "against 0.409, well inside the board's noise of 0.03. No other variant was read on the external check.", "",
          "## Cost", "",
          "Nothing ships. Measured on this box (load about 35) per shortlisted candidate: the structures of `fragments.py` 1.2 to 1.7 ms and the "
          "explanations by kind and hydrogen shift 0.07 to 0.09 ms; the atom sets with one cut deeper 2.6 ms (half of it the check against "
          "`fragments.py`; 100 fragments of kinds 1 to 3 and 270 of kind 4 per structure on Enveda natural products) and their explanations with "
          "the nested pairs 0.9 ms. A variant of (a), (b), (d), (f) or (g) costs nothing beyond the term as built; (c) or (e) would add about 2 to 3 "
          "ms per candidate, about 25 s for the hidden test's 40,000 shortlisted candidates on 4 cores (estimated, not measured on Kaggle).", "",
          "## Reproduce", "",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants_extract.py DATASET [--subset IDS.txt]",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py explain DATASET ... [--sets]",
          "    FRAGMENT_TOL=0.0025,5 .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py explain DATASET ...",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py diagnose",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py development",
          f"    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py stress --variant \"{ch['variant']}\"",
          f"    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py external --variant \"{ch['variant']}\"",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/fragment_variants.py page", "",
          "The runs read: `/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share` (view `up_to_3_spectra`). The "
          "tables and explanations are cached in this checkout's `build/isomer_rank/fragment_variants/`. The record: "
          "[fragment_variants.json](fragment_variants.json).", ""]
    PAGE.write_text("\n".join(L))
    log(f"wrote {PAGE}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("explain")
    s.add_argument("datasets", nargs="+")
    s.add_argument("--processes", type=int, default=4)
    s.add_argument("--sets", action="store_true", help="the atom sets: kinds 1 to 4 and the nested peak pairs (fragment_sets.py)")
    sub.add_parser("diagnose")
    s = sub.add_parser("development")
    s.add_argument("--only", nargs="+")
    s = sub.add_parser("stress")
    s.add_argument("--variant", required=True)
    s = sub.add_parser("external")
    s.add_argument("--variant", required=True)
    sub.add_parser("page")
    a = ap.parse_args()
    {"page": cmd_page, "explain": cmd_explain, "diagnose": cmd_diagnose, "development": cmd_development, "stress": cmd_stress, "external": cmd_external}[a.cmd](a)


if __name__ == "__main__":
    main()
