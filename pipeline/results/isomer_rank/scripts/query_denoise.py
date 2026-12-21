"""Cleaner query spectra for the spectral terms of the ranking stage, read from the default set's existing runs
(17 November 2026).

Every query spectrum is cleaned once (clean/peaks.py) and every spectral term reads it whole. This harness filters the
QUERY only (the references, the simulations and the trained models unchanged) before each term reads it, and reads what
that does to the default set `ranker-glacier-fragments-analogues`, its weights held:

  top N     the N most intense peaks (20, 40, 60, 100)
  floor x   peaks at x of the base peak or more (0.5 %, 1 %, 2 %, 5 %)
  iso       isotope peaks removed: a peak 1.00336 Da (within ISO_TOL) above a more intense one
  expl      only peaks that a sub-formula of the molecule's handed-on formulas explains (the formula scorer's ion space,
            carriers and tolerance: pipeline/formula_rank/score.py, spectra.py), the union over its formulas
  expl_pf   the same per candidate formula: a candidate is compared on the peaks its own formula explains (GLACIER's
            cosine, the fragment and loss terms and the ranker's cosine; the analogue term reads the union)
  sqrt      intensities square-rooted (the ranker's cosine and the analogue term only: GLACIER's and the fragment terms
            already take square roots)
  merged    for a molecule with two or more spectra of one adduct, their merged spectrum as one more spectrum

The terms recomputed from a filtered query, on each molecule's shortlisted candidates (the default's shortlist, held):
GLACIER's cosine (the stores of simulations; nothing simulated), the fragment and loss terms, the analogue term, and the
ranker's cosine (the filtered query spectra embedded, the shortlisted candidates embedded again: the cosine caches keep
the query vectors and the (candidate, spectrum) cosines, not the candidates' vectors). A candidate beyond the shortlist
keeps its default score. Each term's change is added to the default score: score' = score + w * (term_F - term_none), so
that the filter "none" gives the default set's places exactly.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py describe
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py capture DATASET      (the default run's every candidate)
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py terms DATASET [--population dev|stress|all] [--filters ...]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py development
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py choose --filter F --terms T --why ...
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py stress | external | page
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/query_denoise.py write-set | stage-check DATASET   (the branch exp-query-denoise-stage:
        the chosen filter as the set ranker-glacier-fragments-analogues-iso, and the stage run with it against the harness)

Writes build/isomer_rank/query_denoise/ (this checkout) and pipeline/results/isomer_rank/query_denoise.json and .md.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

TREE = Path(os.environ.get("DENOISE_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
VIEW = "up_to_3_spectra"
SET = "ranker-glacier-fragments-analogues"
BASE = SET.replace("-", "_")
MAIN = Path("/home/dean/mass-spec")
STORES = [MAIN / "build/glacier/simulations/MH_35eV", MAIN / "build/simulated_feature/simulations/MH_35eV", MAIN / "build/glacier/isomers/simulations/MH_35eV",
          Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV"), MAIN / "build/glacier/cache/MH_35eV"]
OUT = ROOT / "build" / "isomer_rank" / "query_denoise"
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "query_denoise.json"
PAGE = ROOT / "pipeline" / "results" / "isomer_rank" / "query_denoise.md"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
FILTERS = ("none", "top20", "top40", "top60", "top100", "floor0.005", "floor0.01", "floor0.02", "floor0.05", "iso", "expl", "expl_pf", "sqrt", "merged")
TERMS = ("cosine", "glacier", "frag", "ana")  # frag: the fragment and loss terms together
ISO = 1.0033548
ISO_TOL_DA, ISO_TOL_PPM = 0.01, 20.0
CUT = 25
CONDS = ("nolib", "twins", "noref")
PROCESSES = int(os.environ.get("DENOISE_PROCESSES", "6"))


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------------ the filters

def parse_formula(s: str) -> np.ndarray | None:
    from pipeline.formula.rules import ELEMENTS
    out = np.zeros(len(ELEMENTS), np.int64)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", s or ""):
        if el not in ELEMENTS:
            return None
        out[ELEMENTS.index(el)] += int(n) if n else 1
    return out if out.any() else None


@functools.lru_cache(maxsize=200_000)
def _pairs(key: int):
    from pipeline.formula.rules import unpack_keys
    from pipeline.formula_rank import score as FS
    return FS.pairs(unpack_keys(np.array([key], np.uint64))[0])


def explained(pairs, mz: np.ndarray, adduct: str) -> np.ndarray:
    """Per peak: whether an ion of the formula's sub-formulas (the formula scorer's space: pairs) lies within the scorer's
    tolerance of the peak minus one of the adduct's carriers."""
    from clean.adducts import ADDUCTS, K, NA, PROTON
    from pipeline.formula_rank import score as FS
    from pipeline.formula_rank import spectra as SP
    a = ADDUCTS.get(adduct)
    hit = np.zeros(len(mz), bool)
    if pairs is None or a is None or len(mz) == 0:
        return hit
    carriers = [PROTON] if a[0] > 0 else [-PROTON]
    if adduct == "[M+Na]+":
        carriers.append(NA)
    elif adduct == "[M+K]+":
        carriers.append(K)
    tol = SP.tolerance(mz)
    for c in carriers:
        best, _, _ = FS.match(pairs, mz - c, tol, window=None)
        hit |= np.isfinite(best)
    return hit


def isotope_peaks(mz: np.ndarray, it: np.ndarray) -> np.ndarray:
    """Per peak: whether it lies ISO above a more intense peak (within max(ISO_TOL_DA, ISO_TOL_PPM))."""
    if len(mz) < 2:
        return np.zeros(len(mz), bool)
    target = mz - ISO
    tol = np.maximum(ISO_TOL_DA, ISO_TOL_PPM * 1e-6 * mz)
    lo = np.searchsorted(mz, target - tol, "left")
    hi = np.searchsorted(mz, target + tol, "right")
    out = np.zeros(len(mz), bool)
    for j in np.flatnonzero(hi > lo):
        if (it[lo[j]:hi[j]] > it[j]).any():
            out[j] = True
    return out


ISO2 = 2 * ISO
FOLDS = {"isofold": (ISO_TOL_DA, ISO_TOL_PPM), "isofold005": (0.005, 0.0), "isofold010": (0.01, 0.0),  # the follow-up's variants (a) and (c)
         "isofold002": (0.002, 0.0)}  # and 2 mDa, below the 4.47 mDa between 13C - 12C (1.00336 Da) and one hydrogen (1.00783 Da)


def fold_isotopes(mz: np.ndarray, it: np.ndarray, tol_da: float, tol_ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """Each isotope peak's intensity added to its monoisotopic parent and the isotope peak removed: a peak ISO above a
    more intense peak (M+1; through that peak to its own parent when it is itself an M+1, so M+2 follows its M+1), or 2
    ISO above a more intense parent that is not itself an isotope peak (M+2), within max(tol_da, tol_ppm); the most
    intense parent when several match. m/z ascending."""
    n = len(mz)
    if n < 2:
        return mz, it
    root = np.arange(n)
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * mz)
    for j in range(n):
        best = -1
        for shift, need_root in ((ISO, False), (ISO2, True)):
            lo = np.searchsorted(mz, mz[j] - shift - tol[j], "left")
            hi = np.searchsorted(mz, mz[j] - shift + tol[j], "right")
            for i in range(lo, hi):
                if i < j and it[i] > it[j] and (not need_root or root[i] == i) and (best < 0 or it[i] > it[best]):
                    best = i
            if best >= 0:
                break
        if best >= 0:
            root[j] = root[best]
    keep = root == np.arange(n)
    out = np.zeros(n)
    np.add.at(out, root, it)
    return mz[keep], out[keep]


def merge_spectra(group: list) -> dict:
    """One merged spectrum of a molecule's spectra of one adduct: each normalised to its base peak, pooled, points within
    20 ppm merged (clean.peaks.merge_close), the base peak 1, at most 300 peaks."""
    from clean.peaks import PARAMS, merge_close
    mz = np.concatenate([s["mz"] for s in group])
    it = np.concatenate([s["it"] / s["it"].max() for s in group if len(s["it"])] or [np.zeros(0)])
    if len(mz) == 0:
        return {**group[0], "mz": mz, "it": it}
    o = np.argsort(mz, kind="stable")
    mz, it = merge_close(mz[o], it[o], PARAMS["merge_ppm"])
    if len(mz) > PARAMS["cap"]:
        top = np.sort(np.argsort(-it, kind="stable")[:PARAMS["cap"]])
        mz, it = mz[top], it[top]
    energies = sorted({e for s in group for e in (s.get("energies") or []) if e is not None})
    return {**group[0], "mz": mz, "it": it / it.max(), "energies": energies or group[0].get("energies")}


def filtered(spectra: list, f: str, formulas=None) -> list:
    """A molecule's spectra (dicts with mz, it, precursor, adduct, instrument, energies) under the filter `f`;
    `formulas` the formula keys whose sub-formulas explain the kept peaks (expl and expl_pf)."""
    if f == "none":
        return spectra
    if f == "merged":
        out = list(spectra)
        by: dict = {}
        for s in spectra:
            by.setdefault(s["adduct"], []).append(s)
        for a, g in by.items():
            if len(g) >= 2:
                out.append(merge_spectra(g))
        return out
    out = []
    for s in spectra:
        mz, it = s["mz"], s["it"]
        if len(mz) == 0:
            out.append(s)
            continue
        if f.startswith("top"):
            n = int(f[3:])
            keep = np.zeros(len(mz), bool)
            keep[np.argsort(-it, kind="stable")[:n]] = True
        elif f.startswith("floor"):
            keep = it >= float(f[5:]) * it.max()
        elif f == "iso":
            keep = ~isotope_peaks(mz, it)
        elif f in ("expl", "expl_pf"):
            keep = np.zeros(len(mz), bool)
            for k in formulas:
                keep |= explained(_pairs(int(k)), mz, s["adduct"])
        elif f == "sqrt":
            out.append({**s, "it": np.sqrt(it)})
            continue
        elif f in FOLDS:
            fm, fi = fold_isotopes(mz, it, *FOLDS[f])
            out.append({**s, "mz": fm, "it": fi / fi.max()})
            continue
        else:
            raise ValueError(f)
        out.append({**s, "mz": mz[keep], "it": it[keep]})
    return out


# ------------------------------------------------------------------------------------------------------ the data

def run_dir(ds: str) -> Path:
    return TREE / ds / VIEW


def molecules_table(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(run_dir(ds) / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def population(ds: str, which: str) -> list[str]:
    d = molecules_table(ds)
    if which == "all":
        return sorted(d.index)
    sel = d.fold.isin(["0", "1", "2", "3", "4"])
    if ds in ("public_natural_products", STRESS):
        sel &= ~d.trained_on
    return sorted(d.index[sel])


def spectra_path(ds: str) -> Path:
    rec = json.loads((run_dir(ds) / f"isomer_rank_{BASE}_nolib" / "record.json").read_text())
    return Path(rec["input"]["spectra"])


def all_path(ds: str) -> Path:
    return OUT / f"{ds}_all.parquet"


def cmd_capture(a) -> None:
    """The default set's run, library off, with every candidate's raw scorer values (the loss decomposition's capture,
    scratchpad loss/capture.py, into this checkout's build/)."""
    from pipeline.isomer_rank import REFERENCE_DIR, combiner, stage
    from pipeline.isomer_rank import score as S
    ds = a.dataset
    OUT.mkdir(parents=True, exist_ok=True)
    cap: dict = {}
    _combine, _order = combiner.combine, combiner.order

    def combine(cfg, prior, scores, mol, without=None):
        cols, total = _combine(cfg, prior, scores, mol, without)
        cap.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
        return cols, total

    def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
        perm, promoted = _order(cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
        cap.update(short=short, perm=perm, formula_rank=formula_rank)
        return perm, promoted

    combiner.combine, combiner.order = combine, order
    run = run_dir(ds)
    rec = json.loads((run / f"isomer_rank_{BASE}_nolib" / "record.json").read_text())
    tmp = OUT / "stage" / ds
    t0 = time.time()
    stage.run(run / "formula_to_isomer", rec["input"]["spectra"], tmp, reference=None, hide=None, weights=SET, cosines=rec["input"]["cosines"], threads=1,
              processes=PROCESSES, analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
              simulations=[d for d in STORES if d.is_dir()], simulation_cache=False, log=lambda s: log(f"[{ds}] {s}"))
    x = pq.read_table(tmp / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
    y = pq.read_table(run / f"isomer_rank_{BASE}_nolib" / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
    same = len(x) == len(y) and (x.key.values == y.key.values).all() and (x.molecule_id.values == y.molecule_id.values).all()
    log(f"[{ds}] the same first 100 as the reading's run: {same} ({time.time() - t0:.0f} s)")
    if not same:
        raise SystemExit("the capture does not reproduce the reading's run")
    cols = ["molecule_id", "key", "formula_key", "formula_rank", "smiles"]
    c = pq.read_table(run / "formula_to_isomer" / "candidates.parquet", columns=cols).to_pandas()
    mol = cap["mol"]
    if len(c) != len(mol):
        raise SystemExit(f"duplicate keys: {len(c)} rows vs {len(mol)}; this harness assumes none")
    short = np.zeros(len(mol), bool)
    short[cap["short"]] = True
    sc, cl = cap["scores"], cap["cols"]
    t = pd.DataFrame({"molecule_id": c.molecule_id.values, "key": c.key.values, "formula_key": c.formula_key.values, "formula_rank": c.formula_rank.values,
                      "prior": cap["prior"], "formula": cl["formula"], "spectral": cl["spectral"], "score": cap["total"], "shortlisted": short})
    for k in ("cosine", "glacier", "frag", "loss", "ana"):
        t["raw_" + k] = sc[k]
    t["smiles"] = np.where(short, c.smiles.values, None)
    t.to_parquet(all_path(ds), index=False)
    for f in ("ranked.parquet", "molecules.parquet", "record.json"):
        (tmp / f).unlink(missing_ok=True)
    log(f"[{ds}] wrote {all_path(ds)}: {len(t):,} rows, {int(short.sum()):,} shortlisted")
    del S


def load_all(ds: str, mids=None) -> pd.DataFrame:
    """The capture's every candidate (the index: its row there), of the molecules `mids` (None: every one)."""
    t = pq.read_table(all_path(ds)).to_pandas() if mids is None else None
    if t is None:
        f = pq.ParquetFile(all_path(ds))
        keep = set(mids)
        parts, start = [], 0
        for g in range(f.metadata.num_row_groups):
            x = f.read_row_group(g).to_pandas()
            x.index = np.arange(start, start + len(x))
            start += len(x)
            parts.append(x[x.molecule_id.isin(keep)])
        t = pd.concat(parts)
    return t


def read_query(ds: str, mids: list[str]) -> dict:
    """{molecule_id: [spectrum dicts]} as the stage's scorers read them (stage.read_spectra with the ranker's columns)."""
    from pipeline.isomer_rank.stage import read_spectra
    out: dict = {m: [] for m in mids}
    have = set(pq.read_table(spectra_path(ds), columns=["molecule_id"]).column("molecule_id").to_pylist())
    mids = [m for m in mids if m in have]  # a molecule without a spectrum keeps none
    sp = read_spectra(spectra_path(ds), mids, ranker_columns=True)
    off = sp["off"]
    for i, m in enumerate(sp["mol"]):
        out[mids[m]].append({"mz": sp["mz"][off[i]:off[i + 1]], "it": sp["it"][off[i]:off[i + 1]], "precursor": sp["precursor"][i], "adduct": sp["adduct"][i],
                             "instrument": sp["instrument"][i], "energies": sp["energies"][i]})
    return out


# ------------------------------------------------------------------------------------------------------ the terms

def weights() -> dict:
    from pipeline.isomer_rank import combiner
    r = combiner.resolve(SET)
    return {"cosine": float(r["b"]), "glacier": float(r["c"]), "frag": float(r["f"]), "loss": float(r["l"]), "ana": float(r["an"]), "a": float(r["a"]),
            "glacier_sha256": r["glacier_sha256"], "eps": r.get("eps"), "analogue_eps": r.get("analogue_eps"), "adduct_weights_table": r.get("adduct_weights_table"),
            "ranker_sha256": r.get("ranker_sha256"), "pooling": r.get("pooling")}


def cmd_terms(a) -> None:
    """Every filter's raw terms on the shortlisted candidates of the population's molecules."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import analogue_term, fragment_term, simulated
    from pipeline.isomer_rank import fragments as F
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.isomer_rank.reference import Reference
    ds = a.dataset
    W = weights()
    mids = population(ds, a.population)
    t = load_all(ds, mids)
    log(f"[{ds}] read {len(t):,} candidates")
    s = t[t.shortlisted].copy()
    mids = sorted(set(s.molecule_id))
    code = {m: i for i, m in enumerate(mids)}
    s["mol"] = s.molecule_id.map(code).astype(np.int64)
    s = s.sort_values(["mol"], kind="stable")
    n = len(s)
    mol = s.mol.to_numpy(np.int64)
    fk = s.formula_key.to_numpy(np.uint64)
    smiles = s.smiles.to_numpy(object)
    keys = s.key.to_numpy(object)
    log(f"[{ds}] {len(mids)} molecules, {n:,} shortlisted candidates")
    query = read_query(ds, mids)
    formulas_of = {m: sorted(set(g.formula_key.astype(np.uint64).tolist())) for m, g in t.groupby("molecule_id")}
    # the molecule's handed-on formulas: every formula of its candidates
    filters = a.filters or list(FILTERS)
    res = {f: {} for f in filters}
    # GLACIER: the simulations once
    sims = simulated.store_lookup([d for d in STORES if d.is_dir()], set(smiles), glacier_sha256=W["glacier_sha256"], log=lambda m: log(f"[{ds}] {m}"))
    missing = set(smiles) - set(sims)
    log(f"[{ds}] GLACIER: {len(sims):,} simulations read, {len(missing)} missing")
    log(f"[{ds}] spectra read")
    # fragments: the structures once
    distinct = sorted(set(smiles))
    structs_of = dict(zip(distinct, F.structures(distinct, processes=PROCESSES)))
    structs = [structs_of[x] for x in smiles]
    log(f"[{ds}] structures done")
    # analogues: the index, the hide and the fingerprints once
    ref = Reference(REFERENCE_DIR)
    index = A.AnalogueIndex(ref, log=lambda m: log(f"[{ds}] {m}"))
    hidden, _ = A.read_hide(run_dir(ds) / "hide_noref.parquet", ref, molecules=set(mids))
    st = A.Structures()
    fp_cache: dict = {}
    _fp = A.fingerprint

    def fp(x):
        if x not in fp_cache:
            fp_cache[x] = _fp(x)
        return fp_cache[x]
    analogue_term.A.fingerprint = fp
    log(f"[{ds}] analogue index ready")
    # the ranker
    from pipeline.isomer_rank import contrastive
    from pipeline.isomer_rank.fingerprint import Workers
    ranker = contrastive.Ranker(contrastive.CHECKPOINT, threads=PROCESSES, expected_sha256=W["ranker_sha256"], log=lambda m: log(f"[{ds}] {m}"))
    with Workers(PROCESSES) as wk:
        fps = wk.submit(list(distinct)).get()
    emb_d = ranker.embed_dense(fps.dense(0, len(distinct)))
    emb_d[~fps.ok] = np.nan
    emb = emb_d[np.searchsorted(np.array(distinct, object), smiles)]
    log(f"[{ds}] candidates embedded")
    emb_cache: dict = {}
    bounds = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1], True])
    groups = [(mids[mol[bounds[i]]], np.arange(bounds[i], bounds[i + 1])) for i in range(len(bounds) - 1)]
    for f in filters:
        t0 = time.time()
        out = {k: np.full(n, np.nan) for k in ("cosine", "glacier", "frag", "loss", "ana")}
        per_formula = f == "expl_pf"
        # the units: (molecule, rows, its spectra under the filter); per formula for expl_pf
        units = []
        for m, r in groups:
            if per_formula:
                for k in np.unique(fk[r]):
                    rr = r[fk[r] == k]
                    units.append((m, rr, filtered(query[m], f, [k])))
            else:
                units.append((m, r, filtered(query[m], f, formulas_of[m]) if f == "expl" else filtered(query[m], f)))
        union = {m: filtered(query[m], "expl", formulas_of[m]) for m, _ in groups} if per_formula else None
        # GLACIER's cosine (sqrt: the term takes square roots already, so it is the default's)
        gf = "none" if f == "sqrt" else f
        g_spec, g_mol, g_sm, g_rows = {}, [], [], []
        for u, (m, r, sp) in enumerate(units):
            sp_ = sp if gf == f else query[m]
            comp = [c for c in (simulated.comparable(x["mz"], x["it"], x["precursor"], x["adduct"]) if x["adduct"] in simulated.FAMILY else None for x in sp_) if c is not None]
            if comp:
                g_spec[u] = comp
                g_mol += [u] * len(r)
                g_sm += list(smiles[r])
                g_rows += list(r)
        sims_ok = {k: v for k, v in sims.items()}
        g_sm_ok = [x if x in sims_ok else None for x in g_sm]
        if g_rows:
            keep = np.array([x is not None for x in g_sm_ok])
            gr = np.array(g_rows)[keep]
            out["glacier"][gr] = simulated.cosines(np.array(g_mol)[keep], np.array(g_sm, object)[keep], g_spec, sims_ok, processes=PROCESSES)
        tg = time.time()
        # the fragment and loss terms (sqrt: the default's)
        tables: dict = {}
        for m, r, sp in units:
            sp_ = sp if f != "sqrt" else query[m]
            prep = fragment_term.prepared([(x["mz"], x["it"], x["precursor"], x["adduct"]) for x in sp_])
            fr, lo = fragment_term.molecule_terms(np.ones(len(r)), fk[r], [structs[j] for j in r], prep, W["eps"] or fragment_term.EPS)
            out["frag"][r], out["loss"][r] = fr, lo
        tf = time.time()
        # the analogue term (expl_pf: the union)
        a_spec = {}
        for m, r, sp in units:
            a_spec.setdefault(m, union[m] if per_formula else sp)

        def query_of(c):
            sp = a_spec[mids[c]]
            return A.query_spectra({"ms2_mzs": [x["mz"] for x in sp], "ms2_normalized_intensities": [x["it"] for x in sp],
                                    "precursor_mz": [x["precursor"] for x in sp], "adduct": [x["adduct"] for x in sp]})
        ana, _ = analogue_term.terms(mol, np.arange(n), np.ones(n), fk, keys, lambda rows: smiles[rows], query_of, mids, index, st, hidden, n_scope=100,
                                     eps=W["analogue_eps"] or analogue_term.EPS, processes=PROCESSES, log=lambda x: None)
        out["ana"] = ana
        ta = time.time()
        # the ranker's cosine: the filtered spectra embedded, the adduct-weighted mean of the used ones
        if f == "none" and not a.check_ranker:
            out["cosine"] = s["raw_cosine"].to_numpy(np.float64).copy()  # the captured cosine (the check: --check-ranker)
            res[f] = out
            log(f"[{ds}] {f}: {time.time() - t0:.0f} s (glacier {tg - t0:.0f}, fragments {tf - tg:.0f}, analogues {ta - tf:.0f}; the ranker's cosine as captured)")
            continue
        if a.ranker_filters is not None and f not in a.ranker_filters and f != "none":
            out["cosine"][:] = np.nan  # not computed for this filter: read as the default's cosine, and recorded so
            res[f] = out
            log(f"[{ds}] {f}: {time.time() - t0:.0f} s (glacier {tg - t0:.0f}, fragments {tf - tg:.0f}, analogues {ta - tf:.0f}; the ranker's cosine not computed)")
            continue
        flat = [(u, x) for u, (m, r, sp) in enumerate(units) for x in sp]
        q = embed_cached(ranker, [x for _, x in flat], emb_cache)
        wts = contrastive.adduct_weights([x["adduct"] for _, x in flat], W["adduct_weights_table"])
        has = np.array([len(x["mz"]) > 0 for _, x in flat], bool)
        uid = np.array([u for u, _ in flat], np.int64)
        for u, (m, r, sp) in enumerate(units):
            ii = np.flatnonzero(uid == u) if False else None
            ii = np.arange(np.searchsorted(uid, u, "left"), np.searchsorted(uid, u, "right"))
            if not len(ii):
                continue
            fin = np.isfinite(q[ii]).all(axis=1)
            use = contrastive.used_spectra(has[ii], fin)
            if not use.any():
                continue
            sims_all = q[ii][use] @ emb[r].T
            out["cosine"][r] = contrastive.weighted_mean(sims_all, wts[ii][use], False)
        res[f] = out
        log(f"[{ds}] {f}: {time.time() - t0:.0f} s (glacier {tg - t0:.0f}, fragments {tf - tg:.0f}, analogues {ta - tf:.0f}, ranker {time.time() - ta:.0f}); spectra {len(flat)}, peaks {sum(len(x['mz']) for _, x in flat):,}")
    arrays = {"molecule_id": s.molecule_id.to_numpy(object), "key": keys}
    frame = pd.DataFrame(arrays)
    frame["row"] = s.index.to_numpy()
    for f, out in res.items():
        for k, v in out.items():
            frame[f"{f}|{k}"] = v
    path = OUT / f"{ds}_{a.population}_terms.parquet"
    if path.exists() and a.filters:  # adding filters to an earlier file
        old = pd.read_parquet(path)
        assert (old.row.values == frame.row.values).all()
        for c in frame.columns:
            if "|" in c:
                old[c] = frame[c]
        frame = old
    frame.to_parquet(path, index=False)
    # the check: the filter "none" against the captured raw values
    if "none" in res:
        chk = {}
        for k in ("cosine", "glacier", "frag", "loss", "ana"):
            x, y = res["none"][k], s["raw_" + k].to_numpy(np.float64)
            both = np.isfinite(x) & np.isfinite(y)
            chk[k] = {"max_abs_diff": float(np.abs(x[both] - y[both]).max()) if both.any() else None, "nan_mismatch": int((np.isfinite(x) != np.isfinite(y)).sum())}
        log(f"[{ds}] reproduction of the raw terms with no filter: {chk}")
        (OUT / f"{ds}_{a.population}_check.json").write_text(json.dumps(chk, indent=1))


def embed_cached(ranker, spectra: list, cache: dict) -> np.ndarray:
    """The ranker's embeddings of the spectra, each distinct model input (featurise.preprocess_spectrum: the 100 strongest
    peaks over the base peak, the precursor; the adduct, instrument and energies) embedded once over the filters."""
    from pipeline.isomer_rank.featurise import preprocess_spectrum
    keys = []
    for x in spectra:
        arr = preprocess_spectrum(x["mz"], x["it"], x["precursor"])
        keys.append((arr.tobytes(), x["adduct"], str(x["instrument"]), str(x["energies"])))
    new = [i for i, k in enumerate(keys) if k not in cache]
    first = {}
    for i in new:
        first.setdefault(keys[i], i)
    todo = list(first.values())
    if todo:
        v = ranker.embed_spectra([spectra[i]["mz"] for i in todo], [spectra[i]["it"] for i in todo], [spectra[i]["precursor"] for i in todo],
                                 [spectra[i]["adduct"] for i in todo], [spectra[i]["instrument"] for i in todo], [spectra[i]["energies"] for i in todo])
        for i, row in zip(todo, v):
            cache[keys[i]] = row
    return np.stack([cache[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)


# ------------------------------------------------------------------------------------------------------ the places

def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(run_dir(ds) / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


class Data:
    """One dataset's population: every candidate's default score, the shortlisted rows' terms by filter, the answers."""

    def __init__(self, ds: str, pop: str):
        from pipeline.evaluation import catalog
        self.ds = ds
        self.d = molecules_table(ds)
        self.mids = population(ds, pop)
        t = load_all(ds, self.mids).reset_index()
        self.t = t
        self.terms = pd.read_parquet(OUT / f"{ds}_{pop}_terms.parquet")
        pos = pd.Series(np.arange(len(t)), index=t["index"].to_numpy())
        self.srow = pos.loc[self.terms.row.to_numpy()].to_numpy()  # the shortlisted rows' positions in t
        self.W = weights()
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        self.acc = acc
        self.prom = {c: promoted(ds, c) for c in ("twins", "noref")}
        mol = t.molecule_id.to_numpy(object)
        self.bounds = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1], True])
        self.mol_of = [mol[self.bounds[i]] for i in range(len(self.bounds) - 1)]
        keys = t.key.to_numpy(object)
        self.is_acc = np.array([k in acc.get(m, ()) for m, k in zip(mol, keys)], bool)
        self.fr = t.formula_rank.to_numpy(np.int64)
        self.keys = keys
        self.score0 = t.score.to_numpy(np.float64)
        self.no_spectral = ~np.isfinite(t.spectral.to_numpy(np.float64))

    def raw(self, f: str, k: str) -> np.ndarray:
        return self.terms[f"{f}|{k}"].to_numpy(np.float64)

    def has(self, f: str, k: str) -> bool:
        return f"{f}|{k}" in self.terms and bool(np.isfinite(self.terms[f"{f}|{k}"].to_numpy(np.float64)).any())

    def score(self, choice: dict, refit: dict | None = None) -> np.ndarray:
        """The default score with the shortlisted rows' terms of `choice` ({term: filter}) recomputed; with `refit`
        ({scorer: weight}) those scorers' weights replaced too (the control)."""
        s = self.score0.copy()
        W = self.W
        for k in ("cosine", "glacier", "frag", "loss", "ana"):
            term = "frag" if k == "loss" else k
            f = choice.get(term, "none")
            w_new = W[k] if refit is None else refit.get(k, W[k])
            if f == "none" and w_new == W[k]:
                continue
            if k == "cosine" and not self.has(f, k):
                f = "none"  # the ranker's cosine not computed under this filter for this dataset: the default's
            new, old = np.nan_to_num(self.raw(f, k)), np.nan_to_num(self.raw("none", k))
            delta = w_new * new - W[k] * old
            if k == "cosine":
                delta = np.where(self.no_spectral[self.srow], 0.0, delta)
            s[self.srow] += delta
        return s

    def sets(self, choice: dict) -> tuple:
        """The comparison sets of the control's fit: each molecule's shortlisted candidates of the answer's formula (two
        or more), the offset (the score without the five scorers) and the scorers under `choice`."""
        tt = self.terms
        mol = tt.molecule_id.to_numpy(object)
        fk = self.t.formula_key.to_numpy()[self.srow]
        acc = np.array([k in self.acc.get(m, ()) for m, k in zip(mol, tt.key.to_numpy(object))], bool)
        names = ("cosine", "glacier", "frag", "loss", "ana")
        fs = {k: choice.get("frag" if k == "loss" else k, "none") for k in names}
        fs = {k: (f if self.has(f, k) else "none") for k, f in fs.items()}
        X = np.column_stack([np.nan_to_num(self.raw(fs[k], k)) for k in names])
        X0 = np.column_stack([np.nan_to_num(self.raw("none", k)) for k in names])
        off = self.score0[self.srow] - X0 @ np.array([self.W[k] for k in names])
        out = []
        for i in np.flatnonzero(acc):
            same = np.flatnonzero((mol == mol[i]) & (fk == fk[i]))
            if len(same) >= 2 and not self.no_spectral[self.srow][i]:
                out.append((X[same], off[same], int(np.flatnonzero(same == i)[0])))
        return out


    def places(self, s: np.ndarray) -> pd.DataFrame:
        rows = []
        for i, m in enumerate(self.mol_of):
            a, b = self.bounds[i], self.bounds[i + 1]
            acc = self.is_acc[a:b]
            pl = {}
            sc, fr = s[a:b], self.fr[a:b]
            idx = np.arange(b - a)
            for cond in CONDS:
                first = [] if cond == "nolib" else self.prom[cond].get(m, [])
                pa_ = next((j + 1 for j, k in enumerate(first) if k in self.acc.get(m, ())), None)
                if pa_ is not None:
                    pl[cond] = float(pa_)
                    continue
                mask = np.isin(self.keys[a:b], first) if first else np.zeros(b - a, bool)
                cand = np.flatnonzero(acc & ~mask)
                if not len(cand):
                    pl[cond] = np.nan
                    continue
                keep = ~mask
                best = min(int((keep & ((sc > sc[j]) | ((sc == sc[j]) & ((fr < fr[j]) | ((fr == fr[j]) & (idx < j)))))).sum()) for j in cand)
                pl[cond] = float(len(first) + 1 + best)
            rows.append((m, pl["nolib"], pl["twins"], pl["noref"]))
        p = pd.DataFrame(rows, columns=["molecule_id", "nolib", "twins", "noref"]).set_index("molecule_id")
        for m in self.mids:  # a molecule without a candidate counts, at no place
            if m not in p.index:
                p.loc[m] = [np.nan, np.nan, np.nan]
        return p.loc[self.mids]

    def rr(self, p: pd.DataFrame) -> pd.DataFrame:
        reach = self.d.reachable.reindex(p.index).to_numpy()
        out = pd.DataFrame(index=p.index)
        for c in CONDS:
            x = p[c].to_numpy()
            v = np.where(np.isfinite(x) & (x <= CUT), 1.0 / np.where(np.isfinite(x), x, 1), 0.0)
            out[c] = v if c == "nolib" else np.where(reach, v, 0.0)
        return out

    def check(self) -> dict:
        p = self.places(self.score0)
        diff = 0
        for m in p.index:
            for c in CONDS:
                ref = self.d.at[m, f"place_{BASE}_{c}"]
                mine = p.at[m, c]
                if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref or (mine > 100 and (pd.isna(ref) or ref > 100))):
                    diff += 1
        return {"molecules": len(p), "places_that_differ": diff}

    def inside(self, f: str, term: str) -> dict:
        """The term alone inside the answer's formula: the answer's place among the shortlisted candidates of its formula
        by the term's value (ties shared), over molecules whose answer is shortlisted with at least one same-formula rival."""
        tt = self.terms
        if not self.has(f, "frag" if term == "frag" else term):
            return {"n": 0, "median_place": None, "share_first": None}
        if term == "frag":
            v = self.W["frag"] * np.nan_to_num(self.raw(f, "frag")) + self.W["loss"] * np.nan_to_num(self.raw(f, "loss"))
        else:
            v = np.nan_to_num(self.raw(f, term), nan=-np.inf)
        acc = np.array([k in self.acc.get(m, ()) for m, k in zip(tt.molecule_id.to_numpy(object), tt.key.to_numpy(object))], bool)
        fk = self.t.formula_key.to_numpy()[self.srow]
        places = []
        mol = tt.molecule_id.to_numpy(object)
        for i in np.flatnonzero(acc):
            same = np.flatnonzero((mol == mol[i]) & (fk == fk[i]))
            if len(same) < 2:
                continue
            others = same[same != i]
            places.append(1 + (v[others] > v[i]).sum() + 0.5 * (v[others] == v[i]).sum())
        places = np.array(places)
        return {"n": int(len(places)), "median_place": float(np.median(places)) if len(places) else None,
                "share_first": round(float((places == 1).mean()), 4) if len(places) else None}


def fit_control(sets: list, start: dict) -> dict:
    """b, c, f, l and an maximising the mean log-probability of the answer within its comparison set (a softmax of the
    offset plus the weighted scorers), as fit.py's evidence fit does (its sets also hold the answer's class only)."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    names = ("cosine", "glacier", "frag", "loss", "ana")

    def nll(w):
        tot, grad = 0.0, np.zeros(len(w))
        for X, off, a in sets:
            z = off + X @ w
            lse = logsumexp(z)
            p = np.exp(z - lse)
            tot -= z[a] - lse
            grad -= X[a] - p @ X
        return tot / len(sets), grad / len(sets)
    r = minimize(nll, np.array([start[k] for k in names]), jac=True, method="L-BFGS-B")
    return {k: float(x) for k, x in zip(names, r.x)} | {"nll": float(r.fun), "sets": len(sets)}


def paired(b: np.ndarray, n: np.ndarray, reps: int = 2000, seed: int = 0) -> dict:
    b, n = np.asarray(b, float), np.asarray(n, float)
    if len(b) == 0:
        return {"n": 0}
    d = n - b
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (reps, len(d)))].mean(1)
    return {"n": int(len(d)), "base": round(float(b.mean()), 4), "new": round(float(n.mean()), 4), "difference": round(float(d.mean()), 4),
            "interval": [round(float(np.quantile(bs, 0.025)), 4), round(float(np.quantile(bs, 0.975)), 4)],
            "higher": int((d > 0).sum()), "lower": int((d < 0).sum())}


def choices() -> list[tuple[str, dict]]:
    out = []
    for f in FILTERS[1:]:
        for term in TERMS:
            if f == "sqrt" and term in ("glacier", "frag"):
                continue  # those terms take square roots already
            out.append((f"{f} on {term}", {term: f}))
        out.append((f"{f} on all", {term: f for term in TERMS}))
    return out


def cmd_development(a) -> None:
    data = {}
    path = Path(a.record) if a.record else RECORD
    rec = json.loads(path.read_text()) if path.exists() else {}
    rec["reproduction"] = {}
    for ds in a.datasets:
        data[ds] = Data(ds, "dev")
        rec["reproduction"][ds] = data[ds].check()
        log(f"{ds}: reproduction {rec['reproduction'][ds]}")
    have = [f for f in FILTERS if all(f"{f}|glacier" in x.terms for x in data.values())]
    rec["filters_read"] = have
    rec["ranker_computed"] = {ds: [f for f in have if x.has(f, "cosine")] for ds, x in data.items()}
    base = {ds: x.rr(x.places(x.score0)) for ds, x in data.items()}
    rec["development"] = {}
    rec["inside"] = {}
    for ds, x in data.items():
        rec["inside"][ds] = {f: {term: x.inside(f, term) for term in TERMS} for f in have}
    per_mol = []
    for lab, ch in choices():
        if any(f not in have for f in ch.values()):
            continue
        r = {}
        frames_b, frames_n = [], []
        for ds, x in data.items():
            n = x.rr(x.places(x.score(ch)))
            b = base[ds]
            r[ds] = {c: paired(b[c].to_numpy(), n[c].to_numpy()) for c in ("noref", "twins")}
            frames_b.append(b)
            frames_n.append(n)
            per_mol.append(n.assign(dataset=ds, choice=lab))
        B, N = pd.concat(frames_b), pd.concat(frames_n)
        r["pooled"] = {c: paired(B[c].to_numpy(), N[c].to_numpy()) for c in ("noref", "twins")}
        rec["development"][lab] = r
        e = r.get("enveda_natural_products", r["pooled"])
        log(f"{lab}: Enveda noref {e['noref']['difference']:+.4f} {e['noref']['interval']}, board-like {e['twins']['difference']:+.4f}; "
            f"pooled noref {r['pooled']['noref']['difference']:+.4f} {r['pooled']['noref']['interval']}")
    path.write_text(json.dumps(rec, indent=1, default=float))
    pd.concat(per_mol).to_parquet(OUT / "development_per_molecule.parquet")
    if a.control:
        control(data, rec, have)
        path.write_text(json.dumps(rec, indent=1, default=float))


def control(data: dict, rec: dict, have: list) -> None:
    """The control: b, c, f, l and an refitted (fit_control) on the development molecules' comparison sets, with no
    filter and with each filter on every term; each read with its own refitted weights against the refit without a
    filter (in-sample: the same five weights fitted on the same molecules for both)."""
    names = ("cosine", "glacier", "frag", "loss", "ana")
    W0 = next(iter(data.values())).W
    fits, rr_ = {}, {}
    for f in have:
        ch = {term: f for term in TERMS if not (f == "sqrt" and term in ("glacier", "frag"))}
        sets = [s for x in data.values() for s in x.sets(ch)]
        fit = fit_control(sets, {k: W0[k] for k in names})
        fits[f] = fit
        frames = []
        for ds, x in data.items():
            frames.append(x.rr(x.places(x.score(ch, refit={k: fit[k] for k in names}))).assign(dataset=ds))
        rr_[f] = pd.concat(frames)
        log(f"control {f}: {', '.join(f'{k} {fit[k]:.3f}' for k in names)}; nll {fit['nll']:.4f} over {fit['sets']} sets")
    out = {"fits": fits, "readings": {}}
    b = rr_["none"]
    for f in have[1:]:
        n = rr_[f]
        out["readings"][f] = {g: {c: paired(b[c].to_numpy()[sel], n[c].to_numpy()[sel]) for c in ("noref", "twins")}
                              for g, sel in (("enveda_natural_products", (b.dataset == "enveda_natural_products").to_numpy()), ("pooled", np.ones(len(b), bool)))}
    base = pd.concat([x.rr(x.places(x.score0)).assign(dataset=ds) for ds, x in data.items()])
    out["refit_none_against_the_default"] = {c: paired(base[c].to_numpy(), b[c].to_numpy()) for c in ("noref", "twins")}
    rec["control"] = out


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    rec["chosen"] = {"label": a.label, "choice": json.loads(a.choice), "why": a.why}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_stress(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]["choice"]
    x = Data(STRESS, "dev")
    chk = x.check()
    b, n = x.rr(x.places(x.score0)), x.rr(x.places(x.score(ch)))
    k = x.d.klass.reindex(b.index).to_numpy()
    out = {"reproduction": chk}
    for lab, sel in (("every", np.ones(len(b), bool)), ("annotated", k == "annotated"), ("pubchem_only", k == "pubchem_only")):
        out[lab] = {c: paired(b[c].to_numpy()[sel], n[c].to_numpy()[sel]) for c in ("noref", "twins")}
    rec["stress_guard"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(out))


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]["choice"]
    if rec.get("external") and not a.recount:
        raise SystemExit("the external check was read already: the first reading counts")
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "choice": ch, "label": rec["chosen"]["label"]}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for ds in EXTERNAL:
        x = Data(ds, "all")
        chk = x.check()
        b, n = x.rr(x.places(x.score0)), x.rr(x.places(x.score(ch)))
        dd = x.d.loc[b.index]
        never = (~dd.trained_on & dd.reachable & dd.no_reference_left).to_numpy()
        strata = {"whole dataset": np.ones(len(dd), bool)}
        if ds == "casmi2022_transfer":
            strata = {"key row: never seen, no reference spectrum left, annotated answer": never & (dd.klass == "annotated").to_numpy(),
                      "PubChem-only answers of the same stratum": never & (dd.klass == "pubchem_only").to_numpy(),
                      "the whole stratum (never seen, no reference spectrum left)": never, **strata}
        rec["external"][ds] = {"reproduction": chk,
                               "board-like (twins hidden)": {s: paired(b.twins.to_numpy()[sel], n.twins.to_numpy()[sel]) for s, sel in strata.items()},
                               "no reference": {s: paired(b.noref.to_numpy()[sel], n.noref.to_numpy()[sel]) for s, sel in strata.items()}}
        log(f"{ds}: {chk} {json.dumps(rec['external'][ds]['board-like (twins hidden)'])}")
    key = rec["external"]["casmi2022_transfer"]["board-like (twins hidden)"]["key row: never seen, no reference spectrum left, annotated answer"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key["difference"], 4), round(0.409 + 0.57 * key["difference"], 4)]}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


# ------------------------------------------------------------------------------------------------------ the description

def describe_rows(spectra: list, answer_counts) -> list[dict]:
    from pipeline.formula_rank import score as FS
    out = []
    p = FS.pairs(answer_counts) if answer_counts is not None else None
    for x in spectra:
        mz, it = x["mz"], x["it"]
        if len(mz) == 0:
            continue
        srt = np.sort(it)[::-1]
        tot = it.sum()
        row = {"peaks": len(mz), "top10": srt[:10].sum() / tot, "top30": srt[:30].sum() / tot, "top60": srt[:60].sum() / tot,
               "iso_share": isotope_peaks(mz, it).mean(), "below_1pct": (it < 0.01).mean(), "below_5pct": (it < 0.05).mean()}
        if p is not None:
            h = explained(p, mz, x["adduct"])
            row["expl_peaks"] = h.mean()
            row["expl_intensity"] = it[h].sum() / tot
        out.append(row)
    return out


def cmd_describe(a) -> None:
    from pipeline.evaluation import catalog
    from clean.adducts import norm_adduct
    from clean.peaks import clean_peaks
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    table = {}
    for ds, pop in (("enveda_natural_products", "all"), ("public_natural_products", "never_seen"), ("casmi2022_transfer", "all")):
        d = molecules_table(ds)
        mids = sorted(d.index if pop == "all" else d.index[~d.trained_on])
        ans = catalog.answers(ds).groupby("case_id").formula.first().to_dict()
        q = read_query(ds, mids)
        rows = []
        for m in mids:
            rows += describe_rows(q[m], parse_formula(ans.get(m)))
        table[ds + ("" if pop == "all" else ", never seen")] = summary(rows, len(mids))
        log(f"{ds}: {table[ds + ('' if pop == 'all' else ', never seen')]}")
    t = pq.read_table(MAIN / "data/competition/test.parquet", columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
    rows, raw = [], []
    for r in t.itertuples(index=False):
        raw.append(len(r.ms2_mzs) if r.ms2_mzs is not None else 0)
        c = clean_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if c is None:
            continue
        rows += describe_rows([{"mz": c[0], "it": c[1], "adduct": norm_adduct(r.adduct)}], None)
    table["placeholder test file (data/competition/test.parquet)"] = {**summary(rows, t.molecule_id.nunique()), "raw_peaks_median": float(np.median(raw)), "raw_peaks_max": int(max(raw))}
    rec["describe"] = table
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(table, indent=1, default=float))


def summary(rows: list, n_mol: int) -> dict:
    d = pd.DataFrame(rows)
    out = {"molecules": n_mol, "spectra": len(d), "peaks_median": float(d.peaks.median()), "peaks_p90": float(d.peaks.quantile(0.9)), "peaks_max": int(d.peaks.max())}
    for c in ("top10", "top30", "top60", "iso_share", "below_1pct", "below_5pct", "expl_peaks", "expl_intensity"):
        if c in d:
            out[c + "_median"] = round(float(d[c].median()), 3)
    return out


NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products, never seen", "pooled": "the three, pooled", "casmi2022_transfer": "CASMI 2022 transfer",
         "casmi2017": "CASMI 2017", STRESS: "GNPS timsTOF stress, never seen"}
TERM_NAMES = {"cosine": "the ranker's cosine", "glacier": "GLACIER's cosine", "frag": "the fragment and loss terms", "ana": "the analogue term"}


def fmt(x: dict) -> str:
    if not x or not x.get("n"):
        return "no molecule"
    lo, hi = x["interval"]
    return f"{x['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def cmd_page(a) -> None:
    rec = json.loads(RECORD.read_text())
    L = [f"# {rec['page']['title']}", "", *rec["page"]["summary"], ""]
    L += ["## The query spectra", "",
          "Per query spectrum after the current cleaning (clean/peaks.py; the placeholder test file cleaned here the same way), medians over "
          "spectra. \"Explained\" is the share of peaks (and of intensity) within the formula scorer's tolerance of an ion of a sub-formula of the "
          "answer's formula (pipeline/formula_rank/score.py: its ion space, carriers and tolerance of 5 mDa or 10 ppm), over every peak. An "
          "isotope peak lies 1.00336 Da above a more intense one (within 0.01 Da or 20 ppm).", "",
          "| spectra of | molecules | spectra | peaks (median, 90th centile, max) | intensity in the top 10 / 30 / 60 peaks | peaks below 1 % / 5 % of the base peak | isotope peaks | peaks explained | intensity explained |",
          "|---|---:|---:|---|---|---|---:|---:|---:|"]
    shown = {"enveda_natural_products": "Enveda natural products", "public_natural_products, never seen": "Public natural products, never seen",
             "casmi2022_transfer": "CASMI 2022 transfer"}
    for k, v in rec["describe"].items():
        ex = f"{v['expl_peaks_median']:.0%} | {v['expl_intensity_median']:.0%}" if "expl_peaks_median" in v else "no answer | no answer"
        L.append(f"| {shown.get(k, k)} | {v['molecules']} | {v['spectra']} | {v['peaks_median']:g}, {v['peaks_p90']:g}, {v['peaks_max']} | {v['top10_median']:.0%} / {v['top30_median']:.0%} / {v['top60_median']:.0%} | "
                 f"{v['below_1pct_median']:.0%} / {v['below_5pct_median']:.0%} | {v['iso_share_median']:.0%} | {ex} |")
    L += ["", *rec["page"].get("describe_note", []), "", "## Each term alone inside the answer's formula", "",
          "The answer's place among the shortlisted candidates of its formula by the term's value alone (ties shared), over the development "
          "molecules whose answer is shortlisted with at least one rival of its formula: the median place and the share placed first.", ""]
    for ds in DEV:
        ins = rec["inside"][ds]
        L += [f"**{NAMES[ds]}** (molecules: {ins['none']['cosine']['n']})", "", "| filter | " + " | ".join(TERM_NAMES[t] for t in TERMS) + " |", "|---|" + "---|" * len(TERMS)]
        for f in rec["filters_read"]:
            L.append(f"| {f} | " + " | ".join(f"{ins[f][t]['median_place']:g}, {ins[f][t]['share_first']:.1%}" if ins[f][t]["n"] else "-" for t in TERMS) + " |")
        L.append("")
    L += ["## The full score, weights held (development folds 0 to 4)", "",
          "MRR@25 paired by molecule against the default set, with a 95 % bootstrap interval; \"no reference\": every reference spectrum of the "
          "molecule hidden; board-like: the twins hidden. Each line applies one filter to one term (or to all four).", "",
          "| filter, term | Enveda, no reference | Enveda, board-like | TIMS Bench, no reference | Public NP never seen, no reference | pooled, no reference | pooled, board-like |",
          "|---|---|---|---|---|---|---|"]
    for lab, r in rec["development"].items():
        L.append(f"| {lab} | {fmt(r['enveda_natural_products']['noref'])} | {fmt(r['enveda_natural_products']['twins'])} | {fmt(r['timsbench_plant_standards']['noref'])} | "
                 f"{fmt(r['public_natural_products']['noref'])} | {fmt(r['pooled']['noref'])} | {fmt(r['pooled']['twins'])} |")
    if "control" in rec:
        c = rec["control"]
        L += ["", "## The control: b, c, f, l and an refitted under each filter", "",
              "The five weights fitted by the conditional log-likelihood of the answer within its formula's shortlisted candidates (fit.py's evidence "
              "fit, here over every class of the formula and with b too), on the development molecules, once without a filter and once with each "
              "filter on all four terms; each reading against the refit without a filter. The refit without a filter against the default set: "
              f"no reference {fmt(c['refit_none_against_the_default']['noref'])}, board-like {fmt(c['refit_none_against_the_default']['twins'])}.", "",
              "| filter | b | c | f | l | an | Enveda, no reference | pooled, no reference | pooled, board-like |", "|---|---:|---:|---:|---:|---:|---|---|---|"]
        for f in rec["filters_read"]:
            w = c["fits"][f]
            r = c["readings"].get(f)
            tail = " | ".join([fmt(r["enveda_natural_products"]["noref"]), fmt(r["pooled"]["noref"]), fmt(r["pooled"]["twins"])]) if r else "(the reference) | | "
            L.append(f"| {f} | {w['cosine']:.2f} | {w['glacier']:.2f} | {w['frag']:.2f} | {w['loss']:.2f} | {w['ana']:.2f} | {tail} |")
    if "chosen" in rec:
        ch = rec["chosen"]
        L += ["", "## The chosen variant", "", f"**{ch['label']}**. Why: {ch['why']}.", ""]
    if "stress_guard" in rec:
        g = rec["stress_guard"]
        L += ["## The guard: GNPS timsTOF stress, never seen, folds 0 to 4", "",
              "Read before the external check, never fitted on (the protocol's added section): the chosen variant against the default set.", "",
              "| answers | n | no reference | board-like |", "|---|---:|---|---|"]
        for k, lab in (("every", "every answer"), ("annotated", "annotated answers"), ("pubchem_only", "PubChem-only answers")):
            L.append(f"| {lab} | {g[k]['noref']['n']} | {fmt(g[k]['noref'])} | {fmt(g[k]['twins'])} |")
        L.append("")
    if "external" in rec and "casmi2022_transfer" in rec["external"]:
        ex = rec["external"]
        L += ["## The external check (read once)", "", f"Read once, on {ex['started']}, with the chosen variant; paired by molecule against the default set, "
              "board-like (twins hidden) and under no reference.", "",
              "| CASMI 2022 transfer | n | default set, board-like | with the filter | difference, board-like | rise / fall | difference, no reference |",
              "|---|---:|---:|---:|---|---|---|"]
        c22 = ex["casmi2022_transfer"]
        for lab, x in c22["board-like (twins hidden)"].items():
            y = c22["no reference"][lab]
            L.append(f"| {lab} | {x['n']} | {x['base']:.4f} | {x['new']:.4f} | {fmt(x)} | {x['higher']} / {x['lower']} | {fmt(y)} |")
        x, y = ex["casmi2017"]["board-like (twins hidden)"]["whole dataset"], ex["casmi2017"]["no reference"]["whole dataset"]
        L += [f"| CASMI 2017, whole dataset | {x['n']} | {x['base']:.4f} | {x['new']:.4f} | {fmt(x)} | {x['higher']} / {x['lower']} | {fmt(y)} |", "",
              f"The forecast: the board has moved by 0.26 to 0.57 of the key row's gain, so {ex['forecast']['range'][0]:.3f} to "
              f"{ex['forecast']['range'][1]:.3f} against 0.409, within the board's noise of 0.03.", ""]
    if "isotopes" in rec:
        iso = rec["isotopes"]
        c22 = rec["page"].get("isotopes_casmi", {})
        L += ["## Follow-up: isotope peaks folded into their parent for GLACIER's term", "", *rec["page"].get("isotopes_note", []), "",
              "GLACIER's term only, every weight held, development folds 0 to 4. Public NP is split by whether the peaks GLACIER's term reads "
              "hold an isotope peak (a peak 1.00336 Da above a more intense one, within 0.01 Da or 20 ppm). \"Folds gaining\" counts Enveda's five "
              "folds whose mean no-reference difference is above 0. \"Inside\" is GLACIER's term alone inside the answer's formula on Enveda: "
              "median place, share placed first (no filter: 3, 27.7 %). \"Test mix\" weighs the pooled no-reference change by the "
              "placeholder test file's molecules over five bins of that isotope share.", "",
              "| variant | Enveda, no reference | Enveda, board-like | folds gaining | TIMS Bench, no reference | Public NP with isotope peaks | Public NP without | inside | CASMI 2022 molecules changed | test mix |",
              "|---|---|---|---:|---|---|---|---|---:|---:|"]
        for f in ("iso", "isofold", "isofold005", "isofold010", "isofold002"):
            x = iso[f]
            e = x["enveda_natural_products"]
            gain = sum(v > 0 for v in x["enveda_by_fold_noref"].values())
            L.append(f"| {iso['variants'][f]} | {fmt(e['noref'])} | {fmt(e['twins'])} | {gain} of 5 | {fmt(x['timsbench_plant_standards']['noref'])} | "
                     f"{fmt(x['public_np_with_isotope_peaks']['noref'])} (n {x['public_np_with_isotope_peaks']['noref']['n']}) | "
                     f"{fmt(x['public_np_without']['noref'])} (n {x['public_np_without']['noref']['n']}) | {e['inside']['median_place']:g}, {e['inside']['share_first']:.1%} | "
                     f"{c22.get(f, 'not read')} | {x['expected_on_the_test_mix_noref']:+.4f} |")
        L += ["", *rec["page"].get("isotopes_after", []), ""]
    L += ["", *rec["page"].get("after", []), ""]
    PAGE.write_text("\n".join(L))
    log(f"wrote {PAGE}")


ISO_VARIANTS = ("iso", "isofold", "isofold005", "isofold010", "isofold002")  # (b) dropped; (a) folded into the parent, max(0.01 Da, 20 ppm); (c) at 0.005 and 0.01 Da


def glacier_spectra(spectra: list) -> list:
    return [c for c in (simulated_mod().comparable(x["mz"], x["it"], x["precursor"], x["adduct"]) if x["adduct"] in simulated_mod().FAMILY else None
                        for x in spectra) if c is not None]


def simulated_mod():
    from pipeline.isomer_rank import simulated
    return simulated


def cmd_glacier_terms(a) -> None:
    """GLACIER's cosine alone under the isotope variants, on the shortlisted rows of an existing terms file, added to it
    as columns `<filter>|glacier`; the filter "none" recomputed as the check."""
    sim = simulated_mod()
    ds = a.dataset
    W = weights()
    path = OUT / f"{ds}_{a.population}_terms.parquet"
    frame = pd.read_parquet(path)
    t = load_all(ds, population(ds, a.population))
    s_ = t.loc[frame.row.to_numpy()]
    assert (s_.key.to_numpy() == frame.key.to_numpy()).all()
    smiles = s_.smiles.to_numpy(object)
    mid = s_.molecule_id.to_numpy(object)
    mids = sorted(set(mid))
    code = {m: i for i, m in enumerate(mids)}
    mcode = np.array([code[m] for m in mid], np.int64)
    query = read_query(ds, mids)
    sims = sim.store_lookup([d for d in STORES if d.is_dir()], set(smiles), glacier_sha256=W["glacier_sha256"], log=lambda m: log(f"[{ds}] {m}"))
    ok = np.array([x in sims for x in smiles])
    for f in ["none", *a.filters]:
        spec = {code[m]: g for m in mids if (g := glacier_spectra(filtered(query[m], f)))}
        has = np.array([c in spec for c in mcode]) & ok
        v = np.full(len(frame), np.nan)
        if has.any():
            v[has] = sim.cosines(mcode[has], smiles[has], spec, sims, processes=PROCESSES)
        if f == "none":
            x, y = v, frame["none|glacier"].to_numpy(np.float64)
            both = np.isfinite(x) & np.isfinite(y)
            log(f"[{ds}] check, no filter: max |diff| {np.abs(x[both] - y[both]).max() if both.any() else 0}, NaN mismatches {int((np.isfinite(x) != np.isfinite(y)).sum())}")
        else:
            frame[f"{f}|glacier"] = v
            base = frame["none|glacier"].to_numpy(np.float64)
            changed = ~((v == base) | (np.isnan(v) & np.isnan(base)))
            log(f"[{ds}] {f}: {int(changed.sum()):,} of {len(v):,} shortlisted rows change, in {len(set(mid[changed]))} molecules")
    frame.to_parquet(path, index=False)


def isotope_share(spectra: list) -> float:
    """The share of the peaks GLACIER's term reads (simulated.comparable) that are isotope peaks, over a molecule's spectra."""
    n = k = 0
    for c in glacier_spectra(spectra):
        n += len(c[1])
        k += int(isotope_peaks(c[1], c[2]).sum())
    return k / n if n else np.nan


def cmd_isotopes(a) -> None:
    """The follow-up: the isotope variants of GLACIER's term on the development folds, weights held."""
    rec = json.loads(RECORD.read_text())
    out = {"variants": {"iso": "(b) isotope peaks dropped (a peak 1.00336 Da above a more intense one, within max(0.01 Da, 20 ppm))",
                        "isofold": "(a) each isotope peak's intensity added to its monoisotopic parent (M+1, and M+2 at 2.00671 Da), then removed; max(0.01 Da, 20 ppm)",
                        "isofold005": "(c) as (a), within 0.005 Da", "isofold010": "(c) as (a), within 0.01 Da",
                        "isofold002": "as (a), within 0.002 Da: the only tolerance here that tells 13C (1.00336 Da) from one hydrogen (1.00783 Da)"}}
    data = {ds: Data(ds, "dev") for ds in DEV}
    share = {}
    for ds, x in data.items():
        q = read_query(ds, x.mids)
        share[ds] = pd.Series({m: isotope_share(q[m]) for m in x.mids})
    d = data["public_natural_products"].d
    inst = d.query_instrument_classes.reindex(data["public_natural_products"].mids).astype(str)
    out["public_np_never_seen_dev"] = {"molecules": int(len(inst)), "with_a_timstof_spectrum": int(inst.str.contains("timsTOF").sum()),
                                       "with_isotope_peaks_in_glacier_peaks": int((share["public_natural_products"] > 0).sum())}
    base = {ds: x.rr(x.places(x.score0)) for ds, x in data.items()}
    for f in ISO_VARIANTS:
        r = {}
        new = {ds: x.rr(x.places(x.score({"glacier": f}))) for ds, x in data.items()}
        for ds in DEV:
            b, n = base[ds], new[ds]
            r[ds] = {c: paired(b[c].to_numpy(), n[c].to_numpy()) for c in ("noref", "twins")}
            r[ds]["inside"] = data[ds].inside(f, "glacier")
        b, n = base["public_natural_products"], new["public_natural_products"]
        sh = share["public_natural_products"].reindex(b.index).to_numpy()
        for lab, sel in (("public_np_with_isotope_peaks", sh > 0), ("public_np_without", ~(sh > 0))):
            r[lab] = {c: paired(b[c].to_numpy()[sel], n[c].to_numpy()[sel]) for c in ("noref", "twins")}
        b, n = base["enveda_natural_products"], new["enveda_natural_products"]
        fold = data["enveda_natural_products"].d.fold.reindex(b.index).to_numpy()
        r["enveda_by_fold_noref"] = {fo: round(float((n.noref - b.noref).to_numpy()[fold == fo].mean()), 4) for fo in sorted(set(fold))}
        r["enveda_by_fold_twins"] = {fo: round(float((n.twins - b.twins).to_numpy()[fold == fo].mean()), 4) for fo in sorted(set(fold))}
        # the change by the molecule's isotope share, pooled over the three datasets (no reference)
        B = pd.concat([base[ds] for ds in DEV])
        N = pd.concat([new[ds] for ds in DEV])
        S = pd.concat([share[ds].reindex(base[ds].index) for ds in DEV]).to_numpy()
        bins = [(-1, 0), (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1.01)]
        r["by_isotope_share_noref"] = {f"{lo:g} to {hi:g}": {"n": int(((S > lo) & (S <= hi)).sum()),
                                                             "difference": round(float((N.noref - B.noref).to_numpy()[(S > lo) & (S <= hi)].mean()), 4) if ((S > lo) & (S <= hi)).any() else None}
                                       for lo, hi in bins}
        out[f] = r
        e = r["enveda_natural_products"]
        log(f"{f}: Enveda noref {fmt(e['noref'])} board-like {fmt(e['twins'])}; folds {r['enveda_by_fold_noref']}; TIMS {fmt(r['timsbench_plant_standards']['noref'])}; "
            f"PNP with isotopes {fmt(r['public_np_with_isotope_peaks']['noref'])}, without {fmt(r['public_np_without']['noref'])}; inside {e['inside']}")
    out["isotope_share_by_dataset_median"] = {ds: round(float(share[ds].median()), 3) for ds in DEV}
    # the placeholder test file's molecules by the same share
    from clean.adducts import norm_adduct
    from clean.peaks import clean_peaks
    tt = pq.read_table(MAIN / "data/competition/test.parquet", columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
    by: dict = {}
    for row in tt.itertuples(index=False):
        c = clean_peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz)
        if c is not None:
            by.setdefault(row.molecule_id, []).append({"mz": c[0], "it": c[1], "precursor": row.precursor_mz, "adduct": norm_adduct(row.adduct)})
    ts = np.array([isotope_share(v) for v in by.values()])
    out["test_file_isotope_share"] = {"molecules": int(len(ts)), "median": round(float(np.nanmedian(ts)), 3),
                                      "bins": {f"{lo:g} to {hi:g}": int(((ts > lo) & (ts <= hi)).sum()) for lo, hi in [(-1, 0), (0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 1.01)]}}
    for f in ISO_VARIANTS:
        bb = out[f]["by_isotope_share_noref"]
        w = out["test_file_isotope_share"]["bins"]
        tot = sum(w[k] for k in w if bb[k]["difference"] is not None)
        out[f]["expected_on_the_test_mix_noref"] = round(sum(w[k] * bb[k]["difference"] for k in w if bb[k]["difference"] is not None) / tot, 4) if tot else None
    rec["isotopes"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps({k: out[k] for k in ("public_np_never_seen_dev", "isotope_share_by_dataset_median", "test_file_isotope_share")}))
    log(json.dumps({f: (out[f]["by_isotope_share_noref"], out[f]["expected_on_the_test_mix_noref"]) for f in ISO_VARIANTS}))


NEW_SET = "ranker-glacier-fragments-analogues-iso"


def cmd_write_set(a) -> None:
    """The chosen variant as a set of weights: the default set's file with the filter of GLACIER's query peaks named
    (glacier_query_filter), every weight and constant held; the default set and its file unchanged."""
    from pipeline.isomer_rank import weights as Wt
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]["choice"]
    if set(ch) != {"glacier"}:
        raise SystemExit(f"the chosen variant {ch} filters another term than GLACIER's: the stage names a filter for GLACIER's term only")
    block = json.loads(Wt.set_file(SET).read_text())
    prov = dict(block["provenance"])
    block["glacier_query_filter"] = ch["glacier"]
    block["provenance"] = {**prov, "written_by": "pipeline/results/isomer_rank/scripts/query_denoise.py write-set (the default set's file with "
                                                 "glacier_query_filter added; no weight refitted, no number typed)",
                           "query_filter_record": "pipeline/results/isomer_rank/query_denoise.json",
                           "query_filter_rule": "GLACIER's term reads each query spectrum without its isotope peaks (pipeline/isomer_rank/query_filter.py); "
                                                "every other scorer and every weight as in " + SET,
                           "query_filter_date": time.strftime("%Y-%m-%d"), "decision": "a candidate set read on the evaluation datasets, not the default"}
    path = Wt.set_file(NEW_SET)
    path.write_text(json.dumps(block, indent=1) + "\n")
    log(f"wrote {path}")


def cmd_stage_check(a) -> None:
    """The ranking stage itself with the new set, library off, on a dataset's inputs of the default's run: its places
    (the answer's in the first 100) against the harness's places of the chosen variant, molecule by molecule."""
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    ds = a.dataset
    run = run_dir(ds)
    rec = json.loads((run / f"isomer_rank_{BASE}_nolib" / "record.json").read_text())
    out = OUT / "stage_iso" / ds
    t0 = time.time()
    r = stage.run(run / "formula_to_isomer", rec["input"]["spectra"], out, reference=None, hide=None, weights=NEW_SET, cosines=rec["input"]["cosines"], threads=1,
                  processes=PROCESSES, analogue_reference=REFERENCE_DIR, analogue_hide=run / "hide_noref.parquet", structures=None,
                  simulations=[d for d in STORES if d.is_dir()], simulation_cache=False, log=lambda m: log(f"[{ds}] {m}"))
    seconds = time.time() - t0
    from pipeline.evaluation import catalog
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    k = pq.read_table(out / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
    k = k[[key in acc.get(m, ()) for m, key in zip(k.molecule_id, k.key)]].groupby("molecule_id")["rank"].min()
    x = Data(ds, "dev")
    h = x.places(x.score(json.loads(RECORD.read_text())["chosen"]["choice"]))["nolib"]
    st = k.reindex(h.index).astype(float)
    same = ((st == h) | (st.isna() & (h.isna() | (h > 100)))).to_numpy()
    res = {"dataset": ds, "set": NEW_SET, "molecules": int(len(h)), "places_that_differ": int((~same).sum()), "stage_seconds": round(seconds, 1),
           "query_filter_in_the_record": r["config"]["simulated"].get("query_filter"), "glacier_spectra": r["config"]["simulated"]["spectra"]}
    rr = json.loads(RECORD.read_text())
    rr.setdefault("stage_check", {})[ds] = res
    RECORD.write_text(json.dumps(rr, indent=1, default=float))
    log(json.dumps(res))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("capture")
    s.add_argument("dataset")
    s = sub.add_parser("terms")
    s.add_argument("dataset")
    s.add_argument("--population", default="dev", choices=("dev", "all"))
    s.add_argument("--filters", nargs="*")
    s.add_argument("--ranker-filters", nargs="*", default=None, help="the filters whose ranker's cosine is computed (default: every one)")
    s.add_argument("--check-ranker", action="store_true", help="compute the ranker's cosine with no filter too (the check), not read it from the capture")
    sub.add_parser("describe")
    s = sub.add_parser("development")
    s.add_argument("--control", action="store_true", help="also the control: b, c, f, l and an refitted under each filter")
    s.add_argument("--datasets", nargs="+", default=list(DEV), choices=DEV)
    s.add_argument("--record", default=None, help="write this record in place of the page's (a partial reading)")
    s = sub.add_parser("choose")
    s.add_argument("--label", required=True)
    s.add_argument("--choice", required=True, help="JSON {term: filter}")
    s.add_argument("--why", required=True)
    sub.add_parser("stress")
    s = sub.add_parser("external")
    s.add_argument("--recount", action="store_true")
    sub.add_parser("page")
    sub.add_parser("write-set")
    s = sub.add_parser("stage-check")
    s.add_argument("dataset")
    s = sub.add_parser("glacier-terms")
    s.add_argument("dataset")
    s.add_argument("--population", default="dev", choices=("dev", "all"))
    s.add_argument("--filters", nargs="+", default=list(ISO_VARIANTS[1:]))
    sub.add_parser("isotopes")
    a = ap.parse_args()
    {"capture": cmd_capture, "terms": cmd_terms, "describe": cmd_describe, "development": cmd_development, "choose": cmd_choose,
     "stress": cmd_stress, "external": cmd_external, "page": cmd_page, "write-set": cmd_write_set, "stage-check": cmd_stage_check,
     "glacier-terms": cmd_glacier_terms, "isotopes": cmd_isotopes}[a.cmd](a)


if __name__ == "__main__":
    main()
