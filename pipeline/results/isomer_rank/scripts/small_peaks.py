"""The small peaks that the cleaning drops, as evidence of the isomer ranking stage (19 November 2026; the page is
pipeline/results/isomer_rank/small_peaks.md).

The small peaks of a query spectrum are the merged peaks at or below precursor + 2 Da that clean.peaks drops by its
0.1 % floor or its cap of 300 (clean.peaks.split_peaks). The steps:

  census   per evaluation dataset, the share of query spectra with at least 10 small peaks (the raw query files)
  capture  per molecule of the development datasets, the shortlisted candidates of the answer's formula and every
           term's value on them: the fragment term on the small peaks (A), the presence of the small peaks in GLACIER's
           cached simulations (B), the ranker's cosine of the uncleaned query (C), each beside its kept-peak form
  step1    the answer's place by each term alone, among the shortlisted candidates of its formula
  step2    one term added to the vendor set with one free weight, every other weight fixed, the weight chosen by
           cross-validation over folds 0 to 4; the paired difference on Enveda natural products with its interval

Run from the repository root with .venv/bin/python -I. Reads the main checkout's built inputs and evaluation runs
(read-only); writes under this checkout's build/small_peaks/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.peaks import PARAMS, clean_peaks, merge_close  # noqa: E402

MAIN = Path("/home/dean/mass-spec")
RUNS = MAIN / "build" / "evaluation_runs"  # main's runs of the vendor set (18 November 2026), read-only
VIEW = "up_to_3_spectra"
OUT = ROOT / "build" / "small_peaks"
RESULTS = ROOT / "pipeline" / "results" / "isomer_rank"
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
VENDOR_COL = VENDOR.replace("-", "_")
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress",
            "casmi2022_transfer", "casmi2017")
DEV = ("enveda_natural_products", "timsbench_plant_standards")
CONDITIONAL = {"timsbench_plant_standards", "casmi2017"}
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products", "gnps_timstof_stress": "GNPS timsTOF stress",
         "casmi2022_transfer": "CASMI 2022 transfer", "casmi2017": "CASMI 2017"}
CUT = 25


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# ------------------------------------------------------------------------------------------------- the small peaks

def split_peaks(mz, intensity, precursor_mz, params: dict = PARAMS):
    """(kept m/z, kept intensity, small m/z, small intensity), intensities relative to the merged base peak, or None
    when nothing survives. The kept peaks are clean_peaks' output exactly; the small ones are the merged peaks at or
    below precursor + 2 Da that its floor or its cap removes."""
    mz = np.asarray(mz, dtype=float)
    it = np.asarray(intensity, dtype=float)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    if len(mz) == 0:
        return None
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    if precursor_mz is not None and np.isfinite(precursor_mz):
        keep = mz <= precursor_mz + params["above_precursor_da"]
        mz, it = mz[keep], it[keep]
    if params["merge_ppm"]:
        mz, it = merge_close(mz, it, params["merge_ppm"])
    if len(mz) == 0:
        return None
    base = it.max()
    keep = it >= params["floor"] * base
    if params["cap"] and keep.sum() > params["cap"]:
        idx = np.flatnonzero(keep)
        top = idx[np.sort(np.argsort(-it[idx], kind="stable")[: params["cap"]])]
        keep = np.zeros(len(mz), bool)
        keep[top] = True
    return mz[keep], it[keep] / base, mz[~keep], it[~keep] / base


def query_file(ds: str) -> Path:
    rj = RUNS / ds / VIEW / "reading.json"
    if rj.exists():
        return Path(json.loads(rj.read_text())["query_file"])
    from pipeline.evaluation import catalog
    return catalog.query_path(ds, VIEW, conditional=ds in CONDITIONAL)


def census(a) -> None:
    rows = []
    for ds in DATASETS:
        f = query_file(ds)
        t = pq.read_table(f, columns=["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
                                      "base_peak_intensity", "adduct", "instrument_type"]).to_pandas()
        n_check = 0
        for r in t.itertuples():
            s = split_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
            if s is None:
                rows.append(dict(dataset=ds, molecule_id=r.molecule_id, spectrum_id=r.spectrum_id, n_raw=len(r.ms2_mzs), n_kept=0,
                                 n_small=0, small_share=0.0, base=r.base_peak_intensity, adduct=r.adduct))
                continue
            km, ki, sm, si = s
            if n_check < 200:  # the kept part is clean_peaks' output exactly
                c = clean_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
                assert np.array_equal(c[0], km) and np.allclose(c[1], ki / ki.max()), (ds, r.spectrum_id)
                n_check += 1
            rows.append(dict(dataset=ds, molecule_id=r.molecule_id, spectrum_id=r.spectrum_id, n_raw=len(r.ms2_mzs), n_kept=len(km),
                             n_small=len(sm), small_share=float(si.sum() / (si.sum() + ki.sum())), base=r.base_peak_intensity,
                             adduct=r.adduct))
        log(f"{ds}: {len(t):,} spectra of {f}")
    d = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "census.parquet")
    out = {}
    for ds, g in d.groupby("dataset", sort=False):
        m = g.groupby("molecule_id").n_small.max()
        out[ds] = {"spectra": len(g), "molecules": int(g.molecule_id.nunique()),
                   "share_spectra_10_small": round(float((g.n_small >= 10).mean()), 4),
                   "share_molecules_10_small": round(float((m >= 10).mean()), 4),
                   "median_raw": float(g.n_raw.median()), "median_kept": float(g.n_kept.median()), "median_small": float(g.n_small.median()),
                   "median_small_share_of_signal": round(float(g.small_share.median()), 4)}
        log(f"{ds}: {out[ds]}")
    (OUT / "census.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ the development set

COMBINED_TREE = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")
FIRST_SET = "ranker_mean_of_three_glacier_fragments_substructure_npshare_before__set_nolib"


def ranked_path(ds: str) -> Path:
    """The vendor set's library-off run (main, 18 November 2026); for Public natural products, which main has not run,
    the first set's run of exp-combined: the vendor set is the first set and npobt after the shortlist, so the
    shortlist and every term column are the same, and only the prior differs."""
    if ds in DEV:
        return RUNS / ds / VIEW / f"isomer_rank_{VENDOR_COL}_nolib" / "ranked.parquet"
    return COMBINED_TREE / ds / VIEW / f"isomer_rank_{FIRST_SET}" / "ranked.parquet"


def per_molecule(ds: str) -> pd.DataFrame:
    tree = RUNS if ds in DEV or ds in ("casmi2022_transfer", "casmi2017") else COMBINED_TREE
    d = pd.read_parquet(tree / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["fold"] = d.fold.astype(str)
    return d


def molecules_of(ds: str) -> list:
    """The development molecules of a dataset: folds 0 to 4; for Public natural products the never-seen ones with at
    least one query spectrum of 10 or more small peaks."""
    d = per_molecule(ds)
    keep = d.fold.isin(["0", "1", "2", "3", "4"])
    if ds == "public_natural_products":
        c = pd.read_parquet(OUT / "census.parquet")
        many = set(c[(c.dataset == ds) & (c.n_small >= 10)].molecule_id)
        keep &= ~d.trained_on & d.index.isin(many)
    return sorted(d.index[keep])


def raw_spectra(ds: str, mols: list) -> dict:
    """{molecule: [dict(kept=(mz, it), small=(mz, it), precursor, adduct, base, spectrum_id)]} from the raw query file."""
    from clean.adducts import norm_adduct
    t = pq.read_table(query_file(ds), columns=["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz",
                                               "base_peak_intensity", "adduct"]).to_pandas()
    t = t[t.molecule_id.isin(set(mols))]
    out: dict = {}
    for r in t.itertuples():
        s = split_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if s is None:
            continue
        out.setdefault(r.molecule_id, []).append(dict(kept=(s[0], s[1]), small=(s[2], s[3]), precursor=float(r.precursor_mz),
                                                      adduct=norm_adduct(r.adduct) if r.adduct is not None else None,
                                                      base=float(r.base_peak_intensity) if r.base_peak_intensity is not None else np.nan,
                                                      spectrum_id=r.spectrum_id))
    return out


def small_spectrum(mz, it, precursor_mz, adduct):
    """The small peaks as fragments.Spectrum, as fragments.spectrum_of builds one but without its floor (1 % of the
    strongest peak) and its cap (40 peaks), which would keep only the strongest few of them: every small peak below
    the precursor minus 1.5 Da, sqrt-intensity weights summing to 1."""
    from clean.adducts import ADDUCTS
    from pipeline.isomer_rank import fragments as F
    a = ADDUCTS.get(adduct) if isinstance(adduct, str) else None
    if a is None or abs(a[0]) != 1 or a[1] != 1 or precursor_mz is None or not np.isfinite(precursor_mz):
        return None
    mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
    keep = mz <= float(precursor_mz) - F.BELOW_PRECURSOR
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return None
    s = np.sqrt(it)
    carriers = [F.PROTON] if a[0] > 0 else [-F.PROTON]  # fragments.spectrum_of's carriers
    if adduct == "[M+Na]+":
        carriers.append(F.NA)
    elif adduct == "[M+K]+":
        carriers.append(F.K)
    return F.Spectrum(mz, s / s.sum(), s / s.max(), tuple(carriers), np.asarray([float(precursor_mz)]), float(mz.min()),
                      float(precursor_mz) - F.BELOW_PRECURSOR)


def presence(mz, w, cut, sim_mz):
    """The share of the measured peaks (weights w, summing to 1) that the simulation predicts at any intensity within
    GLACIER's tolerance, less the share a simulation of as many peaks spread evenly below the cut would predict."""
    from pipeline.isomer_rank import simulated as G
    sim_mz = np.sort(np.asarray(sim_mz, np.float64))
    sim_mz = sim_mz[sim_mz <= cut]
    if len(mz) == 0:
        return np.nan
    if len(sim_mz) == 0:
        return 0.0
    tol = np.maximum(G.TOL_DA, G.TOL_PPM * 1e-6 * mz)
    hit = np.searchsorted(sim_mz, mz + tol, "right") > np.searchsorted(sim_mz, mz - tol, "left")
    lo = 50.0
    expected = np.clip(len(sim_mz) * 2 * tol / max(cut - lo, 1.0), 0, 1)
    return float(w @ (hit - expected))


def glacier_sims(smiles: set) -> dict:
    from pipeline.isomer_rank import simulated as G
    caches = sorted(Path("/home/dean").glob("mass-spec*/build/glacier/cache/MH_35eV"))
    stores = [d for d in G.STORES if d.is_dir()] + [MAIN / "build/glacier/cache/MH_35eV"] + [c for c in caches if c != MAIN / "build/glacier/cache/MH_35eV"]
    return G.store_lookup(stores, set(smiles), log=log)


def capture(a) -> None:
    """Per development molecule, its shortlisted candidates in the run's first 100 and the terms A and B on its small
    and kept peaks; per molecule, the explained-peak counts of a beaten answer against its formula's first candidate."""
    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import fragments as F
    from pipeline.isomer_rank import simulated as G
    from pipeline.isomer_rank.fragment_term import EPS, prepared
    for ds in a.datasets:
        o = OUT / f"capture_{ds}.parquet"
        if o.exists():
            log(f"{ds}: {o} exists")
            continue
        t0 = time.time()
        mols = molecules_of(ds)
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r = pq.read_table(ranked_path(ds), columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score", "prior", "formula", "spectral",
                                                    "fragment", "analogue", "simulated"]).to_pandas()
        r = r[r.molecule_id.isin(set(mols))].sort_values(["molecule_id", "rank"])
        r["answer"] = [k in acc.get(m, ()) for m, k in zip(r.molecule_id, r.key)]
        r["shortlisted"] = r.simulated.notna()
        spectra = raw_spectra(ds, mols)
        sl = r[r.shortlisted]
        distinct = sorted(sl.smiles.unique())
        log(f"{ds}: {len(mols)} molecules, {len(sl):,} shortlisted rows in the first 100, {len(distinct):,} structures")
        structs_of = dict(zip(distinct, F.structures(distinct, processes=a.processes)))
        sims = glacier_sims(set(distinct))
        log(f"{ds}: structures and {len(sims):,} of {len(distinct):,} simulations ({time.time() - t0:.0f} s)")
        frames, counts = [], []
        for m, g in r.groupby("molecule_id", sort=True):
            g = g[g.shortlisted]
            if g.empty:
                continue
            n = len(g)
            structs = [structs_of[s] for s in g.smiles]
            fk = g.formula_key.to_numpy()
            groups = [np.flatnonzero(fk == k) for k in np.unique(fk)]
            sp = spectra.get(m, [])
            kept_sp = prepared([(s["kept"][0], s["kept"][1], s["precursor"], s["adduct"]) for s in sp])
            small_sp = [x for x in (small_spectrum(s["small"][0], s["small"][1], s["precursor"], s["adduct"]) for s in sp) if x is not None and x.carriers]
            res = {}
            expl = {}
            for name, spl in (("kept", [x for x, _ in kept_sp]), ("small", small_sp)):
                frag = np.zeros(n)
                tables: dict = {}
                Es = []
                for x in spl:
                    E = F.explain(structs, x, tables)
                    Es.append(E)
                    logE = np.log(EPS + E)
                    for v in groups:
                        frag[v] += (logE[v] - np.log(EPS + E[v].mean(axis=0))) @ x.w
                res[f"frag_{name}"] = frag / len(spl) if spl else np.full(n, np.nan)
                expl[name] = Es
            # B: presence in GLACIER's simulation, the stage's comparison (adduct family, shift, cut)
            pres = {"kept": np.zeros(n), "small": np.zeros(n)}
            nsp = {"kept": 0, "small": 0}
            for s in sp:
                ad = s["adduct"]
                if ad not in G.FAMILY:
                    continue
                cut = s["precursor"] - G.ION_LOSS.get(ad, 0.0) - G.BELOW_PRECURSOR
                shift = -2 * G.PROTON if G.FAMILY[ad] == "N" else 0.0
                for name in ("kept", "small"):
                    mz, it = s[name]
                    k = mz <= cut
                    if not k.any():
                        continue
                    w = np.sqrt(it[k])
                    w = w / w.sum()
                    nsp[name] += 1
                    for i, smi in enumerate(g.smiles):
                        sim = sims.get(smi)
                        pres[name][i] += presence(mz[k], w, cut, (sim[0] + shift) if sim is not None else np.zeros(0)) if sim is not None else np.nan
            for name in ("kept", "small"):
                res[f"pres_{name}"] = pres[name] / nsp[name] if nsp[name] else np.full(n, np.nan)
            res["has_sim"] = np.array([smi in sims for smi in g.smiles])
            f = pd.DataFrame({"molecule_id": m, "rank": g["rank"].to_numpy(), "key": g.key.to_numpy(), "formula_key": fk, "answer": g.answer.to_numpy(),
                              "score": g.score.to_numpy(), "spectral": g.spectral.to_numpy(), "simulated": g.simulated.to_numpy(),
                              "fragment": g.fragment.to_numpy(), "analogue": g.analogue.to_numpy(), **res})
            frames.append(f)
            # the explained-peak counts: a beaten answer against the first candidate of its formula (the vendor set's order)
            ai = np.flatnonzero(g.answer.to_numpy())
            if len(ai):
                ai = int(ai[0])
                same = np.flatnonzero(fk == fk[ai])
                wi = int(same[0])
                row = dict(molecule_id=m, beaten=wi != ai, n_small=int(sum(len(s["small"][0]) for s in sp)), n_kept=int(sum(len(s["kept"][0]) for s in sp)),
                           base=float(np.nanmax([s["base"] for s in sp])) if sp else np.nan)
                for name in ("kept", "small"):
                    aw = wa = both = 0
                    for E in expl[name]:
                        ea, ew = E[ai] > 0, E[wi] > 0
                        aw += int((ea & ~ew).sum()); wa += int((ew & ~ea).sum()); both += int((ea & ew).sum())
                    row[f"{name}_answer_only"], row[f"{name}_first_only"], row[f"{name}_both"] = aw, wa, both
                    row[f"{name}_peaks_read"] = int(sum(E.shape[1] for E in expl[name]))
                counts.append(row)
        out = pd.concat(frames, ignore_index=True)
        out.to_parquet(o)
        pd.DataFrame(counts).to_parquet(OUT / f"explained_{ds}.parquet")
        log(f"{ds}: wrote {o}: {len(out):,} rows ({time.time() - t0:.0f} s)")


def floor0(a) -> None:
    """C: the ranker's cosine (the mean of the three checkpoints, adduct-weighted over the molecule's spectra) of each
    captured candidate, with the query cleaned as now (a check: it must equal the run's spectral column / b) and with
    the floor at 0 (every merged peak at or below precursor + 2 Da, the cap of 300 kept)."""
    from clean.adducts import ADDUCTS, norm_adduct
    from pipeline.isomer_rank import contrastive as R
    from pipeline.isomer_rank import weights as W
    b = W.COMBINER["ranker-mean-of-three"]["b"]
    files = W.COMBINER["ranker-mean-of-three"]["ranker_files"]
    rankers = [R.Ranker(MAIN / "build/isomer_rank/ranker" / f, threads=a.threads) for f in files]
    for ds in a.datasets:
        o = OUT / f"floor0_{ds}.parquet"
        if o.exists():
            log(f"{ds}: {o} exists")
            continue
        c = pd.read_parquet(OUT / f"capture_{ds}.parquet", columns=["molecule_id", "key", "spectral"])
        r = pq.read_table(ranked_path(ds), columns=["molecule_id", "key", "smiles"]).to_pandas()
        c = c.merge(r, on=["molecule_id", "key"], how="left")
        mols = sorted(c.molecule_id.unique())
        pos = {m: i for i, m in enumerate(mols)}
        M = len(mols)
        t = pq.read_table(query_file(ds), columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct",
                                                   "instrument_type", "collision_energy_ev"]).to_pandas()
        t = t[t.molecule_id.isin(pos)]
        sp = {"mol": [], "adduct": [], "mz": [], "it": [], "precursor": [], "instrument": [], "energies": []}
        for shift, params in ((0, PARAMS), (M, {**PARAMS, "floor": 0.0})):
            for x in t.itertuples():
                ad = norm_adduct(x.adduct)
                if ad not in ADDUCTS or not (x.precursor_mz is not None and np.isfinite(x.precursor_mz) and x.precursor_mz > 0):
                    continue
                cl = clean_peaks(x.ms2_mzs, x.ms2_normalized_intensities, x.precursor_mz, params)
                mz, it = (cl[0], cl[1]) if cl is not None else (np.zeros(0), np.zeros(0))
                sp["mol"].append(pos[x.molecule_id] + shift); sp["adduct"].append(ad); sp["mz"].append(mz); sp["it"].append(it)
                sp["precursor"].append(x.precursor_mz); sp["instrument"].append(x.instrument_type)
                sp["energies"].append(list(x.collision_energy_ev) if x.collision_energy_ev is not None else None)
        lens = np.array([len(x) for x in sp["mz"]], np.int64)
        spectra = {"mol": np.array(sp["mol"], np.int64), "adduct": sp["adduct"], "off": np.r_[0, np.cumsum(lens)].astype(np.int64),
                   "mz": np.concatenate(sp["mz"]), "it": np.concatenate(sp["it"]), "precursor": sp["precursor"], "instrument": sp["instrument"],
                   "energies": sp["energies"]}
        keys = sorted(c.key.unique())
        kc = {k: i for i, k in enumerate(keys)}
        smiles_of_key = c.drop_duplicates("key").set_index("key").smiles.reindex(keys).to_numpy()
        mol = np.r_[c.molecule_id.map(pos).to_numpy(), c.molecule_id.map(pos).to_numpy() + M].astype(np.int64)
        codes = np.r_[c.key.map(kc).to_numpy(), c.key.map(kc).to_numpy()].astype(np.int64)
        res = R.cosines_of_several(rankers, mol, codes, lambda cc: smiles_of_key[cc], spectra, 2 * M, processes=a.processes, log=log)
        cos = np.mean([x["cosine"] for x in res], axis=0)
        n = len(c)
        out = pd.DataFrame({"molecule_id": c.molecule_id, "key": c.key, "cos_kept": cos[:n], "cos_floor0": cos[n:]})
        d = np.abs(out.cos_kept * b - c.spectral)
        log(f"{ds}: the cleaned query's cosine x b against the run's spectral column: max difference {np.nanmax(d):.2e}, "
            f"{int((d > 1e-6).sum())} rows above 1e-6")
        out[["molecule_id", "key", "cos_floor0", "cos_kept"]].to_parquet(o)


TERMS = [("score", "the vendor set's whole score (reference)"),
         ("spectral", "C kept: the ranker's cosine (mean of three), cleaned query"),
         ("cos_floor0", "C: the ranker's cosine (mean of three), query cleaned with floor 0"),
         ("simulated", "B kept: GLACIER's cosine (the stage's term)"),
         ("pres_kept", "B kept: presence in GLACIER's simulation, kept peaks"),
         ("pres_small", "B: presence in GLACIER's simulation, small peaks"),
         ("frag_kept", "A kept: the fragment term (frag), kept peaks"),
         ("frag_small", "A: the fragment term (frag), small peaks")]


def load_capture(ds: str) -> pd.DataFrame:
    c = pd.read_parquet(OUT / f"capture_{ds}.parquet")
    f0 = OUT / f"floor0_{ds}.parquet"
    if f0.exists():
        c = c.merge(pd.read_parquet(f0), on=["molecule_id", "key"], how="left")
    return c


def places(c: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per molecule whose answer is shortlisted with at least one rival of its formula: the answer's place among the
    shortlisted candidates of its formula by `col` alone (ties shared: 1 + the better + half the tied), the expected
    share first under random tie-breaking, and the number of candidates."""
    rows = []
    for m, g in c.groupby("molecule_id", sort=True):
        a = g[g.answer]
        if a.empty:
            continue
        g = g[g.formula_key == a.formula_key.iloc[0]]
        if len(g) < 2:
            continue
        v = g[col].to_numpy(np.float64)
        va = v[g.answer.to_numpy()][0]
        if not np.isfinite(va):
            rows.append(dict(molecule_id=m, place=np.nan, first=np.nan, n=len(g)))
            continue
        v = np.where(np.isfinite(v), v, -np.inf)
        better = int((v > va).sum())
        tied = int((v == va).sum()) - 1
        rows.append(dict(molecule_id=m, place=1 + better + tied / 2, first=(1.0 / (1 + tied)) if better == 0 else 0.0, n=len(g)))
    return pd.DataFrame(rows).set_index("molecule_id")


def strata(ds: str) -> dict:
    """The molecules of a dataset's reading and its strength thirds (the strongest base peak of the molecule's query
    spectra; Enveda natural products only), and the molecules with 10 or more small peaks in a spectrum."""
    e = pd.read_parquet(OUT / f"explained_{ds}.parquet").set_index("molecule_id")
    cen = pd.read_parquet(OUT / "census.parquet")
    many = set(cen[(cen.dataset == ds) & (cen.n_small >= 10)].molecule_id)
    lots = set(cen[(cen.dataset == ds) & (cen.n_small >= 100)].molecule_id)
    out = {"all": list(e.index)}
    if ds == "enveda_natural_products":
        q = e.base.rank(method="first")
        t = pd.qcut(q, 3, labels=["weak third", "middle third", "strong third"])
        for lab in ("weak third", "middle third", "strong third"):
            out[lab] = list(e.index[t == lab])
        out["10 or more small peaks"] = [m for m in e.index if m in many]
        out["100 or more small peaks"] = [m for m in e.index if m in lots]
        out["_base"] = e.base.groupby(t, observed=True).agg(["min", "median", "max"]).to_dict("index")
    return out


def step1(a) -> None:
    res = {}
    lines = []
    for ds in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"):
        if not (OUT / f"capture_{ds}.parquet").exists():
            continue
        c = load_capture(ds)
        st = strata(ds)
        pl = {col: places(c, col) for col, _ in TERMS if col in c.columns}
        res[ds] = {}
        cols = [k for k in st if not k.startswith("_")]
        head = f"**{NAMES[ds]}**" + (f" (base peak of the thirds: {json.dumps({k: {x: round(y) for x, y in v.items()} for k, v in st['_base'].items()})})" if "_base" in st else "")
        lines += ["", head, "", "| term | " + " | ".join(f"{k} ({len(pl['score'].index.intersection(st[k]))})" for k in cols) + " |",
                  "|---|" + "---|" * len(cols)]
        n_ch = pl["score"]
        lines.append("| chance | " + " | ".join(f"{(n_ch.loc[n_ch.index.intersection(st[k]), 'n'] + 1).median() / 2:.4g}, {(1 / n_ch.loc[n_ch.index.intersection(st[k]), 'n']).mean():.1%}" for k in cols) + " |")
        for col, lab in TERMS:
            if col not in pl:
                continue
            p = pl[col]
            cells = []
            for k in cols:
                q = p.loc[p.index.intersection(st[k])].dropna()
                cells.append(f"{q.place.median():.4g}, {q['first'].mean():.1%}" if len(q) else "none")
                res[ds].setdefault(col, {})[k] = {"molecules": int(len(q)), "median_place": float(q.place.median()) if len(q) else None,
                                                  "share_first": round(float(q["first"].mean()), 4) if len(q) else None,
                                                  "mean_place": round(float(q.place.mean()), 3) if len(q) else None,
                                                  "chance_share_first": round(float((1 / q.n).mean()), 4) if len(q) else None}
            lines.append(f"| {lab} | " + " | ".join(cells) + " |")
        # the explained-peak counts of beaten answers
        e = pd.read_parquet(OUT / f"explained_{ds}.parquet")
        b = e[e.beaten]
        res[ds]["explained_counts"] = {"answers_shortlisted": int(len(e)), "beaten_inside_formula": int(len(b)),
                                       **{f"{n}_{w}": int(b[f"{n}_{w}"].sum()) for n in ("kept", "small") for w in ("answer_only", "first_only", "both", "peaks_read")},
                                       "beaten_with_a_small_peak_only_the_answer_explains": int((b.small_answer_only > 0).sum()),
                                       "beaten_with_a_small_peak_only_the_first_explains": int((b.small_first_only > 0).sum()),
                                       "beaten_with_a_kept_peak_only_the_answer_explains": int((b.kept_answer_only > 0).sum()),
                                       "beaten_with_a_kept_peak_only_the_first_explains": int((b.kept_first_only > 0).sum())}
    print("\n".join(lines))
    print(json.dumps({ds: v["explained_counts"] for ds, v in res.items()}, indent=1))
    (OUT / "step1.json").write_text(json.dumps(res, indent=1))
    (OUT / "step1.md").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------------------------------------- step 2

STEP2_RULE = (
    "Written before the step 2 reading (19 November 2026, 14:52 CET). A term goes to step 2 when, alone, it places the answer better "
    "than chance among the shortlisted candidates of its formula on Enveda natural products (all molecules of folds 0 to 4): its median "
    "place is lower than chance's. It is added to the vendor set's score with one free weight, every other weight fixed: score + w * t, "
    "t the term centred on the mean of the shortlisted candidates of the candidate's formula (the equal centring; 0 beyond the shortlist "
    "and where the term has no value), divided by its standard deviation over the development rows. w is chosen on the grid 0, "
    "+-1/8, +-1/4, +-1/2, +-1, +-2, +-4, +-8 by the library-off MRR@25 of the molecules of Enveda natural products and TIMS Bench plant "
    "standards in four of the folds 0 to 4 (ties to the smaller |w|), and read on the fifth; the five held-out readings together are the "
    "cross-validated places. The reading: the paired difference in MRR@25 against the vendor set on Enveda natural products (folds 0 "
    "to 4, 168 molecules), board-like (twins hidden: formula-only's library hits first, then the order) and with the library off, with "
    "a 95 % bootstrap interval over molecules (2,000 resamples). A term passes when the board-like gain is +0.010 or more with its "
    "interval above 0.")
GRID = np.array([0.0] + [s * x for x in (0.125, 0.25, 0.5, 1, 2, 4, 8) for s in (1, -1)])
STEP2_TERMS = {"frag_small": "A: the fragment term on the small peaks", "pres_small": "B: presence of the small peaks in GLACIER's simulation",
               "cos_floor0": "C: the ranker's cosine, query cleaned with floor 0"}
# a control read after the rule above, not a candidate: the kept-peak cosine with one free weight is the vendor set with b moved,
# so it says how much of C's reading is the small peaks and how much is a smaller weight on the ranker's cosine
CONTROLS = {"cos_kept": "control: the ranker's cosine of the cleaned query (b moved)"}


def promoted_twins(ds: str) -> dict:
    if ds not in DEV:  # Public natural products: the library-off reading only
        return {}
    r = pq.read_table(RUNS / ds / VIEW / "isomer_rank_formula_only_twins" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id")}


class Rerank:
    """One dataset's vendor-set runs held in arrays, so that score + w * t can be ordered fast for every molecule."""

    def __init__(self, ds: str, cols: list):
        from pipeline.evaluation import catalog
        self.ds = ds
        mols = set(molecules_of(ds))
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r = pq.read_table(ranked_path(ds), columns=["molecule_id", "rank", "key", "formula_key", "formula_rank", "score"]).to_pandas()
        r = r[r.molecule_id.isin(mols)]
        cap = load_capture(ds)
        r = r.merge(cap[["molecule_id", "key"] + [c for c in cols if c in cap.columns]], on=["molecule_id", "key"], how="left")
        prom = promoted_twins(ds)
        self.mols, self.items = [], []
        for m, g in r.groupby("molecule_id", sort=True):
            g = g.sort_values("rank")
            ans = np.array([k in acc.get(m, ()) for k in g.key])
            p = prom.get(m, [])
            pa = [i for i, k in enumerate(p) if k in acc.get(m, ())]
            in_p = np.array([k in set(p) for k in g.key])
            terms = {}
            for c in cols:
                v = g[c].to_numpy(np.float64) if c in g else np.full(len(g), np.nan)
                fk = g.formula_key.to_numpy()
                t = np.zeros(len(g))
                for k in np.unique(fk):
                    i = np.flatnonzero((fk == k) & np.isfinite(v))
                    if len(i):
                        t[i] = v[i] - v[i].mean()
                terms[c] = t
            self.mols.append(m)
            self.items.append(dict(score=g.score.to_numpy(np.float64), frank=g.formula_rank.to_numpy(), rank=g["rank"].to_numpy(), ans=ans,
                                   n_prom=len(p), prom_answer=(pa[0] + 1) if pa else None, in_p=in_p, terms=terms))

    def places(self, col: str | None, w: float, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """(library-off place, board-like place) per molecule under score + w * term / scale; inf beyond the first 100."""
        off, board = [], []
        for it in self.items:
            s = it["score"] + (w / scale) * it["terms"][col] if (col is not None and w != 0) else it["score"]
            o = np.lexsort((it["rank"], it["frank"], -s))
            a = np.flatnonzero(it["ans"][o])
            off.append(a[0] + 1.0 if len(a) else np.inf)
            if it["prom_answer"] is not None:
                board.append(float(it["prom_answer"]))
            else:
                keep = o[~it["in_p"][o]]
                b = np.flatnonzero(it["ans"][keep])
                board.append(it["n_prom"] + b[0] + 1.0 if len(b) else np.inf)
        return np.array(off), np.array(board)


def rr(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(p <= CUT, 1.0 / np.where(np.isfinite(p), p, 1), 0.0)


def boot(diff: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    if len(d) == 0:
        return {"molecules": 0}
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return {"diff": round(float(d.mean()), 4), "lo": round(float(np.quantile(bs, 0.025)), 4), "hi": round(float(np.quantile(bs, 0.975)), 4),
            "molecules": int(len(d)), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}


def step2(a) -> None:
    cols = a.terms
    rer = {ds: Rerank(ds, cols) for ds in DEV}
    # the harness reproduces the vendor set's places
    for ds, R in rer.items():
        pm = per_molecule(ds)
        off, board = R.places(None, 0.0)
        ref_off = pm[f"place_{VENDOR_COL}_nolib"].reindex(R.mols).fillna(np.inf).to_numpy()
        ref_b = pm[f"place_{VENDOR_COL}_twins"].reindex(R.mols).fillna(np.inf).to_numpy()
        ref_off = np.where(ref_off > 100, np.inf, ref_off)
        ref_b = np.where(ref_b > 100 + np.array([it["n_prom"] for it in R.items]), np.inf, ref_b)
        log(f"{ds}: the vendor set reproduced: library off {int((off == ref_off).sum())} of {len(off)}, board-like {int((board == ref_b).sum())} of {len(board)}; "
            f"MRR@25 library off {rr(off).mean():.4f}, board-like {rr(board).mean():.4f}")
    folds = {ds: per_molecule(ds).fold.reindex(R.mols).to_numpy() for ds, R in rer.items()}
    cen = pd.read_parquet(OUT / "census.parquet")
    lots = sorted(set(cen[cen.n_small >= 100].molecule_id))  # a molecule with a query spectrum of 100 or more small peaks
    pnp = None
    if (OUT / "floor0_public_natural_products.parquet").exists():
        pnp = Rerank("public_natural_products", cols)
        ref = per_molecule("public_natural_products")[f"place_{FIRST_SET}"].reindex(pnp.mols).fillna(np.inf).to_numpy()
        off = pnp.places(None, 0.0)[0]
        log(f"public_natural_products: the first set reproduced, library off: {int((off == np.where(ref > 100, np.inf, ref)).sum())} of {len(off)}; "
            f"MRR@25 {rr(off).mean():.4f}")
    out = {"rule": STEP2_RULE, "terms": {}}
    for col in cols:
        scale = float(np.std(np.concatenate([np.concatenate([it["terms"][col] for it in R.items]) for R in rer.values()])))
        scale = scale if scale > 0 else 1.0
        table = {ds: np.array([rr(R.places(col, w, scale)[0]) for w in GRID]) for ds, R in rer.items()}  # (grid, molecules)
        btab = {ds: np.array([rr(R.places(col, w, scale)[1]) for w in GRID]) for ds, R in rer.items()}
        cv_off = {ds: np.zeros(len(R.mols)) for ds, R in rer.items()}
        cv_b = {ds: np.zeros(len(R.mols)) for ds, R in rer.items()}
        chosen = {}
        for f in ["0", "1", "2", "3", "4"]:
            train = sum(table[ds][:, folds[ds] != f].sum(axis=1) for ds in rer) / sum(int((folds[ds] != f).sum()) for ds in rer)
            best = np.flatnonzero(train >= train.max() - 1e-12)
            j = int(best[np.argmin(np.abs(GRID[best]))])
            chosen[f] = float(GRID[j])
            for ds in rer:
                h = folds[ds] == f
                cv_off[ds][h] = table[ds][j, h]
                cv_b[ds][h] = btab[ds][j, h]
        base_j = int(np.flatnonzero(GRID == 0)[0])
        r = {"label": {**STEP2_TERMS, **CONTROLS}.get(col, col), "scale_sd": scale, "chosen_weight_by_held_out_fold": chosen,
             "all_folds_curve_library_off": {f"{w:+g}": round(float(sum(table[ds][i].sum() for ds in rer) / sum(len(R.mols) for R in rer.values())), 4)
                                             for i, w in enumerate(GRID)}}
        for ds in rer:
            r[ds] = {"board_like": boot(cv_b[ds] - btab[ds][base_j]), "library_off": boot(cv_off[ds] - table[ds][base_j]),
                     "board_like_100_small": boot((cv_b[ds] - btab[ds][base_j])[np.isin(rer[ds].mols, lots)]),
                     "library_off_100_small": boot((cv_off[ds] - table[ds][base_j])[np.isin(rer[ds].mols, lots)]),
                     "vendor_board_like": round(float(btab[ds][base_j].mean()), 4), "vendor_library_off": round(float(table[ds][base_j].mean()), 4)}
        # a secondary reading, library off: Public natural products, never seen, 10 or more small peaks (Orbitrap and QTOF), each fold
        # read with the weight chosen on the other four folds of the timsTOF sets; the first set's order stands in for the vendor set's
        if pnp is not None:
            ptab = np.array([rr(pnp.places(col, w, scale)[0]) for w in GRID])
            pf = per_molecule("public_natural_products").fold.reindex(pnp.mols).to_numpy()
            cv = np.zeros(len(pnp.mols))
            for f in ["0", "1", "2", "3", "4"]:
                cv[pf == f] = ptab[int(np.flatnonzero(GRID == chosen[f])[0]), pf == f]
            r["public_natural_products"] = {"library_off": boot(cv - ptab[base_j]), "first_set_library_off": round(float(ptab[base_j].mean()), 4)}
        out["terms"][col] = r
        e = r["enveda_natural_products"]
        log(f"{col}: weights {chosen}; Enveda board-like {e['board_like']}, library off {e['library_off']}")
    (OUT / "step2.json").write_text(json.dumps(out, indent=1))


def tables(a) -> None:
    """The page's tables and the committed record (pipeline/results/isomer_rank/small_peaks.json)."""
    cen = json.loads((OUT / "census.json").read_text())
    s1 = json.loads((OUT / "step1.json").read_text())
    s2 = json.loads((OUT / "step2.json").read_text())
    print("census rows:")
    for ds, v in cen.items():
        print(f"| {NAMES[ds]} | {v['spectra']:,} | {v['share_spectra_10_small']:.1%} | {v['share_molecules_10_small']:.1%} | {v['median_raw']:g} | "
              f"{v['median_kept']:g} | {v['median_small']:g} | {v['median_small_share_of_signal']:.2%} |")

    def cell(x):
        return f"{x['diff']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] ({x['better']} better, {x['worse']} worse)" if x.get("molecules") else "none"
    print("\nstep 2:")
    print("| term | weight chosen on folds 1-4, 0+2-4, 0+1+3+4, 0-2+4, 0-3 | Enveda, board-like (168) | Enveda, library off (168) | "
          "Enveda, 100 or more small peaks, board-like | TIMS Bench, board-like (17) | Public natural products, library off |")
    print("|---|---|---|---|---|---|---|")
    for col, r in s2["terms"].items():
        e, t = r["enveda_natural_products"], r["timsbench_plant_standards"]
        w = ", ".join(f"{r['chosen_weight_by_held_out_fold'][f]:+g}" for f in "01234")
        pn = r.get("public_natural_products", {}).get("library_off", {})
        print(f"| {r['label']} | {w} | {cell(e['board_like'])} | {cell(e['library_off'])} | {cell(e['board_like_100_small'])} | "
              f"{cell(t['board_like'])} | {cell(pn)} |")
    rec = {"date": "2026-11-19", "vendor_set": VENDOR, "census": cen, "step1": s1, "step2": s2}
    (RESULTS / "small_peaks.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(f"\nwrote {RESULTS / 'small_peaks.json'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("census")
    c = sub.add_parser("capture")
    c.add_argument("--datasets", nargs="+", default=list(DEV))
    c.add_argument("--processes", type=int, default=4)
    sub.add_parser("step1")
    c = sub.add_parser("floor0")
    c.add_argument("--datasets", nargs="+", default=list(DEV))
    c.add_argument("--processes", type=int, default=4)
    c.add_argument("--threads", type=int, default=2)
    c = sub.add_parser("step2")
    c.add_argument("--terms", nargs="+", default=list(STEP2_TERMS) + list(CONTROLS))
    sub.add_parser("tables")
    a = p.parse_args()
    {"tables": tables, "census": census, "capture": capture, "step1": step1, "floor0": floor0, "step2": step2}[a.cmd](a)


if __name__ == "__main__":
    main()
