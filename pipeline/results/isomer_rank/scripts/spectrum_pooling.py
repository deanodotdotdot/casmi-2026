"""How a molecule's spectra are pooled into the ranker's cosine and GLACIER's cosine, read from the default set's
existing runs (17 November 2026).

The default set (ranker-glacier-fragments-analogues) scores each candidate with b * (the adduct-weighted mean over the
molecule's spectra of the ranker's cosine) + c * (the mean over the comparable spectra of GLACIER's matched-peak cosine).
This harness keeps every (candidate, spectrum) cosine of both, for each molecule's 100 shortlisted candidates (the
default set's library-off ranked.parquet), and replaces the two pooled columns:

  new score = prior + a * formula_llr + fragment terms + analogue term + sum_k theta_k * X_k

X the pooled features of a variant (one or two columns per model), theta held at (b, c) or refitted by the conditional
log-likelihood of the answer among the molecule's 100 (cross-fitted by fold). The shortlist is held: the default set's
first 100 by the ranker's score, re-ordered by the new score; a candidate outside it cannot enter. The library conditions
are assembled as pipeline_readings.py does (formula-only's promoted candidates of the condition first). With the default
pooling and theta = (b, c) the harness reproduces the reading's places molecule by molecule.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py prepare [--datasets ...] [--processes 5]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py development
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py choose --variant LABEL --why TEXT
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py guard
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py external
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py page

prepare      the per-spectrum cosines of every dataset's shortlist (this checkout's build/isomer_rank/spectrum_pooling/)
development  every variant on folds 0 to 4 of Enveda natural products, TIMS Bench plant standards and the never-seen
             molecules of Public natural products
guard        the chosen variant on GNPS timsTOF stress's never-seen molecules of folds 0 to 4, by the answer's class
external     once: the chosen variant on CASMI 2022 transfer and CASMI 2017, board-like

Writes pipeline/results/isomer_rank/spectrum_pooling.json.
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
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.results.isomer_rank.scripts.evaluation_refit import paired  # noqa: E402

TREE = Path(os.environ.get("POOLING_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
OUT = ROOT / "build" / "isomer_rank" / "spectrum_pooling"
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "spectrum_pooling.json"
B, C = 24.8251, 17.767  # the default set's weights of the ranker's and GLACIER's cosine
CUT = 25
CONDS = ("nolib", "twins", "noref")
FOLDS = ("0", "1", "2", "3", "4")


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def run_dir(ds: str) -> Path:
    return TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"


# ------------------------------------------------------------------------------------------------- the molecules

def molecules(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def population(ds: str) -> set:
    """The molecules read: folds 0 to 4 (the never-seen ones of Public natural products and GNPS timsTOF stress) on the
    development and stress sets, every molecule on the external check."""
    d = molecules(ds)
    if ds in EXTERNAL:
        return set(d.index)
    sel = d.fold.isin(FOLDS)
    if ds in ("public_natural_products", STRESS):
        sel &= ~d.trained_on
    return set(d.index[sel])


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


# ------------------------------------------------------------------------------------------- GLACIER's cosines

def g_cosine(cut, mmz, mw, smz, sit, power=0.5, tol_da=0.01, ppm=15.0, mzw=False, entropy=False) -> float:
    """simulated.cosine generalised: the query's peaks (mmz, unit sqrt weights mw, as simulated.comparable gives them;
    their intensities are mw**2) against a simulation, one-to-one greedy matching within max(tol_da, ppm). With the
    defaults it is simulated.cosine exactly. power: the intensity exponent; mzw: weights times m/z; entropy: the
    weighted entropy similarity (Li et al. 2021) of the matched peaks in place of the cosine."""
    from pipeline.isomer_rank.simulated import SIMULATED_TOP
    keep = smz <= cut
    smz, sit = smz[keep], sit[keep]
    if len(smz) > SIMULATED_TOP:
        o = np.sort(np.argsort(-sit, kind="stable")[:SIMULATED_TOP])
        smz, sit = smz[o], sit[o]
    sit = np.clip(sit, 0, None)
    qi = mw.astype(np.float64) ** 2  # the query's relative intensities
    if entropy:
        a, b = _entropy_weight(qi), _entropy_weight(sit)
    else:
        a, b = qi ** power, sit ** power
        if mzw:
            a, b = a * mmz, b * smz
    na, nb = (a.sum(), b.sum()) if entropy else (np.linalg.norm(a), np.linalg.norm(b))
    if len(b) == 0 or nb == 0 or na == 0:
        return 0.0
    a, b = a / na, b / nb
    tol = np.maximum(tol_da, ppm * 1e-6 * mmz)
    lo = np.searchsorted(smz, mmz - tol, "left")
    hi = np.searchsorted(smz, mmz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return 0.0
    i = np.repeat(np.arange(len(mmz)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = a[i] * b[j]
    o = np.lexsort((j, i, -prod))
    used_i, used_j, s = np.zeros(len(mmz), bool), np.zeros(len(b), bool), 0.0
    for k in o:
        if not used_i[i[k]] and not used_j[j[k]]:
            used_i[i[k]] = used_j[j[k]] = True
            if entropy:
                x, y = a[i[k]], b[j[k]]
                s += x * np.log(x) + y * np.log(y) - (x + y) * np.log((x + y) / 2) if x > 0 and y > 0 else 0.0
            else:
                s += prod[k]
    if entropy:  # 1 - (2 S_AB - S_A - S_B) / ln 4; an unmatched peak x adds x ln 2, a matched pair the term above
        un = a[~used_i].sum() + b[~used_j].sum()
        return float(1.0 - (un * np.log(2) + s) / np.log(4))
    return float(s)


def _entropy_weight(x: np.ndarray) -> np.ndarray:
    x = x / x.sum() if x.sum() > 0 else x
    nz = x[x > 0]
    h = float(-(nz * np.log(nz)).sum())
    return x ** (0.25 + 0.25 * h) if h < 3 else x


G_VARIANTS = {"default": {}, "raw intensities": {"power": 1.0}, "m/z-weighted": {"mzw": True}, "entropy similarity": {"entropy": True},
              "tolerance 0.005 Da": {"tol_da": 0.005}, "tolerance 0.02 Da": {"tol_da": 0.02}}


def _g_work(item):
    m, specs, sims = item
    out = {}
    for name, kw in G_VARIANTS.items():
        X = np.zeros((len(sims), len(specs)))
        for r, (smz, sit) in enumerate(sims):
            smz, sit = np.asarray(smz, np.float64), np.asarray(sit, np.float64)
            for j, (cut, mz, w, shift) in enumerate(specs):
                X[r, j] = g_cosine(cut, mz, w, smz + shift, sit, **kw) if len(smz) else 0.0
        out[name] = X
    return m, out


# ------------------------------------------------------------------------------------------------------ prepare

def ranked(ds: str) -> pd.DataFrame:
    run = run_dir(ds)
    rec = json.loads((run / "record.json").read_text())
    c = rec["config"]
    assert c["weights_set"] == "ranker-glacier-fragments-analogues" and abs(c["q"] - 1 / 3) < 1e-12 and not c.get("annotated_first", False), run
    assert rec["input"].get("reference") is None, f"{run}: not library off"
    r = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "formula_rank", "score", "prior", "formula",
                                                       "spectral", "simulated", "fragment", "analogue", "promoted"]).to_pandas()
    assert not r.promoted.any()
    return r.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


def cmd_prepare(a) -> None:
    from multiprocessing import Pool

    from pipeline.evaluation import catalog
    from pipeline.isomer_rank import simulated
    from pipeline.isomer_rank.contrastive import used_spectra
    from pipeline.isomer_rank.cosine_cache import Cache
    from scipy.stats import norm
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        out = OUT / f"{ds}.pkl"
        if out.exists():
            log(f"{ds}: {out} exists")
            continue
        t0 = time.time()
        rec = json.loads((run_dir(ds) / "record.json").read_text())
        only = population(ds)
        r = ranked(ds)
        r = r[r.molecule_id.isin(only)]
        cand_dir = TREE / ds / VIEW / "formula_to_isomer"
        mol_ids = sorted(pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
        code = {m: i for i, m in enumerate(mol_ids)}
        cache = Cache(rec["input"]["cosines"])
        assert cache.n_molecules == len(mol_ids)
        ct = pq.read_table(cand_dir / "candidates.parquet", columns=["key", "formula_key"])
        keys = ct.column("key").cast(pa.large_string()).combine_chunks()
        fks = ct.column("formula_key").to_numpy()
        del ct
        row_mol = cache.row_molecules()
        assert len(row_mol) == len(keys) == cache.n_rows
        row_start = np.searchsorted(row_mol, np.arange(cache.n_molecules + 1))
        spm = cache.spectra_per_molecule
        pair_start = np.r_[0, np.cumsum(np.diff(row_start) * spm)]
        has_peaks = cache.spectra.n_peaks.to_numpy() > 0
        sp = cache.spectra
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        prom = {c: promoted(ds, c) for c in ("twins", "noref")}
        gspec, _ = simulated.query_spectra(rec["input"]["spectra"], mol_ids)
        sims_in = rec["input"]["simulations"]
        read = [Path(sims_in["cache"])] + [Path(d) for d in sims_in["stores"]]
        need = set(r.smiles)
        sims = simulated.store_lookup(read, need, glacier_sha256=rec["config"]["simulated"].get("glacier_sha256"), log=log)
        log(f"{ds}: {len(sims):,} of {len(need):,} structures simulated in the stores ({time.time() - t0:.0f} s)")
        mols, gitems = {}, []
        for mid, g in r.groupby("molecule_id", sort=True):
            m = code[mid]
            r0, r1 = int(row_start[m]), int(row_start[m + 1])
            ns = int(spm[m])
            s = slice(int(cache.spectrum_start[m]), int(cache.spectrum_start[m + 1]))
            u = used_spectra(has_peaks[s], cache.finite[s])
            Pall = np.asarray(cache.pair_cosine[pair_start[m]:pair_start[m + 1]], np.float64).reshape(r1 - r0, ns)[:, u]
            idx = pc.index_in(pa.array(g.key.tolist(), pa.large_string()), value_set=keys.slice(r0, r1 - r0)).to_numpy(zero_copy_only=False)
            assert not np.isnan(idx.astype(float)).any(), mid
            idx = idx.astype(np.int64)
            P = Pall[idx]
            fk_all = fks[r0:r1]
            fk = g.formula_key.to_numpy()
            mu_f, sd_f = np.zeros_like(P), np.zeros_like(P)
            for f in np.unique(fk):
                sel = fk_all == f
                mu_f[fk == f] = Pall[sel].mean(0)
                sd_f[fk == f] = Pall[sel].std(0)
            n_all = len(Pall)
            srt = np.sort(Pall, axis=0)
            rn = np.zeros_like(P)
            for j in range(P.shape[1]):
                q = (np.searchsorted(srt[:, j], P[:, j], "left") + np.searchsorted(srt[:, j], P[:, j], "right")) / 2.0
                rn[:, j] = norm.ppf((q + 0.5) / (n_all + 1))
            keys100 = g.key.to_numpy(object)
            a_ = acc.get(mid, set())
            pm = {}
            for c in ("twins", "noref"):
                first = prom[c].get(mid, [])
                pa_ = next((i + 1 for i, k in enumerate(first) if k in a_), None)
                pm[c] = (len(first), pa_, np.array([k in set(first) for k in keys100], bool))
            mols[mid] = {"id": mid, "prior": g.prior.to_numpy(), "formula": g.formula.to_numpy(), "fragment": g.fragment.to_numpy(),
                         "analogue": g.analogue.to_numpy(), "score": g.score.to_numpy(), "spectral": g.spectral.to_numpy(), "simulated": g.simulated.to_numpy(),
                         "fk": fk, "frank": g.formula_rank.to_numpy(), "acc": np.array([k in a_ for k in keys100], bool), "prom": pm,
                         "P": P, "adduct": sp.adduct.to_numpy(object)[s][u], "n_peaks": sp.n_peaks.to_numpy()[s][u],
                         "ce": sp.collision_energy_ev.to_numpy(object)[s][u], "mu_all": Pall.mean(0), "sd_all": Pall.std(0), "mu_f": mu_f, "sd_f": sd_f,
                         "rn": rn, "n_all": n_all}
            specs = gspec.get(m, [])
            mols[mid]["g_mode"] = np.array(["-" if sh != 0 else "+" for _, _, _, sh in specs], object)
            mols[mid]["g_npeaks"] = np.array([len(mz) for _, mz, _, _ in specs])
            if specs:
                gitems.append((mid, specs, [sims.get(x, (np.zeros(0), np.zeros(0))) for x in g.smiles]))
        log(f"{ds}: {len(mols)} molecules' ranker cosines ({time.time() - t0:.0f} s); GLACIER's {len(gitems)}")
        with Pool(a.processes) as p:
            for mid, G in p.imap_unordered(_g_work, gitems, chunksize=4):
                mols[mid]["G"] = G
        for mid in only:
            if mid not in mols:
                mols[mid] = None  # no candidate: the isomer stage's fallback
        with open(out, "wb") as f:
            pickle.dump(mols, f, protocol=pickle.HIGHEST_PROTOCOL)
        log(f"{ds}: wrote {out} ({len(mols)} molecules, {time.time() - t0:.0f} s)")


def load(ds: str) -> dict:
    with open(OUT / f"{ds}.pkl", "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------------------------------------- the features

ADDUCT_W = None


def adduct_w(adducts, table: str) -> np.ndarray:
    from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS
    if table == "default":
        t = ADDUCT_WEIGHTS
    elif table == "equal":
        t = {}
    elif table.startswith("na="):
        t = {**ADDUCT_WEIGHTS, "[M+Na]+": float(table[3:])}
    else:
        raise ValueError(table)
    return np.array([float(t.get(x, 1.0)) for x in adducts])


def transform(m: dict, X: np.ndarray, how: str, which: str) -> np.ndarray:
    if how == "raw":
        return X
    if which == "glacier":  # GLACIER's cosine exists on the shortlist only
        if how in ("z_short", "z_all"):
            return (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
        if how == "rank":
            from scipy.stats import norm, rankdata
            return norm.ppf((rankdata(X, axis=0) - 0.5) / len(X)) if len(X) else X
        if how == "z_formula":
            out = np.zeros_like(X)
            for f in np.unique(m["fk"]):
                s = m["fk"] == f
                out[s] = (X[s] - X[s].mean(0)) / np.maximum(X[s].std(0), 1e-6) if s.sum() > 1 else 0.0
            return out
        raise ValueError(how)
    if how == "z_all":
        return (X - m["mu_all"]) / np.maximum(m["sd_all"], 1e-6)
    if how == "z_formula":
        return (X - m["mu_f"]) / np.maximum(m["sd_f"], 1e-6)
    if how == "z_short":
        return (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
    if how == "rank":
        return m["rn"]
    raise ValueError(how)


def pool(X: np.ndarray, w: np.ndarray, how: str) -> np.ndarray:
    """(rows, spectra) -> (rows,)."""
    if X.shape[1] == 0:
        return np.zeros(len(X))
    if how == "wmean":  # spectra whose weights are all 0 (an [M+Na]+ spectrum alone at weight 0): their plain mean
        return (X * w).sum(1) / w.sum() if w.sum() > 0 else X.mean(1)
    if how == "sum":
        return (X * w).sum(1)
    if how == "max":
        return X.max(1)
    if how == "top2":
        k = min(2, X.shape[1])
        return np.sort(X, 1)[:, -k:].mean(1)
    raise ValueError(how)


def ranker_feature(m: dict, v: dict) -> np.ndarray:
    """(rows, k): the ranker's pooled cosine (one column, or one per ion mode)."""
    X = transform(m, m["P"], v.get("r_t", "raw"), "ranker")
    w = adduct_w(m["adduct"], v.get("r_adduct", "default"))
    info = v.get("r_info")
    if info == "peaks":
        w = w * np.log1p(m["n_peaks"])
    elif info == "spread":
        w = w * m["sd_all"]
    elif info == "inv_spread":
        w = w / np.maximum(m["sd_all"], 1e-6)
    how = v.get("r_pool", "wmean")
    if v.get("r_modes"):
        mode = np.array(["-" if str(x).endswith("-") else "+" for x in m["adduct"]])
        return np.stack([pool(X[:, mode == s], w[mode == s], how) if (mode == s).any() else np.zeros(len(X)) for s in "+-"], 1)
    return pool(X, w, how)[:, None]


def glacier_feature(m: dict, v: dict) -> np.ndarray:
    n = len(m["score"])
    k = 2 if v.get("g_modes") else 1
    if "G" not in m:
        return np.zeros((n, k))
    sh = ~np.isnan(m["simulated"])  # the shortlisted rows (the ranked file's 100 can hold a row beyond the shortlist: no term)
    how_t = v.get("g_t", "raw")
    Xs = transform({"fk": m["fk"][sh]}, m["G"][v.get("g_cos", "default")][sh], how_t, "glacier")
    X = np.zeros((n, Xs.shape[1]))
    if how_t != "raw" and sh.any():  # a row beyond the shortlist takes the shortlist's lowest (raw: 0, the lowest cosine)
        X[:] = Xs.min(0)
    X[sh] = Xs
    w = np.ones(X.shape[1])
    if v.get("g_info") == "peaks":
        w = np.log1p(m["g_npeaks"])
    how = v.get("g_pool", "wmean")
    if k == 2:
        return np.stack([pool(X[:, m["g_mode"] == s], w[m["g_mode"] == s], how) if (m["g_mode"] == s).any() else np.zeros(n) for s in "+-"], 1)
    return pool(X, w, how)[:, None]


def features(m: dict, v: dict) -> np.ndarray:
    return np.concatenate([ranker_feature(m, v), glacier_feature(m, v)], 1)


def held_theta(v: dict) -> np.ndarray:
    kr = 2 if v.get("r_modes") else 1
    kg = 2 if v.get("g_modes") else 1
    return np.r_[[B] * kr, [C] * kg]


def offset(m: dict) -> np.ndarray:
    return m["prior"] + m["formula"] + np.nan_to_num(m["fragment"]) + np.nan_to_num(m["analogue"])


# ------------------------------------------------------------------------------------------------ the fit (CLL)

def fit(mols: list, v: dict, theta0: np.ndarray) -> np.ndarray:
    """theta maximising the conditional log-likelihood of the answer among each molecule's 100 (library off), over the
    molecules whose answer is among them."""
    from scipy.optimize import minimize
    Xs, os_, accs = [], [], []
    for m in mols:
        if m is None or not m["acc"].any():
            continue
        Xs.append(features(m, v))
        os_.append(offset(m))
        accs.append(m["acc"])
    lens = np.array([len(x) for x in Xs])
    seg = np.repeat(np.arange(len(Xs)), lens)
    X, o, A = np.concatenate(Xs), np.concatenate(os_), np.concatenate(accs)
    starts = np.r_[0, np.cumsum(lens)[:-1]]

    def f(th):
        s = o + X @ th
        mx = np.maximum.reduceat(s, starts)
        e = np.exp(s - mx[seg])
        z = np.add.reduceat(e, starts)
        ea = np.where(A, e, 0.0)
        za = np.add.reduceat(ea, starts)
        nll = -(np.log(za) - np.log(z)).sum()
        p = e / z[seg]
        pa_ = ea / za[seg]
        grad = -((pa_ - p)[:, None] * X).sum(0)
        return nll, grad

    res = minimize(f, theta0, jac=True, method="L-BFGS-B")
    return res.x


# --------------------------------------------------------------------------------------------------- the places

def places(m: dict, new: np.ndarray) -> dict:
    out = {}
    n = len(new)
    idx = np.arange(n)
    for cond in CONDS:
        if cond == "nolib":
            P, pa_, mask = 0, None, np.zeros(n, bool)
        else:
            P, pa_, mask = m["prom"][cond]
        if pa_ is not None:
            out[cond] = float(pa_)
            continue
        cand = np.flatnonzero(m["acc"] & ~mask)
        if len(cand) == 0:
            out[cond] = np.nan
            continue
        keep = ~mask
        best = min(int((keep & ((new > new[a]) | ((new == new[a]) & (idx < a)))).sum()) for a in cand)
        out[cond] = float(P + 1 + best)
    return out


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


def reading(data: dict, v: dict, theta_of) -> pd.DataFrame:
    """Reciprocal ranks of every molecule (data: {dataset: (d, mols)}) with theta_of(dataset, fold) -> theta."""
    rows = []
    for ds, (d, mols) in data.items():
        for mid, m in mols.items():
            fold = d.at[mid, "fold"]
            reach = bool(d.at[mid, "reachable"])
            if m is None:
                rows.append((ds, mid, fold, 0.0, 0.0, 0.0, np.nan))
                continue
            th = theta_of(ds, fold)
            new = offset(m) + features(m, v) @ th
            assert np.isfinite(new).all(), (ds, mid, v)
            pl = places(m, new)
            rows.append((ds, mid, fold, *[rr(pl[c]) if (reach or c == "nolib") else 0.0 for c in CONDS], pl["nolib"]))
    return pd.DataFrame(rows, columns=["dataset", "molecule_id", "fold", *CONDS, "place_nolib"]).set_index("molecule_id")


def within_formula(data: dict, v: dict) -> dict:
    """Each model's pooled term alone inside the answer's formula, among the shortlisted candidates of that formula: the
    answer's median place and the share first."""
    out = {}
    for which, fn in (("ranker", ranker_feature), ("glacier", glacier_feature)):
        pl = []
        for ds, (d, mols) in data.items():
            for m in mols.values():
                if m is None or not m["acc"].any():
                    continue
                if which == "glacier" and "G" not in m:
                    continue
                x = fn(m, v)
                x = x.sum(1) if x.shape[1] > 1 else x[:, 0]
                a = np.flatnonzero(m["acc"])
                f = m["fk"][a[0]]
                s = m["fk"] == f
                best = min(int((s & (x > x[i])).sum()) + 1 for i in a)
                pl.append(best)
        pl = np.array(pl)
        out[which] = {"n": int(len(pl)), "median_place": float(np.median(pl)) if len(pl) else None, "share_first": round(float((pl == 1).mean()), 4) if len(pl) else None}
    return out


# --------------------------------------------------------------------------------------------------- the variants

VARIANTS = [
    ("default pooling (reproduction)", {}),
    # (a) per-spectrum standardisation of the ranker's cosine
    ("a: ranker z over all candidates", {"r_t": "z_all"}),
    ("a: ranker z over same formula", {"r_t": "z_formula"}),
    ("a: ranker z over the shortlist", {"r_t": "z_short"}),
    ("a: ranker normal scores (rank)", {"r_t": "rank"}),
    ("a: ranker sum over spectra (= softmax log-probability, product of experts)", {"r_pool": "sum"}),
    ("a: ranker z over all candidates, summed", {"r_t": "z_all", "r_pool": "sum"}),
    ("a: GLACIER z over the shortlist", {"g_t": "z_short"}),
    ("a: GLACIER normal scores (rank)", {"g_t": "rank"}),
    ("a: GLACIER z over same formula", {"g_t": "z_formula"}),
    ("a: GLACIER sum over spectra", {"g_pool": "sum"}),
    ("a: both z (all; shortlist)", {"r_t": "z_all", "g_t": "z_short"}),
    # (b) the pooling
    ("b: ranker max", {"r_pool": "max"}),
    ("b: ranker mean of best two", {"r_pool": "top2"}),
    ("b: ranker weight by peak count", {"r_info": "peaks"}),
    ("b: ranker weight by spread", {"r_info": "spread"}),
    ("b: ranker weight by 1/spread", {"r_info": "inv_spread"}),
    ("b: GLACIER max", {"g_pool": "max"}),
    ("b: GLACIER mean of best two", {"g_pool": "top2"}),
    ("b: GLACIER weight by peak count", {"g_info": "peaks"}),
    ("b: both max", {"r_pool": "max", "g_pool": "max"}),
    # (c) the two modes
    ("c: ranker modes as two terms", {"r_modes": True}),
    ("c: GLACIER modes as two terms", {"g_modes": True}),
    ("c: both modes as two terms", {"r_modes": True, "g_modes": True}),
    # (d) the adduct weights
    ("d: adduct weights equal", {"r_adduct": "equal"}),
    ("d: [M+Na]+ weight 0.5", {"r_adduct": "na=0.5"}),
    ("d: [M+Na]+ weight 1", {"r_adduct": "na=1"}),
    ("d: [M+Na]+ weight 0", {"r_adduct": "na=0"}),
    # (e) GLACIER's cosine on the same simulations
    ("e: GLACIER raw intensities", {"g_cos": "raw intensities"}),
    ("e: GLACIER m/z-weighted", {"g_cos": "m/z-weighted"}),
    ("e: GLACIER entropy similarity", {"g_cos": "entropy similarity"}),
    ("e: GLACIER tolerance 0.005 Da", {"g_cos": "tolerance 0.005 Da"}),
    ("e: GLACIER tolerance 0.02 Da", {"g_cos": "tolerance 0.02 Da"}),
]
SCALE_KEEPING = lambda v: v.get("r_t", "raw") == "raw" and v.get("g_t", "raw") == "raw" and v.get("r_pool", "wmean") != "sum" and v.get("g_pool", "wmean") != "sum" \
    and v.get("r_info") is None and v.get("g_info") is None  # noqa: E731


def dev_data() -> dict:
    data = {}
    for ds in DEV:
        d = molecules(ds)
        data[ds] = (d, load(ds))
    return data


def check_reproduction(data: dict) -> dict:
    out = {}
    for ds, (d, mols) in data.items():
        diff, score_diff = 0, 0.0
        for mid, m in mols.items():
            if m is None:
                continue
            new = offset(m) + features(m, {}) @ np.array([B, C])
            score_diff = max(score_diff, float(np.abs(new - m["score"]).max()))
            pl = places(m, new)
            for c in CONDS:
                ref = d.at[mid, f"place_{BASE}_{c}"]
                mine = pl[c]
                if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref):
                    diff += 1
        out[ds] = {"molecules": len(mols), "places_that_differ": diff, "max_abs_score_difference": score_diff}
    return out


BASES: dict = {}


def evaluate(data: dict, v: dict) -> dict:
    """The variant refitted (theta by the CLL, cross-fitted by fold) and held (theta = b, c; only when it keeps the
    cosines' scale), against the default set as shipped and against the default pooling refitted the same way (so that
    the pooling's own effect is read apart from the refit's)."""
    allm = {ds: mols for ds, (d, mols) in data.items()}
    fold_of = {(ds, mid): d.at[mid, "fold"] for ds, (d, mols) in data.items() for mid in mols}

    def thetas_of(v_):
        th = {}
        for f in sorted({x for x in fold_of.values()}):
            train = [m for ds, mols in allm.items() for mid, m in mols.items() if fold_of[(ds, mid)] != f]
            th[f] = fit(train, v_, held_theta(v_))
        return th

    key = tuple(sorted(data))
    if key not in BASES:
        tb = thetas_of({})
        BASES[key] = (reading(data, {}, lambda ds, f: np.array([B, C])), reading(data, {}, lambda ds, f: tb[f]))
    base, base_refit = BASES[key]
    thetas = thetas_of(v)
    pooled_theta = fit([m for mols in allm.values() for m in mols.values()], v, held_theta(v))
    out = {"theta_by_fold": {f: [round(float(x), 3) for x in t] for f, t in thetas.items()}, "theta_pooled": [round(float(x), 3) for x in pooled_theta]}
    refit = reading(data, v, lambda ds, f: thetas[f])
    out["refit_vs_default_refit"] = summary(base_refit, refit)
    out["refit_vs_default"] = summary(base, refit)
    if SCALE_KEEPING(v):
        held = reading(data, v, lambda ds, f: held_theta(v))
        out["held_vs_default"] = summary(base, held)
    out["within_formula"] = within_formula(data, v)
    return out, refit


def summary(base: pd.DataFrame, new: pd.DataFrame) -> dict:
    new = new.loc[base.index]
    out = {}
    for g in (*DEV, "pooled"):
        s = np.ones(len(base), bool) if g == "pooled" else (base.dataset == g).to_numpy()
        out[g] = {c: paired(base[c].to_numpy()[s], new[c].to_numpy()[s]) for c in ("noref", "twins")}
    return out


def line(res: dict) -> str:
    def f(x):
        return f"{x.get('difference'):+.4f} [{x['interval'][0]:+.4f}, {x['interval'][1]:+.4f}]" if x.get("n") else "-"
    r = res["refit_vs_default_refit"]["pooled"]
    h = res.get("held_vs_default", {}).get("pooled")
    return (f"refit vs default refit: noref {f(r['noref'])} board-like {f(r['twins'])}"
            + (f"; held vs default: noref {f(h['noref'])} board-like {f(h['twins'])}" if h else ""))


def cmd_development(a) -> None:
    data = dev_data()
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    rec.update({"tree": str(TREE), "view": VIEW, "reproduction": check_reproduction(data)})
    log(f"reproduction {rec['reproduction']}")
    base_refit, _ = evaluate(data, {})
    rec["default pooling, b and c refitted"] = base_refit
    log(f"default refit: theta {base_refit['theta_pooled']}; against the default: pooled noref {base_refit['refit_vs_default']['pooled']['noref']}, "
        f"board-like {base_refit['refit_vs_default']['pooled']['twins']}")
    rec.setdefault("variants", {})
    todo = [(lab, v) for lab, v in VARIANTS if a.only is None or any(o in lab for o in a.only)]
    for lab, v in todo:
        t0 = time.time()
        res, _ = evaluate(data, v)
        res["variant"] = v
        rec["variants"][lab] = res
        log(f"{lab}: {line(res)}; theta {res['theta_pooled']}; within formula {res['within_formula']} ({time.time() - t0:.0f} s)")
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_combos(a) -> None:
    """Combinations of the single changes that gained, read as the singles were (development folds only)."""
    data = dev_data()
    rec = json.loads(RECORD.read_text())
    for spec in a.combo:
        v = json.loads(spec)
        lab = "combo: " + json.dumps(v, sort_keys=True)
        res, _ = evaluate(data, v)
        res["variant"] = v
        rec["variants"][lab] = res
        log(f"{lab}: {line(res)}; theta {res['theta_pooled']}")
        RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    v = rec["variants"][a.variant]
    rec["chosen"] = {"label": a.variant, "variant": v["variant"], "theta": v["theta_pooled"], "mode": a.mode, "why": a.why}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen {a.variant}: theta {v['theta_pooled']} ({a.mode})")


def chosen_theta(rec: dict) -> np.ndarray:
    ch = rec["chosen"]
    return held_theta(ch["variant"]) if ch["mode"] == "held" else np.array(ch["theta"])


def three(rec: dict, data: dict) -> tuple:
    """The default set as shipped, the control (the default pooling with b and c refitted on the development folds) and
    the chosen variant, read on `data`."""
    v, th = rec["chosen"]["variant"], chosen_theta(rec)
    tc = np.array(rec["default pooling, b and c refitted"]["theta_pooled"])
    base = reading(data, {}, lambda ds, f: np.array([B, C]))
    control = reading(data, {}, lambda ds, f: tc).loc[base.index]
    new = reading(data, v, lambda ds, f: th).loc[base.index]
    return base, control, new, th, tc


COMPARISONS = (("chosen vs default", 0, 2), ("control (default pooling, b and c refitted) vs default", 0, 1), ("chosen vs control: the pooling's own effect", 1, 2))


def cmd_guard(a) -> None:
    rec = json.loads(RECORD.read_text())
    d = molecules(STRESS)
    data = {STRESS: (d, load(STRESS))}
    rec["guard_reproduction"] = check_reproduction(data)
    runs = three(rec, data)
    dd = d.loc[runs[0].index]
    out = {}
    for lab, i, j in COMPARISONS:
        out[lab] = {}
        for k in ("every", "annotated", "pubchem_only"):
            s_ = np.ones(len(dd), bool) if k == "every" else (dd.klass == k).to_numpy()
            out[lab][k] = {c: paired(runs[i][c].to_numpy()[s_], runs[j][c].to_numpy()[s_]) for c in ("noref", "twins")}
    rec["guard"] = {"what": "GNPS timsTOF stress, never seen, folds 0 to 4: read, never fitted on", "theta": [float(x) for x in runs[3]],
                    "control_theta": [float(x) for x in runs[4]], **out}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"guard: {rec['guard_reproduction']}")
    for lab in out:
        for k in out[lab]:
            log(f"  {lab} | {k}: " + "; ".join(f"{c} {x.get('n')} {x.get('difference')} {x.get('interval')}" for c, x in out[lab][k].items()))


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    if rec.get("external") and not a.again:
        raise SystemExit("the external check was read already: the first reading counts")
    out = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": rec["chosen"]["label"],
           "why_two_readings": "the chosen variant's theta is refitted; the control (the default pooling, b and c refitted the same way) is read beside it "
                               "so that the pooling's own effect (chosen vs control) is apart from the refit's (control vs default); declared before the reading"}
    for ds in EXTERNAL:
        d = molecules(ds)
        data = {ds: (d, load(ds))}
        chk = check_reproduction(data)
        runs = three(rec, data)
        out["theta"], out["control_theta"] = [float(x) for x in runs[3]], [float(x) for x in runs[4]]
        dd = d.loc[runs[0].index]
        never = ~dd.trained_on & dd.reachable & dd.no_reference_left
        strata = {"whole dataset": np.ones(len(dd), bool)}
        if ds == "casmi2022_transfer":
            strata = {"key row: never seen, no reference spectrum left, annotated answer": (never & (dd.klass == "annotated")).to_numpy(),
                      "PubChem-only answers of the same stratum": (never & (dd.klass == "pubchem_only")).to_numpy(),
                      "the whole stratum (never seen, no reference spectrum left)": never.to_numpy(), **strata}
        out[ds] = {"reproduction": chk}
        for lab, i, j in COMPARISONS:
            out[ds][lab] = {"board-like (twins hidden)": {s_: paired(runs[i].twins.to_numpy()[sel], runs[j].twins.to_numpy()[sel]) for s_, sel in strata.items()},
                            "no reference": {s_: paired(runs[i].noref.to_numpy()[sel], runs[j].noref.to_numpy()[sel]) for s_, sel in strata.items()}}
            log(f"{ds} | {lab}: {json.dumps(out[ds][lab]['board-like (twins hidden)'])}")
        log(f"{ds}: {chk}")
    out["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409}
    for lab, _, _ in COMPARISONS:
        key = out["casmi2022_transfer"][lab]["board-like (twins hidden)"]["key row: never seen, no reference spectrum left, annotated answer"]
        out["forecast"][lab] = [round(0.409 + 0.26 * key["difference"], 4), round(0.409 + 0.57 * key["difference"], 4)] if lab != COMPARISONS[2][0] else \
            [round(0.26 * key["difference"], 4), round(0.57 * key["difference"], 4)]
    rec["external"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"forecast {out['forecast']}")


PAGE = ROOT / "pipeline" / "results" / "isomer_rank" / "spectrum_pooling.md"
NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products, never seen", "pooled": "the three, pooled"}


def fmt(x: dict) -> str:
    if not x or not x.get("n"):
        return "–"
    return f"{x['difference']:+.4f} [{x['interval'][0]:+.4f}, {x['interval'][1]:+.4f}]"


def cmd_page(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch, g, ex = rec["chosen"], rec["guard"], rec["external"]
    dr = rec["default pooling, b and c refitted"]
    cv = rec["variants"][ch["label"]]
    c22 = ex["casmi2022_transfer"]
    KEY = "key row: never seen, no reference spectrum left, annotated answer"
    PUB = "PubChem-only answers of the same stratum"
    own, ctl, chv = COMPARISONS[2][0], COMPARISONS[1][0], COMPARISONS[0][0]
    bl = "board-like (twins hidden)"
    L = ["# How a molecule's spectra are pooled into the ranker's and GLACIER's cosines: read, not adopted (17 November 2026)", "",
         f"**The result.** No way of pooling a molecule's spectra beats the default's on the development folds by more than the noise, and the best "
         f"one found does not gain on the external check. The best, chosen after a search over {len(rec['variants']) - 1} variants (GLACIER's cosine "
         "weighted by m/z, and its positive and negative spectra as two terms), reads against the default pooling with b and c refitted the same "
         f"way {fmt(cv['refit_vs_default_refit']['pooled']['noref'])} under no reference and {fmt(cv['refit_vs_default_refit']['pooled']['twins'])} "
         f"board-like on the development folds, and on CASMI 2022 transfer's key row (never seen, no reference spectrum left, annotated answer) "
         f"{fmt(c22[own][bl][KEY])} board-like; on the PubChem-only answers of the same stratum {fmt(c22[own][bl][PUB])}. Nothing is made a "
         "scorer or a set of weights.", "",
         f"**A side finding, not about the pooling.** Refitting b and c alone (the ranker's and GLACIER's weights) by the conditional "
         f"log-likelihood of the answer among each molecule's 100 shortlisted candidates, every other weight held, halves them (b {B} to "
         f"{dr['theta_pooled'][0]:.2f}, c {C} to {dr['theta_pooled'][1]:.2f}) and gains on the development folds "
         f"({fmt(dr['refit_vs_default']['pooled']['noref'])} no reference, {fmt(dr['refit_vs_default']['pooled']['twins'])} board-like) and on the "
         f"key row ({fmt(c22[ctl][bl][KEY])}), but loses on the PubChem-only answers ({fmt(c22[ctl][bl][PUB])}): lighter spectral terms leave "
         "more of the order to the class term of the prior, which favours annotated candidates. GNPS timsTOF stress's PubChem-only answers did "
         f"not warn of it ({fmt(g[ctl]['pubchem_only']['twins'])} board-like). The shortlist was held: in a set of weights b also chooses the "
         "shortlist, so this refit is not a set as it stands.", "",
         "## How it was measured", "",
         "The default set (`ranker-glacier-fragments-analogues`) scores each candidate with b times the adduct-weighted mean over the "
         "molecule's spectra of the ranker's cosine, plus c times the mean over its comparable spectra of GLACIER's matched-peak cosine. The "
         "harness (`scripts/spectrum_pooling.py`) keeps every (candidate, spectrum) cosine of both models for each molecule's shortlisted "
         "candidates: the ranker's from the cosine caches (`build/evaluation_cosines/sim67/`), GLACIER's computed again per spectrum from the "
         "stores of simulations with `simulated.py`'s comparison (nothing simulated). It replaces the two pooled columns and re-orders the "
         "default set's library-off 100 (its `ranked.parquet`); the library conditions are assembled as `pipeline_readings.py` does. With the "
         "default pooling and b, c as shipped it gives every place of the reading in the branch `pubchem-only-share`: "
         f"{sum(v['places_that_differ'] for v in rec['reproduction'].values())} places differ on the development folds, "
         f"{sum(v['places_that_differ'] for v in rec['guard_reproduction'].values())} on the stress set and "
         f"{sum(c22['reproduction'][k]['places_that_differ'] for k in c22['reproduction']) + sum(ex['casmi2017']['reproduction'][k]['places_that_differ'] for k in ex['casmi2017']['reproduction'])} on the external check.", "",
         "- **The shortlist is held**: the default's first 100 by the ranker's score. A pooling of the ranker's cosine would also change the "
         "shortlist; that is not read here.",
         "- **b and c refitted**: by the conditional log-likelihood of the answer among the molecule's 100, every other weight held, "
         "cross-fitted (fitted on four folds, read on the fifth). A variant is compared with the default pooling refitted the same way, so "
         "that the comparison is of the pooling alone. **Held**: b and c as shipped, only for the variants that keep the cosines' scale (with the "
         "two modes, each mode's term at the full b or c, so a molecule with both modes counts its spectral evidence twice: not a fair control).",
         "- **The molecules**: folds 0 to 4 of Enveda natural products (168) and TIMS Bench plant standards (17), and the molecules of Public "
         "natural products the ranker never saw (844). MRR@25 under no reference (every reference spectrum of the molecule hidden) and "
         "board-like (the query's own twins hidden); paired by molecule, 95 % bootstrap interval.",
         "- **What standardisation can do.** Within one molecule a constant added to one spectrum's cosines moves every candidate alike, so a "
         "z-score across the candidates acts only through its division: it re-weights each spectrum by one over the spread of its cosines. "
         "For the same reason the softmax log-probability per spectrum, summed over spectra (a product of experts), orders the candidates "
         "exactly as the sum of the cosines, its temperature taken into b; it is read as the sum. The normal scores (by rank) and the z-score "
         "over the candidates of one formula are not of this kind.", "",
         "## The development folds", "",
         "Each row changes one thing (the combinations: two). θ: b, c (two of each with the two modes), fitted on every development fold. "
         "Within the formula: the term alone among the shortlisted candidates of the answer's formula, the answer's median place and the share "
         "first (the default: the ranker "
         f"{rec['variants']['default pooling (reproduction)']['within_formula']['ranker']['median_place']:g} and "
         f"{rec['variants']['default pooling (reproduction)']['within_formula']['ranker']['share_first']:.1%}, GLACIER "
         f"{rec['variants']['default pooling (reproduction)']['within_formula']['glacier']['median_place']:g} and "
         f"{rec['variants']['default pooling (reproduction)']['within_formula']['glacier']['share_first']:.1%}).", "",
         "| variant | θ | refitted vs default refitted: no reference | board-like | held vs default: no reference | board-like | within the formula: ranker | GLACIER |",
         "|---|---|---|---|---|---|---|---|"]
    for lab, v in rec["variants"].items():
        if lab.startswith("default pooling"):
            continue
        r_, h = v["refit_vs_default_refit"]["pooled"], v.get("held_vs_default", {}).get("pooled", {})
        wf = v["within_formula"]
        L.append(f"| {lab}{' (chosen)' if lab == ch['label'] else ''} | {', '.join(f'{x:.2f}' for x in v['theta_pooled'])} | {fmt(r_['noref'])} | "
                 f"{fmt(r_['twins'])} | {fmt(h.get('noref'))} | {fmt(h.get('twins'))} | {wf['ranker']['median_place']:g}, {wf['ranker']['share_first']:.1%} | "
                 f"{wf['glacier']['median_place']:g}, {wf['glacier']['share_first']:.1%} |")
    L += ["", f"**The chosen variant**: {ch['label']}, refitted (θ {', '.join(f'{x:.3f}' for x in ch['theta'])}). Why: {ch['why']}.", "",
          "| the chosen variant against the default refitted | n | no reference | board-like |", "|---|---:|---|---|"]
    for ds in (*DEV, "pooled"):
        x = cv["refit_vs_default_refit"][ds]
        L.append(f"| {NAMES[ds]} | {x['noref']['n']} | {fmt(x['noref'])} | {fmt(x['twins'])} |")
    L += ["", "## The guard: GNPS timsTOF stress, never seen, folds 0 to 4 (read, never fitted on)", "",
          "| comparison | answers | n | no reference | board-like |", "|---|---|---:|---|---|"]
    for lab, _, _ in COMPARISONS:
        for k in ("every", "annotated", "pubchem_only"):
            x = g[lab][k]
            L.append(f"| {lab} | {k.replace('_', '-')} | {x['noref']['n']} | {fmt(x['noref'])} | {fmt(x['twins'])} |")
    L += ["", "## The external check (read once)", "",
          "Read once, with the chosen variant and, declared before the reading, the control beside it (the default pooling with b and c "
          "refitted the same way), so that the pooling's own effect is read apart from the refit's. Board-like (twins hidden), paired by molecule:", "",
          "| CASMI 2022 transfer | n | " + " | ".join(lab for lab, _, _ in COMPARISONS) + " |", "|---|---:|---|---|---|"]
    for s_ in c22[chv][bl]:
        L.append(f"| {s_} | {c22[chv][bl][s_]['n']} | " + " | ".join(fmt(c22[lab][bl][s_]) for lab, _, _ in COMPARISONS) + " |")
    c17 = ex["casmi2017"]
    L.append(f"| CASMI 2017, whole dataset | {c17[chv][bl]['whole dataset']['n']} | " + " | ".join(fmt(c17[lab][bl]["whole dataset"]) for lab, _, _ in COMPARISONS) + " |")
    fc = ex["forecast"]
    L += ["", f"The forecast (the board has moved by 0.26 to 0.57 of the key row's gain): the pooling's own effect moves the board by "
          f"{fc[own][0]:+.3f} to {fc[own][1]:+.3f}; the chosen variant with its refit, {fc[chv][0]:.3f} to {fc[chv][1]:.3f} against 0.409, all of it "
          f"from the refit (the control alone: {fc[ctl][0]:.3f} to {fc[ctl][1]:.3f}), inside the board's noise of 0.03, and the PubChem-only "
          "answers, which the key row leaves out, lose.", "",
          "## Cost", "",
          "Nothing ships. GLACIER's cosine weighted by m/z and split by mode would cost what the current one does (the same simulations and the "
          "same matching; not measured on Kaggle).", "",
          "## Reproduce", "",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py prepare --datasets enveda_natural_products "
          "timsbench_plant_standards public_natural_products casmi2022_transfer casmi2017 gnps_timstof_stress --processes 4",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py development",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py combos --combo '{\"g_cos\": \"m/z-weighted\", \"g_modes\": true}' "
          "'{\"g_cos\": \"entropy similarity\", \"g_modes\": true}' '{\"g_cos\": \"m/z-weighted\", \"r_t\": \"z_all\"}' '{\"g_cos\": \"entropy similarity\", \"g_info\": \"peaks\"}'",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py choose --variant 'combo: {\"g_cos\": \"m/z-weighted\", \"g_modes\": true}' --why ...",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py guard",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py external",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/spectrum_pooling.py page", "",
          f"The runs read: `{rec['tree']}` (view `{rec['view']}`): the default set's library-off runs and formula-only's library runs. The "
          "per-spectrum cosines are kept in this checkout's `build/isomer_rank/spectrum_pooling/`. The record: "
          "[spectrum_pooling.json](spectrum_pooling.json).", ""]
    PAGE.write_text("\n".join(L))
    log(f"wrote {PAGE}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare")
    s.add_argument("--datasets", nargs="+", default=list(DEV + EXTERNAL), choices=DEV + EXTERNAL + (STRESS,))
    s.add_argument("--processes", type=int, default=5)
    s = sub.add_parser("development")
    s.add_argument("--only", nargs="*", default=None)
    s = sub.add_parser("combos")
    s.add_argument("--combo", nargs="+", required=True, help="variants as JSON objects")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True)
    s.add_argument("--mode", choices=("refit", "held"), default="refit")
    s.add_argument("--why", required=True)
    sub.add_parser("guard")
    s = sub.add_parser("external")
    s.add_argument("--again", action="store_true")
    sub.add_parser("page")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "development": cmd_development, "combos": cmd_combos, "choose": cmd_choose, "guard": cmd_guard, "external": cmd_external, "page": cmd_page}[a.cmd](a)


if __name__ == "__main__":
    main()
