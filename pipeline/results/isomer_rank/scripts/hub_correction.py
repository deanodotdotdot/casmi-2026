"""A hub correction of the ranker's cosine, read from the default set's existing runs (17 November 2026).

In a contrastive model's shared space some structures lie close to many spectra, whatever the spectrum ("hubs"). The
standard remedy subtracts from each pair's similarity the structure's mean similarity to other queries (CSLS), or
normalises it over the other queries (inverted softmax). This harness reads such a correction as one more term of the
default set's score (`ranker-glacier-fragments-analogues`):

    new score(c) = score(c) - b0 * cos(c) + b * cos(c) + h * hub(c)

cos is the ranker's cosine (the stage's, adduct-weighted over the molecule's spectra), b0 = 24.8251 the default's b,
and hub(c) one of:

    blind       c's cosine to the dataset's normalised mean query embedding (the caches' blind.npy)
    mean        the mean of c's cosines to every query spectrum of the other molecules of the dataset
    mode        per spectrum of the molecule, the mean over the other molecules' spectra of the same ionisation mode;
                pooled over the molecule's spectra with the adduct weights, as the cosine is
    knn<k>      per spectrum, the mean over the k spectra of the other molecules nearest to it (in the spectra's own
                space); pooled with the adduct weights (the local, CSLS form)
    isf<T>      (1/T) * log of the mean over the other molecules' spectra of exp(T * cosine): the inverted softmax's
                normaliser, a soft maximum

each with the reference queries of the dataset itself (`own`), of a fixed random 400-molecule subset of it (`sub400`),
or of another dataset (`cross`: Enveda natural products' queries for the others, CASMI 2022 transfer's for Enveda).
b and h are fitted together by the conditional log-likelihood of the answer among the molecule's first 100 (the rest of
the score held), cross-fitted by fold on the development folds; a control frees the multipliers of GLACIER's term, the
fragment and loss terms (one multiplier: the run keeps them summed) and the analogue term too.

The harness reorders the default set's library-off run (its ranked.parquet: each molecule's first 100 with every
term) and assembles the library conditions as pipeline_readings.py does (formula-only's promoted candidates of the
condition first); the shortlist is held at the default's (order only). At h = 0 and b = b0 it reproduces the reading's
places molecule by molecule. The candidates' structure embeddings are not in the cosine caches: `vectors` embeds the
first 100 of each molecule again with the ranker's checkpoint (and checks that they give the run's cosines).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py vectors [--datasets ...]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py stats [--datasets ...]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py describe
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py development
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py choose --variant V --why ...
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py stress
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/hub_correction.py external

Writes build/isomer_rank/hubness/ (this checkout) and pipeline/results/isomer_rank/hub_correction.json. The places
machinery is that of the consensus-term experiment (branch exp-consensus-term, scripts/consensus_term.py).
"""
from __future__ import annotations

import argparse
import json
import os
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

TREE = Path(os.environ.get("HUB_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
COSINES = Path("/home/dean/mass-spec/build/evaluation_cosines/sim67")
CHECKPOINT = Path("/home/dean/mass-spec/build/isomer_rank/ranker/sim67.pt")
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
B0 = 24.8251
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
OUT = ROOT / "build" / "isomer_rank" / "hubness"
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "hub_correction.json"
CUT = 25
CONDS = ("nolib", "twins", "noref")
KS = (10, 50, 200)
TS = (10.0, 30.0, 100.0)
REFS = ("own", "sub400", "cross")
FAMILY = ("mean", "mode", *[f"knn{k}" for k in KS], *[f"isf{t:g}" for t in TS])
FOLDS = ("0", "1", "2", "3", "4")


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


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
    """The molecules read: every one of the external check; folds 0 to 4 of the development datasets, Public natural
    products' and GNPS timsTOF stress's never-seen only."""
    d = molecules(ds)
    if ds in EXTERNAL:
        return set(d.index)
    sel = d.fold.isin(FOLDS)
    if ds in ("public_natural_products", STRESS):
        sel &= ~d.trained_on
    return set(d.index[sel])


def ranked(ds: str) -> pd.DataFrame:
    run = TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"
    rec = json.loads((run / "record.json").read_text())
    c = rec["config"]
    assert c["weights_set"] == "ranker-glacier-fragments-analogues" and abs(c["q"] - 1 / 3) < 1e-12 and not c.get("annotated_first", False), run
    assert rec["input"].get("reference") is None, f"{run}: not library off"
    assert Path(rec["input"]["cosines"]) == COSINES / ds, rec["input"]["cosines"]
    r = pq.read_table(run / "ranked.parquet").to_pandas()
    assert not r.promoted.any()
    return r.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


# ------------------------------------------------------------------------------------------------- the vectors

def cache_rows(ds: str, r: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Each ranked row's row in the candidates file (the cache's rows: the first row of its key in its molecule) and
    whether the candidate is annotated (score.ANNOTATION_FLAGS)."""
    from pipeline.isomer_rank.score import ANNOTATION_FLAGS
    cand = TREE / ds / VIEW / "formula_to_isomer" / "candidates.parquet"
    rec = json.loads((COSINES / ds / "record.json").read_text())
    from pipeline.formula_rank.stage import sha256
    assert sha256(cand) == rec["candidates"]["sha256"], f"{cand} is not the cache's candidates"
    t = pq.read_table(cand, columns=["molecule_id", "key"], read_dictionary=["molecule_id"])
    want = pa.array(sorted(set(r.molecule_id)), pa.string())
    mid = t.column("molecule_id").combine_chunks()
    keep = pc.is_in(mid.dictionary, value_set=want).to_numpy(zero_copy_only=False)[mid.indices.to_numpy()]
    idx = np.flatnonzero(keep)
    sub = pd.DataFrame({"molecule_id": t.column("molecule_id").take(pa.array(idx)).to_pylist(), "key": t.column("key").take(pa.array(idx)).to_pylist(), "row": idx})
    del t, mid
    sub = sub.drop_duplicates(["molecule_id", "key"], keep="first")
    m = r[["molecule_id", "key"]].merge(sub, on=["molecule_id", "key"], how="left")
    assert m.row.notna().all() and len(m) == len(r)
    rows = m.row.to_numpy(np.int64)
    flags = pq.read_table(cand, columns=list(ANNOTATION_FLAGS)).take(pa.array(rows))
    ann = np.zeros(len(rows), bool)
    for f in ANNOTATION_FLAGS:
        col = flags.column(f)
        x = col.fill_null(False).to_numpy(zero_copy_only=False).astype(bool) if pa.types.is_boolean(col.type) else col.is_valid().to_numpy(zero_copy_only=False)
        ann |= x
    return rows, ann


def cmd_vectors(a) -> None:
    from pipeline.isomer_rank import contrastive, fingerprint
    OUT.mkdir(parents=True, exist_ok=True)
    ranker = contrastive.Ranker(CHECKPOINT, threads=a.threads)
    assert ranker.sha256.startswith("247494853cca"), ranker.sha256
    for ds in a.datasets:
        out = OUT / f"{ds}.npz"
        if out.exists():
            log(f"{ds}: {out} exists")
            continue
        t0 = time.time()
        r = ranked(ds)
        r = r[r.molecule_id.isin(population(ds))].reset_index(drop=True)
        rows, ann = cache_rows(ds, r)
        cache = np.load(COSINES / ds / "cosine.npy", mmap_mode="r")
        cos = np.asarray(cache[rows], np.float64)
        assert np.allclose(cos * B0, r.spectral.to_numpy(), atol=1e-6), "the run's spectral column is not b0 times the cache's cosine"
        blind = np.asarray(np.load(COSINES / ds / "blind.npy", mmap_mode="r")[rows], np.float32)
        smiles = r.smiles.tolist()
        fps = fingerprint.fingerprints(smiles, processes=a.processes)
        vec = np.empty((len(smiles), 1024), np.float32)
        for s in range(0, len(smiles), 8192):
            e = min(s + 8192, len(smiles))
            vec[s:e] = ranker.embed_dense(fps.dense(s, e))
        vec[~fps.ok] = np.nan
        log(f"{ds}: {len(r):,} rows of {r.molecule_id.nunique():,} molecules embedded in {time.time() - t0:.0f} s; {(~fps.ok).sum()} without a fingerprint")
        np.savez(out, vec=vec.astype(np.float16), rows=rows, annotated=ann, cos=cos, blind=blind, molecule_id=r.molecule_id.to_numpy(str), rank=r["rank"].to_numpy())


# ------------------------------------------------------------------------------------------------- the hub statistics

def queries(ds: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The dataset's query spectra (the cache's spectra.parquet), their embeddings and whether each is used by the
    cosine (finite, with peaks, or every finite one when none of the molecule's has a peak)."""
    from pipeline.isomer_rank.contrastive import used_spectra
    sp = pd.read_parquet(COSINES / ds / "spectra.parquet")
    q = np.load(COSINES / ds / "query_vectors.npy")
    finite = np.isfinite(q).all(axis=1)
    used = np.zeros(len(sp), bool)
    for m, idx in sp.groupby("mol").indices.items():
        used[idx] = used_spectra(sp.n_peaks.to_numpy()[idx] > 0, finite[idx])
    return sp, q, used


def polarity(adducts) -> np.ndarray:
    return np.array([1 if str(a).endswith("+") else -1 for a in adducts], np.int8)


def family(C: np.ndarray, Qm: np.ndarray, pol_m: np.ndarray, w: np.ndarray, QR: np.ndarray, pol_R: np.ndarray) -> dict:
    """The hub statistics of the candidates C (n, d) of one molecule with spectra Qm (s, d) (the used ones; their
    polarities and adduct weights) against the reference spectra QR."""
    S = C @ QR.T  # (n, R)
    out = {"mean": S.mean(1)}
    G = Qm @ QR.T  # (s, R): the molecule's spectra against the reference spectra
    per = {"mode": [], **{f"knn{k}": [] for k in KS}}
    for j in range(len(Qm)):
        same = pol_R == pol_m[j]
        per["mode"].append(S[:, same].mean(1) if same.any() else S.mean(1))
        order = np.argsort(-G[j], kind="stable")
        for k in KS:
            per[f"knn{k}"].append(S[:, order[:k]].mean(1))
    for name, xs in per.items():
        X = np.stack(xs)  # (s, n)
        out[name] = (w[:, None] * X).sum(0) / w.sum()
    for t in TS:
        z = t * S.astype(np.float64)
        mx = z.max(1, keepdims=True)
        out[f"isf{t:g}"] = (mx[:, 0] + np.log(np.exp(z - mx).mean(1))) / t
    return out


def cmd_stats(a) -> None:
    from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS, DEFAULT_ADDUCT_WEIGHT
    import torch
    torch.set_num_threads(a.threads)
    for ds in a.datasets:
        out = OUT / f"{ds}.stats.parquet"
        if out.exists():
            log(f"{ds}: {out} exists")
            continue
        t0 = time.time()
        z = np.load(OUT / f"{ds}.npz")
        mid = z["molecule_id"]
        vec = z["vec"].astype(np.float32)
        sp, q, used = queries(ds)
        pol = polarity(sp.adduct)
        w_all = np.array([ADDUCT_WEIGHTS.get(x, DEFAULT_ADDUCT_WEIGHT) for x in sp.adduct], np.float32)
        ok = np.isfinite(q).all(axis=1)
        # the reference sets: own (every other molecule's finite spectra), sub400 (a fixed random 400 molecules of the
        # dataset), cross (another dataset's queries)
        mols_all = np.array(sorted(set(sp.molecule_id)))
        rng = np.random.default_rng(0)
        sub = set(rng.choice(mols_all, size=min(400, len(mols_all)), replace=False))
        other = "casmi2022_transfer" if ds == "enveda_natural_products" else "enveda_natural_products"
        osp, oq, _ = queries(other)
        ook = np.isfinite(oq).all(axis=1)
        oq, opol = oq[ook], polarity(osp.adduct[ook])
        in_sub = sp.molecule_id.isin(sub).to_numpy()
        spec_idx = sp.groupby("molecule_id").indices
        cos_check = []
        res = {f"{ref}_{f}": np.full(len(mid), np.nan) for ref in REFS for f in FAMILY}
        res["own_mean_withself"] = np.full(len(mid), np.nan)
        starts = np.flatnonzero(np.r_[True, mid[1:] != mid[:-1]])
        ends = np.r_[starts[1:], len(mid)]
        for i, (s0, s1) in enumerate(zip(starts, ends)):
            m = mid[s0]
            own = np.zeros(len(sp), bool)
            own[spec_idx[m]] = True
            u = own & used
            if not u.any():
                continue
            C = vec[s0:s1]
            good = np.isfinite(C).all(axis=1)
            Cg = np.where(good[:, None], C, 0.0).astype(np.float32)
            Qm, pm, wm = q[u], pol[u], w_all[u]
            # the check: the vectors give the run's cosine
            from pipeline.isomer_rank.contrastive import weighted_mean
            cos_check.append(np.abs(weighted_mean(Qm @ Cg.T, wm)[good] - z["cos"][s0:s1][good]).max())
            refs = {"own": ok & ~own, "sub400": ok & ~own & in_sub}
            for ref, sel in refs.items():
                fam = family(Cg, Qm, pm, wm, q[sel], pol[sel])
                for f, v in fam.items():
                    res[f"{ref}_{f}"][s0:s1] = np.where(good, v, np.nan)
            fam = family(Cg, Qm, pm, wm, oq, opol)
            for f, v in fam.items():
                res[f"cross_{f}"][s0:s1] = np.where(good, v, np.nan)
            res["own_mean_withself"][s0:s1] = np.where(good, (Cg @ q[ok].T).mean(1), np.nan)
            if (i + 1) % 500 == 0:
                log(f"  {ds}: {i + 1:,} of {len(starts):,} molecules ({time.time() - t0:.0f} s)")
        df = pd.DataFrame({"molecule_id": mid, "rank": z["rank"], "cos": z["cos"], "blind": z["blind"].astype(np.float64), "annotated": z["annotated"], **res})
        df.to_parquet(out, index=False)
        log(f"{ds}: stats of {len(df):,} rows in {time.time() - t0:.0f} s; the vectors give the run's cosine within {max(cos_check):.2e}")


# ------------------------------------------------------------------------------------------------- the places

class Molecule:
    """One molecule's first 100 candidates with what the places need (the consensus-term harness's)."""

    def __init__(self, mid, g: pd.DataFrame, acc: set, prom: dict, st: pd.DataFrame):
        self.id = mid
        self.score = g.score.to_numpy(np.float64)
        self.n = len(g)
        self.cos = g.spectral.to_numpy(np.float64) / B0
        self.cols = {c: g[c].fillna(0.0).to_numpy(np.float64) for c in ("simulated", "fragment", "analogue")}
        self.fk = g.formula_key.to_numpy()
        keys = g.key.to_numpy(object)
        self.acc = np.array([k in acc for k in keys], bool)
        self.prom = {}
        for c in ("twins", "noref"):
            first = prom[c].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            self.prom[c] = (len(first), pa_, np.array([k in set(first) for k in keys], bool))
        self.st = st
        self.annotated = st.annotated.to_numpy(bool)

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


def load(ds: str) -> tuple[pd.DataFrame, list]:
    from pipeline.evaluation import catalog
    d = molecules(ds)
    only = population(ds)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c) for c in ("twins", "noref")}
    r = ranked(ds)
    r = r[r.molecule_id.isin(only)].reset_index(drop=True)
    st = pd.read_parquet(OUT / f"{ds}.stats.parquet")
    assert (st.molecule_id.to_numpy() == r.molecule_id.to_numpy()).all() and (st["rank"].to_numpy() == r["rank"].to_numpy()).all()
    mols = []
    for (m, g), (_, s) in zip(r.groupby("molecule_id", sort=True), st.groupby("molecule_id", sort=True)):
        mols.append(Molecule(m, g, acc.get(m, set()), prom, s.reset_index(drop=True)))
    seen = set(r.molecule_id)
    for m in sorted(only - seen):  # a molecule without a candidate counts, at 0
        mols.append(Empty(m))
    return d, mols


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


def check_reproduction(d: pd.DataFrame, mols: list) -> dict:
    diff = 0
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        pl = m.places(m.score)
        for c in CONDS:
            ref = d.at[m.id, f"place_{BASE}_{c}"]
            mine = pl[c]
            if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref):
                diff += 1
    return {"molecules": len(mols), "places_that_differ": diff}


# ------------------------------------------------------------------------------------------------- the variants

def hub_of(m: Molecule, col: str) -> np.ndarray:
    x = m.st["blind"].to_numpy(np.float64) if col == "blind" else m.st[col].to_numpy(np.float64)
    if np.isnan(x).any():  # a candidate without a fingerprint: its molecule's mean (it has no cosine of its own either)
        x = np.where(np.isnan(x), np.nanmean(x) if np.isfinite(x).any() else 0.0, x)
    return x


def new_score(m: Molecule, col: str | None, p: dict) -> np.ndarray:
    """The default's score with b, h (and, in the control, the multipliers of the other terms) at `p`."""
    s = m.score - B0 * m.cos + p["b"] * m.cos
    for c in ("simulated", "fragment", "analogue"):
        if c in p:
            s = s + (p[c] - 1.0) * m.cols[c]
    if col is not None and p.get("h", 0.0) != 0.0:
        s = s + p["h"] * hub_of(m, col)
    return s


def fit(mols: list, col: str | None, free: tuple) -> dict:
    """b, h (and the multipliers named in `free`) by the conditional log-likelihood of the molecules whose answer is
    among their first 100, library off; the rest of the score held."""
    from scipy.optimize import minimize
    data = []
    for m in mols:
        if not isinstance(m, Molecule) or not m.acc.any():
            continue
        X = [m.cos]
        if col is not None:
            X.append(hub_of(m, col))
        for c in free:
            X.append(m.cols[c])
        X = np.stack(X, 1)
        off = m.score - B0 * m.cos - sum(m.cols[c] for c in free)
        data.append((X, off, m.acc))
    names = ["b"] + (["h"] if col is not None else []) + list(free)
    x0 = np.array([B0] + ([0.0] if col is not None else []) + [1.0] * len(free))

    def nll(x):
        f, g = 0.0, np.zeros_like(x)
        for X, off, acc in data:
            s = off + X @ x
            mx = s.max()
            e = np.exp(s - mx)
            p = e / e.sum()
            pa_ = p[acc] / p[acc].sum()
            f -= np.log(p[acc].sum())
            g -= pa_ @ X[acc] - p @ X
        return f, g

    r = minimize(nll, x0, jac=True, method="L-BFGS-B")
    return {**dict(zip(names, map(float, r.x))), "nll": float(r.fun), "molecules": len(data)}


def table(mols: list, d: pd.DataFrame, col: str | None, p: dict) -> pd.DataFrame:
    rows = []
    for m in mols:
        if isinstance(m, Molecule):
            pl = m.places(new_score(m, col, p))
        else:
            pl = m.places(None)
        reach = bool(d.at[m.id, "reachable"])
        rows.append((m.id, *[rr(pl[x]) if (reach or x == "nolib") else 0.0 for x in CONDS], pl["nolib"]))
    return pd.DataFrame(rows, columns=["molecule_id", *CONDS, "place_nolib"]).set_index("molecule_id")


VARIANTS = [("refit b only (h = 0)", None, (), None)]
VARIANTS += [("a: blind (the caches' blind.npy)", "blind", (), None)]
VARIANTS += [(f"{ref} {f}", f"{ref}_{f}", (), None) for ref in ("own",) for f in FAMILY]
VARIANTS += [("control: blind, with c, f+l and an free", "blind", ("simulated", "fragment", "analogue"), None),
             ("control: refit b, c, f+l, an (h = 0)", None, ("simulated", "fragment", "analogue"), None)]
# the standard remedy with nothing fitted: CSLS, 2 cos - r_c - r_s, is b0 * (cos - r_c / 2) within a molecule (r_s is
# one constant per spectrum); and the plain subtraction cos - r_c
VARIANTS += [(f"fixed: b0 (cos - {al:g} {f})", f"own_{f}", (), {"b": B0, "h": -al * B0}) for f in ("mean", "knn10", "knn50") for al in (0.5, 1.0)]


def dev_data() -> tuple[dict, dict]:
    data, checks = {}, {}
    for ds in DEV:
        d, mols = load(ds)
        checks[ds] = check_reproduction(d, mols)
        data[ds] = (d, mols)
        log(f"{ds}: {len(mols)} molecules, reproduction {checks[ds]}")
    return data, checks


def crossfit(data: dict, col, free, fixed=None) -> tuple[pd.DataFrame, dict]:
    """Each fold read with b, h fitted on the other four, pooled over the development datasets (or at `fixed`)."""
    allm = [(ds, m, d.at[m.id, "fold"]) for ds, (d, mols) in data.items() for m in mols]
    frames, params = [], {}
    for f in FOLDS:
        p = fixed if fixed is not None else fit([m for _, m, ff in allm if ff != f], col, free)
        params[f] = p
        for ds, (d, mols) in data.items():
            sel = [m for m in mols if d.at[m.id, "fold"] == f]
            t = table(sel, d, col, p)
            t["dataset"], t["fold"] = ds, f
            frames.append(t)
    return pd.concat(frames), params


def readings(base: pd.DataFrame, new: pd.DataFrame) -> dict:
    new = new.loc[base.index]
    out = {}
    groups = {**{ds: (base.dataset == ds).to_numpy() for ds in DEV if (base.dataset == ds).any()}, "pooled": np.ones(len(base), bool)}
    for g, sel in groups.items():
        out[g] = {c: paired(base[c].to_numpy()[sel], new[c].to_numpy()[sel]) for c in ("noref", "twins")}
    return out


def cmd_development(a) -> None:
    data, checks = dev_data()
    base = pd.concat([table(mols, d, None, {"b": B0}).assign(dataset=ds, fold=d.fold.reindex([m.id for m in mols]).to_numpy())
                      for ds, (d, mols) in data.items()])
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    rec.update({"tree": str(TREE), "view": VIEW, "reproduction": checks, "variants": {}})
    per = {}
    for lab, col, free, fixed in VARIANTS:
        t0 = time.time()
        t, params = crossfit(data, col, free, fixed)
        res = readings(base, t)
        full = fixed if fixed is not None else fit([m for _, (d, mols) in data.items() for m in mols], col, free)
        rec["variants"][lab] = {"column": col, "free": list(free), "params_by_fold": params, "params_all_folds": full, "cross_fitted": res}
        per[lab] = t
        x = res["pooled"]
        log(f"{lab}: all folds {json.dumps({k: round(v, 4) for k, v in full.items() if k != 'molecules'})}; pooled noref {x['noref']['difference']:+.4f} "
            f"{x['noref']['interval']}, twins {x['twins']['difference']:+.4f} {x['twins']['interval']}; Enveda twins {res['enveda_natural_products']['twins']['difference']:+.4f} "
            f"({time.time() - t0:.0f} s)")
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    pd.concat([t.assign(variant=lab) for lab, t in per.items()] + [base.assign(variant="default")]).to_parquet(OUT / "development_per_molecule.parquet")


# ------------------------------------------------------------------------------------------------- the description

def cmd_describe(a) -> None:
    """No tuning: how the hub statistics go with the cosine, the answer, the class, the size and the sugars."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    sugar = Chem.MolFromSmarts("[OX2;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1][CX4;R1]1")  # a pyranose ring
    sugar5 = Chem.MolFromSmarts("[OX2;R1]1[CX4;R1][CX4;R1][CX4;R1][CX4;R1]1")
    out = {}
    for ds in a.datasets:
        d, mols = load(ds)
        rows = []
        for m in mols:
            if not isinstance(m, Molecule):
                continue
            st = m.st
            pl = m.places(m.score)["nolib"]
            for i in range(m.n):
                rows.append((m.id, i + 1, m.fk[i], m.cos[i], st.blind.iat[i], st.own_mean.iat[i], st.own_knn50.iat[i], bool(m.annotated[i]), bool(m.acc[i]), pl))
        t = pd.DataFrame(rows, columns=["mid", "rank", "fk", "cos", "blind", "mean", "knn50", "annotated", "answer", "answer_place"])
        t = t.dropna(subset=["blind"])
        # within the molecule's same-formula candidates: demeaned correlation
        g = t.groupby(["mid", "fk"])
        dm = t[["cos", "blind", "mean", "knn50"]] - g[["cos", "blind", "mean", "knn50"]].transform("mean")
        many = g.cos.transform("size") >= 3
        corr = {f"cos_vs_{x}": round(float(np.corrcoef(dm.cos[many], dm[x][many])[0, 1]), 3) for x in ("blind", "mean", "knn50")}
        corr["blind_vs_knn50"] = round(float(np.corrcoef(dm.blind[many], dm.knn50[many])[0, 1]), 3)
        # first-placed wrong (same formula as the answer) against the answer, molecules with the answer at 2..100
        pairs = []
        for mid, gg in t.groupby("mid"):
            if not gg.answer.any():
                continue
            ans = gg[gg.answer].iloc[0]
            if ans["rank"] == 1:
                continue
            first = gg.iloc[0]
            if first.answer or first.fk != ans.fk:
                continue
            pairs.append((first.blind - ans.blind, first.knn50 - ans.knn50, first.cos - ans.cos, first.annotated, ans.annotated))
        pr = pd.DataFrame(pairs, columns=["d_blind", "d_knn50", "d_cos", "first_annotated", "answer_annotated"])
        # class, size and sugar: z-scored blind within the molecule
        t["zblind"] = (t.blind - t.groupby("mid").blind.transform("mean")) / t.groupby("mid").blind.transform("std").replace(0, np.nan)
        r = ranked(ds)
        r = r[r.molecule_id.isin(population(ds))].reset_index(drop=True)
        heavy, nsug = [], []
        for s in r.smiles:
            mo = Chem.MolFromSmiles(s)
            heavy.append(mo.GetNumHeavyAtoms() if mo is not None else np.nan)
            nsug.append(len(mo.GetSubstructMatches(sugar)) + len(mo.GetSubstructMatches(sugar5)) if mo is not None else np.nan)
        rr_ = pd.DataFrame({"mid": r.molecule_id, "rank": r["rank"], "heavy": heavy, "sugars": nsug})
        t = t.merge(rr_, on=["mid", "rank"], how="left")
        mol_level = t.groupby("mid").agg(blind=("blind", "mean"), heavy=("heavy", "mean"))
        out[ds] = {"molecules": int(t.mid.nunique()), "rows": len(t),
                   "within_formula_correlations": corr,
                   "first_placed_wrong_vs_answer": {"pairs": len(pr), "share_first_higher_blind": round(float((pr.d_blind > 0).mean()), 3) if len(pr) else None,
                                                     "median_d_blind": round(float(pr.d_blind.median()), 4) if len(pr) else None,
                                                     "share_first_higher_knn50": round(float((pr.d_knn50 > 0).mean()), 3) if len(pr) else None,
                                                     "median_d_cos": round(float(pr.d_cos.median()), 4) if len(pr) else None},
                   "zblind_by_class": {"annotated": round(float(t.zblind[t.annotated].mean()), 3), "pubchem_only": round(float(t.zblind[~t.annotated].mean()), 3)},
                   "zblind_by_sugar_count": {str(k): (round(float(v), 3), int(n)) for (k, v), n in zip(t.groupby(t.sugars.clip(upper=3)).zblind.mean().items(),
                                                                                                    t.groupby(t.sugars.clip(upper=3)).size())},
                   "corr_mol_blind_vs_heavy_atoms": round(float(mol_level.corr().iloc[0, 1]), 3),
                   "zblind_answers": round(float(t.zblind[t.answer].mean()), 3)}
        log(f"{ds}: {json.dumps(out[ds])}")
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    rec["description"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


# ------------------------------------------------------------------------------------------------- the choice and the reads

def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    v = rec["variants"][a.variant]
    rec["chosen"] = {"label": a.variant, "column": v["column"], "free": v["free"], "params": v["params_all_folds"], "why": a.why}
    c = rec["variants"][CONTROL]
    rec["control"] = {"label": CONTROL, "column": c["column"], "free": c["free"], "params": c["params_all_folds"],
                      "why": "the same fit with h = 0: the change it makes is the refit of b, and the chosen variant's own gain is the difference from it"}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen {a.variant}: {v['params_all_folds']}")


def reading_by_class(d: pd.DataFrame, mols: list, col, p: dict, strata: dict, control: tuple | None = None) -> dict:
    """The chosen variant against the default set (and, with `control`, the control against the default and the chosen
    variant against the control), per stratum, board-like and no reference."""
    b = table(mols, d, None, {"b": B0})
    n = table(mols, d, col, p).loc[b.index]
    k = table(mols, d, *control).loc[b.index] if control is not None else None
    out = {}
    for s, sel_fn in strata.items():
        sel = sel_fn(d.loc[b.index]).to_numpy()
        out[s] = {"board-like (twins hidden)": paired(b.twins.to_numpy()[sel], n.twins.to_numpy()[sel]),
                  "no reference": paired(b.noref.to_numpy()[sel], n.noref.to_numpy()[sel])}
        if k is not None:
            out[s]["control against the default, board-like"] = paired(b.twins.to_numpy()[sel], k.twins.to_numpy()[sel])
            out[s]["chosen against the control, board-like"] = paired(k.twins.to_numpy()[sel], n.twins.to_numpy()[sel])
            out[s]["control against the default, no reference"] = paired(b.noref.to_numpy()[sel], k.noref.to_numpy()[sel])
    return out


CONTROL = "refit b only (h = 0)"


def chosen_variant(rec: dict, ref: str | None = None, which: str = "chosen"):
    ch = rec[which]
    col = ch["column"]
    if ref is not None and col is not None and col.startswith("own_"):
        col = ref + col[3:]
    return col, ch["params"]


def cmd_stability(a) -> None:
    """How the hub statistics move with the reference queries: the within-molecule correlation of each statistic under
    the dataset's own queries with the same under a random 400-molecule subset and under another dataset's queries
    (every dataset: no answer is read); and, on the development folds only, the chosen variant's reading under each."""
    rec = json.loads(RECORD.read_text())
    out = {"correlations": {}, "development_readings": {}}
    for ds in DEV + EXTERNAL + (STRESS,):
        st = pd.read_parquet(OUT / f"{ds}.stats.parquet")
        g = st.groupby("molecule_id")
        res = {}
        for f in FAMILY:
            cols = [f"{r}_{f}" for r in REFS]
            dm = st[cols] - g[cols].transform("mean")
            res[f] = {"sub400": round(float(dm[cols[0]].corr(dm[cols[1]])), 3), "cross": round(float(dm[cols[0]].corr(dm[cols[2]])), 3),
                      "sd_within_molecule": round(float(dm[cols[0]].std()), 4)}
        dm = st[["cos", "blind", "own_mean"]] - g[["cos", "blind", "own_mean"]].transform("mean")
        res["blind_vs_own_mean"] = round(float(dm.blind.corr(dm.own_mean)), 3)
        res["sd_within_molecule_cos"] = round(float(dm.cos.std()), 4)
        out["correlations"][ds] = res
        log(f"{ds}: {json.dumps(res)}")
    col, p = chosen_variant(rec)
    data, _ = dev_data()
    for ref in REFS:
        c = ref + col[3:]
        frames_b, frames_n = [], []
        for ds, (d, mols) in data.items():
            frames_b.append(table(mols, d, None, {"b": B0}).assign(dataset=ds))
            frames_n.append(table(mols, d, c, p).assign(dataset=ds))
        b, n = pd.concat(frames_b), pd.concat(frames_n)
        out["development_readings"][ref] = readings(b, n)
        x = out["development_readings"][ref]["pooled"]
        log(f"reference {ref}: pooled noref {x['noref']['difference']:+.4f} {x['noref']['interval']}, twins {x['twins']['difference']:+.4f} {x['twins']['interval']} (at the all-folds weights, not cross-fitted)")
    rec["stability"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_stress(a) -> None:
    rec = json.loads(RECORD.read_text())
    col, p = chosen_variant(rec)
    d, mols = load(STRESS)
    chk = check_reproduction(d, mols)
    strata = {"every answer": lambda x: x.klass.ne("x"), "annotated answers": lambda x: x.klass.eq("annotated"), "PubChem-only answers": lambda x: x.klass.eq("pubchem_only")}
    rec["stress_guard"] = {"reproduction": chk, "column": col, **reading_by_class(d, mols, col, p, strata, chosen_variant(rec, which="control"))}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec["stress_guard"]))


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    if "external" in rec and not a.again:
        raise SystemExit("the external check was read already: the first reading counts")
    col, p = chosen_variant(rec)
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": rec["chosen"]["label"], "column": col, "params": p}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for ds in EXTERNAL:
        d, mols = load(ds)
        chk = check_reproduction(d, mols)
        never = lambda x: ~x.trained_on & x.reachable & x.no_reference_left  # noqa: E731
        strata = {"whole dataset": lambda x: x.klass.ne("x")}
        if ds == "casmi2022_transfer":
            strata = {"key row: never seen, no reference spectrum left, annotated answer": lambda x: never(x) & x.klass.eq("annotated"),
                      "PubChem-only answers of the same stratum": lambda x: never(x) & x.klass.eq("pubchem_only"),
                      "the whole stratum (never seen, no reference spectrum left)": never, **strata}
        rec["external"][ds] = {"reproduction": chk, **reading_by_class(d, mols, col, p, strata, chosen_variant(rec, which="control"))}
        log(f"{ds}: {json.dumps(rec['external'][ds])}")
    c = rec["external"]["casmi2022_transfer"]
    key = c["key row: never seen, no reference spectrum left, annotated answer"]["board-like (twins hidden)"]["difference"]
    pub = c["PubChem-only answers of the same stratum"]["board-like (twins hidden)"]["difference"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key, 4), round(0.409 + 0.57 * key, 4)],
                                   "manager_regression": {"what": "0.44 x key-row change + 0.63 x PubChem-only-row change: the manager's regression over the ten scored pipelines, not the repository's rule",
                                                          "value": round(0.44 * key + 0.63 * pub, 4)}}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(json.dumps(rec["external"]["forecast"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("vectors")
    s.add_argument("--datasets", nargs="+", default=list(DEV + EXTERNAL + (STRESS,)))
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--processes", type=int, default=4)
    s = sub.add_parser("stats")
    s.add_argument("--datasets", nargs="+", default=list(DEV + EXTERNAL + (STRESS,)))
    s.add_argument("--threads", type=int, default=4)
    s = sub.add_parser("describe")
    s.add_argument("--datasets", nargs="+", default=list(DEV))
    sub.add_parser("development")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True)
    s.add_argument("--why", required=True)
    sub.add_parser("stress")
    sub.add_parser("stability")
    s = sub.add_parser("external")
    s.add_argument("--again", action="store_true")
    a = ap.parse_args()
    {"vectors": cmd_vectors, "stats": cmd_stats, "describe": cmd_describe, "development": cmd_development, "choose": cmd_choose,
     "stress": cmd_stress, "external": cmd_external, "stability": cmd_stability}[a.cmd](a)


if __name__ == "__main__":
    main()
