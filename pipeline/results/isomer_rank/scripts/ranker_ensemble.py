"""The ranker's cosine from more than one checkpoint (17 November 2026): sim67 (the shipped ranker), sim50 (an earlier
point of the same training with simulated spectra) and final30 (the archived ranker, trained without simulated
spectra), read on the evaluation datasets against the default set `ranker-glacier-fragments-analogues`.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py subsets
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py caches --checkpoint sim50 [--threads 2 --processes 2]

subsets   the candidate lists the caches are built on: every molecule of Enveda natural products, TIMS Bench plant
          standards, CASMI 2022 transfer and CASMI 2017 (their own isomer-stage directories, read in place), and two
          subsets written to this checkout's build/ranker_ensemble/subsets/: the molecules of Public natural products the
          ranker never saw, folds 0 to 4 (844), and a random sample of GNPS timsTOF stress's never-seen molecules of folds
          0 to 4, 150 with a PubChem-only answer and 150 with an annotated one (seed 0)
caches    each list's cosine cache of one checkpoint (cosine_cache.build, the stage's arithmetic) in this checkout's
          build/ranker_ensemble/cosines/<checkpoint>/<dataset>/
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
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

TREE = Path(os.environ.get("ENSEMBLE_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
MAIN = Path("/home/dean/mass-spec")
VIEW = "up_to_3_spectra"
WORK = ROOT / "build" / "ranker_ensemble"
SUBSETS = WORK / "subsets"
COSINES = WORK / "cosines"
SIM67_CACHES = MAIN / "build" / "evaluation_cosines" / "sim67"
RANKERS = MAIN / "build" / "isomer_rank" / "ranker"
CHECKPOINTS = ("sim67", "sim50", "final30")
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
STRESS = "gnps_timstof_stress"
ALL = DEV + EXTERNAL + (STRESS,)
DEV_FOLDS = ("0", "1", "2", "3", "4")
STRESS_SAMPLE = 150  # per class of the answer
SEED = 0


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def molecules(ds: str) -> pd.DataFrame:
    """The reading's molecules with the flags the strata read (as the consensus-term harness defines them)."""
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def selection(ds: str) -> list[str] | None:
    """The molecules a dataset is read on (None: every one)."""
    if ds == "public_natural_products":
        d = molecules(ds)
        return sorted(d.index[~d.trained_on & d.fold.isin(DEV_FOLDS)])
    if ds == STRESS:
        d = molecules(ds)
        pool = d[~d.trained_on & d.fold.isin(DEV_FOLDS)]
        rng = np.random.default_rng(SEED)
        out = []
        for k in ("pubchem_only", "annotated"):
            ids = sorted(pool.index[pool.klass == k])
            out += list(rng.choice(ids, size=min(STRESS_SAMPLE, len(ids)), replace=False))
        return sorted(out)
    return None


def candidates_dir(ds: str) -> Path:
    """The isomer stage's directory a dataset's caches are built on: the reading's own, or this checkout's subset."""
    return SUBSETS / ds / "formula_to_isomer" if selection(ds) is not None else TREE / ds / VIEW / "formula_to_isomer"


def spectra_file(ds: str) -> Path:
    rec = json.loads((TREE / ds / VIEW / "isomer_rank_ranker_glacier_fragments_analogues_nolib" / "record.json").read_text())
    return Path(rec["input"]["spectra"])


def cmd_subsets(a) -> None:
    for ds in a.datasets:
        sel = selection(ds)
        if sel is None:
            continue
        src = TREE / ds / VIEW / "formula_to_isomer"
        out = SUBSETS / ds / "formula_to_isomer"
        if (out / "record.json").exists():
            log(f"{ds}: {out} exists")
            continue
        out.mkdir(parents=True, exist_ok=True)
        keep = pa.array(sel, pa.string())
        for f in ("candidates.parquet", "molecules.parquet", "formulas.parquet"):
            t = pq.read_table(src / f)
            if "molecule_id" in t.column_names:
                t = t.filter(pc.is_in(t.column("molecule_id"), value_set=keep))
            pq.write_table(t, out / f)
        rec = json.loads((src / "record.json").read_text())
        rec["subset_of"] = {"path": str(src), "molecules": len(sel), "rule": "ranker_ensemble.py subsets (module docstring)"}
        (out / "record.json").write_text(json.dumps(rec, indent=1) + "\n")
        (out.parent / "molecules.txt").write_text("\n".join(sel) + "\n")
        log(f"{ds}: {len(sel)} molecules, {pq.ParquetFile(out / 'candidates.parquet').metadata.num_rows:,} candidate rows -> {out}")


def cmd_caches(a) -> None:
    from pipeline.isomer_rank import cosine_cache
    for ds in a.datasets:
        out = COSINES / a.checkpoint / ds
        if (out / "record.json").exists():
            log(f"{ds}: {out} exists")
            continue
        t0 = time.time()
        cosine_cache.build(None, candidates=candidates_dir(ds), spectra=spectra_file(ds), out=out, ranker=RANKERS / f"{a.checkpoint}.pt",
                           threads=a.threads, processes=a.processes, log=lambda s: log(f"[{a.checkpoint} {ds}] {s}"))
        log(f"{ds}: {a.checkpoint} cache in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------ the checkpoints' cosines

POOLED = WORK / "pooled"
RUNS = WORK / "runs"
SET = "ranker-glacier-fragments-analogues"
BASE = SET.replace("-", "_")
B_SHIPPED = 24.8251  # the ranker set's b (weight_sets/ranker.json), which the default set extends
GLACIER_STORES = [MAIN / "build/glacier/simulations/MH_35eV", MAIN / "build/simulated_feature/simulations/MH_35eV",
                  MAIN / "build/glacier/isomers/simulations/MH_35eV", MAIN / "build/glacier/cache/MH_35eV",
                  Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV")]  # read only
GLACIER_CACHE = ROOT / "build" / "glacier" / "cache" / "MH_35eV"  # this checkout's: appended
CUT = 25
CONDS = ("nolib", "twins", "noref")


def cache_path(ds: str, ck: str) -> Path:
    return SIM67_CACHES / ds if ck == "sim67" else COSINES / ck / ds


def combine_molecules(cache, ids: list[str], all_ids: list[str]) -> np.ndarray:
    """Cache.combine (the archive's adduct weights, the weighted mean) for the rows of the molecules `ids` only, in the
    cache's row order: a subset's rows of a cache built on the whole list."""
    from pipeline.isomer_rank.contrastive import adduct_weights, used_spectra, weighted_mean
    code = {m: i for i, m in enumerate(sorted(all_ids))}
    codes = sorted(code[m] for m in ids)
    w_all = adduct_weights(cache.spectra.adduct.tolist())
    has_peaks = cache.spectra.n_peaks.to_numpy() > 0
    row_mol = cache.row_molecules()
    row_start = np.searchsorted(row_mol, np.arange(cache.n_molecules + 1))
    pair_start = np.r_[0, np.cumsum(np.diff(row_start) * cache.spectra_per_molecule)]
    out = []
    for m in codes:
        r0, r1 = row_start[m], row_start[m + 1]
        ns = int(cache.spectra_per_molecule[m])
        x = np.full(r1 - r0, np.nan)
        if r1 > r0 and ns:
            s = slice(cache.spectrum_start[m], cache.spectrum_start[m + 1])
            u = used_spectra(has_peaks[s], cache.finite[s])
            if u.any():
                p = np.asarray(cache.pair_cosine[pair_start[m]:pair_start[m + 1]]).reshape(r1 - r0, ns)
                x = weighted_mean(p[:, u].T, w_all[s][u])
        out.append(x)
    return np.concatenate(out) if out else np.zeros(0)


def pooled(ds: str, ck: str) -> np.ndarray:
    """(rows of candidates_dir(ds)/candidates.parquet,) float64: the checkpoint's cosine of every candidate row, by the
    stage's arithmetic (the archive's adduct weights, the weighted mean)."""
    f = POOLED / ck / f"{ds}.npy"
    if f.exists():
        return np.load(f)
    from pipeline.isomer_rank.cosine_cache import Cache
    c = Cache(cache_path(ds, ck))
    sel = selection(ds)
    if sel is not None and ck == "sim67":  # the shared cache is of the whole list
        all_ids = pq.read_table(TREE / ds / VIEW / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist()
        x = combine_molecules(c, sel, all_ids)
    else:
        c.check(candidates_dir(ds), spectra_file(ds))
        x = c.combine(None)
    n = pq.ParquetFile(candidates_dir(ds) / "candidates.parquet").metadata.num_rows
    if len(x) != n:
        raise ValueError(f"{ds} {ck}: {len(x)} cosines for {n} candidate rows")
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, x)
    return x


# ------------------------------------------------------------------------------------------------- the variants

def zscore(x: np.ndarray, mol: np.ndarray) -> np.ndarray:
    """Each molecule's cosines as z-scores across its candidates (NaN kept)."""
    ok = np.isfinite(x)
    n = np.bincount(mol[ok], minlength=int(mol.max()) + 1).astype(float)
    s1 = np.bincount(mol[ok], weights=x[ok], minlength=len(n))
    s2 = np.bincount(mol[ok], weights=x[ok] ** 2, minlength=len(n))
    mu = s1 / np.maximum(n, 1)
    sd = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - mu ** 2, 0))
    return (x - mu[mol]) / np.where(sd[mol] > 0, sd[mol], 1.0)


VARIANTS = {  # name: (checkpoints read, how they are combined; "weighted" fits one weight each)
    "sim67": (("sim67",), "one"),
    "sim50": (("sim50",), "one"),
    "final30": (("final30",), "one"),
    "mean sim67+sim50": (("sim67", "sim50"), "mean"),
    "mean of the three": (("sim67", "sim50", "final30"), "mean"),
    "weighted sim67, sim50, final30": (("sim67", "sim50", "final30"), "weighted"),
    "weighted sim67, final30": (("sim67", "final30"), "weighted"),
    "z-score mean of the three": (("sim67", "sim50", "final30"), "z"),
    "z-score mean sim67+sim50": (("sim67", "sim50"), "z"),
}


def features(name: str, cos: dict, mol: np.ndarray) -> np.ndarray:
    """(rows, k) the variant's features: one column (the combined cosine) or one per checkpoint (weighted)."""
    cks, how = VARIANTS[name]
    if how == "one":
        return cos[cks[0]][:, None]
    if how == "mean":
        return np.mean([cos[c] for c in cks], axis=0)[:, None]
    if how == "z":
        return np.mean([zscore(cos[c], mol) for c in cks], axis=0)[:, None]
    return np.stack([cos[c] for c in cks], axis=1)


# ------------------------------------------------------------------------------------------- the stage, captured

def run_stage(ds: str, label: str, cosine_of_rows, out: Path, processes: int, log_=None) -> pd.DataFrame:
    """The ranking stage's default set, library off, on the dataset's candidates, its ranker cosine replaced by
    cosine_of_rows(rows) (already divided by the set's b, so that b * cosine is the variant's spectral term; the shortlist
    reads the same), and every candidate's terms captured (the stage writes only its first 100). GLACIER's simulations
    are read from the stores and this checkout's cache, and what is missing is simulated and appended to that cache."""
    from pipeline.isomer_rank import REFERENCE_DIR, combiner, scorers, stage
    cap: dict = {}
    orig = (combiner.combine, combiner.order, scorers.ranker_cosine)

    def ranker_cosine(setting, candidates, spectra_path, molecules, mol, rows, ki, ranker, cosines, threads, processes, log):
        t0 = time.time()
        cos, without, fill = scorers.fill_missing_cosines(cosine_of_rows(rows), mol, len(molecules))
        cap["rows"], cap["molecules"] = rows, molecules
        return cos, without, {"source": f"ranker_ensemble.py: {label}", "model": label, "ranker_sha256": setting.get("ranker_sha256"),
                              "seconds": round(time.time() - t0, 1), **fill}

    def combine(cfg, prior, scores, mol, without=None):
        cols, total = orig[0](cfg, prior, scores, mol, without)
        cap.update(cfg=cfg, prior=prior, scores=dict(scores), cols=dict(cols), total=total, mol=mol)
        return cols, total

    def order(cfg, mol, total, formula_rank, library, cutoff, short=None, first=None):
        perm, promoted = orig[1](cfg, mol, total, formula_rank, library, cutoff, short=short, first=first)
        cap.update(short=short, perm=perm, formula_rank=formula_rank)
        return perm, promoted

    combiner.combine, combiner.order, scorers.ranker_cosine = combine, order, ranker_cosine
    try:
        stage.run(candidates_dir(ds), spectra_file(ds), out, reference=None, hide=None, weights=SET, cosines=str(cache_path(ds, "sim67")),
                  threads=1, processes=processes, analogue_reference=REFERENCE_DIR, analogue_hide=TREE / ds / VIEW / "hide_noref.parquet",
                  structures=None, simulations=[d for d in GLACIER_STORES if d.is_dir()], simulation_cache=GLACIER_CACHE,
                  log=log_ or (lambda s: log(f"[{ds} {label}] {s}")))
    finally:
        combiner.combine, combiner.order, scorers.ranker_cosine = orig
    mol, rows, perm = cap["mol"], cap["rows"], cap["perm"]
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    rank = np.empty(len(mol), np.int64)
    rank[perm] = np.arange(len(perm)) - starts[pm] + 1
    short = np.zeros(len(mol), bool)
    short[cap["short"]] = True
    keys = pq.read_table(candidates_dir(ds) / "candidates.parquet", columns=["key"]).column(0).to_numpy(zero_copy_only=False)[rows]
    cl, sc = cap["cols"], cap["scores"]
    t = pd.DataFrame({"molecule_id": pd.Categorical(np.array(cap["molecules"], object)[mol]), "row": rows.astype(np.int64), "key": keys,
                      "formula_rank": np.asarray(cap["formula_rank"]).astype(np.int32), "prior": cap["prior"], "formula": cl["formula"],
                      "spectral": cl["spectral"], "simulated": cl["simulated"], "fragment": cl["fragment"], "analogue": cl["analogue"],
                      "raw_glacier": sc["glacier"], "raw_frag": sc["frag"], "raw_loss": sc["loss"], "raw_ana": sc["ana"],
                      "score": cap["total"], "shortlisted": short, "rank": rank})
    return t


def base_table(ds: str, processes: int) -> pd.DataFrame:
    """The default set's every candidate (sim67, b as shipped), captured; checked against the reading's ranked.parquet."""
    f = RUNS / "default" / f"{ds}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    c67 = pooled(ds, "sim67")
    out = RUNS / "default" / ds
    t = run_stage(ds, "default", lambda rows: c67[rows], out, processes)
    a = pq.read_table(out / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = pq.read_table(TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib" / "ranked.parquet", columns=["molecule_id", "rank", "key", "score"]).to_pandas()
    b = b[b.molecule_id.isin(set(a.molecule_id))].reset_index(drop=True)
    same = len(a) == len(b) and (a.molecule_id.values == b.molecule_id.values).all() and (a.key.values == b.key.values).all()
    diff = float(np.abs(a.score.values - b.score.values).max()) if same else None
    log(f"{ds}: the default reproduced: same first 100 {same}, max |score difference| {diff}")
    if not same or diff > 1e-9:
        raise RuntimeError(f"{ds}: the captured default differs from the reading's run")
    f.parent.mkdir(parents=True, exist_ok=True)
    t.to_parquet(f, index=False)
    shutil.rmtree(out)
    return t


# ------------------------------------------------------------------------------------------------- the places

class Places:
    """What a dataset's places need: the answers, the library conditions' promoted candidates (formula-only's runs:
    the library rule does not depend on the weights), the reachable molecules."""

    def __init__(self, ds: str):
        from pipeline.evaluation import catalog
        self.ds = ds
        self.d = molecules(ds)
        sel = selection(ds)
        if sel is not None:
            self.d = self.d.loc[sel]
        acc = catalog.answers(ds)
        self.acc = acc.groupby("case_id").metric_key.agg(set).to_dict()
        self.prom = {}
        for c in ("twins", "noref"):
            r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{c}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
            r = r[r.promoted].sort_values(["molecule_id", "rank"])
            self.prom[c] = {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}
        self._prep: dict = {}

    def prepare(self, t: pd.DataFrame) -> dict:
        """What the places of a table need whatever its order: each answer row, each molecule's rows, the promoted rows."""
        key = id(t)
        if self._prep.get("key") == key:
            return self._prep
        mid = t.molecule_id.astype(str).to_numpy()
        keys = t.key.to_numpy()
        ans = np.array([k in self.acc.get(m, ()) for m, k in zip(mid, keys)], bool)
        starts = np.flatnonzero(np.r_[True, mid[1:] != mid[:-1]])
        bounds = dict(zip(mid[starts], zip(starts, np.r_[starts[1:], len(mid)])))
        by_mol: dict = {}
        for i in np.flatnonzero(ans):
            by_mol.setdefault(mid[i], []).append(i)
        prom = {}
        for c in ("twins", "noref"):
            mask = np.zeros(len(t), bool)
            for m, first in self.prom[c].items():
                if m in bounds:
                    lo, hi = bounds[m]
                    pset = set(first)
                    mask[lo:hi] = [k in pset for k in keys[lo:hi]]
            prom[c] = mask
        self._prep = {"key": key, "t": t, "bounds": bounds, "by_mol": {m: np.array(v) for m, v in by_mol.items()}, "prom": prom}
        return self._prep

    def table(self, t: pd.DataFrame, rank: np.ndarray | None = None, short: np.ndarray | None = None) -> pd.DataFrame:
        """Per molecule: the answer's place under each condition (NaN: not a candidate), whether an answer is in the
        shortlist. `rank` and `short` replace the table's own (the order-only readings)."""
        rank = t["rank"].to_numpy() if rank is None else rank
        short = t.shortlisted.to_numpy() if short is None else short
        pr = self.prepare(t)
        out = {}
        for m in self.d.index:
            a_rows = pr["by_mol"].get(m)
            row = {"in_shortlist": bool(short[a_rows].any()) if a_rows is not None else False,
                   "place_nolib": float(rank[a_rows].min()) if a_rows is not None else np.nan}
            for c in ("twins", "noref"):
                first = self.prom[c].get(m, [])
                acc = self.acc.get(m, set())
                pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
                if pa_ is not None:
                    row[f"place_{c}"] = float(pa_)
                    continue
                if a_rows is None:
                    row[f"place_{c}"] = np.nan
                    continue
                lo, hi = pr["bounds"][m]
                ok = ~pr["prom"][c][a_rows]
                best = rank[a_rows][ok].min() if ok.any() else None
                if best is None:
                    row[f"place_{c}"] = np.nan
                    continue
                ahead = int(((rank[lo:hi] < best) & ~pr["prom"][c][lo:hi]).sum())
                row[f"place_{c}"] = float(len(first) + 1 + ahead)
            out[m] = row
        p = pd.DataFrame.from_dict(out, orient="index")
        reach = self.d.reachable.reindex(p.index).to_numpy()
        for c in CONDS:
            pl = p[f"place_{c}"].to_numpy()
            ok = (pl <= CUT) & (reach | (c == "nolib"))
            p[f"rr_{c}"] = np.where(ok, 1.0 / np.where(ok, pl, 1.0), 0.0)
            p[f"hit_{c}"] = ok.astype(float)
        return p

    def check(self, p: pd.DataFrame) -> dict:
        """The places against the reading's (a place beyond 100 is not in the reading's ranked.parquet)."""
        diff = 0
        for c in CONDS:
            ref = self.d[f"place_{BASE}_{c}"].reindex(p.index).to_numpy()
            mine = p[f"place_{c}"].to_numpy()
            same = (mine == ref) | ((np.isnan(mine) | (mine > 100)) & (np.isnan(ref) | (ref > 100)))
            diff += int((~same).sum())
        return {"molecules": len(p), "places_that_differ": diff}


def reorder(t: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    """The rank of every row within its molecule by `score`, ties by the formula's rank, then the candidates' order
    (score.order, library off)."""
    mol = np.unique(t.molecule_id.astype(str).to_numpy(), return_inverse=True)[1].astype(np.int64)
    perm = np.lexsort((t.row.to_numpy(), t.formula_rank.to_numpy(), -score, mol))
    pm = mol[perm]
    starts = np.searchsorted(pm, np.arange(int(mol.max()) + 1))
    rank = np.empty(len(t), np.int64)
    rank[perm] = np.arange(len(perm)) - starts[pm] + 1
    return rank


# ------------------------------------------------------------------------------------------------------ the fit

L2 = 1e-4  # fit.py's penalty


def row_molecules(ds: str) -> np.ndarray:
    """The molecule code of every row of candidates_dir(ds)/candidates.parquet."""
    t = pq.read_table(candidates_dir(ds) / "candidates.parquet", columns=["molecule_id"])
    return pc.dictionary_encode(t.column(0).combine_chunks()).indices.to_numpy().astype(np.int64)


def variant_features(ds: str, name: str) -> np.ndarray:
    """(candidate rows, k) the variant's features, a row without a cosine at its molecule's lowest (the stage's rule)."""
    from pipeline.isomer_rank.scorers import fill_missing_cosines
    mol = row_molecules(ds)
    cos = {ck: fill_missing_cosines(pooled(ds, ck), mol, int(mol.max()) + 1)[0] for ck in VARIANTS[name][0]}
    return features(name, cos, mol)


def cll(theta, off, X, ans, starts, lens):
    """The mean negative conditional log-likelihood of the answers (softmax over each molecule's rows) and its gradient."""
    s = off + X @ theta
    m = np.maximum.reduceat(s, starts)
    e = np.exp(s - np.repeat(m, lens))
    ea = np.where(ans, e, 0.0)
    za, zs = np.add.reduceat(e, starts), np.add.reduceat(ea, starts)
    ll = np.log(zs) - np.log(za)
    pa_ = e / np.repeat(za, lens)
    ps = ea / np.repeat(zs, lens)
    g = ((ps - pa_)[:, None] * X).sum(0)
    n = len(starts)
    return -ll.sum() / n + L2 * theta @ theta, -g / n + 2 * L2 * theta


def fit(blocks: list, k: int, x0=None) -> np.ndarray:
    """theta maximising the answers' conditional log-likelihood over the blocks [(offset, X, answer flags, molecule
    codes)] of shortlisted rows, the molecules with an answer among them."""
    from scipy.optimize import minimize
    off = np.concatenate([b[0] for b in blocks])
    X = np.concatenate([b[1] for b in blocks])
    ans = np.concatenate([b[2] for b in blocks])
    mol = np.concatenate([b[3] for b in blocks])
    starts = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]])
    lens = np.diff(np.r_[starts, len(mol)])
    has = np.add.reduceat(ans.astype(int), starts) > 0
    keep = np.repeat(has, lens)
    off, X, ans, mol = off[keep], X[keep], ans[keep], mol[keep]
    starts = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]])
    lens = np.diff(np.r_[starts, len(mol)])
    x0 = np.full(k, B_SHIPPED / max(1, k)) if x0 is None else np.asarray(x0, float)
    r = minimize(cll, x0, args=(off, X, ans, starts, lens), jac=True, method="L-BFGS-B")
    return r.x


class Data:
    """One dataset's default table, places and molecule codes, for the fits and the order-only readings."""

    def __init__(self, ds: str, processes: int = 2):
        self.ds = ds
        self.t = base_table(ds, processes)
        self.places = Places(ds)
        self.base = self.places.table(self.t)
        self.check = self.places.check(self.base)
        mid = self.t.molecule_id.astype(str).to_numpy()
        self.ans = np.array([k in self.places.acc.get(m, ()) for m, k in zip(mid, self.t.key.to_numpy())], bool)
        self.mcode = global_codes(ds, mid)
        sp = np.nan_to_num(self.t.spectral.to_numpy(), nan=0.0)
        self.off = self.t.score.to_numpy() - sp  # the score without the ranker's term
        self.short = self.t.shortlisted.to_numpy()
        self.fold = self.places.d.fold.reindex(mid).to_numpy()
        self._X: dict = {}

    def X(self, name: str) -> np.ndarray:
        if name not in self._X:
            self._X[name] = variant_features(self.ds, name)[self.t.row.to_numpy()]
        return self._X[name]

    def block(self, name: str, folds=None, control: bool = False, model: str = "shortlist"):
        """The fit's rows: the default's shortlist with the score's other terms as the offset (model "shortlist": c, f,
        l and an held), or every candidate with the prior and the formula fit as the offset (model "ranker": the ranker
        set's score, a and lambda held, as fit.py --fit ranker fits b)."""
        sel = np.isin(self.fold, list(folds or DEV_FOLDS))
        if model == "ranker":
            t = self.t[sel]
            return (t.prior + t.formula).to_numpy(), self.X(name)[sel], self.ans[sel], self.mcode[sel]
        sel &= self.short
        X = self.X(name)[sel]
        off = self.off[sel]
        if control:  # b, c, f, l and an free: the offset is the prior and the formula fit only
            t = self.t[sel]
            off = (t.prior + t.formula).to_numpy()
            X = np.column_stack([X, *[np.nan_to_num(t[c].to_numpy(), nan=0.0) for c in ("raw_glacier", "raw_frag", "raw_loss", "raw_ana")]])
        return off, X, self.ans[sel], self.mcode[sel]

    def order_only(self, name: str, theta: np.ndarray, control: bool = False) -> pd.DataFrame:
        """The places with the variant's term in place of the ranker's, the shortlist held at the default's."""
        X = self.X(name)
        if control:
            t = self.t
            new = (t.prior + t.formula).to_numpy() + X @ theta[:X.shape[1]] + np.column_stack(
                [np.nan_to_num(t[c].to_numpy(), nan=0.0) for c in ("raw_glacier", "raw_frag", "raw_loss", "raw_ana")]) @ theta[X.shape[1]:]
        else:
            new = self.off + X @ theta
        return self.places.table(self.t, rank=reorder(self.t, new))


def global_codes(ds: str, mid: np.ndarray) -> np.ndarray:
    """Molecule codes unique across datasets (for the pooled fit)."""
    u, inv = np.unique(mid, return_inverse=True)
    return inv.astype(np.int64) + (abs(hash(ds)) % 1000) * 10_000_000


# ------------------------------------------------------------------------------------------------- the readings

RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "ranker_ensemble.json"
PAGE = ROOT / "pipeline" / "results" / "isomer_rank" / "ranker_ensemble.md"
_REF: dict = {}


def open_reference():
    """One open reference file and one analogue index for every stage run of the process (the index is read only)."""
    if "ref" not in _REF:
        from pipeline.isomer_rank import REFERENCE_DIR
        from pipeline.isomer_rank import analogue as A
        from pipeline.isomer_rank.reference import Reference
        _REF["ref"] = Reference(REFERENCE_DIR)
        orig = A.AnalogueIndex
        memo: dict = {}

        def index(ref, log=print):
            if id(ref) not in memo:
                memo[id(ref)] = orig(ref, log=log)
            return memo[id(ref)]
        A.AnalogueIndex = index
    return _REF["ref"]


def reshortlisted(d: "Data", name: str, theta: np.ndarray, processes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stage run with the variant's term in place of the ranker's: its shortlist chosen by it, GLACIER's, the
    fragment and the analogue terms computed on the new shortlist. Returns the places and the captured table."""
    X = variant_features(d.ds, name)
    cos = (X @ theta) / B_SHIPPED
    label = f"{name} {np.round(theta, 4).tolist()}"
    out = RUNS / "stage" / d.ds
    from pipeline.isomer_rank import stage
    orig_run = stage.run

    def run(*args, **kw):
        kw["analogue_reference"] = open_reference()
        return orig_run(*args, **kw)
    stage.run = run
    try:
        t = run_stage(d.ds, label, lambda rows: cos[rows], out, processes, log_=lambda s: None)
    finally:
        stage.run = orig_run
    return d.places.table(t), t


def compare(base: pd.DataFrame, new: pd.DataFrame, sel=None) -> dict:
    from pipeline.results.isomer_rank.scripts.evaluation_refit import paired
    idx = base.index if sel is None else base.index[sel]
    out = {}
    for c in ("noref", "twins"):
        out[c] = paired(base.loc[idx, f"rr_{c}"].to_numpy(), new.loc[idx, f"rr_{c}"].to_numpy())
        out[f"hit25_{c}"] = [round(float(base.loc[idx, f"hit_{c}"].mean()), 4), round(float(new.loc[idx, f"hit_{c}"].mean()), 4)] if len(idx) else None
    out["in_shortlist"] = [round(float(base.loc[idx, "in_shortlist"].mean()), 4), round(float(new.loc[idx, "in_shortlist"].mean()), 4)] if len(idx) else None
    return out


def dev_data(processes: int) -> dict:
    data = {}
    for ds in DEV:
        d = Data(ds, processes)
        keep = d.places.d.fold.isin(DEV_FOLDS)
        d.base = d.base.loc[d.base.index.isin(d.places.d.index[keep])]
        data[ds] = d
        log(f"{ds}: {len(d.base)} development molecules, reproduction {d.check}")
    return data


def cmd_correlation(a) -> None:
    """Spearman's rank correlation of the checkpoints' cosines among each answer's same-formula candidates, and the
    overlap of the first 100 by the ranker's score."""
    from scipy.stats import spearmanr
    from pipeline.isomer_rank.scorers import fill_missing_cosines
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    out = {}
    pairs = (("sim67", "sim50"), ("sim67", "final30"), ("sim50", "final30"))
    for ds in a.datasets:
        d = Data(ds, a.processes)
        mol = row_molecules(ds)
        cos = {ck: fill_missing_cosines(pooled(ds, ck), mol, int(mol.max()) + 1)[0] for ck in CHECKPOINTS}
        fk = pq.read_table(candidates_dir(ds) / "candidates.parquet", columns=["formula_key"]).column(0).to_numpy()
        t = d.t
        rows = t.row.to_numpy()
        mid = t.molecule_id.astype(str).to_numpy()
        res = {f"{x}~{y}": [] for x, y in pairs}
        res_short = {f"{x}~{y}": [] for x, y in pairs}
        for m in d.base.index:
            a_rows = np.flatnonzero((mid == m) & d.ans) if False else None
            sel = np.flatnonzero(mid == m)
            ans = sel[d.ans[sel]]
            if not len(ans):
                continue
            f = fk[rows[ans[0]]]
            grp = sel[fk[rows[sel]] == f]
            if len(grp) < 5:
                continue
            gs = grp[d.short[grp]]
            for x, y in pairs:
                res[f"{x}~{y}"].append(spearmanr(cos[x][rows[grp]], cos[y][rows[grp]]).statistic)
                if len(gs) >= 5:
                    res_short[f"{x}~{y}"].append(spearmanr(cos[x][rows[gs]], cos[y][rows[gs]]).statistic)
        out[ds] = {"molecules": len(res["sim67~sim50"]),
                   "answer's formula, every candidate": {k: {"median": round(float(np.nanmedian(v)), 3), "mean": round(float(np.nanmean(v)), 3)} for k, v in res.items()},
                   "answer's formula, shortlisted": {k: {"median": round(float(np.nanmedian(v)), 3), "mean": round(float(np.nanmean(v)), 3), "n": len(v)}
                                                     for k, v in res_short.items()}}
        log(f"{ds}: {json.dumps(out[ds])}")
    rec["correlation"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


MODELS = {"shortlist": "the answers' conditional log-likelihood over the default's shortlist, the default's other terms (prior, a * formula fit, "
                        "c * GLACIER, f * frag + l * loss, an * ana) held as the offset",
          "ranker": "the answers' conditional log-likelihood over every candidate of the ranker set's score (prior + a * formula fit + b * cosine), "
                    "a and lambda held: fit.py --fit ranker's model"}


def cmd_development(a) -> None:
    """Each variant on the development folds. Its weights are fitted by the conditional log-likelihood in each model
    (MODELS) and read three ways, each fold with the weights fitted on the other four (order only: the default's
    shortlist held): "refit", the fitted weights themselves; "relative", the fitted weights times the shipped b over
    sim67's b fitted the same way on the same folds (sim67 then reads exactly as the default, and only the cosine
    changes). With --reshortlist, the stage is run with the relative weights fitted on all five folds (model shortlist)."""
    data = dev_data(a.processes)
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    rec.setdefault("variants", {})
    rec["models"] = MODELS
    base_all = pd.concat([d.base.assign(dataset=ds) for ds, d in data.items()])
    folds_of = {"all": list(DEV_FOLDS), **{f: [x for x in DEV_FOLDS if x != f] for f in DEV_FOLDS}}
    b67 = {m: {f: fit([d.block("sim67", folds=fs, model=m) for d in data.values()], 1)[0] for f, fs in folds_of.items()} for m in MODELS}
    rec["sim67_b_fitted"] = {m: {f: round(float(v), 4) for f, v in x.items()} for m, x in b67.items()}
    log(f"sim67's b fitted: {rec['sim67_b_fitted']}")

    def read(name, thetas) -> pd.DataFrame:
        frames = []
        for ds, d in data.items():  # each fold read with the weights fitted on the other four
            parts = []
            for f in DEV_FOLDS:
                p = d.order_only(name, thetas[f])
                parts.append(p.loc[p.index.isin(d.places.d.index[d.places.d.fold == f])])
            frames.append(pd.concat(parts).loc[d.base.index].assign(dataset=ds))
        return pd.concat(frames)

    def summary(new):
        return {"pooled": compare(base_all, new), **{ds: compare(base_all, new, (base_all.dataset == ds).to_numpy()) for ds in DEV}}

    for name in a.variants:
        t0 = time.time()
        k = data[DEV[0]].X(name).shape[1]
        v = {"checkpoints": VARIANTS[name][0], "how": VARIANTS[name][1]}
        for m in MODELS:
            th = {f: fit([d.block(name, folds=fs, model=m) for d in data.values()], k) for f, fs in folds_of.items()}
            rel = {f: x * B_SHIPPED / b67[m][f] for f, x in th.items()}
            v[m] = {"theta_refit": {f: np.round(x, 4).tolist() for f, x in th.items()}, "theta_relative": {f: np.round(x, 4).tolist() for f, x in rel.items()},
                    "order_only_relative": summary(read(name, rel))}
            if m == "shortlist":
                v[m]["order_only_refit"] = summary(read(name, th))
        if a.reshortlist:
            theta = np.asarray(v["shortlist"]["theta_relative"]["all"], float)
            frames = []
            for ds, d in data.items():
                p, _ = reshortlisted(d, name, theta, a.processes)
                frames.append(p.loc[d.base.index].assign(dataset=ds))
            v["reshortlisted_relative_all_folds"] = summary(pd.concat(frames))
        rec["variants"][name] = v
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
        msg = []
        for lab, x in (("shortlist relative", v["shortlist"]["order_only_relative"]), ("shortlist refit", v["shortlist"]["order_only_refit"]),
                       ("ranker relative", v["ranker"]["order_only_relative"]), ("re-shortlisted", v.get("reshortlisted_relative_all_folds"))):
            if x:
                x = x["pooled"]
                msg.append(f"{lab}: noref {x['noref']['difference']:+.4f} {x['noref']['interval']} twins {x['twins']['difference']:+.4f} {x['twins']['interval']}"
                           + (f" in shortlist {x['in_shortlist']}" if lab == "re-shortlisted" else ""))
        log(f"{name}: theta rel {v['shortlist']['theta_relative']['all']} (ranker model {v['ranker']['theta_relative']['all']}); " + "; ".join(msg)
            + f" ({time.time() - t0:.0f} s)")


def cmd_reshortlist(a) -> None:
    """The stage run with the variant's shortlist on the development folds, its weights the relative ones fitted on all
    five folds (model shortlist): written to build/ranker_ensemble/reshortlisted/<variant>.json and merged into the
    record by `merge` (so that it can run beside `development`)."""
    rec = json.loads(RECORD.read_text())
    theta = np.asarray(rec["variants"][a.variant]["shortlist"]["theta_relative"]["all"], float)
    data = dev_data(a.processes)
    base_all = pd.concat([d.base.assign(dataset=ds) for ds, d in data.items()])
    frames = []
    for ds, d in data.items():
        t0 = time.time()
        p, _ = reshortlisted(d, a.variant, theta, a.processes)
        frames.append(p.loc[d.base.index].assign(dataset=ds))
        log(f"{ds}: re-shortlisted in {time.time() - t0:.0f} s")
    new = pd.concat(frames)
    out = {"theta": theta.tolist(), "pooled": compare(base_all, new), **{ds: compare(base_all, new, (base_all.dataset == ds).to_numpy()) for ds in DEV}}
    f = WORK / "reshortlisted" / f"{a.variant}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1, default=float))
    x = out["pooled"]
    log(f"{a.variant} re-shortlisted: noref {fmt(x['noref'])} twins {fmt(x['twins'])} in shortlist {x['in_shortlist']} hit25 twins {x['hit25_twins']}")


def cmd_merge(a) -> None:
    rec = json.loads(RECORD.read_text())
    for f in sorted((WORK / "reshortlisted").glob("*.json")):
        x = json.loads(f.read_text())
        name = f.stem
        if np.allclose(x["theta"], rec["variants"][name]["shortlist"]["theta_relative"]["all"]):
            rec["variants"][name]["reshortlisted_relative_all_folds"] = {k: v for k, v in x.items() if k != "theta"}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_control(a) -> None:
    """b, c, f, l and an fitted together for one variant (order only, cross-fitted), as a control of the held weights."""
    data = dev_data(a.processes)
    rec = json.loads(RECORD.read_text())
    base_all = pd.concat([d.base.assign(dataset=ds) for ds, d in data.items()])
    out = {}
    for name in a.variants:
        k = data[DEV[0]].X(name).shape[1] + 4
        theta = fit([d.block(name, control=True) for d in data.values()], k, x0=[B_SHIPPED / (k - 4)] * (k - 4) + [17.767, 3.0212, -0.1639, 2.2037])
        frames = []
        cross = {}
        for f in DEV_FOLDS:
            cross[f] = fit([d.block(name, folds=[x for x in DEV_FOLDS if x != f], control=True) for d in data.values()], k, x0=theta)
        for ds, d in data.items():
            parts = []
            for f in DEV_FOLDS:
                p = d.order_only(name, cross[f], control=True)
                parts.append(p.loc[p.index.isin(d.places.d.index[d.places.d.fold == f])])
            frames.append(pd.concat(parts).loc[d.base.index].assign(dataset=ds))
        oo = pd.concat(frames)
        out[name] = {"theta_all_folds (b..., c, f, l, an)": np.round(theta, 4).tolist(), "order_only_cross_fitted": {"pooled": compare(base_all, oo),
                     **{ds: compare(base_all, oo, (base_all.dataset == ds).to_numpy()) for ds in DEV}}}
        x = out[name]["order_only_cross_fitted"]["pooled"]
        log(f"control {name}: theta {out[name]['theta_all_folds (b..., c, f, l, an)']}; noref {x['noref']['difference']} {x['noref']['interval']} "
            f"twins {x['twins']['difference']} {x['twins']['interval']}")
    rec["control_all_free"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    if rec.get("external"):
        raise SystemExit("the external check was read already: the choice stands")
    v = rec["variants"][a.variant]
    theta = v["shortlist"]["theta_relative"]["all"]
    rec["chosen"] = {"variant": a.variant, "theta": theta, "weights": "model shortlist, relative to sim67's, fitted on folds 0 to 4", "why": a.why,
                     "when": time.strftime("%Y-%m-%d %H:%M")}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen: {a.variant} {theta}")


def by_class(d: "Data", base: pd.DataFrame, new: pd.DataFrame) -> dict:
    k = d.places.d.klass.reindex(base.index)
    return {"every answer": compare(base, new), "annotated answers": compare(base, new, (k == "annotated").to_numpy()),
            "PubChem-only answers": compare(base, new, (k == "pubchem_only").to_numpy())}


def cmd_stress(a) -> None:
    """The guard before the external check: the chosen variant on GNPS timsTOF stress's never-seen molecules of folds 0
    to 4 (the sample of `subsets`), by the answer's class. Read, never fitted on."""
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    theta = np.asarray(ch["theta"], float)
    d = Data(STRESS, a.processes)
    oo = d.order_only(ch["variant"], theta)
    rs, _ = reshortlisted(d, ch["variant"], theta, a.processes)
    rec["stress_guard"] = {"variant": ch["variant"], "theta": ch["theta"], "reproduction": d.check, "molecules": len(d.base),
                           "sample": f"{STRESS_SAMPLE} PubChem-only and {STRESS_SAMPLE} annotated answers, seed {SEED}, of the never-seen molecules of folds 0 to 4",
                           "order_only": by_class(d, d.base, oo.loc[d.base.index]), "reshortlisted": by_class(d, d.base, rs.loc[d.base.index])}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for how in ("order_only", "reshortlisted"):
        for k, x in rec["stress_guard"][how].items():
            log(f"{STRESS} {how} {k}: n {x['noref']['n']} noref {x['noref']['difference']} {x['noref']['interval']} twins {x['twins']['difference']} "
                f"{x['twins']['interval']} hit25 {x['hit25_twins']} in shortlist {x['in_shortlist']}")


STRATA = ("key row: never seen, no reference spectrum left, annotated answer", "PubChem-only answers of the same stratum",
          "the whole stratum (never seen, no reference spectrum left)", "whole dataset")


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    if rec.get("external"):
        raise SystemExit("the external check was read already: the first reading counts")
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "variant": ch["variant"], "theta": ch["theta"]}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    theta = np.asarray(ch["theta"], float)
    for ds in EXTERNAL:
        d = Data(ds, a.processes)
        oo = d.order_only(ch["variant"], theta).loc[d.base.index]
        rs, _ = reshortlisted(d, ch["variant"], theta, a.processes)
        rs = rs.loc[d.base.index]
        dd = d.places.d.loc[d.base.index]
        never = ~dd.trained_on & dd.reachable & dd.no_reference_left
        strata = {"whole dataset": np.ones(len(dd), bool)}
        if ds == "casmi2022_transfer":
            strata = {STRATA[0]: (never & (dd.klass == "annotated")).to_numpy(), STRATA[1]: (never & (dd.klass == "pubchem_only")).to_numpy(),
                      STRATA[2]: never.to_numpy(), **strata}
        rec["external"][ds] = {"reproduction": d.check, "reshortlisted": {s: compare(d.base, rs, sel) for s, sel in strata.items()},
                               "order_only": {s: compare(d.base, oo, sel) for s, sel in strata.items()}}
        for s_ in strata:
            x = rec["external"][ds]["reshortlisted"][s_]
            log(f"{ds} re-shortlisted {s_}: n {x['twins']['n']} board-like {x['twins']['base']} -> {x['twins']['new']} {x['twins']['difference']} "
                f"{x['twins']['interval']} hit25 {x['hit25_twins']} in shortlist {x['in_shortlist']}")
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
    key = rec["external"]["casmi2022_transfer"]["reshortlisted"][STRATA[0]]["twins"]["difference"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key, 4), round(0.409 + 0.57 * key, 4)]}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"forecast {rec['external']['forecast']['range']}")


def fmt(x: dict) -> str:
    if not x or not x.get("n"):
        return "no molecule"
    lo, hi = x["interval"]
    return f"{x['difference']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


NAMES = {"enveda_natural_products": "Enveda natural products", "timsbench_plant_standards": "TIMS Bench plant standards",
         "public_natural_products": "Public natural products, never seen", "pooled": "the three, pooled", "casmi2022_transfer": "CASMI 2022 transfer",
         "casmi2017": "CASMI 2017", STRESS: "GNPS timsTOF stress, never seen (sample)"}


def page_tables(rec: dict) -> dict:
    """The page's tables, in Markdown, from the record (the prose around them is written by hand in the page)."""
    T = {}
    L = ["| variant | b (relative to sim67's) | order only: no reference | order only: board-like | re-shortlisted: no reference | re-shortlisted: board-like | answers in the shortlist |",
         "|---|---|---|---|---|---|---|"]
    for name, v in rec["variants"].items():
        oo = v["shortlist"]["order_only_relative"]["pooled"]
        rs = (v.get("reshortlisted_relative_all_folds") or {}).get("pooled")
        th = ", ".join(f"{x:.2f}" for x in v["shortlist"]["theta_relative"]["all"])
        ins = f"{rs['in_shortlist'][0]:.3f} -> {rs['in_shortlist'][1]:.3f}" if rs else ""
        L.append(f"| {name} | {th} | {fmt(oo['noref'])} | {fmt(oo['twins'])} | {fmt(rs['noref']) if rs else 'not run'} | {fmt(rs['twins']) if rs else 'not run'} | {ins} |")
    T["development"] = "\n".join(L)
    L = ["| variant | Enveda, board-like | TIMS Bench, board-like | Public NP never seen, no reference | Public NP never seen, board-like | b refitted itself (not relative), pooled board-like |",
         "|---|---|---|---|---|---|"]
    for name, v in rec["variants"].items():
        oo = v["shortlist"]["order_only_relative"]
        L.append(f"| {name} | {fmt(oo['enveda_natural_products']['twins'])} | {fmt(oo['timsbench_plant_standards']['twins'])} | "
                 f"{fmt(oo['public_natural_products']['noref'])} | {fmt(oo['public_natural_products']['twins'])} | {fmt(v['shortlist']['order_only_refit']['pooled']['twins'])} |")
    T["by_dataset"] = "\n".join(L)
    if rec.get("correlation"):
        L = ["| dataset | molecules | sim67 ~ sim50 | sim67 ~ final30 | sim50 ~ final30 | the same, shortlisted only (67~50, 67~30, 50~30) |", "|---|---:|---|---|---|---|"]
        for ds, x in rec["correlation"].items():
            a, b_ = x["answer's formula, every candidate"], x["answer's formula, shortlisted"]
            L.append(f"| {NAMES.get(ds, ds)} | {x['molecules']} | {a['sim67~sim50']['median']:.3f} | {a['sim67~final30']['median']:.3f} | {a['sim50~final30']['median']:.3f} | "
                     f"{b_['sim67~sim50']['median']:.3f}, {b_['sim67~final30']['median']:.3f}, {b_['sim50~final30']['median']:.3f} |")
        T["correlation"] = "\n".join(L)
    return T


def cmd_page(a) -> None:
    rec = json.loads(RECORD.read_text())
    if a.verdict or a.cost:
        rec.update({k: v for k, v in (("verdict", a.verdict), ("cost", a.cost)) if v})
        RECORD.write_text(json.dumps(rec, indent=1, default=float))
    T = page_tables(rec)
    ch = rec["chosen"]
    v = rec["variants"][ch["variant"]]
    oo = v["shortlist"]["order_only_relative"]["pooled"]
    rs = (v.get("reshortlisted_relative_all_folds") or {}).get("pooled")
    ctl = rec.get("control_all_free", {})
    L = [f"# The ranker's cosine from more than one checkpoint (17 November 2026)", "",
         f"**The result.** {rec.get('verdict', '')}", "",
         "## What was read", "",
         "The default set (`ranker-glacier-fragments-analogues`) scores every candidate with b = 24.8251 times the cosine of one contrastive "
         "checkpoint, `sim67`. Two more checkpoints of the same architecture are on the box: `sim50`, an earlier point of the same training with "
         "simulated spectra, and `final30`, the archived ranker, trained on measured spectra only "
         "([results/simulated_finetune](../simulated_finetune/README.md)). Each variant below replaces the ranker's cosine by a combination of "
         "the checkpoints' cosines (each pooled over the molecule's spectra by the stage's own arithmetic, the archive's adduct weights): one "
         "checkpoint alone; the mean of two or three; a weighted sum with one weight per checkpoint; the mean of each checkpoint's z-scores across "
         "the molecule's candidates. Every other weight of the default set is held.", "",
         "**The weight b.** Fitted by the answers' conditional log-likelihood, as `fit.py` fits (L2 1e-4), on folds 0 to 4 of the development "
         "datasets, in two models: over the default's shortlist with the other terms (prior, formula fit, GLACIER, fragment, loss, analogue) "
         "held as the offset (model \"shortlist\"), and over every candidate of the ranker set's own score with a and lambda held (model "
         "\"ranker\", `fit.py --fit ranker`'s). Fitted on sim67 these give b = "
         f"{rec['sim67_b_fitted']['shortlist']['all']:.2f} and {rec['sim67_b_fitted']['ranker']['all']:.2f}, not the shipped 24.83: the fit on these "
         "datasets would itself move the reading (the column \"b refitted itself\" below). So that only the cosine changes, each variant's weight is "
         "its fitted weight times 24.8251 over sim67's fitted the same way on the same folds (\"relative\"): sim67 then reads exactly as the "
         "default. The two models give nearly the same relative weight for the means (the mean of the three: 30.40 and "
         f"{rec['variants']['mean of the three']['ranker']['theta_relative']['all'][0]:.2f}); the tables use model \"shortlist\".", "",
         "**Two readings.** The ranker's score (prior, formula fit, b times the cosine) chooses each molecule's shortlist of 100, the only "
         "candidates that get GLACIER's, the fragment and the analogue terms. *Order only* holds the shortlist at the default's and changes the "
         "cosine in the score (cheap; each fold read with the weights fitted on the other four). *Re-shortlisted* runs the stage itself with the "
         "variant's cosine: the shortlist is chosen by it, and its new entrants get GLACIER's term (simulated where no store held them, into this "
         "checkout's cache) and the fragment and analogue terms, re-centred; it is the real pipeline's reading.", "",
         "The harness (`scripts/ranker_ensemble.py`) runs the ranking stage's own code with the cosine replaced and every candidate's terms captured. "
         "With sim67 it gives every place of the reading in the branch `pubchem-only-share` on all six datasets (0 places differ; the first 100 "
         "and their scores equal), in both readings.", "",
         "## Do the checkpoints disagree?", "",
         "Spearman's rank correlation of two checkpoints' cosines among the candidates of the answer's formula (median over molecules). "
         "sim67 and sim50 agree at about 0.9 over every candidate of the formula and about 0.8 among the shortlisted; final30 agrees with them at "
         "about 0.7 and 0.55. None is above 0.95, so an ensemble could help; final30 is the one whose errors differ.", "",
         T.get("correlation", ""), "",
         "The correlations of CASMI 2022 transfer and CASMI 2017 were read before the external check; they read the cosines only, no place.", "",
         "## The development folds", "",
         "Folds 0 to 4 of Enveda natural products (168), TIMS Bench plant standards (17) and the molecules of Public natural products the ranker "
         "never saw (844): 1,029 molecules. MRR@25 paired by molecule against the default set, with a 95 % bootstrap interval; \"no reference\" "
         "hides every reference spectrum of the molecule, \"board-like\" hides the twins.", "",
         T["development"], "", T["by_dataset"], ""]
    if ctl:
        L += ["**The control with every weight free** (b, c, f, l and an fitted together on the shortlist, order only, cross-fitted): "
              + "; ".join(f"{n}: no reference {fmt(x['order_only_cross_fitted']['pooled']['noref'])}, board-like {fmt(x['order_only_cross_fitted']['pooled']['twins'])} "
                          f"(weights {', '.join(f'{t:.2f}' for t in x['theta_all_folds (b..., c, f, l, an)'])})" for n, x in ctl.items())
              + ". Most of that gain is the refit of c, f and an on these datasets, not the ensemble; weights fitted on the development folds have "
              "misled before (the forecast's record), so the control chooses nothing.", ""]
    L += [f"**The choice**: {ch['variant']}, b = {ch['theta'][0]:.4f} (relative). Why: {ch['why']}.", ""]
    if rs:
        L += [f"Re-shortlisted (the stage run, b fitted on all five folds): no reference {fmt(rs['noref'])}, board-like {fmt(rs['twins'])}; the answer "
              f"is in the shortlist for {rs['in_shortlist'][0]:.1%} of the molecules before and {rs['in_shortlist'][1]:.1%} after; hit@25 board-like "
              f"{rs['hit25_twins'][0]:.3f} -> {rs['hit25_twins'][1]:.3f}.", ""]
    g = rec.get("stress_guard")
    if g:
        L += ["## The guard: GNPS timsTOF stress, PubChem-only answers", "",
              f"The development datasets hold one PubChem-only answer. The chosen variant was read, before the external check and choosing nothing, on "
              f"a random sample of GNPS timsTOF stress's never-seen molecules of folds 0 to 4 ({g['sample']}; the caches of the whole set were too "
              "costly in the time):", "",
              "| GNPS timsTOF stress, never seen | n | order only, no reference | order only, board-like | re-shortlisted, no reference | re-shortlisted, board-like | in the shortlist |",
              "|---|---:|---|---|---|---|---|"]
        for k in g["reshortlisted"]:
            o, r_ = g["order_only"][k], g["reshortlisted"][k]
            L.append(f"| {k} | {r_['noref']['n']} | {fmt(o['noref'])} | {fmt(o['twins'])} | {fmt(r_['noref'])} | {fmt(r_['twins'])} | "
                     f"{r_['in_shortlist'][0]:.3f} -> {r_['in_shortlist'][1]:.3f} |")
        L.append("")
    ex = rec.get("external")
    if ex and "casmi2022_transfer" in ex:
        L += ["## The external check (read once)", "",
              "The chosen variant, board-like (twins hidden), paired by molecule against the default set; re-shortlisted (the stage run) and order only.", "",
              "| CASMI 2022 transfer | n | default | variant | difference (re-shortlisted) | hit@25 | in the shortlist | difference (order only) |",
              "|---|---:|---:|---:|---|---|---|---|"]
        for s_ in STRATA:
            r_ = ex["casmi2022_transfer"]["reshortlisted"][s_]
            o = ex["casmi2022_transfer"]["order_only"][s_]
            L.append(f"| {s_} | {r_['twins']['n']} | {r_['twins']['base']:.4f} | {r_['twins']['new']:.4f} | {fmt(r_['twins'])} | "
                     f"{r_['hit25_twins'][0]:.3f} -> {r_['hit25_twins'][1]:.3f} | {r_['in_shortlist'][0]:.3f} -> {r_['in_shortlist'][1]:.3f} | {fmt(o['twins'])} |")
        if "casmi2017" in ex:
            r_ = ex["casmi2017"]["reshortlisted"]["whole dataset"]
            o = ex["casmi2017"]["order_only"]["whole dataset"]
            L.append(f"| CASMI 2017, whole dataset | {r_['twins']['n']} | {r_['twins']['base']:.4f} | {r_['twins']['new']:.4f} | {fmt(r_['twins'])} | "
                     f"{r_['hit25_twins'][0]:.3f} -> {r_['hit25_twins'][1]:.3f} | {r_['in_shortlist'][0]:.3f} -> {r_['in_shortlist'][1]:.3f} | {fmt(o['twins'])} |")
        if "forecast" in ex:
            L += ["", f"The forecast: the board has moved by 0.26 to 0.57 of the key row's gain, so {ex['forecast']['range'][0]:.3f} to "
                      f"{ex['forecast']['range'][1]:.3f} against 0.409; board differences under 0.03 are noise."]
        L.append("")
    e = rec.get("end_to_end")
    if e:
        L += ["## The new sets of weights", "",
              f"`{BASE_SET}` holds the `ranker` set's a, lambda, adduct weights and pooling, the three checkpoints (`ranker_files`, each held to its "
              "SHA-256 in `ranker_sha256s`; `ranker_sha256` is the digest of the three, `scorers.ensemble_sha256`) and the chosen b; "
              f"`{EXTENDED_SET}` extends it with the default set's GLACIER, fragment, loss and analogue weights and constants, held. "
              "`ranker_ensemble.py write-sets` writes both from the record and the shipped sets (fit.write_weights_py; no number typed); the "
              "default set and every other set are unchanged. The stage computes such a set's cosine as the mean of each checkpoint's "
              "(`scorers.checkpoint_mean`), each checkpoint read from `build/isomer_rank/ranker/`, or from one dev cache per checkpoint. "
              f"End to end on {NAMES.get(e['dataset'], e['dataset'])} (library off), the stage with `{EXTENDED_SET}` gives the same first 100 in "
              f"the same order as the harness, its scores within {e['max_score_difference']:.0e}, in {e['stage_seconds']:.0f} s (each checkpoint's "
              f"structures embedded in {', '.join(str(t['embed_structures']) for t in e['spectral_timing'])} s; {e.get('fingerprints', '')}). "
              "Test: `pipeline/tests/test_ranker_ensemble.py`.", ""]
    L += ["## Cost on Kaggle", "", rec.get("cost", "not measured"), "",
          "## Reproduce", "",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py subsets",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py caches --checkpoint sim50   # and final30 (about 70 min each on 4 CPUs)",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py base",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py correlation",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py development",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py control --variants \"mean of the three\" sim67",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py reshortlist --variant \"mean of the three\" && ... merge",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py choose --variant \"mean of the three\" --why ...",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py stress",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py external",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py write-sets",
          "    .venv/bin/python -I pipeline/results/isomer_rank/scripts/ranker_ensemble.py page", "",
          f"The runs read: `{TREE}` (view `{VIEW}`): the default set's library-off runs, formula-only's library runs (the promoted candidates), "
          "the per-molecule readings; sim67's cosine caches in the main checkout's `build/evaluation_cosines/sim67/`; the caches of sim50 and final30 "
          "and every captured run in this checkout's `build/ranker_ensemble/`. The record: [ranker_ensemble.json](ranker_ensemble.json).", ""]
    PAGE.write_text("\n".join(L))
    log(f"wrote {PAGE}")


BASE_SET = "ranker-mean-of-three"  # the new base set: the ranker set's a and lambda, b relative, three checkpoints
EXTENDED_SET = "ranker-mean-of-three-glacier-fragments-analogues"  # the default set's c, f, l and an on it


def cmd_write_sets(a) -> None:
    """The two sets of the chosen variant, written by fit.write_weights_py (the default and every other set unchanged):
    BASE_SET, the `ranker` set's a, lambda, adduct weights and pooling with the three checkpoints and the chosen b; and
    EXTENDED_SET, the default set's GLACIER, fragment, loss and analogue weights and constants, held, on BASE_SET. No
    number is typed: each is read from the record or from the shipped sets."""
    from pipeline.isomer_rank import RANKER_DIR, combiner, contrastive, weights as W
    from pipeline.isomer_rank.fit import write_weights_py
    from pipeline.isomer_rank.scorers import ensemble_sha256
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    if VARIANTS[ch["variant"]] != (("sim67", "sim50", "final30"), "mean"):
        raise SystemExit(f"the sets are written for the mean of the three checkpoints, not {ch['variant']!r}")
    r = W.COMBINER[combiner.BASE]
    files = [f"{c}.pt" for c in VARIANTS[ch["variant"]][0]]
    shas = [contrastive.sha256(RANKER_DIR / f) for f in files]
    if shas[0] != r["ranker_sha256"]:
        raise SystemExit(f"{files[0]} is not the checkpoint of the shipped {combiner.BASE!r} set")
    base = {k: r[k] for k in ("a", "lambda") if k in r}
    base.update({"b": round(float(ch["theta"][0]), 4), **{k: r[k] for k in ("q", "adduct_weights", "adduct_weights_table") if k in r},
                 "ranker_sha256": ensemble_sha256(shas), "ranker_files": files, "ranker_sha256s": shas, "ranker_combine": "mean",
                 "pooling": r.get("pooling", "weighted-mean"),
                 "provenance": {"written_by": "pipeline/results/isomer_rank/scripts/ranker_ensemble.py write-sets (from the record: no number typed)",
                                "record": "pipeline/results/isomer_rank/ranker_ensemble.json", "date": time.strftime("%Y-%m-%d"),
                                "a_lambda_adduct_weights_pooling": f"the {combiner.BASE!r} set's, held",
                                "b": "fitted on the development folds 0 to 4 (Enveda natural products, TIMS Bench plant standards, the never-seen molecules of "
                                     "Public natural products) by the answers' conditional log-likelihood over the default's shortlist, the default's other "
                                     "terms held, times 24.8251 over sim67's b fitted the same way (ranker_ensemble.md)",
                                "cosine": "the mean over the three checkpoints of each one's adduct-weighted cosine (scorers.checkpoint_mean)",
                                "chosen": ch}})
    d = W.COMBINER[W.DEFAULT]
    ext = {k: v for k, v in d.items() if k not in ("extends", "fitted_on", "provenance")}
    ext.update({"extends": BASE_SET, "fitted_on": {k: base[k] for k in combiner.FITTED_ON},
                "provenance": {"written_by": "pipeline/results/isomer_rank/scripts/ranker_ensemble.py write-sets", "date": time.strftime("%Y-%m-%d"),
                               "weights": f"c, f, l and an and their constants are {W.DEFAULT!r}'s, held (fitted on the {combiner.BASE!r} set's sim67 "
                                          "cosine, not refitted on the mean of three)", "of": W.DEFAULT, "record": "pipeline/results/isomer_rank/ranker_ensemble.json"}})
    write_weights_py({BASE_SET: base, EXTENDED_SET: ext})
    log(f"wrote {W.set_file(BASE_SET)} and {W.set_file(EXTENDED_SET)}; the default stays {W.read_stage()['default']}")


# ------------------------------------------------------------------------------------------------------ commands

def cmd_base(a) -> None:
    for ds in a.datasets:
        t0 = time.time()
        d = Data(ds, a.processes)
        b = d.base
        log(f"{ds}: {len(b)} molecules, reproduction {d.check}; MRR@25 nolib {b.rr_nolib.mean():.4f} twins {b.rr_twins.mean():.4f} "
            f"noref {b.rr_noref.mean():.4f} ({time.time() - t0:.0f} s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subsets")
    s.add_argument("--datasets", nargs="+", default=list(ALL), choices=ALL)
    s = sub.add_parser("caches")
    s.add_argument("--checkpoint", required=True, choices=CHECKPOINTS)
    s.add_argument("--datasets", nargs="+", default=list(ALL), choices=ALL)
    s.add_argument("--threads", type=int, default=2)
    s.add_argument("--processes", type=int, default=2)
    s = sub.add_parser("base")
    s.add_argument("--datasets", nargs="+", default=list(ALL), choices=ALL)
    s.add_argument("--processes", type=int, default=3)
    s = sub.add_parser("correlation")
    s.add_argument("--datasets", nargs="+", default=list(DEV + EXTERNAL), choices=ALL)
    s.add_argument("--processes", type=int, default=3)
    s = sub.add_parser("development")
    s.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    s.add_argument("--reshortlist", action="store_true", help="also the stage run with each variant's shortlist (slow)")
    s.add_argument("--processes", type=int, default=3)
    s = sub.add_parser("control")
    s.add_argument("--variants", nargs="+", required=True, choices=list(VARIANTS))
    s.add_argument("--processes", type=int, default=3)
    s = sub.add_parser("reshortlist")
    s.add_argument("--variant", required=True, choices=list(VARIANTS))
    s.add_argument("--processes", type=int, default=3)
    sub.add_parser("merge")
    sub.add_parser("write-sets")
    s = sub.add_parser("page")
    s.add_argument("--verdict", default=None)
    s.add_argument("--cost", default=None)
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True, choices=list(VARIANTS))
    s.add_argument("--why", required=True)
    for c in ("stress", "external"):
        s = sub.add_parser(c)
        s.add_argument("--processes", type=int, default=3)
    a = ap.parse_args()
    {"write-sets": cmd_write_sets, "page": cmd_page, "reshortlist": cmd_reshortlist, "merge": cmd_merge, "choose": cmd_choose, "stress": cmd_stress, "external": cmd_external, "subsets": cmd_subsets, "caches": cmd_caches, "base": cmd_base, "correlation": cmd_correlation, "development": cmd_development,
     "control": cmd_control}[a.cmd](a)


if __name__ == "__main__":
    main()
