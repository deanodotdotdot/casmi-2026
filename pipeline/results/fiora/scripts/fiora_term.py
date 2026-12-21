"""FIORA's simulated spectra as a second forward model beside GLACIER's, read from the default set's runs (17 November 2026).

The default set (ranker-glacier-fragments-analogues) adds c times GLACIER's cosine: the mean over a molecule's
comparable query spectra of the matched-peak cosine with GLACIER's [M+H]+ simulation (35 eV) of each candidate, a
negative spectrum compared with that simulation moved by -2 protons (pipeline/isomer_rank/simulated.py). FIORA OS
v1.0.0 simulates [M+H]+ and [M-H]- with the collision energy as an input. This harness reads FIORA's simulations from a
store made beforehand (scripts/fiora_store.py, in FIORA's environment) and compares each with the query spectra by the
same cosine (simulated.comparable and simulated.cosine, imported): the [M+H]+ family against FIORA's [M+H]+ simulation,
the negative family against FIORA's [M-H]- simulation, each below the same cut.

FIORA's energy input is the normalised collision energy its training library records (energy_scale.json: the NCE fits
FIORA's training spectra slightly better than the eV); a spectrum's stated energy is turned into it as
fiora_check.py did, NCE = eV x 500 / precursor m/z, rounded to 5, kept within 10 to 80, each step of a stepped energy
simulated and the steps merged (fiora_check.summed). The energy policy, fixed before any reading: the spectrum's own
energy where it states one, else the sum of FIORA's simulations at 20, 35 and 60 (policy "own"); the sum everywhere
(policy "sum") is read beside it on the development folds.

Every candidate of the default set's library-off run (ranked.parquet: the isomer stage gives each molecule at most 100
candidates, so the run holds all of them and GLACIER's shortlist is all of them) gets per-spectrum cosines with GLACIER
and FIORA. The variants change only GLACIER's term (the other terms of the score are held):

  base   c * mean_s glacier(s)                                       (the default set; reproduced to the place)
  a      c * mean_s glacier(s) + w * mean_s fiora(s)                  a separate FIORA term
  b      c * mean_s (glacier(s) + fiora(s)) / 2                      averaged into one term
  c      c * mean_s [glacier(s) if positive else 0] + w * mean_s [fiora(s) if negative else 0]
                                                                     FIORA replaces the shifted GLACIER for negative spectra
  d      c * mean_s [(glacier(s) + fiora(s)) / 2 if positive else 0] + w * mean_s [fiora(s) if negative else 0]

FIORA simulates each molecule's first TOP_FIORA candidates (by the default set's score); a candidate past them keeps
GLACIER's cosine in FIORA's place, and the fit reads only the candidates FIORA simulated. A candidate outside GLACIER's
shortlist has no term, as in the default set. The weights are fitted by the conditional log-likelihood of the answer
within its formula among the candidates FIORA simulated, as pipeline/isomer_rank/fit.py fits (a softmax over them, the
offset the rest of the score), with an L2 of 1e-4: (c, w), or c alone for b, the rest held; or w alone with c held at
the default's 17.767; the controls free a multiplier of the fragment term (f and l together) and an too. Fitted on the
development molecules that neither the ranker, GLACIER nor FIORA saw, cross-fitted by fold (fit on four folds, read
the fifth).

  .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py tasks
  PY312 -I pipeline/results/fiora/scripts/fiora_store.py --tasks build/fiora_term/tasks.parquet --store build/fiora_term/store
  .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py cosines
  .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py development
  .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py guard
  .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py external
  .venv/bin/python -I pipeline/results/fiora/scripts/fiora_term.py weight-set

The follow-up on the molecules with both modes (FIORA_TERM_COS names the cosines' directory under build/fiora_term:
cosines, FIORA on the first 40; cosines100, and on the negative spectra of the first 100 shortlisted):
bymode (the diagnosis and the two-term variants e and f beside c), bymode-choose (the rule of rec["by_mode_rule"]) and
external2 (the second reading of the external check, by mode, with the estimate at the hidden test's mode mix).

The page: pipeline/results/fiora/fiora_term.md; the record: fiora_term.json.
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
import pyarrow.parquet as pq  # noqa: E402

TREE = Path(os.environ.get("FIORA_TERM_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
SPECTRA = Path("/home/dean/mass-spec/build/evaluation_runs")  # the views' spectra, as the runs' records name them
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
STRESS = "gnps_timstof_stress"
EXTERNAL = ("casmi2022_transfer", "casmi2017")
WORK = ROOT / "build" / "fiora_term"
TASKS = WORK / "tasks.parquet"
STORE = WORK / "store"
COS = WORK / os.environ.get("FIORA_TERM_COS", "cosines")  # cosines100: FIORA's negative-mode cosines of the first 100 shortlisted
RESULTS = ROOT / "pipeline" / "results" / "fiora"
RECORD = RESULTS / "fiora_term.json"
COMBINED = Path("/home/dean/mass-spec/build/clean/combined.parquet")
C_DEFAULT = 17.767
FIXED = (20.0, 35.0, 60.0)
ROUND_NCE, NCE_RANGE = 5.0, (10.0, 80.0)
FIORA_ADDUCT = {"H": "[M+H]+", "N": "[M-H]-"}
PUBNP_SAMPLE, STRESS_SAMPLE, SEED = 222, 150, 0
TOP_FIORA = 40  # FIORA simulates each molecule's first 40 candidates by the default set's score (the time of the day's run)


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


# ------------------------------------------------------------------------------------------------- the molecules

def msnlib_keys() -> set:
    import pyarrow.compute as pc
    import pyarrow.dataset as pds
    t = pds.dataset(COMBINED).to_table(columns=["molecule_key"], filter=pc.field("ingest_lib") == "pluskal_ms2")
    return set(t["molecule_key"].to_pylist())


def molecules(ds: str, msn: set | None = None) -> pd.DataFrame:
    from pipeline.evaluation import catalog
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["glacier_seen"] = d.in_massspecgym_any_split.fillna(False).astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    msn = msnlib_keys() if msn is None else msn
    keys = catalog.answers(ds).groupby("case_id").metric_key.agg(set)
    d["fiora_seen"] = [bool(keys.get(m, set()) & msn) for m in d.index]
    d["never_seen"] = ~d.trained_on & ~d.glacier_seen & ~d.fiora_seen
    return d


def selection(ds: str, d: pd.DataFrame) -> pd.Index:
    """The molecules read: every molecule of the small datasets and the external check; Public natural products' and
    GNPS timsTOF stress's molecules of folds 0 to 4 that the ranker never saw, sampled (seed 0)."""
    dev = d.fold.isin(["0", "1", "2", "3", "4"])
    if ds in ("enveda_natural_products", "timsbench_plant_standards"):
        return d.index[dev]
    if ds == "public_natural_products":
        pool = d[dev & ~d.trained_on]
        a = pool[pool.never_seen]  # every molecule no model saw, and a sample of the others
        b = pool[~pool.never_seen]
        b = b.sample(n=min(len(b), max(0, PUBNP_SAMPLE - len(a))), random_state=SEED) if len(a) < PUBNP_SAMPLE else b.iloc[:0]
        return a.index.append(b.index).sort_values()
    if ds == STRESS:
        pool = d[dev & ~d.trained_on]
        parts = [pool[pool.klass == k].sample(n=min(STRESS_SAMPLE, int((pool.klass == k).sum())), random_state=SEED) for k in ("pubchem_only", "annotated")]
        return parts[0].index.append(parts[1].index).sort_values()
    return d.index


def ranked(ds: str) -> pd.DataFrame:
    run = TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib"
    rec = json.loads((run / "record.json").read_text())
    c = rec["config"]
    assert c["weights_set"] == "ranker-glacier-fragments-analogues" and not c.get("annotated_first", False), run
    assert rec["input"].get("reference") is None, f"{run}: not library off"
    r = pq.read_table(run / "ranked.parquet").to_pandas()
    assert not r.promoted.any()
    return r.sort_values(["molecule_id", "rank"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------------------------------- the spectra

def energy_steps(ev, precursor_mz) -> tuple:
    """A spectrum's stated energy on FIORA's scale, one value per step (empty when none is stated)."""
    if ev is None or precursor_mz is None or not np.isfinite(precursor_mz) or precursor_mz <= 0:
        return ()
    out = []
    for v in np.atleast_1d(np.asarray(ev, dtype=object)):
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f) and f > 0:
            n = ROUND_NCE * np.floor(f * 500.0 / float(precursor_mz) / ROUND_NCE + 0.5)
            out.append(float(min(max(n, NCE_RANGE[0]), NCE_RANGE[1])))
    return tuple(sorted(set(out)))


def query(ds: str, mols) -> dict:
    """{molecule: [(family, cut, mz, w, own steps), ...]} for the comparable spectra, as simulated.query_spectra reads them."""
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import simulated as S
    t = pq.read_table(SPECTRA / ds / VIEW / "spectra" / "spectra.parquet",
                      columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]).to_pandas()
    t = t[t.molecule_id.isin(set(mols))]
    out: dict = {}
    for m, a, p, mz, it, ev in zip(t.molecule_id, t.adduct, t.precursor_mz, t.ms2_mzs, t.ms2_normalized_intensities, t.collision_energy_ev):
        a = norm_adduct(a)
        if a not in S.FAMILY:
            continue
        c = S.comparable(mz, it, p, a)
        if c is None:
            continue
        out.setdefault(m, []).append((S.FAMILY[a], c[0], c[1], c[2], energy_steps(ev, p)))
    return out


# ----------------------------------------------------------------------------------------------------- the tasks

def cmd_tasks(a) -> None:
    """The simulations: each molecule's first TOP_FIORA candidates in the modes its spectra need; with --top-negative N,
    the [M-H]- simulations of the first N shortlisted candidates of the molecules with a negative spectrum (written to
    --out)."""
    WORK.mkdir(parents=True, exist_ok=True)
    msn = msnlib_keys()
    rows, summary = [], {}
    neg_only = a.top_negative is not None
    for ds in (DEV + EXTERNAL if neg_only else DEV + (STRESS,) + EXTERNAL):
        d = molecules(ds, msn)
        sel = selection(ds, d)
        r = ranked(ds)
        r = r[r.molecule_id.isin(set(sel)) & (r["rank"] <= (a.top_negative if neg_only else TOP_FIORA))]
        if neg_only:
            r = r[r.simulated.notna()]  # GLACIER's shortlist: the rows the term scores
        q = query(ds, sel)
        n0 = len(rows)
        for m, g in r.groupby("molecule_id", sort=True):
            sp = q.get(m, [])
            conds = set()
            for s in sp:
                if neg_only and s[0] != "N":
                    continue
                ad = FIORA_ADDUCT[s[0]]
                conds |= {(ad, e) for e in (s[4] or FIXED)}
            for smi in g.smiles:
                rows += [(smi, ad, e, ds) for ad, e in conds]
        summary[ds] = {"molecules": len(sel), "never_seen": int(d.loc[sel, "never_seen"].sum()), "fiora_seen": int(d.loc[sel, "fiora_seen"].sum()),
                       "simulations": len(rows) - n0}
        log(f"{ds}: {summary[ds]}")
    t = pd.DataFrame(rows, columns=["smiles", "adduct", "energy", "dataset"]).drop_duplicates(["smiles", "adduct", "energy"])
    out = Path(a.out) if a.out else TASKS
    t.to_parquet(out, index=False)
    log(f"{len(t):,} simulations of {t.smiles.nunique():,} structures -> {out}")
    (WORK / ("tasks_negative_summary.json" if neg_only else "tasks_summary.json")).write_text(json.dumps(summary, indent=1))


# --------------------------------------------------------------------------------------------------- the cosines

def fiora_store(smiles: set | None = None) -> dict:
    """{(smiles, adduct, energy): (mz, intensity) or None (FIORA raised)} from the store's shards."""
    out = {}
    for p in sorted(STORE.glob("part-*.parquet")):
        t = pd.read_parquet(p)
        if smiles is not None:
            t = t[t.smiles.isin(smiles)]
        for s, a, e, mz, it, err in zip(t.smiles, t.adduct, t.energy, t.mz, t.intensity, t.error):
            out[(s, a, float(e))] = None if err else (np.asarray(mz, np.float64), np.asarray(it, np.float64))
    return out


def summed(sims: list):
    """fiora_check.summed: simulations at several energies, each scaled to its base peak, added per 0.01 Da bin."""
    sims = [s for s in sims if s is not None and len(s[0])]
    if not sims:
        return np.zeros(0), np.zeros(0)
    if len(sims) == 1:
        return sims[0]
    mz = np.concatenate([s[0] for s in sims])
    it = np.concatenate([s[1] / s[1].max() for s in sims])
    b = np.floor(mz * (149999 / 1500.0)).astype(np.int64)
    o = np.lexsort((-it, b))
    b, mz, it = b[o], mz[o], it[o]
    first = np.r_[True, b[1:] != b[:-1]]
    return mz[first], np.add.reduceat(it, np.flatnonzero(first))


COLS = ("g", "f_own", "f_sum", "f20", "f35", "f60")


def cmd_cosines(a) -> None:
    from pipeline.isomer_rank import simulated as S
    COS.mkdir(parents=True, exist_ok=True)
    msn = msnlib_keys()
    for ds in a.datasets:
        out = COS / f"{ds}.parquet"
        if out.exists() and not a.again:
            log(f"{ds}: {out} exists")
            continue
        t0 = time.time()
        d = molecules(ds, msn)
        sel = selection(ds, d)
        r = ranked(ds)
        r = r[r.molecule_id.isin(set(sel))].reset_index(drop=True)
        q = query(ds, sel)
        smiles = set(r.smiles)
        fs = fiora_store(smiles)
        rec = json.loads((TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib" / "record.json").read_text())
        sims = rec["input"]["simulations"]
        sha = rec["counts"]["simulated"]["glacier_sha256"] if "simulated" in rec.get("counts", {}) else None
        sha = sha or json.loads((ROOT / "pipeline" / "isomer_rank" / "weight_sets" / "ranker-glacier-fragments-analogues.json").read_text())["glacier_sha256"]
        # the cache first, as the stage reads it (simulated.py: the cache is read before the stores)
        gl = S.store_lookup(([Path(sims["cache"])] if sims.get("cache") else []) + [Path(p) for p in sims["stores"]], smiles, glacier_sha256=sha)
        rows = []
        for i, (m, smi, rank) in enumerate(zip(r.molecule_id, r.smiles, r["rank"])):
            gsim = gl.get(smi)
            for k, (fam, cut, mz, w, steps) in enumerate(q.get(m, [])):
                ad = FIORA_ADDUCT[fam]
                if gsim is None:
                    g = np.nan
                else:
                    g = S.cosine(cut, mz, w, gsim[0] + (-2 * S.PROTON if fam == "N" else 0.0), gsim[1])
                if rank > TOP_FIORA and not (fam == "N" and rank <= a.top_negative):  # FIORA simulates the first TOP_FIORA candidates only
                    # (with --top-negative N, the first N of the shortlist on the negative spectra)
                    rows.append((i, m, k, fam, len(steps) > 0, g, *([np.nan] * 5)))
                    continue
                fx = {e: fs.get((smi, ad, e), "missing") for e in FIXED}
                vals = []
                for e in FIXED:
                    x = fx[e]
                    vals.append(np.nan if isinstance(x, str) else (0.0 if x is None else S.cosine(cut, mz, w, x[0], x[1])))
                fixed_parts = [x for x in fx.values() if not isinstance(x, str)]
                fsum = S.cosine(cut, mz, w, *summed(fixed_parts)) if len(fixed_parts) == 3 else np.nan
                if steps:
                    parts = [fs.get((smi, ad, e), "missing") for e in steps]
                    own = np.nan if any(isinstance(x, str) for x in parts) else S.cosine(cut, mz, w, *summed(parts))
                else:
                    own = fsum
                rows.append((i, m, k, fam, len(steps) > 0, g, own, fsum, *vals))
        c = pd.DataFrame(rows, columns=["row", "molecule_id", "spectrum", "family", "stated_energy", *COLS])
        rk = r["rank"].to_numpy()[c.row.to_numpy()]
        top = (rk <= TOP_FIORA) | ((c.family == "N").to_numpy() & (rk <= a.top_negative) & r.simulated.notna().to_numpy()[c.row.to_numpy()])
        missing = int((top & c.f_own.isna().to_numpy()).sum())
        if missing and not a.partial:
            raise SystemExit(f"{ds}: {missing:,} candidate-spectrum pairs of the first {TOP_FIORA} candidates without FIORA's simulation yet")
        c.to_parquet(out, index=False)
        r.to_parquet(COS / f"{ds}_ranked.parquet", index=False)
        log(f"{ds}: {r.molecule_id.nunique()} molecules, {len(r):,} candidates, {len(c):,} candidate-spectrum pairs, "
            f"{missing:,} pairs of the first {TOP_FIORA} without FIORA's cosine, {c.f_own.isna().sum():,} pairs without it in all ({time.time() - t0:.0f} s)")


# ---------------------------------------------------------------------------------------------- the molecules' data

CUT = 25
CONDS = ("nolib", "twins", "noref")


def promoted(ds: str, cond: str) -> dict:
    r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_formula_only_{cond}" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    r = r[r.promoted].sort_values(["molecule_id", "rank"])
    return {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}


class Molecule:
    """One molecule's candidates (the default set's library-off run) with every term and the per-spectrum cosines."""

    def __init__(self, mid, g: pd.DataFrame, c: pd.DataFrame, acc: set, prom: dict):
        self.id = mid
        g = g.sort_values("rank", kind="stable")
        self.score = g.score.to_numpy(np.float64)
        self.sim = g.simulated.fillna(0.0).to_numpy(np.float64)
        self.frag = g.fragment.fillna(0.0).to_numpy(np.float64)
        self.ana = g.analogue.fillna(0.0).to_numpy(np.float64)
        self.spectral = g.spectral.fillna(0.0).to_numpy(np.float64)
        self.fk = g.formula_key.to_numpy()
        self.n = len(g)
        keys = g.key.to_numpy(object)
        self.acc = np.array([k in acc for k in keys], bool)
        self.prom = {}
        for cnd in ("twins", "noref"):
            first = prom[cnd].get(mid, [])
            pa_ = next((i + 1 for i, k in enumerate(first) if k in acc), None)
            self.prom[cnd] = (len(first), pa_, np.array([k in set(first) for k in keys], bool))
        # per-spectrum cosines: arrays (candidates x spectra) in the run's order
        pos = {row: j for j, row in enumerate(g.row)}
        ns = int(c.spectrum.max()) + 1 if len(c) else 0
        self.fam = np.array(["?"] * ns, object)
        self.cos = {k: np.zeros((self.n, ns)) for k in COLS}
        self.has_f = np.zeros(self.n, bool)
        for row, sp, fam, *vals in zip(c.row, c.spectrum, c.family, *(c[k] for k in COLS)):
            self.fam[sp] = fam
            gv = vals[0] if np.isfinite(vals[0]) else 0.0
            self.cos["g"][pos[row], sp] = gv
            if np.isfinite(vals[1]):
                self.has_f[pos[row]] = True
            for k, v in zip(COLS[1:], vals[1:]):
                # a candidate past the first TOP_FIORA (or a simulation missing): FIORA's cosine taken as GLACIER's
                self.cos[k][pos[row], sp] = gv if not np.isfinite(v) else v
        # a candidate outside GLACIER's shortlist (the first 100 by the ranker's score; the run keeps the best 100 by the
        # full score, so a few kept rows are outside it) has no term in the default set, and none in any variant
        self.short = g.simulated.notna().to_numpy()
        for k in COLS:
            self.cos[k][~self.short] = 0.0
        self.has_f &= self.short
        self.ns = ns
        self.pos = self.fam == "H"
        self.neg = self.fam == "N"
        self.mode = "none" if ns == 0 else ("both" if self.pos.any() and self.neg.any() else ("positive" if self.pos.any() else "negative"))
        # the answer's formula: the candidates of an accepted answer's formula
        self.same = np.isin(self.fk, self.fk[self.acc]) if self.acc.any() else np.zeros(self.n, bool)

    def mean(self, k: str, which=None) -> np.ndarray:
        if self.ns == 0:
            return np.zeros(self.n)
        sel = np.ones(self.ns, bool) if which is None else which
        return self.cos[k][:, sel].mean(1) if sel.any() else np.zeros(self.n)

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
        self.id, self.n, self.ns, self.mode = mid, 0, 0, "none"

    def places(self, new) -> dict:
        return {c: np.nan for c in CONDS}


def load(ds: str, msn: set) -> tuple[pd.DataFrame, list]:
    from pipeline.evaluation import catalog
    d = molecules(ds, msn)
    sel = selection(ds, d)
    d = d.loc[sel]
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    prom = {c: promoted(ds, c) for c in ("twins", "noref")}
    r = pd.read_parquet(COS / f"{ds}_ranked.parquet")
    r["row"] = np.arange(len(r))
    c = pd.read_parquet(COS / f"{ds}.parquet")
    cg = dict(tuple(c.groupby("molecule_id", sort=False)))
    mols = []
    empty_c = c.iloc[:0]
    for m, g in r.groupby("molecule_id", sort=True):
        mols.append(Molecule(m, g, cg.get(m, empty_c), acc.get(m, set()), prom))
    have = set(r.molecule_id)
    for m in d.index:
        if m not in have:
            mols.append(Empty(m))
    return d, mols


def check_reproduction(d: pd.DataFrame, mols: list) -> dict:
    diff, term_err = 0, 0.0
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        g = C_DEFAULT * m.mean("g")
        term_err = max(term_err, float(np.max(np.abs(g - m.sim))) if m.n else 0.0)
        pl = m.places(m.score - m.sim + g)
        for cnd in CONDS:
            ref = d.at[m.id, f"place_{BASE}_{cnd}"]
            mine = pl[cnd]
            if not ((np.isnan(mine) and (pd.isna(ref) or ref > 100)) or mine == ref):
                diff += 1
    return {"molecules": len(mols), "places_that_differ": diff, "largest_glacier_term_difference": round(term_err, 6)}


# ---------------------------------------------------------------------------------------------------- the variants

VARIANTS = ("a: separate FIORA term", "b: FIORA averaged with GLACIER", "c: FIORA for negative spectra", "d: c plus FIORA averaged in for positive")
NFEAT = {"a": 2, "b": 1, "c": 2, "d": 2, "e": 2, "f": 2}
BY_MODE = ("e: two terms by mode, c held at 17.767", "f: two terms by mode, c free")


def features(m: Molecule, variant: str, fk: str = "f_own") -> np.ndarray:
    """The variant's features (candidates x k); the score is offset + theta . features. Every mean is over all the
    molecule's comparable spectra (as GLACIER's term), a spectrum of the other family counting 0 in a column:
      a  [mean G, mean F]                       (c, w)
      b  [mean (G + F) / 2]                     (c)
      c  [mean G on positive, mean F on negative]  (c, w): the default's term is c * (both columns' G)
      d  [mean (G + F) / 2 on positive, mean F on negative]  (c, w)"""
    v = variant[0]
    if m.ns == 0:
        return np.zeros((m.n, NFEAT[v]))
    G, F = m.cos["g"], m.cos[fk]
    P, N = m.pos[None, :], m.neg[None, :]
    if v == "a":
        return np.c_[G.mean(1), F.mean(1)]
    if v == "b":
        return ((G + F) / 2).mean(1)[:, None]
    if v == "c":
        return np.c_[np.where(P, G, 0.0).mean(1), np.where(N, F, 0.0).mean(1)]
    if v == "d":
        return np.c_[np.where(P, (G + F) / 2, 0.0).mean(1), np.where(N, F, 0.0).mean(1)]
    if v in "ef":  # each mode's mean over its own spectra; a mode the molecule lacks adds nothing
        gp = G[:, m.pos].mean(1) if m.pos.any() else np.zeros(m.n)
        fn = F[:, m.neg].mean(1) if m.neg.any() else np.zeros(m.n)
        return np.c_[gp, fn]
    raise ValueError(variant)


def design(mols: list, variant: str, control: bool, fk: str):
    """Per molecule (offset over the answer's formula, features, answer mask) for the fit."""
    out = []
    for m in mols:
        if not isinstance(m, Molecule):
            continue
        s = m.same & m.has_f  # the answer's formula among the candidates FIORA simulated
        if not (m.acc & s).any() or s.sum() < 2:
            continue
        X = features(m, variant, fk)
        off = m.score - m.sim
        if control:
            X = np.c_[X, m.frag, m.ana]
            off = off - m.frag - m.ana
        out.append((off[s], X[s], m.acc[s]))
    return out


def fit(sets: list, k: int, hold_c: bool = False) -> np.ndarray:
    """The conditional log-likelihood fit; with hold_c, c (the first weight) stays at C_DEFAULT."""
    from scipy.optimize import minimize
    L2 = 1e-4
    if hold_c:
        free = _fit([(off + C_DEFAULT * X[:, 0], X[:, 1:], acc) for off, X, acc in sets], k - 1, L2, minimize, False)
        return np.r_[C_DEFAULT, free]
    return _fit(sets, k, L2, minimize, True)


def _fit(sets, k, L2, minimize, start_c):
    def f(th):
        ll, gr = 0.0, np.zeros(k)
        for off, X, acc in sets:
            z = off + X @ th
            zm = z.max()
            p = np.exp(z - zm)
            Z = p.sum()
            pa = p[acc].sum()
            ll += np.log(pa) - np.log(Z)
            gr += (p[acc] @ X[acc]) / pa - (p @ X) / Z
        n = max(len(sets), 1)
        return -ll / n + L2 * th @ th, -gr / n + 2 * L2 * th

    x0 = np.zeros(k)
    return minimize(f, x0, jac=True, method="L-BFGS-B").x


def new_score(m: Molecule, variant: str, th: np.ndarray, control: bool, fk: str) -> np.ndarray:
    if not isinstance(m, Molecule):
        return np.zeros(0)
    X = features(m, variant, fk)
    off = m.score - m.sim
    if control:
        X = np.c_[X, m.frag, m.ana]
        off = off - m.frag - m.ana
    return off + X @ th


def rr(place: float) -> float:
    return 0.0 if not (place <= CUT) else 1.0 / place


def reading(d: pd.DataFrame, mols: list, scores: dict) -> pd.DataFrame:
    """One row per molecule: the reciprocal ranks under each condition for the base and each scored variant."""
    rows = []
    for m in mols:
        reach = bool(d.at[m.id, "reachable"])
        base = m.places(m.score) if isinstance(m, Molecule) else {c: np.nan for c in CONDS}
        row = {"molecule_id": m.id, "mode": m.mode, **{f"base_{c}": (rr(base[c]) if (reach or c == "nolib") else 0.0) for c in CONDS},
               "base_place": base["nolib"]}
        for lab, s in scores.items():
            pl = m.places(s[m.id]) if isinstance(m, Molecule) else {c: np.nan for c in CONDS}
            for c in CONDS:
                row[f"{lab}_{c}"] = rr(pl[c]) if (reach or c == "nolib") else 0.0
            row[f"{lab}_place"] = pl["nolib"]
        rows.append(row)
    t = pd.DataFrame(rows).set_index("molecule_id")
    for k in ("dataset", "fold", "klass", "trained_on", "glacier_seen", "fiora_seen", "never_seen", "reachable", "no_reference_left"):
        t[k] = d[k].reindex(t.index).to_numpy()
    return t


def paired(base: np.ndarray, new: np.ndarray) -> dict:
    from pipeline.results.isomer_rank.scripts.evaluation_refit import paired as p
    return p(np.asarray(base, float), np.asarray(new, float))


# ---------------------------------------------------------------------------------------------------- development

def alone(mols: list) -> dict:
    """Each forward model alone inside the answer's formula: the answer's median place and the share first, by mode,
    and the rank correlations among same-formula candidates."""
    from scipy.stats import spearmanr
    out = {}
    for mode in ("positive", "negative", "both", "all"):
        sub = [m for m in mols if isinstance(m, Molecule) and (m.acc & m.has_f).any() and (m.same & m.has_f).sum() >= 2 and (mode == "all" or m.mode == mode)]
        res = {"molecules": len(sub)}
        for lab, fn in (("glacier (as the default: negative shifted)", lambda m: m.mean("g")),
                        ("glacier, positive spectra only", lambda m: m.mean("g", m.pos)),
                        ("glacier, negative spectra only (shifted)", lambda m: m.mean("g", m.neg)),
                        ("fiora own energy", lambda m: m.mean("f_own")),
                        ("fiora sum of 20, 35, 60", lambda m: m.mean("f_sum")),
                        ("fiora 20", lambda m: m.mean("f20")),
                        ("fiora, positive spectra only", lambda m: m.mean("f_own", m.pos)),
                        ("fiora, negative spectra only", lambda m: m.mean("f_own", m.neg)),
                        ("variant c's cosine (c = w)", lambda m: features(m, "c").sum(1)),
                        ("variant b's cosine", lambda m: features(m, "b")[:, 0]),
                        ("the ranker's cosine (spectral term)", lambda m: m.spectral)):
            places, first = [], []
            for m in sub:
                s_ = m.same & m.has_f
                v = fn(m)[s_]
                a = m.acc[s_]
                if lab.endswith("positive spectra only") and not m.pos.any() or lab.endswith("negative spectra only") and not m.neg.any() \
                        or lab.endswith("(shifted)") and not m.neg.any():
                    continue
                best = v[a].max()
                pl = 1 + int((v > best).sum()) + 0.5 * int(((v == best) & ~a).sum())
                places.append(pl)
                first.append(pl == 1)
            res[lab] = {"n": len(places), "median_place": float(np.median(places)) if places else None,
                        "share_first": round(float(np.mean(first)), 4) if first else None}
        rho = {"fiora_vs_glacier": [], "fiora_vs_ranker": [], "glacier_vs_ranker": []}
        for m in sub:
            s = m.same & m.has_f
            f, g, rk = m.mean("f_own")[s], m.mean("g")[s], m.spectral[s]
            for k, (x, y) in {"fiora_vs_glacier": (f, g), "fiora_vs_ranker": (f, rk), "glacier_vs_ranker": (g, rk)}.items():
                if np.ptp(x) > 0 and np.ptp(y) > 0:
                    rho[k].append(spearmanr(x, y).statistic)
        res["median_spearman_within_formula"] = {k: round(float(np.median(v)), 3) if v else None for k, v in rho.items()}
        out[mode] = res
    return out


def dev_data(msn: set) -> dict:
    data = {}
    for ds in DEV:
        d, mols = load(ds, msn)
        chk = check_reproduction(d, mols)
        log(f"{ds}: {len(mols)} molecules, reproduction {chk}")
        data[ds] = (d, mols, chk)
    return data


def strata(t: pd.DataFrame) -> dict:
    out = {"every": np.ones(len(t), bool), "never seen (ranker, GLACIER, FIORA)": t.never_seen.to_numpy(bool),
           "FIORA saw": t.fiora_seen.to_numpy(bool), "FIORA did not see": ~t.fiora_seen.to_numpy(bool)}
    for mode in ("positive", "negative", "both"):
        out[f"mode {mode}"] = (t["mode"] == mode).to_numpy()
        out[f"mode {mode}, FIORA did not see"] = ((t["mode"] == mode) & ~t.fiora_seen).to_numpy()
    return out


def compare(t: pd.DataFrame, lab: str, groups: dict) -> dict:
    out = {}
    for g, gsel in groups.items():
        out[g] = {}
        for s, ssel in strata(t).items():
            sel = gsel & ssel
            if not sel.any():
                continue
            out[g][s] = {c: paired(t[f"base_{c}"].to_numpy()[sel], t[f"{lab}_{c}"].to_numpy()[sel]) for c in ("noref", "twins")}
    return out


def mode_mix(cmp: dict, cond: str = "twins") -> float | None:
    """The gain at the hidden test's mode mix (69 % positive only, 24 % both, 7 % negative only)."""
    try:
        return round(0.69 * cmp["mode positive"][cond]["difference"] + 0.24 * cmp["mode both"][cond]["difference"]
                     + 0.07 * cmp["mode negative"][cond]["difference"], 4)
    except KeyError:
        return None


def cmd_development(a) -> None:
    msn = msnlib_keys()
    data = dev_data(msn)
    mols_all = [m for _, (d, mols, _) in data.items() for m in mols]
    dall = pd.concat([d for d, _, _ in data.values()])
    rec = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    rec.update({"tree": str(TREE), "view": VIEW, "reproduction": {ds: x[2] for ds, x in data.items()},
                "molecules": {ds: {"read": len(x[1]), "never_seen": int(x[0].never_seen.sum()), "fiora_seen": int(x[0].fiora_seen.sum()),
                                   "modes": pd.Series([m.mode for m in x[1]]).value_counts().to_dict()} for ds, x in data.items()}})
    rec["alone"] = {"every development molecule": alone(mols_all),
                    "FIORA did not see": alone([m for m in mols_all if not dall.at[m.id, "fiora_seen"]]),
                    "never seen": alone([m for m in mols_all if dall.at[m.id, "never_seen"]])}
    log("alone: " + json.dumps(rec["alone"]["never seen"]["all"]))
    folds = ["0", "1", "2", "3", "4"]
    fitset = {f: [m for m in mols_all if dall.at[m.id, "never_seen"] and dall.at[m.id, "fold"] == f] for f in folds}
    rec["fit_molecules"] = {f: len(v) for f, v in fitset.items()}
    rec["variants"] = {}
    tabs = {}
    runs = [(v, False, False) for v in VARIANTS] + [(VARIANTS[0], False, True), (VARIANTS[2], False, True), (VARIANTS[3], False, True),
                                                     (VARIANTS[0], True, False), (VARIANTS[2], True, False)]
    fk = "f_own"
    for variant, control, hold in runs:
        lab = label(variant, control, hold)
        k = NFEAT[variant[0]] + (2 if control else 0)
        full = fit(design([m for f in folds for m in fitset[f]], variant, control, fk), k, hold)
        by_fold = {f: fit(design([m for g in folds if g != f for m in fitset[g]], variant, control, fk), k, hold) for f in folds}
        scores = {}
        for m in mols_all:
            th = by_fold[dall.at[m.id, "fold"]]
            scores[m.id] = new_score(m, variant, th, control, fk)
        full_scores = {m.id: new_score(m, variant, full, control, fk) for m in mols_all}
        t = reading(dall, mols_all, {"cross": scores, "full": full_scores})
        groups = {**{ds: (t.dataset == ds).to_numpy() for ds in DEV}, "pooled": np.ones(len(t), bool)}
        cx = compare(t, "cross", groups)
        rec["variants"][lab] = {"theta_all_folds": [round(float(x), 4) for x in full],
                                "theta_by_fold": {f: [round(float(x), 4) for x in v] for f, v in by_fold.items()},
                                "theta_names": (["c", "w"] if NFEAT[variant[0]] == 2 else ["c"]) + (["fragment multiplier", "analogue multiplier"] if control else []),
                                "cross_fitted": cx, "cross_fitted_mode_mix_twins": mode_mix(cx["pooled"]),
                                "cross_fitted_mode_mix_noref": mode_mix(cx["pooled"], "noref")}
        tabs[lab] = t
        p = cx["pooled"]
        log(f"{lab}: theta {np.round(full, 3)}; pooled noref {p['every']['noref']['difference']} {p['every']['noref']['interval']}, "
            f"twins {p['every']['twins']['difference']} {p['every']['twins']['interval']}; never seen noref "
            f"{p['never seen (ranker, GLACIER, FIORA)']['noref']['difference']} {p['never seen (ranker, GLACIER, FIORA)']['noref']['interval']}; "
            f"FIORA unseen noref {p['FIORA did not see']['noref']['difference']}; mode mix twins {rec['variants'][lab]['cross_fitted_mode_mix_twins']}")
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    pd.concat([t.assign(variant=lab) for lab, t in tabs.items()]).to_parquet(WORK / "development_per_molecule.parquet")


MIX = {"positive": 0.69, "both": 0.24, "negative": 0.07}  # the hidden test's placeholder


def mix_boot(t: pd.DataFrame, lab: str, cond: str = "twins", boot: int = 2000) -> dict | None:
    """The gain at the hidden test's mode mix: sum over the modes of the share times the mode's mean paired gain, with
    a 95 % interval from resampling the molecules within each mode (2,000 resamples, seed 0). A mode the molecules
    lack is None (its share not filled in)."""
    rng = np.random.default_rng(0)
    est, draws, have = 0.0, np.zeros(boot), {}
    for mode, w in MIX.items():
        x = (t[f"{lab}_{cond}"] - t[f"base_{cond}"])[t["mode"] == mode].to_numpy(float)
        if len(x) == 0:
            return None
        have[mode] = {"n": len(x), "difference": round(float(x.mean()), 4)}
        est += w * x.mean()
        draws += w * x[rng.integers(0, len(x), (boot, len(x)))].mean(1)
    return {"estimate": round(float(est), 4), "interval": [round(float(np.quantile(draws, 0.025)), 4), round(float(np.quantile(draws, 0.975)), 4)],
            "by_mode": have}


def diagnose(mols: list, th: np.ndarray) -> dict:
    """Inside the answer's formula, among the candidates FIORA simulated: the answer's median place and share first by
    (i) GLACIER's mean cosine over the positive spectra, (ii) FIORA's over the negative spectra, (iii) variant c's
    pooled term at the chosen weights, (iv) the sum of the two means, (v) the two terms at the chosen weights, and the
    ranker's cosine; with the molecules' spectra counted by mode."""
    c, fn = float(th[0]), float(th[1])
    fns = {"(i) GLACIER, positive spectra, mean": lambda m: m.cos["g"][:, m.pos].mean(1),
           "(ii) FIORA, negative spectra, mean": lambda m: m.cos["f_own"][:, m.neg].mean(1),
           "(iii) variant c's pooled term (c 17.767 and fn 9.1725 over every spectrum)": lambda m: features(m, "c") @ np.array([c, fn]),
           "(iv) the sum of the two means": lambda m: m.cos["g"][:, m.pos].mean(1) + m.cos["f_own"][:, m.neg].mean(1),
           "(v) two terms, c 17.767 and fn 9.1725": lambda m: features(m, "e") @ np.array([c, fn]),
           "the ranker's cosine (spectral term)": lambda m: m.spectral,
           "the default set's score": lambda m: m.score,
           "variant c's score": lambda m: m.score - m.sim + features(m, "c") @ np.array([c, fn]),
           "two terms' score (c 17.767, fn 9.1725)": lambda m: m.score - m.sim + features(m, "e") @ np.array([c, fn])}
    sub = [m for m in mols if isinstance(m, Molecule) and (m.acc & m.has_f).any() and (m.same & m.has_f).sum() >= 2]
    out = {"molecules": len(sub), "positive_spectra_per_molecule": round(float(np.mean([m.pos.sum() for m in sub])), 2) if sub else None,
           "negative_spectra_per_molecule": round(float(np.mean([m.neg.sum() for m in sub])), 2) if sub else None,
           "share_of_spectra_negative": round(float(np.mean([m.neg.sum() / m.ns for m in sub])), 3) if sub else None}
    for lab, fn_ in fns.items():
        places = []
        for m in sub:
            s_ = m.same & m.has_f
            v, acc = fn_(m)[s_], m.acc[s_]
            best = v[acc].max()
            places.append(1 + int((v > best).sum()) + 0.5 * int(((v == best) & ~acc).sum()))
        places = np.asarray(places)
        out[lab] = {"median_place": float(np.median(places)) if len(places) else None, "share_first": round(float((places == 1).mean()), 4) if len(places) else None,
                    "mean_reciprocal_place": round(float((1 / places).mean()), 4) if len(places) else None}
    return out


def enveda_energies() -> dict:
    """The energies Enveda natural products' negative spectra state, and what FIORA was given (its NCE steps)."""
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import simulated as S
    t = pd.read_parquet(SPECTRA / "enveda_natural_products" / VIEW / "spectra" / "spectra.parquet",
                        columns=["adduct", "precursor_mz", "collision_energy_orig", "collision_energy_ev"])
    t = t[[S.FAMILY.get(norm_adduct(a)) == "N" for a in t.adduct]]
    steps = [energy_steps(e, p) for e, p in zip(t.collision_energy_ev, t.precursor_mz)]
    return {"negative_spectra": len(t), "stated_ev": t.collision_energy_orig.astype(str).value_counts().to_dict(),
            "fiora_nce_steps": pd.Series([";".join(f"{x:g}" for x in st) for st in steps]).value_counts().head(15).to_dict(),
            "steps_per_spectrum": pd.Series([len(st) for st in steps]).value_counts().sort_index().to_dict(),
            "precursor_mz_quartiles": [round(float(x), 1) for x in t.precursor_mz.quantile([0.25, 0.5, 0.75])]}


def cmd_bymode(a) -> None:
    """The both-mode diagnosis and the two-term variants (e, f) beside variant c, on the development folds, from the
    cosines in COS (cosines: FIORA on the first 40; cosines100: and on the negative spectra of the first 100)."""
    msn = msnlib_keys()
    data = dev_data(msn)
    mols_all = [m for _, (d, mols, _) in data.items() for m in mols]
    dall = pd.concat([d for d, _, _ in data.values()])
    rec = json.loads(RECORD.read_text())
    th = np.asarray(rec["chosen"]["theta"], float)
    out = {"cosines": COS.name, "reproduction": {ds: x[2] for ds, x in data.items()}, "diagnosis": {}, "enveda_energies": enveda_energies(), "variants": {}}
    for mode in ("both", "negative", "positive"):
        sub = [m for m in mols_all if m.mode == mode]
        out["diagnosis"][mode] = {"every": diagnose(sub, th), "never seen": diagnose([m for m in sub if dall.at[m.id, "never_seen"]], th)}
    log("diagnosis both: " + json.dumps(out["diagnosis"]["both"]))
    folds = ["0", "1", "2", "3", "4"]
    fitset = {f: [m for m in mols_all if dall.at[m.id, "never_seen"] and dall.at[m.id, "fold"] == f] for f in folds}
    tabs = {}
    for variant, hold in ((VARIANTS[2], True), (BY_MODE[0], True), (BY_MODE[1], False)):
        lab = label(variant, False, hold) if variant in VARIANTS else variant
        k = NFEAT[variant[0]]
        full = fit(design([m for f in folds for m in fitset[f]], variant, False, "f_own"), k, hold)
        by_fold = {f: fit(design([m for g in folds if g != f for m in fitset[g]], variant, False, "f_own"), k, hold) for f in folds}
        scores = {m.id: new_score(m, variant, by_fold[dall.at[m.id, "fold"]], False, "f_own") for m in mols_all}
        at_chosen = {m.id: new_score(m, variant, th, False, "f_own") for m in mols_all}
        t = reading(dall, mols_all, {"cross": scores, "chosen_weights": at_chosen})
        groups = {"pooled": np.ones(len(t), bool), **{ds: (t.dataset == ds).to_numpy() for ds in DEV}}
        cx = compare(t, "cross", groups)
        out["variants"][lab] = {"theta_all_folds": [round(float(x), 4) for x in full], "theta_by_fold": {f: [round(float(x), 4) for x in v] for f, v in by_fold.items()},
                                "cross_fitted": cx, "mode_mix": {c: mix_boot(t, "cross", c) for c in ("twins", "noref")},
                                "both_and_negative": {c: paired(t[f"base_{c}"][t["mode"].isin(["both", "negative"])].to_numpy(),
                                                                 t[f"cross_{c}"][t["mode"].isin(["both", "negative"])].to_numpy()) for c in ("noref", "twins")},
                                "never_seen_both_and_negative": {c: paired(t[f"base_{c}"][t["mode"].isin(["both", "negative"]) & t.never_seen.astype(bool)].to_numpy(),
                                                                           t[f"cross_{c}"][t["mode"].isin(["both", "negative"]) & t.never_seen.astype(bool)].to_numpy()) for c in ("noref", "twins")}}
        tabs[lab] = t
        p_ = cx["pooled"]
        log(f"{lab}: theta {np.round(full, 3)}; " + "; ".join(f"{s_} noref {p_[s_]['noref']['difference']} {p_[s_]['noref']['interval']} twins {p_[s_]['twins']['difference']} {p_[s_]['twins']['interval']}"
                                                         for s_ in ("every", "mode both", "mode negative", "mode positive", "never seen (ranker, GLACIER, FIORA)") if s_ in p_)
            + f"; mix {out['variants'][lab]['mode_mix']['twins']}")
    # a negative-only molecule reads the same under c and e at the same weights
    tc, te = tabs[label(VARIANTS[2], False, True)], tabs[BY_MODE[0]]
    neg = (tc["mode"] == "negative").to_numpy()
    out["negative_only_same_at_the_same_weights"] = {"molecules": int(neg.sum()),
                                                     "places_that_differ": int((~np.isclose(tc.chosen_weights_place.to_numpy(float)[neg], te.chosen_weights_place.to_numpy(float)[neg], equal_nan=True)).sum())}
    log(f"negative-only molecules, c and e at the same weights: {out['negative_only_same_at_the_same_weights']}")
    rec.setdefault("by_mode", {})[COS.name] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    pd.concat([t.assign(variant=lab) for lab, t in tabs.items()]).to_parquet(WORK / f"bymode_{COS.name}_per_molecule.parquet")


def cmd_bymode_choose(a) -> None:
    """The by-mode rule (rec["by_mode_rule"]) applied to the reading of COS: the variant and its weights."""
    rec = json.loads(RECORD.read_text())
    v = rec["by_mode"][COS.name]["variants"]
    gains = {lab: x["both_and_negative"]["twins"]["difference"] for lab, x in v.items()
             if all(x["cross_fitted"]["pooled"].get("mode positive", {}).get(c, {}).get("higher", 0) == 0 and
                    x["cross_fitted"]["pooled"].get("mode positive", {}).get(c, {}).get("lower", 0) == 0 for c in ("noref", "twins"))}
    c_lab = label(VARIANTS[2], False, True)
    best = max(gains, key=gains.get)
    chosen = best if best != c_lab and gains[best] > gains.get(c_lab, -1) + 0.003 else c_lab
    if chosen == c_lab:  # the recorded set as it is: c held, fn as recorded
        theta = rec["chosen"]["theta"]
    else:
        theta = v[chosen]["theta_all_folds"]
    rec["by_mode_choice"] = {"cosines": COS.name, "eligible_gains_board_like_both_and_negative": gains, "label": chosen, "theta": theta,
                             "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"by-mode choice: {chosen} {theta}; gains {gains}")


def cmd_external2(a) -> None:
    """The second reading of the external check, disclosed as such: the by-mode choice on the cosines of COS, by mode,
    with the estimate at the hidden test's mode mix (the key row's negative-only gain and development's both-mode gain)."""
    rec = json.loads(RECORD.read_text())
    if "external_second" in rec and not a.recount:
        raise SystemExit("the second external reading was made already")
    ch = rec["by_mode_choice"]
    variant = next(v for v in VARIANTS + BY_MODE if ch["label"].startswith(v))
    th = np.asarray(ch["theta"], float)
    out = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": ch["label"], "theta": ch["theta"], "cosines": COS.name,
           "why_a_second_reading": "the manager's follow-up of 17 November 2026: the both-mode pooling, and FIORA on the first 100 shortlisted candidates"}
    msn = msnlib_keys()
    for ds in EXTERNAL:
        d, mols = load(ds, msn)
        t = reading(d, mols, {"chosen": {m.id: new_score(m, variant, th, False, "f_own") for m in mols if isinstance(m, Molecule)}})
        never = (~t.trained_on.astype(bool) & t.reachable.astype(bool) & t.no_reference_left.astype(bool)).to_numpy()
        groups = {"whole dataset": np.ones(len(t), bool)}
        if ds == "casmi2022_transfer":
            groups = {"key row: never seen, no reference spectrum left, annotated answer": never & (t.klass == "annotated").to_numpy(),
                      "PubChem-only answers of the same stratum": never & (t.klass == "pubchem_only").to_numpy(),
                      "the whole stratum (never seen, no reference spectrum left)": never, **groups}
        out[ds] = {"reproduction": check_reproduction(d, mols), "modes": t["mode"].value_counts().to_dict(), "readings": compare(t, "chosen", groups),
                   "hit_at_25_board_like": {g: paired((t.loc[sel, "base_twins"] > 0).to_numpy(float), (t.loc[sel, "chosen_twins"] > 0).to_numpy(float)) for g, sel in groups.items()}}
        if ds == "casmi2022_transfer":
            key = groups["key row: never seen, no reference spectrum left, annotated answer"]
            tk = t[key]
            dev = pd.read_parquet(WORK / f"bymode_{COS.name}_per_molecule.parquet")
            dev = dev[dev.variant == (ch["label"] if ch["label"] in set(dev.variant) else label(VARIANTS[2], False, True))]
            rng = np.random.default_rng(0)
            xn = (tk.chosen_twins - tk.base_twins)[tk["mode"] == "negative"].to_numpy(float)
            xb = (dev.cross_twins - dev.base_twins)[dev["mode"] == "both"].to_numpy(float)
            xp = (tk.chosen_twins - tk.base_twins)[tk["mode"] == "positive"].to_numpy(float)
            est = MIX["positive"] * xp.mean() + MIX["both"] * xb.mean() + MIX["negative"] * xn.mean()
            dr = (MIX["positive"] * xp[rng.integers(0, len(xp), (2000, len(xp)))].mean(1) + MIX["both"] * xb[rng.integers(0, len(xb), (2000, len(xb)))].mean(1)
                  + MIX["negative"] * xn[rng.integers(0, len(xn), (2000, len(xn)))].mean(1))
            out[ds]["key_row_at_the_test_mode_mix"] = {"what": "0.69 x the key row's positive-only gain + 0.24 x development's both-mode gain (cross-fitted; CASMI 2022 "
                                                           "transfer has no both-mode molecule) + 0.07 x the key row's negative-only gain, board-like",
                                                   "estimate": round(float(est), 4), "interval": [round(float(np.quantile(dr, 0.025)), 4), round(float(np.quantile(dr, 0.975)), 4)],
                                                   "n": {"positive": len(xp), "both (development)": len(xb), "negative": len(xn)},
                                                   "board_range": [round(0.409 + 0.26 * est, 4), round(0.409 + 0.57 * est, 4)]}
        for g in groups:
            x = out[ds]["readings"][g]["every"]["twins"]
            log(f"{ds} {g}: board-like {x['n']} {x['base']} -> {x['new']} {x['difference']} {x['interval']}")
    c22 = out["casmi2022_transfer"]["readings"]
    key = c22["key row: never seen, no reference spectrum left, annotated answer"]["every"]["twins"]["difference"]
    pub = c22["PubChem-only answers of the same stratum"]["every"]["twins"]["difference"]
    out["forecast"] = {"range": [round(0.409 + 0.26 * key, 4), round(0.409 + 0.57 * key, 4)], "manager_regression": round(0.409 + 0.44 * key + 0.63 * pub, 4)}
    rec["external_second"] = out
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"forecast {out['forecast']}; at the test's mode mix {out['casmi2022_transfer']['key_row_at_the_test_mode_mix']}")


def label(variant: str, control: bool, hold: bool) -> str:
    return variant + (", c held at 17.767" if hold else "") + (" + control (f, l, an free)" if control else "")


def cmd_choose(a) -> None:
    rec = json.loads(RECORD.read_text())
    v = rec["variants"][a.variant]
    rec["chosen"] = {"label": a.variant, "theta": v["theta_all_folds"], "theta_names": v["theta_names"], "why": a.why,
                     "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    log(f"chosen: {a.variant} {v['theta_all_folds']}")


def chosen_scores(rec: dict, mols: list) -> dict:
    lab = rec["chosen"]["label"]
    variant = next(v for v in VARIANTS if lab.startswith(v))
    control = "control" in lab
    fk = "f_own"
    th = np.asarray(rec["chosen"]["theta"], float)
    return {m.id: new_score(m, variant, th, control, fk) for m in mols if isinstance(m, Molecule)}


def cmd_guard(a) -> None:
    """GNPS timsTOF stress, never seen by the ranker, folds 0 to 4: 150 PubChem-only and 150 annotated answers (read, not fitted)."""
    rec = json.loads(RECORD.read_text())
    msn = msnlib_keys()
    d, mols = load(STRESS, msn)
    chk = check_reproduction(d, mols)
    t = reading(d, mols, {"chosen": chosen_scores(rec, mols)})
    groups = {"every": np.ones(len(t), bool), "pubchem_only": (t.klass == "pubchem_only").to_numpy(), "annotated": (t.klass == "annotated").to_numpy()}
    rec["guard"] = {"reproduction": chk, "label": rec["chosen"]["label"], **compare(t, "chosen", groups)}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    for g in groups:
        x = rec["guard"][g]["every"]
        log(f"guard {g}: noref {x['noref']['n']} {x['noref']['difference']} {x['noref']['interval']}; twins {x['twins']['difference']} {x['twins']['interval']}")


def cmd_external(a) -> None:
    rec = json.loads(RECORD.read_text())
    if "external" in rec and not a.recount:
        raise SystemExit("the external check was read already: the first reading counts")
    rec["external"] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "label": rec["chosen"]["label"], "theta": rec["chosen"]["theta"]}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    msn = msnlib_keys()
    frames = []
    for ds in EXTERNAL:
        d, mols = load(ds, msn)
        chk = check_reproduction(d, mols)
        t = reading(d, mols, {"chosen": chosen_scores(rec, mols)})
        frames.append(t)
        never = (~t.trained_on.astype(bool) & t.reachable.astype(bool) & t.no_reference_left.astype(bool)).to_numpy()
        groups = {"whole dataset": np.ones(len(t), bool)}
        if ds == "casmi2022_transfer":
            groups = {"key row: never seen, no reference spectrum left, annotated answer": never & (t.klass == "annotated").to_numpy(),
                      "PubChem-only answers of the same stratum": never & (t.klass == "pubchem_only").to_numpy(),
                      "the whole stratum (never seen, no reference spectrum left)": never, **groups}
        cmp = compare(t, "chosen", groups)
        hit = {}
        for g, sel in groups.items():
            b = (t.loc[sel, "base_twins"] > 0).to_numpy(float)
            n = (t.loc[sel, "chosen_twins"] > 0).to_numpy(float)
            hit[g] = paired(b, n)
        rec["external"][ds] = {"reproduction": chk, "readings": cmp, "hit_at_25_board_like": hit,
                               "mode_mix_twins": {g: mode_mix(cmp[g]) for g in cmp}}
        for g in groups:
            x = cmp[g]["every"]["twins"]
            log(f"{ds} {g}: board-like {x['n']} {x['base']} -> {x['new']} {x['difference']} {x['interval']}; mode mix {rec['external'][ds]['mode_mix_twins'][g]}")
    c22 = rec["external"]["casmi2022_transfer"]["readings"]
    key = c22["key row: never seen, no reference spectrum left, annotated answer"]["every"]["twins"]["difference"]
    pub = c22["PubChem-only answers of the same stratum"]["every"]["twins"]["difference"]
    rec["external"]["forecast"] = {"rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol)", "board_now": 0.409,
                                   "range": [round(0.409 + 0.26 * key, 4), round(0.409 + 0.57 * key, 4)],
                                   "manager_regression": {"what": "0.44 x key-row change + 0.63 x PubChem-only-row change: the manager's regression over the ten scored pipelines, not the repository's rule",
                                                          "value": round(0.409 + 0.44 * key + 0.63 * pub, 4)}}
    RECORD.write_text(json.dumps(rec, indent=1, default=float))
    pd.concat(frames).to_parquet(WORK / "external_per_molecule.parquet")
    log(f"forecast {rec['external']['forecast']}")


NEW_SET = "ranker-glacier-fiora-fragments-analogues"


def cmd_weight_set(a) -> None:
    """The new named set from the record: the default set's block (every weight and constant held) with FIORA's weight
    fn on the negative spectra, GLACIER's negative spectra counted 0 (`glacier_negative`: "fiora") and FIORA's state
    file named; no number typed."""
    from pipeline.isomer_rank import fiora_term, weights
    rec = json.loads(RECORD.read_text())
    ch = rec["chosen"]
    assert ch["label"].startswith("c: FIORA for negative spectra, c held"), ch["label"]
    base = json.loads(weights.set_file(BASE.replace("_", "-")).read_text())
    assert abs(base["c"] - ch["theta"][0]) < 1e-9, (base["c"], ch["theta"])
    block = {k: v for k, v in base.items() if k != "provenance"}
    block["fn"] = round(float(ch["theta"][1]), 4)
    block["glacier_negative"] = "fiora"
    block["fiora_state_sha256"] = fiora_term.STATE_SHA256
    block["provenance"] = {
        "fitted_by": "pipeline/results/fiora/scripts/fiora_term.py development (fn by the conditional log-likelihood of the answer within its formula among "
                     "the candidates FIORA simulated, c and every other weight of ranker-glacier-fragments-analogues held, L2 1e-4)",
        "written_by": "pipeline/results/fiora/scripts/fiora_term.py weight-set (from the record: nothing fitted, no number typed)",
        "record": "pipeline/results/fiora/fiora_term.json", "page": "pipeline/results/fiora/fiora_term.md",
        "date": time.strftime("%Y-%m-%d"), "variant": ch["label"],
        "molecules": "the development datasets' molecules of folds 0 to 4 that neither the ranker, GLACIER nor FIORA saw (Enveda natural products, TIMS "
                     "Bench plant standards, Public natural products)", "molecules_by_fold": rec["fit_molecules"],
        "fn_by_fold": {f: v[1] for f, v in rec["variants"][ch["label"]]["theta_by_fold"].items()},
        "base_set": "ranker-glacier-fragments-analogues", "base_provenance": base.get("provenance", {}).get("written_by")}
    out = weights.set_file(NEW_SET)
    out.write_text(json.dumps(block, indent=1) + "\n")
    log(f"wrote {out}: fn {block['fn']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("tasks")
    s.add_argument("--top-negative", type=int, default=None)
    s.add_argument("--out", default=None)
    s = sub.add_parser("cosines")
    s.add_argument("--datasets", nargs="+", default=list(DEV), choices=DEV + (STRESS,) + EXTERNAL)
    s.add_argument("--again", action="store_true")
    s.add_argument("--partial", action="store_true", help="read with FIORA's simulations that are missing counted as absent (a test of the harness)")
    s.add_argument("--top-negative", type=int, default=TOP_FIORA, help="FIORA's cosine on the negative spectra of the first N shortlisted candidates")
    sub.add_parser("development")
    s = sub.add_parser("choose")
    s.add_argument("--variant", required=True)
    s.add_argument("--why", required=True)
    sub.add_parser("guard")
    s = sub.add_parser("external")
    s.add_argument("--recount", action="store_true")
    sub.add_parser("weight-set")
    sub.add_parser("bymode")
    sub.add_parser("bymode-choose")
    s = sub.add_parser("external2")
    s.add_argument("--recount", action="store_true")
    a = ap.parse_args()
    {"bymode-choose": cmd_bymode_choose, "external2": cmd_external2, "bymode": cmd_bymode, "weight-set": cmd_weight_set, "tasks": cmd_tasks, "cosines": cmd_cosines, "development": cmd_development, "choose": cmd_choose, "guard": cmd_guard,
     "external": cmd_external}[a.cmd](a)


if __name__ == "__main__":
    main()
