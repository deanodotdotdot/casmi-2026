"""GLACIER's term at the query's collision energy (17 November 2026): does comparing each query spectrum with GLACIER's
simulation at an energy chosen from the spectrum's own collision energy, in place of 35 eV for every spectrum, put the
answer higher? The page: pipeline/results/simulated_feature/energy.md.

  .venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py rows [--keep N] [--datasets ...] [--patch-sample]
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py structures [--public-sample N]
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py simulate --energy 20   (and --energy 60, at once)
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py cosines [--datasets ...]
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py fit
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py diagnose
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py read [--refit] [--external --variants V]
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/energy.py record

Inputs, never written here: the default set's runs on the evaluation datasets (BASE: the branch pubchem-only-share's
tree, which the reading of ranker-glacier-fragments-analogues was written from: its isomer stage's candidates,
formula-only's library orders and the hide files), the cleaned query spectra those runs read, the ranker's cosine cache
(build/evaluation_cosines/sim67), GLACIER's stores at 20, 35 and 60 eV (pipeline/glacier/README.md) and the evaluation
build's answers and strata. Everything is written under this checkout's build/simulated_feature/energy/ (WORK), and
`record` gathers the records into pipeline/results/simulated_feature/energy.json.

  rows        the ranking stage with the default set, the library off, as the readings run it, but keeping each
              molecule's first --keep candidates in place of 100 (the shortlist's rows can fall below rank 1,000 once
              the fragment and analogue terms are added: keep every candidate, --keep 10000000); then rows.parquet:
              every candidate of GLACIER's shortlist (the rows with a GLACIER term) and every row of rank 200 or
              better, with its score, its GLACIER term and its place in the candidates' order (the stage's last tie
              rule). Checks that the first 100 are the baseline run's, in its order. --patch-sample: patch_sample.
  structures  the shortlisted SMILES that no store holds at 20 or 60 eV, in the order of priority: Enveda natural
              products, TIMS Bench plant standards, a seeded sample of Public natural products' never-seen molecules of
              folds 0 to 4, CASMI 2017, CASMI 2022 transfer's key stratum, its other molecules.
  simulate    GLACIER at one energy over that list (bulk.simulate_list, the stores' layout), shards of 1,000 rows.
  cosines     per shortlisted row and comparable query spectrum, the archive's matched-peak cosine (simulated.py's,
              unchanged) with GLACIER's simulation at 20, 35 and 60 eV and with their sum (the merged spectrum: the
              three simulations' peaks together, equal m/z summed), with the spectrum's stated collision energies; NaN
              for an energy not simulated.
  fit         c alone per variant (cmd_fit).
  diagnose    GLACIER's own signal per variant and per kind of stated energy (cmd_diagnose).
  read        the variants of the term (spectrum_cosine), c held at 17.767 (and with --refit at each variant's own
              c): the score minus the baseline term plus c times the variant's cosine, re-ordered with the stage's tie
              rules and set into the readings' assembly (formula-only's promoted candidates first under twins and
              noref); paired by molecule against the term at 35 eV, recomputed here and checked to give the baseline's
              places. A molecule some variant read cannot score (an energy not simulated) keeps the baseline's place
              and is counted as not read.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

BASE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")
BASE_READING = Path("/home/dean/mass-spec-pubchem-only-share/pipeline/results/evaluation/readings/pubchem-only-share/per_molecule.csv")
VIEW = "up_to_3_spectra"
SET = "ranker-glacier-fragments-analogues"
LABEL = SET.replace("-", "_")
WORK = OUT / "simulated_feature" / "energy"
COSINES = INPUTS / "evaluation_cosines" / "sim67"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
DATASETS = DEV + EXTERNAL
ENERGIES = (20.0, 35.0, 60.0)
STORES = {e: [INPUTS / "glacier" / "simulations" / f"MH_{e:g}eV", INPUTS / "glacier" / "isomers" / "simulations" / f"MH_{e:g}eV"] for e in ENERGIES}
STORES[35.0].insert(1, INPUTS / "simulated_feature" / "simulations" / "MH_35eV")  # the 35 eV term's own order of stores (simulated.STORES)
KEEP = 1000
CUT = 25
BOOT = 2000


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------------------------------------------------- rows

def patch_sample(ds: str) -> None:
    """Public natural products: the stage's output with every candidate kept (full/ranked.parquet, 13.5 million rows,
    too large to read whole within this run's memory) read for the sampled molecules only, whose rows replace those of
    the run that kept 1,000 per molecule (two sampled molecules had shortlisted rows beyond rank 1,000)."""
    base = BASE / ds / VIEW
    out = WORK / ds
    sample = json.loads((WORK / "public_sample.json").read_text())["molecules"]
    t = pq.read_table(out / "full" / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_rank", "score", "simulated"],
                      filters=[("molecule_id", "in", sample)]).to_pandas()
    c = pq.read_table(base / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key"]).to_pandas()
    c["cand_row"] = np.arange(len(c))
    c = c.drop_duplicates(["molecule_id", "key"])
    t = t.merge(c, on=["molecule_id", "key"], how="left", validate="one_to_one")
    t = t[t.simulated.notna() | (t["rank"] <= 200)]
    r = pd.read_parquet(out / "rows.parquet")
    before = int(r[r.molecule_id.isin(sample)].simulated.notna().sum())
    r = pd.concat([r[~r.molecule_id.isin(sample)], t[r.columns]], ignore_index=True)
    r.to_parquet(out / "rows.parquet")
    doc = json.loads((out / "rows.json").read_text())
    doc["sample_rows_from_the_run_keeping_every_candidate"] = {"molecules": len(sample), "shortlisted_rows_before": before,
                                                               "shortlisted_rows_after": int(t.simulated.notna().sum())}
    (out / "rows.json").write_text(json.dumps(doc, indent=1) + "\n")
    log(f"[{ds}] {doc['sample_rows_from_the_run_keeping_every_candidate']}")


def cmd_rows(a) -> None:
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.isomer_rank import stage as isomer_rank
    if a.patch_sample:
        return patch_sample("public_natural_products")
    for ds in a.datasets:
        base = BASE / ds / VIEW
        out = WORK / ds
        rec = json.loads((base / f"isomer_rank_{LABEL}_nolib" / "record.json").read_text())
        spectra = Path(rec["input"]["spectra"])
        if not (out / "full" / "ranked.parquet").exists():
            log(f"[{ds}] the stage, keep {a.keep}")
            isomer_rank.run(base / "formula_to_isomer", spectra, out / "full", reference=None, hide=None, weights=SET, keep=a.keep, log=lambda s: None,
                            threads=a.processes, processes=a.processes, cosines=COSINES / ds, analogue_reference=REFERENCE_DIR,
                            analogue_hide=base / "hide_noref.parquet", structures=None, simulations=None, simulation_cache=False)
        r = pq.read_table(out / "full" / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_rank", "score", "simulated"]).to_pandas()
        # the candidates' order: the first row of each (molecule, key) in candidates.parquet (the stage's last tie rule)
        c = pq.read_table(base / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key"]).to_pandas()
        c["cand_row"] = np.arange(len(c))
        c = c.drop_duplicates(["molecule_id", "key"])
        r = r.merge(c, on=["molecule_id", "key"], how="left", validate="one_to_one")
        assert r.cand_row.notna().all()
        # completeness: every molecule with the term holds its whole shortlist
        n_short = r[r.simulated.notna()].groupby("molecule_id").size()
        n_cand = pq.read_table(out / "full" / "molecules.parquet", columns=["molecule_id", "n_candidates"]).to_pandas().set_index("molecule_id").n_candidates
        inc = n_short[n_short < np.minimum(100, n_cand.reindex(n_short.index))].index
        incomplete = int(len(inc))
        # a shortlisted row beyond rank KEEP can enter the first 25 only if its term rises by more than the gap between
        # the 25th row's score and the last kept row's: the gap must exceed c (a cosine rises by at most 1)
        g = r[r.molecule_id.isin(inc)].groupby("molecule_id")
        gap = (g.apply(lambda x: x.loc[x["rank"] == 25, "score"].iloc[0] - x.score.min(), include_groups=False) if incomplete else pd.Series(dtype=float))
        safe = bool((gap > 17.767).all())
        # the check: the first 100 are the baseline's, in its order
        b = pq.read_table(base / f"isomer_rank_{LABEL}_nolib" / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
        mine = r[r["rank"] <= 100][["molecule_id", "rank", "key"]].sort_values(["molecule_id", "rank"]).reset_index(drop=True)
        b = b.sort_values(["molecule_id", "rank"]).reset_index(drop=True)
        same = len(mine) == len(b) and (mine.key.to_numpy() == b.key.to_numpy()).all()
        keep = r[r.simulated.notna() | (r["rank"] <= 200)].copy()
        keep.to_parquet(out / "rows.parquet")
        doc = {"dataset": ds, "rows_kept": int(len(keep)), "shortlisted_rows": int(r.simulated.notna().sum()), "molecules_with_the_term": int(len(n_short)),
               "molecules_with_an_incomplete_shortlist": incomplete, "their_rows_beyond_KEEP_cannot_reach_25": safe,
               "smallest_gap_25th_to_last_kept": None if not incomplete else round(float(gap.min()), 3),
               "first_100_equal_the_baseline": bool(same), "baseline": str(base)}
        (out / "rows.json").write_text(json.dumps(doc, indent=1) + "\n")
        (out / "full" / "ranked.parquet").unlink()
        log(f"[{ds}] {doc}")


# ------------------------------------------------------------------------------------------------------- structures

def never_seen_dev(ds: str) -> set:
    """The molecules of folds 0 to 4 the ranker never saw (the baseline reading's trained_on false)."""
    p = pd.read_csv(BASE_READING, low_memory=False, usecols=["case_id", "dataset", "view", "trained_on", "fold"])
    p = p[(p.dataset == ds) & (p.view == VIEW)]
    return set(p[(~p.trained_on.astype(bool)) & p.fold.astype(str).isin(["0", "1", "2", "3", "4"])].case_id)


def cmd_structures(a) -> None:
    from pipeline.isomer_rank import simulated as S
    rng = np.random.default_rng(17)
    order, seen, plan = [], set(), {}
    # the order of priority: the development datasets, then CASMI 2017, then CASMI 2022 transfer's molecules of the key
    # stratum (never seen by the ranker, reachable, no reference left), then its others (the box was loaded and the
    # simulations slowed to a third of their first rate: CASMI 2022 transfer states no energy, so the variants (a) and (d)
    # read 35 eV there and need none of its simulations)
    pm = pd.read_csv(BASE_READING, low_memory=False, usecols=["case_id", "dataset", "view", "trained_on", "reachable", "n_target_references_surviving"])
    pm = pm[(pm.dataset == "casmi2022_transfer") & (pm.view == VIEW)]
    key = set(pm[~pm.trained_on.astype(bool) & pm.reachable.astype(bool) & (pm.n_target_references_surviving.fillna(0) == 0)].case_id)
    for ds in (*DEV, "casmi2017", "casmi2022_transfer/key stratum", "casmi2022_transfer/others"):
        part = ds.split("/")[1] if "/" in ds else None
        ds_ = ds.split("/")[0]
        r = pd.read_parquet(WORK / ds_ / "rows.parquet", columns=["molecule_id", "smiles", "simulated"])
        r = r[r.simulated.notna()]
        if part is not None:
            r = r[r.molecule_id.isin(key) == (part == "key stratum")]
        if ds == "public_natural_products":
            mols = sorted(never_seen_dev(ds) & set(r.molecule_id))
            if a.public_sample and a.public_sample < len(mols):
                mols = sorted(rng.choice(mols, a.public_sample, replace=False).tolist())
            r = r[r.molecule_id.isin(mols)]
            (WORK / "public_sample.json").write_text(json.dumps({"molecules": mols, "rule": f"never seen, folds 0 to 4, with the term; seeded sample of {a.public_sample}"}) + "\n")
        sm = [s for s in dict.fromkeys(r.smiles) if s not in seen]
        lacking = set()
        for e in (20.0, 60.0):
            S.ENERGY = e  # store_lookup reads the store's setting against the module's ENERGY
            held = S.store_lookup(STORES[e], set(sm))
            lacking_e = set(sm) - set(held)
            plan.setdefault(ds, {})[f"lacking_{e:g}"] = len(lacking_e)
            lacking |= lacking_e
        S.ENERGY = 35.0
        lacking = [s for s in sm if s in lacking]
        plan[ds].update({"shortlisted_structures": len(sm), "to_simulate": len(lacking), "molecules": int(r.molecule_id.nunique())})
        order += lacking
        seen.update(sm)
        log(f"[{ds}] {plan[ds]}")
    t = pa.table({"molecule_key": pa.array(order, pa.string()), "smiles": pa.array(order, pa.string()), "order": pa.array(np.arange(len(order)), pa.int64())})
    pq.write_table(t, WORK / "structures.parquet")
    (WORK / "structures.json").write_text(json.dumps({"rows": len(order), "by_dataset": plan, "molecule_key": "the SMILES itself (one row per SMILES)"}, indent=1) + "\n")
    log(f"{len(order):,} structures to simulate at 20 and 60 eV")


def cmd_simulate(a) -> None:
    """bulk.py's simulate_list over structures.parquet at one energy, in shards of 1,000 rows (a run stopped at the
    deadline loses less), into WORK/simulations/MH_<energy>eV/, with bulk.py's record.json."""
    import torch
    from pipeline.glacier import CHECKPOINT_SHA256, bulk
    if bulk.sha256(bulk.CHECKPOINT) != CHECKPOINT_SHA256:
        raise SystemExit(f"{bulk.CHECKPOINT}: not the release checkpoint")
    s = pq.read_table(WORK / "structures.parquet").to_pandas().sort_values("order")
    directory = WORK / "simulations" / bulk.tag_of("[M+H]+", a.energy)
    run = bulk.simulate_list(s.molecule_key.tolist(), s.smiles.tolist(), "[M+H]+", float(a.energy), directory, a.processes, bulk.THREADS, shard_rows=1000)
    doc = {"contract": bulk.CONTRACT, "written": time.strftime("%Y-%m-%d %H:%M"), "adduct": "[M+H]+", "energy_ev": float(a.energy), "instrument": bulk.INSTRUMENT,
           "store_top": bulk.STORE_TOP, "structures": {"path": str(WORK / "structures.parquet"), "rows_read": len(s), "molecule_key": "the SMILES"},
           "checkpoint_sha256": CHECKPOINT_SHA256, "layout": {"processes": a.processes, "torch_threads": bulk.THREADS, "batch": 1, "chunk": bulk.CHUNK},
           "torch": torch.__version__, "this_run": run, "held": bulk.shard_summary(directory)}
    bulk.write_json(doc, directory / "record.json")
    log(f"{directory.name}: {doc['held']}")


# ---------------------------------------------------------------------------------------------------------- cosines

def query_spectra(path, molecules):
    """{molecule: [(cut, mz, w, shift, energies)]}: simulated.query_spectra's comparable spectra, in its order, with each
    spectrum's stated collision energies in eV (an empty tuple when none is stated)."""
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import simulated as S
    cols = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
    t = pq.read_table(path, columns=cols, filters=[("molecule_id", "in", list(molecules))])
    out = {}
    for m, ad, p, mz, it, ce in zip(*(t.column(c).to_pylist() for c in cols)):
        ad = norm_adduct(ad)
        if ad not in S.FAMILY:
            continue
        c = S.comparable(mz, it, p, ad)
        if c is None:
            continue
        ce = tuple(float(x) for x in (ce or []) if x is not None and np.isfinite(x))
        out.setdefault(m, []).append((*c, ce))
    return out


def merged(sims):
    """The sum of simulations: their peaks together, equal m/z (to 1e-6 Da) summed, m/z ascending."""
    mz = np.concatenate([s[0] for s in sims]) if sims else np.zeros(0)
    it = np.concatenate([s[1] for s in sims]) if sims else np.zeros(0)
    if len(mz) == 0:
        return mz, it
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    new = np.r_[True, np.diff(mz) > 1e-6]
    g = np.cumsum(new) - 1
    return mz[new], np.bincount(g, weights=it)


def cmd_cosines(a) -> None:
    from pipeline.isomer_rank import simulated as S
    mine = WORK / "simulations"
    for ds in a.datasets:
        base = BASE / ds / VIEW
        rec = json.loads((base / f"isomer_rank_{LABEL}_nolib" / "record.json").read_text())
        r = pd.read_parquet(WORK / ds / "rows.parquet")
        r = r[r.simulated.notna()].reset_index(drop=True)
        if ds == "public_natural_products" and (WORK / "public_sample.json").exists():
            r = r[r.molecule_id.isin(set(json.loads((WORK / "public_sample.json").read_text())["molecules"]))].reset_index(drop=True)
        spectra = query_spectra(rec["input"]["spectra"], sorted(r.molecule_id.unique()))
        want = set(r.smiles)
        sims = {}
        for e in ENERGIES:
            S.ENERGY = e
            stores = STORES[e] + ([mine / f"MH_{e:g}eV"] if e != 35.0 else [])
            sims[e] = S.store_lookup(stores, want)
            log(f"[{ds}] {e:g} eV: {len(sims[e]):,} of {len(want):,} structures held")
        S.ENERGY = 35.0
        complete = {s for s in want if all(s in sims[e] for e in ENERGIES)}
        if len(sims[35.0]) != len(want):
            raise SystemExit(f"[{ds}] {len(want) - len(sims[35.0])} structures lack the 35 eV simulation the default set reads")
        rows = []
        for i, (m, s) in enumerate(zip(r.molecule_id, r.smiles)):
            sp = spectra.get(m, [])
            sm = {e: (np.asarray(sims[e][s][0], np.float64), np.asarray(sims[e][s][1], np.float64)) for e in ENERGIES if s in sims[e]}
            mm = merged([sm[e] for e in ENERGIES]) if s in complete else None
            for k, (cut, mz, w, shift, ce) in enumerate(sp):  # an energy GLACIER's stores do not hold yet: NaN (the variants that need it leave the molecule out)
                vals = [S.cosine(cut, mz, w, sm[e][0] + shift, sm[e][1]) if e in sm else np.nan for e in ENERGIES]
                vals.append(S.cosine(cut, mz, w, mm[0] + shift, mm[1]) if mm is not None else np.nan)
                rows.append((i, k, ";".join(f"{x:g}" for x in ce), *vals))
        c = pd.DataFrame(rows, columns=["row", "spectrum", "energies", "cos20", "cos35", "cos60", "cos_merged"])
        c.to_parquet(WORK / ds / "cosines.parquet")
        r[["molecule_id", "key", "smiles"]].to_parquet(WORK / ds / "cosine_rows.parquet")
        log(f"[{ds}] {len(c):,} (row, spectrum) cosines; {len(want) - len(complete):,} structures lack an energy")


# ------------------------------------------------------------------------------------------------------------- read

def nearest(e: float) -> float:
    return min(ENERGIES, key=lambda x: (abs(x - e), x))


def spectrum_cosine(variant: str, g: pd.DataFrame) -> np.ndarray:
    """One cosine per (row, spectrum) under a variant of the energy rule. A spectrum without a stated energy reads
    35 eV in (a) and (d) (the baseline's), the merged simulation in (c)."""
    en = g.energies.to_numpy()
    c = {20.0: g.cos20.to_numpy(), 35.0: g.cos35.to_numpy(), 60.0: g.cos60.to_numpy()}
    if variant == "e35":
        return c[35.0]
    if variant == "e20":
        return c[20.0]
    if variant == "e60":
        return c[60.0]
    if variant == "merged":
        return g.cos_merged.to_numpy()
    if variant == "best":
        return np.maximum(np.maximum(c[20.0], c[35.0]), c[60.0])
    out = np.empty(len(g))
    for i, s in enumerate(en):
        es = [float(x) for x in s.split(";")] if s else []
        if variant == "nearest":  # (a) the nearest simulated energy to the spectrum's energy (the mean of a stepped one)
            out[i] = c[nearest(float(np.mean(es)))][i] if es else c[35.0][i]
        elif variant == "merged_stepped":  # (d) merged for stepped spectra, nearest for single-energy ones
            out[i] = (g.cos_merged.iat[i] if len(es) > 1 else c[nearest(es[0])][i]) if es else c[35.0][i]
        else:
            raise ValueError(variant)
    return out


VARIANTS = ("e35", "nearest", "best", "merged", "merged_stepped", "e20", "e60")


def places(ds: str, term: dict, mols) -> pd.DataFrame:
    """The answer's place per molecule under nolib, twins and noref for each reading's term ({name: (the cosine per row
    of rows.parquet, c)}): the score minus the baseline's term plus c times the cosine, the stage's order rules (score,
    then the formula's rank, then the candidates' order), the readings' assembly (formula-only's promoted candidates
    first under twins and noref)."""
    from pipeline.evaluation import catalog
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evaluation" / "scripts"))
    import pipeline_readings as PR
    base = BASE / ds / VIEW
    r = pd.read_parquet(WORK / ds / "rows.parquet")
    r = r[r.molecule_id.isin(mols)]
    accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    f0 = PR.label(PR.FORMULA_ONLY)
    promoted = {}
    for cond in ("twins", "noref"):
        fr = PR.ranked(base, f"{f0}_{cond}")
        fr = fr[fr.promoted].sort_values(["molecule_id", "rank"])
        promoted[cond] = {m: g.key.tolist() for m, g in fr.groupby("molecule_id", sort=False)}
    out = {}
    for name, (cos, c) in term.items():
        has = r.simulated.notna().to_numpy()
        score = r.score.to_numpy() - np.nan_to_num(r.simulated.to_numpy()) + np.where(has, c * cos.reindex(r.index).fillna(0).to_numpy(), 0.0)
        d = r.assign(new=score).sort_values(["molecule_id", "new", "formula_rank", "cand_row"], ascending=[True, False, True, True])
        lists = {m: g.key.tolist() for m, g in d.groupby("molecule_id", sort=False)}
        for cond in ("nolib", "twins", "noref"):
            pl = {}
            for m, ks in lists.items():
                if cond != "nolib":
                    first = promoted[cond].get(m, [])
                    seen = set(first)
                    ks = first + [k for k in ks if k not in seen]
                acc = accepted.get(m, ())
                pl[m] = next((i + 1 for i, k in enumerate(ks) if k in acc), np.nan)
            out[f"place_{name}_{cond}"] = pd.Series(pl, dtype=float)
    return pd.DataFrame(out)


def term_of(ds: str, variant: str) -> pd.Series:
    """The variant's GLACIER cosine per row of rows.parquet (the mean over the molecule's comparable spectra), NaN for
    a row without every energy's simulation."""
    r = pd.read_parquet(WORK / ds / "rows.parquet")
    cr = pd.read_parquet(WORK / ds / "cosine_rows.parquet")
    cs = pd.read_parquet(WORK / ds / "cosines.parquet")
    cs["v"] = spectrum_cosine(variant, cs)
    per = cs.groupby("row").v.mean().where(~cs.v.isna().groupby(cs.row).any())  # NaN when a spectrum needs an energy not simulated
    cr["cos"] = per.reindex(cr.index).to_numpy()
    idx = r.reset_index().merge(cr[["molecule_id", "key", "cos"]], on=["molecule_id", "key"], how="left").set_index("index")
    return idx.cos


def molecules_table(ds: str) -> pd.DataFrame:
    """The baseline run's per-molecule strata (pipeline_summary.py's rules): trained_on, glacier_seen, fold."""
    d = pd.read_parquet(BASE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["glacier_seen"] = d.in_massspecgym_any_split.fillna(False).astype(bool)
    d["fold"] = d.fold.astype(str)
    return d


def readable(ds: str, r: pd.DataFrame, terms) -> tuple[set, set]:
    """(the molecules with the term whose every shortlisted row has a cosine under every variant in `terms` (a series or
    a list of them), those without the term)."""
    short = r.simulated.notna()
    terms = terms if isinstance(terms, list) else [terms]
    have = np.logical_and.reduce([t.reindex(r.index)[short].notna().to_numpy() for t in terms])
    ok = r[short].assign(have=have).groupby("molecule_id").have.all()
    return set(ok[ok].index), set(r.molecule_id) - set(r[short].molecule_id)


def cmd_fit(a) -> None:
    """c alone per variant, every other weight held, by the likelihood glacier_feature.py fitted c with: the mean log
    probability of the answer under a softmax over the molecule's shortlisted rows of (the default set's score minus its
    GLACIER term) + c * the variant's cosine; the development datasets' molecules of folds 0 to 4 seen by neither the
    ranker nor GLACIER, with the answer shortlisted and every energy simulated; every molecule once."""
    from scipy.optimize import minimize_scalar

    from pipeline.evaluation import catalog
    tabs = []
    for ds in DEV:
        r = pd.read_parquet(WORK / ds / "rows.parquet")
        terms = {v: term_of(ds, v) for v in VARIANTS}
        with_term, _ = readable(ds, r, list(terms.values()))
        m = molecules_table(ds)
        ok = set(m[m.fold.isin(["0", "1", "2", "3", "4"]) & ~m.trained_on & ~m.glacier_seen].index) & with_term
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        t = r[r.simulated.notna() & r.molecule_id.isin(ok)].copy()
        for v in VARIANTS:
            t[v] = terms[v].reindex(t.index)
        t["offset"] = t.score - t.simulated
        t["is_answer"] = [k in acc.get(mm, ()) for mm, k in zip(t.molecule_id, t.key)]
        t = t[t.groupby("molecule_id").is_answer.transform("any")]
        tabs.append(t.assign(dataset=ds))
    t = pd.concat(tabs, ignore_index=True)
    code, uniq = pd.factorize(t.molecule_id)
    n = len(uniq)
    off, ans = t.offset.to_numpy(), t.is_answer.to_numpy().astype(float)

    def mean_lp(c, cos):
        s = off + c * cos
        top = np.full(n, -np.inf)
        np.maximum.at(top, code, s)
        e = np.exp(s - top[code])
        return float(np.mean(np.log(np.bincount(code, e * ans, n)) - np.log(np.bincount(code, e, n))))

    doc = {"rule": cmd_fit.__doc__.replace("\n    ", " "), "molecules": n, "by_dataset": {k: int(v) for k, v in t.groupby("dataset").molecule_id.nunique().items()},
           "variants": {}}
    for v in VARIANTS:
        cos = t[v].to_numpy()
        res = minimize_scalar(lambda c: -mean_lp(c, cos), bounds=(0.0, 80.0), method="bounded", options={"xatol": 1e-3})
        doc["variants"][v] = {"c": round(float(res.x), 3), "mean_log_prob_at_c": round(-float(res.fun), 5), "mean_log_prob_at_17.767": round(mean_lp(17.767, cos), 5),
                              "mean_log_prob_at_0": round(mean_lp(0.0, cos), 5)}
        log(f"{v}: {doc['variants'][v]}")
    (WORK / "fit.json").write_text(json.dumps(doc, indent=1) + "\n")


def cmd_diagnose(a) -> None:
    """GLACIER's own signal under each variant, per dataset: over the molecules whose answer is shortlisted, the answer's
    mean cosine, the others' mean, and the answer's reciprocal rank among the shortlisted rows by the cosine alone; and,
    per kind of stated energy (single low, mid or high; stepped; none), the answer's mean cosine per spectrum at 20, 35
    and 60 eV and merged."""
    from pipeline.evaluation import catalog
    out = {}
    for ds in a.datasets:
        r = pd.read_parquet(WORK / ds / "rows.parquet")
        r = r[r.simulated.notna()]
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r = r.assign(is_answer=[k in acc.get(m, ()) for m, k in zip(r.molecule_id, r.key)])
        r = r[r.groupby("molecule_id").is_answer.transform("any")]
        if ds == "public_natural_products":
            r = r[r.molecule_id.isin(set(json.loads((WORK / "public_sample.json").read_text())["molecules"]))]
        doc = {"molecules": int(r.molecule_id.nunique()), "variants": {}}
        for v in VARIANTS:
            t = r.assign(cos=term_of(ds, v).reindex(r.index))
            t = t[t.groupby("molecule_id").cos.transform(lambda x: x.notna().all())]
            t["rank"] = t.groupby("molecule_id").cos.rank(ascending=False, method="average")
            ans = t[t.is_answer].groupby("molecule_id")["rank"].min()
            doc["variants"][v] = {"answer_mean": round(float(t[t.is_answer].cos.mean()), 4), "others_mean": round(float(t[~t.is_answer].cos.mean()), 4),
                                  "mrr_by_the_cosine_alone": round(float((1 / ans).mean()), 4), "molecules": int(len(ans))}
        cr = pd.read_parquet(WORK / ds / "cosine_rows.parquet")
        cs = pd.read_parquet(WORK / ds / "cosines.parquet")
        cs = cs.merge(cr.reset_index().rename(columns={"index": "row"}), on="row")
        cs["is_answer"] = [k in acc.get(m, ()) for m, k in zip(cs.molecule_id, cs.key)]
        cs = cs[cs.is_answer]

        def kind(e):
            es = [float(x) for x in e.split(";")] if e else []
            return "none" if not es else ("stepped" if len(es) > 1 else ("low (<=27.5 eV)" if es[0] <= 27.5 else ("high (>47.5 eV)" if es[0] > 47.5 else "mid")))
        cs["kind"] = cs.energies.map(kind)
        doc["answer_cosine_by_kind"] = {k: {"spectra": int(len(g)), **{c: round(float(g[c].mean()), 4) for c in ("cos20", "cos35", "cos60", "cos_merged")}}
                                        for k, g in cs.groupby("kind")}
        out[ds] = doc
        log(f"[{ds}] {json.dumps(doc)}")
    (WORK / "diagnose.json").write_text(json.dumps(out, indent=1) + "\n")


def cmd_record(a) -> None:
    """pipeline/results/simulated_feature/energy.json: the build's records of every step, gathered."""
    import subprocess

    from pipeline.glacier.bulk import shard_summary as shards
    rd = lambda f: json.loads(f.read_text()) if f.exists() else None  # noqa: E731
    doc = {"written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                                                                    cwd=Path(__file__).resolve().parents[4]).stdout.strip(),
           "baseline": {"runs": str(BASE), "reading": str(BASE_READING), "set": SET, "c": C_HELD},
           "rows": {ds: rd(WORK / ds / "rows.json") for ds in DATASETS}, "structures": rd(WORK / "structures.json"),
           "public_sample": {"molecules": len((rd(WORK / "public_sample.json") or {}).get("molecules", [])), "rule": (rd(WORK / "public_sample.json") or {}).get("rule")},
           "simulations": {e: rd(WORK / "simulations" / f"MH_{e}eV" / "record.json") or {"held": shards(WORK / "simulations" / f"MH_{e}eV"),
                                                                                       "note": "stopped once CASMI 2017 was held (CASMI 2022 transfer states no energy)"}
                           for e in ("20", "60")},
           "fit": rd(WORK / "fit.json"), "diagnose": rd(WORK / "diagnose.json"),
           "read_development": rd(WORK / "read_development.json"), "read_external": rd(WORK / "read_external.json")}
    out = Path(__file__).resolve().parents[1] / "energy.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"{out}")


C_HELD = 17.767


def cmd_read(a) -> None:
    rng = np.random.default_rng(0)
    datasets = a.datasets or (EXTERNAL if a.external else DEV)
    variants = a.variants or list(VARIANTS)
    fitted = json.loads((WORK / "fit.json").read_text())["variants"] if (WORK / "fit.json").exists() else {}
    base_pm = pd.read_csv(BASE_READING, low_memory=False)
    base_pm = base_pm[base_pm.view == VIEW].set_index(["dataset", "case_id"])
    frames, counts = [], {}
    for ds in datasets:
        r = pd.read_parquet(WORK / ds / "rows.parquet")
        terms = {v: term_of(ds, v) for v in variants}
        with_term, without_term = readable(ds, r, list(terms.values()))
        pop = base_pm.loc[ds]
        if ds == "public_natural_products":
            sample = set(json.loads((WORK / "public_sample.json").read_text())["molecules"])
            mols = with_term & sample
            pop = pop[pop.index.isin(mols)]
        else:
            mols = (with_term | without_term) & set(pop.index)
        term = {v: (terms[v], C_HELD) for v in variants}
        if a.refit:
            term.update({f"{v}@refit": (terms[v], fitted[v]["c"]) for v in variants if v in fitted})
        p = places(ds, term, mols)
        d = pop.join(p, how="left")
        d["read"] = d.index.isin(mols)
        for col in p.columns:  # a molecule not read (no candidates; an energy missing) keeps the baseline's place
            cond = col.rsplit("_", 1)[1]
            d[col] = d[col].where(d.read, d[f"place_{LABEL}_{cond}"])
        d["dataset"] = ds
        frames.append(d)
        counts[ds] = {"molecules": int(len(d)), "read": int(d.read.sum()), "with_the_term_read": int(len(with_term & set(pop.index))),
                      "with_the_term_not_read": int(len((set(r[r.simulated.notna()].molecule_id) - with_term) & set(pop.index)))}
        log(f"[{ds}] {counts[ds]}")
    d = pd.concat(frames)
    d.index.name = "case_id"
    d = d.reset_index().set_index(["dataset", "case_id"])
    names = [c[len("place_"):-len("_nolib")] for c in d.columns if c.startswith("place_") and c.endswith("_nolib") and not c.startswith(f"place_{LABEL}") and not c.startswith("place_formula") and not c.startswith("place_ranker")]
    check = {}  # the 35 eV term recomputed here gives the baseline's places
    for cond in ("nolib", "twins", "noref"):
        x, y = d[f"place_e35_{cond}"], d[f"place_{LABEL}_{cond}"]
        check[cond] = int(((x != y) & ~(x.isna() & y.isna()) & ((x <= CUT) | (y <= CUT))).sum())
    rr = lambda p: (1 / p.where(p <= CUT)).fillna(0)  # noqa: E731

    def ci(x):
        x = np.asarray(x, float)
        b = rng.choice(x, (BOOT, len(x))).mean(1)
        return [round(float(x.mean()), 4), round(float(np.quantile(b, 0.025)), 4), round(float(np.quantile(b, 0.975)), 4)]
    strata = {}
    for ds in datasets:
        g = d.loc[ds]
        if ds == "public_natural_products":
            strata[f"{ds} / never seen, folds 0-4, sample"] = g
        elif ds == "casmi2022_transfer":
            board = (~g.trained_on.astype(bool)) & g.reachable.astype(bool) & (g.n_target_references_surviving.fillna(0) == 0)
            po = g.pubchem_only.fillna(False).astype(bool)
            strata[f"{ds} / never seen, no reference left, annotated answer"] = g[board & ~po]
            strata[f"{ds} / never seen, no reference left, PubChem-only answer"] = g[board & po]
            strata[f"{ds} / never seen, no reference left"] = g[board]
            strata[ds] = g
        else:
            strata[ds] = g
    if not a.external and len(datasets) > 1:
        strata["development, pooled"] = pd.concat([d.loc[ds] for ds in datasets])
    res = {"c_held": C_HELD, "c_refit": {v: fitted[v]["c"] for v in variants if v in fitted} if a.refit else None, "counts": counts,
           "check_places_that_differ_from_the_baseline_within_25": check, "rows": {}}
    for sname, g in strata.items():
        row = {"molecules": int(len(g)), "read": int(g.read.sum())}
        for cond in ("noref", "twins", "nolib"):
            reach = g.reachable.astype(bool)
            b = rr(g[f"place_e35_{cond}"])
            if cond == "twins":
                b = b.where(reach, 0.0)  # board-like: an unreachable molecule scores 0
            row[cond] = {"e35": round(float(b.mean()), 4)}
            for v in names:
                if v == "e35":
                    continue
                x = rr(g[f"place_{v}_{cond}"])
                b_v = b
                if v.endswith("@refit"):  # a refitted variant against the 35 eV term refitted the same way
                    b_v = rr(g[f"place_e35@refit_{cond}"])
                if cond == "twins":
                    x = x.where(reach, 0.0)
                    b_v = b_v.where(reach, 0.0)
                row[cond][v] = {"mrr": round(float(x.mean()), 4), "minus_e35": ci(x - b_v)}
        res["rows"][sname] = row
    tag = "partial" if a.datasets else ("external" if a.external else "development")
    (WORK / f"read_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    d.to_parquet(WORK / f"places_{tag}.parquet")
    for sname, row in res["rows"].items():
        print(f"== {sname}: {row['molecules']} molecules, {row['read']} read")
        for cond in ("noref", "twins", "nolib"):
            print(f"   {cond:6s} e35 {row[cond]['e35']:.4f}  " + "  ".join(f"{v} {x['minus_e35'][0]:+.4f} [{x['minus_e35'][1]:+.3f},{x['minus_e35'][2]:+.3f}]" for v, x in row[cond].items() if v != "e35"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("rows")
    s.add_argument("--datasets", nargs="+", default=list(DATASETS))
    s.add_argument("--processes", type=int, default=8)
    s.add_argument("--keep", type=int, default=KEEP, help="candidates kept per molecule by the stage run (default %(default)s)")
    s.add_argument("--patch-sample", action="store_true", help="Public natural products: replace the sampled molecules' rows from full/ranked.parquet (patch_sample)")
    s = sub.add_parser("structures")
    s.add_argument("--public-sample", type=int, default=300)
    s = sub.add_parser("simulate")
    s.add_argument("--energy", type=float, required=True)
    s.add_argument("--processes", type=int, default=1)
    s = sub.add_parser("cosines")
    s.add_argument("--datasets", nargs="+", default=list(DATASETS))
    sub.add_parser("fit")
    sub.add_parser("record")
    s = sub.add_parser("diagnose")
    s.add_argument("--datasets", nargs="+", default=list(DEV))
    s = sub.add_parser("read")
    s.add_argument("--external", action="store_true", help="CASMI 2022 transfer and CASMI 2017: read once, with the variant chosen on the development folds")
    s.add_argument("--variants", nargs="+", default=None, choices=VARIANTS, help="the variants read (default all; e35, the baseline, always)")
    s.add_argument("--refit", action="store_true", help="also read each variant with its own c (fit.json)")
    s.add_argument("--datasets", nargs="+", default=None, help="a part of the fold's datasets (a preliminary reading; the record is then read_partial.json)")
    a = ap.parse_args()
    if a.cmd == "read" and a.variants and "e35" not in a.variants:
        a.variants = ["e35", *a.variants]
    WORK.mkdir(parents=True, exist_ok=True)
    {"rows": cmd_rows, "structures": cmd_structures, "simulate": cmd_simulate, "cosines": cmd_cosines, "fit": cmd_fit, "diagnose": cmd_diagnose, "read": cmd_read, "record": cmd_record}[a.cmd](a)


if __name__ == "__main__":
    main()
