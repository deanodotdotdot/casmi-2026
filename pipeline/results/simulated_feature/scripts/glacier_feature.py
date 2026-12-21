"""GLACIER's simulated spectrum as a feature of the ranking (13 November 2026; plan: ../README.md, written before any
reading).

The question: when tier 1 of the ranking stage has ordered a molecule's candidates, does adding c times GLACIER's
cosine (the query's spectra against each candidate's simulated [M+H]+ spectrum at 35 eV) put the answer higher, on
molecules that neither the ranker nor GLACIER has seen?

  .venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py structures
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py simulate [--limit N --out DIR]
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py cosines [--datasets ...]
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py fit
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py read            # folds 0 to 4
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/glacier_feature.py read --external # once, at the end

Inputs, never written here: the current pipeline's evaluation runs (build/evaluation_runs_sim67/<dataset>/
up_to_3_spectra/: the isomer stage's candidates, tier 0's three orders and tier 1's library-off order, which holds the
first RUNNER_KEEP candidates of each molecule with their score), the cleaned query spectra of the run it reused
(reading.json `reused_from`), the evaluation build's answers and strata (pipeline/evaluation/catalog.py), and GLACIER's
store of simulations (build/glacier/simulations/MH_35eV/).

  structures  every candidate in a molecule's first RUNNER_KEEP of tier 1 (all six datasets), one row per competition
              key, with whether the store already holds its SMILES. The ones it does not are simulated in this order:
              the candidates of molecules the ranker never saw first, then the rest; datasets CASMI 2022, CASMI 2017,
              Enveda, TIMS Bench, Public NP, GNPS within each; a seeded random order within those, so that a run
              stopped early holds a uniform sample of what it reached. Writes build/simulated_feature/structures.parquet
              and the counts to structures.json.
  simulate    GLACIER over those structures (pipeline/glacier/bulk.py's simulate_list: [M+H]+, 35 eV, QTOF, one
              structure at a time on bulk.THREADS torch threads per worker, the store's own layout), into
              build/simulated_feature/simulations/MH_35eV/ (contract simulations/v1). A rerun continues.
  cosines     per dataset and candidate, the GLACIER cosine: the mean over the molecule's comparable query spectra of
              the archive's matched-peak cosine (pipeline/results/fiora/scripts/fiora_check.py: `peaks_of`, `cosine`,
              FAMILY, copied there from the archive's GLACIER scorer). The [M+H]+ family ([M+H]+, [M+NH4]+, the water
              losses) is compared with the simulation as it is, the negative family ([M-H]-, formate, chloride,
              [M-H2O-H]-) with the simulation moved by -2 protons, each below its compared ion minus 1.5 Da; [M+Na]+
              and [M+K]+ spectra are not compared. A molecule with no comparable spectrum has no cosine (NaN: its order
              is left as it is); a candidate GLACIER could not simulate has cosine 0. Refuses while a candidate has no
              simulation in either store.
  fit         c, the one new weight, by the likelihood tier 1's own weights were fitted with (pipeline/isomer_rank/
              fit.py): the mean log probability of the answer, a softmax of score + c * cosine over the molecule's
              first RUNNER_KEEP candidates. Fitted on the molecules of folds 0 to 4 that neither the ranker nor GLACIER
              has seen, whose answer is among the first RUNNER_KEEP and which have a cosine; every molecule counts
              once. Also fitted without each fold in turn (the readings on the folds are cross-fitted) and per dataset
              (to show whether the datasets agree). Writes fit.json.
  read        tier 1's first RUNNER_KEEP re-ordered by score + c * cosine (ties: tier 1's own order) and set into the
              evaluation runner's assembly (pipeline_readings.orders: tier 0's promoted candidates first under a
              library condition), against tier 1 as it is, paired by molecule. On the folds, each molecule is read with
              the c fitted without its fold. `--external` reads the external-check fold (CASMI 2022 transfer, CASMI 2017
              and the external-check molecules of the other datasets) with the c fitted on all of folds 0 to 4; it is
              read once and refuses to overwrite its record.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.results.fiora.scripts import fiora_check as archive  # noqa: E402  the archive's comparison, copied there

VIEW = "up_to_3_spectra"
DATASETS = ("casmi2022_transfer", "casmi2017", "enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
FOLDS = ("0", "1", "2", "3", "4")
EXTERNAL = "external_check"
RUNS = ROOT / "build" / "evaluation_runs_sim67"
BUILD = ROOT / "build" / "simulated_feature"
RESULTS = ROOT / "pipeline" / "results" / "simulated_feature"
STRUCTURES = BUILD / "structures.parquet"
MAIN_STORE = ROOT / "build" / "glacier" / "simulations" / "MH_35eV"
OWN_STORE = BUILD / "simulations" / "MH_35eV"
COSINES = BUILD / "cosines"
T1 = "isomer_rank_t1_nolib"
ADDUCT, ENERGY = "[M+H]+", 35.0
RUNNER_KEEP = 100  # the candidates the evaluation runner's ranking stage writes per molecule
ORDER_SEED = 0
C_BOUNDS = (-50.0, 200.0)
MIN_STRATUM = 10
READINGS = ("tier1_board_like", "tier1_twins_hidden", "tier1_library_off")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git_commit() -> str | None:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def write_json(doc: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------- pure functions

def comparable(mz, it, precursor_mz, adduct):
    """A query spectrum as GLACIER's simulation is compared with it: (cut, m/z, unit sqrt weights, shift of the
    simulation), or None when its adduct has no comparison ([M+Na]+, [M+K]+) or nothing is left below the cut."""
    p = archive.peaks_of(mz, it, precursor_mz, adduct)
    if p is None:
        return None
    shift = -2 * archive.PROTON if archive.FAMILY[adduct] == "N" else 0.0
    return p[0], p[1], p[2], shift


def candidate_cosine(spectra: list, sim_mz, sim_it) -> float:
    """The mean over a molecule's comparable spectra of the archive's cosine with one simulation (0 for an empty one)."""
    sim_mz, sim_it = np.asarray(sim_mz, np.float64), np.asarray(sim_it, np.float64)
    return float(np.mean([archive.cosine(cut, mz, w, sim_mz + shift, sim_it) for cut, mz, w, shift in spectra]))


def rerank(mol, rank, score, cosine, c) -> np.ndarray:
    """The rows in the new order: by molecule, then score + c * cosine descending, ties by tier 1's rank. A NaN cosine
    (the molecule has no comparable spectrum) counts 0, so its molecule keeps tier 1's order. `c` is a scalar or one
    value per row."""
    s = np.asarray(score, np.float64) + np.asarray(c, np.float64) * np.nan_to_num(np.asarray(cosine, np.float64), nan=0.0)
    return np.lexsort((np.asarray(rank), -s, np.asarray(mol)))


def assemble(t1: dict, promoted: dict) -> dict:
    """Tier 1's order under a library condition, as the evaluation runner builds it (pipeline_readings.orders): the
    condition's promoted candidates first, in their order, then tier 1's library-off order without them."""
    out = {}
    for m, keys in t1.items():
        first = promoted.get(m, [])
        seen = set(first)
        out[m] = first + [k for k in keys if k not in seen]
    return out


def log_prob_answer(mol, score, cosine, is_answer, c: float, n_molecules: int) -> np.ndarray:
    """Per molecule: log of the softmax probability of its accepted answers among its rows, under score + c * cosine."""
    mol = np.asarray(mol, np.int64)
    s = np.asarray(score, np.float64) + c * np.asarray(cosine, np.float64)
    top = np.full(n_molecules, -np.inf)
    np.maximum.at(top, mol, s)
    e = np.exp(s - top[mol])
    total = np.bincount(mol, weights=e, minlength=n_molecules)
    hit = np.bincount(mol, weights=e * np.asarray(is_answer, bool), minlength=n_molecules)
    with np.errstate(divide="ignore"):
        return np.log(hit) - np.log(total)


def fit_c(mol, score, cosine, is_answer, n_molecules: int, bounds=C_BOUNDS) -> dict:
    """The c that maximises the mean log probability of the answer (every molecule once), and that mean at 0 and at c."""
    from scipy.optimize import minimize_scalar
    f = lambda c: -float(np.mean(log_prob_answer(mol, score, cosine, is_answer, c, n_molecules)))  # noqa: E731
    r = minimize_scalar(f, bounds=bounds, method="bounded", options={"xatol": 1e-4})
    c = float(r.x)
    edge = min(abs(c - bounds[0]), abs(c - bounds[1])) < 1e-2
    return {"c": round(c, 4), "at_bound": bool(edge), "molecules": int(n_molecules), "mean_log_prob_at_0": round(-f(0.0), 5), "mean_log_prob_at_c": round(-f(c), 5)}


# ------------------------------------------------------------------------------------------------- the runs' tables

def run_dir(dataset: str, runs: Path = RUNS) -> Path:
    return runs / dataset / VIEW


def spectra_dir(dataset: str, runs: Path = RUNS) -> Path:
    """The cleaned query spectra the run read: its own, or those of the run it reused."""
    rd = run_dir(dataset, runs)
    if (rd / "spectra" / "spectra.parquet").exists():
        return rd / "spectra"
    base = json.loads((rd / "reading.json").read_text()).get("reused_from")
    if not base or not (Path(base) / "spectra" / "spectra.parquet").exists():
        raise SystemExit(f"{rd}: no spectra and no reused run with spectra")
    return Path(base) / "spectra"


def molecules(dataset: str, runs: Path = RUNS) -> pd.DataFrame:
    """The run's per-molecule table with the strata this experiment reads (pipeline_summary.py's rules)."""
    d = pd.read_parquet(run_dir(dataset, runs) / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["glacier_seen"] = d.in_massspecgym_any_split.fillna(False).astype(bool)  # GLACIER's checkpoint was trained on MassSpecGym; every split counts
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["board_stratum"] = ~d.trained_on & ~d.glacier_seen & d.reachable & d.no_reference_left
    d["fold"] = d.fold.astype(str)
    return d


def first_keep(dataset: str, runs: Path = RUNS) -> pd.DataFrame:
    return pq.read_table(run_dir(dataset, runs) / T1 / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "score"]).to_pandas()


def store_rows(directory: Path, smiles=None, columns=("smiles", "glacier_smiles", "mz", "intensity")) -> pd.DataFrame:
    """The store's rows (those whose SMILES is in `smiles`, when given)."""
    parts = []
    for p in sorted(directory.glob("part-*.parquet")):
        t = pq.read_table(p, columns=list(columns))
        if smiles is not None:
            t = t.filter(pc.is_in(t["smiles"], value_set=pa.array(list(smiles), pa.string()).cast(t["smiles"].type)))
        parts.append(t.to_pandas())
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(columns))


# ------------------------------------------------------------------------------------------------- structures

def cmd_structures(a) -> None:
    runs = Path(a.runs)
    tabs, per = [], {}
    for i, ds in enumerate(DATASETS):
        m = molecules(ds, runs)
        r = first_keep(ds, runs)[["molecule_id", "key", "smiles"]]
        r["priority"] = np.where(r.molecule_id.map(m.trained_on).fillna(True).astype(bool), 1, 0)  # 0: the ranker never saw the molecule
        r["dataset_order"] = i
        per[ds] = {"molecules": int(r.molecule_id.nunique()), "rows": int(len(r)), "structures": int(r.key.nunique())}
        tabs.append(r)
    r = pd.concat(tabs, ignore_index=True)
    if r.groupby("key").smiles.nunique().max() > 1:
        raise RuntimeError("a competition key with two SMILES among the candidates: the index files one structure per key")
    r = r.sort_values(["priority", "dataset_order"], kind="stable").drop_duplicates("key")
    held = set(store_rows(MAIN_STORE, columns=("smiles",)).smiles)
    r["in_main_store"] = r.smiles.isin(held)
    rng = np.random.default_rng(ORDER_SEED)
    r["shuffle"] = rng.permutation(len(r))
    r = r.sort_values(["priority", "dataset_order", "shuffle"], kind="stable").reset_index(drop=True)
    r["order"] = np.arange(len(r))
    BUILD.mkdir(parents=True, exist_ok=True)
    r[["key", "smiles", "priority", "dataset_order", "in_main_store", "order"]].to_parquet(STRUCTURES, index=False)
    by_key = r.set_index("key").in_main_store
    for ds, t in zip(DATASETS, tabs):
        keys = t.key.drop_duplicates()
        per[ds]["in_main_store"] = int(by_key.reindex(keys).sum())
        per[ds]["to_simulate"] = per[ds]["structures"] - per[ds]["in_main_store"]
    doc = {"written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "runs": str(runs), "keep": RUNNER_KEEP,
           "main_store": str(MAIN_STORE.relative_to(ROOT)), "structures": int(len(r)), "in_main_store": int(r.in_main_store.sum()),
           "to_simulate": int((~r.in_main_store).sum()),
           "to_simulate_by_priority": {"ranker_never_saw_the_molecule": int(((r.priority == 0) & ~r.in_main_store).sum()),
                                       "the_rest": int(((r.priority == 1) & ~r.in_main_store).sum())},
           "by_dataset": per}
    write_json(doc, RESULTS / "structures.json")
    log(f"wrote {STRUCTURES}: {doc['structures']:,} structures, {doc['in_main_store']:,} in the store, {doc['to_simulate']:,} to simulate "
        f"({doc['to_simulate_by_priority']})")


# ------------------------------------------------------------------------------------------------- simulate

def cmd_simulate(a) -> None:
    import torch
    from pipeline.glacier import CHECKPOINT, CHECKPOINT_SHA256, STORE_TOP
    from pipeline.glacier import bulk
    if bulk.sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise SystemExit(f"{CHECKPOINT}: not the release checkpoint (run pipeline/glacier/bulk.py install)")
    s = pd.read_parquet(STRUCTURES).sort_values("order")
    s = s[~s.in_main_store]
    if a.limit:
        s = s.head(a.limit)
    threads = bulk.THREADS
    cpus = len(os.sched_getaffinity(0))
    processes = a.processes or max(1, cpus // threads)
    out = Path(a.out) if a.out else OWN_STORE
    run = bulk.simulate_list(s.key.tolist(), s.smiles.tolist(), ADDUCT, ENERGY, out, processes, threads)
    held = bulk.shard_summary(out)
    doc = {"contract": bulk.CONTRACT, "written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "adduct": ADDUCT, "energy_ev": ENERGY,
           "instrument": bulk.INSTRUMENT, "store_top": STORE_TOP, "structures": {"path": str(STRUCTURES.relative_to(ROOT)), "rows_read": int(len(s))},
           "checkpoint_sha256": CHECKPOINT_SHA256, "layout": {"processes": processes, "torch_threads": threads, "batch": 1, "chunk": bulk.CHUNK},
           "torch": torch.__version__, "this_run": run, "held": held, "complete": held["rows"] >= len(s)}
    write_json(doc, out / "record.json")
    if not a.out and not a.limit:
        write_json(doc, RESULTS / "simulate.json")
    log(f"{out}: {held} ({run['seconds']} s)")


# ------------------------------------------------------------------------------------------------- cosines

_SPECTRA: dict = {}
_SIMS: dict = {}


def _cosine_chunk(task: list) -> list:
    """[(molecule_id, [(rank, key, smiles, score), ...]), ...] -> rows, read against the forked globals."""
    rows = []
    for m, cands in task:
        sps = _SPECTRA.get(m, [])
        for rank, key, smiles, score in cands:
            mz, it, ok = _SIMS[smiles]
            g = candidate_cosine(sps, mz, it) if sps else np.nan
            rows.append((m, rank, key, score, g, ok, len(sps)))
    return rows


def cmd_cosines(a) -> None:
    global _SPECTRA, _SIMS
    runs = Path(a.runs)
    COSINES.mkdir(parents=True, exist_ok=True)
    for ds in a.datasets:
        t0 = time.time()
        r = first_keep(ds, runs)
        need = pd.Series(r.smiles.unique())
        sims = store_rows(MAIN_STORE, need)
        own = store_rows(OWN_STORE, need[~need.isin(set(sims.smiles))]) if OWN_STORE.exists() else sims.iloc[:0]
        sims = pd.concat([sims, own], ignore_index=True).drop_duplicates("smiles")
        missing = int((~need.isin(set(sims.smiles))).sum())
        if missing:
            raise SystemExit(f"{ds}: {missing:,} of {len(need):,} candidates have no simulation in {MAIN_STORE} or {OWN_STORE}; run `simulate` first")
        _SIMS = {s: (np.asarray(mz, np.float64), np.asarray(it, np.float64), isinstance(g, str))  # glacier_smiles is null when GLACIER simulated nothing
                 for s, g, mz, it in zip(sims.smiles, sims.glacier_smiles, sims.mz, sims.intensity)}
        del sims, own
        sp = pq.read_table(spectra_dir(ds, runs) / "spectra.parquet", columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
        _SPECTRA = {}
        for m, mz, it, prec, ad in zip(sp.molecule_id, sp.ms2_mzs, sp.ms2_normalized_intensities, sp.precursor_mz, sp.adduct):
            c = comparable(mz, it, prec, ad)
            if c is not None:
                _SPECTRA.setdefault(m, []).append(c)
        groups = [(m, list(zip(g["rank"], g.key, g.smiles, g.score))) for m, g in r.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)]
        tasks = [groups[i:i + 50] for i in range(0, len(groups), 50)]
        processes = min(a.processes, max(1, len(tasks)))
        if processes > 1:
            with mp.get_context("fork").Pool(processes) as pool:  # the workers read the two tables above, copied on write
                rows = [row for part in pool.imap(_cosine_chunk, tasks, chunksize=1) for row in part]
        else:
            rows = [row for task in tasks for row in _cosine_chunk(task)]
        out = pd.DataFrame(rows, columns=["molecule_id", "rank", "key", "score", "glacier", "simulated", "n_compared"])
        out.to_parquet(COSINES / f"{ds}.parquet", index=False)
        log(f"{ds}: {len(out):,} candidates of {len(groups):,} molecules; {out.groupby('molecule_id').n_compared.first().gt(0).mean():.3f} of the molecules "
            f"with a comparable spectrum; {(~out.simulated).sum():,} candidates GLACIER could not simulate; {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------- fit

def table(datasets, runs: Path = RUNS) -> pd.DataFrame:
    """Every dataset's first-RUNNER_KEEP rows with the GLACIER cosine, whether the row is an accepted answer, and its
    molecule's strata."""
    from pipeline.evaluation import catalog
    tabs = []
    for ds in datasets:
        p = COSINES / f"{ds}.parquet"
        if not p.exists():
            raise SystemExit(f"{p}: run `cosines` first")
        r = pd.read_parquet(p)
        m = molecules(ds, runs)
        acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
        r["is_answer"] = [k in acc.get(x, ()) for x, k in zip(r.molecule_id, r.key)]
        r["dataset"] = ds
        r = r.join(m[["fold", "trained_on", "glacier_seen", "reachable", "board_stratum"]], on="molecule_id")
        tabs.append(r)
    return pd.concat(tabs, ignore_index=True)


def fit_rows(t: pd.DataFrame) -> pd.DataFrame:
    """The fit's molecules: folds 0 to 4, seen by neither model, the answer among the rows, a comparable spectrum."""
    has_answer = t.groupby("molecule_id").is_answer.transform("any")
    return t[t.fold.isin(FOLDS) & ~t.trained_on & ~t.glacier_seen & has_answer & (t.n_compared > 0)]


def fit_on(t: pd.DataFrame) -> dict:
    code, uniq = pd.factorize(t.molecule_id)
    return fit_c(code, t.score.to_numpy(), t.glacier.to_numpy(), t.is_answer.to_numpy(), len(uniq))


def cmd_fit(a) -> None:
    t = fit_rows(table(DATASETS, Path(a.runs)))
    doc = {"written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "runs": str(a.runs),
           "rule": "c maximises the mean log probability of the answer under a softmax of score + c * glacier over each molecule's first "
                   f"{RUNNER_KEEP} tier-1 candidates; molecules of folds 0 to 4 seen by neither the ranker nor GLACIER, with the answer among those "
                   "candidates and a comparable spectrum; every molecule once",
           "bounds": list(C_BOUNDS), "all_folds": fit_on(t), "without_fold": {}, "by_dataset": {}, "molecules_by_dataset": {}}
    for f in FOLDS:
        doc["without_fold"][f] = fit_on(t[t.fold != f])
    for ds, g in t.groupby("dataset"):
        doc["molecules_by_dataset"][ds] = int(g.molecule_id.nunique())
        if g.molecule_id.nunique() >= MIN_STRATUM:
            doc["by_dataset"][ds] = fit_on(g)
    write_json(doc, RESULTS / "fit.json")
    log(json.dumps({"all_folds": doc["all_folds"], "without_fold": {k: v["c"] for k, v in doc["without_fold"].items()},
                    "by_dataset": {k: v["c"] for k, v in doc["by_dataset"].items()}}))


# ------------------------------------------------------------------------------------------------- read

def orders_with(dataset: str, t: pd.DataFrame, c_per_row, runs: Path = RUNS) -> tuple[dict, dict]:
    """(the runner's orders as they are, the same with tier 1's library-off order re-ranked by score + c * glacier)."""
    from pipeline.results.evaluation.scripts import pipeline_readings as readings
    out = run_dir(dataset, runs)
    base = readings.orders(out, **readings.OLD_NAMES)  # the evaluation runs of 12 November 2026, named by tier
    rows = t.iloc[rerank(pd.factorize(t.molecule_id)[0], t["rank"].to_numpy(), t.score.to_numpy(), t.glacier.to_numpy(), c_per_row)]
    t1 = {m: g.key.tolist() for m, g in rows.groupby("molecule_id", sort=False)}
    new = dict(base)
    new["t1_nolib"] = {m: t1.get(m, ks) for m, ks in base["t1_nolib"].items()}
    for cond in ("twins", "noref"):
        r = readings.ranked(out, f"t0_{cond}")
        r = r[r.promoted].sort_values(["molecule_id", "rank"])
        promoted = {m: g.key.tolist() for m, g in r.groupby("molecule_id", sort=False)}
        new[f"t1_{cond}"] = assemble(new["t1_nolib"], promoted)
    return base, new


def strata_of(d: pd.DataFrame) -> dict:
    s = {"all": np.ones(len(d), bool),
         "ranker_never_saw": ~d.trained_on.to_numpy(bool),
         "glacier_never_saw": ~d.glacier_seen.to_numpy(bool),
         "neither_saw": ~d.trained_on.to_numpy(bool) & ~d.glacier_seen.to_numpy(bool),
         "board_stratum": d.board_stratum.to_numpy(bool),
         "glacier_saw": d.glacier_seen.to_numpy(bool),
         "pubchem_only": d.pubchem_only.fillna(False).to_numpy(bool),
         "annotated": ~d.pubchem_only.fillna(False).to_numpy(bool)}
    for p in ("positive_only", "negative_only", "both_polarities"):
        s[p] = d.polarity.to_numpy(object) == p
    return {k: v for k, v in s.items() if v.sum() >= MIN_STRATUM} | {"all": s["all"]}


def cmd_read(a) -> None:
    from pipeline.results.evaluation.scripts import pipeline_readings as readings
    from pipeline.results.simulated_finetune.scripts import compare_checkpoints as cc
    runs = Path(a.runs)
    fit = json.loads((RESULTS / "fit.json").read_text())
    target = RESULTS / ("readings_external.json" if a.external else "readings_folds.json")
    if a.external and target.exists():
        raise SystemExit(f"{target} exists: the external check is read once (pipeline/README.md, AGENTS.md)")
    t = table(DATASETS, runs)
    keep = t.fold.eq(EXTERNAL) if a.external else t.fold.isin(FOLDS)
    c_row = np.where(t.fold.eq(EXTERNAL), fit["all_folds"]["c"], t.fold.map({f: v["c"] for f, v in fit["without_fold"].items()}).fillna(np.nan))
    doc = {"written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "runs": str(runs), "external": bool(a.external),
           "c": fit["all_folds"]["c"] if a.external else {f: v["c"] for f, v in fit["without_fold"].items()}, "datasets": {}}
    per = []
    for ds in DATASETS:
        sel = (t.dataset == ds) & keep
        if not sel.any():
            continue
        td = t[sel]
        base, new = orders_with(ds, td, c_row[sel.to_numpy()], runs)
        out = run_dir(ds, runs)
        sp = spectra_dir(ds, runs)
        d0 = readings.per_molecule(ds, out, base, sp)
        d1 = readings.per_molecule(ds, out, new, sp)
        stored = pd.read_parquet(out / "per_molecule.parquet")
        for col in [f"place_{x}" for x in base]:  # the base read here is the run's own reading
            if not d0[col].equals(stored[col].reindex(d0.index)):
                raise RuntimeError(f"{ds}: {col} read here differs from {out / 'per_molecule.parquet'}")
        m = molecules(ds, runs)
        ads = pq.read_table(sp / "spectra.parquet", columns=["molecule_id", "adduct"]).to_pandas().groupby("molecule_id").adduct.agg(list)
        d = d0.join(m[["trained_on", "glacier_seen", "board_stratum"]]).assign(reachable=m.reachable)
        d["polarity"] = [cc.polarity_of(ads.get(x, [])) for x in d.index]
        d = d[d.index.isin(m.index[m.fold.eq(EXTERNAL) if a.external else m.fold.isin(FOLDS)])]  # every molecule of the read, as the standard page counts them
        d1 = d1.reindex(d.index)
        st = strata_of(d)
        doc["datasets"][ds] = {}
        for name, mask in st.items():
            doc["datasets"][ds][name] = {"molecules": int(mask.sum())}
            for reading in READINGS:
                base_rr, base_hit = cc.reading_values(d[mask], reading)
                new_rr, new_hit = cc.reading_values(d[mask].assign(**{c: d1[c][mask] for c in d1.columns if c.startswith("place_")}), reading)
                doc["datasets"][ds][name][reading] = {
                    "mrr@25": cc.paired_bootstrap({"tier1": base_rr, "glacier": new_rr}, "tier1"),
                    "hit@25": cc.paired_bootstrap({"tier1": base_hit, "glacier": new_hit}, "tier1")}
        keep_cols = ["place_t1_nolib", "place_t1_twins", "place_t1_noref"]
        per.append(d[["trained_on", "glacier_seen", "board_stratum", "reachable", "polarity", *keep_cols]].assign(dataset=ds)
                   .join(d1[keep_cols].add_suffix("_glacier")))
        b = doc["datasets"][ds]["all"]["tier1_board_like"]["mrr@25"]
        log(f"{ds}: {int(d.shape[0]):,} molecules; board-like MRR@25 {b['checkpoints']['tier1']['mean']} -> {b['checkpoints']['glacier']['mean']} "
            f"({b['minus_base']['glacier']['mean']:+.4f} {b['minus_base']['glacier']['interval']})")
    BUILD.mkdir(parents=True, exist_ok=True)
    pd.concat(per).to_parquet(BUILD / f"per_molecule_{'external' if a.external else 'folds'}.parquet")
    write_json(doc, target)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RUNS), help="the evaluation runs (default %(default)s)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("structures")
    s = sub.add_parser("simulate")
    s.add_argument("--limit", type=int, default=0, help="a trial: the first N structures only")
    s.add_argument("--out", default=None, help="a trial's directory (default the experiment's store)")
    s.add_argument("--processes", type=int, default=0, help="worker processes (default: usable CPUs // bulk.THREADS, the store's layout)")
    c = sub.add_parser("cosines")
    c.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    c.add_argument("--processes", type=int, default=16)
    sub.add_parser("fit")
    r = sub.add_parser("read")
    r.add_argument("--external", action="store_true", help="the external-check fold, once, with c fitted on all of folds 0 to 4")
    a = ap.parse_args()
    {"structures": cmd_structures, "simulate": cmd_simulate, "cosines": cmd_cosines, "fit": cmd_fit, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
