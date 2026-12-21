"""Ranker checkpoints compared on the evaluation datasets: tier 1 of the ranking stage with each checkpoint, and the
checkpoint's cosine alone, read per molecule and set side by side with paired bootstrap differences.

  .venv/bin/python -I pipeline/results/simulated_finetune/scripts/compare_checkpoints.py \
      --checkpoint final30=build/isomer_rank/ranker/final30.pt \
      --checkpoint real60=build/simulated_finetune/checkpoints/real60/best.pt \
      --checkpoint sim50=build/simulated_finetune/checkpoints/sim50/best.pt \
      --base real60 [--datasets casmi2022_transfer ...] [--processes N] [--jobs 2] [--out DIR] [--summary DIR]

--datasets defaults to the four small sets (CASMI 2022, CASMI 2017, Enveda, TIMS Bench: about 3 to 5 minutes a
checkpoint). public_natural_products and gnps_timstof_stress are read when named; together they take over 30 minutes
a checkpoint (the evaluation runs: 9 and 25 minutes on 16 threads), and most of their molecules trained final30.

The stages before the ranking are not run again: every dataset's spectra, formulas, isomers and tier-0 outputs are
read from build/evaluation_runs/<dataset>/up_to_3_spectra/ (pipeline/results/evaluation/scripts/pipeline_readings.py),
which this script never writes. Per checkpoint and dataset:

  1. The ranking stage in tier 1, library off, the shipped weights (a, lambda, b of weights.py TIER1, fitted for the shipped ranker), over the
     evaluation run's candidates and spectra, into <out>/<name>/<dataset>/isomer_rank_t1_nolib/, with --keep set to the
     largest candidate count of the dataset so that every candidate is written. `stage.py --ranker` refuses a
     checkpoint other than final30 (its SHA-256 is checked against the shipped weights), so the stage is called as
     `stage.run(..., ranker=contrastive.Ranker(path))`: a loaded ranker is used as given. Nothing else differs from
     the command line. checkpoint.json beside the output records the checkpoint's SHA-256; a rerun with the same file
     skips the stage. --jobs runs go at once (largest datasets first), each in a child process with --processes / --jobs
     torch threads and fingerprint processes: one run gains little beyond about 16 threads (CASMI 2022: 111 s on 16, 106
     s on 32), and the outputs do not depend on the thread count (final30 on 32 threads wrote the 16-thread evaluation
     run's scores bit for bit).
  2. Tier 1, read as the evaluation runner reads it: its `orders` and `per_molecule`, imported, with tier 1's
     library-off order read from this run cut to the first 100 (what the runner's stage wrote). So "twins hidden" is
     tier 0's promoted candidates under that condition followed by this checkpoint's tier-1 order, and board-like is
     twins hidden with a molecule whose structure is known only through the libraries scored 0.
  3. The ranker alone: every candidate of the molecule (all its formulas, each key once, as the stage keeps them)
     ordered by the checkpoint's cosine only. The stage's `spectral` column is b * cosine with one b for every row, so
     its order is the cosine's. The place of the first accepted answer is 1 + the number of other candidates whose
     cosine is at least the best answer's: a tie is broken against the answer. A molecule whose candidates have no
     cosine (none of its spectra has a finite embedding; the stage scores it as tier 0) has no place.

Strata, per molecule: final30's exposure (`trained_on` of the committed
pipeline/results/evaluation/pipeline_readings/per_molecule.csv); whether any accepted answer key of the molecule
(answers.parquet, `metric_key`: what the runner scores) is in build/glacier/structures.parquet, the structures that have
a simulated spectrum; the polarity of the query spectra the stage reads in the view (adducts the stage knows);
PubChem-only or annotated, and the PubMed stratum (both from the committed CSV). A stratum with fewer than 10 molecules
is skipped.

Writes <out>/per_molecule.parquet (one row per dataset, molecule and checkpoint) and <summary>/comparison.json and
comparison.md. MRR@25 and hit@25; 95 % intervals from 2,000 bootstrap resamples over molecules (seed 0, percentiles 2.5
and 97.5), one set of resamples per dataset, reading and stratum, shared by every checkpoint so that the differences
against --base are paired by molecule. Nothing is fitted or tuned here.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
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

from pipeline.results.evaluation.scripts import pipeline_readings as readings  # noqa: E402

VIEW = "up_to_3_spectra"
DATASETS = ("casmi2022_transfer", "casmi2017", "enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
DEFAULT_DATASETS = DATASETS[:4]  # the two large sets take over 30 minutes a checkpoint (Public NP 9 to 24 min, GNPS 25 to 60): named when wanted
YARDSTICK = "casmi2022_transfer"
RUNS = ROOT / "build" / "evaluation_runs"
OUT = ROOT / "build" / "simulated_finetune" / "eval"
SUMMARY = ROOT / "pipeline" / "results" / "simulated_finetune"
COMMITTED = ROOT / "pipeline" / "results" / "evaluation" / "pipeline_readings" / "per_molecule.csv"
SIMULATED_LIST = ROOT / "build" / "glacier" / "structures.parquet"
STAGE_DIR = "isomer_rank_t1_nolib"
MARKER = "checkpoint.json"
JOBS = 2
RUNNER_KEEP = 100  # what the evaluation runner's stage wrote; tier 1's orders are read cut to it
CUT = 25
BOOT, SEED, PERCENTILES = 2000, 0, (2.5, 97.5)
MIN_STRATUM = 10
PM = ("0", "1-9", "10-99", "100+")
READINGS = {
    "tier1_board_like": "tier 1, the query's own library twins hidden, a molecule whose structure is known only through the libraries scored 0",
    "tier1_twins_hidden": "tier 1, the query's own library twins hidden (tier 0's promoted candidates first, then tier 1's library-off order)",
    "tier1_library_off": "tier 1, library rule off",
    "ranker_alone": "every candidate ordered by the checkpoint's cosine alone (no prior, no formula term, no library rule); ties against the answer",
}
READING_NAMES = {"tier1_board_like": "tier 1 board-like", "tier1_twins_hidden": "tier 1, twins hidden", "tier1_library_off": "tier 1, library off",
                 "ranker_alone": "ranker alone"}
STRATA = {
    "all": "every molecule of the dataset (the evaluation runner's primary denominator)",
    "final30_never_seen": "final30 was not trained on the molecule (trained_on false in the committed per_molecule.csv)",
    "final30_trained_on": "final30 was trained on the molecule",
    "in_simulated_list": "an accepted answer key of the molecule is in build/glacier/structures.parquet (it has a simulated spectrum)",
    "not_in_simulated_list": "no accepted answer key of the molecule is in build/glacier/structures.parquet",
    "never_seen_in_simulated_list": "final30 never saw it, and an answer key is in the simulated list",
    "never_seen_not_in_simulated_list": "final30 never saw it, and no answer key is in the simulated list",
    "positive_only": "every query spectrum the stage reads is a positive ion",
    "negative_only": "every query spectrum the stage reads is a negative ion",
    "both_polarities": "the query spectra the stage reads hold both polarities",
    "pubchem_only": "the answer is PubChem-only (pubchem_only in the committed per_molecule.csv: the evaluation build's flag)",
    "annotated": "the answer is not PubChem-only",
    "in_isomer_list": "an accepted answer key of the molecule is among the isomer experiment's PubChem-only isomers (--isomers: source pubchem_only)",
    "isomer_formula_answer_not_listed": "an answer's formula has isomers in that list, but no answer key is among them",
    "no_isomer_formula": "no answer's formula has an isomer in that list",
    **{f"pubmed_{p}": f"the answer has {p} PubMed records" for p in PM},
}


# ---------------------------------------------------------------------------------------------- pure functions

SCRIPT_LINK = "scripts/compare_checkpoints.py"  # from the summary's folder; main() sets it for another folder


def shipped_ranker() -> str:
    """The ranker the shipped `ranker` set was fitted for (weights.py, its ranker_file; final30 when unnamed)."""
    from pipeline.isomer_rank.combiner import BASE, resolve
    return Path(resolve(BASE).get("ranker_file") or "final30.pt").stem


def reciprocal_rank(place) -> np.ndarray:
    """1 / place within the first CUT, else 0 (a missing place is 0)."""
    p = np.asarray(place, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p <= CUT, 1.0 / p, 0.0)


def hit(place) -> np.ndarray:
    return (np.asarray(place, np.float64) <= CUT).astype(np.float64)


def reading_values(d: pd.DataFrame, reading: str) -> tuple[np.ndarray, np.ndarray]:
    """(reciprocal rank, hit) per molecule of `d` under a reading (READINGS)."""
    if reading == "tier1_board_like":
        reach = d.reachable.to_numpy(bool)
        return reciprocal_rank(d.place_t1_twins) * reach, hit(d.place_t1_twins) * reach
    col = {"tier1_twins_hidden": "place_t1_twins", "tier1_library_off": "place_t1_nolib", "ranker_alone": "place_ranker_alone"}[reading]
    return reciprocal_rank(d[col]), hit(d[col])


def answer_places(mol: np.ndarray, score: np.ndarray, is_answer: np.ndarray, n_molecules: int) -> tuple[np.ndarray, np.ndarray]:
    """Per molecule code: the place of the first accepted answer when its candidates are ordered by `score`
    descending, and the number of other candidates tied with it. The place is 1 + the number of non-answer candidates
    whose score is at least the best answer's (a tie is broken against the answer, so a model that gives every
    candidate the same score earns the worst place, never the best). NaN without an answer among the candidates, or
    when any of the molecule's scores is NaN (no cosine)."""
    mol = np.asarray(mol, np.int64)
    score = np.asarray(score, np.float64)
    is_answer = np.asarray(is_answer, bool)
    best = np.full(n_molecules, -np.inf)
    with np.errstate(invalid="ignore"):  # a NaN score (no cosine) makes its molecule's best NaN; such a molecule gets no place below
        np.maximum.at(best, mol[is_answer], score[is_answer])
    has = np.bincount(mol[is_answer], minlength=n_molecules) > 0
    no_score = np.bincount(mol[np.isnan(score)], minlength=n_molecules) > 0
    b = best[mol]
    above = ~is_answer & (score >= b)
    tied = ~is_answer & (score == b)
    place = 1.0 + np.bincount(mol, weights=above, minlength=n_molecules)
    ok = has & ~no_score
    return np.where(ok, place, np.nan), np.where(ok, np.bincount(mol, weights=tied, minlength=n_molecules), 0).astype(np.int64)


def polarity_of(adducts) -> str:
    """positive_only, negative_only, both_polarities, or none, from the canonical adducts of a molecule's spectra;
    an adduct the stage does not know (clean.adducts.ADDUCTS) is left out, as the stage leaves its spectrum out."""
    from clean.adducts import ADDUCTS, polarity
    p = {polarity(a) for a in adducts if a in ADDUCTS}
    if p == {"positive"}:
        return "positive_only"
    if p == {"negative"}:
        return "negative_only"
    return "both_polarities" if p else "none"


def in_list(accepted: dict, listed) -> dict:
    """{case: any accepted answer key of the case is in `listed`}."""
    listed = set(listed)
    return {c: bool(set(keys) & listed) for c, keys in accepted.items()}


def strata(d: pd.DataFrame) -> dict:
    """{stratum: boolean mask over the rows of `d`} for the strata whose columns `d` has (STRATA)."""
    n = len(d)
    out = {"all": np.ones(n, bool)}
    if "trained_on" in d:
        t = d.trained_on.to_numpy(bool)
        out["final30_never_seen"], out["final30_trained_on"] = ~t, t
    if "in_simulated_list" in d:
        s = d.in_simulated_list.to_numpy(bool)
        out["in_simulated_list"], out["not_in_simulated_list"] = s, ~s
        if "trained_on" in d:
            out["never_seen_in_simulated_list"], out["never_seen_not_in_simulated_list"] = ~t & s, ~t & ~s
    if "in_isomer_list" in d:
        i, f = d.in_isomer_list.to_numpy(bool), d.isomer_formula.to_numpy(bool)
        out["in_isomer_list"], out["isomer_formula_answer_not_listed"], out["no_isomer_formula"] = i, f & ~i, ~f
    if "polarity" in d:
        for p in ("positive_only", "negative_only", "both_polarities"):
            out[p] = d.polarity.to_numpy(object) == p
    if "pubchem_only" in d:
        q = d.pubchem_only.to_numpy(bool)
        out["pubchem_only"], out["annotated"] = q, ~q
    if "pm" in d:
        for p in PM:
            out[f"pubmed_{p}"] = d.pm.astype(str).to_numpy(object) == p
    return out


def summarise(x: np.ndarray, resampled: np.ndarray) -> dict:
    lo, hi = np.percentile(resampled, PERCENTILES)
    return {"mean": round(float(x.mean()), 4), "interval": [round(float(lo), 4), round(float(hi), 4)]}


def paired_bootstrap(values: dict, base: str | None, resamples: int = BOOT, seed: int = SEED) -> dict:
    """values: {checkpoint: per-molecule values, all aligned on the same molecules}. One set of `resamples` resamples
    of the molecules (seed `seed`) is drawn and used for every checkpoint and every difference, so a difference is
    paired by molecule. Returns {"checkpoints": {name: {mean, interval}}, "minus_base": {name: {mean, interval}}}."""
    arrays = {k: np.asarray(v, np.float64) for k, v in values.items()}
    n = len(next(iter(arrays.values())))
    if any(len(a) != n for a in arrays.values()):
        raise ValueError("every checkpoint's values must cover the same molecules")
    idx = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    out = {"checkpoints": {k: summarise(a, a[idx].mean(1)) for k, a in arrays.items()}, "minus_base": {}}
    if base is not None:
        for k, a in arrays.items():
            if k != base:
                diff = a - arrays[base]
                out["minus_base"][k] = summarise(diff, diff[idx].mean(1))
    return out


# ------------------------------------------------------------------------------------------------- the runs

def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)


def keep_all(src: Path) -> int:
    """The largest candidate count of a molecule: --keep that writes every candidate."""
    m = pq.read_table(src / "formula_to_isomer" / "molecules.parquet", columns=["n_candidates"]).column(0).to_numpy()
    return max(int(np.nanmax(m)) if len(m) else 1, RUNNER_KEEP)


def tier1_weights() -> dict:
    """The shipped tier-1 weights every checkpoint is read with (a, lambda, b, q): a stage run made with others is stale."""
    from pipeline.isomer_rank.combiner import BASE, resolve
    return {k: resolve(BASE).get(k) for k in ("a", "lambda", "b", "q")}


def done(run_dir: Path, digest: str) -> bool:
    """The stage's output of this checkpoint file, with the shipped tier-1 weights of now, is complete in `run_dir`."""
    marker, record = run_dir / MARKER, run_dir / STAGE_DIR / "record.json"
    if not (marker.exists() and record.exists()):
        return False
    rec, m = json.loads(record.read_text()), json.loads(marker.read_text())
    return m.get("sha256") == digest and (rec["input"].get("ranker") or {}).get("sha256") == digest and m.get("weights") == tier1_weights()


def run_stage(name: str, path: Path, digest: str, dataset: str, src: Path, run_dir: Path, ranker_box: dict, processes: int, log) -> dict:
    """Tier 1, library off, every candidate kept, with the checkpoint at `path` (loaded once per checkpoint into
    ranker_box). Returns the marker written beside the output."""
    from pipeline.isomer_rank import contrastive, stage
    (run_dir / MARKER).unlink(missing_ok=True)
    if "ranker" not in ranker_box:
        ranker_box["ranker"] = contrastive.Ranker(path, threads=processes, log=log)  # no expected SHA-256: the point is another checkpoint
    r = ranker_box["ranker"]
    if r.sha256 != digest:
        raise RuntimeError(f"{path} changed while it was being read (SHA-256 {r.sha256[:12]}... against {digest[:12]}...)")
    keep = keep_all(src)
    t0 = time.time()
    rec = stage.run(src / "formula_to_isomer", src / "spectra", run_dir / STAGE_DIR, reference=None, weights="ranker", ranker=r, keep=keep,
                    threads=processes, processes=processes, log=log)
    marker = {"checkpoint": name, "path": str(path), "sha256": digest, "weights": tier1_weights(), "dataset": dataset, "view": VIEW, "evaluation_run": str(src), "keep": keep,
              "processes": processes, "stage_seconds": rec["timing_s"]["total"], "wall_seconds": round(time.time() - t0, 1),
              "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / MARKER).write_text(json.dumps(marker, indent=1) + "\n")
    return marker


def stage_runs(paths: dict, checkpoints: dict, datasets: list, runs: Path, out: Path, processes: int, jobs: int) -> dict:
    """Every (checkpoint, dataset) whose output is not there for the checkpoint's file, the largest datasets first,
    `jobs` at a time in child processes (or here, one after the other, when jobs is 1). Returns the timings."""
    todo, timing = [], {}
    for name in paths:
        for d in datasets:
            if done(out / name / d, checkpoints[name]["sha256"]):
                print(f"[{name} {d}] there (SHA-256 {checkpoints[name]['sha256'][:12]}...): skipped", flush=True)
            else:
                todo.append((name, d))
    size = {d: pq.ParquetFile(runs / d / VIEW / "formula_to_isomer" / "candidates.parquet").metadata.num_rows for d in datasets}
    todo.sort(key=lambda j: -size[j[1]])
    if jobs <= 1 or len(todo) <= 1:
        boxes = {}
        for name, d in todo:
            run_stage(name, paths[name], checkpoints[name]["sha256"], d, runs / d / VIEW, out / name / d, boxes.setdefault(name, {}), processes,
                      lambda s, d=d, name=name: print(f"[{name} {d}] {s}", flush=True))
    else:
        per = max(1, processes // jobs)
        running, failed = [], []
        while todo or running:
            while todo and len(running) < jobs and not failed:
                name, d = todo.pop(0)
                cmd = [sys.executable, "-I", str(Path(__file__).resolve()), "--stage-only", "--checkpoint", f"{name}={paths[name]}", "--datasets", d,
                       "--processes", str(per), "--jobs", "1", "--runs", str(runs), "--out", str(out)]
                print(f"[{name} {d}] started with {per} threads and fingerprint processes", flush=True)
                running.append(((name, d), subprocess.Popen(cmd)))
            for job in [j for j in running if j[1].poll() is not None]:
                running.remove(job)
                if job[1].returncode != 0:
                    failed.append(job[0])
            if failed and not running:
                break
            time.sleep(1)
        if failed:
            raise SystemExit(f"stage runs failed: {failed}; their outputs are incomplete and will be redone")
    for name in paths:
        for d in datasets:
            m = json.loads((out / name / d / MARKER).read_text())
            timing.setdefault(name, {})[d] = {"stage_wall_seconds": m["wall_seconds"], "processes": m["processes"], "written": m["written"]}
    return timing


@contextlib.contextmanager
def tier1_from(run_dir: Path, keep: int = RUNNER_KEEP):
    """While open, the evaluation runner's `orders` reads tier 1's library-off order from `run_dir` (this checkpoint's
    stage output), cut to the first `keep` as the runner's own stage wrote it; every other configuration it reads
    from the evaluation run as before. The runner reads every configuration from one directory through its `ranked`;
    this swaps that one read and changes nothing else."""
    original = readings.ranked

    def ranked(out, name):
        if name != "t1_nolib":
            return original(out, name)
        return pq.read_table(run_dir / STAGE_DIR / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"],
                             filters=[("rank", "<=", keep)]).to_pandas()

    readings.ranked = ranked
    try:
        yield
    finally:
        readings.ranked = original


def ranker_alone(run_dir: Path, accepted: dict) -> pd.DataFrame:
    """Per molecule of the stage output: the ranker-alone place of the first accepted answer and the candidates tied
    with it (answer_places), over every candidate the stage wrote."""
    t = pq.read_table(run_dir / STAGE_DIR / "ranked.parquet", columns=["molecule_id", "key", "spectral"])
    enc = pc.dictionary_encode(t.column("molecule_id").combine_chunks())
    names = enc.dictionary.to_pylist()
    mol = enc.indices.to_numpy().astype(np.int64)
    score = t.column("spectral").to_numpy()  # null (no cosine: scored as tier 0) reads as NaN
    keys = t.column("key")
    all_keys = sorted({k for ks in accepted.values() for k in ks})
    maybe = np.flatnonzero(pc.is_in(keys, value_set=pa.array(all_keys, pa.string())).to_numpy(zero_copy_only=False))
    pairs = {(m, k) for m, ks in accepted.items() for k in ks}
    kk = keys.take(pa.array(maybe)).to_pylist()
    is_answer = np.zeros(len(mol), bool)
    is_answer[maybe] = [(names[mol[i]], k) in pairs for i, k in zip(maybe, kk)]
    place, tied = answer_places(mol, score, is_answer, len(names))
    no_cosine = np.bincount(mol[np.isnan(score)], minlength=len(names)) > 0
    return pd.DataFrame({"place_ranker_alone": place, "ranker_alone_tied": tied, "ranker_alone_no_cosine": no_cosine}, index=pd.Index(names, name="case_id"))


def polarities(src: Path) -> pd.Series:
    """Per molecule of the view's spectra file: polarity_of its canonical adducts."""
    from clean.adducts import norm_adduct
    from pipeline.spectra import resolve
    s = pq.read_table(resolve(src / "spectra"), columns=["molecule_id", "adduct"]).to_pandas()
    s["adduct"] = s.adduct.map(norm_adduct)
    return s.groupby("molecule_id").adduct.agg(lambda a: polarity_of(a.dropna())).rename("polarity")


def isomer_columns(answers: pd.DataFrame, isomers: dict) -> pd.DataFrame:
    """Per case: whether any accepted answer key is in the isomer list (`isomers["keys"]`), and whether any answer's
    formula (structures.neutral_form of answer_smiles) has an isomer in it (`isomers["formulas"]`)."""
    from pipeline.formula_to_isomer.structures import neutral_form
    a = answers[["case_id", "metric_key", "answer_smiles"]].copy()
    a["in_isomer_list"] = a.metric_key.isin(isomers["keys"])
    fk = {sm: neutral_form(sm) for sm in a.answer_smiles.dropna().unique()}
    a["isomer_formula"] = [bool(sm in fk and not fk[sm].drop and int(fk[sm].formula_key) in isomers["formulas"]) for sm in a.answer_smiles]
    return a.groupby("case_id")[["in_isomer_list", "isomer_formula"]].any()


def dataset_rows(dataset: str, src: Path, checkpoints: dict, out: Path, committed: pd.DataFrame, listed: set, log,
                 isomers: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """One row per molecule and checkpoint of a dataset, and the dataset's checks."""
    from pipeline.evaluation import catalog
    accepted = catalog.answers(dataset).groupby("case_id").metric_key.agg(set).to_dict()  # what the runner scores
    iso = isomer_columns(catalog.answers(dataset), isomers) if isomers else None
    c = committed[committed.dataset == dataset].set_index("case_id")
    pol = polarities(src)
    lst = pd.Series(in_list(accepted, listed), name="in_simulated_list")
    reference_sha = (json.loads((src / "isomer_rank_t1_nolib" / "record.json").read_text())["input"].get("ranker") or {}).get("sha256")
    frames, checks = [], {}
    for name, ck in checkpoints.items():
        run_dir = out / name / dataset
        with tier1_from(run_dir):
            o = readings.orders(src, **readings.OLD_NAMES)  # the evaluation runs of 12 November 2026, named by tier
        d = readings.per_molecule(dataset, src, o)
        if set(d.index) != set(c.index):
            raise RuntimeError(f"{dataset}: the evaluation run's molecules differ from the committed per_molecule.csv's")
        d = d.join(ranker_alone(run_dir, accepted), how="left")
        d["ranker_alone_no_cosine"] = d.ranker_alone_no_cosine.fillna(False).astype(bool)
        d["ranker_alone_tied"] = d.ranker_alone_tied.fillna(0).astype(np.int64)
        for col in ("trained_on", "reachable", "pubchem_only", "pm"):
            d[col] = c[col].reindex(d.index)
        d["in_simulated_list"] = lst.reindex(d.index).fillna(False).astype(bool)
        if iso is not None:
            for col in ("in_isomer_list", "isomer_formula"):
                d[col] = iso[col].reindex(d.index).fillna(False).astype(bool)
        d["polarity"] = pol.reindex(d.index).fillna("none")
        d["checkpoint"], d["checkpoint_sha256"] = name, ck["sha256"]
        frames.append(d)
        if ck["sha256"] == reference_sha:  # the evaluation runs' own checkpoint: the reading must reproduce them
            checks[name] = reproduction(src, run_dir, d, c)
            log(f"[{dataset}] {name} is the evaluation runs' checkpoint: {json.dumps(checks[name])}")
    d = pd.concat(frames)
    d.index.name = "case_id"
    return d, checks


def reproduction(src: Path, run_dir: Path, d: pd.DataFrame, c: pd.DataFrame) -> dict:
    """For the evaluation runs' checkpoint: this run's first 100 against the evaluation run's tier-1 output, and the
    places against the committed per_molecule.csv."""
    cols = ["molecule_id", "rank", "key", "score"]
    mine = pq.read_table(run_dir / STAGE_DIR / "ranked.parquet", columns=cols, filters=[("rank", "<=", RUNNER_KEEP)]).to_pandas()
    theirs = pq.read_table(src / "isomer_rank_t1_nolib" / "ranked.parquet", columns=cols).to_pandas()
    same_rows = len(mine) == len(theirs) and bool((mine[["molecule_id", "rank", "key"]].to_numpy() == theirs[["molecule_id", "rank", "key"]].to_numpy()).all())
    out = {"first_100_rows": int(len(mine)), "first_100_identical_keys_in_order": same_rows,
           "first_100_max_abs_score_difference": float(np.abs(mine.score.to_numpy() - theirs.score.to_numpy()).max()) if same_rows and len(mine) else None,
           "molecules": int(len(d))}
    for col in ("place_t1_nolib", "place_t1_twins"):
        a, b = d[col], c[col].reindex(d.index)
        out[f"{col}_equal_to_committed"] = int(((a == b) | (a.isna() & b.isna())).sum())
    rr, _ = reading_values(d, "tier1_board_like")
    out["board_like_tier1_mrr@25"] = round(float(rr.mean()), 4)
    return out


# ------------------------------------------------------------------------------------------------- the summary

def compare(per_molecule: pd.DataFrame, names: list, base: str | None) -> dict:
    """{dataset: {reading: {stratum: {molecules, mrr@25, hit@25}}}} (paired_bootstrap per metric)."""
    out = {}
    for dataset, g in per_molecule.groupby("dataset", sort=False):
        wide = {n: g[g.checkpoint == n].sort_index() for n in names}
        first = wide[names[0]]
        if any(not w.index.equals(first.index) for w in wide.values()):
            raise RuntimeError(f"{dataset}: the checkpoints' rows cover different molecules")
        masks = strata(first)
        out[dataset] = {}
        for reading in READINGS:
            vals = {n: reading_values(w, reading) for n, w in wide.items()}
            cells = {}
            for stratum, mask in masks.items():
                if mask.sum() < MIN_STRATUM:
                    continue
                cells[stratum] = {"molecules": int(mask.sum()),
                                  "mrr@25": paired_bootstrap({n: v[0][mask] for n, v in vals.items()}, base),
                                  "hit@25": paired_bootstrap({n: v[1][mask] for n, v in vals.items()}, base)}
            out[dataset][reading] = cells
    return out


def fmt(x: dict, signed: bool = False) -> str:
    s = (lambda v: f"{v:+.3f}".replace("-", "−")) if signed else (lambda v: f"{v:.3f}")
    return f"{s(x['mean'])} [{s(x['interval'][0])}, {s(x['interval'][1])}]"


def table(rec: dict, dataset: str, stratum_list: list, names: list, base: str | None, label=lambda s: s) -> list:
    """Markdown rows: stratum, molecules, checkpoint, tier 1 board-like MRR@25 (and minus base), ranker alone (and minus
    base)."""
    diff = base is not None and len(names) > 1
    head = "| | molecules | checkpoint | tier 1 board-like | " + ("− base | " if diff else "") + "ranker alone | " + ("− base |" if diff else "")
    lines = [head.rstrip(), "|" + "---|" * (head.count("|") - 1)]
    cells = rec["datasets"][dataset]["readings"]
    for s in stratum_list:
        b, r = cells["tier1_board_like"].get(s), cells["ranker_alone"].get(s)
        if b is None:
            continue
        for i, n in enumerate(names):
            row = [label(s) if i == 0 else "", str(b["molecules"]) if i == 0 else "", n, fmt(b["mrr@25"]["checkpoints"][n])]
            if diff:
                row.append(fmt(b["mrr@25"]["minus_base"][n], True) if n != base else "base")
            row.append(fmt(r["mrr@25"]["checkpoints"][n]))
            if diff:
                row.append(fmt(r["mrr@25"]["minus_base"][n], True) if n != base else "base")
            lines.append("| " + " | ".join(row) + " |")
    return lines


def markdown(rec: dict) -> str:
    names, base = list(rec["checkpoints"]), rec["base"]
    diff = len(names) > 1
    ck = ", ".join(f"{n} (`{v['sha256'][:12]}`)" for n, v in rec["checkpoints"].items())
    L = ["# Ranker checkpoints on the evaluation datasets", "",
         f"{rec['written'][:10]}. Checkpoints: {ck}." + (f" Differences are against **{base}**, paired by molecule." if diff else ""),
         f"View `{VIEW}`. Written by [`compare_checkpoints.py`]({SCRIPT_LINK}); every figure, with hit@25 and "
         "more strata, is in [`comparison.json`](comparison.json). MRR@25 [95 % bootstrap interval over molecules].", "",
         f"**Tier 1 uses the weights fitted for {shipped_ranker()} for every checkpoint** (a, λ and b of `pipeline/isomer_rank/weights.py`). "
         "A checkpoint whose cosines are spread differently is mis-weighted there for reasons that are not its ranking. "
         "**The ranker-alone reading** (every candidate ordered by the checkpoint's cosine only; a tie counts against the "
         "answer) **is free of that.**", ""]
    c22 = rec["datasets"].get(YARDSTICK)
    if c22:
        r = c22["readings"]
        L += [f"## CASMI 2022, board-like ({r['tier1_board_like']['all']['molecules']} molecules)", "",
              "The yardstick: read only, nothing fitted on it. Board-like is tier 1 with the query's own library twins hidden and a "
              "molecule known only through the libraries scored 0 (final30: 0.302 on the evaluation page).", ""]
        head = "| checkpoint | tier 1 board-like | hit@25 | " + ("− base | " if diff else "") + "ranker alone | hit@25 | " + ("− base |" if diff else "")
        L += [head.rstrip(), "|" + "---|" * (head.count("|") - 1)]
        b, a = r["tier1_board_like"]["all"], r["ranker_alone"]["all"]
        for n in names:
            row = [n, fmt(b["mrr@25"]["checkpoints"][n]), fmt(b["hit@25"]["checkpoints"][n])]
            if diff:
                row.append(fmt(b["mrr@25"]["minus_base"][n], True) if n != base else "base")
            row += [fmt(a["mrr@25"]["checkpoints"][n]), fmt(a["hit@25"]["checkpoints"][n])]
            if diff:
                row.append(fmt(a["mrr@25"]["minus_base"][n], True) if n != base else "base")
            L.append("| " + " | ".join(row) + " |")
        L += ["", "## CASMI 2022, by whether the answer has a simulated spectrum", "",
              "\"In the list\": any accepted answer key of the molecule is in `build/glacier/structures.parquet`, the structures "
              "simulated for the sim50 run. The list holds annotated structures without a library spectrum only, so the split "
              "also separates answers that final30 never saw from the rest. The last row is the control for that: molecules "
              "final30 never saw whose answer is not in the list.", ""]
        L += table(rec, YARDSTICK, ["in_simulated_list", "not_in_simulated_list", "never_seen_not_in_simulated_list"], names, base,
                   {"in_simulated_list": "in the list", "not_in_simulated_list": "not in the list",
                    "never_seen_not_in_simulated_list": "not in the list, final30 never saw it"}.get)
        if rec.get("isomer_list"):
            L += ["", "## CASMI 2022, by whether the answer is among the new isomers", "",
                  "\"Listed\": an accepted answer key is among the PubChem-only isomers simulated for the isomer runs. \"Formula "
                  "listed\": an answer's formula has such isomers, but the answer is not one of them. The rest: no answer's "
                  "formula has any.", ""]
            L += table(rec, YARDSTICK, ["in_isomer_list", "isomer_formula_answer_not_listed", "no_isomer_formula"], names, base,
                       {"in_isomer_list": "listed", "isomer_formula_answer_not_listed": "formula listed", "no_isomer_formula": "neither"}.get)
        L += ["", "## CASMI 2022, by the polarity of the query spectra", "",
              "The simulated spectra are all [M+H]+, so the negative-only molecules are a control group.", ""]
        L += table(rec, YARDSTICK, ["positive_only", "negative_only", "both_polarities"], names, base, lambda s: s.replace("_", " "))
    others = [d for d in rec["datasets"] if d != YARDSTICK]
    if others:
        L += ["", "## The other datasets, molecules final30 never saw", "",
              "final30 trained on most of the other datasets' molecules, so only the molecules it never saw compare it fairly with "
              "a new checkpoint (and the new checkpoints' own training sets decide which molecules are new to them).", ""]
        rows = []
        for d in others:
            rows += [r for r in table(rec, d, ["final30_never_seen"], names, base, lambda s, d=d: d)[2:]]
        L += table(rec, others[0], [], names, base)[:2] + rows
    L += ["", "## Definitions", ""]
    L += [f"- **{READING_NAMES[k]}** (`{k}`): {v}." for k, v in READINGS.items()]
    L += ["- **Paired differences**: 2,000 resamples of the molecules (seed 0), the same resamples for every checkpoint; percentiles 2.5 and 97.5.",
          f"- Strata with fewer than {MIN_STRATUM} molecules are left out. final30's exposure (`trained_on`) is final30's training set, not the new checkpoints'."]
    return "\n".join(L) + "\n"


def dumps(rec: dict) -> str:
    """JSON with one line per stratum: each cell of rec["datasets"][d]["readings"][reading] written compactly."""
    cells = {}
    rec = json.loads(json.dumps(rec))
    for d in rec["datasets"].values():
        for reading in d["readings"].values():
            for stratum, cell in reading.items():
                token = f"@@cell{len(cells)}@@"
                cells[f'"{token}"'] = json.dumps(cell, separators=(",", ":"))
                reading[stratum] = token
    text = json.dumps(rec, indent=1)
    for token, cell in cells.items():
        text = text.replace(token, cell)
    return text + "\n"


def git_commit() -> str:
    try:
        h = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_checkpoints(items: list) -> dict:
    out = {}
    for it in items:
        name, sep, path = it.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--checkpoint {it!r}: NAME=PATH")
        if name in out:
            raise SystemExit(f"--checkpoint {name} given twice")
        if not name.replace("_", "").replace("-", "").isalnum():
            raise SystemExit(f"--checkpoint {name}: letters, digits, - and _ only (it names a directory)")
        p = Path(path).absolute()
        if not p.is_file():
            raise SystemExit(f"--checkpoint {name}: no file at {p}")
        out[name] = p
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH", help="a checkpoint to read (repeat)")
    ap.add_argument("--base", default=None, help="the checkpoint the others are compared with (default: the first)")
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS), choices=DATASETS,
                    help="default: the four small sets; public_natural_products and gnps_timstof_stress take over 30 minutes a checkpoint")
    ap.add_argument("--processes", type=int, default=cpus(), help="CPUs to use, shared by the stage runs going at once (default: every CPU)")
    ap.add_argument("--jobs", type=int, default=JOBS, help="stage runs at once, each in its own process with processes / jobs torch threads "
                    "and fingerprint processes (default %(default)s: one run does not get faster beyond about 16 threads)")
    ap.add_argument("--stage-only", action="store_true", help=argparse.SUPPRESS)  # a child of --jobs: the stage runs, nothing read
    ap.add_argument("--runs", default=str(RUNS), help="the evaluation runs (pipeline_readings.py --out; default %(default)s)")
    ap.add_argument("--out", default=str(OUT), help="the stage runs and per_molecule.parquet (default %(default)s)")
    ap.add_argument("--summary", default=str(SUMMARY), help="where comparison.json and comparison.md go (default %(default)s)")
    ap.add_argument("--isomers", default=None, help="the isomer experiment's molecule table (simulated_v2_molecules.parquet: molecule_key, "
                    "formula_key, source): strata by whether the answer, or its formula, is among its PubChem-only isomers")
    a = ap.parse_args()
    global SCRIPT_LINK
    SCRIPT_LINK = os.path.relpath(Path(__file__).resolve(), Path(a.summary).resolve())
    t_all = time.time()
    paths = parse_checkpoints(a.checkpoint)
    base = a.base or next(iter(paths))
    if base not in paths:
        ap.error(f"--base {base}: not among the checkpoints {list(paths)}")
    out, runs, summary = Path(a.out), Path(a.runs), Path(a.summary)
    checkpoints = {}
    for name, p in paths.items():
        checkpoints[name] = {"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p), "sha256": sha256(p), "bytes": p.stat().st_size}
    for d in a.datasets:
        if not (runs / d / VIEW / "isomer_rank_t1_nolib" / "record.json").exists():
            ap.error(f"{runs / d / VIEW}: no evaluation run; run pipeline/results/evaluation/scripts/pipeline_readings.py first")

    # 1. the stage, per checkpoint and dataset
    timing = stage_runs(paths, checkpoints, a.datasets, runs, out, a.processes, a.jobs)
    if a.stage_only:
        return

    # 2. the readings
    from pipeline.results.evaluation.scripts.pipeline_summary import dated_names
    committed = dated_names(pd.read_csv(COMMITTED))  # the columns under the names this script was written for (place_t1_*)
    committed = committed[committed.view == VIEW]
    listed = set(pq.read_table(SIMULATED_LIST, columns=["molecule_key"]).column(0).to_pylist())
    isomers = None
    if a.isomers:
        t = pq.read_table(a.isomers, columns=["molecule_key", "formula_key", "source"]).to_pydict()
        pub = [i for i, src in enumerate(t["source"]) if src == "pubchem_only"]
        isomers = {"keys": {t["molecule_key"][i] for i in pub}, "formulas": {int(t["formula_key"][i]) for i in pub}}
    frames, checks, notes = [], {}, {}
    for d in a.datasets:
        t0 = time.time()
        rows, ch = dataset_rows(d, runs / d / VIEW, checkpoints, out, committed, listed, lambda s: print(s, flush=True), isomers)
        frames.append(rows)
        if ch:
            checks[d] = ch
        first = rows[rows.checkpoint == next(iter(paths))]
        notes[d] = {"molecules": int(len(first)), "in_simulated_list": int(first.in_simulated_list.sum()),
                    "polarity": {k: int(v) for k, v in first.polarity.value_counts().items()},
                    "ranker_alone": {n: {"molecules_without_a_cosine": int(g.ranker_alone_no_cosine.sum()),
                                         "answers_tied_with_another_candidate": int((g.ranker_alone_tied > 0).sum()),
                                         "answer_not_among_the_candidates": int((~g.found.astype(bool)).sum())}
                                     for n, g in rows.groupby("checkpoint", sort=False)},
                    "read_seconds": round(time.time() - t0, 1)}
        print(f"[{d}] read in {notes[d]['read_seconds']} s", flush=True)
    per = pd.concat(frames)
    cols = ["dataset", "checkpoint", "checkpoint_sha256", "place_t0_nolib", "place_t0_twins", "place_t1_nolib", "place_t1_twins", "place_t1_noref",
            "place_ranker_alone", "ranker_alone_tied", "ranker_alone_no_cosine", "found", "answer_formula_rank", "n_spectra", "n_candidates", "reachable",
            "trained_on", "in_simulated_list", "polarity", "pubchem_only", "pm", "n_target_references_surviving", "fold"]
    per = per[cols + (["in_isomer_list", "isomer_formula"] if isomers else [])]
    out.mkdir(parents=True, exist_ok=True)
    per.reset_index().to_parquet(out / "per_molecule.parquet", index=False)

    # 3. the summary
    names = list(paths)
    rec = {"what": "ranker checkpoints compared on the evaluation datasets (pipeline/results/simulated_finetune/scripts/compare_checkpoints.py)",
           "written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "view": VIEW,
           "checkpoints": checkpoints, "base": base if len(names) > 1 else None,
           "tier1_weights": f"the shipped tier-1 weights (pipeline/isomer_rank/weights.py TIER1: a, lambda, b fitted for {shipped_ranker()}) for every checkpoint",
           "readings": READINGS, "strata": STRATA,
           "simulated_list": {"path": str(SIMULATED_LIST.relative_to(ROOT)), "sha256": sha256(SIMULATED_LIST), "structures": len(listed),
                              "rule": "a molecule is in the list when any of its accepted answer keys (answers.parquet metric_key) is"},
           "isomer_list": None if not isomers else {"path": str(a.isomers), "sha256": sha256(Path(a.isomers)), "isomers": len(isomers["keys"]),
                                                    "formulas": len(isomers["formulas"])},
           "bootstrap": {"resamples": BOOT, "seed": SEED, "percentiles": list(PERCENTILES), "unit": "molecule",
                         "paired": "one set of resamples per dataset, reading and stratum, shared by every checkpoint and difference"},
           "min_stratum": MIN_STRATUM, "evaluation_runs": str(runs), "stage_runs": str(out), "timing": timing,
           "reproduction_of_the_evaluation_runs": checks, "datasets": {}}
    results = compare(per, names, rec["base"])
    for d in a.datasets:
        rec["datasets"][d] = {**notes[d], "readings": results[d]}
    rec["seconds"] = round(time.time() - t_all, 1)
    summary.mkdir(parents=True, exist_ok=True)
    (summary / "comparison.json").write_text(dumps(rec))
    (summary / "comparison.md").write_text(markdown(rec))
    print(f"wrote {out / 'per_molecule.parquet'}, {summary / 'comparison.json'} and comparison.md in {rec['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
