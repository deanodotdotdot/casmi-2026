"""The ranker's spectrum tower as a learned similarity between the query and each candidate's simulated spectrum (17
November 2026).

The default set reads a candidate through two models: the ranker's cosine (the query spectrum's embedding against the
candidate's structure embedding) and GLACIER's term (a matched-peak cosine between the query spectrum and GLACIER's
simulated [M+H]+ spectrum of the candidate at 35 eV). This experiment reads a third: GLACIER's simulated spectrum of
each shortlisted candidate embedded with the ranker's SPECTRUM tower (sim67, which saw GLACIER's simulations in
training), and its cosine with the query spectrum's embedding.

The simulated spectrum is presented as training presented GLACIER's simulations
(pipeline/results/simulated_finetune/scripts/training_table.py): cleaned with clean/peaks.py's clean_peaks against
the precursor clean.adducts.precursor_mz(mass, "[M+H]+") of the structure as drawn (RDKit's exact mass of the
candidate's SMILES), cut to its 100 most intense peaks, then the stage's featuriser (featurise.query_batch: base peak
1.0, the precursor pseudo-peak of intensity 1.1 at row 0); adduct token [M+H]+, energy token the 35 eV bin. The
variants (`JOBS`):

  mh35   [M+H]+ as simulated, energy 35 eV (as training)
  mhunk  [M+H]+ as simulated, energy `unknown`
  neg35  every peak and the precursor moved by -2 protons, adduct token [M-H]-, energy 35 eV (molecules with a
         negative-mode spectrum only; the makeshift GLACIER's term uses)
  qe     [M+H]+ as simulated, energy the query spectrum's own (one embedding per candidate and distinct energy list of
         the molecule's spectra)

  .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding.py plan
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding.py embed --worker I --workers N
  .venv/bin/python -I pipeline/results/simulated_feature/scripts/sim_embedding.py merge

The tower runs under bfloat16 autocast on the CPU (twice as fast as float32 here; the embedding-analogue experiment
measured a cosine difference of 0.0003 on average against float32), stored float16 with unit rows. The query vectors are
the cosine caches' (build/evaluation_cosines/sim67/<dataset>/query_vectors.npy, float32, the same tower).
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

from pipeline.paths import INPUTS as SHARED_BUILD  # noqa: E402

OUT = ROOT / "build" / "simulated_feature" / "sim_embedding"
TREE = Path(os.environ.get("SIM_EMBEDDING_TREE", "/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share"))
CAPTURES = [Path(p) for p in os.environ.get("SIM_EMBEDDING_CAPTURES", "").split(":") if p]
VIEW = "up_to_3_spectra"
BASE = "ranker_glacier_fragments_analogues"
COSINES = SHARED_BUILD / "evaluation_cosines" / "sim67"
RANKER = SHARED_BUILD / "isomer_rank" / "ranker" / "sim67.pt"
STORES = [SHARED_BUILD / "glacier/simulations/MH_35eV", SHARED_BUILD / "simulated_feature/simulations/MH_35eV",
          SHARED_BUILD / "glacier/isomers/simulations/MH_35eV", SHARED_BUILD / "glacier/cache/MH_35eV",
          Path("/home/dean/mass-spec-pubchem-only-share/build/glacier/cache/MH_35eV")]
PROTON = 1.007276
CHUNK, BATCH = 512, 64
SEED = 20261117
# the molecules embedded, per dataset: "all", or (selection, sample size) on the evaluation build's columns
SETS = {"enveda_natural_products": "all", "timsbench_plant_standards": "all", "public_natural_products": "never_seen_dev_200_and_unseen",
        "casmi2022_transfer": "stratum", "gnps_timstof_stress": "guard_150_150", "casmi2017": "all"}
# the jobs in the order they are embedded: whatever is done by a deadline is a prefix of this list
JOBS = [("enveda_natural_products", "mh35"), ("timsbench_plant_standards", "mh35"), ("public_natural_products", "mh35"),
        ("enveda_natural_products", "neg35"), ("timsbench_plant_standards", "neg35"), ("public_natural_products", "neg35"),
        ("casmi2022_transfer", "mh35"), ("gnps_timstof_stress", "mh35"), ("enveda_natural_products", "mhunk"),
        ("timsbench_plant_standards", "mhunk"), ("public_natural_products", "mhunk"), ("casmi2022_transfer", "neg35"),
        ("casmi2022_transfer", "mhunk"), ("enveda_natural_products", "qe"), ("timsbench_plant_standards", "qe"),
        ("casmi2017", "mh35"), ("casmi2017", "neg35"), ("casmi2017", "mhunk")]


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def molecules(ds: str) -> pd.DataFrame:
    d = pd.read_parquet(TREE / ds / VIEW / "per_molecule.parquet")
    d["trained_on"] = d.in_cleaned_reference.astype(bool) & ~d.in_legacy_tier1.astype(bool) & ~d.in_legacy_tier2.astype(bool)
    d["reachable"] = d.structure_availability.eq("independently_available")
    d["no_reference_left"] = d.n_target_references_surviving.fillna(0).eq(0)
    d["klass"] = np.where(d.pubchem_only.isna(), "unknown", np.where(d.pubchem_only.fillna(False).astype(bool), "pubchem_only", "annotated"))
    d["fold"] = d.fold.astype(str)
    return d


def selected(ds: str) -> list[str]:
    d = molecules(ds)
    how = SETS[ds]
    rng = np.random.default_rng(SEED)
    dev = d.fold.isin(["0", "1", "2", "3", "4"])
    if how == "all":
        return sorted(d.index)
    if how == "never_seen_dev_200_and_unseen":  # 200 of the never-seen, and every one GLACIER never saw either (the fit's)
        ids = sorted(d.index[dev & ~d.trained_on])
        unseen = set(d.index[dev & ~d.trained_on & ~d.in_massspecgym_any_split.fillna(False).astype(bool)])
        return sorted(set(rng.choice(ids, size=min(200, len(ids)), replace=False).tolist()) | unseen)
    if how == "stratum":
        return sorted(d.index[~d.trained_on & d.reachable & d.no_reference_left])
    if how == "guard_150_150":
        out = []
        for k in ("pubchem_only", "annotated"):
            ids = sorted(d.index[dev & ~d.trained_on & d.klass.eq(k)])
            out += rng.choice(ids, size=min(150, len(ids)), replace=False).tolist()
        return sorted(out)
    raise ValueError(how)


def capture(ds: str) -> Path | None:
    for c in CAPTURES:
        p = c / f"{ds}_all.parquet"
        if p.exists():
            return p
    return None


def shortlist(ds: str, ids: list[str]) -> pd.DataFrame:
    """The shortlisted candidates (first 100 by the ranker's score, library off) of the molecules, with their SMILES.
    From the default set's every-candidate capture when there is one; otherwise (GNPS timsTOF stress) the default set's
    first 100 rows that hold GLACIER's value, which misses a shortlisted candidate pushed out of the first 100."""
    keep = set(ids)
    c = pq.read_table(TREE / ds / VIEW / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key", "smiles"]).to_pandas()
    c = c[c.molecule_id.isin(keep)]
    p = capture(ds)
    if p is not None:
        a = pq.read_table(p, columns=["molecule_id", "key", "shortlisted"]).to_pandas()
        a = a[a.molecule_id.isin(keep) & a.shortlisted]
        source = str(p)
    else:
        r = pq.read_table(TREE / ds / VIEW / f"isomer_rank_{BASE}_nolib" / "ranked.parquet", columns=["molecule_id", "key", "simulated"]).to_pandas()
        a = r[r.molecule_id.isin(keep) & r.simulated.notna()][["molecule_id", "key"]]
        source = "ranked.parquet rows with GLACIER's value (approximate)"
    a = a.merge(c.drop_duplicates(["molecule_id", "key"]), on=["molecule_id", "key"], how="left")
    assert a.smiles.notna().all(), ds
    a.attrs["source"] = source
    return a.sort_values(["molecule_id", "key"]).reset_index(drop=True)


def query_table(ds: str) -> pd.DataFrame:
    s = pq.read_table(COSINES / ds / "spectra.parquet").to_pandas()
    s["energy"] = s.collision_energy_ev.map(lambda x: tuple(float(v) for v in x) if x is not None else ())
    return s


def cmd_plan(a) -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from clean.adducts import precursor_mz
    from clean.peaks import clean_peaks
    from pipeline.isomer_rank import simulated as SIM
    RDLogger.DisableLog("rdApp.*")
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {}
    for ds in a.datasets:
        t0 = time.time()
        ids = selected(ds)
        sl = shortlist(ds, ids)
        sims = SIM.store_lookup([d for d in STORES if d.is_dir()], set(sl.smiles))
        mass, pmz, off, mzs, its = [], [], [0], [], []
        counts = {"molecules": len(ids), "candidates": len(sl), "not_in_a_store": 0, "empty_simulation": 0, "no_mass": 0, "emptied_by_cleaning": 0}
        for smi in sl.smiles:
            m = Chem.MolFromSmiles(smi)
            mw = ExactMolWt(m) if m is not None else np.nan
            p = precursor_mz(mw, "[M+H]+") if np.isfinite(mw) else np.nan
            mass.append(mw)
            pmz.append(p)
            s = sims.get(smi)
            mz = it = np.zeros(0)
            if s is None:
                counts["not_in_a_store"] += 1
            elif len(s[0]) == 0:
                counts["empty_simulation"] += 1
            elif not np.isfinite(p):
                counts["no_mass"] += 1
            else:
                c = clean_peaks(s[0], s[1], p)
                if c is None:
                    counts["emptied_by_cleaning"] += 1
                else:
                    mz, it = c[0], c[1]
                    if len(mz) > 100:
                        k = np.sort(np.argsort(it)[-100:])
                        mz, it = mz[k], it[k]
            mzs.append(np.asarray(mz, np.float64))
            its.append(np.asarray(it, np.float64))
            off.append(off[-1] + len(mz))
        q = query_table(ds)
        q = q[q.molecule_id.isin(set(ids))]
        neg = set(q.molecule_id[q.adduct.str.endswith("-")])
        # the jobs' rows: (candidate row, energy list id)
        energies = sorted(set(q.energy))
        jobs = {"mh35": np.arange(len(sl)), "mhunk": np.arange(len(sl)), "neg35": np.flatnonzero(sl.molecule_id.isin(neg).to_numpy())}
        qe_rows, qe_e = [], []
        by_mol = q.groupby("molecule_id").energy.agg(lambda e: sorted(set(e)))
        for i, m in enumerate(sl.molecule_id):
            for e in by_mol.get(m, []):
                qe_rows.append(i)
                qe_e.append(energies.index(e))
        sl["mass"], sl["precursor_mh"] = mass, pmz
        sl["has_peaks"] = np.diff(off) > 0
        sl.to_parquet(OUT / f"{ds}_candidates.parquet", index=False)
        np.savez(OUT / f"{ds}_peaks.npz", off=np.asarray(off, np.int64), mz=np.concatenate(mzs) if mzs else np.zeros(0), it=np.concatenate(its) if its else np.zeros(0),
                 mh35=jobs["mh35"], mhunk=jobs["mhunk"], neg35=jobs["neg35"], qe=np.asarray(qe_rows, np.int64), qe_energy=np.asarray(qe_e, np.int64))
        (OUT / f"{ds}_energies.json").write_text(json.dumps([list(e) for e in energies]))
        rec[ds] = {**counts, "source": sl.attrs.get("source"), "selection": SETS[ds], "negative_mode_molecules": len(neg),
                   "rows": {k: int(len(v)) for k, v in jobs.items()} | {"qe": len(qe_rows)}, "seconds": round(time.time() - t0, 1)}
        log(f"{ds}: {rec[ds]}")
    old = json.loads((OUT / "plan.json").read_text()) if (OUT / "plan.json").exists() else {}
    (OUT / "plan.json").write_text(json.dumps({**old, **rec}, indent=1))


def job_inputs(ds: str, job: str, rows: slice):
    """The model inputs of rows `rows` of a job: lists for featurise.query_batch."""
    z = np.load(OUT / f"{ds}_peaks.npz")
    sl = pd.read_parquet(OUT / f"{ds}_candidates.parquet", columns=["precursor_mh"])
    idx = z[job][rows]
    off, mz, it = z["off"], z["mz"], z["it"]
    energies = json.loads((OUT / f"{ds}_energies.json").read_text())
    shift = -2 * PROTON if job == "neg35" else 0.0
    adduct = "[M-H]-" if job == "neg35" else "[M+H]+"
    pm = sl.precursor_mh.to_numpy()
    mzs = [mz[off[i]:off[i + 1]] + shift for i in idx]
    its = [it[off[i]:off[i + 1]] for i in idx]
    prec = [float(pm[i]) + shift if np.isfinite(pm[i]) else 0.0 for i in idx]
    if job == "qe":
        en = [energies[e] for e in z["qe_energy"][rows]]
    elif job == "mhunk":
        en = [[] for _ in idx]
    else:
        en = [[35.0] for _ in idx]
    return mzs, its, prec, [adduct] * len(idx), en


def all_chunks() -> list[tuple[str, str, int, int]]:
    out = []
    for ds, job in JOBS:
        f = OUT / f"{ds}_peaks.npz"
        if not f.exists():
            continue
        n = len(np.load(f)[job])
        out += [(ds, job, c, n) for c in range((n + CHUNK - 1) // CHUNK)]
    return out


def cmd_embed(a) -> None:
    import torch
    from pipeline.isomer_rank.contrastive import Ranker
    from pipeline.isomer_rank.featurise import query_batch
    torch.set_num_threads(a.threads)
    r = Ranker(RANKER, threads=a.threads, log=log)
    chunks = all_chunks()
    t0, done = time.time(), 0
    for k in range(a.worker, len(chunks), a.workers):
        ds, job, c, n = chunks[k]
        d = OUT / "chunks" / ds / job
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{c:05d}.npy"
        if f.exists():
            continue
        mzs, its, prec, add, en = job_inputs(ds, job, slice(c * CHUNK, min(n, (c + 1) * CHUNK)))
        out = []
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=not a.float32):
            for i in range(0, len(mzs), BATCH):
                s = slice(i, i + BATCH)
                b = query_batch(mzs[s], its[s], prec[s], add[s], ["QTOF"] * len(mzs[s]), en[s])
                out.append(r.model.encode_spectra(b).float().numpy())
        e = np.concatenate(out)
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        tmp = d / f".{c:05d}.tmp.npy"
        np.save(tmp, e.astype(np.float16))
        tmp.rename(f)
        done += len(mzs)
        log(f"worker {a.worker}: {ds} {job} chunk {c} ({k + 1} of {len(chunks)}; {done / (time.time() - t0):.1f} spectra/s)")
        if a.limit and done >= a.limit:
            break


def embeddings(ds: str, job: str) -> np.ndarray | None:
    """The job's embeddings (rows of the job, float32 unit rows), or None when a chunk is missing."""
    f = OUT / f"{ds}_peaks.npz"
    n = len(np.load(f)[job])
    parts = []
    for c in range((n + CHUNK - 1) // CHUNK):
        p = OUT / "chunks" / ds / job / f"{c:05d}.npy"
        if not p.exists():
            return None
        parts.append(np.load(p).astype(np.float32))
    return np.concatenate(parts) if parts else np.zeros((0, 1024), np.float32)


def cmd_status(a) -> None:
    for ds, job in JOBS:
        f = OUT / f"{ds}_peaks.npz"
        if not f.exists():
            continue
        n = len(np.load(f)[job])
        nc = (n + CHUNK - 1) // CHUNK
        have = len(list((OUT / "chunks" / ds / job).glob("[0-9]*.npy"))) if (OUT / "chunks" / ds / job).exists() else 0
        print(f"{ds:28s} {job:6s} rows {n:7d} chunks {have}/{nc}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan")
    s.add_argument("--datasets", nargs="+", default=list(SETS))
    s = sub.add_parser("embed")
    s.add_argument("--worker", type=int, required=True)
    s.add_argument("--workers", type=int, required=True)
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--limit", type=int, default=0, help="stop after about LIMIT spectra (timing)")
    s.add_argument("--float32", action="store_true")
    sub.add_parser("status")
    a = ap.parse_args()
    {"plan": cmd_plan, "embed": cmd_embed, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
