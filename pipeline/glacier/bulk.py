"""GLACIER over a list of structures: simulated spectra for the annotated structures that have no measured spectrum.

Why: the contrastive ranker reads 0.2 to 0.35 higher on molecules whose measured spectra it trained on
(pipeline/results/evaluation/pipeline_readings.md), and a test molecule without a public spectrum has none. A simulated
spectrum of every annotated structure is the material for trying a fine-tune on synthetic spectra. GLACIER is the
simulator measured best here ([M+H]+: the answer above a same-formula rival 78 % of the time on molecules it never saw,
against 68 % for FIORA; pipeline/results/fiora/check.json). Nothing here trains anything.

  .venv/bin/python -I pipeline/glacier/bulk.py install                 # the checkpoint, copied once, its sha256 checked
  .venv/bin/python -I pipeline/glacier/bulk.py parity                  # the copy against the archive's stored simulations
  .venv/bin/python -I pipeline/glacier/bulk.py structures              # build/glacier/structures.parquet
  .venv/bin/python -I pipeline/glacier/bulk.py simulate --energies 35  # build/glacier/simulations/<adduct>_<energy>eV/

The structures (`structures`): the rows of the list of known structures (build/pool/pool.parquet, one per competition
key) that are annotated (any of pipeline.isomer_rank.score.ANNOTATION_FLAGS, the ranking stage's own definition), have
no library spectrum (`in_library` false) and lie in the test's mass range (MASS_RANGE). They are written with `order`, a
seeded random order: the run follows it, so a run stopped early holds a uniform sample of the list. Every dev and
held-out answer is a library molecule and is therefore not in the list. An answer of CASMI 2022 can be: the list is
chosen without any answer key, as the hidden test's own unreferenced molecules would be in it, and what a training run
may read of it is that run's decision, not this one's.

The simulations (`simulate`), contract `simulations/v1`: one row per (structure, adduct, energy) in parquet shards of
SHARD_ROWS rows under build/glacier/simulations/<tag>/, appended in the list's order, each shard written whole (a
temporary file renamed). Columns: `molecule_key`, `smiles` (the list's), `glacier_smiles` (the canonical SMILES the
model saw; null when it simulated nothing), `adduct`, `energy` (eV), `instrument`, `mz` and `intensity` (float64, m/z
ascending, the STORE_TOP strongest merged peaks, the model's sigmoid outputs, not renormalised), `peaks_merged` (the
merged peaks before that cut) and `error` (empty; the exception when the model raised). A structure GLACIER cannot read
(unparsable, an element it does not know, over 100 heavy atoms) has empty lists. A rerun skips what the shards hold.

Numerics: one pair at a time (batch 1) on THREADS torch threads per worker, processes = usable CPUs // THREADS, the
archive's layout on this box, so a value is what the archive's scorer computes here. GLACIER's outputs are not
bit-identical across machines or thread counts (legacy: POLICY.md, "Where work runs"); `record.json` names the layout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402

from pipeline.glacier import CHECKPOINT, CHECKPOINT_OUT, CHECKPOINT_SHA256, CHECKPOINT_SOURCE, ROOT, STORE_TOP  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.isomer_rank.score import ANNOTATION_FLAGS  # noqa: E402

BUILD = OUT / "glacier"  # what this script writes: this checkout's build/
STRUCTURES = BUILD / "structures.parquet"
SIM_DIR = BUILD / "simulations"
RESULTS = ROOT / "pipeline" / "results" / "glacier"
POOL = INPUTS / "pool" / "pool.parquet"
ARCHIVE_SIMS = {"remote box": INPUTS / "rankers" / "glacier" / "sim_cache_remote", "laptop": INPUTS / "rankers" / "glacier" / "sim_cache"}
def shown(path) -> str:
    """A path for a record: relative to this checkout when it is in it, else as it is (a shared input read from a worktree)."""
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


MASS_RANGE = (157.0, 1159.0)  # the hidden test's monoisotopic masses (README.md, "The hidden test")
ORDER_SEED = 0
INSTRUMENT = "QTOF"  # the test is timsTOF, a QTOF (the archive's choice)
THREADS, CHUNK, SHARD_ROWS = 4, 16, 5000
CONTRACT = "simulations/v1"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def write_json(doc: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n")


def tag_of(adduct: str, energy: float) -> str:
    return f"{''.join(c for c in adduct if c.isalnum())}_{energy:g}eV"  # "[M+H]+", 35 -> "MH_35eV"


# ---------------------------------------------------------------------------------------------------------------------
# install

def cmd_install(args) -> None:
    """Copy the release checkpoint into this checkout's build/ (CHECKPOINT_OUT; the stage reads CHECKPOINT, the shared
    inputs', which is the same file on the main checkout)."""
    if not CHECKPOINT_OUT.exists():
        CHECKPOINT_OUT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CHECKPOINT_SOURCE, CHECKPOINT_OUT)
    got = sha256(CHECKPOINT_OUT)
    if got != CHECKPOINT_SHA256:
        raise SystemExit(f"{CHECKPOINT_OUT}: sha256 {got}, expected {CHECKPOINT_SHA256}")
    log(f"{CHECKPOINT_OUT}: {CHECKPOINT_OUT.stat().st_size:,} bytes, sha256 as expected")


# ---------------------------------------------------------------------------------------------------------------------
# structures

def select(table):
    """The rule on a table with the pool's columns: annotated, no library spectrum, in the mass range. Returns the
    mask and the counts of each step."""
    import pyarrow.compute as pc
    annotated = None
    for f in ANNOTATION_FLAGS:
        annotated = table[f] if annotated is None else pc.or_(annotated, table[f])
    no_spectrum = pc.invert(table["in_library"])
    in_range = pc.and_(pc.greater_equal(table["exact_mass"], MASS_RANGE[0]), pc.less_equal(table["exact_mass"], MASS_RANGE[1]))
    keep = pc.and_(pc.and_(annotated, no_spectrum), in_range)
    n = lambda x: int(pc.sum(x).as_py() or 0)  # noqa: E731
    counts = {"rows": table.num_rows, "annotated": n(annotated), "in_library": n(table["in_library"]),
              "annotated_and_in_library": n(pc.and_(annotated, table["in_library"])),
              "annotated_without_library_spectrum": n(pc.and_(annotated, no_spectrum)), "selected": n(keep)}
    return keep, counts


def evidence(table) -> dict:
    """The selected structures by their strongest evidence: COCONUT; else an organism link; else a pathway or a
    metabolite database; else PubChemLite, NORMAN or DrugBank alone."""
    import pyarrow.compute as pc
    def any_of(names):
        out = None
        for f in names:
            out = table[f] if out is None else pc.or_(out, table[f])
        return out
    n = lambda x: int(pc.sum(x).as_py() or 0)  # noqa: E731
    coconut = table["in_coconut"]
    organism = pc.and_(pc.invert(coconut), table["in_taxonomy"])
    left = pc.and_(pc.invert(coconut), pc.invert(table["in_taxonomy"]))
    metabolite = any_of(["in_pathway", "in_chebi", "chebi_id", "hmdb", "kegg", "lipidmaps", "metabolights", "metabolomics_workbench"])
    return {"in_coconut": n(coconut), "else_organism_link": n(organism), "else_pathway_or_metabolite_database": n(pc.and_(left, metabolite)),
            "else_pubchemlite_norman_or_drugbank_only": n(pc.and_(left, pc.invert(metabolite)))}


def cmd_structures(args) -> None:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    t0 = time.time()
    cols = ["molecule_key", "smiles", "exact_mass", "cid", "pmid_count", "in_library", *ANNOTATION_FLAGS]
    t = ds.dataset(POOL).to_table(columns=cols, filter=pc.field("tier") == "A")
    keep, counts = select(t)
    s = t.filter(keep)
    s = s.take(pc.sort_indices(s, sort_keys=[("molecule_key", "ascending")]))
    if len(set(s["molecule_key"].to_pylist())) != s.num_rows:
        raise SystemExit("the pool holds a key twice")
    order = np.empty(s.num_rows, np.int64)
    order[np.random.default_rng(ORDER_SEED).permutation(s.num_rows)] = np.arange(s.num_rows)
    s = s.append_column("order", pa.array(order))
    s = s.take(pc.sort_indices(s, sort_keys=[("order", "ascending")]))
    BUILD.mkdir(parents=True, exist_ok=True)
    tmp = STRUCTURES.with_suffix(".parquet.tmp")
    pq.write_table(s, tmp, compression="zstd")
    tmp.rename(STRUCTURES)
    mass = s["exact_mass"].to_numpy()
    doc = {"what": "the structures GLACIER simulates: annotated, no library spectrum, in the test's mass range", "written": time.strftime("%Y-%m-%d %H:%M"),
           "git_commit": git_commit(), "rule": {"annotation_flags": list(ANNOTATION_FLAGS), "in_library": False, "mass_range": list(MASS_RANGE), "pool_tier": "A"},
           "pool": {"path": shown(POOL), "bytes": POOL.stat().st_size, "tier_A": counts}, "selected": s.num_rows,
           "selected_by_strongest_evidence": evidence(s), "mass_quantiles_5_50_95": [round(float(x), 2) for x in np.quantile(mass, [0.05, 0.5, 0.95])],
           "order_seed": ORDER_SEED, "file": {"path": shown(STRUCTURES), "sha256": sha256(STRUCTURES), "bytes": STRUCTURES.stat().st_size},
           "seconds": round(time.time() - t0, 1)}
    write_json(doc, RESULTS / "structures.json")
    log(f"{s.num_rows:,} structures -> {STRUCTURES.relative_to(ROOT)} ({doc['seconds']} s); record in {(RESULTS / 'structures.json').relative_to(ROOT)}")


# ---------------------------------------------------------------------------------------------------------------------
# simulate

_MODEL = None


def _init(checkpoint: str, threads: int) -> None:
    global _MODEL
    from pipeline.glacier import load
    _MODEL = load(checkpoint, threads=threads)


def _work(task: tuple) -> list:
    """(adduct, energy, [(molecule_key, smiles), ...]) -> the rows, each pair simulated alone (batch 1)."""
    from pipeline.glacier import simulate, strongest
    adduct, energy, chunk = task
    rows = []
    for key, smiles in chunk:
        gs, mz, it, merged, err = None, np.zeros(0), np.zeros(0), 0, ""
        try:
            sim = simulate(_MODEL, [smiles], [energy], adduct, INSTRUMENT, batch_size=1)[0]
            if sim is not None:
                gs, merged = sim.smiles, len(sim.mz)
                mz, it = strongest(sim.mz, sim.intensity)
        except Exception as e:  # noqa: BLE001  one structure must not stop the run; the row says what happened
            err = f"{type(e).__name__}: {e}"[:300]
        rows.append((key, smiles, gs, adduct, float(energy), INSTRUMENT, mz, it, merged, err))
    return rows


def write_shard(rows: list, directory: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pa.table({"molecule_key": pa.array([r[0] for r in rows], pa.string()), "smiles": pa.array([r[1] for r in rows], pa.string()),
                  "glacier_smiles": pa.array([r[2] for r in rows], pa.string()), "adduct": pa.array([r[3] for r in rows], pa.string()),
                  "energy": pa.array([r[4] for r in rows], pa.float64()), "instrument": pa.array([r[5] for r in rows], pa.string()),
                  "mz": pa.array([r[6] for r in rows], pa.list_(pa.float64())), "intensity": pa.array([r[7] for r in rows], pa.list_(pa.float64())),
                  "peaks_merged": pa.array([r[8] for r in rows], pa.int32()), "error": pa.array([r[9] for r in rows], pa.string())})
    directory.mkdir(parents=True, exist_ok=True)
    part = directory / f"part-{len(list(directory.glob('part-*.parquet'))):05d}.parquet"
    tmp = part.with_suffix(".parquet.tmp")
    pq.write_table(t, tmp, compression="zstd")
    tmp.rename(part)
    return part


def done_keys(directory: Path) -> set[str]:
    import pyarrow.parquet as pq
    out: set[str] = set()
    for p in sorted(directory.glob("part-*.parquet")):
        out.update(pq.read_table(p, columns=["molecule_key"])["molecule_key"].to_pylist())
    return out


def shard_summary(directory: Path) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    rows = simulated = errors = peaks = 0
    for p in sorted(directory.glob("part-*.parquet")):
        t = pq.read_table(p, columns=["glacier_smiles", "error", "mz"])
        rows += t.num_rows
        simulated += t.num_rows - t["glacier_smiles"].null_count
        errors += int(pc.sum(pc.not_equal(t["error"], "")).as_py() or 0)
        peaks += int(pc.sum(pc.list_value_length(t["mz"])).as_py() or 0)
    return {"rows": rows, "simulated": simulated, "not_simulated": rows - simulated, "raised": errors,
            "peaks_kept_mean": round(peaks / simulated, 1) if simulated else None, "shards": len(list(directory.glob("part-*.parquet")))}


def simulate_list(keys: list, smiles: list, adduct: str, energy: float, directory: Path, processes: int, threads: int, shard_rows: int = SHARD_ROWS) -> dict:
    """Simulate every (key, SMILES) the directory does not hold yet, in order, and append the shards."""
    import multiprocessing as mp
    have = done_keys(directory) if directory.exists() else set()
    todo = [(k, s) for k, s in zip(keys, smiles) if k not in have]
    log(f"{tag_of(adduct, energy)}: {len(keys):,} structures, {len(have):,} held, {len(todo):,} to simulate on {processes} x {threads} threads")
    t0, made, rows = time.time(), 0, []
    if todo:
        tasks = [(adduct, energy, todo[a:a + CHUNK]) for a in range(0, len(todo), CHUNK)]
        with mp.get_context("spawn").Pool(processes, initializer=_init, initargs=(str(CHECKPOINT), threads)) as pool:
            for res in pool.imap(_work, tasks, chunksize=1):
                rows += res
                made += len(res)
                if len(rows) >= shard_rows:
                    write_shard(rows[:shard_rows], directory)
                    rows = rows[shard_rows:]
                    el = time.time() - t0
                    log(f"  {made:,} of {len(todo):,} ({made / el:.1f} per second; about {(len(todo) - made) / (made / el) / 3600:.1f} h left)")
        if rows:
            write_shard(rows, directory)
    return {"simulated_now": made, "seconds": round(time.time() - t0, 1)}


def cmd_simulate(args) -> None:
    import pyarrow.parquet as pq
    import torch
    if sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise SystemExit(f"{CHECKPOINT}: not the release checkpoint (run `bulk.py install`)")
    structures = Path(args.structures)
    s = pq.read_table(structures, columns=["molecule_key", "smiles", "order"]).to_pandas().sort_values("order")
    if args.limit:
        s = s.head(args.limit)
    threads = args.threads
    processes = args.processes or max(1, len(os.sched_getaffinity(0)) // threads)
    out = Path(args.out) if args.out else SIM_DIR
    for energy in args.energies:
        directory = out / tag_of(args.adduct, energy)
        run = simulate_list(s["molecule_key"].tolist(), s["smiles"].tolist(), args.adduct, float(energy), directory, processes, threads)
        doc = {"contract": CONTRACT, "written": time.strftime("%Y-%m-%d %H:%M"), "git_commit": git_commit(), "adduct": args.adduct, "energy_ev": float(energy),
               "instrument": INSTRUMENT, "store_top": STORE_TOP, "structures": {"path": str(structures), "sha256": sha256(structures), "rows_read": len(s)},
               "checkpoint_sha256": CHECKPOINT_SHA256, "layout": {"processes": processes, "torch_threads": threads, "batch": 1, "chunk": CHUNK},
               "torch": torch.__version__, "this_run": run, "held": shard_summary(directory), "complete": shard_summary(directory)["rows"] == len(s)}
        write_json(doc, directory / "record.json")
        if not args.out and not args.limit:
            write_json(doc, RESULTS / f"simulate_{tag_of(args.adduct, energy)}.json")
        log(f"{tag_of(args.adduct, energy)}: {doc['held']} ({run['seconds']} s)")


# ---------------------------------------------------------------------------------------------------------------------
# parity

def cmd_parity(args) -> None:
    """The copy against the archive's stored simulations ([M+H]+, 35 eV): a seeded sample of each store, simulated here
    one at a time on THREADS threads. The remote-box store was computed on this machine and should be met exactly; the
    laptop's is another machine and is not expected to be (legacy: POLICY.md)."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    from pipeline.glacier import load, simulate, strongest
    model = load(CHECKPOINT, threads=THREADS)
    doc = {"what": "pipeline/glacier against the archive's stored GLACIER simulations ([M+H]+, 35 eV, QTOF)", "written": time.strftime("%Y-%m-%d %H:%M"),
           "git_commit": git_commit(), "torch_threads": THREADS, "sample": args.n, "stores": {}}
    for name, directory in ARCHIVE_SIMS.items():
        parts = sorted(str(p) for p in directory.glob("part-*.parquet"))
        if not parts:
            continue
        t = ds.dataset(parts).to_table(filter=(pc.field("adduct") == "[M+H]+") & (pc.field("energy") == 35.0))
        pick = np.sort(np.random.default_rng(0).choice(t.num_rows, min(args.n, t.num_rows), replace=False))
        t = t.take(pick)
        same_mz = exact = 0
        worst = 0.0
        t0 = time.time()
        for smi, mz, it in zip(t["smiles"].to_pylist(), t["mz"].to_pylist(), t["intensity"].to_pylist()):
            sim = simulate(model, [smi], [35.0], "[M+H]+", INSTRUMENT, batch_size=1)[0]
            m, i = strongest(sim.mz, sim.intensity) if sim is not None else (np.zeros(0), np.zeros(0))
            mz, it = np.asarray(mz), np.asarray(it)
            if len(m) == len(mz) and np.array_equal(m, mz):
                same_mz += 1
                worst = max(worst, float(np.abs(i - it).max()) if len(i) else 0.0)
                exact += int(np.array_equal(i, it))
        doc["stores"][name] = {"path": shown(directory), "rows_at_MH_35": int(ds.dataset(parts).count_rows(filter=(pc.field("adduct") == "[M+H]+") & (pc.field("energy") == 35.0))),
                               "compared": len(pick), "same_peak_positions": same_mz, "bit_identical": exact, "largest_intensity_difference_where_positions_agree": worst,
                               "seconds_per_simulation": round((time.time() - t0) / len(pick), 4)}
        log(f"{name}: {doc['stores'][name]}")
    write_json(doc, RESULTS / "parity.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("install")
    sub.add_parser("structures")
    p = sub.add_parser("parity")
    p.add_argument("--n", type=int, default=200)
    s = sub.add_parser("simulate")
    s.add_argument("--energies", type=float, nargs="+", required=True, help="collision energies in eV, one run after another")
    s.add_argument("--adduct", default="[M+H]+")
    s.add_argument("--limit", type=int, default=None, help="the first N structures of the order only (a trial)")
    s.add_argument("--processes", type=int, default=None, help="default: usable CPUs // threads")
    s.add_argument("--threads", type=int, default=THREADS, help="torch threads per worker")
    s.add_argument("--out", default=None, help="another directory than build/glacier/simulations (a trial, or another list)")
    s.add_argument("--structures", default=str(STRUCTURES), help="the list to simulate: molecule_key, smiles, order (default %(default)s)")
    args = ap.parse_args()
    {"install": cmd_install, "structures": cmd_structures, "parity": cmd_parity, "simulate": cmd_simulate}[args.cmd](args)


if __name__ == "__main__":
    main()
