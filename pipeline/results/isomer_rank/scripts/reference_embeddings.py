"""The ranker's spectrum tower run on the reference spectra (17 November 2026): one embedding per library molecule, the
input of the embedding-analogue experiment (embedding_analogues.py).

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/reference_embeddings.py plan
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/reference_embeddings.py embed --worker I --workers N [--threads 1]
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/reference_embeddings.py merge

plan   chooses the spectra, without reading any answer: per library molecule (competition key) of the reference file one
       spectrum, by its adduct ([M+H]+ first, then [M-H]-, then any other; [2M...] last), then its instrument class
       (timsTOF, QTOF, Orbitrap, then any other), then at least 5 peaks, then a hash of its observation key. The
       molecules are ordered for embedding: those with a spectrum from any source other than enveda-180 first (the
       public libraries, the natural-product collections among them), then enveda-180's, each group in the order of a
       hash of the key; so whatever is embedded by a deadline is a prefix of that order.
embed  worker I of N embeds every N-th chunk of the plan (CHUNK spectra), in the plan's order, with the stage's
       featuriser and the ranker sim67 (the shipped `ranker` set's checkpoint) under bfloat16 autocast on the CPU (twice
       as fast as float32 here; on a sample of 256 reference spectra the cosines between float32 and bfloat16 embeddings
       differ by 0.0003 on average and 0.0024 at most); each chunk a float16 file. A chunk already written is skipped.
merge  the chunks written so far into one file: embeddings.npy (float16, unit rows), spectrum.npy (the reference
       spectrum of each row, int64), record.json.
library the stage's embeddings file (pipeline/isomer_rank/embedding_term.py, `Library`) from the merged rows: embeddings.npy,
       keys.npy (each row's competition key, S14), observation_key.npy (S20, what a hide file names), record.json; in
       this checkout's build/isomer_rank/embedding_library (--out), the first --rows rows only when given.

The collision energies come from the cleaned table (build/clean/combined.parquet, by observation key); the reference
file does not hold them. The instrument is not an input of sim67 (`use_instrument_token` false).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from pipeline.paths import INPUTS as SHARED_BUILD  # noqa: E402  (the main checkout's build/)

OUT = ROOT / "build" / "isomer_rank" / "reference_embeddings"
REFERENCE = SHARED_BUILD / "isomer_rank" / "reference"
TABLE = SHARED_BUILD / "clean" / "combined.parquet"
RANKER = SHARED_BUILD / "isomer_rank" / "ranker" / "sim67.pt"
CHUNK = 1024
BATCH = 32
ADDUCT_RANK = {"[M+H]+": 0, "[M-H]-": 1}
INSTRUMENT_RANK = {"timsTOF": 0, "QTOF": 1, "Orbitrap": 2}


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def h64(values) -> np.ndarray:
    return np.array([int.from_bytes(hashlib.blake2b(str(v).encode(), digest_size=8).digest(), "little") >> 1 for v in values], np.int64)


def cmd_plan(a) -> None:
    import pyarrow.parquet as pq
    from pipeline.isomer_rank.reference import Reference
    OUT.mkdir(parents=True, exist_ok=True)
    ref = Reference(REFERENCE)
    t = pq.read_table(TABLE, columns=["observation_key", "instrument_class", "ingest_lib", "collision_energy_ev"]).to_pandas()
    pos = ref.spectra_of_observation_keys(t.observation_key.tolist())
    if (pos < 0).any():
        raise SystemExit(f"{int((pos < 0).sum())} rows of the table are not in the reference file")
    n = ref.n
    instr = np.full(n, 3, np.int8)
    instr[pos] = [INSTRUMENT_RANK.get(x, 3) for x in t.instrument_class]
    public = np.zeros(n, bool)
    public[pos] = (t.ingest_lib != "enveda-180").to_numpy()
    energies = np.empty(n, object)
    energies[pos] = t.collision_energy_ev.to_numpy()
    adducts = ref.adducts
    a_rank_of = np.array([ADDUCT_RANK.get(x, 3 if x.startswith("[2M") or x.startswith("[3M") else 2) for x in adducts], np.int8)
    sk = np.asarray(ref.spectrum_key, np.int64)
    arank = a_rank_of[np.asarray(ref.spectrum_adduct, np.int64)]
    npk = np.diff(np.asarray(ref.spectrum_peak_starts))
    few = (npk < 5).astype(np.int8)
    hsh = h64(np.asarray(ref.spectrum_observation_key))
    order = np.lexsort((hsh, few, instr, arank, sk))
    first = order[np.r_[True, sk[order][1:] != sk[order][:-1]]]  # one spectrum per key
    key_public = np.zeros(len(ref.keys), bool)
    np.logical_or.at(key_public, sk, public)
    kh = h64(ref.keys)
    chosen_keys = sk[first]
    prio = np.lexsort((kh[chosen_keys], ~key_public[chosen_keys]))
    plan = first[prio]
    np.save(OUT / "plan.npy", plan)
    en = [list(map(float, e)) if e is not None else None for e in energies[plan]]
    (OUT / "plan_energies.json").write_text(json.dumps(en))
    rec = {"spectra": int(len(plan)), "keys_public_first": int(key_public[chosen_keys].sum()),
           "by_adduct": {adducts[i]: int(c) for i, c in enumerate(np.bincount(np.asarray(ref.spectrum_adduct)[plan], minlength=len(adducts))) if c},
           "by_instrument_rank": np.bincount(instr[plan], minlength=4).tolist(), "with_fewer_than_5_peaks": int(few[plan].sum())}
    (OUT / "plan.json").write_text(json.dumps(rec, indent=1))
    log(f"plan: {rec}")


def cmd_embed(a) -> None:
    import torch
    from pipeline.isomer_rank.contrastive import Ranker
    from pipeline.isomer_rank.featurise import query_batch
    from pipeline.isomer_rank.reference import Reference
    torch.set_num_threads(a.threads)
    ref = Reference(REFERENCE)
    plan = np.load(OUT / "plan.npy")
    energies = json.loads((OUT / "plan_energies.json").read_text())
    r = Ranker(RANKER, threads=a.threads, log=log)
    ps = np.asarray(ref.spectrum_peak_starts)
    chunks = OUT / "chunks"
    chunks.mkdir(exist_ok=True)
    n_chunks = (len(plan) + CHUNK - 1) // CHUNK
    t0, done = time.time(), 0
    for c in range(a.worker, n_chunks, a.workers):
        f = chunks / f"{c:05d}.npy"
        if f.exists():
            continue
        idx = plan[c * CHUNK:(c + 1) * CHUNK]
        en = energies[c * CHUNK:(c + 1) * CHUNK]
        mzs = [np.asarray(ref.peak_mz[ps[i]:ps[i + 1]]) for i in idx]
        its = [np.asarray(ref.peak_intensity[ps[i]:ps[i + 1]]) for i in idx]
        prec = [float(ref.spectrum_precursor_mz[i]) for i in idx]
        add = [ref.adducts[int(ref.spectrum_adduct[i])] for i in idx]
        out = []
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            for i in range(0, len(idx), BATCH):
                s = slice(i, i + BATCH)
                b = query_batch(mzs[s], its[s], prec[s], add[s], ["unknown"] * len(mzs[s]), en[s])
                out.append(r.model.encode_spectra(b).float().numpy())
        e = np.concatenate(out)
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        tmp = chunks / f".{c:05d}.tmp.npy"
        np.save(tmp, e.astype(np.float16))
        tmp.rename(f)
        done += len(idx)
        log(f"worker {a.worker}: chunk {c} of {n_chunks} ({done / (time.time() - t0):.1f} spectra/s)")


def cmd_merge(a) -> None:
    plan = np.load(OUT / "plan.npy")
    files = sorted((OUT / "chunks").glob("[0-9]*.npy"))
    have = sorted(int(f.stem) for f in files)
    # the longest prefix of chunks, so that the embedded spectra are a prefix of the plan's order
    prefix = 0
    while prefix < len(have) and have[prefix] == prefix:
        prefix += 1
    keep = have if a.all else list(range(prefix if a.chunks is None else min(prefix, a.chunks)))
    e = np.concatenate([np.load(OUT / "chunks" / f"{c:05d}.npy") for c in keep]) if keep else np.zeros((0, 1024), np.float16)
    idx = np.concatenate([plan[c * CHUNK:(c + 1) * CHUNK] for c in keep]) if keep else np.zeros(0, np.int64)
    dest = Path(a.out) if a.out else OUT
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / "embeddings.npy", e)
    np.save(dest / "spectrum.npy", idx.astype(np.int64))
    rec = {"what": "the ranker sim67's spectrum embeddings (bfloat16 autocast on the CPU, stored float16, unit rows) of one reference spectrum "
           "per library molecule, the plan's order (reference_embeddings.py)", "rows": int(len(idx)), "plan_rows": int(len(plan)),
           "chunks": len(keep), "prefix_of_the_plan": not a.all or keep == list(range(len(keep))), "bytes": int(e.nbytes),
           "finite": bool(np.isfinite(e.astype(np.float32)).all())}
    (dest / "record.json").write_text(json.dumps(rec, indent=1))
    log(f"merge: {rec}")


def cmd_library(a) -> None:
    import shutil
    from pipeline.isomer_rank.reference import Reference
    ref = Reference(REFERENCE)
    src = Path(a.merge) if a.merge else OUT
    e = np.load(src / "embeddings.npy", mmap_mode="r")
    spec = np.load(src / "spectrum.npy")
    n = len(spec) if a.rows is None else min(int(a.rows), len(spec))
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    np.save(out / "embeddings.npy", np.ascontiguousarray(e[:n]))
    np.save(out / "keys.npy", ref.keys[np.asarray(ref.spectrum_key, np.int64)[spec[:n]]])
    np.save(out / "observation_key.npy", np.asarray(ref.spectrum_observation_key)[spec[:n]])
    rec = {**json.loads((src / "record.json").read_text()), "rows": int(n), "library_rows_of_the_merge": int(len(spec)),
           "reference": {"path": str(REFERENCE), "record_sha256": hashlib.sha256((REFERENCE / "record.json").read_bytes()).hexdigest()},
           "bytes": int(sum((out / f).stat().st_size for f in ("embeddings.npy", "keys.npy", "observation_key.npy")))}
    (out / "record.json").write_text(json.dumps(rec, indent=1))
    log(f"library: {n:,} rows, {rec['bytes'] / 2**20:.0f} MiB in {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    s = sub.add_parser("embed")
    s.add_argument("--worker", type=int, required=True)
    s.add_argument("--workers", type=int, required=True)
    s.add_argument("--threads", type=int, default=1)
    s = sub.add_parser("merge")
    s.add_argument("--all", action="store_true", help="every chunk written, not only the plan's prefix")
    s.add_argument("--chunks", type=int, default=None, help="the first CHUNKS chunks only (147: the 150,528 rows of the reading of 17 November 2026)")
    s.add_argument("--out", default=None, help="another directory for the merge (default: beside the chunks)")
    s = sub.add_parser("library")
    s.add_argument("--out", default=str(ROOT / "build" / "isomer_rank" / "embedding_library"))
    s.add_argument("--rows", type=int, default=None, help="the first ROWS rows of the merge only")
    s.add_argument("--merge", default=None, help="the merge to read (default: beside the chunks)")
    a = ap.parse_args()
    {"plan": cmd_plan, "embed": cmd_embed, "merge": cmd_merge, "library": cmd_library}[a.cmd](a)


if __name__ == "__main__":
    main()
