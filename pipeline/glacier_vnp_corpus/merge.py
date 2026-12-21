"""Merge simulated chunks into the corpus's Parquet shards, audit them, and check GPU-vs-CPU parity.

  merge   extract every downloaded `<label>.tar`, check each chunk's rows against the structure table, and stream
          them into `spectra/spectra_<pol>_<NN>.parquet` (about 100,000 rows per file, `row` joins the structures) plus
          `spectra/MANIFEST.json` (path, rows, bytes, SHA-256 of every file; coverage, empty and NaN counts)
  parity  recompute the first N simulated rows on this CPU with the same code and compare peak lists spectrum by
          spectrum (cosine over 0.01 Da bins, peak-count agreement) -> parity.json; PASS when the mean cosine is
          >= 0.9999, every spectrum is >= 0.99 and the same molecules succeed on both devices. (Fixed before any GPU
          result, from the GLACIER v2 record: TF32 off, 200 molecules, mean 0.99996, min 0.9969.)

  .venv/bin/python -I pipeline/glacier_vnp_corpus/merge.py merge --sim-dir build/w16b_y2_glacier_vnp_corpus/sim/full
  .venv/bin/python -I pipeline/glacier_vnp_corpus/merge.py parity --sim-dir build/w16b_y2_glacier_vnp_corpus/sim/smoke -n 48
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.glacier_vnp_corpus import common as C

ROWS_PER_FILE = 100_000
SPECTRUM_COLS = ("20", "40", "60", "stepped")


def extract_tars(sim_dir: Path) -> list[Path]:
    """Extract each `<label>.tar` into `<label>/` (safe names only) and return every chunk parquet."""
    chunks: list[Path] = []
    for tar in sorted(sim_dir.glob("*.tar")):
        dst = sim_dir / tar.stem
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar, "r") as tf:
            for m in tf.getmembers():
                name = Path(m.name).name
                if not (m.isfile() and name.startswith("chunk_") and name.endswith(".parquet") and name == m.name):
                    raise ValueError(f"unexpected tar member {m.name!r} in {tar}")
                out = dst / name
                if not out.is_file():
                    with tf.extractfile(m) as src:
                        out.write_bytes(src.read())
        chunks.extend(sorted(dst.glob("chunk_*.parquet")))
    return chunks


def merge(sim_dir: Path, structures: Path, out_dir: Path, log=print) -> dict[str, Any]:
    """Stream every chunk (shard, chunk order) into per-polarity files of ROWS_PER_FILE rows; memory stays at about
    one output file per polarity. Each file keeps the structure `row`, so consumers join on it."""
    t0 = time.time()
    chunks = extract_tars(sim_dir)
    if not chunks:
        raise FileNotFoundError(f"no chunks under {sim_dir}")
    st = pq.read_table(structures, columns=["row", "child_ik14"])
    ik_by_row = np.asarray(st.column("child_ik14").to_pylist(), dtype=object)
    n_struct = st.num_rows
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = {"pos": np.zeros(n_struct, bool), "neg": np.zeros(n_struct, bool)}
    buf: dict[str, list[pa.Table]] = {"pos": [], "neg": []}
    nbuf = {"pos": 0, "neg": 0}
    nfile = {"pos": 0, "neg": 0}
    stats = {p: {"rows": 0, "ok": 0, "n_nan_intensities": 0, "n_empty_spectra": {c: 0 for c in SPECTRUM_COLS}} for p in seen}
    files: dict[str, Any] = {}
    n_dup = n_mismatch = 0

    def flush(p: str) -> None:
        if not buf[p]:
            return
        t = pa.concat_tables(buf[p])
        path = out_dir / f"spectra_{p}_{nfile[p]:02d}.parquet"
        pq.write_table(t, path, compression="zstd")
        files[path.name] = {"rows": int(t.num_rows), "bytes": path.stat().st_size, "sha256": C.sha256_file(path)}
        nfile[p] += 1
        buf[p], nbuf[p] = [], 0

    for cp in chunks:
        t = pq.read_table(cp)
        rows = t.column("row").to_numpy()
        if (rows < 0).any() or (rows >= n_struct).any():
            raise ValueError(f"{cp}: row outside the structure table")
        n_mismatch += int((ik_by_row[rows] != np.asarray(t.column("child_ik14").to_pylist(), dtype=object)).sum())
        for p in ("pos", "neg"):
            sub = t.filter(pc.equal(t.column("polarity"), p))
            if sub.num_rows == 0:
                continue
            r = sub.column("row").to_numpy()
            fresh = ~seen[p][r]
            n_dup += int((~fresh).sum())
            if not fresh.all():
                sub = sub.filter(pa.array(fresh))
                r = r[fresh]
            seen[p][r] = True
            s_ = stats[p]
            s_["rows"] += sub.num_rows
            s_["ok"] += int(sub.column("ok").to_numpy(zero_copy_only=False).sum())
            for c in SPECTRUM_COLS:
                s_["n_nan_intensities"] += int(pc.sum(pc.is_nan(pc.list_flatten(sub.column(f"in_{c}")))).as_py() or 0)
                s_["n_empty_spectra"][c] += int(pc.sum(pc.equal(pc.list_value_length(sub.column(f"mz_{c}")), 0)).as_py() or 0)
            buf[p].append(sub)
            nbuf[p] += sub.num_rows
            if nbuf[p] >= ROWS_PER_FILE:
                flush(p)
        del t
    for p in ("pos", "neg"):
        flush(p)
        stats[p]["coverage_of_structures"] = round(float(seen[p].mean()), 6)
        stats[p]["n_structures_missing"] = int((~seen[p]).sum())
    info = {"schema_version": "glacier_vnp_corpus_spectra_manifest/v1", "structures": str(structures),
            "structures_sha256": C.sha256_file(structures), "n_structures": int(n_struct), "n_chunks": len(chunks),
            "n_duplicate_rows_dropped": n_dup, "n_child_ik14_mismatch": n_mismatch, "polarities": stats, "files": files,
            "seconds": round(time.time() - t0, 1)}
    C.atomic_write_json(out_dir / "MANIFEST.json", info)
    log(json.dumps({k: info[k] for k in ("n_structures", "n_chunks", "n_duplicate_rows_dropped", "n_child_ik14_mismatch", "polarities")}, indent=2))
    return info


def _binned_cosine(mz_a, in_a, mz_b, in_b) -> float:
    if len(mz_a) == 0 and len(mz_b) == 0:
        return 1.0
    if len(mz_a) == 0 or len(mz_b) == 0:
        return 0.0
    ba = np.round(np.asarray(mz_a, np.float64) * 100).astype(np.int64)
    bb = np.round(np.asarray(mz_b, np.float64) * 100).astype(np.int64)
    keys = np.union1d(ba, bb)
    va = np.zeros(len(keys))
    vb = np.zeros(len(keys))
    np.maximum.at(va, np.searchsorted(keys, ba), np.asarray(in_a, np.float64))
    np.maximum.at(vb, np.searchsorted(keys, bb), np.asarray(in_b, np.float64))
    den = float(np.sqrt((va ** 2).sum() * (vb ** 2).sum()))
    return float((va * vb).sum() / den) if den > 0 else 0.0


def parity(sim_dir: Path, structures: Path, n: int, out: Path, *, batch_size: int = 96, log=print) -> dict[str, Any]:
    """Recompute the first `n` simulated rows on CPU and compare with the downloaded (GPU) spectra."""
    from pipeline.glacier.timstof import load_checkpoint
    from pipeline.glacier_vnp_corpus import simulate as S

    chunks = extract_tars(sim_dir)
    gpu = pa.concat_tables([pq.read_table(p) for p in chunks]).to_pandas()
    # a rerun leaves the earlier tar as `<label>.part<time>.tar`, which sorts before the new `<label>.tar`: keep the newest
    gpu = gpu.drop_duplicates(["row", "polarity"], keep="last")
    rows = sorted(gpu["row"].unique().tolist())[: int(n)]
    st = pq.read_table(structures, columns=["row", "child_smiles"]).to_pandas().set_index("row")
    smis = [st.loc[r, "child_smiles"] for r in rows]
    pols = sorted(gpu["polarity"].unique().tolist())
    models = {p: load_checkpoint(C.POS_CKPT if p == "pos" else C.NEG_CKPT, threads=1, device="cpu") for p in pols}
    for m in models.values():
        m.eval()
    res, ok = S.simulate_smiles(models, smis, device="cpu", batch_size=batch_size)
    g = gpu.set_index(["row", "polarity"])
    ok_mismatch = sum(int((bool(ok[i]) and len(res[p][i]["mz_stepped"]) > 0) != bool(g.loc[(r, p), "ok"]))
                      for i, r in enumerate(rows) for p in pols)
    cos: list[float] = []
    same_n = total = 0
    worst: list[tuple[float, int, str, str]] = []
    for i, r in enumerate(rows):
        for p in pols:
            grow = g.loc[(r, p)]
            for c in SPECTRUM_COLS:
                a_mz, a_in = res[p][i][f"mz_{c}"], res[p][i][f"in_{c}"]
                b_mz, b_in = np.asarray(grow[f"mz_{c}"]), np.asarray(grow[f"in_{c}"])
                v = _binned_cosine(a_mz, a_in, b_mz, b_in)
                cos.append(v)
                worst.append((v, int(r), p, c))
                same_n += int(len(a_mz) == len(b_mz))
                total += 1
    arr = np.asarray(cos)
    worst.sort()
    rep = {
        "n_molecules": len(rows), "polarities": pols, "n_spectra": int(total), "cpu_ok": int(ok.sum()),
        "ok_mismatch": int(ok_mismatch),
        "cosine_min": float(arr.min()), "cosine_p01": float(np.quantile(arr, 0.01)), "cosine_median": float(np.median(arr)),
        "cosine_mean": float(arr.mean()), "frac_cosine_ge_0999": float((arr >= 0.999).mean()),
        "frac_same_peak_count": round(same_n / max(1, total), 6),
        "worst5": [{"cosine": round(v, 6), "row": r, "polarity": p, "spectrum": c} for v, r, p, c in worst[:5]],
        "criterion": "mean >= 0.9999 and min >= 0.99 and ok_mismatch == 0",
    }
    rep["verdict"] = "PASS" if (rep["cosine_mean"] >= 0.9999 and rep["cosine_min"] >= 0.99 and ok_mismatch == 0) else "FAIL"
    C.atomic_write_json(out, rep)
    log(json.dumps(rep, indent=2))
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["merge", "parity"])
    ap.add_argument("--sim-dir", type=Path, required=True)
    ap.add_argument("--structures", type=Path, default=C.WORK / "structures_1m.parquet")
    ap.add_argument("--out-dir", type=Path, default=C.WORK / "spectra")
    ap.add_argument("-n", type=int, default=48)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.command == "merge":
        merge(a.sim_dir, a.structures, a.out_dir)
        return 0
    rep = parity(a.sim_dir, a.structures, a.n, a.out or (a.sim_dir / "parity.json"))
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
