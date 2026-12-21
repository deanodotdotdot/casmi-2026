"""Independent check of the merged Track Y2 spectra (the script behind `spectra_verify.json`).

It trusts nothing `merge.py` computed. It re-hashes every spectra file and compares rows, bytes and SHA-256 with
`spectra/MANIFEST.json`. For each polarity it checks that the structure rows 0 to n-1 appear exactly once and that
each row's `child_ik14` equals the structure table's. It counts `ok` rows, empty spectra, NaN or negative
intensities, peak counts above the limits (64 per energy, 100 stepped), m/z that goes down inside a spectrum, and base
peaks other than 1.0. Adjacent peaks with exactly equal m/z are counted and reported, not failed: GLACIER itself
emits them for a few molecules (the same code on CPU gives the same ties), so they are a property of the simulator. Then it recomputes a seeded random sample of molecules from all 3 shards on this CPU with the same
models and compares spectrum by spectrum, with the smoke run's criterion fixed before any GPU result (mean cosine
>= 0.9999, every spectrum >= 0.99, the same molecules succeed). A row mix-up between shards would fail this check.

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/w16b_y2_glacier_vnp_corpus/verify_spectra.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.glacier_vnp_corpus import common as C

ENERGY = ("20", "40", "60")
LIMIT = {"20": 64, "40": 64, "60": 64, "stepped": 100}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def list_checks(mz_col, in_col) -> dict[str, int | float]:
    """Counts over one spectrum column (a chunked list array): empty, too many peaks, NaN/negative intensity,
    m/z going down or exactly equal between adjacent peaks of one spectrum, and the largest |base peak - 1|."""
    mz = mz_col.combine_chunks()
    it = in_col.combine_chunks()
    n_mz = pc.list_value_length(mz).to_numpy(zero_copy_only=False)
    n_in = pc.list_value_length(it).to_numpy(zero_copy_only=False)
    fm = pc.list_flatten(mz).to_numpy(zero_copy_only=False).astype(np.float64)
    fi = pc.list_flatten(it).to_numpy(zero_copy_only=False).astype(np.float64)
    starts = np.concatenate([[0], np.cumsum(n_mz)[:-1]])
    d = np.diff(fm)
    inside = np.ones(len(d), bool)
    first = starts[(n_mz > 0) & (starts > 0)]
    inside[first - 1] = False  # the step from one spectrum's last peak to the next spectrum's first peak
    nonempty = n_in > 0
    base = np.maximum.reduceat(fi, starts[nonempty]) if nonempty.any() else np.zeros(0)
    return {
        "n_empty": int((n_mz == 0).sum()),
        "n_mz_in_length_mismatch": int((n_mz != n_in).sum()),
        "max_peaks": int(n_mz.max()) if len(n_mz) else 0,
        "n_nan_or_negative_intensity": int((~np.isfinite(fi)).sum() + (fi < 0).sum()),
        "n_nan_mz": int((~np.isfinite(fm)).sum()),
        "n_mz_descending": int((d[inside] < 0).sum()),
        "n_mz_equal_adjacent": int((d[inside] == 0).sum()),
        "n_spectra_with_equal_mz": int(len(np.unique(np.searchsorted(starts, np.flatnonzero(inside & (d == 0)), side="right")))),
        "max_abs_base_minus_1": float(np.abs(base - 1.0).max()) if len(base) else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spectra-dir", type=Path, default=C.WORK / "spectra")
    ap.add_argument("--structures", type=Path, default=C.WORK / "structures_1m.parquet")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "spectra_verify.json")
    ap.add_argument("--n-parity", type=int, default=48)
    ap.add_argument("--seed", type=int, default=20261208)
    a = ap.parse_args(argv)
    t0 = time.time()

    man = json.loads((a.spectra_dir / "MANIFEST.json").read_text())
    files = sorted(a.spectra_dir.glob("spectra_*.parquet"))
    file_rep: dict[str, dict] = {}
    n_file_mismatch = 0
    for f in files:
        m = man["files"].get(f.name, {})
        rows = pq.ParquetFile(f).metadata.num_rows
        rec = {"rows": rows, "bytes": f.stat().st_size, "sha256": sha256(f)}
        rec["matches_manifest"] = (m.get("rows"), m.get("bytes"), m.get("sha256")) == (rows, rec["bytes"], rec["sha256"])
        n_file_mismatch += int(not rec["matches_manifest"])
        file_rep[f.name] = rec
    missing_from_disk = sorted(set(man["files"]) - set(file_rep))

    st = pq.read_table(a.structures, columns=["row", "child_ik14", "child_smiles"])
    n = st.num_rows
    if not np.array_equal(st.column("row").to_numpy(), np.arange(n)):
        raise ValueError("structure rows are not 0..n-1")
    ik = np.asarray(st.column("child_ik14").to_pylist(), dtype=object)

    pol_rep: dict[str, dict] = {}
    where: dict[tuple[int, str], tuple[Path, int]] = {}
    rng = np.random.default_rng(a.seed)
    sample = np.sort(rng.choice(n, size=a.n_parity, replace=False))
    sample_set = set(sample.tolist())
    for p in ("pos", "neg"):
        count = np.zeros(n, np.int64)
        agg = {"rows": 0, "ok": 0, "n_wrong_polarity": 0, "n_child_ik14_mismatch": 0,
               "spectra": {c: {"n_empty": 0, "n_mz_in_length_mismatch": 0, "max_peaks": 0,
                               "n_nan_or_negative_intensity": 0, "n_nan_mz": 0, "n_mz_descending": 0,
                               "n_mz_equal_adjacent": 0, "n_spectra_with_equal_mz": 0, "max_abs_base_minus_1": 0.0} for c in LIMIT}}
        for f in [f for f in files if f.name.startswith(f"spectra_{p}_")]:
            t = pq.read_table(f)
            r = t.column("row").to_numpy()
            np.add.at(count, r, 1)
            agg["rows"] += t.num_rows
            agg["ok"] += int(t.column("ok").to_numpy(zero_copy_only=False).sum())
            agg["n_wrong_polarity"] += int(pc.sum(pc.not_equal(t.column("polarity"), p)).as_py() or 0)
            agg["n_child_ik14_mismatch"] += int((ik[r] != np.asarray(t.column("child_ik14").to_pylist(), dtype=object)).sum())
            for c in LIMIT:
                s = list_checks(t.column(f"mz_{c}"), t.column(f"in_{c}"))
                g = agg["spectra"][c]
                for k, v in s.items():
                    g[k] = max(g[k], v) if k in ("max_peaks", "max_abs_base_minus_1") else g[k] + v
            for i in np.flatnonzero(np.isin(r, sample)):
                where[(int(r[i]), p)] = (f, int(i))
            del t
        agg["n_rows_missing"] = int((count == 0).sum())
        agg["n_rows_duplicated"] = int((count > 1).sum())
        agg["n_over_peak_limit"] = {c: int(agg["spectra"][c]["max_peaks"] > LIMIT[c]) for c in LIMIT}
        pol_rep[p] = agg

    # CPU recomputation of the sample, all shards
    from pipeline.glacier.timstof import load_checkpoint
    from pipeline.glacier_vnp_corpus import simulate as S
    from pipeline.glacier_vnp_corpus.merge import SPECTRUM_COLS, _binned_cosine

    rows = sample.tolist()
    smis = [st.column("child_smiles")[r].as_py() for r in rows]
    models = {p: load_checkpoint(C.POS_CKPT if p == "pos" else C.NEG_CKPT, threads=1, device="cpu") for p in ("pos", "neg")}
    for m in models.values():
        m.eval()
    res, ok = S.simulate_smiles(models, smis, device="cpu")
    need: dict[Path, list[int]] = {}
    for (r, p), (f, i) in where.items():
        need.setdefault(f, []).append(i)
    got: dict[tuple[int, str], dict] = {}
    for f, idx in need.items():
        sub = pq.read_table(f).take(sorted(idx)).to_pylist()
        for g in sub:
            got[(int(g["row"]), g["polarity"])] = g
        del sub
    cos, worst = [], []
    ok_mismatch = same_n = total = 0
    for j, r in enumerate(rows):
        for p in ("pos", "neg"):
            g = got[(r, p)]
            cpu_ok = bool(ok[j]) and len(res[p][j]["mz_stepped"]) > 0
            ok_mismatch += int(cpu_ok != bool(g["ok"]))
            for c in SPECTRUM_COLS:
                v = _binned_cosine(res[p][j][f"mz_{c}"], res[p][j][f"in_{c}"], np.asarray(g[f"mz_{c}"]), np.asarray(g[f"in_{c}"]))
                cos.append(v)
                worst.append((round(v, 6), int(r), p, c))
                same_n += int(len(res[p][j][f"mz_{c}"]) == len(g[f"mz_{c}"]))
                total += 1
    arr = np.asarray(cos)
    worst.sort()
    # launch.py assigns shards by stride (select_shard_indices: shard k holds rows k, k+3, ...), and each shard's 3
    # simulator processes stride again over the shard's rows
    shard_of = {r: f"shard_{r % 3:02d}_p{(r // 3) % 3}" for r in rows}
    parity = {
        "seed": a.seed, "n_molecules": len(rows), "n_spectra": total,
        "molecules_per_shard": {s: sum(v == s for v in shard_of.values()) for s in sorted(set(shard_of.values()))},
        "ok_mismatch": ok_mismatch, "cosine_mean": float(arr.mean()), "cosine_min": float(arr.min()),
        "cosine_p01": float(np.quantile(arr, 0.01)), "frac_same_peak_count": round(same_n / max(1, total), 6),
        "worst5": [{"cosine": v, "row": r, "polarity": p, "spectrum": c} for v, r, p, c in worst[:5]],
        "criterion": "mean >= 0.9999 and min >= 0.99 and ok_mismatch == 0",
    }
    parity["verdict"] = "PASS" if (parity["cosine_mean"] >= 0.9999 and parity["cosine_min"] >= 0.99 and ok_mismatch == 0) else "FAIL"

    zero_counts = {
        "files_not_matching_manifest": n_file_mismatch,
        "manifest_files_missing_on_disk": len(missing_from_disk),
        **{f"{p}_{k}": pol_rep[p][k] for p in pol_rep for k in ("n_rows_missing", "n_rows_duplicated", "n_wrong_polarity", "n_child_ik14_mismatch")},
        **{f"{p}_{c}_{k}": pol_rep[p]["spectra"][c][k] for p in pol_rep for c in LIMIT
           for k in ("n_empty", "n_mz_in_length_mismatch", "n_nan_or_negative_intensity", "n_nan_mz", "n_mz_descending")},
        **{f"{p}_{c}_base_peak_not_1": int(pol_rep[p]["spectra"][c]["max_abs_base_minus_1"] > 1e-6) for p in pol_rep for c in LIMIT},
        **{f"{p}_{c}_over_peak_limit": pol_rep[p]["n_over_peak_limit"][c] for p in pol_rep for c in LIMIT},
    }
    rep = {
        "schema_version": "glacier_vnp_corpus_spectra_verify/v1",
        "structures_sha256": sha256(a.structures), "n_structures": n,
        "manifest_sha256": sha256(a.spectra_dir / "MANIFEST.json"),
        "files": file_rep, "polarities": pol_rep, "zero_counts": zero_counts,
        "n_nonzero_counts": int(sum(v != 0 for v in zero_counts.values())),
        "equal_adjacent_mz": {f"{p}_{c}": [pol_rep[p]["spectra"][c]["n_mz_equal_adjacent"], pol_rep[p]["spectra"][c]["n_spectra_with_equal_mz"]]
                              for p in pol_rep for c in LIMIT},
        "cpu_parity": parity, "seconds": round(time.time() - t0, 1),
    }
    rep["verdict"] = "PASS" if (rep["n_nonzero_counts"] == 0 and parity["verdict"] == "PASS"
                                and all(pol_rep[p]["rows"] == n for p in pol_rep)) else "FAIL"
    C.atomic_write_json(a.out, rep)
    print(json.dumps({k: rep[k] for k in ("n_structures", "n_nonzero_counts", "verdict")} | {
        "rows": {p: pol_rep[p]["rows"] for p in pol_rep}, "ok": {p: pol_rep[p]["ok"] for p in pol_rep},
        "parity": {k: parity[k] for k in ("n_molecules", "molecules_per_shard", "cosine_mean", "cosine_min", "ok_mismatch", "verdict")}}, indent=2))
    return 0 if rep["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
