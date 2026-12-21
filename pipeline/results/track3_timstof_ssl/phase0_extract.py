"""Phase 0 of #14a: extract the MS2 spectra of the downloaded timsTOF runs, filter them as DreaMS prepared its GeMS-A10
set, remove near duplicates, count them and compare them with the timsTOF spectra this repository already has.

Reader: `timsrust_pyo3` 0.4.1 (Apache-2.0; installed with `pip install --target` into build/track3_timstof_ssl/pylib),
`read_all_spectra(<run>.d)`: one DDA-PASEF MS2 spectrum per precursor, the precursor's PASEF frames summed and
centroided by timsrust (smoothing and centroiding windows of 1 TOF bin, its defaults). No vendor library. The
precursor's table in `analysis.tdf` (SQLite, opened read-only and immutable) gives the monoisotopic m/z, the charge and
the parent MS1 frame, whose `Polarity` gives the ion mode. `Spectrum.index + 1` is `Precursors.Id` (checked on every
spectrum: the precursor m/z that timsrust reports must equal the table's monoisotopic or largest-peak m/z).

Per spectrum, in this order (each step's losses are counted per run):
  1. precursor m/z = `MonoisotopicMz`, else `LargestPeakMz`; charge = `Precursors.Charge` (NULL: unknown);
  2. the repository's own cleaning, `clean.peaks.clean_peaks` (drop peaks above the precursor + 2 Da, merge points
     within 20 ppm at their local maxima, drop peaks under 0.1 % of the base peak, at most 300 peaks, base peak = 1);
  3. DreaMS's `DataFormatA.val_spec` (dreams/utils/dformats.py, MIT, commit dbec3a0b): charge 1 when the charge is
     known (DreaMS's check passes a missing charge; timsTOF leaves it NULL when no isotope pattern was found, and then
     the precursor m/z is the largest peak's: such spectra are kept and flagged `charge_known` false), MS level 2,
     precursor m/z <= 1000, 3 to 128 peaks, largest m/z <= 1000, intensity amplitude (max / min) >= 20, at least 3
     peaks above 0.1 of the base peak;
  4. near duplicates: DreaMS's LSH (dreams/algorithms/lsh/lsh.py: intensities summed into 1-Da bins from 0 to 1000,
     50 random hyperplanes from `np.random.seed(3); randn(50, 1000)`, the sign pattern as the cluster key); at most 10
     spectra per cluster kept (GeMS-A10), chosen at random with a fixed seed, over all runs of all sets together.

Writes (this worktree's build/, never the main checkout's):
  build/track3_timstof_ssl/unlabelled/spectra.parquet   every spectrum that passed 1-3, with `kept` (step 4)
  build/track3_timstof_ssl/unlabelled/manifest.json     counts, SHA-256 of the parquet, the inputs' SHA-256 (from
                                                        phase0_downloads.json)
  pipeline/results/track3_timstof_ssl/phase0_extract.json  the counts, the comparison with the cleaned table's timsTOF
                                                        spectra and with the evaluation and competition spectra

Every kept spectrum that the overlap audit matches (any reference set but the self-check) is flagged `excluded_overlap`
in spectra.parquet, and prepare_packs.py leaves it out of training.

The comparison (`compare`): precursor m/z and peak-count quantiles, the share of adjacent peak gaps under 60 ppm, for
the kept spectra against the cleaned table's `enveda-np-examples` (the competition train file's Enveda natural
products), `enveda-180` (a fixed sample) and `gnps` timsTOF rows. The overlap audit (`overlap`) counts kept spectra that
match a spectrum of the competition train file's timsTOF rows (enveda-np-examples, gnps), of the four development
datasets' own queries (their widest view, up to 16 spectra per molecule; no CASMI dataset) or of the competition test
file on this box: precursor within 10 ppm and a binned cosine (0.02 Da bins, square-root intensities) of 0.90 or more.

    nice -n 10 .venv/bin/python -I pipeline/results/track3_timstof_ssl/phase0_extract.py --processes 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.peaks import clean_peaks  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = ROOT / "build" / "track3_timstof_ssl"
PYLIB = WORK / "pylib"
MASSIVE = WORK / "massive"
OUT_DIR = WORK / "unlabelled"
SEED = 20261203
LSH_CAP = 10
# DreaMS DataFormatA (dformats.py)
A = {"min_peaks_n": 3, "max_peaks_n": 128, "charge": 1, "min_intensity_ampl": 20.0, "max_prec_mz": 1000.0, "max_mz": 1000.0,
     "high_intensity_thld": 0.1}
LSH_BIN, LSH_MAX_MZ, LSH_PLANES, LSH_SEED = 1.0, 1000.0, 50, 3
CLOSE_PPM = 60.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def lsh_planes() -> np.ndarray:
    """DreaMS's hyperplanes: `np.random.seed(3); np.random.randn(50, 1000)` (the legacy global generator's stream)."""
    return np.random.RandomState(LSH_SEED).randn(LSH_PLANES, int(LSH_MAX_MZ / LSH_BIN))


def lsh_key(mz: np.ndarray, it: np.ndarray, planes: np.ndarray) -> int:
    """The sign pattern of the binned spectrum's projections, packed into an int (DreaMS hashes the same bits)."""
    v = np.zeros(planes.shape[1], np.float64)
    b = np.floor(np.asarray(mz, np.float64) / LSH_BIN).astype(np.int64)
    ok = (b >= 0) & (b < planes.shape[1])
    np.add.at(v, b[ok], np.asarray(it, np.float64)[ok])
    bits = (planes @ v) >= 0
    return int.from_bytes(np.packbits(bits.astype(np.uint8), bitorder="little").tobytes(), "little")  # 50 bits


def dreams_a_check(mz: np.ndarray, rel: np.ndarray, prec: float, charge: int | None) -> str | None:
    """None when the spectrum passes DataFormatA.val_spec; else the first failed check's name (its order)."""
    if charge is not None and charge != A["charge"]:
        return "charge_not_1"
    if prec > A["max_prec_mz"]:
        return "precursor_over_1000"
    if len(mz) < A["min_peaks_n"] or len(mz) > A["max_peaks_n"]:
        return "peaks_not_3_to_128"
    if float(mz.max()) > A["max_mz"]:
        return "mz_over_1000"
    if float(rel.max() / rel.min()) < A["min_intensity_ampl"]:
        return "amplitude_under_20"
    if int((rel > A["high_intensity_thld"]).sum()) < A["min_peaks_n"]:
        return "under_3_high_peaks"
    return None


def _tdf_tables(run: Path) -> tuple[dict[int, tuple[float, int | None, int]], dict[int, str]]:
    uri = f"file:{run / 'analysis.tdf'}?mode=ro&immutable=1"
    con = sqlite3.connect(uri, uri=True)
    try:
        prec = {}
        for pid, mono, large, chg, parent in con.execute("SELECT Id, MonoisotopicMz, LargestPeakMz, Charge, Parent FROM Precursors"):
            mz = float(mono) if mono is not None else float(large)
            prec[int(pid)] = (mz, (int(chg) if chg is not None else None), int(parent), float(large) if large is not None else float("nan"))
        pol = {int(fid): str(p) for fid, p in con.execute("SELECT Id, Polarity FROM Frames")}
    finally:
        con.close()
    return prec, pol


def extract_run(task: tuple[str, str, str]) -> dict:
    """One run: the spectra that pass steps 1-3 and the run's counts."""
    msv, run_s, pylib = task
    if pylib not in sys.path:
        sys.path.insert(0, pylib)
    import timsrust_pyo3 as tr  # noqa: PLC0415 - the binding lives in this worktree's build/
    run = Path(run_s)
    t0 = time.time()
    prec, pol = _tdf_tables(run)
    spectra = tr.read_all_spectra(str(run))
    planes = lsh_planes()
    counts = {"spectra": len(spectra), "precursor_mismatch": 0, "no_precursor_row": 0, "cleaned_empty": 0, "polarity": {}}
    fail: dict[str, int] = {}
    rows = []
    for s in spectra:
        pid = int(s.index) + 1
        row = prec.get(pid)
        if row is None:
            counts["no_precursor_row"] += 1
            continue
        mz_p, charge, parent, large = row
        # timsrust gives m/z 0 when MonoisotopicMz is NULL; otherwise its m/z must be the table's
        if float(s.precursor.mz) != 0.0 and not (abs(float(s.precursor.mz) - mz_p) < 1e-6 or abs(float(s.precursor.mz) - large) < 1e-6):
            counts["precursor_mismatch"] += 1
            continue
        polarity = pol.get(parent, "?")
        counts["polarity"][polarity] = counts["polarity"].get(polarity, 0) + 1
        c = clean_peaks(np.asarray(s.mz_values, np.float64), np.asarray(s.intensities, np.float64), mz_p)
        if c is None:
            counts["cleaned_empty"] += 1
            continue
        mz, rel, n_raw, discarded = c
        why = dreams_a_check(mz, rel, mz_p, charge)
        if why is not None:
            fail[why] = fail.get(why, 0) + 1
            continue
        rows.append({"dataset": msv, "run": run.name, "precursor_id": pid, "rt_s": float(s.precursor.rt), "im": float(s.precursor.im),
                     "precursor_mz": mz_p, "charge": int(charge or 0), "charge_known": charge is not None, "polarity": polarity, "collision_energy_ev": float(s.collision_energy),
                     "isolation_mz": float(s.isolation_mz), "n_raw_points": int(n_raw), "discarded_share": float(discarded),
                     "mz": mz.astype(np.float64), "intensity": rel.astype(np.float32), "lsh": lsh_key(mz, rel, planes)})
    counts["failed"] = fail
    counts["passed"] = len(rows)
    counts["seconds"] = round(time.time() - t0, 1)
    return {"dataset": msv, "run": run.name, "counts": counts, "rows": rows}


def runs_ready(msv: str) -> list[Path]:
    rec_p = HERE / "phase0_downloads.json"
    rec = json.loads(rec_p.read_text()) if rec_p.exists() else {"files": []}
    have = {(f["dataset"], Path(f["path"]).parent.name, f["file"]) for f in rec["files"]}
    out = []
    for d in sorted((MASSIVE / msv).glob("*.d")):
        if all((msv, d.name, f) in have and (d / f).is_file() for f in ("analysis.tdf", "analysis.tdf_bin")):
            out.append(d)
    return out


def cap_clusters(df: pd.DataFrame, cap: int, seed: int) -> np.ndarray:
    """GeMS-A10: at most `cap` spectra per LSH cluster, chosen at random (fixed seed)."""
    rng = np.random.default_rng(seed)
    r = rng.random(len(df))
    order = np.lexsort((r, df["lsh"].to_numpy()))
    lsh_sorted = df["lsh"].to_numpy()[order]
    first = np.r_[True, lsh_sorted[1:] != lsh_sorted[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    rank = np.arange(len(order)) - start
    keep = np.zeros(len(df), bool)
    keep[order[rank < cap]] = True
    return keep


def quantiles(x) -> dict[str, float]:
    x = np.asarray(x, np.float64)
    if not len(x):
        return {}
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(len(x)), "mean": round(float(x.mean()), 2), **{f"q{int(p * 100):02d}": round(float(v), 2) for p, v in zip((0.05, 0.25, 0.5, 0.75, 0.95), q)}}


def close_share(mz_lists) -> float:
    gaps_close = gaps = 0
    for mz in mz_lists:
        mz = np.sort(np.asarray(mz, np.float64))
        if len(mz) < 2:
            continue
        d = np.diff(mz) / mz[:-1] * 1e6
        gaps += len(d)
        gaps_close += int((d < CLOSE_PPM).sum())
    return round(gaps_close / gaps, 4) if gaps else float("nan")


def describe(df: pd.DataFrame, mz_col: str, prec_col: str) -> dict:
    n_peaks = df[mz_col].map(len)
    return {"spectra": int(len(df)), "precursor_mz": quantiles(df[prec_col]), "peaks": quantiles(n_peaks),
            "share_adjacent_gaps_under_60_ppm": close_share(df[mz_col])}


def reference_timstof(sample_e180: int = 20000) -> dict[str, pd.DataFrame]:
    """The cleaned table's timsTOF rows: enveda-np-examples and gnps in full, enveda-180 as a fixed sample."""
    from pipeline.paths import INPUTS  # noqa: PLC0415
    comb = INPUTS / "clean" / "combined.parquet"
    t = pq.read_table(comb, columns=["ingest_lib", "instrument_class", "ionization_mode", "precursor_mz"]).to_pandas()
    sel = t.instrument_class.eq("timsTOF") & t.ingest_lib.isin(["enveda-np-examples", "gnps", "enveda-180"])
    idx = np.flatnonzero(sel.to_numpy())
    lib = t.ingest_lib.to_numpy()[idx]
    rng = np.random.default_rng(SEED)
    e180 = idx[lib == "enveda-180"]
    keep = np.sort(np.r_[idx[lib != "enveda-180"], rng.choice(e180, size=min(sample_e180, len(e180)), replace=False)])
    want = np.zeros(len(t), bool)
    want[keep] = True
    parts = []
    start = 0
    f = pq.ParquetFile(comb)
    for b in f.iter_batches(batch_size=200_000, columns=["ingest_lib", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]):
        n = b.num_rows
        w = np.flatnonzero(want[start:start + n])
        if len(w):
            parts.append(b.take(pa.array(w)).to_pandas())
        start += n
    df = pd.concat(parts, ignore_index=True)
    df["precursor_mz"] = pd.to_numeric(df.precursor_mz, errors="coerce")
    return {k: df[df.ingest_lib == k].reset_index(drop=True) for k in ("enveda-np-examples", "enveda-180", "gnps")}


EVAL_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
EVAL_VIEW = "up_to_16_spectra"


def evaluation_spectra() -> dict[str, pd.DataFrame]:
    """The query spectra of the four development datasets (their widest view, up to 16 spectra per molecule; every fold
    of each dataset). No CASMI dataset."""
    sys.path.insert(0, str(ROOT))
    from pipeline.evaluation import catalog  # noqa: PLC0415
    from pipeline.evaluation.dev04_cube import assert_no_casmi  # noqa: PLC0415
    out = {}
    for ds in EVAL_DATASETS:
        assert_no_casmi([ds])
        q = catalog.query_path(ds, EVAL_VIEW)
        df = pq.read_table(q, columns=["ms2_mzs", "ms2_normalized_intensities", "precursor_mz"]).to_pandas()
        df["precursor_mz"] = pd.to_numeric(df.precursor_mz, errors="coerce")
        out[f"evaluation_{ds}_{EVAL_VIEW}"] = df
    return out


def competition_test_spectra() -> pd.DataFrame | None:
    """The competition test file on this box (a placeholder of the hidden one), read with pyarrow only."""
    from pipeline.paths import INPUTS  # noqa: PLC0415
    p = INPUTS.parent / "data" / "competition" / "test.parquet"
    if not p.is_file():
        return None
    names = pq.read_schema(p).names
    mz_c = next((c for c in ("ms2_mzs", "mzs", "mz") if c in names), None)
    it_c = next((c for c in ("ms2_intensities", "ms2_normalized_intensities", "intensities", "intensity") if c in names), None)
    pr_c = next((c for c in ("precursor_mz", "precursormz", "prec_mz") if c in names), None)
    if not (mz_c and it_c and pr_c):
        return pd.DataFrame({"note": [f"columns not recognised: {names}"]})
    df = pq.read_table(p, columns=[mz_c, it_c, pr_c]).to_pandas().rename(columns={mz_c: "ms2_mzs", it_c: "ms2_normalized_intensities", pr_c: "precursor_mz"})
    df["precursor_mz"] = pd.to_numeric(df.precursor_mz, errors="coerce")
    return df


def _binned(mz, it, width: float = 0.02) -> dict[int, float]:
    out: dict[int, float] = {}
    for m, i in zip(np.asarray(mz, np.float64), np.sqrt(np.clip(np.asarray(it, np.float64), 0, None))):
        k = int(m / width)
        out[k] = out.get(k, 0.0) + float(i)
    return out


def binned_cosine(a: dict[int, float], b: dict[int, float]) -> float:
    num = sum(v * b[k] for k, v in a.items() if k in b)
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    return num / (na * nb) if na > 0 and nb > 0 else 0.0


def overlap(kept: pd.DataFrame, refs: dict[str, pd.DataFrame], ppm: float = 10.0, min_cos: float = 0.90,
            positions: dict[str, set[int]] | None = None) -> dict:
    """For each reference set: reference spectra with a kept spectrum at the same precursor (10 ppm) and binned cosine
    >= 0.90; the number of kept spectra involved (their positions in `kept` go to `positions[name]` when given)."""
    order = np.argsort(kept.precursor_mz.to_numpy())
    pm = kept.precursor_mz.to_numpy()[order]
    cache: dict[int, dict[int, float]] = {}
    res = {}
    for name, ref in refs.items():
        if ref is None or "precursor_mz" not in ref:
            res[name] = {"note": "not available"}
            continue
        hit_ref = 0
        hit_kept: set[int] = set()
        best = []
        for mz, it, p in zip(ref.ms2_mzs, ref.ms2_normalized_intensities, ref.precursor_mz):
            if not np.isfinite(p) or mz is None or len(mz) == 0:
                continue
            lo, hi = np.searchsorted(pm, [p * (1 - ppm * 1e-6), p * (1 + ppm * 1e-6)])
            if hi <= lo:
                continue
            rb = _binned(mz, it)
            top = 0.0
            for j in order[lo:hi]:
                kb = cache.get(int(j))
                if kb is None:
                    kb = cache[int(j)] = _binned(kept.mz.iat[int(j)], kept.intensity.iat[int(j)])
                c = binned_cosine(rb, kb)
                top = max(top, c)
                if c >= min_cos:
                    hit_kept.add(int(j))
            best.append(top)
            if top >= min_cos:
                hit_ref += 1
        if positions is not None:
            positions[name] = set(hit_kept)
        res[name] = {"reference_spectra": int(len(ref)), "reference_spectra_with_a_precursor_match": int(len(best)),
                     "reference_spectra_matched_cos_ge_0_90": int(hit_ref), "kept_spectra_involved": int(len(hit_kept)),
                     "best_cosine_of_precursor_matched_reference_spectra": quantiles(best),
                     "rule": f"precursor within {ppm:g} ppm and binned cosine (0.02 Da, sqrt intensities) >= {min_cos}"}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="*", default=["MSV000090327"])
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--max-runs", type=int, default=0, help="0: every downloaded run")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--record", type=Path, default=HERE / "phase0_extract.json")
    a = ap.parse_args(argv)
    if a.processes > 4:
        raise SystemExit("at most 4 processes")
    tasks = []
    for msv in a.datasets:
        runs = runs_ready(msv)
        if a.max_runs:
            runs = runs[: a.max_runs]
        tasks += [(msv, str(r), str(PYLIB)) for r in runs]
    if not tasks:
        raise SystemExit("no downloaded run is complete")
    log(f"{len(tasks)} runs, {a.processes} processes")
    from pipeline.threading_guard import mp_worker_initializer  # noqa: PLC0415
    results = []
    with get_context("spawn").Pool(a.processes, initializer=mp_worker_initializer, initargs=(1,)) as pool:
        for r in pool.imap_unordered(extract_run, tasks):
            results.append(r)
            c = r["counts"]
            log(f"  {r['run']}: {c['spectra']:,} spectra, {c['passed']:,} passed ({c['seconds']} s); failed {c['failed']}")
    results.sort(key=lambda r: (r["dataset"], r["run"]))
    rows = [x for r in results for x in r["rows"]]
    df = pd.DataFrame(rows)
    df["kept"] = cap_clusters(df, LSH_CAP, SEED)
    kept = df[df.kept].reset_index(drop=True)
    # the overlap audit, before anything is written: a kept spectrum that matches a spectrum of an evaluation dataset,
    # of the competition train file's timsTOF rows or of the competition test file is excluded from training
    log("overlap audit")
    refs = reference_timstof()
    test = competition_test_spectra()
    rng = np.random.default_rng(SEED)
    self_check = kept.iloc[np.sort(rng.choice(len(kept), size=min(500, len(kept)), replace=False))].rename(
        columns={"mz": "ms2_mzs", "intensity": "ms2_normalized_intensities"})
    hits: dict[str, set[int]] = {}
    ov = overlap(kept, {"train_file_enveda_np_examples": refs["enveda-np-examples"], "train_file_gnps_timstof": refs["gnps"],
                        "competition_test_on_this_box": test, **evaluation_spectra(),
                        "self_check_500_kept_spectra_must_all_match": self_check}, positions=hits)
    if ov["self_check_500_kept_spectra_must_all_match"]["reference_spectra_matched_cos_ge_0_90"] != len(self_check):
        raise RuntimeError(f"the overlap audit's self-check failed: {ov['self_check_500_kept_spectra_must_all_match']}")
    excl_pos = sorted(set().union(*(v for k, v in hits.items() if not k.startswith("self_check"))))
    df["excluded_overlap"] = False
    df.loc[np.flatnonzero(df.kept.to_numpy())[excl_pos], "excluded_overlap"] = True
    ov["excluded_from_training"] = {"kept_spectra": len(excl_pos), "rule": "every kept spectrum that matches a reference spectrum of "
                                    "any set above except the self-check; prepare_packs.py trains on kept and not excluded_overlap"}
    a.out.mkdir(parents=True, exist_ok=True)
    out_p = a.out / "spectra.parquet"
    tbl = pa.Table.from_pandas(df.assign(mz=[np.asarray(x, np.float64) for x in df.mz], intensity=[np.asarray(x, np.float32) for x in df.intensity]),
                               preserve_index=False)
    pq.write_table(tbl, out_p, compression="zstd")
    tot = {"runs": len(results), "spectra_read": int(sum(r["counts"]["spectra"] for r in results)),
           "passed_steps_1_3": int(len(df)), "lsh_clusters": int(df.lsh.nunique()), "kept_after_lsh_cap_10": int(len(kept))}
    fails: dict[str, int] = {}
    for r in results:
        for k, v in r["counts"]["failed"].items():
            fails[k] = fails.get(k, 0) + v
    tot["failed_by_check"] = dict(sorted(fails.items(), key=lambda kv: -kv[1]))
    for k in ("precursor_mismatch", "no_precursor_row", "cleaned_empty"):
        tot[k] = int(sum(r["counts"][k] for r in results))
    pol: dict[str, int] = {}
    for r in results:
        for k, v in r["counts"]["polarity"].items():
            pol[k] = pol.get(k, 0) + v
    tot["polarity_of_spectra_read"] = pol
    tot["kept_with_charge_unknown"] = int((~kept.charge_known).sum())
    tot["kept_excluded_by_overlap"] = len(excl_pos)
    tot["kept_for_training"] = int(len(kept) - len(excl_pos))
    tot["collision_energy_ev_of_kept"] = {f"{k:g}": int(v) for k, v in kept.collision_energy_ev.round(1).value_counts().head(10).items()}
    log(f"totals: {tot}")
    downloads = json.loads((HERE / "phase0_downloads.json").read_text())
    used_runs = {(r["dataset"], r["run"]) for r in results}
    inputs = [{"path": f["path"], "bytes": f["bytes"], "sha256": f["sha256"]} for f in downloads["files"]
              if (f["dataset"], Path(f["path"]).parent.name) in used_runs]
    manifest = {"schema": "track3_timstof_ssl_unlabelled/v1", "seed": SEED, "lsh_cap": LSH_CAP, "dreams_format_a": A,
                "reader": "timsrust_pyo3 0.4.1 read_all_spectra (Apache-2.0)", "cleaning": "clean.peaks.clean_peaks",
                "totals": tot, "file": {"path": str(out_p.relative_to(ROOT) if out_p.is_relative_to(ROOT) else out_p), "bytes": out_p.stat().st_size, "sha256": sha256_file(out_p)},
                "inputs": inputs, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log("comparison with the cleaned table's timsTOF spectra")
    comp = {"unlabelled_kept": describe(kept, "mz", "precursor_mz")}
    for k, v in refs.items():
        comp[f"cleaned_table_{k}"] = describe(v, "ms2_mzs", "precursor_mz")
        comp[f"cleaned_table_{k}"]["polarity"] = v.ionization_mode.value_counts().to_dict()
    rec = {"experiment": "track3_timstof_ssl", "phase": 0, "totals": tot, "per_run": {r["run"]: r["counts"] for r in results},
           "unlabelled_manifest_sha256": sha256_file(a.out / "manifest.json"), "unlabelled_file": manifest["file"],
           "comparison": comp, "overlap": ov, "casmi_files_read": 0, "written_utc": manifest["written_utc"]}
    a.record.write_text(json.dumps(rec, indent=1, default=float) + "\n")
    log(f"wrote {out_p} ({len(df):,} spectra, {len(kept):,} kept) and {a.record}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    raise SystemExit(main())
