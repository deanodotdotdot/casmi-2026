"""The formula scoring stage, per query molecule: every formula the enumerator wrote for it (contract formulas/v1,
pipeline/formula/README.md), or only those whose key is in a given file, scored against the molecule's spectra by
score.formula_scores. No formula asked for is sampled, capped or left out: each gets a row, NaN when it cannot be
scored.

  .venv/bin/python -I pipeline/formula_rank/stage.py --formulas build/formula_to_isomer/tier1/formula \
        --spectra build/benchmark/tier1_queries.parquet --out build/formula_to_isomer/tier1/formula_rank \
        [--restrict-to build/formula_to_isomer/index/formula_keys.npy] [--processes N]

Inputs:
  --formulas     the enumerator's output directory (pipeline/formula/stage.py --out). Its record.json must exist (the
                 enumerator writes it last); molecules.parquet names the molecules, and of formulas/part-*.parquet only
                 molecule_id, formula_key and the ten counts are read.
  --spectra      the spectra the enumerator read: the spectra step's output directory (pipeline/spectra/stage.py,
                 contract spectra/v1: the cleaned file it names) or that cleaned file itself (pipeline.spectra.resolve),
                 in test.parquet's schema; its SHA-256 must be the one the enumerator recorded. molecule_id, adduct,
                 precursor_mz, ms2_mzs and ms2_normalized_intensities are read, for the enumerator's molecules only.
                 Every one of them must have a row in it. Adduct labels go through clean.adducts.norm_adduct, as in the
                 enumerator. The peaks are read as cleaned and are never cleaned here.
  --restrict-to  a .npy file of sorted, distinct uint64 formula keys: only the formulas whose key is in it are scored.
                 The pipeline passes the index's formula_keys.npy, the formulas with at least one known structure
                 (pipeline/formula_to_isomer/README.md). Without it every formula is scored, which costs hours per
                 molecule above 900 Da (pipeline/formula_rank/README.md, "The stage").

Output (contract scores/v1), under --out:
  scores.parquet     one row per formula scored: molecule_id (string), formula_key (uint64), then score.SCORES as
                     float64: explained, llr_hits, llr, deviation, log_ions, log_pairs. Sorted by molecule_id, then
                     llr descending with NaN last, then formula_key ascending (ORDER). llr is NaN when the molecule has
                     no usable spectrum or the formula more than score.MAX_PAIRS pairs. A formula of the enumerator's
                     table without a row was left out by --restrict-to; (molecule_id, formula_key) is unique.
  molecules.parquet  one row per molecule of the enumerator's table, in molecule_id order: n_formulas (in that table),
                     n_scored (rows in scores.parquet), n_unscored (of those, llr NaN), n_spectra (rows of the spectra
                     file), n_spectra_usable (spectra.spectra_of_specs), seconds (the CPU time of its scoring)
  record.json        written last: the configuration (the scorer's parameters, the order), the inputs (the restriction
                     file's SHA-256 and size), the counts (what was left out and what could not be scored, by reason),
                     the timing, the git commit

read_scores(out) reads scores.parquet back and checks the contract; it is how a later stage reads this one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.formula.rules import ELEMENTS  # noqa: E402
from pipeline.formula_rank import score, spectra  # noqa: E402
from pipeline.spectra import resolve  # noqa: E402
from pipeline.paths import writes  # noqa: E402 (one writer per output directory)

VERSION = "1"
CONTRACT = "scores/v1"
CHUNK = 500  # formulas per task: a large molecule spreads over the processes
FORMULA_RANK_MODES = ("legacy", "window5_prior_ppm")
MODE_PRESETS = {
    "legacy": {"chance_window": score.CHANCE_WINDOW, "density_prior": score.PRIOR,
               "ppm_penalty_free": 0.0, "ppm_penalty_slope": 0.0, "ppm_penalty_cap": 0.0},
    "window5_prior_ppm": {"chance_window": 5.0, "density_prior": 0.12,
                          "ppm_penalty_free": 3.0, "ppm_penalty_slope": 0.03, "ppm_penalty_cap": 0.50},
}
ORDER = "molecule_id ascending, then llr descending with NaN last, then formula_key ascending"
SPECTRA_COLUMNS = ["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
SCHEMA = pa.schema([("molecule_id", pa.string()), ("formula_key", pa.uint64()), *[(s, pa.float64()) for s in score.SCORES]])
MOLECULE_SCHEMA = pa.schema([("molecule_id", pa.string()), ("n_formulas", pa.int64()), ("n_scored", pa.int64()), ("n_unscored", pa.int64()),
                             ("n_spectra", pa.int32()), ("n_spectra_usable", pa.int32()), ("seconds", pa.float64())])
OUTPUTS = ("scores.parquet", "molecules.parquet", "record.json")


def codes(molecule_ids) -> np.ndarray:
    """Each row's molecule as an integer that sorts as its molecule_id does."""
    ids = np.asarray(molecule_ids, object)
    return np.unique(ids, return_inverse=True)[1].ravel() if len(ids) else np.zeros(0, np.int64)


def order(molecule_ids, llr, formula_keys) -> np.ndarray:
    """The permutation that puts rows in ORDER: molecule_id ascending, then llr descending with NaN last, then
    formula_key ascending."""
    llr = np.asarray(llr, np.float64)
    return np.lexsort((np.asarray(formula_keys, np.uint64), np.where(np.isnan(llr), np.inf, -llr), codes(molecule_ids)))


# ------------------------------------------------------------------------------------------------------------ inputs

def read_keys(path) -> np.ndarray:
    """The restriction: a .npy of sorted, distinct uint64 formula keys (read without pickle)."""
    k = np.load(path, allow_pickle=False)
    if k.dtype != np.uint64 or k.ndim != 1 or (len(k) > 1 and not (k[1:] > k[:-1]).all()):
        raise ValueError(f"{path}: not a sorted array of distinct uint64 formula keys (dtype {k.dtype}, shape {k.shape}); "
                         "pass the index's formula_keys.npy")
    return k


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def read_enumeration(formulas) -> tuple[dict, list[str], dict]:
    """(the enumerator's record, its molecule ids in order, {molecule_id: n_formulas}); raises unless the directory is a
    complete output of pipeline/formula/stage.py."""
    formulas = Path(formulas)
    if not (formulas / "record.json").exists() or not (formulas / "molecules.parquet").exists():
        raise FileNotFoundError(f"{formulas} is not a complete output of pipeline/formula/stage.py (no record.json or molecules.parquet); run it first")
    record = json.loads((formulas / "record.json").read_text())
    if record.get("stage") != "formula":
        raise ValueError(f"{formulas}/record.json is not the formula stage's (stage {record.get('stage')!r})")
    m = pq.read_table(formulas / "molecules.parquet", columns=["molecule_id", "n_formulas"])
    ids = [str(x) for x in m.column("molecule_id").to_pylist()]
    return record, ids, dict(zip(ids, m.column("n_formulas").to_pylist()))


def member(sorted_keys: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Whether each of `k` is in `sorted_keys` (sorted, distinct): one binary search each."""
    if len(sorted_keys) == 0:
        return np.zeros(len(k), bool)
    return sorted_keys[np.minimum(np.searchsorted(sorted_keys, k), len(sorted_keys) - 1)] == k


def read_table(parts: list, keys: np.ndarray | None, log=print, read_ppm: bool = False) -> dict:
    """{molecule_id: (formula keys, counts (n, 10) int16[, ppm (n,) float64])} of the enumerator's table (its parts, in
    order), in its row order, only the rows whose key is in `keys` when given. The parts are read one at a time."""
    acc: dict = {}
    cols = ["molecule_id", "formula_key", *ELEMENTS] + (["ppm"] if read_ppm else [])
    for p in parts:
        t = pq.read_table(p, columns=cols)
        k = t.column("formula_key").to_numpy().astype(np.uint64)
        sel = np.ones(len(k), bool) if keys is None else member(keys, k)
        if not sel.any():
            continue
        rows = np.flatnonzero(sel)
        d = t.column("molecule_id").combine_chunks().dictionary_encode()
        code = d.indices.to_numpy()[rows]
        names = d.dictionary.to_pylist()
        counts = np.stack([t.column(e).to_numpy()[rows] for e in ELEMENTS], axis=1).astype(np.int16)
        ppm_arr = t.column("ppm").to_numpy()[rows].astype(np.float64) if read_ppm else None
        cuts = np.flatnonzero(np.r_[True, code[1:] != code[:-1], True])
        for a, b in zip(cuts[:-1], cuts[1:]):
            item = (k[rows[a:b]], counts[a:b], ppm_arr[a:b]) if read_ppm else (k[rows[a:b]], counts[a:b])
            acc.setdefault(names[code[a]], []).append(item)
    log(f"  read {len(parts)} parts of the formula table")
    if read_ppm:
        return {m: (np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v]), np.concatenate([x[2] for x in v])) for m, v in acc.items()}
    return {m: (np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v])) for m, v in acc.items()}


def read_spectra(path, molecule_ids: list[str]) -> dict:
    """{molecule_id: [(ms2_mzs, intensities, precursor_mz, canonical adduct or None), ...] in file order} for the given
    molecules; raises when one of them has no row."""
    t = pq.read_table(path, columns=SPECTRA_COLUMNS, filters=[("molecule_id", "in", list(molecule_ids))] if molecule_ids else None)
    out: dict = {m: [] for m in molecule_ids}
    cols = [t.column(c).to_pylist() for c in SPECTRA_COLUMNS]
    for mid, adduct, prec, mz, it in zip(*cols):
        if mid in out:
            out[str(mid)].append((np.asarray(mz if mz is not None else [], np.float64), np.asarray(it if it is not None else [], np.float64),
                                  float(prec) if prec is not None else float("nan"), norm_adduct(adduct)))
    missing = [m for m in molecule_ids if not out[m]]
    if missing:
        raise ValueError(f"{path} holds no spectrum of {len(missing)} molecules of the formula table (e.g. {missing[:3]}); "
                         "pass the spectra file the formula stage read")
    return out


# ----------------------------------------------------------------------------------------------------------- scoring

def _parse_finite_float(val, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} {val!r}: boolean is not allowed")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} {val!r}: must be a finite float") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} {val!r}: must be a finite float")
    return out


def resolve_scorer_options(formula_rank_mode: str = "legacy", chance_window: float | None = None,
                           density_prior: float | None = None, ppm_penalty_free: float | None = None,
                           ppm_penalty_slope: float | None = None, ppm_penalty_cap: float | None = None) -> dict:
    """Validate and resolve opt-in formula_rank scoring options (legacy default preserves bit-exact behavior)."""
    if formula_rank_mode not in FORMULA_RANK_MODES:
        raise ValueError(f"formula_rank_mode {formula_rank_mode!r}: one of {FORMULA_RANK_MODES}")
    cfg = dict(MODE_PRESETS[formula_rank_mode])
    if chance_window is not None:
        cw = _parse_finite_float(chance_window, "chance_window")
        if cw <= 0.0:
            raise ValueError(f"chance_window {chance_window!r}: finite float > 0")
        cfg["chance_window"] = cw
    if density_prior is not None:
        dp = _parse_finite_float(density_prior, "density_prior")
        if dp < 0.0:
            raise ValueError(f"density_prior {density_prior!r}: finite float >= 0")
        cfg["density_prior"] = dp
    for k, v in (("ppm_penalty_free", ppm_penalty_free), ("ppm_penalty_slope", ppm_penalty_slope), ("ppm_penalty_cap", ppm_penalty_cap)):
        if v is not None:
            fv = _parse_finite_float(v, k)
            if fv < 0.0:
                raise ValueError(f"{k} {v!r}: finite float >= 0")
            cfg[k] = fv
    if cfg["ppm_penalty_slope"] > 0.0 and cfg["ppm_penalty_cap"] <= 0.0:
        raise ValueError("ppm_penalty_cap must be > 0 when ppm_penalty_slope > 0")
    cfg["mode"] = formula_rank_mode
    return cfg


def ppm_penalty(ppm: np.ndarray, free: float, slope: float, cap: float) -> np.ndarray:
    """Capped flat-top MS1 precursor mass-error penalty: 0 inside ±free ppm, then min(cap, slope * (|ppm| - free)^2)."""
    free_f = _parse_finite_float(free, "ppm_penalty_free")
    slope_f = _parse_finite_float(slope, "ppm_penalty_slope")
    cap_f = _parse_finite_float(cap, "ppm_penalty_cap")
    if free_f < 0.0 or slope_f < 0.0 or cap_f < 0.0:
        raise ValueError(f"ppm_penalty parameters must be >= 0 (got free={free!r}, slope={slope!r}, cap={cap!r})")
    p = np.asarray(ppm, np.float64)
    if slope_f <= 0.0 or cap_f <= 0.0:
        return np.zeros(len(p), dtype=np.float64)
    ex = np.maximum(0.0, np.abs(np.where(np.isfinite(p), p, 0.0)) - free_f)
    with np.errstate(over="ignore"):
        quad = slope_f * (ex * ex)
    return np.where(np.isfinite(p), np.minimum(cap_f, quad), 0.0)


def score_task(task) -> tuple[str, int, np.ndarray, float]:
    """One task: a chunk of one molecule's formulas against its spectra. (molecule_id, the chunk's first row, scores
    (n, 6) float64, seconds). Imports only the scorer."""
    if len(task) == 4:
        mid, start, specs, counts = task
        win, pri = score.CHANCE_WINDOW, score.PRIOR
    else:
        mid, start, specs, counts, win, pri = task
    t0 = time.perf_counter()
    sc = score.formula_scores(counts.astype(np.int64), spectra.Targets(spectra.spectra_of_specs(specs)), window=win, prior=pri)
    return mid, start, sc, time.perf_counter() - t0


def score_all(table: dict, specs: dict, processes: int, log=print,
              chance_window: float | None = score.CHANCE_WINDOW, density_prior: float = score.PRIOR) -> tuple[dict, dict]:
    """({molecule_id: scores (n, 6)}, {molecule_id: CPU seconds}) of every row of `table`, in its row order. Tasks of
    up to CHUNK formulas, the largest molecules first."""
    legacy_task = (chance_window is None and float(density_prior) == 0.0)
    tasks = [((m, a, specs[m], table[m][1][a:a + CHUNK]) if legacy_task else (m, a, specs[m], table[m][1][a:a + CHUNK], chance_window, float(density_prior)))
             for m in sorted(table, key=lambda m: (-len(table[m][0]), m))
             for a in range(0, len(table[m][0]), CHUNK)]
    out = {m: np.full((len(table[m][0]), len(score.SCORES)), np.nan) for m in table}
    seconds = {m: 0.0 for m in table}

    def take(r):
        m, a, sc, s = r
        out[m][a:a + len(sc)] = sc
        seconds[m] += s

    t0 = time.time()
    if processes > 1 and len(tasks) > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(min(processes, len(tasks))) as pool:
            for i, r in enumerate(pool.imap_unordered(score_task, tasks, chunksize=1), 1):
                take(r)
                if i % 1000 == 0:
                    log(f"  {i:,} / {len(tasks):,} tasks ({time.time() - t0:.0f} s)")
    else:
        for task in tasks:
            take(score_task(task))
    return out, seconds


# ----------------------------------------------------------------------------------------------------------- the run

def quantiles(x) -> dict:
    x = np.asarray(x, np.float64)
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "max": float(x.max())} if len(x) else {"median": None, "p90": None, "max": None}


@writes("out")  # another run writing the same directory stops at once (pipeline/paths.py, lock)
def run(formulas, spectra_path, out, restrict_to=None, processes: int | None = None, log=print,
        formula_rank_mode: str = "legacy", chance_window: float | None = None, density_prior: float | None = None,
        ppm_penalty_free: float | None = None, ppm_penalty_slope: float | None = None,
        ppm_penalty_cap: float | None = None) -> dict:
    """The stage over an enumerator's output and its spectra file: scores.parquet, molecules.parquet and record.json
    under `out`; returns the record. `restrict_to` is a .npy of sorted uint64 formula keys, or None to score every
    formula. Optional `formula_rank_mode='window5_prior_ppm'` (or explicit chance_window/density_prior/ppm_penalty_*)
    switches from legacy Dalton chance density to the calibrated local 5-tol window + explicit density prior + capped
    flat-top MS1 precursor ppm penalty."""
    # imported here, not at the top: that module builds the enumerator's mass table at import, and the workers import this one
    from pipeline.formula.stage import git_commit, part_files
    t0 = time.time()
    sc_cfg = resolve_scorer_options(formula_rank_mode, chance_window, density_prior, ppm_penalty_free, ppm_penalty_slope, ppm_penalty_cap)
    use_ppm_pen = sc_cfg["ppm_penalty_slope"] > 0.0 and sc_cfg["ppm_penalty_cap"] > 0.0
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for old in OUTPUTS:  # a previous run's outputs must not survive beside a failed one
        (out / old).unlink(missing_ok=True)
    enum_record, ids, n_formulas = read_enumeration(formulas)
    spectra_path = resolve(spectra_path)  # the spectra step's cleaned file, or a cleaned file as given
    spectra_sha256, recorded = sha256(spectra_path), enum_record["input"].get("spectra_sha256")
    if recorded is None:
        raise ValueError(f"{formulas}/record.json does not record its spectra file's SHA-256 (an output written before the formula stage "
                         "recorded it); re-run pipeline/formula/stage.py")
    if recorded != spectra_sha256:
        raise ValueError(f"{spectra_path} is not the spectra file the formula stage read ({enum_record['input']['spectra']}): its SHA-256 is "
                         f"{spectra_sha256[:12]}..., the formula stage recorded {recorded[:12]}...; pass that file, or re-run "
                         "pipeline/formula/stage.py on this one")
    keys = read_keys(restrict_to) if restrict_to is not None else None
    mode_note = "" if (sc_cfg["mode"] == "legacy" and sc_cfg["chance_window"] is None and sc_cfg["density_prior"] == 0.0 and not use_ppm_pen) else (
        f" [mode={sc_cfg['mode']}, window={sc_cfg['chance_window']}, prior={sc_cfg['density_prior']}, "
        f"ppm_pen=(free={sc_cfg['ppm_penalty_free']}, slope={sc_cfg['ppm_penalty_slope']}, cap={sc_cfg['ppm_penalty_cap']})]"
    )
    log(f"formula scoring stage: {len(ids):,} molecules, {sum(n_formulas.values()):,} formulas in {formulas}; "
        + (f"scoring those among the {len(keys):,} keys of {restrict_to}" if keys is not None else "scoring every formula") + mode_note)
    table = read_table(part_files(formulas), keys, log, read_ppm=use_ppm_pen)
    unknown = set(table) - set(ids)
    if unknown:
        raise ValueError(f"the formula table holds {len(unknown)} molecules its molecules.parquet does not list (e.g. {sorted(unknown)[:3]})")
    specs = read_spectra(spectra_path, ids)
    usable = {m: len(spectra.spectra_of_specs(specs[m])) for m in ids}
    t_read = time.time() - t0
    processes = processes or len(os.sched_getaffinity(0)) or 1
    log(f"  scoring {sum(len(v[0]) for v in table.values()):,} formulas of {len(table):,} molecules on {processes} processes")
    t1 = time.time()
    scores, seconds = score_all(table, specs, processes, log, chance_window=sc_cfg["chance_window"], density_prior=sc_cfg["density_prior"])
    if use_ppm_pen:
        idx_hits, idx_llr = score.SCORES.index("llr_hits"), score.SCORES.index("llr")
        for m in table:
            pen = ppm_penalty(table[m][2], sc_cfg["ppm_penalty_free"], sc_cfg["ppm_penalty_slope"], sc_cfg["ppm_penalty_cap"])
            scores[m][:, idx_hits] = scores[m][:, idx_hits] - pen
            scores[m][:, idx_llr] = scores[m][:, idx_llr] - pen
    t_score = time.time() - t1

    mids = [m for m in ids if m in table]
    n = np.array([len(table[m][0]) for m in mids], np.int64)
    sc = np.concatenate([scores[m] for m in mids]) if mids else np.zeros((0, len(score.SCORES)))
    fk = np.concatenate([table[m][0] for m in mids]) if mids else np.zeros(0, np.uint64)
    mol = np.repeat(np.array(mids, object), n)
    perm = order(mol, sc[:, score.SCORES.index("llr")], fk)
    cols = {"molecule_id": pa.array(mol[perm].tolist(), pa.string()), "formula_key": pa.array(fk[perm], pa.uint64())}
    for j, name in enumerate(score.SCORES):
        cols[name] = pa.array(sc[perm, j], pa.float64())
    pq.write_table(pa.table(cols, schema=SCHEMA), out / "scores.parquet", compression="zstd")

    llr = {m: scores[m][:, score.SCORES.index("llr")] for m in mids}
    rows = [{"molecule_id": m, "n_formulas": int(n_formulas[m]), "n_scored": int(len(table[m][0])) if m in table else 0,
             "n_unscored": int(np.isnan(llr[m]).sum()) if m in table else 0, "n_spectra": len(specs[m]), "n_spectra_usable": usable[m],
             "seconds": seconds.get(m, 0.0)} for m in ids]
    pq.write_table(pa.Table.from_pylist(rows, schema=MOLECULE_SCHEMA), out / "molecules.parquet", compression="zstd")

    no_spectrum = {m for m in ids if usable[m] == 0}
    scored_n = np.array([r["n_scored"] for r in rows], np.int64)
    non_legacy = sc_cfg["mode"] != "legacy" or sc_cfg["chance_window"] is not None or sc_cfg["density_prior"] != 0.0 or use_ppm_pen
    record = {
        "stage": "formula_rank", "contract": CONTRACT, "version": {"stage": VERSION, "score": score.VERSION},
        "config": {"scores": list(score.SCORES), "order": ORDER, "restricted": keys is not None,
                   "pi": score.PI, "chance_window": sc_cfg["chance_window"], "prior": sc_cfg["density_prior"], "sigma_fraction": score.SIGMA_FRACTION,
                   "phase_bins": score.PHASE_BINS, "max_pairs": score.MAX_PAIRS, "chunk": CHUNK,
                   **({"formula_rank_mode": sc_cfg["mode"],
                       "ppm_penalty": {"free": sc_cfg["ppm_penalty_free"], "slope": sc_cfg["ppm_penalty_slope"], "cap": sc_cfg["ppm_penalty_cap"]}}
                      if non_legacy else {}),
                   "spectra": "spectra.spectra_of_specs (frag2's conventions); adduct labels through clean.adducts.norm_adduct",
                   "sampled": None, "cap": None},
        "input": {"formulas": str(formulas), "formulas_git_commit": enum_record.get("git_commit"), "formulas_version": enum_record.get("version"),
                  "spectra": str(spectra_path), "spectra_sha256": spectra_sha256, "restrict_to": None if restrict_to is None else str(restrict_to),
                  "restrict_to_sha256": None if restrict_to is None else sha256(restrict_to), "restrict_to_keys": None if keys is None else int(len(keys))},
        "counts": {"molecules": len(ids), "molecules_without_formulas": sum(1 for m in ids if n_formulas[m] == 0),
                   "molecules_without_usable_spectrum": len(no_spectrum), "molecules_with_rows": len(mids),
                   "formulas_in_table": int(sum(n_formulas.values())), "formulas_left_out_by_restriction": int(sum(n_formulas.values()) - n.sum()),
                   "formulas_scored": int(n.sum()), "formulas_with_a_score": int(np.isfinite(sc[:, score.SCORES.index("llr")]).sum()),
                   "formulas_unscored_no_usable_spectrum": int(sum(len(table[m][0]) for m in mids if m in no_spectrum)),
                   "formulas_unscored_above_max_pairs": int(sum(int(np.isnan(llr[m]).sum()) for m in mids if m not in no_spectrum)),
                   "scored_per_molecule": quantiles(scored_n)},
        "timing_s": {"total": round(time.time() - t0, 1), "read": round(t_read, 1), "score_wall": round(t_score, 1),
                     "score_cpu": round(sum(seconds.values()), 1), "processes": processes,
                     "seconds_per_molecule": quantiles([seconds.get(m, 0.0) for m in ids])},
        "git_commit": git_commit(Path(__file__).resolve().parents[2]), "outputs": list(OUTPUTS)}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    c = record["counts"]
    log(f"wrote {out}: {c['formulas_scored']:,} formulas scored for {c['molecules_with_rows']:,} of {c['molecules']:,} molecules "
        f"({c['formulas_left_out_by_restriction']:,} left out by the restriction; {c['molecules_without_usable_spectrum']} molecules without a usable spectrum); "
        f"{record['timing_s']['total']} s, {record['timing_s']['score_cpu']} CPU-s scoring")
    return record


def read_scores(out, columns=None) -> pa.Table:
    """scores.parquet of a complete stage output, checked against the contract (the schema, ORDER, one row per
    molecule and formula); raises with what to do when it breaks it."""
    out = Path(out)
    if not (out / "record.json").exists():
        raise FileNotFoundError(f"{out} is not a complete output of pipeline/formula_rank/stage.py (no record.json); run it first")
    record = json.loads((out / "record.json").read_text())
    if record.get("contract") != CONTRACT:
        raise ValueError(f"{out}/record.json is not a {CONTRACT} record (contract {record.get('contract')!r}); re-run pipeline/formula_rank/stage.py")
    t = pq.read_table(out / "scores.parquet")
    if not t.schema.equals(SCHEMA):
        raise ValueError(f"{out}/scores.parquet does not have the {CONTRACT} schema; re-run pipeline/formula_rank/stage.py")
    mid = np.array(t.column("molecule_id").to_pylist(), object)
    fk = t.column("formula_key").to_numpy()
    if not (order(mid, t.column("llr").to_numpy(), fk) == np.arange(len(fk))).all():
        raise ValueError(f"{out}/scores.parquet is not in the contract's order ({ORDER}); re-run pipeline/formula_rank/stage.py")
    code = codes(mid)
    by_key = np.lexsort((fk, code))
    if ((code[by_key][1:] == code[by_key][:-1]) & (fk[by_key][1:] == fk[by_key][:-1])).any():
        raise ValueError(f"{out}/scores.parquet holds a (molecule_id, formula_key) pair twice; re-run pipeline/formula_rank/stage.py")
    return t if columns is None else t.select(columns)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--formulas", required=True, help="the enumerator's output directory (pipeline/formula/stage.py --out)")
    ap.add_argument("--spectra", required=True, help="the spectra the enumerator read: the spectra step's output directory, or the cleaned file")
    ap.add_argument("--out", required=True, help="the output directory")
    ap.add_argument("--restrict-to", default=None, help="a .npy of sorted uint64 formula keys to score only (the index's formula_keys.npy)")
    ap.add_argument("--processes", type=int, default=None, help="default: the CPUs this process may use")
    ap.add_argument("--formula-rank-mode", default="legacy", choices=FORMULA_RANK_MODES,
                    help="opt-in scoring mode: legacy (default Dalton chance) or window5_prior_ppm (local 5-tol window + 0.12 density prior + capped flat-top MS1 ppm penalty)")
    ap.add_argument("--chance-window", type=float, default=None, help="opt-in override for score.py chance window in tolerances (None: legacy Dalton)")
    ap.add_argument("--density-prior", type=float, default=None, help="opt-in override for score.py density prior * log(ions)")
    ap.add_argument("--ppm-penalty-free", type=float, default=None, help="opt-in flat-top zero-penalty half-width in ppm")
    ap.add_argument("--ppm-penalty-slope", type=float, default=None, help="opt-in quadratic MS1 ppm penalty slope beyond free ppm")
    ap.add_argument("--ppm-penalty-cap", type=float, default=None, help="opt-in maximum MS1 ppm penalty cap on llr")
    a = ap.parse_args()
    run(a.formulas, a.spectra, a.out, a.restrict_to, a.processes,
        formula_rank_mode=a.formula_rank_mode, chance_window=a.chance_window, density_prior=a.density_prior,
        ppm_penalty_free=a.ppm_penalty_free, ppm_penalty_slope=a.ppm_penalty_slope, ppm_penalty_cap=a.ppm_penalty_cap)


if __name__ == "__main__":
    main()
