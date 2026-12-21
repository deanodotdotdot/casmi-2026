"""Where the answer's formula ranks among the enumerated formulas under a spectrum scorer: the committed one
(legacy-pipeline/predict/formula.py, `--scorer space`) or the peak-decomposition one (pipeline/formula_rank/score.py, `--scorer peaks`).

The formula stage (pipeline/formula/stage.py) enumerates every formula a molecule's windows allow under the physical rules
alone. This reading scores those formulas with legacy-pipeline/predict/formula.py's three subformula scores (explained, precision, llr:
how well the subformulae of a formula explain the molecule's fragment peaks, frag2's spectrum conventions) and asks,
per molecule whose answer's formula is in the table (pipeline/results/formula/recall_t*.csv, found), where the answer
lands and how many formulas a cut at or around it would keep. A mass-only baseline (|ppm| of the formula's mass
against the consensus mass, the table's `ppm` column) stands beside the three scores. The scorer is used exactly as
committed (tolerance, peak selection, MAX_IONS); nothing is retuned.

Cost (probe of 9 November 2026 on tier 1): about 0.2-1.1 ms per formula below 700 Da with no failures, 12-21 ms at
700-900 Da, about 90 ms above 900 Da where 19-39 % of formulas exceed the scorer's 4-million-ion space cap (NaN). A
molecule with at most --cap formulas is scored in full; a larger one is scored on its answer plus a uniform sample of
--cap formulas without replacement, and its counts (formulas above the answer, above a threshold, NaN) are scaled to
the table by the sample fraction (`sampled` marks these rows; the standard error of a fraction from 10,000 draws is at
most 0.5 percentage points).

  .venv/bin/python -I pipeline/results/formula_rank/scripts/scorer_rank.py score --tier 1 [--stage build/formula/tier1]
        [--out build/formula/scores/tier1] [--cap 10000] [--processes N]
  .venv/bin/python -I pipeline/results/formula_rank/scripts/scorer_rank.py read --tier 1 [--scores build/formula/scores/tier1]
        [--results pipeline/results/formula_rank]
  ... score --tier 1 --scorer peaks        # pipeline/formula_rank/score.py (peak decomposition, the chance term per peak, the
  ... read --tier 1 --scorer peaks         # deviation term): build/formula/scores/peaks/tier1, scorer_rank_peaks_t1.*
  ... score/read --tier 1 --scorer peaks --pi 0.85   # the same under another PI: build/formula/scores/peaks_pi0.85/tier1,
                                                      # scorer_rank_peaks_pi0.85_t1.* (pi_estimate.py estimates PI)
  ... score/read --tier 1 --scorer peaks --window 5   # the chance term from the ion count within 5 tolerances instead of
                                                      # the module's Dalton density: outputs tagged _w5 (--window dalton: the default, untagged)
  ... score/read --tier 1 --scorer peaks [--window 5] --prior 1   # the density prior at this strength (outputs tagged _prior1);
                                                      # `read --prior` applies it to a run scored at another strength from its log_ions
  ... sweep --tier 1 --scorer peaks [--window 5] [--scores DIR] --priors 0,0.5,1,1.5,2   # the prior's strength swept over one
                                                      # run's scores: prior_sweep_peaks[_w5]_t1.json (chosen on tier 1 outside the test-like slice)

`score` writes <out>/scores.parquet (one row per scored formula: molecule_id, formula_key, explained, precision, llr,
abs_ppm, is_answer) and <out>/molecules.parquet (per molecule: n_formulas, n_scored, sampled, usable spectra, seconds).
`read` writes <results>/scorer_rank_t<tier>.csv (one row per molecule: the answer's scores and its estimated rank under
each score and the baseline, the NaN share) and <results>/scorer_rank_t<tier>.json (by band: rank quantiles, recall at
k, the kept share at the answer, and the relative and absolute thresholds that keep 99 and 99.9 % of answers with the
formulas they keep; per slice or query library, the answer's distance from the consensus mass and where mass alone and
llr put it) and prints the tables. Tier 1 is read without the final slice (the stage output excludes it).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula.rules import ELEMENTS, pack_keys, parse_formula  # noqa: E402

BANDS = [157, 300, 500, 700, 900, 1200]
BAND_LABELS = [f"{a}-{b}" for a, b in zip(BANDS[:-1], BANDS[1:])]
SCORERS = {
    "space": {"scores": ("explained", "precision", "llr"), "extra": (), "dir": (), "suffix": "",
              "record": "legacy-pipeline/predict/formula.py as committed (MAX_IONS, TOL_DA/TOL_PPM, frag2's spectrum); the space cache limited to one entry"},
    "peaks": {"scores": ("explained", "llr_hits", "llr"), "extra": ("deviation", "log_ions", "log_pairs"), "dir": ("peaks",), "suffix": "_peaks",
              "record": "pipeline/formula_rank/score.py: peak decomposition, the chance term per peak, the deviation term (frag2's spectrum and tolerance)"},
}
SCORER = "space"
SCORES = SCORERS[SCORER]["scores"]
COLUMNS = SCORES + ("abs_ppm",)  # abs_ppm: the mass-only baseline, smaller is better
EXTRA = SCORERS[SCORER]["extra"]  # stored, not ranked


def set_scorer(name: str) -> None:
    global SCORER, SCORES, COLUMNS, EXTRA
    SCORER = name
    SCORES = SCORERS[name]["scores"]
    COLUMNS = SCORES + ("abs_ppm",)
    EXTRA = SCORERS[name]["extra"]


PI_OVERRIDE: float | None = None  # --pi: the peaks scorer's PI when not the module's (outputs tagged _pi<value>)
WINDOW: object = "module"  # --window: the peaks scorer's chance window in tolerances, None for the Dalton density, "module" for its default
PRIOR_OVERRIDE: float | None = None  # --prior: the density prior's strength when not the module's (outputs tagged _prior<value>)


def set_pi(pi: float | None) -> None:
    global PI_OVERRIDE
    PI_OVERRIDE = pi


def set_window(window: object) -> None:
    global WINDOW
    WINDOW = window


def set_prior(prior: float | None) -> None:
    global PRIOR_OVERRIDE
    PRIOR_OVERRIDE = prior


def chance_window() -> float | None:
    """The peaks scorer's chance window this run uses (the module's unless --window)."""
    if WINDOW == "module":
        from pipeline.formula_rank import score as PS
        return PS.CHANCE_WINDOW
    return WINDOW


def tag(name: str) -> str:
    """What the chance window, PI and the prior add to the peaks scorer's output names: nothing for the Dalton density at
    the module's PI without a prior (the first records), _w<window> for a window, _pi<value> for another PI,
    _prior<value> for a prior strength."""
    if name != "peaks":
        return ""
    w = chance_window()
    return (("" if w is None else f"_w{w:g}") + ("" if PI_OVERRIDE is None else f"_pi{PI_OVERRIDE:g}")
            + ("" if PRIOR_OVERRIDE is None else f"_prior{PRIOR_OVERRIDE:g}"))


def scores_dir(name: str, tier: int) -> Path:
    parts = list(SCORERS[name]["dir"])
    if parts:
        parts[-1] += tag(name)
    return ROOT.joinpath("build", "formula", "scores", *parts, f"tier{tier}")
CAP = 10_000
KS = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000)
FINAL = ROOT / "legacy-pipeline" / "benchmark" / "frozen" / "final_slice_t1.txt"
COMP_ORDER = sorted(e for e in ELEMENTS if e != "H")  # predict.formula's composition strings sort elements


# ------------------------------------------------------------------------------------------------------------ scoring

CHUNK = 500  # a sampled molecule's formulas are scored in tasks of this many, so that one molecule spreads over the cores


def specs_by_molecule(tier: int, ids: set) -> dict:
    q = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_queries.parquet",
                      columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]).to_pandas()
    q = q[q.molecule_id.isin(ids)]
    out: dict = {}
    for mid, g in q.groupby("molecule_id", sort=False):
        out[mid] = [(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(p), a)
                    for mz, it, p, a in zip(g.ms2_mzs, g.ms2_normalized_intensities, g.precursor_mz, g.adduct)]
    return out


def comp_strings(counts: np.ndarray) -> list[str]:
    """predict.formula composition strings ("C8N4O2": elements sorted, H left out) of (n, 10) counts in ELEMENTS order."""
    cols = {e: counts[:, ELEMENTS.index(e)] for e in COMP_ORDER}
    return ["".join(f"{e}{int(cols[e][i])}" for e in COMP_ORDER if cols[e][i] > 0) for i in range(len(counts))]


def extract(stage: Path, found: list, sizes, keys: dict, cap: int, log=print) -> dict:
    """The rows to score, per molecule: every row of a molecule with at most `cap` formulas, else its answer's row plus
    a uniform sample of `cap` rows without replacement (seeded by the molecule's position in `found`). The parts are
    read once, in order, in the parent; the workers never touch the table. {molecule_id: (keys, counts, abs_ppm, is_answer)}."""
    from pipeline.formula.stage import part_files  # the stage module builds the enumerator's table at import: parent only
    want = {m: None if int(sizes[m]) <= cap else np.sort(np.random.default_rng(i).choice(int(sizes[m]), size=cap, replace=False))
            for i, m in enumerate(found)}
    offset = {m: 0 for m in found}
    acc: dict = {m: [] for m in found}
    cols = ["molecule_id", "formula_key"] + list(ELEMENTS) + ["ppm"]
    parts = part_files(stage)
    t0 = time.time()
    for j, p in enumerate(parts):
        t = pq.read_table(p, columns=cols)
        d = t.column("molecule_id").combine_chunks().dictionary_encode()
        idx = d.indices.to_numpy()
        names = d.dictionary.to_pylist()
        cuts = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1], True])
        kcol = t.column("formula_key").to_numpy().astype(np.uint64)
        counts = np.stack([t.column(e).to_numpy() for e in ELEMENTS], axis=1).astype(np.int16)
        ppm = np.abs(t.column("ppm").to_numpy()).astype(np.float32)
        for s, e in zip(cuts[:-1], cuts[1:]):
            m = names[idx[s]]
            if m not in acc:
                continue
            w = want[m]
            if w is None:
                sel = np.arange(s, e)
            else:
                lo = offset[m]
                local = w[(w >= lo) & (w < lo + (e - s))] - lo
                sel = np.union1d(s + local, s + np.flatnonzero(kcol[s:e] == np.uint64(keys[m])))
            acc[m].append((kcol[sel], counts[sel], ppm[sel]))
            offset[m] += e - s
        if (j + 1) % 20 == 0 or j + 1 == len(parts):
            log(f"  read part {j + 1}/{len(parts)} [{time.time() - t0:.0f}s]")
    per = {}
    for m in found:
        if not acc[m]:
            raise RuntimeError(f"{m}: no rows in the table")
        k = np.concatenate([x[0] for x in acc[m]])
        c = np.concatenate([x[1] for x in acc[m]])
        pp = np.concatenate([x[2] for x in acc[m]])
        is_ans = k == np.uint64(keys[m])
        if is_ans.sum() != 1:
            raise RuntimeError(f"{m}: the answer's key occurs {is_ans.sum()} times among its rows")
        if offset[m] != int(sizes[m]):
            raise RuntimeError(f"{m}: {offset[m]} rows in the parts against {int(sizes[m])} in the recall table")
        per[m] = (k, c, pp, is_ans)
    return per


def legacy_formula():
    """The legacy formula scorer (legacy-pipeline/predict/formula.py), measured here under `--scorer space`: the one use
    this script makes of the legacy pipeline, whose packages go on sys.path only when it is asked for."""
    legacy = str(ROOT / "legacy-pipeline")
    if legacy not in sys.path:
        sys.path.append(legacy)
    from predict import formula
    return formula


def score_task(task: tuple) -> dict:
    """One task: a molecule's rows (or a chunk of a sampled molecule's) against its spectra. Imports only the scorer."""
    mid, specs, keys, counts, ppm, is_answer, scorer, pi, window, prior = task
    if scorer == "space":
        F = legacy_formula()  # the legacy scorer, with its own spectra
    else:
        from pipeline.formula_rank import spectra as F  # the same spectrum conventions, this package's copy
    t0 = time.perf_counter()
    tg = F.Targets(F.spectra_of_specs(specs))
    c64 = counts.astype(np.int64)
    if scorer == "space":
        F._SPACE_ENTRIES = 1  # every enumerated formula is distinct: the scorer's space cache would only hold memory
        names = F.SCORES
        sc = (F.formula_scores(list(zip(comp_strings(c64), c64[:, ELEMENTS.index("H")].tolist())), tg) if tg.n_spectra
              else np.full((len(keys), len(names)), np.nan))
        F._SPACE.clear()
    else:
        from pipeline.formula_rank import score as PS
        names = PS.SCORES
        sc = (PS.formula_scores(c64, tg, PS.PI if pi is None else pi, window, PS.PRIOR if prior is None else prior) if tg.n_spectra
              else np.full((len(keys), len(names)), np.nan))
    return {"molecule_id": mid, "n_scored": int(len(keys)), "n_spectra_usable": int(tg.n_spectra), "n_spectra": len(specs),
            "seconds": time.perf_counter() - t0,
            "rows": {"formula_key": keys, **{n: sc[:, i].astype(np.float32) for i, n in enumerate(names)}, "abs_ppm": ppm, "is_answer": is_answer}}


def mem_available_gb() -> float:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:  # noqa: BLE001
        pass
    return float("nan")


def git_commit() -> str | None:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return None


def score(tier: int, stage: Path, out: Path, cap: int, processes: int | None, log=print, limit: int | None = None) -> None:
    import multiprocessing as mp
    t0 = time.time()
    rec = pd.read_csv(ROOT / "pipeline" / "results" / "formula" / f"recall_t{tier}.csv")
    a = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecular_formula"]).to_pandas().set_index("molecule_id")
    if tier == 1:
        final = set(FINAL.read_text().split())
        if set(rec.molecule_id) & final:
            raise RuntimeError("the recall table holds final-slice molecules")
    sizes = rec.set_index("molecule_id").n_formulas
    found = sorted(rec[rec.found].molecule_id.tolist(), key=lambda m: -int(sizes[m]))  # the largest first
    if limit:  # a smoke test: the largest molecule and the `limit` smallest
        found = found[:1] + found[-limit:]
    keys = {m: int(pack_keys(parse_formula(a.molecular_formula[m]))[0]) for m in found}
    log(f"tier {tier}: {len(found):,} molecules, {sum(int(sizes[m]) for m in found):,} formulas in the table; reading the rows to score "
        f"({sum(int(sizes[m]) > cap for m in found)} molecules sampled at cap {cap:,})")
    per = extract(stage, found, sizes, keys, cap, log)
    specs = specs_by_molecule(tier, set(found))
    tasks = []
    window = chance_window()
    for m in found:
        k, c, pp, ia = per[m]
        if len(k) > CHUNK:
            for j in range(0, len(k), CHUNK):
                tasks.append((m, specs.get(m, []), k[j:j + CHUNK], c[j:j + CHUNK], pp[j:j + CHUNK], ia[j:j + CHUNK], SCORER, PI_OVERRIDE, window, PRIOR_OVERRIDE))
        else:
            tasks.append((m, specs.get(m, []), k, c, pp, ia, SCORER, PI_OVERRIDE, window, PRIOR_OVERRIDE))
    n_proc = processes or len(os.sched_getaffinity(0))
    log(f"scoring {sum(len(t[2]) for t in tasks):,} formulas as {len(tasks):,} tasks on {n_proc} processes [{time.time() - t0:.0f}s]")
    done, by_mol = 0, {}
    with mp.get_context("spawn").Pool(n_proc, maxtasksperchild=50) as pool:
        for r in pool.imap_unordered(score_task, tasks, chunksize=1):
            by_mol.setdefault(r["molecule_id"], []).append(r)
            done += 1
            if done % 100 == 0 or done == len(tasks):
                log(f"  {done:,}/{len(tasks):,} tasks  [{time.time() - t0:.0f}s, {mem_available_gb():.0f} GB available]")
    results = []
    for m in found:
        rs = by_mol[m]
        rows = {c: np.concatenate([r["rows"][c] for r in rs]) for c in rs[0]["rows"]}
        if rows["is_answer"].sum() != 1:
            raise RuntimeError(f"{m}: the answer was scored {rows['is_answer'].sum()} times")
        results.append({"molecule_id": m, "n_formulas": int(sizes[m]), "n_scored": int(len(rows["formula_key"])), "sampled": int(sizes[m]) > cap,
                        "n_spectra_usable": rs[0]["n_spectra_usable"], "n_spectra": rs[0]["n_spectra"], "seconds": sum(r["seconds"] for r in rs),
                        "tasks": len(rs), "rows": rows})
    out.mkdir(parents=True, exist_ok=True)
    results.sort(key=lambda r: r["molecule_id"])
    table = pa.table({"molecule_id": pa.array(np.repeat([r["molecule_id"] for r in results], [r["n_scored"] for r in results])),
                      **{c: pa.array(np.concatenate([r["rows"][c] for r in results])) for c in ("formula_key",) + COLUMNS + EXTRA + ("is_answer",)}})
    pq.write_table(table, out / "scores.parquet", compression="zstd")
    mols = pd.DataFrame([{k: v for k, v in r.items() if k != "rows"} for r in results])
    mols.to_parquet(out / "molecules.parquet", index=False)
    record = {"tier": tier, "stage": str(stage), "cap": cap, "chunk": CHUNK, "molecules": len(results), "formulas_scored": int(mols.n_scored.sum()),
              "formulas_in_table": int(mols.n_formulas.sum()), "sampled_molecules": int(mols.sampled.sum()), "processes": n_proc,
              "seconds_wall": round(time.time() - t0, 1), "seconds_cpu": round(float(mols.seconds.sum()), 1), "git_commit": git_commit(),
              "scorer_name": SCORER, "scorer": SCORERS[SCORER]["record"], "baseline": "abs_ppm from the stage's ppm column"}
    if SCORER == "peaks":
        from pipeline.formula_rank import score as PS
        record["scorer_parameters"] = {"version": PS.VERSION, "PI": PS.PI if PI_OVERRIDE is None else PI_OVERRIDE, "PI_in_module": PS.PI,
                                       "CHANCE_WINDOW": chance_window(), "CHANCE_WINDOW_in_module": PS.CHANCE_WINDOW,
                                       "PRIOR": PS.PRIOR if PRIOR_OVERRIDE is None else PRIOR_OVERRIDE, "PRIOR_in_module": PS.PRIOR,
                                       "SIGMA_FRACTION": PS.SIGMA_FRACTION, "PHASE_BINS": PS.PHASE_BINS, "MAX_PAIRS": PS.MAX_PAIRS}
    (out / "record.json").write_text(json.dumps(record, indent=1) + "\n")
    log(f"done: {record['formulas_scored']:,} formulas scored for {len(results):,} molecules in {record['seconds_wall']} s wall, {record['seconds_cpu']} s CPU")


# ------------------------------------------------------------------------------------------------------------ reading

def per_molecule(scores: pd.DataFrame, mols: pd.DataFrame) -> pd.DataFrame:
    """One row per molecule: the answer's values, and for each column the table-scaled counts above the answer (strictly
    better), tied with it, and NaN; the estimated optimistic rank 1 + above and the kept share (above + 1) / n."""
    rows = []
    for mid, g in scores.groupby("molecule_id", sort=True):
        m = mols.loc[mid]
        n, k = int(m.n_formulas), len(g)
        scale = (n - 1) / max(k - 1, 1)  # sampled rows other than the answer stand for the table's other rows
        ans = g[g.is_answer]
        row = {"molecule_id": mid, "n_formulas": n, "n_scored": k, "sampled": bool(m.sampled), "n_spectra_usable": int(m.n_spectra_usable)}
        if len(ans) != 1:
            rows.append(row)
            continue
        ans = ans.iloc[0]
        others = g[~g.is_answer]
        for c in COLUMNS:
            v = float(ans[c])
            row[f"answer_{c}"] = v
            o = others[c].to_numpy(np.float64)
            nan = np.isnan(o)
            if np.isnan(v):
                row[f"{c}_above"] = row[f"{c}_tied"] = row[f"{c}_rank"] = row[f"{c}_rank_pess"] = np.nan
            else:
                better = (o < v) if c == "abs_ppm" else (o > v)
                row[f"{c}_above"] = float(better.sum()) * scale
                row[f"{c}_tied"] = float((o == v).sum()) * scale
                row[f"{c}_rank"] = 1.0 + row[f"{c}_above"]
                row[f"{c}_rank_pess"] = 1.0 + row[f"{c}_above"] + row[f"{c}_tied"]  # ties counted against the answer
            row[f"{c}_nan_share"] = float(nan.mean()) if len(o) else 0.0
        for c in EXTRA:  # stored diagnostics, not ranked: the answer's value and the median of the other formulas'
            row[f"answer_{c}"] = float(ans[c])
            o = others[c].to_numpy(np.float64)
            row[f"{c}_others_median"] = float(np.nanmedian(o)) if np.isfinite(o).any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def q(x, p):
    x = np.asarray(x, np.float64)
    x = x[~np.isnan(x)]
    return float(np.quantile(x, p)) if len(x) else None


def thresholds(scores: pd.DataFrame, mols: pd.DataFrame, col: str, relative: bool, targets=(0.99, 0.999)) -> dict:
    """For the rule keep formulas with col >= best - delta (relative) or col >= tau (absolute): the delta or tau at which
    the given share of molecules with a scored answer keeps it, and the formulas kept then, by band. NaN formulas are
    kept (a filter cannot score them), counted in the kept total."""
    per = []
    for mid, g in scores.groupby("molecule_id", sort=True):
        ans = g[g.is_answer]
        if len(ans) != 1 or np.isnan(float(ans[col].iloc[0])):
            continue
        v = g[col].to_numpy(np.float64)
        ok = ~np.isnan(v)
        if not ok.any():
            continue
        m = mols.loc[mid]
        per.append({"molecule_id": mid, "band": m.band, "n": int(m.n_formulas), "k": len(g), "nan": int((~ok).sum()),
                    "answer": float(ans[col].iloc[0]), "best": float(np.nanmax(v)), "values": np.sort(v[ok])})
    if not per:
        return {}
    ans = np.array([p["answer"] for p in per])
    best = np.array([p["best"] for p in per])
    margin = best - ans if relative else -ans  # the answer survives iff delta >= margin (relative) or tau <= answer
    out = {"molecules": len(per)}
    for tgt in targets:
        if relative:
            delta = float(np.quantile(margin, tgt, method="higher"))
            keep_rule = lambda p: p["best"] - delta  # noqa: E731
            name = f"delta_at_{tgt}"
            out[name] = delta
        else:
            tau = float(np.quantile(ans, 1 - tgt, method="lower"))
            keep_rule = lambda p: tau  # noqa: E731
            name = f"tau_at_{tgt}"
            out[name] = tau
        kept, survived, bands = [], [], []
        for p in per:
            cut = keep_rule(p)
            n_keep_scored = int(len(p["values"]) - np.searchsorted(p["values"], cut, "left")) + p["nan"]
            kept.append(n_keep_scored * p["n"] / p["k"])
            survived.append(p["answer"] >= cut)
            bands.append(p["band"])
        kept, survived, bands = np.array(kept), np.array(survived), np.array(bands)
        res = {"recall": float(survived.mean()), "kept_median": float(np.median(kept)), "kept_total": float(kept.sum()),
               "kept_share_of_table": float(kept.sum() / sum(p["n"] for p in per)), "by_band": {}}
        for b in BAND_LABELS:
            sel = bands == b
            if sel.any():
                res["by_band"][b] = {"molecules": int(sel.sum()), "recall": float(survived[sel].mean()), "kept_median": float(np.median(kept[sel])),
                                     "kept_p90": float(np.quantile(kept[sel], 0.9)), "kept_total": float(kept[sel].sum()),
                                     "table_total": int(sum(p["n"] for p, s in zip(per, sel) if s)),
                                     "table_median": float(np.median([p["n"] for p, s in zip(per, sel) if s]))}
        out[f"at_{tgt}"] = res
    return out


def read(tier: int, scores_dir: Path, results: Path, log=print) -> dict:
    scores_dir, results = Path(scores_dir), Path(results)
    record = json.loads((scores_dir / "record.json").read_text())
    sc = pq.read_table(scores_dir / "scores.parquet").to_pandas()
    mols = pd.read_parquet(scores_dir / "molecules.parquet").set_index("molecule_id")
    if SCORER == "peaks" and PRIOR_OVERRIDE is not None:  # the prior is one term per formula: apply the difference from the run's
        scored_at = float(record["scorer_parameters"].get("PRIOR", 0.0))
        if "log_ions" not in sc.columns:
            raise RuntimeError("--prior at read time needs a run with the log_ions column (scorer revision 3)")
        delta = PRIOR_OVERRIDE - scored_at
        sc["llr"] = (sc.llr.astype(np.float64) - delta * sc.log_ions.astype(np.float64)).astype(np.float32)
        sc["llr_hits"] = (sc.llr_hits.astype(np.float64) - delta * sc.log_ions.astype(np.float64)).astype(np.float32)
        record["scorer_parameters"]["PRIOR"] = PRIOR_OVERRIDE
        record["prior_applied_at_read"] = {"scored_at": scored_at, "read_at": PRIOR_OVERRIDE}
        log(f"the density prior applied at read time: {scored_at:g} -> {PRIOR_OVERRIDE:g} x log_ions")
    a = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "exact_mass", "slice", "query_lib", "molecular_formula"]).to_pandas().set_index("molecule_id")
    mols["exact_mass"] = a.exact_mass.reindex(mols.index)
    mols["slice"] = a.slice.reindex(mols.index)
    mols["query_lib"] = a.query_lib.reindex(mols.index)
    mols["band"] = pd.cut(mols.exact_mass, BANDS, right=False, labels=BAND_LABELS).astype(str)
    df = per_molecule(sc, mols)
    df["exact_mass"] = df.molecule_id.map(mols.exact_mass)
    df["slice"] = df.molecule_id.map(mols.slice)
    df["query_lib"] = df.molecule_id.map(mols.query_lib)
    df["band"] = df.molecule_id.map(mols.band)
    df["formula"] = df.molecule_id.map(a.molecular_formula)
    results.mkdir(parents=True, exist_ok=True)
    suffix = SCORERS[SCORER]["suffix"] + tag(SCORER)
    df.to_csv(results / f"scorer_rank{suffix}_t{tier}.csv", index=False)

    scored = df[df.n_spectra_usable > 0].copy()
    # llr's chance term q is clipped at 0.95: a formula whose ion windows cover the fragment region gets
    # llr = log(PI/0.95) explained + log((1-PI)/0.05) (1 - explained), which falls as explained rises
    from pipeline.formula_rank.spectra import PI
    sat = np.log(PI / 0.95) * sc.explained + np.log((1 - PI) / 0.05) * (1 - sc.explained)
    sc["q_saturated"] = (np.abs(sc.llr - sat) < 1e-3) & sc.llr.notna() if SCORER == "space" else False
    sc["band"] = sc.molecule_id.map(mols.band)
    saturation = {}
    for b in BAND_LABELS if SCORER == "space" else ():
        g = sc[sc.band == b]
        if len(g):
            ga = g[g.is_answer]
            saturation[b] = {"formulas_scored": int(len(g)), "formulas_q_saturated": float(g.q_saturated.mean()),
                             "formulas_explaining_all": float((g.explained >= 0.999).mean()), "formulas_nan": float(g.llr.isna().mean()),
                             "answers": int(len(ga)), "answers_q_saturated": float(ga.q_saturated.mean()), "answer_explained_median": float(ga.explained.median()),
                             "answer_llr_median": float(ga.llr.median())}
    summary = {"tier": tier, "record": record, "molecules": int(len(df)), "without_usable_spectrum": int((df.n_spectra_usable == 0).sum()),
               "answer_nan": {c: int(scored[f"answer_{c}"].isna().sum()) for c in SCORES},
               "nan_share_of_formulas_by_band": {}, "llr_saturation_by_band": saturation, "rank": {}, "thresholds": {}}
    for b in BAND_LABELS:
        g = scored[scored.band == b]
        if len(g):
            summary["nan_share_of_formulas_by_band"][b] = float(g.llr_nan_share.mean())

    def rank_block(g: pd.DataFrame) -> dict:
        blk = {"molecules": int(len(g)), "formulas_median": q(g.n_formulas, 0.5), "formulas_p90": q(g.n_formulas, 0.9)}
        for c in COLUMNS:
            r = g[f"{c}_rank"]
            share = (g[f"{c}_above"] + 1) / g.n_formulas
            blk[c] = {"rank_median": q(r, 0.5), "rank_p90": q(r, 0.9), "rank_max": float(np.nanmax(r)) if r.notna().any() else None,
                      "first": float((r == 1).mean()) if len(g) else None,
                      "first_untied": float(((r == 1) & (g[f"{c}_tied"] == 0)).mean()) if len(g) else None,
                      "kept_share_median": q(share, 0.5), "kept_share_p90": q(share, 0.9),
                      "recall_at_k": {str(k): float((r <= k).mean()) for k in KS},
                      "recall_at_k_pessimistic": {str(k): float((g[f"{c}_rank_pess"] <= k).mean()) for k in KS}}
        return blk

    summary["rank"]["all"] = rank_block(scored)
    summary["rank"]["by_band"] = {b: rank_block(scored[scored.band == b]) for b in BAND_LABELS if (scored.band == b).any()}
    if tier == 1:
        summary["rank"]["by_slice"] = {s: rank_block(scored[scored.slice == s]) for s in sorted(scored.slice.dropna().unique())}
        tl = scored[scored.slice.isin(["np", "tb"])]
        summary["rank"]["test_like"] = rank_block(tl)
    # the mass-only baseline depends on how the library wrote the precursor: a theoretical m/z puts the answer at
    # 0 ppm and first by mass alone, a measured one does not. Per slice (tier 1) or query library (tier 2): the
    # answer's distance from the consensus mass and where mass alone and llr put it (pessimistic ranks)
    def accuracy_block(g: pd.DataFrame) -> dict:
        m, l = g.abs_ppm_rank_pess, g.llr_rank_pess
        return {"molecules": int(len(g)), "answer_abs_ppm_median": q(g.answer_abs_ppm, 0.5), "answer_abs_ppm_p90": q(g.answer_abs_ppm, 0.9),
                "answer_within_0.5_ppm": float((g.answer_abs_ppm < 0.5).mean()), "answer_within_2_ppm": float((g.answer_abs_ppm < 2).mean()),
                "mass_first": float((m <= 1).mean()), "mass_within_10": float((m <= 10).mean()),
                "llr_first": float((l <= 1).mean()), "llr_within_10": float((l <= 10).mean()),
                "llr_within_10_mass_not": float(((l <= 10) & (m > 10)).mean()), "mass_within_10_llr_not": float(((m <= 10) & (l > 10)).mean()),
                "either_within_10": float(((l <= 10) | (m <= 10)).mean())}

    # the scorer's cost by band: the workers' CPU-seconds per molecule (molecules.parquet, seconds) over the formulas scored
    cost = {}
    for b in BAND_LABELS:
        g = mols[mols.band == b]
        if len(g):
            cost[b] = {"molecules": int(len(g)), "formulas_scored": int(g.n_scored.sum()), "seconds_cpu": float(g.seconds.sum()),
                       "ms_per_formula": float(1000 * g.seconds.sum() / max(g.n_scored.sum(), 1)),
                       "seconds_per_molecule_median": q(g.seconds, 0.5), "seconds_per_molecule_max": float(g.seconds.max())}
    summary["cost_by_band"] = cost
    group = "slice" if tier == 1 else "query_lib"
    summary["precursor_accuracy"] = {"grouped_by": group, "all": accuracy_block(scored),
                                     "groups": {str(k): accuracy_block(g) for k, g in scored.groupby(group, dropna=False) if len(g) >= 20}}
    for c in SCORES:
        summary["thresholds"][c] = {"relative": thresholds(sc, mols, c, relative=True), "absolute": thresholds(sc, mols, c, relative=False)}
    summary["thresholds"]["abs_ppm"] = {"note": "the baseline: keep formulas within tau ppm; see rank/recall_at_k for its ordering"}
    (results / f"scorer_rank{suffix}_t{tier}.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")

    # the printed tables
    log(f"\ntier {tier}, scorer {SCORER}{tag(SCORER).replace('_w', ', chance window ').replace('_pi', ', PI ').replace('_prior', ', prior ') if SCORER == 'peaks' else ''}: {len(df):,} molecules with the answer's formula in the table; {summary['without_usable_spectrum']} without a usable spectrum "
        f"(all NaN); answers the scorer cannot score: {summary['answer_nan']}")
    log(f"scored {record['formulas_scored']:,} of {record['formulas_in_table']:,} formulas ({record['sampled_molecules']} molecules sampled at cap {record['cap']:,}); "
        f"{record['seconds_wall']} s wall on {record['processes']} processes")
    log("\nrank of the answer's formula (1 + formulas strictly better; sampled molecules scaled), by band:")
    log(f"{'band':>9} {'mols':>5} {'formulas med':>12} | " + " | ".join(f"{c:>26}" for c in COLUMNS))
    log(f"{'':>9} {'':>5} {'':>12} | " + " | ".join(f"{'med':>6} {'p90':>8} {'top1':>5} {'<=10':>5}" for _ in COLUMNS))
    for b, blk in list(summary["rank"]["by_band"].items()) + [("all", summary["rank"]["all"])]:
        cells = []
        for c in COLUMNS:
            x = blk[c]
            cells.append(f"{x['rank_median']:>6.0f} {x['rank_p90']:>8.0f} {x['first'] * 100:>4.0f}% {x['recall_at_k']['10'] * 100:>4.0f}%")
        log(f"{b:>9} {blk['molecules']:>5} {blk['formulas_median']:>12.0f} | " + " | ".join(cells))
    if tier == 1:
        blk = summary["rank"]["test_like"]
        cells = [f"{blk[c]['rank_median']:>6.0f} {blk[c]['rank_p90']:>8.0f} {blk[c]['first'] * 100:>4.0f}% {blk[c]['recall_at_k']['10'] * 100:>4.0f}%" for c in COLUMNS]
        log(f"{'np+tb':>9} {blk['molecules']:>5} {blk['formulas_median']:>12.0f} | " + " | ".join(cells))
    log("\nrecall at k (share of molecules whose answer is within the first k formulas), all molecules with a usable spectrum:")
    log(f"{'k':>6} | " + " | ".join(f"{c:>9}" for c in COLUMNS))
    for k in KS:
        log(f"{k:>6} | " + " | ".join(f"{summary['rank']['all'][c]['recall_at_k'][str(k)] * 100:>8.1f}%" for c in COLUMNS))
    log("\nthe same with ties counted against the answer (rank = 1 + better + tied):")
    log(f"{'k':>6} | " + " | ".join(f"{c:>9}" for c in COLUMNS))
    for k in KS:
        log(f"{k:>6} | " + " | ".join(f"{summary['rank']['all'][c]['recall_at_k_pessimistic'][str(k)] * 100:>8.1f}%" for c in COLUMNS))
    if saturation:
        log("\nllr's chance term saturated (q clipped at 0.95) and formulas explaining all the intensity, by band:")
    for b, v in saturation.items():
        log(f"  {b:>9}: formulas {v['formulas_scored']:>9,}  q saturated {v['formulas_q_saturated'] * 100:5.1f}%  explain all {v['formulas_explaining_all'] * 100:5.1f}%  "
            f"NaN {v['formulas_nan'] * 100:4.1f}%  | answers {v['answers']:>5}  q saturated {v['answers_q_saturated'] * 100:5.1f}%  llr median {v['answer_llr_median']:.2f}")
    log("\nthe scorer's cost by band (the workers' CPU-seconds; sampled molecules score 10,000 formulas plus the answer):")
    for b, v in cost.items():
        log(f"  {b:>9}: {v['molecules']:>5} molecules  {v['formulas_scored']:>9,} formulas scored  {v['seconds_cpu']:>9,.0f} s  {v['ms_per_formula']:>6.2f} ms/formula  "
            f"per molecule median {v['seconds_per_molecule_median']:.2f} s, max {v['seconds_per_molecule_max']:.0f} s")
    log(f"\nthe answer's distance from the consensus mass, and the answer first / within 10 by mass alone and by llr (pessimistic), by {group} (groups of 20 or more):")
    log(f"{group:>48} {'mols':>5} {'ppm med':>8} {'p90':>6} {'<0.5ppm':>8} | {'mass 1st':>8} {'<=10':>5} | {'llr 1st':>8} {'<=10':>5} | {'llr only':>8} {'mass only':>9} {'either':>6}")
    for k, v in list(summary["precursor_accuracy"]["groups"].items()) + [("all", summary["precursor_accuracy"]["all"])]:
        log(f"{k:>48} {v['molecules']:>5} {v['answer_abs_ppm_median']:>8.3f} {v['answer_abs_ppm_p90']:>6.2f} {v['answer_within_0.5_ppm'] * 100:>7.0f}% | "
            f"{v['mass_first'] * 100:>7.0f}% {v['mass_within_10'] * 100:>4.0f}% | {v['llr_first'] * 100:>7.0f}% {v['llr_within_10'] * 100:>4.0f}% | "
            f"{v['llr_within_10_mass_not'] * 100:>7.0f}% {v['mass_within_10_llr_not'] * 100:>8.0f}% {v['either_within_10'] * 100:>5.0f}%")
    log("\nthresholds keeping 99 % / 99.9 % of the scored answers (NaN formulas kept); by band, the median formulas kept / the median table size:")
    for c in SCORES:
        for kind in ("relative", "absolute"):
            th = summary["thresholds"][c][kind]
            if not th:
                continue
            for tgt in (0.99, 0.999):
                r = th[f"at_{tgt}"]
                cut = th.get(f"delta_at_{tgt}", th.get(f"tau_at_{tgt}"))
                bands = "  ".join(f"{b}: {v['kept_median']:.0f}/{v['table_median']:.0f}" for b, v in r["by_band"].items())
                log(f"  {c:>9} {kind:>8} {'delta' if kind == 'relative' else 'tau':>5}={cut:>8.4f} recall {r['recall'] * 100:5.1f}%  kept {r['kept_share_of_table'] * 100:5.1f}% of the table  | {bands}")
    return summary


# ------------------------------------------------------------------------------------------------------------ the prior's sweep

def ranks_of(values: np.ndarray, mol_idx: np.ndarray, is_answer: np.ndarray, n_mols: int, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per molecule the answer's optimistic and pessimistic rank over `values` (per_molecule's definitions, vectorised):
    `mol_idx` each row's molecule, `scale` each molecule's (n - 1) / (k - 1); NaN where the answer is missing or NaN."""
    ans = np.full(n_mols, np.nan)
    ans[mol_idx[is_answer]] = values[is_answer]
    va = ans[mol_idx]
    others = ~is_answer
    above = np.bincount(mol_idx, weights=(others & (values > va)).astype(np.float64), minlength=n_mols)
    tied = np.bincount(mol_idx, weights=(others & (values == va)).astype(np.float64), minlength=n_mols)
    missing = np.isnan(ans)  # no answer row or a NaN score: no rank (a comparison with NaN counts nothing above it)
    return np.where(missing, np.nan, 1.0 + above * scale), np.where(missing, np.nan, 1.0 + (above + tied) * scale)


def sweep(tier: int, scores_dir: Path, results: Path, priors: list[float], log=print) -> dict:
    """The density prior's strength swept over one run's per-formula scores: llr and llr_hits less prior x log_ions (and,
    as the other measure, x log_pairs), the answer's ranks recomputed, pessimistic and optimistic recall at k on every
    molecule with a usable spectrum, on tier 1 also outside the test-like slice (the selection set) and on it (the
    confirmation), and by band. The strength chosen is the one with the highest pessimistic recall at 1 of llr on the
    selection set, the smallest on a tie. Writes <results>/prior_sweep<suffix>_t<tier>.json."""
    scores_dir, results = Path(scores_dir), Path(results)
    record = json.loads((scores_dir / "record.json").read_text())
    sc = pq.read_table(scores_dir / "scores.parquet").to_pandas()
    if "log_ions" not in sc.columns:
        raise RuntimeError("the sweep needs a run with the log_ions column (scorer revision 3)")
    scored_at = float(record["scorer_parameters"].get("PRIOR", 0.0))
    mols = pd.read_parquet(scores_dir / "molecules.parquet").set_index("molecule_id")
    a = pq.read_table(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id", "exact_mass", "slice"]).to_pandas().set_index("molecule_id")
    mol_ids, mol_idx = np.unique(sc.molecule_id.to_numpy(), return_inverse=True)
    m = mols.reindex(mol_ids)
    scale = ((m.n_formulas - 1) / np.maximum(m.n_scored - 1, 1)).to_numpy(np.float64)
    usable = (m.n_spectra_usable > 0).to_numpy()
    band = pd.cut(a.exact_mass.reindex(mol_ids), BANDS, right=False, labels=BAND_LABELS).astype(str).to_numpy()
    sets = {"all": usable}
    if tier == 1:
        tl = a.slice.reindex(mol_ids).isin(["np", "tb"]).to_numpy()
        sets["rest"] = usable & ~tl
        sets["test_like"] = usable & tl
    for b in BAND_LABELS:
        if (band == b).any():
            sets[b] = usable & (band == b)
    is_answer = sc.is_answer.to_numpy(bool)
    cols = {c: sc[c].to_numpy(np.float64) for c in ("llr", "llr_hits", "log_ions", "log_pairs")}
    out = {"tier": tier, "record": record, "scored_at_prior": scored_at, "priors": priors, "measures": ["log_ions", "log_pairs"],
           "selection": {"set": "rest" if tier == 1 else "all", "criterion": "pessimistic recall at 1 of llr, the smallest strength on a tie"},
           "sets": {k: int(v.sum()) for k, v in sets.items()}, "results": {}, "chosen": {}}
    for measure in out["measures"]:
        out["results"][measure] = {}
        for prior in priors:
            blk = {}
            for c in ("llr", "llr_hits"):
                v = cols[c] - (prior - scored_at) * cols[measure]
                ro, rp = ranks_of(v, mol_idx, is_answer, len(mol_ids), scale)
                blk[c] = {}
                for name, sel in sets.items():
                    o, p = ro[sel], rp[sel]
                    blk[c][name] = {"molecules": int(sel.sum()), "recall_at_k": {str(k): float(np.nanmean(o <= k)) for k in KS},
                                    "recall_at_k_pessimistic": {str(k): float(np.nanmean(p <= k)) for k in KS}}
            out["results"][measure][f"{prior:g}"] = blk
        sel = out["selection"]["set"]
        best = max(priors, key=lambda pr: (out["results"][measure][f"{pr:g}"]["llr"][sel]["recall_at_k_pessimistic"]["1"], -pr))
        out["chosen"][measure] = {"prior": best, **{f"{s}_recall_at_k_pessimistic": out["results"][measure][f"{best:g}"]["llr"][s]["recall_at_k_pessimistic"] for s in sets if s in ("all", "rest", "test_like")}}
    suffix = SCORERS[SCORER]["suffix"] + tag(SCORER)
    results.mkdir(parents=True, exist_ok=True)
    path = results / f"prior_sweep{suffix}_t{tier}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    w = chance_window()
    log(f"tier {tier}, scorer peaks, chance {'Dalton' if w is None else f'window {w:g}'}, scored at prior {scored_at:g}: "
        + ", ".join(f"{k} {v:,}" for k, v in out["sets"].items() if k in ("all", "rest", "test_like")) + " molecules")
    for measure in out["measures"]:
        for c in ("llr", "llr_hits"):
            names = [s for s in ("rest", "test_like", "all") if s in sets]
            log(f"\n{c} less prior x {measure}: pessimistic recall at 1 / 10 (optimistic at 1 in brackets)")
            log("  prior | " + " | ".join(f"{s:>22}" for s in names) + " | " + "  ".join(f"{b:>9}" for b in BAND_LABELS if b in sets))
            for prior in priors:
                blk = out["results"][measure][f"{prior:g}"][c]
                cells = [f"{100 * blk[s]['recall_at_k_pessimistic']['1']:5.1f} / {100 * blk[s]['recall_at_k_pessimistic']['10']:5.1f} % ({100 * blk[s]['recall_at_k']['1']:4.1f})" for s in names]
                bands = [f"{100 * blk[b]['recall_at_k_pessimistic']['1']:3.0f} / {100 * blk[b]['recall_at_k_pessimistic']['10']:3.0f}" for b in BAND_LABELS if b in sets]
                log(f"  {prior:5g} | " + " | ".join(cells) + " | " + "  ".join(f"{x:>9}" for x in bands))
        ch = out["chosen"][measure]
        log(f"  chosen by {out['selection']['criterion']} on {out['selection']['set']}: prior {ch['prior']:g}")
    log(f"wrote {path}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--tier", type=int, choices=(1, 2), required=True)
    s.add_argument("--stage", default=None)
    s.add_argument("--out", default=None)
    s.add_argument("--cap", type=int, default=CAP)
    s.add_argument("--processes", type=int, default=None)
    s.add_argument("--limit", type=int, default=None, help="smoke test: the largest molecule plus this many smallest")
    s.add_argument("--scorer", choices=tuple(SCORERS), default="space", help="space: legacy-pipeline/predict/formula.py as committed; peaks: pipeline/formula_rank/score.py")
    s.add_argument("--pi", type=float, default=None, help="peaks only: score under this PI instead of the module's; outputs are tagged _pi<value>")
    s.add_argument("--prior", type=float, default=None, help="peaks only: the density prior's strength instead of the module's; outputs are tagged _prior<value>")
    s.add_argument("--window", default=None, help="peaks only: the chance window in tolerances, or 'dalton' for the Dalton density (the module's default); outputs are tagged _w<value> (none for dalton)")
    r = sub.add_parser("read")
    r.add_argument("--tier", type=int, choices=(1, 2), required=True)
    r.add_argument("--scores", default=None)
    r.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    r.add_argument("--scorer", choices=tuple(SCORERS), default="space")
    r.add_argument("--pi", type=float, default=None, help="read the run scored under --pi <value>")
    r.add_argument("--window", default=None, help="read the run scored under --window <value>")
    r.add_argument("--prior", type=float, default=None, help="the density prior's strength: the run scored under it, or applied to the run's scores from their log_ions")
    w = sub.add_parser("sweep", help="peaks only: the density prior's strength swept over one run's scores")
    w.add_argument("--tier", type=int, choices=(1, 2), required=True)
    w.add_argument("--scores", default=None)
    w.add_argument("--results", default=str(ROOT / "pipeline" / "results" / "formula_rank"))
    w.add_argument("--scorer", choices=("peaks",), default="peaks")
    w.add_argument("--pi", type=float, default=None, help="the run's PI, for its output name")
    w.add_argument("--window", default=None, help="the run's chance window, for its scores directory and output name")
    w.add_argument("--priors", default="0,0.25,0.5,0.75,1,1.25,1.5,2,3", help="the strengths to sweep")
    a = ap.parse_args()
    set_scorer(a.scorer)
    prior = getattr(a, "prior", None)
    if a.pi is not None or a.window is not None or prior is not None:
        if a.scorer != "peaks":
            ap.error("--pi, --window and --prior apply to --scorer peaks")
        set_pi(a.pi)
        set_prior(prior)
        if a.window is not None:
            set_window(None if a.window == "dalton" else float(a.window))
    if a.cmd == "score":
        score(a.tier, Path(a.stage or ROOT / "build" / "formula" / f"tier{a.tier}"), Path(a.out or scores_dir(a.scorer, a.tier)), a.cap, a.processes, limit=a.limit)
    elif a.cmd == "read":
        read(a.tier, Path(a.scores or scores_dir(a.scorer, a.tier)), Path(a.results))
    else:
        sweep(a.tier, Path(a.scores or scores_dir(a.scorer, a.tier)), Path(a.results), [float(x) for x in a.priors.split(",")])


if __name__ == "__main__":
    main()
