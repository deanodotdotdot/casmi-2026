"""Why the pair model's pilot read worse than GLACIER's cosine: a study of the pilot's saved scores, made after the
result (pipeline/results/pair_model/pilot_post_mortem.md). **Nothing here was fixed before the run, and nothing here is
a result of the pilot**: the pilot's readings and verdict are pilot_readings.py's. Development folds 0 to 4 only; the
external check is not read. No model runs: the script reads the two score files, the reading table and the saved
shortlists, through pilot_readings.py's own functions.

  .venv/bin/python -I pipeline/results/pair_model/scripts/pilot_diagnosis.py [--pair PAIR.parquet] [--twin TWIN.parquet]
      [--table DIR] [--capture DIR] [--processes N] [--no-row-cosines]

Everything is **among the candidates of the answer's formula** unless a part says otherwise, as the pilot's reading 1
is. "GLACIER's cosine" is `glacier_mh`: the stage's cosine over the [M+H]+ spectra that the model reads. MRR@25, the
populations, the pooling over a molecule's spectra, the pairing by molecule and the intervals (a cluster bootstrap by
answer, 2,000 draws, seed 0) are pilot_readings.py's.

The parts:

A. **The three orders**, per population (the natural products; GNPS timsTOF stress) and role (never seen; the memory
   sample of 250 training molecules per dataset): MRR@25 and the share of molecules with the answer first, by
   GLACIER's cosine, by the pair model and by the twin; how often the pair model places the answer better or worse
   than the cosine does; the first places the two share.
B. **By dataset** (never seen): the same, with the pair model minus the cosine.
C. **How far the orders agree**: the mean over molecules of the Spearman correlation between two orders.
D. **Sums**: z(GLACIER) + k × z(pair), and z(pair) − k × z(twin), where z is the standard score within a molecule's
   candidates of the answer's formula. **The k's were not chosen before the result**: every k is given, none is fitted.
E. **Where the pair model loses** (never seen): MRR@25 of the three orders by quarter of the answer's own cosine, of
   the number of candidates, of the precursor m/z and of the number of measured peaks, and by the number of spectra.
F. **The loss on groups of 16, as in training**, over the whole shortlist: for each [M+H]+ spectrum the answer and 15
   rivals drawn evenly from the shortlisted rivals (20 draws, seed 0), the softmax cross-entropy and the share of
   groups with the answer first. The memory sample's value is near the last pass's training loss (scoring has no
   dropout and no drawn precursor error); the never-seen value is what a validation set would have shown.
G. **A cosine over the model's own rows** (never seen): the matched-peak cosine computed from the 100 measured and the
   100 simulated rows that the model reads (the reading table's arrays), in several forms: the stage's rule (the cut
   below the precursor, the 60 strongest measured peaks, square-root intensities, one-to-one matching within
   max(0.01 Da, 15 ppm)); the same without the cut and with all 100 rows; with the intensities as the model sees them
   (not square-rooted); and at wider and narrower tolerances. It says whether the model's input holds what the cosine
   uses, and which cosine the pair model's order is nearest to.

Writes pilot_diagnosis.json and pilot_diagnosis.md beside the pilot's readings.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import pilot_readings as P  # noqa: E402
from pipeline.pair_model import BUILD, TABLE  # noqa: E402

OUT = ROOT / "pipeline" / "results" / "pair_model"
ROLES = ("never seen", "memory sample")
KS_SUM, KS_TWIN = (0.25, 0.5, 1.0, 2.0), (0.5, 1.0)
GROUP, DRAWS, SEED = 16, 20, 0
G = "GLACIER's cosine"
BELOW_PRECURSOR, STAGE_TOP = 1.5, 60  # pipeline/isomer_rank/simulated.py: BELOW_PRECURSOR, MEASURED_TOP
ROW_COSINES = (  # (name, tolerance in Da, tolerance in ppm, square-root intensities, the cut below the precursor, the strongest measured rows kept)
    ("the stage's rule on the model's rows: cut, 60 strongest, sqrt, max(0.01 Da, 15 ppm)", 0.01, 15.0, True, True, STAGE_TOP),
    ("all 100 rows, no cut, sqrt, max(0.01 Da, 15 ppm)", 0.01, 15.0, True, False, None),
    ("all 100 rows, no cut, intensities as the model sees them, max(0.01 Da, 15 ppm)", 0.01, 15.0, False, False, None),
    ("all 100 rows, no cut, sqrt, 0.003 Da", 0.003, 0.0, True, False, None),
    ("all 100 rows, no cut, sqrt, 0.03 Da", 0.03, 0.0, True, False, None),
    ("all 100 rows, no cut, sqrt, 0.1 Da", 0.1, 0.0, True, False, None),
    ("all 100 rows, no cut, sqrt, 0.3 Da", 0.3, 0.0, True, False, None),
    ("all 100 rows, no cut, sqrt, 1 Da", 1.0, 0.0, True, False, None),
)


# ------------------------------------------------------------------------------------------------- the arithmetic

def standard(rows: pd.DataFrame, values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The standard score of `values` within each molecule's rows of `mask` (0 outside the mask, and where a molecule's
    values do not vary)."""
    d = pd.DataFrame({"m": rows["molecule"].to_numpy()[mask], "v": values[mask]})
    g = d.groupby("m")["v"]
    sd = g.transform("std").fillna(0.0).to_numpy()
    out = np.zeros(len(values))
    out[mask] = np.where(sd > 0, (d["v"].to_numpy() - g.transform("mean").to_numpy()) / np.where(sd > 0, sd, 1.0), 0.0)
    return out


def matched_cosine(mmz: np.ndarray, mw: np.ndarray, smz: np.ndarray, sw: np.ndarray, tol_da: float, tol_ppm: float) -> float:
    """The matched-peak cosine of two peak lists in ascending m/z with unit weights: one-to-one greedy matching, the
    largest product first, within max(tol_da, tol_ppm) (pipeline/isomer_rank/simulated.py's `cosine`, with the
    tolerance as an argument)."""
    if len(mmz) == 0 or len(smz) == 0:
        return 0.0
    tol = np.maximum(tol_da, tol_ppm * 1e-6 * mmz)
    lo, hi = np.searchsorted(smz, mmz - tol, "left"), np.searchsorted(smz, mmz + tol, "right")
    cnt = hi - lo
    if cnt.sum() == 0:
        return 0.0
    i = np.repeat(np.arange(len(mmz)), cnt)
    j = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x])
    prod = mw[i] * sw[j]
    if cnt.max() == 1 and len(np.unique(j)) == len(j):
        return float(prod.sum())
    used_i, used_j, s = np.zeros(len(mmz), bool), np.zeros(len(smz), bool), 0.0
    for k in np.lexsort((j, i, -prod)):
        if not used_i[i[k]] and not used_j[j[k]]:
            used_i[i[k]] = used_j[j[k]] = True
            s += prod[k]
    return float(s)


def unit(peaks: np.ndarray, sqrt: bool, cut: float | None, top: int | None):
    """A block's peak rows (rows 1 to 100; m/z 0 is an empty row) as (m/z, unit weights), after the cut and the choice
    of the strongest rows."""
    mz, it = peaks[1:, 0].astype(np.float64), peaks[1:, 1].astype(np.float64)
    keep = mz > 0
    if cut is not None:
        keep &= mz <= cut
    mz, it = mz[keep], it[keep]
    if top is not None and len(mz) > top:
        o = np.sort(np.argsort(-it, kind="stable")[:top])
        mz, it = mz[o], it[o]
    w = np.sqrt(np.clip(it, 0, None)) if sqrt else np.clip(it, 0, None)
    n = np.linalg.norm(w)
    return mz, (w / n if n > 0 else w)


_ARRAYS: dict = {}


def _row_cosines_of_spectrum(job) -> np.ndarray:
    """(variants, candidates) cosines of one spectrum's measured rows with each of its candidates' simulated rows."""
    spectrum, blocks = job
    measured, sims = _ARRAYS["measured"][spectrum], _ARRAYS["blocks"]
    precursor = float(measured[0, 0])
    out = np.zeros((len(ROW_COSINES), len(blocks)))
    for v, (_, tol_da, tol_ppm, sqrt, with_cut, top) in enumerate(ROW_COSINES):
        cut = precursor - BELOW_PRECURSOR if with_cut else None
        mmz, mw = unit(measured, sqrt, cut, top)
        for c, b in enumerate(blocks):
            smz, sw = unit(sims[b], sqrt, cut, None)
            out[v, c] = matched_cosine(mmz, mw, smz, sw, tol_da, tol_ppm)
    return out


def row_cosines(rows: pd.DataFrame, mask: np.ndarray, table: Path, processes: int) -> np.ndarray:
    """(variants, rows) the cosine of each row of `mask` over the model's own rows, pooled as GLACIER's term pools (the
    mean over the molecule's [M+H]+ spectra); NaN outside the mask."""
    spectra = pd.read_parquet(table / "spectra.parquet", columns=["spectrum", "molecule"])
    _ARRAYS["measured"] = np.load(table / "measured.npy")
    _ARRAYS["blocks"] = np.load(table / "candidate_blocks.npy", mmap_mode="r")
    sub = rows[mask]
    if (sub["block"] < 0).any():
        raise SystemExit("a candidate of the study has no simulated rows")
    by_mol = {m: g for m, g in sub.groupby("molecule")}
    jobs, owners = [], []
    for s, m in zip(spectra["spectrum"], spectra["molecule"]):
        if m in by_mol:
            jobs.append((int(s), by_mol[m]["block"].to_numpy()))
            owners.append(m)
    with Pool(processes) as pool:
        got = pool.map(_row_cosines_of_spectrum, jobs, chunksize=16)
    total = {m: np.zeros((len(ROW_COSINES), len(g))) for m, g in by_mol.items()}
    count = {m: 0 for m in by_mol}
    for m, c in zip(owners, got):
        total[m] += c
        count[m] += 1
    out = np.full((len(ROW_COSINES), len(rows)), np.nan)
    for m, g in by_mol.items():
        out[:, g.index.to_numpy()] = total[m] / count[m]
    return out


def group_loss(scores: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Per [M+H]+ spectrum: the mean softmax cross-entropy of the answer among itself and 15 rivals drawn evenly from
    the spectrum's scored rivals (DRAWS draws), and the share of the draws with the answer first."""
    d = scores[["spectrum", "candidate", "number"]].merge(rows[["candidate", "molecule", "is_answer"]], on="candidate")
    rng = np.random.default_rng(SEED)
    out = []
    for s, g in d.groupby("spectrum", sort=True):
        a = g.loc[g["is_answer"], "number"]
        r = g.loc[~g["is_answer"], "number"].to_numpy(np.float64)
        if len(a) == 0 or len(r) == 0:
            continue
        a = float(a.max())
        k = min(GROUP - 1, len(r))
        draws = np.stack([rng.choice(r, k, replace=False) for _ in range(DRAWS)])
        top = np.maximum(draws.max(axis=1), a)
        ce = top + np.log(np.exp(a - top) + np.exp(draws - top[:, None]).sum(axis=1)) - a
        out.append((s, int(g["molecule"].iloc[0]), float(ce.mean()), float((a > draws.max(axis=1)).mean())))
    return pd.DataFrame(out, columns=["spectrum", "molecule", "loss", "answer_first"])


# -------------------------------------------------------------------------------------------------------- the study

def study(rows: pd.DataFrame, pair: np.ndarray, twin: np.ndarray, scores: dict, table: Path, processes: int, with_row_cosines: bool) -> dict:
    rows = rows.reset_index(drop=True)
    glacier, _ = P.glacier_baseline(rows)
    same = (rows["formula_key"] == rows["answer_formula_key"]).to_numpy()
    cluster_of = dict(zip(rows["molecule"], rows["answer_key"]))
    spectra = pd.read_parquet(table / "spectra.parquet")
    n_spectra = spectra.groupby("molecule").size()
    precursor = spectra.groupby("molecule")["precursor_mz"].first()
    measured = np.load(table / "measured.npy")
    n_peaks = pd.Series((measured[:, 1:, 0] > 0).sum(axis=1), index=spectra["spectrum"].to_numpy()).groupby(spectra["molecule"].to_numpy()).mean()
    orders = {"GLACIER's cosine": glacier, "the pair model": pair, "the twin": twin}

    def mask_of(datasets, role) -> np.ndarray:
        return ((rows["role"] == role) & rows["dataset"].isin(datasets)).to_numpy() & same

    def rr(mask, values):
        mols = np.sort(rows.loc[mask, "molecule"].unique())
        return mols, P.reciprocal_ranks(rows[mask], values[mask], mols)

    def diff(a, b, mols) -> dict:
        d = a - b
        lo, hi = P.interval(d, [cluster_of[m] for m in mols])
        return {"difference": float(d.mean()), "interval": [lo, hi]}

    def block(mask) -> dict:
        mols, rg = rr(mask, glacier)
        _, rp = rr(mask, pair)
        _, rt = rr(mask, twin)
        out = {"molecules": int(len(mols)), "answers": int(len({cluster_of[m] for m in mols})),
               "mrr25": {"GLACIER's cosine": float(rg.mean()), "the pair model": float(rp.mean()), "the twin": float(rt.mean()),
                         "a random order": float(P.random_expectation(rows[mask], mols).mean())},
               "answer_first": {"GLACIER's cosine": float((rg == 1).mean()), "the pair model": float((rp == 1).mean()), "the twin": float((rt == 1).mean())},
               "pair_minus_glacier": diff(rp, rg, mols), "pair_minus_twin": diff(rp, rt, mols),
               "pair_against_glacier": {"better": int((rp > rg).sum()), "worse": int((rp < rg).sum()), "the same": int((rp == rg).sum())},
               "first_places": {"both": int(((rp == 1) & (rg == 1)).sum()), "GLACIER's cosine only": int(((rp < 1) & (rg == 1)).sum()),
                                "the pair model only": int(((rp == 1) & (rg < 1)).sum()), "neither": int(((rp < 1) & (rg < 1)).sum())}}
        return out

    result: dict = {"orders": {}, "by_dataset": {}, "agreement": {}, "sums": {}, "strata": {}, "group_loss": {}, "kinds": {}, "row_cosines": None}
    for name, datasets in P.POPULATIONS.items():
        for role in ROLES:
            m = mask_of(datasets, role)
            if not m.any():
                continue
            key = f"{name} / {role}"
            result["orders"][key] = block(m)
            mols, rg = rr(m, glacier)
            _, rp = rr(m, pair)
            zg, zp, zt = standard(rows, glacier, m), standard(rows, pair, m), standard(rows, twin, m)
            result["agreement"][key] = {f"{a} ~ {b}": float(P.spearman_by_molecule(rows[m], orders[a][m], orders[b][m]).mean())
                                        for a, b in (("the pair model", "GLACIER's cosine"), ("the pair model", "the twin"), ("GLACIER's cosine", "the twin"))}
            sums = {}
            for k in KS_SUM:
                _, r = rr(m, zg + k * zp)
                sums[f"z(GLACIER) + {k} z(pair), against GLACIER's cosine"] = {"mrr25": float(r.mean()), **diff(r, rg, mols)}
            for k in KS_TWIN:
                _, r = rr(m, zp - k * zt)
                sums[f"z(pair) - {k} z(twin), against the pair model"] = {"mrr25": float(r.mean()), **diff(r, rp, mols)}
            result["sums"][key] = sums
            ann, isa = rows["annotated"].to_numpy(bool)[m], rows["is_answer"].to_numpy()[m]
            result["kinds"][key] = {n: {"the answer": float(z[m][isa].mean()), "annotated rivals": float(z[m][~isa & ann].mean()),
                                        "other rivals": float(z[m][~isa & ~ann].mean())}
                                    for n, z in (("GLACIER's cosine", zg), ("the pair model", zp), ("the twin", zt))}
            if role != "never seen":
                continue
            _, rt = rr(m, twin)
            answer_cosine = rows[m & rows["is_answer"].to_numpy()].groupby("molecule")["glacier_mh"].max().reindex(mols).fillna(0.0).to_numpy()
            features = {"the answer's GLACIER cosine": answer_cosine,
                        "candidates of the answer's formula": rows[m].groupby("molecule").size().reindex(mols).to_numpy(np.float64),
                        "precursor m/z": precursor.reindex(mols).to_numpy(np.float64),
                        "measured peaks (mean over the spectra)": n_peaks.reindex(mols).to_numpy(np.float64),
                        "[M+H]+ spectra": n_spectra.reindex(mols).to_numpy(np.float64)}
            strata = {}
            for f, v in features.items():
                edges = np.unique(np.quantile(v, [0, 0.25, 0.5, 0.75, 1.0]))
                if len(edges) == 1:
                    edges = np.array([edges[0], edges[0]])
                bins = []
                for lo, hi in zip(edges[:-1], edges[1:]):
                    k = (v >= lo) & ((v < hi) | (hi == edges[-1]))
                    if k.sum():
                        bins.append({"from": float(lo), "to": float(hi), "molecules": int(k.sum()), "GLACIER's cosine": float(rg[k].mean()),
                                     "the pair model": float(rp[k].mean()), "the twin": float(rt[k].mean())})
                strata[f] = bins
            result["strata"][name] = strata
    for d in sorted(rows.loc[rows["role"] == "never seen", "dataset"].unique()):
        result["by_dataset"][P.NAMES[d]] = block(mask_of((d,), "never seen"))
    # F: the loss on groups of 16 over the whole shortlist
    role_of = rows.groupby("molecule")["role"].first()
    dataset_of = rows.groupby("molecule")["dataset"].first()
    for model, s in scores.items():
        g = group_loss(s, rows)
        per = {}
        for name, datasets in P.POPULATIONS.items():
            for role in ROLES:
                k = (role_of.reindex(g["molecule"]).to_numpy() == role) & dataset_of.reindex(g["molecule"]).isin(datasets).to_numpy()
                if k.any():
                    per[f"{name} / {role}"] = {"spectra": int(k.sum()), "loss": float(g.loc[k, "loss"].mean()), "answer_first": float(g.loc[k, "answer_first"].mean())}
        result["group_loss"][model] = per
    # G: a cosine over the model's own rows
    if with_row_cosines:
        never = (rows["role"] == "never seen").to_numpy() & same
        cos = row_cosines(rows, never, table, processes)
        out = {"variants": [], "check": None}
        for v, variant in enumerate(ROW_COSINES):
            entry = {"name": variant[0], "populations": {}}
            for name, datasets in P.POPULATIONS.items():
                m = mask_of(datasets, "never seen")
                mols, rg = rr(m, glacier)
                _, rp = rr(m, pair)
                values = np.where(np.isnan(cos[v]), 0.0, cos[v])
                _, r = rr(m, values)
                entry["populations"][name] = {"mrr25": float(r.mean()), "against_glacier": diff(r, rg, mols), "pair_against_it": diff(rp, r, mols),
                                              "spearman_with_the_pair_model": float(P.spearman_by_molecule(rows[m], pair[m], values[m]).mean()),
                                              "spearman_with_glacier": float(P.spearman_by_molecule(rows[m], glacier[m], values[m]).mean())}
            out["variants"].append(entry)
        has = never & rows["glacier_mh"].notna().to_numpy()
        out["check"] = {"what": "the first variant against glacier_mh, over the never-seen candidates of the answer's formula",
                        "candidates": int(has.sum()), "mean_absolute_difference": float(np.abs(cos[0][has] - glacier[has]).mean()),
                        "pearson": float(np.corrcoef(cos[0][has], glacier[has])[0, 1])}
        result["row_cosines"] = out
    return result


# --------------------------------------------------------------------------------------------------------- the page

def pm(d: dict) -> str:
    return f"{d['difference']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]"


def page(record: dict) -> str:
    r = record["study"]
    L = ["# Why the pair model's pilot read worse than GLACIER's cosine: a study of its scores (22 November 2026)\n",
         "Written by [`scripts/pilot_diagnosis.py`](scripts/pilot_diagnosis.py) from [`pilot_diagnosis.json`](pilot_diagnosis.json); do not edit it by "
         "hand. **A study made after the result: nothing here was fixed before the run, and the pilot's readings and verdict are "
         "[pilot_readings.md](pilot_readings.md)'s.** [The post-mortem](pilot_post_mortem.md) says what the numbers mean. Development folds 0 to 4; "
         "the external check is not read. Everything is among the candidates of the answer's formula unless a part says otherwise. \"GLACIER's "
         "cosine\" is the stage's cosine over the [M+H]+ spectra that the model reads. MRR@25; differences paired by molecule; 95 % intervals from "
         "2,000 bootstrap draws of answers.\n",
         "## A. The three orders\n",
         "| molecules | n | a random order | GLACIER's cosine | the pair model | the twin | pair − GLACIER | pair − twin | answer first: GLACIER / pair / twin |",
         "|---|---:|---:|---:|---:|---:|---|---|---|"]
    for key, b in r["orders"].items():
        m, a = b["mrr25"], b["answer_first"]
        L.append(f"| {key} | {b['molecules']:,} | {m['a random order']:.3f} | {m[G]:.3f} | {m['the pair model']:.3f} | {m['the twin']:.3f} | "
                 f"{pm(b['pair_minus_glacier'])} | {pm(b['pair_minus_twin'])} | {100 * a[G]:.0f} % / {100 * a['the pair model']:.0f} % / {100 * a['the twin']:.0f} % |")
    L += ["", "How often the pair model places the answer better or worse than GLACIER's cosine does, and the first places the two share:\n",
          "| molecules | better | worse | the same | first by both | first by GLACIER's cosine only | first by the pair model only | first by neither |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, b in r["orders"].items():
        c, f = b["pair_against_glacier"], b["first_places"]
        L.append(f"| {key} | {c['better']:,} | {c['worse']:,} | {c['the same']:,} | {f['both']:,} | {f[G + ' only']:,} | {f['the pair model only']:,} | {f['neither']:,} |")
    L += ["", "## B. By dataset (never seen)\n", "| dataset | n | a random order | GLACIER's cosine | the pair model | the twin | pair − GLACIER |", "|---|---:|---:|---:|---:|---:|---|"]
    for key, b in r["by_dataset"].items():
        m = b["mrr25"]
        L.append(f"| {key} | {b['molecules']:,} | {m['a random order']:.3f} | {m[G]:.3f} | {m['the pair model']:.3f} | {m['the twin']:.3f} | {pm(b['pair_minus_glacier'])} |")
    L += ["", "## C. How far the orders agree\n", "The mean over molecules of the Spearman correlation between two orders.\n",
          "| molecules | the pair model ~ GLACIER's cosine | the pair model ~ the twin | GLACIER's cosine ~ the twin |", "|---|---:|---:|---:|"]
    for key, a in r["agreement"].items():
        L.append(f"| {key} | " + " | ".join(f"{v:.3f}" for v in a.values()) + " |")
    L += ["", "The mean standard score (within a molecule's candidates of the answer's formula) of the answer, of the annotated rivals and of the other rivals:\n",
          "| molecules | order | the answer | annotated rivals | other rivals |", "|---|---|---:|---:|---:|"]
    for key, k in r["kinds"].items():
        for n, v in k.items():
            L.append(f"| {key} | {n} | {v['the answer']:+.2f} | {v['annotated rivals']:+.2f} | {v['other rivals']:+.2f} |")
    L += ["", "## D. Sums\n", "z is the standard score within a molecule's candidates of the answer's formula. **No k was chosen before the result**; every k is given.\n",
          "| molecules | the order | MRR@25 | the difference |", "|---|---|---:|---|"]
    for key, s in r["sums"].items():
        for n, v in s.items():
            L.append(f"| {key} | {n} | {v['mrr25']:.3f} | {pm(v)} |")
    L += ["", "## E. Where the pair model loses (never seen)\n", "MRR@25 by GLACIER's cosine / by the pair model / by the twin, in each quarter of the molecules.\n"]
    for name, strata in r["strata"].items():
        L += [f"**{name}**\n", "| by | " + " | ".join(f"part {i + 1}" for i in range(4)) + " |", "|---|---|---|---|---|"]
        for f, bins in strata.items():
            cells = [f"{b['from']:.3g} to {b['to']:.3g} (n={b['molecules']}): {b[G]:.2f} / {b['the pair model']:.2f} / {b['the twin']:.2f}" for b in bins]
            L.append(f"| {f} | " + " | ".join(cells + [""] * (4 - len(cells))) + " |")
        L.append("")
    L += ["## F. The loss on groups of 16, as in training (the whole shortlist)\n",
          f"The answer and 15 rivals drawn evenly from the shortlisted rivals of each [M+H]+ spectrum ({DRAWS} draws, seed {SEED}): the mean softmax "
          "cross-entropy, and the share of groups with the answer first. A model that knows nothing gives 2.773 and 6 %.\n",
          "| model | molecules | spectra | loss | answer first |", "|---|---|---:|---:|---:|"]
    for model, per in r["group_loss"].items():
        for key, v in per.items():
            L.append(f"| {model} | {key} | {v['spectra']:,} | {v['loss']:.3f} | {100 * v['answer_first']:.0f} % |")
    curves = record.get("training_last_pass")
    if curves:
        L += ["", "The last pass of training, for comparison (with dropout and the drawn precursor errors): " +
              "; ".join(f"{n}: loss {v['loss']:.3f}, answer first {100 * v['answer_first']:.0f} %" for n, v in curves.items()) + "."]
    if r["row_cosines"]:
        c = r["row_cosines"]["check"]
        L += ["", "## G. A cosine over the model's own rows (never seen)\n",
              "The matched-peak cosine computed from the 100 measured and the 100 simulated rows that the model reads, pooled over a molecule's spectra as "
              f"GLACIER's term pools. The check: the first form against the stage's own cosine over {c['candidates']:,} candidates has a mean absolute "
              f"difference of {c['mean_absolute_difference']:.4f} and a correlation of {c['pearson']:.4f}.\n"]
        for name in P.POPULATIONS:
            L += [f"**{name}**\n", "| the cosine | MRR@25 | against the stage's cosine | the pair model against it | Spearman with the pair model | Spearman with the stage's cosine |",
                  "|---|---:|---|---|---:|---:|"]
            for v in r["row_cosines"]["variants"]:
                p = v["populations"][name]
                L.append(f"| {v['name']} | {p['mrr25']:.3f} | {pm(p['against_glacier'])} | {pm(p['pair_against_it'])} | {p['spearman_with_the_pair_model']:.3f} | {p['spearman_with_glacier']:.3f} |")
            L.append("")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=Path, default=BUILD / "scores" / "pair.parquet")
    ap.add_argument("--twin", type=Path, default=BUILD / "scores" / "twin.parquet")
    ap.add_argument("--pair-record", type=Path, default=BUILD / "runs" / "pair" / "record.json")
    ap.add_argument("--twin-record", type=Path, default=BUILD / "runs" / "twin" / "record.json")
    ap.add_argument("--table", type=Path, default=TABLE / "read")
    ap.add_argument("--capture", type=Path, default=P.CAPTURE)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--processes", type=int, default=16)
    ap.add_argument("--no-row-cosines", action="store_true", help="leave part G out (it takes most of the time)")
    args = ap.parse_args()
    t0 = time.time()
    rows = P.load_shortlists(args.table, args.capture)
    scores = {"the pair model": pd.read_parquet(args.pair), "the twin": pd.read_parquet(args.twin)}
    pair, _ = P.numbers_from_scores(rows, scores["the pair model"], args.table)
    twin, _ = P.numbers_from_scores(rows, scores["the twin"], args.table)
    record = {"what": "a study of the pair model pilot's scores, made after the result (pipeline/results/pair_model/pilot_post_mortem.md)",
              "written": time.strftime("%Y-%m-%d %H:%M"),
              "inputs": {"table": str(args.table), "capture": str(args.capture),
                         "pair": {"path": str(args.pair), "sha256": P.sha256(args.pair)}, "twin": {"path": str(args.twin), "sha256": P.sha256(args.twin)}},
              "settings": {"group": GROUP, "draws": DRAWS, "seed": SEED, "sums": {"glacier_plus_k_pair": KS_SUM, "pair_minus_k_twin": KS_TWIN},
                           "row_cosines": [c[0] for c in ROW_COSINES]},
              "study": study(rows, pair, twin, scores, args.table, args.processes, not args.no_row_cosines), "training_last_pass": {}}
    for name, rec in (("the pair model", args.pair_record), ("the twin", args.twin_record)):
        if rec and Path(rec).exists():
            last = json.loads(Path(rec).read_text())["passes"][-1]
            record["training_last_pass"][name] = {"pass": last["pass"], "loss": last["loss"], "answer_first": last["answer_first"]}
    record["seconds"] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pilot_diagnosis.json").write_text(json.dumps(record, indent=1) + "\n")
    (args.out / "pilot_diagnosis.md").write_text(page(record))
    print(page(record))


if __name__ == "__main__":
    main()
