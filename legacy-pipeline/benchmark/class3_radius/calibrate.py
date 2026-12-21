"""Experiment 2 (results/evaluation/class3-radius/exp2/PREREGISTRATION.md): the class-3 channel's MRR calibrated to two
independent reference novelty distributions by post-stratification on nn_lib, the implied board effect, the power of a
class-3 panel, and the would-be-3 group's novelty against the board's only class-3 evidence (tier C).

  1. observations   experiment 1's per (dev molecule, condition) readings (exp1/per_molecule.parquet) with that
                    condition's nn_lib (exp1/novelty_per_molecule.parquet), all seven conditions
  2. within bins    per (molecule, nn_lib bin) the mean reciprocal rank of its observations in the bin; per bin the mean
                    over its molecules (m_b, n_b molecules); a bin with fewer than MIN_BIN molecules is merged into the
                    next higher bin (into the next lower one for the top bin)
  3. reweighting    the calibrated MRR under a reference R: sum_b w_b(R) m_b, w_b the share of R's dev molecules in bin b
                    (novelty.py: R1 under spec "self", R2 under spec "r2:<CUTOFF>")
  4. intervals      2,000 bootstrap resamples (seed 0) drawing tier-1 molecules (each with all its observations) and R's
                    molecules independently; 95 % percentile intervals
  5. board          0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped, mean) + p3 d(class 3), the costs read from
                    results/rankers/class3/read_c3.json (not recomputed), d(class 3) the calibrated MRR
  6. power          the molecules a panel needs to resolve a class-3 difference DELTA at alpha 0.05 two-sided, power 0.8,
                    the per-molecule difference having the channel's calibrated distribution (sd from the bins' second
                    moments)

  .venv/bin/python -I benchmark/class3_radius/calibrate.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.class3_radius import BUILD, RESULTS, ROOT  # noqa: E402

EXP1, OUT = RESULTS / "exp1", RESULTS / "exp2"
MIN_BIN = 20
BOOT, SEED = 2000, 0
P3 = (0.1, 0.2, 0.3, 0.37)
P2B = (0.0, 0.1, 0.2, 0.3)
P1, P2A = 0.19, 0.28
DELTA = 0.03
Z_ALPHA, Z_BETA = 1.959964, 0.841621


def merged_bins(n_b: np.ndarray, min_n: int = MIN_BIN) -> np.ndarray:
    """A map from the five bins to merged groups: a bin with fewer than min_n molecules joins its upper neighbour (the
    top bin joins its lower one), repeated until every group holds min_n or one group is left."""
    groups = [[b] for b in range(len(n_b))]
    while len(groups) > 1:
        sizes = [sum(n_b[b] for b in g) for g in groups]
        small = [i for i, s in enumerate(sizes) if s < min_n]
        if not small:
            break
        i = small[0]
        j = i + 1 if i + 1 < len(groups) else i - 1
        a, b = sorted((i, j))
        groups[a] = groups[a] + groups[b]
        del groups[b]
    out = np.empty(len(n_b), np.int64)
    for gi, g in enumerate(groups):
        out[g] = gi
    return out


def observations(conditions=None) -> pd.DataFrame:
    """(molecule_id, condition, rr, nn_lib, bin) of experiment 1."""
    from benchmark.class3_radius.novelty import bin_of
    pm = pd.read_parquet(EXP1 / "per_molecule.parquet", columns=["molecule_id", "condition", "rr", "reached"])
    nv = pd.read_parquet(EXP1 / "novelty_per_molecule.parquet", columns=["qid", "condition", "nn_lib", "nn_poolA"]).rename(columns={"qid": "molecule_id"})
    d = pm.merge(nv, on=["molecule_id", "condition"], how="left")
    if conditions is not None:
        d = d[d["condition"].isin(conditions)]
    d["bin"] = bin_of(d["nn_lib"])
    d["bin_poolA"] = bin_of(d["nn_poolA"])
    return d[d["bin"] >= 0].reset_index(drop=True)


def cell_table(obs: pd.DataFrame, col: str = "bin") -> pd.DataFrame:
    """One row per (molecule, bin): the mean rr and mean rr^2 of its observations in that bin."""
    return obs.groupby(["molecule_id", col], sort=True).agg(rr=("rr", "mean"), rr2=("rr", lambda x: float(np.mean(np.square(x))))).reset_index().rename(columns={col: "bin"})


class Strata:
    """The within-bin means of a cell table and their bootstrap, with a fixed bin merge."""

    def __init__(self, cells: pd.DataFrame, ids: np.ndarray, merge: np.ndarray | None = None):
        self.ids = ids
        pos = {m: i for i, m in enumerate(ids)}
        self.mol = cells["molecule_id"].map(pos).to_numpy(np.int64)
        n_b = np.bincount(cells["bin"].to_numpy(np.int64), minlength=5)
        self.merge = merged_bins(n_b) if merge is None else merge
        self.g = self.merge[cells["bin"].to_numpy(np.int64)]
        self.k = int(self.merge.max()) + 1
        self.rr = cells["rr"].to_numpy(np.float64)
        self.rr2 = cells["rr2"].to_numpy(np.float64)
        self.n_b = n_b

    def means(self, counts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(m_g, second moment_g, molecules_g) with each molecule weighted by its draw count."""
        w = np.ones(len(self.rr)) if counts is None else counts[self.mol].astype(np.float64)
        n = np.bincount(self.g, weights=w, minlength=self.k)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.bincount(self.g, weights=w * self.rr, minlength=self.k) / n
            s = np.bincount(self.g, weights=w * self.rr2, minlength=self.k) / n
        return m, s, n


def weights_of(nn: np.ndarray, merge: np.ndarray, counts: np.ndarray | None = None) -> np.ndarray:
    from benchmark.class3_radius.novelty import bin_of
    b = bin_of(nn)
    ok = b >= 0
    g = merge[b[ok]]
    w = np.ones(ok.sum()) if counts is None else counts[ok].astype(np.float64)
    out = np.bincount(g, weights=w, minlength=int(merge.max()) + 1)
    return out / out.sum()


def calibrated(st: Strata, ref_nn: np.ndarray, boot: int = BOOT, seed: int = SEED) -> dict:
    """The calibrated MRR, its sd per molecule and their bootstrap intervals."""
    m, s, n = st.means()
    w = weights_of(ref_nn, st.merge)
    point = float(np.dot(w, m))
    sd = float(np.sqrt(max(np.dot(w, s) - point ** 2, 0.0)))
    rng = np.random.default_rng(seed)
    vals, sds = np.empty(boot), np.empty(boot)
    ok = np.isfinite(ref_nn)
    rv = ref_nn[ok]
    for i in range(boot):
        c1 = np.bincount(rng.integers(0, len(st.ids), len(st.ids)), minlength=len(st.ids))
        c2 = np.bincount(rng.integers(0, len(rv), len(rv)), minlength=len(rv))
        mb, sb, _ = st.means(c1)
        wb = weights_of(rv, st.merge, c2)
        vals[i] = np.dot(wb, mb) if np.all(np.isfinite(mb[wb > 0])) else np.nan
        sds[i] = np.sqrt(max(np.dot(wb, sb) - vals[i] ** 2, 0.0)) if np.isfinite(vals[i]) else np.nan
    return {"mrr": round(point, 4), "ci95": [round(float(x), 4) for x in np.nanpercentile(vals, [2.5, 97.5])],
            "sd_per_molecule": round(sd, 4), "sd_ci95": [round(float(x), 4) for x in np.nanpercentile(sds, [2.5, 97.5])],
            "weights": [round(float(x), 4) for x in w], "within_bin_mrr": [round(float(x), 4) for x in m], "within_bin_molecules": [int(x) for x in n],
            "boot": vals}


def board(d3: float, d3_boot: np.ndarray, costs: dict) -> dict:
    out = {}
    for p3 in P3:
        for p2b in P2B:
            fixed = P1 * costs["class1"] + P2A * costs["would-be A"] + p2b * costs["regrouped mean"]
            v = fixed + p3 * d3_boot
            out[f"p3={p3:g}, p2B={p2b:g}"] = {"board": round(fixed + p3 * d3, 4), "ci95_class3_only": [round(float(x), 4) for x in np.nanpercentile(v, [2.5, 97.5])]}
    return out


def power(sd: float, delta: float = DELTA) -> dict:
    n = ((Z_ALPHA + Z_BETA) * sd / delta) ** 2
    return {"sd_per_molecule": round(sd, 4), "delta": delta, "molecules_for_power_0.8": int(np.ceil(n)),
            "molecules_for_ci_halfwidth_delta_over_2": int(np.ceil((Z_ALPHA * sd / (delta / 2)) ** 2)),
            "detectable_at": {str(k): round(float((Z_ALPHA + Z_BETA) * sd / np.sqrt(k)), 4) for k in (100, 148, 400, 1010, 2146)}}


def assumption_tests(obs: pd.DataFrame, st_merge: np.ndarray, ids: np.ndarray) -> dict:
    """Within merged bins: the MRR of tier-1 groups, and of natural (exact) against radius-induced observations, with
    bootstrap intervals of the differences."""
    from rankers.realistic import group_masks
    gm = group_masks(ids)
    grp = pd.Series(np.select([gm["would-be A"], gm["would-be B"], gm["would-be 3"]], ["A", "B", "3"], "?"), index=ids)
    o = obs.assign(g=st_merge[obs["bin"].to_numpy(np.int64)], group=obs["molecule_id"].map(grp), natural=obs["condition"] == "exact")
    rng = np.random.default_rng(SEED)
    out = {}
    for g, sub in o.groupby("g"):
        cell = {}
        for name, mask_a, mask_b in (("A minus 3", sub["group"] == "A", sub["group"] == "3"), ("A minus B", sub["group"] == "A", sub["group"] == "B"),
                                     ("natural minus induced", sub["natural"], ~sub["natural"])):
            a = sub[mask_a].groupby("molecule_id")["rr"].mean()
            b = sub[mask_b].groupby("molecule_id")["rr"].mean()
            if len(a) < 5 or len(b) < 5:
                cell[name] = {"n": [int(len(a)), int(len(b))], "difference": None}
                continue
            av, bv = a.to_numpy(), b.to_numpy()
            diffs = [av[rng.integers(0, len(av), len(av))].mean() - bv[rng.integers(0, len(bv), len(bv))].mean() for _ in range(BOOT)]
            cell[name] = {"n": [int(len(a)), int(len(b))], "mrr": [round(float(av.mean()), 4), round(float(bv.mean()), 4)],
                          "difference": round(float(av.mean() - bv.mean()), 4), "ci95": [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])]}
        out[str(g)] = cell
    return out


def multiplex_check(processes: int, log) -> dict:
    """The would-be-3 dev molecules' novelty under the standard condition and against the multiplex structures (tier C's
    source): whether the answer's own structure is a multiplex structure, and the nearest other multiplex structure."""
    from benchmark.class3_radius.core import fp64, popcount64, tanimoto_one
    from benchmark.class3_radius.novelty import distribution
    from benchmark.class3_radius.panels import multiplex_structures
    from benchmark.class3_radius.structures import answers_t1
    from rankers.realistic import group_masks
    mx = multiplex_structures(processes, log)
    mx = mx[mx["fp"].notna()].reset_index(drop=True)
    F = fp64(np.frombuffer(b"".join(mx["fp"]), np.uint8).reshape(len(mx), 256))
    pop = popcount64(F)
    mkey, mik = mx["metric_key"].to_numpy(object), mx["ik14"].to_numpy(object)
    a = answers_t1()
    gm = group_masks(a["molecule_id"].to_numpy())
    nv = pd.read_parquet(EXP1 / "novelty_per_molecule.parquet")
    nv = nv[nv["condition"] == "exact"].set_index("qid")
    out = {}
    for g in ("would-be 3", "would-be A", "would-be B"):
        sub = a[gm[g]]
        own, nn_other = [], []
        for k, f in zip(sub["molecule_key"], sub["fp"]):
            same = (mkey == k) | (mik == k)
            own.append(bool(same.any()))
            if f is None:
                nn_other.append(np.nan)
                continue
            t = tanimoto_one(fp64(f[None, :])[0], F, pop)
            t[same] = -1
            nn_other.append(float(t.max()))
        nn_other = np.array(nn_other)
        out[g] = {"n": int(len(sub)), "nn_lib": distribution(nv.loc[sub["molecule_id"], "nn_lib"]),
                  "nn_poolA": distribution(nv.loc[sub["molecule_id"], "nn_poolA"]),
                  "own_structure_among_multiplex": int(sum(own)), "nn_multiplex_other": distribution(nn_other),
                  "nn_multiplex_other_ge": {str(t): int((nn_other >= t).sum()) for t in (0.5, 0.7, 0.8, 0.9)}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    args = ap.parse_args()
    from benchmark.class3_radius.core import CONDITIONS, Condition
    from benchmark.class3_radius.novelty import BIN_NAMES, diagnostics, distribution
    from benchmark.class3_radius.panels import CUTOFF, PANELS
    from benchmark.class3_radius.structures import Library as Structs
    from rankers.common import git_commit, log
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rec = json.loads((ROOT / "results" / "rankers" / "class3" / "read_c3.json").read_text())["readings"]
    costs = {"class1": rec["class 1, refs >= 1"]["paired"]["difference"], "would-be A": rec["class 2, would-be A"]["paired"]["difference"],
             "regrouped mean": 0.5 * (rec["regrouped would-be B, kept"]["paired"]["difference"] + rec["regrouped would-be B, resampled"]["paired"]["difference"])}
    # the reference panels' dev parts and their novelty
    structs = Structs()
    refs = {}
    for name, spec in (("R1", "self"), ("R2", f"r2:{CUTOFF}")):
        p = pd.read_csv(PANELS / f"{name}.csv", dtype={"molecule_key": str})
        p = p[p["split"] == "dev"].reset_index(drop=True)
        fp = [structs.fp[structs.row[k]].view(np.uint8) if k in structs.row else None for k in p["molecule_key"]]
        q = pd.DataFrame({"qid": p["molecule_key"], "key": p["molecule_key"], "fp": fp,
                          "scaffold": [structs.scaffold[structs.row[k]] if k in structs.row else None for k in p["molecule_key"]]})
        path = BUILD / f"novelty_{name}.parquet"
        if not path.exists():
            diagnostics(q, spec, [Condition("exact")], args.processes, log).to_parquet(path, index=False)
        nv = pd.read_parquet(path).set_index("qid").reindex(p["molecule_key"])
        nv["exposure"] = p["exposure"].to_numpy()
        refs[name] = nv
    doc = {"git_commit": git_commit(), "bins": list(BIN_NAMES), "min_bin_molecules": MIN_BIN, "bootstrap": {"resamples": BOOT, "seed": SEED},
           "costs_from_read_c3": costs, "references": {}, "calibration": {}, "board": {}, "power": {}}
    for name, nv in refs.items():
        doc["references"][name] = {"n": int(len(nv)), "nn_lib": distribution(nv["nn_lib"]), "nn_poolA": distribution(nv["nn_poolA"]),
                                   "scaffold_seen": nv["scaffold_seen"].value_counts().to_dict(), "exposure": nv["exposure"].value_counts().to_dict()}
    # the observations and the strata
    obs = observations()
    ids = np.array(sorted(obs["molecule_id"].unique()))
    cells = cell_table(obs)
    st = Strata(cells, ids)
    doc["strata"] = {"merge": st.merge.tolist(), "molecules_per_bin": st.n_b.tolist(), "observations": int(len(obs)), "cells": int(len(cells))}
    exact_all = float(obs.loc[obs["condition"] == "exact", "rr"].mean())
    doc["uncalibrated_exact"] = round(exact_all, 4)
    variants = {"headline": st}
    nat = cell_table(observations(["exact"]))
    variants["exact observations only"] = Strata(nat, np.array(sorted(nat["molecule_id"].unique())))
    pc = cell_table(obs, "bin_poolA")
    variants["stratified by nn_poolA"] = Strata(pc, ids)
    from rankers.realistic import group_masks
    gm = group_masks(ids)
    for g in ("would-be A", "would-be 3"):
        keep = set(ids[gm[g]])
        sub = cells[cells["molecule_id"].isin(keep)]
        variants[f"{g} only"] = Strata(sub, np.array(sorted(keep)), st.merge)
    for name, nv in refs.items():
        doc["calibration"][name] = {}
        for vname, s in variants.items():
            ref_nn = nv["nn_poolA"].to_numpy(np.float64) if vname == "stratified by nn_poolA" else nv["nn_lib"].to_numpy(np.float64)
            c = calibrated(s, ref_nn)
            b = c.pop("boot")
            doc["calibration"][name][vname] = c
            if vname == "headline":
                doc["board"][name] = board(c["mrr"], b, costs)
                doc["power"][name] = power(c["sd_per_molecule"])
    ex = obs[obs["condition"] == "exact"]
    doc["power"]["exact (uncalibrated)"] = power(float(ex["rr"].std(ddof=0)))
    doc["board"]["exact (uncalibrated)"] = board(exact_all, np.array([exact_all]), costs)
    doc["assumption"] = assumption_tests(obs, st.merge, ids)
    doc["consistency"] = multiplex_check(args.processes, log)
    doc["seconds"] = round(time.time() - t0, 1)
    out = OUT / "calibration.json"
    if out.exists():
        raise SystemExit(f"completed evidence already exists: {out}")
    out.write_text(json.dumps(doc, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    for name, nv in refs.items():
        nv.reset_index().rename(columns={"qid": "molecule_key"}).to_parquet(OUT / f"novelty_{name}_dev.parquet", index=False)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()
