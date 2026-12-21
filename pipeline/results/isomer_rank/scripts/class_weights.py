"""Spectral weights that differ by the candidate's class (18 November 2026, branch exp-class-weights, from
exp-annotated-refit).

Step C of annotated_refit.md (the vendor set refitted on the plain development view: lambda 0.094, b 10.58, c 4.35)
helps annotated answers and hurts PubChem-only ones; the vendor set (b 30.4, c 17.8) the other way round. Every fit so
far used one b and one c for every candidate. Here a PubChem-only candidate's ranker cosine and GLACIER cosine take their
own weights b_P and c_P, and every PubChem-only candidate gets a class margin m added to its prior, before the shortlist:

  annotated candidate:    prior + a * formula + b_A * cos + [shortlisted] (c_A * glacier + f * frag + l * loss + an * ana)
  PubChem-only candidate: prior + a * formula + b_P * cos + m + [shortlisted] (c_P * glacier + f * frag + l * loss + an * ana)

b_A, c_A and every other weight are step C's (the fold's own out-of-fold fit). The stage keeps both cosines raw (score.py:
spectral = b * cosine; combiner.py: simulated = c * GLACIER's cosine, 0 beyond the shortlist), not centred, so a class
weight above the other class's lifts every candidate of its class by (b_P - b_A) * cos: the class margin m is the free
number that keeps the two classes on one scale. It is fitted with b_P and c_P and reported. A margin added to every
PubChem-only candidate's prior is the same as another PubChem-only share q' (log(q'/(1-q')) = log(q/(1-q)) + m). For the
grid, m is written m = m0 - (b_P - b_A) * MU_COS - (c_P - c_A) * MU_GLACIER, MU_* the mean cosines of step C's shortlisted
rows on the development datasets (fixed numbers, recorded), so that m0 = 0 leaves a candidate of average cosines where it
was.

The fit: b_P, c_P, m0 chosen on a grid by the objective 0.65 x board-like MRR@25 of the plain view + 0.35 x the
pseudo-PubChem-only view (each never-seen development answer re-classed PubChem-only, flags off, literature zero, the
shortlist drawn again), out of fold: for each fold k, the grid point that maximises the objective over the molecules of
the other four folds (every molecule read with step C's weights fitted without fold k), read on fold k; the five
readings pooled (1,029 molecules).

The terms of the shortlisted rows: step C's own stage run on the development datasets (exp-annotated-refit's capture);
a row outside it takes the vendor set's capture's terms (round 2's e11) when that capture shortlisted it, otherwise none
(the harness's limit, counted).

  check        the reproductions (the vendor set and step C, plain and pseudo views; their external rows)
  grid         the grid, out of fold, the rule (build/class_weights/grid.json)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analogue_variants_read as AVR  # noqa: E402
import annotated_refit as AR  # noqa: E402
import combined as C  # noqa: E402

BASE_OUT = Path("/home/dean/mass-spec-exp-annotated-refit/build/annotated_refit")  # read only: step C's record and its capture
BASE_RUNS = Path("/home/dean/mass-spec-exp-annotated-refit/build/evaluation_runs/branches/exp-annotated-refit")  # read only
OUT = ROOT / "build" / "class_weights"
CNAME = AR.new_name("vendor", "C")
FOLDS = AR.FOLDS
MIX = (0.65, 0.35)
RULE = ("Written 18 November 2026 at 13:30 CET, before any grid reading. The class weights b_P, c_P and the class margin m0 are chosen out of "
        "fold (four of folds 0 to 4 choose by 0.65 x plain-view board-like MRR@25 + 0.35 x pseudo-PubChem-only-view MRR@25, the fifth is read; "
        "pooled over the 1,029 development molecules), every other weight at step C's fit without the read fold. A set is written only if, "
        "paired by molecule against step C read the same way, (i) the plain view's board-like difference has a 95 % bootstrap interval "
        "(2,000 resamples, seed 0) that includes zero or lies above it, and (ii) the pseudo view's difference has an interval wholly above "
        "zero. Otherwise nothing is written and the external check is not read.")

# The second question (the manager's follow-up, 18 November 2026, 14:00 CET), written before its reading: the mix 0.80/0.20 was chosen
# from the frontier table of class_weights.md (out of fold against step C) because there it matches the vendor set's pseudo-view level
# (+0.042 against step C for both): weaker evidence than a rule written before the grid.
MIX2 = (0.80, 0.20)
RULE2 = ("Written 18 November 2026 at 14:01 CET, after the first rule's reading and the frontier against step C, before any reading of this mix "
         "against the vendor set. The mix 0.80 plain / 0.20 pseudo is fixed, chosen from the frontier table because it matches the vendor set's "
         "pseudo-view level against step C. Out of fold on the 1,029 development molecules (the same grid and folds as the first rule), board-like, "
         "paired by molecule against the vendor set as written, 95 % bootstrap intervals (2,000 resamples, seed 0): the set is written only if (i) "
         "the plain view beats the vendor set with an interval wholly above zero and (ii) the pseudo-PubChem-only view is not worse than the vendor "
         "set (its interval includes zero or lies above it). The set's class weights are then chosen at this mix on every development fold, with "
         "step C's every-fold weights, and written as step C's set with the class weights (`-class-weights`).")
SUCCESS2 = ("Written before the external reading. Success on CASMI 2022 transfer, each judged by the set's paired difference against the vendor "
            "set with its 95 % interval: the key row (never seen, no reference spectrum left, annotated answer; 172) above the vendor set's "
            "(interval wholly above zero), and the PubChem-only answers of the same stratum (201) not below the vendor set's (interval includes "
            "zero or lies above it).")
# The third question (the manager's last follow-up, 18 November 2026, 15:07 CET), written before its external reading: the first
# rule's own mix, 0.65 / 0.35 (chosen before any grid was seen), judged against the vendor set instead of step C.
RULE3 = ("Written 18 November 2026 at 15:08 CET, after the board read the vendor set (0.420) and before any external reading of this mix. The mix "
         "is 0.65 plain / 0.35 pseudo, the first rule's objective, chosen before any grid was seen. Development condition (already measured "
         "out of fold in grid.json, restated here): the plain view not worse than the vendor set (its paired interval includes zero or lies "
         "above it) and the pseudo-PubChem-only view better than the vendor set with an interval wholly above zero. If it holds, the class "
         "weights are chosen at this mix on every development fold with step C's every-fold weights and written as step C's set with them "
         "(`-class-weights-p35`).")
SUCCESS3 = ("Written before the external reading. Success, each judged by the set's paired difference against the vendor set with its 95 % "
            "interval: on CASMI 2022 transfer the PubChem-only answers of the never-seen, no-reference stratum (201) above the vendor set's "
            "(interval wholly above zero), and the key row (172) and CASMI 2017's whole dataset (164) not below the vendor set's (each interval "
            "includes zero or lies above it).")
G = {}  # the worker's globals (fork)


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


class Setup:
    def __init__(self, processes: int, terms: str = "union", D=None, which: str = "folds", capture: Path | None = None):
        AR.OUT = OUT
        OUT.mkdir(parents=True, exist_ok=True)
        self.D = AR.Dev("vendor", processes) if D is None else D
        self.rec = json.loads((BASE_OUT / "dev_vendor.json").read_text())
        self.wf = {k: self.D.weights_of("C", self.rec["fits"]["C"]["by_fold"][k]) for k in FOLDS}
        self.wall = self.D.weights_of("C", self.rec["fits"]["C"]["all_folds"])
        self.wk = self.wf if which == "folds" else {"all": self.wall}  # step C's weights by fold (out of fold), or fitted on every fold
        self.terms = terms
        capture = BASE_OUT / "captures" / f"S_{CNAME}" if capture is None else capture
        # each dataset's term arrays over its full table
        self.arr = {}
        mu_c, mu_g = [], []
        for ds, f in self.D.fulls.items():
            r = pd.read_parquet(capture / ds / "rows.parquet")
            r = r[r.shortlisted & r.molecule_id.isin(set(self.D.mols[ds]))]
            x = pd.DataFrame({"row": r.row.to_numpy(), "g": np.nan_to_num(r.raw_glacier.to_numpy()), "frag": r.raw_frag.to_numpy(),
                              "loss": r.raw_loss.to_numpy(), "ana": r.raw_ana.to_numpy(), "src": "C"})
            if terms == "union":
                v = self.D.sh[self.D.sh.dataset == ds]
                v = v[~v.row.isin(set(x.row))]
                x = pd.concat([x, pd.DataFrame({"row": v.row.to_numpy(), "g": v.glacier.to_numpy(), "frag": v.raw_frag.to_numpy(),
                                                "loss": v.raw_loss.to_numpy(), "ana": v.ana_v.to_numpy(), "src": "vendor"})], ignore_index=True)
            pos = pd.Series(np.arange(len(f.row)), index=f.row)
            i = pos.reindex(x.row.to_numpy()).to_numpy()
            if np.isnan(i).any():
                raise ValueError(f"{ds}: captured rows outside the full table")
            i = i.astype(np.int64)
            a = {k: np.zeros(len(f.row)) for k in ("g", "frag", "loss", "ana")}
            for k in a:
                a[k][i] = np.nan_to_num(x[k].to_numpy(np.float64))
            a["captured"] = np.zeros(len(f.row), bool)
            a["captured"][i] = True
            a["from_vendor"] = int((x.src == "vendor").sum())
            self.arr[ds] = a
            ci = i[(x.src == "C").to_numpy()]
            mu_c.append(f.cos["mean3"][ci])
            mu_g.append(a["g"][ci])
        self.mu_cos = round(float(np.concatenate(mu_c).mean()), 3)
        self.mu_g = round(float(np.concatenate(mu_g).mean()), 3)
        log(f"terms: {terms}; rows from the vendor capture " + ", ".join(f"{ds} {a['from_vendor']:,}" for ds, a in self.arr.items())
            + f"; MU_COS {self.mu_cos}, MU_GLACIER {self.mu_g}")
        # the molecules in one order
        self.index = pd.MultiIndex.from_tuples([(ds, m) for ds in C.DEV for m in self.D.mols[ds]], names=["dataset", "molecule_id"])
        fold = []
        for ds in C.DEV:
            fold.append(self.D.data[C.DEV.index(ds)].info.fold.astype(str).reindex(self.D.mols[ds]).to_numpy())
        self.fold = np.concatenate(fold)
        # per fold and view, what does not depend on the class weights
        self.base = {}
        from pipeline.isomer_rank import annotation_kind, score as S, structure_prior
        for k in self.wk:
            w = self.wk[k]
            for ds, f in self.D.fulls.items():
                a = self.arr[ds]
                for view in ("real", "pseudo"):
                    pseudo = view == "pseudo"
                    ann = f.ann & ~f.answer if pseudo else f.ann
                    pmid = np.where(f.answer, 0, f.pmid) if pseudo else f.pmid
                    patent = np.where(f.answer, 0, f.patent) if pseudo else f.patent
                    spread = f.npspread if not pseudo else structure_prior.share_spread(f.mol, ann, f.np, *self.D.nps)
                    p1 = S.prior(ann, f.mol, pmid, patent, w["lambda"], f.q, f.n_mol, spread=spread)
                    fs = annotation_kind.spread(ann, f.flag, w["npflag"]) * np.where(ann & f.obt, np.exp(w["npobt"]), 1.0)
                    p2 = S.prior(ann, f.mol, pmid, patent, w["lambda"], f.q, f.n_mol, spread=spread * fs)
                    s1 = p1 + f.formula + w["b"] * f.cos["mean3"]
                    T = w["c"] * a["g"] + w["f"] * a["frag"] + w["l"] * a["loss"] + w["an"] * a["ana"]
                    self.base[(k, ds, view)] = (s1, p2 - p1, T, ~ann)

    def read(self, k: str, bP: float, cP: float, m: float) -> np.ndarray:
        """(molecules, 3): rr_twins, rr_noref, rr_pseudo of every development molecule, step C's weights of fold k, the
        PubChem-only class's b_P, c_P and margin m."""
        w = self.wk[k]
        out = []
        for ds, f in self.D.fulls.items():
            a = self.arr[ds]
            res = {}
            for view in ("real", "pseudo"):
                s1, d21, T, pub = self.base[(k, ds, view)]
                s1 = s1 + np.where(pub, (bP - w["b"]) * f.cos["mean3"] + m, 0.0)
                perm = np.lexsort((f.row, f.formula_rank, -s1, f.mol))
                pm = f.mol[perm]
                pos = np.arange(len(perm)) - np.searchsorted(pm, pm)
                short = np.zeros(len(s1), bool)
                short[perm[pos < 100]] = True
                t = np.where(short & a["captured"], T + np.where(pub, (cP - w["c"]) * a["g"], 0.0), 0.0)
                score = s1 + d21 + t
                conds = (("rr_twins", f.promoted_order), ("rr_noref", f.promoted_noref)) if view == "real" else (("rr_pseudo", f.promoted_order),)
                for col, prom in conds:
                    perm = np.lexsort((f.row, f.formula_rank, -score, prom, f.mol))
                    pm = f.mol[perm]
                    place_of = np.empty(len(perm), np.int64)
                    place_of[perm] = np.arange(len(perm)) - np.searchsorted(pm, pm) + 1
                    place = np.full(f.n_mol, np.inf)
                    np.minimum.at(place, f.mol[f.answer], place_of[f.answer])
                    ok = (place <= C.CUT) & f.reach
                    res[col] = pd.Series(np.where(ok, 1.0 / place, 0.0), index=f.mol_ids)
            df = pd.DataFrame(res).reindex(self.D.mols[ds]).fillna(0.0)
            out.append(df[["rr_twins", "rr_noref", "rr_pseudo"]].to_numpy())
        return np.concatenate(out)

    def margin(self, k: str, bP: float, cP: float, m0: float) -> float:
        w = self.wk[k]
        return m0 - (bP - w["b"]) * self.mu_cos - (cP - w["c"]) * self.mu_g


def _task(t):
    S = G["S"]
    k, bP, cP, m0 = t
    bP = S.wk[k]["b"] if bP == "A" else bP
    cP = S.wk[k]["c"] if cP == "A" else cP
    return t, S.read(k, bP, cP, S.margin(k, bP, cP, m0))


def as_frame(S: Setup, x: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(x, index=S.index, columns=["rr_twins", "rr_noref", "rr_pseudo"]).reset_index()


def paired(x: pd.DataFrame, y: pd.DataFrame, col: str, sel=None) -> dict:
    return AR.paired(x, y, col, sel)


def check(a) -> None:
    """The reproductions: the vendor set as written and step C (its own capture's terms), plain and pseudo views,
    against exp-annotated-refit's recorded per-molecule readings; step C read by this reader with b_P = b_A, c_P = c_A,
    m = 0 against the same; the external rows of the vendor set and step C from exp-annotated-refit's tree."""
    out = {}
    D = None
    for terms in ("C", "union"):
        S = Setup(a.processes, terms, D)
        D = S.D
        x = np.stack([S.read(k, S.wf[k]["b"], S.wf[k]["c"], 0.0) for k in FOLDS])  # (fold, molecules, 3)
        oof = x[[FOLDS.index(f) for f in S.fold], np.arange(len(S.fold))]
        mine = as_frame(S, oof)
        rec = pd.read_parquet(BASE_OUT / "dev_vendor_C_exact_per_molecule.parquet").set_index(["dataset", "molecule_id"]).reindex(S.index)
        eq = {c: int((np.abs(mine.set_index(["dataset", "molecule_id"])[c].to_numpy() - rec[c].to_numpy()) < 1e-12).sum()) for c in ("rr_twins", "rr_noref", "rr_pseudo")}
        out[f"step C, this reader, terms {terms}, equal to the recorded C exact"] = {"molecules": len(S.index), **eq,
                                                                                   "mrr": {c: round(float(mine[c].mean()), 4) for c in ("rr_twins", "rr_noref", "rr_pseudo")},
                                                                                   "recorded_mrr": {c: round(float(rec[c].mean()), 4) for c in ("rr_twins", "rr_noref", "rr_pseudo")}}
        log(f"terms {terms}: {out[f'step C, this reader, terms {terms}, equal to the recorded C exact']}")
        mine.to_parquet(OUT / f"stepC_{terms}_per_molecule.parquet", index=False)
    # the vendor set as written, by annotated_refit's reader (the vendor capture's terms)
    w0 = S.D.weights_of("written", None)
    v = S.D.read({k: w0 for k in FOLDS})
    recv = pd.read_parquet(BASE_OUT / "dev_vendor_per_molecule.parquet")
    recv = recv[recv.config == "written"].set_index(["dataset", "molecule_id"]).reindex(S.index)
    vv = v.set_index(["dataset", "molecule_id"]).reindex(S.index)
    out["vendor set as written, equal to the recorded"] = {c: int((np.abs(vv[c].to_numpy() - recv[c].to_numpy()) < 1e-12).sum()) for c in ("rr_twins", "rr_noref", "rr_pseudo")}
    out["vendor set as written, mrr"] = {c: round(float(vv[c].mean()), 4) for c in ("rr_twins", "rr_noref", "rr_pseudo")}
    log(f"vendor set: {out['vendor set as written, equal to the recorded']} {out['vendor set as written, mrr']}")
    v[["dataset", "molecule_id", "rr_twins", "rr_noref", "rr_pseudo"]].to_parquet(OUT / "vendor_per_molecule.parquet", index=False)
    # the recorded development differences (annotated_refit.md): C vs the set as written, board-like, no reference, pseudo
    c_exact = pd.read_parquet(OUT / "stepC_C_per_molecule.parquet")
    out["C exact vs the vendor set (recorded: +0.0303, +0.0520, -0.042)"] = {c: paired(c_exact, v, c) for c in ("rr_twins", "rr_noref", "rr_pseudo")}
    log(f"C exact vs vendor: {out['C exact vs the vendor set (recorded: +0.0303, +0.0520, -0.042)']}")
    # the external rows, recomputed from exp-annotated-refit's tree (pipeline_readings.py --treatment-set)
    from pipeline import paths as P
    old = P.runs_dir
    P.runs_dir = lambda *a_, **k_: BASE_RUNS
    AR.OUT = OUT
    try:
        AR.external(argparse.Namespace(set=CNAME))
    finally:
        P.runs_dir = old
    mine = json.loads((OUT / f"external_{CNAME}.json").read_text())
    recd = json.loads((BASE_OUT / f"external_{CNAME}.json").read_text())
    out["external rows equal to the recorded"] = mine["datasets"] == recd["datasets"]
    log(f"external rows equal to the recorded: {out['external rows equal to the recorded']}")
    (OUT / "check.json").write_text(json.dumps(out, indent=1) + "\n")


B_GRID = ("A", 15.0, 20.0, 25.0, 30.4)
C_GRID = ("A", 8.0, 12.0, 17.77)
M_GRID = (-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


def oof_choose(S: Setup | None, res: dict, mix: tuple, points: list, fold: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """For each fold k, the grid point that maximises mix[0] x plain + mix[1] x pseudo (board-like) over the other folds'
    molecules (read with fold k's weights); fold k read at it."""
    fold = S.fold if fold is None else fold
    pooled = np.zeros((len(fold), 3))
    chosen = {}
    for k in FOLDS:
        tr = fold != k
        best, bv = None, -np.inf
        for p in points:
            x = res[(k, *p)]
            v = mix[0] * x[tr, 0].mean() + mix[1] * x[tr, 2].mean()
            if v > bv + 1e-12:
                best, bv = p, v
        chosen[k] = {"b_P": best[0], "c_P": best[1], "m0": best[2], "objective_on_four_folds": round(float(bv), 5)}
        pooled[fold == k] = res[(k, *best)][fold == k]
    return pooled, chosen


def grid(a) -> None:
    S = Setup(a.processes, "union")
    G["S"] = S
    points = [(b, c, m) for b in B_GRID for c in C_GRID for m in M_GRID]
    tasks = [(k, *p) for k in FOLDS for p in points]
    log(f"{len(tasks)} readings ({len(points)} grid points x 5 folds) on {a.workers} workers")
    import multiprocessing as mp
    res = {}
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, (t, x) in enumerate(pool.imap_unordered(_task, tasks, chunksize=2)):
            res[t] = x
            if (i + 1) % 50 == 0:
                log(f"  {i + 1} of {len(tasks)} ({time.time() - t0:.0f} s)")
    np.savez_compressed(OUT / "grid_readings.npz", keys=np.array([json.dumps(t) for t in res]), values=np.stack(list(res.values())))
    sc = np.zeros((len(S.fold), 3))
    for k in FOLDS:
        sc[S.fold == k] = res[(k, "A", "A", 0.0)][S.fold == k]
    step_c = as_frame(S, sc)
    vendor = pd.read_parquet(OUT / "vendor_per_molecule.parquet").set_index(["dataset", "molecule_id"]).reindex(S.index).reset_index()
    rec = {"rule": RULE, "mu_cos": S.mu_cos, "mu_glacier": S.mu_g, "grid": {"b_P": B_GRID, "c_P": C_GRID, "m0": M_GRID},
           "margin": "m = m0 - (b_P - b_A) * mu_cos - (c_P - c_A) * mu_glacier ('A': the fold's step-C value)", "mixes": {}}
    for mix in ((1.0, 0.0), MIX, (0.5, 0.5), (0.35, 0.65), (0.0, 1.0)):
        pooled, chosen = oof_choose(S, res, mix, points)
        x = as_frame(S, pooled)
        r = {"chosen_by_fold": chosen}
        for col in ("rr_twins", "rr_noref", "rr_pseudo"):
            r[f"{col} vs step C"] = paired(x, step_c, col)
            r[f"{col} vs vendor"] = paired(x, vendor, col)
            for scope, dss in AR.SCOPES.items():
                sel = x.set_index(["dataset", "molecule_id"]).index.get_level_values(0).isin(dss)
                r[f"{col} vs step C | {scope}"] = paired(x, step_c, col, sel)
        rec["mixes"][f"{mix[0]:.2f} plain + {mix[1]:.2f} pseudo"] = r
        log(f"mix {mix}: plain vs C {r['rr_twins vs step C']}; pseudo vs C {r['rr_pseudo vs step C']}; noref vs C {r['rr_noref vs step C']}; "
            f"chosen {[(v['b_P'], v['c_P'], v['m0']) for v in chosen.values()]}")
        if mix == MIX:
            x.to_parquet(OUT / "chosen_per_molecule.parquet", index=False)
    r = rec["mixes"][f"{MIX[0]:.2f} plain + {MIX[1]:.2f} pseudo"]
    met = r["rr_twins vs step C"]["hi"] >= 0 and r["rr_twins vs step C"]["lo"] <= 0 or r["rr_twins vs step C"]["lo"] > 0
    met = bool(met and r["rr_pseudo vs step C"]["lo"] > 0)
    rec["rule_met"] = met
    # the every-fold choice (for a set, if the rule is met): the grid point that maximises the objective over all molecules,
    # read with step C's every-fold weights would need another reading; recorded as the fold choices' mode here
    rec["step_C"] = {c: round(float(step_c[c].mean()), 4) for c in ("rr_twins", "rr_noref", "rr_pseudo")}
    rec["vendor"] = {c: round(float(vendor[c].mean()), 4) for c in ("rr_twins", "rr_noref", "rr_pseudo")}
    log(f"the rule is {'met' if met else 'not met'}")
    (OUT / "grid.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


NEW = CNAME + "-class-weights"  # the second rule's set (mix 0.80 / 0.20)
NEW_P35 = CNAME + "-class-weights-p35"  # the third rule's (mix 0.65 / 0.35)
CHOICES = {"p20": (MIX2, NEW, "every_fold_choice", "rule2"), "p35": (MIX, NEW_P35, "every_fold_choice_p35", "rule3")}  # mix, set, record keys
RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "class_weights.json"


def frontier(a) -> None:
    """The frontier, from the grid's saved readings (no new reading): the out-of-fold choice under other mixes of the two
    views (information, read after the rule's reading), a few fixed grid points read on every fold (in sample: chosen
    after seeing the grid), and the vendor set as written; each paired against step C, pooled and on the timsTOF
    standards. The record pipeline/results/isomer_rank/class_weights.json: grid.json and this."""
    rec = json.loads((OUT / "grid.json").read_text())
    z = np.load(OUT / "grid_readings.npz")
    res = {tuple(json.loads(k)): v for k, v in zip(z["keys"], z["values"])}
    pm = pd.read_parquet(OUT / "chosen_per_molecule.parquet")
    idx = pm.set_index(["dataset", "molecule_id"]).index
    f = pd.read_parquet(BASE_OUT / "dev_vendor_C_exact_per_molecule.parquet").set_index(["dataset", "molecule_id"]).reindex(idx).fold.astype(str).to_numpy()
    tims = pm.dataset.isin(AR.TIMSTOF).to_numpy()
    points = [(b, c, m) for b in B_GRID for c in C_GRID for m in M_GRID]

    def pooled(p):
        x = np.zeros((len(f), 3))
        for k in FOLDS:
            x[f == k] = res[(k, *p)][f == k]
        return x
    base = pooled(("A", "A", 0.0))
    vendor = pd.read_parquet(OUT / "vendor_per_molecule.parquet").set_index(["dataset", "molecule_id"]).reindex(idx)[["rr_twins", "rr_noref", "rr_pseudo"]].to_numpy()

    def row(lab, x, extra=None):
        r = {"reading": lab, **(extra or {})}
        for j, c in ((0, "plain"), (2, "pseudo"), (1, "no_reference")):
            for scope, sel in (("pooled", np.ones(len(f), bool)), ("timsTOF standards", tims)):
                d = x[sel, j] - base[sel, j]
                lo, hi = AVR.boot(d)
                r[f"{c} vs step C | {scope}"] = {"diff": round(float(d.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": int(sel.sum())}
        log(f"{lab:45s} plain {r['plain vs step C | pooled']} pseudo {r['pseudo vs step C | pooled']}")
        return r
    rows = []
    for mix0 in (1.0, 0.95, 0.9, 0.85, 0.8, 0.65, 0.5, 0.35, 0.0):
        x, ch = oof_choose(S=None, res=res, mix=(mix0, 1 - mix0), points=points, fold=f)
        rows.append(row(f"out of fold, {mix0:.2f} plain + {1 - mix0:.2f} pseudo", x, {"chosen_by_fold": ch}))
    for p in (("A", "A", -3.0), (15.0, 8.0, -1.0), (25.0, "A", -2.0), (20.0, "A", 0.0), (25.0, 8.0, -1.0)):
        rows.append(row(f"fixed grid point {p} (in sample)", pooled(p)))
    rows.append(row("the vendor set as written", vendor))
    rec["frontier"] = rows
    RECORD.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"wrote {RECORD}")


def external(a) -> None:
    """The external check, read once: CASMI 2022 transfer and CASMI 2017, board-like, paired by molecule; the default's
    and the vendor set's places from exp-combined's stage runs, step C's from exp-annotated-refit's, the new set's from
    this branch's (class_weights_external.sh); against the default, the vendor set and step C; SUCCESS2 judged."""
    from pipeline import paths as P
    name = CHOICES[a.which][1]
    res = {"set": name, "success_rule": SUCCESS2 if a.which == "p20" else SUCCESS3, "datasets": {}}
    for ds in C.EXTERNAL:
        d = C.molecules(ds)
        reach = d.reachable.to_numpy(bool)
        pl = {"default": AR.ext_places(AR.EXT_TREE, ds, AR.DEFAULT.replace("-", "_"), d.index),
              "vendor": AR.ext_places(AR.EXT_TREE, ds, C.treatment_label(AR.VENDOR), d.index),
              "step C": AR.ext_places(BASE_RUNS, ds, C.treatment_label(CNAME), d.index),
              "new": AR.ext_places(P.runs_dir(), ds, C.treatment_label(name), d.index)}
        pairs = [("vendor", "default"), ("step C", "default"), ("new", "default"), ("new", "vendor"), ("new", "step C")]
        if a.which != "p20":
            pl["0.80 set"] = AR.ext_places(P.runs_dir(), ds, C.treatment_label(NEW), d.index)
            pairs += [("0.80 set", "default"), ("new", "0.80 set")]
        mine = AR.ext_places(P.runs_dir(), ds, AR.DEFAULT.replace("-", "_"), d.index)
        res["datasets"][ds] = {"molecules": int(len(d)), "default_equal_in_both_trees": int((C.rr_of(mine) == C.rr_of(pl["default"])).sum()), "rows": []}
        log(f"[{ds}] the default's places, this tree against exp-combined's: {res['datasets'][ds]['default_equal_in_both_trees']} of {len(d)} equal")
        for lab, sel in C.rows_of(ds, d):
            sel = np.asarray(sel)
            row = {"row": lab, "n": int(sel.sum())}
            for x_, y_ in pairs:
                x = np.where(reach[sel], C.rr_of(pl[x_][sel]), 0.0)
                y = np.where(reach[sel], C.rr_of(pl[y_][sel]), 0.0)
                lo, hi = AVR.boot(x - y)
                row[f"{x_} vs {y_}"] = {"x": round(float(x.mean()), 4), "y": round(float(y.mean()), 4), "diff": round(float((x - y).mean()), 4),
                                        "lo": round(lo, 4), "hi": round(hi, 4), "up": int((x > y).sum()), "down": int((x < y).sum())}
            res["datasets"][ds]["rows"].append(row)
            log(f"[{ds}] {lab:60s} n {row['n']:4d} " + "; ".join(f"{k} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in row.items() if " vs " in k))
    rows = res["datasets"]["casmi2022_transfer"]["rows"]
    key, pco = rows[0]["new vs vendor"], rows[1]["new vs vendor"]
    if a.which == "p20":
        res["success"] = {"key row above the vendor set's": key["lo"] > 0, "PubChem-only row not below the vendor set's": pco["hi"] >= 0}
    else:
        c17 = res["datasets"]["casmi2017"]["rows"][0]["new vs vendor"]
        res["success"] = {"PubChem-only row above the vendor set's": pco["lo"] > 0, "key row not below the vendor set's": key["hi"] >= 0,
                          "CASMI 2017 not below the vendor set's": c17["hi"] >= 0}
    res["success"]["met"] = bool(all(res["success"].values()))
    kd = rows[0]["new vs default"]["diff"]
    res["forecast"] = {"low": round(0.409 + 0.26 * kd, 3), "high": round(0.409 + 0.57 * kd, 3),
                       "rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol; board 0.409)"}
    pd_, wd = rows[1]["new vs default"]["diff"], rows[3]["new vs default"]["diff"]
    res["manager_reading_of_four_board_scores"] = {"from_pubchem_only_row": round(0.409 + 0.18 * pd_, 3), "from_whole_dataset": round(0.409 + 0.25 * wd, 3),
                                                   "rule": "not the repository's rule: 0.409 + 0.18 x the PubChem-only row's gain and 0.409 + 0.25 x the "
                                                           "whole dataset's gain against the default (the manager's reading of four board scores)"}
    log(f"success {res['success']}; forecast {res['forecast']}")
    log(f"manager's reading {res['manager_reading_of_four_board_scores']}")
    (OUT / ("external.json" if a.which == "p20" else f"external_{a.which}.json")).write_text(json.dumps(res, indent=1) + "\n")


GUARD2 = BASE_OUT / "guard2"  # read only: the second guard sample's subset and the three checkpoints' cosine caches


def guard2_run(a) -> None:
    """The second guard sample (150 more never-seen PubChem-only answers of GNPS timsTOF stress, seed 1; exp-annotated-refit's
    subset and cosine caches, read only): the new set through the stage end to end, into this checkout."""
    from pipeline.isomer_rank import REFERENCE_DIR, stage
    ds = "gnps_timstof_stress"
    name = CHOICES[a.which][1]
    out = OUT / "guard2" / name
    stores = [d for d in C.STORES + [Path("/home/dean/mass-spec-exp-combined/build/glacier/cache/MH_35eV"),
                                     Path("/home/dean/mass-spec-exp-annotated-refit/build/glacier/cache/MH_35eV")] if d.is_dir()]
    t0 = time.time()
    stage.run(GUARD2 / "formula_to_isomer", C.spectra_file(ds), out, reference=None, hide=None, weights=name,
              cosines=[str(GUARD2 / "cosines" / c) for c in ("sim67", "sim50", "final30")], threads=1, processes=a.processes,
              analogue_reference=REFERENCE_DIR, analogue_hide=C.TREE / ds / C.VIEW / "hide_noref.parquet", structures=None,
              simulations=stores, simulation_cache=C.CACHE, obtainable=ROOT / "build" / "isomer_rank" / "coconut_obtainable.parquet",
              log=lambda m: log(f"[guard2] {m}"))
    log(f"guard2: stage {time.time() - t0:.0f} s")


def record(a) -> None:
    """The record class_weights.json: the frontier's record with grid.json's later entries (the second rule, the every-fold
    choice, the stage check), the external check and the guard."""
    rec = json.loads(RECORD.read_text())
    g = json.loads((OUT / "grid.json").read_text())
    for k in ("rule2", "every_fold_choice", "stage_check", "rule3", "every_fold_choice_p35", "stage_check_p35"):
        if k in g:
            rec[k] = g[k]
    for k, f in (("external", "external.json"), ("guard", "guard.json"), ("check", "check.json"), ("external_p35", "external_p35.json"),
                 ("guard_p35", "guard_p35.json")):
        if (OUT / f).exists():
            rec[k] = json.loads((OUT / f).read_text())
    RECORD.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"wrote {RECORD}")


def rule3(a) -> None:
    """The third rule's development condition, from the first rule's out-of-fold reading (grid.json, mix 0.65 / 0.35)
    against the vendor set."""
    rec = json.loads((OUT / "grid.json").read_text())
    m = rec["mixes"][f"{MIX[0]:.2f} plain + {MIX[1]:.2f} pseudo"]
    p_, q_ = m["rr_twins vs vendor"], m["rr_pseudo vs vendor"]
    rec["rule3"] = {"rule": RULE3, "success_rule": SUCCESS3, "plain vs vendor": p_, "pseudo vs vendor": q_, "noref vs vendor": m["rr_noref vs vendor"],
                    "chosen_by_fold": m["chosen_by_fold"], "met": bool(p_["hi"] >= 0 and q_["lo"] > 0)}
    log(f"plain vs vendor {p_}; pseudo vs vendor {q_}; the third rule is {'met' if rec['rule3']['met'] else 'not met'}")
    (OUT / "grid.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def rule2(a) -> None:
    """The second rule's reading: the out-of-fold choice at MIX2 from the grid's saved readings, against the vendor set and
    step C (plain, no reference left, pseudo; pooled and by scope)."""
    rec = json.loads((OUT / "grid.json").read_text())
    z = np.load(OUT / "grid_readings.npz")
    res = {tuple(json.loads(k)): v for k, v in zip(z["keys"], z["values"])}
    pm = pd.read_parquet(OUT / "chosen_per_molecule.parquet")
    idx = pm.set_index(["dataset", "molecule_id"]).index
    f = pd.read_parquet(BASE_OUT / "dev_vendor_C_exact_per_molecule.parquet").set_index(["dataset", "molecule_id"]).reindex(idx).fold.astype(str).to_numpy()
    points = [(b, c, m) for b in B_GRID for c in C_GRID for m in M_GRID]
    x, chosen = oof_choose(None, res, MIX2, points, fold=f)
    x = pd.DataFrame(x, index=idx, columns=["rr_twins", "rr_noref", "rr_pseudo"]).reset_index()
    base = np.zeros((len(f), 3))
    for k in FOLDS:
        base[f == k] = res[(k, "A", "A", 0.0)][f == k]
    step_c = pd.DataFrame(base, index=idx, columns=["rr_twins", "rr_noref", "rr_pseudo"]).reset_index()
    vendor = pd.read_parquet(OUT / "vendor_per_molecule.parquet").set_index(["dataset", "molecule_id"]).reindex(idx).reset_index()
    r = {"rule": RULE2, "chosen_by_fold": chosen}
    for col in ("rr_twins", "rr_noref", "rr_pseudo"):
        for nm, y in (("vendor", vendor), ("step C", step_c)):
            r[f"{col} vs {nm}"] = paired(x, y, col)
            for scope, dss in AR.SCOPES.items():
                if scope == "pooled":
                    continue
                sel = x.set_index(["dataset", "molecule_id"]).index.get_level_values(0).isin(dss)
                r[f"{col} vs {nm} | {scope}"] = paired(x, y, col, sel)
    p_, q_ = r["rr_twins vs vendor"], r["rr_pseudo vs vendor"]
    r["met"] = bool(p_["lo"] > 0 and q_["hi"] >= 0 and (q_["lo"] <= 0 <= q_["hi"] or q_["lo"] > 0))
    for k in ("rr_twins vs vendor", "rr_noref vs vendor", "rr_pseudo vs vendor", "rr_twins vs step C", "rr_noref vs step C", "rr_pseudo vs step C"):
        log(f"{k:22s} {r[k]}")
    log(f"the second rule is {'met' if r['met'] else 'not met'}; chosen {[(v['b_P'], v['c_P'], v['m0']) for v in chosen.values()]}")
    rec["rule2"] = r
    x.to_parquet(OUT / "rule2_per_molecule.parquet", index=False)
    (OUT / "grid.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def choose_all(a) -> None:
    """The set's class weights, if the rule is met: the grid point that maximises the objective over every development
    molecule, every other weight at step C's every-fold fit (the weights a set ships)."""
    rec = json.loads((OUT / "grid.json").read_text())
    S = Setup(a.processes, "union", which="all")
    G["S"] = S
    points = [(b, c, m) for b in B_GRID for c in C_GRID for m in M_GRID]
    import multiprocessing as mp
    res = {}
    with mp.get_context("fork").Pool(a.workers) as pool:
        for t, x in pool.imap_unordered(_task, [("all", *p) for p in points], chunksize=2):
            res[t[1:]] = x
    mix, _, key, _ = CHOICES[a.which]
    obj = {p: mix[0] * x[:, 0].mean() + mix[1] * x[:, 2].mean() for p, x in res.items()}
    best = max(points, key=lambda p: (obj[p], -points.index(p)))
    w = S.wall
    bP = w["b"] if best[0] == "A" else best[0]
    cP = w["c"] if best[1] == "A" else best[1]
    m = S.margin("all", bP, cP, best[2])
    x0 = res[("A", "A", 0.0)]
    rec[key] = {"grid_point": best, "mix": mix, "b_pubchem_only": round(float(bP), 4), "c_pubchem_only": round(float(cP), 4),
                                "pubchem_only_margin": round(float(m), 4), "objective": round(float(obj[best]), 5),
                                "objective_at_step_C": round(float(obj[("A", "A", 0.0)]), 5),
                                "in_sample_plain_pseudo_noref": [round(float(v), 4) for v in res[best].mean(0)[[0, 2, 1]]],
                                "in_sample_step_C_plain_pseudo_noref": [round(float(v), 4) for v in x0.mean(0)[[0, 2, 1]]]}
    log(f"every-fold choice ({a.which}): {rec[key]}")
    (OUT / "grid.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def write(a) -> None:
    """weight_sets/<step C's set>-class-weights.json: step C's set entry for entry, and the class weights chosen on every
    development fold (build/class_weights/grid.json; no number typed). Only when the rule is met."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    rec = json.loads((OUT / "grid.json").read_text())
    mix, name, key, rkey = CHOICES[a.which]
    if not rec.get(rkey, {}).get("met"):
        log(f"the rule {rkey} is not met: nothing written")
        return
    ch = rec[key]
    block = {k: v for k, v in json.loads(W.set_file(CNAME).read_text()).items() if k != "provenance"}
    for k in ("b_pubchem_only", "c_pubchem_only", "pubchem_only_margin"):
        block[k] = ch[k]
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/class_weights.py write (from build/class_weights/grid.json: no number typed)",
        "record": "pipeline/results/isomer_rank/class_weights.json", "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "of": f"{CNAME}, entry for entry, and the class weights (combiner.CLASS_WEIGHTS_RULE)",
        "chosen": {"grid_point": ch["grid_point"], "objective": f"{mix[0]} x plain view + {mix[1]} x pseudo-PubChem-only view, board-like MRR@25, "
                                                                 "the 1,029 development molecules, step C's every-fold weights",
                   "out_of_fold_choices": rec[rkey]["chosen_by_fold"]},
        "chosen_by": RULE2 if rkey == "rule2" else RULE3, "decision": "a candidate set, not the default (exp-class-weights)"}
    path = W.set_file(name)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")


def stage_check(a) -> None:
    """The written set through the stage on the development datasets (its capture) against this harness's reading of the
    same set (step C's every-fold weights, the class weights written, the capture's own terms): each molecule's place."""
    from pipeline.isomer_rank import weights as W
    name = CHOICES[a.which][1]
    blk = W.COMBINER[name]
    cap = OUT / "captures" / f"S_{name}"
    S = Setup(a.processes, "C", which="all", capture=cap)
    x = as_frame(S, S.read("all", blk["b_pubchem_only"], blk["c_pubchem_only"], blk["pubchem_only_margin"]))
    out = {}
    for ds in C.DEV:
        r = pd.read_parquet(cap / ds / "rows.parquet")
        st = AR.stage_places(r[r.molecule_id.isin(set(S.D.mols[ds]))], ds).reindex(S.D.mols[ds])
        h = x[x.dataset == ds].set_index("molecule_id").reindex(S.D.mols[ds])
        out[ds] = {"molecules": len(S.D.mols[ds]), **{c: int((AVR.rr(st[c].fillna(np.inf).to_numpy()) == h[f"rr_{c}"].to_numpy()).sum()) for c in ("twins", "noref")}}
    log(f"the stage against the harness (places equal): {out}")
    rec = json.loads((OUT / "grid.json").read_text())
    rec["stage_check" + ("" if a.which == "p20" else "_" + a.which)] = out
    (OUT / "grid.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def guard(a) -> None:
    """GNPS timsTOF stress, the first guard sample of annotated_refit (150 PubChem-only, 147 annotated answers never seen by
    the ranker, folds 0 to 4): the new set's capture against the vendor set's, step C's (exp-annotated-refit's captures) and
    the default's reading, board-like and with no reference left. A read, never a fit."""
    ds = "gnps_timstof_stress"
    name = CHOICES[a.which][1]
    caps = {"vendor": BASE_OUT / "captures" / f"S_{AR.VENDOR}", "step C": BASE_OUT / "captures" / f"S_{CNAME}", "new": OUT / "captures" / f"S_{name}"}
    others = ("default", "vendor", "step C")
    if a.which != "p20":
        caps["0.80 set"] = OUT / "captures" / f"S_{NEW}"
        others += ("0.80 set",)
    pl = {k: AR.stage_places(pd.read_parquet(v / ds / "rows.parquet"), ds) for k, v in caps.items()}
    ids = sorted(set.intersection(*[set(v.index) for v in pl.values()]))
    d = C.molecules(ds).loc[ids]
    info = AVR.reading()
    info = info[info.dataset == ds].reindex(ids)
    pl["default"] = pd.DataFrame({c: info[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf).to_numpy() for c in ("twins", "noref")}, index=ids)
    out = {"molecules": len(ids), "rows": []}
    for y_ in others:
        for c, lab in (("twins", "board-like"), ("noref", "no reference")):
            for k in ("pubchem_only", "annotated"):
                sel = d.index[d.klass.eq(k)]
                xx, yy = AVR.rr(pl["new"].loc[sel, c].to_numpy()), AVR.rr(pl[y_].loc[sel, c].to_numpy())
                lo, hi = AVR.boot(xx - yy)
                row = {"against": y_, "answers": k, "condition": lab, "n": int(len(sel)), "against_mrr": round(float(yy.mean()), 4),
                       "new_mrr": round(float(xx.mean()), 4), "diff": round(float((xx - yy).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                       "up": int((xx > yy).sum()), "down": int((xx < yy).sum())}
                out["rows"].append(row)
                log(f"guard new vs {y_:8s} {k:13s} {lab:13s} n {row['n']} {row['against_mrr']:.4f} -> {row['new_mrr']:.4f} {row['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] "
                    f"({row['up']} up, {row['down']} down)")
    # the second sample (PubChem-only answers only): the stage runs of the vendor set and step C (exp-annotated-refit) and the new set's
    import annotated_refit_guard2 as AG
    ids2 = (GUARD2 / "molecules.txt").read_text().split()
    p2 = {"vendor": AG.places(GUARD2 / "runs" / AR.VENDOR / "ranked.parquet", ids2), "step C": AG.places(GUARD2 / "runs" / CNAME / "ranked.parquet", ids2),
          "new": AG.places(OUT / "guard2" / name / "ranked.parquet", ids2)}
    if a.which != "p20":
        p2["0.80 set"] = AG.places(OUT / "guard2" / NEW / "ranked.parquet", ids2)
    i2 = info_all = AVR.reading()
    i2 = info_all[info_all.dataset == ds].reindex(ids2)
    p2["default"] = pd.DataFrame({c: i2[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf).to_numpy() for c in ("twins", "noref")}, index=ids2)
    pub1 = list(d.index[d.klass.eq("pubchem_only")])
    for scope, P_ in (("second sample, PubChem-only", p2), ("both samples, PubChem-only", {k: pd.concat([pl[k].loc[pub1], p2[k]]) for k in p2})):
        for y_ in others:
            for c, lab in (("twins", "board-like"), ("noref", "no reference")):
                xx, yy = AVR.rr(P_["new"][c].to_numpy()), AVR.rr(P_[y_][c].to_numpy())
                lo, hi = AVR.boot(xx - yy)
                row = {"scope": scope, "against": y_, "answers": "pubchem_only", "condition": lab, "n": int(len(xx)), "against_mrr": round(float(yy.mean()), 4),
                       "new_mrr": round(float(xx.mean()), 4), "diff": round(float((xx - yy).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                       "up": int((xx > yy).sum()), "down": int((xx < yy).sum())}
                out["rows"].append(row)
                log(f"guard {scope:28s} new vs {y_:8s} {lab:13s} n {row['n']} {row['against_mrr']:.4f} -> {row['new_mrr']:.4f} {row['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    (OUT / ("guard.json" if a.which == "p20" else f"guard_{a.which}.json")).write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--processes", type=int, default=5)
    g = sub.add_parser("grid")
    g.add_argument("--processes", type=int, default=5)
    g.add_argument("--workers", type=int, default=5)
    ca = sub.add_parser("choose-all")
    ca.add_argument("--processes", type=int, default=5)
    ca.add_argument("--workers", type=int, default=5)
    wr = sub.add_parser("write")
    sc = sub.add_parser("stage-check")
    sc.add_argument("--processes", type=int, default=5)
    gu = sub.add_parser("guard")
    sub.add_parser("frontier")
    sub.add_parser("rule2")
    sub.add_parser("rule3")
    ex = sub.add_parser("external")
    sub.add_parser("record")
    g2 = sub.add_parser("guard2-run")
    g2.add_argument("--processes", type=int, default=6)
    for x in (ca, wr, sc, gu, ex, g2):
        x.add_argument("--which", choices=list(CHOICES), default="p20", help="p20: the second rule's set (mix 0.80 / 0.20); p35: the third rule's (0.65 / 0.35)")
    a = ap.parse_args()
    {"check": check, "grid": grid, "choose-all": choose_all, "write": write, "stage-check": stage_check, "guard": guard, "frontier": frontier, "rule2": rule2, "rule3": rule3, "external": external,
     "guard2-run": guard2_run, "record": record}[a.cmd](a)


if __name__ == "__main__":
    main()
