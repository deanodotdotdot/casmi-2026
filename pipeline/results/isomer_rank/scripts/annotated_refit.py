"""The vendor set's weights refitted on the real development view, step by step, judged out of fold (18 November 2026,
branch exp-annotated-refit).

The vendor set `ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` (and its sibling without
the natural-product share, `...-npflag-obtainable`) holds f, l and an fitted before npobt was added, and npflag (log 30)
and npobt (log 3) set by a base-rate argument, never fitted. The steps, each nested in the next:

  A  f, l, an refitted with npobt present (every other weight held)
  B  A and npflag, npobt (each bounded to [0, log 100])
  C  B and lambda, b, c (a is a constant inside one formula, so the stage's fit, inside the answer's formula and class,
     cannot see it: held)

The fit is the stage's own (fit.py --fit fragments; analogue_variants_read.fit): the conditional log-likelihood of the
answer among the shortlisted candidates of its formula and class, every set weighing the same, L-BFGS-B, L2 1e-4, on
the development molecules of folds 0 to 4 that neither the ranker nor GLACIER saw. Inside one class and one molecule,
npflag and npobt are linear in the log prior (score.class_term's spread), lambda multiplies score.pop, b the ranker's
cosine and c GLACIER's cosine, so every step is one log-linear fit. Each step is cross-fitted by fold (fit on four
folds, read the fifth) and read on every development molecule (1,029), board-like and with no reference left.

The reading: steps A and B leave the shortlist alone (npflag and npobt act after it), so the captured shortlisted rows
give every term exactly. Step C's lambda and b move the shortlist: the shortlist is drawn again from every candidate
(combined.Full); a candidate that enters it and was not in the captured shortlist has no GLACIER, fragment or analogue
term (it was not simulated), which is the harness's limit, counted and reported.

  dev --set vendor|sibling       the development reading and the rule (build/annotated_refit/dev_<set>.json)
  write --set vendor|sibling     the chosen step's set, from the record (no number typed)
  guard --set NAME               GNPS timsTOF stress, never seen (a read, never a fit)

Reads the captures of branch exp-combined (read only); writes build/annotated_refit/ of this checkout.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import analogue_variants_read as AVR  # noqa: E402
import combined as C  # noqa: E402

CAPTURES = Path("/home/dean/mass-spec-exp-combined/build/combined")  # read only: round 2's captures e10, e11 and the guard's
OUT = ROOT / "build" / "annotated_refit"
VENDOR = "ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable"
SIBLING = "ranker-mean-of-three-glacier-fragments-substructure-npflag-obtainable"
SETS = {"vendor": (VENDOR, "e11"), "sibling": (SIBLING, "e10")}
DEFAULT = "ranker-glacier-fragments-analogues"
FOLDS = ("0", "1", "2", "3", "4")
BOUND = float(np.log(100.0))
STEPS = ("A", "B", "C")
COLS = {"A": ["raw_frag", "raw_loss", "ana_v"],
        "B": ["raw_frag", "raw_loss", "ana_v", "flag_a", "obt_a"],
        "C": ["raw_frag", "raw_loss", "ana_v", "flag_a", "obt_a", "pop", "cos", "glacier"],
        # the manager's follow-up (which part of C does the work): C with lambda held, and C with b and c held
        "C, lambda held": ["raw_frag", "raw_loss", "ana_v", "flag_a", "obt_a", "cos", "glacier"],
        "C, b and c held": ["raw_frag", "raw_loss", "ana_v", "flag_a", "obt_a", "pop"],
        "C, c held": ["raw_frag", "raw_loss", "ana_v", "flag_a", "obt_a", "pop", "cos"]}  # c at the vendor set's 17.767
NAMES = {"raw_frag": "f", "raw_loss": "l", "ana_v": "an", "flag_a": "npflag", "obt_a": "npobt", "pop": "lambda", "cos": "b", "glacier": "c"}
RULE = ("Written 18 November 2026 at 11:15 CET, before any fit or reading of the steps. Each step is read out of fold (fitted on four of folds "
        "0 to 4, read on the fifth; the five readings pooled) on the development molecules (Enveda natural products, TIMS Bench plant "
        "standards, Public natural products never seen; 1,029), board-like MRR@25, paired by molecule against the step before (A against "
        "the set as written). The criterion is the pooled board-like difference; a step 'gains' when its 95 % bootstrap interval (2,000 "
        "resamples over molecules, seed 0) lies wholly above zero. The rule takes the furthest step (C before B before A) that gains over "
        "the step before it; when none does, nothing is proposed and the external check is not read. The chosen step's weights are those "
        "fitted on every development fold, written as a new set by `write`.")


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def boot(d):
    return AVR.boot(d)


class Dev:
    """One set's development tables: the base's captured rows (Data), the analogue term's K, every candidate (Full)
    with the columns the steps need, and the shortlisted rows with every feature."""

    def __init__(self, which: str, processes: int):
        from pipeline.isomer_rank import annotation_kind, score as S, structure_prior, weights as W
        from pipeline import paths as Pth
        C.OUT = CAPTURES
        AVR.CAPTURED = OUT
        self.name, self.base = SETS[which]
        self.w = {k: v for k, v in W.COMBINER[self.name].items()}
        from pipeline.isomer_rank import combiner
        self.res = combiner.resolve(self.name)
        self.lam0 = float(self.res["lambda"])
        self.b0 = float(self.res["b"])
        self.c0 = float(self.res["c"])
        self.nps = (float(self.res["np_annotated"]), float(self.res["np_pubchem_only"])) if "np_pubchem_only" in self.res else None
        self.flag0, self.obt0 = float(self.res["npflag"]), float(self.res["npobt"])
        self.mols = {ds: C.dev_molecules(ds) for ds in C.DEV}
        log("molecules: " + ", ".join(f"{ds} {len(m)}" for ds, m in self.mols.items()))
        self.data = [C.Data(ds, self.base, self.mols[ds]) for ds in C.DEV]
        self.K = AVR.compute_K(self.data, {f: AVR.VARIANTS[f] for f in C.FORMS}, processes)
        self.fulls = {}
        table = Pth.OUT / annotation_kind.TABLE
        for ds in C.DEV:
            f = C.Full(ds, self.mols[ds])
            f.obt = annotation_kind.obtainable(list(f.key), table)
            f.pop = S.pop(f.pmid, f.patent)
            f.npspread = None if self.nps is None else structure_prior.share_spread(f.mol, f.ann, f.np, *self.nps)
            tw = pq.read_table(C.TREE / ds / C.VIEW / "isomer_rank_formula_only_noref" / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
            tw = tw[tw.promoted].sort_values(["molecule_id", "rank"])
            tw["order"] = tw.groupby("molecule_id").cumcount()
            t = pd.DataFrame({"molecule_id": f.mol_ids[f.mol], "key": f.key})
            po = t.merge(tw[["molecule_id", "key", "order"]], on=["molecule_id", "key"], how="left").order.to_numpy()
            f.promoted_noref = np.where(np.isfinite(po), po, 1e9)
            self.fulls[ds] = f
        log("full tables: " + ", ".join(f"{ds} {len(f.row):,} rows, NP missing {f.np_missing}" for ds, f in self.fulls.items()))
        # the shortlisted rows with every feature
        sh = []
        for d in self.data:
            f = self.fulls[d.ds]
            valid, k = self.K[d.ds]
            x = d.short.assign(dataset=d.ds, ana_v=AVR.ana_of(d.short, valid, k[:, 1], AVR.EPS),
                               fold=d.info.fold.reindex(d.short.molecule_id).astype(str).to_numpy(),
                               fitted=(~d.info.trained_on.astype(bool) & ~d.info.glacier_seen).reindex(d.short.molecule_id).to_numpy(bool))
            pos = pd.Series(np.arange(len(f.row)), index=f.row)
            i = pos.reindex(x.row.to_numpy()).to_numpy()
            if np.isnan(i).any():
                raise ValueError(f"{d.ds}: shortlisted rows outside the full table")
            i = i.astype(np.int64)
            x["flag_a"] = (f.ann[i] & f.flag[i]).astype(float)
            x["obt_a"] = (f.ann[i] & f.obt[i]).astype(float)
            x["pop"] = f.pop[i]
            x["cos"] = x.spectral.to_numpy() / self.b0
            x["glacier"] = np.nan_to_num(x.raw_glacier.to_numpy())
            if np.abs(self.c0 * x.glacier - x.simulated).max() > 1e-6:
                raise ValueError(f"{d.ds}: simulated is not c * GLACIER's cosine")
            if np.abs(x.cos - f.cos["mean3"][i]).max() > 1e-6:
                raise ValueError(f"{d.ds}: the captured cosine is not the full table's")
            first = d.rows[d.rows.accepted].groupby("molecule_id").row.min()
            x["first_accepted"] = x.row.to_numpy() == first.reindex(x.molecule_id).to_numpy()
            sh.append(x)
        self.sh = pd.concat(sh, ignore_index=True)
        # the comparison sets of the fit (every fold's molecules that neither the ranker nor GLACIER saw)
        self.sets = AVR.comparison_sets(self.sh[self.sh.fitted & self.sh.fold.isin(FOLDS)])
        # the offset without the steps' weights: the captured prior holds the NP share (before the shortlist) and lambda0 * pop
        s = self.sets
        s["p1"] = s.prior.to_numpy()
        log(f"comparison sets: {s.groupby(['dataset', 'molecule_id']).ngroups}; shortlisted rows {len(self.sh):,}")

    # ------------------------------------------------------------------------------------------------- the fit
    def weights_of(self, step: str, fitted: dict | None) -> dict:
        """The full weight vector of a step: the set's as written, with the step's fitted entries."""
        w = {"f": float(self.w["f"]), "l": float(self.w["l"]), "an": float(self.w["an"]), "npflag": self.flag0, "npobt": self.obt0,
             "lambda": self.lam0, "b": self.b0, "c": self.c0}
        if fitted:
            w.update({k: v for k, v in fitted.items() if k in w})
        return w

    def fit(self, step: str, s: pd.DataFrame) -> dict:
        from scipy.optimize import minimize
        cols = COLS[step]
        code = pd.factorize(s.dataset + "|" + s.molecule_id)[0]
        seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        ans = np.flatnonzero(s.is_answer.to_numpy())
        lens = np.diff(np.r_[seg, len(code)])
        X = s[cols].to_numpy(np.float64)
        # the offset: what the step holds (A: the set's whole prior, npflag and npobt in it, + formula + spectral + GLACIER's term)
        off = s.p1.to_numpy() + s.formula.to_numpy()
        if "flag_a" not in cols:
            off = off + self.flag0 * s.flag_a.to_numpy() + self.obt0 * s.obt_a.to_numpy()
        if "pop" in cols:
            off = off - self.lam0 * s["pop"].to_numpy()
        if "cos" not in cols:
            off = off + s.spectral.to_numpy()
        if "glacier" not in cols:
            off = off + s.simulated.to_numpy()
        weight = np.full(len(seg), 1.0 / len(seg))
        row_weight = np.repeat(weight, lens)
        target = (X[ans] * weight[:, None]).sum(0)

        def loss(w):
            z = X @ w + off
            top = np.maximum.reduceat(z, seg)
            e = np.exp(z - np.repeat(top, lens))
            total = np.add.reduceat(e, seg)
            ll = (weight * (z[ans] - top - np.log(total))).sum()
            grad = target - X.T @ (row_weight * e / np.repeat(total, lens))
            return -ll + AVR.L2 * (w @ w), -grad + 2 * AVR.L2 * w

        bounds = [(0.0, BOUND) if c in ("flag_a", "obt_a") else (0.0, None) if c in ("cos", "glacier") else (None, None) for c in cols]
        x0 = np.array([self.weights_of(step, None)[NAMES[c]] for c in cols])
        r = minimize(loss, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        return {**{NAMES[c]: round(float(v), 4) for c, v in zip(cols, r.x)}, "sets": int(len(seg)), "mean_log_probability": round(-float(r.fun), 4),
                "converged": bool(r.success)}

    # --------------------------------------------------------------------------------------------- the reading
    def read(self, w_by_fold: dict, sh: pd.DataFrame | None = None) -> pd.DataFrame:
        """Each development molecule's reciprocal rank (board-like: twins hidden; no reference left: noref) and its
        pseudo-PubChem-only view, every molecule read with its fold's weights; the terms of the shortlisted rows from
        `sh` (default: the base's capture)."""
        from pipeline.isomer_rank import annotation_kind, score as S
        out = []
        for ds, f in self.fulls.items():
            x = (self.sh if sh is None else sh)
            x = x[x.dataset == ds]
            res = {}
            for k in FOLDS:
                w = w_by_fold[k]
                T = (w["c"] * x.glacier.to_numpy() + w["f"] * x.raw_frag.to_numpy() + w["l"] * x.raw_loss.to_numpy() + w["an"] * x.ana_v.to_numpy())
                T_by_row = pd.Series(T, index=x.row.to_numpy())
                res[k] = self._read_full(f, w, T_by_row)
            fold = pd.Series(f.fold, index=f.mol_ids)
            rec = {}
            for col in ("rr_twins", "rr_noref", "rr_pseudo", "entrants", "answer_entered"):
                v = pd.Series(np.nan, index=f.mol_ids)
                for k in FOLDS:
                    sel = (fold == k).to_numpy()
                    v[sel] = res[k][col][sel]
                rec[col] = v
            df = pd.DataFrame(rec)
            df.index.name = "molecule_id"
            df = df.reindex(self.mols[ds])  # a molecule without a candidate: 0
            df[["rr_twins", "rr_noref", "rr_pseudo"]] = df[["rr_twins", "rr_noref", "rr_pseudo"]].fillna(0.0)
            df = df.fillna(0.0)
            out.append(df.assign(dataset=ds, fold=self.data[C.DEV.index(ds)].info.fold.astype(str).reindex(df.index).to_numpy()).reset_index())
        return pd.concat(out, ignore_index=True)

    def _read_full(self, f, w: dict, T_by_row: pd.Series) -> dict:
        from pipeline.isomer_rank import annotation_kind, score as S, structure_prior
        captured = np.isin(f.row, T_by_row.index.to_numpy())
        out = {}
        for view in ("real", "pseudo"):
            pseudo = view == "pseudo"
            ann = f.ann & ~f.answer if pseudo else f.ann
            pmid = np.where(f.answer, 0, f.pmid) if pseudo else f.pmid
            patent = np.where(f.answer, 0, f.patent) if pseudo else f.patent
            spread = None if self.nps is None else (f.npspread if not pseudo else structure_prior.share_spread(f.mol, ann, f.np, *self.nps))
            p1 = S.prior(ann, f.mol, pmid, patent, w["lambda"], f.q, f.n_mol, spread=spread)
            fs = annotation_kind.spread(ann, f.flag, w["npflag"]) * np.where(ann & f.obt, np.exp(w["npobt"]), 1.0)
            p2 = S.prior(ann, f.mol, pmid, patent, w["lambda"], f.q, f.n_mol, spread=fs if spread is None else spread * fs)
            s1 = p1 + f.formula + w["b"] * f.cos["mean3"]
            perm = np.lexsort((f.row, f.formula_rank, -s1, f.mol))
            pm = f.mol[perm]
            pos = np.arange(len(perm)) - np.searchsorted(pm, pm)
            short = np.zeros(len(s1), bool)
            short[perm[pos < 100]] = True
            T = np.zeros(len(s1))
            idx = np.flatnonzero(short & captured)
            T[idx] = T_by_row.reindex(f.row[idx]).to_numpy()
            score = s1 + (p2 - p1) + T
            conds = (("rr_twins", f.promoted_order), ("rr_noref", f.promoted_noref)) if not pseudo else (("rr_pseudo", f.promoted_order),)
            for col, prom in conds:
                perm = np.lexsort((f.row, f.formula_rank, -score, prom, f.mol))
                pm = f.mol[perm]
                place_of = np.empty(len(perm), np.int64)
                place_of[perm] = np.arange(len(perm)) - np.searchsorted(pm, pm) + 1
                place = np.full(f.n_mol, np.inf)
                np.minimum.at(place, f.mol[f.answer], place_of[f.answer])
                ok = (place <= C.CUT) & f.reach
                out[col] = np.where(ok, 1.0 / place, 0.0)
            if not pseudo:
                ent = np.bincount(f.mol, weights=(short & ~captured).astype(float), minlength=f.n_mol)
                ae = np.zeros(f.n_mol)
                np.maximum.at(ae, f.mol[f.answer], (short & ~captured)[f.answer].astype(float))
                out["entrants"], out["answer_entered"] = ent, ae
        return out


def paired(x: pd.DataFrame, y: pd.DataFrame, col: str, sel=None) -> dict:
    a = x.set_index(["dataset", "molecule_id"])[col]
    b = y.set_index(["dataset", "molecule_id"])[col].reindex(a.index)
    if sel is not None:
        a, b = a[sel], b[sel]
    d = (a - b).to_numpy()
    lo, hi = boot(d)
    return {"mrr": round(float(a.mean()), 4), "diff": round(float(d.mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
            "up": int((d > 0).sum()), "down": int((d < 0).sum()), "n": int(len(d))}


def dev(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    D = Dev(a.set, a.processes)
    rec = {"rule": RULE, "set": D.name, "base_capture": str(CAPTURES / D.base), "molecules": {ds: len(m) for ds, m in D.mols.items()},
           "comparison_sets": int(D.sets.groupby(["dataset", "molecule_id"]).ngroups), "fits": {}, "readings": {}, "steps": {}}
    per = {}
    # the set as written, and its reproduction against the captured places (AVR.places on the base's rows with the npflag and npobt prior)
    w0 = D.weights_of("written", None)
    per["written"] = D.read({k: w0 for k in FOLDS})
    chk = {}
    for d in D.data:
        f = D.fulls[d.ds]
        f.obt_w = D.obt0
        dd = C.view_data(d, f, D.nps, D.flag0)
        f.obt_w = None
        valid, k = D.K[d.ds]
        ana = AVR.ana_of(dd.short, valid, k[:, 1], AVR.EPS)
        p = AVR.places(dd, ana, {m: (w0["f"], w0["l"], w0["an"]) for m in d.info.index}).reindex(d.info.index)
        x = per["written"][per["written"].dataset == d.ds].set_index("molecule_id").reindex(d.info.index)
        chk[d.ds] = {"molecules": int(len(p)), "twins_equal": int((AVR.rr(p.twins.to_numpy()) == x.rr_twins.to_numpy()).sum()),
                     "noref_equal": int((AVR.rr(p.noref.to_numpy()) == x.rr_noref.to_numpy()).sum())}
    rec["reproduction"] = chk
    log(f"the set as written, the harness's places against the captured rows': {chk}")
    # the recorded development reading (combined.md, round 5: the set with npobt minus without, every other weight as written)
    per["written without npobt"] = D.read({k: {**w0, "npobt": 0.0} for k in FOLDS})
    rec["reproduction"]["with npobt minus without"] = {col: paired(per["written"], per["written without npobt"], col) for col in ("rr_twins", "rr_noref", "rr_pseudo")}
    log(f"reproduction of round 5's development reading (with npobt minus without): {rec['reproduction']['with npobt minus without']}")
    # the default set's places (the reading of the pubchem-only-share tree) for the levels and the difference against the default
    info = AVR.reading()
    dflt = []
    for ds in C.DEV:
        i = info[info.dataset == ds].reindex(D.mols[ds])
        dflt.append(pd.DataFrame({"dataset": ds, "molecule_id": D.mols[ds],
                                  "rr_twins": AVR.rr(i.place_ranker_glacier_fragments_analogues_twins.fillna(np.inf).to_numpy()),
                                  "rr_noref": AVR.rr(i.place_ranker_glacier_fragments_analogues_noref.fillna(np.inf).to_numpy())}))
    per["default"] = pd.concat(dflt, ignore_index=True)
    prev = "written"
    for step in STEPS:
        full = D.fit(step, D.sets)
        by_fold = {k: D.fit(step, D.sets[D.sets.fold != k]) for k in FOLDS}
        rec["fits"][step] = {"all_folds": full, "by_fold": by_fold}
        log(f"step {step}: every fold {full}")
        per[step] = D.read({k: D.weights_of(step, by_fold[k]) for k in FOLDS})
        prev_name = "written" if step == "A" else STEPS[STEPS.index(step) - 1]
        r = {}
        for col in ("rr_twins", "rr_noref", "rr_pseudo"):
            r[f"{col} vs {prev_name}"] = paired(per[step], per[prev_name], col)
            if col != "rr_pseudo":
                r[f"{col} vs default"] = paired(per[step], per["default"], col)
                r[f"{col} vs written"] = paired(per[step], per["written"], col)
            for ds in C.DEV:
                sel = per[step].set_index(["dataset", "molecule_id"]).index.get_level_values(0) == ds
                r[f"{col} vs {prev_name} | {ds}"] = paired(per[step], per[prev_name], col, sel)
        r["entrants_per_molecule"] = round(float(per[step].entrants.mean()), 2)
        r["answers_entered_without_terms"] = int(per[step].answer_entered.sum())
        rec["steps"][step] = r
        log(f"step {step}: board-like vs {prev_name} {r[f'rr_twins vs {prev_name}']}, no reference {r[f'rr_noref vs {prev_name}']}, "
            f"pseudo {r[f'rr_pseudo vs {prev_name}']}; entrants {r['entrants_per_molecule']}, answers entered {r['answers_entered_without_terms']}")
    r = {}
    for col in ("rr_twins", "rr_noref", "rr_pseudo"):
        r[col] = {"written": round(float(per["written"][col].mean()), 4)}
        if col != "rr_pseudo":
            r[f"{col} written vs default"] = paired(per["written"], per["default"], col)
    rec["readings"] = r
    chosen = None
    for step in reversed(STEPS):
        prev_name = "written" if step == "A" else STEPS[STEPS.index(step) - 1]
        if rec["steps"][step][f"rr_twins vs {prev_name}"]["lo"] > 0:
            chosen = step
            break
    rec["chosen"] = chosen
    log(f"the rule chooses: {chosen}")
    tag = a.set + (f"_{a.tag}" if a.tag else "")
    pd.concat([v.assign(config=k) for k, v in per.items()], ignore_index=True).to_parquet(OUT / f"dev_{tag}_per_molecule.parquet", index=False)
    (OUT / f"dev_{tag}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def parts(a) -> None:
    """Which part of step C does the work (development only): C with lambda held at the set's (b, c free) and C with b
    and c held (lambda free), the rest as C, cross-fitted by fold, read as `dev` read C (the base's captured terms; a
    candidate new to the shortlist has none), paired against B and C of `dev` and against C read with its own shortlist's
    terms (`dev-exact`)."""
    rec = json.loads((OUT / f"dev_{a.set}.json").read_text())
    per = pd.read_parquet(OUT / f"dev_{a.set}_per_molecule.parquet")
    exact = pd.read_parquet(OUT / f"dev_{a.set}_C_exact_per_molecule.parquet").drop(columns=["config"])
    D = Dev(a.set, a.processes)
    ref = {"B": per[per.config == "B"].drop(columns=["config"]), "C": per[per.config == "C"].drop(columns=["config"]), "C, its own terms": exact}
    out = {"fits": {}, "readings": {}}
    for v in ("C, lambda held", "C, b and c held"):
        full = D.fit(v, D.sets)
        by_fold = {k: D.fit(v, D.sets[D.sets.fold != k]) for k in FOLDS}
        out["fits"][v] = {"all_folds": full, "by_fold": by_fold}
        x = D.read({k: D.weights_of(v, by_fold[k]) for k in FOLDS})
        r = {"entrants_per_molecule": round(float(x.entrants.mean()), 2), "answers_entered_without_terms": int(x.answer_entered.sum())}
        for col in ("rr_twins", "rr_noref", "rr_pseudo"):
            for nm, y in ref.items():
                r[f"{col} vs {nm}"] = paired(x, y, col)
            sel = x.set_index(["dataset", "molecule_id"]).index.get_level_values(0) == "enveda_natural_products"
            r[f"{col} vs B | enveda_natural_products"] = paired(x, ref["B"], col, sel)
        out["readings"][v] = r
        log(f"{v}: every fold {full}; board-like vs B {r['rr_twins vs B']}, vs C {r['rr_twins vs C']}; no reference vs B {r['rr_noref vs B']}, "
            f"vs C {r['rr_noref vs C']}; pseudo vs B {r['rr_pseudo vs B']}, vs C {r['rr_pseudo vs C']}; entrants {r['entrants_per_molecule']}")
    rec["parts_of_C"] = out
    (OUT / f"dev_{a.set}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


TIMSTOF = ("enveda_natural_products", "timsbench_plant_standards")  # the timsTOF standards measured by the competition's host
SCOPES = {"pooled": C.DEV, "timsTOF standards": TIMSTOF, "Public natural products never seen": ("public_natural_products",)}


def parts2(a) -> None:
    """The manager's addition: the parts of C (lambda held; b and c held; c held at 17.767) out of fold, by scope (pooled,
    the timsTOF standards, Public natural products never seen), against B and C; the profile of c on the timsTOF
    standards with every other weight at C's (every-fold fit), read on C's own stage run (c does not move the
    shortlist): MRR@25 and the answer's mean log-likelihood in its comparison set."""
    rec = json.loads((OUT / f"dev_{a.set}.json").read_text())
    per = pd.read_parquet(OUT / f"dev_{a.set}_per_molecule.parquet")
    exact = pd.read_parquet(OUT / f"dev_{a.set}_C_exact_per_molecule.parquet").drop(columns=["config"])
    D = Dev(a.set, a.processes)
    tabs = {"B": per[per.config == "B"].drop(columns=["config"]), "C": per[per.config == "C"].drop(columns=["config"]), "C, its own terms": exact}
    out = {"fits": {}, "rows": [], "note": "every variant read as dev read C (the vendor set's captured terms; a candidate new to the shortlist has none); "
                                         "'C, its own terms' is C read with its own stage run's terms (dev-exact)"}
    for v in ("C, lambda held", "C, b and c held", "C, c held"):
        full = D.fit(v, D.sets)
        by_fold = {k: D.fit(v, D.sets[D.sets.fold != k]) for k in FOLDS}
        out["fits"][v] = {"all_folds": full, "by_fold": by_fold}
        tabs[v] = D.read({k: D.weights_of(v, by_fold[k]) for k in FOLDS})
        log(f"{v}: every fold {full}; entrants {tabs[v].entrants.mean():.2f}")
    allp = pd.concat([t.assign(config=k) for k, t in tabs.items()], ignore_index=True)
    allp.to_parquet(OUT / f"dev_{a.set}_parts_per_molecule.parquet", index=False)
    for v in ("C", "C, its own terms", "C, lambda held", "C, b and c held", "C, c held"):
        for scope, dss in SCOPES.items():
            x = tabs[v]
            sel = x.dataset.isin(dss).to_numpy()
            for col in ("rr_twins", "rr_noref", "rr_pseudo"):
                for ref in ("B", "C"):
                    if v == ref:
                        continue
                    r = paired(x, tabs[ref], col, sel)
                    out["rows"].append({"variant": v, "scope": scope, "reading": col, "against": ref, **r})
            rb = next(r for r in out["rows"] if r["variant"] == v and r["scope"] == scope and r["reading"] == "rr_twins" and r["against"] == "B")
            log(f"{v:20s} {scope:36s} board-like vs B {rb['diff']:+.4f} [{rb['lo']:+.4f}, {rb['hi']:+.4f}] (n {rb['n']})")
    # the profile of c on the timsTOF standards, every other weight at C's every-fold fit, on C's own stage run
    import analogue_variants_read as AVR
    name = new_name(a.set, "C")
    wC = D.weights_of("C", rec["fits"]["C"]["all_folds"])
    caps = {ds: pd.read_parquet(OUT / "captures" / f"S_{name}" / ds / "rows.parquet") for ds in TIMSTOF}
    mols = {ds: set(D.mols[ds]) for ds in TIMSTOF}
    info = AVR.reading()
    gseen = {ds: AVR.glacier_seen(ds) for ds in TIMSTOF}
    sets_ = []
    n_glacier, n_mol = 0, 0
    for ds, r in caps.items():
        r = r[r.molecule_id.isin(mols[ds])]
        n_mol += r.molecule_id.nunique()
        n_glacier += int(r[r.shortlisted].groupby("molecule_id").raw_glacier.apply(lambda v: np.isfinite(v).any()).sum())
        sh = r[r.shortlisted].copy()
        first = r[r.accepted].groupby("molecule_id").row.min()
        sh["first_accepted"] = sh.row.to_numpy() == first.reindex(sh.molecule_id).to_numpy()
        sh["dataset"] = ds
        sh["glacier_seen"] = gseen[ds].reindex(sh.molecule_id).fillna(False).astype(bool).to_numpy()
        sh["trained_on"] = info[info.dataset == ds].trained_on.astype(bool).reindex(sh.molecule_id).fillna(False).to_numpy()
        sets_.append(AVR.comparison_sets(sh))
    cs = pd.concat(sets_, ignore_index=True)
    grid = [2.0, 3.0, 4.0, wC["c"], 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 17.767, 20.0]
    prof = []
    for c in grid:
        rr_t, rr_n = [], []
        for ds, r in caps.items():
            r = r[r.molecule_id.isin(mols[ds])].copy()
            g = np.nan_to_num(r.raw_glacier.to_numpy())
            r["total"] = r.total.to_numpy() + np.where(r.shortlisted.to_numpy(), (c - wC["c"]) * g, 0.0)
            pl = stage_places(r, ds).reindex(sorted(mols[ds]))
            rr_t.append(AVR.rr(pl.twins.fillna(np.inf).to_numpy()))
            rr_n.append(AVR.rr(pl.noref.fillna(np.inf).to_numpy()))
        z = (cs.prior + cs.formula + cs.spectral + c * np.nan_to_num(cs.raw_glacier) + wC["f"] * cs.raw_frag + wC["l"] * cs.raw_loss + wC["an"] * cs.raw_ana).to_numpy()
        code = pd.factorize(cs.dataset + "|" + cs.molecule_id)[0]
        ll = pd.Series(z).groupby(code).transform(lambda v: v - (np.log(np.exp(v - v.max()).sum()) + v.max())).to_numpy()
        lla = pd.DataFrame({"code": code, "ll": ll, "ans": cs.is_answer.to_numpy(), "unseen": (~cs.glacier_seen & ~cs.trained_on).to_numpy()})
        lla = lla[lla.ans]
        prof.append({"c": round(float(c), 4), "mrr_board_like": round(float(np.concatenate(rr_t).mean()), 4), "mrr_no_reference": round(float(np.concatenate(rr_n).mean()), 4),
                     "mean_log_likelihood_all": round(float(lla.ll.mean()), 4), "sets_all": int(len(lla)),
                     "mean_log_likelihood_never_seen_by_glacier_or_ranker": round(float(lla[lla.unseen].ll.mean()), 4), "sets_never_seen": int(lla.unseen.sum())})
        log(f"c {c:7.3f}: {prof[-1]}")
    out["c_profile_timsTOF"] = {"how": "in sample: every other weight at C's every-fold fit (which saw these molecules), read on the timsTOF standards' development "
                                       "molecules with C's own stage run (c does not move the shortlist)", "molecules": n_mol,
                                "molecules_with_GLACIER_term": n_glacier, "profile": prof}
    rec["parts_of_C_2"] = out
    (OUT / f"dev_{a.set}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def dev_exact(a) -> None:
    """Step C read again with the terms of its own shortlist: the set written from step C's every-fold fit, run through
    the stage on the development datasets (capture.py, build/annotated_refit/captures/S_<set>), its shortlisted rows'
    raw GLACIER, fragment, loss and analogue values (centred on its own shortlist, as the stage centres them); each fold
    read with its own weights as in `dev` (a candidate outside that capture's shortlist has no term). Paired against step
    B as `dev` read it."""
    rec = json.loads((OUT / f"dev_{a.set}.json").read_text())
    per = pd.read_parquet(OUT / f"dev_{a.set}_per_molecule.parquet")
    D = Dev(a.set, a.processes)
    name = new_name(a.set, "C")
    sh = []
    for d in D.data:
        r = pd.read_parquet(OUT / "captures" / f"S_{name}" / d.ds / "rows.parquet")
        r = r[r.shortlisted & r.molecule_id.isin(set(D.mols[d.ds]))]
        sh.append(r.assign(dataset=d.ds, glacier=np.nan_to_num(r.raw_glacier.to_numpy()), ana_v=r.raw_ana.to_numpy()))
    sh = pd.concat(sh, ignore_index=True)
    wf = {k: D.weights_of("C", rec["fits"]["C"]["by_fold"][k]) for k in FOLDS}
    wall = D.weights_of("C", rec["fits"]["C"]["all_folds"])
    x = D.read(wf, sh)
    xall = D.read({k: wall for k in FOLDS}, sh)
    B = per[per.config == "B"].drop(columns=["config"])
    W0 = per[per.config == "written"].drop(columns=["config"])
    dflt = per[per.config == "default"].drop(columns=["config"])
    r = {"capture": str(OUT / "captures" / f"S_{name}"), "entrants_per_molecule": round(float(x.entrants.mean()), 2),
         "answers_entered_without_terms": int(x.answer_entered.sum()),
         "every_fold_weights_entrants": round(float(xall.entrants.mean()), 2)}
    for col in ("rr_twins", "rr_noref", "rr_pseudo"):
        r[f"{col} vs B"] = paired(x, B, col)
        r[f"{col} vs written"] = paired(x, W0, col)
        if col != "rr_pseudo":
            r[f"{col} vs default"] = paired(x, dflt, col)
        for ds in C.DEV:
            sel = x.set_index(["dataset", "molecule_id"]).index.get_level_values(0) == ds
            r[f"{col} vs B | {ds}"] = paired(x, B, col, sel)
            r[f"{col} vs written | {ds}"] = paired(x, W0, col, sel)
    log(f"step C with its own shortlist's terms: board-like vs B {r['rr_twins vs B']}, no reference vs B {r['rr_noref vs B']}, "
        f"vs written {r['rr_twins vs written']}; entrants {r['entrants_per_molecule']} (every-fold weights {r['every_fold_weights_entrants']}), "
        f"answers entered {r['answers_entered_without_terms']}")
    rec["step_C_exact"] = r
    (OUT / f"dev_{a.set}.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    x.assign(config="C exact").to_parquet(OUT / f"dev_{a.set}_C_exact_per_molecule.parquet", index=False)


RECORD = ROOT / "pipeline/results/isomer_rank/annotated_refit.json"


def new_name(which: str, step: str) -> str:
    return f"{SETS[which][0]}-refit-{step.lower()}"


def write(a) -> None:
    """weight_sets/<set>-refit-<step>.json: the set's block as recorded, entry for entry, with the chosen step's weights
    fitted on every development fold (build/annotated_refit/dev_<set>.json). No number typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    rec = json.loads((OUT / f"dev_{a.set}.json").read_text())
    step = rec["chosen"]
    if step is None:
        log("the rule chose no step: nothing written")
        return
    src = SETS[a.set][0]
    block = {k: v for k, v in json.loads(W.set_file(src).read_text()).items() if k != "provenance"}
    fit = rec["fits"][step]["all_folds"]
    names = [NAMES[c] for c in COLS[step]]
    for k in names:
        block[k] = fit[k]
    by_fold = rec["fits"][step]["by_fold"]
    name = new_name(a.set, step)
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/annotated_refit.py write (from build/annotated_refit/dev_<set>.json: no number typed)",
        "record": "pipeline/results/isomer_rank/annotated_refit.json", "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "of": f"{src}, entry for entry as recorded, but the weights below",
        "step": step, "refitted": {"weights": names, "comparison_sets": fit["sets"], "mean_log_probability": fit["mean_log_probability"],
                                   "spread_between_folds": {k: {"min": min(v[k] for v in by_fold.values()), "max": max(v[k] for v in by_fold.values())} for k in names}},
        "fit": "the stage's own (fit.py --fit fragments): the answer's conditional log-likelihood among the shortlisted candidates of its formula "
               "and class, every set weighing the same, L-BFGS-B, L2 1e-4, npflag and npobt bounded to [0, log 100]; the development molecules "
               "of folds 0 to 4 that neither the ranker nor GLACIER saw",
        "chosen_by": RULE,
        "decision": "a candidate set, not the default (exp-annotated-refit)"}
    path = W.set_file(name)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")


EXT_TREE = Path("/home/dean/mass-spec-exp-combined/build/evaluation_runs/branches/exp-combined")  # the vendor set's and the sibling's stage runs (read only)


def ext_places(tree: Path, ds: str, label: str, index) -> pd.Series:
    pm = pd.read_parquet(tree / ds / C.VIEW / "per_molecule.parquet")
    pm = pm.set_index("case_id") if "case_id" in pm.columns else pm
    return pm[f"place_{label}_twins"].reindex(index).fillna(np.inf)


def external(a) -> None:
    """The external check, board-like (twins hidden), paired by molecule: the recorded sets' places from exp-combined's
    tree (the vendor set, the sibling, the default), and with --set the new set's from this branch's tree
    (pipeline_readings.py --treatment-set), against the default and against the vendor set."""
    from pipeline import paths as P
    res = {"set": a.set, "datasets": {}}
    for ds in C.EXTERNAL:
        d = C.molecules(ds)
        reach = d.reachable.to_numpy(bool)
        pl = {"default": ext_places(EXT_TREE, ds, DEFAULT.replace("-", "_"), d.index),
              "vendor": ext_places(EXT_TREE, ds, C.treatment_label(VENDOR), d.index),
              "sibling": ext_places(EXT_TREE, ds, C.treatment_label(SIBLING), d.index)}
        res["datasets"][ds] = {"molecules": int(len(d)), "rows": []}
        if (P.runs_dir() / ds / C.VIEW / "per_molecule.parquet").exists():
            mine = ext_places(P.runs_dir(), ds, DEFAULT.replace("-", "_"), d.index)
            res["datasets"][ds]["default_equal_in_both_trees"] = int((C.rr_of(mine) == C.rr_of(pl["default"])).sum())
            log(f"[{ds}] the default's places, this tree against exp-combined's: {res['datasets'][ds]['default_equal_in_both_trees']} of {len(d)} equal")
        if a.set:
            pl["new"] = ext_places(P.runs_dir(), ds, C.treatment_label(a.set), d.index)
        vc = new_name("vendor", "C")
        if a.set and a.set != vc:  # a second set read after the vendor set's refit: against it too
            pl["vendor refit"] = ext_places(P.runs_dir(), ds, C.treatment_label(vc), d.index)
        pairs = [("vendor", "default"), ("sibling", "default")] + ([("new", "default"), ("new", "vendor"), ("new", "sibling")] if a.set else [])
        pairs += [("new", "vendor refit")] if "vendor refit" in pl else []
        for lab, sel in C.rows_of(ds, d):
            sel = np.asarray(sel)
            row = {"row": lab, "n": int(sel.sum())}
            for x_, y_ in pairs:
                x = np.where(reach[sel], C.rr_of(pl[x_][sel]), 0.0)
                y = np.where(reach[sel], C.rr_of(pl[y_][sel]), 0.0)
                lo, hi = boot(x - y)
                row[f"{x_} vs {y_}"] = {"x": round(float(x.mean()), 4), "y": round(float(y.mean()), 4), "diff": round(float((x - y).mean()), 4),
                                        "lo": round(lo, 4), "hi": round(hi, 4), "up": int((x > y).sum()), "down": int((x < y).sum())}
            res["datasets"][ds]["rows"].append(row)
            log(f"[{ds}] {lab:60s} n {row['n']:4d} " + "; ".join(f"{k} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for k, v in row.items() if " vs " in k))
    if a.set:
        key = res["datasets"]["casmi2022_transfer"]["rows"][0]["new vs default"]["diff"]
        res["forecast"] = {"low": round(0.409 + 0.26 * key, 3), "high": round(0.409 + 0.57 * key, 3),
                           "rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol; board 0.409)"}
        log(f"forecast {res['forecast']}")
    (OUT / f"external_{a.set or 'recorded'}.json").write_text(json.dumps(res, indent=1) + "\n")


def stage_places(r: pd.DataFrame, ds: str) -> pd.DataFrame:
    """Each molecule's board-like (twins) and no-reference place from a capture's rows, by the stage's own score
    (combined.guard's arithmetic: the rows kept are the shortlist, the next 30 and the answers)."""
    prom = {c: AVR.promoted(ds, c) for c in ("twins", "noref")}
    r = r.sort_values(["molecule_id", "row"]).reset_index(drop=True)
    places = {}
    for m, g in r.groupby("molecule_id"):
        g = g.sort_values(["total", "formula_rank", "row"], ascending=[False, True, True])
        ks = g.key.tolist()
        acc = set(g.key[g.accepted])
        rec = {}
        for c in ("twins", "noref"):
            p = prom[c].get(m, [])
            pi = [i for i, k in enumerate(p) if k in acc]
            if not acc:
                rec[c] = np.inf
            elif pi:
                rec[c] = pi[0] + 1
            else:
                ps = set(p)
                rest = [k for k in ks if k not in ps]
                j = next((i for i, k in enumerate(rest) if k in acc), None)
                rec[c] = len(p) + j + 1 if j is not None else np.inf
        places[m] = rec
    return pd.DataFrame(places).T


def stage_check(a) -> None:
    """The step-C set through the stage (its capture on the development datasets) against the harness's reading of the
    same set (the weights fitted on every fold, the capture's shortlisted terms): each molecule's place, both conditions."""
    rec = json.loads((OUT / "dev_vendor.json").read_text())
    D = Dev("vendor", a.processes)
    name = new_name("vendor", "C")
    caps, sh = {}, []
    for d in D.data:
        r = pd.read_parquet(OUT / "captures" / f"S_{name}" / d.ds / "rows.parquet")
        caps[d.ds] = r
        r = r[r.shortlisted & r.molecule_id.isin(set(D.mols[d.ds]))]
        sh.append(r.assign(dataset=d.ds, glacier=np.nan_to_num(r.raw_glacier.to_numpy()), ana_v=r.raw_ana.to_numpy()))
    x = D.read({k: D.weights_of("C", rec["fits"]["C"]["all_folds"]) for k in FOLDS}, pd.concat(sh, ignore_index=True))
    out = {}
    for ds, r in caps.items():
        st = stage_places(r[r.molecule_id.isin(set(D.mols[ds]))], ds).reindex(D.mols[ds])
        h = x[x.dataset == ds].set_index("molecule_id").reindex(D.mols[ds])
        out[ds] = {"molecules": len(D.mols[ds]), "entrants": float(h.entrants.sum()),
                   **{c: int((AVR.rr(st[c].fillna(np.inf).to_numpy()) == h[f"rr_{c}"].to_numpy()).sum()) for c in ("twins", "noref")}}
    log(f"step C, the stage against the harness (places equal): {out}")
    rec["stage_check_C"] = out
    (OUT / "dev_vendor.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def guard(a) -> None:
    """GNPS timsTOF stress, never seen by the ranker, folds 0 to 4 (the ensemble experiment's sample of 150 PubChem-only and
    150 annotated answers): each set run through the stage on those molecules (`capture.py`: combined.capture with the
    set itself, build/annotated_refit/captures/S_<set>), each molecule's board-like and no-reference place read from the
    stage's own scores (combined.guard's arithmetic), against the default's reading and against the first set named. A
    read, never a fit. (The full-table route of `dev` cannot be used here: the structure-prior experiment's NP-likeness
    covers few of these candidates.)"""
    OUT.mkdir(parents=True, exist_ok=True)
    ds = "gnps_timstof_stress"
    pl = {s: stage_places(pd.read_parquet(OUT / "captures" / f"S_{s}" / ds / "rows.parquet"), ds) for s in a.sets}
    ids = sorted(set.intersection(*[set(v.index) for v in pl.values()]))
    d = C.molecules(ds).loc[ids]
    info = AVR.reading()
    info = info[info.dataset == ds].reindex(ids)
    pl["default"] = pd.DataFrame({c: info[f"place_ranker_glacier_fragments_analogues_{c}"].fillna(np.inf).to_numpy() for c in ("twins", "noref")}, index=ids)
    out = {"sets": a.sets, "molecules": len(ids), "rows": []}
    pairs = [(s, "default") for s in a.sets] + [(s, a.sets[0]) for s in a.sets[1:]]
    for x_, y_ in pairs:
        for c, lab in (("twins", "board-like"), ("noref", "no reference")):
            for k in ("pubchem_only", "annotated"):
                sel = d.index[d.klass.eq(k)]
                xx, yy = AVR.rr(pl[x_].loc[sel, c].to_numpy()), AVR.rr(pl[y_].loc[sel, c].to_numpy())
                lo, hi = boot(xx - yy)
                row = {"set": x_, "against": y_, "answers": k, "condition": lab, "n": int(len(sel)), "against_mrr": round(float(yy.mean()), 4),
                       "set_mrr": round(float(xx.mean()), 4), "diff": round(float((xx - yy).mean()), 4), "lo": round(lo, 4), "hi": round(hi, 4),
                       "up": int((xx > yy).sum()), "down": int((xx < yy).sum())}
                out["rows"].append(row)
                log(f"guard {x_[-30:]:30s} vs {y_[-30:]:30s} {k:13s} {lab:13s} n {row['n']} {row['against_mrr']:.4f} -> {row['set_mrr']:.4f} "
                    f"{row['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}] ({row['up']} up, {row['down']} down)")
    (OUT / f"guard_{a.sets[0]}.json").write_text(json.dumps(out, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--set", choices=list(SETS), default="vendor")
    d.add_argument("--processes", type=int, default=6)
    d.add_argument("--tag", default=None, help="a suffix of the output's name (a second run of the same set)")
    e = sub.add_parser("external")
    e.add_argument("--set", default=None, help="the new set (its stage run in this branch's reading tree); none: the recorded sets only")
    g = sub.add_parser("guard")
    g.add_argument("--sets", nargs="+", required=True, help="sets captured on the guard's molecules (the first: the reference of the others)")
    pa_ = sub.add_parser("parts")
    pa_.add_argument("--set", choices=list(SETS), default="vendor")
    pa_.add_argument("--processes", type=int, default=2)
    p2 = sub.add_parser("parts2")
    p2.add_argument("--set", choices=list(SETS), default="vendor")
    p2.add_argument("--processes", type=int, default=2)
    sc = sub.add_parser("stage-check")
    sc.add_argument("--processes", type=int, default=6)
    x = sub.add_parser("dev-exact")
    x.add_argument("--set", choices=list(SETS), default="vendor")
    x.add_argument("--processes", type=int, default=6)
    w = sub.add_parser("write")
    w.add_argument("--set", choices=list(SETS), default="vendor")
    a = ap.parse_args()
    {"dev": dev, "dev-exact": dev_exact, "parts": parts, "parts2": parts2, "stage-check": stage_check, "external": external, "guard": guard, "write": write}[a.cmd](a)


if __name__ == "__main__":
    main()
