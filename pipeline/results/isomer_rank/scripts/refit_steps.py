"""Further steps of the refit that worked (18 November 2026, branch exp-refit-steps, from exp-annotated-refit).

Step C of annotated_refit.py (the vendor set with lambda, b and c freed with the rest) gained out of fold and on CASMI
2022 transfer. Its b fell from 30.4 to 10.6 and its c from 17.8 to 4.35. These steps ask whether the linear form of the
two cosines is what holds them down. Each step is nested in the next and fixed here before any fit or reading:

  D1  C, with the ranker's cosine split into its three checkpoints: b67 * sim67 + b50 * sim50 + bf30 * final30 in
      place of b * (their mean). Two new numbers.
  D2  D1, with one bend in each cosine (two new numbers, each weight free in sign):
        br * max(0, cos - the molecule's 10th highest cos), cos the mean of three over every candidate of the molecule
           (the extra slope of the molecule's first ten by the ranker's cosine; it is part of the shortlist's score);
        cg * max(0, g - the median g of the molecule's shortlisted candidates with GLACIER's cosine), g GLACIER's cosine
           (the extra slope above the shortlist's median).
  D3  D2, with GLACIER's weight c by the ion modes of the molecule's comparable spectra (GLACIER simulates [M+H]+; a
      negative-mode spectrum is compared with the simulation moved by -2 protons): cH for a molecule whose comparable
      spectra are all of the [M+H]+ family, cN for one whose are all of the negative family, cB for one with both. Two
      new numbers.

The fit is annotated_refit.py's (the stage's own: the answer's conditional log-likelihood among the shortlisted
candidates of its formula and class, L-BFGS-B, L2 1e-4, the 167 comparison sets of the development molecules of folds 0
to 4 that neither the ranker nor GLACIER saw, the vendor set's capture of exp-combined), every weight of C free with the
step's own. Each step is cross-fitted by fold and read out of fold on the 1,029 development molecules, with the terms of
step C's own stage run (annotated_refit.py dev-exact: build/annotated_refit/captures/S_<the step-C set>): a candidate new
to the shortlist has no GLACIER, fragment or analogue term, counted.

  dev            the steps, the rule (build/refit_steps/dev.json)
  dev4           D4, written after D1 to D3 were read (see RULE_D4), against C (build/refit_steps/dev_d4.json)
  insample       information only: each step with its weights fitted on every fold, against C (insample.json)
  record         the committed record, pipeline/results/isomer_rank/refit_steps.json

No step was chosen, so no set was written and no `write` command exists here.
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

import annotated_refit as AR  # noqa: E402
import combined as C  # noqa: E402

OUT = ROOT / "build" / "refit_steps"
CKS = ("sim67", "sim50", "final30")
KNOT = 10  # the ranker bend's knot: the molecule's 10th highest cosine
BASE_C = ["raw_frag", "raw_loss", "ana_v", "flag_a", "obt_a", "pop"]
COLS = {"C": BASE_C + ["cos", "glacier"],
        "D1": BASE_C + ["cos67", "cos50", "cosf30", "glacier"],
        "D2": BASE_C + ["cos67", "cos50", "cosf30", "hr", "glacier", "hg"],
        "D3": BASE_C + ["cos67", "cos50", "cosf30", "hr", "glacier_H", "glacier_N", "glacier_B", "hg"]}
STEPS = ("D1", "D2", "D3")
NAMES = {**AR.NAMES, "cos67": "b67", "cos50": "b50", "cosf30": "bf30", "hr": "br", "hg": "cg", "glacier_H": "cH", "glacier_N": "cN", "glacier_B": "cB"}
FREE_SIGN = ("hr", "hg")  # the bends' extra slopes
NONNEG = ("cos", "glacier", "cos67", "cos50", "cosf30", "glacier_H", "glacier_N", "glacier_B", "glacier_u", "glacier_s")
RULE = ("Written 18 November 2026 before any fit or reading of D1, D2 or D3 (committed at 13:31 CET in 1810e66d). The steps are nested (D1 in D2 in D3) after "
        "step C of annotated_refit.py; each is cross-fitted by fold (fitted on four of folds 0 to 4, read on the fifth, the five readings "
        "pooled) and read on the 1,029 development molecules (Enveda natural products 168, TIMS Bench plant standards 17, Public natural "
        "products never seen 844) with step C's own stage run's terms, board-like MRR@25, paired by molecule against the step before (D1 "
        "against C read the same way). A step 'gains' when the 95 % bootstrap interval (2,000 resamples over molecules, seed 0) of its "
        "pooled board-like difference lies wholly above zero AND its board-like difference on the timsTOF standards alone (Enveda natural "
        "products and TIMS Bench plant standards, 185 molecules) is not below zero (point estimate >= 0). The rule takes the furthest step "
        "(D3 before D2 before D1) that gains over the step before it. When none does, nothing is proposed and the external check is not "
        "read. The chosen step's weights are those fitted on every development fold, written as a new set by `write`.")
SCOPES = {"pooled": C.DEV, "timsTOF standards": AR.TIMSTOF, "Public natural products never seen": ("public_natural_products",)}
# D4, the form of this experiment's own, written at 13:40 CET after D1 to D3 were read (the rule chose none) and before any
# fit or reading of D4: each cosine's weight grows or shrinks with how well the molecule's best candidate matches.
#   D4  C, with b * cos + bt * cos * top_r and c * g + ct * g * top_g: top_r the molecule's highest ranker cosine (the mean
#       of three, over every candidate; part of the shortlist's score), top_g the molecule's highest GLACIER cosine among
#       its shortlisted candidates. Two new numbers, each free in sign: the ranker's effective weight is b + bt * top_r,
#       GLACIER's c + ct * top_g.
# D4 is nested in C, not in D3: D1 to D3 added nothing, and nesting D4 in D3 would carry their seven numbers.
COLS["D4"] = BASE_C + ["cos", "cos_top", "glacier", "g_top"]
NAMES.update({"cos_top": "bt", "g_top": "ct"})
# E, the manager's follow-up (committed at 13:50 CET in 84712a08, before any fit or reading of E1 or E2): step C's weights fitted on a
# larger population. C's fit uses the comparison sets of the development molecules (folds 0 to 4, never seen by the
# ranker) that GLACIER also never saw (not in MassSpecGym, any split): 168 sets. E uses those of every development
# molecule, GLACIER-seen or not.
#   E1  f, l, an, npflag, npobt, lambda, b free (as C), c held: at C's every-fold 4.3521 for the every-fold fit, and at C's
#       fit without fold k for the fit without fold k (so that no held-out answer reaches c).
#   E2  as E1, with c free on the molecules GLACIER never saw and a nuisance weight c_seen on GLACIER's term of the
#       molecules it saw (the fit only; the reading and a set use c for every molecule).
COLS["E1"] = BASE_C + ["cos"]
COLS["E2"] = BASE_C + ["cos", "glacier_u", "glacier_s"]
NAMES.update({"glacier_u": "c", "glacier_s": "c_seen"})
RULE_E = ("Written 18 November 2026 before any fit or reading of E1 or E2 (committed at 13:50 CET in 84712a08). E1 and E2 are cross-fitted by fold on every "
          "development molecule's comparison set (GLACIER-seen or not) and read out of fold on the 1,029 development molecules as C was "
          "(C's own stage run's terms), paired by molecule against C. A set is written only if E1 or E2 beats C with the 95 % interval of "
          "its pooled board-like difference wholly above zero and its board-like difference on the timsTOF standards alone not below zero "
          "(point estimate >= 0). Of the two, E1 (the simpler) is taken unless E2 qualifies and beats E1 with the interval of its pooled "
          "board-like difference wholly above zero. The set, from the weights fitted on every fold (E2: c_seen dropped), is read once on "
          "CASMI 2022 transfer and CASMI 2017 (the protocol's four rows, against the default, the vendor set and C) and on the guard "
          "(GNPS timsTOF stress, the base harness's samples). If the rule is not met, nothing outside is read.")
RULE_D4 = ("Written 18 November 2026 at 13:40 CET, after D1 to D3 were read (the rule chose none) and before any fit or reading of D4. "
           "D4 is read as D1 to D3 were, paired against C. It 'gains' when the 95 % interval of its pooled board-like difference against C "
           "lies wholly above zero and its board-like difference on the timsTOF standards alone is not below zero; then it is chosen, and "
           "otherwise nothing is proposed and the external check is not read.")


def log(m: str) -> None:
    print(time.strftime("%H:%M:%S"), m, flush=True)


def ion_modes(ds: str) -> pd.Series:
    """Each molecule's ion modes among its comparable spectra (simulated.FAMILY): 'H' all of the [M+H]+ family, 'N' all
    of the negative family, 'B' both, 'none' no comparable spectrum (no GLACIER term)."""
    import pyarrow.parquet as pq
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank.simulated import FAMILY
    t = pq.read_table(C.spectra_file(ds), columns=["molecule_id", "adduct"]).to_pandas()
    t["fam"] = [FAMILY.get(norm_adduct(a), "none") for a in t.adduct]
    g = t.groupby("molecule_id").fam.agg(lambda v: (("H" in set(v)), ("N" in set(v))))
    return g.map(lambda hn: "B" if hn[0] and hn[1] else "H" if hn[0] else "N" if hn[1] else "none")


def ranker_bend(mol: np.ndarray, cos: np.ndarray, knot: int = KNOT) -> np.ndarray:
    """max(0, cos - the molecule's knot-th highest cos) (the lowest when it has fewer candidates)."""
    perm = np.lexsort((-cos, mol))
    pm = mol[perm]
    starts = np.searchsorted(pm, pm)
    ends = np.searchsorted(pm, pm, side="right")
    kth_pos = np.minimum(starts + knot - 1, ends - 1)
    kth = np.empty(len(cos))
    kth[perm] = cos[perm][kth_pos]
    return np.maximum(0.0, cos - kth)


def glacier_bend(x: pd.DataFrame) -> np.ndarray:
    """max(0, g - the median g of the molecule's shortlisted rows with GLACIER's cosine); 0 without it. `x`: one
    capture's shortlisted rows (dataset, molecule_id, raw_glacier)."""
    g = x.raw_glacier.to_numpy(np.float64)
    med = pd.Series(g).groupby([x.dataset.to_numpy(), x.molecule_id.to_numpy()]).transform("median").to_numpy()
    return np.where(np.isfinite(g) & np.isfinite(med), np.maximum(0.0, g - med), 0.0)


class DevD(AR.Dev):
    """annotated_refit.Dev of the vendor set with the steps' columns: every checkpoint's cosine and the ranker bend in
    the full tables, and the GLACIER bend and the ion modes on the shortlisted rows."""

    def __init__(self, processes: int):
        super().__init__("vendor", processes)
        from pipeline.isomer_rank import scorers
        self.modes = {}
        for ds, f in self.fulls.items():
            for ck in CKS:
                raw = np.load(C.ENS / "pooled" / ck / f"{ds}.npy")[f.row]
                f.cos[ck] = np.nan_to_num(scorers.fill_missing_cosines(raw, f.mol, f.n_mol)[0], nan=0.0)
            f.hr = ranker_bend(f.mol, f.cos["mean3"])
            top = np.full(f.n_mol, -np.inf)
            np.maximum.at(top, f.mol, f.cos["mean3"])
            f.cos_top = f.cos["mean3"] * top[f.mol]
            self.modes[ds] = ion_modes(ds)
            gap = np.abs(np.mean([f.cos[k] for k in CKS], axis=0) - f.cos["mean3"])
            log(f"{ds}: mean of the three filled cosines vs the filled mean: max gap {gap.max():.2e}, rows with a gap > 1e-9 {int((gap > 1e-9).sum())}")
        self.sh = self.prep(self.sh)
        self.sets = AR.AVR.comparison_sets(self.sh[self.sh.fitted & self.sh.fold.isin(AR.FOLDS)])
        self.sets["p1"] = self.sets.prior.to_numpy()
        log(f"comparison sets: {self.sets.groupby(['dataset', 'molecule_id']).ngroups}; by ion mode: "
            f"{self.sets.drop_duplicates(["dataset", "molecule_id"])["mode"].value_counts().to_dict()}")
        # E's population: every development molecule's comparison set, GLACIER-seen or not
        gs = pd.concat([pd.DataFrame({"dataset": d.ds, "molecule_id": d.info.index.astype(str), "gseen": d.info.glacier_seen.astype(bool).to_numpy()})
                        for d in self.data], ignore_index=True)
        self.sh = self.sh.merge(gs, on=["dataset", "molecule_id"], how="left", validate="many_to_one")
        if self.sh.gseen.isna().any():
            raise ValueError("shortlisted rows of molecules outside the development molecules")
        self.sh["gseen"] = self.sh.gseen.astype(bool)
        g = self.sh.glacier.to_numpy()
        self.sh["glacier_u"], self.sh["glacier_s"] = g * ~self.sh.gseen.to_numpy(), g * self.sh.gseen.to_numpy()
        self.sets_all = AR.AVR.comparison_sets(self.sh[self.sh.fold.isin(AR.FOLDS)])
        self.sets_all["p1"] = self.sets_all.prior.to_numpy()
        u = self.sets_all.drop_duplicates(["dataset", "molecule_id"])
        self.population = {"development molecules": int(len(gs)), "of which GLACIER saw": int(gs.gseen.sum()),
                           "comparison sets of C (GLACIER never saw)": int(self.sets.groupby(["dataset", "molecule_id"]).ngroups),
                           "comparison sets of E (every development molecule)": int(len(u)), "of which GLACIER saw": int(u.gseen.sum()),
                           "E's sets by dataset": u.dataset.value_counts().to_dict()}
        log(f"populations: {self.population}")

    def prep(self, x: pd.DataFrame) -> pd.DataFrame:
        """The steps' columns of shortlisted rows: each checkpoint's cosine and the ranker bend (from the full table), the
        GLACIER bend (within these rows), the molecule's ion modes and GLACIER's cosine split by them."""
        x = x.copy()
        parts = []
        for ds, f in self.fulls.items():
            y = x[x.dataset == ds].copy()
            pos = pd.Series(np.arange(len(f.row)), index=f.row)
            i = pos.reindex(y.row.to_numpy()).to_numpy()
            if np.isnan(i).any():
                raise ValueError(f"{ds}: rows outside the full table")
            i = i.astype(np.int64)
            y["cos67"], y["cos50"], y["cosf30"] = f.cos["sim67"][i], f.cos["sim50"][i], f.cos["final30"][i]
            y["hr"] = f.hr[i]
            y["cos_top"] = f.cos_top[i]
            y["mode"] = self.modes[ds].reindex(y.molecule_id).fillna("none").to_numpy()
            parts.append(y)
        x = pd.concat(parts, ignore_index=True)
        x["hg"] = glacier_bend(x)
        g = x.raw_glacier.to_numpy(np.float64)
        gtop = pd.Series(np.where(np.isfinite(g), g, -np.inf)).groupby([x.dataset.to_numpy(), x.molecule_id.to_numpy()]).transform("max").to_numpy()
        x["g_top"] = np.where(np.isfinite(g) & np.isfinite(gtop), g * gtop, 0.0)
        for m in ("H", "N", "B"):
            x[f"glacier_{m}"] = x.glacier.to_numpy() * (x["mode"] == m).to_numpy()
        return x

    def weights_of(self, step: str, fitted: dict | None) -> dict:
        w = super().weights_of(step, None)
        w.update({"b67": 0.0, "b50": 0.0, "bf30": 0.0, "br": 0.0, "cg": 0.0, "cH": None, "cN": None, "cB": None, "split_b": False, "bt": 0.0, "ct": 0.0})
        if fitted:
            w.update({k: v for k, v in fitted.items() if k in w})
            w["split_b"] = "b67" in fitted
        return w

    def fit(self, step: str, s: pd.DataFrame, c_hold: float | None = None) -> dict:
        """annotated_refit.Dev.fit for a step that frees every weight of C: the offset is the captured prior with
        lambda0 * pop taken out, plus the formula fit (and c_hold * GLACIER's cosine when c is held: E1)."""
        from scipy.optimize import minimize
        cols = COLS[step]
        code = pd.factorize(s.dataset + "|" + s.molecule_id)[0]
        seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        ans = np.flatnonzero(s.is_answer.to_numpy())
        lens = np.diff(np.r_[seg, len(code)])
        X = s[cols].to_numpy(np.float64)
        off = s.p1.to_numpy() + s.formula.to_numpy() - self.lam0 * s["pop"].to_numpy()
        if c_hold is not None:
            off = off + c_hold * s.glacier.to_numpy()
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
            return -ll + AR.AVR.L2 * (w @ w), -grad + 2 * AR.AVR.L2 * w

        bounds = [(0.0, AR.BOUND) if c in ("flag_a", "obt_a") else (0.0, None) if c in NONNEG else (None, None) for c in cols]
        start = {"raw_frag": self.w["f"], "raw_loss": self.w["l"], "ana_v": self.w["an"], "flag_a": self.flag0, "obt_a": self.obt0, "pop": self.lam0,
                 "cos": self.b0, "glacier": self.c0, "cos67": self.b0 / 3, "cos50": self.b0 / 3, "cosf30": self.b0 / 3, "hr": 0.0, "hg": 0.0,
                 "glacier_H": self.c0, "glacier_N": self.c0, "glacier_B": self.c0, "cos_top": 0.0, "g_top": 0.0, "glacier_u": self.c0, "glacier_s": self.c0}
        x0 = np.array([float(start[c]) for c in cols])
        r = minimize(loss, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        return {**{NAMES[c]: round(float(v), 4) for c, v in zip(cols, r.x)}, **({"c": round(float(c_hold), 4)} if c_hold is not None else {}),
                "sets": int(len(seg)), "mean_log_probability": round(-float(r.fun), 4), "converged": bool(r.success)}

    # --------------------------------------------------------------------------------------------- the reading
    def spectral(self, f, w: dict) -> np.ndarray:
        s = (w["b67"] * f.cos["sim67"] + w["b50"] * f.cos["sim50"] + w["bf30"] * f.cos["final30"]) if w["split_b"] else w["b"] * f.cos["mean3"]
        return s + w["br"] * f.hr + w["bt"] * f.cos_top

    def terms(self, x: pd.DataFrame, w: dict) -> np.ndarray:
        if w["cH"] is not None:
            cg = np.select([x["mode"] == "H", x["mode"] == "N", x["mode"] == "B"], [w["cH"], w["cN"], w["cB"]], default=0.0)
        else:
            cg = w["c"]
        return (cg * x.glacier.to_numpy() + w["cg"] * x.hg.to_numpy() + w["ct"] * x.g_top.to_numpy() + w["f"] * x.raw_frag.to_numpy() + w["l"] * x.raw_loss.to_numpy()
                + w["an"] * x.ana_v.to_numpy())

    def read(self, w_by_fold: dict, sh: pd.DataFrame | None = None) -> pd.DataFrame:
        out = []
        for ds, f in self.fulls.items():
            x = (self.sh if sh is None else sh)
            x = x[x.dataset == ds]
            res = {k: self._read_full(f, w_by_fold[k], pd.Series(self.terms(x, w_by_fold[k]), index=x.row.to_numpy())) for k in AR.FOLDS}
            fold = pd.Series(f.fold, index=f.mol_ids)
            rec = {}
            for col in ("rr_twins", "rr_noref", "rr_pseudo", "entrants", "answer_entered"):
                v = pd.Series(np.nan, index=f.mol_ids)
                for k in AR.FOLDS:
                    sel = (fold == k).to_numpy()
                    v[sel] = res[k][col][sel]
                rec[col] = v
            df = pd.DataFrame(rec)
            df.index.name = "molecule_id"
            df = df.reindex(self.mols[ds]).fillna(0.0)
            out.append(df.assign(dataset=ds).reset_index())
        return pd.concat(out, ignore_index=True)

    def _read_full(self, f, w: dict, T_by_row: pd.Series) -> dict:
        """annotated_refit.Dev._read_full with the step's spectral term (in the shortlist's score) and terms."""
        from pipeline.isomer_rank import annotation_kind, score as S, structure_prior
        captured = np.isin(f.row, T_by_row.index.to_numpy())
        spec = self.spectral(f, w)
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
            s1 = p1 + f.formula + spec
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

    def capture_rows(self, name: str) -> pd.DataFrame:
        """A written set's capture on the development datasets (annotated_refit_capture.py): its shortlisted rows with
        the steps' columns."""
        sh = []
        for d in self.data:
            r = pd.read_parquet(AR.OUT / "captures" / f"S_{name}" / d.ds / "rows.parquet")
            r = r[r.shortlisted & r.molecule_id.isin(set(self.mols[d.ds]))]
            sh.append(r.assign(dataset=d.ds, glacier=np.nan_to_num(r.raw_glacier.to_numpy()), ana_v=r.raw_ana.to_numpy()))
        return self.prep(pd.concat(sh, ignore_index=True))


def by_scope(x: pd.DataFrame, y: pd.DataFrame) -> list:
    rows = []
    for scope, dss in SCOPES.items():
        sel = x.set_index(["dataset", "molecule_id"]).index.get_level_values(0).isin(dss)
        for col in ("rr_twins", "rr_noref", "rr_pseudo"):
            rows.append({"scope": scope, "reading": col, **AR.paired(x, y, col, sel)})
    return rows


def dev(a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    D = DevD(a.processes)
    rec = {"rule": RULE, "steps_defined": {k: [NAMES[c] for c in v] for k, v in COLS.items()}, "knot": KNOT, "fits": {}, "readings": {}, "reproduction": {}}
    base = json.loads((AR.OUT / "base_record" / "dev_vendor.json").read_text())
    # step C, fitted again here (it must equal the recorded fits), read with its own stage run's terms
    full = D.fit("C", D.sets)
    by_fold = {k: D.fit("C", D.sets[D.sets.fold != k]) for k in AR.FOLDS}
    rec["fits"]["C"] = {"all_folds": full, "by_fold": by_fold}
    keys = [NAMES[c] for c in COLS["C"]]
    gap = max(abs(full[k] - base["fits"]["C"]["all_folds"][k]) for k in keys)
    gap_f = max(abs(by_fold[f][k] - base["fits"]["C"]["by_fold"][f][k]) for f in AR.FOLDS for k in keys)
    rec["reproduction"]["C fits, largest difference from the recorded"] = {"every fold": gap, "by fold": gap_f}
    log(f"step C refitted: every fold {full}; largest difference from the recorded fits {gap} (every fold), {gap_f} (by fold)")
    name_c = AR.new_name("vendor", "C")
    shC = D.capture_rows(name_c)
    per = {"C": D.read({k: D.weights_of("C", by_fold[k]) for k in AR.FOLDS}, shC)}
    recC = pd.read_parquet(AR.OUT / "base_record" / "dev_vendor_C_exact_per_molecule.parquet")
    m = per["C"].merge(recC, on=["dataset", "molecule_id"], suffixes=("", "_rec"))
    rec["reproduction"]["C read with its own terms, molecules equal to the recorded"] = {c: int((m[c] == m[f"{c}_rec"]).sum()) for c in ("rr_twins", "rr_noref", "rr_pseudo")}
    rec["reproduction"]["molecules"] = int(len(m))
    recB = pd.read_parquet(AR.OUT / "base_record" / "dev_vendor_per_molecule.parquet")
    per["B (recorded)"] = recB[recB.config == "B"].drop(columns=["config"])
    per["default"] = recB[recB.config == "default"].drop(columns=["config"])
    per["written"] = recB[recB.config == "written"].drop(columns=["config"])
    rec["reproduction"]["C vs B, board-like (recorded +0.0266 [+0.0178, +0.0357])"] = AR.paired(per["C"], per["B (recorded)"], "rr_twins")
    log(f"reproduction: {rec['reproduction']}")
    prev = "C"
    for step in STEPS:
        full = D.fit(step, D.sets)
        by_fold = {k: D.fit(step, D.sets[D.sets.fold != k]) for k in AR.FOLDS}
        rec["fits"][step] = {"all_folds": full, "by_fold": by_fold}
        log(f"step {step}: every fold {full}")
        per[step] = D.read({k: D.weights_of(step, by_fold[k]) for k in AR.FOLDS}, shC)
        r = {"vs": prev, "rows": by_scope(per[step], per[prev]), "vs C": by_scope(per[step], per["C"]), "vs written": by_scope(per[step], per["written"]),
             "vs default": by_scope(per[step], per["default"]),
             "entrants_per_molecule": round(float(per[step].entrants.mean()), 2), "answers_entered_without_terms": int(per[step].answer_entered.sum())}
        rec["readings"][step] = r
        for row in r["rows"]:
            log(f"  {step} vs {prev} {row['scope']:36s} {row['reading']:9s} {row['diff']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}] (n {row['n']}, {row['up']} up, {row['down']} down)")
        log(f"  entrants {r['entrants_per_molecule']}, answers entered without terms {r['answers_entered_without_terms']}")
        prev = step
    chosen = None
    for step in reversed(STEPS):
        rows = rec["readings"][step]["rows"]
        pooled = next(x for x in rows if x["scope"] == "pooled" and x["reading"] == "rr_twins")
        tims = next(x for x in rows if x["scope"] == "timsTOF standards" and x["reading"] == "rr_twins")
        if pooled["lo"] > 0 and tims["diff"] >= 0:
            chosen = step
            break
    rec["chosen"] = chosen
    log(f"the rule chooses: {chosen}")
    pd.concat([v.assign(config=k) for k, v in per.items()], ignore_index=True).to_parquet(OUT / "dev_per_molecule.parquet", index=False)
    (OUT / "dev.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def dev4(a) -> None:
    """D4 (the form of this experiment's own), read as D1 to D3 were, against C (build/refit_steps/dev_d4.json)."""
    OUT.mkdir(parents=True, exist_ok=True)
    D = DevD(a.processes)
    rec = {"rule": RULE_D4, "step": [NAMES[c] for c in COLS["D4"]], "fits": {}}
    shC = D.capture_rows(AR.new_name("vendor", "C"))
    per = {}
    for step in ("C", "D4"):
        full = D.fit(step, D.sets)
        by_fold = {k: D.fit(step, D.sets[D.sets.fold != k]) for k in AR.FOLDS}
        rec["fits"][step] = {"all_folds": full, "by_fold": by_fold}
        log(f"step {step}: every fold {full}")
        per[step] = D.read({k: D.weights_of(step, by_fold[k]) for k in AR.FOLDS}, shC)
    r = {"rows": by_scope(per["D4"], per["C"]), "entrants_per_molecule": round(float(per["D4"].entrants.mean()), 2),
         "answers_entered_without_terms": int(per["D4"].answer_entered.sum())}
    for row in r["rows"]:
        log(f"  D4 vs C {row['scope']:36s} {row['reading']:9s} {row['diff']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}] (n {row['n']}, {row['up']} up, {row['down']} down)")
    log(f"  entrants {r['entrants_per_molecule']}, answers entered without terms {r['answers_entered_without_terms']}")
    # the effective weights over the molecules (every-fold fit): b + bt * top_r, c + ct * top_g
    w = rec["fits"]["D4"]["all_folds"]
    eff = {}
    for ds, f in D.fulls.items():
        top = np.full(f.n_mol, -np.inf)
        np.maximum.at(top, f.mol, f.cos["mean3"])
        eff[ds] = {"top_r quartiles": [round(float(q), 3) for q in np.percentile(top, [25, 50, 75])],
                   "b + bt * top_r quartiles": [round(float(w["b"] + w["bt"] * q), 2) for q in np.percentile(top, [25, 50, 75])]}
    gt = shC.groupby(["dataset", "molecule_id"]).raw_glacier.max().dropna()
    eff["top_g quartiles"] = [round(float(q), 3) for q in np.percentile(gt, [25, 50, 75])]
    eff["c + ct * top_g quartiles"] = [round(float(w["c"] + w["ct"] * q), 2) for q in np.percentile(gt, [25, 50, 75])]
    r["effective_weights"] = eff
    log(f"  effective weights: {eff}")
    pooled = next(x for x in r["rows"] if x["scope"] == "pooled" and x["reading"] == "rr_twins")
    tims = next(x for x in r["rows"] if x["scope"] == "timsTOF standards" and x["reading"] == "rr_twins")
    rec["reading"] = r
    rec["chosen"] = "D4" if pooled["lo"] > 0 and tims["diff"] >= 0 else None
    log(f"the rule (D4) chooses: {rec['chosen']}")
    pd.concat([v.assign(config=k) for k, v in per.items()], ignore_index=True).to_parquet(OUT / "dev_d4_per_molecule.parquet", index=False)
    (OUT / "dev_d4.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def insample(a) -> None:
    """Information only, read after the rule: each step with its weights fitted on every development fold (in sample),
    against C read the same way, pooled and on the timsTOF standards (build/refit_steps/insample.json)."""
    D = DevD(a.processes)
    fits = {**json.loads((OUT / "dev.json").read_text())["fits"], "D4": json.loads((OUT / "dev_d4.json").read_text())["fits"]["D4"]}
    shC = D.capture_rows(AR.new_name("vendor", "C"))
    per = {s: D.read({k: D.weights_of(s, fits[s]["all_folds"]) for k in AR.FOLDS}, shC) for s in ("C", "D1", "D2", "D3", "D4")}
    out = {"how": "in sample: every step's weights fitted on every development fold, read on the same molecules with step C's own stage run's terms", "rows": []}
    for s in ("D1", "D2", "D3", "D4"):
        for row in by_scope(per[s], per["C"]):
            out["rows"].append({"step": s, "against": "C", **row})
            if row["reading"] == "rr_twins" and row["scope"] != "Public natural products never seen":
                log(f"in sample {s} vs C {row['scope']:20s} {row['diff']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}]")
    (OUT / "insample.json").write_text(json.dumps(out, indent=1) + "\n")


E_WEIGHTS = ("f", "l", "an", "npflag", "npobt", "lambda", "b", "c")


def spread(fits: dict, names) -> dict:
    """Each weight's every-fold value and its range and standard deviation over the five fits without one fold."""
    out = {}
    for k in names:
        v = np.array([fits["by_fold"][f][k] for f in AR.FOLDS], float)
        out[k] = {"every_fold": fits["all_folds"][k], "min": round(float(v.min()), 4), "max": round(float(v.max()), 4), "sd": round(float(v.std(ddof=1)), 4)}
    return out


def dev_e(a) -> None:
    """E1 and E2 (the manager's follow-up), read as C was, against C and E2 against E1 (build/refit_steps/dev_e.json)."""
    OUT.mkdir(parents=True, exist_ok=True)
    D = DevD(a.processes)
    rec = {"rule": RULE_E, "population": D.population, "fits": {}, "spread": {}, "readings": {}}
    shC = D.capture_rows(AR.new_name("vendor", "C"))
    fits = {"C": {"all_folds": D.fit("C", D.sets), "by_fold": {k: D.fit("C", D.sets[D.sets.fold != k]) for k in AR.FOLDS}}}
    fits["E1"] = {"all_folds": D.fit("E1", D.sets_all, c_hold=fits["C"]["all_folds"]["c"]),
                  "by_fold": {k: D.fit("E1", D.sets_all[D.sets_all.fold != k], c_hold=fits["C"]["by_fold"][k]["c"]) for k in AR.FOLDS}}
    fits["E2"] = {"all_folds": D.fit("E2", D.sets_all), "by_fold": {k: D.fit("E2", D.sets_all[D.sets_all.fold != k]) for k in AR.FOLDS}}
    per = {}
    for s, ft in fits.items():
        log(f"{s}: every fold {ft['all_folds']}")
        rec["spread"][s] = spread(ft, E_WEIGHTS + (("c_seen",) if s == "E2" else ()))
        log(f"{s}: spread {rec['spread'][s]}")
        per[s] = D.read({k: D.weights_of("C", ft["by_fold"][k]) for k in AR.FOLDS}, shC)
    rec["fits"] = fits
    for x, y in (("E1", "C"), ("E2", "C"), ("E2", "E1")):
        rows = by_scope(per[x], per[y])
        rec["readings"][f"{x} vs {y}"] = {"rows": rows, "entrants_per_molecule": round(float(per[x].entrants.mean()), 2),
                                          "answers_entered_without_terms": int(per[x].answer_entered.sum())}
        for row in rows:
            log(f"  {x} vs {y} {row['scope']:36s} {row['reading']:9s} {row['diff']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}] (n {row['n']}, {row['up']} up, {row['down']} down)")
    rec["levels_C"] = {sc: {c: round(float(per["C"][per["C"].dataset.isin(dss)][c].mean()), 4) for c in ("rr_twins", "rr_noref", "rr_pseudo")} for sc, dss in SCOPES.items()}

    def get(key, scope):
        return next(r for r in rec["readings"][key]["rows"] if r["scope"] == scope and r["reading"] == "rr_twins")

    ok = {s: get(f"{s} vs C", "pooled")["lo"] > 0 and get(f"{s} vs C", "timsTOF standards")["diff"] >= 0 for s in ("E1", "E2")}
    chosen = "E2" if ok["E2"] and get("E2 vs E1", "pooled")["lo"] > 0 else "E1" if ok["E1"] else "E2" if ok["E2"] else None
    rec["qualifies"], rec["chosen"] = ok, chosen
    log(f"qualifies {ok}; the rule (E) chooses: {chosen}")
    pd.concat([v.assign(config=k) for k, v in per.items()], ignore_index=True).to_parquet(OUT / "dev_e_per_molecule.parquet", index=False)
    (OUT / "dev_e.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")


def write_e(a) -> None:
    """weight_sets/<the vendor set>-refit-<e1|e2>.json: the vendor set's block entry for entry, with the chosen step's
    weights fitted on every development fold (build/refit_steps/dev_e.json; E2's c_seen is the fit's only). No number
    typed; nothing written when the rule chose none."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.reference import git_commit
    rec = json.loads((OUT / "dev_e.json").read_text())
    step = rec["chosen"]
    if step is None:
        log("the rule chose no step: nothing written")
        return
    src = AR.VENDOR
    block = {k: v for k, v in json.loads(W.set_file(src).read_text()).items() if k != "provenance"}
    fit = rec["fits"][step]["all_folds"]
    for k in E_WEIGHTS:
        block[k] = fit[k]
    name = f"{src}-refit-{step.lower()}"
    block["provenance"] = {
        "written_by": "pipeline/results/isomer_rank/scripts/refit_steps.py write-e (from build/refit_steps/dev_e.json: no number typed)",
        "record": "pipeline/results/isomer_rank/refit_steps.json", "date": time.strftime("%Y-%m-%d"), "git_commit": git_commit(),
        "of": f"{src}, entry for entry as recorded, but the weights below", "step": step,
        "refitted": {"weights": list(E_WEIGHTS), "comparison_sets": fit["sets"], "mean_log_probability": fit["mean_log_probability"],
                     "spread_between_folds": rec["spread"][step], "c": "held at step C's" if step == "E1" else "fitted on the molecules GLACIER never saw"},
        "fit": "annotated_refit.py's (the stage's own), on every development molecule's comparison set, GLACIER-seen or not",
        "chosen_by": RULE_E, "decision": "a candidate set, not the default (exp-refit-steps)"}
    path = W.set_file(name)
    path.write_text(json.dumps(block, indent=1, ensure_ascii=False) + "\n")
    log(f"wrote {path}")


RECORD = ROOT / "pipeline/results/isomer_rank/refit_steps.json"


def record(a) -> None:
    """The committed record: the rules, the fits, the readings and the reproduction of D1 to D3 (dev.json), D4
    (dev_d4.json), the in-sample reading (insample.json) and step C's external reading recomputed from
    exp-annotated-refit's stage runs (repro/)."""
    ext = OUT / "repro" / f"external_{AR.new_name('vendor', 'C')}.json"
    rec = {"branch": "exp-refit-steps", "steps_D1_to_D3": json.loads((OUT / "dev.json").read_text()),
           "step_D4": json.loads((OUT / "dev_d4.json").read_text()), "in_sample": json.loads((OUT / "insample.json").read_text()),
           "reproduction_of_C_external": json.loads(ext.read_text()) if ext.exists() else None,
           "steps_E": json.loads((OUT / "dev_e.json").read_text()) if (OUT / "dev_e.json").exists() else None,
           "decision": "the rule chose no step (D1 to D3), D4 does not gain, and neither E1 nor E2 meets the rule of E: nothing proposed, "
                       "the external check and the guard not read"}
    RECORD.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    log(f"wrote {RECORD}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--processes", type=int, default=4)
    d4 = sub.add_parser("dev4")
    d4.add_argument("--processes", type=int, default=4)
    i = sub.add_parser("insample")
    i.add_argument("--processes", type=int, default=4)
    sub.add_parser("record")
    de = sub.add_parser("dev-e")
    de.add_argument("--processes", type=int, default=4)
    sub.add_parser("write-e")
    a = ap.parse_args()
    {"dev": dev, "dev4": dev4, "insample": insample, "record": record, "dev-e": dev_e, "write-e": write_e}[a.cmd](a)


if __name__ == "__main__":
    main()
