"""Every weight of the default set fitted together, on natural products (17 November 2026): a harness and its fits.

The default set `ranker-glacier-fragments-analogues` scores a candidate as

    class term (q) + lambda * pop + a * formula fit + b * ranker cosine + c * GLACIER cosine + f * frag + l * loss + an * ana

the last four on each molecule's shortlist (the first 100 by the `ranker` set's score, library off). Its weights were
fitted in layers on different molecules. This script reads them again together.

  build    one table per dataset (build/joint_fit/<dataset>.npz, this checkout's build/): every candidate row of the
           default set's runs (the stage's rows: the first of each key), the formula fit, pop, the class term at
           q = 1/3, the ranker's cosine (the cosine cache, filled as the stage fills it), the shortlist (the `ranker`
           set's first 100, recomputed and checked against the term tables), GLACIER's cosine on it
           (build/simulated_feature/cosines), the fragment, loss and analogue terms on it (the equal centring's tables),
           the accepted answers, and the library's promoted keys under `twins` and `noref` (formula-only's runs, as
           pipeline_readings.py assembles the other sets' orders). Checks that the default set's weights give the
           default run's places, molecule by molecule.
  fit      the fits (i)-(v) and the temperature, cross-fitted over folds 0 to 4 on the development molecules, their
           out-of-fold readings against the default, and the rule's choice: build/joint_fit/fits.json.
  external the chosen vector read once on CASMI 2022 transfer and CASMI 2017: build/joint_fit/external.json.

The shortlist is held at the default's (the `ranker` set's a, lambda, b), as the design's section 2 says the shortlist
step does; `fit` counts the molecules whose shortlist would change under each vector's own a, lambda and b.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py build
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py fit
  .venv/bin/python -I pipeline/results/isomer_rank/scripts/joint_fit.py external
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_to_isomer import ROOT  # noqa: E402
from pipeline.isomer_rank import score  # noqa: E402
from pipeline.paths import INPUTS  # noqa: E402

DEFAULT_SET = "ranker-glacier-fragments-analogues"
BASELINE = Path("/home/dean/mass-spec-pubchem-only-share/build/evaluation_runs/branches/pubchem-only-share")  # the default set's runs (read-only)
READING = ROOT / "pipeline/results/evaluation/readings/pubchem-only-share/per_molecule.csv"  # their reading, one row per molecule
COSINES = INPUTS / "evaluation_cosines" / "sim67"  # the ranker's cosines of every candidate row
GLACIER = INPUTS / "simulated_feature" / "cosines"  # GLACIER's cosine of every shortlisted row
TABLES = Path("/home/dean/mass-spec-ranking-stage-decoupled/build/centring/tables/equal")  # frag, loss, ana of the equal centring
OUT = ROOT / "build" / "joint_fit"
VIEW = "up_to_3_spectra"
DEV = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
EXTERNAL = ("casmi2022_transfer", "casmi2017")
CUT = 25
NAMES = ("a", "lambda", "b", "c", "f", "l", "an")  # the weights, in the order of the vector


def default_weights() -> dict:
    from pipeline.isomer_rank.combiner import resolve
    r = resolve(DEFAULT_SET)
    return {k: float(r[k]) for k in NAMES}


def keys_in_order(run: Path, promoted_only: bool) -> dict:
    t = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "promoted"]).to_pandas()
    if promoted_only:
        t = t[t.promoted]
    return {m: g.key.tolist() for m, g in t.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}


def build(ds: str, log=print, compute: bool = False, processes: int = 5) -> None:
    from pipeline.evaluation import catalog
    from pipeline.formula_rank.stage import sha256
    from pipeline.isomer_rank.combiner import resolve
    from pipeline.isomer_rank.cosine_cache import Cache
    from pipeline.isomer_rank.scorers import fill_missing_cosines
    from pipeline.isomer_rank import shortlist
    t0 = time.time()
    tree = BASELINE / ds / VIEW
    cand = tree / "formula_to_isomer"
    cache = Cache(COSINES / ds)
    if sha256(cand / "candidates.parquet") != cache.record["candidates"]["sha256"]:
        raise ValueError(f"{cache.path} is the cosine cache of other candidates than {cand}")
    molecules = sorted(pq.read_table(cand / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
    cols = ["molecule_id", "key", "formula_key", "formula_rank", "formula_llr", "pmid_count", "patent_count", *score.ANNOTATION_FLAGS]
    t = pq.read_table(cand / "candidates.parquet", columns=cols)
    mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
    keys = t.column("key").combine_chunks().cast(pa.string())
    ki = pc.dictionary_encode(keys).indices.to_numpy().astype(np.int64)
    _, first = np.unique(mol * (int(ki.max()) + 1) + ki, return_index=True)
    rows = np.sort(first)  # the stage's rows: the first of each (molecule, key)
    cos_all, without, _ = fill_missing_cosines(np.asarray(cache.cosine), mol, len(molecules))
    if without.any():
        raise ValueError(f"{ds}: {int(without.sum())} molecules without a ranker cosine (the no-cosine rule is not in this harness)")
    mol = mol[rows]
    key = np.asarray(keys.take(pa.array(rows)).to_pylist(), object)
    col = {c: t.column(c).to_numpy(zero_copy_only=False)[rows] for c in cols if c not in ("molecule_id", "key")}
    cos = cos_all[rows]
    del t, cos_all
    n_mol = len(molecules)
    ann = score.annotated(col)
    pop = score.pop(col["pmid_count"], col["patent_count"])
    cls = score.class_term(ann, mol, score.Q, n_mol)
    llr = np.asarray(col["formula_llr"], np.float64)
    frank = np.asarray(col["formula_rank"], np.int64)
    R = resolve("ranker")
    R_set = resolve(DEFAULT_SET)
    s1 = cls + R["lambda"] * pop + R["a"] * llr + R["b"] * cos
    short = shortlist.rows(mol, s1, frank, 100)
    in_short = np.zeros(len(mol), bool)
    in_short[short] = True
    names = np.asarray(molecules, object)
    frame = pd.DataFrame({"molecule_id": names[mol], "key": key})
    sl = frame[in_short]
    # the shortlisted rows' terms
    g = pd.read_parquet(GLACIER / f"{ds}.parquet", columns=["molecule_id", "key", "glacier", "simulated", "n_compared"])
    fr = pd.read_parquet(TABLES / "fragments" / f"{ds}.parquet", columns=["molecule_id", "key", "frag", "loss", "centring"]) if (TABLES / "fragments" / f"{ds}.parquet").exists() and not compute else None
    an = pd.read_parquet(TABLES / "analogues" / f"{ds}.parquet", columns=["molecule_id", "key", "ana", "centring"]) if (TABLES / "analogues" / f"{ds}.parquet").exists() and not compute else None
    j = sl.reset_index().merge(g, on=["molecule_id", "key"], how="left", validate="one_to_one")
    if len(g) != len(sl) or j.glacier.isna().all():
        raise ValueError(f"{ds}: GLACIER's table ({len(g)} rows) is not the shortlist ({len(sl)} rows)")
    glac = np.zeros(len(mol))
    glac[j["index"].to_numpy()] = j.glacier.fillna(0.0).to_numpy()
    frag, loss, ana = np.zeros(len(mol)), np.zeros(len(mol)), np.zeros(len(mol))
    if fr is not None:
        if set(fr.centring) != {"equal"} or set(an.centring) != {"equal"}:
            raise ValueError(f"{ds}: the term tables are not of the equal centring")
        for tab, names_ in ((fr, ("frag", "loss")), (an, ("ana",))):
            jj = sl.reset_index().merge(tab, on=["molecule_id", "key"], how="left", validate="one_to_one")
            if len(tab) != len(sl) or jj[list(names_)].isna().any().any():
                raise ValueError(f"{ds}: a term table is not the shortlist's")
            for n_, arr in zip(names_, (frag, loss) if names_[0] == "frag" else (ana,)):
                arr[jj["index"].to_numpy()] = jj[n_].to_numpy()
        tables = "equal centring tables"
    else:  # the stage's own scorers over the shortlist, the equal centring (as the default run computed them)
        from pipeline.isomer_rank import scorers
        rec = json.loads((tree / f"isomer_rank_{DEFAULT_SET.replace('-', '_')}_nolib" / "record.json").read_text())
        spectra = Path(rec["input"]["spectra"])
        fspec, of_mol, _ = scorers.query_spectra(spectra, molecules)
        centre = np.ones(len(short))
        fk = np.asarray(col["formula_key"])
        frag, loss, _ = scorers.fragments(cand, rows, mol, short, centre, fk, fspec, of_mol, 100, R_set["eps"], processes, log)
        ana, _ = scorers.analogues(cand, rows, mol, short, centre, fk, key, molecules, fspec, of_mol, Path(rec["config"]["analogue"]["reference"]),
                                   Path(rec["config"]["analogue"]["hide"]["path"]), Path(rec["config"]["analogue"]["structures"]), 100,
                                   R_set["analogue_eps"], processes, log)
        frag, loss, ana = (np.nan_to_num(np.asarray(x, np.float64)) for x in (frag, loss, ana))
        tables = "computed by the stage's scorers"
    # the answers and the library's promoted keys
    accepted = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    is_ans = np.fromiter((k in accepted.get(m, ()) for m, k in zip(frame.molecule_id.to_numpy(), key)), bool, len(key))
    prom = {cond: keys_in_order(tree / f"isomer_rank_formula_only_{cond}", True) for cond in ("twins", "noref")}
    pos = {m: i for i, m in enumerate(molecules)}
    out = {}
    for cond, p in prom.items():
        n_prom = np.zeros(n_mol, np.int64)
        ans_prom = np.full(n_mol, 0, np.int64)  # the place of the first accepted promoted key (0: none)
        is_prom = np.zeros(len(mol), bool)
        for m, ks in p.items():
            i = pos[m]
            n_prom[i] = len(ks)
            acc = accepted.get(m, ())
            ans_prom[i] = next((r + 1 for r, k in enumerate(ks) if k in acc), 0)
        pk = set((m, k) for m, ks in p.items() for k in ks)
        if pk:
            is_prom = np.fromiter(((m, k) in pk for m, k in zip(frame.molecule_id.to_numpy(), key)), bool, len(key))
        out[f"n_prom_{cond}"], out[f"ans_prom_{cond}"], out[f"is_prom_{cond}"] = n_prom, ans_prom, is_prom
    pop_t = catalog.population(ds).set_index("case_id")
    glacier_seen = pop_t.in_massspecgym_any_split.reindex(molecules).fillna(False).astype(bool).to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{ds}.npz", mol=mol, frank=frank, llr=llr, pop=pop, cls=cls, ann=ann, cos=cos, short=in_short, glac=glac, frag=frag, loss=loss, ana=ana,
             is_ans=is_ans, molecules=np.asarray(molecules, str), glacier_seen=glacier_seen, **out)
    log(f"{ds}: {len(mol):,} rows, {n_mol:,} molecules, shortlist {in_short.sum():,} rows ({tables}); {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------------------ reading

class Data:
    """One dataset's table (build's npz) with its molecules' strata from the default set's reading."""

    def __init__(self, ds: str):
        z = np.load(OUT / f"{ds}.npz", allow_pickle=False)
        self.ds = ds
        for k in z.files:
            setattr(self, k, z[k])
        self.n_mol = len(self.molecules)
        self.F = np.column_stack([self.llr, self.pop, self.cos, self.glac, self.frag, self.loss, self.ana])  # a, lambda, b, c, f, l, an
        self.base = self.cls.copy()
        self.mask_short = np.column_stack([np.ones(len(self.mol), bool)] * 3 + [self.short] * 4)
        rd = pd.read_csv(READING, low_memory=False)
        rd = rd[(rd.dataset == ds) & (rd.view == VIEW)].set_index("case_id")
        self.reading = rd
        self.in_reading = np.isin(self.molecules, rd.index.to_numpy())
        r = rd.reindex(self.molecules)
        self.reachable = r.structure_availability.eq("independently_available").to_numpy()
        self.trained_on = r.trained_on.fillna(True).astype(bool).to_numpy()
        self.fold = pd.to_numeric(r.fold, errors="coerce").fillna(-1).astype(int).to_numpy()
        self.noref_left = (r.n_target_references_surviving.fillna(0) == 0).to_numpy()
        self.pubchem_only = r.pubchem_only.fillna(False).astype(bool).to_numpy()
        self.pmid = r.max_pmid_count.fillna(0).to_numpy()
        self.default_place = {cond: r[f"place_{DEFAULT_SET.replace('-', '_')}_{cond}"].to_numpy() for cond in ("nolib", "twins", "noref")}
        # the n_spectra / adduct conditions for the temperature
        self.n_spectra = r.n_spectra.fillna(0).astype(int).to_numpy()
        # the molecules' row ranges (rows sorted by molecule)
        self.starts = np.searchsorted(self.mol, np.arange(self.n_mol))
        self.ends = np.searchsorted(self.mol, np.arange(self.n_mol), side="right")

    def total(self, w: np.ndarray, temp: np.ndarray | None = None) -> np.ndarray:
        """The score per row for the weights w (a, lambda, b, c, f, l, an); the terms beyond the shortlist are 0 there.
        temp: a per-molecule scale of the spectral terms (b, c, f, l, an), or None."""
        if temp is None:
            return self.base + self.F @ w
        t = temp[self.mol]
        return self.base + self.F[:, :2] @ w[:2] + t * (self.F[:, 2:] @ w[2:])

    def places(self, s: np.ndarray, cond: str = "twins") -> np.ndarray:
        """The place of the first accepted answer per molecule under the score s (the stage's order: score descending,
        then formula rank, then row; under `twins` / `noref` formula-only's promoted keys first); NaN when no answer is
        among the candidates."""
        mol, ans = self.mol, self.is_ans
        if cond == "nolib":
            excl = np.zeros(len(mol), bool)
            n_prom = np.zeros(self.n_mol, np.int64)
            ans_prom = np.zeros(self.n_mol, np.int64)
        else:
            excl, n_prom, ans_prom = getattr(self, f"is_prom_{cond}"), getattr(self, f"n_prom_{cond}"), getattr(self, f"ans_prom_{cond}")
        cand = ans & ~excl
        # the best answer row per molecule: highest score, then lowest formula rank, then lowest row
        idx = np.flatnonzero(cand)
        order = np.lexsort((idx, self.frank[idx], -s[idx], mol[idx]))
        idx = idx[order]
        first_of = np.r_[True, mol[idx][1:] != mol[idx][:-1]]
        best = idx[first_of]
        bm = mol[best]
        best_s = np.full(self.n_mol, np.nan)
        best_s[bm] = s[best]
        best_f = np.zeros(self.n_mol, np.int64)
        best_f[bm] = self.frank[best]
        best_r = np.zeros(self.n_mol, np.int64)
        best_r[bm] = best
        has = np.zeros(self.n_mol, bool)
        has[bm] = True
        bs, bf, br = best_s[mol], best_f[mol], best_r[mol]
        rows = np.arange(len(mol))
        ahead = has[mol] & ~excl & ((s > bs) | ((s == bs) & ((self.frank < bf) | ((self.frank == bf) & (rows < br)))))
        n_ahead = np.bincount(mol, weights=ahead, minlength=self.n_mol)
        place = np.where(has, n_prom + 1 + n_ahead, np.nan)
        place = np.where(ans_prom > 0, ans_prom.astype(float), place)
        return place

    def rr(self, place: np.ndarray, board: bool = True) -> np.ndarray:
        r = np.where(place <= CUT, 1.0 / place, 0.0)
        r = np.nan_to_num(r)
        return np.where(self.reachable, r, 0.0) if board else r


def check(ds: str, log=print) -> dict:
    d = Data(ds)
    w = np.array([default_weights()[k] for k in NAMES])
    s = d.total(w)
    out = {}
    for cond in ("nolib", "twins", "noref"):
        p = d.places(s, cond)
        ref = d.default_place[cond]
        sel = d.in_reading
        a = np.where(p <= 100, p, np.nan)[sel]
        b = ref[sel]
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        mrr_h = float(np.where(a <= CUT, 1 / a, 0).mean()) if len(a) else np.nan
        mrr_d = float(np.nan_to_num(np.where(b <= CUT, 1 / b, 0)).mean())
        out[cond] = {"molecules": int(sel.sum()), "same_place": int(same.sum()), "mrr@25_harness": round(float(np.nan_to_num(np.where(a <= CUT, 1 / a, 0)).mean()), 4),
                     "mrr@25_default_run": round(mrr_d, 4), "differ": [str(m) for m in d.molecules[sel][~same][:10]]}
    log(f"{ds}: {json.dumps(out)}")
    return out


# ------------------------------------------------------------------------------------------------------------- the fits

L2 = 1e-4  # fit.py's
MIX = {"0": 0.58, "1-9": 0.26, "10-99": 0.07, "100+": 0.10}  # CASMI 2022 transfer's answers by PubMed records (a composition fact)
SEED = 0
BOOT = 2000
RULE = ("Written before any fit was read (17 November 2026). The candidates are the fits (i) to (iv), by the conditional log-likelihood, and (v), "
        "a direct search of board-like MRR@25. Each is read out of fold (a fold with the weights fitted on the other four) against the default set, "
        "board-like MRR@25 paired by molecule, on Enveda natural products (all), TIMS Bench plant standards (all) and Public natural products (the "
        "molecules the ranker never saw), and on the three pooled (each molecule once). The chosen vector is the log-likelihood fit with the largest "
        "pooled out-of-fold gain; (v) is chosen in its place only when it beats that fit on every one of the three development datasets with the "
        "paired interval's lower end above zero on each. The shipped weights are the chosen fit on every development fold. The chosen vector is read "
        "once on CASMI 2022 transfer and CASMI 2017. It is written as a set of weights when (a) the key row's (172 molecules) paired difference is "
        "above zero with its interval's lower end above -0.02, and (b) Enveda natural products' out-of-fold interval has its lower end above -0.02 "
        "(the design's section 7 rule, with the gain above zero for a proposal).")

AMENDMENT = ("Written after the development diagnostics (diagnose) and before any reading of the external check (17 November 2026). The "
             "rule's choice, (iii), is read first, and that reading counts. Its development gain sits in the answers with 10 or more PubMed "
             "records and it loses on those with none (-0.024 [-0.047, -0.002], 104 molecules); reweighted to CASMI 2022 transfer's documentation "
             "mix it gains +0.006, against +0.020 for (iv), the fit weighted to that mix, which gains in every PubMed stratum. The development "
             "datasets hold no PubChem-only answer, so they cannot rank the fits on what the board holds most. So (iv) is read second, and "
             "reported as a second reading. The same shipping rule applies to each; if (iii) fails it and (iv) passes, (iv) may be written as a "
             "set, marked as the second reading and not the pre-registered choice.")


def stratum(pmid: np.ndarray) -> np.ndarray:
    return np.select([pmid <= 0, pmid < 10, pmid < 100], ["0", "1-9", "10-99"], "100+")


class Groups:
    """The softmax groups of a fit: per eligible molecule the rows of its shortlist (or of the answer's formula and
    class within it), with the features, the offset and the answer rows."""

    def __init__(self, data: list, select, within: bool = False, held: np.ndarray | None = None):
        Xs, offs, anss, segs, mols, dss, folds, strata_ = [], [], [], [], [], [], [], []
        n = 0
        for d in data:
            ok = select(d)
            rows = np.flatnonzero(d.short & ok[d.mol])
            ans_short = np.zeros(d.n_mol, bool)
            ans_short[d.mol[rows[d.is_ans[rows]]]] = True
            if within:  # the answer's formula and class: the best-scoring answer row by the default's score
                w0 = np.array([default_weights()[k] for k in NAMES])
                s0 = d.total(w0)
                ar = rows[d.is_ans[rows]]
                ar = ar[np.lexsort((-s0[ar], d.mol[ar]))]
                ar = ar[np.r_[True, d.mol[ar][1:] != d.mol[ar][:-1]]]
                fr = np.full(d.n_mol, -1)
                an = np.zeros(d.n_mol, bool)
                fr[d.mol[ar]] = d.frank[ar]
                an[d.mol[ar]] = d.ann[ar]
                rows = rows[(d.frank[rows] == fr[d.mol[rows]]) & (d.ann[rows] == an[d.mol[rows]])]
            m = d.mol[rows]
            cnt = np.bincount(m, minlength=d.n_mol)
            keep_m = ans_short & (cnt >= 2)
            rows = rows[keep_m[m]]
            m = d.mol[rows]
            X = d.F[rows]
            off = d.base[rows].copy()
            if held is not None:
                off = off + X[:, held] @ np.array([default_weights()[k] for k in np.array(NAMES)[held]])
            Xs.append(X)
            offs.append(off)
            anss.append(d.is_ans[rows])
            mols.append(m + n)
            ms = np.unique(m)
            dss += [d.ds] * len(ms)
            folds.append(d.fold[ms])
            strata_.append(stratum(d.pmid[ms]))
            n += d.n_mol
        self.X = np.concatenate(Xs)
        self.off = np.concatenate(offs)
        self.ans = np.concatenate(anss)
        mol = np.concatenate(mols)
        self.seg = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]])
        self.lens = np.diff(np.r_[self.seg, len(mol)])
        self.dataset = np.array(dss)
        self.fold = np.concatenate(folds)
        self.stratum = np.concatenate(strata_)
        self.held = held

    def fit(self, use: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        from scipy.optimize import minimize
        free = np.ones(self.X.shape[1], bool) if self.held is None else ~self.held
        keep_rows = np.repeat(use, self.lens)
        X, off, ans = self.X[keep_rows][:, free], self.off[keep_rows], self.ans[keep_rows]
        lens = self.lens[use]
        seg = np.r_[0, np.cumsum(lens)[:-1]]
        w_mol = np.full(len(lens), 1.0 / len(lens)) if weight is None else weight[use] / weight[use].sum()
        row_w = np.repeat(w_mol, lens)
        sd = X.std(0)
        sd[sd == 0] = 1.0
        Xs = X / sd  # the fit in standardised units, the penalty in the original ones (as fit.py's)

        def loss(v):
            z = Xs @ v + off
            top = np.maximum.reduceat(z, seg)
            e = np.exp(z - np.repeat(top, lens))
            tot = np.add.reduceat(e, seg)
            ea = np.add.reduceat(np.where(ans, e, 0.0), seg)
            ll = (w_mol * (np.log(ea) - np.log(tot))).sum()
            p_all = row_w * e / np.repeat(tot, lens)
            p_ans = row_w * np.where(ans, e, 0.0) / np.repeat(ea, lens)
            grad = Xs.T @ (p_ans - p_all)
            w = v / sd
            return -ll + L2 * (w @ w), -grad + 2 * L2 * w / sd

        r = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
        out = np.array([default_weights()[k] for k in NAMES])
        out[free] = r.x / sd
        return out


def mix_weights(g: Groups) -> np.ndarray:
    counts = pd.Series(g.stratum).value_counts()
    total = sum(MIX.values())
    return np.array([MIX[s] / total / counts[s] for s in g.stratum])


def boot(x: np.ndarray, rng) -> list:
    if len(x) == 0:
        return [np.nan, np.nan, np.nan]
    idx = rng.integers(0, len(x), (BOOT, len(x)))
    m = x[idx].mean(1)
    return [round(float(x.mean()), 4), round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]


def oof_rr(d: Data, per_fold: dict, cond: str = "twins", board: bool = True, temp=None) -> np.ndarray:
    """Each molecule's reciprocal rank with the weights fitted without its fold (per_fold: fold -> vector; a molecule
    outside folds 0 to 4 takes per_fold[-1], the fit on every fold)."""
    rr = np.zeros(d.n_mol)
    for k in sorted(set(d.fold.tolist())):
        w = per_fold.get(int(k), per_fold[-1])
        s = d.total(w, None if temp is None else temp(d, w))
        sel = d.fold == k
        rr[sel] = d.rr(d.places(s, cond), board)[sel]
    return rr


def strata_sel(d: Data) -> dict:
    base = d.in_reading & (d.fold >= 0)
    if d.ds == "public_natural_products":
        return {"never seen": base & ~d.trained_on}
    return {"all": base}


def shortlist_changes(d: Data, w: np.ndarray) -> dict:
    """The molecules whose shortlist (the first 100 by the prior, a * formula fit and b * cosine) would differ under
    the vector's own a, lambda and b from the default's, and those whose answer would enter or leave it."""
    from pipeline.isomer_rank import shortlist
    s1 = d.base + d.F[:, :3] @ w[:3]
    new = np.zeros(len(d.mol), bool)
    new[shortlist.rows(d.mol, s1, d.frank, 100)] = True
    diff = np.bincount(d.mol, weights=new != d.short, minlength=d.n_mol) > 0
    a_old = np.bincount(d.mol, weights=d.short & d.is_ans, minlength=d.n_mol) > 0
    a_new = np.bincount(d.mol, weights=new & d.is_ans, minlength=d.n_mol) > 0
    return {"molecules_with_another_shortlist": int(diff[d.in_reading].sum()), "answer_enters": int((a_new & ~a_old)[d.in_reading].sum()),
            "answer_leaves": int((a_old & ~a_new)[d.in_reading].sum()), "rows_changed": int((new != d.short).sum() // 2)}


class Sub:
    """A dataset's rows that can matter for a search (a copy of those rows, in their order), read like Data."""

    def __init__(self, d: Data, keep: np.ndarray):
        for k in ("mol", "frank", "base", "F", "is_ans", "is_prom_twins"):
            setattr(self, k, getattr(d, k)[keep])
        for k in ("n_mol", "n_prom_twins", "ans_prom_twins", "reachable", "ds"):
            setattr(self, k, getattr(d, k))

    total = Data.total
    places = Data.places
    rr = Data.rr


def mrr_search(data: list, train: dict, w0: np.ndarray, log=print) -> np.ndarray:
    """A coordinate search of board-like MRR@25 over the training molecules (train: dataset -> molecule mask), from w0,
    on each molecule's rows that can matter (its first 400 by the default's ranker-only score, its shortlist and its
    answers: an approximation for the search only; every reading is exact)."""
    subs = []
    R = np.array([default_weights()[k] for k in NAMES])
    for d in data:
        s1 = d.base + d.F[:, :3] @ R[:3]
        perm = np.lexsort((np.arange(len(d.mol)), d.frank, -s1, d.mol))
        rank = np.empty(len(d.mol), np.int64)
        rank[perm] = np.arange(len(d.mol)) - d.starts[d.mol[perm]]
        keep = ((rank < 400) | d.short | d.is_ans) & train[d.ds][d.mol]
        subs.append((Sub(d, keep), train[d.ds]))

    def objective(w):
        tot, n = 0.0, 0
        for sd, tr in subs:
            rr = sd.rr(sd.places(sd.total(w), "twins"))
            tot += rr[tr].sum()
            n += int(tr.sum())
        return tot / n
    w = w0.copy()
    best = objective(w)
    steps = {0: (0.5, 0.75, 1.33, 2.0), 1: (0.0, 0.5, 2.0, 5.0), 2: (0.7, 0.85, 1.15, 1.4), 3: (0.0, 0.5, 0.75, 1.33, 2.0), 4: (0.5, 0.75, 1.33, 2.0),
             5: (-1.0, 0.0, 2.0), 6: (0.5, 0.75, 1.33, 2.0)}
    for rnd in range(3):
        improved = False
        for j in range(len(w)):
            for f in steps[j]:
                v = w.copy()
                v[j] = w[j] * f if w[j] != 0 else (f if j != 5 else f * 0.2)
                o = objective(v)
                if o > best + 1e-6:
                    best, w, improved = o, v, True
        log(f"    MRR search round {rnd}: {best:.4f} {np.round(w, 3).tolist()}")
        if not improved:
            break
    return w


def cmd_fit(log=print) -> dict:
    t0 = time.time()
    data = [Data(ds) for ds in DEV]
    w_def = np.array([default_weights()[k] for k in NAMES])
    eligible = lambda d: d.in_reading & (d.fold >= 0) & ~d.trained_on & d.reachable  # noqa: E731
    held_abl = np.array([True, True, True, False, False, False, False])
    fits = {
        "i_all_free": dict(groups=Groups(data, eligible), weight=None),
        "ii_a_lambda_b_held": dict(groups=Groups(data, eligible, held=held_abl), weight=None),
        "iii_within_formula_and_class": dict(groups=Groups(data, eligible, within=True, held=np.array([True, False, False, False, False, False, False])), weight=None),
    }
    fits["iv_all_free_mix"] = dict(groups=fits["i_all_free"]["groups"], weight="mix")
    fits["i_glacier_unseen"] = dict(groups=Groups(data, lambda d: eligible(d) & ~d.glacier_seen), weight=None)
    out = {"rule": RULE, "default": dict(zip(NAMES, w_def.tolist())), "fits": {}}
    folds = [0, 1, 2, 3, 4]
    rng = np.random.default_rng(SEED)
    base_rr = {d.ds: {c: d.rr(d.places(d.total(w_def), c)) for c in ("twins", "noref")} for d in data}
    for name, spec in fits.items():
        g = spec["groups"]
        weight = mix_weights(g) if spec["weight"] == "mix" else None
        per_fold = {-1: g.fit(np.ones(len(g.seg), bool), weight)}
        for k in folds:
            per_fold[k] = g.fit(g.fold != k, weight)
        out["fits"][name] = summarise(name, g, per_fold, data, base_rr, rng, log)
        log(f"  ({time.time() - t0:.0f} s)")
    # (v) the MRR search, cross-fitted
    per_fold = {}
    for k in [-1] + folds:
        train = {d.ds: eligible(d) & (d.fold != k) for d in data}
        per_fold[k] = mrr_search(data, train, w_def, log)
    out["fits"]["v_mrr_search"] = summarise("v_mrr_search", None, per_fold, data, base_rr, rng, log)
    # the rule's choice
    ll = [n for n in out["fits"] if not n.startswith("v_") and n != "i_glacier_unseen"]
    best = max(ll, key=lambda n: out["fits"][n]["oof"]["pooled"]["difference"][0])
    v = out["fits"]["v_mrr_search"]["oof"]
    b = out["fits"][best]["oof"]
    out["choice"] = best
    out["seconds"] = round(time.time() - t0, 1)
    (OUT / "fits.json").write_text(json.dumps(out, indent=1) + "\n")
    log(f"chosen by the rule: {best}")
    return out


def summarise(name, g, per_fold, data, base_rr, rng, log) -> dict:
    w = per_fold[-1]
    folds_w = np.array([per_fold[k] for k in range(5)])
    rec = {"weights": dict(zip(NAMES, np.round(w, 4).tolist())), "per_fold": {str(k): v.tolist() for k, v in per_fold.items()},
           "spread_between_folds": {n: [round(float(folds_w[:, j].min()), 4), round(float(folds_w[:, j].max()), 4)] for j, n in enumerate(NAMES)},
           "molecules_fitted": None if g is None else int(len(g.seg)), "oof": {},
           "shortlist_changes": {d.ds: shortlist_changes(d, w) for d in data}}
    pooled_new, pooled_old = [], []
    for d in data:
        for cond in ("twins", "noref"):
            if cond == "noref" and d.ds != "enveda_natural_products":
                continue
            new = oof_rr(d, per_fold, cond)
            old = base_rr[d.ds][cond]
            for lab, sel in strata_sel(d).items():
                key = f"{d.ds} / {lab}" + ("" if cond == "twins" else " / no reference")
                rec["oof"][key] = {"molecules": int(sel.sum()), "default": round(float(old[sel].mean()), 4), "fit": round(float(new[sel].mean()), 4),
                                   "difference": boot(new[sel] - old[sel], rng), "up": int((new[sel] > old[sel]).sum()), "down": int((new[sel] < old[sel]).sum())}
                if cond == "twins":
                    pooled_new.append(new[sel])
                    pooled_old.append(old[sel])
    pn, po = np.concatenate(pooled_new), np.concatenate(pooled_old)
    rec["oof"]["pooled"] = {"molecules": int(len(pn)), "default": round(float(po.mean()), 4), "fit": round(float(pn.mean()), 4), "difference": boot(pn - po, rng)}
    log(f"{name}: {rec['weights']}")
    for k, v in rec["oof"].items():
        log(f"    {k}: {v['molecules']} molecules, {v['default']} -> {v['fit']}, {v['difference']}")
    return rec


# ------------------------------------------------------------------------------------------------- the temperature

def weak_molecules(d: Data) -> np.ndarray:
    """The molecules whose spectral evidence is thinner: one spectrum only, or no [M+H]+ spectrum (only weak adducts
    or the negative mode), by the spectra the default run read."""
    rec = json.loads((BASELINE / d.ds / VIEW / f"isomer_rank_{DEFAULT_SET.replace('-', '_')}_nolib" / "record.json").read_text())
    t = pq.read_table(rec["input"]["spectra"], columns=["molecule_id", "adduct"]).to_pandas()
    g = t.groupby("molecule_id")
    n = g.size().reindex(d.molecules).fillna(0).to_numpy()
    mh = g.adduct.agg(lambda a: bool((a == "[M+H]+").any())).reindex(d.molecules).fillna(False).astype(bool).to_numpy()
    return (n <= 1) | ~mh


def fit_temperature(data: list, eligible, w: np.ndarray, use_fold) -> float:
    """One scale t of the spectral terms (b, c, f, l, an) for the weak molecules, the other weights held at w: the
    conditional log-likelihood over each weak molecule's shortlist (fit.py's L2)."""
    from scipy.optimize import minimize_scalar
    zs, offs, anss, lens = [], [], [], []
    for d in data:
        ok = eligible(d) & d.weak & use_fold(d)
        rows = np.flatnonzero(d.short & ok[d.mol])
        has = np.zeros(d.n_mol, bool)
        has[d.mol[rows[d.is_ans[rows]]]] = True
        rows = rows[has[d.mol[rows]]]
        zs.append(d.F[rows, 2:] @ w[2:])
        offs.append(d.base[rows] + d.F[rows, :2] @ w[:2])
        anss.append(d.is_ans[rows])
        lens.append(np.bincount(d.mol[rows])[np.unique(d.mol[rows])])
    z, off, ans, lens = np.concatenate(zs), np.concatenate(offs), np.concatenate(anss), np.concatenate(lens)
    seg = np.r_[0, np.cumsum(lens)[:-1]]

    def loss(t):
        x = t * z + off
        top = np.maximum.reduceat(x, seg)
        e = np.exp(x - np.repeat(top, lens))
        return -np.mean(np.log(np.add.reduceat(np.where(ans, e, 0.0), seg)) - np.log(np.add.reduceat(e, seg)))

    return float(minimize_scalar(loss, bounds=(0.05, 3.0), method="bounded").x), int(len(lens))


def cmd_temperature(choice: str | None = None, log=print) -> dict:
    rec = json.loads((OUT / "fits.json").read_text())
    choice = choice or rec["choice"]
    data = [Data(ds) for ds in DEV]
    for d in data:
        d.weak = weak_molecules(d)
    eligible = lambda d: d.in_reading & (d.fold >= 0) & ~d.trained_on & d.reachable  # noqa: E731
    per_fold = {int(k): np.array(v) for k, v in rec["fits"][choice]["per_fold"].items()}
    temps = {}
    for k in [-1, 0, 1, 2, 3, 4]:
        temps[k] = fit_temperature(data, eligible, per_fold[k], (lambda d: np.ones(d.n_mol, bool)) if k < 0 else (lambda d, k=k: d.fold != k))
    log(f"temperature of the weak molecules ({choice}): {temps}")
    rng = np.random.default_rng(SEED)
    out = {"choice": choice, "temperature": {str(k): {"t": round(v[0], 4), "molecules": v[1]} for k, v in temps.items()}, "oof": {}}
    for d in data:
        tmp = {}
        for k in [-1, 0, 1, 2, 3, 4]:
            tmp[k] = np.where(d.weak, temps[k][0], 1.0)
        for cond in ("twins", "noref") if d.ds == "enveda_natural_products" else ("twins",):
            rr_c = oof_rr(d, per_fold, cond)
            rr_t = np.zeros(d.n_mol)
            for k in sorted(set(d.fold.tolist())):
                w = per_fold.get(int(k), per_fold[-1])
                s = d.total(w, tmp.get(int(k), tmp[-1]))
                sel = d.fold == k
                rr_t[sel] = d.rr(d.places(s, cond))[sel]
            for lab, sel in strata_sel(d).items():
                for part, ps in (("all", sel), ("weak", sel & d.weak)):
                    key = f"{d.ds} / {lab} / {part}" + ("" if cond == "twins" else " / no reference")
                    out["oof"][key] = {"molecules": int(ps.sum()), "without": round(float(rr_c[ps].mean()), 4) if ps.any() else None,
                                       "with": round(float(rr_t[ps].mean()), 4) if ps.any() else None, "difference": boot(rr_t[ps] - rr_c[ps], rng)}
                    log(f"  {key}: {out['oof'][key]}")
    (OUT / f"temperature_{choice.split('_')[0]}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


# ---------------------------------------------------------------------------------------------- the external check

def cmd_external(choice: str | None = None, log=print) -> dict:
    """The chosen vector (its fit on every development fold) read once on CASMI 2022 transfer and CASMI 2017, against
    the default set, board-like MRR@25 paired by molecule."""
    rec = json.loads((OUT / "fits.json").read_text())
    choice = choice or rec["choice"]
    w = np.array(rec["fits"][choice]["per_fold"]["-1"])
    w_def = np.array([default_weights()[k] for k in NAMES])
    rng = np.random.default_rng(SEED)
    out = {"choice": choice, "weights": dict(zip(NAMES, np.round(w, 4).tolist())), "rows": {}, "shortlist_changes": {}}
    for ds in EXTERNAL:
        d = Data(ds)
        new, old = d.rr(d.places(d.total(w), "twins")), d.rr(d.places(d.total(w_def), "twins"))
        new_nl, old_nl = d.rr(d.places(d.total(w), "nolib"), False), d.rr(d.places(d.total(w_def), "nolib"), False)
        # the reading's molecules without candidates (none in the harness): 0 under both, in their strata
        gone = d.reading[~d.reading.index.isin(d.molecules)]
        g_str = (~gone.trained_on.astype(bool) & gone.structure_availability.eq("independently_available") & (gone.n_target_references_surviving.fillna(0) == 0)).to_numpy()
        g_pc = gone.pubchem_only.fillna(False).astype(bool).to_numpy()
        stratum_ = d.in_reading & ~d.trained_on & d.reachable & d.noref_left
        rows = {"never seen, no reference left, annotated answer": (stratum_ & ~d.pubchem_only, g_str & ~g_pc),
                "never seen, no reference left, PubChem-only answer": (stratum_ & d.pubchem_only, g_str & g_pc),
                "never seen, no reference left": (stratum_, g_str), "whole dataset": (d.in_reading, np.ones(len(gone), bool))}
        for name, (sel, extra) in rows.items():
            pad = np.zeros(int(extra.sum()))
            n_, o_ = np.r_[new[sel], pad], np.r_[old[sel], pad]
            dif = n_ - o_
            out["rows"][f"{ds} / {name}"] = {"molecules": int(len(dif)), "default": round(float(o_.mean()), 4), "chosen": round(float(n_.mean()), 4),
                                             "difference": boot(dif, rng), "up": int((dif > 0).sum()), "down": int((dif < 0).sum()),
                                             "library_off_difference": boot(np.r_[new_nl[sel], pad] - np.r_[old_nl[sel], pad], rng),
                                             "molecules_without_candidates": int(extra.sum())}
            log(f"{ds} / {name}: {out['rows'][f'{ds} / {name}']}")
        out["shortlist_changes"][ds] = shortlist_changes(d, w)
    key = out["rows"]["casmi2022_transfer / never seen, no reference left, annotated answer"]["difference"]
    out["forecast"] = {"board_now": 0.409, "range": [round(0.409 + 0.26 * key[0], 3), round(0.409 + 0.57 * key[0], 3)],
                       "rule": "the board has moved by 0.26 to 0.57 of the key row's gain (the protocol); board differences under 0.03 are noise"}
    (OUT / f"external_{choice}.json").write_text(json.dumps(out, indent=1) + "\n")
    log(json.dumps(out["forecast"]))
    return out


# ------------------------------------------------------------------------------------- the development diagnostics

def cmd_diagnose(log=print) -> dict:
    """Read after the rule's choice, on the development folds only: each fit's out-of-fold gain by the answer's PubMed
    stratum and reweighted to CASMI 2022 transfer's documentation mix (MIX), and the chosen fit's gain taken apart (one
    group of its weights moved from the default at a time, the others the default's)."""
    rec = json.loads((OUT / "fits.json").read_text())
    data = [Data(ds) for ds in DEV]
    w_def = np.array([default_weights()[k] for k in NAMES])
    rng = np.random.default_rng(SEED)
    base = {d.ds: d.rr(d.places(d.total(w_def), "twins")) for d in data}
    sel = {d.ds: list(strata_sel(d).values())[0] for d in data}
    strat = np.concatenate([stratum(d.pmid)[sel[d.ds]] for d in data])
    total = sum(MIX.values())

    def read(per_fold):
        new = np.concatenate([oof_rr(d, per_fold)[sel[d.ds]] for d in data])
        old = np.concatenate([base[d.ds][sel[d.ds]] for d in data])
        dif = new - old
        by = {s: {"molecules": int((strat == s).sum()), "difference": boot(dif[strat == s], rng)} for s in MIX}
        mixed = sum(MIX[s] / total * dif[strat == s].mean() for s in MIX if (strat == s).any())
        return {"by_pubmed_stratum": by, "reweighted_to_the_mix": round(float(mixed), 4)}

    out = {"fits": {}, "parts": {}}
    for name, f in rec["fits"].items():
        per_fold = {int(k): np.array(v) for k, v in f["per_fold"].items()}
        out["fits"][name] = read(per_fold)
        log(f"{name}: {out['fits'][name]}")
    per_fold = {int(k): np.array(v) for k, v in rec["fits"][rec["choice"]]["per_fold"].items()}
    groups = {"lambda only": [1], "b only": [2], "a, lambda, b": [0, 1, 2], "c, f, l, an": [3, 4, 5, 6], "every weight but lambda": [0, 2, 3, 4, 5, 6],
              "b and c": [2, 3]}
    for g, idx in groups.items():
        pf = {}
        for k, v in per_fold.items():
            u = w_def.copy()
            u[idx] = v[idx]
            pf[k] = u
        out["parts"][g] = read(pf)
        log(f"part {g}: {out['parts'][g]}")
    (OUT / "diagnose.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


# ------------------------------------------------------------------------------------------- the record and the set

RECORD = ROOT / "pipeline" / "results" / "isomer_rank" / "joint_fit.json"  # the committed record (record), the one the set is written from
SET_NAME = "ranker-glacier-fragments-analogues-joint"  # the rule's choice as a named set (write-set)
SET_WEIGHTS = ("lambda", "b", "c", "f", "l", "an")  # what the set holds of its own: a was held at the ranker set's in the fit (iii)


def cmd_record(log=print) -> None:
    """build/joint_fit's outputs as one committed record: the fits with their per-fold weights, the rule and its
    amendment, the diagnostics, the temperature and the external check's readings in the order they were made."""
    from pipeline.formula_to_isomer.index import git_commit
    fits = json.loads((OUT / "fits.json").read_text())
    rec = {"what": "every weight of the default set fitted together on the natural-product development folds (pipeline/results/isomer_rank/scripts/joint_fit.py)",
           "default_set": DEFAULT_SET, "baseline": str(BASELINE), "development": list(DEV), "rule": fits["rule"], "amendment": fits.get("amendment"),
           "choice": fits["choice"], "default": fits["default"], "fits": fits["fits"], "l2": L2, "mix": MIX,
           "diagnose": json.loads((OUT / "diagnose.json").read_text()) if (OUT / "diagnose.json").exists() else None,
           "temperature": {n: json.loads((OUT / f).read_text()) for n, f in (("iii_within_formula_and_class", "temperature_iii.json"),
                                                                           ("iv_all_free_mix", "temperature_iv.json")) if (OUT / f).exists()},
           "external": {"order_read": ["iii_within_formula_and_class", "iv_all_free_mix"],
                        "note": "the rule's choice (iii) was read first and counts; (iv) second, by the amendment",
                        **{n: json.loads((OUT / f"external_{n}.json").read_text()) for n in ("iii_within_formula_and_class", "iv_all_free_mix")
                           if (OUT / f"external_{n}.json").exists()}},
           "git_commit": git_commit(), "date": time.strftime("%Y-%m-%d")}
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {RECORD}")


def set_block(rec: dict) -> dict:
    """The set SET_NAME from the record: the rule's choice fitted on every development fold (its weights SET_WEIGHTS),
    the constants of the default set, the shortlist by the `ranker` set's weights (combiner.shortlist_by). No number is
    typed."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.combiner import BASE, FITTED_ON, resolve
    choice = rec["choice"]
    if choice != "iii_within_formula_and_class":
        raise ValueError(f"the record's choice is {choice!r}: this writer writes the fit (iii) only")
    w = dict(zip(NAMES, rec["fits"][choice]["per_fold"]["-1"]))
    R = resolve(BASE)
    if abs(w["a"] - R["a"]) > 1e-12:
        raise ValueError("the fit (iii) holds a at the ranker set's; the record's a differs")
    d = W.COMBINER[DEFAULT_SET]
    ext = rec["external"]["iii_within_formula_and_class"]["rows"]
    block = {"extends": BASE, **{k: round(float(w[k]), 4) for k in SET_WEIGHTS}, "shortlist_by": BASE,
             **{k: d[k] for k in ("shortlist", "adduct", "energy_ev", "instrument", "glacier_sha256", "eps", "analogue_eps", "power", "centring")},
             "fitted_on": {k: R[k] for k in FITTED_ON},
             "provenance": {"fitted_by": "pipeline/results/isomer_rank/scripts/joint_fit.py fit (the fit (iii): lambda, b, c, f, l and an together inside the "
                                         "answer's formula and class among the ranker set's shortlist; a held at the ranker set's)",
                            "written_by": "pipeline/results/isomer_rank/scripts/joint_fit.py write-set (from the record: no number typed)",
                            "record": str(RECORD.relative_to(ROOT)), "date": rec["date"], "git_commit": rec["git_commit"],
                            "sets": [f"evaluation:{ds}" for ds in DEV], "molecules_fitted": rec["fits"][choice]["molecules_fitted"],
                            "molecules": "the natural-product development datasets' molecules of folds 0 to 4 that the ranker never saw, reachable, whose answer "
                                         "is in the shortlist with at least one other candidate of its formula and class",
                            "l2": L2, "spread_between_folds": rec["fits"][choice]["spread_between_folds"],
                            "shortlist": "the ranker set's first 100 (shortlist_by): the shortlist the fit read",
                            "rule": "pipeline/results/isomer_rank/joint_fit.md (the rule written before the external check)",
                            "external_check_key_row": ext["casmi2022_transfer / never seen, no reference left, annotated answer"]["difference"],
                            "external_check_pubchem_only_row": ext["casmi2022_transfer / never seen, no reference left, PubChem-only answer"]["difference"],
                            "decision": "not shipped, not the default: a candidate for the user's decision"}}
    return block


def cmd_write_set(log=print) -> None:
    from pipeline.isomer_rank.fit import write_weights_py
    rec = json.loads(RECORD.read_text())
    write_weights_py({SET_NAME: set_block(rec)})
    log(f"wrote the set {SET_NAME}")


# =============================================================================== follow-up: the mixed population
# The manager's follow-up of 17 November 2026: the base is the set ranker-glacier-fragments-analogues-npshare-before (the
# default's weights and the class-share form of natural-product-likeness, drawn before the shortlist); every
# never-seen development molecule of folds 0 to 4 enters twice, as it is (weight 0.64) and in the pseudo-PubChem-only
# view (0.36: the answer re-classed PubChem-only, its literature counts 0; branch exp-structure-prior's view).

NP_ALL = Path("/home/dean/mass-spec-exp-structure-prior/build/structure_prior/np_all")  # every candidate's NP-likeness (read-only)
BASE_SET = "ranker-glacier-fragments-analogues-npshare-before"
VIEW_WEIGHTS = {"real": 0.64, "pseudo": 0.36}
STEPS = {"A": ("c", "f", "l", "an"), "B": ("b", "c", "f", "l", "an"), "C": ("lambda", "b", "c", "f", "l", "an"),
         "D": ("a", "lambda", "b", "c", "f", "l", "an"), "E": ("a", "lambda", "b", "c", "f", "l", "an", "np"), "F": ("a", "lambda", "b", "c", "f", "l", "an", "np")}
NP_GRID = [(0.5654, 2.47), (0.3, 2.47), (0.85, 2.47), (0.5654, 1.8), (0.5654, 3.2)]  # steps E and F: the two NP weights (the base's and one step each way), chosen by the training folds' likelihood
RULE2 = ("Written and committed before any external reading of the follow-up (17 November 2026). Candidates: the steps A to F in the two forms "
         "(over the shortlist; inside the answer's formula and class). Each is read out of fold (a fold with the weights fitted on the other four) "
         "against the base set, board-like MRR@25 paired by molecule, pooled over the never-seen development molecules of folds 0 to 4, on the real "
         "and the pseudo view, and the objective 0.64 x real + 0.36 x pseudo per molecule. Chosen: the candidate with the largest objective, provided "
         "neither view loses against the base beyond its interval (the 95 % interval of a view's change wholly below zero); within 0.002 of the "
         "largest, the one with fewer free weights, then the form over the shortlist. If no candidate beats the base by more than 0.003 on the "
         "objective, none is chosen and the external check is not read.")


def np_values(d: Data) -> np.ndarray:
    t = pd.read_parquet(NP_ALL / f"{d.ds}.parquet", columns=["molecule_id", "key", "np"])
    pos = {m: i for i, m in enumerate(d.molecules)}
    key = pd.read_parquet(OUT / f"{d.ds}_keys.parquet").key.to_numpy() if (OUT / f"{d.ds}_keys.parquet").exists() else None
    if key is None:
        raise SystemExit(f"{d.ds}: run `keys` first")
    f = pd.DataFrame({"molecule_id": d.molecules[d.mol], "key": key}).merge(t, on=["molecule_id", "key"], how="left", validate="one_to_one")
    v = f.np.to_numpy(np.float64)
    ok = np.isfinite(v)
    mean = np.divide(np.bincount(d.mol[ok], v[ok], d.n_mol), np.bincount(d.mol[ok], minlength=d.n_mol), out=np.zeros(d.n_mol),
                     where=np.bincount(d.mol[ok], minlength=d.n_mol) > 0)
    return np.where(ok, v, mean[d.mol]), int((~ok).sum())


def cmd_keys(datasets, log=print) -> None:
    """Each table row's key (the build keeps none), for the NP-likeness join."""
    for ds in datasets:
        tree = BASELINE / ds / VIEW / "formula_to_isomer"
        molecules = sorted(pq.read_table(tree / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
        t = pq.read_table(tree / "candidates.parquet", columns=["molecule_id", "key"])
        mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(molecules, pa.string())).to_numpy().astype(np.int64)
        keys = t.column("key").combine_chunks().cast(pa.string())
        ki = pc.dictionary_encode(keys).indices.to_numpy().astype(np.int64)
        _, first = np.unique(mol * (int(ki.max()) + 1) + ki, return_index=True)
        rows = np.sort(first)
        pd.DataFrame({"key": keys.take(pa.array(rows)).to_pylist()}).to_parquet(OUT / f"{ds}_keys.parquet", index=False)
        log(f"{ds}: {len(rows):,} keys")


def class_share(mol, ann, npv, wa, wp, n_mol, q=score.Q):
    """score.class_term with the class-share spread (structure_prior.share_spread's form): log(share) + w_class np - log(sum of the
    class's exp(w_class np))."""
    x = np.where(ann, wa, wp) * npv
    code = mol * 2 + ann
    k = 2 * n_mol
    mx = np.full(k, -np.inf)
    np.maximum.at(mx, code, x)
    e = np.bincount(code, np.exp(x - mx[code]), k)
    with np.errstate(divide="ignore"):
        return np.where(ann, np.log(1 - q), np.log(q)) + x - (mx + np.log(np.maximum(e, 1e-300)))[code]


class V:
    """One dataset in one view (real or pseudo) at a pair of NP weights: the shortlist by the ranker set's a, lambda and b
    with the class-share prior before it (shortlist_by), the terms of the rows the default shortlisted (a row new to
    this shortlist has no GLACIER, fragment or analogue term: not simulated), the features of the linear weights."""

    def __init__(self, d: Data, npv: np.ndarray, view: str, wa: float | None, wp: float | None):
        from pipeline.isomer_rank import shortlist
        from pipeline.isomer_rank.combiner import resolve
        self.d, self.view, self.wa, self.wp = d, view, wa, wp
        pseudo = view == "pseudo"
        self.ann = d.ann & ~d.is_ans if pseudo else d.ann
        self.pop = np.where(d.is_ans, 0.0, d.pop) if pseudo else d.pop
        if wa is None:  # the default set: no NP-likeness
            self.cls = score.class_term(self.ann, d.mol, score.Q, d.n_mol)
        else:
            self.cls = class_share(d.mol, self.ann, npv, wa, wp, d.n_mol)
        R = resolve("ranker")
        s1 = self.cls + R["lambda"] * self.pop + R["a"] * d.llr + R["b"] * d.cos
        self.short = np.zeros(len(d.mol), bool)
        self.short[shortlist.rows(d.mol, s1, d.frank, 100)] = True
        self.keep = self.short & d.short
        self.entrants = int((self.short & ~d.short).sum())

    def rows_F(self, rows):
        d, k = self.d, self.keep[rows]
        return np.column_stack([d.llr[rows], self.pop[rows], d.cos[rows], np.where(k, d.glac[rows], 0), np.where(k, d.frag[rows], 0),
                                np.where(k, d.loss[rows], 0), np.where(k, d.ana[rows], 0)])

    def total(self, w):
        d = self.d
        s = self.cls + w[0] * d.llr + w[1] * self.pop + w[2] * d.cos
        return s + np.where(self.keep, w[3] * d.glac + w[4] * d.frag + w[5] * d.loss + w[6] * d.ana, 0.0)

    def places(self, s):  # board-like: Data.places with this view's terms
        return self.d.places(s, "twins")

    def rr(self, w):
        return self.d.rr(self.places(self.total(w)))

    def in_short(self):
        return np.bincount(self.d.mol, weights=self.short & self.d.is_ans, minlength=self.d.n_mol) > 0


def groups2(vs: list, sel_of, within: bool, weight_of):
    """The softmax groups of a fit over views: per eligible molecule and view, its shortlisted rows (or those of the
    answer's formula and class), X the seven linear features, offset the class-share prior, the molecule's weight."""
    Xs, offs, anss, lens, ws, folds = [], [], [], [], [], []
    for v in vs:
        d = v.d
        ok = sel_of(d)
        rows = np.flatnonzero(v.short & ok[d.mol])
        if within:
            w0 = np.array([default_weights()[k] for k in NAMES])
            s0 = v.total(w0)
            ar = rows[d.is_ans[rows]]
            ar = ar[np.lexsort((-s0[ar], d.mol[ar]))]
            ar = ar[np.r_[True, d.mol[ar][1:] != d.mol[ar][:-1]]] if len(ar) else ar
            fr = np.full(d.n_mol, -1)
            an = np.zeros(d.n_mol, bool)
            fr[d.mol[ar]] = d.frank[ar]
            an[d.mol[ar]] = v.ann[ar]
            rows = rows[(d.frank[rows] == fr[d.mol[rows]]) & (v.ann[rows] == an[d.mol[rows]])]
        m = d.mol[rows]
        has = np.zeros(d.n_mol, bool)
        has[m[d.is_ans[rows]]] = True
        cnt = np.bincount(m, minlength=d.n_mol)
        good = has & (cnt >= 2)
        rows = rows[good[m]]
        m = d.mol[rows]
        ms = np.unique(m)
        Xs.append(v.rows_F(rows))
        offs.append(v.cls[rows])
        anss.append(d.is_ans[rows])
        lens.append(np.bincount(m)[ms])
        ws.append(weight_of(v, ms))
        folds.append(d.fold[ms])
    return (np.concatenate(Xs), np.concatenate(offs), np.concatenate(anss), np.concatenate(lens), np.concatenate(ws), np.concatenate(folds))


def fit_ll(G, use, free, w_init):
    """The weighted mean log-probability of the answer rows (log-sum over accepted answers) under a softmax of X w +
    offset over each group, the weights `free` fitted, the others held at w_init; L2 1e-4 on the free weights."""
    from scipy.optimize import minimize
    X, off, ans, lens, wt, fold = G
    keep = np.repeat(use, lens)
    X, off, ans = X[keep], off[keep], ans[keep]
    lens = lens[use]
    wt = wt[use] / wt[use].sum()
    seg = np.r_[0, np.cumsum(lens)[:-1]]
    fixed = ~free
    off = off + X[:, fixed] @ w_init[fixed]
    Xf = X[:, free]
    sd = Xf.std(0)
    sd[sd == 0] = 1.0
    Xs = Xf / sd
    row_w = np.repeat(wt, lens)

    def loss(v):
        z = Xs @ v + off
        top = np.maximum.reduceat(z, seg)
        e = np.exp(z - np.repeat(top, lens))
        tot = np.add.reduceat(e, seg)
        ea = np.add.reduceat(np.where(ans, e, 0.0), seg)
        ll = (wt * (np.log(ea) - np.log(tot))).sum()
        grad = Xs.T @ (row_w * np.where(ans, e, 0.0) / np.repeat(ea, lens) - row_w * e / np.repeat(tot, lens))
        w = v / sd
        return -ll + L2 * (w @ w), -grad + 2 * L2 * w / sd

    r = minimize(loss, w_init[free] * sd, jac=True, method="L-BFGS-B")
    out = w_init.copy()
    out[free] = r.x / sd
    return out, -float(r.fun)


def cmd_followup(log=print, check_only: bool = False) -> dict:
    from pipeline.isomer_rank.combiner import resolve
    t0 = time.time()
    B = resolve(BASE_SET)
    wa0, wp0 = float(B["np_annotated"]), float(B["np_pubchem_only"])
    w_base = np.array([float(B[k]) for k in NAMES])
    data = [Data(ds) for ds in DEV]
    npv = {}
    for d in data:
        npv[d.ds], miss = np_values(d)
        log(f"{d.ds}: NP-likeness of {len(d.mol):,} rows, {miss:,} without a value (the molecule's mean)")
    eligible = lambda d: d.in_reading & (d.fold >= 0) & ~d.trained_on & d.reachable  # noqa: E731
    readsel = lambda d: d.in_reading & (d.fold >= 0) & ~d.trained_on  # noqa: E731
    cache = {}

    def views(wa, wp):
        k = (round(wa, 4), round(wp, 4)) if wa is not None else None
        if k not in cache:
            cache[k] = {(d.ds, vw): V(d, npv[d.ds], vw, wa, wp) for d in data for vw in ("real", "pseudo")}
            if len(cache) > 7:
                cache.pop(next(k_ for k_ in cache if k_ not in (None, (round(wa0, 4), round(wp0, 4)), k)))
        return cache[k]

    base_v = views(wa0, wp0)
    dflt_v = views(None, None)
    w_def = np.array([default_weights()[k] for k in NAMES])
    out = {"rule": RULE2, "base": {**dict(zip(NAMES, w_base.tolist())), "np_annotated": wa0, "np_pubchem_only": wp0}, "check": {}, "steps": {}}
    for d in data:
        for vw in ("real", "pseudo"):
            vb, vd = base_v[(d.ds, vw)], dflt_v[(d.ds, vw)]
            sel = readsel(d)
            out["check"][f"{d.ds} / {vw}"] = {"molecules": int(sel.sum()), "default_mrr": round(float(vd.rr(w_def)[sel].mean()), 4),
                                              "base_mrr": round(float(vb.rr(w_base)[sel].mean()), 4),
                                              "default_in_shortlist": round(float(vd.in_short()[sel].mean()), 4),
                                              "base_in_shortlist": round(float(vb.in_short()[sel].mean()), 4), "base_entrants": vb.entrants}
            log(f"check {d.ds} / {vw}: {out['check'][f'{d.ds} / {vw}']}")
    if check_only:
        (OUT / "followup_check.json").write_text(json.dumps(out, indent=1) + "\n")
        return out
    rr_base = {(d.ds, vw): base_v[(d.ds, vw)].rr(w_base) for d in data for vw in ("real", "pseudo")}
    rr_dflt = {(d.ds, vw): dflt_v[(d.ds, vw)].rr(w_def) for d in data for vw in ("real", "pseudo")}
    rng = np.random.default_rng(SEED)

    def weight_of_factory(mix: bool):
        def weight_of(v, ms):
            base = VIEW_WEIGHTS[v.view]
            if mix and v.view == "real":
                st = stratum(v.d.pmid[ms])
                return base * np.array([MIX[s] for s in st]) / MIX_DEV[st].to_numpy()
            return np.full(len(ms), base)
        return weight_of

    # the fit population's documentation strata (for the mix weighting of F)
    allst = np.concatenate([stratum(d.pmid[eligible(d)]) for d in data])
    global MIX_DEV
    MIX_DEV = pd.Series(allst).value_counts(normalize=True)
    for within in (False, True):
        form = "iii" if within else "i"
        for step, names_ in STEPS.items():
            free = np.array([n in names_ for n in NAMES])
            mix = step == "F"
            grid = NP_GRID if "np" in names_ else [(wa0, wp0)]
            per_fold, per_fold_np = {}, {}
            Gs = {}
            for g in grid:
                vs = list(views(*g).values())
                Gs[g] = groups2(vs, eligible, within, weight_of_factory(mix))
            for k in [-1, 0, 1, 2, 3, 4]:
                best = None
                for g in grid:
                    G = Gs[g]
                    use = (G[5] != k) if k >= 0 else np.ones(len(G[3]), bool)
                    w, ll = fit_ll(G, use, free, w_base.copy())
                    if best is None or ll > best[1]:
                        best = (w, ll, g)
                per_fold[k], per_fold_np[k] = best[0], best[2]
            # out-of-fold readings
            res = {"form": form, "step": step, "free": list(names_), "weights": dict(zip(NAMES, np.round(per_fold[-1], 4).tolist())),
                   "np_weights": per_fold_np[-1], "per_fold": {str(k): v.tolist() for k, v in per_fold.items()},
                   "np_per_fold": {str(k): list(v) for k, v in per_fold_np.items()},
                   "spread_between_folds": {n: [round(float(min(per_fold[k][j] for k in range(5))), 4), round(float(max(per_fold[k][j] for k in range(5))), 4)]
                                            for j, n in enumerate(NAMES)}, "read": {}}
            new = {}
            for d in data:
                for vw in ("real", "pseudo"):
                    rr = np.zeros(d.n_mol)
                    for k in sorted(set(d.fold.tolist())):
                        if k < 0:
                            continue
                        v = views(*per_fold_np.get(int(k), per_fold_np[-1]))[(d.ds, vw)]
                        sel = d.fold == k
                        rr[sel] = v.rr(per_fold[int(k)])[sel]
                    new[(d.ds, vw)] = rr
            for scope, dss in (("pooled", [d.ds for d in data]), ("enveda_natural_products", ["enveda_natural_products"])):
                for against, ref in (("base", rr_base), ("default", rr_dflt)):
                    blk = {}
                    parts = {}
                    for vw in ("real", "pseudo"):
                        diff = np.concatenate([(new[(d.ds, vw)] - ref[(d.ds, vw)])[readsel(d)] for d in data if d.ds in dss])
                        parts[vw] = diff
                        blk[vw] = boot(diff, rng)
                    blk["objective"] = boot(0.64 * parts["real"] + 0.36 * parts["pseudo"], rng)
                    blk["molecules"] = int(len(parts["real"]))
                    res["read"][f"{scope} / against the {against}"] = blk
            st = np.concatenate([stratum(d.pmid[readsel(d)]) for d in data])
            dr = np.concatenate([(new[(d.ds, "real")] - rr_base[(d.ds, "real")])[readsel(d)] for d in data])
            res["by_pubmed_stratum_real_against_base"] = {s: {"molecules": int((st == s).sum()), "difference": boot(dr[st == s], rng)} for s in MIX}
            pin = np.concatenate([views(*per_fold_np[-1])[(d.ds, "pseudo")].in_short()[readsel(d)] for d in data])
            res["pseudo_in_shortlist_all_folds_np"] = round(float(pin.mean()), 4)
            out["steps"][f"{form}/{step}"] = res
            r = res["read"]["pooled / against the base"]
            log(f"{form}/{step} {res['weights']} np {res['np_weights']}: real {r['real']} pseudo {r['pseudo']} objective {r['objective']} ({time.time() - t0:.0f} s)")
    # the rule's choice
    cands = []
    for key, res in out["steps"].items():
        r = res["read"]["pooled / against the base"]
        lose = r["real"][2] < 0 or r["pseudo"][2] < 0
        cands.append((key, r["objective"][0], len(res["free"]), 0 if key.startswith("i/") else 1, lose))
    ok = [c for c in cands if not c[4]]
    choice = None
    if ok:
        top = max(c[1] for c in ok)
        near = sorted([c for c in ok if c[1] >= top - 0.002], key=lambda c: (c[2], c[3], -c[1]))
        if top > 0.003:
            choice = near[0][0]
    out["choice"] = choice
    out["candidates"] = [{"step": c[0], "objective": c[1], "free": c[2], "loses_a_view": c[4]} for c in cands]
    (OUT / "followup.json").write_text(json.dumps(out, indent=1) + "\n")
    log(f"chosen by the rule: {choice}")
    return out


BASE_RUNS = Path("/home/dean/mass-spec-exp-structure-prior/build/structure_prior/stage")  # the base set's own stage runs on the external datasets (read-only)
SET2_NAME = "ranker-glacier-fragments-analogues-npshare-joint"
REGRESSION = {"key": 0.44, "pubchem_only": 0.63}  # the manager's regression over the ten scored pipelines (not the repository's rule)


def set2_block(out: dict) -> dict:
    """The follow-up's choice as a set: the base set's block, the chosen step's weights fitted on every development fold,
    its NP weights, and the shortlist by the ranker set's a, lambda and b with the class-share prior before it."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.combiner import BASE, FITTED_ON, resolve
    ch = out["choice"]
    res = out["steps"][ch]
    w = dict(zip(NAMES, res["per_fold"]["-1"]))
    wa, wp = res["np_per_fold"]["-1"]
    R = resolve(BASE)
    base = W.COMBINER[BASE_SET]
    block = {k: v for k, v in base.items() if k != "provenance"}
    for k in ("c", "f", "l", "an"):
        block[k] = round(float(w[k]), 4)
    own = [k for k in ("a", "lambda", "b") if abs(w[k] - R[k]) > 1e-9]  # the ranker set's weights the step moved: held in the combiner, the shortlist the ranker's
    for k in own:
        block[k] = round(float(w[k]), 4)
    if own:
        block["shortlist_by"] = BASE
    if abs(wa - base["np_annotated"]) > 1e-9 or abs(wp - base["np_pubchem_only"]) > 1e-9:
        block["np_annotated"], block["np_pubchem_only"] = round(float(wa), 4), round(float(wp), 4)
    block["fitted_on"] = {k: R[k] for k in FITTED_ON}
    block["provenance"] = {"fitted_by": f"pipeline/results/isomer_rank/scripts/joint_fit.py followup (step {ch}: the conditional log-likelihood on the mixed "
                                        "population, each never-seen development molecule as it is, 0.64, and in the pseudo-PubChem-only view, 0.36)",
                           "written_by": "pipeline/results/isomer_rank/scripts/joint_fit.py external2 (from build/joint_fit/followup.json: no number typed)",
                           "base": BASE_SET, "free": res["free"], "spread_between_folds": res["spread_between_folds"],
                           "shortlist": "the ranker set's a, lambda and b with the class-share prior at this set's np weights, before the shortlist (np_before_shortlist; shortlist_by when the set moves a, lambda or b)",
                           "rule": "pipeline/results/isomer_rank/joint_fit.md, follow-up", "date": time.strftime("%Y-%m-%d"),
                           "decision": "not the default: a candidate for the user's decision"}
    return block


def stage_places(ds: str, run: Path, d: Data) -> np.ndarray:
    """Board-like places of a stage run (library off) with formula-only's promoted keys of the twins condition first."""
    from pipeline.evaluation import catalog
    t = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
    lists = {m: g.key.tolist() for m, g in t.sort_values(["molecule_id", "rank"]).groupby("molecule_id", sort=False)}
    prom = keys_in_order(BASELINE / ds / VIEW / "isomer_rank_formula_only_twins", True)
    acc = catalog.answers(ds).groupby("case_id").metric_key.agg(set).to_dict()
    out = np.full(d.n_mol, np.nan)
    for i, mid in enumerate(d.molecules):
        f = prom.get(mid, [])
        seen = set(f)
        ks = f + [k for k in lists.get(mid, []) if k not in seen]
        out[i] = next((j + 1 for j, k in enumerate(ks) if k in acc.get(mid, ())), np.nan)
    return out


def run_stage(ds: str, weights: str, out: Path, processes: int = 2) -> None:
    from pipeline.isomer_rank import stage as S
    tree = BASELINE / ds / VIEW
    rec = json.loads((tree / f"isomer_rank_{DEFAULT_SET.replace('-', '_')}_nolib" / "record.json").read_text())
    if (out / "record.json").exists():
        return
    S.run(tree / "formula_to_isomer", Path(rec["input"]["spectra"]), out, reference=None, hide=None, weights=weights, log=print, threads=processes,
          processes=processes, cosines=COSINES / ds, analogue_hide=tree / "hide_noref.parquet", simulation_cache=ROOT / "build" / "glacier" / "cache" / "MH_35eV")


def read_external(set_name: str, choice: str, log=print) -> dict:
    """A set run through the stage end to end on the external datasets (library off; its own cache of simulations), read
    against the shipped default (its reading) and the base set (its own stage runs): the protocol's rows with hit@25."""
    rng = np.random.default_rng(SEED)
    out = {"choice": choice, "set": set_name, "rows": {}}
    for ds in EXTERNAL:
        d = Data(ds)
        run = OUT / f"stage_{ds}_{set_name}"
        t0 = time.time()
        run_stage(ds, set_name, run)
        log(f"{ds}: the stage in {time.time() - t0:.0f} s")
        p_new = stage_places(ds, run, d)
        p_base = stage_places(ds, BASE_RUNS / ds / f"isomer_rank_{BASE_SET.replace('-', '_')}_nolib", d)
        p_def = d.default_place["twins"]
        rr = lambda p: np.where(d.reachable, np.nan_to_num(np.where(p <= CUT, 1.0 / p, 0.0)), 0.0)  # noqa: E731
        hit = lambda p: np.where(d.reachable, (p <= CUT).astype(float), 0.0)  # noqa: E731
        gone = d.reading[~d.reading.index.isin(d.molecules)]
        g_str = (~gone.trained_on.astype(bool) & gone.structure_availability.eq("independently_available") & (gone.n_target_references_surviving.fillna(0) == 0)).to_numpy()
        g_pc = gone.pubchem_only.fillna(False).astype(bool).to_numpy()
        stratum_ = d.in_reading & ~d.trained_on & d.reachable & d.noref_left
        rows = {"key row: never seen, no reference left, annotated answer": (stratum_ & ~d.pubchem_only, g_str & ~g_pc),
                "never seen, no reference left, PubChem-only answer": (stratum_ & d.pubchem_only, g_str & g_pc),
                "never seen, no reference left": (stratum_, g_str), "whole dataset": (d.in_reading, np.ones(len(gone), bool))}
        for name, (sel, extra) in rows.items():
            pad = np.zeros(int(extra.sum()))
            n_, b_, f_ = (np.r_[rr(p)[sel], pad] for p in (p_new, p_base, p_def))
            hn, hb, hf = (np.r_[hit(p)[sel], pad] for p in (p_new, p_base, p_def))
            out["rows"][f"{ds} / {name}"] = {"molecules": int(len(n_)), "default": round(float(f_.mean()), 4), "base": round(float(b_.mean()), 4),
                                             "set": round(float(n_.mean()), 4), "against_default": boot(n_ - f_, rng), "against_base": boot(n_ - b_, rng),
                                             "up_down_against_base": [int((n_ > b_).sum()), int((n_ < b_).sum())],
                                             "up_down_against_default": [int((n_ > f_).sum()), int((n_ < f_).sum())],
                                             "hit@25": [round(float(hf.mean()), 4), round(float(hb.mean()), 4), round(float(hn.mean()), 4)]}
            log(f"{ds} / {name}: {out['rows'][f'{ds} / {name}']}")
    k = out["rows"]["casmi2022_transfer / key row: never seen, no reference left, annotated answer"]
    pc_ = out["rows"]["casmi2022_transfer / never seen, no reference left, PubChem-only answer"]
    out["forecast"] = {"key_row_rule_against_default": [round(0.409 + 0.26 * k["against_default"][0], 3), round(0.409 + 0.57 * k["against_default"][0], 3)],
                       "manager_regression_against_default": round(REGRESSION["key"] * k["against_default"][0] + REGRESSION["pubchem_only"] * pc_["against_default"][0], 4),
                       "manager_regression_against_base": round(REGRESSION["key"] * k["against_base"][0] + REGRESSION["pubchem_only"] * pc_["against_base"][0], 4),
                       "note": "the manager's regression (board = 0.08 + 0.44 key row + 0.63 PubChem-only row, error about 0.02), not the repository's rule"}
    return out


def cmd_external2(log=print) -> dict:
    """The follow-up's choice read once on CASMI 2022 transfer and CASMI 2017 through the stage end to end, against the
    shipped default (its reading) and against the base set (its own stage runs), with hit@25."""
    from pipeline.isomer_rank.fit import write_weights_py
    fu = json.loads((OUT / "followup.json").read_text())
    if fu["choice"] is None:
        raise SystemExit("no step was chosen: the external check is not read")
    write_weights_py({SET2_NAME: set2_block(fu)})
    import importlib
    from pipeline.isomer_rank import weights as W
    importlib.reload(W)
    out = read_external(SET2_NAME, fu["choice"], log)
    (OUT / "external2.json").write_text(json.dumps(out, indent=1) + "\n")
    log(json.dumps(out["forecast"]))
    return out


# ======================================================================= second follow-up: a free class margin
# The manager's second follow-up of 17 November 2026. The class term of the base set (score.prior with the class-share
# spread of natural-product-likeness) is, per candidate i of class k in its molecule,
#     cls_i = log(share_k) + w_k * np_i - LSE_k,   LSE_k = log(sum over the molecule's candidates j of class k of exp(w_k * np_j))
# (share_annotated = 1 - q, share_PubChem-only = q; without NP-likeness LSE_k = log(n_k), the class's size). Up to a
# constant per molecule, cls_i = [i PubChem-only] * log(q / (1 - q)) + w_k * np_i - LSE_k. The steps:
#   G  kappa * cls_i: one coefficient on that whole quantity (NP's numerator included), with b, c, f, l, an free;
#   H  [PubChem-only] * delta + w_k * np_i - kappa_size * LSE_k: delta in place of log(q / (1 - q)) (-0.693), kappa_size
#      on the normaliser (the log of the class's size when NP-likeness is off), the NP numerator at coefficient 1; with
#      b, c, f, l, an free;
#   I  H and lambda; J  H and lambda, a and the two NP weights (the 5-point grid).
# The shortlist is the base's (the class term at coefficient 1, before the shortlist), whatever the step.

M_NAMES = NAMES + ("kappa", "x_np", "delta", "kappa_size")  # the 11 weights: the 7, then on cls, on w_k * np_i, on [PubChem-only], on -LSE_k
M_STEPS = {"i/B": ("b", "c", "f", "l", "an"),
           "G": ("b", "c", "f", "l", "an", "kappa"),
           "H": ("b", "c", "f", "l", "an", "delta", "kappa_size"),
           "I": ("lambda", "b", "c", "f", "l", "an", "delta", "kappa_size"),
           "J": ("a", "lambda", "b", "c", "f", "l", "an", "delta", "kappa_size", "np")}
RULE3 = ("Written and committed before any external reading of the second follow-up (17 November 2026). A step qualifies when it gains on the real "
         "view by 0.01 or more out of fold against the base, pooled, and neither view loses against the base beyond its interval (the 95 % interval "
         "of a view's change wholly below zero), at the pseudo view's weight 0.36. If none qualifies, the external check is not read. Otherwise "
         "the qualifying step with the largest objective (0.64 x real + 0.36 x pseudo) is chosen; within 0.002 of it, the one with fewer free "
         "parameters.")


class VM(V):
    """V with the class term taken apart (cls, the NP numerator, the PubChem-only indicator, the normaliser)."""

    def __init__(self, d: Data, npv: np.ndarray, view: str, wa: float, wp: float):
        super().__init__(d, npv, view, wa, wp)
        x = np.where(self.ann, wa, wp) * npv
        code = d.mol * 2 + self.ann
        k = 2 * d.n_mol
        mx = np.full(k, -np.inf)
        np.maximum.at(mx, code, x)
        lse = mx + np.log(np.maximum(np.bincount(code, np.exp(x - mx[code]), k), 1e-300))
        self.x = x
        self.neglse = -lse[code]
        self.pub = (~self.ann).astype(np.float64)

    def rows_F(self, rows):
        return np.column_stack([super().rows_F(rows), self.cls[rows], self.x[rows], self.pub[rows], self.neglse[rows]])

    def total(self, w):
        return super().total(w[:7]) - self.cls + w[7] * self.cls + w[8] * self.x + w[9] * self.pub + w[10] * self.neglse


def groups3(vs: list, sel_of, weight_of):
    Xs, anss, lens, ws, folds = [], [], [], [], []
    for v in vs:
        d = v.d
        ok = sel_of(d)
        rows = np.flatnonzero(v.short & ok[d.mol])
        m = d.mol[rows]
        has = np.zeros(d.n_mol, bool)
        has[m[d.is_ans[rows]]] = True
        good = has & (np.bincount(m, minlength=d.n_mol) >= 2)
        rows = rows[good[m]]
        m = d.mol[rows]
        ms = np.unique(m)
        Xs.append(v.rows_F(rows))
        anss.append(d.is_ans[rows])
        lens.append(np.bincount(m)[ms])
        ws.append(weight_of(v, ms))
        folds.append(d.fold[ms])
    X = np.concatenate(Xs)
    return (X, np.zeros(len(X)), np.concatenate(anss), np.concatenate(lens), np.concatenate(ws), np.concatenate(folds))


M2_STEPS = {"K": ("delta", "kappa_size"), "L": ("c", "f", "l", "an", "delta", "kappa_size"), "M": ("b", "c", "f", "l", "an", "delta", "kappa_size")}
RULE4 = ("Written and committed before any external reading of the third follow-up (17 November 2026; lambda and a held at the base's). A step "
         "qualifies when, at the pseudo view's weight 0.36, neither view loses against the base beyond its interval (the 95 % interval of a view's "
         "change wholly below zero) and the real view's answers without a PubMed record do not lose beyond their interval. The qualifying step with "
         "the largest objective (0.64 x real + 0.36 x pseudo) is chosen; within 0.002 of it, the one with fewer free parameters. If none qualifies, "
         "the external check is not read.")


def cmd_margin(log=print, steps=None, rule=None, tag: str = "margin") -> dict:
    from pipeline.isomer_rank.combiner import resolve
    t0 = time.time()
    B = resolve(BASE_SET)
    wa0, wp0 = float(B["np_annotated"]), float(B["np_pubchem_only"])
    w7 = np.array([float(B[k]) for k in NAMES])
    w_base = np.r_[w7, 1.0, 0.0, 0.0, 0.0]  # kappa 1 on cls: the base
    w_h0 = np.r_[w7, 0.0, 1.0, np.log(score.Q / (1 - score.Q)), 1.0]  # the same score, taken apart (H's start)
    data = [Data(ds) for ds in DEV]
    npv = {d.ds: np_values(d)[0] for d in data}
    eligible = lambda d: d.in_reading & (d.fold >= 0) & ~d.trained_on & d.reachable  # noqa: E731
    readsel = lambda d: d.in_reading & (d.fold >= 0) & ~d.trained_on  # noqa: E731
    cache = {}

    def views(wa, wp):
        k = (round(wa, 4), round(wp, 4))
        if k not in cache:
            if len(cache) >= 3:
                cache.pop(next(k_ for k_ in cache if k_ != (round(wa0, 4), round(wp0, 4))))
            cache[k] = {(d.ds, vw): VM(d, npv[d.ds], vw, wa, wp) for d in data for vw in ("real", "pseudo")}
        return cache[k]

    bv = views(wa0, wp0)
    rr_base = {(d.ds, vw): bv[(d.ds, vw)].rr(w_base) for d in data for vw in ("real", "pseudo")}
    for (ds, vw), v in bv.items():  # the decomposition gives the base's places exactly
        same = np.array_equal(v.places(v.total(w_base)), v.places(v.total(w_h0)), equal_nan=True)
        log(f"check {ds} / {vw}: the class term taken apart gives the base's places: {same}")
    rng = np.random.default_rng(SEED)
    out = {"rule": rule or RULE3, "names": list(M_NAMES), "base": w_base.tolist(), "h_start": w_h0.tolist(), "fits": {}}
    for pw in (0.36, 0.25, 0.5):
        vwts = {"real": 1 - pw, "pseudo": pw}
        for step, names_ in (steps or M_STEPS).items():
            if pw != 0.36 and step == "i/B":
                continue
            free = np.array([n in names_ for n in M_NAMES])
            start = w_h0 if ("delta" in names_) else w_base
            grid = NP_GRID if "np" in names_ else [(wa0, wp0)]
            Gs = {g: groups3(list(views(*g).values()), eligible, lambda v, ms: np.full(len(ms), vwts[v.view])) for g in grid}
            per_fold, per_np = {}, {}
            for k in [-1, 0, 1, 2, 3, 4]:
                best = None
                for g, G in Gs.items():
                    use = (G[5] != k) if k >= 0 else np.ones(len(G[3]), bool)
                    w, ll = fit_ll(G, use, free, start.copy())
                    if best is None or ll > best[1]:
                        best = (w, ll, g)
                per_fold[k], per_np[k] = best[0], best[2]
            del Gs
            new = {}
            for d in data:
                for vw in ("real", "pseudo"):
                    rr = np.zeros(d.n_mol)
                    for k in range(5):
                        v = views(*per_np[k])[(d.ds, vw)]
                        sel = d.fold == k
                        rr[sel] = v.rr(per_fold[k])[sel]
                    new[(d.ds, vw)] = rr
            res = {"pseudo_weight": pw, "step": step, "free": list(names_), "weights": dict(zip(M_NAMES, np.round(per_fold[-1], 4).tolist())),
                   "np_weights": list(per_np[-1]), "per_fold": {str(k): v.tolist() for k, v in per_fold.items()},
                   "np_per_fold": {str(k): list(v) for k, v in per_np.items()},
                   "spread_between_folds": {n: [round(float(min(per_fold[k][j] for k in range(5))), 4), round(float(max(per_fold[k][j] for k in range(5))), 4)]
                                            for j, n in enumerate(M_NAMES) if n in names_}, "read": {}}
            for scope, dss in (("pooled", [d.ds for d in data]), ("enveda_natural_products", ["enveda_natural_products"])):
                parts = {vw: np.concatenate([(new[(d.ds, vw)] - rr_base[(d.ds, vw)])[readsel(d)] for d in data if d.ds in dss]) for vw in ("real", "pseudo")}
                res["read"][scope] = {"molecules": int(len(parts["real"])), "real": boot(parts["real"], rng), "pseudo": boot(parts["pseudo"], rng),
                                      "objective": boot(0.64 * parts["real"] + 0.36 * parts["pseudo"], rng),
                                      "real_up_down": [int((parts["real"] > 0).sum()), int((parts["real"] < 0).sum())],
                                      "pseudo_up_down": [int((parts["pseudo"] > 0).sum()), int((parts["pseudo"] < 0).sum())]}
            st = np.concatenate([stratum(d.pmid[readsel(d)]) for d in data])
            dr = np.concatenate([(new[(d.ds, "real")] - rr_base[(d.ds, "real")])[readsel(d)] for d in data])
            res["by_pubmed_stratum_real"] = {s_: {"molecules": int((st == s_).sum()), "difference": boot(dr[st == s_], rng)} for s_ in MIX}
            r = res["read"]["pooled"]
            if steps is None:
                res["qualifies"] = bool(pw == 0.36 and r["real"][0] >= 0.01 and r["real"][2] >= 0 and r["pseudo"][2] >= 0)
            else:  # RULE4
                res["qualifies"] = bool(pw == 0.36 and r["real"][2] >= 0 and r["pseudo"][2] >= 0 and res["by_pubmed_stratum_real"]["0"]["difference"][2] >= 0)
            out["fits"][f"{step}@{pw}"] = res
            log(f"{step}@{pw} {res['weights']} np {res['np_weights']}: real {r['real']} pseudo {r['pseudo']} objective {r['objective']} "
                f"qualifies {res['qualifies']} ({time.time() - t0:.0f} s)")
            (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    q = [(k, v["read"]["pooled"]["objective"][0], len(v["free"])) for k, v in out["fits"].items() if v["qualifies"]]
    choice = None
    if q:
        top = max(x[1] for x in q)
        choice = sorted([x for x in q if x[1] >= top - 0.002], key=lambda x: (x[2], -x[1]))[0][0]
    out["choice"] = choice
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=1) + "\n")
    log(f"chosen by the rule: {choice}")
    return out


SET3_NAME = "ranker-glacier-fragments-analogues-npshare-margin"


def set3_block(rec: dict) -> dict:
    """The second follow-up's choice as a set: the base set's block with the step's weights fitted on every development
    fold, its NP weights, the free class margin (class_margin: delta, kappa_size; structure_prior.MARGIN_RULE), and the
    shortlist by the ranker set's a, lambda and b with the class-share prior at the set's NP weights before it."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.combiner import BASE, FITTED_ON, resolve
    ch = rec["choice"]
    res = rec["fits"][ch]
    w = dict(zip(M_NAMES, res["per_fold"]["-1"]))
    if abs(w["kappa"]) > 1e-12 or abs(w["x_np"] - 1) > 1e-12:
        raise ValueError(f"{ch}: not the margin form (kappa 0, the NP numerator at 1)")
    wa, wp = res["np_per_fold"]["-1"]
    R = resolve(BASE)
    block = {k: v for k, v in W.COMBINER[BASE_SET].items() if k != "provenance"}
    for k in ("c", "f", "l", "an"):
        block[k] = round(float(w[k]), 4)
    own = [k for k in ("a", "lambda", "b") if abs(w[k] - R[k]) > 1e-9]
    for k in own:
        block[k] = round(float(w[k]), 4)
    if own:
        block["shortlist_by"] = BASE
    block["np_annotated"], block["np_pubchem_only"] = round(float(wa), 4), round(float(wp), 4)
    block["class_margin"] = {"delta": round(float(w["delta"]), 4), "kappa_size": round(float(w["kappa_size"]), 4)}
    block["fitted_on"] = {k: R[k] for k in FITTED_ON}
    block["provenance"] = {"fitted_by": f"pipeline/results/isomer_rank/scripts/joint_fit.py margin (step {ch}: the conditional log-likelihood on the mixed "
                                        "population, each never-seen development molecule as it is, 0.64, and in the pseudo-PubChem-only view, 0.36, the class "
                                        "term's margin free)", "written_by": "pipeline/results/isomer_rank/scripts/joint_fit.py external3 (from the record: no number typed)",
                           "record": "pipeline/results/isomer_rank/joint_fit_margin.json", "base": BASE_SET, "free": res["free"],
                           "spread_between_folds": res["spread_between_folds"],
                           "shortlist": "the ranker set's a, lambda and b with the class-share prior at this set's np weights, before the shortlist (shortlist_by, np_before_shortlist); the class margin is the combiner's only",
                           "rule": "pipeline/results/isomer_rank/joint_fit.md, second follow-up", "date": time.strftime("%Y-%m-%d"),
                           "decision": "not the default: a candidate for the user's decision"}
    return block


def cmd_external3(log=print) -> dict:
    from pipeline.isomer_rank.fit import write_weights_py
    rec = json.loads((ROOT / "pipeline/results/isomer_rank/joint_fit_margin.json").read_text())
    if rec["choice"] is None:
        raise SystemExit("no step was chosen: the external check is not read")
    write_weights_py({SET3_NAME: set3_block(rec)})
    import importlib
    from pipeline.isomer_rank import weights as W
    importlib.reload(W)
    out = read_external(SET3_NAME, rec["choice"], log)
    k = out["rows"]["casmi2022_transfer / key row: never seen, no reference left, annotated answer"]
    pc_ = out["rows"]["casmi2022_transfer / never seen, no reference left, PubChem-only answer"]
    out["forecast"] = {"key_row_rule_against_default": [round(0.409 + 0.26 * k["against_default"][0], 3), round(0.409 + 0.57 * k["against_default"][0], 3)],
                       "manager_regression_against_default": round(REGRESSION["key"] * k["against_default"][0] + REGRESSION["pubchem_only"] * pc_["against_default"][0], 4),
                       "manager_regression_against_base": round(REGRESSION["key"] * k["against_base"][0] + REGRESSION["pubchem_only"] * pc_["against_base"][0], 4),
                       "note": "the manager's regression (board = 0.08 + 0.44 key row + 0.63 PubChem-only row, error about 0.02), not the repository's rule"}
    (OUT / "external3.json").write_text(json.dumps(out, indent=1) + "\n")
    log(json.dumps(out["forecast"]))
    return out


SET4_NAME = "ranker-glacier-fragments-analogues-npshare-margin-held"


def cmd_external4(log=print) -> dict:
    """The third follow-up's choice (joint_fit_margin2.json) read once through the stage; the set is kept only when the key
    row does not lose against the base beyond its interval."""
    from pipeline.isomer_rank.fit import write_weights_py
    from pipeline.isomer_rank import weights as W
    import importlib
    path = ROOT / "pipeline/results/isomer_rank/joint_fit_margin2.json"
    rec = json.loads(path.read_text())
    if rec["choice"] is None:
        raise SystemExit("no step qualified: the external check is not read")
    block = set3_block(rec)
    block["provenance"].update({"record": str(path.relative_to(ROOT)), "written_by": "pipeline/results/isomer_rank/scripts/joint_fit.py external4 (from the record: no number typed)",
                                "rule": "pipeline/results/isomer_rank/joint_fit.md, third follow-up"})
    write_weights_py({SET4_NAME: block})
    importlib.reload(W)
    out = read_external(SET4_NAME, rec["choice"], log)
    k = out["rows"]["casmi2022_transfer / key row: never seen, no reference left, annotated answer"]
    pc_ = out["rows"]["casmi2022_transfer / never seen, no reference left, PubChem-only answer"]
    out["forecast"] = {"key_row_rule_against_default": [round(0.409 + 0.26 * k["against_default"][0], 3), round(0.409 + 0.57 * k["against_default"][0], 3)],
                       "manager_regression_against_default": round(REGRESSION["key"] * k["against_default"][0] + REGRESSION["pubchem_only"] * pc_["against_default"][0], 4),
                       "manager_regression_against_base": round(REGRESSION["key"] * k["against_base"][0] + REGRESSION["pubchem_only"] * pc_["against_base"][0], 4),
                       "note": "the manager's regression (board = 0.08 + 0.44 key row + 0.63 PubChem-only row, error about 0.02), not the repository's rule"}
    out["set_kept"] = bool(k["against_base"][2] >= 0)
    if not out["set_kept"]:
        W.set_file(SET4_NAME).unlink()
    (OUT / "external4.json").write_text(json.dumps(out, indent=1) + "\n")
    log(json.dumps(out["forecast"]) + f" set kept: {out['set_kept']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("build", "check", "fit", "temperature", "diagnose", "external", "record", "write-set", "keys", "followup", "external2", "margin", "external3", "margin2", "external4"))
    ap.add_argument("--choice", default=None, help="temperature, external: the fit read (default: the rule's choice in fits.json)")
    ap.add_argument("--datasets", nargs="+", default=list(DEV))
    ap.add_argument("--compute", action="store_true", help="build: compute frag, loss and ana with the stage's scorers, not read the equal centring's tables")
    ap.add_argument("--processes", type=int, default=5)
    ap.add_argument("--check-only", action="store_true", help="followup: the views' check only")
    a = ap.parse_args()
    if a.what == "build":
        for ds in a.datasets:
            build(ds, compute=a.compute or ds in EXTERNAL, processes=a.processes)
    elif a.what == "check":
        for ds in a.datasets:
            check(ds)
    elif a.what == "fit":
        cmd_fit()
    elif a.what == "temperature":
        cmd_temperature(a.choice)
    elif a.what == "keys":
        cmd_keys(a.datasets)
    elif a.what == "followup":
        cmd_followup(check_only=a.check_only)
    elif a.what == "external3":
        cmd_external3()
    elif a.what == "margin":
        cmd_margin()
    elif a.what == "external4":
        cmd_external4()
    elif a.what == "margin2":
        cmd_margin(steps=M2_STEPS, rule=RULE4, tag="margin2")
    elif a.what == "external2":
        cmd_external2()
    elif a.what == "record":
        cmd_record()
    elif a.what == "write-set":
        cmd_write_set()
    elif a.what == "diagnose":
        cmd_diagnose()
    elif a.what == "external":
        cmd_external(a.choice)


if __name__ == "__main__":
    main()
