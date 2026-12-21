"""A test of a redesign of the ranking score before it is built (13 November 2026): are the weights of the evidence
terms the same on every population when the population terms are cancelled out of the fit?

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/evidence_weights_probe.py --ranked R --runs E --spectra-runs S \
      --caches C [--evaluation V] [--reference F] [--structures T] [--processes 4] [--table FILE]

The thesis. The score has two kinds of term. Evidence terms say how well a structure explains the spectra (the ranker's
cosine, the fragment term, the loss term, the analogue term): chemistry, the same on any set of molecules. Population
terms say which molecules a test set holds (the class share, the literature counts, and with them how far the evidence
may overrule them): no development set can teach those, because the development sets differ from the hidden test in
exactly them. The public board fits the split: the fragment and analogue terms carried over (+0.043 against +0.053
read on CASMI 2022 transfer), the tier-1 weights chosen on the development folds did not (-0.020 against +0.015)
(pipeline/results/isomer_rank/ranking_evidence.md).

The test. Per development molecule the ranker never saw (folds 0 to 4), its first 100 candidates under the old tier-1
score (R/<dataset>/isomer_rank_t1_nolib/ranked.parquet, the runs of evaluation_refit.py's variant `shipped`: sim67, a
2.0887, lambda 0.0143, b 24.8251, library off), and of them the answer's **comparison set**: the candidates of the
answer's formula and of its class (annotated or PubChem-only). Inside such a set the class term is one constant and so
is the formula term, so a conditional logit over it holds neither. A molecule whose answer is not among the 100, or
alone in its set, is left out. (The 100 are chosen by the candidates' features, not by which is the answer, so the
likelihood conditional on the answer being among them is still the model's.) Four evidence features per candidate, raw:
  cos    the ranker's adduct-weighted cosine (the run's spectral term over its b)
  frag   the mean over the usable spectra of sum_p w_p log(EPS_F + E[c, p]) (fragment_term's frag before its centring,
         which is a constant of the formula)
  loss   sum over the diagnostic losses of their observed strength times whether c can make them (the adduct's own
         losses left out)
  ana    log(EPS_A + max_j s_j^3 T[c, j]) over the molecule's analogues, its own reference spectra hidden (analogue_term's
         K before its centring)
and one population feature, pop = log1p(PubMed) + log1p(patents), fitted with them.

Fitted separately on three populations: GNPS timsTOF stress, Public natural products, and Enveda natural products with
TIMS Bench plant standards (the 188 test-like molecules); each weight with a 95 % interval from 300 bootstrap resamples
of the molecules (seed 0). Then each population read with the weights fitted on each other one: the mean reciprocal
rank of the answer within its comparison set.

Controls: the two fits as they were made, per population, over each molecule's whole candidate list with the class term
as an offset (fit.py): the log-likelihood fit of a, lambda and b, and the MRR@25 grid's choice of lambda and b.

The rule, written before the run. **The thesis holds** when (1) each evidence weight's intervals overlap between every
two populations, and (2) no population reads more than 0.01 lower in within-set MRR with another population's weights
than with its own. **It fails** otherwise. The population feature and the two controls are expected to disagree
between populations; if they agree as well as the evidence weights do, the split explains nothing.

Writes pipeline/results/isomer_rank/evidence_weights_probe.json and .md. Nothing here is fitted on the external-check
fold, which is not read.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR, RESULTS, score  # noqa: E402

VIEW = "up_to_3_spectra"
POPULATIONS = {"gnps_timstof_stress": ("gnps_timstof_stress",), "public_natural_products": ("public_natural_products",),
               "enveda_and_tims_bench": ("enveda_natural_products", "timsbench_plant_standards")}
NAMES = {"gnps_timstof_stress": "GNPS timsTOF stress", "public_natural_products": "Public natural products",
         "enveda_and_tims_bench": "Enveda natural products and TIMS Bench plant standards", "pooled": "the three, pooled"}
EVIDENCE = ["cos", "frag", "loss", "ana"]
FEATURES = EVIDENCE + ["pop"]
EPS_F, EPS_A, POWER = 0.2, 0.05, 3
BOOT, SEED, L2, TOLERANCE = 300, 0, 1e-4, 0.01


def raw_terms(g: pd.DataFrame, structs: list, spectra: list, an, afp: np.ndarray, fps: list) -> dict:
    """frag, loss and ana of one molecule's candidates, raw (g in rank order)."""
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank import fragments as F
    n = len(g)
    frag, loss, ana = np.zeros(n), np.zeros(n), np.full(n, np.log(EPS_A))
    if spectra and any(s is not None for s in structs):
        tables: dict = {}
        strength = np.zeros(len(F.LOSS_NAMES))
        for sp, adduct in spectra:
            frag += np.log(EPS_F + F.explain(structs, sp, tables)) @ sp.w / len(spectra)
            st = F.loss_strengths(sp).copy()
            if FT.ADDUCT_LOSSES.get(adduct) is not None:
                st[F.LOSS_NAMES.index(FT.ADDUCT_LOSSES[adduct])] = 0.0
            strength = np.maximum(strength, st)
        loss = F.can_lose(structs).astype(np.float64) @ strength
    else:
        frag[:] = np.log(EPS_F)
    valid = np.array([f is not None for f in fps])
    if len(an) and valid.any():
        cf = np.stack([f if f is not None else np.zeros(A.N_FP_BYTES, np.uint8) for f in fps])
        T = A.tanimoto(cf, afp)
        T = np.where(g.key.to_numpy(object)[:, None] == np.asarray(an.key, object)[None, :], 1.0, T)
        T[~valid] = 0.0
        ana = np.log(EPS_A + (T * np.asarray(an.sim, np.float64)[None, :] ** POWER).max(1))
    return {"frag": frag, "loss": loss, "ana": ana}


def dataset_table(ds: str, a, c, ans: pd.DataFrame, index, structures, log) -> pd.DataFrame:
    """The scope candidates of the dataset's never-seen development molecules with their features."""
    from clean.adducts import norm_adduct
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import fit as FIT
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank import fragments as F
    run = Path(a.ranked) / ds / "isomer_rank_t1_nolib"
    b_old = json.loads((run / "record.json").read_text())["config"]["weights"]["b"]
    r = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "smiles", "formula_key", "score", "spectral"]).to_pandas()
    keep = ans[(ans.dataset == ds) & (ans.fold >= 0) & ~ans.trained_on & (ans.row >= 0)].set_index("molecule_id")
    r = r[r.molecule_id.isin(keep.index)].sort_values(["molecule_id", "rank"]).reset_index(drop=True)
    rows = FIT.table_rows(c, ds, r)
    r["cos"] = r.spectral / b_old
    if not np.allclose(r.cos, c.cosine[rows], atol=1e-9):
        raise RuntimeError(f"{ds}: the run's cosine is not the cache's")
    r["annotated"], r["pop"], r["is_answer"] = c.annotated[rows], c.X[rows, 1], np.isin(rows, keep.row.to_numpy())
    sp = pq.read_table(Path(a.spectra_runs) / ds / VIEW / "spectra" / "spectra.parquet",
                       columns=["molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]).to_pandas()
    sp = sp[sp.molecule_id.isin(keep.index)]
    sp["adduct"] = [norm_adduct(x) for x in sp.adduct]
    by_mol = {m: g for m, g in sp.groupby("molecule_id")}
    hidden = A.read_hide(Path(a.runs) / ds / VIEW / "hide_noref.parquet", index.reference, molecules=set(keep.index))[0]
    t = time.time()
    found = index.find(A.molecule_spectra(sp), hidden, processes=a.processes)
    smiles = r.smiles.unique().tolist()
    structs = dict(zip(smiles, F.structures(smiles, processes=a.processes)))
    fp_of = {s: A.fingerprint(s) for s in smiles}
    frames = []
    for m, g in r.groupby("molecule_id", sort=False):
        an = found.get(m, A.Analogues.empty())
        afp = structures.of(an.key)[0] if len(an) else np.zeros((0, A.N_FP_BYTES), np.uint8)
        spectra = FT.prepared(zip(by_mol[m].ms2_mzs, by_mol[m].ms2_normalized_intensities, by_mol[m].precursor_mz, by_mol[m].adduct)) if m in by_mol else []
        frames.append(g.assign(**raw_terms(g, [structs[s] for s in g.smiles], spectra, an, afp, [fp_of[s] for s in g.smiles])))
    out = pd.concat(frames)
    out["dataset"] = ds
    log(f"{ds}: {len(out):,} candidates of {out.molecule_id.nunique():,} molecules ({time.time() - t:.0f} s)")
    return out


def comparison_sets(d: pd.DataFrame) -> pd.DataFrame:
    """The rows of each molecule's comparison set: the answer's formula and class, at least two candidates."""
    key = d.dataset + "|" + d.molecule_id
    a = d[d.is_answer].drop_duplicates(["dataset", "molecule_id"])
    a_fk, a_cl = dict(zip(a.dataset + "|" + a.molecule_id, a.formula_key)), dict(zip(a.dataset + "|" + a.molecule_id, a.annotated))
    same = (d.formula_key == key.map(a_fk)) & (d.annotated == key.map(a_cl))
    s = d[same].copy()
    s["group"] = (s.dataset + "|" + s.molecule_id)
    n = s.groupby("group").size()
    return s[s.group.isin(n.index[n >= 2])]


class Sets:
    """Comparison sets as arrays: X (rows, features), seg and lens per set, the answer's row per set."""

    def __init__(self, s: pd.DataFrame, features=FEATURES):
        s = s.sort_values("group", kind="stable")
        self.X = s[features].to_numpy(np.float64)
        code = pd.factorize(s.group)[0]
        self.seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
        self.lens = np.diff(np.r_[self.seg, len(code)])
        self.ans = np.flatnonzero(s.is_answer.to_numpy())
        if len(self.ans) != len(self.seg):
            raise RuntimeError("a comparison set without exactly one answer row")
        self.n = len(self.seg)

    def fit(self, counts: np.ndarray | None = None) -> np.ndarray:
        """The weights maximising the mean log-probability of the answer within its set; `counts` weighs the sets (a
        bootstrap resample as multinomial counts)."""
        X, seg, lens, ans = self.X, self.seg, self.lens, self.ans
        sw = np.ones(self.n) if counts is None else np.asarray(counts, np.float64)
        sw = sw / sw.sum()
        rw = np.repeat(sw, lens)
        target = (X[ans] * sw[:, None]).sum(0)

        def loss(w):
            z = X @ w
            top = np.maximum.reduceat(z, seg)
            e = np.exp(z - np.repeat(top, lens))
            tot = np.add.reduceat(e, seg)
            ll = (sw * (z[ans] - top - np.log(tot))).sum()
            grad = target - X.T @ (rw * e / np.repeat(tot, lens))
            return -ll + L2 * (w @ w), -grad + 2 * L2 * w

        return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x

    def read(self, w: np.ndarray) -> dict:
        """The answer's mean reciprocal rank within its set and the share first, under weights w (ties against it)."""
        z = self.X @ w
        place = 1 + np.add.reduceat((z >= np.repeat(z[self.ans], self.lens)).astype(np.int64), self.seg) - 1
        return {"mrr": round(float((1 / place).mean()), 4), "first": round(float((place == 1).mean()), 4)}


def controls(c, ans: pd.DataFrame, log) -> dict:
    """The two fits as they were made, per population, over the whole candidate lists with the class term as an offset."""
    from pipeline.isomer_rank import fit as FIT
    from pipeline.isomer_rank import weights as W
    mix = json.loads((RESULTS / "documentation_mix.json").read_text())["populations"][FIT.MIX]["share_by_pmid_stratum"]
    out = {}
    for name, dss in POPULATIONS.items():
        m = ans[ans.dataset.isin(dss) & (ans.fold >= 0) & ~ans.trained_on & (ans.row >= 0)]
        present = {k: v for k, v in mix.items() if (m.stratum == k).any()}
        mx = {k: v / sum(present.values()) for k, v in present.items()} | {k: 0.0 for k in mix if k not in present}
        ll = c.fit(m.code.to_numpy(), score.Q, mx, c.cosine)
        g = FIT.mrr_grid(c, m.code.to_numpy(), mx, W.COMBINER["ranker"]["a"], log=lambda *a_: None)["all"]
        out[name] = {"molecules": int(len(m)), "log_likelihood": {k: ll[k] for k in ("a", "lambda", "b")}, "mrr_grid": {"lambda": g["lambda"], "b": g["b"]}}
        log(f"controls, {name}: log-likelihood {out[name]['log_likelihood']}, MRR grid {out[name]['mrr_grid']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ranked", required=True, help="the old tier-1 runs, <dir>/<dataset>/isomer_rank_t1_nolib (evaluation_refit.py's variant shipped)")
    ap.add_argument("--runs", required=True, help="the evaluation runs: candidates and hide files")
    ap.add_argument("--spectra-runs", required=True)
    ap.add_argument("--caches", required=True)
    ap.add_argument("--evaluation", default=None)
    ap.add_argument("--reference", default=str(REFERENCE_DIR))
    ap.add_argument("--structures", default=None)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--table", default=None, help="a parquet of the features: read when it exists, else written")
    a = ap.parse_args()
    from pipeline.isomer_rank import analogue as A
    from pipeline.isomer_rank import fit as FIT
    t0 = time.time()
    log = lambda m: print(f"{m} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731
    c = FIT.EvaluationCandidates(a.runs, a.caches, a.evaluation, datasets=FIT.DEV_DATASETS, log=log)
    ans = c.answers
    table = Path(a.table) if a.table else None
    if table is not None and table.exists():
        d = pd.read_parquet(table)
    else:
        index = A.AnalogueIndex(a.reference, log=log)
        structures = A.Structures(a.structures) if a.structures else A.Structures()
        d = pd.concat([dataset_table(ds, a, c, ans, index, structures, log) for ds in FIT.DEV_DATASETS])
        if table is not None:
            d.to_parquet(table)
    s = comparison_sets(d)
    rng = np.random.default_rng(SEED)
    sets, fits = {}, {}
    for name, dss in {**POPULATIONS, "pooled": tuple(FIT.DEV_DATASETS)}.items():
        sets[name] = Sets(s[s.dataset.isin(dss)])
        w = sets[name].fit()
        boot = np.array([sets[name].fit(rng.multinomial(sets[name].n, np.full(sets[name].n, 1.0 / sets[name].n))) for _ in range(BOOT)])
        fits[name] = {"sets": sets[name].n, "candidates": int(len(sets[name].X)), "weights": {f: round(float(x), 4) for f, x in zip(FEATURES, w)},
                      "interval": {f: [round(float(np.quantile(boot[:, i], 0.025)), 4), round(float(np.quantile(boot[:, i], 0.975)), 4)] for i, f in enumerate(FEATURES)}}
        log(f"{name}: {sets[name].n:,} sets, weights {fits[name]['weights']}")
    pops = list(POPULATIONS)
    cross = {b_: {a_: sets[b_].read(np.array([fits[a_]["weights"][f] for f in FEATURES])) for a_ in pops + ["pooled"]} for b_ in pops}
    for b_ in pops:
        cross[b_]["cosine alone"] = sets[b_].read(np.array([1.0, 0, 0, 0, 0]))
    overlap = {f: {f"{x} / {y}": bool(fits[x]["interval"][f][0] <= fits[y]["interval"][f][1] and fits[y]["interval"][f][0] <= fits[x]["interval"][f][1])
                   for i, x in enumerate(pops) for y in pops[i + 1:]} for f in FEATURES}
    worst = max(cross[b_][b_]["mrr"] - cross[b_][a_]["mrr"] for b_ in pops for a_ in pops if a_ != b_)
    rule1 = all(all(v.values()) for f, v in overlap.items() if f in EVIDENCE)
    rule2 = worst <= TOLERANCE
    rec = {"what": "are the evidence weights the same on every population when the population terms are cancelled out of the fit "
                   "(pipeline/results/isomer_rank/scripts/evidence_weights_probe.py)",
           "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "ranked": a.ranked, "features": FEATURES, "evidence": EVIDENCE,
           "eps": {"frag": EPS_F, "ana": EPS_A}, "bootstrap": {"resamples": BOOT, "seed": SEED}, "fits": fits, "intervals_overlap": overlap, "cross": cross,
           "largest_loss_with_another_populations_weights": round(float(worst), 4), "tolerance": TOLERANCE,
           "rule": {"1_evidence_intervals_overlap": rule1, "2_cross_loss_within_tolerance": rule2, "thesis_holds": bool(rule1 and rule2)},
           "controls": controls(c, ans, log), "seconds": round(time.time() - t0, 1)}
    (RESULTS / "evidence_weights_probe.json").write_text(json.dumps(rec, indent=1) + "\n")
    (RESULTS / "evidence_weights_probe.md").write_text(markdown(rec))
    log(f"rule: {rec['rule']}; largest cross loss {worst:.4f}")


def markdown(rec: dict) -> str:
    pops = list(POPULATIONS)
    f, x, ctl = rec["fits"], rec["cross"], rec["controls"]
    cell = lambda p, k: f"{f[p]['weights'][k]:.2f} [{f[p]['interval'][k][0]:.2f}, {f[p]['interval'][k][1]:.2f}]"  # noqa: E731
    L = ["# Are the evidence weights the same on every population?", "",
         f"{rec['date']}. Written by [`scripts/evidence_weights_probe.py`](scripts/evidence_weights_probe.py) from [`evidence_weights_probe.json`](evidence_weights_probe.json); "
         "the script's docstring has the thesis, the method and the rule, written before the run.", "",
         f"**The rule's verdict: the thesis {'holds' if rec['rule']['thesis_holds'] else 'fails'}.** (1) Every evidence weight's intervals overlap between every two populations: "
         f"**{'yes' if rec['rule']['1_evidence_intervals_overlap'] else 'no'}**. (2) No population reads more than {rec['tolerance']} lower with another population's weights than with "
         f"its own: **{'yes' if rec['rule']['2_cross_loss_within_tolerance'] else 'no'}** (the largest loss {rec['largest_loss_with_another_populations_weights']:.4f}).", "",
         "## The weights, fitted inside comparison sets (the answer's formula and class)", "",
         "| | comparison sets | " + " | ".join(("cos (ranker)", "frag", "loss", "ana", "pop (a population term)")) + " |", "|---|---:|---|---|---|---|---|"]
    for p in pops + ["pooled"]:
        L.append(f"| {NAMES[p]} | {f[p]['sets']:,} | " + " | ".join(cell(p, k) for k in FEATURES) + " |")
    L += ["", "Intervals overlap between every two populations: " + "; ".join(f"{k} **{'yes' if all(v.values()) else 'no'}**" for k, v in rec["intervals_overlap"].items()) + ".", "",
          "## Each population read with each population's weights", "", "The answer's mean reciprocal rank within its comparison set (the share placed first).", "",
          "| read on \\\\ weights fitted on | " + " | ".join(NAMES[p] for p in pops) + " | pooled | cosine alone |", "|---|---|---|---|---|---|"]
    for b_ in pops:
        L.append(f"| {NAMES[b_]} | " + " | ".join(f"{x[b_][a_]['mrr']:.3f} ({x[b_][a_]['first']:.3f})" for a_ in pops + ["pooled", "cosine alone"]) + " |")
    L += ["", "## The controls: the fits as they were made, per population", "",
          "Over each molecule's whole candidate list, the class term an offset (`fit.py`).", "",
          "| | molecules | log-likelihood: a | λ | b | MRR@25 grid: λ | b |", "|---|---:|---:|---:|---:|---:|---:|"]
    for p in pops:
        v = ctl[p]
        L.append(f"| {NAMES[p]} | {v['molecules']:,} | {v['log_likelihood']['a']} | {v['log_likelihood']['lambda']} | {v['log_likelihood']['b']} | {v['mrr_grid']['lambda']} | {v['mrr_grid']['b']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
