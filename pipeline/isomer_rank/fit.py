"""The offline fit of the shipped sets of weights (weights.py's COMBINER): `a` (formula_llr), `lambda` (pop) and, for
the `ranker` set, `b` (the contrastive cosine), by conditional logistic regression: the log-probability of the answer under a softmax over each molecule's
candidates, the class term of score.py a fixed offset (q is set, not fitted), each molecule weighted so that the
answers' PubMed strata (0, 1-9, 10-99, 100+) have the shares of COCONUT's structures without a library spectrum
(pipeline/results/isomer_rank/documentation_mix.json, coconut_no_library). scipy's L-BFGS-B, an L2 penalty of 1e-4;
the arithmetic is pipeline/results/isomer_rank/scripts/prior_baseline.py's, and the score is score.py's own, so the fit
is fitted on exactly what the stage computes. Run offline; the stage never imports this module (it needs scipy).

  .venv/bin/python -I pipeline/isomer_rank/fit.py --fit formula-only [--folds 5]   # the set formula-only: a, lambda
  .venv/bin/python -I pipeline/isomer_rank/fit.py --fit ranker [--default NAME]    # the set ranker: a, lambda, b (and the variants)
  .venv/bin/python -I pipeline/isomer_rank/fit.py --fit ranker --cache-name sim50   # the same on another checkpoint's caches
  .venv/bin/python -I pipeline/isomer_rank/fit.py --fit ranker --population evaluation --runs R --caches C [--evaluation E] [--ship unseen|split]
  .venv/bin/python -I pipeline/isomer_rank/fit.py --fit fragments --runs R --caches C --ranked T --fragments F --analogues A \
      [--centring probability|equal] [--record FILE] [--datasets ...] [--weights-out W] [--no-weights-py] [--glacier-runs TREE]
  .venv/bin/python -I pipeline/isomer_rank/fit.py --refit-set [RECORD]   # the set ranker-glacier-fragments-analogues from that fit's record

--fit fragments fits the evidence weights of the sets ranker-fragments (f, l) and ranker-fragments-analogues (f, l,
an) on the shipped `ranker` set (main_evaluation_evidence): each set's weights together, inside each answer's
same-formula, same-class candidates, on the natural-product development datasets. --centring names the centring of the
terms (shortlist.CENTRINGS; the tables must have been computed with it): the default, probability, is the shipped sets'
and reproduces their numbers; the fit records it in its record, in the per-molecule weights (a column `centring`) and
in weights.py's sets, which then run only with it. weights.py's fragment sets are the pipelines scored on the public
board, with the probability centring: a fit under another centring writes no weights.py (--no-weights-py), and its
record by default fit_evidence_<centring>_centring.json, never the shipped sets' fit_evidence_evaluation.json.

--fit fragments --glacier-runs TREE (an explicit option; without it a base run with GLACIER's term is refused, as
before) fits f, l and an of ranker-fragments-analogues around GLACIER's term (pipeline/docs/ranking-stage-decoupled.md,
section 7a, "refit"): the offset is the ranker's score plus c times GLACIER's cosine, c the shipped ranker-glacier set's,
read from that set's runs with the library off (TREE/<dataset>/up_to_3_spectra/isomer_rank_ranker_glacier_nolib,
pipeline_readings.py's), on the same shortlist; the molecules are also those GLACIER never saw (the evaluation build's
in_massspecgym_any_split false). It writes no weights.py, its record by default fit_evidence_with_glacier.json, and
per-molecule weights with GLACIER's weight c beside f, l and an. It reads the four development datasets only (the
default of --datasets with it; the external check's are refused): the external check's weights are written by
combined_set.py without opening its answers.

--refit-set [RECORD] fits nothing: it writes weights.py's set ranker-glacier-fragments-analogues from that fit's record
(default the committed fit_evidence_with_glacier.json; write_glacier_fragments_set), so that the refit can be submitted
beside the candidate "reuse" (the user's decision of 15 November 2026; section 7a's note of that day). The set extends
`ranker`; it holds c and GLACIER's constants as ranker-glacier holds them, f, l and an as fitted on every development
fold, the constants of the fragment, loss and analogue terms as ranker-fragments-analogues holds them, and the record's
centring (equal). A record that is not section 7a's refit (check_refit_record: the pins of combined_set.py) is refused.
Every other set is kept, and DEFAULT too unless `--default NAME` names another: `--refit-set --default
ranker-glacier-fragments-analogues` made this set the default (the user's decisions of 16 to 17 November 2026; before
them the default was ranker-glacier), and `--refit-set --default
ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable` made that set the default (the user's decision of 18
November 2026: public board 0.420), and `--refit-set --default
ranker-mean-of-three-final30b-glacier-fragments-water-substructure-npshare-before-obtainable` made that set the default
(the user's decision of 21 November 2026: public board 0.425). A later fit keeps the set as it keeps ranker-glacier.

--fit ranker --population evaluation fits the `ranker` set on the evaluation datasets instead of the legacy dev tiers
(the legacy dev sets: "tier 1" and "tier 2" name those datasets here, not sets of weights) (main_evaluation): the
development folds 0 to 4 of Enveda natural products, TIMS Bench plant standards, Public natural products and GNPS
timsTOF stress, from one run of pipeline/results/evaluation/scripts/pipeline_readings.py (R) and the cosine caches of
its candidates (C/<dataset>: cosine_cache.py --candidates), cross-fitted by the evaluation build's own folds. Two
variants: `unseen` reads only the molecules the ranker never saw; `split` reads every molecule and gives the cosine of a
molecule the ranker was trained on its own weight, b_seen, which is not shipped (the ranker inflates its cosine on its
own training molecules). It writes fit_tier1_evaluation.json and each variant's per-molecule weights for the readings
(pipeline/results/isomer_rank/scripts/evaluation_refit.py); --ship writes weights.py's `ranker` set from one variant.

With --cache-name NAME the fit reads cosine_cache.cache_dir(dev set, NAME) and writes fit_tier1_NAME.json and
weights_t1_<variant>_NAME.parquet (the file names of the first fits, kept), and the `ranker` set names that cache's
checkpoint (`ranker_file`), which the stage then runs by default.

--fit ranker reads the cosine caches of both legacy dev sets (pipeline/isomer_rank/cosine_cache.py) and fits, each on all the fit's
molecules and on each fold's complement: the shipped configuration (the archive's adduct weights, q = 1/3), the same at
q = 0.15 and 0.50, with a plain mean over the spectra, with the adduct weights re-fitted together with a, lambda and b
(the weight of [M+H]+ held at 1; every adduct of the test's ten free in [0.001, 20]), and the blind control's cosine
(the cosine to the tier's mean query embedding) in place of the molecule's own. It writes fit_tier1.json, the per-
molecule weights of each (build/isomer_rank/dev/tier{1,2}/weights_t1_<variant>.parquet, with b), and weights.py's
`ranker` set; `--default NAME` also sets weights.DEFAULT, the set the stage runs by default (otherwise it is kept). A
new `ranker` set drops the shipped sets fitted on the one it replaces (write_weights_py): fit them again. So a fit that
writes the `ranker` set while the default set extends it (`ranker-glacier-fragments-analogues` did, the default until 18 November 2026; today's
default extends `ranker-mean-of-three`, which a new `ranker` set does not drop) needs `--default`: it stops before
fitting otherwise (check_default), since the default would be dropped whenever the weights move. `--default ranker` or
`formula-only` always holds; the dropped sets come back only by their own fits (GLACIER's weight: glacier_feature.py,
whose record weights.py's `ranker-glacier` block is written from by hand).

The molecules: the legacy dev sets' public libraries ("tier 2") and GNPS uploads of "tier 1" in a database (`would_be` A or B), those whose answer is among their
candidates (build/formula_to_isomer/tier{1,2}/formula_to_isomer). The test-like slice and the GNPS uploads in no
database take no part. Tier 1 is read without its held-out slice (pipeline/isomer_rank/recall.py, which opens the
answer files).

Writes:
  pipeline/isomer_rank/weight_sets/       the shipped weights, one file per set (q = score.Q, every molecule of the fit) and their provenance
  pipeline/results/isomer_rank/fit.json    the shipped fit; per q of recall.Q_RUNS the fit on all the molecules and on each
                                           cross-fitting fold's complement, with how far the weights move between folds
  build/isomer_rank/dev/tier{1,2}/weights_q{15,33,50}.parquet
                                           per molecule (molecule_id, a, lambda, q, fold): the weights its dev readings use.
                                           A molecule of the fit's sets takes the weights fitted without its fold (K
                                           folds over the fit sets' molecules, numpy default_rng(0)); every other
                                           molecule (the test-like slice, the GNPS uploads in no database) takes the
                                           weights fitted on all the fit's molecules
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from pipeline.formula_to_isomer.index import git_commit  # noqa: E402
from pipeline.formula_to_isomer import ROOT  # noqa: E402
from pipeline.isomer_rank import DEV, DEV_SHARED, FINAL30, INPUTS, RESULTS, score  # noqa: E402
from pipeline.isomer_rank.recall import FIT_SETS, MIX, Q_RUNS, STRATA, answer_rows, candidates_dir, dev_dir, q_tag, stratum_of  # noqa: E402
from pipeline.isomer_rank.combiner import recorded_pooling  # noqa: E402
from pipeline.isomer_rank.scorers import WEIGHTED_MEAN  # noqa: E402
from pipeline.isomer_rank.shortlist import BEFORE, CENTRINGS  # noqa: E402

L2 = 1e-4
FOLDS = 5
WEIGHT_SETS = Path(__file__).resolve().parent / "weight_sets"  # the shipped sets of weights, one file each (weights.py reads them)
COLUMNS = ["molecule_id", "formula_llr", "pmid_count", "patent_count", *score.ANNOTATION_FLAGS]


class Candidates:
    """Both tiers' candidates as arrays in the contract's order, molecules coded 0.. over the two tiers, with each
    molecule's answer row (-1: not among its candidates), set and PubMed stratum."""

    def __init__(self, tiers=(1, 2), log=print):
        t0 = time.time()
        mol, llr, pop, ann, frames = [], [], [], [], []
        offset_rows, offset_mol = 0, 0
        for tier in tiers:
            path = candidates_dir(tier)
            names = sorted(pq.read_table(path / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
            t = pq.read_table(path / "candidates.parquet", columns=COLUMNS)
            ids = np.asarray(t.column("molecule_id").to_pylist(), object)
            code = np.searchsorted(np.asarray(names, object), ids)
            if (np.diff(code) < 0).any():
                raise ValueError(f"{path}/candidates.parquet is not in molecule_id order")
            mol.append(code + offset_mol)
            llr.append(t.column("formula_llr").to_numpy())
            pop.append(score.pop(t.column("pmid_count").to_numpy(), t.column("patent_count").to_numpy()))
            ann.append(score.annotated({f: t.column(f).to_numpy(zero_copy_only=False) for f in score.ANNOTATION_FLAGS}))
            a = answer_rows(tier, path)
            a["tier"] = tier
            a["code"] = np.searchsorted(np.asarray(names, object), a.molecule_id.to_numpy(object)) + offset_mol
            a["row"] = np.where(a.answer_row >= 0, a.answer_row + offset_rows, -1)
            frames.append(a)
            offset_rows += t.num_rows
            offset_mol += len(names)
            log(f"tier {tier}: {t.num_rows:,} candidates of {len(names):,} molecules ({time.time() - t0:.0f} s)")
        self.mol = np.concatenate(mol)
        self.llr = np.concatenate(llr)
        self.pop = np.concatenate(pop)
        self.annotated = np.concatenate(ann)
        self.n_molecules = offset_mol
        self.answers = pd.concat(frames, ignore_index=True)
        self.answers["stratum"] = stratum_of(self.answers.answer_pmid_count)
        self.answers["in_fit_sets"] = self.answers.set.isin(FIT_SETS)
        self.X = np.column_stack([self.llr, self.pop])

    keep = None  # a row mask: the rows the stage scores (a key repeated within a molecule: the first only); None, every row

    def selection(self, molecules: np.ndarray, mix: dict):
        """The rows a fit reads and the molecules' weights: the molecules coded `molecules` whose answer is among their
        candidates, their rows the stage scores, each molecule weighted so that the answers' PubMed strata have `mix`."""
        a = self.answers[self.answers.code.isin(molecules) & (self.answers.row >= 0)].sort_values("row")
        rows = a.row.to_numpy()
        use_mol = np.zeros(self.n_molecules, bool)
        use_mol[a.code.to_numpy()] = True
        keep = np.ones(len(self.mol), bool) if self.keep is None else self.keep
        use = use_mol[self.mol] & keep
        if not use[rows].all():
            raise ValueError("an answer row is not among the rows the stage scores")
        ans = (np.cumsum(use) - 1)[rows]
        mol = self.mol[use]
        seg = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]])
        lens = np.diff(np.r_[seg, len(mol)])
        stratum = a.stratum.to_numpy()
        have = {k: float((stratum == k).mean()) for k in STRATA}
        weight = np.array([mix[k] / have[k] for k in stratum])
        weight = weight / weight.sum()
        return a, keep, use, ans, mol, seg, lens, stratum, weight

    @staticmethod
    def maximise(X: np.ndarray, off: np.ndarray, ans: np.ndarray, seg: np.ndarray, lens: np.ndarray, weight: np.ndarray,
                 bounds=None):
        """The weights w maximising the weighted mean log-probability of the answer under a softmax of X w + off over
        each molecule's rows (L2 penalty L2), from 0, by L-BFGS-B with the analytic gradient. Optional `bounds`
        (e.g. `[(0.0, None)] * X.shape[1]`) constrains weights during L-BFGS-B optimization."""
        row_weight = np.repeat(weight, lens)
        target = (X[ans] * weight[:, None]).sum(0)

        def loss(w):
            z = X @ w + off
            top = np.maximum.reduceat(z, seg)
            e = np.exp(z - np.repeat(top, lens))
            total = np.add.reduceat(e, seg)
            ll = (weight * (z[ans] - top - np.log(total))).sum()
            grad = target - X.T @ (row_weight * e / np.repeat(total, lens))
            return -ll + L2 * (w @ w), -grad + 2 * L2 * w

        return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds)

    @staticmethod
    def described(a: pd.DataFrame, r, seg, mol, stratum, t0) -> dict:
        by = ({"by_tier": {f"tier{t}": int((a.tier == t).sum()) for t in sorted(a.tier.unique())}} if "tier" in a.columns
              else {"by_dataset": {d: int((a.dataset == d).sum()) for d in sorted(a.dataset.unique())}})
        return {"molecules": int(len(seg)), "candidates": int(len(mol)), "by_stratum": {k: int((stratum == k).sum()) for k in STRATA}, **by,
                "mean_log_probability_of_the_answer": round(-float(r.fun), 4), "converged": bool(r.success), "iterations": int(r.nit),
                "seconds": round(time.time() - t0, 1)}

    def fit(self, molecules: np.ndarray, q: float, mix: dict, cosine: np.ndarray | None = None, split: np.ndarray | None = None) -> dict:
        """(a, lambda) fitted on the molecules coded `molecules` whose answer is among their candidates; with
        `cosine` (one per candidate row) also b, its weight. With `split` (bool per candidate row) the cosine has two
        weights: b on the rows where split is False and b_seen where it is True (fit.py --population evaluation: the
        molecules the ranker was trained on, whose cosines it inflates, get their own weight, and b alone is shipped)."""
        a, keep, use, ans, mol, seg, lens, stratum, weight = self.selection(molecules, mix)
        cols = [self.X[use]]
        if cosine is not None:
            cos = np.asarray(cosine, np.float64)[use]
            if split is None:
                cols.append(cos[:, None])
            else:
                s = np.asarray(split, bool)[use]
                cols.append(np.column_stack([np.where(s, 0.0, cos), np.where(s, cos, 0.0)]))
        X = np.column_stack(cols) if len(cols) > 1 else cols[0]
        del cols
        off = score.class_term(self.annotated[keep], self.mol[keep], q, self.n_molecules)[use[keep]]
        t0 = time.time()
        r = self.maximise(X, off, ans, seg, lens, weight)
        return {"a": round(float(r.x[0]), 4), "lambda": round(float(r.x[1]), 4), **({"b": round(float(r.x[2]), 4)} if cosine is not None else {}),
                **({"b_seen": round(float(r.x[3]), 4)} if cosine is not None and split is not None else {}), "q": q,
                **self.described(a, r, seg, mol, stratum, t0)}

    def fit_adducts(self, molecules: np.ndarray, q: float, mix: dict, sums: np.ndarray, counts: np.ndarray, adducts: list[str],
                    start: dict, loss_only: bool = False):
        """a, lambda, b and the adduct weights together, on the molecules coded `molecules` whose answer is among their
        candidates. `sums` (rows, K; float32 is enough) and `counts` (molecules, K) are cosine_cache.Cache.adduct_sums'
        over both tiers,
        their last column every other adduct (weight DEFAULT_ADDUCT_WEIGHT, fixed); the weight of adducts[0] ([M+H]+)
        is held at 1, the others free in [0.001, 20]. `start` gives a, lambda, b and the starting weights."""
        from pipeline.isomer_rank.contrastive import DEFAULT_ADDUCT_WEIGHT
        a = self.answers[self.answers.code.isin(molecules) & (self.answers.row >= 0)].sort_values("row")
        rows = a.row.to_numpy()
        use_mol = np.zeros(self.n_molecules, bool)
        use_mol[a.code.to_numpy()] = True
        use = use_mol[self.mol]
        X = self.X[use]
        S = sums[use]
        mol = self.mol[use]
        off = score.class_term(self.annotated, self.mol, q, self.n_molecules)[use]
        ans = (np.cumsum(use) - 1)[rows]
        seg = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]])
        lens = np.diff(np.r_[seg, len(mol)])
        N = np.asarray(counts, np.float64)[mol[seg]]  # per molecule of the fit: its spectra counts by adduct
        stratum = a.stratum.to_numpy()
        have = {k: float((stratum == k).mean()) for k in STRATA}
        weight = np.array([mix[k] / have[k] for k in stratum])
        weight = weight / weight.sum()
        row_weight = np.repeat(weight, lens)
        k = S.shape[1]
        free = np.arange(1, k - 1)  # adducts[1:]: the ten's other nine

        def unpack(theta):
            w = np.ones(k)
            w[free] = theta[3:]
            w[k - 1] = DEFAULT_ADDUCT_WEIGHT
            return theta[:3], w

        def loss(theta):
            (wa, wl, wb), w = unpack(theta)
            den = np.repeat(N @ w, lens)
            cos = (S @ w.astype(S.dtype)).astype(np.float64) / den
            z = X[:, 0] * wa + X[:, 1] * wl + wb * cos + off
            top = np.maximum.reduceat(z, seg)
            e = np.exp(z - np.repeat(top, lens))
            total = np.add.reduceat(e, seg)
            ll = (weight * (z[ans] - top - np.log(total))).sum()
            gz = -row_weight * e / np.repeat(total, lens)
            gz[ans] += weight
            g_abl = np.array([gz @ X[:, 0], gz @ X[:, 1], gz @ cos])
            h = gz * wb / den
            g_w = (S.T @ h.astype(S.dtype)).astype(np.float64) - N.T @ np.add.reduceat(h * cos, seg)
            ab = theta[:3]
            return -ll + L2 * (ab @ ab), -np.r_[g_abl, g_w[free]] + np.r_[2 * L2 * ab, np.zeros(len(free))]

        t0 = time.time()
        x0 = np.r_[start["a"], start["lambda"], start["b"], [start["weights"][x] for x in adducts[1:]]]
        if loss_only:  # the tests check the gradient
            return loss, x0
        r = minimize(loss, x0, jac=True, method="L-BFGS-B", bounds=[(None, None)] * 3 + [(1e-3, 20.0)] * len(free))
        (wa, wl, wb), w = unpack(r.x)
        return {"a": round(float(wa), 4), "lambda": round(float(wl), 4), "b": round(float(wb), 4), "q": q,
                "adduct_weights": {x: round(float(w[i]), 4) for i, x in enumerate(adducts)},
                "molecules": int(len(seg)), "candidates": int(len(mol)), "by_tier": {f"tier{t}": int((a.tier == t).sum()) for t in sorted(a.tier.unique())},
                "mean_log_probability_of_the_answer": round(-float(r.fun), 4), "converged": bool(r.success), "iterations": int(r.nit),
                "seconds": round(time.time() - t0, 1)}


DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")  # folds 0 to 4
EXTERNAL_DATASETS = ("casmi2022_transfer", "casmi2017")  # the external-check fold: never fitted on
VIEW = "up_to_3_spectra"


class EvaluationCandidates(Candidates):
    """The evaluation datasets' candidates (one run of pipeline_readings.py: <runs>/<dataset>/<view>/formula_to_isomer)
    with their cosine caches (<caches>/<dataset>, cosine_cache.py over those candidates), in the arrays the fit reads.
    Molecules are coded 0.. over the datasets in the order given. Per molecule (`answers`): the dataset, its answer's
    row (the first candidate row whose key is an accepted answer, metric_key; -1 when none is), the PubMed stratum of
    the answer (population.max_pmid_count), the evaluation build's fold (-1 for the external-check fold and for a case
    outside the primary denominator), whether the ranker was trained on its measured spectra (pipeline_summary.py's
    `trained_on`: in the cleaned table and not in a legacy dev set), whether GLACIER saw it (`glacier_seen`: in
    MassSpecGym, any split) and whether the stage scores it by the formula-only
    set's weights (none of its spectra has a finite embedding). Per row: the cosine as the stage fills it (stage.fill_missing_cosines), `seen`
    (its molecule's trained_on) and `keep` (a key repeated within a molecule: the first only, as the stage keeps)."""

    def __init__(self, runs, caches, evaluation=None, datasets=DEV_DATASETS + EXTERNAL_DATASETS, view: str = VIEW, log=print):
        import pyarrow as pa
        import pyarrow.compute as pc
        from pipeline.evaluation import catalog
        from pipeline.formula_rank.stage import sha256
        from pipeline.isomer_rank.cosine_cache import Cache
        from pipeline.isomer_rank.stage import fill_missing_cosines
        t0 = time.time()
        kw = {} if evaluation is None else {"root": evaluation}
        X, mol, ann, keep, cos, frames, self.sources = [], [], [], [], [], [], {}
        offset = 0
        for ds in datasets:
            cand = Path(runs) / ds / view / "formula_to_isomer"
            cache = Cache(Path(caches) / ds)
            digest = sha256(cand / "candidates.parquet")
            if digest != cache.record["candidates"]["sha256"]:
                raise ValueError(f"{cache.path} is the cosine cache of other candidates than {cand}")
            names = sorted(pq.read_table(cand / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
            t = pq.read_table(cand / "candidates.parquet", columns=["formula_llr", "pmid_count", "patent_count", "key", *score.ANNOTATION_FLAGS])
            m = cache.row_molecules()
            if len(m) != t.num_rows or cache.n_molecules != len(names):
                raise ValueError(f"{cache.path} does not hold one row per candidate row of {cand}")
            key = pc.dictionary_encode(t.column("key").combine_chunks().cast(pa.string()))
            kc = key.indices.to_numpy().astype(np.int64)
            first = np.zeros(len(m), bool)
            first[np.unique(m * (int(kc.max()) + 1) + kc, return_index=True)[1]] = True
            c, without, counts = fill_missing_cosines(np.asarray(cache.cosine), m, len(names))
            pop = catalog.population(ds, **kw)
            pop = pop[pop.in_primary_denominator].set_index("case_id")
            accepted = catalog.answers(ds, **kw).groupby("case_id").metric_key.agg(set).to_dict()
            # the answer rows: candidate rows whose key is any accepted key, kept where it is its own molecule's
            listed = pc.is_in(key.dictionary, value_set=pa.array(sorted({k for ks in accepted.values() for k in ks}), pa.string())).to_numpy(zero_copy_only=False)
            hit = np.flatnonzero(listed[kc])
            hit_keys = key.dictionary.take(pa.array(kc[hit])).to_pylist()
            row = np.full(len(names), -1, np.int64)
            for r, k in zip(hit, hit_keys):
                i = m[r]
                if row[i] < 0 and k in accepted.get(names[i], ()):
                    row[i] = r
            p = pop.reindex(names)
            fold = pd.to_numeric(p.fold.where(p.fold.astype(str) != "external_check"), errors="coerce").fillna(-1).astype(int).to_numpy()
            trained = (p.in_cleaned_reference.fillna(False).astype(bool) & ~p.in_legacy_tier1.fillna(False).astype(bool) & ~p.in_legacy_tier2.fillna(False).astype(bool)).to_numpy()
            frames.append(pd.DataFrame({"dataset": ds, "molecule_id": names, "code": np.arange(len(names)) + offset,
                                        "row": np.where(row >= 0, row + sum(len(x) for x in mol), -1),
                                        "stratum": stratum_of(p.max_pmid_count.fillna(0)).to_numpy(), "fold": fold, "trained_on": trained,
                                        "glacier_seen": p.in_massspecgym_any_split.fillna(False).astype(bool).to_numpy(),
                                        "in_population": p.in_primary_denominator.fillna(False).astype(bool).to_numpy(), "without_a_cosine": without}))
            X.append(np.column_stack([t.column("formula_llr").to_numpy(), score.pop(t.column("pmid_count").to_numpy(), t.column("patent_count").to_numpy())]))
            ann.append(score.annotated({f: t.column(f).to_numpy(zero_copy_only=False) for f in score.ANNOTATION_FLAGS}))
            mol.append(m + offset)
            keep.append(first)
            cos.append(c)
            self.sources[ds] = {"candidates": str(cand), "candidates_sha256": digest, "cache": cache.describe(), "cosine_fill": counts,
                                "repeated_keys_left_out": int((~first).sum()), "row_offset": int(sum(len(x) for x in mol[:-1])), "rows": int(len(m)),
                                "molecule_offset": int(offset)}
            offset += len(names)
            log(f"{ds}: {t.num_rows:,} candidate rows of {len(names):,} molecules, {int((row >= 0).sum()):,} answers among them ({time.time() - t0:.0f} s)")
            del t, key, kc
        self.mol = np.concatenate(mol)
        self.X = np.concatenate(X)
        self.annotated = np.concatenate(ann)
        self.keep = np.concatenate(keep)
        self.cosine = np.concatenate(cos)
        self.n_molecules = offset
        self.answers = pd.concat(frames, ignore_index=True)
        self.answers.loc[~self.answers.in_population | self.answers.without_a_cosine, "row"] = -1  # neither enters a fit
        self.seen = self.answers.trained_on.to_numpy()[self.mol]
        ranker = {s["cache"]["ranker_sha256"] for s in self.sources.values()}
        if len(ranker) != 1:
            raise ValueError(f"the caches were computed with different checkpoints: {ranker}")
        self.ranker_sha256 = ranker.pop()


def folds_of(c: Candidates, k: int) -> pd.Series:
    """Each molecule of the fit's sets a fold 0..k-1 (a seeded permutation of their (tier, molecule_id)); -1 for every
    other molecule."""
    a = c.answers.sort_values(["tier", "molecule_id"])
    part = a[a.in_fit_sets]
    perm = np.random.default_rng(0).permutation(len(part))
    fold = pd.Series(-1, index=a.code.to_numpy())
    fold.loc[part.code.to_numpy()[perm]] = np.arange(len(part)) % k
    return fold


def spread(fits: list[dict]) -> dict:
    out = {}
    for w in ("a", "lambda", "b", "b_seen"):
        if not all(w in f for f in fits):
            continue
        x = np.array([f[w] for f in fits])
        out[w] = {"min": round(float(x.min()), 4), "max": round(float(x.max()), 4), "sd": round(float(x.std(ddof=1)), 4) if len(x) > 1 else None}
    return out


SET_BASE = "ranker"  # the set the others extend: their weights are added to its score, and fitted on it
FITTED_ON = ("a", "lambda", "b", "ranker_sha256", "pooling")  # what a set that extends another records of it, to be refused once it changes


def write_weights_py(sets: dict | None = None, default: str | None = None, directory: Path | None = None) -> None:
    """The shipped sets of weights (pipeline/isomer_rank/weight_sets/, read by weights.py) with `sets` ({name: its
    block, provenance included}) in place of those of the same name, and DEFAULT set to `default` (None: kept). A set
    that extends another and was fitted on other weights of it than the ones written is dropped (its weights were
    fitted on that set's score as it was): its file is removed. The default must be among the sets written. One file per
    set (weights.py's set_file): a set whose block is unchanged is not rewritten, so two branches that fit different sets
    edit different files. (The name is kept from when the sets were one file, weights.py.)"""
    from pipeline.isomer_rank import weights as W
    directory = Path(directory) if directory is not None else W.SETS_DIR
    shipped = W.read_sets(directory)
    stage = W.read_stage(directory)
    combiner = {**shipped, **(sets or {})}
    for name, block in list(combiner.items()):
        base = block.get("extends")
        if base is not None and name not in (sets or {}):
            if base not in combiner or {k: block.get("fitted_on", {}).get(k) for k in FITTED_ON} != {k: combiner[base].get(k) for k in FITTED_ON}:
                del combiner[name]
    default = stage["default"] if default is None else default
    if default not in combiner:
        raise ValueError(f"the default set of weights {default!r} is not among those written ({sorted(combiner)}): name another (--default)")
    for name, block in combiner.items():
        f = W.set_file(name, directory)
        text = json.dumps(block, indent=1, ensure_ascii=False) + "\n"
        if not f.exists() or f.read_text() != text:
            f.write_text(text)
    for name in set(shipped) - set(combiner):
        W.set_file(name, directory).unlink()
    if default != stage["default"]:
        (directory / W.STAGE_FILE.name).write_text(json.dumps({**stage, "default": default}, indent=1) + "\n")

RANKER_VARIANTS = {  # name: (cosine, q); the cosine: the archive's adduct weights, a plain mean, re-fitted weights, the blind control
    "legacy_q33": ("legacy", 1.0 / 3.0), "legacy_q15": ("legacy", 0.15), "legacy_q50": ("legacy", 0.50), "mean_q33": ("mean", 1.0 / 3.0),
    "refit_q33": ("refit", 1.0 / 3.0), "blind_q33": ("blind", 1.0 / 3.0)}
SHIPPED_VARIANT = "legacy_q33"


def ranker_weights_path(tier: int, variant: str, name: str | None = None) -> Path:
    return dev_dir(tier) / (f"weights_t1_{variant}.parquet" if not name else f"weights_t1_{variant}_{name}.parquet")


def write_dev_weights(c: Candidates, fold: pd.Series, full: dict, per_fold: list[dict], path_of) -> None:
    """Per molecule of each tier: the weights fitted without its fold (the fit's sets) or on every fit molecule (the
    others), as stage.py --weights reads them."""
    for tier in (1, 2):
        ans = c.answers[c.answers.tier == tier]
        f = fold.reindex(ans.code.to_numpy()).to_numpy()
        pick = lambda key: [per_fold[k][key] if k >= 0 else full[key] for k in f]  # noqa: E731
        w = pd.DataFrame({"molecule_id": ans.molecule_id.to_numpy(), "fold": f, "a": pick("a"), "lambda": pick("lambda"), "q": full["q"]})
        if "b" in full:
            w["b"] = pick("b")
        out = path_of(tier)
        out.parent.mkdir(parents=True, exist_ok=True)
        w.to_parquet(out, index=False)


def main_ranker(a) -> None:
    """The `ranker` set's fits on the legacy dev sets (module docstring)."""
    from pipeline.isomer_rank.contrastive import ADDUCT_WEIGHTS
    from pipeline.isomer_rank.cosine_cache import Cache, cache_dir
    from pipeline.isomer_rank.recall import queries_path
    t0 = time.time()
    mix = json.loads((RESULTS / "documentation_mix.json").read_text())["populations"][MIX]["share_by_pmid_stratum"]
    c = Candidates()
    name = a.cache_name
    caches = {t: Cache(cache_dir(t, name)) for t in (1, 2)}
    for t, cache in caches.items():
        cache.check(candidates_dir(t), queries_path(t))
    sha = {cache.record["ranker"]["sha256"] for cache in caches.values()}
    if len(sha) != 1:
        raise ValueError(f"the two caches were computed with different checkpoints: {sha}")
    ranker_sha256 = sha.pop()
    cos = {"legacy": np.concatenate([np.asarray(caches[t].cosine) for t in (1, 2)]),
           "mean": np.concatenate([caches[t].combine(mean=True) for t in (1, 2)]),
           "blind": np.concatenate([np.asarray(caches[t].blind, np.float64) for t in (1, 2)])}
    if len(cos["legacy"]) != len(c.mol):
        raise ValueError("the caches do not hold one cosine per candidate row of the two tiers")
    log = lambda m: print(f"{m} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731
    log(f"cosines read: {len(c.mol):,} rows")
    fold = folds_of(c, a.folds)
    fit_mols = fold.index[fold >= 0].to_numpy()
    adducts = list(ADDUCT_WEIGHTS)
    record = {"what": "a, lambda and b of the ranker's score by conditional logistic regression (pipeline/isomer_rank/fit.py --fit ranker)",
              "offset": "score.class_term at q (not fitted)", "features": ["formula_llr", "pop", "cosine"], "l2": L2, "weighted_to": {MIX: mix},
              "fit_sets": list(FIT_SETS), "excluded": ["tier1_test_like", "tier1_gnps_in_no_database", "molecules whose answer is not among their candidates"],
              "held_out_excluded": True, "folds": a.folds, "fold_assignment": "fit.py folds_of: the formula-only fit's folds",
              "ranker_sha256": ranker_sha256, "caches": {f"tier{t}": caches[t].describe() for t in (1, 2)},
              "candidates": {f"tier{t}": {"path": str(candidates_dir(t)), "git_commit": json.loads((candidates_dir(t) / "record.json").read_text()).get("git_commit")} for t in (1, 2)},
              "variants": {}}
    for name_v, (kind, q) in RANKER_VARIANTS.items():
        if kind == "refit":
            continue
        full = c.fit(fit_mols, q, mix, cos[kind])
        per_fold = [c.fit(fold.index[(fold >= 0) & (fold != k)].to_numpy(), q, mix, cos[kind]) for k in range(a.folds)]
        record["variants"][name_v] = {"cosine": kind, "q": q, "all": full, "folds": per_fold, "spread_between_folds": spread(per_fold)}
        write_dev_weights(c, fold, full, per_fold, lambda t, n=name_v: ranker_weights_path(t, n, name))
        log(f"{name_v}: all a {full['a']}, lambda {full['lambda']}, b {full['b']}; folds b {[f['b'] for f in per_fold]}")
    # the adduct weights re-fitted with a, lambda and b
    sums = np.empty((len(c.mol), len(adducts) + 1), np.float32)
    counts, at = [], 0
    for t in (1, 2):
        s_, n_ = caches[t].adduct_sums(adducts)
        sums[at:at + len(s_)] = s_
        at += len(s_)
        counts.append(n_)
        del s_
    counts = np.concatenate(counts)
    log("adduct sums read")
    base = record["variants"][SHIPPED_VARIANT]
    start = {**{k: base["all"][k] for k in ("a", "lambda", "b")}, "weights": ADDUCT_WEIGHTS}
    q = RANKER_VARIANTS["refit_q33"][1]
    full = c.fit_adducts(fit_mols, q, mix, sums, counts, adducts, start)
    per_fold = []
    for k in range(a.folds):
        st = {**{x: base["folds"][k][x] for x in ("a", "lambda", "b")}, "weights": ADDUCT_WEIGHTS}
        per_fold.append(c.fit_adducts(fold.index[(fold >= 0) & (fold != k)].to_numpy(), q, mix, sums, counts, adducts, st))
    record["variants"]["refit_q33"] = {"cosine": "refit", "q": q, "all": full, "folds": per_fold, "spread_between_folds": spread(per_fold),
                                       "adduct_weights_between_folds": {x: [f["adduct_weights"][x] for f in per_fold] for x in adducts}}
    write_dev_weights(c, fold, full, per_fold, lambda t: ranker_weights_path(t, "refit_q33", name))
    log(f"refit_q33: all a {full['a']}, lambda {full['lambda']}, b {full['b']}, weights {full['adduct_weights']}")
    shipped = record["variants"][SHIPPED_VARIANT]["all"]
    record["shipped"] = {**shipped, "variant": SHIPPED_VARIANT}
    record["git_commit"] = git_commit()
    record["date"] = datetime.date.today().isoformat()
    record["seconds"] = round(time.time() - t0, 1)
    record_name = "fit_tier1.json" if not name else f"fit_tier1_{name}.json"
    (RESULTS / record_name).write_text(json.dumps(record, indent=1) + "\n")
    if not a.no_weights_py:
        ranker_path = Path(caches[1].record["ranker"]["path"])
        ranker_set = {"a": shipped["a"], "lambda": shipped["lambda"], "b": shipped["b"], "q": shipped["q"], "adduct_weights": "legacy",
                      "adduct_weights_table": None, "ranker_sha256": ranker_sha256}
        if ranker_path.name != FINAL30:  # the stage's default checkpoint follows it (shipped_ranker_file)
            ranker_set["ranker_file"] = ranker_path.name
        ranker_set["pooling"] = WEIGHTED_MEAN  # the caches' cosines are the weighted mean (cosine_cache.py)
        prov = {"fitted_by": "pipeline/isomer_rank/fit.py --fit ranker" + (f" --cache-name {name}" if name else ""), "record": f"pipeline/results/isomer_rank/{record_name}",
                "date": record["date"], "git_commit": record["git_commit"], "sets": list(FIT_SETS), "molecules": shipped["molecules"], "by_tier": shipped["by_tier"],
                "weighted_to": MIX, "l2": L2, "adduct_weights": "the archive's (contrastive.ADDUCT_WEIGHTS)",
                "checkpoint": f"build/isomer_rank/ranker/{ranker_path.name}",
                "mean_log_probability_of_the_answer": shipped["mean_log_probability_of_the_answer"],
                "spread_between_folds": record["variants"][SHIPPED_VARIANT]["spread_between_folds"]}
        write_weights_py({"ranker": {**ranker_set, "provenance": prov}}, default=a.default)
    print(f"shipped ranker set: a {shipped['a']}, lambda {shipped['lambda']}, b {shipped['b']} on {shipped['molecules']:,} molecules; {record['seconds']} s")


EVALUATION_VARIANTS = {  # name: (the development molecules the fit reads, whether the cosine is split by the ranker's exposure)
    "unseen": ("the molecules the ranker never saw (trained_on false)", False),
    "split": ("every molecule; the cosine of a molecule the ranker was trained on has its own weight, b_seen, which is not shipped", True)}
MRR_LAMBDAS = (0.0, 0.0143, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
MRR_BS = (24.8251, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 70.0, 80.0)
MRR_RULE = ("`mrr`: lambda and b chosen on a grid (MRR_LAMBDAS x MRR_BS) to maximise the mix-weighted MRR@25 with the library off of the molecules "
            "the ranker never saw (answer among the candidates; its place 1 + the candidates scoring strictly higher), a held at the shipped ranker set's "
            "value; the log-likelihood fits (unseen, split) raise the answer's probability deep in the list at the cost of the first places")


def mrr_grid(c: "EvaluationCandidates", molecules: np.ndarray, mix: dict, a_fixed: float, q: float = score.Q, log=print) -> dict:
    """The `mrr` variant: per grid point (lambda, b) every molecule's reciprocal rank at 25, once; then the point that
    maximises the mix-weighted mean on all the molecules and on each fold's complement (each subset reweighted to `mix`)."""
    a_, keep, use, idx, mol, seg, lens, stratum, _ = c.selection(molecules, mix)
    off = score.class_term(c.annotated[keep], c.mol[keep], q, c.n_molecules)[use[keep]] + a_fixed * c.X[use, 0]
    pop, cos = c.X[use, 1], np.nan_to_num(c.cosine[use])
    fold = a_.fold.to_numpy()
    rr = {}
    t0 = time.time()
    for lam in MRR_LAMBDAS:
        for b in MRR_BS:
            z = off + lam * pop + b * cos
            place = 1 + np.add.reduceat((z > np.repeat(z[idx], lens)).astype(np.int64), seg)
            rr[(lam, b)] = np.where(place <= 25, 1.0 / place, 0.0)
    log(f"mrr grid: {len(rr)} points over {len(seg):,} molecules ({time.time() - t0:.0f} s)")

    def best(mask):
        s = stratum[mask]
        have = {k: float((s == k).mean()) for k in STRATA}
        w = np.array([mix[k] / have[k] if have[k] else 0.0 for k in s])
        w /= w.sum()
        values = {g: float(w @ v[mask]) for g, v in rr.items()}
        g = max(values, key=values.get)
        return {"a": a_fixed, "lambda": g[0], "b": g[1], "mix_weighted_mrr25": round(values[g], 4), "molecules": int(mask.sum()),
                "surface": {f"{k[0]}|{k[1]}": round(x, 4) for k, x in values.items()}}

    full = best(np.ones(len(seg), bool))
    per_fold = {int(k): best(fold != k) for k in sorted(set(fold))}
    return {"all": full, "folds": per_fold}


def evaluation_weights_path(out, variant: str, dataset: str) -> Path:
    return Path(out) / variant / f"{dataset}.parquet"


def main_evaluation(a) -> None:
    """The `ranker` set's a, lambda and b fitted on the evaluation datasets (--fit ranker --population evaluation): the development datasets'
    molecules of folds 0 to 4 whose answer is among their candidates, cross-fitted by the evaluation build's own folds
    (each fold's weights fitted without it); the external-check fold (CASMI 2022 transfer, CASMI 2017, and the
    development cases whose identity group holds a CASMI case) takes the weights fitted on every development molecule
    and enters no fit. Molecules weighted to the same documentation mix as the legacy fit. Writes
    fit_tier1_evaluation.json, each variant's per-molecule weights (stage.py --weights) under --weights-out, and, with
    --ship VARIANT, weights.py's `ranker` set from that variant's fit on every development molecule."""
    t0 = time.time()
    log = lambda m: print(f"{m} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731
    mix = json.loads((RESULTS / "documentation_mix.json").read_text())["populations"][MIX]["share_by_pmid_stratum"]
    c = EvaluationCandidates(a.runs, a.caches, a.evaluation, log=log)
    ans = c.answers
    dev = ((ans.fold >= 0) & ans.dataset.isin(DEV_DATASETS)).to_numpy()
    findable = (ans.row >= 0).to_numpy()
    folds = sorted(int(f) for f in ans.fold[dev].unique())
    q = score.Q
    record = {"what": "a, lambda and b of the ranker's score by conditional logistic regression on the evaluation datasets (pipeline/isomer_rank/fit.py --fit ranker --population evaluation)",
              "offset": "score.class_term at q (not fitted)", "features": ["formula_llr", "pop", "cosine"], "l2": L2, "weighted_to": {MIX: mix}, "q": q,
              "development_datasets": list(DEV_DATASETS), "external_datasets": list(EXTERNAL_DATASETS), "view": VIEW,
              "folds": folds, "fold_assignment": "the evaluation build's `fold` (global identity groups); the external-check fold enters no fit",
              "answer": "the first candidate row whose key is an accepted answer (answers.parquet metric_key)",
              "stratum": "the PubMed stratum of population.max_pmid_count", "trained_on": "in the cleaned table and not in a legacy tier (pipeline_summary.py)",
              "held_out_excluded": "by the evaluation build (every protected identity excluded)", "runs": str(a.runs), "caches": str(a.caches),
              "ranker_sha256": c.ranker_sha256, "sources": c.sources,
              "molecules": {ds: {"all": int((ans.dataset == ds).sum()), "development_fold": int((dev & (ans.dataset == ds).to_numpy()).sum()),
                                 "answer_among_candidates": int((findable & (ans.dataset == ds).to_numpy()).sum()),
                                 "never_seen": int((~ans.trained_on & (ans.dataset == ds)).sum())} for ds in ans.dataset.unique()},
              "variants": {}}
    for name, (what, split) in EVALUATION_VARIANTS.items():
        sel = dev & findable & (np.ones(len(ans), bool) if split else ~ans.trained_on.to_numpy())
        sp = c.seen if split else None
        full = c.fit(ans.code[sel].to_numpy(), q, mix, c.cosine, sp)
        per_fold = {k: c.fit(ans.code[sel & (ans.fold != k).to_numpy()].to_numpy(), q, mix, c.cosine, sp) for k in folds}
        record["variants"][name] = {"what": what, "all": full, "folds": {str(k): f for k, f in per_fold.items()},
                                    "spread_between_folds": spread(list(per_fold.values()))}
        for ds, g in ans.groupby("dataset", sort=False):
            pick = lambda key: [per_fold[k][key] if k in per_fold else full[key] for k in g.fold]  # noqa: E731
            w = pd.DataFrame({"molecule_id": g.molecule_id.to_numpy(), "fold": g.fold.to_numpy(), "a": pick("a"), "lambda": pick("lambda"), "q": q, "b": pick("b")})
            path = evaluation_weights_path(a.weights_out, name, ds)
            path.parent.mkdir(parents=True, exist_ok=True)
            w.to_parquet(path, index=False)
        log(f"{name}: all a {full['a']}, lambda {full['lambda']}, b {full['b']}" + (f", b_seen {full['b_seen']}" if split else "")
            + f" on {full['molecules']:,} molecules; folds b {[f['b'] for f in per_fold.values()]}")
    # the mrr variant: lambda and b chosen by the metric itself (MRR_RULE)
    from pipeline.isomer_rank.combiner import BASE, resolve
    sel = dev & findable & ~ans.trained_on.to_numpy()
    g = mrr_grid(c, ans.code[sel].to_numpy(), mix, resolve(BASE)["a"], q, log=log)
    full, per_fold = g["all"], g["folds"]
    record["variants"]["mrr"] = {"what": MRR_RULE, "all": {k: v for k, v in full.items() if k != "surface"},
                                 "folds": {str(k): {x: y for x, y in f.items() if x != "surface"} for k, f in per_fold.items()},
                                 "surface_all": full["surface"], "spread_between_folds": spread(list(per_fold.values())),
                                 "grid": {"lambda": list(MRR_LAMBDAS), "b": list(MRR_BS)}}
    for ds, gr in ans.groupby("dataset", sort=False):
        pick = lambda key: [per_fold[k][key] if k in per_fold else full[key] for k in gr.fold]  # noqa: E731
        w = pd.DataFrame({"molecule_id": gr.molecule_id.to_numpy(), "fold": gr.fold.to_numpy(), "a": pick("a"), "lambda": pick("lambda"), "q": q, "b": pick("b")})
        path = evaluation_weights_path(a.weights_out, "mrr", ds)
        path.parent.mkdir(parents=True, exist_ok=True)
        w.to_parquet(path, index=False)
    log(f"mrr: all lambda {full['lambda']}, b {full['b']} (mix-weighted MRR@25 {full['mix_weighted_mrr25']}); folds "
        f"{[(f['lambda'], f['b']) for f in per_fold.values()]}")
    record["git_commit"] = git_commit()
    record["date"] = datetime.date.today().isoformat()
    record["seconds"] = round(time.time() - t0, 1)
    record["weights_out"] = str(a.weights_out)
    (RESULTS / "fit_tier1_evaluation.json").write_text(json.dumps(record, indent=1) + "\n")
    if a.ship:
        shipped_ranker = resolve(BASE)
        if shipped_ranker["ranker_sha256"] != c.ranker_sha256:
            raise ValueError("the caches were computed with another checkpoint than the shipped ranker set names")
        v = record["variants"][a.ship]
        full = v["all"]
        ranker_set = {"a": full["a"], "lambda": full["lambda"], "b": full["b"], "q": q, "adduct_weights": "legacy", "adduct_weights_table": None,
                      "ranker_sha256": c.ranker_sha256, **({"ranker_file": shipped_ranker["ranker_file"]} if shipped_ranker.get("ranker_file") else {}),
                      "pooling": WEIGHTED_MEAN}
        prov = {"fitted_by": f"pipeline/isomer_rank/fit.py --fit ranker --population evaluation --ship {a.ship}", "record": "pipeline/results/isomer_rank/fit_tier1_evaluation.json",
                "date": record["date"], "git_commit": record["git_commit"], "sets": [f"evaluation:{ds}" for ds in DEV_DATASETS], "variant": a.ship,
                "molecules": full["molecules"], "by_dataset": full.get("by_dataset"), "weighted_to": MIX, "l2": L2,
                "adduct_weights": "the archive's (contrastive.ADDUCT_WEIGHTS)", "checkpoint": f"build/isomer_rank/ranker/{shipped_ranker.get('ranker_file') or FINAL30}",
                "mean_log_probability_of_the_answer": full.get("mean_log_probability_of_the_answer"),
                "mix_weighted_mrr25": full.get("mix_weighted_mrr25"), "spread_between_folds": v["spread_between_folds"]}
        write_weights_py({BASE: {**ranker_set, "provenance": prov}}, default=a.default)
    log(f"wrote {RESULTS / 'fit_tier1_evaluation.json'}" + (f" and weights.py's ranker set ({a.ship})" if a.ship else ""))


def table_rows(c: EvaluationCandidates, ds: str, t: pd.DataFrame) -> np.ndarray:
    """The candidate row (over all the datasets, as c's arrays count them) of each (molecule_id, key) of a table of
    dataset `ds`; a repeated key takes the first row, as the stage. Refuses a table row that names no candidate."""
    import pyarrow as pa
    import pyarrow.compute as pc
    src = c.sources[ds]
    cand = pq.read_table(Path(src["candidates"]) / "candidates.parquet", columns=["molecule_id", "key"])
    hit = np.flatnonzero(pc.is_in(cand.column("key"), value_set=pa.array(t.key.unique(), pa.string())).to_numpy(zero_copy_only=False))
    rows = pd.DataFrame({"row": hit, "molecule_id": cand.column("molecule_id").take(pa.array(hit)).to_pylist(),
                         "key": cand.column("key").take(pa.array(hit)).to_pylist()}).drop_duplicates(["molecule_id", "key"])
    j = t[["molecule_id", "key"]].merge(rows, on=["molecule_id", "key"], how="left")
    if j.row.isna().any():
        raise ValueError(f"{ds}: {int(j.row.isna().sum())} table rows name no candidate")
    return j.row.to_numpy(np.int64) + src["row_offset"]


# ------------------------------------------------------------------- the evidence weights (the fragment sets)

FITS = ("formula-only", "ranker", "fragments")  # --fit: the stages of the fit, by what each fits
EVIDENCE_TERMS = {"f": "frag", "l": "loss", "an": "ana"}  # the weight: its term (fragment_term.py, analogue_term.py)
EVIDENCE_SETS = {"ranker-fragments": ("f", "l"), "ranker-fragments-analogues": ("f", "l", "an")}  # the set: the weights it adds to the ranker's score, fitted together
EVIDENCE_VARIANTS = {"ranker-fragments": "joint_frag", "ranker-fragments-analogues": "joint_ana"}  # the names of their dev readings
EVIDENCE_FIT_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")  # natural products: what the hidden test holds
EVIDENCE_POPULATIONS = {"enveda_and_tims_bench": ("enveda_natural_products", "timsbench_plant_standards"),
                        "public_natural_products": ("public_natural_products",), "gnps_timstof_stress": ("gnps_timstof_stress",)}
RANKER_RUN = "isomer_rank_nolib"  # evaluation_refit.py's name for a variant's stage run with the library off
RANKER_RUN_BEFORE = "isomer_rank_t1_nolib"  # the same run's name in the trees written before 14 November 2026 (the shipped fit's)


def ranker_run(ranked, ds: str) -> Path:
    """<ranked>/<ds>/RANKER_RUN, or in a tree written before 14 November 2026 (the shipped evidence weights' own inputs)
    the run under its old name, RANKER_RUN_BEFORE. Either is read only once its record passes
    fragment_term.check_ranker_run: the ranker's weights alone, the library off, without GLACIER's term."""
    d = Path(ranked) / ds
    return d / RANKER_RUN_BEFORE if not (d / RANKER_RUN).exists() and (d / RANKER_RUN_BEFORE).exists() else d / RANKER_RUN
EVIDENCE_RULE = ("each evidence weight multiplies its term in a softmax over the answer's comparison set, the candidates of the answer's formula and "
                 "class (annotated or PubChem-only) among the molecule's first SCOPE by the ranker; the ranker's score is the offset; the weights of a set "
                 "are fitted together, every set weighing the same; the molecules are the natural-product development datasets' that the ranker "
                 "never saw, whose answer is in the scope with at least one other candidate of its set")
GLACIER_RULE = ("--glacier-runs: the offset is the ranker's score plus c times GLACIER's cosine on the shortlisted rows (c the shipped ranker-glacier set's, "
                "held), read from that set's run with the library off over the same shortlist; the molecules are also those GLACIER never saw (not in "
                "MassSpecGym, any split); only ranker-fragments-analogues' f, l and an are fitted")
GLACIER_SET = "ranker-glacier"  # the shipped set whose c and runs give the offset of a fit around GLACIER's term
GLACIER_RUN = "isomer_rank_ranker_glacier_nolib"  # pipeline_readings.py's run of that set with the library off


def glacier_run(tree, ds: str) -> Path:
    return Path(tree) / ds / VIEW / GLACIER_RUN


def check_glacier_run(rec: dict, where) -> None:
    """Refuse a stage record that is not what a fit around GLACIER's term reads: a run of the shipped ranker-glacier set
    (the formula fit, the ranker's cosine and GLACIER's, the shipped a, lambda, b, c and GLACIER's setting) with the
    library off, keeping at least the shortlist."""
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank.combiner import BASE, resolve
    R, G = resolve(BASE), resolve(GLACIER_SET)
    c = rec["config"]
    w, sim = c.get("weights") or {}, c.get("simulated") or {}
    if FT.run_scorers(rec) != ["formula", "cosine", "glacier"] or rec["input"]["reference"] is not None or c["keep"] < FT.SCOPE:
        raise ValueError(f"{where}: a fit around GLACIER's term reads a run of the set {GLACIER_SET} with the library off that keeps at least {FT.SCOPE} candidates")
    if w.get("per_molecule") or any(abs(float(w[k]) - R[k]) > 1e-9 for k in ("a", "lambda", "b")) or (rec["input"].get("ranker") or {}).get("sha256") != R["ranker_sha256"]:
        raise ValueError(f"{where}: not a run of the shipped {BASE} set's weights")
    if (not isinstance(sim.get("c"), (int, float)) or abs(float(sim["c"]) - G["c"]) > 1e-9 or sim.get("top") != FT.SCOPE
            or any(sim.get(k) != G[k] for k in ("glacier_sha256", "adduct", "energy_ev", "instrument"))):
        raise ValueError(f"{where}: GLACIER's term of this run ({ {k: sim.get(k) for k in ('c', 'top', 'glacier_sha256')} }) is not the shipped {GLACIER_SET} set's")


def with_glacier(r: pd.DataFrame, run: Path, pooling: str | None = None) -> pd.DataFrame:
    """The scope rows `r` (a run of the ranker set: molecule_id, key, score) with GLACIER's term of the run `run` of the
    ranker-glacier set (its `simulated`, c times the cosine, on the shortlisted rows of a molecule with a comparable
    spectrum; 0 for every row of another molecule) as `glacier`, and the score plus it as the offset. Refused when the
    two runs' shortlists differ, or (given the ranker runs' `pooling`) when they pool the ranker's cosine differently."""
    rec = json.loads((run / "record.json").read_text())
    check_glacier_run(rec, run)
    if pooling is not None and recorded_pooling(rec) != pooling:
        raise ValueError(f"{run}: GLACIER's run pools the ranker's cosine as {recorded_pooling(rec)!r}, the ranker's runs as {pooling!r}")
    g = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "key", "simulated"]).to_pandas()
    g = g[g.simulated.notna()]
    has = r.molecule_id.isin(set(g.molecule_id))
    out = r.merge(g, on=["molecule_id", "key"], how="left", validate="one_to_one")
    if out.simulated[has.to_numpy()].isna().any() or int(out.simulated.notna().sum()) != len(g):
        raise ValueError(f"{run}: GLACIER's term does not cover the same shortlist as the ranker's run (another candidate list, or other weights)")
    out["glacier"] = out.simulated.fillna(0.0)
    out["score"] = out.score + out.glacier
    return out.drop(columns="simulated")


def evidence_table(c: EvaluationCandidates, ranked, fragments, analogues, datasets=DEV_DATASETS, centring: str = "probability",
                   glacier=None) -> pd.DataFrame:
    """Each molecule's scope candidates with what the evidence fit reads: the ranker's score and order (<ranked>/
    <dataset>/isomer_rank_nolib, or its old name in an older tree: ranker_run; a stage run of the shipped `ranker` set
    with the library off, without GLACIER's term),
    the terms the stage would compute from that score (fragment_term.table and analogue_term.table of those runs,
    <fragments> and <analogues>/<dataset>.parquet), the candidate's class and whether it is the answer. The tables must
    be centred by `centring` (their column `centring`; a table without it was computed before the centring was named,
    with the probability centring): another is refused. With `glacier` (a tree of pipeline_readings.py) the offset
    `score` also holds GLACIER's term of the shipped ranker-glacier set (with_glacier), and the column `glacier` it."""
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank.combiner import BASE, resolve
    shipped = resolve(BASE)
    frames = []
    for ds in datasets:
        run = ranker_run(ranked, ds)
        rec = json.loads((run / "record.json").read_text())
        FT.check_ranker_run(rec, run, FT.SCOPE)  # the ranker's weights alone, the library off, without GLACIER's term
        if recorded_pooling(rec) != runs_pooling(ranked, datasets):
            raise ValueError(f"{run}: the runs read pool the ranker's cosine in different ways")
        w = rec["config"]["weights"]
        if w["per_molecule"] or rec["input"]["ranker"]["sha256"] != shipped["ranker_sha256"] or any(abs(w[k] - shipped[k]) > 1e-9 for k in ("a", "lambda", "b")):
            raise ValueError(f"{run}: not a run of the shipped ranker set with the library off")
        r = pq.read_table(run / "ranked.parquet", columns=["molecule_id", "rank", "key", "formula_key", "score"], filters=[("rank", "<=", FT.SCOPE)]).to_pandas()
        if glacier is not None:
            r = with_glacier(r, glacier_run(glacier, ds), recorded_pooling(rec))
        for path, columns in ((Path(fragments) / f"{ds}.parquet", ["frag", "loss"]), (Path(analogues) / f"{ds}.parquet", ["ana"])):
            t = pd.read_parquet(path)
            had = sorted(set(t.centring.astype(str))) if "centring" in t.columns else [BEFORE]
            if had != [centring]:
                raise ValueError(f"{path} holds terms of the {', '.join(had)} centring; this fit is of the {centring} centring (--centring)")
            r = r.merge(t[["molecule_id", "key", *columns]], on=["molecule_id", "key"], how="left", validate="one_to_one")
            if len(t) != len(r) or r[columns].isna().any().any():
                raise ValueError(f"{path} is not the table of {run}'s scope candidates")
        rows = table_rows(c, ds, r)
        a = c.answers[c.answers.dataset == ds]
        frames.append(r.assign(dataset=ds, annotated=c.annotated[rows], is_answer=np.isin(rows, a.row[a.row >= 0].to_numpy())))
    return pd.concat(frames, ignore_index=True)


def runs_pooling(ranked, datasets) -> str:
    """The pooling of the ranker's cosine in the runs the evidence fit reads (the first dataset's; evidence_table
    refuses runs that differ)."""
    run = ranker_run(ranked, list(datasets)[0])
    return recorded_pooling(json.loads((run / "record.json").read_text()))


def evidence_record_name(centring: str, glacier=None) -> str:
    """The default record of --fit fragments: fit_evidence_evaluation.json is the shipped fragment sets' (the probability
    centring, the record weights.py's provenance names), so a fit under another centring, or around GLACIER's term,
    writes its own and never replaces it."""
    if glacier is not None:
        return "fit_evidence_with_glacier.json"
    return "fit_evidence_evaluation.json" if centring == BEFORE else f"fit_evidence_{centring}_centring.json"


def comparison_sets(d: pd.DataFrame) -> pd.DataFrame:
    """The rows of each molecule's comparison set, set after set: the scope candidates of the answer's formula and class.
    Inside a set the class term and the formula term of the score are constants, so a softmax over it holds neither:
    what is fitted there is how far each evidence term separates an answer from the isomers it must beat, and nothing
    about which molecules the set of molecules holds. A molecule whose answer is not in the scope, or is alone in its
    set, has none. (The scope is chosen by the candidates' scores, not by which is the answer, so the likelihood given
    that the answer is in it is still the model's.)"""
    on = ["dataset", "molecule_id", "formula_key", "annotated"]
    a = d.loc[d.is_answer, on]
    if a.duplicated(["dataset", "molecule_id"]).any():
        raise ValueError("a molecule with two answer rows")
    s = d.merge(a, on=on, how="inner")
    s = s[s.groupby(["dataset", "molecule_id"]).key.transform("size") >= 2]
    return s.sort_values(["dataset", "molecule_id", "rank"], kind="stable").reset_index(drop=True)


def set_arrays(s: pd.DataFrame, names) -> tuple:
    """(X, offset, the answer's row per set, each set's first row, each set's length) of comparison sets."""
    code = pd.factorize(s.dataset + "|" + s.molecule_id)[0]
    seg = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    ans = np.flatnonzero(s.is_answer.to_numpy())
    if len(ans) != len(seg):
        raise ValueError("a comparison set without exactly one answer row")
    return s[[EVIDENCE_TERMS[n] for n in names]].to_numpy(np.float64), s.score.to_numpy(np.float64), ans, seg, np.diff(np.r_[seg, len(code)])


def read_evidence(s: pd.DataFrame, weights: dict) -> dict:
    """The answer's mean reciprocal rank within its comparison set, and the share placed first, under the ranker's score
    plus the weighted terms (`weights` by name; none: the ranker's score alone). A tie counts against the answer."""
    X, off, ans, seg, lens = set_arrays(s, list(weights))
    z = off + X @ np.array(list(weights.values()), np.float64)
    place = np.add.reduceat((z >= np.repeat(z[ans], lens)).astype(np.int64), seg)
    return {"sets": int(len(seg)), "mrr": round(float((1 / place).mean()), 4), "first": round(float((place == 1).mean()), 4)}


def fit_evidence(s: pd.DataFrame, names, non_negative: bool = False) -> dict:
    """The evidence weights `names` (EVIDENCE_TERMS) fitted together on comparison sets `s`: the weights maximising the
    mean log-probability of the answer within its set under a softmax of the ranker's score plus the weighted terms.
    With `non_negative=True`, constrains every evidence weight (f, l, an) to `[0.0, None]`."""
    X, off, ans, seg, lens = set_arrays(s, names)
    bounds = [(0.0, None)] * len(names) if non_negative else None
    r = Candidates.maximise(X, off, ans, seg, lens, np.full(len(seg), 1.0 / len(seg)), bounds=bounds)
    w = {n: round(float(x), 4) for n, x in zip(names, r.x)}
    return {**w, "sets": int(len(seg)), "candidates": int(len(s)), "by_dataset": {d: int(n) for d, n in s[s.is_answer].dataset.value_counts().sort_index().items()},
            "mean_log_probability_of_the_answer_within_its_set": round(-float(r.fun), 4), "within_set": read_evidence(s, w),
            "within_set_ranker_alone": read_evidence(s, {}), "converged": bool(r.success), "iterations": int(r.nit)}


def main_evaluation_evidence(a) -> None:
    """The evidence weights of the fragment sets (--fit fragments): f and l of the fragment terms (ranker-fragments),
    and with them an of the analogue term (ranker-fragments-analogues), on the shipped `ranker` set.

    One fit per set, its weights together (EVIDENCE_RULE): no weight is fitted on a score that holds another evidence
    weight, so a term is added or taken away by fitting again, in seconds, with nothing else to redo. The fit is made
    inside comparison sets (comparison_sets), where the class and formula terms cancel: those say which molecules a
    set of molecules holds, and no development dataset teaches that about the hidden test.

    The molecules are the natural-product development datasets' (EVIDENCE_FIT_DATASETS; folds 0 to 4, the ranker never
    saw them, so the ranker's cosine is not inflated). GNPS timsTOF stress is read and not fitted on: its synthetic
    libraries hold close relatives of their own molecules, and its evidence weights are not the natural products'
    (pipeline/results/isomer_rank/evidence_weights_probe.md: the analogue weight 5.6 there against 2.4 and 1.1; the
    ranker weights chosen mostly on it cost 0.020 on the public board). Each population's own fit is recorded beside
    the shipped one, with what its sets read under both.

    Reads the runs of the `ranker` set on the development datasets with the library off (--ranked) and their term
    tables (--fragments, --analogues; evaluation_refit.py writes all three for its variant `shipped`), the tables
    centred by --centring. Writes the record (--record, default evidence_record_name: fit_evidence_evaluation.json for
    the probability centring), per set the per-molecule
    weights of its dev readings (--weights-out/<joint_frag or joint_ana>/<dataset>.parquet: the ranker's shipped a,
    lambda and b, the evidence weights fitted without the molecule's fold, and the centring; the external-check fold
    takes the fit on every fold), and weights.py's two fragment sets unless --no-weights-py. --datasets names the
    datasets read (default all six; the external check's are read only for their molecules' weights, and never
    fitted): with the four development datasets only, no file of the external check is opened. With --glacier-runs
    the default is the four development datasets, and the external check's are refused."""
    from pipeline.isomer_rank import analogue_term as AT
    from pipeline.isomer_rank import fragment_term as FT
    from pipeline.isomer_rank.combiner import BASE, FITTED_ON, resolve
    t0 = time.time()
    log = lambda m: print(f"{m} ({time.time() - t0:.0f} s)", flush=True)  # noqa: E731
    centring = getattr(a, "centring", None) or BEFORE
    glacier = getattr(a, "glacier_runs", None)
    datasets = tuple(getattr(a, "datasets", None) or (DEV_DATASETS if glacier is not None else DEV_DATASETS + EXTERNAL_DATASETS))
    if not set(DEV_DATASETS) <= set(datasets):
        raise SystemExit(f"--fit fragments reads every development dataset ({', '.join(DEV_DATASETS)})")
    if glacier is not None and set(datasets) & set(EXTERNAL_DATASETS):
        raise SystemExit("--fit fragments --glacier-runs reads the development datasets only: the external check's weights of a fit around GLACIER's "
                         "term are written without opening its answers (pipeline/results/isomer_rank/scripts/combined_set.py weights)")
    evidence_sets = {k: v for k, v in EVIDENCE_SETS.items() if glacier is None or k == "ranker-fragments-analogues"}
    c = EvaluationCandidates(a.runs, a.caches, a.evaluation, datasets=datasets, log=log)
    R = resolve(BASE)
    if R["ranker_sha256"] != c.ranker_sha256:
        raise ValueError("the caches were computed with another checkpoint than the shipped ranker set names")
    ans = c.answers
    d = evidence_table(c, a.ranked, a.fragments, a.analogues, centring=centring, glacier=glacier).merge(
        ans[["dataset", "molecule_id", "fold", "trained_on", "glacier_seen"]], on=["dataset", "molecule_id"])
    s = comparison_sets(d[(d.fold >= 0) & ~d.trained_on & (~d.glacier_seen if glacier is not None else True)])
    fitted = s.dataset.isin(EVIDENCE_FIT_DATASETS)
    folds = sorted(int(f) for f in ans.fold[(ans.fold >= 0) & ans.dataset.isin(DEV_DATASETS)].unique())
    log(f"{s[s.is_answer].shape[0]:,} comparison sets, {int(s[s.is_answer & fitted].shape[0]):,} of them fitted on")
    pooling = runs_pooling(a.ranked, [ds for ds in DEV_DATASETS])
    fitted_on = {**{k: R[k] for k in FITTED_ON if k != "pooling"}, "pooling": pooling}
    if not a.no_weights_py and pooling != R["pooling"]:
        raise SystemExit(f"the runs read pool the ranker's cosine as {pooling!r}, the shipped ranker set as {R['pooling']!r}: a fit on them writes no "
                         "weights.py (--no-weights-py; the per-molecule weights carry the pooling)")
    record = {"what": "the evidence weights of the fragment sets on the evaluation datasets, each set's fitted together (pipeline/isomer_rank/fit.py --fit fragments)",
              "rule": EVIDENCE_RULE, "offset": "the ranker's score on the shipped ranker set", "ranker": fitted_on,
              "terms": {"f": "fragment_term frag", "l": "fragment_term loss", "an": "analogue_term ana"}, "scope": FT.SCOPE,
              "eps": {"frag": FT.EPS, "ana": AT.EPS}, "analogue_power": AT.POWER, "l2": L2, "fit_datasets": list(EVIDENCE_FIT_DATASETS),
              "read_and_not_fitted_on": [ds for ds in DEV_DATASETS if ds not in EVIDENCE_FIT_DATASETS], "folds": folds,
              "ranked": str(a.ranked), "fragments": str(a.fragments), "analogues": str(a.analogues), "ranker_sha256": c.ranker_sha256,
              "centring": centring, "centring_rule": CENTRINGS[centring], "datasets_read": list(datasets), "sets": {}, "pooling": pooling}
    if glacier is not None:
        G = resolve(GLACIER_SET)
        record.update({"what": "f, l and an of ranker-fragments-analogues fitted around GLACIER's term (pipeline/isomer_rank/fit.py --fit fragments --glacier-runs)",
                       "offset": f"the ranker's score on the shipped ranker set plus c times GLACIER's cosine, c = {G['c']} (the shipped {GLACIER_SET} set's, held)",
                       "glacier": {"rule": GLACIER_RULE, "runs": str(glacier), "run": GLACIER_RUN, "c": G["c"], "glacier_sha256": G["glacier_sha256"]},
                       "molecules": "the natural-product development datasets' molecules of folds 0 to 4 that neither the ranker nor GLACIER saw, whose answer "
                                    "is in the shortlist with at least one other candidate of its formula and class"})
    blocks = {}
    non_negative = bool(getattr(a, "non_negative_evidence", False))
    if non_negative:
        record["non_negative_evidence"] = True
    for set_name, names in evidence_sets.items():
        full = fit_evidence(s[fitted], names, non_negative=non_negative)
        per_fold = {k: fit_evidence(s[fitted & (s.fold != k)], names, non_negative=non_negative) for k in folds}
        shipped = {n: full[n] for n in names}
        by_population = {}
        for name, dss in EVIDENCE_POPULATIONS.items():
            sp = s[s.dataset.isin(dss)]
            own = fit_evidence(sp, names, non_negative=non_negative)
            by_population[name] = {"sets": own["sets"], "fitted_on": bool(set(dss) <= set(EVIDENCE_FIT_DATASETS)), "own_weights": {n: own[n] for n in names},
                                   "within_set": {"ranker_alone": read_evidence(sp, {}), "shipped_weights": read_evidence(sp, shipped), "own_weights": own["within_set"]}}
        variant = EVIDENCE_VARIANTS[set_name]
        for ds, g in ans.groupby("dataset", sort=False):
            out = pd.DataFrame({"molecule_id": g.molecule_id.to_numpy(), "fold": g.fold.to_numpy(), "a": R["a"], "lambda": R["lambda"], "q": R["q"],
                                "b": R["b"], **({"c": G["c"]} if glacier is not None else {}),
                                **{n: [per_fold[k][n] if k in per_fold else full[n] for k in g.fold] for n in names}, "centring": centring,
                                "pooling": pooling})
            path = evaluation_weights_path(a.weights_out, variant, ds)
            path.parent.mkdir(parents=True, exist_ok=True)
            out.to_parquet(path, index=False)
        spread_ = {n: {"min": round(min(f[n] for f in per_fold.values()), 4), "max": round(max(f[n] for f in per_fold.values()), 4)} for n in names}
        record["sets"][set_name] = {"weights": list(names), "variant": variant, "all": full, "folds_fit": {str(k): f for k, f in per_fold.items()},
                                    "spread_between_folds": spread_, "by_population": by_population,
                                    "weights_out": str(evaluation_weights_path(a.weights_out, variant, "<dataset>"))}
        blocks[set_name] = (shipped, full, spread_)
        log(f"{set_name}: {shipped} on {full['sets']:,} sets; folds {[[f[n] for n in names] for f in per_fold.values()]}; "
            + "; ".join(f"{k} own {v['own_weights']}" for k, v in by_population.items()))
    record["git_commit"] = git_commit()
    record["date"] = datetime.date.today().isoformat()
    record["seconds"] = round(time.time() - t0, 1)
    record_path = Path(getattr(a, "record", None) or RESULTS / evidence_record_name(centring, glacier))
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    if not a.no_weights_py:
        shown = record_path.resolve().relative_to(ROOT) if record_path.resolve().is_relative_to(ROOT) else record_path

        def provenance(set_name):
            _, full, spread_ = blocks[set_name]
            return {"fitted_by": f"pipeline/isomer_rank/fit.py --fit fragments --centring {centring}", "record": str(shown),
                    "date": record["date"], "git_commit": record["git_commit"], "sets": [f"evaluation:{ds}" for ds in EVIDENCE_FIT_DATASETS],
                    "fitted_inside": "the answer's formula and class among the ranker's first candidates, the set's weights together",
                    "comparison_sets": full["sets"], "by_dataset": full["by_dataset"], "l2": L2,
                    "mean_log_probability_of_the_answer_within_its_set": full["mean_log_probability_of_the_answer_within_its_set"], "spread_between_folds": spread_}
        frag, ana = "ranker-fragments", "ranker-fragments-analogues"
        write_weights_py({frag: {"extends": BASE, **blocks[frag][0], "eps": FT.EPS, "shortlist": FT.SCOPE, "centring": centring, "fitted_on": fitted_on,
                                 "provenance": provenance(frag)},
                          ana: {"extends": BASE, **blocks[ana][0], "eps": FT.EPS, "analogue_eps": AT.EPS, "power": AT.POWER, "shortlist": FT.SCOPE,
                                "centring": centring, "fitted_on": fitted_on, "provenance": provenance(ana)}}, default=a.default)
    log(f"wrote {record_path}" + ("" if a.no_weights_py else " and weights.py's two fragment sets"))


# ------------------------------------- the set with GLACIER's term and the fragment terms (section 7a's "refit")

GLACIER_FRAGMENTS_SET = "ranker-glacier-fragments-analogues"  # section 7a's "refit" as a named set (the user's decision of 15 November 2026)
GLACIER_FRAGMENTS_RECORD = RESULTS / "fit_evidence_with_glacier.json"  # its fit's record (--fit fragments --glacier-runs), the one it is written from
GLACIER_CONSTANTS = ("shortlist", "adduct", "energy_ev", "instrument", "glacier_sha256")  # ranker-glacier's constants, held as that set holds them
ANALOGUE_SET = "ranker-fragments-analogues"  # the set whose f, l and an the refit fits again, and whose term constants it holds
TERM_CONSTANTS = ("eps", "analogue_eps", "power")  # the fragment, loss and analogue terms' constants, as ANALOGUE_SET holds them


def refit_pins(results=None) -> dict:
    """Section 7a, point 3's pins for "refit", from the two dated verdicts: the centring step 4's criterion keeps for new
    fits (equal_centring.json) and the pooling of the ranker's cosine (capped only if pooling_cap.json's criterion kept
    the cap); c the shipped ranker-glacier set's. combined_set.py reads the same pins (its `pins`)."""
    from pipeline.isomer_rank.combiner import resolve
    results = Path(results or RESULTS)
    try:
        centring = json.loads((results / "equal_centring.json").read_text())["verdict"]["kept"]
        cap = json.loads((results / "pooling_cap.json").read_text())["verdict"]["cap_kept"]
    except (OSError, KeyError) as e:
        raise SystemExit(f"the rule's pins are read from equal_centring.json and pooling_cap.json in {results}: {e}")
    return {"centring": centring, "pooling": "capped" if cap else "weighted-mean", "c": resolve(GLACIER_SET)["c"]}


def check_refit_record(rec: dict, where) -> None:
    """Refuse a fit record that is not section 7a's refit: a fit around GLACIER's term (--fit fragments --glacier-runs)
    of ANALOGUE_SET's f, l and an alone, with point 3's pins (refit_pins: the centring, the pooling, c). combined_set.py
    `weights` and the writer of GLACIER_FRAGMENTS_SET both refuse by it."""
    if "glacier" not in rec:
        raise SystemExit(f"{where} is not a fit around GLACIER's term (fit.py --fit fragments --glacier-runs)")
    want = refit_pins()
    got = {"centring": rec.get("centring"), "pooling": rec.get("pooling") or WEIGHTED_MEAN, "c": rec["glacier"].get("c")}
    if got != want or set(rec.get("sets") or {}) != {ANALOGUE_SET}:
        raise SystemExit(f"{where} is not point 3's refit: {got} (sets {sorted(rec.get('sets') or {})}), the rule pins {want}")


def glacier_fragments_block(rec: dict, where) -> dict:
    """weights.py's block of GLACIER_FRAGMENTS_SET from the refit's record (refused by check_refit_record): it extends
    `ranker`; c and GLACIER's constants exactly as ranker-glacier holds them; f, l and an as fitted on every development
    fold (the record's "all"); the constants of the fragment, loss and analogue terms as ranker-fragments-analogues
    holds them; the record's centring; the weights of `ranker` it was fitted on; and the provenance. Refused too when
    the record's GLACIER checkpoint, ranker weights, datasets fitted on, shortlist or term constants are not those of
    the shipped sets, or when ranker-glacier and ranker-fragments-analogues name different shortlists."""
    from pipeline.isomer_rank import weights as W
    from pipeline.isomer_rank.combiner import BASE, FITTED_ON, resolve
    check_refit_record(rec, where)
    R, G, A = resolve(BASE), W.COMBINER[GLACIER_SET], W.COMBINER[ANALOGUE_SET]
    fitted_on = {k: R[k] for k in FITTED_ON}
    wrong = [what for what, bad in (
        ("GLACIER's checkpoint", rec["glacier"].get("glacier_sha256") != G["glacier_sha256"]),
        ("the ranker set's weights it was fitted on", {k: (rec.get("ranker") or {}).get(k) for k in FITTED_ON} != fitted_on),
        ("the datasets fitted on", list(rec.get("fit_datasets") or []) != list(EVIDENCE_FIT_DATASETS)),
        ("the shortlist", not rec.get("scope") == G["shortlist"] == A["shortlist"]),
        ("the term constants", rec.get("eps") != {"frag": A["eps"], "ana": A["analogue_eps"]} or rec.get("analogue_power") != A["power"])) if bad]
    if wrong:
        raise SystemExit(f"{where}: not the shipped sets' {', '.join(wrong)}: {GLACIER_FRAGMENTS_SET} is not written from it")
    fit = rec["sets"][ANALOGUE_SET]
    full = fit["all"]
    return {"extends": BASE, "c": G["c"], "f": full["f"], "l": full["l"], "an": full["an"], **{k: G[k] for k in GLACIER_CONSTANTS},
            **{k: A[k] for k in TERM_CONSTANTS}, "centring": rec["centring"], "fitted_on": fitted_on,
            "provenance": {"fitted_by": "pipeline/isomer_rank/fit.py --fit fragments --glacier-runs (f, l and an around GLACIER's term; c and GLACIER's "
                                        "setting are ranker-glacier's, held)",
                           "written_by": "pipeline/isomer_rank/fit.py --refit-set (from the record: nothing fitted, no number typed)",
                           "record": str(where), "date": rec["date"], "git_commit": rec["git_commit"],
                           "rule": "pipeline/docs/ranking-stage-decoupled.md, section 7a: the candidate \"refit\"",
                           "decision": "submitted to the public board beside the candidate \"reuse\" (ranker-glacier+ranker-fragments-analogues) so that the "
                                       "board compares them: the user's decision of 15 November 2026 (section 7a, the note of that day); public score 0.409 "
                                       "(\"reuse\" 0.408, ranker-glacier 0.392). The default set (DEFAULT) from the user's decisions of 16 to 17 November "
                                       "2026, in place of ranker-glacier (fit.py --refit-set --default), until the user's decision of 18 November 2026, "
                                       "which made ranker-mean-of-three-glacier-fragments-substructure-npshare-before-obtainable the default (public score 0.420)",
                           "sets": [f"evaluation:{ds}" for ds in EVIDENCE_FIT_DATASETS], "molecules": rec.get("molecules"),
                           "fitted_inside": "the answer's formula and class among the ranker's first candidates, the offset the ranker's score plus c times "
                                            "GLACIER's cosine, f, l and an together",
                           "comparison_sets": full["sets"], "by_dataset": full["by_dataset"], "l2": rec["l2"],
                           "mean_log_probability_of_the_answer_within_its_set": full["mean_log_probability_of_the_answer_within_its_set"],
                           "spread_between_folds": fit["spread_between_folds"], "c_record": G["provenance"]["record"]}}


def write_glacier_fragments_set(record=GLACIER_FRAGMENTS_RECORD, default: str | None = None) -> None:
    """--refit-set: weights.py with GLACIER_FRAGMENTS_SET written from the refit's record (glacier_fragments_block),
    every other set kept as it is, and DEFAULT set to `default` (None: kept; `--refit-set --default NAME`). A later fit
    keeps the set as write_weights_py keeps ranker-glacier: as written, while the `ranker` set it was fitted on stays;
    dropped with it otherwise."""
    path = Path(record)
    shown = path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path
    write_weights_py({GLACIER_FRAGMENTS_SET: glacier_fragments_block(json.loads(path.read_text()), shown)}, default=default)
    print(f"wrote weights.py's {GLACIER_FRAGMENTS_SET} set from {shown}" + ("" if default is None else f"; the default set is {default}"))


def check_default(a) -> None:
    """Stop before fitting when the fit writes the `ranker` set into weights.py, no --default is given and the default set
    extends `ranker`: write_weights_py drops that set once the ranker's weights move, and would then refuse the file at
    the end of the fit, after its records were written. Stop too when --fit fragments would write weights.py's fragment
    sets under another centring than the probability centring they were scored on the public board with: such a fit
    is a dev reading (--no-weights-py)."""
    from pipeline.isomer_rank import weights as W
    if getattr(a, "glacier_runs", None) is not None and a.fit != "fragments":
        raise SystemExit("--glacier-runs is an option of --fit fragments")
    if a.fit == "fragments" and getattr(a, "glacier_runs", None) is not None and not a.no_weights_py:
        raise SystemExit("--fit fragments --glacier-runs fits f, l and an around GLACIER's term and writes no weights.py: pass --no-weights-py (the "
                         f"per-molecule weights carry c, f, l, an and the centring). The shipped set {GLACIER_FRAGMENTS_SET} is written from the "
                         "fit's record afterwards, by --refit-set")
    if a.fit == "fragments" and (getattr(a, "centring", None) or BEFORE) != BEFORE and not a.no_weights_py:
        raise SystemExit(f"--fit fragments --centring {a.centring} would write weights.py's fragment sets, scored on the public board with the "
                         f"{BEFORE} centring, under the {a.centring} centring: pass --no-weights-py (the per-molecule weights carry the centring)")
    writes_ranker = a.fit == "ranker" and not a.no_weights_py and (a.population == "legacy" or a.ship is not None)
    if writes_ranker and a.default is None and W.COMBINER.get(W.DEFAULT, {}).get("extends") == SET_BASE:
        raise SystemExit(f"--fit ranker writes the `{SET_BASE}` set, and the default set {W.DEFAULT!r} extends it: a new `{SET_BASE}` set drops it. "
                         f"Name the default the new weights.py holds (--default {SET_BASE} or --default formula-only; --default {W.DEFAULT} only "
                         "when the fit gives the shipped weights again), or pass --no-weights-py")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--fit", default=None, choices=FITS, help="formula-only: a and lambda; ranker: a, lambda and b (the cosine caches); fragments: the "
                    "evidence weights of ranker-fragments and ranker-fragments-analogues on the shipped ranker set (the evaluation datasets); "
                    "required unless --refit-set")
    ap.add_argument("--refit-set", nargs="?", const=str(GLACIER_FRAGMENTS_RECORD), default=None, metavar="RECORD",
                    help=f"in place of --fit: write weights.py's {GLACIER_FRAGMENTS_SET} set from the record of --fit fragments --glacier-runs "
                         "(default the committed one); nothing is fitted, every other set and the default are kept")
    ap.add_argument("--ranked", default=str(DEV_SHARED / "evaluation" / "refit" / "shipped"),
                    help=f"--fit fragments: the runs of the ranker set with the library off, <dir>/<dataset>/{RANKER_RUN}")
    ap.add_argument("--default", default=None, help="set weights.DEFAULT, the set the stage runs by default (default: keep it)")
    ap.add_argument("--no-weights", "--no-weights-py", dest="no_weights_py", action="store_true",
                    help="do not rewrite the shipped sets of weights (pipeline/isomer_rank/weight_sets/; the fit is recorded all the same)")
    ap.add_argument("--cache-name", default=None, help="--fit ranker: read cosine_cache.cache_dir(dev set, NAME), another checkpoint's caches; the outputs carry NAME")
    ap.add_argument("--population", choices=("legacy", "evaluation"), default="legacy",
                    help="legacy: the legacy dev sets; evaluation: the ranker set on the evaluation datasets (main_evaluation); --fit fragments reads the evaluation datasets")
    ap.add_argument("--runs", default=str(INPUTS / "evaluation_runs"), help="evaluation: pipeline_readings.py's output tree, the candidates read (default %(default)s: main's readings, in the shared inputs)")
    ap.add_argument("--caches", default=str(DEV_SHARED / "evaluation" / "cosines"), help="evaluation: the cosine caches of those candidates, one directory per dataset (default %(default)s, the shared inputs')")
    ap.add_argument("--evaluation", default=None, help="evaluation: the evaluation build's root (default: the shared inputs' evaluation/, pipeline/paths.py)")
    ap.add_argument("--weights-out", default=str(DEV / "evaluation" / "weights"), help="evaluation: where each variant's per-molecule weights go")
    ap.add_argument("--ship", choices=tuple(EVALUATION_VARIANTS) + ("mrr",), default=None, help="evaluation: write weights.py's ranker set from this variant")
    ap.add_argument("--fragments", default=str(DEV_SHARED / "evaluation" / "fragments" / "shipped"), help="--fit fragments: the fragment tables of those runs, <dir>/<dataset>.parquet (default: the shared inputs')")
    ap.add_argument("--analogues", default=str(DEV_SHARED / "evaluation" / "analogues" / "shipped"), help="--fit fragments: the analogue tables of those runs, <dir>/<dataset>.parquet (default: the shared inputs')")
    ap.add_argument("--centring", default=BEFORE, choices=tuple(CENTRINGS),
                    help=f"--fit fragments: the centring of the terms (the tables' own; default {BEFORE}, the shipped sets'); a fit under another writes no weights.py")
    ap.add_argument("--record", default=None, help="--fit fragments: the record written (default under pipeline/results/isomer_rank/: fit_evidence_evaluation.json for the "
                    "probability centring, fit_evidence_<centring>_centring.json for another, fit_evidence_with_glacier.json with --glacier-runs)")
    ap.add_argument("--glacier-runs", default=None, help="--fit fragments, explicitly: fit around GLACIER's term, read from the runs of the shipped "
                    f"ranker-glacier set with the library off in this tree of pipeline_readings.py (<tree>/<dataset>/{VIEW}/{GLACIER_RUN}); writes no weights.py")
    ap.add_argument("--datasets", nargs="+", default=None, choices=DEV_DATASETS + EXTERNAL_DATASETS,
                    help="--fit fragments: the datasets read (default all six; the external check's only for their molecules' weights, never fitted; "
                         "with --glacier-runs the four development datasets, the external check's refused)")
    ap.add_argument("--non-negative-evidence", action="store_true",
                    help="--fit fragments: bound evidence weights (f, l, an) >= 0 during L-BFGS-B optimization (off by default for legacy parity)")
    a = ap.parse_args()
    if a.refit_set is not None:
        if a.fit is not None:
            ap.error("--refit-set writes a set from a fit's record and fits nothing: it takes no --fit")
        write_glacier_fragments_set(a.refit_set, a.default)
        return
    if a.fit is None:
        ap.error("the following arguments are required: --fit (or --refit-set)")
    check_default(a)
    if a.fit == "fragments":
        main_evaluation_evidence(a)
        return
    if a.fit == "ranker":
        (main_evaluation if a.population == "evaluation" else main_ranker)(a)
        return
    if a.population != "legacy":
        raise SystemExit("--fit formula-only reads the legacy dev sets only")
    t0 = time.time()
    mix = json.loads((RESULTS / "documentation_mix.json").read_text())["populations"][MIX]["share_by_pmid_stratum"]
    c = Candidates()
    fold = folds_of(c, a.folds)
    fit_mols = fold.index[fold >= 0].to_numpy()
    record = {"what": "a and lambda of the formula-only score by conditional logistic regression (pipeline/isomer_rank/fit.py)",
              "offset": "score.class_term at q (not fitted)", "features": ["formula_llr", "pop"], "l2": L2, "weighted_to": {MIX: mix},
              "fit_sets": list(FIT_SETS), "excluded": ["tier1_test_like", "tier1_gnps_in_no_database", "molecules whose answer is not among their candidates"],
              "held_out_excluded": True, "folds": a.folds, "fold_assignment": "numpy default_rng(0) permutation of the fit sets' (tier, molecule_id), position mod folds",
              "candidates": {f"tier{t}": {"path": str(candidates_dir(t)), "git_commit": json.loads((candidates_dir(t) / "record.json").read_text()).get("git_commit")} for t in (1, 2)},
              "by_q": {}}
    for name, q in Q_RUNS.items():
        full = c.fit(fit_mols, q, mix)
        per_fold = [c.fit(fold.index[(fold >= 0) & (fold != k)].to_numpy(), q, mix) for k in range(a.folds)]
        record["by_q"][q_tag(q)] = {"q": q, "all": full, "folds": per_fold, "spread_between_folds": spread(per_fold)}
        print(f"q {q:.3f}: all a {full['a']}, lambda {full['lambda']}; folds a {[f['a'] for f in per_fold]}, lambda {[f['lambda'] for f in per_fold]} "
              f"({time.time() - t0:.0f} s)", flush=True)
        for tier in (1, 2):
            ans = c.answers[c.answers.tier == tier]
            f = fold.reindex(ans.code.to_numpy()).to_numpy()
            w = pd.DataFrame({"molecule_id": ans.molecule_id.to_numpy(), "fold": f,
                              "a": [per_fold[k]["a"] if k >= 0 else full["a"] for k in f], "lambda": [per_fold[k]["lambda"] if k >= 0 else full["lambda"] for k in f], "q": q})
            out = dev_dir(tier)
            out.mkdir(parents=True, exist_ok=True)
            w.to_parquet(out / f"weights_{q_tag(q)}.parquet", index=False)
    shipped = record["by_q"][q_tag(score.Q)]["all"]
    record["shipped"] = shipped
    record["git_commit"] = git_commit()
    record["date"] = datetime.date.today().isoformat()
    record["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "fit.json").write_text(json.dumps(record, indent=1) + "\n")
    if not a.no_weights_py:
        write_weights_py({"formula-only": {"a": shipped["a"], "lambda": shipped["lambda"], "q": shipped["q"], "provenance": {
            "fitted_by": "pipeline/isomer_rank/fit.py --fit formula-only", "record": "pipeline/results/isomer_rank/fit.json", "date": record["date"],
            "git_commit": record["git_commit"], "sets": list(FIT_SETS), "molecules": shipped["molecules"], "by_tier": shipped["by_tier"],
            "candidates": record["candidates"], "weighted_to": MIX, "l2": L2, "mean_log_probability_of_the_answer": shipped["mean_log_probability_of_the_answer"],
            "spread_between_folds": record["by_q"][q_tag(score.Q)]["spread_between_folds"]}}}, default=a.default)
    print(f"shipped: a {shipped['a']}, lambda {shipped['lambda']} on {shipped['molecules']:,} molecules; {record['seconds']} s")


if __name__ == "__main__":
    main()
