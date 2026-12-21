"""Tier 1 against tier 0 on the dev sets: the readings of step 4 of the design note's first experiment
(pipeline/docs/isomer-reranking.md, section 8), its bars C to G, the blind control, and a side table of the library
rule's variants under tier 1's order. Nothing is chosen or tuned here.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/tier1_readings.py

Reads, for both dev tiers: the candidates (build/formula_to_isomer/tier{1,2}/formula_to_isomer, through fit.Candidates),
the answers through pipeline/isomer_rank/recall.py (the only module that opens answer files; tier 1 without its
held-out slice), the cosine caches (cosine_cache.py), the per-molecule cross-fitted weights (fit.py: weights_q*.parquet
for tier 0, weights_t1_*.parquet for tier 1), the adduct weights re-fitted per fold (fit_tier1.json), the reference
file and the hide files (recall.py prepare), and timing_tier1.json for bar G when it exists.

Every place is computed with the stage's own score (score.class_term, score.pop) and order (library hits at the
cut-off first by their library cosine, then the score, then the formula's rank, then the candidates' order), as an
array over every candidate of both tiers: the answer's place is one plus the number of its molecule's candidates that
come before it, a miss beyond 100 (the stage's --keep) or when the answer is not among the candidates or is a GNPS
upload in no database. The places of the eight configurations the stage was run with (recall.py: tier 0 and tier 1,
library off, no public spectrum, with public spectra) are checked against the stage's own outputs, molecule by molecule.

Configurations (each molecule with the weights cross-fitted without its fold, or fitted on every fit molecule when it
is in no fit set):
  t0                 tier 0 (a, lambda) at q = 1/3; t0_q15, t0_q50 at those q
  t1                 tier 1 (a, lambda, b), the archive's adduct weights, q = 1/3; t1_q15, t1_q50 at those q
  t1_b_half, t1_b_double   t1 with b halved or doubled
  t1_mean            the cosine a plain mean over the spectra, its own fit
  t1_refit           the adduct weights re-fitted with a, lambda and b on the fit sets (per fold), its own fit
  blind_same         t1's weights, the cosine to the tier's mean query embedding in place of the molecule's own
  blind_refit        the blind cosine with a, lambda and b fitted for it
  t1_formula_order   t1's score, but the formula's rank first and the score within the formula
  t0_formula_order   the same for tier 0
under three readings: nolib (library off), hide_answer (no public spectrum), hide_queries (with public spectra: read
over the molecules with a reference of the answer left). Writes pipeline/results/isomer_rank/tier1_readings.json,
tier1_readings_t{1,2}.csv (one row per molecule: its set, stratum, modes and each configuration's place) and
tier1.md.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import REFERENCE_DIR, RESULTS, recall, score  # noqa: E402
from pipeline.isomer_rank.cosine_cache import Cache, cache_dir  # noqa: E402
from pipeline.isomer_rank.fit import Candidates, ranker_weights_path  # noqa: E402

KEEP = 100
CUT = recall.CUT
CONDITIONS = ("nolib", "hide_answer", "hide_queries")
LIBRARY_VARIANTS = [(c, x) for c in ("mean", "max") for x in (0.6, 0.7, 0.8)]
WELL_READ = ("[M+H]+", "[M-H]-")
T1_VARIANTS = ("t1_b_half", "t1_b_double", "t1_mean", "t1_refit", "t1_formula_order", "blind_same", "blind_refit")  # also read against t1
STAGE_RUNS = {("t0", "nolib"): "nolib", ("t0", "hide_answer"): "hide_answer", ("t0", "hide_queries"): "hide_queries",
              ("t0_q15", "nolib"): "nolib_q15", ("t0_q50", "nolib"): "nolib_q50",
              ("t1", "nolib"): "t1_nolib", ("t1", "hide_answer"): "t1_hide_answer", ("t1", "hide_queries"): "t1_hide_queries"}


def log(msg: str, t0=[time.time()]) -> None:  # noqa: B006
    print(f"[{time.time() - t0[0]:6.0f} s] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------- the data

class Data:
    """Both tiers' candidates as arrays (fit.Candidates, plus the formula's rank and the keys), the answers and their
    molecules, the cosines, the library cosines under each hiding."""

    def __init__(self):
        self.c = Candidates()
        c = self.c
        fr, keys = [], []
        for tier in (1, 2):
            t = pq.read_table(recall.candidates_dir(tier) / "candidates.parquet", columns=["formula_rank", "key"])
            fr.append(t.column("formula_rank").to_numpy())
            keys.append(t.column("key").combine_chunks().cast(pa.string()))
        self.formula_rank = np.concatenate(fr).astype(np.int64)
        self.keys = keys
        self.rows = np.arange(len(c.mol))
        self.offsets = {1: 0, 2: len(keys[0])}
        self.mol_offsets = {1: 0, 2: int(c.answers[c.answers.tier == 1].code.max()) + 1}
        self.n_mol = c.n_molecules
        a = c.answers.sort_values("code").reset_index(drop=True)
        if not np.array_equal(a.code.to_numpy(), np.arange(self.n_mol)):
            raise RuntimeError("every molecule of both tiers must have an answer row (tier 1 without its held-out slice)")
        self.answers = a
        self.answer_row = a.row.to_numpy().astype(np.int64)  # -1: not among the candidates
        self.miss_by_definition = (a.set == "tier1_gnps_in_no_database").to_numpy()
        self.caches = {t: Cache(cache_dir(t)) for t in (1, 2)}
        for t, cache in self.caches.items():
            cache.check(recall.candidates_dir(t), recall.queries_path(t))
        self.cos = {"legacy": np.concatenate([np.asarray(self.caches[t].cosine) for t in (1, 2)]),
                    "mean": np.concatenate([self.caches[t].combine(mean=True) for t in (1, 2)]),
                    "blind": np.concatenate([np.asarray(self.caches[t].blind, np.float64) for t in (1, 2)])}
        log("cosines read")
        self.weights = {}
        self.library = {}

    def molecule_weights(self, path_of) -> dict:
        """(a, lambda, b, fold) per molecule code from the per-tier weights files."""
        out = {k: np.full(self.n_mol, np.nan) for k in ("a", "lambda", "b", "fold")}
        for tier in (1, 2):
            w = pd.read_parquet(path_of(tier)).set_index("molecule_id")
            a = self.answers[self.answers.tier == tier]
            w = w.loc[a.molecule_id]
            code = a.code.to_numpy()
            for k in ("a", "lambda", "fold"):
                out[k][code] = w[k].to_numpy(np.float64)
            out["b"][code] = w["b"].to_numpy(np.float64) if "b" in w.columns else 0.0
        if np.isnan(out["a"]).any():
            raise RuntimeError("a molecule without weights")
        return out

    def library_cosines(self, condition: str, combine: str) -> np.ndarray:
        """The library cosine of every candidate under a hiding (stage.library_cosines with the hide file), NaN without a
        visible reference."""
        key = (condition, combine)
        if key in self.library:
            return self.library[key]
        from pipeline.isomer_rank import stage
        from pipeline.isomer_rank.reference import Reference
        ref = Reference(REFERENCE_DIR)
        out = []
        for tier in (1, 2):
            names = sorted(pq.read_table(recall.candidates_dir(tier) / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
            lo, hi = self.offsets[tier], self.offsets[tier] + len(self.keys[tier - 1])
            mol = self.c.mol[lo:hi] - self.mol_offsets[tier]
            ki = ref.key_index(self.keys[tier - 1])
            spec = stage.read_spectra(recall.queries_path(tier), names)
            hidden, _ = stage.read_hide(recall.dev_dir(tier) / f"{condition}.parquet", names, ref)
            lib, _, _ = stage.library_cosines(ref, mol, ki, spec, hidden, log=lambda *a: None, combine=combine)
            out.append(lib)
        self.library[key] = np.concatenate(out)
        log(f"library cosines: {condition}, {combine}")
        return self.library[key]


def score_of(d: Data, w: dict, q: float, cos: np.ndarray | None, b_scale: float = 1.0) -> np.ndarray:
    """The stage's score (score.terms' arithmetic) with per-molecule weights."""
    c = d.c
    prior = score.class_term(c.annotated, c.mol, q, c.n_molecules) + w["lambda"][c.mol] * c.pop
    formula = w["a"][c.mol] * c.llr
    if cos is None:
        return prior + formula
    return prior + formula + (b_scale * w["b"])[c.mol] * cos


def places(d: Data, s: np.ndarray, library: np.ndarray | None = None, cutoff: float = score.CUTOFF, formula_first: bool = False) -> np.ndarray:
    """The answer's place in each molecule under the stage's order (score.order), NaN when it is not among the
    candidates, beyond KEEP or a miss by definition."""
    mol, rows, fr = d.c.mol, d.rows, d.formula_rank
    lib = np.full(len(mol), np.nan) if library is None else library
    prom = np.nan_to_num(lib, nan=-np.inf) >= cutoff
    hit = np.where(prom, lib, 0.0)
    has = d.answer_row >= 0
    am = np.where(has, d.answer_row, 0)[mol]
    pa_, ha, sa, fa = prom[am], hit[am], s[am], fr[am]
    tie_rows = rows < am
    if formula_first:
        after = (fr < fa) | ((fr == fa) & ((s > sa) | ((s == sa) & tie_rows)))
    else:
        after = (s > sa) | ((s == sa) & ((fr < fa) | ((fr == fa) & tie_rows)))
    beats = (prom & ~pa_) | ((prom == pa_) & ((hit > ha) | ((hit == ha) & after)))
    beats &= has[mol]
    place = 1.0 + np.bincount(mol[beats], minlength=d.n_mol)
    place[~has | d.miss_by_definition | (place > KEEP)] = np.nan
    return place


def within_formula(d: Data, cos: np.ndarray, annotated_only: bool = False) -> np.ndarray:
    """The answer's rank among its own formula's candidates (annotated ones only when asked) by the cosine alone, ties
    by the candidates' order; NaN when the answer is not among the candidates (or not annotated, when asked)."""
    mol, rows, fr = d.c.mol, d.rows, d.formula_rank
    has = d.answer_row >= 0
    am = np.where(has, d.answer_row, 0)[mol]
    same = has[mol] & (fr == fr[am])
    if annotated_only:
        same &= d.c.annotated
    beats = same & ((cos > cos[am]) | ((cos == cos[am]) & (rows < am)))
    rank = 1.0 + np.bincount(mol[beats], minlength=d.n_mol)
    ok = has.copy()
    if annotated_only:
        ok &= d.c.annotated[np.where(has, d.answer_row, 0)]
    rank[~ok] = np.nan
    return rank


# ---------------------------------------------------------------------------------------------------- the readings

def per_molecule_frame(d: Data) -> pd.DataFrame:
    a = d.answers.copy()
    a["among_candidates"] = a.answer_row >= 0
    a["found"] = a.among_candidates & (a.set != "tier1_gnps_in_no_database")
    a["stratum"] = recall.stratum_of(a.answer_pmid_count)
    mode, well, left = [], [], []
    for tier in (1, 2):
        t = a[a.tier == tier]
        mode.append(t.molecule_id.map(recall.ion_modes(tier, t.molecule_id)).fillna("none"))
        adducts = recall.query_adducts(tier, t.molecule_id)
        well.append(t.molecule_id.map(lambda m: bool(adducts.get(m, set()) & set(WELL_READ))))
        left.append(recall.references_left(tier, t.reset_index(drop=True), REFERENCE_DIR).reindex(t.molecule_id).reset_index(drop=True).set_index(t.index))
    a["ion_mode"] = pd.concat(mode)
    a["well_read_adduct"] = pd.concat(well)
    a = a.join(pd.concat(left))
    return a


def configurations(d: Data) -> dict:
    """name: (weights, q, cosine or None, b scale, formula first)."""
    fit = json.loads((RESULTS / "fit_tier1.json").read_text())
    w0 = {q: d.molecule_weights(lambda t, q=q: recall.dev_dir(t) / f"weights_{q}.parquet") for q in ("q15", "q33", "q50")}
    w1 = {v: d.molecule_weights(lambda t, v=v: ranker_weights_path(t, v)) for v in fit["variants"]}
    # the re-fitted adduct weights: each molecule's cosine with its fold's weights (every fit molecule's for the others)
    refit = fit["variants"]["refit_q33"]
    tables = {-1: refit["all"]["adduct_weights"], **{k: f["adduct_weights"] for k, f in enumerate(refit["folds"])}}
    fold = w1["refit_q33"]["fold"]
    cos_refit = np.full(len(d.c.mol), np.nan)
    for k, table in tables.items():
        rows_of_fold = np.isin(d.c.mol, np.flatnonzero(fold == k))
        full = np.concatenate([d.caches[t].combine(table) for t in (1, 2)])
        cos_refit[rows_of_fold] = full[rows_of_fold]
    log("re-fitted adduct weights' cosines")
    cos = d.cos
    return {"t0": (w0["q33"], 1 / 3, None, 1.0, False), "t0_q15": (w0["q15"], 0.15, None, 1.0, False), "t0_q50": (w0["q50"], 0.50, None, 1.0, False),
            "t1": (w1["legacy_q33"], 1 / 3, cos["legacy"], 1.0, False), "t1_q15": (w1["legacy_q15"], 0.15, cos["legacy"], 1.0, False),
            "t1_q50": (w1["legacy_q50"], 0.50, cos["legacy"], 1.0, False), "t1_b_half": (w1["legacy_q33"], 1 / 3, cos["legacy"], 0.5, False),
            "t1_b_double": (w1["legacy_q33"], 1 / 3, cos["legacy"], 2.0, False), "t1_mean": (w1["mean_q33"], 1 / 3, cos["mean"], 1.0, False),
            "t1_refit": (w1["refit_q33"], 1 / 3, cos_refit, 1.0, False), "blind_same": (w1["legacy_q33"], 1 / 3, cos["blind"], 1.0, False),
            "blind_refit": (w1["blind_q33"], 1 / 3, cos["blind"], 1.0, False), "t1_formula_order": (w1["legacy_q33"], 1 / 3, cos["legacy"], 1.0, True),
            "t0_formula_order": (w0["q33"], 1 / 3, None, 1.0, True)}


def stage_check(d: Data, frame: pd.DataFrame, place: dict) -> dict:
    """The places of the configurations the stage was run with against the stage's own (recall.py's runs)."""
    from pipeline.isomer_rank.stage import read_ranked
    out = {}
    for (cfg, cond), run in STAGE_RUNS.items():
        got = []
        for tier in (1, 2):
            path = recall.run_dir(tier, run)
            if not (path / "record.json").exists():
                break
            r = read_ranked(path, ["molecule_id", "rank", "key"]).to_pandas()
            a = frame[frame.tier == tier]
            hit = r.merge(a[["molecule_id", "molecule_key"]], left_on=["molecule_id", "key"], right_on=["molecule_id", "molecule_key"]).set_index("molecule_id")
            stage_place = a.molecule_id.map(hit["rank"]).astype(float).to_numpy().copy()
            stage_place[~a.found.to_numpy()] = np.nan
            mine = place[(cfg, cond)][a.code.to_numpy()]
            got.append((int(len(a)), int(np.sum(~((stage_place == mine) | (np.isnan(stage_place) & np.isnan(mine)))))))
        if len(got) == 2:
            out[f"{cfg}/{cond} = {run}"] = {"molecules": sum(g[0] for g in got), "differ": sum(g[1] for g in got)}
    return out


def set_frames(frame: pd.DataFrame) -> dict:
    out = {}
    for tier in (1, 2):
        out.update(recall.sets_of(frame[frame.tier == tier], tier))
    return out


def reading(g: pd.DataFrame, col: str, mix: dict, rng, base: str | None = None) -> dict:
    r = {"molecules": int(len(g)), **recall.metrics(g[col]), "intervals": recall.intervals(g[col], rng)}
    if base is not None:
        r["minus_" + base.removeprefix("place_")] = recall.paired(g[col], g[base], rng)
    return r


def detail(g: pd.DataFrame, col: str, mix: dict, base: str) -> dict:
    """By PubMed stratum, re-weighted, by ion mode and by a well-read adduct, each with the base beside it."""
    by = lambda mask: {"molecules": int(mask.sum()), **recall.metrics(g[mask][col]), "base_mrr@25": recall.metrics(g[mask][base])["mrr@25"]}  # noqa: E731
    return {"by_answer_pmid_stratum": {k: by(g.found & (g.stratum == k)) for k in recall.STRATA},
            "reweighted": recall.reweighted(g, col, mix), "base_reweighted": recall.reweighted(g, base, mix),
            "by_ion_mode": {k: by(g.ion_mode == k) for k in ("positive only", "negative only", "both") if (g.ion_mode == k).any()},
            "by_well_read_adduct": {k: by(g.well_read_adduct == v) for k, v in (("with [M+H]+ or [M-H]-", True), ("without", False))
                                    if (g.well_read_adduct == v).any()}}


def bars(sets: dict, out: dict, timing: dict | None, rng) -> dict:
    """Bars C to G of the design note's section 8, each with its number and paired interval."""
    b = {}
    nolib = lambda s, cfg: sets[s]  # noqa: E731,ARG005
    # C: tier 1 over tier 0, answers with fewer than 10 PubMed records, library off
    c_rows = {}
    for s in ("tier2_all", "tier1_gnps_A"):
        g = sets[s]
        g = g[g.found & g.stratum.isin(["0", "1-9"])]
        d = recall.paired(g["place_t1/nolib"], g["place_t0/nolib"], rng)
        blind = recall.paired(g["place_blind_same/nolib"], g["place_t0/nolib"], rng)
        blind_refit = recall.paired(g["place_blind_refit/nolib"], g["place_t0/nolib"], rng)
        c_rows[s] = {"molecules": int(len(g)), "tier0_mrr@25": recall.metrics(g["place_t0/nolib"])["mrr@25"], "tier1_mrr@25": recall.metrics(g["place_t1/nolib"])["mrr@25"],
                     "tier1_minus_tier0": d, "held": bool(d["delta"] >= 0.10 and d["interval"][0] > 0),
                     "blind_same_minus_tier0": blind, "blind_refit_minus_tier0": blind_refit,
                     "share_of_the_gain_surviving_blind_same": round(blind["delta"] / d["delta"], 3) if d["delta"] > 0 else None,
                     "share_of_the_gain_surviving_blind_refit": round(blind_refit["delta"] / d["delta"], 3) if d["delta"] > 0 else None}
    b["C"] = {"reading": "tier 1 over tier 0, answers with fewer than 10 PubMed records, library off: tier 2 and the annotated GNPS uploads (A)",
              "bar": "+0.10 or more on each, interval above zero", "sets": c_rows, "held": all(r["held"] for r in c_rows.values())}
    # D: the test-like slice
    g = sets["tier1_test_like"]
    d = recall.paired(g["place_t1/nolib"], g["place_t0/nolib"], rng)
    b["D"] = {"reading": "tier 1 over tier 0, the test-like slice, library off", "bar": "the interval's lower end above -0.03",
              "molecules": int(len(g)), "tier0_mrr@25": recall.metrics(g["place_t0/nolib"])["mrr@25"], "tier1_mrr@25": recall.metrics(g["place_t1/nolib"])["mrr@25"],
              "tier1_minus_tier0": d, "held": bool(d["interval"][0] > -0.03)}
    # E: PubChem-only GNPS answers at q = 1/3; the annotated ones against their reading at q = 0.15
    gb, ga = sets["tier1_gnps_B"], sets["tier1_gnps_A"]
    mb = recall.metrics(gb["place_t1/nolib"])["mrr@25"]
    cost = recall.paired(ga["place_t1/nolib"], ga["place_t1_q15/nolib"], rng)
    b["E"] = {"reading": "the PubChem-only GNPS answers (B) at q = 1/3, library off; the annotated ones (A) against tier 1 at q = 0.15",
              "bar": "MRR >= 0.10 on B, with A within 0.02 of its reading at q = 0.15",
              "B": {"molecules": int(len(gb)), "tier1_mrr@25": mb, "intervals": recall.intervals(gb["place_t1/nolib"], rng),
                    "at_q": {q: recall.metrics(gb[f"place_{c}/nolib"])["mrr@25"] for q, c in (("0.15", "t1_q15"), ("1/3", "t1"), ("0.50", "t1_q50"))},
                    "tier0_mrr@25": recall.metrics(gb["place_t0/nolib"])["mrr@25"]},
              "A_q33_minus_q15": cost, "held": bool(mb >= 0.10 and cost["delta"] >= -0.02)}
    # F: one score against formula order, with the spectral term in
    f_rows = {}
    for s in ("tier1_test_like", "tier1_gnps_in_a_database", "tier2_all"):
        g = sets[s]
        f_rows[s] = recall.paired(g["place_t1/nolib"], g["place_t1_formula_order/nolib"], rng)
    b["F"] = {"reading": "tier 1's one score against formula order (the formula's rank first, tier 1's score within it), library off",
              "bar": "above zero, interval excluding it (read on the test-like slice; the other sets beside it)", "sets": f_rows,
              "held": bool(f_rows["tier1_test_like"]["delta"] > 0 and f_rows["tier1_test_like"]["interval"][0] > 0)}
    # G: time
    if timing is not None:
        proj = timing["projection"]
        b["G"] = {"reading": "tier 1's time projected to 400 molecules and 2.27 M candidates on 4 CPUs", "bar": "under 30 minutes",
                  "projected_minutes": proj["minutes"], "projected_minutes_at_kaggle_speed": proj.get("minutes_at_kaggle_speed"),
                  "held": bool(proj.get("minutes_at_kaggle_speed", proj["minutes"]) < 30), "record": "timing_tier1.json"}
    else:
        b["G"] = {"held": None, "missing": "timing_tier1.json"}
    return b


def main() -> None:
    t0 = time.time()
    d = Data()
    frame = per_molecule_frame(d)
    log("per-molecule frame")
    cfgs = configurations(d)
    place = {}
    for name, (w, q, cos, bs, ff) in cfgs.items():
        s = score_of(d, w, q, cos, bs)
        for cond in CONDITIONS:
            lib = None if cond == "nolib" else d.library_cosines(cond, "mean")
            place[(name, cond)] = places(d, s, lib, formula_first=ff)
        log(f"places: {name}")
    # the library rule's variants under tier 1's order
    s1 = score_of(d, *cfgs["t1"][:3])
    s0 = score_of(d, *cfgs["t0"][:3])
    for cond in ("hide_answer", "hide_queries"):
        for comb, cut in LIBRARY_VARIANTS:
            place[(f"t1_lib_{comb}_{cut}", cond)] = places(d, s1, d.library_cosines(cond, comb), cutoff=cut)
            place[(f"t0_lib_{comb}_{cut}", cond)] = places(d, s0, d.library_cosines(cond, comb), cutoff=cut)
    log("library variants")
    for (name, cond), p in place.items():
        frame[f"place_{name}/{cond}"] = p[frame.code.to_numpy()]
    frame["within_formula_rank"] = within_formula(d, d.cos["legacy"])[frame.code.to_numpy()]
    frame["within_formula_rank_annotated"] = within_formula(d, d.cos["legacy"], annotated_only=True)[frame.code.to_numpy()]
    frame["within_formula_rank_blind"] = within_formula(d, d.cos["blind"])[frame.code.to_numpy()]
    check = stage_check(d, frame, place)
    log(f"stage check: {check}")
    mix = json.loads((RESULTS / "documentation_mix.json").read_text())["populations"][recall.MIX]["share_by_pmid_stratum"]
    rng = np.random.default_rng(0)
    sets = set_frames(frame)
    out = {"what": "tier 1 against tier 0 on the dev sets (pipeline/results/isomer_rank/scripts/tier1_readings.py)", "held_out_excluded": True,
           "configurations": {k: {"q": v[1], "cosine": None if v[2] is None else "see the module docstring", "b_scale": v[3], "formula_first": v[4]} for k, v in cfgs.items()},
           "check_against_the_stage": check, "sets": {}}
    for sname, g in sets.items():
        so = {"molecules": int(len(g)), "found": int(g.found.sum()), "readings": {}}
        for cond in CONDITIONS:
            h = g[g.reference_left] if cond == "hide_queries" else g
            co = {"molecules": int(len(h))}
            for name in cfgs:
                base = None if name.startswith("t0") and name != "t0_formula_order" else "place_t0/" + cond
                if name in ("t0_q15", "t0_q50"):
                    base = None
                if name in ("t1_q15", "t1_q50"):
                    base = f"place_t0_{name[3:]}/{cond}"
                co[name] = reading(h, f"place_{name}/{cond}", mix, rng, base)
                if name in T1_VARIANTS:
                    co[name]["minus_t1"] = recall.paired(h[f"place_{name}/{cond}"], h[f"place_t1/{cond}"], rng)
            co["t1_detail"] = detail(h, f"place_t1/{cond}", mix, f"place_t0/{cond}")
            co["blind_same_detail"] = detail(h, f"place_blind_same/{cond}", mix, f"place_t0/{cond}")
            co["t1_minus_blind_same"] = recall.paired(h[f"place_t1/{cond}"], h[f"place_blind_same/{cond}"], rng)
            if cond != "nolib":
                co["library_variants"] = {f"{comb} >= {cut}": {"t1": {**recall.metrics(h[f'place_t1_lib_{comb}_{cut}/{cond}']),
                                                                       "intervals": recall.intervals(h[f'place_t1_lib_{comb}_{cut}/{cond}'], rng)},
                                                                "t0_mrr@25": recall.metrics(h[f'place_t0_lib_{comb}_{cut}/{cond}'])["mrr@25"],
                                                                "minus_mean_0.7": recall.paired(h[f'place_t1_lib_{comb}_{cut}/{cond}'], h[f'place_t1_lib_mean_0.7/{cond}'], rng)}
                                          for comb, cut in LIBRARY_VARIANTS}
            so["readings"][cond] = co
        f = g[g.found]
        wf = f.within_formula_rank
        so["within_formula"] = {"molecules": int(len(f)), "mrr": round(float((1 / wf).mean()), 4) if len(f) else None,
                                "first": round(float((wf == 1).mean()), 4) if len(f) else None, "median_rank": float(wf.median()) if len(f) else None,
                                "within_25": round(float((wf <= 25).mean()), 4) if len(f) else None,
                                "blind_mrr": round(float((1 / f.within_formula_rank_blind).mean()), 4) if len(f) else None,
                                "annotated_answers": {"molecules": int(f.within_formula_rank_annotated.notna().sum()),
                                                      "mrr_among_annotated": round(float((1 / f.within_formula_rank_annotated.dropna()).mean()), 4)
                                                      if f.within_formula_rank_annotated.notna().any() else None}}
        out["sets"][sname] = so
        log(f"read {sname}")
    timing_path = RESULTS / "timing_tier1.json"
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else None
    out["bars"] = bars(sets, out, timing, rng)
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "tier1_readings.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    cols = ["molecule_id", "tier", "set", "would_be", "found", "stratum", "ion_mode", "well_read_adduct", "reference_left", "within_formula_rank",
            "within_formula_rank_annotated", "within_formula_rank_blind"] + [c for c in frame.columns if c.startswith("place_")]
    for tier in (1, 2):
        frame[frame.tier == tier][cols].to_csv(RESULTS / f"tier1_readings_t{tier}.csv", index=False)
    render(out)
    log(f"wrote tier1_readings.json, tier1_readings_t{{1,2}}.csv, tier1.md ({out['seconds']} s)")


# ------------------------------------------------------------------------------------------------------- the page

def fmt_d(x: dict) -> str:
    return "–" if not x else f"{x['delta']:+.3f} [{x['interval'][0]:+.3f}, {x['interval'][1]:+.3f}]"


def fmt_m(r: dict) -> str:
    i = r.get("intervals", {}).get("mrr@25")
    return "–" if r.get("mrr@25") is None else f"{r['mrr@25']:.3f}" + (f" [{i[0]:.3f}, {i[1]:.3f}]" if i else "")


def render(out: dict) -> None:
    S = recall.SETS
    R = recall.READINGS
    L = ["# Tier 1 against tier 0 on the dev sets", "",
         "Written by `pipeline/results/isomer_rank/scripts/tier1_readings.py` from `tier1_readings.json`. Tier 0: the class prior, the literature "
         "counts and the formula score; tier 1 adds b times the archived contrastive ranker's cosine (adduct-weighted mean over the molecule's "
         "spectra). Every molecule is read with weights cross-fitted without its fold (the fit's sets) or fitted on every fit molecule (the "
         "others). MRR@25 over every molecule of the set; differences are paired by molecule, with 2,000 bootstrap resamples of the set's "
         "molecules. Tier 1 is read without its held-out slice. Nothing here was used to choose a number.", ""]
    L += ["## Tier 1 beside tier 0", ""]
    rows = []
    for s, v in out["sets"].items():
        for cond in CONDITIONS:
            co = v["readings"][cond]
            rows.append([S[s], R[cond], f"{co['molecules']:,}", fmt_m(co["t0"]), fmt_m(co["t1"]), fmt_d(co["t1"].get("minus_t0/" + cond, {})),
                         f"{100 * co['t0']['hit@1']:.1f} → {100 * co['t1']['hit@1']:.1f} %" if co["t0"]["hit@1"] is not None else "–",
                         f"{100 * co['t0']['hit@25']:.1f} → {100 * co['t1']['hit@25']:.1f} %" if co["t0"]["hit@25"] is not None else "–"])
    L += [recall.table(rows, ["set", "reading", "molecules", "tier 0", "tier 1", "tier 1 − tier 0", "hit@1", "hit@25"]), ""]
    b = out["bars"]
    L += ["## The bars of section 8", ""]
    rows = []
    for s, r in b["C"]["sets"].items():
        rows.append(["C", S[s] + " (fewer than 10 PubMed records)", f"{r['molecules']:,}", f"{r['tier0_mrr@25']:.3f} → {r['tier1_mrr@25']:.3f}",
                     fmt_d(r["tier1_minus_tier0"]), "+0.10, interval above 0", "held" if r["held"] else "**not held**"])
    rows.append(["D", S["tier1_test_like"], f"{b['D']['molecules']:,}", f"{b['D']['tier0_mrr@25']:.3f} → {b['D']['tier1_mrr@25']:.3f}",
                 fmt_d(b["D"]["tier1_minus_tier0"]), "lower end above −0.03", "held" if b["D"]["held"] else "**not held**"])
    e = b["E"]
    rows.append(["E", S["tier1_gnps_B"], f"{e['B']['molecules']:,}", f"{e['B']['tier0_mrr@25']:.3f} → {e['B']['tier1_mrr@25']:.3f}",
                 f"A at 1/3 − A at 0.15: {fmt_d(e['A_q33_minus_q15'])}", "B ≥ 0.10; A within 0.02", "held" if e["held"] else "**not held**"])
    for s, r in b["F"]["sets"].items():
        rows.append(["F", S[s], "", "one score − formula order", fmt_d(r), "above 0 (test-like)", ("held" if b["F"]["held"] else "**not held**") if s == "tier1_test_like" else ""])
    g = b["G"]
    rows.append(["G", "400 molecules, 2.27 M candidates, 4 CPUs", "", "" if g.get("held") is None else f"{g['projected_minutes']} min (here); "
                 f"{g.get('projected_minutes_at_kaggle_speed')} min at Kaggle's speed", "", "under 30 min",
                 "–" if g.get("held") is None else ("held" if g["held"] else "**not held**")])
    L += [recall.table(rows, ["bar", "set", "molecules", "reading", "difference [95 % interval]", "bar", "verdict"]), ""]
    L += ["## The blind control (bar C's molecules, library off)", "",
          "The same score with the cosine taken to the tier's mean query embedding in place of the molecule's own spectra: with tier 1's own "
          "weights (`blind_same`), and with a, lambda and b fitted for the blind cosine (`blind_refit`).", ""]
    rows = []
    for s, r in b["C"]["sets"].items():
        rows.append([S[s], f"{r['molecules']:,}", fmt_d(r["tier1_minus_tier0"]), fmt_d(r["blind_same_minus_tier0"]), fmt_d(r["blind_refit_minus_tier0"]),
                     r["share_of_the_gain_surviving_blind_same"], r["share_of_the_gain_surviving_blind_refit"]])
    L += [recall.table(rows, ["set", "molecules", "tier 1 − tier 0", "blind (same weights) − tier 0", "blind (refitted) − tier 0",
                              "share of the gain surviving (same)", "(refitted)"]), ""]
    rows = []
    for s, v in out["sets"].items():
        for cond in CONDITIONS:
            co = v["readings"][cond]
            rows.append([S[s], R[cond], fmt_m(co["blind_same"]), fmt_m(co["blind_refit"]), fmt_d(co["t1_minus_blind_same"])])
    L += [recall.table(rows, ["set", "reading", "blind (same weights)", "blind (refitted)", "tier 1 − blind (same)"]), ""]
    L += ["## Variants, library off and no public spectrum", "",
          "MRR@25. At q = 0.15 and 0.50 (each with its own fit), in brackets the difference from tier 0 at the same q; for b halved or doubled, "
          "the adduct weights as a plain mean or re-fitted (each with its own fit), and formula order (the formula's rank first, tier 1's score "
          "within it), the difference from tier 1 as shipped (q = 1/3, the archive's adduct weights). All paired by molecule.", ""]
    for cond in ("nolib", "hide_answer"):
        rows = []
        for s, v in out["sets"].items():
            co = v["readings"][cond]
            rows.append([S[s], *[f"{co[n]['mrr@25']:.3f}" + (f" ({fmt_d(co[n].get('minus_t0_' + n[3:] + '/' + cond, {}))})" if n in ("t1_q15", "t1_q50") else "")
                                 for n in ("t1_q15", "t1", "t1_q50")],
                         *[f"{co[n]['mrr@25']:.3f} ({fmt_d(co[n]['minus_t1'])})" for n in ("t1_b_half", "t1_b_double", "t1_mean", "t1_refit", "t1_formula_order")]])
        L += [f"### {R[cond]}", "", recall.table(rows, ["set", "q 0.15", "q 1/3", "q 0.50", "b / 2", "b × 2", "adduct: plain mean",
                                                         "adduct: re-fitted", "formula order"]), ""]
    L += ["## By the answer's PubMed records, re-weighted, by ion mode and by a well-read adduct (tier 1, base tier 0)", ""]
    for cond in CONDITIONS:
        rows = []
        for s, v in out["sets"].items():
            dt = v["readings"][cond]["t1_detail"]
            st = [f"{x['molecules']:,}: {x['base_mrr@25']:.3f} → {x['mrr@25']:.3f}" if x["molecules"] else "–" for x in dt["by_answer_pmid_stratum"].values()]
            rw, brw = dt["reweighted"], dt["base_reweighted"]
            rws = "not estimable" if "not_estimable" in rw else f"{brw['mrr@25']:.3f} → {rw['mrr@25']:.3f} (n_eff {rw['effective_molecules']:.0f})"
            modes = "; ".join(f"{k} {x['molecules']:,}: {x['base_mrr@25']:.3f} → {x['mrr@25']:.3f}" for k, x in dt["by_ion_mode"].items())
            well = "; ".join(f"{k} {x['molecules']:,}: {x['base_mrr@25']:.3f} → {x['mrr@25']:.3f}" for k, x in dt["by_well_read_adduct"].items())
            rows.append([S[s], *st, rws, modes, well])
        L += [f"### {R[cond]}", "", recall.table(rows, ["set", *[f"PubMed {k}" for k in recall.STRATA], "re-weighted to COCONUT's mix",
                                                        "by ion mode", "by an [M+H]+ or [M−H]− spectrum"]), ""]
    L += ["## The answer's rank within its own formula under the cosine alone", ""]
    rows = []
    for s, v in out["sets"].items():
        w = v["within_formula"]
        if w["molecules"]:
            rows.append([S[s], f"{w['molecules']:,}", f"{w['mrr']:.3f}", f"{100 * w['first']:.1f} %", f"{w['median_rank']:.0f}", f"{100 * w['within_25']:.1f} %",
                         f"{w['blind_mrr']:.3f}", f"{w['annotated_answers']['molecules']:,}: {w['annotated_answers']['mrr_among_annotated']:.3f}"
                         if w["annotated_answers"]["mrr_among_annotated"] is not None else "–"])
    L += [recall.table(rows, ["set", "answers among the candidates", "MRR within the formula", "first", "median rank", "within 25",
                              "MRR, blind cosine", "annotated answers: MRR among the formula's annotated candidates"]), ""]
    L += ["## The library rule's variants under tier 1's order (a side reading; nothing is changed)", "",
          "MRR@25 under tier 1's score with the library rule varied: the candidate's library cosine as the mean over the query spectra (the "
          "shipped rule) or the best, at cut-offs 0.6, 0.7 and 0.8. A choice could be made on the fit sets (tier 2, the GNPS uploads in a "
          "database); the test-like slice and the GNPS uploads in no database only read it. Paired difference against the shipped mean ≥ 0.7.", ""]
    for cond in ("hide_answer", "hide_queries"):
        rows = []
        for s, v in out["sets"].items():
            lv = v["readings"][cond]["library_variants"]
            role = "fit set: could choose" if s in ("tier2_all", "tier1_gnps_in_a_database", "tier1_gnps_A", "tier1_gnps_B") else "reads only"
            rows.append([S[s], role, *[f"{lv[k]['t1']['mrr@25']:.3f}" + ("" if k == "mean >= 0.7" else f" ({fmt_d(lv[k]['minus_mean_0.7'])})") for k in lv]])
        L += [f"### {R[cond]}", "", recall.table(rows, ["set", "role", *[k for k in out["sets"]["tier2_all"]["readings"][cond]["library_variants"]]]), ""]
    L += ["## Checked against the stage", "", "The places computed here equal the stage's own (recall.py's runs), molecule by molecule:", "",
          recall.table([[k, f"{v['molecules']:,}", v["differ"]] for k, v in out["check_against_the_stage"].items()], ["configuration = stage run", "molecules", "places that differ"]), ""]
    (RESULTS / "tier1.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
