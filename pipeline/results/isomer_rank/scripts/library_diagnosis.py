"""Why the library rule misses bars A and B of the design note's section 8 on the test-like slice: is it the port, the
dev hiding, or real? The ranking stage's arithmetic (score.py, stage.library_cosines) on the dev tiers' candidates with
the readings' cross-fitted weights, the library read four ways and the cut-off moved; for information, nothing here is
tuned or shipped.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/library_diagnosis.py     # about 6 minutes

The hidings: `hide_answer` and `hide_queries` are the readings' own per-molecule hide files (recall.py prepare);
`legacy_class2` and `legacy_class1` hide as the legacy benchmark's conditions did (legacy-pipeline/benchmark/
conditions.py), from every molecule at once: class 2 every spectrum of every molecule of the tier and every query
spectrum and twin, class 1 the query spectra and their twins only. Tier 1 is read without its held-out slice, here as
everywhere: its answers, query metadata and query files are filtered as they are read, so the legacy-style hidings hide
the spectra of the tier's other molecules but not those of the held-out ones. `hide_queries` and `legacy_class1` are
read over the molecules with a reference spectrum of the answer left (recall.py's convention).

Also: bar A's reference figure is the legacy anchor `cosine_library` (legacy-pipeline/predict/methods.py), which orders
every library hit by its best cosine over the query spectra, not by the mean at 0.7; it is read here on the same
candidates. And the wrong candidates the rule puts first on the test-like slice with no public spectrum: their formula,
whether they are dev molecules, the libraries their reference spectra come from.

Writes pipeline/results/isomer_rank/library_diagnosis.json.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.formula_to_isomer.recall import held_out  # noqa: E402
from pipeline.isomer_rank import CLEANED_TABLE, REFERENCE_DIR, RESULTS, score  # noqa: E402
from pipeline.isomer_rank import stage as IR  # noqa: E402
from pipeline.isomer_rank.recall import CUT, answer_rows, candidates_dir, dev_dir, queries_path, references_left  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402

CUTOFFS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
HIDINGS = ("hide_answer", "hide_queries", "legacy_class2", "legacy_class1")
WITH_REFERENCES = ("hide_queries", "legacy_class1")  # read over the molecules with a reference of the answer left


class Tier:
    def __init__(self, tier: int, ref: Reference):
        self.tier, self.ref = tier, ref
        cand = candidates_dir(tier)
        self.molecules = sorted(pq.read_table(cand / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist())
        if tier == 1 and set(held_out()) & set(self.molecules):
            raise RuntimeError(f"{cand} holds held-out molecules")
        t = pq.read_table(cand / "candidates.parquet", columns=IR.CANDIDATE_COLUMNS)
        self.mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(self.molecules, pa.string())).to_numpy().astype(np.int64)
        col = {c: t.column(c).to_numpy(zero_copy_only=False) for c in IR.CANDIDATE_COLUMNS if c not in ("molecule_id", "key")}
        self.keys = t.column("key").combine_chunks().cast(pa.string())
        self.formula_rank, self.formula_key = col["formula_rank"], col["formula_key"]
        a, lam, _ = IR.read_weights(dev_dir(tier) / "weights_q33.parquet", self.molecules, score.Q)
        self.score = score.terms(score.annotated(col), self.mol, col["formula_llr"], col["pmid_count"], col["patent_count"], a, lam, score.Q,
                                 len(self.molecules))["score"]
        self.key_index = ref.key_index(self.keys)
        self.spec = IR.read_spectra(queries_path(tier), self.molecules)
        self.answers = answer_rows(tier).set_index("molecule_id").reindex(self.molecules)
        self.answers["found"] = (self.answers.answer_row >= 0) & (self.answers.set != "tier1_gnps_in_no_database")
        left = references_left(tier, self.answers.reset_index(), REFERENCE_DIR)
        self.reference_left = left.reference_left.reindex(self.molecules).fillna(False).to_numpy(bool)

    def library(self, hiding: str | None, combine: str = "mean") -> np.ndarray | None:
        if hiding is None:
            return None
        hidden = visible = None
        if hiding in ("hide_answer", "hide_queries"):
            hidden, _ = IR.read_hide(dev_dir(self.tier) / f"{hiding}.parquet", self.molecules, self.ref)
        else:
            final = held_out() if self.tier == 1 else []
            meta = pq.read_table(ROOT / "build" / "benchmark" / f"tier{self.tier}_meta.parquet", columns=["molecule_id", "observation_key"],
                                 filters=[("molecule_id", "not in", final)] if final else None).to_pandas()
            meta = meta[meta.molecule_id.isin(set(self.molecules))]
            tw = pq.read_table(ROOT / "build" / "benchmark" / "peak_twins.parquet", columns=["tier", "query_observation_key", "twin_observation_key"]).to_pandas()
            tw = tw[(tw.tier == self.tier) & tw.query_observation_key.isin(set(meta.observation_key))]
            rows = self.ref.spectra_of_observation_keys(list(meta.observation_key) + list(tw.twin_observation_key))
            visible = np.ones(self.ref.n, bool)
            visible[rows[rows >= 0]] = False
            if hiding == "legacy_class2":
                k = self.ref.key_index(self.answers.molecule_key.tolist())
                visible[self.ref.spectra_of_keys(k[k >= 0])] = False
        lib, _, _ = IR.library_cosines(self.ref, self.mol, self.key_index, self.spec, hidden, log=lambda *x: None, visible=visible, combine=combine)
        return lib

    def places(self, library, cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Per molecule: the answer's place (NaN when not found), whether a wrong promoted candidate is first, the
        promoted candidates, and the first candidate's row."""
        perm, promoted = score.order(self.mol, self.score, self.formula_rank, library, cutoff)
        pm = self.mol[perm]
        n = len(self.molecules)
        starts = np.searchsorted(pm, np.arange(n))
        rank = np.empty(len(perm), np.int64)
        rank[perm] = np.arange(len(perm)) - starts[pm] + 1
        ar = self.answers.answer_row.to_numpy()
        place = np.where(ar >= 0, rank[np.maximum(ar, 0)].astype(float), np.nan)
        place[~self.answers.found.to_numpy()] = np.nan
        has = np.bincount(self.mol, minlength=n) > 0
        first = np.full(n, -1, np.int64)
        first[has] = perm[starts[has]]
        wrong_first = np.zeros(n, bool)
        wrong_first[has] = promoted[first[has]] & (first[has] != ar[has])
        return place, wrong_first, np.bincount(self.mol, weights=promoted, minlength=n), first


def rr(place) -> np.ndarray:
    place = np.asarray(place, float)
    out = np.where(place <= CUT, 1.0 / np.where(place > 0, place, 1), 0.0)
    out[np.isnan(place)] = 0.0
    return out


def sets_of(t: Tier) -> dict:
    s = t.answers.set.to_numpy()
    if t.tier == 2:
        return {"tier2_all": np.ones(len(s), bool)}
    return {"tier1_test_like": s == "tier1_test_like", "tier1_gnps_in_a_database": s == "tier1_gnps_in_a_database", "tier1_all": np.ones(len(s), bool)}


def reading(m: np.ndarray, place, base, wrong_first, n_prom) -> dict:
    r = rr(place)
    return {"molecules": int(m.sum()), "mrr@25": round(float(r[m].mean()), 4), "hit@1": round(float((place[m] == 1).mean()), 4),
            "minus_library_off": round(float((r[m] - base[m]).mean()), 4), "molecules_headed_by_a_wrong_promotion": int(wrong_first[m].sum()),
            "molecules_with_a_promoted_candidate": int((n_prom[m] > 0).sum())}


def main() -> None:
    t0 = time.time()
    ref = Reference(REFERENCE_DIR)
    out = {"what": "the library rule read under four hidings and ten cut-offs, the legacy anchor's ordering, and who the wrong promotions are "
                   "(pipeline/results/isomer_rank/scripts/library_diagnosis.py); for information, nothing tuned",
           "held_out_excluded": True, "weights": "the readings' cross-fitted weights at q = 1/3 (build/isomer_rank/dev/tier<T>/weights_q33.parquet)",
           "hidings": {"hide_answer": "per molecule: every reference spectrum of the answer's key (the stage's reading 2)",
                       "hide_queries": "per molecule: the query spectra and their twins (the stage's reading 3)",
                       "legacy_class2": "from every molecule at once: every spectrum of the tier's molecules (tier 1 without the held-out slice), the query spectra and their twins",
                       "legacy_class1": "from every molecule at once: the tier's query spectra and their twins"},
           "tiers": {}}
    for tier in (1, 2):
        t = Tier(tier, ref)
        base = rr(t.places(None, score.CUTOFF)[0])
        sets = sets_of(t)
        libs = {h: t.library(h) for h in HIDINGS}
        rec = {"cutoff_curves": {}}
        for h, lib in libs.items():
            for c in CUTOFFS:
                place, wf, n_prom, _ = t.places(lib, c)
                for s, m in sets.items():
                    mm = m & t.reference_left if h in WITH_REFERENCES else m
                    rec["cutoff_curves"].setdefault(s, {}).setdefault(h, {})[f"{c:.2f}"] = reading(mm, place, base, wf, n_prom)
        if tier == 1:
            m = sets["tier1_test_like"] & t.reference_left
            orders = {"mean cosine >= 0.7 first (the stage)": (libs["hide_queries"], 0.7),
                      "best cosine >= 0.7 first": (t.library("hide_queries", "max"), 0.7),
                      "every hit by its mean cosine": (libs["hide_queries"], 0.0),
                      "every hit by its best cosine (the legacy anchor cosine_library)": (t.library("hide_queries", "max"), 0.0)}
            rec["bar_A_test_like_with_public_spectra"] = {
                "legacy_figure": "cosine_library on the 245 NP examples, class 1: MRR 0.927, first for 88.2 % (legacy: results/benchmark/cosine_library_t1_class1.scores.json; the held-out slice included)",
                "orders": {}}
            for k, (lib, c) in orders.items():
                place, wf, n_prom, _ = t.places(lib, c)
                rec["bar_A_test_like_with_public_spectra"]["orders"][k] = reading(m, place, base, wf, n_prom)
            # the wrong first places with no public spectrum
            place, wf, n_prom, first = t.places(libs["hide_answer"], score.CUTOFF)
            tl = sets["tier1_test_like"]
            w = np.flatnonzero(wf & tl)
            ar = t.answers.answer_row.to_numpy()
            keys = t.keys.take(pa.array(first[w])).to_pylist()
            t1_keys = set(t.answers.molecule_key)
            t2_keys = set(pq.read_table(ROOT / "build" / "benchmark" / "tier2_answers.parquet", columns=["molecule_key"]).column(0).to_pylist())
            libs_of = pq.read_table(CLEANED_TABLE, columns=["molecule_key", "ingest_lib"], filters=[("molecule_key", "in", sorted(set(keys)))]).to_pandas()
            libs_of = libs_of.groupby("molecule_key").ingest_lib.agg(set)
            lib_cos = libs["hide_answer"][first[w]]
            only = Counter()
            for k in keys:
                s_ = libs_of.get(k, set())
                only[next(iter(s_)) if len(s_) == 1 else "several libraries"] += 1
            r_before, r_after = base[w], rr(place)[w]
            rec["wrong_first_places_test_like_no_public_spectrum"] = {
                "molecules": int(len(w)), "same_formula_as_the_answer": int((t.formula_key[first[w]] == t.formula_key[ar[w]]).sum()),
                "promoted_key_is_another_tier1_dev_molecule": int(sum(k in t1_keys for k in keys)), "promoted_key_is_a_tier2_molecule": int(sum(k in t2_keys for k in keys)),
                "with_an_enveda_np_examples_spectrum": int(sum("enveda-np-examples" in libs_of.get(k, set()) for k in keys)),
                "reference_spectra_from_one_library_only": dict(only.most_common()),
                "library_cosine_quantiles": [round(float(x), 3) for x in np.quantile(lib_cos, [0, 0.25, 0.5, 0.75, 1])],
                "library_off_on_these_molecules": {"mrr@25": round(float(r_before.mean()), 4), "hit@1": round(float((t.places(None, 0.7)[0][w] == 1).mean()), 4)},
                "with_the_rule_on_these_molecules": {"mrr@25": round(float(r_after.mean()), 4)},
                "cost_over_the_slice": round(float((r_after - r_before).sum() / tl.sum()), 4)}
        out["tiers"][f"tier{tier}"] = rec
        print(f"tier {tier} done ({time.time() - t0:.0f} s)", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "library_diagnosis.json").write_text(json.dumps(out, indent=1) + "\n")
    tl = out["tiers"]["tier1"]["cutoff_curves"]["tier1_test_like"]
    for h in HIDINGS:
        print(h, " ".join(f"{c}:{v['mrr@25']:.3f}/{v['molecules_headed_by_a_wrong_promotion']}" for c, v in tl[h].items()))
    print(json.dumps(out["tiers"]["tier1"]["bar_A_test_like_with_public_spectra"]["orders"], indent=0))
    print(json.dumps(out["tiers"]["tier1"]["wrong_first_places_test_like_no_public_spectrum"], indent=0))


if __name__ == "__main__":
    main()
