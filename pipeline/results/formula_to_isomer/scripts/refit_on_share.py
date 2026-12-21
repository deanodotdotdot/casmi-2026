"""The refit test of the cut by share: should it be the isomer stage's default? The ranking stage's weights were fitted
on lists cut at 20, so a fair comparison fits them again on the cut by share's lists, by the same procedure, and reads
the dev tiers the same way.

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/refit_on_share.py prepare --source /path/to/build
  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/refit_on_share.py tier0   --source /path/to/build
  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/refit_on_share.py caches  --source /path/to/build [--tiers 1 2] [--threads 16] [--processes 12]
  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/refit_on_share.py tier1   --source /path/to/build
  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/refit_on_share.py compare

It runs the package's own machinery unchanged (pipeline/isomer_rank/fit.py, recall.py, cosine_cache.py), which reads
and writes under this checkout's build/. So it must run in a checkout whose build/ is its own: it REFUSES a checkout
whose build/formula_to_isomer/tier<T>/formula_to_isomer holds the fixed cut's candidates. `--source` is the build tree
of the fixed cut's chain (the main checkout's build/): the dev tiers' files, the scores, the index, the reference
spectra and the ranker's checkpoint are read from it; the small dev files are copied (never linked).

  prepare  copies build/benchmark/tier{1,2}_{queries,answers,meta}.parquet, peak_twins.parquet and
           build/merge/features_t1_AB.parquet from the source when absent; runs the isomer stage with --cut share on
           <source>/formula_to_isomer/tier<T>/formula_rank into build/formula_to_isomer/tier<T>/formula_to_isomer; writes
           the hide files (recall.prepare)
  tier0    fit.py (a, lambda; cross-fitted; weights.py untouched), then recall's stages and reading for the tier-0 runs
  caches   cosine_cache.py for both tiers' new candidates
  tier1    fit.py --fit ranker (the ranking stage's tier 1 of the day), then every run's stages and the reading
  compare  the refit readings against the committed fixed-cut readings (pipeline/results/isomer_rank/recall_t{1,2}.csv),
           paired by molecule: refit_share.json and the summary it prints
  folds    the same comparison as `external` on the four evaluation datasets that have folds (Enveda natural products,
           TIMS Bench plant standards, Public natural products, GNPS timsTOF stress), over their molecules of folds 0
           to 4: refit_share_folds.json. --datasets and --tiers choose (tier 1 on the GNPS set is about an hour)
  external the decision reading, once: the two CASMI evaluation datasets (the external-check fold), the cut by share
           with the refitted weights against the evaluation run's own outputs (the fixed cut, the shipped weights), with
           the library off and with the query's own library twins hidden (the board-like condition of
           pipeline/results/evaluation/pipeline_readings.md). Tier 1 under the twins condition is tier 0's promoted
           candidates followed by tier 1's library-off order, as that page assembles it. Writes
           refit_share_external.json and refuses to run twice (--again overrides). Needs --runs and --evaluation

The fits and readings go to pipeline/results/formula_to_isomer/refit_share/ (fit.json, fit_tier1.json,
recall_t{1,2}.{csv,json}, recall.md); nothing under pipeline/results/isomer_rank/ or pipeline/isomer_rank/weights.py is
written. Tier 1 is read without its held-out slice, as everywhere (the machinery filters and refuses it).
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.formula_to_isomer import RESULTS, ROOT  # noqa: E402
from pipeline.formula_to_isomer import posterior as post  # noqa: E402
from pipeline.formula_to_isomer.index import git_commit  # noqa: E402

OUT = RESULTS / "refit_share"
FIXED = ROOT / "pipeline" / "results" / "isomer_rank"  # the committed readings of the fixed cut
COPIES = [f"benchmark/tier{t}_{k}.parquet" for t in (1, 2) for k in ("queries", "answers", "meta")] + ["benchmark/peak_twins.parquet", "merge/features_t1_AB.parquet"]
CUT = 25


def guard() -> None:
    """Refuse a checkout whose dev chain is the fixed cut's: the machinery would overwrite its candidates and readings."""
    for t in (1, 2):
        rec = ROOT / "build" / "formula_to_isomer" / f"tier{t}" / "formula_to_isomer" / "record.json"
        if rec.exists() and json.loads(rec.read_text())["config"].get("rule") != "share":
            raise SystemExit(f"{rec.parent} holds the fixed cut's candidates: run this test in a checkout of its own, with --source naming that build tree")


def prepare(a) -> None:
    from pipeline.formula_to_isomer import stage as isomer
    from pipeline.isomer_rank import recall
    src = Path(a.source)
    for rel in COPIES:
        dst = ROOT / "build" / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / rel, dst)
            print(f"copied {rel}", flush=True)
    for t in (1, 2):
        isomer.run(src / "formula_to_isomer" / f"tier{t}" / "formula_rank", ROOT / "build" / "formula_to_isomer" / f"tier{t}" / "formula_to_isomer",
                   index=src / "formula_to_isomer" / "index", rule="share")
        recall.prepare(t, src / "isomer_rank" / "reference")


def fit(tier: int) -> None:
    """pipeline/isomer_rank/fit.py's own main, its record written under OUT and weights.py left alone."""
    from pipeline.isomer_rank import fit as F
    OUT.mkdir(parents=True, exist_ok=True)
    mix = OUT / "documentation_mix.json"
    shutil.copyfile(F.RESULTS / "documentation_mix.json", mix)  # the fit reads its mix beside its record
    results, argv = F.RESULTS, sys.argv
    try:
        F.RESULTS = OUT
        sys.argv = ["fit.py", "--no-weights-py", "--fit", "ranker" if tier == 1 else "formula-only"]  # tier 1: the set `ranker`; tier 0: `formula-only`
        F.main()
    finally:
        F.RESULTS, sys.argv = results, argv
        mix.unlink(missing_ok=True)


def readings(a, runs) -> None:
    from pipeline.isomer_rank import recall
    ref = Path(a.source) / "isomer_rank" / "reference"
    for t in (1, 2):
        timing = recall.stages(t, ref, runs)
        path = recall.dev_dir(t) / "stages.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        path.write_text(json.dumps({**old, **timing}, indent=1) + "\n")
        recall.read(t, OUT, ref, runs)
    recall.render(OUT)


def tier0(a) -> None:
    from pipeline.isomer_rank import recall
    fit(0)
    readings(a, recall.TIER0_RUNS)


def caches(a) -> None:
    from pipeline.isomer_rank import cosine_cache
    for t in a.tiers:
        cosine_cache.build(t, ranker=Path(a.source) / "isomer_rank" / "ranker" / "final30.pt", threads=a.threads, processes=a.processes)


def tier1(a) -> None:
    from pipeline.isomer_rank import recall
    fit(1)
    readings(a, tuple(recall.RUNS))


def rr(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(np.isfinite(p) & (p <= CUT), 1.0 / np.where(np.isfinite(p), p, 1.0), 0.0)


def compare(_a) -> None:
    rng = np.random.default_rng(0)
    record = {"what": "the cut by share with the ranking weights fitted on its lists, against the fixed cut of 20 with its own: the dev tiers, paired by molecule",
              "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "A": post.A, "min_share": post.MIN_SHARE, "top_share": post.TOP_SHARE,
              "fixed": str(FIXED.relative_to(ROOT)), "share": str(OUT.relative_to(ROOT)), "cut": CUT, "sets": {}, "weights": {}}
    for name, path in (("fit.json", "tier_0"), ("fit_tier1.json", "tier_1")):
        if (OUT / name).exists():
            f, s = json.loads((FIXED / name).read_text())["shipped"], json.loads((OUT / name).read_text())["shipped"]
            record["weights"][path] = {"fixed": {k: f[k] for k in ("a", "lambda", "b") if k in f}, "share": {k: s[k] for k in ("a", "lambda", "b") if k in s},
                                       "molecules": {"fixed": f["molecules"], "share": s["molecules"]}}
    for t in (1, 2):
        f = pd.read_csv(FIXED / f"recall_t{t}.csv", low_memory=False).set_index("molecule_id")
        s = pd.read_csv(OUT / f"recall_t{t}.csv", low_memory=False).set_index("molecule_id")
        if set(f.index) != set(s.index):
            raise RuntimeError(f"tier {t}: the two readings do not hold the same molecules")
        s = s.loc[f.index]
        sets = ({"tier2_all": np.ones(len(f), bool)} if t == 2 else
                {"tier1_test_like": (f["set"] == "tier1_test_like").to_numpy(), "tier1_gnps_in_a_database": (f["set"] == "tier1_gnps_in_a_database").to_numpy(),
                 "tier1_gnps_A": ((f["set"] == "tier1_gnps_in_a_database") & (f.would_be.astype(str) == "A")).to_numpy(),
                 "tier1_gnps_B": ((f["set"] == "tier1_gnps_in_a_database") & (f.would_be.astype(str) == "B")).to_numpy(), "tier1_all": np.ones(len(f), bool)})
        runs = [c[len("place_"):] for c in s.columns if c.startswith("place_") and c in f.columns]
        for name, sel in sets.items():
            entry = {"molecules": int(sel.sum()), "answer_among_candidates": {"fixed": round(float(f.among_candidates[sel].astype(bool).mean()), 4),
                                                                              "share": round(float(s.among_candidates[sel].astype(bool).mean()), 4)}, "readings": {}}
            for run in runs:
                pf, ps = f[f"place_{run}"].to_numpy(float)[sel], s[f"place_{run}"].to_numpy(float)[sel]
                if name.startswith("tier1") and t == 1:  # the GNPS uploads in no database are misses by definition, as on the recall page
                    miss = f.miss_by_definition.astype(bool).to_numpy()[sel] if "miss_by_definition" in f.columns else np.zeros(sel.sum(), bool)
                    pf, ps = np.where(miss, np.nan, pf), np.where(miss, np.nan, ps)
                x, y = rr(pf), rr(ps)
                i = rng.integers(0, len(x), (2000, len(x)))
                d = (y[i] - x[i]).mean(1)
                entry["readings"][run] = {"fixed_mrr@25": round(float(x.mean()), 4), "share_mrr@25": round(float(y.mean()), 4), "difference": round(float((y - x).mean()), 4),
                                          "interval_95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                                          "fixed_hit@1": round(float((pf == 1).mean()), 4), "share_hit@1": round(float((ps == 1).mean()), 4),
                                          "fixed_hit@25": round(float((pf <= CUT).mean()), 4), "share_hit@25": round(float((ps <= CUT).mean()), 4),
                                          "molecules_higher": int((y > x).sum()), "molecules_lower": int((y < x).sum())}
            record["sets"][name] = entry
    (RESULTS / "refit_share.json").write_text(json.dumps(record, indent=1) + "\n")
    print("weights:", json.dumps(record["weights"]))
    for name, e in record["sets"].items():
        print(f"{name} ({e['molecules']:,}; answer among the candidates {e['answer_among_candidates']['fixed']:.1%} -> {e['answer_among_candidates']['share']:.1%})")
        for run, r in e["readings"].items():
            print(f"   {run:16s} MRR@25 {r['fixed_mrr@25']:.3f} -> {r['share_mrr@25']:.3f}  {r['difference']:+.4f} [{r['interval_95'][0]:+.4f}, {r['interval_95'][1]:+.4f}]   "
                  f"hit@1 {r['fixed_hit@1']:.1%} -> {r['share_hit@1']:.1%}   hit@25 {r['fixed_hit@25']:.1%} -> {r['share_hit@25']:.1%}   higher/lower {r['molecules_higher']}/{r['molecules_lower']}")


EXTERNAL = ("casmi2022_transfer", "casmi2017")
RULE = ("Written before the reading. The cut by share becomes the isomer stage's default if, with the weights fitted on its lists: (1) no dev set's reading "
        "(refit_share.json) is lower with a 95 % interval below zero; (2) on CASMI 2022, with the twins hidden, neither tier's MRR@25 is lower with a 95 % interval "
        "below zero. A gain is not required on CASMI 2022: its fixed cut already hands on the answer's formula for 95.9 % of the molecules, so the cut has little "
        "to add there, and it hands on fewer candidates.")


def places(ranked: pd.DataFrame, accepted: pd.DataFrame, cases: list) -> np.ndarray:
    first = ranked.merge(accepted, on=["molecule_id", "key"], how="inner").groupby("molecule_id")["rank"].min()
    return first.reindex(cases).to_numpy(float)


def assembled(t0_twins: pd.DataFrame, t1_nolib: pd.DataFrame) -> pd.DataFrame:
    """Tier 1 under the twins condition: tier 0's promoted candidates of that condition, in their order, then tier 1's
    library-off order without them (the library rule does not depend on the tier)."""
    pro = t0_twins[t0_twins.promoted].sort_values(["molecule_id", "rank"])[["molecule_id", "key"]]
    rest = t1_nolib.sort_values(["molecule_id", "rank"])[["molecule_id", "key"]]
    rest = rest.merge(pro.assign(promoted=True), on=["molecule_id", "key"], how="left")
    both = pd.concat([pro, rest[rest.promoted.isna()][["molecule_id", "key"]]], keys=[0, 1]).reset_index(level=0).rename(columns={"level_0": "part"})
    both = both.sort_values(["molecule_id", "part"], kind="stable")
    both["rank"] = both.groupby("molecule_id").cumcount() + 1
    return both[["molecule_id", "rank", "key"]]


def evaluation(a, datasets, external: bool, out_json: Path, build: Path, what: str, tiers=(0, 1)) -> None:
    """The cut by share with the weights fitted on its lists, against the evaluation run's own outputs (the fixed cut
    with the weights shipped until 12 November 2026), per evaluation dataset: library off and twins hidden, both tiers."""
    import pyarrow.parquet as pq
    from pipeline.evaluation import catalog
    from pipeline.formula_to_isomer import stage as isomer
    from pipeline.isomer_rank import recall, score, stage as rank
    dev_weights = recall.dev_dir(1) / recall.RANKER_WEIGHTS
    if not (RESULTS / "refit_share.json").exists() or not dev_weights.exists():
        raise SystemExit("run tier0, tier1 and compare first")
    src, runs = Path(a.source), Path(a.runs)
    w0 = json.loads((OUT / "fit.json").read_text())["shipped"]
    # tier 1's weights fitted on every molecule of the fit: the fit's record when it is written, else the dev weights file, whose molecules outside
    # the fit's sets (fold -1) carry exactly those weights
    if (OUT / "fit_tier1.json").exists():
        w1, w1_source = json.loads((OUT / "fit_tier1.json").read_text())["shipped"], "refit_share/fit_tier1.json"
    else:
        w = pd.read_parquet(dev_weights)
        w = w[w.fold < 0][["a", "lambda", "b"]].drop_duplicates()
        if len(w) != 1:
            raise SystemExit(f"{dev_weights} does not hold one set of weights fitted on every molecule")
        w1, w1_source = {k: float(w[k].iloc[0]) for k in ("a", "lambda", "b")}, f"{dev_weights.name} (the molecules outside the fit's sets)"
    record = json.loads(out_json.read_text()) if out_json.exists() and not external else {"datasets": {}}
    record.update({"what": what, "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "A": post.A, "min_share": post.MIN_SHARE,
                   "molecules_read": "every molecule of the dataset's primary denominator" if external else "the molecules of folds 0 to 4; the external-check fold is not read",
                   "weights": {"share_tier_0": {k: w0[k] for k in ("a", "lambda")}, "share_tier_1": {k: w1[k] for k in ("a", "lambda", "b")}, "share_tier_1_read_from": w1_source,
                               "fixed": "the weights shipped until 12 November 2026 (tier 0: a 3.6447, lambda 0.093; tier 1: a 1.5915, lambda 0.0119, b 24.4288)"}})
    if external:
        record["rule"] = RULE
    rng = np.random.default_rng(0)
    read = lambda d, cols=("molecule_id", "rank", "key", "promoted"): pq.read_table(d / "ranked.parquet", columns=list(cols)).to_pandas()  # noqa: E731
    for ds in datasets:
        base, out = runs / ds / "up_to_3_spectra", build / ds
        log = lambda m: print(f"[{ds}] {m}", flush=True)  # noqa: E731
        if not (out / "formula_to_isomer" / "record.json").exists():
            isomer.run(base / "formula_rank", out / "formula_to_isomer", index=src / "formula_to_isomer" / "index", rule="share", log=log)
        mols = pq.read_table(out / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id"]).column(0).to_pylist()
        for name, w in (("weights_t0", {"a": w0["a"], "lambda": w0["lambda"]}), ("weights_t1", {"a": w1["a"], "lambda": w1["lambda"], "b": w1["b"]})):
            pd.DataFrame({"molecule_id": mols, **w, "q": score.Q}).to_parquet(out / f"{name}.parquet", index=False)
        ref = src / "isomer_rank" / "reference"
        done = lambda name: (out / name / "record.json").exists()  # noqa: E731
        if not done("isomer_rank_t0_nolib"):
            rank.run(out / "formula_to_isomer", base / "spectra", out / "isomer_rank_t0_nolib", reference=None, weights=out / "weights_t0.parquet", log=log)
        if not done("isomer_rank_t0_twins"):
            rank.run(out / "formula_to_isomer", base / "spectra", out / "isomer_rank_t0_twins", reference=ref, hide=base / "hide_twins.parquet", weights=out / "weights_t0.parquet", log=log)
        if 1 in tiers and not done("isomer_rank_t1_nolib"):
            rank.run(out / "formula_to_isomer", base / "spectra", out / "isomer_rank_t1_nolib", reference=None, weights=out / "weights_t1.parquet",
                     ranker=src / "isomer_rank" / "ranker" / "final30.pt", threads=a.threads, processes=a.processes, log=log)
        pop = catalog.population(ds, a.evaluation)
        pop = pop[pop.in_primary_denominator].sort_values("case_id")
        if not external:
            pop = pop[pop.fold.astype(str) != "external_check"]
        cases = pop.case_id.tolist()
        reachable = pop.structure_availability.eq("independently_available").to_numpy()
        never_seen = ~(pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)).to_numpy()
        accepted = catalog.answers(ds, a.evaluation)[["case_id", "metric_key"]].drop_duplicates().rename(columns={"case_id": "molecule_id", "metric_key": "key"})
        with_t1 = done("isomer_rank_t1_nolib")
        side = {}
        for lab, d in (("fixed", base), ("share", out)):
            t0n, t0t = read(d / "isomer_rank_t0_nolib"), read(d / "isomer_rank_t0_twins")
            side[lab] = {"t0_nolib": places(t0n, accepted, cases), "t0_twins": places(t0t, accepted, cases)}
            if with_t1:
                t1n = read(d / "isomer_rank_t1_nolib")
                side[lab].update({"t1_nolib": places(t1n, accepted, cases), "t1_twins": places(assembled(t0t, t1n), accepted, cases)})
            for k in ("t0_twins", "t1_twins"):  # board-like: a molecule whose structure only the libraries hold is a miss
                if k in side[lab]:
                    side[lab][k] = np.where(reachable, side[lab][k], np.nan)
        cand = {lab: pq.read_table(d / "formula_to_isomer" / "candidates.parquet", columns=["molecule_id", "key"]).to_pandas().merge(accepted, on=["molecule_id", "key"]).molecule_id.unique()
                for lab, d in (("fixed", base), ("share", out))}
        entry = {"molecules": len(cases), "never_seen_by_the_ranker": int(never_seen.sum()), "reachable": int(reachable.sum()),
                 "answer_among_candidates": {lab: round(float(np.isin(cases, cand[lab]).mean()), 4) for lab in cand}, "readings": {}}
        for run in side["fixed"]:
            for tag, sel in (("all", np.ones(len(cases), bool)), ("never_seen_by_the_ranker", never_seen)):
                if not sel.any():
                    continue
                pf, ps = side["fixed"][run][sel], side["share"][run][sel]
                x, y = rr(pf), rr(ps)
                i = rng.integers(0, len(x), (2000, len(x)))
                d_ = (y[i] - x[i]).mean(1)
                entry["readings"].setdefault(run, {})[tag] = {
                    "molecules": int(sel.sum()), "fixed_mrr@25": round(float(x.mean()), 4), "share_mrr@25": round(float(y.mean()), 4), "difference": round(float((y - x).mean()), 4),
                    "interval_95": [round(float(np.percentile(d_, 2.5)), 4), round(float(np.percentile(d_, 97.5)), 4)],
                    "fixed_hit@25": round(float((pf <= CUT).mean()), 4), "share_hit@25": round(float((ps <= CUT).mean()), 4),
                    "molecules_higher": int((y > x).sum()), "molecules_lower": int((y < x).sum())}
        mf = pq.read_table(base / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id", "n_candidates"]).to_pandas().set_index("molecule_id").n_candidates
        ms = pq.read_table(out / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id", "n_candidates"]).to_pandas().set_index("molecule_id").n_candidates
        entry["candidates_mean"] = {"fixed": round(float(mf.reindex(cases).fillna(0).mean()), 1), "share": round(float(ms.reindex(cases).fillna(0).mean()), 1)}
        record["datasets"][ds] = entry
        for run, v in entry["readings"].items():
            r = v["all"]
            log(f"{run:9s} MRR@25 {r['fixed_mrr@25']:.3f} -> {r['share_mrr@25']:.3f}  {r['difference']:+.4f} [{r['interval_95'][0]:+.4f}, {r['interval_95'][1]:+.4f}]  "
                f"hit@25 {r['fixed_hit@25']:.1%} -> {r['share_hit@25']:.1%}  higher/lower {r['molecules_higher']}/{r['molecules_lower']}")
        out_json.write_text(json.dumps(record, indent=1) + "\n")


FOLDS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")


def folds(a) -> None:
    evaluation(a, a.datasets or FOLDS, False, RESULTS / "refit_share_folds.json", ROOT / "build" / "formula_to_isomer" / "refit_share_folds",
               "the cut by share with the weights fitted on its lists against the fixed cut with its weights, on the evaluation datasets' folds 0 to 4", tuple(a.tiers))


def external(a) -> None:
    out_json = RESULTS / "refit_share_external.json"
    if out_json.exists() and not a.again:
        raise SystemExit(f"{out_json} exists: the decision reading was made already; --again overrides")
    evaluation(a, EXTERNAL, True, out_json, ROOT / "build" / "formula_to_isomer" / "refit_share_external",
               "the decision reading of the cut by share: the external-check datasets, the cut by share with the weights fitted on its lists against the fixed cut with the shipped weights")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["prepare", "tier0", "caches", "tier1", "compare", "folds", "external"])
    ap.add_argument("--datasets", nargs="+", default=None, choices=FOLDS, help="folds: the datasets (default: the four)")
    ap.add_argument("--runs", default=None, help="external: the evaluation runs (the main checkout's build/evaluation_runs)")
    ap.add_argument("--evaluation", default=None, help="external: the evaluation build's root (the main checkout's build/evaluation)")
    ap.add_argument("--again", action="store_true", help="external: read although the record exists")
    ap.add_argument("--source", default=None, help="the build tree of the fixed cut's chain (the main checkout's build/)")
    ap.add_argument("--tiers", nargs="+", type=int, default=None, choices=(0, 1, 2), help="caches: the dev tiers (default 1 2); folds: the ranking tiers (default 0 1)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--processes", type=int, default=12)
    a = ap.parse_args()
    if a.command != "compare":
        if a.source is None:
            ap.error("--source is required")
        if Path(a.source).resolve() == (ROOT / "build").resolve():
            raise SystemExit("--source is this checkout's own build/: the test needs a checkout of its own")
        guard()
    if a.command in ("folds", "external") and (a.runs is None or a.evaluation is None):
        ap.error(f"{a.command} needs --runs and --evaluation")
    a.tiers = a.tiers or ([1, 2] if a.command == "caches" else [0, 1])
    {"prepare": prepare, "tier0": tier0, "caches": caches, "tier1": tier1, "compare": compare, "folds": folds, "external": external}[a.command](a)


if __name__ == "__main__":
    main()
