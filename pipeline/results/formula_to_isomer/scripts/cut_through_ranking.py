"""The cut by share read through the ranking stage: with as many candidates handed on as the fixed cut of 20, does the
answer land higher, lower or in the same place? The lookup's own reading (posterior_cut.py) says how often the answer's
formula is handed on; this one says what the ranking stage, unchanged, makes of the new candidates.

  .venv/bin/python -I pipeline/results/formula_to_isomer/scripts/cut_through_ranking.py [--datasets D ...] [--tiers 0 1]
      [--out build/formula_to_isomer/cut_share] [--runs build/evaluation_runs] [--evaluation build/evaluation]
      [--index build/formula_to_isomer/index] [--ranker build/isomer_rank/ranker/final30.pt] [--processes 16]

Per dataset: the isomer stage with --cut share on the evaluation run's scores (<runs>/<dataset>/<view>/formula_rank),
then the ranking stage on its candidates with the library off, under each tier. The fixed cut's side is the evaluation
run's own outputs (isomer_rank_t0_nolib, isomer_rank_t1_nolib), written by
pipeline/results/evaluation/scripts/pipeline_readings.py. The place of the first accepted answer among the 100 the
ranking stage keeps, both ways, over the molecules of folds 0 to 4; the external-check fold is not read. Tier 1 is
also read over the molecules the archived ranker was not trained on (the evaluation page's definition).

Writes pipeline/results/formula_to_isomer/cut_through_ranking.json (a dataset and tier already in it are kept unless
named again) and the stages' outputs under --out.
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

from pipeline.evaluation import BUILD as EVALUATION  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.formula_to_isomer import BUILD, INDEX_DIR, RESULTS, ROOT  # noqa: E402
from pipeline.formula_to_isomer import posterior as post  # noqa: E402
from pipeline.formula_to_isomer.index import git_commit  # noqa: E402

VIEW = "up_to_3_spectra"
DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
CUT = 25
RECORD = RESULTS / "cut_through_ranking.json"


def places(ranked_dir: Path, accepted: pd.DataFrame, cases: list[str]) -> np.ndarray:
    """The place of the first accepted answer per case among the ranked candidates kept (NaN: not among them)."""
    r = pq.read_table(ranked_dir / "ranked.parquet", columns=["molecule_id", "rank", "key"]).to_pandas()
    first = r.merge(accepted, on=["molecule_id", "key"], how="inner").groupby("molecule_id")["rank"].min()
    return first.reindex(cases).to_numpy(float)


def rr(p: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(p) & (p <= CUT), 1.0 / np.where(np.isfinite(p), p, 1.0), 0.0)


def reading(fixed: np.ndarray, share: np.ndarray, rng) -> dict:
    a, b = rr(fixed), rr(share)
    i = rng.integers(0, len(a), (2000, len(a)))
    d = (b[i] - a[i]).mean(1)
    side = lambda p: {"mrr@25": round(float(rr(p).mean()), 4), **{f"hit@{k}": round(float((p <= k).mean()), 4) for k in (1, 5, 25, 100)}}  # noqa: E731
    return {"molecules": int(len(a)), "fixed_20": side(fixed), "share": side(share), "mrr_share_minus_fixed": round(float((b - a).mean()), 4),
            "interval_95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
            "molecules_higher": int((b > a).sum()), "molecules_lower": int((b < a).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--tiers", nargs="+", type=int, default=[0, 1], choices=(0, 1))
    ap.add_argument("--view", default=VIEW)
    ap.add_argument("--out", default=str(BUILD / "cut_share"))
    ap.add_argument("--runs", default=str(ROOT / "build" / "evaluation_runs"))
    ap.add_argument("--evaluation", default=str(EVALUATION))
    ap.add_argument("--index", default=str(INDEX_DIR))
    ap.add_argument("--ranker", default=None, help="tier 1's checkpoint (default: the ranking stage's)")
    ap.add_argument("--processes", type=int, default=16)
    a = ap.parse_args()
    from pipeline.formula_to_isomer import stage as isomer
    from pipeline.isomer_rank import stage as rank
    record = json.loads(RECORD.read_text()) if RECORD.exists() else {"readings": {}}
    record.update({"what": "the cut by share against the fixed cut of 20, through the ranking stage with the library off; folds 0 to 4",
                   "date": datetime.date.today().isoformat(), "git_commit": git_commit(), "view": a.view, "A": post.A, "min_share": post.MIN_SHARE, "top_share": post.TOP_SHARE,
                   "evaluation_build": catalog.index(a.evaluation)["current"]})
    rng = np.random.default_rng(0)
    for ds in a.datasets:
        base, out = Path(a.runs) / ds / a.view, Path(a.out) / ds / a.view
        log = lambda s: print(f"[{ds}] {s}", flush=True)  # noqa: E731
        if not (out / "formula_to_isomer" / "record.json").exists():
            isomer.run(base / "formula_rank", out / "formula_to_isomer", index=a.index, rule="share", log=log)
        pop = catalog.population(ds, a.evaluation)
        pop = pop[pop.in_primary_denominator & (pop.fold.astype(str) != "external_check")].sort_values("case_id")
        cases = pop.case_id.tolist()
        never_seen = ~(pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)).to_numpy()
        accepted = catalog.answers(ds, a.evaluation)[["case_id", "metric_key"]].drop_duplicates().rename(columns={"case_id": "molecule_id", "metric_key": "key"})
        mf = pq.read_table(base / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id", "n_candidates"]).to_pandas().set_index("molecule_id")
        ms = pq.read_table(out / "formula_to_isomer" / "molecules.parquet", columns=["molecule_id", "n_candidates"]).to_pandas().set_index("molecule_id")
        entry = record["readings"].setdefault(ds, {})
        entry["molecules"] = len(cases)
        entry["candidates_mean"] = {"fixed_20": round(float(mf.n_candidates.reindex(cases).fillna(0).mean()), 1), "share": round(float(ms.n_candidates.reindex(cases).fillna(0).mean()), 1)}
        for tier in a.tiers:
            o = out / f"isomer_rank_t{tier}_nolib"
            t0 = time.time()
            if not (o / "record.json").exists():
                kw = {} if a.ranker is None else {"ranker": a.ranker}
                rank.run(out / "formula_to_isomer", base / "spectra", o, reference=None, weights="ranker" if tier == 1 else "formula-only", log=log, threads=a.processes, processes=a.processes, **kw)
            fixed, share = places(base / f"isomer_rank_t{tier}_nolib", accepted, cases), places(o, accepted, cases)
            entry[f"tier_{tier}"] = {"all": reading(fixed, share, rng), "seconds": round(time.time() - t0, 1)}
            if tier == 1:
                entry["tier_1"]["never_seen_by_the_ranker"] = reading(fixed[never_seen], share[never_seen], rng) if never_seen.sum() >= 20 else None
            r = entry[f"tier_{tier}"]["all"]
            log(f"tier {tier}: MRR@25 {r['fixed_20']['mrr@25']:.3f} -> {r['share']['mrr@25']:.3f} ({r['mrr_share_minus_fixed']:+.4f} {r['interval_95']}); "
                f"hit@25 {r['fixed_20']['hit@25']:.3f} -> {r['share']['hit@25']:.3f}; hit@100 {r['fixed_20']['hit@100']:.3f} -> {r['share']['hit@100']:.3f}")
        RECORD.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
