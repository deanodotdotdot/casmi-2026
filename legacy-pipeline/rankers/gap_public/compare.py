"""Score the public notebook's lists on our dev molecules and compare them with the champion's class-2 reading
(gap-public).

Their lists: a submission.csv downloaded from our private replay kernel, scored with the competition's scorer
(benchmark.scorer.rank_submission) against build/benchmark/tier1_answers.parquet (filtered to the run's molecules at
read time; no final-slice row is loaded). Ours: the champion's recorded per-molecule ranks, groups class2_A and
class2_B of its evaluation record (the ordinary tables: the molecule's own reference spectra hidden, the answer a
library structure). MRR@25, hit@1 and hit@25 over all molecules, by would-be tier, by refs == "0" against the rest and
by slice; the paired difference theirs - ours with a bootstrap over molecules (2,000 resamples, seed 0); the four
first-place counts.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/gap_public/compare.py \
      SUBMISSION.csv OUT_DIR [--ids-from SAMPLE.csv]
writes OUT_DIR/compare.json, OUT_DIR/compare.md and OUT_DIR/per_molecule.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", "/home/dean/mass-spec"))
ANSWERS = INPUT / "build/benchmark/tier1_answers.parquet"
WOULD_BE = INPUT / "build/merge/features_t1_AB.parquet"
CHAMPION = INPUT / ("build/lab/stage-store/objects/ac5658eb60c3ca0d1c2d9fde65af255c2f648a3dcda136ca5bf6a8d5a637ef26/"
                    "outputs/evaluation/result.json")
FOLDS = ROOT / "results/gap/crossfit/folds.json"
N_BOOT, SEED, K = 2000, 0, 25


def rr_at(rank: np.ndarray) -> np.ndarray:
    rank = np.asarray(rank, float)
    return np.where((rank >= 1) & (rank <= K), 1.0 / np.where(rank > 0, rank, 1), 0.0)


def reading(rank: np.ndarray) -> dict:
    rank = np.asarray(rank)
    return {"n": int(len(rank)), "mrr25": round(float(rr_at(rank).mean()), 4) if len(rank) else None,
            "hit1": round(float((rank == 1).mean()), 4) if len(rank) else None,
            "hit25": round(float(((rank >= 1) & (rank <= K)).mean()), 4) if len(rank) else None}


def paired(theirs: np.ndarray, ours: np.ndarray) -> dict:
    d = rr_at(theirs) - rr_at(ours)
    if not len(d):
        return {"n": 0}
    rng = np.random.default_rng(SEED)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return {"n": int(len(d)), "difference": round(float(d.mean()), 4),
            "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
            "share_positive": round(float((boots > 0).mean()), 4)}


def counts(theirs: np.ndarray, ours: np.ndarray) -> dict:
    t1, o1 = theirs == 1, ours == 1
    t25, o25 = (theirs >= 1) & (theirs <= K), (ours >= 1) & (ours <= K)
    return {"both_first": int((t1 & o1).sum()), "theirs_first_ours_not": int((t1 & ~o1).sum()),
            "ours_first_theirs_not": int((o1 & ~t1).sum()), "neither_within_25": int((~t25 & ~o25).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("out")
    ap.add_argument("--ids-from", help="sample_submission.csv of the run (default: the 609 ids of folds.json)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from benchmark.scorer import rank_submission, read_submission  # noqa: F401
    from rankers.realistic import final_mask

    ids = sorted(pd.read_csv(a.ids_from, dtype=str)["molecule_id"]) if a.ids_from else sorted(json.loads(FOLDS.read_text())["fold"])
    assert set(ids) <= set(json.loads(FOLDS.read_text())["fold"]) and not final_mask(ids).any()
    ans = pq.read_table(ANSWERS, filters=[("molecule_id", "in", ids)]).to_pandas()
    wb = pq.read_table(WOULD_BE, columns=["molecule_id", "would_be"], filters=[("molecule_id", "in", ids)]).to_pandas()
    ans["would_be"] = ans["molecule_id"].map(wb.drop_duplicates("molecule_id").set_index("molecule_id")["would_be"].astype(str))
    ans = ans.set_index("molecule_id").loc[ids].reset_index()
    assert ans["would_be"].isin(["A", "B"]).all()

    sub = pd.read_csv(a.submission, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"] and sorted(sub["molecule_id"]) == ids, "the lists do not cover the run's molecules"
    per = rank_submission(sub, ans[["molecule_id", "smiles"]], processes=len(os.sched_getaffinity(0)))
    their = per.set_index("molecule_id")["rank"].reindex(ids).astype(int)

    champ = json.loads(CHAMPION.read_text())["per_molecule"]
    ours = {r["molecule_id"]: int(r["candidate_rank"]) for g in ("class2_A", "class2_B") for r in champ[g]}
    grp = {r["molecule_id"]: g for g in ("class2_A", "class2_B") for r in champ[g]}
    assert all(m in ours for m in ids)
    assert all(grp[m] == f"class2_{w}" for m, w in zip(ans["molecule_id"], ans["would_be"])), "would-be tier differs from the champion's group"
    our = pd.Series({m: ours[m] for m in ids}).reindex(ids)

    t, o = their.to_numpy(), our.to_numpy()
    groups = {"all": np.ones(len(ids), bool)}
    for w in ("A", "B"):
        groups[f"would-be {w}"] = (ans["would_be"] == w).to_numpy()
    groups['refs == "0"'] = (ans["refs"] == "0").to_numpy()
    groups['refs != "0"'] = (ans["refs"] != "0").to_numpy()
    for w in ("A", "B"):
        groups[f'would-be {w}, refs == "0"'] = ((ans["would_be"] == w) & (ans["refs"] == "0")).to_numpy()
        groups[f'would-be {w}, refs != "0"'] = ((ans["would_be"] == w) & (ans["refs"] != "0")).to_numpy()
    for s in sorted(ans["slice"].unique()):
        groups[f"slice {s}"] = (ans["slice"] == s).to_numpy()
    res = {}
    for name, m in groups.items():
        res[name] = {"theirs": reading(t[m]), "ours": reading(o[m]), "theirs_minus_ours": paired(t[m], o[m]),
                     "counts": counts(t[m], o[m])}

    first = sub.set_index("molecule_id")["smiles"].reindex(ids).str.split(";").str[0]
    table = pd.DataFrame({"molecule_id": ids, "would_be": ans["would_be"].to_numpy(), "refs": ans["refs"].to_numpy(),
                          "slice": ans["slice"].to_numpy(), "their_rank": [r if r > 0 else None for r in t],
                          "our_rank": [r if r > 0 else None for r in o], "their_first_smiles": first.to_numpy()})
    table["their_rank"] = table["their_rank"].astype("Int64")
    table["our_rank"] = table["our_rank"].astype("Int64")
    table.to_csv(out / "per_molecule.csv", index=False)

    def where(r):
        r = np.asarray(r)
        return {"1": int((r == 1).sum()), "2-5": int(((r >= 2) & (r <= 5)).sum()), "6-25": int(((r >= 6) & (r <= K)).sum()),
                "beyond 25 or absent": int(((r == 0) | (r > K)).sum())}
    t1, o1 = t == 1, o == 1
    ftop = per.set_index("molecule_id")["formula_top1"].reindex(ids).to_numpy(bool)
    first_place = {
        "theirs_first_ours_not": {"n": int((t1 & ~o1).sum()), "our_rank": where(o[t1 & ~o1])},
        "ours_first_theirs_not": {"n": int((o1 & ~t1).sum()), "their_rank": where(t[o1 & ~t1]),
                                  "their_first_has_answer_composition": int((ftop & o1 & ~t1).sum())},
        "their_misses_at_1": {"n": int((~t1).sum()), "their_first_has_answer_composition": int((ftop & ~t1).sum())},
    }
    doc = {
        "what": "the public notebook's lists on our GLACIER-clean would-be A and B dev molecules against the champion's class-2 reading",
        "theirs": {"submission": a.submission, "scorer": "benchmark.scorer.rank_submission", "answers": str(ANSWERS)},
        "ours": {"record": str(CHAMPION), "groups": ["class2_A", "class2_B"], "rank": "candidate_rank (0 = absent); MRR@25 counts ranks 1-25"},
        "bootstrap": {"resamples": N_BOOT, "seed": SEED, "unit": "molecule", "statistic": "mean of rr@25(theirs) - rr@25(ours)"},
        "their_rank_beyond_list": int((t == 0).sum()), "our_rank_beyond_25": int((o > K).sum()), "our_rank_absent": int((o == 0).sum()),
        "groups": res, "first_place": first_place,
    }
    (out / "compare.json").write_text(json.dumps(doc, indent=1))

    lines = ["| group | n | theirs MRR@25 | ours MRR@25 | theirs - ours [95 %] | theirs hit@1 | ours hit@1 | theirs hit@25 | ours hit@25 | both 1st | theirs 1st only | ours 1st only | neither in 25 |",
             "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in res.items():
        p, c = r["theirs_minus_ours"], r["counts"]
        if not p.get("n"):
            continue
        lines.append(f"| {name} | {r['theirs']['n']} | {r['theirs']['mrr25']:.3f} | {r['ours']['mrr25']:.3f} | "
                     f"{p['difference']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | {r['theirs']['hit1']:.3f} | {r['ours']['hit1']:.3f} | "
                     f"{r['theirs']['hit25']:.3f} | {r['ours']['hit25']:.3f} | {c['both_first']} | {c['theirs_first_ours_not']} | "
                     f"{c['ours_first_theirs_not']} | {c['neither_within_25']} |")
    fp = first_place
    head = ["# The public notebook's lists against the champion (gap-public)", "",
            f"Theirs: `{Path(a.submission).name}` (Roman Rozen's public notebook run privately on Kaggle, `run.json`), scored with "
            "`benchmark.scorer.rank_submission` against `build/benchmark/tier1_answers.parquet`. Ours: the champion's class-2 reading "
            "(evaluation record `ac5658eb...`, groups class2_A and class2_B: the molecule's own reference spectra hidden, the answer a "
            "library structure). Theirs - ours is the paired difference in rr@25 with a bootstrap over molecules (2,000 resamples, "
            "seed 0). Written by `rankers/gap_public/compare.py`; the numbers are in `compare.json`.", "",
            "Their models were trained on Kaggle's train.parquet, which holds these molecules' spectra: their reading is optimistic and "
            "the difference is not an estimate of the board gap (`README.md`).", ""]
    tail = ["", "First places that differ:", "",
            f"- theirs first, ours not: {fp['theirs_first_ours_not']['n']} molecules; our rank there: {fp['theirs_first_ours_not']['our_rank']}",
            f"- ours first, theirs not: {fp['ours_first_theirs_not']['n']} molecules; their rank there: {fp['ours_first_theirs_not']['their_rank']}; "
            f"their first guess has the answer's heavy-atom composition in {fp['ours_first_theirs_not']['their_first_has_answer_composition']}",
            f"- all their rank-1 misses: {fp['their_misses_at_1']['n']}; their first guess has the answer's heavy-atom composition in "
            f"{fp['their_misses_at_1']['their_first_has_answer_composition']}",
            "", f"Their list lacks the answer for {doc['their_rank_beyond_list']} molecules; ours ranks it beyond 25 for "
            f"{doc['our_rank_beyond_25']} and lacks it for {doc['our_rank_absent']}."]
    (out / "compare.md").write_text("\n".join(head + lines + tail) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
