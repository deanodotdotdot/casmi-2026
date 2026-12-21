"""gap-crossfit2: gap-crossfit with the regrouped lists' share of the class-2 weight held at the recipe's 0.2.

Question. gap-crossfit (rankers/gap_crossfit/crossfit.py) added the tier-1 dev lists to the trees' training rows and
kept the recipe's regrouped query weight 2 * W / (1 - W) = 0.5 (W = 0.2). Tier 1 has regrouped lists only for its
would-be-B molecules, so the regrouped lists' share of the class-2 weight fell from 0.196 to 0.153. With the share
restored to 0.2, does the cross-fit keep its gains on the ordinary groups and stop losing on the regrouped ones?

Design (fixed in build/lab/task.md before the run; one candidate, no second share): gap-crossfit's functions are
reused unchanged (the same population, five folds, seed 0, frames, 92 features, 720 rounds, 8 threads, the same
reading against build/quickscreen/base) with one change: in each fold's fit the regrouped lists' query weight is
2 * 0.2 / 0.8 * (plain class-2 lists / regrouped lists), counted over that fold's training rows (Reweighted below).

  python -I rankers/gap_crossfit2/crossfit2.py prep      # gap-crossfit's prep; the folds must equal its committed folds
  python -I rankers/gap_crossfit2/crossfit2.py weights   # every fold's weight and share, nothing fitted (the check before fitting)
  python -I rankers/gap_crossfit2/crossfit2.py fold K    # fit and read fold K (five processes, one per fold)
  python -I rankers/gap_crossfit2/crossfit2.py report    # results/gap/crossfit2/crossfit2.json and screen.md

Inputs are read from MASS_SPEC_INPUT_ROOT; outputs go to build/gap_crossfit2 and results/gap/crossfit2 only. The
reused functions label their records "gap-crossfit"; the report relabels what it copies.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers import quickscreen as Q  # noqa: E402
from rankers import regroup  # noqa: E402
from rankers.gap_crossfit import crossfit as C  # noqa: E402

OUT = ROOT / "build/gap_crossfit2"
RESULTS = ROOT / "results/gap/crossfit2"
FIRST = ROOT / "results/gap/crossfit"  # gap-crossfit's committed record
FIRST_BUILD = Q.INPUT.parent / "mass-spec-gap-crossfit/build/gap_crossfit"  # its per-molecule rows (not committed; read only)
SHARE = 0.2
C.OUT = OUT  # the reused functions read their module's OUT and RESULTS
LAST: dict = {}  # the weight record of the Reweighted built last in this process


class Reweighted(regroup.Augmented):
    """rankers.regroup.Augmented with the regrouped lists' query weight scaled by (plain class-2 lists / regrouped
    lists) over its own rows, so that the regrouped lists carry `share` of the class-2 weight whatever their number."""

    def weights(self, class2: float) -> np.ndarray:
        p = self.plain
        plain_w = p.weights(class2)
        n_plain = len(np.unique(p.group[p.cond == "class2"]))
        n_regrouped = len(np.unique(self.group[p.n:]))
        w = regroup.retier_weight(self.share, class2) * n_plain / n_regrouped
        weights = np.r_[plain_w, np.full(self.retier.n, w)]
        # the share as the fit sees it: one weight per query (benchmark.merge_rerank.dmatrix takes each query's first row's)
        tr = self.trained
        _, first = np.unique(self.group[tr], return_index=True)
        rows = np.flatnonzero(tr)[first]
        qw = weights[rows]
        is_regrouped = rows >= p.n
        is_class2 = np.r_[p.cond == "class2", np.zeros(self.retier.n, bool)][rows]
        share = float(qw[is_regrouped].sum() / (qw[is_regrouped].sum() + qw[is_class2].sum()))
        recipe = regroup.retier_weight(self.share, class2)
        LAST.clear()
        LAST.update({"plain_class2_lists": int(n_plain), "regrouped_lists": int(n_regrouped), "queries": int(len(rows)),
                     "regrouped_query_weight": float(w), "recipe_query_weight": float(recipe),
                     "regrouped_share_of_class2_weight": share,
                     "share_at_the_recipe_weight": float(n_regrouped * recipe / (n_regrouped * recipe + class2 * n_plain)),
                     "regrouped_share_of_all_weight": float(qw[is_regrouped].sum() / qw.sum())})
        if abs(share - self.share) > 1e-9:
            raise SystemExit(f"the regrouped lists carry {share} of the class-2 weight, not {self.share}")
        return weights


def augmented(k: int) -> Reweighted:
    """Fold k's training rows as rankers.gap_crossfit.crossfit.fold builds them (the same frames, in the same order)."""
    from labtools.stages.stack_fit import FrameTier
    meta, features = C.champion()
    if meta["retier_weight_share"] != SHARE:
        raise SystemExit(f"the recipe's share is {meta['retier_weight_share']}, the brief says {SHARE}")
    folds = json.loads((OUT / "folds.json").read_text())["fold"]
    train = {m for m, f in folds.items() if f != k}
    f = {name: pd.read_parquet(OUT / "frames" / f"{name}.parquet") for name in C.FRAMES}
    frame = pd.concat([f["t2_plain"], f["t1_plain"][f["t1_plain"].molecule_id.isin(train)]], ignore_index=True)
    rframe = pd.concat([f["t2_regrouped"], f["t1_regrouped"][f["t1_regrouped"].molecule_id.isin(train)]], ignore_index=True)
    return Reweighted(FrameTier(frame, set(frame.molecule_id), features), FrameTier(rframe, set(rframe.molecule_id), features), SHARE)


def prep(a) -> None:
    C.prep(a)
    mine, first = json.loads((OUT / "folds.json").read_text()), json.loads((FIRST / "folds.json").read_text())
    same = {key: mine[key] == first[key] for key in ("fold", "rows", "molecules", "strata_per_fold", "checks")}
    if not all(same.values()):
        raise SystemExit(f"the folds differ from gap-crossfit's committed record: {same}")
    for k in range(C.FOLDS):
        if (OUT / f"fold{k}_ids.txt").read_text().split("\n", 1)[1] != (FIRST_BUILD / f"fold{k}_ids.txt").read_text().split("\n", 1)[1]:
            raise SystemExit(f"fold {k}'s reading molecules differ from gap-crossfit's")
    Q.log("the folds, frames' row counts and checks equal gap-crossfit's committed folds.json; the reading ids equal its files")


def weights(a) -> None:
    """Every fold's regrouped weight and share over its training rows, nothing fitted (fold 0 first)."""
    from labtools.artifacts import atomic_json
    doc = {}
    for k in range(C.FOLDS):
        augmented(k).weights(2.0)
        doc[str(k)] = dict(LAST)
        Q.log(f"fold {k}: {json.dumps(LAST)}")
    atomic_json(OUT / "weights_check.json", doc)


def fold(a) -> None:
    from labtools.artifacts import atomic_json
    check = json.loads((OUT / "weights_check.json").read_text())[str(a.k)]
    regroup.Augmented = Reweighted  # the one change: C.fold builds regroup.Augmented(plain, retier, the recipe's share)
    C.fold(a)
    if LAST != check:
        raise SystemExit(f"fold {a.k}: the fit's weight record {LAST} differs from the check's {check}")
    fit = json.loads((OUT / f"fold{a.k}/fit.json").read_text())
    if round(LAST["regrouped_query_weight"], 6) not in fit["query_weight_values"] or fit["queries"] != LAST["queries"]:
        raise SystemExit(f"fold {a.k}: the fit record's query weights {fit['query_weight_values']} lack {LAST['regrouped_query_weight']}")
    atomic_json(OUT / f"fold{a.k}/weight.json", dict(LAST))


def paired(g: str, fold_of: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group g's per-molecule rows of this experiment and of gap-crossfit, both sorted by molecule id."""
    out = []
    for base in (OUT, FIRST_BUILD):
        pm = pd.concat([pd.DataFrame(json.loads((base / f"fold{k}/evaluation/result.json").read_text())["per_molecule"][g])
                        for k in range(C.FOLDS)], ignore_index=True)
        pm["molecule_id"] = pm.molecule_id.astype(str)
        out.append(pm.sort_values("molecule_id").reset_index(drop=True))
    return out[0], out[1]


def report(a) -> None:
    from labtools.artifacts import atomic_json, file_hash
    from rankers import realistic as R
    RESULTS.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "crossfit2.json").exists():
        raise SystemExit("results/gap/crossfit2/crossfit2.json exists: completed evidence is not overwritten")
    C.RESULTS = OUT / "report"  # gap-crossfit's report, written to the build directory and relabelled below
    C.report(a)
    doc = json.loads((OUT / "report/crossfit.json").read_text())
    first = json.loads((FIRST / "crossfit.json").read_text())
    doc["what"] = ("gap-crossfit2: gap-crossfit's cross-fit with the regrouped lists' query weight scaled per fold so that they carry 0.2 "
                   "of the class-2 weight, minus the quick screen's base (rankers/gap_crossfit2/crossfit2.py report; the readings by "
                   "rankers/gap_crossfit/crossfit.py report)")
    doc["weights"] = {str(k): json.loads((OUT / f"fold{k}/weight.json").read_text()) for k in range(C.FOLDS)}
    doc["weights_check_before_fitting_equals_the_fits"] = json.loads((OUT / "weights_check.json").read_text()) == doc["weights"]
    doc["folds_equal_gap_crossfit"] = json.loads((OUT / "folds.json").read_text())["fold"] == json.loads((FIRST / "folds.json").read_text())["fold"] \
        if (FIRST / "folds.json").exists() else None
    doc["gap_crossfit"] = {"record": "results/gap/crossfit/crossfit.json", "sha256": file_hash(FIRST / "crossfit.json"),
                           "groups": first["groups"], "test_like": first["test_like"], "expected_board": first["expected_board"],
                           "per_fold_delta": first["per_fold_delta"],
                           "regrouped_share_of_class2_weight": json.loads((FIRST / "supplement.json").read_text())["weight"]}
    named = ("s4_rank", "order_score", "poolstruct_np", "analogue_rank", "pop_pmid", "ranker_score")  # the columns gap-crossfit's README names
    base_gain = json.loads((Q.BASE / "fit.json").read_text())["gain_share"]

    def mean_gain(fits: dict, c: str):
        v = [f["gain_share"][c] for f in fits.values() if c in f["gain_share"]]
        return round(float(np.mean(v)), 5) if len(v) == len(fits) else None

    doc["gain_share"] = {c: {"base": base_gain.get(c), "gap_crossfit_folds_mean": mean_gain(first["fits"], c),
                             "gap_crossfit2_folds_mean": mean_gain(doc["fits"], c)} for c in named}

    # this experiment minus gap-crossfit on the same molecules (the same folds, the same base arm): paired differences
    refs = pd.read_parquet(Q.INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}
    fold_of = json.loads((OUT / "folds.json").read_text())["fold"]
    pairs, parts, zero_d = {"groups": {}, "test_like": {}}, {}, {}

    def row(d: np.ndarray) -> dict:
        return {"n": int(len(d)), "delta": round(float(d.mean()), 4), "ci95": Q.boot_mean([(d, 1.0)]), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}

    base_diff = 0.0
    for g in Q.GROUPS:
        mine, theirs = paired(g, fold_of)
        if not (mine.molecule_id == theirs.molecule_id).all():
            raise SystemExit(f"{g}: the two cross-fits read other molecules")
        base_diff = max(base_diff, float((mine.baseline_rr - theirs.baseline_rr).abs().max()))
        d = (mine.candidate_rr - theirs.candidate_rr).to_numpy(np.float64)
        pairs["groups"][g] = row(d)
        if g in name_of:
            parts[name_of[g]] = (mine.molecule_id.to_numpy(), d)
        if g != "class1_refs":
            zero = np.array([refs.get(m) == "0" for m in mine.molecule_id])
            zero_d[g] = d[zero]
            pairs["test_like"][g + "_refs0"] = row(d[zero])
        else:
            zero_d[g] = d
    regrouped0 = (zero_d["regrouped_kept"] + zero_d["regrouped_resampled"]) / 2.0
    pairs["expected_board_mean"] = R.board_reading(parts, regrouped="mean")
    pairs["test_like"]["board"] = {
        "delta": round(Q.P1 * float(zero_d["class1_refs"].mean()) + Q.P2A * float(zero_d["class2_A"].mean()) + Q.P2B * float(regrouped0.mean()), 4),
        "ci95": Q.boot_mean([(zero_d["class1_refs"], Q.P1), (zero_d["class2_A"], Q.P2A), (regrouped0, Q.P2B)])}
    pairs["base_arm_largest_rr_difference_between_the_two_experiments"] = base_diff
    pairs["source"] = {"what": "gap-crossfit's per-molecule rows (its worktree's build, not committed), read only",
                       "files": {str(k): file_hash(FIRST_BUILD / f"fold{k}/evaluation/result.json") for k in range(C.FOLDS)}}
    doc["crossfit2_minus_gap_crossfit"] = pairs
    atomic_json(RESULTS / "crossfit2.json", doc)

    def cell(v: dict) -> str:
        return f"{v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]"

    lines = ["| group | n | base | crossfit2 | crossfit2 minus base [95 %] | better / worse | gap-crossfit minus base | crossfit2 minus gap-crossfit | null control |",
             "|---|---|---|---|---|---|---|---|---|"]
    null = doc["null_control"]
    for name, g in list(doc["groups"].items()) + [(k, v) for k, v in doc["test_like"].items() if k != "board"]:
        zero = name.endswith("_refs0")
        f, n = (first["test_like"] if zero else first["groups"])[name], (null["test_like"] if zero else null["groups"])[name]
        lines.append(f"| {name} | {g['n']} | {g['base_mrr']:.4f} | {g['candidate_mrr']:.4f} | {cell(g)} | {g['better']} / {g['worse']} | {cell(f)} "
                     f"| {cell((pairs['test_like'] if zero else pairs['groups'])[name])} | {cell(n)} |")
    lines += ["", "| reading | crossfit2 minus base | gap-crossfit minus base | crossfit2 minus gap-crossfit | null control |", "|---|---|---|---|---|"]
    for p in doc["expected_board"]["mean"]:
        lines.append(f"| expected board delta, p2B {p} (regrouped term: mean of the two tables) | {cell(doc['expected_board']['mean'][p])} "
                     f"| {cell(first['expected_board']['mean'][p])} | {cell(pairs['expected_board_mean'][p])} | |")
    lines.append(f"| test-like board delta ({doc['test_like']['board']['definition']}) | {cell(doc['test_like']['board'])} "
                 f"| {cell(first['test_like']['board'])} | {cell(pairs['test_like']['board'])} | {cell(null['test_like']['board'])} |")
    lines += ["", "Per fold: the regrouped lists' query weight and share of the class-2 weight, and each group's delta against base "
              "(gap-crossfit's in brackets):", "", "| fold | plain class-2 lists | regrouped lists | weight | share | share at the recipe's 0.5 | "
              + " | ".join(Q.GROUPS) + " |", "|---|---|---|---|---|---|" + "---|" * len(Q.GROUPS)]
    for k in range(C.FOLDS):
        w, pf, ff = doc["weights"][str(k)], doc["per_fold_delta"][str(k)], first["per_fold_delta"][str(k)]
        lines.append(f"| {k} | {w['plain_class2_lists']} | {w['regrouped_lists']} | {w['regrouped_query_weight']:.4f} | {w['regrouped_share_of_class2_weight']:.4f} "
                     f"| {w['share_at_the_recipe_weight']:.4f} | " + " | ".join(f"{pf[g]['delta']:+.4f} ({ff[g]['delta']:+.4f}; n {pf[g]['n']})" for g in Q.GROUPS) + " |")
    (RESULTS / "screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("prep")
    sub.add_parser("weights")
    f = sub.add_parser("fold")
    f.add_argument("k", type=int, choices=range(C.FOLDS))
    sub.add_parser("report")
    a = ap.parse_args()
    {"prep": prep, "weights": weights, "fold": fold, "report": report}[a.command](a)


if __name__ == "__main__":
    main()
