"""The stacked test (rankers/README.md): S5's tree re-ranker retrained with one or more scorers' columns appended to
predict.rerank.FEATURES, chosen and read the way S5 was (benchmark/merge_rerank.py), next to the same procedure on
FEATURES alone and to the shipped S5; optionally exported as a re-rank variant the prediction path can run.

  .venv/bin/python -I rankers/stack.py --scorers example                       # results/rankers/example/stack.json and .md
  .venv/bin/python -I rankers/stack.py --scorers example --export --register   # + predict/rerank_model_example.json and
                                                                                 #   the variant merge_rerank_example
  .venv/bin/python -I rankers/stack.py --scorers mist --keep-ids build/rankers/mist/clean_ids.txt --label mist_clean
  .venv/bin/python -I rankers/stack.py --scorers frag2 analogue --retier-train resample --retier-weight-share 0.2   # + the regrouped lists

Every tier-1 reading is over the dev set: tier 1 without the held-out final slice (benchmark/frozen/final_slice_t1.txt;
rankers/realistic.py). The headline is the realistic readings: class 1 over the molecules with a reference spectrum,
class 2 over would-be A and over would-be B, the regrouped would-be-B table, with bootstrap intervals; the paired
differences of the stacked model against the base refit and the shipped S5 with their interval widths; the expected
board delta at p1 0.19, p2A 0.28 and p2B 0 to 0.3. Secondary (the record's keys of before the dev set): tier 1 per
condition and the mixes (the 20/40/40 mix includes would-be 3 and is not a test-like class-2 reading), the would-be-A
and -B groups and the np slice, the regrouped would-be-B line. `--final` also reads the same over the final slice and
writes them to results/rankers/<label>/stack_final.json and .md beside the dev record (which never holds them); once
every file exists the read is logged in results/rankers/final_reads.log (run(), the entry point): only for a
candidate final, once.

The procedure (S5's choice, fixed unless --grid): XGBoost rank:ndcg with one query per condition and molecule, the
class-2 rows weighted twice the four class-1 conditions together (2:1), the full re-rank (variant A), max_depth 4 and
min_child_weight 10, eta 0.05, subsample and colsample 0.8, the rounds chosen on a grouped 20 % split of the training
molecules (at most 400) and refit on all of them. With --grid, the four settings of S5's grid (max_depth 3 or 4,
min_child_weight 10 or 50) are compared by 5-fold GroupKFold over tier 2's molecules at the 20/40/40 mix, separately
for the base and the stacked feature sets. Readings: tier 2 out of fold (the model chosen there is never read on its
own training rows), tier 1 from the refit on all of tier 2, the regrouped would-be-B table, the would-be-A and -B
groups and the np slice; paired differences (1,000 bootstrap resamples over molecules) of the stacked model against
the base refit and against the shipped S5. `--keep-ids` restricts training and every reading to the listed molecules
(both tiers; a leakage-clean subset) and then compares against the base refit on the same molecules.

`--retier-train keep|resample` appends tier 2's regrouped lists (build/merge/rerank_t2_retier_<variant>.parquet: every
molecule's accepted answers in tier B; rankers/regroup.py) to the training rows of both the stacked and the base model as
extra class-2 queries, one per molecule, never replacing the plain rows: each shares its molecule's group in GroupKFold
and the inner split, has its own query id and the query weight CLASS2 * W / (1 - W) for `--retier-weight-share` W
(the regrouped lists carry the share W of the class-2 weight). The folds are the plain rows' (as without the option). The
tier-2 out-of-fold reading stays on the plain rows; the regrouped lists' out-of-fold class 2 is its own line.
`--retier-eval keep|resample` scores the regrouped lists out of fold without training on them (a control's reading; the
plain rows' scores are unchanged). `--keep-ids` restricts the regrouped lists as it restricts the plain rows. Either
option writes the per-molecule out-of-fold reciprocal ranks to build/rankers/regroup/oof_<label>.parquet.

With frag2 among the scorers, each fold's tier-2 test rows (plain and regrouped) are scored on the frag2 columns of the
per-fold loss tables (rankers/folds.py: the loss table fitted without the molecule), never on the shipped table its
answer helped fit; the fits, the refit on all of tier 2, the tier-1 readings and the export use the shipped table, as
serving does (results/benchmark/hygiene/README.md, F5). `--in-sample-losses` scores them on the shipped table, as before
2 November 2026, for a comparison only.

Additions of branch rankers-gate (results/rankers/gate/README.md), off by default: `--drop-features COLUMN...` trains
the base and the stacked model without these columns (the record's `dropped_features`; the export's meta.feature_subset,
which predict.prior.served_model and the Reranker accept as a declared subset); `--prior-file` copies a documentation
prior into the export's meta.prior. The readings of this script are the trees' own (beta 0); the prior's knob is read by
rankers/gate/curve.py.

Additions of branch rankers-regroup2 (results/rankers/regroup2/README.md), all off by default:
- `--max-rounds N`: the inner-split round selection reads N rounds instead of benchmark.merge_rerank.MAX_ITER (400);
  nothing else about it changes. The record's `procedure.max_rounds` and the export's meta carry it.
- The second regrouped table: when build/merge/rerank_t1_retier_resample.parquet and its score tables exist
  (benchmark/rerank_features.py --retier-t1 resample; rankers/score.py --tier 1 --retier --variant resample), every
  reading of the regrouped table is also made on it ("regrouped, counts resampled", the JSON key
  `regrouped_resampled_would_be_B_class2` and the realistic set rankers.realistic.REGROUPED_RESAMPLED), and the headline
  board takes the mean of the two tables' differences (rankers.realistic, `expected_board_mean`).
- `--plain-validation` (with `--retier-train`): the rounds are chosen on the inner split's plain queries only; the
  regrouped lists stay in training and out of the validation metric (rankers.regroup.fit_plain_validation).
- `--save-oof`: the per-molecule out-of-fold reciprocal ranks (oof_<label>.parquet, as the retier options write them)
  also without a retier option, and the stacked model's out-of-fold margins per row (oof_margins_<label>.parquet:
  table, condition, molecule_id, candidate_key, margin; the plain rows, and the regrouped lists with a retier option).
  `--oof-dir` names their directory (default build/rankers/regroup/, where the retier options wrote them before).
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
import rankers.realistic as RL  # noqa: E402
from predict.rerank import FEATURES, TreeModel, export_xgb  # noqa: E402
from rankers import folds as FO  # noqa: E402
from rankers import regroup  # noqa: E402
from rankers.common import RESULTS, RETIER_VARIANTS, ROOT, dump, git_commit, log, read_ids, score_input_path as score_path, table_name, write_atomic  # noqa: E402

S5_SETTING = {"max_depth": 4, "min_child_weight": 10}
OBJECTIVE, CLASS2, VARIANT = "rank:ndcg", 2.0, "A"
MIX = "mostly new (20/40/40)"
PARAMS = ROOT / "predict" / "merge_params.json"


class StackTier(MR.Tier):
    """benchmark.merge_rerank.Tier with the scorers' columns joined in the table's row order; `variant` reads a regrouped
    table (rankers.common.table_name). `fold_losses` (tier 2 with frag2): also the frag2 columns of the per-fold loss
    tables (rankers/folds.py), in `oof`, which matrix_oof puts in place of the full table's."""

    def __init__(self, tier: int, retier: bool, scorers: list[str], limit: int | None = None, variant: str | None = None, fold_losses: bool = False,
                 top: int | None = None, tag: str | None = None):
        if top is not None or tag is not None:  # a table of another scope (rankers/scope.py): rerank_<table>_top<N>[_<tag>].parquet
            from rankers import scope as SC
            path = MR.MERGE_BUILD / f"rerank_{table_name(tier, retier, variant, top, tag)}.parquet"
            if retier or variant is not None:
                regroup.init_tier(self, tier, path)
            else:
                SC.init_plain_tier(self, tier, path)
        elif variant is None:
            super().__init__(tier, retier)
        else:
            regroup.init_tier(self, tier, MR.MERGE_BUILD / f"rerank_{table_name(tier, retier, variant)}.parquet")
        from predict.scorers import load
        name = f"rerank_{table_name(tier, retier, variant, top, tag)}.parquet"
        keys = pd.read_parquet(MR.MERGE_BUILD / name, columns=["condition", "molecule_id", "candidate_key"])
        keys["molecule_id"] = keys["molecule_id"].astype(str)
        idx = pd.MultiIndex.from_frame(keys)
        self.extra, self.extra_names = {}, []
        for s in scorers:
            cols = list(load(s).columns)
            df = pd.read_parquet(score_path(s, tier, retier, limit, variant, top=top, tag=tag))
            df["molecule_id"] = df["molecule_id"].astype(str)
            df = df.set_index(["condition", "molecule_id", "candidate_key"])
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise SystemExit(f"{s}'s score table lacks {missing}: rerun rankers/score.py --scorer {s} (its columns changed?)")
            aligned = df[cols].reindex(idx)
            for c in cols:
                self.extra[c] = aligned[c].to_numpy(np.float64)
            self.extra_names += cols
            log(f"{table_name(tier, retier, variant, top, tag)}: {s} joined, {np.isnan(aligned.to_numpy(np.float64)).all(axis=1).mean():.3%} of rows without a score")
        self.oof = {}
        for fs in ([s for s in FO.FOLD_SCORERS if s in scorers] if fold_losses else []):  # frag2, and frag3 (results/rankers/frag3/README.md)
            if tier != 2 or limit:
                raise ValueError("the per-fold loss tables are tier 2's (no --limit)")
            cols = list(load(fs).columns)
            df = (FO.oof_scores(retier, variant, top, scorer=fs) if tag is None
                  else FO.oof_scores(retier, variant, top, tag, scorer=fs)).set_index(["condition", "molecule_id", "candidate_key"])
            df["_present"] = 1.0
            aligned = df[cols + ["_present"]].reindex(idx)
            if aligned["_present"].isna().any():
                raise ValueError(f"{int(aligned['_present'].isna().sum())} rows of {name} have no fold-table score: rescore the fold tables")
            for c in cols:
                self.oof[c] = aligned[c].to_numpy(np.float64)
            log(f"{table_name(tier, retier, variant, top, tag)}: {fs}'s out-of-fold columns from the per-fold loss tables (rankers/folds.py)")

    def matrix(self, features) -> np.ndarray:
        return np.column_stack([self.extra[f] if f in self.extra else super(StackTier, self).matrix([f])[:, 0] for f in features])

    def matrix_oof(self, features) -> np.ndarray:
        """matrix() with the per-fold loss tables' frag2 columns in place of the full table's (the out-of-fold test rows)."""
        if not self.oof:
            return self.matrix(features)
        base = self.matrix(features)
        for j, f in enumerate(features):
            if f in self.oof:
                base[:, j] = self.oof[f]
        return base


def restrict(t: MR.Tier, keep: set[str]) -> MR.Tier:
    """`t` with only the rows of the molecules in `keep` (ids, molecule codes and query groups renumbered)."""
    rows = np.isin(t.ids[t.mol], list(keep))
    r = copy.copy(t)
    r.ids = np.array([m for m in t.ids if m in keep])
    code = {m: i for i, m in enumerate(r.ids)}
    r.mol = np.array([code[m] for m in t.ids[t.mol[rows]]], np.int64)
    for a in ("cond", "cond_code", "position", "y", "X", "visible", "keys"):
        setattr(r, a, getattr(t, a)[rows])
    r.group = r.cond_code * len(r.ids) + r.mol
    r.n = int(rows.sum())
    if hasattr(t, "extra"):
        r.extra = {c: v[rows] for c, v in t.extra.items()}
    if getattr(t, "oof", None):
        r.oof = {c: v[rows] for c, v in t.oof.items()}
    if getattr(t, "metric_key", None) is not None:
        r.metric_key = t.metric_key[rows]
    return r


def choose(t2, features, grid: list[dict], margins: dict | None = None, plain_validation: bool = False) -> tuple[dict, dict, list, np.ndarray | None]:
    """The setting of `grid` with the best out-of-fold 20/40/40 mix on tier 2's plain rows; its out-of-fold rr by
    condition; the grid's records; with `t2` a rankers.regroup.Augmented, the regrouped lists' out-of-fold class-2 rr
    (else None). `margins` (a dict), when given, receives the best setting's out-of-fold margins: "plain" (the plain
    rows) and, with an Augmented, "retier" (the regrouped lists)."""
    records, best = [], None
    aug = t2 if isinstance(t2, regroup.Augmented) else None
    plain = aug.plain if aug is not None else t2
    test_matrix = getattr(t2, "matrix_oof", t2.matrix)(features) if getattr(plain, "oof", None) else None  # the per-fold loss tables' frag2 columns
    for setting in grid:
        t = time.time()
        oof, iters = (regroup.cross_validate(aug, features, setting, CLASS2, OBJECTIVE, test_matrix, plain_validation=plain_validation) if aug is not None
                      else MR.cross_validate(t2, features, setting, CLASS2, OBJECTIVE, test_matrix=test_matrix))
        oof_r = None
        if aug is not None:
            oof, oof_r = aug.split(oof)
        rr = MR.rr_by_condition(plain, MR.order_key(plain, oof, VARIANT))
        m = float(MR.mix(rr, MIX).mean())
        rec = {"setting": setting, "mix_20_40_40": MR.r4(m), "fold_rounds": iters, "seconds": round(time.time() - t, 1)}
        rr_r = None
        if aug is not None:
            rr_r = MR.rr_by_condition(aug.retier, MR.order_key(aug.retier, oof_r, VARIANT))["class2"]
            rec["regrouped_class2"] = MR.r4(rr_r.mean())
        records.append(rec)
        log(f"  {len(features)} features, {setting}: tier-2 out-of-fold 20/40/40 {m:.4f}"
            f"{f', regrouped class2 {rr_r.mean():.4f}' if rr_r is not None else ''} ({time.time() - t:.0f} s)")
        if best is None or m > best[0]:
            best = (m, setting, rr, rr_r)
            if margins is not None:
                margins.clear()
                margins["plain"] = np.asarray(oof, np.float64)
                if aug is not None:
                    margins["retier"] = np.asarray(oof_r, np.float64)
    return best[1], best[2], records, best[3]


def refit(t2, features, setting: dict, plain_validation: bool = False):
    if isinstance(t2, regroup.Augmented):  # the plain rows and, when trained on, the regrouped lists
        return regroup.fit_rows(t2, features, setting, CLASS2, OBJECTIVE, plain_validation=plain_validation)
    X = t2.matrix(features)
    model, n_best, metric = MR.fit(X, t2.y.astype(int), t2.weights(CLASS2), t2.mol, t2.group, setting, OBJECTIVE, features)
    return model, n_best, metric


def readings(t1, t1r, scores: dict, groups: dict, final: bool = False, t1rr=None) -> dict:
    """The tier-1 readings of each order in `scores` ({name: (t1 margin, t1r margin[, t1rr margin])}) over the dev set
    (tier 1 without the final slice; rankers/realistic.py): `realistic`, the headline (class 1 over refs >= 1, class 2
    over would-be A and B, the regrouped class 2, 'stacked' paired against each other order, the expected board delta);
    then, with the keys of before the dev set, per condition and mixes, the paired differences of 'stacked' against the
    others, the same on `groups` (masks over t1.ids) and the regrouped would-be-B table. `t1rr`: the regrouped table with
    the counts resampled (rankers-regroup2), read like t1r under its own keys. `final`: the same over the final slice,
    under the key `final`, which main moves out of the dev record (final_record)."""
    rr = {k: MR.rr_by_condition(t1, MR.order_key(t1, v[0], VARIANT)) for k, v in scores.items()}
    rrr = {k: MR.rr_by_condition(t1r, MR.order_key(t1r, v[1], VARIANT))["class2"] for k, v in scores.items()} if t1r is not None else None
    rrs = {k: MR.rr_by_condition(t1rr, MR.order_key(t1rr, v[2], VARIANT))["class2"] for k, v in scores.items()} if t1rr is not None else None
    dev = RL.dev_mask(t1.ids)
    devr = RL.dev_mask(t1r.ids) if t1r is not None else None
    devs = RL.dev_mask(t1rr.ids) if t1rr is not None else None
    masks = RL.group_masks(t1.ids)
    others = [o for o in rr if o != "stacked"]

    def block(keep, keepr, note, keeps=None):
        out = {"tier1": {k: MR.reading(v, t1.ids, with_intervals=(k == "stacked"), keep=keep) for k, v in rr.items()}, "tier1_paired": {}, "groups": {}}
        for other in others:
            out["tier1_paired"][f"stacked - {other}"] = MR.paired_reading(rr["stacked"], rr[other], t1.ids, keep)
        for g, gmask in groups.items():
            mask = gmask & keep
            if mask.sum() == 0:
                continue
            out["groups"][g] = {"n": int(mask.sum()), **{k: MR.reading(v, t1.ids, False, mask)["mixes"].get("20/40/40") for k, v in rr.items()},
                                "class2": {k: MR.r4(v["class2"][mask].mean()) for k, v in rr.items()},
                                **{f"stacked - {o}": MR.paired_reading(rr["stacked"], rr[o], t1.ids, mask).get("20/40/40") for o in others}}
        if rrr is not None:
            out["regrouped_would_be_B_class2"] = {"n": int(keepr.sum()), **{k: MR.r4(v[keepr].mean()) for k, v in rrr.items()},
                                                  **{f"stacked - {o}": MR.paired(rrr["stacked"][keepr], rrr[o][keepr], t1r.ids[keepr]) for o in others}}
        if rrs is not None:
            out["regrouped_resampled_would_be_B_class2"] = {"n": int(keeps.sum()), **{k: MR.r4(v[keeps].mean()) for k, v in rrs.items()},
                                                            **{f"stacked - {o}": MR.paired(rrs["stacked"][keeps], rrs[o][keeps], t1rr.ids[keeps]) for o in others}}
        out["realistic"] = RL.realistic(rr, t1.ids, masks, keep, rrr, t1r.ids if t1r is not None else None, keepr,
                                        [("stacked", o) for o in others], note, rrs, t1rr.ids if t1rr is not None else None, keeps)
        return out

    out = {"set": RL.DEV_NOTE, "final_slice": RL.final_slice_info(),
           "molecules_read": {"tier1": int(dev.sum()), "regrouped": int(devr.sum()) if devr is not None else 0,
                              "final_slice_excluded": int((~dev).sum()), "would-be 3 (dev)": int((masks["would-be 3"] & dev).sum())},
           **block(dev, devr, RL.DEV_NOTE, devs)}
    if devs is not None:
        out["molecules_read"]["regrouped_resampled"] = int(devs.sum())
    if final:
        fin = block(~dev, ~devr if devr is not None else None, RL.FINAL_NOTE, ~devs if devs is not None else None)
        out["final"] = {"molecules": {"tier1": int((~dev).sum()), "regrouped": int((~devr).sum()) if devr is not None else 0}, **fin}
    return out


def register(label: str, scorers: list[str]) -> str:
    """predict/merge_params.json with the variant merge_rerank_<label>: merge_rerank's settings, this model and these
    extra scorers (key order kept; an existing variant of that name is replaced)."""
    from labtools.paths import active
    if active():
        raise ValueError("lab experiments export privately; registration modifies shared source and is a separate step")
    params = json.loads(PARAMS.read_text())
    method = f"merge_rerank_{label}"
    cfg = json.loads(json.dumps(params["variants"]["merge_rerank"]))
    cfg["submission"] = f"merge_rerank + {'+'.join(scorers)} (rankers/README.md)"
    cfg["rerank"] = {**cfg["rerank"], "model": f"rerank_model_{label}.json", "extra": list(scorers)}
    old = params["variants"].get(method, {})
    if "kaggle" in old:  # the agent's packaging settings survive a re-register
        cfg["kaggle"] = old["kaggle"]
    params["variants"][method] = cfg
    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
    return method


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scorers", nargs="+", required=True)
    ap.add_argument("--label", default=None, help="names the outputs (default: the scorers joined by '_'); [a-z0-9_]")
    ap.add_argument("--keep-ids", default=None, help="a file of molecule ids (both tiers): train and read on these only")
    ap.add_argument("--final", action="store_true", help="also read the held-out final slice and log the read (a candidate final only)")
    ap.add_argument("--grid", action="store_true", help="choose max_depth and min_child_weight on tier 2 as S5 did (4x the time)")
    ap.add_argument("--threads", type=int, default=4, help="XGBoost threads")
    ap.add_argument("--importances", action="store_true", help="permutation importances of every feature on tier 1 (slow)")
    ap.add_argument("--export", action="store_true", help="write predict/rerank_model_<label>.json (and .xgb.json) from the refit")
    ap.add_argument("--register", action="store_true", help="with --export: add the variant merge_rerank_<label> to predict/merge_params.json")
    ap.add_argument("--limit", type=int, default=None, help="use the _limitN score tables (a smoke run; nothing exported)")
    ap.add_argument("--retier-train", default=None, choices=RETIER_VARIANTS, help="append tier 2's regrouped lists of this variant to the training rows")
    ap.add_argument("--retier-weight-share", type=float, default=0.20, help="the regrouped lists' share W of the class-2 weight (query weight 2 W / (1 - W))")
    ap.add_argument("--retier-eval", default=None, choices=RETIER_VARIANTS, help="read tier 2's regrouped lists out of fold without training on them")
    ap.add_argument("--in-sample-losses", action="store_true",
                    help="with frag2: score the tier-2 out-of-fold rows with the full loss table, as before 2 November 2026 (a comparison only)")
    ap.add_argument("--top", type=int, default=None, help="train and read on the tables of another scope, rerank_<table>_top<N>.parquet (rankers/scope.py)")
    ap.add_argument("--max-rounds", type=int, default=None, help=f"the rounds' cap the inner split reads (default benchmark.merge_rerank.MAX_ITER, {MR.MAX_ITER})")
    ap.add_argument("--save-oof", action="store_true", help="write the out-of-fold rr and the stacked model's out-of-fold margins (oof_<label>, oof_margins_<label>)")
    ap.add_argument("--oof-dir", default=None, help="where the out-of-fold records go (default build/rankers/regroup/; with --top, build/rankers/scope/; with --tag, build/rankers/<tag>/)")
    ap.add_argument("--tag", default=None, help="train and read on the tables built with another ranker checkpoint, rerank_<table>[_top<N>]_<tag>.parquet "
                                               "(benchmark/rerank_features.py --tag; results/rankers/b75/README.md)")
    ap.add_argument("--plain-validation", action="store_true",
                    help="with --retier-train: choose the rounds on the inner split's plain queries only (rankers.regroup.fit_plain_validation)")
    ap.add_argument("--drop-features", nargs="+", default=None, metavar="COLUMN",
                    help="train both models without these columns (FEATURES or the scorers'); the export declares the subset "
                         "(meta.feature_subset, predict/prior.py) and its variant must compute the dropped ones too")
    ap.add_argument("--prior-file", default=None, help="a documentation prior's JSON (predict/prior.py: kind, weights, fit) copied into the export's meta.prior")
    a = ap.parse_args()
    if a.plain_validation and not a.retier_train:
        raise SystemExit("--plain-validation needs --retier-train (without regrouped rows in training it changes nothing)")
    top, tag = a.top, a.tag
    if tag is not None:
        from rankers.common import check_tag
        check_tag(tag)
        if top is None:
            raise SystemExit("--tag goes with --top (the tagged tables are built at a scope, benchmark/rerank_features.py --top N --tag TAG)")
    if top is not None:
        from rankers import scope as SC
        SC.use_tag(tag)  # a tagged run: the tag's metric-key file (the scope's keys plus the tagged tables')
        SC.use_metric_keys()  # the wider tables' metric keys for order_key's one-guess-per-metric-key rule
        if a.register:
            raise SystemExit("--top variants are registered by rankers/scope.py register (their scope parameters)")
    if a.retier_train and a.retier_eval:
        raise SystemExit("--retier-train already reads the regrouped lists out of fold; give one of --retier-train and --retier-eval")
    retier_variant = a.retier_train or a.retier_eval
    if retier_variant and a.limit:
        raise SystemExit("the regrouped lists have no _limit score tables")
    label = a.label or "_".join(a.scorers)
    if not re.fullmatch(r"[a-z0-9_]+", label):
        raise SystemExit(f"label {label!r}: use [a-z0-9_]")
    MR.XGB_FIXED["nthread"] = a.threads
    if a.max_rounds is not None:
        if a.max_rounds < 1:
            raise SystemExit("--max-rounds: at least 1")
        MR.MAX_ITER = a.max_rounds  # benchmark.merge_rerank.fit reads it at call time
    oof_dir = Path(a.oof_dir) if a.oof_dir else (regroup.REGROUP_BUILD if top is None else SC.SCOPE_BUILD if tag is None else SC.tag_build(tag))  # a scope run writes only under build/rankers/scope/
    if not oof_dir.is_absolute():
        oof_dir = ROOT / oof_dir
    t0 = time.time()
    keep = read_ids(a.keep_ids)
    fold_scorers = [s for s in FO.FOLD_SCORERS if s in a.scorers] if not a.in_sample_losses and not a.limit else []  # rankers/folds.py
    fold_losses = bool(fold_scorers)
    t2 = StackTier(2, False, a.scorers, a.limit, fold_losses=fold_losses, top=top, tag=tag)
    t1 = StackTier(1, False, a.scorers, a.limit, top=top, tag=tag)
    t1r = None if a.limit else StackTier(1, True, a.scorers, top=top, tag=tag)
    t1rr = None if a.limit else resampled_tier(a.scorers, top, tag)  # the regrouped table with the counts resampled (of the run's scope), when built and scored
    t2r = StackTier(2, True, a.scorers, variant=retier_variant, fold_losses=fold_losses, top=top, tag=tag) if retier_variant else None
    fold_doc = {"scorer": FO.SCORER, "used": FO.SCORER in fold_scorers, "in_sample_losses": bool(a.in_sample_losses and FO.SCORER in a.scorers)}
    other_fold_docs = {}
    if fold_losses:
        cv = FO.draw_folds(restrict(t2, set(read_ids(a.keep_ids))) if a.keep_ids else t2)
        for fs in fold_scorers:
            d = fold_doc if fs == FO.SCORER else other_fold_docs.setdefault(fs, {"scorer": fs, "used": True, "in_sample_losses": False})
            d.update({"folds_file": str(FO.FOLDS_FILE.relative_to(ROOT)), "loss_tables": [str(FO.loss_table(k, fs).relative_to(ROOT)) for k in sorted(FO.folds())],
                      "cv_folds_are_the_loss_tables_folds": cv == [FO.folds()[k] for k in sorted(FO.folds())],
                      "note": f"each tier-2 test row's {fs} columns come from the table fitted without its molecule; training rows, refit and export use the full table"})
    for fs in FO.FOLD_SCORERS:
        if fs != FO.SCORER and fs in a.scorers and fs not in other_fold_docs:
            other_fold_docs[fs] = {"scorer": fs, "used": False, "in_sample_losses": bool(a.in_sample_losses)}
    if a.limit:  # a smoke run: only the molecules the _limit tables score
        scored = set()
        for t in (t1, t2):
            has = ~np.isnan(np.column_stack([t.extra[c] for c in t.extra_names])).all(axis=1)
            scored |= set(t.ids[t.mol[has]])
        keep = scored if keep is None else keep & scored
    if keep is not None:
        t2, t1 = restrict(t2, keep), restrict(t1, keep)
        t1r = restrict(t1r, keep) if t1r is not None else None
        t1rr = restrict(t1rr, keep) if t1rr is not None else None
        t2r = restrict(t2r, keep) if t2r is not None else None
    train = regroup.Augmented(t2, t2r, a.retier_weight_share if a.retier_train else None) if t2r is not None else t2
    stacked = tuple(FEATURES) + tuple(t2.extra_names)
    base_features = tuple(FEATURES)
    if a.drop_features:  # a declared subset (results/rankers/gate/README.md, fix 2): both models without these columns
        unknown = [c for c in a.drop_features if c not in stacked]
        if unknown:
            raise SystemExit(f"--drop-features: {unknown} are neither FEATURES nor the scorers' columns")
        stacked = tuple(f for f in stacked if f not in a.drop_features)
        base_features = tuple(f for f in FEATURES if f not in a.drop_features)
    prior_doc = json.loads(Path(a.prior_file).read_text()) if a.prior_file else None
    if prior_doc is not None:
        from predict.prior import DocumentationPrior
        prior_doc = {k: prior_doc[k] for k in ("kind", "weights", "fit") if k in prior_doc}
        DocumentationPrior(prior_doc)  # checked before any training
    grid = MR.GRID if a.grid else [S5_SETTING]
    log(f"tier 2: {len(t2.ids):,} molecules, {t2.n:,} rows; tier 1: {len(t1.ids):,} molecules; features {len(FEATURES)} + {len(t2.extra_names)}")
    doc = {"scorers": a.scorers, "label": label, "columns": list(t2.extra_names), "keep_ids": a.keep_ids, "limit": a.limit, "git_commit": git_commit(),
           "procedure": {"objective": OBJECTIVE, "weighting": "2:1", "variant": VARIANT, "grid": grid, "fixed": MR.XGB_FIXED, "max_rounds": MR.MAX_ITER,
                         "inner_validation": "plain queries only" if a.plain_validation else "every query of the validation molecules"},
           "molecules": {"tier2": len(t2.ids), "tier1": len(t1.ids), "regrouped": len(t1r.ids) if t1r is not None else 0}, "frag2_fold_losses": fold_doc,
           **({"dropped_features": list(a.drop_features), "features": {"stacked": list(stacked), "base": list(base_features)}} if a.drop_features else {}),
           **({"prior": prior_doc, "prior_file": a.prior_file} if prior_doc is not None else {}),
           **{f"{fs}_fold_losses": d for fs, d in other_fold_docs.items()},
           "scope": {"top": top, "max_rounds": MR.MAX_ITER, "tables": {"t1": table_name(1, False, None, top, tag), "t2": table_name(2, False, None, top, tag),
                                                                     "t1_retier": table_name(1, True, None, top, tag)}}}
    if tag is not None:
        doc["scope"]["tag"] = tag
    if t1rr is not None:
        doc["molecules"]["regrouped_resampled"] = len(t1rr.ids)
        doc["scope"]["tables"]["t1_retier_resample"] = table_name(1, True, "resample", top, tag)
    if t2r is not None:
        doc["retier_training"] = {"variant": retier_variant, "trained": bool(a.retier_train), "weight_share": a.retier_weight_share if a.retier_train else None,
                                  "query_weight": regroup.retier_weight(a.retier_weight_share, CLASS2) if a.retier_train else 0.0,
                                  "plain_class2_query_weight": CLASS2, "class1_query_weight": 0.25, "molecules": len(t2r.ids), "rows": int(t2r.n),
                                  "table": f"build/merge/rerank_{table_name(2, True, retier_variant) if tag is None else table_name(2, True, retier_variant, top, tag)}.parquet"}
        log(f"tier 2 regrouped ({retier_variant}): {len(t2r.ids):,} molecules, {t2r.n:,} rows, "
            f"{'trained on, query weight ' + format(doc['retier_training']['query_weight'], '.4g') if a.retier_train else 'read out of fold only'}")
    fits = {}
    margins: dict = {}
    for name, feats in (("base", base_features), ("stacked", stacked)):
        log(f"choosing the {name} model on tier 2")
        setting, rr_oof, records, rr_oof_r = choose(train, feats, grid, margins if name == "stacked" else None, a.plain_validation)
        model, n_best, metric = refit(train, feats, setting, a.plain_validation)
        fits[name] = {"setting": setting, "rr_oof": rr_oof, "rr_oof_retier": rr_oof_r, "records": records, "model": model, "rounds": n_best, "metric": metric,
                      "features": feats}
    doc["tier2_out_of_fold"] = {k: MR.reading(v["rr_oof"], t2.ids) for k, v in fits.items()}
    doc["tier2_out_of_fold"]["stacked - base"] = MR.paired_reading(fits["stacked"]["rr_oof"], fits["base"]["rr_oof"], t2.ids)
    doc["choice"] = {k: {"setting": v["setting"], "rounds": v["rounds"], "inner_metric": v["metric"], "grid": v["records"]} for k, v in fits.items()}
    doc["rounds_at_the_cap"] = {k: {"refit": v["rounds"] >= MR.MAX_ITER, "folds": [r >= MR.MAX_ITER for r in v["records"][0]["fold_rounds"]] if len(v["records"]) == 1 else None}
                                for k, v in fits.items()}
    if t2r is None and a.save_oof:  # the per-molecule out-of-fold rr without a retier option
        oof_rows = [pd.DataFrame({"model": k, "table": "plain", "condition": c, "molecule_id": t2.ids, "rr": v["rr_oof"][c]}) for k, v in fits.items() for c in v["rr_oof"]]
        write_atomic(pd.concat(oof_rows, ignore_index=True), oof_dir / f"oof_{label}.parquet")
    if a.save_oof:  # the stacked model's out-of-fold margins per row (rankers/regroup.py guard)
        parts = [pd.DataFrame({"table": "plain", "condition": t2.cond, "molecule_id": t2.ids[t2.mol], "candidate_key": t2.keys, "margin": margins["plain"]})]
        if "retier" in margins:
            parts.append(pd.DataFrame({"table": "retier", "condition": t2r.cond, "molecule_id": t2r.ids[t2r.mol], "candidate_key": t2r.keys, "margin": margins["retier"]}))
        write_atomic(pd.concat(parts, ignore_index=True), oof_dir / f"oof_margins_{label}.parquet")
        doc["out_of_fold_records"] = [RL.rel_path(oof_dir / f"oof_{label}.parquet"), RL.rel_path(oof_dir / f"oof_margins_{label}.parquet")]
    if t2r is not None:
        doc["tier2_out_of_fold_regrouped"] = {"n": len(t2r.ids), "trained": bool(a.retier_train),
                                              **{k: {"mrr": MR.r4(v["rr_oof_retier"].mean()), "ci95": MR.interval(v["rr_oof_retier"])} for k, v in fits.items()},
                                              "stacked - base": MR.paired(fits["stacked"]["rr_oof_retier"], fits["base"]["rr_oof_retier"], t2r.ids)}
        oof_rows = [pd.DataFrame({"model": k, "table": "plain", "condition": c, "molecule_id": t2.ids, "rr": v["rr_oof"][c]}) for k, v in fits.items() for c in v["rr_oof"]]
        oof_rows += [pd.DataFrame({"model": k, "table": "retier", "condition": "class2", "molecule_id": t2r.ids, "rr": v["rr_oof_retier"]}) for k, v in fits.items()]
        write_atomic(pd.concat(oof_rows, ignore_index=True), oof_dir / f"oof_{label}.parquet")
    shipped = TreeModel.read(ROOT / "predict" / "rerank_model.json")

    def margins_of(m, feats):
        return (m.raw(t1.matrix(feats)), m.raw(t1r.matrix(feats)) if t1r is not None else None, m.raw(t1rr.matrix(feats)) if t1rr is not None else None)
    scores = {"stacked": margins_of(fits["stacked"]["model"], stacked), "base": margins_of(fits["base"]["model"], base_features), "S5 shipped": margins_of(shipped, FEATURES)}
    groups = {**{f"would-be {g}": m for g, m in MR.would_be_groups(t1.ids).items()}, "np slice": np.array([t1.slice.get(m) == "np" for m in t1.ids])}
    doc.update(readings(t1, t1r, scores, groups, final=a.final, t1rr=t1rr))
    if a.final:  # out of the dev record; run() writes it to stack_final.* once stack.json and .md exist, then logs the read
        FINAL_PENDING.append(final_record(doc))
    if a.importances:
        # over the dev set only: the importances read tier 1's labels, and the final slice is read only with --final
        doc["importances"] = MR.importances(fits["stacked"]["model"], restrict(t1, set(t1.ids[RL.dev_mask(t1.ids)])), stacked, VARIANT, repeats=2)
    if a.export and not a.limit:
        import xgboost as xgb
        booster = fits["stacked"]["model"].model
        meta = {"scorers": a.scorers, "setting": fits["stacked"]["setting"], "rounds": fits["stacked"]["rounds"], "objective": OBJECTIVE,
                "weighting": "2:1", "variant": VARIANT, "keep_ids": a.keep_ids, "git_commit": git_commit(), "trained_on": "tier 2 (rankers/stack.py)",
                "retier_train": a.retier_train, "retier_weight_share": a.retier_weight_share if a.retier_train else None, "top": top,
                "max_rounds": MR.MAX_ITER, "plain_validation": bool(a.plain_validation)}
        if tag is not None:
            meta["table_tag"] = tag
        if a.drop_features:  # the export reads a declared subset of the variant's columns (predict/prior.py, served_model)
            meta["feature_subset"] = {"dropped": list(a.drop_features)}
        if prior_doc is not None:  # the documentation prior its variant adds times rerank.prior_beta (predict/prior.py)
            meta["prior"] = prior_doc
        exp = export_xgb(booster, stacked, meta)
        from labtools.paths import output_path
        mpath = output_path(f"predict/rerank_model_{label}.json")
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(exp) + "\n")
        booster.save_model(str(output_path(f"predict/rerank_model_{label}.xgb.json")))
        X1 = t1.matrix(stacked)
        diff = float(np.max(np.abs(TreeModel(exp).raw(X1).astype(np.float64) - booster.predict(xgb.DMatrix(X1, feature_names=list(stacked)), output_margin=True))))
        # relative to the output root: the checkout (as before the lab), or a lab run's workspace
        doc["export"] = {"path": str(mpath.relative_to(output_path("."))), "max_abs_difference_margin": diff, "pass": diff <= 1e-5}
        if diff > 1e-5:
            raise SystemExit(f"the JSON export disagrees with XGBoost's predict by {diff}")
        if a.register:
            if a.drop_features or prior_doc is not None:
                raise SystemExit("an export on a feature subset or with a prior is registered with its prior_beta by rankers/gate/register.py")
            doc["export"]["method"] = register(label, a.scorers)
    doc["seconds"] = round(time.time() - t0, 1)
    out = RESULTS / label / "stack"
    dump(doc, out.with_suffix(".json"))
    md = markdown(doc) + regroup_line(doc)
    out.with_suffix(".md").write_text(md + "\n")
    print(md)


def regroup_line(doc: dict) -> str:
    """The regrouped lists' out-of-fold line of stack.md (empty without --retier-train or --retier-eval)."""
    r, t = doc.get("tier2_out_of_fold_regrouped"), doc.get("retier_training")
    if r is None:
        return ""
    d = r["stacked - base"]
    how = f"trained on at weight share {t['weight_share']} (query weight {t['query_weight']:.4g})" if t["trained"] else "read only, not trained on"
    return (f"\n\nTier 2 regrouped lists ({t['variant']}, {how}) out of fold, class2 (n = {r['n']}): stacked {r['stacked']['mrr']} {r['stacked']['ci95']}, "
            f"base {r['base']['mrr']}; stacked - base {d['difference']} {d['ci95']}.")


def markdown(doc: dict) -> str:
    """The record's page: the realistic readings first, then tier 2 out of fold and the secondary tier-1 tables; records
    written before the dev set (no `realistic` key) are rendered as before, with the 20/40/40 mix labelled."""
    L = [f"# Stacked test: {', '.join(doc['scorers'])} ({doc['label']})", "",
         f"Code {doc['git_commit']}; molecules {doc['molecules']}; {'restricted to ' + doc['keep_ids'] if doc['keep_ids'] else 'all molecules'}"
         f"{'; SMOKE RUN on _limit tables' if doc['limit'] else ''}; {doc['seconds']} s.", ""]
    if "realistic" in doc:
        mr = doc["molecules_read"]
        L += [f"Tier-1 readings over the {doc['set']} ({doc['final_slice']['n']} molecules, md5 {doc['final_slice']['md5']}): tier 1 "
              f"{mr['tier1']} molecules ({mr['would-be 3 (dev)']} of them would-be 3), regrouped {mr['regrouped']}.", ""]
        L += RL.markdown(doc["realistic"], "Headline: the realistic readings (tier 1 from the refit on tier 2)") + [""]
    L += ["Tier 2 out of fold (20/40/40 mix): " + ", ".join(f"{k} {v['mixes']['20/40/40']['mrr']}" for k, v in doc["tier2_out_of_fold"].items() if "mixes" in v)
          + f"; stacked - base {doc['tier2_out_of_fold']['stacked - base'].get('20/40/40')}", ""]
    if "realistic" in doc:
        L += ["## Secondary: all dev molecules", ""]
    L += secondary(doc)
    if "export" in doc:
        L += ["", f"Exported {doc['export']['path']} (JSON vs XGBoost max |margin difference| {doc['export']['max_abs_difference_margin']:.2e})"
              + (f"; registered {doc['export']['method']}." if "method" in doc["export"] else ".")]
    return "\n".join(L)


def secondary(doc: dict) -> list[str]:
    """The tier-1 tables of the first version: per condition, paired, the groups and the regrouped line."""
    f = lambda d: f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"  # noqa: E731
    L = ["| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (" + RL.SECONDARY + ") |", "|---|---|---|---|---|"]
    for k, v in doc["tier1"].items():
        c = v["conditions"]
        L.append(f"| {k} | {c['class1']['mrr']} | {c['class1_k1']['mrr']} | {c['class2']['mrr']} | {v['mixes']['20/40/40']['mrr']} |")
    L += ["", "| paired, tier 1 | class1 | class2 | 20/40/40 |", "|---|---|---|---|"]
    for k, v in doc["tier1_paired"].items():
        L.append(f"| {k} | {f(v['class1'])} | {f(v['class2'])} | {f(v['20/40/40'])} |")
    L += ["", "| group (tier 1) | n | stacked 20/40/40 | S5 shipped | stacked - S5 shipped | stacked class2 | S5 class2 |", "|---|---|---|---|---|---|---|"]
    for g, v in doc["groups"].items():
        d = v.get("stacked - S5 shipped") or {}
        L.append(f"| {g} | {v['n']} | {(v.get('stacked') or {}).get('mrr')} | {(v.get('S5 shipped') or {}).get('mrr')} | "
                 f"{d.get('difference')} {d.get('ci95')} | {v['class2']['stacked']} | {v['class2']['S5 shipped']} |")
    if "regrouped_would_be_B_class2" in doc:
        r = doc["regrouped_would_be_B_class2"]
        L += ["", f"Regrouped would-be-B{', counts kept' if 'regrouped_resampled_would_be_B_class2' in doc else ''} (class2, n = {r['n']}): stacked {r['stacked']}, "
              f"base {r['base']}, S5 shipped {r['S5 shipped']}; stacked - S5 shipped {r['stacked - S5 shipped']['difference']} {r['stacked - S5 shipped']['ci95']}."]
    if "regrouped_resampled_would_be_B_class2" in doc:
        r = doc["regrouped_resampled_would_be_B_class2"]
        L += ["", f"Regrouped would-be-B, counts resampled (class2, n = {r['n']}): stacked {r['stacked']}, base {r['base']}, S5 shipped {r['S5 shipped']}; "
              f"stacked - S5 shipped {r['stacked - S5 shipped']['difference']} {r['stacked - S5 shipped']['ci95']}."]
    return L


def resampled_tier(scorers: list[str], top: int | None = None, tag: str | None = None):
    """Tier 1's regrouped table with the counts resampled (build/merge/rerank_t1_retier_resample.parquet; with `top`, the
    scope's rerank_t1_retier_resample_top<N>.parquet, rankers/scope.py; with `tag`, the tagged table) with the scorers'
    columns, or None (a line on the log) when the table or one of its score tables is missing."""
    from rankers.common import score_path
    table = MR.MERGE_BUILD / f"rerank_{table_name(1, True, 'resample', top, tag)}.parquet"
    missing = [p for p in [table] + [score_path(s, 1, True, variant="resample", top=top, tag=tag) for s in scorers] if not p.exists()]
    if missing:
        log(f"the regrouped table with the counts resampled is not read: {[str(p.name) for p in missing]} missing")
        return None
    return StackTier(1, True, scorers, variant="resample", top=top, tag=tag)


# --------------------------------------------------------------------------------- the final slice's record (--final)

FINAL_PENDING: list[dict] = []  # main's final-slice records, written by run() after main has written the dev record


def final_record(doc: dict) -> dict:
    """The final slice's record of a run: `doc`'s `final` block (removed from `doc`) with the run's identification."""
    fin = doc.pop("final")
    return {k: doc[k] for k in ("scorers", "label", "keep_ids", "limit", "git_commit")} | {
        "set": RL.FINAL_NOTE, "final_slice": RL.final_slice_info(), "dev_record": RL.rel_path(RESULTS / doc["label"] / "stack.json"), "final": fin}


def final_markdown(rec: dict) -> str:
    """The final slice's page (stack_final.md): the realistic readings and the secondary tables over the slice's molecules."""
    fs, mol = rec["final_slice"], rec["final"]["molecules"]
    L = [f"# Stacked test on the final slice: {', '.join(rec['scorers'])} ({rec['label']})", "",
         f"Code {rec['git_commit']}; {'restricted to ' + rec['keep_ids'] if rec['keep_ids'] else 'all molecules'}; {rec['set']} ({fs['n']} molecules, "
         f"md5 {fs['md5']}): tier 1 {mol['tier1']} molecules, regrouped {mol['regrouped']}. Read with --final and logged in "
         f"results/rankers/final_reads.log; the dev record is {rec['dev_record']}.", ""]
    L += RL.markdown(rec["final"]["realistic"], "The realistic readings on the final slice") + [""]
    L += ["## Secondary: all final-slice molecules", ""] + secondary(rec["final"])
    return "\n".join(L)


def run() -> None:
    """The entry point: main(); then, with --final, each final-slice record to results/rankers/<label>/stack_final.json and
    .md beside the dev record, and the read logged once every record of the run exists. If main fails after reading the
    slice, the slice's record is still written and the read logged, naming only that record."""
    FINAL_PENDING.clear()
    ok = False
    try:
        main()
        ok = True
    finally:
        while FINAL_PENDING:
            rec = FINAL_PENDING.pop(0)
            out = RESULTS / rec["label"] / "stack"
            dev = [out.with_suffix(".json"), out.with_suffix(".md")] if ok else []
            written = dev + RL.write_record(rec, RL.final_path(out), final_markdown(rec))
            log("final slice read, logged: " + RL.log_final_read(RL.invocation("rankers/stack.py"), written))


if __name__ == "__main__":
    run()
