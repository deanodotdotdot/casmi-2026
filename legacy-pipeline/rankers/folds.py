"""Per-fold frag2 loss tables for the tier-2 out-of-fold readings (results/benchmark/hygiene/README.md, F5).

frag2's loss table (predict/scorers/frag2_losses.json) is fitted on every tier-2 class-2 answer, so a tier-2 out-of-fold
reading that uses frag2_loss_nb (or its _rank and _gap) scores each test molecule with a table its own answer helped
fit. The fix: the folds of rankers/stack.py's cross-validation (benchmark.merge_rerank.cross_validate: GroupKFold(5)
over the plain tier-2 table's molecules, deterministic given the table), one loss table per fold fitted on the fold's
training molecules (rankers/frag2/losses.py --molecules), and per fold a frag2 score table of the fold's test molecules
scored with that table (rankers/score.py --fold). stack.py's cross-validation takes each test row's frag2 columns from
its molecule's fold table; the training rows, the refit on all of tier 2 and the export keep the full table, as
serving does.

  .venv/bin/python -I rankers/folds.py write        # build/rankers/hygiene/folds_t2.json and train_fold{k}.txt, test_fold{k}.txt
  .venv/bin/python -I rankers/frag2/losses.py --tier 2 --fit --molecules build/rankers/hygiene/train_fold{k}.txt --out build/rankers/hygiene/frag2_losses_fold{k}.json
  .venv/bin/python -I rankers/score.py --scorer frag2 --tier 2 --fold {k}                       # scores_t2_fold{k}.parquet
  .venv/bin/python -I rankers/score.py --scorer frag2 --tier 2 --retier --variant resample --fold {k}
  .venv/bin/python -I rankers/folds.py check        # the fold tables against the full one (only the loss columns may differ)

Each molecule is a test molecule of exactly one fold, so the fold tables together cover every tier-2 molecule once
(`oof_scores`); a run restricted with --keep-ids draws other folds, and each of its test molecules still takes the table
fitted without it (its own fold's), which never saw its answer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, MERGE_BUILD, dump, log, score_path, table_name  # noqa: E402

HYGIENE = BUILD / "hygiene"
FOLDS_FILE = HYGIENE / "folds_t2.json"
SCORER = "frag2"
LOSS_COLUMNS = ("frag2_loss_nb", "frag2_loss_nb_rank", "frag2_loss_nb_gap")  # the columns the loss table changes
# the scorers with per-fold loss tables (results/rankers/frag3/README.md added frag3): name -> (the columns a table may
# change, the directory of its fold tables). Same folds, same rule: each tier-2 test row scored with the table fitted
# without its molecule.
FOLD_SCORERS = {
    "frag2": (LOSS_COLUMNS, HYGIENE),
    "frag3": (("frag3_loss_nb", "frag3_loss_nb_rank", "frag3_loss_nb_gap", "frag3_pair_nb", "frag3_pair_nb_rank", "frag3_pair_nb_gap"), BUILD / "frag3"),
    "frag3a": (("frag3a_pair_nb", "frag3a_pair_nb_rank", "frag3a_pair_nb_gap"), BUILD / "frag3"),
    "frag3r": (("frag3r_loss_nb", "frag3r_loss_nb_rank", "frag3r_loss_nb_gap", "frag3r_pair_nb", "frag3r_pair_nb_rank", "frag3r_pair_nb_gap"), BUILD / "frag3"),
}
LOSS_TABLE_OF = {"frag3a": "frag3", "frag3r": "frag3"}  # scorers that read another scorer's fold tables (frag3's selections)


def loss_table(k: int, scorer: str = SCORER) -> Path:
    return FOLD_SCORERS[scorer][1] / f"{LOSS_TABLE_OF.get(scorer, scorer)}_losses_fold{k}.json"


def loss_override_key(scorer: str = SCORER) -> str:
    """The Context.extra key through which `scorer` takes another loss table (frag2.LOSS_OVERRIDE, frag3.LOSS_OVERRIDE)."""
    import importlib
    return importlib.import_module(f"predict.scorers.{scorer}").LOSS_OVERRIDE


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def draw_folds(t2) -> list[list[str]]:
    """The test molecules of each fold of benchmark.merge_rerank.cross_validate on `t2` (a Tier), in fold order."""
    import benchmark.merge_rerank as MR
    from sklearn.model_selection import GroupKFold
    out = []
    for _, te in GroupKFold(n_splits=MR.FOLDS).split(np.zeros((t2.n, 1)), t2.y, t2.mol):
        out.append(sorted(str(m) for m in t2.ids[np.unique(t2.mol[te])]))
    return out


def write() -> dict:
    """folds_t2.json (the table's md5, the test molecules per fold) and the id files of each fold's training and test
    molecules, from the plain tier-2 table."""
    import benchmark.merge_rerank as MR
    t2 = MR.Tier(2)
    folds = draw_folds(t2)
    ids = sorted(str(m) for m in t2.ids)
    if sorted(m for f in folds for m in f) != ids:
        raise AssertionError("the folds do not partition the tier-2 molecules")
    HYGIENE.mkdir(parents=True, exist_ok=True)
    doc = {"table": str(MERGE_BUILD / "rerank_t2.parquet"), "table_md5": md5(MERGE_BUILD / "rerank_t2.parquet"), "molecules": len(ids),
           "folds": {str(k): f for k, f in enumerate(folds)}}
    for k, f in enumerate(folds):
        test = set(f)
        (HYGIENE / f"test_fold{k}.txt").write_text("\n".join(f) + "\n")
        (HYGIENE / f"train_fold{k}.txt").write_text("\n".join(m for m in ids if m not in test) + "\n")
    dump(doc, FOLDS_FILE)
    log(f"wrote {FOLDS_FILE}: {[len(f) for f in folds]} test molecules per fold")
    return doc


@lru_cache(maxsize=1)
def folds() -> dict[int, list[str]]:
    """{fold: its test molecules} from folds_t2.json, checked against the current plain tier-2 table's md5."""
    doc = json.loads(FOLDS_FILE.read_text())
    table = Path(doc["table"])
    if not table.exists():  # recorded as an absolute path in a worktree since removed: the shared build/merge/ file of that name
        table = MERGE_BUILD / table.name
    if md5(table) != doc["table_md5"]:
        raise ValueError(f"{FOLDS_FILE} was drawn on another {doc['table']}: rerun rankers/folds.py write and the fold tables")
    return {int(k): v for k, v in doc["folds"].items()}


def fold_of() -> dict[str, int]:
    return {m: k for k, f in folds().items() for m in f}


def fold_score_path(tier: int, k: int, retier: bool = False, variant: str | None = None, top: int | None = None, tag: str | None = None,
                    scorer: str = SCORER) -> Path:
    return score_path(scorer, tier, retier, None, variant, fold=k, top=top, tag=tag)


def oof_scores(retier: bool = False, variant: str | None = None, top: int | None = None, tag: str | None = None,
               scorer: str = SCORER) -> pd.DataFrame:
    """The five fold tables of a tier-2 table (plain, or a regrouped variant; `top`: of another scope, rankers/scope.py;
    `tag`: built with another ranker checkpoint) concatenated: every molecule's rows scored with the loss table fitted
    without it. Raises when a fold table is missing or two folds share a molecule."""
    parts = []
    for k, f in folds().items():
        kw = {} if scorer == SCORER else {"scorer": scorer}  # frag2's call as before
        p = (fold_score_path(2, k, retier, variant, **kw) if top is None and tag is None
             else fold_score_path(2, k, retier, variant, top, **kw) if tag is None else fold_score_path(2, k, retier, variant, top, tag, **kw))
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing: rankers/score.py --scorer {scorer} --tier 2{' --retier --variant ' + variant if variant else ''}"
                                    f"{f' --top {top}' if top else ''}{f' --tag {tag}' if tag else ''} --fold {k}")
        d = pd.read_parquet(p)
        d["molecule_id"] = d["molecule_id"].astype(str)
        stray = set(d["molecule_id"]) - set(f)
        if stray:
            raise ValueError(f"{p} holds {len(stray)} molecules outside fold {k}")
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)
    if out.duplicated(["condition", "molecule_id", "candidate_key"]).any():
        raise ValueError("the fold tables overlap")
    return out


def check(scorer: str = SCORER, top: int | None = None, variants=((False, None), (True, "keep"), (True, "resample")), tag: str | None = None) -> dict:
    """Each fold table against the full table (scores_t2*.parquet) on the same rows: identical outside the scorer's loss
    columns, and how far the loss columns move; for the plain table and the regrouped variants (`top`: of another scope;
    `tag`: the tables built with another ranker checkpoint, where a variant without a full table is skipped)."""
    out = {}
    loss_columns = FOLD_SCORERS[scorer][0]
    for retier, variant in variants:
        name = table_name(2, retier, variant, top, tag)
        full_path = score_path(scorer, 2, retier, None, variant, top=top, tag=tag)
        if not full_path.exists():
            if tag is None:
                out[name] = {"missing": str(full_path)}
            continue
        full = pd.read_parquet(full_path)
        full["molecule_id"] = full["molecule_id"].astype(str)
        try:
            oof = oof_scores(retier, variant, top, scorer=scorer) if tag is None else oof_scores(retier, variant, top, tag, scorer=scorer)
        except FileNotFoundError as e:
            out[name] = {"missing": str(e)}
            continue
        m = full.merge(oof, on=["condition", "molecule_id", "candidate_key"], suffixes=("", "_fold"), how="outer", indicator=True)
        rec = {"rows_full": len(full), "rows_folds": len(oof), "rows_only_in_one": int((m["_merge"] != "both").sum())}
        m = m[m["_merge"] == "both"]
        cols = [c for c in full.columns if c.startswith(f"{scorer}_")]
        same = {}
        for c in cols:
            a, b = m[c].to_numpy(np.float64), m[f"{c}_fold"].to_numpy(np.float64)
            eq = (a == b) | (np.isnan(a) & np.isnan(b))
            same[c] = {"rows_differing": int((~eq).sum()), "max_abs_difference": float(np.nanmax(np.abs(a - b))) if (~eq).any() else 0.0}
        rec["columns"] = same
        rec["only_loss_columns_differ"] = all(v["rows_differing"] == 0 for c, v in same.items() if c not in loss_columns)
        out[name] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("write", "check"))
    ap.add_argument("--scorer", default=SCORER, choices=list(FOLD_SCORERS), help="check: the scorer's fold tables (default frag2)")
    ap.add_argument("--top", type=int, default=None, help="check: the tables of another scope (rankers/scope.py)")
    ap.add_argument("--tag", default=None, help="check: the fold tables of the tables built with another ranker checkpoint (with --top)")
    ap.add_argument("--out", default=None, help="check: the record (default beside the fold tables; frag2's plain check build/rankers/hygiene/fold_tables_check.json)")
    a = ap.parse_args()
    if a.tag is not None and a.top is None:
        raise SystemExit("--tag goes with --top (the tagged tables are built at a scope)")
    if a.what == "write":
        write()
    elif a.scorer == SCORER and a.top is None:
        doc = check()
        dump(doc, Path(a.out) if a.out else HYGIENE / "fold_tables_check.json")
        print(json.dumps(doc, indent=1))
    else:  # another scorer's, scope's or ranker's check goes beside its own fold tables (or to --out)
        doc = check(a.scorer, a.top, tag=a.tag)
        own = "" if a.scorer in ("frag2", "frag3") else f"_{a.scorer}"  # frag3a and frag3r share frag3's directory
        default = FOLD_SCORERS[a.scorer][1] / f"fold_tables_check{own}{'_top' + str(a.top) if a.top else ''}{'_' + a.tag if a.tag else ''}.json"
        dump(doc, Path(a.out) if a.out else default)
        print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
