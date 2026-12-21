"""Shared pieces of the rankers harness (rankers/README.md): paths, the candidate tables, the raw query rows, the
candidates' SMILES, the molecules' groups, S5's order, and the join of a scorer's score table onto a candidate table."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from labtools.paths import input_path, output_path, cache_path  # noqa: E402

BUILD = output_path("build/rankers")
RESULTS = output_path("results/rankers")
MERGE_BUILD = input_path("build/merge")
BENCH_BUILD = input_path("build/benchmark")
POOL = input_path("build/pool/pool.parquet")
CONDITIONS = ("class1", "class1_k1", "class1_k3", "class1_k10", "class2")  # the candidate tables' conditions (rerank_features.py)
TOP = 25
RETIER_VARIANTS = ("keep", "resample")  # the regrouped tier-2 tables (rerank_features.py --retier-all; rankers/regroup.py)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git_commit() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return c + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def top_suffix(top: int | None = None) -> str:
    """The table suffix of a candidate scope other than S4's first 100 (rankers/scope.py): "_top<N>" ("_topall" for the
    whole window, top 0), "" for None or 100 (the tables of before)."""
    if top is None or int(top) == 100:
        return ""
    return "_topall" if int(top) == 0 else f"_top{int(top)}"


TAG_PATTERN = re.compile(r"[a-z][a-z0-9]*")  # a table tag: a lower-case letter, then letters and digits (no "_": the names stay unambiguous)


def check_tag(tag: str) -> str:
    """A table tag (benchmark/rerank_features.py --tag: the tables built with another ranker checkpoint)."""
    if not isinstance(tag, str) or not TAG_PATTERN.fullmatch(tag):
        raise ValueError(f"table tag {tag!r}: a lower-case letter, then lower-case letters and digits")
    return tag


def tag_suffix(tag: str | None = None) -> str:
    """The table suffix of the tables built with another ranker checkpoint (results/rankers/b75/README.md): "_<tag>",
    "" for None (the tables of final30, the shipped ranker)."""
    return "" if tag is None else f"_{check_tag(tag)}"


def table_name(tier: int, retier: bool = False, variant: str | None = None, top: int | None = None, tag: str | None = None) -> str:
    """t1, t2, t1_retier, or with a regrouped variant (RETIER_VARIANTS) t2_retier_keep and t2_retier_resample; with
    `top` (another scope than 100: rankers/scope.py), the same with top_suffix, e.g. t1_top300, t2_retier_resample_top300;
    with `tag` (another ranker checkpoint), the same with tag_suffix after it, e.g. t1_top300_b75."""
    if variant is not None:
        if not retier or variant not in RETIER_VARIANTS:
            raise ValueError(f"variant {variant!r}: one of {RETIER_VARIANTS}, with retier")
        return f"t{tier}_retier_{variant}{top_suffix(top)}{tag_suffix(tag)}"
    return (f"t{tier}_retier" if retier else f"t{tier}") + top_suffix(top) + tag_suffix(tag)


def candidate_table(tier: int, retier: bool = False, columns=None, variant: str | None = None, top: int | None = None,
                    tag: str | None = None) -> pd.DataFrame:
    """benchmark/rerank_features.py's table: per condition and molecule, S4's first 100 keys (position 1..100) with
    predict.rerank.FEATURES, composition and is_answer. The retier table is tier 1's would-be-B molecules (class2 only)
    with their answer moved to tier B (benchmark/merge_tierb.py); a `variant` names a regrouped table (every molecule's
    accepted answers moved to tier B; rankers/regroup.py); `top` a table of another scope (S4's first `top` keys); `tag`
    a table built with another ranker checkpoint (benchmark/rerank_features.py --tag)."""
    name = f"rerank_{table_name(tier, retier, variant, top, tag)}.parquet"
    df = pd.read_parquet(MERGE_BUILD / name, columns=columns)
    if "molecule_id" in df.columns:
        df["molecule_id"] = df["molecule_id"].astype(str)
    return df


@lru_cache(maxsize=2)
def raw_rows(tier: int) -> dict:
    """molecule_id -> its query spectra (build/benchmark/tier{tier}_queries.parquet: test.parquet's schema, already
    cleaned: the benchmark's query sets are cut from the cleaned table; predict.run.scorer_rows cleans the raw test file
    the same way on the prediction path)."""
    df = pd.read_parquet(BENCH_BUILD / f"tier{tier}_queries.parquet")
    df["molecule_id"] = df["molecule_id"].astype(str)
    return {mid: g.reset_index(drop=True) for mid, g in df.groupby("molecule_id", sort=False)}


def write_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def key_smiles() -> dict[str, str]:
    """candidate key -> SMILES for every key of the candidate tables (both tiers and the retier table) present on this
    machine, from the pool; cached in build/rankers/_common/key_smiles.parquet. A missing base table is skipped: the
    scope tables' readers (rankers.scope.key_smiles) fill any key it lacks from the same pool."""
    tables = [(t, r) for t, r in ((1, False), (2, False), (1, True)) if (MERGE_BUILD / f"rerank_{table_name(t, r)}.parquet").exists()]
    path = cache_path("build/rankers/_common/key_smiles.parquet",
                      [POOL] + [MERGE_BUILD / f"rerank_{table_name(t, r)}.parquet" for t, r in tables],
                      signature="key_smiles-v1")
    if not path.exists():
        keys = set()
        for tier, retier in tables:
            keys |= set(candidate_table(tier, retier, ["candidate_key"])["candidate_key"].astype(str))
        t = pq.read_table(POOL, columns=["molecule_key", "smiles"], filters=[("molecule_key", "in", sorted(keys))])
        df = t.to_pandas().drop_duplicates("molecule_key")
        missing = keys - set(df["molecule_key"])
        if missing:
            raise ValueError(f"{len(missing)} candidate keys missing from the pool, e.g. {sorted(missing)[:3]}")
        write_atomic(df, path)
    df = pd.read_parquet(path)
    return dict(zip(df["molecule_key"], df["smiles"]))


@lru_cache(maxsize=2)
def answers(tier: int) -> pd.DataFrame:
    """One row per benchmark molecule: slice, refs bucket, np_score (tier 1), the would-be tier (A, B or 3: where the
    answer would be on the hidden test without its library spectra; results/merge/estimate.json), the number of query
    spectra, and the answer's documentation (answer_pop: log1p(PubMed) + log1p(patents) from the pool, the prior's pop)."""
    from benchmark.merge_build_report import would_be_tiers
    a = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet")
    a["molecule_id"] = a["molecule_id"].astype(str)
    wb = would_be_tiers()
    a["would_be"] = a["molecule_id"].map(wb).fillna("A" if tier == 2 else "?")
    n = pd.read_parquet(BENCH_BUILD / f"tier{tier}_queries.parquet", columns=["molecule_id"])["molecule_id"].astype(str).value_counts()
    a["n_spectra"] = a["molecule_id"].map(n).fillna(0).astype(int)
    c = pq.read_table(POOL, columns=["molecule_key", "pmid_count", "patent_count"], filters=[("molecule_key", "in", sorted(set(a["molecule_key"])))]).to_pandas()
    c = c.drop_duplicates("molecule_key").set_index("molecule_key")
    pop = np.log1p(c["pmid_count"].fillna(0)) + np.log1p(c["patent_count"].fillna(0))  # the prior's pop (predict.merge.PoolCounts)
    a["answer_pop"] = a["molecule_key"].map(pop).fillna(0.0)
    return a.set_index("molecule_id")


def s5_scores(df: pd.DataFrame) -> np.ndarray:
    """The shipped re-ranker's (S5, predict/rerank_model.json) margin of each row of a candidate table."""
    from predict.rerank import FEATURES, TreeModel
    m = TreeModel.read(ROOT / "predict" / "rerank_model.json")
    return m.raw(df[list(FEATURES)].to_numpy(np.float64)).astype(np.float64)


def score_path(name: str, tier: int, retier: bool = False, limit: int | None = None, variant: str | None = None, fold: int | None = None,
               top: int | None = None, tag: str | None = None) -> Path:
    """build/rankers/<name>/scores_<table>[_limitN][_fold<k>].parquet (a fold table: rankers/folds.py; `top`: a table of
    another scope, rankers/scope.py; `tag`: a table built with another ranker checkpoint)."""
    return BUILD / name / (f"scores_{table_name(tier, retier, variant, top, tag)}{f'_limit{limit}' if limit else ''}"
                           f"{f'_fold{fold}' if fold is not None else ''}.parquet")


def score_input_path(*args, **kwargs) -> Path:
    """Read a private score table, or an explicitly published read-only snapshot."""
    path = score_path(*args, **kwargs)
    from labtools.paths import snapshot_path
    snapshot = snapshot_path(Path("build/rankers") / path.relative_to(BUILD))
    if snapshot and not path.exists():
        return snapshot
    return path


def join_scores(df: pd.DataFrame, names, tier: int, retier: bool = False, columns=None, limit: int | None = None,
                top: int | None = None) -> tuple[pd.DataFrame, list[str]]:
    """`df` (a candidate table) with the columns of each named scorer's score table joined on (condition, molecule_id,
    candidate_key); rows the score table lacks get NaN; `top`: the score tables of another scope (rankers/scope.py).
    Returns (the frame, the joined column names)."""
    cols = []
    for name in names:
        s = pd.read_parquet(score_input_path(name, tier, retier, limit, top=top))
        s["molecule_id"] = s["molecule_id"].astype(str)
        new = [c for c in s.columns if c not in ("condition", "molecule_id", "candidate_key") and (columns is None or c in columns)]
        df = df.merge(s[["condition", "molecule_id", "candidate_key"] + new], on=["condition", "molecule_id", "candidate_key"], how="left")
        cols += new
    return df, cols


def read_ids(path) -> set[str] | None:
    """A molecule-id list file (one id per line; # comments) or None."""
    if path is None:
        return None
    return {line.split("#")[0].strip() for line in Path(path).read_text().splitlines() if line.split("#")[0].strip()}


def dump(doc: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
