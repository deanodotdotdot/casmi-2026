"""The re-ranker on the ranker final30B75 (tier-B hard negatives at a share of 0.75; results/ranker/README.md, "final30B:
tier-B hard negatives") at the submitted scope: S1's recipe (merge_rerank_combined3_regroup_top300) on tables built with
that checkpoint, read against S1 under the rule of results/rankers/b75/README.md.

  .venv/bin/python -I rankers/b75.py inputs            # md5s of the checkpoint and embeddings; the query embeddings copied into build/rankers/b75/
  .venv/bin/python -I rankers/b75.py aliases           # the benchmark answers' pool aliases by tier (what final30B75's training could draw)
  .venv/bin/python -I rankers/b75.py check-windows     # windows_t{1,2}_AB.parquet against the _final30B75 builds on the re-tier columns
  .venv/bin/python -I rankers/b75.py check-path        # the tagged path run with final30 on a few molecules against S1's tables
  .venv/bin/python -I rankers/b75.py coverage          # answers in S4's first 25, 100 and 300 per table, b75 against S1's tables (dev set)
  .venv/bin/python -I rankers/b75.py check-donors      # the resample tables' overridden counts, b75 against S1's (the same donors)
  .venv/bin/python -I rankers/b75.py check-folds       # stack.py's tier-2 folds on S1's table and on the b75 one
  .venv/bin/python -I rankers/b75.py decide            # the rule of README.md on the compare record
  .venv/bin/python -I rankers/b75.py dataset           # build/rankers/b75/kaggle_dataset/ (hard links, README with provenance and md5s)
  .venv/bin/python -I rankers/b75.py register          # merge_rerank_combined3_regroup_top300_b75 in predict/merge_params.json

Everything reads the shared build/ and writes only under build/rankers/b75/ and results/rankers/b75/. The final slice
(benchmark/frozen/final_slice_t1.txt) is never read: every tier-1 count is over the dev set.

The two exports of the stacked runs are not registered (the rule did not adopt them), so they live in
build/rankers/b75/models/ (EXPORTS), not predict/, and do not ship in code.zip (the convention of frag3, iceberg and
glacier2); rankers/scope.py compare reads them with --model LABEL=PATH (rankers/b75_pipeline.sh compare). `register`
copies the regrouped export into predict/ first, where a registered variant's model must be.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import BUILD, MERGE_BUILD, RESULTS, ROOT, dump, git_commit, log  # noqa: E402

TAG = "b75"
B75_BUILD = BUILD / TAG
B75_RESULTS = RESULTS / TAG
CHECKPOINT = ROOT / "build" / "ranker" / "checkpoints" / "final30B75" / "best.pt"
POOL_EMBEDDINGS = ROOT / "build" / "ranker" / "pool_A_embeddings_final30B75"
SHELVED_QUERY_EMBEDDINGS = MERGE_BUILD / "query_embeddings_t{tier}_final30B75.npy"  # benchmark/merge_features_ab.py --tag final30B75
KEEP_IDS = BUILD / "regroup" / "dev_glacier_clean.txt"
TOP = 300
S1 = "merge_rerank_combined3_regroup_top300"
METHOD = f"{S1}_{TAG}"
LABEL = f"combined3_regroup_top300_{TAG}"
DATASET_SLUG = "mass-spec-ranker-b75"
DATASET = B75_BUILD / "kaggle_dataset"
MODELS = B75_BUILD / "models"  # the unregistered exports (rankers/stack.py --export writes predict/; b75_pipeline.sh moves them here)
EXPORTS = {label: MODELS / f"rerank_model_{label}.json" for label in (LABEL, f"combined3_top300_{TAG}")}
TABLES = (("t1", 1, False, None), ("t1_retier", 1, True, None), ("t1_retier_resample", 1, True, "resample"), ("t2", 2, False, None),
          ("t2_retier_resample", 2, True, "resample"))


def rel(p) -> str:
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------ inputs

def inputs() -> dict:
    """The checkpoint's and the embeddings' md5s and digests, and the query embeddings of the shelved branch's tagged
    build (build/merge/query_embeddings_t{tier}_final30B75.npy) copied to build/rankers/b75/query_embeddings_t{tier}.npy
    (benchmark.baselines.query_embeddings_path), after checking that their sidecar records this checkpoint's model digest
    and the tier's spectrum count; never over an existing file."""
    from benchmark.baselines import query_embeddings_path
    from benchmark.merge_features_ab import model_digest
    from ranker.embed import structure_digest
    from ranker.model import PairModel
    import pyarrow.parquet as pq
    model, _ = PairModel.load(CHECKPOINT, "cpu")
    digest, sdigest = model_digest(model), structure_digest(model)
    meta = {k.decode(): v.decode() for k, v in (pq.read_schema(f"{POOL_EMBEDDINGS}_keys.parquet").metadata or {}).items()}
    doc = {"checkpoint": {"path": rel(CHECKPOINT), "md5": md5(CHECKPOINT), "bytes": CHECKPOINT.stat().st_size, "model_digest": digest,
                          "structure_digest": sdigest},
           "pool_embeddings": {"npy": rel(f"{POOL_EMBEDDINGS}.npy"), "npy_md5": md5(f"{POOL_EMBEDDINGS}.npy"), "npy_bytes": Path(f"{POOL_EMBEDDINGS}.npy").stat().st_size,
                               "keys": rel(f"{POOL_EMBEDDINGS}_keys.parquet"), "keys_md5": md5(f"{POOL_EMBEDDINGS}_keys.parquet"),
                               "structure_digest": meta.get("structure_digest"), "digest_matches_the_checkpoint": meta.get("structure_digest") == sdigest},
           "query_embeddings": {}}
    final30 = pq.read_table(ROOT / "build" / "ranker" / "pool_A_embeddings_keys.parquet", columns=["molecule_key"]).column("molecule_key")
    b75 = pq.read_table(f"{POOL_EMBEDDINGS}_keys.parquet", columns=["molecule_key"]).column("molecule_key")
    doc["pool_embeddings"]["same_keys_as_final30"] = bool(final30.equals(b75))
    doc["pool_embeddings"]["rows"] = len(b75)
    for tier in (1, 2):
        src = Path(str(SHELVED_QUERY_EMBEDDINGS).format(tier=tier))
        side = json.loads(src.with_suffix(".json").read_text())
        from ranker import BENCHMARK_BUILD
        from ranker.score import load_queries
        answers = pd.read_parquet(ROOT / "build" / "benchmark" / f"tier{tier}_answers.parquet", columns=["molecule_id"])
        q = load_queries(BENCHMARK_BUILD / f"tier{tier}_queries.parquet")
        n = sum(len(q[str(m)]) for m in answers["molecule_id"].astype(str))
        emb = np.load(src, mmap_mode="r")
        ok = side.get("model_digest") == digest and side.get("n") == n and len(emb) == n
        dst = query_embeddings_path(tier, TAG)
        rec = {"source": rel(src), "source_md5": md5(src), "sidecar": side, "spectra": n, "digest_and_count_match": ok}
        if not ok:
            rec["copied"] = False
        elif dst.exists():
            rec.update({"copied": False, "exists": rel(dst), "md5": md5(dst), "same_as_source": md5(dst) == rec["source_md5"]})
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)  # a copy, not a link: the benchmark's cache writer would otherwise write through it
            rec.update({"copied": True, "to": rel(dst), "md5": md5(dst)})
        doc["query_embeddings"][f"t{tier}"] = rec
    doc.update({"git_commit": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    return doc


def aliases() -> dict:
    """The benchmark answers' pool aliases (benchmark/frozen/exclude_alias_keys.txt, F1 of results/benchmark/hygiene/README.md)
    by pool tier: what final30B75's training, made before F1, could still draw as negatives (its tier-A windows and tier-B
    draws left out the benchmark's keys only)."""
    import pyarrow.parquet as pq
    keys = [line.strip() for line in (ROOT / "benchmark" / "frozen" / "exclude_alias_keys.txt").read_text().splitlines() if line.strip()]
    t = pq.read_table(ROOT / "build" / "pool" / "pool.parquet", columns=["molecule_key", "tier"], filters=[("molecule_key", "in", keys)])
    tiers = pd.Series(t.column("tier").to_pylist()).value_counts()
    return {"alias_keys": len(keys), "pool_rows": t.num_rows, "by_tier": {str(k): int(v) for k, v in tiers.items()},
            "tier_B_rows_the_sampler_held": json.loads((ROOT / "results" / "ranker" / "final30B75.json").read_text())["data"]["tier_b"]["rows"],
            "source_of_that_count": "results/ranker/final30B75.json, data.tier_b.rows",
            "git_commit": git_commit()}


# -------------------------------------------------------------------------------------------------- the re-tier maps

def check_windows() -> dict:
    """windows_t{tier}_AB.parquet (final30's build, which the re-tier maps and the resample donors of every table read,
    S1's included) against the shelved branch's windows_t{tier}_AB_final30B75.parquet: the same (molecule, key) rows with
    the same pool tier, retier_b and is_answer_key (the ranker-independent columns; the pass), and how far the
    ranker-dependent ones differ: `scored` (the rows the scorer's key rule checked: within some ordering's first 25, kept,
    or a key match, merge_features_ab.build_tier) and `is_answer` (that rule, set only on scored rows), with the accepted
    tier-A rows (is_answer | is_answer_key) that tier 2's regrouped map moves."""
    import pyarrow.parquet as pq
    cols = ["molecule_id", "candidate_key", "pool_tier", "retier_b", "is_answer", "is_answer_key", "scored"]
    out = {}
    for tier in (1, 2):
        a = pq.read_table(MERGE_BUILD / f"windows_t{tier}_AB.parquet", columns=cols).to_pandas()
        b = pq.read_table(MERGE_BUILD / f"windows_t{tier}_AB_final30B75.parquet", columns=cols).to_pandas()
        for d in (a, b):
            for c in ("molecule_id", "candidate_key", "pool_tier"):
                d[c] = d[c].astype(str)
        key = ["molecule_id", "candidate_key"]
        a, b = a.sort_values(key, kind="stable").reset_index(drop=True), b.sort_values(key, kind="stable").reset_index(drop=True)
        rec = {"rows": [len(a), len(b)]}
        same_rows = len(a) == len(b) and bool((a[key].to_numpy() == b[key].to_numpy()).all())
        rec["same_rows"] = same_rows
        if same_rows:
            rec["columns_differing"] = {c: int((a[c].to_numpy() != b[c].to_numpy()).sum()) for c in cols[2:]}
        rec["retier_b_rows"] = [int(a["retier_b"].sum()), int(b["retier_b"].sum())]
        if same_rows:
            for c in ("scored", "is_answer"):
                dif = a[c].to_numpy() != b[c].to_numpy()
                rec[f"{c}_differing_by_pool_tier"] = {k: int(v) for k, v in a.loc[dif, "pool_tier"].value_counts().items()}
            acc = [set(map(tuple, d.loc[(d["is_answer"] | d["is_answer_key"]) & (d["pool_tier"] == "A"), key].to_numpy())) for d in (a, b)]
            rec["accepted_tier_A_rows"] = {"final30_build": len(acc[0]), "final30B75_build": len(acc[1]), "only_in_final30_build": len(acc[0] - acc[1]),
                                           "only_in_final30B75_build": len(acc[1] - acc[0])}
        rec["pass"] = bool(same_rows and not any(rec["columns_differing"][c] for c in ("pool_tier", "retier_b", "is_answer_key")))
        out[f"t{tier}"] = rec
    out["git_commit"] = git_commit()
    return out


# --------------------------------------------------------------------------------------------------------- coverage

def first_positions(path: Path, conditions=("class2",)) -> pd.Series:
    """Per (condition, molecule) the first accepted position of a candidate table (NaN: no answer in the table)."""
    import pyarrow.parquet as pq
    d = pq.read_table(path, columns=["condition", "molecule_id", "position", "is_answer"]).to_pandas()
    d["molecule_id"] = d["molecule_id"].astype(str)
    d = d[d["condition"].isin(conditions)]
    mols = d.groupby(["condition", "molecule_id"]).size().index
    first = d[d["is_answer"]].groupby(["condition", "molecule_id"])["position"].min()
    return first.reindex(mols)


def coverage() -> dict:
    """Answers within S4's first 25, 100 and 300 (the whole table) per table and condition, for S1's _top300 tables and
    the b75 ones, over the dev set (tier 1 without the final slice) and the GLACIER-clean dev set; tier 2 over every
    molecule and the 699 GLACIER-clean ones. The final slice's molecules are dropped before any label is read."""
    from rankers.common import read_ids, table_name
    from rankers.realistic import final_slice_ids
    fin = final_slice_ids()
    clean = read_ids(KEEP_IDS)
    out = {"tables": {}, "sets": {"dev": "tier 1 without the final slice; tier 2: every molecule", "glacier_clean_dev": rel(KEEP_IDS)}}
    for name, tier, retier, variant in TABLES:
        conds = ("class2",) if retier else ("class1", "class2")
        rec = {}
        for side, tag in (("S1", None), ("b75", TAG)):
            path = MERGE_BUILD / f"rerank_{table_name(tier, retier, variant, TOP, tag)}.parquet"
            if not path.exists():
                rec[side] = {"missing": rel(path)}
                continue
            import pyarrow.parquet as pq
            ids = pq.read_table(path, columns=["molecule_id"]).column("molecule_id").to_pandas().astype(str)
            keep = sorted(set(ids) - fin) if tier == 1 else sorted(set(ids))
            d = first_positions(path, conds)
            d = d[d.index.get_level_values("molecule_id").isin(set(keep))]
            r = {"table": rel(path), "molecules": len(keep)}
            for c in conds:
                dc = d.xs(c, level="condition") if c in d.index.get_level_values("condition") else pd.Series(dtype=float)
                for set_name, ok in (("dev", None), ("glacier_clean_dev", clean)):
                    x = dc if ok is None else dc[dc.index.isin(ok)]
                    r.setdefault(set_name, {})[c] = {"molecules": int(len(x)), "first_25": int((x <= 25).sum()), "first_100": int((x <= 100).sum()),
                                                     "first_300": int(x.notna().sum()), "median_first_position": float(x.median()) if x.notna().any() else None}
            rec[side] = r
        out["tables"][name] = rec
    out["git_commit"] = git_commit()
    return out


def coverage_markdown(doc: dict) -> str:
    L = ["| table | condition | set | molecules | S1: first 25 / 100 / 300 | b75: first 25 / 100 / 300 | median first position S1 / b75 |", "|---|---|---|---|---|---|---|"]
    for name, rec in doc["tables"].items():
        if "dev" not in rec.get("S1", {}) or "dev" not in rec.get("b75", {}):
            continue
        for c in rec["S1"]["dev"]:
            for s in ("dev", "glacier_clean_dev"):
                a, b = rec["S1"][s][c], rec["b75"][s][c]
                L.append(f"| {name} | {c} | {s} | {a['molecules']} | {a['first_25']} / {a['first_100']} / {a['first_300']} | "
                         f"{b['first_25']} / {b['first_100']} / {b['first_300']} | {a['median_first_position']} / {b['median_first_position']} |")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------- the path's check

def check_path(trial_dir: Path) -> dict:
    """The tagged build path run with final30's checkpoint and embeddings (benchmark/rerank_features.py --limit N --out-dir
    <trial_dir> --checkpoint build/ranker/checkpoints/final/best.pt --pool-embeddings build/ranker/pool_A_embeddings --tag
    b75) against S1's _top300 tables on the trial's molecules: the same rows (condition, molecule, position), keys and
    labels, and per feature the rows differing and the largest difference (the tier-B embeddings carry float noise from
    torch's thread count)."""
    import pyarrow.parquet as pq
    from predict.rerank import FEATURES
    from rankers.common import table_name
    out = {"trial_dir": rel(trial_dir)}
    for name, tier, retier, variant in TABLES:
        trial = Path(trial_dir) / f"rerank_{table_name(tier, retier, variant, TOP, TAG)}.parquet"
        if not trial.exists():
            continue
        a = pd.read_parquet(trial)
        a["molecule_id"] = a["molecule_id"].astype(str)
        b = pq.read_table(MERGE_BUILD / f"rerank_{table_name(tier, retier, variant, TOP)}.parquet",
                          filters=[("molecule_id", "in", sorted(set(a["molecule_id"])))]).to_pandas()
        b["molecule_id"] = b["molecule_id"].astype(str)
        key = ["condition", "molecule_id", "position"]
        a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
        rec = {"rows": [len(a), len(b)], "molecules": int(a["molecule_id"].nunique())}
        rec["same_rows"] = len(a) == len(b) and bool((a[key].to_numpy() == b[key].to_numpy()).all())
        if rec["same_rows"]:
            rec["keys_differing"] = int((a["candidate_key"].to_numpy() != b["candidate_key"].to_numpy()).sum())
            rec["labels_differing"] = int((a["is_answer"].to_numpy() != b["is_answer"].to_numpy()).sum())
            feats = {}
            for f in FEATURES:
                x, y = a[f].to_numpy(np.float64), b[f].to_numpy(np.float64)
                eq = (x == y) | (np.isnan(x) & np.isnan(y))
                if (~eq).any():
                    feats[f] = {"rows_differing": int((~eq).sum()), "max_abs_difference": float(np.nanmax(np.abs(x[~eq] - y[~eq])))}
            rec["features_differing"] = feats
        out[name] = rec
    out["git_commit"] = git_commit()
    return out


# ------------------------------------------------------------------------------------------------------- the folds

def check_folds() -> dict:
    """rankers/stack.py's tier-2 cross-validation folds (GroupKFold(5) over the GLACIER-clean tier-2 molecules of the plain
    table, rankers.folds.draw_folds on the restricted rows) of S1's _top300 table and of the b75 one: GroupKFold balances
    the folds by each molecule's row count, so tables whose lists differ in length may fold differently, and the tier-2
    out-of-fold pairing of the read is then over two runs' own folds."""
    import pyarrow.parquet as pq
    from sklearn.model_selection import GroupKFold
    from rankers.common import read_ids, table_name
    import benchmark.merge_rerank as MR
    keep = read_ids(KEEP_IDS)
    out = {}
    for side, tag in (("S1", None), ("b75", TAG)):
        d = pq.read_table(MERGE_BUILD / f"rerank_{table_name(2, False, None, TOP, tag)}.parquet", columns=["molecule_id"]).to_pandas()
        d["molecule_id"] = d["molecule_id"].astype(str)
        d = d[d["molecule_id"].isin(keep)]
        ids = np.array(sorted(d["molecule_id"].unique()))
        mol = pd.Series(np.arange(len(ids)), index=ids).reindex(d["molecule_id"]).to_numpy()
        folds = [sorted(str(m) for m in ids[np.unique(mol[te])]) for _, te in GroupKFold(n_splits=MR.FOLDS).split(np.zeros((len(mol), 1)), None, mol)]
        out[side] = {"molecules": len(ids), "rows": int(len(d)), "fold_sizes": [len(f) for f in folds], "folds": folds}
    out["same_folds"] = out["S1"]["folds"] == out["b75"]["folds"]
    sa = {m: k for k, f in enumerate(out["S1"]["folds"]) for m in f}
    sb = {m: k for k, f in enumerate(out["b75"]["folds"]) for m in f}
    out["molecules_in_another_fold"] = int(sum(sa[m] != sb.get(m) for m in sa))
    for side in ("S1", "b75"):
        out[side].pop("folds")
    out["git_commit"] = git_commit()
    return out


# ----------------------------------------------------------------------------------------------------------- donors

def check_donors() -> dict:
    """The resample override in S1's and the b75 resample tables (tier 1 and tier 2): on every (molecule, key) row both
    hold, the counts the override sets (pop, pop_pmid, pop_patent, n_taxa) are equal, the moved answers (answer rows in
    tier B, whose counts are their donor's) among them. The donor draw reads only the window's tier-B keys with a
    fingerprint, the accepted keys of windows_t{tier}_AB.parquet and the seed, none of which depends on the ranker, so
    the donors are S1's by construction; this checks it on the tables. Tier 1 over the dev set only."""
    import pyarrow.parquet as pq
    from rankers.common import table_name
    from rankers.realistic import final_slice_ids
    fin = final_slice_ids()
    cols = ["molecule_id", "candidate_key", "pop", "pop_pmid", "pop_patent", "n_taxa", "tier_b", "is_answer"]
    out = {}
    for tier in (1, 2):
        a = pq.read_table(MERGE_BUILD / f"rerank_{table_name(tier, True, 'resample', TOP)}.parquet", columns=cols).to_pandas()
        b = pq.read_table(MERGE_BUILD / f"rerank_{table_name(tier, True, 'resample', TOP, TAG)}.parquet", columns=cols).to_pandas()
        for d in (a, b):
            d["molecule_id"] = d["molecule_id"].astype(str)
        if tier == 1:
            a, b = a[~a["molecule_id"].isin(fin)], b[~b["molecule_id"].isin(fin)]
        j = a.merge(b, on=["molecule_id", "candidate_key"], suffixes=("_s1", "_b75"))
        rec = {"rows": [len(a), len(b)], "shared_rows": len(j), "molecules": [int(a["molecule_id"].nunique()), int(b["molecule_id"].nunique())]}
        for c in ("pop", "pop_pmid", "pop_patent", "n_taxa", "tier_b"):
            x, y = j[f"{c}_s1"].to_numpy(float), j[f"{c}_b75"].to_numpy(float)
            rec[c] = int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())
        rec["tier_b_rows_shared"] = int((j["tier_b_s1"] == 1).sum())
        moved = j[(j["tier_b_s1"] == 1) & j["is_answer_s1"]]  # the moved answers (an answer row in tier B: its counts are the donor's)
        rec["moved_answer_rows_shared"] = int(len(moved))
        rec["moved_answer_rows_with_other_counts"] = int(sum((~np.isclose(moved[f"{c}_s1"], moved[f"{c}_b75"], rtol=0, atol=0)).sum() for c in ("pop", "pop_pmid", "pop_patent", "n_taxa")))
        rec["pass"] = all(rec[c] == 0 for c in ("pop", "pop_pmid", "pop_patent", "n_taxa", "tier_b"))
        out[f"t{tier}"] = rec
    out["git_commit"] = git_commit()
    return out


# ----------------------------------------------------------------------------------------------------------- serving

RANKER_BLOCK = {"checkpoint": f"{DATASET_SLUG}/ranker.pt", "pool_embeddings": f"{DATASET_SLUG}/pool_A_embeddings", "local": rel(DATASET), "tag": TAG}
DATASET_FILES = {"ranker.pt": CHECKPOINT, "pool_A_embeddings.npy": Path(f"{POOL_EMBEDDINGS}.npy"), "pool_A_embeddings_keys.parquet": Path(f"{POOL_EMBEDDINGS}_keys.parquet")}


def dataset() -> dict:
    """build/rankers/b75/kaggle_dataset/: the checkpoint as ranker.pt and its tier-A embeddings and keys (hard links:
    the same bytes, no copy), and README.md with their provenance and md5s. Not uploaded."""
    DATASET.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, src in DATASET_FILES.items():
        dst = DATASET / name
        if dst.exists():
            if os.stat(dst).st_ino != os.stat(src).st_ino:
                raise SystemExit(f"{dst} exists and is not a link of {src}")
        else:
            os.link(src, dst)
        files[name] = {"source": rel(src), "md5": md5(dst), "bytes": dst.stat().st_size, "hard_link": os.stat(dst).st_ino == os.stat(src).st_ino}
    lines = ["# mass-spec-ranker-b75", "",
             "The class-2 ranker `final30B75` (E2's recipe, 30 epochs, tier-B hard negatives at a share of 0.75 of the K = 16 in the curriculum",
             "epochs; repository `results/ranker/README.md`, \"final30B: tier-B hard negatives\", run record `results/ranker/final30B75.json`) and",
             "its precomputed tier-A structure embeddings, for the merge variant `merge_rerank_combined3_regroup_top300_b75`",
             "(`predict/merge_params.json`, its `ranker` block; `results/rankers/b75/README.md`). Private; built by `rankers/b75.py dataset`.", "",
             "| file | source | bytes | md5 |", "|---|---|---|---|"]
    lines += [f"| `{n}` | `{f['source']}` | {f['bytes']:,} | `{f['md5']}` |" for n, f in files.items()]
    lines += ["", "The embeddings' key file carries the structure encoder's digest in its metadata; `predict.ranker.RankerScorer` refuses",
              "embeddings whose digest is not the checkpoint's.", ""]
    (DATASET / "README.md").write_text("\n".join(lines))
    files["README.md"] = {"md5": md5(DATASET / "README.md"), "bytes": (DATASET / "README.md").stat().st_size}
    return {"dir": rel(DATASET), "slug": DATASET_SLUG, "files": files, "uploaded": False, "git_commit": git_commit(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def register() -> dict:
    """predict/merge_params.json with merge_rerank_combined3_regroup_top300_b75: S1's variant (its scope, scorers and
    kaggle block) with the b75 model, the ranker block and the dataset mass-spec-ranker-b75 added to the kaggle block. Key
    order kept; every other variant untouched."""
    path = ROOT / "predict" / "merge_params.json"
    params = json.loads(path.read_text())
    cfg = json.loads(json.dumps(params["variants"][S1]))
    model = ROOT / "predict" / f"rerank_model_{LABEL}.json"
    if not model.exists():  # the export lives in build/rankers/b75/models/ (EXPORTS) until it is registered
        for src in (EXPORTS[LABEL], EXPORTS[LABEL].with_name(f"rerank_model_{LABEL}.xgb.json")):
            shutil.copyfile(src, ROOT / "predict" / src.name)
    meta = json.loads(model.read_text()).get("meta", {})
    if meta.get("top") != TOP or meta.get("table_tag") != TAG:
        raise SystemExit(f"{model} was not trained at top {TOP} on the {TAG} tables: {meta.get('top')}, {meta.get('table_tag')}")
    cfg["submission"] = f"{cfg['submission']}; ranker final30B75 (tier-B hard negatives, share 0.75; results/rankers/b75/README.md)"
    cfg["rerank"] = {**cfg["rerank"], "model": model.name}
    cfg["ranker"] = dict(RANKER_BLOCK)
    kg = cfg.setdefault("kaggle", {"datasets": [], "gpu": False, "pip": []})
    if not any(d["slug"] == DATASET_SLUG for d in kg["datasets"]):
        kg["datasets"] = kg["datasets"] + [{"slug": DATASET_SLUG, "local": rel(DATASET)}]
    params["variants"][METHOD] = cfg
    path.write_text(json.dumps(params, indent=2) + "\n")
    return cfg


COMPARE = "compare_b75_vs_s1"  # rankers/scope.py compare --name; the rule's pair is its first
RULE = {"p2B": "0.2", "would_be_A_loss": -0.03, "class1_loss": -0.03}  # README.md, "The rule"


def decide(compare_path: Path | None = None) -> dict:
    """The rule of README.md on the compare record's first pair (b75 against S1): the board at p2B 0.2 (the mean of the
    kept and resampled regrouped tables) above zero with its interval, would-be A and class 1 at least -0.03; with every
    reading of the pair beside it."""
    import rankers.realistic as RL
    doc = json.loads((compare_path or B75_RESULTS / f"{COMPARE}.json").read_text())
    name, v = next(iter(doc["pairs"].items()))
    p = v["realistic"]["paired"][name]
    board = v["boards"]["mean of kept and resampled"]
    b = board[RULE["p2B"]]
    wa, c1 = p[RL.CLASS2A], p[RL.CLASS1]
    rule = {"board at p2B 0.2 > 0, interval above 0": {"delta": b["delta"], "ci95": b["ci95"], "holds": b["delta"] > 0 and b["ci95"][0] > 0},
            "would-be A class2 >= -0.03": {"difference": wa["difference"], "ci95": wa["ci95"], "holds": wa["difference"] >= RULE["would_be_A_loss"]},
            "class 1 (refs >= 1) >= -0.03": {"difference": c1["difference"], "ci95": c1["ci95"], "holds": c1["difference"] >= RULE["class1_loss"]}}
    rule["adopted"] = all(r["holds"] for r in rule.values())
    res = v["secondary"].get("regrouped, counts resampled (not in the rule)")
    t2 = v["secondary"].get("tier2 out of fold (stacked models' own folds)")
    readings = {"class 1, refs >= 1": c1, "class 2, would-be A": wa, "class 2, would-be B (plain rows)": p["class2, would-be B"],
                "regrouped, counts kept": p[RL.REGROUPED], "regrouped, counts resampled": res["paired"] if res else None,
                "tier 2 out of fold, plain rows": t2["plain"]["paired"] if t2 and "plain" in t2 else None,
                "tier 2 out of fold, regrouped lists": t2["retier"]["paired"] if t2 and "retier" in t2 else None,
                "board, mean of kept and resampled": board, "board, kept": v["boards"].get("kept"), "board, resampled": v["boards"].get("resampled")}
    return {"pair": name, "compare": rel(compare_path or B75_RESULTS / f"{COMPARE}.json"), "compare_git_commit": doc["git_commit"],
            "models": {x: {k: v[x][k] for k in ("label", "model", "md5", "top") if k in v[x]} | ({"table_tag": v[x]["table_tag"]} if "table_tag" in v[x] else {})
                       for x in ("a", "b")},
            "rule": rule, "readings": readings, "git_commit": git_commit()}


def decision_markdown(d: dict) -> str:
    def f(x):
        return f"{x['difference']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] (n {x['n']})"
    L = [f"# The rule of results/rankers/b75/README.md on {d['pair']}", "", f"From `{d['compare']}` (code {d['compare_git_commit']}).", "",
         "| condition | value | holds |", "|---|---|---|"]
    for k, r in d["rule"].items():
        if k == "adopted":
            continue
        val = f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]" if "delta" in r else f"{r['difference']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
        L.append(f"| {k} | {val} | {'yes' if r['holds'] else 'no'} |")
    L += ["", f"**Adopted: {'yes' if d['rule']['adopted'] else 'no'}.**", "", "| reading (b75 - S1) | paired difference [95 %] |", "|---|---|"]
    for k, x in d["readings"].items():
        if x is None or k.startswith("board"):
            continue
        if "difference" in x:
            L.append(f"| {k} | {f(x)} |")
        else:
            for c in ("20/40/40", "class1", "class2"):
                if c in x:
                    L.append(f"| {k}, {c} | {f(x[c])} |")
    L += ["", "| expected board delta | p2B 0 | 0.1 | 0.2 | 0.3 |", "|---|---|---|---|---|"]
    for k in ("board, mean of kept and resampled", "board, kept", "board, resampled"):
        b = d["readings"].get(k)
        if b:
            L.append(f"| {k.removeprefix('board, ')} | " + " | ".join(f"{b[s]['delta']:+.4f} [{b[s]['ci95'][0]:+.4f}, {b[s]['ci95'][1]:+.4f}]" for s in ("0", "0.1", "0.2", "0.3")) + " |")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("inputs", "check-windows", "check-path", "coverage", "check-donors", "dataset", "register", "decide", "check-folds", "aliases"))
    ap.add_argument("--trial-dir", default=str(B75_BUILD / "check_final30"), help="check-path: the trial build's directory")
    a = ap.parse_args()
    if a.what == "inputs":
        doc = inputs()
        dump(doc, B75_RESULTS / "inputs.json")
    elif a.what == "check-path":
        doc = check_path(Path(a.trial_dir))
        dump(doc, B75_RESULTS / "path_check.json")
    elif a.what == "aliases":
        doc = aliases()
        dump(doc, B75_RESULTS / "aliases.json")
    elif a.what == "check-folds":
        doc = check_folds()
        dump(doc, B75_RESULTS / "folds_check.json")
    elif a.what == "check-windows":
        doc = check_windows()
        dump(doc, B75_RESULTS / "windows_check.json")
    elif a.what == "coverage":
        doc = coverage()
        dump(doc, B75_RESULTS / "coverage.json")
        (B75_RESULTS / "coverage.md").write_text(coverage_markdown(doc) + "\n")
        print(coverage_markdown(doc))
    elif a.what == "check-donors":
        doc = check_donors()
        dump(doc, B75_RESULTS / "donors_check.json")
    elif a.what == "decide":
        doc = decide()
        dump(doc, B75_RESULTS / "decision.json")
        (B75_RESULTS / "decision.md").write_text(decision_markdown(doc) + "\n")
        print(decision_markdown(doc))
        return
    elif a.what == "dataset":
        doc = dataset()
        dump(doc, B75_RESULTS / "dataset.json")
    else:
        doc = register()
    print(json.dumps(doc, indent=1, default=str))


if __name__ == "__main__":
    main()
