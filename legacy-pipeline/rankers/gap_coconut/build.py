"""gap-coconut: COCONUT's own documentation of a structure as ten quick-screen columns (the gap round, 6 November 2026).

Builds the five column blocks rankers/quickscreen.py wants, the pre-fit table (step 1 of the brief) and the join's
coverage against the pool's `in_coconut` flag.

Columns (fixed in the brief). Raw, per candidate, 0 for a structure COCONUT lacks: coco_in, coco_collections,
coco_organisms, coco_dois (counts of the `|`-separated entries), coco_synonyms (ln(1 + count)), coco_annotation (the
annotation level), coco_has_cas, coco_doc = ln(1 + collections) + ln(1 + organisms) + ln(1 + dois). Within the list
(one condition and molecule_id, over the table's rows): coco_doc_rank (1 = highest, ties averaged) and coco_doc_gap
(coco_doc minus the best other row's; NaN in a one-row list).

Join: the first 14 characters of COCONUT's standard_inchi_key against candidate_key, each count the maximum over the
COCONUT rows that share a block. The CSV is raw and untrusted: parsed with pandas `usecols` only.

The resampled tables' rule: a retiered answer (is_answer and tier_b == 1) takes the eight raw values of one donor row,
a tier-B non-answer row of the same list drawn with rankers.regroup.donor(molecule_id, keys); it keeps its own when
the list has none. The donor is drawn from the list's rows (the tables' own donor was drawn from the whole 5 ppm
window and is not recorded). The within-list columns are computed after the substitution.

Tier-1 tables are read through a filter on the GLACIER-clean dev molecules (class1 and class2 rows), so no row of the
final slice is loaded.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec python -I rankers/gap_coconut/build.py \
      --blocks build/gap_coconut/blocks --record results/gap/coconut/blocks.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BUNDLE = INPUT / "build/lab/bundles/9f91b972317fd6c8c057909cefd29318162ea3ce146cc2b46d38642dc58c23df"
CSV = INPUT / "data/coconut/coconut_csv-10-2026.csv"
POOL = INPUT / "build/pool/pool.parquet"
KEEP_IDS = INPUT / "build/rankers/regroup/dev_glacier_clean.txt"
FINAL = INPUT / "benchmark/frozen/final_slice_t1.txt"
TABLES = {  # name: (path, tier 1?, resampled?)
    "t2_ordinary": (BUNDLE / "candidates_t2_ordinary/candidates.parquet", False, False),
    "t2_resampled": (BUNDLE / "candidates_t2_resampled/candidates.parquet", False, True),
    "t1_ordinary": (INPUT / "build/merge/rerank_t1_top300.parquet", True, False),
    "t1_kept": (INPUT / "build/merge/rerank_t1_retier_top300.parquet", True, False),
    "t1_resampled": (INPUT / "build/merge/rerank_t1_retier_resample_top300.parquet", True, True),
}
KEY = ["condition", "molecule_id", "candidate_key"]
RAW = ["coco_in", "coco_collections", "coco_organisms", "coco_dois", "coco_synonyms", "coco_annotation", "coco_has_cas", "coco_doc"]
COLS = RAW + ["coco_doc_rank", "coco_doc_gap"]
BOOT, SEED, TOP = 2000, 0, 25


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def ids(path: Path) -> set:
    return {s.strip() for s in Path(path).read_text().split("\n") if s.strip()}


def coconut() -> tuple[pd.DataFrame, dict]:
    """Per 14-character block the eight raw columns (index: the block), and what the parse saw."""
    use = ["standard_inchi_key", "annotation_level", "organisms", "collections", "dois", "synonyms", "cas"]
    df = pd.read_csv(CSV, usecols=use, dtype=str, keep_default_na=False)
    key = df["standard_inchi_key"].str.strip().str.slice(0, 14)
    ok = (key.str.len() == 14).to_numpy()

    def count(col: str) -> np.ndarray:
        s = df[col].str.strip()
        return np.where(s == "", 0, s.str.count(r"\|") + 1).astype(np.float64)

    t = pd.DataFrame({"key": key, "coco_collections": count("collections"), "coco_organisms": count("organisms"),
                      "coco_dois": count("dois"), "n_synonyms": count("synonyms"),
                      "coco_annotation": pd.to_numeric(df["annotation_level"], errors="coerce").fillna(0.0).to_numpy(np.float64),
                      "coco_has_cas": (df["cas"].str.strip() != "").to_numpy(np.float64)})[ok]
    g = t.groupby("key", sort=True).max()
    g["coco_in"] = 1.0
    g["coco_synonyms"] = np.log1p(g.pop("n_synonyms"))
    g["coco_doc"] = np.log1p(g["coco_collections"]) + np.log1p(g["coco_organisms"]) + np.log1p(g["coco_dois"])
    g = g[RAW].astype(np.float64)
    note = {"file": str(CSV), "sha256": sha256(CSV), "licence": "CC0 1.0 (data/coconut/SOURCE.md)", "rows": int(len(df)),
            "rows_without_a_key": int((~ok).sum()), "blocks": int(len(g)), "rows_sharing_a_block": int(ok.sum() - len(g)),
            "fields_read": use, "field_not_used": "name (none of the ten fixed columns needs it)",
            "annotation_levels": {str(k): int(v) for k, v in g["coco_annotation"].value_counts().sort_index().items()},
            "share_of_blocks": {c: round(float((g[c] > 0).mean()), 4) for c in ("coco_organisms", "coco_dois", "coco_has_cas", "coco_synonyms")}}
    return g, note


def within(values: np.ndarray, lst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row the rank of its value in its list (1 = highest, ties averaged) and the gap to the best other row."""
    s = pd.Series(values)
    rank = s.groupby(lst).rank(method="average", ascending=False).to_numpy(np.float64)
    order = np.lexsort((-values, lst))
    sl, sv = lst[order], values[order]
    first = np.r_[True, sl[1:] != sl[:-1]]
    pos = np.arange(len(sl)) - np.maximum.accumulate(np.where(first, np.arange(len(sl)), 0))
    n_lists = int(lst.max()) + 1
    m1, m2 = np.full(n_lists, np.nan), np.full(n_lists, np.nan)
    m1[sl[pos == 0]] = sv[pos == 0]
    m2[sl[pos == 1]] = sv[pos == 1]  # equals m1 when the top is tied; NaN in a one-row list
    other = np.where(values == m1[lst], m2[lst], m1[lst])
    return rank, values - other


def build(name: str, coco: pd.DataFrame, keep: set) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """The block of one table, the table's rows it was built from (with the row's own coco_in), and counts."""
    from rankers import regroup
    path, tier1, resampled = TABLES[name]
    filters = [("condition", "in", ["class1", "class2"]), ("molecule_id", "in", sorted(keep))] if tier1 else None
    df = pd.read_parquet(path, columns=KEY + ["is_answer", "tier_b", "pop"], filters=filters)
    for c in KEY:
        df[c] = df[c].astype(str)
    df = df.reset_index(drop=True)
    if df.duplicated(KEY).any():
        raise SystemExit(f"{name}: duplicate keys in the table")
    if tier1 and not set(df.molecule_id) <= keep:
        raise SystemExit(f"{name}: rows outside the kept dev molecules")
    raw = coco.reindex(df["candidate_key"]).fillna(0.0).to_numpy(np.float64)
    df["own_coco_in"] = raw[:, 0]
    lst = df.groupby(["condition", "molecule_id"], sort=False).ngroup().to_numpy()
    note = {"table": str(path), "rows": int(len(df)), "lists": int(lst.max()) + 1, "molecules": int(df.molecule_id.nunique()),
            "conditions": {str(k): int(v) for k, v in df.condition.value_counts().items()},
            "share_rows_coco_in": round(float(raw[:, 0].mean()), 4)}
    if resampled:
        is_ans = df["is_answer"].to_numpy(bool)
        tier_b = (df["tier_b"].to_numpy(np.float64) == 1.0)
        answers = np.flatnonzero(is_ans & tier_b)
        donors = np.flatnonzero(tier_b & ~is_ans)
        keys = df["candidate_key"].to_numpy()
        by_list: dict[int, dict[str, int]] = {}
        for i in donors:
            by_list.setdefault(int(lst[i]), {})[keys[i]] = int(i)
        own = raw[answers].copy()
        mol = df["molecule_id"].to_numpy()
        replaced = none = 0
        new = raw.copy()
        for i in answers:
            pool = by_list.get(int(lst[i]), {})
            d = regroup.donor(mol[i], list(pool))
            if d is None:
                none += 1
                continue
            new[i] = raw[pool[d]]
            replaced += 1
        note["resample"] = {"retiered_answers": int(len(answers)), "took_a_donor": replaced, "no_donor_kept_own": none,
                            "answers_own_coco_in": round(float(own[:, 0].mean()), 4) if len(answers) else None,
                            "answers_coco_in_after": round(float(new[answers, 0].mean()), 4) if len(answers) else None,
                            "answers_own_coco_doc_mean": round(float(own[:, 7].mean()), 4) if len(answers) else None,
                            "answers_coco_doc_mean_after": round(float(new[answers, 7].mean()), 4) if len(answers) else None,
                            "donor": "one tier-B non-answer row of the same list, rankers.regroup.donor(molecule_id, keys), drawn from "
                                     "the list's rows (the tables' own donor came from the whole 5 ppm window and is not recorded)"}
        raw = new
    rank, gap = within(raw[:, 7], lst)
    block = df[KEY].copy()
    for j, c in enumerate(RAW):
        block[c] = raw[:, j]
    block["coco_doc_rank"], block["coco_doc_gap"] = rank, gap
    values = block[COLS].to_numpy(np.float64)
    if np.isinf(values).any():
        raise SystemExit(f"{name}: infinite values")
    note["nan_rows_gap"] = int(np.isnan(gap).sum())
    return block, df, note


def pool_flags(keys: set) -> pd.Series:
    """The pool's in_coconut flag of `keys` (only molecule_key and in_coconut are read)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    wanted = pa.array(sorted(keys), pa.large_string())
    n = pq.ParquetFile(POOL).metadata.num_row_groups

    def part(i: int):
        t = pq.ParquetFile(POOL).read_row_group(i, columns=["molecule_key", "in_coconut"])
        return t.filter(pc.is_in(t["molecule_key"], value_set=wanted))

    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        t = pa.concat_tables(list(ex.map(part, range(n)))).to_pandas()
    return t.groupby(t["molecule_key"].astype(str))["in_coconut"].any()


def reciprocal(df: pd.DataFrame, col: str) -> pd.Series:
    """Per list the reciprocal rank at 25 of its answer when the list is ordered by `col` alone (higher first, NaN last;
    ties take the mean rank; 0 when the list holds no answer). No metric-key deduplication: a diagnostic."""
    s = df[col].fillna(-np.inf).to_numpy(np.float64)
    ans = df["is_answer"].to_numpy(bool)
    best = pd.Series(np.where(ans, s, -np.inf)).groupby(df["list"].to_numpy()).transform("max").to_numpy()
    has = pd.Series(ans).groupby(df["list"].to_numpy()).transform("any").to_numpy()
    g = pd.DataFrame({"list": df["list"].to_numpy(), "higher": (~ans) & (s > best), "tie": (~ans) & (s == best), "has": has}).groupby("list")
    rank = 1.0 + g["higher"].sum() + g["tie"].sum() / 2.0
    return pd.Series(np.where(g["has"].first() & (rank <= TOP), 1.0 / rank, 0.0), index=rank.index)


def interval(x: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def step1(rows: pd.DataFrame, block: pd.DataFrame) -> dict:
    """The pre-fit table on the tier-1 ordinary table's class-2 lists of the GLACIER-clean dev molecules."""
    wb = pd.read_parquet(INPUT / "build/merge/features_t1_AB.parquet", columns=["molecule_id", "would_be"]).drop_duplicates("molecule_id")
    wb = dict(zip(wb.molecule_id.astype(str), wb.would_be.astype(str)))
    refs = pd.read_parquet(INPUT / "build/benchmark/tier1_answers.parquet", columns=["molecule_id", "refs"])
    refs = dict(zip(refs.molecule_id.astype(str), refs.refs.astype(str)))
    df = rows[KEY + ["is_answer", "pop"]].copy()
    df["coco_in"], df["coco_doc"] = block["coco_in"].to_numpy(), block["coco_doc"].to_numpy()
    df = df[df.condition == "class2"].reset_index(drop=True)
    df["list"] = df["molecule_id"]
    rr = pd.DataFrame({"coco_doc": reciprocal(df, "coco_doc"), "pop": reciprocal(df, "pop")})
    ans = df[df.is_answer].groupby("list").agg(coco_in=("coco_in", "max"), doc=("coco_doc", "max"))
    riv = df[~df.is_answer].groupby("list").agg(coco_in=("coco_in", "mean"), doc=("coco_doc", "max"), n=("coco_in", "size"), k=("coco_in", "sum"))
    per = rr.join(ans.add_prefix("answer_"), how="left").join(riv.add_prefix("rival_"), how="left")
    per["would_be"] = [wb.get(m) for m in per.index]
    per["refs0"] = [refs.get(m) == "0" for m in per.index]
    out = {}
    for w in ("A", "B"):
        for zero, label in ((True, "refs == 0"), (False, "refs >= 1")):
            p = per[(per.would_be == w) & (per.refs0 == zero)]
            if not len(p):
                continue
            has = p["answer_doc"].notna()
            best_rival = p["rival_doc"].fillna(-np.inf)
            d = (p["coco_doc"] - p["pop"]).to_numpy(np.float64)
            out[f"would-be {w}, {label}"] = {
                "lists": int(len(p)), "lists_with_the_answer": int(has.sum()),
                "answers_coco_in": round(float(p.loc[has, "answer_coco_in"].mean()), 4) if has.any() else None,
                "rivals_coco_in": round(float(p["rival_k"].sum() / p["rival_n"].sum()), 4),
                "answer_strictly_highest_coco_doc": round(float((has & (p["answer_doc"] > best_rival)).mean()), 4),
                "answer_highest_or_tied_coco_doc": round(float((has & (p["answer_doc"] >= best_rival)).mean()), 4),
                "mrr_by_coco_doc": round(float(p["coco_doc"].mean()), 4), "mrr_by_coco_doc_ci95": interval(p["coco_doc"].to_numpy(np.float64)),
                "mrr_by_pop": round(float(p["pop"].mean()), 4), "mrr_by_pop_ci95": interval(p["pop"].to_numpy(np.float64)),
                "coco_doc_minus_pop": round(float(d.mean()), 4), "coco_doc_minus_pop_ci95": interval(d)}
    return {"what": "tier-1 ordinary table (rerank_t1_top300), class-2 lists of the GLACIER-clean dev molecules; each list ordered by "
                    "one column alone, MRR@25 with ties at the mean rank, 0 when the answer is not in the list, no metric-key "
                    f"deduplication; intervals: bootstrap over molecules, {BOOT} resamples, seed {SEED}",
            "groups": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--blocks", required=True, help="a new directory for the five block files")
    ap.add_argument("--record", required=True, help="the JSON record to write (must not exist)")
    a = ap.parse_args()
    blocks, record = Path(a.blocks).resolve(), Path(a.record).resolve()
    if record.exists():
        raise SystemExit(f"{record} exists: completed evidence is not overwritten")
    blocks.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    keep = ids(KEEP_IDS)
    if keep & ids(FINAL):
        raise SystemExit("the kept dev molecules overlap the final slice")
    coco, doc_coco = coconut()
    log(f"COCONUT: {doc_coco['rows']} rows, {doc_coco['blocks']} blocks ({time.time() - t0:.0f} s)")
    doc = {"what": "gap-coconut blocks (rankers/gap_coconut/build.py)", "columns": COLS, "coconut": doc_coco, "tables": {}}
    frames, keys = {}, set()
    for name in TABLES:
        block, rows, note = build(name, coco, keep)
        path = blocks / f"{name}.parquet"
        block.to_parquet(path, index=False)
        note["block"] = {"path": str(path), "sha256": sha256(path)}
        doc["tables"][name] = note
        frames[name] = rows
        keys |= set(rows["candidate_key"])
        if name == "t1_ordinary":
            doc["step1"] = step1(rows, block)
        log(f"{name}: {note['rows']} rows, {note['lists']} lists, coco_in {note['share_rows_coco_in']}" +
            (f", resample {note['resample']['took_a_donor']}/{note['resample']['retiered_answers']}" if "resample" in note else ""))
    flags = pool_flags(keys)
    log(f"pool flags for {len(flags)} of {len(keys)} candidate keys ({time.time() - t0:.0f} s)")
    cover = {}
    tot = np.zeros(4)
    for name, rows in frames.items():
        f = rows["candidate_key"].map(flags)
        in_pool = f.notna().to_numpy()
        flagged = f.fillna(False).to_numpy(bool)
        matched = rows["own_coco_in"].to_numpy() == 1.0
        c = np.array([flagged.sum(), (flagged & matched).sum(), (matched & ~flagged).sum(), (~in_pool).sum()], np.float64)
        tot += c
        cover[name] = {"rows_pool_in_coconut": int(c[0]), "of_which_joined": int(c[1]), "share_joined": round(float(c[1] / max(c[0], 1)), 4),
                       "rows_joined_but_not_flagged": int(c[2]), "rows_with_key_not_in_pool": int(c[3])}
    cover["all"] = {"rows_pool_in_coconut": int(tot[0]), "of_which_joined": int(tot[1]), "share_joined": round(float(tot[1] / max(tot[0], 1)), 4),
                    "rows_joined_but_not_flagged": int(tot[2]), "rows_with_key_not_in_pool": int(tot[3])}
    doc["join_coverage"] = {"what": "candidate rows the pool flags in_coconut (build/pool/pool.parquet) that the 14-character join matched, "
                                    "by the row's own key, before any donor substitution; the rest was not repaired", **cover}
    doc["seconds"] = round(time.time() - t0, 1)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"step1": doc["step1"], "join_coverage": doc["join_coverage"]}, indent=1), flush=True)
    log(f"done in {doc['seconds']} s -> {record}")


if __name__ == "__main__":
    main()
