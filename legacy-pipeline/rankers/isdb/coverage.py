"""ISDB's coverage (results/rankers/isdb/README.md): how many of the pool's tier-A and tier-B rows have an ISDB
prediction, how many of the benchmark's answers (tier 1's dev set, the final slice excluded and never read; tier 2) and
of CASMI 2022's 392 new molecules do, by would-be class; and the membership trap on the training tier: the AUC of "has an
ISDB prediction" for "is the answer" over tier 2's plain rows at the submitted scope (and the regrouped lists, where the
scorer's rule leaves the retiered answer NaN). No model is read; the candidate tables, the pool and the index only.

  .venv/bin/python -I rankers/isdb/coverage.py          # results/rankers/isdb/coverage.json and .md

"Has a prediction" is by metric key (the answer's or the pool row's SMILES keyed as the competition keys it). A pool row
is valued by the scorer only when it is a tier-A row whose key the shipped map holds (isdb_tierA.parquet) and the list
holds it as tier A; the tier-B rows are counted by their pool key (the InChIKey first block) against the entries'
metric keys and InChIKey first blocks, since keying 92 million SMILES is out of reach. After the score tables exist,
`--scores` adds the same AUC on the score tables' isdb_cos (a value present), which is what the trees see.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from rankers.common import BENCH_BUILD, BUILD, MERGE_BUILD, POOL, RESULTS, ROOT, dump, git_commit, log, read_ids  # noqa: E402

OUT = BUILD / "isdb"
DATASET = OUT / "kaggle_dataset"
REC = RESULTS / "isdb"
FINAL_SLICE = ROOT / "benchmark" / "frozen" / "final_slice_t1.txt"
CASMI_ANSWERS = ROOT / "build" / "rankers" / "casmi2022" / "answers.parquet"


def entries() -> pd.DataFrame:
    t = pq.read_table(OUT / "isdb_keys_all.parquet").to_pandas()
    t["inchikey14"] = t["inchikey"].str[:14]
    return t


def tier_map() -> dict:
    t = pq.read_table(DATASET / "isdb_tierA.parquet")
    return dict(zip(t.column("candidate_key").to_pylist(), t.column("metric_key").to_pylist()))


def pool_counts(ent: pd.DataFrame, tmap: dict) -> dict:
    """Tier-A rows by the metric key of their SMILES (the map), tier-B rows by their pool key; the entries placed."""
    keys_any = set(ent["metric_key"]) | set(ent["inchikey14"])
    by_pol = {p: set(ent.loc[ent["polarity"] == p, "metric_key"]) for p in (1, -1)}
    tb_hit, tb_rows, ta_rows, ta_key_hit = 0, 0, 0, 0
    tb_keys = set()
    vs = pa.array(sorted(keys_any))
    f = pq.ParquetFile(POOL)
    for b in f.iter_batches(batch_size=1 << 21, columns=["molecule_key", "tier"]):
        tier = b.column(1)
        isb = pc.equal(tier, "B")
        hit = pc.is_in(b.column(0), value_set=vs)
        tb_rows += int(pc.sum(isb).as_py() or 0)
        ta_rows += int(pc.sum(pc.invert(isb)).as_py() or 0)
        both = pc.and_(isb, hit)
        n = int(pc.sum(both).as_py() or 0)
        if n:
            tb_hit += n
            tb_keys |= set(pc.filter(b.column(0), both).to_pylist())
        ta_key_hit += int(pc.sum(pc.and_(pc.invert(isb), hit)).as_py() or 0)
    mapped_keys = set(tmap.values())
    unplaced = set(ent["metric_key"]) - mapped_keys
    ent_u = ent[ent["metric_key"].isin(unplaced)].drop_duplicates("metric_key")
    in_b = ent_u["metric_key"].isin(tb_keys) | ent_u["inchikey14"].isin(tb_keys)
    return {"tier_a_rows": ta_rows, "tier_b_rows": tb_rows,
            "tier_a_rows_with_prediction": len(tmap), "tier_a_share": round(len(tmap) / ta_rows, 4),
            "tier_a_rows_with_pos": sum(v in by_pol[1] for v in tmap.values()), "tier_a_rows_with_neg": sum(v in by_pol[-1] for v in tmap.values()),
            "tier_a_rows_by_pool_key_only": ta_key_hit,
            "tier_b_rows_by_pool_key": tb_hit, "tier_b_share": tb_hit / tb_rows if tb_rows else None,
            "entries_metric_keys": int(ent["metric_key"].nunique()), "entries_on_a_tier_a_row": len(mapped_keys),
            "entries_on_a_tier_b_row_only_by_key": int(in_b.sum()), "entries_not_in_pool_by_key": int((~in_b).sum())}


SPOT = {"quercetin": "REFJWTPEDVJJIY", "kaempferol": "IYRMWMYZSQPJKC", "luteolin": "IQPNAANSBPBGFQ", "apigenin": "KZNIFHPLKGYRTM",
        "naringenin": "FTVWIRXFELQLPI", "chlorogenic acid": "CWVRJTMFETXNAD", "caffeine": "RYYVLZVUVIJVGH", "nicotine": "SNICXCGAKADSCV",
        "morphine": "BQJCRHHNABKAKU", "rutin": "IKGXIBQEEMLURG", "artemisinin": "BLUAFEHZUWYNDE", "berberine": "YBHILYKTIRIUTE",
        "paclitaxel": "RCINICONZNJXQF", "camptothecin": "VSJKWCGYPAHWDS"}  # well-known natural products, by InChIKey first block


def spot_checks() -> dict:
    """Which of SPOT have a record in each parsed file (by the record's InChIKey first block), before any filter."""
    out = {}
    for which in ("pos", "neg"):
        t = pq.read_table(OUT / f"parsed_{which}.parquet", columns=["inchikey", "formula"]).to_pandas()
        ik = set(t["inchikey"].str[:14])
        out[which] = {name: k in ik for name, k in SPOT.items()}
        out[which]["records_C15H10O7"] = int((t["formula"] == "C15H10O7").sum())
    return out


def answer_rows(tier: int) -> pd.DataFrame:
    """Tier `tier`'s answers with their metric key (the competition's, from the answer's SMILES) and would-be class;
    tier 1 without the final slice."""
    from benchmark.scorer import key_and_composition
    from benchmark.merge_build_report import would_be_tiers
    a = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "smiles", "molecule_key", "slice"])
    a["molecule_id"] = a["molecule_id"].astype(str)
    if tier == 1:
        drop = read_ids(FINAL_SLICE)
        a = a[~a["molecule_id"].isin(drop)]
        wb = would_be_tiers()
        a["would_be"] = a["molecule_id"].map(wb).fillna("?")
    else:
        a["would_be"] = "A"
    a["metric_key"] = [key_and_composition(s)[0] for s in a["smiles"]]
    return a


def coverage_rows(df: pd.DataFrame, ent: pd.DataFrame, tmap: dict, group: str) -> dict:
    pos, neg = set(ent.loc[ent["polarity"] == 1, "metric_key"]), set(ent.loc[ent["polarity"] == -1, "metric_key"])
    on_a = set(tmap.values())
    out = {}
    for g, sub in [("all", df)] + [(str(k), v) for k, v in df.groupby(group, sort=True)]:
        mk = sub["metric_key"]
        out[g] = {"n": len(sub), "with_pos": int(mk.isin(pos).sum()), "with_neg": int(mk.isin(neg).sum()),
                  "with_either": int((mk.isin(pos) | mk.isin(neg)).sum()), "on_a_tier_a_row": int(mk.isin(on_a).sum())}
        out[g]["share_either"] = round(out[g]["with_either"] / max(out[g]["n"], 1), 4)
    return out


def auc_binary(score: np.ndarray, label: np.ndarray) -> float | None:
    """AUC of a score for a label (ties count half)."""
    score, label = np.asarray(score, np.float64), np.asarray(label, bool)
    p, n = label.sum(), (~label).sum()
    if p == 0 or n == 0:
        return None
    from scipy.stats import rankdata
    r = rankdata(score)
    return float((r[label].sum() - p * (p + 1) / 2) / (p * n))


def membership(table: str, has_fn, label: str, ids: set | None = None, ids_label: str | None = None) -> dict:
    """The AUC of has-a-prediction for is-the-answer over a candidate table's rows: pooled over the rows (class 2, all
    conditions), over the tier-A rows only, and the mean within-list AUC (lists with an answer row and a decoy row);
    `ids` restricts the molecules (tier 1: the dev set's would-be groups, a table statistic as poolprior's flag rates)."""
    t = pd.read_parquet(MERGE_BUILD / f"rerank_{table}.parquet", columns=["condition", "molecule_id", "candidate_key", "tier_b", "is_answer"])
    t["molecule_id"] = t["molecule_id"].astype(str)
    if ids is not None:
        t = t[t["molecule_id"].isin(ids)].reset_index(drop=True)
    t["has"] = has_fn(t)
    out = {"table": f"build/merge/rerank_{table}.parquet", "has": label} | ({"molecules": ids_label} if ids_label else {})
    for cond in ("class2", "all"):
        s = t if cond == "all" else t[t["condition"] == "class2"]
        ta = s[s["tier_b"] == 0]
        ans, dec = s[s["is_answer"]], s[~s["is_answer"]]
        within = []
        for _, g in s.groupby(["condition", "molecule_id"], sort=False):
            a = auc_binary(g["has"].to_numpy(np.float64), g["is_answer"].to_numpy(bool))
            if a is not None:
                within.append(a)
        out[cond] = {"rows": len(s), "answer_rows": len(ans), "molecules": int(s["molecule_id"].nunique()),
                     "answer_rows_with": round(float(ans["has"].mean()), 4) if len(ans) else None,
                     "decoy_rows_with": round(float(dec["has"].mean()), 4) if len(dec) else None,
                     "auc_rows": auc_binary(s["has"], s["is_answer"]), "auc_tier_a_rows": auc_binary(ta["has"], ta["is_answer"]),
                     "tier_a_answer_rows_with": round(float(ta.loc[ta["is_answer"], "has"].mean()), 4) if ta["is_answer"].any() else None,
                     "tier_a_decoy_rows_with": round(float(ta.loc[~ta["is_answer"], "has"].mean()), 4) if (~ta["is_answer"]).any() else None,
                     "auc_within_lists_mean": float(np.mean(within)) if within else None, "lists": len(within)}
        for k in ("auc_rows", "auc_tier_a_rows", "auc_within_lists_mean"):
            out[cond][k] = round(out[cond][k], 4) if out[cond][k] is not None else None
    return out


def markdown(doc: dict) -> str:
    L = [f"# ISDB coverage and the membership trap ({doc['finished'][:10]}, `rankers/isdb/coverage.py`, commit {doc['git_commit']})", ""]
    p = doc["pool"]
    L += ["## The pool", "", "| | rows | with an ISDB prediction | share |", "|---|---|---|---|",
          f"| tier A (by the metric key of the row's SMILES) | {p['tier_a_rows']:,} | {p['tier_a_rows_with_prediction']:,} "
          f"(positive {p['tier_a_rows_with_pos']:,}, negative {p['tier_a_rows_with_neg']:,}) | {p['tier_a_share']:.2%} |",
          f"| tier B (by the pool key) | {p['tier_b_rows']:,} | {p['tier_b_rows_by_pool_key']:,} | {p['tier_b_share']:.4%} |", "",
          f"Of the index's {p['entries_metric_keys']:,} metric keys, {p['entries_on_a_tier_a_row']:,} are a tier-A row's, "
          f"{p['entries_on_a_tier_b_row_only_by_key']:,} only a tier-B row's (by key) and {p['entries_not_in_pool_by_key']:,} in no pool row by key.", ""]
    L += ["## The answers", "", "| set | group | n | positive | negative | either | share | on a tier-A row |", "|---|---|---|---|---|---|---|---|"]
    for name, groups in doc["answers"].items():
        for g, v in groups.items():
            L.append(f"| {name} | {g} | {v['n']} | {v['with_pos']} | {v['with_neg']} | {v['with_either']} | {v['share_either']:.1%} | {v['on_a_tier_a_row']} |")
    L += ["", "## The membership trap: AUC of \"has an ISDB prediction\" for \"is the answer\"", "",
          "| table | has | condition | rows | answer rows with | decoy rows with | AUC, rows | AUC, tier-A rows | tier-A answer / decoy rows with | mean within-list AUC (lists) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in doc["membership"]:
        for cond in ("class2", "all"):
            v = m[cond]
            L.append(f"| `{m['table'].split('/')[-1]}`{' ' + m['molecules'] if 'molecules' in m else ''} | {m['has']} | {cond} | {v['rows']:,} | {v['answer_rows_with']} | {v['decoy_rows_with']} | "
                     f"{v['auc_rows']} | {v['auc_tier_a_rows']} | {v['tier_a_answer_rows_with']} / {v['tier_a_decoy_rows_with']} | "
                     f"{v['auc_within_lists_mean']} ({v['lists']:,}) |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores", action="store_true", help="also the AUC of a value present in the score tables (after rankers/score.py)")
    a = ap.parse_args()
    t0 = time.time()
    ent, tmap = entries(), tier_map()
    doc = {"pool": pool_counts(ent, tmap), "spot_checks": spot_checks()}
    log(f"pool: {doc['pool']}")
    t1 = answer_rows(1)
    t2 = answer_rows(2)
    c = pd.read_parquet(CASMI_ANSWERS, columns=["molecule_id", "metric_key", "would_be", "in_cleaned_table", "pool_tier", "collection"])
    new = c[~c["in_cleaned_table"]]
    doc["answers"] = {"tier 1 dev (final slice excluded)": coverage_rows(t1, ent, tmap, "would_be"),
                      "tier 1 dev by slice": {k: v for k, v in coverage_rows(t1, ent, tmap, "slice").items() if k != "all"},
                      "tier 2": coverage_rows(t2, ent, tmap, "would_be"),
                      "CASMI 2022 new molecules": coverage_rows(new, ent, tmap, "would_be"),
                      "CASMI 2022 new by collection": {k: v for k, v in coverage_rows(new, ent, tmap, "collection").items() if k != "all"},
                      "CASMI 2022 in the cleaned table": coverage_rows(c[c["in_cleaned_table"]], ent, tmap, "would_be")}
    doc["answer_key_check"] = {"tier1_molecule_key_equals_metric_key": int((t1["molecule_key"] == t1["metric_key"]).sum()), "tier1_n": len(t1),
                               "tier2_molecule_key_equals_metric_key": int((t2["molecule_key"] == t2["metric_key"]).sum()), "tier2_n": len(t2)}
    in_map = lambda t: t["candidate_key"].isin(set(tmap)).to_numpy()  # noqa: E731
    rule = lambda t: (t["candidate_key"].isin(set(tmap)) & (t["tier_b"] == 0)).to_numpy()  # noqa: E731
    doc["membership"] = [membership("t2_top300", in_map, "key in the tier-A map (membership, the tier ignored)"),
                         membership("t2_top300", rule, "the scorer's rule (map and held as tier A)"),
                         membership("t2_retier_resample_top300", in_map, "key in the tier-A map (membership, the tier ignored)"),
                         membership("t2_retier_resample_top300", rule, "the scorer's rule (map and held as tier A)")]
    for g in ("A", "B"):  # tier 1's dev set by would-be group: what the trees would meet there (no model read)
        ids = set(t1.loc[t1["would_be"] == g, "molecule_id"])
        doc["membership"].append(membership("t1_top300", rule, "the scorer's rule (map and held as tier A)", ids, f"tier 1 dev, would-be {g} ({len(ids)})"))
    if a.scores:
        from rankers.common import score_path

        def scored(table, tier, retier, variant):
            def fn(t):
                s = pd.read_parquet(score_path("isdb", tier, retier, None, variant, top=300), columns=["condition", "molecule_id", "candidate_key", "isdb_cos"])
                s["molecule_id"] = s["molecule_id"].astype(str)
                j = t.merge(s, on=["condition", "molecule_id", "candidate_key"], how="left", validate="one_to_one")
                return j["isdb_cos"].notna().to_numpy()
            return fn
        doc["membership"] += [membership("t2_top300", scored("t2_top300", 2, False, None), "isdb_cos present in the score table"),
                              membership("t2_retier_resample_top300", scored("t2_retier_resample_top300", 2, True, "resample"), "isdb_cos present in the score table")]
    doc["git_commit"] = git_commit()
    doc["seconds"] = round(time.time() - t0, 1)
    doc["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    dump(doc, REC / "coverage.json")
    (REC / "coverage.md").write_text(markdown(doc))
    log(f"wrote {REC / 'coverage.json'} ({doc['seconds']} s)")


if __name__ == "__main__":
    main()
