"""The records of the benchmark-hygiene branch (results/benchmark/hygiene/README.md): one subcommand per finding, each
writing a JSON record next to the README from committed files, the build tables and the main branch's versions of the
files it changed (read with `git show <base>:<path>`).

  .venv/bin/python -I benchmark/hygiene.py f6              # precursor_count before and after the masked tie-break counts
  .venv/bin/python -I benchmark/hygiene.py f3              # the class-2 sets of the realistic readings, checked on S5
  .venv/bin/python -I benchmark/hygiene.py f2-mask         # the twins and the rows the twin rule hides per tier and condition
  .venv/bin/python -I benchmark/hygiene.py f2-dedup        # why clean/combine.py's deduplication kept the twins (read only)
  .venv/bin/python -I benchmark/hygiene.py f2-tables       # the rebuilt tier-2 tables against the copies taken before
  .venv/bin/python -I benchmark/hygiene.py f2-anchors      # the tier-2 anchors before and after the twin mask
  .venv/bin/python -I benchmark/hygiene.py f5              # the frag2 stack's tier-2 out-of-fold readings: before, in sample, per fold
  .venv/bin/python -I benchmark/hygiene.py f4              # the contrastive model's validation molecules by would-be tier (count only)
  .venv/bin/python -I benchmark/hygiene.py f1-class3       # merge_rerank's class 3 before and after the alias hiding, the residual hits
  .venv/bin/python -I benchmark/hygiene.py f1-dedup        # S5's first 25 with two rows of one metric key, and what a dedup would gain
  .venv/bin/python -I benchmark/hygiene.py metric-keys     # build/rankers/hygiene/candidate_metric_keys.parquet (benchmark.merge_rerank)
  .venv/bin/python -I benchmark/hygiene.py f1-negatives    # how many alias keys the contrastive model's negatives could draw
  .venv/bin/python -I benchmark/hygiene.py md5-after       # the md5 now of every file md5_before.json lists, and of the new tables
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

from benchmark import RESULTS as BENCH_RESULTS, ROOT  # noqa: E402
from benchmark.conditions import CONDITIONS  # noqa: E402

OUT = ROOT / "results" / "benchmark" / "hygiene"
BASE = "e45db67"  # main when the branch was made: the files before this branch


def git_show(path: str, rev: str = BASE) -> str:
    return subprocess.run(["git", "show", f"{rev}:{path}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def dump(doc: dict, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    print(f"wrote {p.relative_to(ROOT)}")
    return p


def brief(s: dict) -> dict:
    return {"mrr": round(s["mrr"], 4), "mrr_ci95": [round(x, 4) for x in s["mrr_ci95"]], "hit@1": round(s["hit@1"], 4), "hit@25": round(s["hit@25"], 4)}


def f6() -> dict:
    """precursor_count per tier and condition: the score files at BASE (the tie-break over the whole library) against the
    current ones (over the condition's visible rows)."""
    doc = {"finding": "F6: the precursor_count tie-break counted references from the whole library", "base": BASE,
           "fix": "predict.methods.reference_counts(lib, visible), called per condition by benchmark/baselines.py run_tier", "tiers": {}}
    for tier in (1, 2):
        for c in CONDITIONS:
            rel = f"results/benchmark/precursor_count_t{tier}_{c}.scores.json"
            old, new = json.loads(git_show(rel)), json.loads((ROOT / rel).read_text())
            doc["tiers"].setdefault(f"t{tier}", {})[c] = {"before": brief(old), "after": brief(new), "difference": round(new["mrr"] - old["mrr"], 4)}
    return doc


def f3() -> dict:
    """The realistic readings' class-2 sets (rankers/realistic.py) on the shipped S5 over the dev set: would-be A on the
    plain rows, would-be B on the plain rows (answer kept in tier A through its library membership), the regrouped
    would-be B (answer moved to tier B), and the regrouped reading with the would-be-B dev molecules that have no rows
    in the regrouped table counted as 0; the would-be counts against results/merge/estimate.json; combined3's lines from
    its committed realistic record."""
    import numpy as np
    import benchmark.merge_rerank as MR
    import rankers.realistic as RL
    from benchmark.merge_build_report import would_be_tiers
    from collections import Counter
    from predict.rerank import FEATURES, TreeModel
    from rankers.common import candidate_table
    est = json.loads((ROOT / "results" / "merge" / "estimate.json").read_text())["would_be_tier"]
    wb = Counter(would_be_tiers().values())
    t1, t1r = MR.Tier(1), MR.Tier(1, True)
    m = TreeModel.read(ROOT / "predict" / "rerank_model.json")
    rr = MR.rr_by_condition(t1, MR.order_key(t1, m.raw(t1.matrix(FEATURES)), "A"))
    rrr = MR.rr_by_condition(t1r, MR.order_key(t1r, m.raw(t1r.matrix(FEATURES)), "A"))["class2"]
    g, dev, devr = RL.group_masks(t1.ids), RL.dev_mask(t1.ids), RL.dev_mask(t1r.ids)
    wb_dev = set(t1.ids[g["would-be B"] & dev])
    missing = sorted(wb_dev - set(t1r.ids))
    df = candidate_table(1, columns=["condition", "molecule_id", "is_answer"])
    with_answer = int(df[(df["condition"] == "class2") & df["molecule_id"].isin(missing)].groupby("molecule_id")["is_answer"].any().sum())
    comb = json.loads((ROOT / "results" / "rankers" / "combined" / "realistic_glacier.json").read_text())["realistic"]
    c3 = json.loads((ROOT / "results" / "rankers" / "combined3" / "stack.json").read_text())
    return {"finding": "F3: hidden-library membership in the class-2 pool", "would_be_counts_tier1": dict(wb), "estimate_json_tier1": est["tier1"]["overall"],
            "would_be_definition": {"A": "in_coconut or any link flag", "B": "only the library flag, with a PubChem CID", "3": "otherwise",
                                    "link_flags": est["link_flags"], "excluded_membership_flags": ["in_coconut", "in_library"],
                                    "source": "benchmark.merge_features_ab.would_be_of; scripts/merge_estimate.py would_be_tier"},
            "tier2_would_be": est["tier2"]["overall"],
            "S5_dev": {"class2 would-be A (plain rows)": {"n": int((g["would-be A"] & dev).sum()), "mrr": MR.r4(rr["class2"][g["would-be A"] & dev].mean())},
                       "class2 would-be B (plain rows: answer kept in tier A)": {"n": int((g["would-be B"] & dev).sum()), "mrr": MR.r4(rr["class2"][g["would-be B"] & dev].mean())},
                       "class2 regrouped would-be B (rows in the table)": {"n": int(devr.sum()), "mrr": MR.r4(rrr[devr].mean())},
                       "class2 regrouped would-be B (missing molecules as 0)": {"n": len(wb_dev), "mrr": MR.r4(rrr[devr].sum() / len(wb_dev))},
                       "would-be B dev molecules without rows in the regrouped table": len(missing),
                       "of them with an accepted row among the plain table's class-2 first 100": with_answer},
            "combined3_glacier_clean_dev": {s: {"n": comb["n"][s], "mrr": comb["mrr"][s]["merge_rerank_combined3"]["mrr"]} for s in comb["n"]},
            "combined3_all_tier1_glacier_clean (before the dev set)": {"would-be B class2 (plain)": c3["groups"]["would-be B"]["class2"]["stacked"],
                                                                       "n": c3["groups"]["would-be B"]["n"],
                                                                       "regrouped class2": c3["regrouped_would_be_B_class2"]["stacked"],
                                                                       "n_regrouped": c3["regrouped_would_be_B_class2"]["n"]},
            "files": ["results/rankers/combined/realistic_glacier.json", "results/rankers/combined3/stack.json", "results/merge/estimate.json"]}


def f2_mask() -> dict:
    """The twins (benchmark/peak_hash.py) by rule, label agreement and peak count; the rows the twin rule hides per tier
    and condition beyond the query spectra (the mask with and without twin_observation_keys); the reviewer's hash-only
    counts; the same 4-decimal peak list under another molecule (not hidden), for the record."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import benchmark.conditions as C
    from benchmark import COMBINED
    from benchmark.peak_hash import hashes, meta, twins, PATH, TWINS
    t = pq.read_table(COMBINED, columns=["molecule_key", "observation_key", "ingest_lib", "num_peaks"]).to_pandas()
    tw = twins()
    h = hashes()
    doc = {"finding": "F2: identical query spectra among the visible references", "caches": {"peak_hash": meta(PATH), "peak_twins": meta(TWINS)}, "tiers": {}}
    real = C.twin_observation_keys
    for tier in (1, 2):
        d = tw[tw["tier"] == tier]
        hash_rule = d[d["rule"].isin(["hash", "both"])]
        rec = {"twin_rows": int(d["twin_observation_key"].nunique()), "query_spectra_with_a_twin": int(d["query_observation_key"].nunique()),
               "molecules": int(d["molecule_key"].nunique()), "by_rule": {k: int(v) for k, v in d["rule"].value_counts().items()},
               "same_instrument_class": int(d["same_instrument_class"].sum()), "same_adduct": int(d["same_adduct"].sum()),
               "same_adduct_and_instrument_class": int((d["same_adduct"] & d["same_instrument_class"]).sum()),
               "hash_rule_alone": {"query_spectra": int(hash_rule["query_observation_key"].nunique()), "molecules": int(hash_rule["molecule_key"].nunique()),
                                   "pairs_same_instrument_class": int(hash_rule["same_instrument_class"].sum())},
               "n_peaks": {q: float(np.quantile(d["n_peaks"], x)) for q, x in (("min", 0), ("median", 0.5), ("max", 1))} if len(d) else {},
               "twin_libraries": {f"{a} | {b}": int(n) for (a, b), n in d.merge(t.rename(columns={"observation_key": "query_observation_key", "ingest_lib": "query_lib"})[["query_observation_key", "query_lib"]], on="query_observation_key")
                                  .merge(t.rename(columns={"observation_key": "twin_observation_key", "ingest_lib": "twin_lib"})[["twin_observation_key", "twin_lib"]], on="twin_observation_key")
                                  .groupby(["query_lib", "twin_lib"]).size().sort_values(ascending=False).items()},
               "conditions": {}}
        for c in C.CONDITIONS:
            new = C.library_mask(t["molecule_key"], t["observation_key"], tier, c)
            C.twin_observation_keys = lambda tier: frozenset()  # noqa: E731 the mask before this branch
            try:
                old = C.library_mask(t["molecule_key"], t["observation_key"], tier, c)
            finally:
                C.twin_observation_keys = real
            if (new & ~old).any():
                raise AssertionError("the twin rule made a row visible")
            hid = ~new & old
            rec["conditions"][c] = {"visible_before": int(old.sum()), "visible_after": int(new.sum()), "newly_hidden_rows": int(hid.sum()),
                                    "molecules_losing_rows": int(t.loc[hid, "molecule_key"].nunique())}
        if tier == 1 and any(v["newly_hidden_rows"] for v in rec["conditions"].values()):
            raise AssertionError("the twin rule hides rows on tier 1")
        q = t[t["observation_key"].isin(C.query_observation_keys(tier))].assign(peak_hash=lambda x: x["observation_key"].map(h))
        rest = t[~t["observation_key"].isin(C.query_observation_keys(tier))].assign(peak_hash=lambda x: x["observation_key"].map(h))
        other = q.merge(rest, on="peak_hash", suffixes=("", "_other"))
        other = other[other["molecule_key"] != other["molecule_key_other"]]
        rec["same_peaks_other_molecule_not_hidden"] = {"query_spectra": int(other["observation_key"].nunique()), "rows": int(other["observation_key_other"].nunique()),
                                                       "molecules": int(other["molecule_key_other"].nunique()),
                                                       "of_them_rows_of_tier_molecules": int(other.drop_duplicates("observation_key_other")["molecule_key_other"].isin(C.molecule_keys(tier)).sum()),
                                                       "query_spectra_with_at_most_2_peaks": int((other.drop_duplicates("observation_key")["num_peaks"] <= 2).sum()),
                                                       "query_spectra_with_at_least_5_peaks": int((other.drop_duplicates("observation_key")["num_peaks"] >= 5).sum())}
        doc["tiers"][f"t{tier}"] = rec
    return doc


def f2_dedup() -> dict:
    """Read only: every twin pair through clean/combine.py's two duplicate tests, as its dedup computes them (the group
    molecule key + adduct + instrument class; the 20-peak fingerprint, clean.peaks.fingerprint; the cosine of
    clean.combine._vectors, 0.01 Da bins of the 50 strongest peaks, against COSINE_DUPLICATE), next to the
    tolerance-matched cosine (predict.search.cosine_exact, 0.01 Da) and the lists' m/z precision."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from benchmark import COMBINED
    from benchmark.peak_hash import twins
    from clean import combine as CB
    from clean.peaks import fingerprint
    from predict.search import cosine_exact
    tw = twins()
    keys = sorted(set(tw["query_observation_key"]) | set(tw["twin_observation_key"]))
    cols = ["observation_key", "molecule_key", "adduct", "instrument_class", "ms2_mzs", "ms2_normalized_intensities", "ingest_lib", "source_id"]
    rows = pq.read_table(COMBINED, columns=cols, filters=[("observation_key", "in", keys)]).to_pandas().set_index("observation_key")

    def decimals(x) -> int:
        return max((len(f"{v:.10f}".rstrip("0").split(".")[1]) for v in x), default=0)

    out = []
    for p in tw.itertuples(index=False):
        a, b = rows.loc[p.query_observation_key], rows.loc[p.twin_observation_key]
        am, ai, bm, bi = (np.asarray(x, np.float64) for x in (a["ms2_mzs"], a["ms2_normalized_intensities"], b["ms2_mzs"], b["ms2_normalized_intensities"]))
        X, fps = CB._vectors(pa.table({"ms2_mzs": [list(am), list(bm)], "ms2_normalized_intensities": [list(ai), list(bi)]}))
        out.append({"rule": p.rule, "same_group": bool(a["adduct"] == b["adduct"] and a["instrument_class"] == b["instrument_class"]),
                    "same_fingerprint": fps[0] == fps[1], "binned_cosine": float((X @ X.T).toarray()[0, 1]), "exact_cosine": float(cosine_exact(am, ai, bm, bi)),
                    "mz_decimals": (decimals(am), decimals(bm)), "max_abs_mz": float(np.abs(am - bm).max()), "max_abs_intensity": float(np.abs(ai - bi).max())})
    d = pd.DataFrame(out)
    g = d[d["same_group"]]
    q = lambda v: {k: round(float(np.quantile(v, x)), 6) for k, x in (("min", 0), ("median", 0.5), ("max", 1))} if len(v) else {}  # noqa: E731
    prec = pd.Series([f"{x[0]} vs {x[1]}" for x in d["mz_decimals"]]).value_counts()
    return {"finding": "F2: why clean/combine.py kept the twins", "pairs": len(d), "in_the_same_dedup_group": int(len(g)),
            "not_compared_by_design (another adduct or instrument class label)": int(len(d) - len(g)),
            "same_group": {"same_fingerprint": int(g["same_fingerprint"].sum()), "binned_cosine_at_least_0.99": int((g["binned_cosine"] >= CB.COSINE_DUPLICATE).sum()),
                           "binned_cosine": q(g["binned_cosine"]), "exact_cosine": q(g["exact_cosine"]), "max_abs_mz": q(g["max_abs_mz"]),
                           "max_abs_intensity": q(g["max_abs_intensity"])},
            "all_pairs_exact_cosine_at_least_0.999": int((d["exact_cosine"] >= 0.999).sum()),
            "mz_decimals_query_vs_twin": {k: int(v) for k, v in prec.items()},
            "dedup_rule": {"group": "molecule_key + adduct + instrument_class", "fingerprint": "clean.peaks.fingerprint: top 20 peaks at %.2f m/z and %.2f intensity",
                           "cosine": f">= {CB.COSINE_DUPLICATE} on round(mz * 100) bins of the {CB.TOP_PEAKS} strongest peaks, sqrt intensities"}}


HYGIENE_BUILD = ROOT / "build" / "rankers" / "hygiene"
NOISE_COLUMNS = ("ranker_score", "ranker_z", "order_score", "ranker_max", "ranker_min", "ranker_wmean")  # the tier-B embeddings' float noise


def md5(path) -> str:
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def twin_molecule_ids(tier: int = 2) -> set[str]:
    import pandas as pd
    from benchmark import BUILD
    from benchmark.peak_hash import twins
    t = twins()
    keys = set(t.loc[t["tier"] == tier, "molecule_key"])
    a = pd.read_parquet(BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecule_key"])
    return set(a.loc[a["molecule_key"].isin(keys), "molecule_id"].astype(str))


def compare_rows(old, new, key=("condition", "molecule_id", "candidate_key"), twin_ids=frozenset(), noise=()) -> dict:
    """Per condition: rows in both, in one only, rows with any value differing (and beyond `noise` columns), the
    molecules those rows belong to and how many are twin molecules, the largest difference per differing column."""
    import numpy as np
    out = {}
    m = old.merge(new, on=list(key), how="outer", suffixes=("", "_new"), indicator=True)
    cols = [c for c in old.columns if c not in key]
    for c_, g in m.groupby("condition", sort=False):
        both = g[g["_merge"] == "both"]
        diff = np.zeros(len(both), bool)
        beyond = np.zeros(len(both), bool)
        per = {}
        for c in cols:
            x, y = both[c].to_numpy(), both[f"{c}_new"].to_numpy()
            if x.dtype.kind == "f" or y.dtype.kind == "f":
                x, y = x.astype(np.float64), y.astype(np.float64)
                d = ~((x == y) | (np.isnan(x) & np.isnan(y)))
                if d.any():
                    per[c] = {"rows": int(d.sum()), "max_abs": float(np.nanmax(np.abs(x[d] - y[d]))) if np.isfinite(x[d] - y[d]).any() else None}
            else:
                d = x != y
                if d.any():
                    per[c] = {"rows": int(d.sum())}
            diff |= d
            if c not in noise:
                beyond |= d
        one = g[g["_merge"] != "both"]
        mols = set(both.loc[beyond, "molecule_id"]) | set(one["molecule_id"])
        out[c_] = {"rows_both": int(len(both)), "rows_only_old": int((g["_merge"] == "left_only").sum()), "rows_only_new": int((g["_merge"] == "right_only").sum()),
                   "rows_differing": int(diff.sum()), "rows_differing_beyond_noise": int(beyond.sum()), "molecules_beyond_noise": len(mols),
                   "of_them_twin_molecules": len(mols & set(twin_ids)), "columns": per}
    return out


def f2_tables() -> dict:
    """The rebuilt tier-2 candidate table and score tables against the copies taken before (build/rankers/hygiene/before),
    and the md5 of every table this finding had to leave alone."""
    import numpy as np
    import pandas as pd
    from benchmark.conditions import library_mask
    from benchmark import COMBINED
    import pyarrow.parquet as pq
    before = json.loads((OUT / "md5_before.json").read_text())["files"]
    twin_ids = twin_molecule_ids(2)
    doc = {"finding": "F2: the tier-2 tables rebuilt under the twin mask", "twin_molecules": len(twin_ids), "md5": {}, "unchanged_tables": {}}
    rebuilt = ["build/merge/rerank_t2.parquet", "build/rankers/frag2/scores_t2.parquet", "build/rankers/glacier/scores_t2.parquet", "build/rankers/analogue/scores_t2.parquet"]
    for f in rebuilt:
        doc["md5"][f] = {"before": before[f]["md5"], "after": md5(ROOT / f)}
    for f in ["build/merge/rerank_t1.parquet", "build/merge/rerank_t1_retier.parquet", "build/merge/rerank_t2_retier_keep.parquet", "build/merge/rerank_t2_retier_resample.parquet",
              *[f"build/rankers/{s}/scores_{t}.parquet" for s in ("frag2", "glacier", "analogue") for t in ("t1", "t1_retier", "t2_retier_keep", "t2_retier_resample")],
              "build/clean/combined.parquet", "predict/scorers/frag2_losses.json"]:
        doc["unchanged_tables"][f] = {"md5": md5(ROOT / f), "unchanged": md5(ROOT / f) == before[f]["md5"]}
    old = pd.read_parquet(HYGIENE_BUILD / "before" / "rerank_t2.parquet")
    new = pd.read_parquet(ROOT / "build" / "merge" / "rerank_t2.parquet")
    for d in (old, new):
        d["molecule_id"] = d["molecule_id"].astype(str)
    doc["rerank_t2"] = compare_rows(old, new, twin_ids=twin_ids, noise=NOISE_COLUMNS)
    # rows of other molecules' lists that changed beyond the noise: only twin molecules as candidates, or their order
    from benchmark.peak_hash import twins
    tk = set(twins().query("tier == 2")["molecule_key"])  # the twin molecules' keys, as candidates in other molecules' lists
    m = old.merge(new, on=["condition", "molecule_id", "candidate_key"], suffixes=("", "_new"))
    m = m[~m["molecule_id"].isin(twin_ids) & ~m["candidate_key"].isin(tk)]
    cols = {}
    for c in old.columns:
        if c in ("condition", "molecule_id", "candidate_key") or c in NOISE_COLUMNS:
            continue
        x, y = m[c].to_numpy(), m[f"{c}_new"].to_numpy()
        d = ~((x == y) | (pd.isna(x) & pd.isna(y))) if x.dtype.kind == "f" else x != y
        if d.any():
            cols[c] = int(d.sum())
    doc["rerank_t2_other_molecules_non_twin_candidates_columns_changed"] = cols
    keep = pd.read_parquet(ROOT / "build" / "merge" / "rerank_t2_retier_keep.parquet", columns=["condition", "molecule_id", "candidate_key", "tier_b", "ranker_score"])
    keep["molecule_id"] = keep["molecule_id"].astype(str)
    agree = {}
    for nm, plain in (("before", old), ("after", new)):
        j = keep.merge(plain[plain["condition"] == "class2"][["condition", "molecule_id", "candidate_key", "tier_b", "ranker_score"]],
                       on=["condition", "molecule_id", "candidate_key"], suffixes=("", "_plain"))
        j = j[j["tier_b"] == j["tier_b_plain"]]  # the keys the regrouped table did not move
        agree[nm] = {"shared_rows": int(len(j)), "ranker_score_differing": int((j["ranker_score"] != j["ranker_score_plain"]).sum()),
                     "max_abs": float((j["ranker_score"] - j["ranker_score_plain"]).abs().max())}
    doc["plain_class2_against_the_regrouped_keep_table"] = agree
    rf = json.loads((ROOT / "results" / "merge" / "rerank_features.json").read_text())["t2"]
    doc["rerank_features_t2"] = {k: rf[k] for k in ("s4_check", "answer_in_top100", "answer_in_top25", "stages_s", "finished")}
    lib = pq.read_table(COMBINED, columns=["molecule_key", "observation_key"]).to_pandas()
    a = pd.read_parquet(ROOT / "build" / "benchmark" / "tier2_answers.parquet", columns=["molecule_id", "molecule_key", "refs"])
    lost = {}
    for c in ("class1", "class1_k1", "class1_k3", "class1_k10"):
        vis = set(lib.loc[library_mask(lib["molecule_key"], lib["observation_key"], 2, c), "molecule_key"])
        lost[c] = int((~a["molecule_key"].isin(vis)).sum())
    doc["tier2_molecules_without_a_visible_reference"] = lost
    for s_ in ("frag2", "glacier", "analogue"):
        o = pd.read_parquet(HYGIENE_BUILD / "before" / f"scores_t2_{s_}.parquet")
        n = pd.read_parquet(ROOT / "build" / "rankers" / s_ / "scores_t2.parquet")
        for d in (o, n):
            d["molecule_id"] = d["molecule_id"].astype(str)
        doc[f"scores_t2_{s_}"] = compare_rows(o, n, twin_ids=twin_ids)
        man = json.loads((ROOT / "build" / "rankers" / s_ / "scores_t2.json").read_text())
        doc[f"scores_t2_{s_}"]["manifest"] = {k: man.get(k) for k in ("version", "seconds", "scorer_timing", "git_commit", "finished")}
    return doc


MSG_LABELS = ROOT / "build" / "rankers" / "glacier" / "downloads" / "msg_all_extracted" / "data" / "msg_all" / "labels.tsv"
MIST_KEYS = ROOT / "build" / "rankers" / "mist" / "leakage" / "keys.parquet"


def f4(processes: int = 4) -> dict:
    """The contrastive model's validation molecules (ranker.data.molecule_split over the cleaned table's keys with
    benchmark/frozen/exclude_keys.txt excluded, the first 3,000 by hash, as final30 was trained: results/ranker/final30.json)
    by would-be tier (benchmark.merge_features_ab.would_be_of: COCONUT or a link flag A, the library flag alone with a
    PubChem CID B, else 3); the would-be-B ones that tier 2's construction (benchmark/build.py tier2, without its
    COCONUT condition) could use; and how many are outside MassSpecGym (metric key and InChIKey first block against
    every split of its labels, read as text, as rankers/glacier/leakage.py does)."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from benchmark import COMBINED
    from benchmark.build import ENVEDA, MASS_RANGE
    from benchmark.merge_features_ab import would_be_of
    from clean.adducts import TEST_ADDUCTS
    from ranker import EXCLUDE_KEYS
    from ranker.data import exclude_keys, molecule_split
    run = json.loads((ROOT / "results" / "ranker" / "final30.json").read_text())
    n_val = int(run["config"]["n_val_molecules"])
    t = pq.read_table(COMBINED, columns=["molecule_key", "inchikey14", "ingest_lib", "adduct", "instrument_class"]).to_pandas()
    ex = exclude_keys(EXCLUDE_KEYS)
    train, val = molecule_split(t["molecule_key"].tolist(), ex, n_val)
    wb = would_be_of({0: pd.Series(val, index=val)})[0]
    doc = {"finding": "F4: genuine tier-B targets among the contrastive model's validation molecules (count only)",
           "split": {"validation": len(val), "training": len(train), "excluded_benchmark_keys": len(ex),
                     "final30_log": "265,979 training, 3,000 validation, 5,806 benchmark keys excluded (build/ranker/modal_final30.log)"},
           "would_be": {k: int(v) for k, v in wb.value_counts().items()}}
    b = set(wb[wb == "B"].index)
    rows = t[t["molecule_key"].isin(b)]
    public = rows[~rows["ingest_lib"].isin(ENVEDA)]
    n_libs = public.groupby("molecule_key")["ingest_lib"].nunique()
    two = set(n_libs[n_libs >= 2].index)
    test = public[public["adduct"].isin(TEST_ADDUCTS)]
    two_test = two & set(test["molecule_key"])
    hi = public[public["molecule_key"].isin(two) & public["adduct"].isin(TEST_ADDUCTS) & public["instrument_class"].isin(["Orbitrap", "QTOF"])]
    per_lib = hi.groupby(["molecule_key", "ingest_lib"]).size().reset_index(name="n").sort_values(["molecule_key", "n", "ingest_lib"], ascending=[True, False, True])
    qlib = per_lib.drop_duplicates("molecule_key").set_index("molecule_key")["ingest_lib"]
    allr = public[public["molecule_key"].isin(qlib.index)]
    others = allr[allr["ingest_lib"] != allr["molecule_key"].map(qlib)].groupby("molecule_key").size()
    eligible = set(qlib.index) & set(others.index)
    mass = pq.read_table(ROOT / "build" / "ranker" / "pool_A.parquet", columns=["molecule_key", "exact_mass"]).to_pandas().drop_duplicates("molecule_key").set_index("molecule_key")["exact_mass"]
    in_range = {k for k in eligible if MASS_RANGE[0] <= mass.get(k, np.nan) <= MASS_RANGE[1]}
    lab = pd.read_csv(MSG_LABELS, sep="\t", dtype=str, usecols=["smiles", "inchikey"])
    cached = pd.read_parquet(MIST_KEYS)
    key_of = dict(zip(cached["smiles"], cached["key"]))
    todo = sorted(set(lab["smiles"].dropna()) - set(key_of))
    if todo:
        from benchmark.scorer import key_and_composition
        from multiprocessing import get_context
        with get_context("spawn").Pool(processes) as pool:
            key_of.update(zip(todo, [k for k, _ in pool.map(key_and_composition, todo, chunksize=200)]))
    msg_keys = {key_of[s] for s in lab["smiles"].dropna() if key_of.get(s)}
    msg_ik = set(lab["inchikey"].dropna().str[:14])
    ik14 = t.drop_duplicates("molecule_key").set_index("molecule_key")["inchikey14"]
    outside = lambda keys: {k for k in keys if k not in msg_keys and ik14.get(k) not in msg_ik}  # noqa: E731
    any_keys = set(cached["key"].dropna())
    doc["would_be_B"] = {"n": len(b), "with_public_spectra_in_at_least_two_libraries": len(two),
                         "two_libraries_and_a_test_adduct_spectrum": len(two_test),
                         "tier2_eligible (a test-adduct Orbitrap or QTOF query library and a row in another library)": len(eligible),
                         "tier2_eligible_in_157_to_1159_Da": len(in_range),
                         "outside_MassSpecGym": {"all would-be B": len(outside(b)), "two libraries and a test adduct": len(outside(two_test)),
                                                 "tier2_eligible_in_mass_range": len(outside(in_range))},
                         "tier2_eligible_in_mass_range_outside_MassSpecGym_and_the_mist_keys (MSG + CANOPUS seen SMILES)": len({k for k in outside(in_range) if k not in any_keys})}
    doc["would_be_A_outside_MassSpecGym"] = len(outside(set(wb[wb == "A"].index)))
    doc["would_be_3_outside_MassSpecGym"] = len(outside(set(wb[wb == "3"].index)))
    doc["massspecgym"] = {"labels": str(MSG_LABELS.relative_to(ROOT)), "smiles": int(lab["smiles"].nunique()), "metric_keys": len(msg_keys),
                          "inchikey_blocks": len(msg_ik), "keys_computed_here": len(todo), "keys_from": str(MIST_KEYS.relative_to(ROOT))}
    doc["note"] = ("the validation molecules never trained the contrastive model, so a benchmark built from them would not leak through its "
                   "score; nothing was built")
    return doc


def f1_dedup(processes: int = 4) -> dict:
    """On the candidate tables (rerank_t1, rerank_t2, rerank_t1_retier), per condition: the molecules whose S5 first 25
    (the shipped re-ranker's order, ties by S4's position) hold two rows of one metric key (the candidates' SMILES keyed
    through the shared key cache, read only, and benchmark/aliases.py's cache), and the exact MRR@25 of the same lists
    deduplicated by metric key (the later row of a key dropped, the list re-cut at 25 from the 100):
    on tier 1 over the dev set (the final slice is never read), on tier 2 over all molecules."""
    import numpy as np
    import pandas as pd
    import benchmark.merge_rerank as MR
    import rankers.realistic as RL
    from benchmark.aliases import layered_keys
    from predict.rerank import FEATURES, TreeModel
    from rankers.common import key_smiles
    smiles = key_smiles()
    m = TreeModel.read(ROOT / "predict" / "rerank_model.json")
    doc = {"finding": "F1 (c): duplicate metric keys among S5's first 25", "order": "S5 shipped (predict/rerank_model.json), ties by S4's position", "tables": {}}
    for tier, retier in ((1, False), (2, False), (1, True)):
        t = MR.Tier(tier, retier)
        t.metric_key = None  # S5's lists as they were (order_key's own dedup off); the dedup below is this measurement's
        kc, kc_counts = layered_keys([smiles[k] for k in set(t.keys)], 1, log=lambda *_: None, write=False)
        mkey = np.array([kc[smiles[k]][0] or f"unparsed:{k}" for k in t.keys], object)
        key = MR.order_key(t, m.raw(t.matrix(FEATURES)), "A")
        r = MR.new_ranks(t.group, t.position, key)
        rr = MR.rr_by_condition(t, key)
        # deduplicated: within each group in the new order, keep the first row of each metric key
        o = np.lexsort((t.position, -key, t.group))
        g, k = t.group[o], mkey[o]
        df = pd.DataFrame({"g": g, "k": k})
        first = ~df.duplicated(["g", "k"]).to_numpy()
        keep = np.zeros(t.n, bool)
        keep[o[first]] = True
        rows = np.flatnonzero(keep)
        rr_d = MR.rr_by_condition(t, key, rows)
        dup_top = pd.DataFrame({"g": t.group, "k": mkey, "top": r <= MR.TOP})
        dup_top = dup_top[dup_top["top"]]
        dup_groups = set(dup_top[dup_top.duplicated(["g", "k"], keep=False)]["g"])
        name = f"t{tier}{'_retier' if retier else ''}"
        rec = {"molecules": len(t.ids), "rows": int(t.n), "keys": kc_counts, "conditions": {}}
        # tier 1 over the dev set only: the final slice is never read (rankers/realistic.py)
        masks = {"dev": RL.dev_mask(t.ids)} if tier == 1 else {"all": np.ones(len(t.ids), bool)}
        for c, v in rr.items():
            ci = MR.CONDITIONS.index(c)
            gs = {gg - ci * len(t.ids) for gg in dup_groups if ci * len(t.ids) <= gg < (ci + 1) * len(t.ids)}
            has = np.zeros(len(t.ids), bool)
            has[list(gs)] = True
            rec["conditions"][c] = {s: {"n": int(mk.sum()), "molecules_with_a_duplicate_key_in_the_first_25": int((has & mk).sum()),
                                        "share": round(float((has & mk).mean()), 4), "mrr": MR.r4(v[mk].mean()), "mrr_deduplicated": MR.r4(rr_d[c][mk].mean()),
                                        "gain": round(float(rr_d[c][mk].mean() - v[mk].mean()), 5), "molecules_whose_rr_changes": int((rr_d[c][mk] != v[mk]).sum())}
                                    for s, mk in masks.items()}
        doc["tables"][name] = rec
    shares = [x["share"] for t_ in doc["tables"].values() for c in t_["conditions"].values() for x in c.values()]
    doc["largest_share"] = max(shares)
    doc["rule"] = "implement the dedup in predict/merge.py only if more than 1 % of molecules have a duplicate key in the first 25"
    doc["decision"] = "implement" if doc["largest_share"] > 0.01 else "leave serving untouched"
    return doc


def f2_anchors() -> dict:
    """The five anchors on tier 2 under the class-1 conditions: the score files at BASE (before the twin mask; for
    precursor_count, before F6 too) against the current ones; precursor_count also against F6's commit, the twin mask's
    own effect."""
    from benchmark.baselines import ANCHORS
    doc = {"finding": "F2: the tier-2 anchors under the twin mask", "base": BASE, "f6_commit": "8831333", "anchors": {}}
    for m in ANCHORS:
        for c in ("class1", "class1_k1", "class1_k3", "class1_k10"):
            rel = f"results/benchmark/{m}_t2_{c}.scores.json"
            old, new = json.loads(git_show(rel)), json.loads((ROOT / rel).read_text())
            r = {"before": brief(old), "after": brief(new), "difference": round(new["mrr"] - old["mrr"], 4)}
            if m == "precursor_count":
                f6 = json.loads(git_show(rel, "8831333"))
                r["after_f6_before_the_twin_mask"] = brief(f6)
                r["twin_mask_alone"] = round(new["mrr"] - f6["mrr"], 4)
            doc["anchors"].setdefault(m, {})[c] = r
    return doc


def f5() -> dict:
    """rankers/stack.py --scorers frag2 three ways: main's record (results/rankers/frag2/stack.json at BASE: the old
    tables, the full loss table), on the rebuilt tables with the full loss table (frag2_hygiene_insample) and with the
    per-fold tables (frag2_hygiene): the tier-2 out-of-fold readings of the base and the stacked model, the rounds, and
    the tier-1 headline of the two new runs (one refit, so they must agree)."""
    def oof(d: dict) -> dict:
        t = d["tier2_out_of_fold"]
        out = {k: {"20/40/40": t[k]["mixes"]["20/40/40"]["mrr"], **{c: v["mrr"] for c, v in t[k]["conditions"].items()}} for k in ("base", "stacked")}
        out["stacked - base"] = {k: t["stacked - base"][k] for k in ("20/40/40", "class1", "class2")}
        out["rounds"] = {k: {"refit": v["rounds"], "folds": v["grid"][0]["fold_rounds"]} for k, v in d["choice"].items()}
        return out
    runs = {"main (old tables, full loss table)": json.loads(git_show("results/rankers/frag2/stack.json"))}
    for label in ("frag2_hygiene_insample", "frag2_hygiene"):
        runs[label] = json.loads((ROOT / "results" / "rankers" / label / "stack.json").read_text())
    doc = {"finding": "F5: the frag2 loss table fitted on every tier-2 answer", "runs": {}}
    for k, d in runs.items():
        doc["runs"][k] = {"git_commit": d["git_commit"], "keep_ids": d["keep_ids"], "frag2_fold_losses": d.get("frag2_fold_losses"), "tier2_out_of_fold": oof(d)}
    new_i, new_f = runs["frag2_hygiene_insample"], runs["frag2_hygiene"]
    doc["per_fold_minus_in_sample"] = {k: round(new_f["tier2_out_of_fold"][k]["mixes"]["20/40/40"]["mrr"] - new_i["tier2_out_of_fold"][k]["mixes"]["20/40/40"]["mrr"], 4)
                                      for k in ("base", "stacked")}
    doc["tier1_realistic_identical"] = new_i["realistic"]["mrr"] == new_f["realistic"]["mrr"]
    doc["tier1_realistic"] = new_f["realistic"]["mrr"]
    return doc


def f1_class3() -> dict:
    """merge_rerank@poolAB under class 3 on both tiers: the score files at BASE against the current ones; per hit (a
    correct guess within 25), before and after, the guessed SMILES, whether its pool key is one of benchmark/aliases.py's
    alias keys, its pool mass against the answer's and its pool tier (the guesses' pool rows found in the 10 ppm windows
    of the answers' masses). The submissions and per-molecule files of before are the copies in
    build/rankers/hygiene/before/f1/."""
    import numpy as np
    import pandas as pd
    from benchmark import BUILD
    from benchmark.aliases import BAND_DA, POOL, alias_path, consensus_masses
    from benchmark.scorer import read_submission, validate_submission
    from pool.windows import read_windows
    doc = {"finding": "F1: PubChem alias keys bypass the class-3 hiding", "label": "merge_rerank@poolAB", "tiers": {}}
    before_dir = HYGIENE_BUILD / "before" / "f1"
    for tier in (1, 2):
        stem = f"merge_rerank@poolAB_t{tier}_class3"
        old, new = json.loads(git_show(f"results/benchmark/{stem}.scores.json")), json.loads((BENCH_RESULTS / f"{stem}.scores.json").read_text())
        a = pd.read_parquet(BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecule_key", "exact_mass"])
        a["molecule_id"] = a["molecule_id"].astype(str)
        a = a.set_index("molecule_id")
        aliases = json.loads(alias_path(tier).read_text())
        alias_keys = {k for v in aliases.values() for k in v}
        m0 = consensus_masses(tier)
        hit_ids = set()
        for per_path in (before_dir / f"{stem}.per_molecule.csv", BENCH_RESULTS / f"{stem}.per_molecule.csv"):
            per = pd.read_csv(per_path, dtype={"molecule_id": str})
            hit_ids |= set(per.loc[per["rank"] > 0, "molecule_id"])
        masses = a.loc[sorted(hit_ids), "exact_mass"].to_numpy() if hit_ids else np.zeros(0)
        t = (read_windows(POOL, masses, 10.0, "AB", columns=("molecule_key", "smiles", "exact_mass", "tier")).to_pandas() if len(masses)
             else pd.DataFrame(columns=["molecule_key", "smiles", "exact_mass", "tier"]))  # the hit molecules' 10 ppm windows only
        by_smiles = t.drop_duplicates("smiles").set_index("smiles")
        rec = {}
        for when, per_path, sub_path in (("before", before_dir / f"{stem}.per_molecule.csv", before_dir / f"{stem}.csv"),
                                         ("after", BENCH_RESULTS / f"{stem}.per_molecule.csv", BUILD / "submissions" / f"{stem}.csv")):
            per = pd.read_csv(per_path, dtype={"molecule_id": str})
            sub = validate_submission(read_submission(sub_path))
            hits = []
            for mid, rank in zip(per["molecule_id"], per["rank"]):
                if rank <= 0:
                    continue
                smi = sub[mid][rank - 1]
                row = by_smiles.loc[smi] if smi in by_smiles.index else None
                key = row["molecule_key"] if row is not None else None
                mass = float(row["exact_mass"]) if row is not None else None
                hits.append({"molecule_id": mid, "rank": int(rank), "pool_key": key, "is_alias_of_the_molecule": key in set(aliases.get(mid, [])),
                             "is_an_alias_key": key in alias_keys, "pool_tier": row["tier"] if row is not None else None,
                             "mass_minus_answer_mDa": round(1000 * (mass - a.at[mid, "exact_mass"]), 3) if mass is not None else None,
                             "outside_band": bool(mass is not None and abs(mass - a.at[mid, "exact_mass"]) > BAND_DA),
                             "ppm_from_consensus_mass": round(1e6 * (mass - m0[mid]) / m0[mid], 2) if mass is not None else None})
            h = pd.DataFrame(hits)
            rec[when] = {"hit@25": round(float(per["rank"].between(1, 25).mean()), 4), "hits": len(h),
                         "hits_on_an_alias_of_the_molecule": int(h["is_alias_of_the_molecule"].sum()) if len(h) else 0,
                         "hits_outside_the_band": int(h["outside_band"].sum()) if len(h) else 0,
                         "hits_without_a_pool_row_in_the_window": int(h["pool_key"].isna().sum()) if len(h) else 0,
                         "detail": hits if when == "after" else None}
        doc["tiers"][f"t{tier}"] = {"n": new["n"], "mrr_before": round(old["mrr"], 4), "mrr_after": round(new["mrr"], 4),
                                    "hit@25_before": round(old["hit@25"], 4), "hit@25_after": round(new["hit@25"], 4), **rec}
    return doc


def metric_keys() -> dict:
    """The metric key of every candidate key of the five candidate tables (the pool's SMILES: rankers.common.key_smiles
    and rankers.regroup.key_smiles; the keys from the shared key cache and benchmark/aliases.py's, read only, the rest
    computed here), written to benchmark.merge_rerank.METRIC_KEYS for order_key's one-guess-per-metric-key rule."""
    import os
    import pandas as pd
    import benchmark.merge_rerank as MR
    from benchmark.aliases import layered_keys
    from rankers import regroup
    from rankers.common import candidate_table, key_smiles
    smiles = dict(key_smiles())
    keys = set()
    for tier, retier, variant in ((1, False, None), (2, False, None), (1, True, None), (2, True, "keep"), (2, True, "resample")):
        keys |= set(candidate_table(tier, retier, ["candidate_key"], variant)["candidate_key"].astype(str))
        if variant is not None:
            smiles.update(regroup.key_smiles(tier, variant))
    keys = sorted(keys)
    kc, counts = layered_keys([smiles[k] for k in keys], 1, log=lambda *_: None, write=False)
    df = pd.DataFrame({"candidate_key": keys, "smiles": [smiles[k] for k in keys], "metric_key": [kc[smiles[k]][0] for k in keys]})
    MR.METRIC_KEYS.parent.mkdir(parents=True, exist_ok=True)
    tmp = MR.METRIC_KEYS.with_name(f".{MR.METRIC_KEYS.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, MR.METRIC_KEYS)
    return {"file": str(MR.METRIC_KEYS.relative_to(ROOT)), "candidate_keys": len(df), "unparsed": int(df["metric_key"].isna().sum()),
            "distinct_metric_keys": int(df["metric_key"].nunique()), "keys": counts}


def f1_negatives() -> dict:
    """The alias keys (benchmark/frozen/exclude_alias_keys.txt) that ranker/negatives.py could have drawn as negatives
    before the fix: those in the tier-A pool the training windows read (build/ranker/pool_A.parquet, final30's
    pool_tiers A), and how many training molecules' 5 ppm windows (ranker.negatives.PPM) hold each, the training
    molecules being final30's split (ranker.data.molecule_split, as f4)."""
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    from benchmark import COMBINED
    from ranker import EXCLUDE_KEYS
    from ranker.data import exclude_keys, molecule_split
    from ranker.negatives import ALIAS_FILE, PPM, negative_exclusions
    alias = {line.strip() for line in (EXCLUDE_KEYS.with_name(ALIAS_FILE)).read_text().splitlines() if line.strip()}
    pa_ = pq.read_table(ROOT / "build" / "ranker" / "pool_A.parquet", columns=["molecule_key", "exact_mass"]).to_pandas()
    in_a = pa_[pa_["molecule_key"].isin(alias)]
    run = json.loads((ROOT / "results" / "ranker" / "final30.json").read_text())
    keys = pq.read_table(COMBINED, columns=["molecule_key"]).column(0).to_pylist()
    train, _ = molecule_split(keys, exclude_keys(EXCLUDE_KEYS), int(run["config"]["n_val_molecules"]))
    m = pa_.drop_duplicates("molecule_key").set_index("molecule_key")["exact_mass"]
    tm = np.sort(m.reindex(train).dropna().to_numpy())
    # a training molecule of mass t holds the row of mass x when t (1 - PPM 1e-6) <= x < t (1 + PPM 1e-6)
    x = in_a["exact_mass"].to_numpy()
    lo = np.searchsorted(tm, x / (1 + PPM * 1e-6), side="right")
    hi = np.searchsorted(tm, x / (1 - PPM * 1e-6), side="right")
    n = hi - lo
    return {"finding": "F1 (b): the alias keys among the contrastive model's possible negatives", "alias_keys": len(alias),
            "alias_keys_in_the_tier_A_pool": int(in_a["molecule_key"].nunique()), "training_molecules": len(train),
            "tier_A_alias_rows_in_at_least_one_training_window": int((n > 0).sum()),
            "training_windows_holding_an_alias (sum over aliases)": int(n.sum()),
            "negative_exclusions_now": len(negative_exclusions(EXCLUDE_KEYS)), "benchmark_keys": len(exclude_keys(EXCLUDE_KEYS))}


def md5_after() -> dict:
    """The md5 now of every file of md5_before.json (both of its lists) and of the files this branch created under
    build/, with whether each changed."""
    import glob
    before = json.loads((OUT / "md5_before.json").read_text())
    files = dict(before["files"])
    files.update(before.get("added_before_the_end_to_end_runs", {}).get("files", {}))
    out = {"changed": {}, "unchanged": [], "missing": [], "created": {}}
    for f, v in sorted(files.items()):
        p = ROOT / f
        if not p.exists():
            out["missing"].append(f)
        elif md5(p) == v["md5"]:
            out["unchanged"].append(f)
        else:
            out["changed"][f] = {"before": v["md5"], "after": md5(p)}
    for pat in ("build/benchmark/peak_hash.parquet", "build/benchmark/peak_twins.parquet", "build/rankers/frag2/scores_t2*_fold*.parquet",
                "build/rankers/hygiene/*.json", "build/rankers/hygiene/*.parquet", "benchmark/frozen/alias_keys_t*.json", "benchmark/frozen/exclude_alias_keys.txt"):
        for f in sorted(glob.glob(str(ROOT / pat))):
            out["created"][str(Path(f).relative_to(ROOT))] = md5(f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("f6", "f3", "f2-mask", "f2-dedup", "f2-tables", "f2-anchors", "f5", "f4", "f1-class3", "f1-dedup", "metric-keys", "f1-negatives", "md5-after"))
    a = ap.parse_args()
    if a.what == "f6":
        dump(f6(), "f6_precursor_count.json")
    elif a.what == "f3":
        dump(f3(), "f3_class2_sets.json")
    elif a.what == "f2-mask":
        dump(f2_mask(), "f2_twins.json")
    elif a.what == "f2-dedup":
        dump(f2_dedup(), "f2_dedup.json")
    elif a.what == "f2-tables":
        dump(f2_tables(), "f2_tables.json")
    elif a.what == "f2-anchors":
        dump(f2_anchors(), "f2_anchors.json")
    elif a.what == "f5":
        dump(f5(), "f5_fold_losses.json")
    elif a.what == "f4":
        dump(f4(), "tierb_targets.json")
    elif a.what == "f1-class3":
        dump(f1_class3(), "f1_class3.json")
    elif a.what == "md5-after":
        dump(md5_after(), "md5_after.json")
    elif a.what == "f1-negatives":
        dump(f1_negatives(), "f1_negatives.json")
    elif a.what == "metric-keys":
        dump(metric_keys(), "metric_keys.json")
    elif a.what == "f1-dedup":
        dump(f1_dedup(), "f1_dedup.json")


if __name__ == "__main__":
    main()
