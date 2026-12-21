"""The mechanism check of fix 1 (results/rankers/gate/README.md), before any stacking: does a gate column separate the
lists whose answer is a tier-B row from those whose answer is a tier-A row? Light: it reads the gate's score tables
(rankers/score.py --scorer gate) and the class-2 lists' labels, nothing else of the tables.

One value per list (the gate is constant over a list's rows), class 2 only, S4's first 300 (the submitted scope):
  tier 2      the plain table's lists (answer tier A: the regrouped tables' construction; 92 of the 3,139 accepted rows
              were tier-B pool rows already) against the regrouped table's lists (counts resampled: every molecule's
              accepted answers in tier B); the same molecules on both sides, so the bootstrap draws molecules and the
              paired share P(gate on the regrouped list > gate on the plain list) is reported too
  tier 1 plain  the dev set's plain lists, would-be A against would-be B (on the plain rows a would-be-B answer is a
              tier-A row through the library flag: the populations differ, the answer's tier does not)
  tier 1 board  the dev set's would-be-A plain lists against the would-be-B regrouped lists (counts kept, and counts
              resampled): the two populations the expected board weighs
Each over the molecules of the keep file (the GLACIER-clean molecules of the stacked read, both tiers: tier 2's GLACIER
and gate tables hold only these; and the whole dev set for tier 1). AUC = P(column higher on a tier-B list) with ties at one half, NaN lists left out (n given), a 95 %
bootstrap interval over molecules (1,000 resamples, seed 0). Reference rows: analogue_top_sim and the best
lib_best_cosine over the first 100, the molecule-level columns the trees already have.

The criterion, written before the run: a column separates the populations when, on tier 1 board (either regrouped
table), its AUC is outside [0.40, 0.60] with the interval excluding 0.5. If none does, fix 1 stops there.

  .venv/bin/python -I rankers/gate/auc.py      # results/rankers/gate/auc.{json,md}
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from predict import gate as G  # noqa: E402
from rankers.common import BUILD, MERGE_BUILD, RESULTS, dump, git_commit, read_ids  # noqa: E402

GATE = tuple(f"gate_{c}" for c in G.COLUMNS)
REF = ("analogue_top_sim", "lib_best_cosine_max100")
COLS = GATE + REF
CLEAN = BUILD / "regroup" / "dev_glacier_clean.txt"
DEV_ALL = BUILD / "regroup" / "dev_all.txt"
OUT = RESULTS / "gate"
TOP = 300
BOOT, SEED = 1000, 0
SEPARATES = (0.40, 0.60)


def lists(table: str) -> pd.DataFrame:
    """One row per class-2 list of `table` (t1_top300, t2_retier_resample_top300, ...): the gate's values, the reference
    columns, the molecule."""
    g = pd.read_parquet(BUILD / "gate" / f"scores_{table}.parquet")
    g = g[g["condition"] == "class2"]
    g["molecule_id"] = g["molecule_id"].astype(str)
    first = g.groupby("molecule_id", sort=True).head(1).set_index("molecule_id")[list(GATE)]
    a = pd.read_parquet(BUILD / "analogue" / f"scores_{table}.parquet", columns=["condition", "molecule_id", "candidate_key", "analogue_top_sim"])
    a = a[a["condition"] == "class2"]
    a["molecule_id"] = a["molecule_id"].astype(str)
    c = pd.read_parquet(MERGE_BUILD / f"rerank_{table}.parquet", columns=["condition", "molecule_id", "s4_rank", "lib_best_cosine"])
    c = c[(c["condition"] == "class2") & (c["s4_rank"] <= G.FIRST)]
    c["molecule_id"] = c["molecule_id"].astype(str)
    first["analogue_top_sim"] = a.groupby("molecule_id")["analogue_top_sim"].max().reindex(first.index)
    first["lib_best_cosine_max100"] = c.groupby("molecule_id")["lib_best_cosine"].max().reindex(first.index)
    return first


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """P(x on a label-1 list > x on a label-0 list), ties one half (Mann-Whitney through average ranks)."""
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(x).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def reading(neg: pd.DataFrame, pos: pd.DataFrame, paired: bool) -> dict:
    """Each column's AUC (pos = the tier-B side) with its bootstrap interval over molecules; with `paired` (the same
    molecules on both sides) also the paired share P(pos > neg) + ties / 2."""
    rng = np.random.default_rng(SEED)
    mols = np.array(sorted(set(neg.index) | set(pos.index)))
    code = {m: i for i, m in enumerate(mols)}
    out = {"n_negative": len(neg), "n_positive": len(pos), "columns": {}}
    draws = [rng.integers(0, len(mols), len(mols)) for _ in range(BOOT)]
    for c in COLS:
        x = np.r_[neg[c].to_numpy(np.float64), pos[c].to_numpy(np.float64)]
        y = np.r_[np.zeros(len(neg), bool), np.ones(len(pos), bool)]
        m = np.r_[[code[i] for i in neg.index], [code[i] for i in pos.index]].astype(np.int64)
        point = auc(x, y)
        rows_of = pd.Series(np.arange(len(x))).groupby(m).apply(np.asarray).to_dict()
        boots = []
        for d in draws:
            idx = np.concatenate([rows_of[j] for j in d if j in rows_of])
            boots.append(auc(x[idx], y[idx]))
        rec = {"auc": round(point, 4), "ci95": [round(float(np.nanpercentile(boots, 2.5)), 4), round(float(np.nanpercentile(boots, 97.5)), 4)],
               "n": int((~np.isnan(x)).sum()), "nan_lists": int(np.isnan(x).sum()),
               "median_negative": _r(np.nanmedian(neg[c])), "median_positive": _r(np.nanmedian(pos[c]))}
        if paired:
            both = neg.index.intersection(pos.index)
            a, b = pos.loc[both, c].to_numpy(np.float64), neg.loc[both, c].to_numpy(np.float64)
            ok = ~np.isnan(a) & ~np.isnan(b)
            rec["paired_share_higher_on_tier_B"] = round(float(((a[ok] > b[ok]) + 0.5 * (a[ok] == b[ok])).mean()), 4) if ok.any() else None
            rec["paired_n"] = int(ok.sum())
        out["columns"][c] = rec
    return out


def _r(v) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), 4)


def would_be(ids) -> pd.Series:
    from benchmark.merge_build_report import would_be_tiers
    wb = would_be_tiers()
    return pd.Series({m: wb.get(m) for m in ids})


def main() -> None:
    clean, dev_all = read_ids(CLEAN), read_ids(DEV_ALL)
    t2, t2r = lists(f"t2_top{TOP}"), lists(f"t2_retier_resample_top{TOP}")
    t1, t1r, t1rs = lists(f"t1_top{TOP}"), lists(f"t1_retier_top{TOP}"), lists(f"t1_retier_resample_top{TOP}")
    doc = {"git_commit": git_commit(), "scope": TOP, "condition": "class2", "criterion": {"set": "tier 1 board (kept or resampled)", "auc_outside": SEPARATES,
                                                                                         "and": "the 95 % interval excludes 0.5"},
           "keep_files": {"clean": str(CLEAN.relative_to(BUILD.parent.parent)), "dev_all": str(DEV_ALL.relative_to(BUILD.parent.parent))}, "sets": {}}
    # tier 2: the GLACIER-clean molecules only (GLACIER's tier-2 tables, and so the gate's, hold the 699 training molecules)
    doc["sets"]["tier 2, plain against regrouped (resampled), GLACIER-clean"] = reading(t2[t2.index.isin(clean)], t2r[t2r.index.isin(clean)], paired=True)
    for name, keep in (("GLACIER-clean dev", clean), ("all dev", dev_all)):
        wb = would_be(t1.index)
        p = t1[t1.index.isin(keep)]
        wbp = wb.reindex(p.index)
        doc["sets"][f"tier 1 plain, would-be A against would-be B, {name}"] = reading(p[wbp == "A"], p[wbp == "B"], paired=False)
        for rname, r in (("kept", t1r), ("resampled", t1rs)):
            rk = r[r.index.isin(keep)]
            doc["sets"][f"tier 1 board, would-be A plain against would-be B regrouped ({rname}), {name}"] = reading(p[wbp == "A"], rk, paired=False)
    sep = {}
    for k, v in doc["sets"].items():
        if k.startswith("tier 1 board"):
            for c, r in v["columns"].items():
                if c in GATE and (r["auc"] < SEPARATES[0] or r["auc"] > SEPARATES[1]) and not (r["ci95"][0] <= 0.5 <= r["ci95"][1]):
                    sep.setdefault(c, []).append(k)
    doc["separating_columns"] = sep
    doc["verdict"] = "some gate column separates the populations" if sep else "no gate column separates the populations: fix 1 stops here"
    OUT.mkdir(parents=True, exist_ok=True)
    dump(doc, OUT / "auc.json")
    (OUT / "auc.md").write_text(markdown(doc))
    print(markdown(doc))


def markdown(doc: dict) -> str:
    L = [f"# The gate columns' AUC for \"the answer is tier B\" (rankers/gate/auc.py, commit {doc['git_commit']})", "",
         "Class-2 lists at S4's first 300; one value per list; AUC = P(higher on the tier-B side), 95 % bootstrap over molecules. "
         f"Criterion (written before the run): AUC outside {doc['criterion']['auc_outside']} on a tier-1 board set with the interval excluding 0.5.", ""]
    for k, v in doc["sets"].items():
        paired = any("paired_share_higher_on_tier_B" in r for r in v["columns"].values())
        L += [f"## {k} (n {v['n_negative']} against {v['n_positive']})", "",
              "| column | AUC [95 %] | n (NaN) | median, tier-A side | median, tier-B side |" + (" paired share higher on tier B |" if paired else ""),
              "|---|---|---|---|---|" + ("---|" if paired else "")]
        for c, r in v["columns"].items():
            L.append(f"| {c} | {r['auc']} [{r['ci95'][0]}, {r['ci95'][1]}] | {r['n']} ({r['nan_lists']}) | {r['median_negative']} | {r['median_positive']} |"
                     + (f" {r.get('paired_share_higher_on_tier_B')} |" if paired else ""))
        L.append("")
    L += [f"**Verdict:** {doc['verdict']}" + (f": {', '.join(doc['separating_columns'])}" if doc["separating_columns"] else "") + ".", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
