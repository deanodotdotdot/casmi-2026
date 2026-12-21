"""ISDB's spectral evidence with membership taken out (results/rankers/isdb/README.md, "The standard report"): ordered
alone, isdb_cos puts every valued row ahead of the NaN rows, so the standard report's single-column readings mix the
cosine with LOTUS membership. Here only lists whose answer row has a value are read, and the answer is compared with the
list's other valued rows only: the within-list AUC of isdb_cos (ties half) and whether the answer is first among them,
over the whole list and within the answer's heavy-atom composition. Information only, added after the rules, deciding
nothing. Sets: tier 2's plain class-2 lists (the training tier) and tier 1's dev set (the final slice excluded) by
would-be group, class 2, and class 1 over the molecules with a reference spectrum.

  .venv/bin/python -I rankers/isdb/spectral.py      # results/rankers/isdb/spectral.json and .md
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import RESULTS, ROOT, answers, candidate_table, dump, git_commit, join_scores, log, read_ids  # noqa: E402

FINAL_SLICE = ROOT / "benchmark" / "frozen" / "final_slice_t1.txt"


def per_list(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mid, g in df.groupby("molecule_id", sort=False):
        v = g["isdb_cos"].to_numpy(np.float64)
        a = g["is_answer"].to_numpy(bool)
        comp = g["composition"].astype(str).to_numpy()
        ok = ~np.isnan(v)
        ans = np.flatnonzero(a & ok)
        if len(ans) == 0:
            continue
        i = ans[np.argmax(v[ans])]  # the best-scored accepted answer
        for scope, riv in (("list", ok & ~a), ("composition", ok & ~a & (comp == comp[i]))):
            r = v[riv]
            if len(r) == 0:
                continue
            rows.append({"molecule_id": mid, "scope": scope, "rivals": len(r), "auc": float(((r < v[i]).sum() + 0.5 * (r == v[i]).sum()) / len(r)),
                         "first": float((r < v[i]).all())})
    return pd.DataFrame(rows)


def summary(p: pd.DataFrame, n_lists: int) -> dict:
    out = {"lists": n_lists}
    rng = np.random.default_rng(0)
    for scope in ("list", "composition"):
        s = p[p["scope"] == scope]
        if s.empty:
            out[scope] = None
            continue
        auc = s["auc"].to_numpy()
        boots = [auc[rng.integers(0, len(auc), len(auc))].mean() for _ in range(1000)]
        out[scope] = {"lists_read": len(s), "auc": round(float(auc.mean()), 4), "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
                      "answer_first": round(float(s["first"].mean()), 4), "median_rivals": float(s["rivals"].median())}
    return out


def read_set(tier: int, cond: str, ids: set | None) -> dict:
    df = candidate_table(tier, False, ["condition", "molecule_id", "candidate_key", "position", "is_answer", "composition"], top=300)
    df = df[df["condition"] == cond]
    if ids is not None:
        df = df[df["molecule_id"].isin(ids)]
    df, _ = join_scores(df.reset_index(drop=True), ["isdb"], tier, False, columns=["isdb_cos"], top=300)
    n = int(df["molecule_id"].nunique())
    return summary(per_list(df), n)


def main() -> None:
    t0 = time.time()
    doc = {"note": "information only, added after the rules; lists whose answer has a value, the answer against the list's other valued rows"}
    doc["tier 2, class 2"] = read_set(2, "class2", None)
    a1 = answers(1)
    dev = set(a1.index) - read_ids(FINAL_SLICE)
    for g in ("A", "B"):
        ids = {m for m in dev if a1.loc[m, "would_be"] == g}
        doc[f"tier 1 dev, class 2, would-be {g}"] = read_set(1, "class2", ids)
    refs = {m for m in dev if a1.loc[m, "refs"] not in ("0", 0, None)}
    doc["tier 1 dev, class 1, refs >= 1"] = read_set(1, "class1", refs)
    doc["git_commit"] = git_commit()
    doc["seconds"] = round(time.time() - t0, 1)
    dump(doc, RESULTS / "isdb" / "spectral.json")
    L = ["# ISDB's spectral evidence among valued rows (`rankers/isdb/spectral.py`)", "", doc["note"] + ".", "",
         "| set | lists | read (list) | AUC vs the list's valued rivals [95 %] | answer first | median rivals | read (composition) | AUC within composition [95 %] | answer first |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, v in doc.items():
        if not isinstance(v, dict):
            continue
        l, c = v["list"], v["composition"]
        L.append(f"| {k} | {v['lists']} | {l['lists_read'] if l else 0} | {l['auc'] if l else ''} {l['ci95'] if l else ''} | {l['answer_first'] if l else ''} | "
                 f"{l['median_rivals'] if l else ''} | {c['lists_read'] if c else 0} | {c['auc'] if c else ''} {c['ci95'] if c else ''} | {c['answer_first'] if c else ''} |")
    (RESULTS / "isdb" / "spectral.md").write_text("\n".join(L) + "\n")
    log(f"wrote spectral.json ({doc['seconds']} s)")


if __name__ == "__main__":
    main()
