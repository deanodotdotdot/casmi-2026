"""The recall diagnostic of the CASMI 2022 new molecules (results/benchmark/casmi2022/README.md, "The recall diagnostic"):
where each answer is lost along the pipeline, from the whole-list positions table (rankers/casmidiag/tables.py
positions), the served reads of S1 and poolstruct (the per-molecule CSVs) and, when it exists, glacier's score table
on the features table (whether the answer's formula group was simulated).

  .venv/bin/python -I rankers/casmidiag/diagnostic.py   # -> results/benchmark/casmi2022/recall_diagnostic.{json,md}

The loss stages, one per molecule (`classify`): no usable spectrum (the molecule has no query spectrum, so nothing is
searched: it is absent from the positions table); not in the pool; in the pool but outside the window (the answer's mass
error against the molecule's consensus mass beyond 5 ppm for a tier-B row or 10 ppm for a tier-A row); in range but
absent from the list (a pool row without an embedding, or a mass the pool computes differently); in the list but below
S4's position 300 (the re-ranker never sees it); within 300 but re-ranked out of the 25 (the trees); within 25.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.casmidiag import ANSWERS, BUILD, DIAG_MOLECULES, POSITIONS, RESULTS, TABLE, TOP, new_ids  # noqa: E402
from rankers.common import git_commit, log  # noqa: E402

S1 = "merge_rerank_combined3_regroup_top300"
POOLSTRUCT = "merge_rerank_combined3_regroup_top300_poolstruct"
STAGES = ("no usable spectrum", "not in pool", "outside window (mass)", "in range, absent from list", "in list, below 300", "within 300, out of 25", "within 25")
GROUPS = (("new", None), ("would-be A", ("would_be", "A")), ("would-be B", ("would_be", "B")), ("would-be 3", ("would_be", "3")),
          ("AnalytiCon", ("collection", "Analyticon")), ("eMolecules", ("collection", "Emolcules")))
WINDOW_PPM = {"A": 10.0, "B": 5.0}  # tier A within 10 ppm (window_ppm_A), tier B within 5 ppm (window_ppm): predict/merge_params.json


def classify(in_pool: bool, pool_tier: str | None, answer_ppm: float, in_list: bool, position: float, served_rank: int, top: int = TOP,
             usable_spectrum: bool = True) -> str:
    """The loss stage of one molecule (the module docstring). `served_rank`: the answer's rank in the served list, 0 a miss;
    `usable_spectrum`: whether the molecule has a query spectrum at all (a row of diag_molecules.parquet)."""
    if not usable_spectrum:
        return STAGES[0]
    if not in_pool:
        return STAGES[1]
    if not in_list:
        limit = WINDOW_PPM.get(str(pool_tier), 5.0)
        return STAGES[2] if not np.isfinite(answer_ppm) or abs(answer_ppm) > limit else STAGES[3]
    if position > top:
        return STAGES[4]
    return STAGES[6] if served_rank > 0 else STAGES[5]


def served_ranks(method: str, ids) -> pd.Series:
    p = RESULTS / f"{method}_served.per_molecule.csv"
    d = pd.read_csv(p, dtype={"molecule_id": str}).set_index("molecule_id")["rank"]
    return d.reindex(ids).fillna(0).astype(int)


def glacier_simulated(ids) -> pd.Series | None:
    """Per molecule: whether the answer's row has a GLACIER value in the features table's score table (its formula group
    among the first 100 was simulated), or None when the score table does not exist yet."""
    p = BUILD.parent / "glacier" / "scores_casmi_top300.parquet"
    if not (p.exists() and TABLE.exists()):
        return None
    t = pd.read_parquet(TABLE, columns=["molecule_id", "candidate_key", "position", "is_answer"])
    t["molecule_id"] = t["molecule_id"].astype(str)
    g = pd.read_parquet(p, columns=["molecule_id", "candidate_key", "glacier_cos"])
    g["molecule_id"] = g["molecule_id"].astype(str)
    a = t[t["is_answer"]].sort_values("position").drop_duplicates("molecule_id").merge(g, on=["molecule_id", "candidate_key"], how="left")
    sim = a.set_index("molecule_id")["glacier_cos"].notna()
    return sim.reindex(ids).fillna(False)


def build() -> dict:
    commit = git_commit()  # before this run writes its own tracked records, which would stamp it -dirty
    ids = sorted(new_ids())
    dg = pd.read_parquet(DIAG_MOLECULES).assign(molecule_id=lambda d: d["molecule_id"].astype(str)).set_index("molecule_id")
    usable = set(dg.index)  # the molecules with a usable query spectrum (tables.py positions: new_with_usable_spectra)
    dg = dg.reindex(ids)
    mol = pd.read_csv(RESULTS / "molecules.csv", dtype={"metric_key": str})
    ans = pd.read_parquet(ANSWERS).assign(molecule_id=lambda d: d["molecule_id"].astype(str)).set_index("molecule_id").reindex(ids)
    mol = mol.set_index("metric_key").reindex(ans["metric_key"].to_numpy())
    mol.index = ans.index
    s1, ps = served_ranks(S1, ids), served_ranks(POOLSTRUCT, ids)
    sim = glacier_simulated(ids)
    rows = []
    for m in ids:
        d = dg.loc[m]
        in_pool = bool(mol.loc[m, "in_pool"]) if pd.notna(mol.loc[m, "in_pool"]) else False
        tier = mol.loc[m, "pool_tier"] if in_pool else None
        in_list = bool(d["answer_in_list"]) if pd.notna(d["answer_in_list"]) else False
        pos = float(d["answer_position"]) if pd.notna(d["answer_position"]) else np.inf
        rows.append({"molecule_id": m, "would_be": str(ans.loc[m, "would_be"]), "collection": ans.loc[m, "collection"], "usable_spectrum": m in usable,
                     "in_pool": in_pool, "pool_tier": tier,
                     "answer_ppm": float(d["answer_ppm"]) if pd.notna(d["answer_ppm"]) else np.nan, "window_size": d["window_size"], "list_length": d["list_length"],
                     "n_hits": d["n_hits"], "answer_in_list": in_list, "answer_position": pos, "answer_source": d["answer_source"], "answer_tier_b": d["answer_tier_b"],
                     "s1_rank": int(s1[m]), "poolstruct_rank": int(ps[m]), "stage_s1": classify(in_pool, tier, float(d["answer_ppm"]), in_list, pos, int(s1[m]), usable_spectrum=m in usable),
                     "stage_poolstruct": classify(in_pool, tier, float(d["answer_ppm"]), in_list, pos, int(ps[m]), usable_spectrum=m in usable),
                     "glacier_simulated": (bool(sim[m]) if sim is not None else None)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "recall_diagnostic.per_molecule.csv", index=False)
    doc = {"molecules": len(ids), "positions_table": str(POSITIONS), "served": {"S1": S1, "poolstruct": POOLSTRUCT}, "git_commit": commit, "groups": {}}
    for gname, sel in GROUPS:
        g = df if sel is None else df[df[sel[0]].astype(str) == sel[1]]
        n = len(g)
        if n == 0:
            continue
        rec = {"n": n}
        for model, col in (("S1", "stage_s1"), ("poolstruct", "stage_poolstruct")):
            counts = g[col].value_counts()
            rec[model] = {s: {"molecules": int(counts.get(s, 0)), "share": round(float(counts.get(s, 0)) / n, 4)} for s in STAGES}
        inl = g[g["answer_in_list"]]
        rec["answer_within"] = {str(k): int((inl["answer_position"] <= k).sum()) for k in (25, 100, 300, 500)}
        rec["answer_in_list"] = int(len(inl))
        missed = inl[(inl["answer_position"] <= TOP) & (inl["s1_rank"] == 0)]
        below = inl[inl["answer_position"] > TOP]
        rec["median_position"] = {"reachable but out of 25 (S1)": (float(missed["answer_position"].median()) if len(missed) else None),
                                  "in list below 300": (float(below["answer_position"].median()) if len(below) else None),
                                  "all in list": float(inl["answer_position"].median()) if len(inl) else None}
        ppm = g["answer_ppm"].dropna()
        rec["answer_ppm"] = {"median_abs": round(float(ppm.abs().median()), 3) if len(ppm) else None, "p90_abs": round(float(ppm.abs().quantile(0.9)), 3) if len(ppm) else None,
                             "beyond_5": int((ppm.abs() > 5).sum()), "beyond_10": int((ppm.abs() > 10).sum())}
        rec["window_size"] = {"median": float(g["window_size"].median()), "p90": float(g["window_size"].quantile(0.9)), "max": int(g["window_size"].max())}
        rec["list_length"] = {"median": float(g["list_length"].median()), "max": int(g["list_length"].max())}
        rec["hits"] = {"molecules_with_a_library_hit": int((g["n_hits"] > 0).sum())}
        if sim is not None:
            w = inl[inl["answer_position"] <= 100]
            rec["glacier"] = {"answer_within_100": int(len(w)), "answer_in_a_simulated_group": int(w["glacier_simulated"].fillna(False).astype(bool).sum())}
        doc["groups"][gname] = rec
    doc["stages"] = list(STAGES)
    (RESULTS / "recall_diagnostic.json").write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    (RESULTS / "recall_diagnostic.md").write_text(markdown(doc))
    log(f"wrote {RESULTS / 'recall_diagnostic.json'}")
    return doc


def markdown(doc: dict) -> str:
    L = [f"# The recall diagnostic of the CASMI 2022 new molecules ({doc['molecules']}; commit {doc['git_commit']})", "",
         "Where each answer is lost along the pipeline (rankers/casmidiag/diagnostic.py). Counts (share of the group).", ""]
    for model in ("S1", "poolstruct"):
        L += [f"## {model} ({doc['served'][model]})", "", "| group | n | " + " | ".join(doc["stages"]) + " |", "|---|---|" + "---|" * len(doc["stages"])]
        for g, rec in doc["groups"].items():
            L.append(f"| {g} | {rec['n']} | " + " | ".join(f"{rec[model][s]['molecules']} ({rec[model][s]['share']:.3f})" for s in doc["stages"]) + " |")
        L.append("")
    L += ["## Reach and positions", "", "| group | n | in list | within 25 / 100 / 300 / 500 | median position: all in list / reachable but out of 25 (S1) / below 300 | answer ppm: median abs / p90 abs / beyond 5 / beyond 10 | window size median / p90 / max | with a library hit |",
          "|---|---|---|---|---|---|---|---|"]
    for g, rec in doc["groups"].items():
        w = rec["answer_within"]; mp = rec["median_position"]; pp = rec["answer_ppm"]; ws = rec["window_size"]
        L.append(f"| {g} | {rec['n']} | {rec['answer_in_list']} | {w['25']} / {w['100']} / {w['300']} / {w['500']} | {mp['all in list']} / {mp['reachable but out of 25 (S1)']} / {mp['in list below 300']} | "
                 f"{pp['median_abs']} / {pp['p90_abs']} / {pp['beyond_5']} / {pp['beyond_10']} | {ws['median']} / {ws['p90']} / {ws['max']} | {rec['hits']['molecules_with_a_library_hit']} |")
    if any("glacier" in rec for rec in doc["groups"].values()):
        L += ["", "| group | answer within 100 | in a simulated GLACIER group |", "|---|---|---|"]
        for g, rec in doc["groups"].items():
            if "glacier" in rec:
                L.append(f"| {g} | {rec['glacier']['answer_within_100']} | {rec['glacier']['answer_in_a_simulated_group']} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    build()
