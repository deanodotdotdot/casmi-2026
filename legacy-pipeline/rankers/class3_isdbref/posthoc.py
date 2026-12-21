"""Post-hoc information after the read (decides nothing): where arm 1's class-3 difference comes from, and the newly
reached molecules' answer-making relatives (results/rankers/class3_isdbref/gained.json).

Per condition: the MRR difference split into the molecules arm 1 newly reaches and the rest; per newly reached molecule
the answer candidate's provenance relatives (how many, how many are library structures with a measured spectrum), the
largest Tanimoto of one of them to the answer, the candidate's rel_sim, the edit families and the best provenance rank.

  python -I rankers/class3_isdbref/posthoc.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.class3_isdbref import BUILD, RESULTS, ROOT, inp  # noqa: E402


def main() -> None:
    from benchmark.class3_radius.core import fp64, tanimoto_one
    from benchmark.class3_radius.structures import answers_t1
    from rankers.common import git_commit
    from rankers.realistic import group_masks
    pm = pd.read_parquet(RESULTS / "per_molecule.parquet")
    lib = set(pd.read_parquet(inp("build/rankers/analogue/kaggle_dataset/analogue_structures.parquet"), columns=["molecule_key"])["molecule_key"])
    refs = pd.read_parquet(BUILD / "isdb_refs.parquet", columns=["row", "metric_key"])
    fp = np.load(BUILD / "isdb_fp.npy")
    krow = refs.drop_duplicates("metric_key").set_index("metric_key")["row"]
    ans = answers_t1().set_index("molecule_id")
    fam = {e["name"]: e["family"] for e in json.loads((ROOT / "predict" / "class3" / "edits.json").read_text())["edits"]}
    doc = {"git_commit": git_commit(), "note": "post hoc, information only"}
    for c in ("exact", "r0.7"):
        a1 = pm[(pm["condition"] == c) & (pm["arm"] == "arm1")].set_index("molecule_id")
        a0 = pm[(pm["condition"] == c) & (pm["arm"] == "arm0")].set_index("molecule_id").reindex(a1.index)
        n = len(a1)
        gained = a1.index[a1["reached"] & ~a0["reached"]]
        d = a1["rr"] - a0["rr"]
        prev = a0.index[a0["reached"]]
        g = group_masks(np.array(a1.index))
        t = pd.read_parquet(BUILD / f"cands_t1_{c}_arm1.parquet", columns=["molecule_id", "is_answer", "provenance", "rel_sim"])
        t = t[t["is_answer"] & t["molecule_id"].isin(set(gained))].drop_duplicates("molecule_id")
        mols = []
        for r in t.itertuples(index=False):
            prov = json.loads(r.provenance)
            keys = sorted({p[1] for p in prov})
            f = ans.at[r.molecule_id, "fp"]
            T = [float(tanimoto_one(fp64(f[None, :])[0], fp64(fp[[krow[k]]]))[0]) for k in keys if k in krow.index]
            mols.append({"molecule_id": r.molecule_id, "relatives": len(keys), "relatives_in_library": sum(k in lib for k in keys),
                         "max_tanimoto_relative_to_answer": round(max(T), 3) if T else None, "rel_sim": round(float(r.rel_sim), 3),
                         "edit_families": sorted({fam.get(e, e) for p in prov for e in p[2]}), "best_provenance_rank": min(p[0] for p in prov),
                         "rr_arm1": float(a1.at[r.molecule_id, "rr"]), "rank_by_p_arm1": int(a1.at[r.molecule_id, "rank_by_p"])})
        doc[c] = {"mrr_difference": round(float(d.sum() / n), 4), "from_newly_reached": round(float(d[gained].sum() / n), 4),
                  "from_the_rest": round(float(d.drop(gained).sum() / n), 4), "newly_reached": len(gained),
                  "newly_reached_would_be": {k: int(np.isin(np.array(a1.index)[g[k]], gained).sum()) for k in ("would-be A", "would-be B", "would-be 3")},
                  "newly_reached_put_in": int((a1.loc[gained, "rr"] > 0).sum()), "newly_reached_first_by_p": int((a1.loc[gained, "rank_by_p"] == 1).sum()),
                  "previously_reached_rr_up": int((a1.loc[prev, "rr"] > a0.loc[prev, "rr"]).sum()),
                  "previously_reached_rr_down": int((a1.loc[prev, "rr"] < a0.loc[prev, "rr"]).sum()), "molecules": mols}
    ge = {m["molecule_id"] for m in doc["exact"]["molecules"]}
    gr = {m["molecule_id"] for m in doc["r0.7"]["molecules"]}
    doc["newly_reached_in_both_conditions"] = len(ge & gr)
    (RESULTS / "gained.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: {kk: v for kk, v in doc[k].items() if kk != "molecules"} for k in ("exact", "r0.7")}))


if __name__ == "__main__":
    main()
