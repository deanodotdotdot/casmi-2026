"""Why the swap rule rarely fires where the public notebook wins (results/pc/swaprule/README.md): from swap.py's
per_molecule.csv, the 52 their-first molecules' P ranks and, for the lists with the answer at P's rank 2, each of the
rule's three conditions; and for every swapped list, where P had put the answer. Writes results/pc/swaprule/diagnosis.json.

  /home/dean/mass-spec/.venv/bin/python -I rankers/pc_swaprule/diagnose.py"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/pc/swaprule"

if __name__ == "__main__":
    pm = pd.read_csv(OUT / "per_molecule.csv", dtype={"molecule_id": str})
    pub = pd.read_csv(ROOT / "results/gap/public/per_molecule.csv", dtype={"molecule_id": str})
    tf = set(pub[(pub.their_rank == 1) & (pub.our_rank != 1)].molecule_id)
    o = pm[pm.group.isin(["class2_A", "class2_B"]) & pm.molecule_id.isin(tf)]
    a2 = o[o.p_rank == 2]
    doc = {"their_first": {"n": int(len(o)), "p_rank_counts": {str(k): int(v) for k, v in o.p_rank.value_counts().sort_index().items()},
                           "answer_at_2": {"n": int(len(a2)), "same_composition": int((a2.same_composition == True).sum()),  # noqa: E712
                                           "b_votes_counts": {str(int(k)): int(v) for k, v in a2.b_votes.value_counts().sort_index().items()},
                                           "votes_ge3": int((a2.b_votes >= 3).sum()), "pop_a_gt_pop_b": int((a2.pop_a_gt_b == True).sum()),  # noqa: E712
                                           "swapped": int(a2.swapped.sum())}},
           "swapped_lists_by_p_answer_rank": {g: {str(k): int(v) for k, v in s.p_rank.value_counts().sort_index().items()}
                                              for g, s in pm[pm.swapped].groupby("group")}}
    (OUT / "diagnosis.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
