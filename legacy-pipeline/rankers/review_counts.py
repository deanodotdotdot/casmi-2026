"""The counts behind docs/evaluation/rankers_review.md's findings, from the candidate tables and the benchmark's answers: what the
class-2 answers of each re-ranker table look like against their decoys (the tier-B flag, the documentation prior's pop,
the organism count n_taxa), what the leakage-clean tier-1 subsets are made of (would-be tier, slice, reference spectra,
the answer's documentation), how many would-be-B molecules keep their answer in S4's first 100 in the plain and the
regrouped table, and (the one model read, inference only) S5 against S4 on the dev set: S4 is the table in its own
order, S5 the shipped re-ranker's order (predict/merge_params.json, merge_rerank).

  .venv/bin/python -I rankers/review_counts.py            # results/rankers/review_counts.json
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

import rankers.realistic as RL  # noqa: E402
from rankers.common import RESULTS, ROOT, answers, candidate_table, dump, git_commit, read_ids  # noqa: E402

CLEAN = {"glacier": "build/rankers/glacier/clean_ids.txt", "mist": "build/rankers/mist/clean_ids.txt",
         "mist+glacier": "results/rankers/combined/clean_mist_glacier.txt"}


def r4(x) -> float:
    return round(float(x), 4)


def label_shift(tier: int, retier: bool) -> dict:
    """Class-2 rows of one table: answers against decoys."""
    df = candidate_table(tier, retier, ["condition", "molecule_id", "tier_b", "pop", "n_taxa", "is_answer"])
    c2 = df[df["condition"] == "class2"]
    out = {"molecules": int(c2["molecule_id"].nunique()), "rows": len(c2)}
    for name, part in (("answers", c2[c2["is_answer"]]), ("decoys", c2[~c2["is_answer"]])):
        out[name] = {"rows": len(part), "tier_b_share": r4(part["tier_b"].mean()), "pop_median": r4(part["pop"].median()),
                     "pop_zero_share": r4((part["pop"] == 0).mean()), "n_taxa_zero_share": r4((part["n_taxa"] == 0).mean())}
    return out


def composition(ids: list[str]) -> dict:
    """Tier-1 molecules `ids`: counts by would-be tier, slice and reference bucket; the would-be-3 molecules' profile."""
    a = answers(1).loc[ids]
    w3 = a[a["would_be"] == "3"]
    return {"n": len(a), "would_be": {k: int(v) for k, v in a["would_be"].value_counts().sort_index().items()},
            "slice": {k: int(v) for k, v in a["slice"].value_counts().sort_index().items()},
            "no_reference_spectrum": int((a["refs"].astype(str) == "0").sum()),
            "dev": int(RL.dev_mask(a.index).sum()),
            "would_be_3": {"n": len(w3), "gnps_slice": int((w3["slice"] == "gnps").sum()), "no_reference_spectrum": int((w3["refs"].astype(str) == "0").sum()),
                           "answer_undocumented (pop 0)": int((w3["answer_pop"] == 0).sum()), "in_coconut": int(w3["in_coconut"].astype(bool).sum())}}


def answer_in_first_100() -> dict:
    """Tier 1's would-be-B molecules: how many have rows in the plain and the regrouped table, and how many of those hold
    the answer among S4's first 100 under class2; over all of tier 1 and over the dev set."""
    a = answers(1)
    wb_b = sorted(a.index[a["would_be"] == "B"])
    dev = set(np.asarray(wb_b)[RL.dev_mask(wb_b)])
    out = {"would_be_B": len(wb_b), "would_be_B_dev": len(dev)}
    for name, retier in (("plain", False), ("regrouped", True)):
        df = candidate_table(1, retier, ["condition", "molecule_id", "is_answer"])
        c2 = df[(df["condition"] == "class2") & df["molecule_id"].isin(set(wb_b))]
        rows, ans = set(c2["molecule_id"]), set(c2.loc[c2["is_answer"], "molecule_id"])
        out[name] = {"with_rows": len(rows), "with_answer": len(ans), "with_rows_dev": len(rows & dev), "with_answer_dev": len(ans & dev)}
    return out


def s4_against_s5() -> dict:
    """S5 against S4 per realistic group of tier 1's dev set, with the paired difference S5 - S4."""
    import json

    import benchmark.merge_rerank as MR
    from predict.rerank import TreeModel, model_path
    rcfg = json.loads((ROOT / "predict" / "merge_params.json").read_text())["variants"]["merge_rerank"]["rerank"]
    model, variant = TreeModel.read(model_path(rcfg)), rcfg.get("variant", "A")
    t1 = MR.Tier(1)
    s5 = MR.rr_by_condition(t1, MR.order_key(t1, model.raw(t1.matrix(model.features)).astype(np.float64), variant))
    s4 = MR.rr_by_condition(t1, MR.order_key(t1, None, variant))
    dev, g = RL.dev_mask(t1.ids), RL.group_masks(t1.ids)
    sets = {"class1, refs >= 1": ("class1", g["refs >= 1"]), "class1, refs 0": ("class1", ~g["refs >= 1"]),
            "class1, all": ("class1", np.ones(len(t1.ids), bool)), "class2, would-be A": ("class2", g["would-be A"]),
            "class2, would-be B": ("class2", g["would-be B"])}
    out = {"set": RL.DEV_NOTE, "S5": f"predict/{rcfg['model']} (variant {variant})", "S4": "the table in its own order"}
    for name, (c, m) in sets.items():
        m = m & dev
        out[name] = {"n": int(m.sum()), "S4": r4(s4[c][m].mean()), "S5": r4(s5[c][m].mean()), "S5 - S4": MR.paired(s5[c][m], s4[c][m], t1.ids[m])}
    return out


def main() -> None:
    doc = {"git_commit": git_commit(), "label_shift_class2": {}, "tier1_composition": {}}
    for tier, retier, name in ((2, False, "t2"), (1, False, "t1"), (1, True, "t1_retier")):
        doc["label_shift_class2"][name] = label_shift(tier, retier)
    all_ids = sorted(answers(1).index)
    doc["tier1_composition"]["all"] = composition(all_ids)
    for label, path in CLEAN.items():
        keep = read_ids(ROOT / path)
        doc["tier1_composition"][label] = {"file": path, **composition([m for m in all_ids if m in keep])}
    doc["would_be_B_answer_in_first_100"] = answer_in_first_100()
    doc["s4_against_s5_dev"] = s4_against_s5()
    dump(doc, RESULTS / "review_counts.json")
    print(open(RESULTS / "review_counts.json").read())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
