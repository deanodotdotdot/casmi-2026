"""pc-swaprule (results/pc/swaprule/README.md): a fixed isomer swap at rank 1 of P's lists.

P = merge_rerank_combined3_regroup_top300_poolstruct (kernel v16; trees fitted on tier 2 only, so out of sample on the
dev molecules), scored over the three tier-1 tables as rankers/window/read.py does (labtools.evaluate.score_frame: the
serving order, metric-key deduplication, ties by S4's position). On each class-1 and class-2 list, with A the first
and B the second candidate, A and B swap when all of:

  1. composition(A) == composition(B);
  2. B beats A on at least three of ranker_z, glacier_cos, analogue_ap, frag2_weighted (higher is better; B wins a
     column when B is not NaN and A is NaN or B > A; a tie or a NaN in B is A's);
  3. pop(A) > pop(B).

Nothing else moves. The unmodified ranks are asserted to reproduce P's evaluation record on every molecule first.

  MASS_SPEC_INPUT_ROOT=/home/dean/mass-spec /home/dean/mass-spec/.venv/bin/python -I rankers/pc_swaprule/swap.py

Writes results/pc/swaprule/swap.json, swap.md and per_molecule.csv."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
P_MODEL = ROOT / "predict" / "rerank_model_combined3_regroup_top300_poolstruct.json"
P_VARIANT = "merge_rerank_combined3_regroup_top300_poolstruct"
P_RECORD = INPUT / ("build/lab/stage-store/objects/ac5658eb60c3ca0d1c2d9fde65af255c2f648a3dcda136ca5bf6a8d5a637ef26/"
                    "outputs/evaluation/result.json")
FOLDS = ROOT / "results/gap/crossfit/folds.json"
PUBLIC = ROOT / "results/gap/public/per_molecule.csv"
SCOPE_KEYS = INPUT / "build/rankers/scope/candidate_metric_keys.parquet"
ANSWERS = INPUT / "build/benchmark/tier1_answers.parquet"
OUT = ROOT / "results/pc/swaprule"
TABLES = {"ordinary": ("rerank_t1_top300", "t1_top300"), "kept": ("rerank_t1_retier_top300", "t1_retier_top300"),
          "resampled": ("rerank_t1_retier_resample_top300", "t1_retier_resample_top300")}
GROUPS = {"class1_refs": ("ordinary", "class1"), "class2_A": ("ordinary", "class2"), "class2_B": ("ordinary", "class2"),
          "regrouped_kept": ("kept", "class2"), "regrouped_resampled": ("resampled", "class2")}
SPECTRAL = {"ranker_z": None, "glacier_cos": "glacier", "analogue_ap": "analogue", "frag2_weighted": "frag2"}
TOP, BOOT, SEED = 25, 2000, 0
P1, P2A, P2B = 0.19, 0.28, 0.16


def lists(variant: str, ids: set[str], keys: pd.Series, cfg: dict, model) -> pd.DataFrame:
    """Every row of the variant's class-1 and class-2 lists of `ids` with P's rank (int32 max: invalid or a duplicate),
    is_answer and the rule's columns."""
    from labtools.evaluate import Inputs, score_frame
    table, suffix = TABLES[variant]
    df = pd.read_parquet(INPUT / "build/merge" / f"{table}.parquet")
    df["molecule_id"] = df["molecule_id"].astype(str)
    df = df[df["molecule_id"].isin(ids) & df["condition"].isin(["class1", "class2"])].copy().reset_index(drop=True)
    if not df["candidate_key"].isin(keys.index).all():
        raise SystemExit(f"candidate keys of {variant} without a metric key")
    df["_metric_key"] = df["candidate_key"].map(keys)
    scope = {"top": 300, "tag": None, "scorer_extra": cfg.get("scorer_extra", {})}
    out = []
    for cond, sub in df.groupby("condition", sort=True):
        sub = sub.reset_index(drop=True)
        t0 = time.time()
        sub["p_rank"] = score_frame(sub, {"model": str(P_MODEL)}, variant, Inputs(INPUT), scope, (cfg, model))
        for col, scorer in SPECTRAL.items():
            if scorer is not None:
                s = pd.read_parquet(INPUT / f"build/rankers/{scorer}/scores_{suffix}.parquet",
                                    columns=["condition", "molecule_id", "candidate_key", col])
                s["molecule_id"] = s["molecule_id"].astype(str)
                n = len(sub)
                sub = sub.merge(s, on=["condition", "molecule_id", "candidate_key"], how="left", validate="one_to_one", indicator=True)
                assert len(sub) == n and (sub.pop("_merge") == "both").all(), f"{scorer} scores miss rows of {variant} {cond}"
        out.append(sub[["condition", "molecule_id", "candidate_key", "p_rank", "is_answer", "composition", "pop", *SPECTRAL]])
        print(f"{variant} {cond}: {sub['molecule_id'].nunique()} molecules, {len(sub):,} rows, {time.time() - t0:.0f} s", flush=True)
    return pd.concat(out, ignore_index=True)


def b_wins(a: float, b: float) -> bool:
    return (not np.isnan(b)) and (np.isnan(a) or b > a)


def apply_rule(df: pd.DataFrame) -> pd.DataFrame:
    """Per list: P's answer rank, the rule's answer rank (0 beyond 25 or absent), whether it swapped, and its details."""
    rows = []
    for (cond, mol), g in df.groupby(["condition", "molecule_id"], sort=True):
        ranks = g["p_rank"].to_numpy(np.int64)
        ans = g["is_answer"].to_numpy(bool)
        a, b = g[ranks == 1], g[ranks == 2]
        swap, votes, same, doc = False, None, None, None
        if len(a) == 1 and len(b) == 1:
            A, B = a.iloc[0], b.iloc[0]
            same = A["composition"] == B["composition"]
            votes = sum(b_wins(float(A[c]), float(B[c])) for c in SPECTRAL)
            doc = bool(A["pop"] > B["pop"])
            swap = bool(same and votes >= 3 and doc)
        new = ranks.copy()
        if swap:
            new[ranks == 1], new[ranks == 2] = 2, 1
        best = lambda r: int(r[ans].min()) if ans.any() else 10**9  # noqa: E731
        p, s = best(ranks), best(new)
        rows.append({"condition": cond, "molecule_id": mol, "p_rank": p if p <= TOP else 0, "rule_rank": s if s <= TOP else 0,
                     "retrieved": bool(ans.any()), "swapped": swap, "same_composition": same, "b_votes": votes, "pop_a_gt_b": doc})
    return pd.DataFrame(rows)


def rr(r: np.ndarray) -> np.ndarray:
    return np.where(r > 0, 1.0 / np.maximum(r, 1), 0.0)


def paired(rule: np.ndarray, p: np.ndarray, ids, swapped: np.ndarray) -> dict:
    from benchmark.scorer import paired_difference
    a, b = rr(rule), rr(p)
    d = paired_difference(pd.DataFrame({"molecule_id": ids, "rr": a}), pd.DataFrame({"molecule_id": ids, "rr": b}), n=BOOT, seed=SEED)
    return {"n": int(len(a)), "p_mrr": round(float(b.mean()), 4), "rule_mrr": round(float(a.mean()), 4), "delta": round(d["difference"], 4),
            "ci95": [round(x, 4) for x in d["ci95"]], "swapped": int(swapped.sum()), "gained": int((a > b).sum()), "lost": int((a < b).sum()),
            "swapped_answer_at_1_or_2": int((swapped & ((p == 1) | (p == 2))).sum())}


def boot_mean(parts: list[tuple[np.ndarray, float]]) -> list[float]:
    """rankers/quickscreen.py's boot_mean: each part's molecules resampled independently (seed 0, 2,000)."""
    rng = np.random.default_rng(SEED)
    total = np.zeros(BOOT)
    for d, w in parts:
        total += w * d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
    return [round(float(np.percentile(total, 2.5)), 4), round(float(np.percentile(total, 97.5)), 4)]


def main() -> None:
    from predict.rerank import TreeModel
    from rankers import realistic as R
    t0 = time.time()
    ids = set(json.loads(FOLDS.read_text())["fold"])
    final = {l.split("#")[0].strip() for l in (ROOT / "benchmark/frozen/final_slice_t1.txt").read_text().splitlines()} - {""}
    assert not ids & final, "a final-slice molecule among the 609"
    rec = json.loads(P_RECORD.read_text())["per_molecule"]
    params = json.loads((ROOT / "predict" / "merge_params.json").read_text())
    cfg = dict(params["variants"][P_VARIANT]["rerank"])
    cfg["leader_threshold"] = cfg.get("leader_threshold", params["cutoff"])
    model = TreeModel.read(P_MODEL)
    keys = pd.read_parquet(SCOPE_KEYS, columns=["candidate_key", "metric_key"]).drop_duplicates().set_index("candidate_key")["metric_key"]
    refs = pd.read_parquet(ANSWERS, columns=["molecule_id", "refs"])
    refs = dict(zip(refs["molecule_id"].astype(str), refs["refs"].astype(str)))
    res = {v: apply_rule(lists(v, ids, keys, cfg, model)).set_index(["condition", "molecule_id"]) for v in TABLES}

    doc = {"what": "pc-swaprule: P's lists with the fixed rank-1/2 isomer swap minus P's lists (rankers/pc_swaprule/swap.py)",
           "rule": "swap ranks 1 and 2 when same composition, B wins >= 3 of " + ", ".join(SPECTRAL) + " (NaN in B: A's; NaN in A: B's; ties: A's), pop(A) > pop(B)",
           "model": str(P_MODEL.relative_to(ROOT)), "record": str(P_RECORD), "molecules": len(ids), "groups": {}, "test_like": {},
           "reproduction": {}, "condition_counts": {}}
    parts, diffs, per = {}, {}, []
    name_of = {"class1_refs": R.CLASS1, "class2_A": R.CLASS2A, "regrouped_kept": R.REGROUPED, "regrouped_resampled": R.REGROUPED_RESAMPLED}
    for g, (variant, cond) in GROUPS.items():
        b = pd.DataFrame(rec[g]).set_index("molecule_id")
        mols = sorted(m for m in b.index if m in ids)
        sub = res[variant].loc[cond].reindex(mols)  # a list absent from the table (10 regrouped molecules): rank 0 on both sides
        absent = sub["p_rank"].isna()
        sub.loc[absent, ["p_rank", "rule_rank"]] = 0
        sub.loc[absent, ["swapped", "retrieved"]] = False
        sub["p_rank"], sub["rule_rank"], sub["swapped"] = sub["p_rank"].astype(int), sub["rule_rank"].astype(int), sub["swapped"].astype(bool)
        mismatch = int((sub["p_rank"].to_numpy() != b.loc[mols, "candidate_rank"].to_numpy()).sum())
        doc["reproduction"][g] = {"n": len(mols), "mismatches": mismatch, "lists_absent_from_table": int(absent.sum())}
        assert mismatch == 0, f"{g}: {mismatch} molecules differ from P's record"
        p, r, sw = sub["p_rank"].to_numpy(int), sub["rule_rank"].to_numpy(int), sub["swapped"].to_numpy(bool)
        doc["groups"][g] = paired(r, p, mols, sw)
        d = rr(r) - rr(p)
        if g in name_of:
            parts[name_of[g]] = (np.asarray(mols), d)
        zero = np.array([refs.get(m) == "0" for m in mols])
        if g != "class1_refs":
            doc["test_like"][g + "_refs0"] = paired(r[zero], p[zero], np.asarray(mols)[zero], sw[zero])
            diffs[g] = d[zero]
        else:
            diffs[g] = d
        doc["condition_counts"][g] = {"lists_with_two": int(sub["b_votes"].notna().sum()), "same_composition": int((sub["same_composition"] == True).sum()),  # noqa: E712
                                      "same_and_votes_ge3": int(((sub["same_composition"] == True) & (sub["b_votes"] >= 3)).sum()),  # noqa: E712
                                      "swapped": int(sw.sum())}
        per.append(sub.reset_index().assign(group=g, refs=[refs.get(m) for m in mols]))
    doc["expected_board"] = {term: R.board_reading(parts, regrouped=term) for term in ("kept", "resampled", "mean")}
    regrouped0 = (diffs["regrouped_kept"] + diffs["regrouped_resampled"]) / 2.0
    doc["test_like"]["board"] = {"definition": f"{P1} x class1_refs + {P2A} x class2_A (refs 0) + {P2B} x mean of the two regrouped tables (refs 0)",
                                 "delta": round(P1 * float(diffs["class1_refs"].mean()) + P2A * float(diffs["class2_A"].mean()) + P2B * float(regrouped0.mean()), 4),
                                 "ci95": boot_mean([(diffs["class1_refs"], P1), (diffs["class2_A"], P2A), (regrouped0, P2B)])}
    per = pd.concat(per, ignore_index=True)

    pub = pd.read_csv(PUBLIC, dtype={"molecule_id": str})
    pub = pub[pub["molecule_id"].isin(ids)]
    their_first = pub[(pub["their_rank"] == 1) & (pub["our_rank"] != 1)]["molecule_id"]
    ours_first = pub[(pub["our_rank"] == 1) & (pub["their_rank"] != 1)]["molecule_id"]
    ordinary = res["ordinary"].loc["class2"]
    for name, m in (("their_first", their_first), ("ours_first", ours_first)):
        s = ordinary.loc[sorted(m)]
        p, r, sw = s["p_rank"].to_numpy(int), s["rule_rank"].to_numpy(int), s["swapped"].to_numpy(bool)
        doc[name] = {"definition": f"results/gap/public/per_molecule.csv, {name.replace('_', ' ')} (class 2, ordinary table)",
                     **paired(r, p, list(s.index), sw)}
    doc["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "swap.json").write_text(json.dumps(doc, indent=1) + "\n")
    per.to_csv(OUT / "per_molecule.csv", index=False)
    lines = ["| group | n | P | rule | rule − P [95 %] | swapped | gained / lost |", "|---|---:|---:|---:|---|---:|---|"]
    for name, x in list(doc["groups"].items()) + [(k, v) for k, v in doc["test_like"].items() if k != "board"] + \
            [("their_first (52)", doc["their_first"]), ("ours_first (123)", doc["ours_first"])]:
        lines.append(f"| {name} | {x['n']} | {x['p_mrr']:.4f} | {x['rule_mrr']:.4f} | {x['delta']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] | "
                     f"{x['swapped']} | {x['gained']} / {x['lost']} |")
    mean = doc["expected_board"]["mean"]
    tl = doc["test_like"]["board"]
    lines += ["", "Expected board delta (regrouped term the mean of the two tables): " +
              ", ".join(f"p2B {k}: {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in mean.items() if v),
              f"Test-like board delta ({tl['definition']}): {tl['delta']:+.4f} [{tl['ci95'][0]:+.4f}, {tl['ci95'][1]:+.4f}]", "",
              "Condition counts: " + "; ".join(f"{g}: {c}" for g, c in doc["condition_counts"].items())]
    (OUT / "swap.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
