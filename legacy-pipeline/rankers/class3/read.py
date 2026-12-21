"""New recomputations use normalized-ratios/v2 with explicit actual weights; historical v1 outputs stay unchanged.

The historical class-3 channel read on tier 1's dev set (results/rankers/class3/README.md, "The readings"; the rule committed
first, "Pre-registered rules"): the registered recipe's served lists (poolstruct, merge_rerank_combined3_regroup_top300_
poolstruct, its end-to-end run's submissions @poolAB_pp, build/benchmark/submissions/) with the channel's candidates put
in by the one list function the served path uses (predict.merge.channel_list), each scored by the competition's scorer.

  class 3      the class-3 condition's lists, the class-3 mask's candidates, the tier's molecules and aliases forbidden
  class 1      the class-1 condition's lists, the class-1 mask's candidates, every pool row dropped
  class 2      the class-2 condition's lists, the class-3 mask's candidates (the same library rows hidden), every pool row
               dropped
  regrouped    the would-be-B molecules with the answer moved to tier B: poolstruct's export read on the regrouped tables
               (kept and resampled, scope 300; rankers.stack.StackTier with benchmark.merge_rerank.order_key's one guess per
               metric key), the answer's position moved down by the channel's candidates chosen under class 2 (an answer
               is a pool row there, so a channel candidate is never it)
Each molecule's channel candidates are the final model's P (build/rankers/class3/models/channel_<label>.json,
predict.class3.channel.ChannelModel.proba), chosen by the rule (rankers.class3.common.chosen: the channel's select and
its library gate). Over the dev set (tier 1 without benchmark/frozen/final_slice_t1.txt, never read).

The readings, paired against poolstruct with 95 % bootstrap intervals (benchmark.merge_rerank.paired): class 3 over the
dev set and its would-be groups; class 1 over refs >= 1; class 2 over would-be A and would-be B; the regrouped
would-be B (kept, resampled, their mean). The extended expected board: 0.19 d(class 1) + 0.28 d(would-be A) + p2B
d(regrouped, the mean) + p3 d(class 3), at p2B 0, 0.1, 0.2, 0.3 and p3 0.1, 0.2, 0.3, 0.37, with a joint bootstrap
(rankers.realistic.joint_bootstrap, 1,000 resamples, seed 0). The adoption rule: the board at p3 0.3 and p2B 0.2 above
zero with its interval above zero, and class 1, would-be A, would-be B and both regrouped readings each >= -0.03.

  .venv/bin/python -I rankers/class3/read.py --label c3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.competition.mixtures import weights as mixture_weights  # noqa: E402

from rankers.class3.common import BUILD, RESULTS, candidates_of, chosen, hits, pool_keys, scored_lists, shifted, table  # noqa: E402

BASE_METHOD = "merge_rerank_combined3_regroup_top300_poolstruct"
BASE_LABEL = "combined3_regroup_top300_poolstruct"
BASE_SUFFIX = "@poolAB_pp"
P2B = (0.0, 0.1, 0.2, 0.3)
P3 = (0.1, 0.2, 0.3, 0.37)
P1, P2A = 0.19, 0.28
RULE_P3, RULE_P2B, FLOOR = 0.3, 0.2, -0.03


def base_csv(condition: str) -> Path:
    return ROOT / "build" / "benchmark" / "submissions" / f"{BASE_METHOD}{BASE_SUFFIX}_t1_{condition}.csv"


def read_lists(path: Path) -> dict:
    d = pd.read_csv(path, dtype={"molecule_id": str})
    return {m: s.split(";") for m, s in zip(d["molecule_id"], d["smiles"])}


def write_lists(lists: dict, path: Path) -> None:
    from predict.submission import write_submission
    path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(lists, path)


def rr_of(lists: dict, answers: pd.DataFrame, ids) -> np.ndarray:
    """Per molecule of `ids`, the reciprocal rank by the competition's scorer (benchmark.scorer.rank_submission)."""
    from benchmark.scorer import rank_submission
    sub = pd.DataFrame({"molecule_id": list(lists), "smiles": [";".join(v) for v in lists.values()]})
    per = rank_submission(sub, answers, processes=4).set_index("molecule_id")
    return per["rr"].reindex(list(ids)).fillna(0.0).to_numpy(np.float64)


def regrouped_positions(variant: str | None) -> dict:
    """{molecule_id: the answer's position in poolstruct's order of the regrouped table (0: beyond 25)}."""
    import benchmark.merge_rerank as MR
    from rankers.scope import model_of, use_metric_keys
    from rankers.stack import VARIANT, StackTier
    use_metric_keys()
    m, scorers = model_of(BASE_LABEL)
    t = StackTier(1, True, scorers, variant=variant, top=300)
    rr = MR.rr_by_condition(t, MR.order_key(t, m.raw(t.matrix(m.features)).astype(np.float64), VARIANT))["class2"]
    return {str(i): (int(round(1 / r)) if r > 0 else 0) for i, r in zip(t.ids, rr)}


def paired(a, b, ids) -> dict:
    import benchmark.merge_rerank as MR
    return MR.paired(a, b, np.asarray(ids))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", required=True)
    args = ap.parse_args()
    import benchmark.scorer as BS
    import rankers.realistic as RL
    from benchmark.conditions import hidden_candidate_keys
    from predict.class3.channel import ChannelModel
    from predict.merge import channel_list, load_params
    from rankers.common import answers as tier_answers, git_commit, log
    t0 = time.time()
    BS.KEY_CACHE = BUILD / "key_cache.parquet"  # this branch's own copy of the scorer's key cache (the shared one is read only)
    if not BS.KEY_CACHE.exists():
        import shutil
        shutil.copy(ROOT / "build" / "benchmark" / "key_cache.parquet", BS.KEY_CACHE)
    rule = json.loads((RESULTS / f"rule_{args.label}.json").read_text())["chosen"]["rule"]
    model_path = BUILD / "models" / f"channel_{args.label}.json"
    model = ChannelModel.read(model_path)
    cutoff = float(load_params()["cutoff"])
    a = tier_answers(1)
    ans_df = pd.read_parquet(ROOT / "build" / "benchmark" / "tier1_answers.parquet")
    ans_df["molecule_id"] = ans_df["molecule_id"].astype(str)
    ids = np.array(sorted(ans_df["molecule_id"]))
    dev = RL.dev_mask(ids)
    groups = RL.group_masks(ids)
    pool = pool_keys(1)
    scored, picked = {}, {}
    for mask in ("class3", "class1"):
        t = table(1, mask)
        cands = candidates_of(t)
        X = t[list(__import__("predict.class3.channel", fromlist=["FEATURES"]).FEATURES)].to_numpy(np.float64)
        p = model.proba(X, cands)
        scored[mask] = (t.assign(p=p), scored_lists(t, p))
    forb3 = frozenset(hidden_candidate_keys(1, "class3"))
    picked["class3"] = chosen(scored["class3"][1], rule, pool, forb3, hits(1, "class3"), cutoff)
    picked["class2"] = chosen(scored["class3"][1], rule, pool, frozenset(), hits(1, "class2"), cutoff)
    picked["class1"] = chosen(scored["class1"][1], rule, pool, frozenset(), hits(1, "class1"), cutoff)
    rr, lists = {}, {}
    for cond in ("class3", "class1", "class2"):
        base = read_lists(base_csv(cond))
        new = {m: channel_list(v, [c.smiles for c in picked[cond].get(m, [])], rule["slots"], lambda s: s, 25) for m, v in base.items()}
        write_lists(new, BUILD / "submissions" / f"class3_{args.label}_t1_{cond}.csv")
        rr[cond] = {"base": rr_of(base, ans_df, ids), "with": rr_of(new, ans_df, ids)}
        lists[cond] = new
        log(f"{cond}: base {rr[cond]['base'][dev].mean():.4f}, with the channel {rr[cond]['with'][dev].mean():.4f} over the dev set")
    reg = {}
    for v in (None, "resample"):
        pos = regrouped_positions(v)
        ridx = np.array(sorted(pos))
        n2 = {m: len(picked["class2"].get(m, [])) for m in ridx}
        before = np.array([1 / pos[m] if pos[m] else 0.0 for m in ridx])
        after = np.array([(1 / q if (q := shifted(pos[m], n2[m], rule["slots"])) else 0.0) for m in ridx])
        reg["kept" if v is None else "resampled"] = (ridx, before, after)
    # the readings over the dev set
    sets = {"class 3, dev": ("class3", dev), "class 3, would-be 3": ("class3", dev & groups["would-be 3"]),
            "class 3, would-be A": ("class3", dev & groups["would-be A"]), "class 3, would-be B": ("class3", dev & groups["would-be B"]),
            "class 1, refs >= 1": ("class1", dev & groups["refs >= 1"]), "class 2, would-be A": ("class2", dev & groups["would-be A"]),
            "class 2, would-be B": ("class2", dev & groups["would-be B"])}
    doc = {"label": args.label, "git_commit": git_commit(), "rule": rule, "model": str(model_path.relative_to(ROOT)),
           "base": f"{BASE_METHOD}{BASE_SUFFIX} (build/benchmark/submissions/)", "set": RL.DEV_NOTE, "final_slice": RL.final_slice_info(),
           "readings": {}}
    comp = {}
    for name, (cond, k) in sets.items():
        b, w = rr[cond]["base"][k], rr[cond]["with"][k]
        doc["readings"][name] = {"n": int(k.sum()), "base": round(float(b.mean()), 4), "with": round(float(w.mean()), 4), "paired": paired(w, b, ids[k]),
                                 "inserted_share": round(float(np.mean([bool(picked[cond].get(m)) for m in ids[k]])), 4)}
        comp[name] = (ids[k], w - b)
    for name, (ridx, before, after) in reg.items():
        k = RL.dev_mask(ridx)
        doc["readings"][f"regrouped would-be B, {name}"] = {"n": int(k.sum()), "base": round(float(before[k].mean()), 4), "with": round(float(after[k].mean()), 4),
                                                           "paired": paired(after[k], before[k], ridx[k])}
        comp[f"regrouped {name}"] = (ridx[k], (after - before)[k])
    rk, rs = comp["regrouped kept"], comp["regrouped resampled"]
    assert list(rk[0]) == list(rs[0])
    comp["regrouped mean"] = (rk[0], 0.5 * (rk[1] + rs[1]))
    names = ["class 1, refs >= 1", "class 2, would-be A", "regrouped mean", "class 3, dev"]
    boot = RL.joint_bootstrap([comp[n] for n in names])
    point = [float(np.mean(comp[n][1])) for n in names]
    board = {}
    for p3 in P3:
        for p2b in P2B:
            ratios = dict(zip(names, [P1, P2A, p2b, p3]))
            normalized = mixture_weights(ratios, normalize=True)
            w = np.array(list(normalized.values()))
            vals = boot @ w
            board[f"p3_ratio={p3:g}, p2B_ratio={p2b:g}"] = {"input_ratios": ratios, "normalized_weights": normalized, "board": round(float(np.dot(w, point)), 4), "ci95": [round(float(x), 4) for x in np.nanpercentile(vals, [2.5, 97.5])]}
    doc["projection_version"] = "normalized-ratios/v2; assumptions, not measured board; historical v1 unchanged"
    doc["expected_board"] = board
    doc["expected_board_terms"] = {"input_ratios_before_normalization": {"class 1, refs >= 1": P1, "class 2, would-be A": P2A, "regrouped mean": "p2B_ratio", "class 3, dev": "p3_ratio"},
                                   "bootstrap": "rankers.realistic.joint_bootstrap, 1,000 resamples, seed 0"}
    # the would-be-3 group as the class-3 term instead (information)
    names3 = ["class 1, refs >= 1", "class 2, would-be A", "regrouped mean", "class 3, would-be 3"]
    boot3 = RL.joint_bootstrap([comp[n] for n in names3])
    point3 = [float(np.mean(comp[n][1])) for n in names3]
    ratios3 = dict(zip(names3, [P1, P2A, RULE_P2B, RULE_P3]))
    normalized3 = mixture_weights(ratios3, normalize=True)
    w = np.array(list(normalized3.values()))
    doc["expected_board_would_be_3_term"] = {"p3_ratio=0.3, p2B_ratio=0.2": {"input_ratios": ratios3, "normalized_weights": normalized3, "board": round(float(np.dot(w, point3)), 4),
                                                                 "ci95": [round(float(x), 4) for x in np.nanpercentile(boot3 @ w, [2.5, 97.5])]}}
    key = f"p3_ratio={RULE_P3:g}, p2B_ratio={RULE_P2B:g}"
    floors = {n: doc["readings"][n]["paired"]["difference"] for n in ("class 1, refs >= 1", "class 2, would-be A", "class 2, would-be B",
                                                                       "regrouped would-be B, kept", "regrouped would-be B, resampled")}
    doc["verdict"] = {"board": board[key], "floors": floors, "adopted": bool(board[key]["ci95"][0] > 0 and board[key]["board"] > 0 and min(floors.values()) >= FLOOR)}
    # the generator's yield and the answer's rank after scoring, per group (class-3 mask, dev set)
    t3 = scored["class3"][0]
    y = {}
    for gname in ("would-be 3", "would-be A", "would-be B"):
        gids = set(ids[dev & groups[gname]])
        sub = t3[t3["molecule_id"].isin(gids)].sort_values(["molecule_id", "p", "smiles"], ascending=[True, False, True], kind="stable")
        sub = sub.assign(r=sub.groupby("molecule_id").cumcount() + 1)
        first = sub[sub["is_answer"]].groupby("molecule_id")["r"].min()
        ch = picked["class3"]
        akey = dict(zip(ans_df["molecule_id"], ans_df["molecule_key"]))
        at_slot = [next((s for s, c in zip(rule["slots"], ch.get(m, [])) if c.key == akey[m]), 0) for m in gids]
        y[gname] = {"molecules": len(gids), "with_candidates": int(sub["molecule_id"].nunique()), "answer_generated": int(len(first)),
                    "answer_generated_share": round(len(first) / max(len(gids), 1), 4), "candidates_median": float(sub.groupby("molecule_id").size().median()) if len(sub) else 0.0,
                    "answer_rank_by_p": {"1": int((first <= 1).sum()), "2-3": int(((first > 1) & (first <= 3)).sum()), "4-10": int(((first > 3) & (first <= 10)).sum()),
                                         ">10": int((first > 10).sum()), "median": float(first.median()) if len(first) else None},
                    "inserted": int(sum(bool(ch.get(m)) for m in gids)), "answer_inserted": int(sum(s > 0 for s in at_slot)),
                    "answer_at_slot": {str(s): int(sum(x == s for x in at_slot)) for s in rule["slots"]}}
    doc["yield"] = y
    doc["seconds"] = round(time.time() - t0, 1)
    out = RESULTS / f"read_{args.label}_normalized_v2.json"
    if out.exists():
        raise ValueError(f"completed evidence already exists: {out}")
    out.write_text(json.dumps(doc, indent=1) + "\n")
    log(f"wrote {out}: verdict {json.dumps(doc['verdict'])}")


if __name__ == "__main__":
    main()
