"""The tier-1 read of tier C (results/rankers/tierc/README.md, "The rule", committed before it): P's export read on P's
tables and on P + C's (the tag tierc), over the dev set, paired.

  class 3     P + C's class-3 condition (tier C's twins of the hidden answers kept, the tier's molecules and aliases
              forbidden) against P's, which proposes no answer (checked on P's served class-3 lists)
  class 1     over refs >= 1
  class 2     over would-be A and over would-be B
  regrouped   the would-be-B molecules with the answer moved to tier B, counts kept and counts resampled

Every order is benchmark.merge_rerank.order_key's (one guess per metric key; the tag's metric-key file, which layers the
scope's). The extended board (0.19 d1 + 0.28 dA + p2B d(regrouped mean) + p3 d3) with a joint bootstrap, and the same
with the would-be-3 group as the class-3 term; the bar's floors; the no-drift check (molecules whose main window holds
no tier-C row read the same lists on both tables); the class-3 detail (the answers' tier-C twins in the lists). Writes
results/rankers/tierc/read.json and read.md.

  .venv/bin/python -I rankers/tierc/read.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
from rankers.tierc import BASE, BASE_LABEL, BUILD, RESULTS, ROOT, TAG, TOP  # noqa: E402

P2B = (0.0, 0.1, 0.2, 0.3)
P3 = (0.1, 0.2, 0.3, 0.37)
P1, P2A = 0.19, 0.28
BAR_P3, BAR_P2B = 0.3, 0.2
FLOOR, CASMI_FLOOR = -0.03, -0.01
BASE_CLASS3 = ROOT / "build" / "benchmark" / "submissions" / f"{BASE}@poolAB_pp_t1_class3.csv"


def r4(x) -> float:
    return round(float(x), 4)


def ranked_lists(t, key: np.ndarray, top: int = 25) -> dict:
    """{(condition, molecule_id): the first `top` keys of the re-ordered list} (benchmark.merge_rerank.new_ranks)."""
    r = MR.new_ranks(t.group, t.position, key)
    ok = (r <= top) & np.isfinite(key)
    d = pd.DataFrame({"c": t.cond[ok], "m": t.ids[t.mol[ok]], "r": r[ok], "k": t.keys[ok]}).sort_values(["c", "m", "r"])
    return {(c, m): list(g["k"]) for (c, m), g in d.groupby(["c", "m"], sort=False)}


def read_side(model, scorers, retier: bool, variant: str | None, tag: str | None, dev: set) -> tuple:
    """P's export on one table: (the table restricted to the dev set, its order key, {condition: rr})."""
    from rankers.stack import VARIANT, StackTier, restrict
    t = StackTier(1, retier, scorers, variant=variant, top=TOP, tag=tag)
    t = restrict(t, dev & set(t.ids))
    if getattr(t, "metric_key", None) is None:
        raise SystemExit(f"{retier=} {variant=} {tag=}: a candidate without a metric key; run rankers/scope.py metric-keys --top 300 --tag tierc")
    key = MR.order_key(t, model.raw(t.matrix(model.features)).astype(np.float64), VARIANT)
    return t, key, MR.rr_by_condition(t, key)


def served_rr(path: Path, ids) -> np.ndarray:
    """Per molecule of `ids` the reciprocal rank of a served submission by the competition's scorer."""
    from benchmark.scorer import rank_submission
    ans = pd.read_parquet(ROOT / "build" / "benchmark" / "tier1_answers.parquet")
    ans["molecule_id"] = ans["molecule_id"].astype(str)
    sub = pd.read_csv(path, dtype={"molecule_id": str})
    per = rank_submission(sub, ans, processes=4).set_index("molecule_id")
    return per["rr"].reindex(list(ids)).fillna(0.0).to_numpy(np.float64)


def main() -> None:
    import hashlib
    import rankers.realistic as RL
    from rankers import scope as SC
    from rankers.common import git_commit, log
    t0 = time.time()
    MR.CONDITIONS = MR.CONDITIONS + ("class3",)  # tier C's plain table holds class 3 (this process only; the shared readers' tuple is unchanged)
    SC.use_tag(TAG)
    SC.use_metric_keys()  # the tag's metric-key file layers the scope's: P's tables' keys and P + C's
    model, scorers = SC.model_of(BASE_LABEL)
    ans = pd.read_parquet(ROOT / "build" / "benchmark" / "tier1_answers.parquet", columns=["molecule_id"])
    all_ids = np.array(sorted(ans["molecule_id"].astype(str)))
    dev = set(all_ids[RL.dev_mask(all_ids)])
    sides = {}
    for name, retier, variant in (("plain", False, None), ("kept", True, None), ("resampled", True, "resample")):
        for who, tag in (("P", None), ("P+C", TAG)):
            sides[(name, who)] = read_side(model, scorers, retier, variant, tag, dev)
            log(f"{name} {who}: {len(sides[(name, who)][0].ids)} molecules, conditions {sorted(sides[(name, who)][2])}")
    tp, kp, rp = sides[("plain", "P")]
    tc, kc, rc = sides[("plain", "P+C")]
    if list(tp.ids) != list(tc.ids) or len(tc.ids) != len(dev):
        raise SystemExit("the plain tables hold different molecules")
    ids = tc.ids
    groups = RL.group_masks(ids)
    # class 3: P proposes no answer (its served class-3 lists, checked), P + C from its table
    base3 = served_rr(BASE_CLASS3, ids)
    if base3.any():
        raise SystemExit(f"P's served class-3 lists hold an answer for {int((base3 > 0).sum())} dev molecules")
    rp["class3"] = base3
    sets = {"class 3, dev": ("class3", np.ones(len(ids), bool)), "class 3, would-be 3": ("class3", groups["would-be 3"]),
            "class 3, would-be A": ("class3", groups["would-be A"]), "class 3, would-be B": ("class3", groups["would-be B"]),
            "class 1, refs >= 1": ("class1", groups["refs >= 1"]), "class 2, would-be A": ("class2", groups["would-be A"]),
            "class 2, would-be B": ("class2", groups["would-be B"])}
    tc_rows = pd.read_parquet(BUILD / f"tier_c_rows_t1_top{TOP}_{TAG}.parquet")
    tc_rows["molecule_id"] = tc_rows["molecule_id"].astype(str)
    n_in = tc_rows.set_index(["condition", "molecule_id"])["tier_c_in_window"]
    doc = {"git_commit": git_commit(), "model": SC.model_record(BASE_LABEL), "scorers": scorers, "set": RL.DEV_NOTE, "final_slice": RL.final_slice_info(),
           "base": {"tables": f"rerank_t1{{,_retier,_retier_resample}}_top{TOP} and their score tables",
                    "class3": f"{BASE_CLASS3.relative_to(ROOT)} (md5 {hashlib.md5(BASE_CLASS3.read_bytes()).hexdigest()}): no answer for any dev molecule"},
           "with_tier_c": {"tables": f"rerank_t1{{,_retier,_retier_resample}}_top{TOP}_{TAG} and their score tables"}, "readings": {}}
    comp = {}
    for name, (cond, k) in sets.items():
        b, w = rp[cond][k], rc[cond][k]
        win = n_in.reindex(pd.MultiIndex.from_arrays([[cond] * int(k.sum()), ids[k]])).to_numpy()
        doc["readings"][name] = {"n": int(k.sum()), "P": r4(b.mean()), "P+C": r4(w.mean()), "paired": MR.paired(w, b, ids[k]),
                                 "molecules_with_tier_c_in_window": int((win > 0).sum()), "tier_c_rows_in_window_median": float(np.median(win)),
                                 "tier_c_rows_in_window_p90": float(np.percentile(win, 90)), "molecules_changed": int((w != b).sum()),
                                 "gained": int((w > b).sum()), "lost": int((w < b).sum())}
        comp[name] = (ids[k], w - b)
    for name in ("kept", "resampled"):
        tb, _, rb = sides[(name, "P")]
        tw, _, rw = sides[(name, "P+C")]
        common = sorted(set(tb.ids) & set(tw.ids))
        if len(common) != len(tb.ids) or len(common) != len(tw.ids):
            raise SystemExit(f"the regrouped tables ({name}) hold different molecules")
        b, w = rb["class2"], rw["class2"]
        doc["readings"][f"regrouped would-be B, {name}"] = {"n": len(common), "P": r4(b.mean()), "P+C": r4(w.mean()), "paired": MR.paired(w, b, tb.ids),
                                                           "molecules_changed": int((w != b).sum()), "gained": int((w > b).sum()), "lost": int((w < b).sum())}
        comp[f"regrouped {name}"] = (tb.ids, w - b)
    rk, rs = comp["regrouped kept"], comp["regrouped resampled"]
    assert list(rk[0]) == list(rs[0])
    comp["regrouped mean"] = (rk[0], 0.5 * (rk[1] + rs[1]))
    board = {}
    for label, c3 in (("expected_board", "class 3, dev"), ("expected_board_would_be_3_term", "class 3, would-be 3")):
        names = ["class 1, refs >= 1", "class 2, would-be A", "regrouped mean", c3]
        boot = RL.joint_bootstrap([comp[n] for n in names])
        point = [float(np.mean(comp[n][1])) for n in names]
        grid = {}
        for p3 in P3:
            for p2b in P2B:
                w = np.array([P1, P2A, p2b, p3])
                grid[f"p3={p3:g}, p2B={p2b:g}"] = {"board": r4(np.dot(w, point)), "ci95": [r4(x) for x in np.nanpercentile(boot @ w, [2.5, 97.5])]}
        board[label] = grid
    doc.update(board)
    doc["expected_board_terms"] = {"weights": {"class 1, refs >= 1": P1, "class 2, would-be A": P2A, "regrouped mean": "p2B", "class 3": "p3"},
                                   "class 3 term": {"expected_board": "class 3 over the dev set", "expected_board_would_be_3_term": "class 3 over the would-be 3 only"},
                                   "bootstrap": "rankers.realistic.joint_bootstrap, 1,000 resamples, seed 0"}
    floors = {n: doc["readings"][n]["paired"]["difference"] for n in ("class 1, refs >= 1", "class 2, would-be A", "regrouped would-be B, kept",
                                                                       "regrouped would-be B, resampled")}
    doc["bar"] = {"floors": floors, "floor": FLOOR, "breached": sorted(n for n, v in floors.items() if v < FLOOR),
                  "casmi": f"read separately (rankers/tierc/casmi_read.py), floor {CASMI_FLOOR}"}
    # the no-drift check: a molecule whose main window holds no tier-C row reads the same lists on both tables
    lp, lc = ranked_lists(tp, kp), ranked_lists(tc, kc)
    drift = {}
    for cond in ("class1", "class2"):
        none = [m for m in ids if n_in.get((cond, m), 0) == 0]
        diff = [m for m in none if lp.get((cond, m)) != lc.get((cond, m))]
        drift[cond] = {"molecules_without_tier_c": len(none), "lists_differing": len(diff), "examples": diff[:5]}
    for name in ("kept", "resampled"):
        tb, kb_, _ = sides[(name, "P")]
        tw, kw_, _ = sides[(name, "P+C")]
        f = BUILD / f"tier_c_rows_t1_retier{'_resample' if name == 'resampled' else ''}_top{TOP}_{TAG}.parquet"
        r = pd.read_parquet(f).astype({"molecule_id": str}).set_index("molecule_id")["tier_c_in_window"]
        lb, lw = ranked_lists(tb, kb_), ranked_lists(tw, kw_)
        none = [m for m in tb.ids if r.get(m, 0) == 0]
        diff = [m for m in none if lb.get(("class2", m)) != lw.get(("class2", m))]
        drift[f"regrouped {name}"] = {"molecules_without_tier_c": len(none), "lists_differing": len(diff), "examples": diff[:5]}
    doc["no_drift_check"] = drift | {"pass": all(v["lists_differing"] == 0 for v in drift.values())}
    # class 3 in detail: where the answers' tier-C twins sit (P + C's table and order)
    is_c = np.array([str(k).startswith("tc:") for k in tc.keys])
    r = MR.new_ranks(tc.group, tc.position, kc)
    m3 = tc.cond == "class3"
    detail = {}
    for gname in ("would-be 3", "would-be A", "would-be B"):
        g = set(ids[groups[gname]])
        sel = m3 & tc.y & np.isin(tc.ids[tc.mol], list(g))
        ans_c = sel & is_c
        best = pd.Series(r[ans_c], index=tc.ids[tc.mol[ans_c]]).groupby(level=0).min() if ans_c.any() else pd.Series(dtype=float)
        s4 = pd.Series(tc.position[ans_c], index=tc.ids[tc.mol[ans_c]]).groupby(level=0).min() if ans_c.any() else pd.Series(dtype=float)
        detail[gname] = {"molecules": len(g), "answer_in_table_as_tier_c": int(len(best)), "answer_in_table_otherwise": int(len(set(tc.ids[tc.mol[sel & ~is_c]]))),
                         "s4_position_median": float(s4.median()) if len(s4) else None, "within_25_after_rerank": int((best <= 25).sum()),
                         "first_after_rerank": int((best == 1).sum()), "rank_median_after_rerank": float(best.median()) if len(best) else None}
    doc["class3_detail"] = detail
    doc["seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "read.json").write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    (RESULTS / "read.md").write_text(markdown(doc) + "\n")
    print(markdown(doc))


def markdown(doc: dict) -> str:
    L = ["# P + C against P on the dev set (`rankers/tierc/read.py`; the rule in `README.md`)", "",
         f"Code {doc['git_commit']}; P's export {doc['model']['model']} (md5 {doc['model']['md5']}); {doc['set']}.", "",
         "| reading | n | P | P + C | difference [95 %] | molecules with tier C in the window | changed (gained / lost) |", "|---|---|---|---|---|---|---|"]
    for name, v in doc["readings"].items():
        p = v["paired"]
        L.append(f"| {name} | {v['n']:,} | {v['P']:.4f} | {v['P+C']:.4f} | {p['difference']:+.4f} [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] | "
                 f"{v.get('molecules_with_tier_c_in_window', '')} | {v['molecules_changed']} ({v['gained']} / {v['lost']}) |")
    for label, title in (("expected_board", "class 3 over the dev set"), ("expected_board_would_be_3_term", "class 3 over the would-be 3 only")):
        L += ["", f"The extended board, {title}: 0.19 d(class 1) + 0.28 d(would-be A) + p2B d(regrouped mean) + p3 d(class 3), joint bootstrap.", "",
              "| p3 \\ p2B | " + " | ".join(f"{x:g}" for x in P2B) + " |", "|---|" + "---|" * len(P2B)]
        for p3 in P3:
            cells = [doc[label][f"p3={p3:g}, p2B={p2b:g}"] for p2b in P2B]
            L.append(f"| {p3:g} | " + " | ".join(f"{c['board']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]" for c in cells) + " |")
    b = doc["bar"]
    L += ["", f"The bar (each >= {b['floor']}): " + "; ".join(f"{n} {v:+.4f}" for n, v in b["floors"].items()) +
          (f". **Breached: {', '.join(b['breached'])}.**" if b["breached"] else ". No breach.") + f" CASMI: {b['casmi']}.", "",
          "No-drift check (molecules whose main window holds no tier-C row: the same first 25 on both tables): " +
          "; ".join(f"{k} {v['lists_differing']} of {v['molecules_without_tier_c']} differ" for k, v in doc["no_drift_check"].items() if k != "pass") +
          f"; pass {doc['no_drift_check']['pass']}.", "", "Class 3 in detail (P + C's class-3 table):", "",
          "| group | molecules | answer in the table as a tier-C row | otherwise | its median S4 position | within 25 after the trees | first |", "|---|---|---|---|---|---|---|"]
    for g, v in doc["class3_detail"].items():
        L.append(f"| {g} | {v['molecules']} | {v['answer_in_table_as_tier_c']} | {v['answer_in_table_otherwise']} | {v['s4_position_median']} | "
                 f"{v['within_25_after_rerank']} | {v['first_after_rerank']} |")
    return "\n".join(L)


if __name__ == "__main__":
    main()
