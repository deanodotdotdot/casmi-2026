"""Phase 1 of results/rankers/formula/README.md: recall on whole-list positions under the formula order, cheap.

The positions tables (benchmark/rerank_features.py --top 0 --positions-only --formula-weight 0 --tag formula, and
rankers/casmidiag/tables.py positions --formula-weight 0) hold S4's whole class-2 list of each molecule with every main
window row's order score, the library hit's mean cosine and the row's formula evidence, computed by the serving code
(predict/merge.py step 6c at weight 0, which leaves S4's order unchanged). A formula order of weight w re-sorts only
the main window's block of the list (merge_list: the promoted hits first, then the window without them, then the other
hits, then the fill), by S4's order score + w * z (predict.formula.order_term over the window's rows or its formulas),
ties by key as predict.merge.best_first; every other row keeps its position. `reorder` does that for a whole table at
once and `tests/test_formula.py` checks it against the side's own order.

  .venv/bin/python -I rankers/formula/phase1.py choose      # the rule's choice on tier 2 only (choice.json)
  .venv/bin/python -I rankers/formula/phase1.py read        # dev and CASMI at w 0 and the chosen order, the whole grid (phase1.json)

`choose` reads only the tier-2 tables; `read` the dev tables (tier 1 without the final slice) and CASMI's new molecules,
and appends its line to results/benchmark/casmi2022/reads.log. `anatomy` writes the tier-2 tables' formula-oracle
ceiling (oracle_positions) to anatomy_t2.json (information; the rule does not read it).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rankers.common import ROOT, git_commit, log  # noqa: E402

BUILD = ROOT / "build" / "rankers" / "formula"
MEASURE = BUILD / "measure"
RESULTS = ROOT / "results" / "rankers" / "formula"
NS = (25, 100, 300, 500)
SCORES = ("llr", "explained", "precision")
BYS = ("rows", "formulas")
WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
COLUMNS = ["molecule_id", "candidate_key", "position", "source", "order_score", "hit_mean", "formula_explained", "formula_precision",
           "formula_llr", "formula_id", "is_answer", "tier_b"]
TABLES = {  # name -> (path, what it is)
    "t2_plain": (MEASURE / "rerank_t2_topall_formula.parquet", "tier 2, the GLACIER-clean molecules, class 2 (the plain training lists)"),
    "t2_regrouped": (MEASURE / "rerank_t2_retier_resample_topall_formula.parquet", "tier 2, the GLACIER-clean molecules, regrouped (resample; S1's training lists)"),
    "t1_plain": (MEASURE / "rerank_t1_topall_formula.parquet", "tier 1, the dev would-be-A and -B molecules, class 2"),
    "t1_regrouped_kept": (MEASURE / "rerank_t1_retier_topall_formula.parquet", "tier 1, the dev regrouped would-be B, counts kept"),
    "t1_regrouped_resampled": (MEASURE / "rerank_t1_retier_resample_topall_formula.parquet", "tier 1, the dev regrouped would-be B, counts resampled"),
    "casmi": (MEASURE / "casmi" / "rerank_casmi_topall.parquet", "CASMI 2022's new molecules, class 2"),
}


def load(name: str, path: Path | None = None) -> pd.DataFrame:
    p = Path(path) if path is not None else TABLES[name][0]
    d = pd.read_parquet(p, columns=COLUMNS)
    d["molecule_id"] = d["molecule_id"].astype(str)
    return d


def promoted(d: pd.DataFrame, cutoff: float) -> np.ndarray:
    return (d["hit_mean"].to_numpy() >= cutoff)


def z_terms(d: pd.DataFrame, score: str, by: str) -> np.ndarray:
    """Per row the formula order's z (predict.formula.order_term) over its molecule's main window rows; 0 elsewhere."""
    from predict.formula import order_term
    out = np.zeros(len(d))
    win = (d["source"] == "window").to_numpy()
    v = d[f"formula_{score}"].to_numpy(np.float64)
    fid = d["formula_id"].to_numpy(np.float64)
    mids = d["molecule_id"].to_numpy()
    idx = np.flatnonzero(win)
    o = idx[np.argsort(mids[idx], kind="stable")]
    bounds = np.flatnonzero(np.r_[True, mids[o][1:] != mids[o][:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        r = o[a:b]
        out[r] = order_term(v[r], np.where(np.isnan(fid[r]), -1, fid[r]).astype(np.int64), by)
    return out


def reorder(d: pd.DataFrame, w: float, z: np.ndarray, cutoff: float) -> np.ndarray:
    """New positions of every row: the main window rows that are not promoted hits re-sorted by order_score + w * z
    (descending, ties by key) inside the block of positions they held; every other row keeps its position."""
    pos = d["position"].to_numpy().astype(np.int64).copy()
    block = ((d["source"] == "window").to_numpy() & ~promoted(d, cutoff))
    if w == 0.0 or not block.any():
        new_score = d["order_score"].to_numpy(np.float64)
    else:
        new_score = d["order_score"].to_numpy(np.float64) + w * z
    idx = np.flatnonzero(block)
    mids = d["molecule_id"].to_numpy()[idx]
    keys = d["candidate_key"].to_numpy().astype(str)[idx]
    o = np.lexsort((keys, -new_score[idx], mids))  # by molecule, then the order, ties by key
    io = idx[o]
    m_sorted = mids[o]
    start = np.r_[True, m_sorted[1:] != m_sorted[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(io)), 0))
    rank = np.arange(len(io)) - first  # 0-based rank within the molecule's block
    # the block's first position per molecule: the smallest position its rows held
    blk = pd.DataFrame({"m": mids, "p": pos[idx]}).groupby("m")["p"].min()
    pos[io] = blk.reindex(m_sorted).to_numpy() + rank
    return pos


def first_positions(d: pd.DataFrame, pos: np.ndarray) -> pd.Series:
    a = d["is_answer"].to_numpy()
    return pd.Series(pos[a], index=d["molecule_id"].to_numpy()[a]).groupby(level=0).min()


def recall(first: pd.Series, ids, ns=NS) -> dict:
    ids = list(ids)
    f = first.reindex(ids)
    out = {"n": len(ids)}
    for n in ns:
        k = int((f <= n).sum())
        out[str(n)] = {"molecules": k, "share": round(k / len(ids), 4) if ids else None}
    out["in_list"] = int(f.notna().sum())
    out["first_position_median"] = float(f.median()) if f.notna().any() else None
    return out


def movement(before: pd.Series, after: pd.Series, ids) -> dict:
    """How the answers' first positions move (the molecules with the answer in the list)."""
    b, a = before.reindex(list(ids)), after.reindex(list(ids))
    ok = b.notna() & a.notna()
    b, a = b[ok], a[ok]
    d = a - b
    out = {"n": int(ok.sum()), "up": int((d < 0).sum()), "down": int((d > 0).sum()), "same": int((d == 0).sum()),
           "median_change": float(d.median()) if len(d) else None, "mean_change": round(float(d.mean()), 2) if len(d) else None,
           "largest_drop": int(d.max()) if len(d) else None}
    for n in (1, 25, 100, 300):
        out[f"left_first_{n}"] = int(((b <= n) & (a > n)).sum())
        out[f"entered_first_{n}"] = int(((b > n) & (a <= n)).sum())
    return out


def oracle_positions(d: pd.DataFrame, cutoff: float) -> pd.Series:
    """The ceiling of any formula-level order: per molecule the answer's first position if every main-window row of
    another formula than the answer row's were moved below it (the promoted hits and the rows of its own formula keep
    their order above it); an answer outside the window block keeps its position."""
    pos = d["position"].to_numpy()
    block = ((d["source"] == "window").to_numpy() & ~promoted(d, cutoff))
    fid = d["formula_id"].to_numpy(np.float64)
    mids = d["molecule_id"].to_numpy()
    out = {}
    a_idx = np.flatnonzero(d["is_answer"].to_numpy())
    if len(a_idx) == 0:
        return pd.Series(dtype=float)
    by_mol = pd.Series(np.arange(len(d))).groupby(mids)
    groups = by_mol.indices
    for i in a_idx:
        m = mids[i]
        if not block[i]:
            best = pos[i]
        else:
            r = groups[m]
            blk = r[block[r]]
            start = pos[blk].min()
            same = blk[(fid[blk] == fid[i]) & (pos[blk] < pos[i])] if not np.isnan(fid[i]) else blk[pos[blk] < pos[i]]
            best = start + len(same)
        out[m] = min(out.get(m, np.inf), best)
    return pd.Series(out)


def anatomy(d: pd.DataFrame, ids, cutoff: float, n: int = 300) -> dict:
    """Why a formula order can or cannot lift the answers below `n`: for the molecules of `ids` whose answer is in the
    list below n under S4, the share of the rows above it that hold the answer's own formula, and the recall at n of
    the formula oracle (oracle_positions) against S4's."""
    base = first_positions(d, d["position"].to_numpy())
    orc = oracle_positions(d, cutoff)
    ids = list(ids)
    below = [m for m in ids if m in base.index and base[m] > n]
    fid = d["formula_id"].to_numpy(np.float64)
    pos = d["position"].to_numpy()
    mids = d["molecule_id"].to_numpy()
    idx = pd.Series(np.arange(len(d))).groupby(mids).indices
    a = d["is_answer"].to_numpy()
    shares = []
    for m in below:
        r = idx[m]
        ai = r[a[r]][np.argmin(pos[r[a[r]]])]
        above = r[(pos[r] < pos[ai]) & (d["source"].to_numpy()[r] == "window")]
        if len(above) and not np.isnan(fid[ai]):
            shares.append(float((fid[above] == fid[ai]).mean()))
    return {"n": n, "molecules": len(ids), "answers_below_n": len(below), "s4": recall(base, ids, (25, 100, n)), "oracle": recall(orc, ids, (25, 100, n)),
            "below_n_share_of_rows_above_with_the_answers_formula": {"median": float(np.median(shares)) if shares else None,
                                                                      "p25": float(np.percentile(shares, 25)) if shares else None,
                                                                      "p75": float(np.percentile(shares, 75)) if shares else None, "molecules": len(shares)}}


def unguarded_best(table: list) -> dict:
    """The rule's order of the candidates without the guard and without the gain condition (the read's order when the
    rule chose none)."""
    rows = sorted(table, key=lambda r: (-r["regrouped_300"], -r["regrouped_100"], r["weight"], SCORES.index(r["score"]), BYS.index(r["by"])))
    return rows[0]


def grid(d: pd.DataFrame, ids, cutoff: float, scores=SCORES, bys=BYS, weights=WEIGHTS, log=log) -> dict:
    """recall(...) for every (score, by, weight); the weight 0 check (positions reproduced exactly) recorded."""
    base = first_positions(d, d["position"].to_numpy())
    out = {"w0": recall(base, ids), "w0_reproduced": None, "orders": {}}
    pos0 = reorder(d, 0.0, np.zeros(len(d)), cutoff)
    out["w0_reproduced"] = bool((pos0 == d["position"].to_numpy()).all())
    for s in scores:
        for by in bys:
            t0 = time.time()
            z = z_terms(d, s, by)
            for w in weights:
                if w == 0.0:
                    continue
                f = first_positions(d, reorder(d, w, z, cutoff))
                out["orders"][f"{s}|{by}|{w:g}"] = recall(f, ids)
            log(f"  {s} by {by}: {len(weights) - 1} weights ({time.time() - t0:.1f} s)")
    return out


def tier2_ids() -> tuple[list, list]:
    from rankers.common import read_ids
    keep = set(read_ids(ROOT / "build" / "rankers" / "regroup" / "dev_glacier_clean.txt"))
    return keep, keep


def choose(cutoff: float) -> dict:
    """The rule (results/rankers/formula/README.md, "Phase 1: the rule"): on tier 2 only."""
    doc = {"git_commit": git_commit(), "tables": {}, "cutoff": cutoff}
    keep, _ = tier2_ids()
    res = {}
    for name in ("t2_regrouped", "t2_plain"):
        d = load(name)
        ids = sorted(set(d["molecule_id"]) & keep)
        log(f"{name}: {len(d):,} rows, {len(ids)} molecules")
        doc["tables"][name] = {"path": str(TABLES[name][0].relative_to(ROOT)), "rows": int(len(d)), "molecules": len(ids)}
        res[name] = grid(d, ids, cutoff)
        doc.setdefault("anatomy", {})[name] = anatomy(d, ids, cutoff)
    doc["grid"] = res
    doc["choice"] = apply_rule(res)
    return doc


def apply_rule(res: dict) -> dict:
    """Among the (score, by, weight > 0) orders whose tier-2 plain recall at 300 and at 25 lose at most 0.005 against
    weight 0: the highest tier-2 regrouped recall at 300; ties by the higher regrouped recall at 100, then the smaller
    weight, then the order of SCORES and BYS. None qualifies or none gains at 300: no order (weight 0)."""
    rb, rp = res["t2_regrouped"], res["t2_plain"]
    b300, p300, p25 = rb["w0"]["300"]["share"], rp["w0"]["300"]["share"], rp["w0"]["25"]["share"]
    rows = []
    for key, r in rb["orders"].items():
        s, by, w = key.split("|")
        p = rp["orders"][key]
        ok = p["300"]["share"] >= p300 - 0.005 and p["25"]["share"] >= p25 - 0.005
        rows.append({"order": key, "score": s, "by": by, "weight": float(w), "regrouped_300": r["300"]["share"], "regrouped_100": r["100"]["share"],
                     "plain_300": p["300"]["share"], "plain_25": p["25"]["share"], "guard": ok})
    cand = [r for r in rows if r["guard"]]
    cand.sort(key=lambda r: (-r["regrouped_300"], -r["regrouped_100"], r["weight"], SCORES.index(r["score"]), BYS.index(r["by"])))
    best = cand[0] if cand and cand[0]["regrouped_300"] > b300 else None
    return {"baseline": {"regrouped_300": b300, "plain_300": p300, "plain_25": p25}, "chosen": best,
            "candidates_passing_guard": len(cand), "candidates": len(rows), "table": rows}


def dev_sets() -> dict:
    """The dev molecules (tier 1 without the final slice): would-be A and B (rankers.common.answers(1))."""
    import rankers.realistic as RL
    from rankers.common import answers
    a = answers(1)
    ids = np.array(sorted(a.index))
    dev = set(ids[RL.dev_mask(ids)])
    return {"A": sorted(m for m in dev if a.loc[m, "would_be"] == "A"), "B": sorted(m for m in dev if a.loc[m, "would_be"] == "B"), "dev": dev}


def casmi_sets() -> dict:
    from rankers.casmidiag import ANSWERS, new_ids
    a = pd.read_parquet(ANSWERS, columns=["molecule_id", "would_be"]).assign(molecule_id=lambda x: x["molecule_id"].astype(str)).set_index("molecule_id")
    new = new_ids()
    return {"new": new, "A": [m for m in new if a.loc[m, "would_be"] == "A"], "B": [m for m in new if a.loc[m, "would_be"] == "B"]}


def read(cutoff: float, choice_path: Path, log_line: str | None) -> dict:
    """Dev and CASMI at weight 0 and at the chosen order (the whole grid beside it), with the would-be-A answers'
    movement; every set as the README names it."""
    cdoc = json.loads(Path(choice_path).read_text())["choice"]
    ch = cdoc["chosen"]
    doc = {"git_commit": git_commit(), "choice": ch, "cutoff": cutoff, "sets": {}}
    if ch is None:  # the rule: the read for the record with the unguarded tier-2 best; phase 2 does not run
        ch = unguarded_best(cdoc["table"])
        doc["read_order"] = {"order": ch, "why": "no order was chosen on tier 2; the unguarded tier-2 best, for the record (phase 2 does not run)"}
        log(f"no order was chosen on tier 2: reading the unguarded best {ch['order']}")
    else:
        doc["read_order"] = {"order": ch, "why": "the order chosen on tier 2"}
    dv, cs = dev_sets(), casmi_sets()
    plan = [("t1_plain", {"dev would-be A": dv["A"], "dev would-be B (plain rows)": dv["B"]}),
            ("t1_regrouped_kept", None), ("t1_regrouped_resampled", None),
            ("casmi", {"CASMI new, would-be A": cs["A"], "CASMI new, would-be B": cs["B"], "CASMI new": cs["new"]})]
    for name, sets in plan:
        d = load(name)
        if sets is None:  # the regrouped tables: the dev molecules with rows, as the scope's coverage
            ids = sorted(set(d["molecule_id"]) & dv["dev"])
            d = d[d["molecule_id"].isin(set(ids))]
            sets = {f"dev regrouped would-be B ({name.split('_')[-1]})": ids}
        else:
            d = d[d["molecule_id"].isin(set().union(*map(set, sets.values())))]
        log(f"{name}: {len(d):,} rows")
        base = first_positions(d, d["position"].to_numpy())
        rec = {"path": str(TABLES[name][0].relative_to(ROOT)), "rows": int(len(d)), "w0_reproduced": bool((reorder(d, 0.0, np.zeros(len(d)), cutoff) == d["position"].to_numpy()).all()),
               "sets": {}}
        zs = {}
        for set_name, ids in sets.items():
            r = {"w0": recall(base, ids), "orders": {}}
            for s in SCORES:
                for by in BYS:
                    if (s, by) not in zs:
                        zs[(s, by)] = z_terms(d, s, by)
                    for w in WEIGHTS[1:]:
                        f = first_positions(d, reorder(d, w, zs[(s, by)], cutoff))
                        r["orders"][f"{s}|{by}|{w:g}"] = recall(f, ids)
                        if ch is not None and ch["order"] == f"{s}|{by}|{w:g}":
                            r["chosen"] = recall(f, ids)
                            r["movement"] = movement(base, f, ids)
            r["anatomy"] = anatomy(d, ids, cutoff)
            rec["sets"][set_name] = r
        doc["sets"][name] = rec
    if log_line:
        from rankers.casmidiag import READS_LOG
        with open(READS_LOG, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\t{doc['git_commit']}\t{log_line}\tresults/rankers/formula/phase1.{{json,md}}\n")
    return doc


def markdown(doc: dict) -> str:
    """phase1.md: per set, S4 and the read order's recall, the formula oracle's ceiling, the grid's best at 300, and the
    would-be-A answers' movement."""
    o = doc["read_order"]["order"]["order"]
    lines = [f"# Phase 1's read ({doc['git_commit']})", "", f"Read order: `{o}` ({doc['read_order']['why']}).", "",
             "| set | n | S4: 25 / 100 / 300 / 500 | read order: 25 / 100 / 300 / 500 | change at 100 / 300 | formula oracle: 100 / 300 | grid's best at 300 (order) |",
             "|---|---|---|---|---|---|---|"]
    moves = []
    for name, rec in doc["sets"].items():
        for set_name, r in rec["sets"].items():
            k = lambda x, n: x[str(n)]["molecules"]  # noqa: E731
            w0, ch = r["w0"], r.get("chosen")
            best = max(r["orders"].items(), key=lambda kv: (kv[1]["300"]["molecules"], kv[1]["100"]["molecules"]))
            an = r["anatomy"]
            lines.append(f"| {set_name} | {w0['n']} | {' / '.join(str(k(w0, n)) for n in NS)} | {' / '.join(str(k(ch, n)) for n in NS) if ch else '-'} | "
                         f"{(k(ch, 100) - k(w0, 100)):+d} / {(k(ch, 300) - k(w0, 300)):+d} | {an['oracle']['100']['molecules']} / {an['oracle']['300']['molecules']} | "
                         f"{best[1]['300']['molecules']} (`{best[0]}`) |")
            if "movement" in r:
                moves.append((set_name, r["movement"], an))
    lines += ["", "Movement of the first answer position under the read order (molecules with the answer in the list):", "",
              "| set | n | up | down | median change | largest drop | left first 1 / 25 / 100 / 300 | entered first 1 / 25 / 100 / 300 | below 300 under S4: rows above of the answer's formula, median |",
              "|---|---|---|---|---|---|---|---|---|"]
    for set_name, m, an in moves:
        sh = an["below_n_share_of_rows_above_with_the_answers_formula"]
        lines.append(f"| {set_name} | {m['n']} | {m['up']} | {m['down']} | {m['median_change']} | {m['largest_drop']} | "
                     f"{m['left_first_1']} / {m['left_first_25']} / {m['left_first_100']} / {m['left_first_300']} | "
                     f"{m['entered_first_1']} / {m['entered_first_25']} / {m['entered_first_100']} / {m['entered_first_300']} | "
                     f"{'-' if sh['median'] is None else round(sh['median'], 3)} ({an['answers_below_n']} below 300) |")
    return "\n".join(lines) + "\n"


KAGGLE_FACTOR = 6  # Kaggle's 4 CPUs against this laptop, per candidate (results/rankers/scope/README.md, the projection)


def projection() -> dict:
    """The formula order's Kaggle seconds for the placeholder's 400 molecules: the kernel v14's tier-B rows
    (results/kaggle/v14/timing.json) times each phase-1 table's main-window rows per tier-B row, times its measured
    seconds per row (phase1_tables.json, formula_cost; one process, the windows stage being serial), times KAGGLE_FACTOR."""
    cost = json.loads((RESULTS / "phase1_tables.json").read_text())["formula_cost"]
    v14 = json.loads((ROOT / "results" / "kaggle" / "v14" / "timing.json").read_text())
    rows_b = int(v14["ranker_counts"]["tier_B_rows"]) if "ranker_counts" in v14 else None
    if rows_b is None:
        raise SystemExit("results/kaggle/v14/timing.json has no ranker_counts.tier_B_rows")
    out = {"kernel_v14_tier_B_rows": rows_b, "molecules": v14.get("n_molecules"), "kaggle_factor": KAGGLE_FACTOR, "by_table": {}}
    for name, c in cost.items():
        rows = rows_b * c["formula_rows"] / c["tier_B_rows"]
        lap = rows * c["us_per_row"] * 1e-6
        out["by_table"][name] = {"rows_per_tier_B_row": round(c["formula_rows"] / c["tier_B_rows"], 3), "us_per_row": c["us_per_row"],
                                 "window_rows": int(round(rows)), "laptop_s": round(lap, 1), "kaggle_s": round(lap * KAGGLE_FACTOR, 1),
                                 "kaggle_h": round(lap * KAGGLE_FACTOR / 3600, 3)}
    out["worst"] = max(out["by_table"].items(), key=lambda kv: kv[1]["kaggle_s"])[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("choose", "read", "anatomy", "markdown", "projection"))
    ap.add_argument("--log", default=None, help="read: the words of the CASMI reads.log line")
    a = ap.parse_args()
    from predict.merge import load_params
    cutoff = float(load_params()["cutoff"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.mode == "projection":  # the formula order's Kaggle cost over the whole windows (no run: arithmetic on records)
        (RESULTS / "projection.json").write_text(json.dumps(projection(), indent=1) + "\n")
        return
    if a.mode == "markdown":  # phase1.md from the written phase1.json (nothing read again)
        (RESULTS / "phase1.md").write_text(markdown(json.loads((RESULTS / "phase1.json").read_text())))
        return
    if a.mode == "anatomy":  # tier 2 only: the formula oracle's ceiling (information)
        keep, _ = tier2_ids()
        out = {"git_commit": git_commit(), "cutoff": cutoff}
        for name in ("t2_regrouped", "t2_plain"):
            d = load(name)
            out[name] = anatomy(d, sorted(set(d["molecule_id"]) & keep), cutoff)
        (RESULTS / "anatomy_t2.json").write_text(json.dumps(out, indent=1) + "\n")
        log(f"anatomy: {json.dumps({k: (v['s4']['300'], v['oracle']['300']) for k, v in out.items() if isinstance(v, dict)})}")
        return
    if a.mode == "choose":
        doc = choose(cutoff)
        (RESULTS / "choice.json").write_text(json.dumps(doc, indent=1) + "\n")
        log(f"choice: {doc['choice']['chosen']}")
    else:
        if not a.log:
            raise SystemExit("read appends to CASMI's reads.log: give --log")
        doc = read(cutoff, RESULTS / "choice.json", a.log)
        (RESULTS / "phase1.json").write_text(json.dumps(doc, indent=1) + "\n")
        (RESULTS / "phase1.md").write_text(markdown(doc))
        log("wrote results/rankers/formula/phase1.json")


if __name__ == "__main__":
    main()
