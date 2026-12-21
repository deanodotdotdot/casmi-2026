"""The standard report of one scorer (rankers/README.md): what it is worth alone, among same-formula rivals, on the
hard groups, and where S5 is wrong; read from its score tables and the candidate tables, no model trained.

  .venv/bin/python -I rankers/report.py --scorer example --primary example_heavy
  .venv/bin/python -I rankers/report.py --scorer mist --primary mist_fp_ll --keep-ids build/rankers/mist/clean_ids.txt --label clean

Each column of the scorer orders S4's first 100 candidates of every molecule by itself (higher first, ties by S4's
position; `--lower-better` for the primary when smaller is better), and its reciprocal rank is read within 25 as the
competition reads it. Every tier-1 set is over the dev set: tier 1 without the held-out final slice
(benchmark/frozen/final_slice_t1.txt; rankers/realistic.py). The headline (`realistic`): the primary column alone, S5
and the contrastive score over the realistic groups (class 1 over the molecules with a reference spectrum, class 2 over
would-be A and over would-be B, the regrouped would-be-B table) with bootstrap intervals, the primary's paired
difference against S5 with its interval width, and the expected board delta of ordering by the primary alone instead
of S5 (p1 0.19, p2A 0.28, p2B 0 to 0.3). The sets read in full detail, headline first: tier 1 class1 over refs >= 1,
tier 1 class2 over would-be A and over would-be B, the regrouped would-be-B molecules (their answer moved to tier B);
secondary: tier 1 class2 over would-be A+B, tier 1 class2 and class1 over all dev molecules (the class-2 set includes
the would-be-3 molecules, in our pool only because they have library spectra: not a test-like class-2 reading; the
class-1 set includes the molecules without a reference spectrum), tier 2 class2. `--keep-ids` restricts every set to
the listed molecules (a leakage-clean subset). Output: results/rankers/<scorer>/report[_<label>].json and .md.
`--final` also reads the realistic readings over the final slice, writes them to report[_<label>]_final.json and .md
beside the dev record (which never holds them) and, once every file exists, logs the read in
results/rankers/final_reads.log: only for a candidate final (it needs the regrouped table: not with --skip-retier).
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import rankers.realistic as RL  # noqa: E402
from rankers.common import RESULTS, TOP, answers, candidate_table, git_commit, join_scores, log, read_ids, s5_scores  # noqa: E402

# (name, tier, retier, condition, which molecules: "refs" (at least one reference spectrum), a tuple of would-be tiers, or None)
SETS = (("t1 class1, refs >= 1", 1, False, "class1", "refs"), ("t1 class2, would-be A", 1, False, "class2", ("A",)),
        ("t1 class2, would-be B", 1, False, "class2", ("B",)), ("t1 regrouped would-be B (class2)", 1, True, "class2", None),
        ("t1 class2, would-be A+B", 1, False, "class2", ("A", "B")), ("t1 class2, all", 1, False, "class2", None),
        ("t1 class1, all", 1, False, "class1", None), ("t2 class2, all", 2, False, "class2", None))
HEADLINE = {"t1 class1, refs >= 1", "t1 class2, would-be A", "t1 class2, would-be B", "t1 regrouped would-be B (class2)"}
SECONDARY_NOTE = {"t1 class2, all": RL.SECONDARY, "t1 class1, all": "includes the molecules without a reference spectrum",
                  "t1 class2, would-be A+B": "the two would-be groups pooled", "t2 class2, all": "tier 2: all would-be A, its own training tier for S5"}
BASE_COLS = ["condition", "molecule_id", "candidate_key", "position", "is_answer", "composition", "ranker_score", "pop"]


def order_rank(df: pd.DataFrame, col: str, higher: bool = True) -> np.ndarray:
    """1-based rank of each row within its molecule by `col` (NaN last), ties by S4's position."""
    v = df[col].to_numpy(np.float64)
    key = np.where(np.isnan(v), -np.inf, v if higher else -v)
    o = np.lexsort((df["position"].to_numpy(), -key, df["mol"].to_numpy()))
    r = np.empty(len(df), np.int64)
    mol = df["mol"].to_numpy()[o]
    start = np.r_[True, mol[1:] != mol[:-1]]
    first = np.flatnonzero(start)
    r[o] = np.arange(len(o)) - first[np.cumsum(start) - 1] + 1
    return r


def per_molecule(df: pd.DataFrame, ranks: dict[str, np.ndarray], ids: list[str]) -> pd.DataFrame:
    """Per molecule and order: the answer's rank (0 when not within 25 or absent) and rr."""
    out = pd.DataFrame(index=ids)
    ans = df["is_answer"].to_numpy(bool)
    for name, r in ranks.items():
        best = pd.Series(np.where(ans, np.asarray(r, np.int64), 10**9), index=df["molecule_id"]).groupby(level=0).min()
        best = best.reindex(ids).fillna(10**9)
        out[name + "_rank"] = np.where(best <= TOP, best, 0).astype(int)
        out[name + "_rr"] = np.where(best <= TOP, 1.0 / best.clip(lower=1), 0.0)
    return out


def within_formula(df: pd.DataFrame, col: str, higher: bool = True) -> pd.Series:
    """Per molecule whose answer is in the table: the answer's reciprocal rank among the candidates of its own
    composition (the isomers the precursor mass cannot separate), by `col` (NaN last, ties by S4's position)."""
    a = df[df["is_answer"]].drop_duplicates("molecule_id").set_index("molecule_id")["composition"]
    sub = df[df["composition"].to_numpy() == df["molecule_id"].map(a).to_numpy()].copy()
    sub["mol"] = pd.factorize(sub["molecule_id"])[0]
    r = order_rank(sub, col, higher)
    rk = pd.Series(np.where(sub["is_answer"].to_numpy(bool), r, 10**9), index=sub["molecule_id"]).groupby(level=0).min()
    return 1.0 / rk


def r4(x) -> float:
    return round(float(x), 4)


SCOPE_TOP = None  # --top N: the candidate and score tables of another scope (S4's first N, rankers/scope.py); None: the first 100


@lru_cache(maxsize=3)
def _table(tier: int, retier: bool) -> pd.DataFrame:
    return candidate_table(tier, retier, top=SCOPE_TOP)


def ranked(tier: int, retier: bool, cond: str, ids: list[str], scorer: str, cols: list[str], primary: str, higher: bool):
    """(the candidate rows of `ids` under `cond` with the scorer's columns joined, the orders' ranks, per-molecule rank and rr
    of each order, the joined columns)."""
    df = _table(tier, retier)
    df = df[(df["condition"] == cond) & df["molecule_id"].isin(set(ids))].copy()
    df, joined = join_scores(df, [scorer], tier, retier, columns=cols, top=SCOPE_TOP)
    if primary not in joined:
        raise SystemExit(f"--primary {primary} is not a column of {scorer}'s score table: {joined}")
    df["s5"] = s5_scores(df)
    df = df.sort_values(["molecule_id", "position"], kind="stable").reset_index(drop=True)
    df["mol"] = pd.factorize(df["molecule_id"])[0]
    ranks = {"s5": order_rank(df, "s5"), "s4": df["position"].to_numpy().astype(np.int64), "contrastive": order_rank(df, "ranker_score")}
    for c in joined:
        ranks[c] = order_rank(df, c, higher if c == primary else True)
    return df, ranks, per_molecule(df, ranks, ids), joined


def set_ids(tier: int, retier: bool, cond: str, which, keep: set | None, drop: frozenset = frozenset()) -> list[str]:
    """The molecules of a set: the table's molecules under `cond`, filtered by `which`, within `keep`, outside `drop`."""
    df = _table(tier, retier)
    a = answers(tier)
    ids = sorted(df.loc[df["condition"] == cond, "molecule_id"].unique())
    if which == "refs":
        ids = [m for m in ids if str(a.loc[m, "refs"]) != "0"]
    elif which is not None:
        ids = [m for m in ids if a.loc[m, "would_be"] in which]
    return [m for m in ids if (keep is None or m in keep) and m not in drop]


def read_set(name: str, tier: int, retier: bool, cond: str, which, scorer: str, cols: list[str], primary: str, higher: bool, keep: set | None,
             drop: frozenset = frozenset()) -> dict:
    a = answers(tier)
    ids = set_ids(tier, retier, cond, which, keep, drop)
    df, ranks, pm, joined = ranked(tier, retier, cond, ids, scorer, cols, primary, higher)
    in_table = df.groupby("molecule_id")["is_answer"].any().reindex(ids).fillna(False).to_numpy(bool)
    doc = {"n": len(ids), "answer_in_first_100": r4(in_table.mean()) if ids else None, "alone": {}, "within_formula": {}}
    for c in ["s5", "s4", "contrastive"] + joined:
        rr = pm[c + "_rr"]
        doc["alone"][c] = {"mrr": r4(rr.mean()), "hit@1": r4((pm[c + "_rank"] == 1).mean()), "hit@5": r4(pm[c + "_rank"].between(1, 5).mean())}
    for c in ["s5", "contrastive"] + joined:
        wf = within_formula(df, {"contrastive": "ranker_score"}.get(c, c), higher if c == primary else True)
        doc["within_formula"][c] = {"n": int(len(wf)), "mrr": r4(wf.mean()) if len(wf) else None, "top1": r4((wf == 1).mean()) if len(wf) else None}
    p1, s1 = pm[primary + "_rank"] == 1, pm["s5_rank"] == 1
    doc["overlap_with_s5"] = {"both_right": r4((p1 & s1).mean()), "only_scorer_right": r4((p1 & ~s1).mean()), "only_s5_right": r4((~p1 & s1).mean()),
                              "neither": r4((~p1 & ~s1).mean()),
                              "scorer_right_when_s5_wrong_and_answer_listed": r4((p1 & ~s1 & in_table).sum() / max(1, (~s1 & in_table).sum()))}
    # S5's near misses: the answer is listed but S5 puts another candidate first; does the primary prefer the answer?
    top = df[ranks["s5"] == 1].set_index("molecule_id")
    ans = df[df["is_answer"]].drop_duplicates("molecule_id").set_index("molecule_id")
    miss = [m for m in ids if m in ans.index and pm.loc[m, "s5_rank"] != 1]
    if miss:
        va, vt = ans.loc[miss, primary].to_numpy(np.float64), top.loc[miss, primary].to_numpy(np.float64)
        if not higher:
            va, vt = -va, -vt
        nan = np.isnan(va) | np.isnan(vt)
        doc["s5_near_misses"] = {"n": len(miss), "prefers_answer": r4(np.mean(~nan & (va > vt))), "prefers_s5_top1": r4(np.mean(~nan & (va < vt))),
                                 "tie": r4(np.mean(~nan & (va == vt))), "missing": r4(np.mean(nan))}
    doc["coverage"] = {c: r4(df[c].notna().mean()) for c in joined}
    if tier == 1 and not retier:
        meta = a.loc[ids]
        groups = {"undocumented answer (pop 0)": (meta["answer_pop"] == 0).to_numpy(), "NP-likeness > 2": (meta["np_score"] > 2).to_numpy(),
                  "single spectrum": (meta["n_spectra"] == 1).to_numpy(), "np slice": (meta["slice"] == "np").to_numpy()}
        doc["groups"] = {}
        for g, mask in groups.items():
            if mask.sum() == 0:
                continue
            sub = pm[mask]
            s5w = (sub["s5_rank"] != 1) & in_table[mask]
            doc["groups"][g] = {"n": int(mask.sum()), "scorer_mrr": r4(sub[primary + "_rr"].mean()), "s5_mrr": r4(sub["s5_rr"].mean()),
                                "contrastive_mrr": r4(sub["contrastive_rr"].mean()),
                                "scorer_right_when_s5_wrong": r4(((sub[primary + "_rank"] == 1) & s5w).sum() / max(1, s5w.sum()))}
    return doc


def realistic_block(scorer: str, cols: list[str], primary: str, higher: bool, keep: set | None, final: bool) -> tuple[dict, dict | None]:
    """(dev, final slice or None): the realistic readings of S5, the contrastive score and the primary alone, from the
    per-molecule rr of the three orders on tier 1's class1 and class2 tables and the regrouped table."""
    orders = {"s5": "S5", "contrastive": "contrastive", primary: f"{primary} alone"}
    drop = frozenset() if final else RL.final_slice_ids()
    ids = np.array(sorted(answers(1).index))
    ids = np.array([m for m in ids if (keep is None or m in keep) and m not in drop])
    rr = {v: {} for v in orders.values()}
    for cond in ("class1", "class2"):
        pm = ranked(1, False, cond, list(ids), scorer, cols, primary, higher)[2].reindex(ids).fillna(0.0)
        for o, name in orders.items():
            rr[name][cond] = pm[o + "_rr"].to_numpy(np.float64)
    ids_r = np.array(set_ids(1, True, "class2", None, keep, drop))
    pmr = ranked(1, True, "class2", list(ids_r), scorer, cols, primary, higher)[2].reindex(ids_r).fillna(0.0)
    rrr = {name: pmr[o + "_rr"].to_numpy(np.float64) for o, name in orders.items()}
    masks = RL.group_masks(ids)
    pairs = [(f"{primary} alone", "S5")]
    dev = RL.realistic(rr, ids, masks, RL.dev_mask(ids), rrr, ids_r, RL.dev_mask(ids_r), pairs, RL.DEV_NOTE)
    fin = RL.realistic(rr, ids, masks, RL.final_mask(ids), rrr, ids_r, RL.final_mask(ids_r), pairs, RL.FINAL_NOTE) if final else None
    return dev, fin


def markdown(doc: dict) -> str:
    """The report's page: the realistic readings first, then each set in full detail (headline sets first, the
    secondary ones labelled); reports written before the dev set (no `realistic` key) are rendered as before."""
    p = doc["primary"]
    lines = [f"# {doc['scorer']}: the standard report{(' (' + doc['label'] + ')') if doc['label'] else ''}", "",
             f"Primary column `{p}` ({'higher' if doc['higher_better'] else 'lower'} is better); code {doc['git_commit']}; "
             f"{'restricted to ' + str(doc['keep_ids']) if doc['keep_ids'] else 'all molecules'}"
             + (f"; tier-1 sets over the {doc['set']} ({doc['final_slice']['n']} molecules, md5 {doc['final_slice']['md5']})" if "set" in doc else "")
             + ".", ""]
    if "realistic" in doc:
        lines += RL.markdown(doc["realistic"], f"Headline: `{p}` alone, S5 and the contrastive score on the realistic groups") + [""]
    for name, d in doc["sets"].items():
        note = SECONDARY_NOTE.get(name) if "realistic" in doc else None
        lines += [f"## {name} (n = {d['n']}, answer in S4's first 100 for {d['answer_in_first_100']}){' (secondary: ' + note + ')' if note else ''}", "",
                  "| order | MRR@25 | hit@1 | hit@5 | within-formula MRR |", "|---|---|---|---|---|"]
        for c, v in d["alone"].items():
            wf = d["within_formula"].get(c, {}).get("mrr")
            lines.append(f"| {c} | {v['mrr']} | {v['hit@1']} | {v['hit@5']} | {wf if wf is not None else ''} |")
        o = d["overlap_with_s5"]
        lines += ["", f"Rank 1 against S5: both right {o['both_right']}, only `{p}` {o['only_scorer_right']}, only S5 {o['only_s5_right']}, "
                  f"neither {o['neither']}; `{p}` right where S5 is wrong (answer listed): {o['scorer_right_when_s5_wrong_and_answer_listed']}."]
        if "s5_near_misses" in d:
            m = d["s5_near_misses"]
            lines.append(f"In S5's {m['n']} near misses `{p}` scores the answer above S5's first guess {m['prefers_answer']}, below "
                         f"{m['prefers_s5_top1']}, tie {m['tie']}, missing {m['missing']}.")
        if "groups" in d:
            lines += ["", "| group | n | scorer MRR | S5 MRR | contrastive MRR | scorer right where S5 wrong |", "|---|---|---|---|---|---|"]
            for g, v in d["groups"].items():
                lines.append(f"| {g} | {v['n']} | {v['scorer_mrr']} | {v['s5_mrr']} | {v['contrastive_mrr']} | {v['scorer_right_when_s5_wrong']} |")
        lines.append("")
    return "\n".join(lines)


def final_markdown(fdoc: dict) -> str:
    """The final slice's page (report[_<label>]_final.md): the realistic readings over the slice's molecules."""
    p, fs = fdoc["primary"], fdoc["final_slice"]
    return "\n".join([f"# {fdoc['scorer']}: the standard report on the final slice{(' (' + fdoc['label'] + ')') if fdoc['label'] else ''}", "",
                      f"Primary column `{p}` ({'higher' if fdoc['higher_better'] else 'lower'} is better); code {fdoc['git_commit']}; "
                      f"{'restricted to ' + str(fdoc['keep_ids']) if fdoc['keep_ids'] else 'all molecules'}; {fdoc['set']} ({fs['n']} molecules, "
                      f"md5 {fs['md5']}). Read with --final and logged in results/rankers/final_reads.log; the dev record is {fdoc['dev_record']}.", ""]
                     + RL.markdown(fdoc["final"]["realistic"], f"`{p}` alone, S5 and the contrastive score on the final slice"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--primary", required=True, help="the column read in full detail (overlap, near misses, groups)")
    ap.add_argument("--lower-better", action="store_true", help="the primary orders ascending")
    ap.add_argument("--columns", nargs="+", default=None, help="the scorer's columns to read alone (default: all)")
    ap.add_argument("--keep-ids", default=None, help="a file of molecule ids: read only these (a leakage-clean subset)")
    ap.add_argument("--label", default="", help="a suffix for the report's file names")
    ap.add_argument("--skip-retier", action="store_true", help="when the retier score table does not exist yet")
    ap.add_argument("--final", action="store_true", help="also read the held-out final slice and log the read (a candidate final only)")
    ap.add_argument("--top", type=int, default=None, help="read the candidate and score tables of another scope, _top<N> (rankers/scope.py)")
    a = ap.parse_args()
    if a.top is not None:
        global SCOPE_TOP
        SCOPE_TOP = a.top
        _table.cache_clear()
    if a.final and a.skip_retier:
        ap.error("--final reads the final slice's realistic readings, which need the regrouped table: drop --skip-retier")
    if a.label.endswith("_final") or a.label == "final":
        ap.error(f"--label {a.label!r}: the _final suffix names the final slice's records")
    keep = read_ids(a.keep_ids)
    cols = a.columns if a.columns is None or a.primary in a.columns else a.columns + [a.primary]
    doc = {"scorer": a.scorer, "primary": a.primary, "higher_better": not a.lower_better, "label": a.label, "keep_ids": a.keep_ids,
           "git_commit": git_commit(), "set": RL.DEV_NOTE, "final_slice": RL.final_slice_info(), "sets": {}}
    if a.top is not None:
        doc["top"] = a.top
    for name, tier, retier, cond, which in SETS:
        if retier and a.skip_retier:
            continue
        log(f"reading {name}")
        drop = RL.final_slice_ids() if tier == 1 else frozenset()
        doc["sets"][name] = read_set(name, tier, retier, cond, which, a.scorer, cols, a.primary, not a.lower_better, keep, drop)
    if not a.skip_retier:
        log("the realistic readings" + (" (and the final slice)" if a.final else ""))
        doc["realistic"], fin = realistic_block(a.scorer, cols, a.primary, not a.lower_better, keep, a.final)
    out = RESULTS / a.scorer / f"report{('_' + a.label) if a.label else ''}"
    written = RL.write_record(doc, out, markdown(doc))
    print(markdown(doc))
    if a.final:  # the final slice's own record beside the dev record; the read logged once both records exist
        fdoc = {k: doc[k] for k in ("scorer", "primary", "higher_better", "label", "keep_ids", "git_commit")} | {
            "set": RL.FINAL_NOTE, "final_slice": RL.final_slice_info(), "dev_record": RL.rel_path(written[0]), "final": {"realistic": fin}}
        written += RL.write_record(fdoc, RL.final_path(out), final_markdown(fdoc))
        log("final slice read, logged: " + RL.log_final_read(RL.invocation("rankers/report.py"), written))


if __name__ == "__main__":
    main()
