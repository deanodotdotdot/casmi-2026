"""Exported re-rank variants read side by side on the same molecules (rankers/README.md): each method's model
(merge_params.json: rerank.model, rerank.extra) scores tier 1's candidate tables with its scorers' columns, and the
readings and paired differences are taken over one molecule set, so that variants trained on different subsets are
compared where every one of them is honest.

  .venv/bin/python -I rankers/compare.py --methods merge_rerank_combined3 merge_rerank_combined4 merge_rerank_frag2_glacier merge_rerank \\
      --keep-ids results/rankers/combined/clean_mist_glacier.txt --label combined --name realistic_mist_glacier

Every reading is over the dev set: tier 1 without the held-out final slice (benchmark/frozen/final_slice_t1.txt,
rankers/realistic.py), restricted to `--keep-ids` when given. The headline is the realistic readings
(rankers/realistic.py): class 1 over the molecules with a reference spectrum, class 2 over would-be A and over would-be
B, the regrouped would-be-B table, each with its bootstrap interval; the paired differences of every method against the
first with their interval widths; and the expected board delta at p1 0.19, p2A 0.28 and p2B 0 to 0.3. Secondary, with
the same JSON keys as before the dev set existed (tier1, tier1_paired, groups, regrouped_would_be_B_class2): tier 1
per condition and the four mixes (class 3 as 0, the tables' convention; the 20/40/40 mix includes would-be 3 and is
not a test-like class-2 reading), the would-be-A and -B groups and the np slice at the 20/40/40 mix. Output:
results/rankers/<label>/<name>.json and .md (name default `compare`). `--final` also reads the same over the final
slice, writes them to <name>_final.json and .md beside the dev record (which never holds them) and, once every file
exists, logs the read in results/rankers/final_reads.log: use it only for a candidate final, once.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as a script under `python -I`

import numpy as np  # noqa: E402

import benchmark.merge_rerank as MR  # noqa: E402
import rankers.realistic as RL  # noqa: E402
from predict.rerank import TreeModel, model_path  # noqa: E402
from rankers.common import RESULTS, ROOT, git_commit, log, read_ids  # noqa: E402
from rankers.stack import StackTier, restrict  # noqa: E402


def rr_of(method: str, keep: set | None) -> tuple[dict, dict, MR.Tier, MR.Tier]:
    """(tier-1 rr by condition, regrouped rr by condition, the two tiers) of one method's exported model."""
    rcfg = json.loads((ROOT / "predict" / "merge_params.json").read_text())["variants"][method]["rerank"]
    model = TreeModel.read(model_path(rcfg))
    extra = list(rcfg.get("extra", []))
    t1, t1r = StackTier(1, False, extra), StackTier(1, True, extra)
    if keep is not None:
        t1, t1r = restrict(t1, keep), restrict(t1r, keep)
    variant = rcfg.get("variant", "A")
    adj = rcfg.get("adjust")  # a two-stage variant's second stage (predict/adjust.py; benchmark.merge_rerank.adjusted_score); None otherwise
    rr1 = MR.rr_by_condition(t1, MR.order_key(t1, MR.adjusted_score(t1, model.raw(t1.matrix(model.features)).astype(np.float64), adj), variant))
    rrr = MR.rr_by_condition(t1r, MR.order_key(t1r, MR.adjusted_score(t1r, model.raw(t1r.matrix(model.features)).astype(np.float64), adj), variant))
    return rr1, rrr, t1, t1r


def read(res: dict, methods: list[str], t1, t1r, keep1: np.ndarray, keepr: np.ndarray) -> dict:
    """The secondary readings (the keys of the first version) over the molecules `keep1` of t1 and `keepr` of t1r."""
    first = methods[0]
    groups = {**{f"would-be {g}": v for g, v in MR.would_be_groups(t1.ids).items()}, "np slice": np.array([t1.slice.get(i) == "np" for i in t1.ids])}
    groups = {g: m & keep1 for g, m in groups.items()}
    return {"tier1": {m: MR.reading(res[m][0], t1.ids, keep=keep1) for m in methods},
            "tier1_paired": {f"{m} - {first}": MR.paired_reading(res[m][0], res[first][0], t1.ids, keep1) for m in methods[1:]},
            "groups": {g: {"n": int(mask.sum()), **{m: MR.reading(res[m][0], t1.ids, False, mask)["mixes"]["20/40/40"]["mrr"] for m in methods},
                           **{f"{m} - {first}": MR.paired_reading(res[m][0], res[first][0], t1.ids, mask)["20/40/40"] for m in methods[1:]}}
                       for g, mask in groups.items() if mask.sum()},
            "regrouped_would_be_B_class2": {"n": int(keepr.sum()), **{m: MR.r4(res[m][1]["class2"][keepr].mean()) for m in methods},
                                            **{f"{m} - {first}": MR.paired(res[m][1]["class2"][keepr], res[first][1]["class2"][keepr], t1r.ids[keepr])
                                               for m in methods[1:]}}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", nargs="+", required=True, help="re-rank variants of predict/merge_params.json; the first is the reference")
    ap.add_argument("--keep-ids", default=None, help="read only these molecules (e.g. the subset clean for every model's scorers)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--name", default="compare", help="the output files' stem under results/rankers/<label>/ ([a-z0-9_])")
    ap.add_argument("--final", action="store_true", help="also read the held-out final slice and log the read (a candidate final only)")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", a.name) or a.name.endswith("_final"):
        raise SystemExit(f"--name {a.name!r}: use [a-z0-9_], not ending in _final (the final slice's records)")
    keep = read_ids(a.keep_ids)
    res = {}
    for m in a.methods:
        log(f"scoring {m}")
        res[m] = rr_of(m, keep)
    first = a.methods[0]
    t1, t1r = res[first][2], res[first][3]
    for m in a.methods[1:]:
        if not (np.array_equal(res[m][2].ids, t1.ids) and np.array_equal(res[m][3].ids, t1r.ids)):
            raise SystemExit(f"{m} reads different tier-1 molecules than {first}")
    dev, devr = RL.dev_mask(t1.ids), RL.dev_mask(t1r.ids)
    masks = RL.group_masks(t1.ids)
    pairs = [(m, first) for m in a.methods[1:]]

    def block(k1, kr, note):
        return RL.realistic({m: res[m][0] for m in a.methods}, t1.ids, masks, k1, {m: res[m][1]["class2"] for m in a.methods}, t1r.ids, kr, pairs, note)

    doc = {"methods": a.methods, "keep_ids": a.keep_ids, "git_commit": git_commit(), "set": RL.DEV_NOTE, "final_slice": RL.final_slice_info(),
           "molecules": {"tier1": int(dev.sum()), "regrouped": int(devr.sum()), "tier1_with_final_slice": len(t1.ids),
                         "regrouped_with_final_slice": len(t1r.ids), "would-be 3 (dev)": int((masks["would-be 3"] & dev).sum())},
           "realistic": block(dev, devr, RL.DEV_NOTE), **read(res, a.methods, t1, t1r, dev, devr)}
    out = RESULTS / a.label / a.name
    written = RL.write_record(doc, out, markdown(doc))
    print(markdown(doc))
    if a.final:  # the final slice's own record beside the dev record; the read logged once both records exist
        fin, finr = ~dev, ~devr
        fdoc = {k: doc[k] for k in ("methods", "keep_ids", "git_commit")} | {
            "set": RL.FINAL_NOTE, "final_slice": RL.final_slice_info(), "dev_record": RL.rel_path(written[0]),
            "final": {"molecules": {"tier1": int(fin.sum()), "regrouped": int(finr.sum())}, "realistic": block(fin, finr, RL.FINAL_NOTE),
                      **read(res, a.methods, t1, t1r, fin, finr)}}
        written += RL.write_record(fdoc, RL.final_path(out), final_markdown(fdoc))
        log(f"final slice read, logged: {RL.log_final_read(RL.invocation('rankers/compare.py'), written)}")


def secondary(doc: dict, methods: list[str]) -> list[str]:
    f = lambda d: f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"  # noqa: E731
    L = ["| tier 1 | class1 | class1_k1 | class2 | 20/40/40 (" + RL.SECONDARY + ") |", "|---|---|---|---|---|"]
    for m, v in doc["tier1"].items():
        c = v["conditions"]
        L.append(f"| {m} | {c['class1']['mrr']} | {c['class1_k1']['mrr']} | {c['class2']['mrr']} | {v['mixes']['20/40/40']['mrr']} {v['mixes']['20/40/40'].get('ci95', '')} |")
    L += ["", "| paired, tier 1 | class1 | class2 | 20/40/40 |", "|---|---|---|---|"]
    for k, v in doc["tier1_paired"].items():
        L.append(f"| {k} | {f(v['class1'])} | {f(v['class2'])} | {f(v['20/40/40'])} |")
    L += ["", "| group (20/40/40) | n | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
    for g, v in doc["groups"].items():
        L.append(f"| {g} | {v['n']} | " + " | ".join(str(v[m]) for m in methods) + " |")
    r = doc["regrouped_would_be_B_class2"]
    L += ["", f"Regrouped would-be-B (class2, n = {r['n']}): " + ", ".join(f"{m} {r[m]}" for m in methods) + "; "
          + "; ".join(f"{k} {f(v)}" for k, v in r.items() if " - " in k) + "."]
    return L


def markdown(doc: dict) -> str:
    """The record's page; records written before the dev set (no `realistic` key) are rendered as before."""
    m = doc["methods"]
    mol = doc["molecules"]
    sub = "restricted to " + doc["keep_ids"] if doc["keep_ids"] else "all molecules"
    if "realistic" not in doc:
        return "\n".join([f"# Re-rank variants side by side ({', '.join(m)})", "",
                          f"Code {doc['git_commit']}; tier 1 molecules {mol['tier1']}, regrouped {mol['regrouped']}; {sub}.", ""] + secondary(doc, m))
    fs = doc["final_slice"]
    L = [f"# Re-rank variants side by side ({', '.join(m)})", "",
         f"Code {doc['git_commit']}; {sub}; {doc['set']} ({fs['n']} molecules, md5 {fs['md5']}): tier 1 molecules {mol['tier1']} "
         f"(of {mol['tier1_with_final_slice']}; {mol['would-be 3 (dev)']} of them would-be 3), regrouped {mol['regrouped']} "
         f"(of {mol['regrouped_with_final_slice']}). Paired differences are against {m[0]}.", ""]
    L += RL.markdown(doc["realistic"], "Headline: the realistic readings") + [""]
    L += ["## Secondary: all dev molecules", ""] + secondary(doc, m)
    return "\n".join(L)


def final_markdown(fdoc: dict) -> str:
    """The final slice's page (<name>_final.md): the same tables over the slice's molecules."""
    m, fs, mol = fdoc["methods"], fdoc["final_slice"], fdoc["final"]["molecules"]
    sub = "restricted to " + fdoc["keep_ids"] if fdoc["keep_ids"] else "all molecules"
    L = [f"# Re-rank variants side by side on the final slice ({', '.join(m)})", "",
         f"Code {fdoc['git_commit']}; {sub}; {fdoc['set']} ({fs['n']} molecules, md5 {fs['md5']}): tier 1 molecules {mol['tier1']}, "
         f"regrouped {mol['regrouped']}. Read with --final and logged in results/rankers/final_reads.log; the dev record is "
         f"{fdoc['dev_record']}. Paired differences are against {m[0]}.", ""]
    L += RL.markdown(fdoc["final"]["realistic"], "The realistic readings on the final slice") + [""]
    L += ["## Secondary: all final-slice molecules", ""] + secondary(fdoc["final"], m)
    return "\n".join(L)


if __name__ == "__main__":
    main()
