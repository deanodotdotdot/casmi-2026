"""The realistic readings of tier 1, the dev set and the held-out final slice (docs/evaluation/rankers_review.md), shared by
rankers/stack.py, rankers/compare.py and rankers/report.py.

Why. Tier 1's would-be-3 molecules (1,010 of 2,634, and most of every leakage-clean subset) are class 3 on the hidden
test: their class-2 reading rewards the tier-A flag the answer has only through library membership. 1,190 tier-1
molecules have no reference spectrum: their class-1 reading gives the answer no library evidence. The all-molecule
20/40/40 mix holds both. The realistic readings read each class where it is test-like:

- class 1 over the molecules with at least one reference spectrum (`refs != "0"` in rankers.common.answers(1));
- class 2 over the would-be-A molecules and over the would-be-B molecules (benchmark.merge_build_report.would_be_tiers:
  the answer's pool tier on the hidden test once its library spectra are gone);
- the regrouped class 2: the would-be-B molecules with their answer moved to tier B (build/merge/rerank_t1_retier.parquet,
  "regrouped, counts kept": the answers keep their documentation counts) and, when the reader passes it, the same with
  the retiered answers' counts resampled from a tier-B candidate of the molecule's window
  (build/merge/rerank_t1_retier_resample.parquet, "regrouped, counts resampled"; benchmark/rerank_features.py
  --retier-t1 resample, results/rankers/regroup2/README.md).

Each with its MRR@25 and 95 % bootstrap interval (benchmark.merge_rerank.reading) and, for a pair of orders a and b,
the paired difference a - b (benchmark.merge_rerank.paired: 1,000 resamples over molecules, seed 0) with the
interval's width, which says how much the set can resolve.

The expected board delta of a - b: p1 d(class 1, refs >= 1) + p2A d(class 2, would-be A) + p2B d(regrouped), class 3
at 0, with p1 0.19 and p2A 0.28 (results/kaggle/README.md, "The readings of 29 October 2026") and p2B, the unknown
share of class-2 molecules whose answer is only in tier B, at 0, 0.1, 0.2 and 0.3 (the same reading puts it between 0
and about 0.3). Its interval is a joint bootstrap: each of 1,000 resamples (seed 0) draws molecules with replacement
from the union of the three sets, and each set's mean difference is taken over its drawn members. With both regrouped
tables the headline board (`expected_board_mean`) takes the mean of the two tables' differences as the regrouped term;
`expected_board` keeps its meaning (the kept table's term) and `expected_board_resampled` is the resampled table's.

The dev set and the final slice. benchmark/frozen/final_slice_t1.txt (rankers/final_slice.py) holds a seeded 30 % of
tier 1's would-be A and B molecules. Every tier-1 reading is over the rest (the dev set) by default; the final slice
is read only for a candidate final (the readers' --final), once per candidate. Its readings go to their own record,
<stem>_final.json and .md beside the dev record <stem>.json and .md (final_path, write_record), so a dev record never
holds them; once every file of the run exists, the read appends a line to results/rankers/final_reads.log
(log_final_read).
"""
from __future__ import annotations

import hashlib
import shlex
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

import benchmark.merge_rerank as MR
from rankers.common import RESULTS, ROOT, answers, dump, git_commit, read_ids

FINAL_SLICE = ROOT / "benchmark" / "frozen" / "final_slice_t1.txt"
FINAL_LOG = RESULTS / "final_reads.log"
P1, P2A, P2B = 0.19, 0.28, (0.0, 0.1, 0.2, 0.3)  # results/kaggle/README.md, "The readings of 29 October 2026"
CLASS1, CLASS2A, CLASS2B, REGROUPED = "class1, refs >= 1", "class2, would-be A", "class2, would-be B", "class2, regrouped would-be B"
REGROUPED_RESAMPLED = "class2, regrouped would-be B, counts resampled"  # rankers-regroup2: rerank_t1_retier_resample.parquet
SETS = (CLASS1, CLASS2A, CLASS2B, REGROUPED)
ALL_SETS = SETS + (REGROUPED_RESAMPLED,)
LABEL = {REGROUPED: "class2, regrouped, counts kept", REGROUPED_RESAMPLED: "class2, regrouped, counts resampled"}  # the pages' labels; the JSON keys stay
BOARD_TERMS = {"kept": "expected_board", "resampled": "expected_board_resampled", "mean": "expected_board_mean"}
SET_OF = {CLASS1: ("class1", "refs >= 1"), CLASS2A: ("class2", "would-be A"), CLASS2B: ("class2", "would-be B")}
SECONDARY = "includes would-be 3; not a test-like class-2 reading"  # the label of every all-molecule 20/40/40 mix
DEV_NOTE = "dev set: tier 1 without the final slice (benchmark/frozen/final_slice_t1.txt)"
FINAL_NOTE = "final slice: benchmark/frozen/final_slice_t1.txt only (each read logged in results/rankers/final_reads.log)"
BOOTSTRAP, SEED = 1000, 0


# --------------------------------------------------------------------------------------------- the dev set and the slice

@lru_cache(maxsize=1)
def final_slice_ids() -> frozenset[str]:
    """The held-out final slice's molecule ids (benchmark/frozen/final_slice_t1.txt)."""
    return frozenset(read_ids(FINAL_SLICE))


def final_slice_info() -> dict:
    return {"path": str(FINAL_SLICE.relative_to(ROOT)), "n": len(final_slice_ids()), "md5": hashlib.md5(FINAL_SLICE.read_bytes()).hexdigest()}


def final_mask(ids) -> np.ndarray:
    """True for the molecules of `ids` in the final slice."""
    fs = final_slice_ids()
    return np.fromiter((str(m) in fs for m in ids), bool, len(ids))


def dev_mask(ids) -> np.ndarray:
    """True for the molecules of `ids` in the dev set (outside the final slice)."""
    return ~final_mask(ids)


def group_masks(ids) -> dict[str, np.ndarray]:
    """Masks over tier-1 molecule `ids`: would-be A, would-be B, would-be 3 and refs >= 1 (rankers.common.answers(1))."""
    a = answers(1)
    ids = [str(m) for m in ids]
    missing = [m for m in ids if m not in a.index]
    if missing:
        raise ValueError(f"{len(missing)} ids outside tier 1, e.g. {missing[:3]}")
    wb, refs = a["would_be"].reindex(ids).to_numpy(), a["refs"].reindex(ids).astype(str).to_numpy()
    return {"would-be A": wb == "A", "would-be B": wb == "B", "would-be 3": wb == "3", "refs >= 1": refs != "0"}


# ------------------------------------------------------------------------------------------------------------- readings

def expected_board(d_class1: float, d_class2_a: float, d_regrouped: float | None, p1: float = P1, p2a: float = P2A, p2b=P2B) -> dict[str, float | None]:
    """{p2B: p1 d_class1 + p2A d_class2_a + p2B d_regrouped} (None where p2B > 0 and there is no regrouped reading)."""
    out = {}
    for p in p2b:
        if d_regrouped is None and p > 0:
            out[f"{p:g}"] = None
        else:
            out[f"{p:g}"] = MR.r4(p1 * d_class1 + p2a * d_class2_a + (p * d_regrouped if p > 0 else 0.0))
    return out


def joint_bootstrap(components: list[tuple[np.ndarray, np.ndarray]], n: int = BOOTSTRAP, seed: int = SEED) -> np.ndarray:
    """(n, len(components)) resampled means: a component is (molecule ids, per-molecule values); each resample draws
    molecules with replacement from the union of the components' ids, and each component's mean is over its drawn
    members, counted with multiplicity (NaN when none is drawn)."""
    union = sorted(set().union(*[set(map(str, c[0])) for c in components]))
    pos = {m: i for i, m in enumerate(union)}
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, len(union), len(union)), minlength=len(union)) for _ in range(n)]).astype(np.float64)
    out = np.empty((n, len(components)))
    for j, (ids, v) in enumerate(components):
        c = counts[:, [pos[str(m)] for m in ids]]
        tot = c.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, j] = np.where(tot > 0, (c @ np.asarray(v, np.float64)) / tot, np.nan)
    return out


def board_reading(parts: dict[str, tuple[np.ndarray, np.ndarray]], p1: float = P1, p2a: float = P2A, p2b=P2B, regrouped: str = "kept") -> dict:
    """The expected board delta per p2B with its joint-bootstrap 95 % interval; `parts` maps CLASS1, CLASS2A and
    (optionally) REGROUPED and REGROUPED_RESAMPLED to (molecule ids, per-molecule differences). `regrouped` names the
    regrouped term: "kept" (REGROUPED, as before), "resampled" (REGROUPED_RESAMPLED) or "mean" (the mean of the two
    tables' differences; both needed)."""
    want = {"kept": (REGROUPED,), "resampled": (REGROUPED_RESAMPLED,), "mean": (REGROUPED, REGROUPED_RESAMPLED)}[regrouped]
    names = [s for s in (CLASS1, CLASS2A) + want if s in parts and len(parts[s][0])]
    if CLASS1 not in names or CLASS2A not in names:
        return {}
    have_r = all(s in names for s in want)
    means = {s: float(np.mean(parts[s][1])) for s in names}
    point = expected_board(means[CLASS1], means[CLASS2A], float(np.mean([means[s] for s in want])) if have_r else None, p1, p2a, p2b)
    boots = joint_bootstrap([parts[s] for s in names])
    col = {s: boots[:, i] for i, s in enumerate(names)}
    term = np.mean([col[s] for s in want], axis=0) if have_r else None
    out = {}
    for p in p2b:
        k = f"{p:g}"
        if point[k] is None:
            out[k] = None
            continue
        b = p1 * col[CLASS1] + p2a * col[CLASS2A] + (p * term if p > 0 else 0.0)
        out[k] = {"delta": point[k], "ci95": [MR.r4(np.nanpercentile(b, 2.5)), MR.r4(np.nanpercentile(b, 97.5))]}
    return out


def realistic(rr: dict[str, dict[str, np.ndarray]], ids, masks: dict[str, np.ndarray], keep: np.ndarray | None = None,
              rr_regrouped: dict[str, np.ndarray] | None = None, ids_regrouped=None, keep_regrouped: np.ndarray | None = None,
              pairs=(), note: str = DEV_NOTE, rr_resampled: dict[str, np.ndarray] | None = None, ids_resampled=None,
              keep_resampled: np.ndarray | None = None) -> dict:
    """The realistic readings of the orders in `rr` ({order: {condition: per-molecule rr over `ids`}}, with class1 and
    class2) over the molecules `keep` (a mask over `ids`; all when None) of each group of `masks` (group_masks), and of
    `rr_regrouped` ({order: per-molecule class-2 rr over `ids_regrouped`}) over `keep_regrouped`; for each (a, b) of
    `pairs` the paired differences a - b, their interval widths and the expected board delta. `rr_resampled` (with
    `ids_resampled`, `keep_resampled`): the regrouped table with the counts resampled, read the same way under
    REGROUPED_RESAMPLED; then the record also holds expected_board_resampled and expected_board_mean (the headline,
    `headline_board`), and expected_board keeps the kept table's term."""
    ids = np.asarray([str(m) for m in ids])
    keep = np.ones(len(ids), bool) if keep is None else np.asarray(keep, bool)
    sel = {s: keep & masks[g] for s, (_, g) in SET_OF.items()}
    out = {"set": note, "n": {}, "mrr": {}, "paired": {}, "expected_board": {},
           "shares": {"p1": P1, "p2A": P2A, "p2B": list(P2B), "source": "results/kaggle/README.md, The readings of 29 October 2026"}}
    for s, (cond, _) in SET_OF.items():
        m = sel[s]
        out["n"][s] = int(m.sum())
        if m.sum():
            out["mrr"][s] = {o: MR.reading({cond: v[cond]}, ids, True, m)["conditions"][cond] for o, v in rr.items()}
    if rr_regrouped is not None:
        ids_r = np.asarray([str(m) for m in ids_regrouped])
        keep_r = np.ones(len(ids_r), bool) if keep_regrouped is None else np.asarray(keep_regrouped, bool)
        out["n"][REGROUPED] = int(keep_r.sum())
        if keep_r.sum():
            out["mrr"][REGROUPED] = {o: MR.reading({"class2": v}, ids_r, True, keep_r)["conditions"]["class2"] for o, v in rr_regrouped.items()}
    if rr_resampled is not None:
        ids_s = np.asarray([str(m) for m in ids_resampled])
        keep_s = np.ones(len(ids_s), bool) if keep_resampled is None else np.asarray(keep_resampled, bool)
        out["n"][REGROUPED_RESAMPLED] = int(keep_s.sum())
        if keep_s.sum():
            out["mrr"][REGROUPED_RESAMPLED] = {o: MR.reading({"class2": v}, ids_s, True, keep_s)["conditions"]["class2"] for o, v in rr_resampled.items()}
        out["expected_board_resampled"], out["expected_board_mean"] = {}, {}
        out["headline_board"] = "expected_board_mean: the regrouped term is the mean of the two regrouped tables (counts kept, counts resampled)"
    for a, b in pairs:
        p, parts = {}, {}
        for s, (cond, _) in SET_OF.items():
            m = sel[s]
            if m.sum():
                d = rr[a][cond][m] - rr[b][cond][m]
                p[s] = with_width(MR.paired(rr[a][cond][m], rr[b][cond][m], ids[m]))
                parts[s] = (ids[m], d)
        if rr_regrouped is not None and keep_r.sum():
            p[REGROUPED] = with_width(MR.paired(rr_regrouped[a][keep_r], rr_regrouped[b][keep_r], ids_r[keep_r]))
            parts[REGROUPED] = (ids_r[keep_r], rr_regrouped[a][keep_r] - rr_regrouped[b][keep_r])
        if rr_resampled is not None and keep_s.sum():
            p[REGROUPED_RESAMPLED] = with_width(MR.paired(rr_resampled[a][keep_s], rr_resampled[b][keep_s], ids_s[keep_s]))
            parts[REGROUPED_RESAMPLED] = (ids_s[keep_s], rr_resampled[a][keep_s] - rr_resampled[b][keep_s])
        out["paired"][f"{a} - {b}"] = p
        out["expected_board"][f"{a} - {b}"] = board_reading(parts)
        if rr_resampled is not None:
            out["expected_board_resampled"][f"{a} - {b}"] = board_reading(parts, regrouped="resampled")
            out["expected_board_mean"][f"{a} - {b}"] = board_reading(parts, regrouped="mean")
    return out


def with_width(d: dict) -> dict:
    return {**d, "width": MR.r4(d["ci95"][1] - d["ci95"][0])}


# ------------------------------------------------------------------------------------------ the final records and the log

def final_path(out) -> Path:
    """The stem of the final slice's record beside the dev record `out`: <stem>_final (.json and .md)."""
    out = Path(out)
    return out.with_name(out.name + "_final")


def write_record(doc: dict, out, md: str) -> list[Path]:
    """`doc` to <out>.json and `md` to <out>.md; returns the two paths."""
    out = Path(out)
    dump(doc, out.with_suffix(".json"))
    out.with_suffix(".md").write_text(md + "\n")
    return [out.with_suffix(".json"), out.with_suffix(".md")]


def invocation(script: str, argv=None) -> str:
    """The command as run, for the log: `script` and its arguments (sys.argv[1:] by default), shell-quoted."""
    return f"{script} {shlex.join(list(sys.argv[1:] if argv is None else argv))}".strip()


def rel_path(f) -> str:
    """`f` relative to the repository root when inside it."""
    f = Path(f)
    try:
        return str(f.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(f)


def log_final_read(what: str, files, path: Path | None = None) -> str:
    """Append one tab-separated line to results/rankers/final_reads.log and return it: UTC time, git commit, what was
    read (the committed slice file with its md5, then `what`: the command, invocation()), the files the run wrote. Call
    it once every output file of the run exists: an empty or missing file list is an error and nothing is logged."""
    path = FINAL_LOG if path is None else Path(path)
    files = [Path(f) for f in files]
    missing = [str(f) for f in files if not f.exists()]
    if not files or missing:
        raise FileNotFoundError(f"log_final_read: every output of the run must exist before the read is logged; missing {missing or 'all'}")
    fs = final_slice_info()
    read = f"{fs['path']} (md5 {fs['md5']}) by {' '.join(what.split())}"
    line = "\t".join([time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), git_commit(), read, " ".join(rel_path(f) for f in files)])
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a") as fh:
        if new:
            fh.write("# Reads of the final slice (benchmark/frozen/final_slice_t1.txt), one per line: UTC time, git commit, what was read, "
                     "the files written (rankers/realistic.py, log_final_read)\n")
        fh.write(line + "\n")
    return line


# ------------------------------------------------------------------------------------------------------------- tables

def _cell(d: dict | None) -> str:
    if not d:
        return ""
    ci = d.get("ci95")
    return f"{d['mrr']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]" if ci else f"{d['mrr']:.4f}"


def _diff(d: dict | None) -> str:
    if not d:
        return ""
    return f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"


def markdown(r: dict, title: str = "Realistic readings") -> list[str]:
    """The headline tables of a realistic() block: MRR per set and order, the paired differences with their interval
    widths, and the expected board delta per p2B."""
    orders = list(next(iter(r["mrr"].values())).keys()) if r["mrr"] else []
    sets = [s for s in ALL_SETS if s in r["n"]] if REGROUPED_RESAMPLED in r["n"] else list(SETS)
    lab = lambda s: LABEL.get(s, s) if REGROUPED_RESAMPLED in r["n"] else s  # noqa: E731
    L = [f"**{title}** ({r['set']}). Class 1 over the molecules with a reference spectrum, class 2 over would-be A and "
         "would-be B, the regrouped would-be B (answer moved to tier B"
         + ("; counts kept, and counts resampled from a tier-B candidate" if REGROUPED_RESAMPLED in r["n"] else "") + "); MRR@25 [95 % bootstrap interval].", "",
         "| set | n | " + " | ".join(orders) + " |", "|---|---|" + "---|" * len(orders)]
    for s in sets:
        if s in r["n"]:
            L.append(f"| {lab(s)} | {r['n'][s]} | " + " | ".join(_cell(r["mrr"].get(s, {}).get(o)) for o in orders) + " |")
    if r["paired"]:
        L += ["", "| paired difference | " + " | ".join(lab(s) for s in sets) + " |", "|---|" + "---|" * len(sets)]
        for k, p in r["paired"].items():
            L.append(f"| {k} | " + " | ".join(_diff(p.get(s)) for s in sets) + " |")
        L += ["", "| 95 % interval width | " + " | ".join(f"{lab(s)} (n)" for s in sets) + " |", "|---|" + "---|" * len(sets)]
        for k, p in r["paired"].items():
            L.append(f"| {k} | " + " | ".join(f"{p[s]['width']:.4f} ({p[s]['n']})" if s in p else "" for s in sets) + " |")
        sh = r["shares"]
        two = "expected_board_mean" in r
        L += ["", f"Expected board delta, p1 {sh['p1']} × class 1 (refs >= 1) + p2A {sh['p2A']} × class 2 (would-be A) + p2B × regrouped "
              "class 2, class 3 at 0 [joint bootstrap 95 % interval]"
              + ("; the regrouped term is the mean of the two regrouped tables (the headline), then each table alone:" if two else ":"), "",
              "| expected board delta | " + " | ".join(f"p2B {p:g}" for p in sh["p2B"]) + " |", "|---|" + "---|" * len(sh["p2B"])]
        blocks = [("expected_board_mean", " (mean of the two)"), ("expected_board", " (counts kept)"), ("expected_board_resampled", " (counts resampled)")] if two \
            else [("expected_board", "")]
        for key, tag in blocks:
            for k, b in r[key].items():
                L.append(f"| {k}{tag} | " + " | ".join((f"{b[f'{p:g}']['delta']:+.4f} [{b[f'{p:g}']['ci95'][0]:+.4f}, {b[f'{p:g}']['ci95'][1]:+.4f}]"
                                                        if b.get(f"{p:g}") else "") for p in sh["p2B"]) + " |")
    return L
