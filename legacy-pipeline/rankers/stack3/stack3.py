"""stack3 (results/rankers/stack3/README.md; the rule results/rankers/stack3/rule.md): S1's recipe on the final30B75 tables
(table tag b75) with glacier2 and poolstruct appended, read against P (merge_rerank_combined3_regroup_top300_poolstruct).

  .venv/bin/python -I rankers/stack3/stack3.py tables       # score_tables.json: the b75 tables and the new score tables (md5, rows, molecules, seconds)
  .venv/bin/python -I rankers/stack3/stack3.py decide       # decision.{json,md}: the rule on the compare record's first pair (C against P)
  .venv/bin/python -I rankers/stack3/stack3.py dataset      # build/rankers/stack3/kaggle_dataset/ (hard links) and dataset.json
  .venv/bin/python -I rankers/stack3/stack3.py register --reason "..."   # the variant in predict/merge_params.json (adopted only)
  .venv/bin/python -I rankers/stack3/stack3.py unchanged --suffix @poolAB_s3u   # S1's and P's end-to-end lists against their references
  .venv/bin/python -I rankers/stack3/stack3.py projection   # the Kaggle time projection from P's kernel (v16) and glacier2's probe
  .venv/bin/python -I rankers/stack3/stack3.py jobs         # jobs.json: each job's seconds and peak memory; the logs copied to results/rankers/stack3/logs/

Everything reads the shared build/ and writes only under build/rankers/stack3/ and results/rankers/stack3/ (and, for
`register`, predict/). The final slice is never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # run as a script under `python -I`

import pandas as pd  # noqa: E402

from rankers.common import BUILD, MERGE_BUILD, RESULTS, ROOT, dump, git_commit, table_name  # noqa: E402

TAG = "b75"
TOP = 300
LABEL = f"combined3_regroup_top300_{TAG}_poolstruct_glacier2"
METHOD = f"merge_rerank_{LABEL}"
SCORERS = ("frag2", "glacier", "glacier2", "analogue", "poolstruct")
S1 = "merge_rerank_combined3_regroup_top300"
P = "merge_rerank_combined3_regroup_top300_poolstruct"
GLACIER2 = "merge_rerank_combined3_regroup_top300_glacier2"  # stays the last variant (tests/test_glacier2.py re-registers it byte for byte)
OWN = BUILD / "stack3"
OUT = RESULTS / "stack3"
MODELS = OWN / "models"
DATASET = OWN / "kaggle_dataset"
DATASET_SLUG = "mass-spec-ranker-b75"
CHECKPOINT = ROOT / "build" / "ranker" / "checkpoints" / "final30B75" / "best.pt"
POOL_EMBEDDINGS = ROOT / "build" / "ranker" / "pool_A_embeddings_final30B75"
DATASET_FILES = {"ranker.pt": CHECKPOINT, "pool_A_embeddings.npy": Path(f"{POOL_EMBEDDINGS}.npy"),
                 "pool_A_embeddings_keys.parquet": Path(f"{POOL_EMBEDDINGS}_keys.parquet")}
RANKER_BLOCK = {"checkpoint": f"{DATASET_SLUG}/ranker.pt", "pool_embeddings": f"{DATASET_SLUG}/pool_A_embeddings", "local": "build/rankers/stack3/kaggle_dataset",
                "tag": TAG}
NOT_A_CANDIDATE = "NOT A SUBMISSION CANDIDATE: do not submit (results/rankers/stack3/README.md)."
TABLES = (("t1", 1, False, None), ("t1_retier", 1, True, None), ("t1_retier_resample", 1, True, "resample"), ("t2", 2, False, None),
          ("t2_retier_resample", 2, True, "resample"))
NEW_SCORERS = ("poolstruct", "glacier2")


def rel(p) -> str:
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------ tables

def score_record(path: Path) -> dict:
    man = json.loads(path.with_suffix(".json").read_text())
    rec = {"path": rel(path), "md5": md5(path), "rows": man["rows"], "molecules": man["molecules"], "seconds": round(sum(man["seconds"].values()), 1),
           "processes": (man.get("scope") or {}).get("processes"), "version": man["version"], "git_commit": man["git_commit"]}
    if "scorer_timing" in man:
        rec["scorer_timing"] = man["scorer_timing"]
    if (man.get("scope") or {}).get("molecules_file"):
        rec["molecules_file"] = man["scope"]["molecules_file"]
    nan = man.get("nan_share", {})
    rec["value_share"] = {c: round(1 - v, 4) for c, v in nan.items() if c.endswith(("_cos", "_all_cos", "_neg_cos", "_k_cos", "_np", "_sa"))}
    return rec


def tables() -> dict:
    """The five b75 candidate tables and the CASMI b75 table (md5, rows, molecules) and the score tables of poolstruct and
    glacier2 on them (the manifests' rows, molecules, seconds, simulations), with the presimulation's record."""
    from rankers.casmidiag import external_spec
    doc = {"tag": TAG, "top": TOP, "candidate_tables": {}, "score_tables": {s: {} for s in NEW_SCORERS}, "git_commit": git_commit(),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    for name, tier, retier, variant in TABLES:
        path = MERGE_BUILD / f"rerank_{table_name(tier, retier, variant, TOP, TAG)}.parquet"
        d = pd.read_parquet(path, columns=["molecule_id"])
        doc["candidate_tables"][name] = {"path": rel(path), "md5": md5(path), "rows": len(d), "molecules": int(d["molecule_id"].nunique())}
        for s in NEW_SCORERS:
            doc["score_tables"][s][name] = score_record(BUILD / s / f"scores_{table_name(tier, retier, variant, TOP, TAG)}.parquet")
    spec = external_spec(f"casmi_{TAG}")
    d = pd.read_parquet(spec["table"], columns=["molecule_id"])
    doc["candidate_tables"]["casmi"] = {"path": rel(spec["table"]), "md5": md5(spec["table"]), "rows": len(d), "molecules": int(d["molecule_id"].nunique())}
    for s in NEW_SCORERS:
        doc["score_tables"][s]["casmi"] = score_record(BUILD / s / f"scores_{spec['name']}.parquet")
    pre = OWN / "presimulate.json"
    if pre.exists():
        p = json.loads(pre.read_text())
        doc["presimulate"] = {k: p[k] for k in ("pairs", "cached", "to_simulate", "by_label", "per_table", "processes", "threads", "simulate_s",
                                                "ms_per_simulation_wall", "parts_written", "recheck", "git_commit") if k in p}
    sims = {"presimulate": doc.get("presimulate", {}).get("to_simulate", 0)}
    for name, rec in doc["score_tables"]["glacier2"].items():
        sims[f"glacier2 {name}"] = (rec.get("scorer_timing") or {}).get("simulations", 0)
    doc["new_simulations"] = {**sims, "total": sum(sims.values())}
    return doc


# ------------------------------------------------------------------------------------------------------------ decide

def decide(compare_path: Path | None = None) -> dict:
    """The rule of rule.md on the compare record's first pair (C against P); rankers/b75.py's decide reads exactly the
    three conditions (the board at p2B 0.2 with the mean of the kept and resampled regrouped tables above zero with its
    interval, would-be A and class 1 at least -0.03) and every reading of the pair."""
    from rankers import b75
    path = compare_path or OUT / "compare.json"
    d = b75.decide(path)
    doc = json.loads(path.read_text())
    name, v = next(iter(doc["pairs"].items()))
    if v["b"]["label"] != P.removeprefix("merge_rerank_") or v["a"]["label"] != LABEL or v["a"].get("table_tag") != TAG:
        raise SystemExit(f"the compare's first pair is {name}, not C against P")
    amended = v.get("rule_amended")
    if amended is not None and amended["adopted"] != d["rule"]["adopted"]:
        raise SystemExit("compare's amended rule and this decision disagree")
    d["rule_source"] = "results/rankers/stack3/rule.md"
    return d


def decision_markdown(d: dict) -> str:
    def f(x):
        return f"{x['difference']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] (n {x['n']})"
    L = [f"# The rule of results/rankers/stack3/rule.md on {d['pair']}", "", f"From `{d['compare']}` (code {d['compare_git_commit']}).", "",
         "| condition | value | holds |", "|---|---|---|"]
    for k, r in d["rule"].items():
        if k == "adopted":
            continue
        val = f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]" if "delta" in r else f"{r['difference']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
        L.append(f"| {k} | {val} | {'yes' if r['holds'] else 'no'} |")
    L += ["", f"**Adopted: {'yes' if d['rule']['adopted'] else 'no'}.**", "", "| reading (C - P) | paired difference [95 %] |", "|---|---|"]
    for k, x in d["readings"].items():
        if x is None or k.startswith("board"):
            continue
        if "difference" in x:
            L.append(f"| {k} | {f(x)} |")
        else:
            for c in ("20/40/40", "class1", "class2"):
                if c in x:
                    L.append(f"| {k}, {c} | {f(x[c])} |")
    L += ["", "| expected board delta | p2B 0 | 0.1 | 0.2 | 0.3 |", "|---|---|---|---|---|"]
    for k in ("board, mean of kept and resampled", "board, kept", "board, resampled"):
        b = d["readings"].get(k)
        if b:
            L.append(f"| {k.removeprefix('board, ')} | " + " | ".join(f"{b[s]['delta']:+.4f} [{b[s]['ci95'][0]:+.4f}, {b[s]['ci95'][1]:+.4f}]" for s in ("0", "0.1", "0.2", "0.3")) + " |")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------- dataset and register

def dataset() -> dict:
    """build/rankers/stack3/kaggle_dataset/: the checkpoint final30B75 as ranker.pt and its tier-A embeddings and keys
    (hard links: the same bytes, no copy), manifest.json (sources, bytes, md5s), README.md and dataset-metadata.json.
    Not uploaded."""
    DATASET.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, src in DATASET_FILES.items():
        dst = DATASET / name
        if dst.exists():
            if os.stat(dst).st_ino != os.stat(src).st_ino:
                raise SystemExit(f"{dst} exists and is not a link of {src}")
        else:
            os.link(src, dst)
        files[name] = {"source": rel(src), "md5": md5(dst), "bytes": dst.stat().st_size, "hard_link": os.stat(dst).st_ino == os.stat(src).st_ino}
    manifest = {"slug": DATASET_SLUG, "for": METHOD, "ranker_block": RANKER_BLOCK, "files": files, "bytes": sum(f["bytes"] for f in files.values()),
                "uploaded": False, "git_commit": git_commit(), "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    (DATASET / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    lines = [f"# {DATASET_SLUG}", "",
             "The class-2 ranker `final30B75` (E2's recipe, 30 epochs, tier-B hard negatives at a share of 0.75; repository",
             "`results/ranker/README.md`, \"final30B: tier-B hard negatives\") and its precomputed tier-A structure embeddings, for the",
             f"merge variant `{METHOD}` (`predict/merge_params.json`, its `ranker` block; `results/rankers/stack3/README.md`).",
             "Private; built by `rankers/stack3/stack3.py dataset`; not uploaded.", "", "| file | source | bytes | md5 |", "|---|---|---|---|"]
    lines += [f"| `{n}` | `{f['source']}` | {f['bytes']:,} | `{f['md5']}` |" for n, f in files.items()]
    lines += ["", "The embeddings' key file carries the structure encoder's digest in its metadata; `predict.ranker.RankerScorer` refuses",
              "embeddings whose digest is not the checkpoint's.", ""]
    (DATASET / "README.md").write_text("\n".join(lines))
    (DATASET / "dataset-metadata.json").write_text(json.dumps({"title": DATASET_SLUG, "id": f"deanodotdotdot/{DATASET_SLUG}", "licenses": [{"name": "other"}]}, indent=1) + "\n")
    for n in ("manifest.json", "README.md", "dataset-metadata.json"):
        files[n] = {"md5": md5(DATASET / n), "bytes": (DATASET / n).stat().st_size}
    total = sum(f["bytes"] for f in files.values())
    return {"dir": rel(DATASET), "slug": DATASET_SLUG, "files": files, "bytes": total, "uploaded": False, "git_commit": git_commit(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def register(reason: str) -> dict:
    """predict/merge_params.json with merge_rerank_<LABEL>: P's variant (S1's settings, top 300, keep 350, GLACIER's G 100,
    the kaggle datasets mass-spec-glacier and mass-spec-analogue) with C's export (moved from build/rankers/stack3/models/
    into predict/), the extra scorers frag2 glacier glacier2 analogue poolstruct, the dataset mass-spec-ranker-b75 and
    the ranker block naming it, and a submission string that begins "NOT A SUBMISSION CANDIDATE: do not submit". Placed
    before glacier2's variant, which stays last; every other variant byte for byte as it was."""
    path = ROOT / "predict" / "merge_params.json"
    params = json.loads(path.read_text())
    cfg = json.loads(json.dumps(params["variants"][P]))
    dst = ROOT / "predict" / f"rerank_model_{LABEL}.json"
    src = MODELS / dst.name
    if not dst.exists():
        if not src.exists():
            raise SystemExit(f"{src} is missing: the stacked run's export")
        shutil.move(str(src), str(dst))
        if src.with_suffix(".xgb.json").exists():
            shutil.move(str(src.with_suffix(".xgb.json")), str(dst.with_suffix(".xgb.json")))
    meta = json.loads(dst.read_text()).get("meta", {})
    if meta.get("top") != TOP or meta.get("table_tag") != TAG or tuple(meta.get("scorers", ())) != SCORERS:
        raise SystemExit(f"{dst}: top {meta.get('top')}, tag {meta.get('table_tag')}, scorers {meta.get('scorers')}: not C")
    if not (DATASET / "ranker.pt").exists():
        raise SystemExit(f"{DATASET} is not built: rankers/stack3/stack3.py dataset")
    cfg["submission"] = (f"{NOT_A_CANDIDATE} {reason} What it is: S1's recipe, merge_rerank + frag2+glacier+analogue (rankers/README.md), trained with "
                         "tier 2's regrouped lists (resample, weight share 0.20), scope S4's first 300 and GLACIER's first 100 "
                         "(results/rankers/scope/README.md), on the ranker final30B75 (tier-B hard negatives, share 0.75; its tables tagged b75, "
                         "results/rankers/b75/README.md), with glacier2 (results/rankers/glacier2/README.md) and poolstruct "
                         f"(results/rankers/poolprior/README.md) appended; scorers {', '.join(SCORERS)}; the trees {dst.name}, md5 {md5(dst)}")
    cfg["rerank"] = {**cfg["rerank"], "model": dst.name, "extra": list(SCORERS)}
    kg = cfg["kaggle"]
    cfg["kaggle"] = {**kg, "datasets": [d for d in kg["datasets"] if d["slug"] != DATASET_SLUG] + [{"slug": DATASET_SLUG, "local": RANKER_BLOCK["local"]}]}
    cfg["ranker"] = dict(RANKER_BLOCK)
    variants = {k: v for k, v in params["variants"].items() if k not in (METHOD, GLACIER2)}
    variants[METHOD] = cfg
    if GLACIER2 in params["variants"]:
        variants[GLACIER2] = params["variants"][GLACIER2]
    params["variants"] = variants
    path.write_text(json.dumps(params, indent=2) + "\n")
    return {"variant": METHOD, "model": dst.name, "md5": md5(dst), "scorers": list(SCORERS), "ranker": cfg["ranker"], "kaggle": cfg["kaggle"],
            "submission": cfg["submission"], "git_commit": git_commit()}


# --------------------------------------------------------------------------------------------------------- unchanged

REFERENCES = {S1: "@poolAB", P: "@poolAB_pp"}  # S1: main's pre-push run (3 November); P: its own skew run (rankers-poolprior, 3 November)


def unchanged(suffix: str) -> dict:
    """S1's and P's lists of an end-to-end run of this branch's code (benchmark/baselines.py --label-suffix `suffix`, the
    two methods together) against their reference runs, molecule by molecule under every condition of tier 1."""
    from benchmark.scorer import read_submission
    from rankers.common import CONDITIONS
    sub = ROOT / "build" / "benchmark" / "submissions"
    doc = {"suffix": suffix, "methods": {}, "git_commit": git_commit()}
    ok = True
    for method, ref_suffix in REFERENCES.items():
        rec = {"reference_suffix": ref_suffix, "conditions": {}}
        for c in (*CONDITIONS, "class3"):
            new, ref = sub / f"{method}{suffix}_t1_{c}.csv", sub / f"{method}{ref_suffix}_t1_{c}.csv"
            a, b = read_submission(new), read_submission(ref)
            la = {str(m): str(g) for m, g in zip(a["molecule_id"], a["smiles"])}
            lb = {str(m): str(g) for m, g in zip(b["molecule_id"], b["smiles"])}
            differing = sorted(m for m in set(la) | set(lb) if la.get(m) != lb.get(m))
            rec["conditions"][c] = {"file": rel(new), "reference": rel(ref),
                                    "reference_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ref.stat().st_mtime)),
                                    "molecules": len(set(la) | set(lb)), "identical_lists": len(set(la) | set(lb)) - len(differing), "differing": differing[:20]}
            ok &= not differing
        doc["methods"][method] = rec
    doc["pass"] = bool(ok)
    return doc


# -------------------------------------------------------------------------------------------------------- projection

def projection() -> dict:
    """The kernel's time for C: P's measured kernel (v16: the same pipeline, scorers and scope, final30's checkpoint; the
    kernel re-embeds the query spectra and the tier-B windows with whichever checkpoint the variant names, so the
    ranker's stages cost the same) plus glacier2's extra simulations and comparisons measured by its placeholder probe
    (results/rankers/glacier2/kernel_projection.json), at v16's measured rate and at 129 ms."""
    import re
    v16 = ROOT / "results" / "kaggle" / "v16"
    g2 = json.loads((RESULTS / "glacier2" / "kernel_projection.json").read_text())
    records = json.loads((v16 / "log_records.json").read_text())
    p_total = next(r["time"] for r in records if re.search(r"\] done$", r["data"].strip()))  # Kaggle's stamp on the notebook's done line (results/kaggle/README.md)
    m = re.search(r"glacier: ([\d,]+) simulations in ([\d.]+) s \(([\d.]+) ms each\)", (v16 / "log.txt").read_text())
    p_glacier_n, p_rate = int(m.group(1).replace(",", "")), float(m.group(3)) / 1000
    extra_n = int(g2["laptop"]["simulations"]["glacier2"][0])
    compare_s = 6 * float(g2["laptop"]["glacier2_compare_s"])  # the probe's comparisons at 6 x the laptop, as glacier2's projection
    out = {"P_kernel": {"record": rel(v16), "total_s": round(p_total, 1), "glacier_simulations": p_glacier_n, "s_per_simulation": p_rate},
           "glacier2_extra": {"record": rel(RESULTS / "glacier2" / "kernel_projection.json"), "simulations": extra_n, "compare_s_kaggle": round(compare_s, 1)}}
    for name, rate in (("at_v16_rate", p_rate), ("at_129ms", 0.129)):
        extra = extra_n * rate + compare_s
        total = p_total + extra + (p_glacier_n * (rate - p_rate))
        out[name] = {"extra_s": round(extra, 1), "total_s": round(total, 1), "hours": round(total / 3600, 2)}
    out["limit_s"] = 32400.0
    out["git_commit"] = git_commit()
    return out


def jobs() -> dict:
    """Each job of build/rankers/stack3/logs/pipeline.log (rankers/stack3/run.sh): its command, seconds and exit codes, and
    from its memory trace the peak resident set of its own process tree and of every python process on the machine (other
    sessions' jobs included); the pipeline log and the traces copied byte for byte to results/rankers/stack3/logs/."""
    import re
    logs = OWN / "logs"
    starts, out = {}, {}
    for line in (logs / "pipeline.log").read_text().splitlines():
        m = re.match(r"\[(.+?)\] start (\S+): (.*)$", line)
        if m:
            starts[m.group(2)] = (m.group(1), m.group(3))
            continue
        m = re.match(r"\[(.+?)\] end (\S+) \((\d+) s\) rc=(\d+) watchdog=(\d+)$", line)
        if m:
            name = m.group(2)
            rec = {"start": starts.get(name, ("", ""))[0], "end": m.group(1), "seconds": int(m.group(3)), "rc": int(m.group(4)), "command": starts.get(name, ("", ""))[1]}
            trace = logs / f"memory_{name}.log"
            if trace.exists():
                tree = [float(x) for x in re.findall(r"\ttree ([\d.]+) GB", trace.read_text())]
                allpy = [float(x) for x in re.findall(r"all python ([\d.]+) GB", trace.read_text())]
                rec["peak_tree_gb"] = max(tree, default=None)
                rec["peak_all_python_gb"] = max(allpy, default=None)
                rec["samples"] = len(tree)
            out.setdefault(name, []).append(rec)
    dst = OUT / "logs"
    dst.mkdir(parents=True, exist_ok=True)
    for f in [logs / "pipeline.log", *sorted(logs.glob("memory_*.log"))]:
        shutil.copyfile(f, dst / f.name)
    return {"jobs": out, "logs": rel(dst), "note": "peak_tree_gb: the job's own process tree; peak_all_python_gb: every python process on the machine (5 s samples)",
            "git_commit": git_commit()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=("tables", "decide", "dataset", "register", "unchanged", "projection", "jobs"))
    ap.add_argument("--reason", default=None, help="register: why it is not a submission candidate")
    ap.add_argument("--suffix", default="@poolAB_s3u", help="unchanged: the end-to-end run's label suffix")
    a = ap.parse_args()
    if a.what == "tables":
        doc = tables()
        dump(doc, OUT / "score_tables.json")
    elif a.what == "decide":
        doc = decide()
        dump(doc, OUT / "decision.json")
        (OUT / "decision.md").write_text(decision_markdown(doc) + "\n")
        print(decision_markdown(doc))
        return
    elif a.what == "dataset":
        doc = dataset()
        dump(doc, OUT / "dataset.json")
    elif a.what == "register":
        if not a.reason:
            raise SystemExit("register needs --reason")
        doc = register(a.reason)
        dump(doc, OUT / "registered.json")
    elif a.what == "unchanged":
        doc = unchanged(a.suffix)
        dump(doc, OUT / "unchanged.json")
    elif a.what == "jobs":
        doc = jobs()
        dump(doc, OUT / "jobs.json")
    else:
        doc = projection()
        dump(doc, OUT / "kernel_projection.json")
    print(json.dumps(doc, indent=1, default=str))


if __name__ == "__main__":
    main()
