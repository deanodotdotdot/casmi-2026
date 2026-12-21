"""A kernel's placeholder submission against the dry run's, list by list (results/kaggle/README.md, v15's
`kernel_vs_dry_run.json`, whose keys this reproduces): identical lists, lists differing only in order, lists with other
SMILES, how many SMILES were swapped in, the first differing rank, the first guesses, the fragmented counts of the two
runs and the placeholder scores of both files.

    .venv/bin/python -I rankers/poolprior/kernel_vs_dry_run.py --kernel results/kaggle/v16/submission.csv \
        --dry-run results/rankers/poolprior/dry_run_submission.csv --kernel-timing results/kaggle/v16/timing.json \
        --dry-run-method merge_rerank_combined3_regroup_top300_poolstruct --what "..." --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def lists(path: Path) -> dict[str, list[str]]:
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {r.molecule_id: r.smiles.split(";") if r.smiles else [] for r in df.itertuples()}


def compare(kernel: Path, dry: Path) -> dict:
    k, d = lists(kernel), lists(dry)
    assert set(k) == set(d), "the two submissions name different molecules"
    identical = differing = same_set = other = first_guess_same = 0
    swapped, first_rank = Counter(), Counter()
    for mid in k:
        a, b = k[mid], d[mid]
        if a[:1] == b[:1]:
            first_guess_same += 1
        if a == b:
            identical += 1
            continue
        differing += 1
        new = len(set(a) - set(b))
        swapped[str(new)] += 1
        if set(a) == set(b):
            same_set += 1
        else:
            other += 1
        rank = next(i + 1 for i in range(max(len(a), len(b))) if i >= len(a) or i >= len(b) or a[i] != b[i])
        first_rank[str(rank)] += 1
    return {"molecules": len(k), "lists_identical": identical, "lists_differing": differing,
            "differing_with_the_same_25_smiles": same_set, "differing_with_other_smiles": other,
            "smiles_swapped_in_per_differing_list": dict(sorted(swapped.items(), key=lambda kv: int(kv[0]))),
            "first_differing_rank_1_based": dict(sorted(first_rank.items(), key=lambda kv: int(kv[0]))),
            "first_guess_identical": first_guess_same}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True)
    ap.add_argument("--dry-run", required=True)
    ap.add_argument("--kernel-timing", default=None, help="the kernel's timing.json (its rerank.fragmented count)")
    ap.add_argument("--dry-run-method", default=None, help="the method's entry of results/kaggle/dry_run.json (its fragmented count)")
    ap.add_argument("--what", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kernel, dry = Path(a.kernel), Path(a.dry_run)
    out = {"what": a.what, "kernel_submission": str(kernel), "dry_run_submission": str(dry),
           "md5": {"kernel": hashlib.md5(kernel.read_bytes()).hexdigest(), "dry_run": hashlib.md5(dry.read_bytes()).hexdigest()}}
    out.update(compare(kernel, dry))
    frag = {}
    if a.kernel_timing:
        frag["kernel"] = json.loads(Path(a.kernel_timing).read_text())["stages_s"]["rerank"].get("fragmented")
    if a.dry_run_method:
        rec = json.loads((ROOT / "results/kaggle/dry_run.json").read_text())[a.dry_run_method]
        frag["dry_run"] = rec["stages_s"]["rerank"].get("fragmented")
    if frag:
        out["fragmented"] = frag
    from deploy.kaggle import score_placeholder
    out["placeholder"] = {"dry_run": score_placeholder(dry), "kernel": score_placeholder(kernel)}
    out["placeholder_scorer"] = "deploy.kaggle.score_placeholder (build/predict/placeholder_answers.parquet)"
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("molecules", "lists_identical", "lists_differing", "differing_with_the_same_25_smiles",
                                          "differing_with_other_smiles", "first_guess_identical", "placeholder")}))


if __name__ == "__main__":
    main()
