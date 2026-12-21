"""GLACIER's leakage list (results/rankers/glacier/README.md, "Leakage"): the benchmark molecules (both tiers) whose
structure GLACIER's MassSpecGym checkpoint could have seen in training, matched on the benchmark's metric key
(benchmark/scorer.py: stereochemistry removed, RDKit's canonical tautomer, InChIKey first block), and the clean
complement written as build/rankers/glacier/clean_ids.txt.

  .venv/bin/python -I rankers/glacier/leakage.py --labels build/rankers/glacier/downloads/msg_all_extracted/data/msg_all/labels.tsv \
      --splits build/rankers/glacier/downloads/msg_all_extracted/data/msg_all/splits/split.tsv --exclude-splits train val test

MassSpecGym's labels (one row per spectrum: spec, smiles, inchikey) and split table (name, split) come from Zenodo
record 23303289's msg_all.tar.gz (MIT), read as text. `--exclude-splits` names the splits whose molecules count as
seen; the default is every split (train, val and test), the conservative superset, because the checkpoint does not
record which folds trained it. A benchmark molecule is unclean when its metric key equals the metric key of a
MassSpecGym SMILES of those splits, or (a belt-and-braces addition) its own InChIKey first block equals one of
MassSpecGym's. The counts go to results/rankers/glacier/leakage.json.
"""
from __future__ import annotations

import os
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))  # run as a script under `python -I`

import pandas as pd  # noqa: E402

from rankers.common import BENCH_BUILD, BUILD, RESULTS, dump, git_commit, log  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--exclude-splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    ap.add_argument("--out", default=str(BUILD / "glacier" / "clean_ids.txt"))
    a = ap.parse_args()
    from benchmark.scorer import key_and_composition
    t0 = time.time()
    lab = pd.read_csv(a.labels, sep="\t", dtype=str, usecols=["spec", "smiles", "inchikey"])
    spl = pd.read_csv(a.splits, sep="\t", dtype=str)
    lab = lab.merge(spl.rename(columns={"name": "spec"}), on="spec", how="left")
    lab["split"] = lab["split"].fillna("unlisted")
    seen = lab[lab["split"].isin(a.exclude_splits) | (lab["split"] == "unlisted")]
    smiles = sorted(set(seen["smiles"].dropna()))
    log(f"MassSpecGym: {len(lab):,} spectra, {lab['smiles'].nunique():,} SMILES; splits {lab['split'].value_counts().to_dict()}; "
        f"{len(smiles):,} SMILES in {a.exclude_splits} (+ unlisted)")
    if a.processes > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.processes) as pool:
            res = pool.map(key_and_composition, smiles, chunksize=200)
    else:
        res = [key_and_composition(s) for s in smiles]
    msg_keys = {k for k, _ in res if k}
    msg_ik = set(seen["inchikey"].dropna().str[:14])
    unparsed = sum(k is None for k, _ in res)
    log(f"{len(msg_keys):,} metric keys ({unparsed} SMILES unparsed), {len(msg_ik):,} InChIKey first blocks ({time.time() - t0:.0f} s)")
    doc = {"labels": a.labels, "splits_file": a.splits, "exclude_splits": a.exclude_splits, "msg_spectra": len(lab),
           "msg_spectra_by_split": lab["split"].value_counts().to_dict(), "msg_smiles_seen": len(smiles), "msg_metric_keys": len(msg_keys),
           "msg_inchikey_blocks": len(msg_ik), "msg_smiles_unparsed": unparsed, "git_commit": git_commit(), "tiers": {}}
    clean = []
    for tier in (1, 2):
        ans = pd.read_parquet(BENCH_BUILD / f"tier{tier}_answers.parquet", columns=["molecule_id", "molecule_key", "inchikey14"])
        ans["molecule_id"] = ans["molecule_id"].astype(str)
        by_key = ans["molecule_key"].isin(msg_keys)
        by_ik = ans["inchikey14"].isin(msg_ik)
        unclean = by_key | by_ik
        doc["tiers"][f"tier{tier}"] = {"molecules": len(ans), "unclean_metric_key": int(by_key.sum()), "unclean_inchikey_only": int((by_ik & ~by_key).sum()),
                                      "unclean": int(unclean.sum()), "clean": int((~unclean).sum())}
        clean += sorted(ans.loc[~unclean, "molecule_id"])
        log(f"tier {tier}: {doc['tiers'][f'tier{tier}']}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    head = [f"# GLACIER-clean benchmark molecules (tiers 1 and 2), written by rankers/glacier/leakage.py at {git_commit()}",
            f"# Unclean: the answer's metric key (benchmark/scorer.py) equals that of a MassSpecGym SMILES of the splits {a.exclude_splits}",
            "# (msg_all.tar.gz of Zenodo 23303289: labels.tsv and splits/split.tsv), or its InChIKey first block equals one of theirs.",
            f"# tier 1: {doc['tiers']['tier1']['clean']} clean of {doc['tiers']['tier1']['molecules']}; tier 2: {doc['tiers']['tier2']['clean']} clean of "
            f"{doc['tiers']['tier2']['molecules']}"]
    out.write_text("\n".join(head + clean) + "\n")
    doc["clean_ids"] = str(out)
    dump(doc, RESULTS / "glacier" / "leakage.json")
    log(f"wrote {out} ({len(clean):,} ids)")


if __name__ == "__main__":
    main()
