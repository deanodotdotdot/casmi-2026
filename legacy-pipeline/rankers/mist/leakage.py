"""Which benchmark molecules each MIST checkpoint of the 2026 release (Zenodo 23303289) saw in training, and the
leakage-clean molecule lists (results/rankers/mist/README.md, "Leakage").

  .venv/bin/python -I rankers/mist/leakage.py [--data build/rankers/mist/downloads/extracted/data] [--processes 4]

A checkpoint "saw" a molecule when one of its real training or validation spectra (the release's split files, the
spectra its compact train and val caches hold; validation chose the EMA checkpoint) has that structure. The MSG
checkpoints use data/msg_all/splits/split.tsv (train and val; test and exclude were never read), the CANOPUS ones
data/canopus_all/splits/source_splits/canopus_hplus_100_0.tsv. The split files are checked against the compact caches'
names (every compact train and val row is a train or val row of the split file and the counts agree).

A benchmark molecule (both tiers' answers) counts as seen when any of these match a seen structure: its metric key
(benchmark/scorer.py: stereo removed, RDKit canonical tautomer, InChIKey first block) against the metric keys of the
seen SMILES, or its plain InChIKey first block against the seen rows' InChIKey first blocks; the union is
conservative. The synthetic spectra of the augmented checkpoints carry no structure identifiers (only packed
fingerprints): their exposure is handled by rankers/mist/synthetic_exposure.py, not here.

Outputs (build/rankers/mist/leakage/): keys.parquet (the seen SMILES' metric keys, a cache), seen_<dataset>.json and
clean_<dataset>.txt per fold set; and results/rankers/mist/leakage.json with the counts per tier.
"""
from __future__ import annotations

import os
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from benchmark.scorer import key_and_composition  # noqa: E402

OUT = ROOT / "build" / "rankers" / "mist" / "leakage"
RESULTS = ROOT / "results" / "rankers" / "mist"
BENCH = ROOT / "build" / "benchmark"
FOLDS = {  # dataset -> (labels, split file, compact cache dir)
    "msg": ("msg_all/labels.tsv", "msg_all/splits/split.tsv", "compact/msg"),
    "canopus": ("canopus_all/labels.tsv", "canopus_all/splits/source_splits/canopus_hplus_100_0.tsv", "compact/canopus"),
}
SEEN_SPLITS = ("train", "val")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def metric_keys(smiles: list[str], processes: int) -> dict[str, str | None]:
    """{smiles: metric key} through a cache under build/rankers/mist/leakage (never the benchmark's shared cache)."""
    path = OUT / "keys.parquet"
    cache = {}
    if path.exists():
        c = pd.read_parquet(path)
        cache = dict(zip(c["smiles"], c["key"]))
    todo = sorted({s for s in smiles if s not in cache})
    if todo:
        log(f"metric keys of {len(todo):,} SMILES on {processes} processes")
        with get_context("spawn").Pool(processes) as pool:
            new = pool.map(key_and_composition, todo, chunksize=200)
        cache.update({s: k for s, (k, _) in zip(todo, new)})
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"smiles": list(cache), "key": list(cache.values())}).to_parquet(path, index=False)
    return {s: cache[s] for s in smiles}


def seen_structures(data: Path, name: str, processes: int) -> dict:
    labels_rel, split_rel, compact_rel = FOLDS[name]
    labels = pd.read_csv(data / labels_rel, sep="\t", dtype=str)
    split = pd.read_csv(data / split_rel, sep="\t", dtype=str)
    if list(split.columns) != ["name", "split"]:
        raise ValueError(f"{split_rel}: unexpected columns {list(split.columns)}")
    check, compact_ids = {}, set()
    for sp in SEEN_SPLITS:  # the compact cache of each seen split holds exactly the split file's rows of that split
        part = data / compact_rel / sp / "part_00000"
        raw = np.load(part / "names.npy", allow_pickle=False).astype(str)
        names = {n.split("_collision")[0] for n in raw}  # MSG's compact rows are '<spec>_collision <energy>'
        compact_ids |= set(np.load(part / "structure_ids.npy", allow_pickle=False).astype(str))
        want = set(split.loc[split["split"] == sp, "name"])
        check[sp] = {"compact_rows": len(raw), "compact_spectra": len(names), "split_rows": len(want), "compact_subset_of_split": names <= want}
        if not names <= want:
            raise ValueError(f"{name} {sp}: compact rows outside the split file's {sp} rows")
    seen_names = set(split.loc[split["split"].isin(SEEN_SPLITS), "name"])
    rows = labels[labels["spec"].isin(seen_names)]
    missing = seen_names - set(rows["spec"])
    if missing:
        raise ValueError(f"{name}: {len(missing)} seen spectra without labels, e.g. {sorted(missing)[:3]}")
    keys = metric_keys(rows["smiles"].tolist(), processes)
    mkeys = {k for k in keys.values() if k}
    plain = {str(k).split("-")[0][:14] for k in rows["inchikey"] if isinstance(k, str) and k}
    check["compact_structure_ids_outside_labels"] = len(compact_ids - plain)
    plain |= compact_ids  # the caches' own connectivity identifiers too (conservative)
    unparsed = sum(1 for v in keys.values() if not v)
    return {"name": name, "seen_spectra": len(rows), "seen_smiles": int(rows["smiles"].nunique()), "unparsed_smiles": unparsed,
            "metric_keys": mkeys, "plain_keys": plain, "split_counts": split["split"].value_counts().to_dict(), "compact_check": check}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(ROOT / "build" / "rankers" / "mist" / "downloads" / "extracted" / "data"))
    ap.add_argument("--processes", type=int, default=len(os.sched_getaffinity(0)))
    a = ap.parse_args()
    data = Path(a.data)
    bench = {t: pd.read_parquet(BENCH / f"tier{t}_answers.parquet", columns=["molecule_id", "molecule_key", "inchikey14", "smiles"]) for t in (1, 2)}
    doc = {"method": __doc__.split("\n\n")[1].replace("\n", " "), "sets": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FOLDS:
        s = seen_structures(data, name, a.processes)
        entry = {k: v for k, v in s.items() if k not in ("metric_keys", "plain_keys")}
        entry["distinct_metric_keys"] = len(s["metric_keys"])
        allk = s["metric_keys"] | s["plain_keys"]
        entry["tiers"] = {}
        clean_ids = []
        for t, b in bench.items():
            by_metric = b["molecule_key"].isin(s["metric_keys"]) | b["molecule_key"].isin(s["plain_keys"])
            by_plain = b["inchikey14"].isin(allk)
            seen = by_metric | by_plain
            entry["tiers"][f"tier{t}"] = {"molecules": len(b), "seen": int(seen.sum()), "clean": int((~seen).sum()),
                                          "seen_by_metric_key": int(by_metric.sum()), "seen_only_by_plain_key": int((by_plain & ~by_metric).sum())}
            clean_ids += sorted(b.loc[~seen, "molecule_id"].astype(str))
        (OUT / f"clean_{name}.txt").write_text(f"# benchmark molecules (tiers 1 and 2) that the {name} folds' train and val spectra do not contain;"
                                               f" rankers/mist/leakage.py\n" + "\n".join(clean_ids) + "\n")
        doc["sets"][name] = entry
        log(f"{name}: " + json.dumps(entry["tiers"]))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "leakage.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    log(f"wrote {RESULTS / 'leakage.json'}")


if __name__ == "__main__":
    main()
