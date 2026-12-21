"""The placeholder-subset checks of gap-final (results/gap/final/README.md):

  make      build/gap_final/subset_40.parquet by rankers/perf/serve.py's rule (numpy default_rng(0), 40 of the
            placeholder's 400 molecules); its sha256 must equal the one results/rankers/class3_ab/subset.json records
  record    results/gap/final/subset.json from the runs of subset_run.sh (build/gap_final/runs/<label>/): the champion's
            file against the sha256 that record gives for it (the champion's lists unchanged), and the new variant's
            crash check: a valid submission with a list for each of the 40 molecules; lists differing from the champion's;
            the placeholder MRR of each run over the 40 molecules (information)

  python -I rankers/gap_final/subset.py make
  sh rankers/gap_final/subset_run.sh merge_rerank_combined3_regroup_top300_poolstruct p
  sh rankers/gap_final/subset_run.sh merge_rerank_combined3_regroup_top300_poolstruct_t1 t1
  python -I rankers/gap_final/subset.py record
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

INPUT = Path(os.environ.get("MASS_SPEC_INPUT_ROOT", ROOT)).resolve()
BUILD = ROOT / "build/gap_final"
RESULTS = ROOT / "results/gap/final"
SUBSET = BUILD / "subset_40.parquet"
EARLIER = ROOT / "results/rankers/class3_ab/subset.json"   # the same subset and settings, 6 November 2026
P, T1 = "merge_rerank_combined3_regroup_top300_poolstruct", "merge_rerank_combined3_regroup_top300_poolstruct_t1"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make() -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(INPUT / "data/competition/test.parquet")
    ids = list(dict.fromkeys(t.column("molecule_id").to_pylist()))
    pick = set(np.random.default_rng(0).choice(ids, size=40, replace=False).tolist())
    mask = [m in pick for m in t.column("molecule_id").to_pylist()]
    BUILD.mkdir(parents=True, exist_ok=True)
    pq.write_table(t.filter(pa.array(mask)), SUBSET)
    want = json.loads(EARLIER.read_text())["subset"]["sha256"]
    print(f"{SUBSET}: {sum(mask)} spectra of {len(pick)} molecules; sha256 {sha(SUBSET)}; the earlier record's {want}")
    if sha(SUBSET) != want:
        raise SystemExit("the subset file differs from the earlier record's")


def record() -> None:
    import pandas as pd
    from benchmark.scorer import read_submission, score
    from deploy.kaggle import validate_submission
    earlier = json.loads(EARLIER.read_text())
    want = set(pd.read_parquet(SUBSET, columns=["molecule_id"])["molecule_id"].astype(str))
    answers = pd.read_parquet(INPUT / "build/predict/placeholder_answers.parquet")
    answers = answers[answers["molecule_id"].astype(str).isin(want)]
    assert len(answers) == len(want)
    params = json.loads((ROOT / "predict/merge_params.json").read_text())
    doc = {"subset": {"file": "build/gap_final/subset_40.parquet", "molecules": len(want), "sha256": sha(SUBSET),
                      "equals_the_earlier_records": sha(SUBSET) == earlier["subset"]["sha256"]},
           "settings": "rankers/gap_final/subset_run.sh: predict/run.py, --processes 24, --threads 4, GLACIER_WORKERS=6x4, an empty GLACIER cache per run",
           "variant": params["variants"].get(T1), "runs": {}}
    lists = {}
    for label, method in (("p", P), ("t1", T1)):
        d = BUILD / "runs" / label
        sub = pd.read_csv(d / "submission.csv", dtype=str)
        rec = json.loads((d / "wall.json").read_text())
        assert rec["method"] == method
        s, _ = score(read_submission(d / "submission.csv"), answers, slices=())
        guesses = sub["smiles"].map(lambda x: len([g for g in x.split(";") if g.strip()]))
        rec.update({"sha256": sha(d / "submission.csv"), "valid_molecules": validate_submission(d / "submission.csv"),
                    "all_subset_molecules": set(sub["molecule_id"]) == want, "guesses_min": int(guesses.min()), "guesses_max": int(guesses.max()),
                    "placeholder_over_the_40": {k: (round(float(s[k]), 5) if isinstance(s[k], float) else s[k]) for k in ("n", "mrr", "hit@1", "hit@25")}})
        doc["runs"][label] = rec
        lists[label] = sub.set_index("molecule_id")["smiles"]
    earlier_p = earlier["runs"]["p_main48479bf"]["sha256"]
    doc["p_unchanged"] = {"sha256_here": doc["runs"]["p"]["sha256"], "sha256_earlier_record": earlier_p,
                          "identical": doc["runs"]["p"]["sha256"] == earlier_p,
                          "earlier_record": "results/rankers/class3_ab/subset.json, runs.p_main48479bf (main at 48479bf, the same subset and settings)"}
    a, b = lists["t1"], lists["p"]
    doc["t1_completes"] = bool(doc["runs"]["t1"]["valid_molecules"] == len(want) and doc["runs"]["t1"]["all_subset_molecules"])
    doc["t1_lists_differing_from_p"] = int(sum(a[m] != b[m] for m in a.index))
    doc["t1_first_guess_differing_from_p"] = int(sum(a[m].split(";")[0] != b[m].split(";")[0] for m in a.index))
    doc["model_sha256"] = sha(ROOT / "predict" / params["variants"][T1]["rerank"]["model"]) if params["variants"].get(T1) else None
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "subset.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "variant"}, indent=1))


if __name__ == "__main__":
    {"make": make, "record": record}[sys.argv[1]]()
