"""Bar G of the design note's first experiment: tier 1's time, measured on 4 CPUs and projected to the hidden test.

  .venv/bin/python -I pipeline/results/isomer_rank/scripts/timing_tier1.py [--cpus 0,1,2,3]

Pins this process, and so the fingerprint workers it spawns, to four CPUs (os.sched_setaffinity, what `taskset -c 0-3`
does), and runs tier 1's term (pipeline/isomer_rank/contrastive.py: loading the checkpoint, embedding the query spectra,
fingerprinting and embedding every distinct candidate, the cosines) with 4 torch threads and 4 fingerprint processes on
the test-like slice's 188 molecules: their tier-1 candidates (build/formula_to_isomer/tier1/formula_to_isomer) and
query spectra (build/benchmark/tier1_queries.parquet, only those molecules read; the set labels through
pipeline/isomer_rank/recall.py, which leaves the held-out slice out). Nothing else runs in the process; the box is
shared, and its load is recorded.

The projection is the design note's: 400 molecules, 1,500 spectra and 2.27 M candidates (a mean 5,676 a molecule, the
test-like slice's), each distinct key embedded once at the test-like slice's share of distinct keys. Twice: at this
box's measured rates, and at Kaggle's speed, from the archive's own runs of the same arithmetic (the same model, the
same fingerprints, bit for bit) on Kaggle's 4 CPUs: 192 to 243 s for 1,213 spectra, and 1,001 to 1,102 s for
2,793,335 rows fingerprinted and embedded (legacy-pipeline/results/kaggle/README.md, v4, v6 and v8). The three stages
before this one and the library take 100 s on Kaggle in all (the tier-0 notebook, pipeline/deploy/README.md), added on
top. Writes pipeline/results/isomer_rank/timing_tier1.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))  # run as a script under `python -I`

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import RESULTS, recall  # noqa: E402

KAGGLE = {"spectra_s_per_spectrum": [192 / 1213, 243 / 1213], "candidates_ms_per_row": [1001 / 2793.335, 1102 / 2793.335],
          "source": "legacy-pipeline/results/kaggle/README.md: v4 (192 s spectra; 511 s fingerprints + 490 s encoder), v6 (241 s; 511 + 575 s), "
                    "v8 (240 s; 556 + 546 s) for 1,213 spectra and 2,793,335 rows, and v16-v17 (200-243 s of spectra)"}
TARGET = {"molecules": 400, "spectra": 1500, "candidates": 2_270_000}
OTHER_STAGES_KAGGLE_S = 100  # the tier-0 notebook on Kaggle, the three stages, the library and the copies (pipeline/deploy/README.md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cpus", default="0,1,2,3")
    a = ap.parse_args()
    cpus = [int(x) for x in a.cpus.split(",")]
    os.sched_setaffinity(0, cpus)
    from pipeline.isomer_rank import contrastive, stage
    load_before = os.getloadavg()
    ans = recall.answers(1)
    ids = sorted(ans[ans.set == "tier1_test_like"].molecule_id)
    t = pq.read_table(recall.candidates_dir(1) / "candidates.parquet", columns=["molecule_id", "key", "smiles"], filters=[("molecule_id", "in", ids)])
    mol = pc.index_in(t.column("molecule_id"), value_set=pa.array(ids, pa.string())).to_numpy().astype(np.int64)
    ki = pc.dictionary_encode(t.column("key").combine_chunks().cast(pa.string())).indices.to_numpy().astype(np.int64)
    first = np.zeros(int(ki.max()) + 1, np.int64)
    first[ki[::-1]] = np.arange(len(ki))[::-1]
    smiles = t.column("smiles").combine_chunks().cast(pa.string()).take(pa.array(first))
    spec = stage.read_spectra(recall.queries_path(1), ids, ranker_columns=True)
    t0 = time.time()
    r = contrastive.Ranker(threads=len(cpus), log=lambda *x: None)
    t_load = time.time() - t0
    res = contrastive.cosines(r, mol, ki, lambda c: smiles.take(pa.array(c)).to_pylist(), spec, len(ids), processes=len(cpus), log=print)
    tm = res["timing_s"]
    n_spec, n_rows, n_keys = int(len(spec["mol"])), int(len(mol)), int(len(first))
    cand_s = tm["total"] - tm["embed_spectra"]
    here = {"spectra_s_per_spectrum": tm["embed_spectra"] / n_spec, "candidates_ms_per_row": 1000 * cand_s / n_rows,
            "candidates_ms_per_distinct_key": 1000 * cand_s / n_keys}
    share = n_keys / n_rows
    proj_here = (t_load + TARGET["spectra"] * here["spectra_s_per_spectrum"] + TARGET["candidates"] * share * here["candidates_ms_per_distinct_key"] / 1000)
    # Kaggle: the archive's rows were each fingerprinted and embedded once (no repeats), so its rate is per distinct key
    kag = [TARGET["spectra"] * s + TARGET["candidates"] * share * c / 1000 for s, c in zip(KAGGLE["spectra_s_per_spectrum"], KAGGLE["candidates_ms_per_row"])]
    ratio = [k / here["candidates_ms_per_distinct_key"] for k in KAGGLE["candidates_ms_per_row"]]
    out = {"what": "tier 1's term timed on 4 CPUs on the test-like slice and projected (timing_tier1.py)", "cpus": cpus, "torch_threads": r.threads,
           "fingerprint_processes": len(cpus), "load_average_before": [round(x, 2) for x in load_before], "load_average_after": [round(x, 2) for x in os.getloadavg()],
           "measured": {"molecules": len(ids), "spectra": n_spec, "candidates": n_rows, "distinct_keys": n_keys, "load_checkpoint_s": round(t_load, 2),
                        "timing_s": tm, "rates": {k: round(v, 5) for k, v in here.items()}},
           "kaggle_rates_of_the_archive": KAGGLE, "kaggle_over_here_per_candidate": [round(x, 2) for x in ratio], "target": TARGET,
           "distinct_share": round(share, 4),
           "projection": {"minutes": round(proj_here / 60, 1), "minutes_at_kaggle_speed": round(max(kag) / 60, 1),
                          "minutes_at_kaggle_speed_range": [round(x / 60, 1) for x in kag],
                          "with_the_other_stages_minutes_at_kaggle_speed": round((max(kag) + OTHER_STAGES_KAGGLE_S) / 60, 1)}}
    (RESULTS / "timing_tier1.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("measured", "projection", "kaggle_over_here_per_candidate")}, indent=1))


if __name__ == "__main__":
    main()
