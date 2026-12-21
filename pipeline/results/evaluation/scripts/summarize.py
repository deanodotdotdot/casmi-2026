"""The committed record of an evaluation build: concise counts, reconciliation, overlaps, splits and validation, read
from a sealed build and its validation report (pipeline/results/evaluation/README.md).

  /home/dean/mass-spec/.venv/bin/python -I pipeline/results/evaluation/scripts/summarize.py \
        --build build/evaluation/_builds/<hash>.json --validation build/evaluation/_validation/<hash>/report.json \
        --out pipeline/results/evaluation/<date>_<hash>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run as a script under `python -I`

import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import DATASETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", required=True)
    ap.add_argument("--validation", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        ap.error("output exists; committed records are not overwritten")
    build = json.loads(Path(a.build).read_text())
    val = json.loads(Path(a.validation).read_text())
    g = Path(build["global_dir"])
    overlap = json.loads((g / "overlap.json").read_text())
    datasets = {}
    for d in DATASETS:
        p = Path(build["dataset_dirs"][d])
        s = json.loads((p / "summary.json").read_text())
        pop = pq.read_table(p / "population.parquet").to_pandas()
        enr = pop[pop["enrollment_status"] == "enrolled"]
        datasets[d] = {k: s[k] for k in ("report_name", "definition_hash", "role", "source_records", "source_records_by_adapter",
                                         "record_census_status", "challenge_rows", "challenge_census_status", "cases_by_status",
                                         "enrolled_primary", "enrolled_label_uncertain", "excluded_reasons", "acquisitions_attached",
                                         "acquisitions_in_case_pools", "acquisitions_usable", "export_copies_collapsed", "query_failures",
                                         "views", "subsets", "adduct_condition", "precursor_origins_in_pools", "adduct_origins_in_pools",
                                         "folds", "structure_availability")}
        for k in ("gnps_chemistry_groups", "ms1_extraction_status", "by_acquisition_group", "key_row_matching", "by_challenge_subgroup",
                  "duplicates_collapsed_by_evidence"):
            if k in s:
                datasets[d][k] = s[k]
        datasets[d]["mass_bands"] = dict(Counter(enr["mass_band"]))
        datasets[d]["median_mass"] = float(enr["exact_mass"].median()) if len(enr) else None
        datasets[d]["primary_source_studies"] = dict(Counter(enr["ordinary_bundle"].fillna("none").str.split("|").str[0]))
        datasets[d]["target_references_surviving_median"] = float(enr["n_target_references_surviving"].median()) if len(enr) else None
    rec = {"build_hash": build["build_hash"], "created_utc": build["created_utc"], "git": build["git"],
           "definitions": build["definitions"], "global_hash": build["global_hash"], "dataset_dirs": build["dataset_dirs"],
           "inputs": {k: {"path": v["path"], "sha256": v["sha256"], "bytes": v["bytes"]} for k, v in build["inputs"].items()},
           "protected": build["protected"], "timings": build["timings"], "runtime": build["runtime"], "datasets": datasets,
           "corpus_overlap_enrolled": overlap["corpus_overlap_enrolled"], "pairwise_enrolled_identity_groups": overlap["pairwise_enrolled_identity_groups"],
           "pairwise_census_identity_groups_after_protected": overlap["pairwise_census_identity_groups_after_protected"],
           "census_reconciliation": overlap["census_reconciliation"],
           "protected_exclusion": json.loads((g / "protected_exclusion.json").read_text()),
           "scaffold_report": json.loads((g / "scaffold_report.json").read_text()),
           "fold_report": json.loads((g / "fold_report.json").read_text()),
           "validation": val}
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str) + "\n")
    (out / "inputs.json").write_text(json.dumps({k: v["path"] for k, v in build["inputs"].items()}, indent=1, sort_keys=True) + "\n")
    print(out / "summary.json")


if __name__ == "__main__":
    main()
