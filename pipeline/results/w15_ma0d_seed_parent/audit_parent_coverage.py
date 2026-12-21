"""Dev-only MA-0D pool inventory. Read predicates are applied by Arrow, before materialization."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pyarrow.parquet as pq
from pipeline.paths import INPUTS

DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
ALLOWED_DATASETS = DATASETS + ("gnps_timstof_stress",)
FOLDS = ["0", "1", "2", "3", "4"]
LOCKS = {"casmi_files_read": 0, "sealed_1_3_read": False, "external_check_read": False}


def load_dev_molecules(datasets=DATASETS):
    return pq.read_table(INPUTS / "dev04_cube/molecules.parquet", filters=[
        ("is_dev04", "==", True), ("fold", "in", FOLDS), ("dataset", "in", list(datasets)),
    ]).to_pandas()


def read_pool(dataset, mode, mids, condition=None):
    if dataset not in ALLOWED_DATASETS or mode not in {"noref_live", "twins_live", "noref_v3"}:
        raise ValueError("unsupported dev pool")
    path = INPUTS / "track2_reach_v2/score_cache/pools" / f"{dataset}_{mode}.parquet"
    filters = [("molecule_id", "in", sorted(mids))]
    if condition:
        filters.append(("condition", "==", condition))
    return pq.read_table(path, filters=filters).to_pandas()


def inventory(datasets=DATASETS, *, scope="dev04"):
    mols = load_dev_molecules(datasets)
    if scope == "dev_2_3":
        from pipeline.evaluation import boardsim_ac_data as BAD
        manifest = BAD.filter_manifest_by_split(BAD.build_timstof_np_expanded_manifest()[0], "dev_2_3")
        manifest = manifest.loc[manifest.in_primary_pool == True]
        pairs = set(zip(manifest.dataset.astype(str), manifest.molecule_id.astype(str)))
        mols = mols.loc[[(str(d), str(m)) in pairs for d, m in zip(mols.dataset, mols.molecule_id)]]
    report = {**LOCKS, "scope": scope, "pools": {}}
    for ds in datasets:
        mids = set(mols.loc[mols.dataset == ds, "molecule_id"].astype(str))
        if not mids:
            continue
        from pipeline.evaluation import catalog
        answers = pq.read_table(catalog.entry(ds)["answers"], columns=["case_id", "metric_key"],
            filters=[("case_id", "in", sorted(mids))]).to_pandas()
        truth = set(zip(answers.case_id.astype(str), answers.metric_key.astype(str)))
        for mode in ("noref_live", "twins_live", "noref_v3"):
            pool = read_pool(ds, mode, mids, "B")
            blank = pool.best_parent_key.fillna("").eq("")
            zero = pool.parent_modcos.fillna(0).eq(0)
            ans = pool.apply(lambda r: (str(r.molecule_id), str(r.key)) in truth, axis=1)
            report["pools"][f"{ds}/{mode}"] = {
                "queries": len(mids), "pool_rows": len(pool), "answer_rows": int(ans.sum()),
                "blank_parent_rows": int(blank.sum()), "blank_parent_answer_rows": int((blank & ans).sum()),
                "zero_modcos_rows": int(zero.sum()), "zero_modcos_answer_rows": int((zero & ans).sum()),
                "attributed_parent_fraction": float((~blank).mean()),
                "measured_parent_coverage": None,
                "note": "A nonblank parent key is attribution, not proof of a permitted measured spectrum.",
            }
    return report


if __name__ == "__main__":
    import argparse
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=("dev04", "dev_2_3"), default="dev04")
    args = ap.parse_args()
    report = inventory(ALLOWED_DATASETS, scope=args.scope)
    dest = Path(__file__).with_name("initial_inventory.json" if args.scope == "dev04" else "initial_inventory_dev_2_3.json")
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
