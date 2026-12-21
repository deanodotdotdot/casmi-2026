"""Step 3: Build worktree-isolated augmented `reference_plus_metasci/` and leak-free `hide_{noref,twins}`.

Writes exclusively under `build/metasci_msv000101494/`. NEVER touches `main/build/` or CASMI files.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank import reference as REF  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

WORK = OUT / "metasci_msv000101494"
METASCI_PQ = WORK / "metasci_clean.parquet"
COMBINED_AUG_PQ = WORK / "combined_plus_metasci.parquet"
REF_AUG_DIR = WORK / "reference_plus_metasci"
HIDE_AUG_DIR = WORK / "hide"
RESULTS_DIR = Path(__file__).resolve().parent
REPORT_PATH = RESULTS_DIR / "augmented_ref_report.json"

DEV_DATASETS = (
    "public_natural_products",
    "enveda_natural_products",
    "timsbench_plant_standards",
    "gnps_timstof_stress",
)


def main() -> None:
    t0 = time.time()
    assert METASCI_PQ.is_file(), f"Missing {METASCI_PQ}"

    # 1. Combine INPUTS/clean/combined.parquet + metasci_clean.parquet (read-only on INPUTS)
    meta_tbl = pq.read_table(METASCI_PQ)
    if (REF_AUG_DIR / "record.json").is_file() and COMBINED_AUG_PQ.is_file():
        ref_record = json.loads((REF_AUG_DIR / "record.json").read_text(encoding="utf-8"))
        base_rows = ref_record["counts"]["spectra"] - meta_tbl.num_rows
        aug_rows = ref_record["counts"]["spectra"]
        print(f"Reusing existing {REF_AUG_DIR} ({aug_rows:,} spectra)", flush=True)
    else:
        base_tbl = pq.read_table(INPUTS / "clean" / "combined.parquet")
        assert base_tbl.schema.equals(meta_tbl.schema), "Schema mismatch between combined.parquet and metasci_clean.parquet"

        base_obs = set(base_tbl.column("observation_key").to_pylist())
        meta_obs = set(meta_tbl.column("observation_key").to_pylist())
        overlap_obs = base_obs & meta_obs
        if overlap_obs:
            raise RuntimeError(f"observation_key collision with combined.parquet: {len(overlap_obs)}")

        aug_tbl = pa.concat_tables([base_tbl, meta_tbl], promote_options="none")
        pq.write_table(aug_tbl, COMBINED_AUG_PQ, compression="zstd")
        base_rows = base_tbl.num_rows
        aug_rows = aug_tbl.num_rows
        print(
            f"Wrote {COMBINED_AUG_PQ}: {base_rows:,} + {meta_tbl.num_rows:,} = {aug_rows:,} rows "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        # 2. Build worktree-isolated reference_plus_metasci/
        ref_record = REF.build(table=COMBINED_AUG_PQ, out=REF_AUG_DIR, key_check=5000, processes=8)
    aug_ref = REF.Reference(REF_AUG_DIR)

    # Map MetaSci molecule_key -> list of observation_keys
    meta_df = meta_tbl.select(["molecule_key", "observation_key", "adduct"]).to_pandas()
    meta_by_ik14: dict[str, list[str]] = {}
    for mk, ok in zip(meta_df["molecule_key"].astype(str), meta_df["observation_key"].astype(str)):
        meta_by_ik14.setdefault(mk, []).append(ok)
    meta_obs_indices = set(
        int(i) for i in aug_ref.spectra_of_observation_keys(meta_df["observation_key"].astype(str).tolist()) if i >= 0
    )
    assert len(meta_obs_indices) == len(meta_df), "Not all MetaSci rows found in augmented Reference"

    # 3. Build augmented hide_noref.parquet & hide_twins.parquet for all 4 dev04 datasets
    eval_idx = json.loads((INPUTS / "evaluation" / "index.json").read_text(encoding="utf-8"))
    ds_entries = eval_idx["datasets"] if "datasets" in eval_idx else eval_idx
    ds_reports: dict[str, Any] = {}

    for ds in DEV_DATASETS:
        assert "casmi" not in ds.lower()
        entry = ds_entries[ds]

        # Verify MetaSci accession MSV000101494 is completely independent of this dev04 dataset
        summary_txt = Path(entry["summary"]).read_text(encoding="utf-8")
        assert "MSV000101494" not in summary_txt and "metasci" not in summary_txt.lower(), (
            f"MSV000101494 found in {ds} summary.json!"
        )
        acq_tbl = pq.read_table(entry["acquisitions"])
        for col in acq_tbl.column_names:
            if pa.types.is_string(acq_tbl.schema.field(col).type) or pa.types.is_large_string(acq_tbl.schema.field(col).type):
                vals = acq_tbl.column(col).to_pylist()
                if any(v and ("MSV000101494" in str(v) or "metasci" in str(v).lower()) for v in vals):
                    raise RuntimeError(f"MSV000101494 found in {ds} acquisitions.{col}!")

        ans_df = pq.read_table(entry["answers"]).to_pandas()
        mid_to_ans_keys: dict[str, set[str]] = {}
        for _, r in ans_df.iterrows():
            mid = str(r["case_id"])
            ks = {str(r["metric_key"])}
            if "plain_ik14" in ans_df.columns and r["plain_ik14"]:
                ks.add(str(r["plain_ik14"]))
            mid_to_ans_keys[mid] = ks

        src_run = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        dst_dir = HIDE_AUG_DIR / ds
        dst_dir.mkdir(parents=True, exist_ok=True)

        # hide_noref: append (molecule_id, metasci_obs_key) for every MetaSci row of answer IK14
        orig_noref = pq.read_table(src_run / "hide_noref.parquet")
        add_mids: list[str] = []
        add_obs: list[str] = []
        n_mols_with_metasci_ans = 0
        for mid, ans_iks in mid_to_ans_keys.items():
            obs_set: list[str] = []
            for ak in ans_iks:
                obs_set.extend(meta_by_ik14.get(ak, ()))
            obs_unique = sorted(set(obs_set))
            if obs_unique:
                n_mols_with_metasci_ans += 1
                for ok in obs_unique:
                    add_mids.append(mid)
                    add_obs.append(ok)

        if add_mids:
            add_tbl = pa.table(
                {"molecule_id": pa.array(add_mids, pa.string()), "observation_key": pa.array(add_obs, pa.string())}
            )
            aug_noref = pa.concat_tables([orig_noref, add_tbl])
        else:
            aug_noref = orig_noref
        aug_noref_path = dst_dir / "hide_noref.parquet"
        pq.write_table(aug_noref, aug_noref_path, compression="zstd")

        # Strict zero-leakage assertion on noref
        all_mids = sorted(mid_to_ans_keys.keys())
        hidden_codes, _ = LM.read_hide(aug_noref_path, all_mids, aug_ref)
        hidden_set = set(int(c) for c in hidden_codes)
        leaked = 0
        for mi, mid in enumerate(all_mids):
            obs_list: list[str] = []
            for ak in mid_to_ans_keys[mid]:
                obs_list.extend(meta_by_ik14.get(ak, ()))
            if not obs_list:
                continue
            spec_idxs = aug_ref.spectra_of_observation_keys(sorted(set(obs_list)))
            for si in spec_idxs:
                if int(si) >= 0 and (mi * aug_ref.n + int(si)) not in hidden_set:
                    leaked += 1
        assert leaked == 0, f"LEAKAGE DETECTED in {ds} hide_noref: {leaked} MetaSci answer rows visible!"

        # hide_twins: keep MetaSci rows visible (independent lab/instrument)
        aug_twins_path = dst_dir / "hide_twins.parquet"
        shutil.copy2(src_run / "hide_twins.parquet", aug_twins_path)

        ds_reports[ds] = {
            "n_molecules": len(all_mids),
            "n_molecules_with_metasci_answer_spectra": n_mols_with_metasci_ans,
            "n_metasci_answer_rows_added_to_hide_noref": len(add_mids),
            "noref_metasci_answer_rows_visible_asserted_zero": leaked,
            "metasci_independent_of_dataset": True,
            "orig_hide_noref_rows": orig_noref.num_rows,
            "aug_hide_noref_rows": aug_noref.num_rows,
        }
        print(
            f"  [{ds}] mols={len(all_mids)}, with_metasci_ans={n_mols_with_metasci_ans}, "
            f"added_hide_noref={len(add_mids)}, leaked={leaked}",
            flush=True,
        )

    report = {
        "schema_version": "metasci_augmented_ref_report/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "base_spectra": base_rows,
        "metasci_spectra_added": meta_tbl.num_rows,
        "augmented_spectra": aug_rows,
        "augmented_keys": ref_record["counts"]["keys"],
        "reference_dir": str(REF_AUG_DIR),
        "datasets": ds_reports,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Step 3 complete in {report['elapsed_s']}s -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
