"""Stitch clean cohort-split Public 0.532 outputs back into exact full-dataset directories.

When large datasets (`casmi2022` 468, `gnps_boardsim_dev23` 616, `pubnp_dev04` 844) are run in
exact Kaggle competition-sized (~230-350 mol) cohorts so all 42 cells complete with zero
session-budget truncation, this script merges `submission.csv`, all 20 `stage_snapshots/*.csv`,
`frozen_candidate_evidence.parquet`, `vt_lists.json`, `pc_lists.json`, and `working_audits/`
into the full parent dataset directory in exact `sample_submission.csv` row order.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

EVAL_ROOT = Path("build/w18d_public_nb_audit/eval_sets")
PUB_ROOT = Path("build/w18d_public_nb_audit/preds/preds/public0532")

STITCH_GROUPS = [
    ("casmi2022", "raw", ["casmi2022_p1", "casmi2022_p2"]),
    ("casmi2022", "noref", ["casmi2022_p1", "casmi2022_p2"]),
    ("gnps_boardsim_dev23", "noref", ["gnps_dev23_f2", "gnps_dev23_f3"]),
    ("pubnp_dev04", "noref", ["pubnp_f23", "pubnp_f01", "pubnp_f4"]),
]


def stitch_group(parent: str, mode: str, parts: list[str]) -> None:
    part_dirs = [PUB_ROOT / f"{p}__{mode}" for p in parts]
    avail = [d for d in part_dirs if (d / "submission.csv").is_file()]
    if not avail:
        return
    # Only stitch into full parent if ALL parts are present; if partial, skip full parent (parts still score individually!)
    if len(avail) != len(parts):
        print(f"[stitch] {parent}__{mode}: only {len(avail)}/{len(parts)} parts ready ({[d.name for d in avail]}), skipping full stitch.")
        return

    out_dir = PUB_ROOT / f"{parent}__{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = pd.read_csv(EVAL_ROOT / parent / "sample_submission.csv", dtype=str)
    sample_ids = sample["molecule_id"].tolist()

    def _merge_csvs(rel_path: str) -> pd.DataFrame | None:
        dfs = []
        for d in avail:
            fp = d / rel_path
            if fp.is_file():
                dfs.append(pd.read_csv(fp, dtype=str, keep_default_na=False))
        if len(dfs) != len(avail):
            return None
        comb = pd.concat(dfs, ignore_index=True).drop_duplicates("molecule_id", keep="first")
        comb = comb.set_index("molecule_id").reindex(sample_ids).reset_index()
        assert comb["smiles"].notna().all(), f"Missing rows when stitching {parent}__{mode}/{rel_path}"
        return comb

    sub = _merge_csvs("submission.csv")
    assert sub is not None and len(sub) == len(sample_ids)
    sub.to_csv(out_dir / "submission.csv", index=False)

    # Stitch all 20 stage_snapshots/*.csv
    snap_out = out_dir / "stage_snapshots"
    snap_out.mkdir(exist_ok=True)
    snap_names = sorted({p.name for p in (avail[0] / "stage_snapshots").glob("*.csv")}) if (avail[0] / "stage_snapshots").is_dir() else []
    for sn in snap_names:
        sdf = _merge_csvs(f"stage_snapshots/{sn}")
        if sdf is not None:
            sdf.to_csv(snap_out / sn, index=False)

    # Stitch frozen_candidate_evidence.parquet
    fces = [pd.read_parquet(d / "frozen_candidate_evidence.parquet") for d in avail if (d / "frozen_candidate_evidence.parquet").is_file()]
    if len(fces) == len(avail):
        pd.concat(fces, ignore_index=True).to_parquet(out_dir / "frozen_candidate_evidence.parquet", index=False)

    # Stitch dict-keyed JSON maps (vt_lists.json, pc_lists.json, eng_lists.json)
    wa_out = out_dir / "working_audits"
    wa_out.mkdir(exist_ok=True)
    for rel, dst in (
        ("working_audits/vt_lists.json", wa_out / "vt_lists.json"),
        ("working_audits/analog_cands.json", wa_out / "analog_cands.json"),
        ("pc_lists.json", out_dir / "pc_lists.json"),
        ("eng_lists.json", out_dir / "eng_lists.json"),
    ):
        merged_dict = {}
        ok_all = True
        for d in avail:
            fp = d / rel
            if fp.is_file():
                merged_dict.update(json.loads(fp.read_text()))
            else:
                ok_all = False
        if ok_all and merged_dict:
            dst.write_text(json.dumps(merged_dict))

    # Stitch run_summary.json + per-split working_audits summary
    tot_s = 0.0
    split_summaries = {}
    for d in avail:
        if (d / "run_summary.json").is_file():
            rs = json.loads((d / "run_summary.json").read_text())
            tot_s += float(rs.get("total_seconds", 0.0))
            split_summaries[d.name] = rs
    (out_dir / "run_summary.json").write_text(json.dumps({
        "dataset": parent,
        "mode": mode,
        "stitched_from": [d.name for d in avail],
        "total_seconds": round(tot_s, 1),
        "n_molecules": len(sample_ids),
    }, indent=2) + "\n")
    print(f"[stitch] STITCHED {parent}__{mode}: {len(sample_ids)} molecules from {len(avail)} splits (total {tot_s/60:.1f} min)")


def main() -> None:
    for parent, mode, parts in STITCH_GROUPS:
        stitch_group(parent, mode, parts)


if __name__ == "__main__":
    main()
