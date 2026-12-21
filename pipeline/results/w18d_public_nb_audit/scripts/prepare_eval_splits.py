"""Create clean, deterministic competition-sized (~230-350 mol) cohort splits for large eval sets.

Public 0.532 enforces Kaggle 9h session cutoffs (`ANALOG_END_HOURS=7.25h`, `ICE_BUDGET=5400s`,
`NEON17_END_HOURS=8.75h`, `C2_ABORT_H=8.90h`) and `c2a cap=15` engineered for the ~400-molecule
hidden test set. Splitting 468-844 molecule evaluation datasets along natural official folds (or
two deterministic stratified halves for CASMI 2022) ensures ALL 42 cells execute cleanly with
ZERO budget truncation while preserving exact ~230-350 molecule competition cohort scale.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

EVAL_ROOT = Path("build/w18d_public_nb_audit/eval_sets")
CASMI22_UNSEEN = Path("/home/dean/mass-spec/build/evaluation/casmi2022_transfer/8a1062adb114550b/subsets/absent_from_train_and_reference.parquet")


def write_subset_bundle(src_name: str, dst_name: str, keep_ids: list[str]) -> None:
    src = EVAL_ROOT / src_name
    dst = EVAL_ROOT / dst_name
    dst.mkdir(parents=True, exist_ok=True)
    keep_set = set(keep_ids)

    sample = pd.read_csv(src / "sample_submission.csv", dtype=str)
    sub_sample = sample[sample["molecule_id"].isin(keep_set)].reset_index(drop=True)
    sub_sample.to_csv(dst / "sample_submission.csv", index=False)

    test = pd.read_parquet(src / "test.parquet")
    sub_test = test[test["molecule_id"].astype(str).isin(keep_set)].reset_index(drop=True)
    sub_test.to_parquet(dst / "test.parquet", index=False)

    gt = pd.read_parquet(src / "ground_truth.parquet")
    sub_gt = gt[gt["molecule_id"].astype(str).isin(keep_set)].reset_index(drop=True)
    sub_gt.to_parquet(dst / "ground_truth.parquet", index=False)

    # Preserve exact full-dataset eval_keys.txt so noref masking is 100% consistent across halves
    (dst / "eval_keys.txt").write_text((src / "eval_keys.txt").read_text())

    for hide_fn in ("hide_noref.parquet", "hide_twins.parquet"):
        hp = src / hide_fn
        if hp.is_file():
            hd = pd.read_parquet(hp)
            hd[hd["molecule_id"].astype(str).isin(keep_set)].to_parquet(dst / hide_fn, index=False)

    meta = {
        "parent_dataset": src_name,
        "split_name": dst_name,
        "n_molecules": int(len(sub_sample)),
        "n_scans": int(len(sub_test)),
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {dst_name:24s}: mols={len(sub_sample):4d}, scans={len(sub_test):5d}")


def main() -> None:
    # 1. CASMI 2022 (468 mols) -> 2 deterministic stratified halves (234 + 234)
    c22_s = pd.read_csv(EVAL_ROOT / "casmi2022" / "sample_submission.csv", dtype=str)
    c22_gt = pd.read_parquet(EVAL_ROOT / "casmi2022" / "ground_truth.parquet")
    unseen = set(pd.read_parquet(CASMI22_UNSEEN)["case_id"].astype(str)) if CASMI22_UNSEEN.is_file() else set()
    # Deterministic stratification by (unseen, exact_mass) alternating even/odd
    m_map = c22_gt.drop_duplicates("molecule_id").set_index("molecule_id")
    ordered = sorted(
        c22_s["molecule_id"].tolist(),
        key=lambda m: (
            0 if m in unseen else 1,
            float(m_map.loc[m, "exact_mass"]) if (m in m_map.index and pd.notna(m_map.loc[m, "exact_mass"])) else 0.0,
            m,
        ),
    )
    p1 = ordered[0::2]
    p2 = ordered[1::2]
    assert len(p1) + len(p2) == len(c22_s) and not (set(p1) & set(p2))
    write_subset_bundle("casmi2022", "casmi2022_p1", p1)
    write_subset_bundle("casmi2022", "casmi2022_p2", p2)

    # 2. GNPS BoardSim dev_2_3 (616 mols) -> official fold 2 (319) + fold 3 exclusive (297)
    g_s = pd.read_csv(EVAL_ROOT / "gnps_boardsim_dev23" / "sample_submission.csv", dtype=str)
    g_gt = pd.read_parquet(EVAL_ROOT / "gnps_boardsim_dev23" / "ground_truth.parquet")
    f_of = g_gt.drop_duplicates("molecule_id").set_index("molecule_id")["fold"].astype(str).to_dict()
    gf2 = [m for m in g_s["molecule_id"] if f_of.get(m) == "2"]
    gf3 = [m for m in g_s["molecule_id"] if m not in set(gf2)]
    assert len(gf2) + len(gf3) == len(g_s) and not (set(gf2) & set(gf3))
    write_subset_bundle("gnps_boardsim_dev23", "gnps_dev23_f2", gf2)
    write_subset_bundle("gnps_boardsim_dev23", "gnps_dev23_f3", gf3)

    # 3. Public NP dev04 (844 mols) -> official folds 2+3 (349), folds 0+1 (354), fold 4 (141 exclusive)
    p_s = pd.read_csv(EVAL_ROOT / "pubnp_dev04" / "sample_submission.csv", dtype=str)
    p_gt = pd.read_parquet(EVAL_ROOT / "pubnp_dev04" / "ground_truth.parquet")
    pf_of = p_gt.drop_duplicates("molecule_id").set_index("molecule_id")["fold"].astype(str).to_dict()
    pf23 = [m for m in p_s["molecule_id"] if pf_of.get(m) in ("2", "3")]
    pf01 = [m for m in p_s["molecule_id"] if pf_of.get(m) in ("0", "1") and m not in set(pf23)]
    pf4 = [m for m in p_s["molecule_id"] if m not in set(pf23) and m not in set(pf01)]
    assert len(pf23) + len(pf01) + len(pf4) == len(p_s)
    write_subset_bundle("pubnp_dev04", "pubnp_f23", pf23)
    write_subset_bundle("pubnp_dev04", "pubnp_f01", pf01)
    write_subset_bundle("pubnp_dev04", "pubnp_f4", pf4)


if __name__ == "__main__":
    main()
