"""Prepare all 7 standardized competition-format evaluation datasets for Wave 18D audit.

Builds exact competition-schema `test.parquet` + `sample_submission.csv` + ground-truth
`ground_truth.parquet` + `hide_noref.parquet` + `hide_twins.parquet` + `eval_keys.txt`
under `build/w18d_public_nb_audit/eval_sets/<name>/`.

Read-only diagnostic preparation only: NEVER trains, fits, or tunes on any evaluation
or CASMI dataset, and never touches `legacy-pipeline/benchmark/frozen/final_slice_t1.txt`
for training or tuning.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

MAIN_BUILD = Path("/home/dean/mass-spec/build")
EVAL_INDEX = MAIN_BUILD / "evaluation" / "index.json"
EVAL_RUNS = MAIN_BUILD / "evaluation_runs"
BOARDSIM_MANIFEST = MAIN_BUILD / "eval_boardsim_ac" / "timstof_np_expanded.parquet"
DEV04_MOLS = MAIN_BUILD / "dev04_cube" / "molecules.parquet"
METASCI_PARQUET = MAIN_BUILD / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
COMP_TEST = Path("/home/dean/mass-spec/data/competition/test.parquet")
OUT_ROOT = Path("build/w18d_public_nb_audit/eval_sets")

TEST_SCHEMA = pa.schema(
    [
        ("molecule_id", pa.large_string()),
        ("spectrum_id", pa.large_string()),
        ("ms2_mzs", pa.list_(pa.float64())),
        ("ms2_normalized_intensities", pa.list_(pa.float64())),
        ("base_peak_intensity", pa.float64()),
        ("adduct", pa.large_string()),
        ("ionization_mode", pa.large_string()),
        ("instrument_type", pa.large_string()),
        ("precursor_mz", pa.float64()),
        ("collision_energy_orig", pa.large_string()),
        ("collision_energy_ev", pa.list_(pa.float64())),
        ("collision_energy_orig_units", pa.large_string()),
    ]
)


def _to_list_or_none(v) -> list[float] | None:
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    arr = np.asarray(v, dtype=np.float64).ravel()
    if len(arr) == 0:
        return None
    return [float(x) for x in arr]


def _to_str_or_none(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    s = str(v)
    return None if s in ("", "nan", "None") else s


def write_comp_test_parquet(df: pd.DataFrame, out_path: Path) -> None:
    cols = {
        "molecule_id": [str(x) for x in df["molecule_id"].tolist()],
        "spectrum_id": [str(x) for x in df["spectrum_id"].tolist()],
        "ms2_mzs": [[float(x) for x in np.asarray(v, dtype=np.float64).ravel()] for v in df["ms2_mzs"].tolist()],
        "ms2_normalized_intensities": [
            [float(x) for x in np.asarray(v, dtype=np.float64).ravel()]
            for v in df["ms2_normalized_intensities"].tolist()
        ],
        "base_peak_intensity": [
            None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)
            for v in df["base_peak_intensity"].tolist()
        ],
        "adduct": [_to_str_or_none(v) for v in df["adduct"].tolist()],
        "ionization_mode": [_to_str_or_none(v) for v in df["ionization_mode"].tolist()],
        "instrument_type": [_to_str_or_none(v) for v in df["instrument_type"].tolist()],
        "precursor_mz": [float(v) for v in df["precursor_mz"].tolist()],
        "collision_energy_orig": [_to_str_or_none(v) for v in df["collision_energy_orig"].tolist()],
        "collision_energy_ev": [_to_list_or_none(v) for v in df["collision_energy_ev"].tolist()],
        "collision_energy_orig_units": [_to_str_or_none(v) for v in df["collision_energy_orig_units"].tolist()],
    }
    table = pa.table(cols, schema=TEST_SCHEMA)
    pq.write_table(table, out_path)


def _export_eval_bundle(
    name: str,
    q_df: pd.DataFrame,
    ans_df: pd.DataFrame,
    sol_ids: list[str],
    hide_noref_src: Path | None,
    hide_twins_src: Path | None,
    meta_extra: dict | None = None,
) -> dict:
    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Filter queries to sol_ids if subset
    sol_set = set(sol_ids)
    q_sub = q_df[q_df["molecule_id"].isin(sol_set)].copy().reset_index(drop=True)
    write_comp_test_parquet(q_sub, out_dir / "test.parquet")

    # Sample submission with exact ordered molecule_ids (matching solution / denominator)
    sample_df = pd.DataFrame({"molecule_id": sol_ids, "smiles": ["C"] * len(sol_ids)})
    sample_df.to_csv(out_dir / "sample_submission.csv", index=False)

    # Ground truth parquet
    ans_sub = ans_df[ans_df["molecule_id"].isin(sol_set)].copy().reset_index(drop=True)
    ans_sub.to_parquet(out_dir / "ground_truth.parquet", index=False)

    # Collect all plain_ik14 and metric_key strings for strict de-leaking
    keys = set()
    for col in ("metric_key", "plain_ik14", "accepted_keys_csv"):
        if col in ans_sub.columns:
            for val in ans_sub[col].dropna():
                for part in str(val).split(","):
                    part = part.strip()
                    if part:
                        keys.add(part)
    (out_dir / "eval_keys.txt").write_text("\n".join(sorted(keys)) + "\n")

    # Copy/filter hide files if present
    hide_info = {}
    for label, src in (("hide_noref", hide_noref_src), ("hide_twins", hide_twins_src)):
        if src is not None and src.is_file():
            hdf = pd.read_parquet(src)
            hsub = hdf[hdf["molecule_id"].isin(sol_set)].reset_index(drop=True)
            hsub.to_parquet(out_dir / f"{label}.parquet", index=False)
            hide_info[label] = int(len(hsub))
        else:
            hide_info[label] = 0

    sig = hashlib.md5(",".join(sorted(q_sub["spectrum_id"].astype(str))).encode()).hexdigest()
    assert sig != "654e030e4173780e945252b4a5adf70b", "Collision with placeholder signature!"
    rec = {
        "name": name,
        "n_molecules_denom": len(sol_ids),
        "n_molecules_with_spectra": int(q_sub["molecule_id"].nunique()),
        "n_spectra": int(len(q_sub)),
        "n_unique_eval_keys": len(keys),
        "test_signature_md5": sig,
        "adducts": {str(k): int(v) for k, v in q_sub["adduct"].value_counts(dropna=False).items()},
        "polarities": {str(k): int(v) for k, v in q_sub["ionization_mode"].value_counts(dropna=False).items()},
        "instruments": {str(k): int(v) for k, v in q_sub["instrument_type"].value_counts(dropna=False).items()},
        "hide_rows": hide_info,
        **(meta_extra or {}),
    }
    (out_dir / "bundle_info.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def _load_eval_ds(idx: dict, ds_key: str, query_key: str = "up_to_16_spectra"):
    info = idx["datasets"][ds_key]
    q = pd.read_parquet(info["queries"][query_key])
    ans = pd.read_parquet(info["answers"])
    spl = pd.read_parquet(info["splits"])
    exp = pd.read_parquet(info["exposure"])
    sol = pd.read_csv(info["solutions"]["solution"], dtype=str)
    # Merge answers + splits + exposure on case_id -> molecule_id
    id_col = "case_id" if "case_id" in ans.columns else "molecule_id"
    ans = ans.rename(columns={id_col: "molecule_id"})
    if "case_id" in spl.columns:
        spl = spl.rename(columns={"case_id": "molecule_id"})
    if "case_id" in exp.columns:
        exp = exp.rename(columns={"case_id": "molecule_id"})
    m = ans.merge(spl[[c for c in spl.columns if c not in ans.columns or c == "molecule_id"]], on="molecule_id", how="left")
    m = m.merge(exp[[c for c in exp.columns if c not in m.columns or c == "molecule_id"]], on="molecule_id", how="left")
    sol_ids = sol["molecule_id"].astype(str).tolist()
    h_noref = EVAL_RUNS / ds_key / "up_to_3_spectra" / "hide_noref.parquet"
    h_twins = EVAL_RUNS / ds_key / "up_to_3_spectra" / "hide_twins.parquet"
    return q, m, sol_ids, h_noref, h_twins


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    idx = json.load(open(EVAL_INDEX))
    dev04_mols = pd.read_parquet(DEV04_MOLS)
    bs_df = pd.read_parquet(BOARDSIM_MANIFEST)

    summary = []

    # 1. Enveda natural products (171)
    q, m, sol_ids, hn, ht = _load_eval_ds(idx, "enveda_natural_products", "up_to_16_spectra")
    summary.append(_export_eval_bundle("enveda", q, m, sol_ids, hn, ht, {"source_ds": "enveda_natural_products"}))

    # 2. TIMS Bench plant standards (17) — conditional_adducts parity file!
    q, m, sol_ids, hn, ht = _load_eval_ds(idx, "timsbench_plant_standards", "up_to_16_spectra__conditional_adducts")
    summary.append(
        _export_eval_bundle(
            "timsbench", q, m, sol_ids, hn, ht,
            {"source_ds": "timsbench_plant_standards", "query_variant": "up_to_16_spectra__conditional_adducts"},
        )
    )

    # 3. CASMI 2022 transfer (468 primary cases, 467 with spectra) — read-only diagnostic!
    q, m, sol_ids, hn, ht = _load_eval_ds(idx, "casmi2022_transfer", "up_to_16_spectra")
    summary.append(
        _export_eval_bundle("casmi2022", q, m, sol_ids, hn, ht, {"source_ds": "casmi2022_transfer", "read_only_external": True})
    )

    # 4. CASMI 2017 (164) — conditional_adducts parity file, read-only diagnostic!
    q, m, sol_ids, hn, ht = _load_eval_ds(idx, "casmi2017", "up_to_16_spectra__conditional_adducts")
    summary.append(
        _export_eval_bundle(
            "casmi2017", q, m, sol_ids, hn, ht,
            {"source_ds": "casmi2017", "query_variant": "up_to_16_spectra__conditional_adducts", "read_only_external": True},
        )
    )

    # 5. MetaSci unseen timsTOF standards (47)
    ms_bs = bs_df[bs_df["dataset"] == "metasci_unseen_timstof"].copy().reset_index(drop=True)
    mc = pd.read_parquet(METASCI_PARQUET)
    mc_sub = mc[mc["inchikey14"].isin(set(ms_bs["primary_key"]))].copy().reset_index(drop=True)
    mc_sub["molecule_id"] = "metasci-" + mc_sub["inchikey14"].astype(str)
    mc_sub["spectrum_id"] = [f"metasci_s_{i:04d}" for i in range(len(mc_sub))]
    ms_ans = ms_bs.rename(
        columns={"primary_key": "metric_key", "primary_smiles": "answer_smiles"}
    ).copy()
    ms_ans["plain_ik14"] = ms_ans["metric_key"]
    # Also build hide_noref for MetaSci against main reference (check observation_keys later on Colab, plus masked metasci)
    summary.append(
        _export_eval_bundle(
            "metasci",
            mc_sub,
            ms_ans,
            sorted(ms_bs["molecule_id"].astype(str).tolist()),
            None,
            None,
            {"source_ds": "metasci_unseen_timstof"},
        )
    )

    # 6. Public natural products dev04 (844 mols in dev04_cube folds 0-4)
    q_pnp, m_pnp, sol_pnp, hn_pnp, ht_pnp = _load_eval_ds(idx, "public_natural_products", "up_to_16_spectra")
    pnp_dev04_ids = sorted(
        dev04_mols[(dev04_mols["dataset"] == "public_natural_products") & (dev04_mols["is_dev04"])]["molecule_id"]
        .astype(str)
        .tolist()
    )
    summary.append(
        _export_eval_bundle(
            "pubnp_dev04", q_pnp, m_pnp, pnp_dev04_ids, hn_pnp, ht_pnp,
            {"source_ds": "public_natural_products", "slice": "dev04_folds_0_4"},
        )
    )

    # 7a. GNPS timsTOF stress — BoardSim primary pool dev_2_3 (616 GNPS mols -> completes 100% of boardsim_ac dev_2_3 = 693 mols!)
    q_gnps, m_gnps, sol_gnps, hn_gnps, ht_gnps = _load_eval_ds(idx, "gnps_timstof_stress", "up_to_16_spectra")
    bs_gnps_prim = bs_df[(bs_df["dataset"] == "gnps_timstof_stress") & (bs_df["in_primary_pool"])].copy()
    gnps_dev23_ids = sorted(
        bs_gnps_prim[bs_gnps_prim["fold"].astype(str).isin(["2", "3"])]["molecule_id"].astype(str).tolist()
    )
    gnps_f014_ids = sorted(
        bs_gnps_prim[bs_gnps_prim["fold"].astype(str).isin(["0", "1", "4"])]["molecule_id"].astype(str).tolist()
    )
    summary.append(
        _export_eval_bundle(
            "gnps_boardsim_dev23", q_gnps, m_gnps, gnps_dev23_ids, hn_gnps, ht_gnps,
            {"source_ds": "gnps_timstof_stress", "slice": "boardsim_ac_primary_folds_2_3"},
        )
    )
    summary.append(
        _export_eval_bundle(
            "gnps_boardsim_f014", q_gnps, m_gnps, gnps_f014_ids, hn_gnps, ht_gnps,
            {"source_ds": "gnps_timstof_stress", "slice": "boardsim_ac_primary_folds_0_1_4"},
        )
    )

    # Verify schema matches data/competition/test.parquet exactly
    comp_schema = pq.read_schema(COMP_TEST)
    for rec in summary:
        s = pq.read_schema(OUT_ROOT / rec["name"] / "test.parquet")
        assert [(f.name, str(f.type)) for f in s] == [(f.name, str(f.type)) for f in comp_schema], (
            f"Schema mismatch in {rec['name']}: {s} vs {comp_schema}"
        )

    (OUT_ROOT / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Prepared {len(summary)} standardized evaluation bundles under {OUT_ROOT}:")
    for r in summary:
        print(
            f"  {r['name']:22s} | denom={r['n_molecules_denom']:4d} | w_spec={r['n_molecules_with_spectra']:4d} "
            f"| scans={r['n_spectra']:5d} | keys={r['n_unique_eval_keys']:4d} "
            f"| hide_noref={r['hide_rows']['hide_noref']:6d} | hide_twins={r['hide_rows']['hide_twins']:5d}"
        )


if __name__ == "__main__":
    main()
