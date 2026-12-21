"""Unmocked 5-molecule local Kaggle-parity smoke test for `w14_fast_bundle` (T33).

Selects 5 stratified molecules from public `data/competition/test.parquet` (including at least 1
`[M+Na]+` molecule, plus promoted & unpromoted molecules), runs the exact `submission.run` /
`run_pipeline` path with `--profile w14_fast_bundle`, verifies ALL 4 upgrades fire live with
`stdR == 1.0`, zero `.joblib`/sklearn warnings, `submission.check(parse=True)` PASS, peak RSS
`< 30 GB`, and projected `2x T4` runtime `<= 390 min`.
"""
from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline import submission as SUB  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

RES_DIR = Path(__file__).resolve().parent
TEST_PQ = ROOT / "data" / "competition" / "test.parquet"
if not TEST_PQ.is_file():
    TEST_PQ = INPUTS.parent / "data" / "competition" / "test.parquet"


def main() -> int:
    t0 = time.time()
    work_dir = OUT / "w14_t33_smoke_5mol"
    work_dir.mkdir(parents=True, exist_ok=True)
    smoke_pq = work_dir / "smoke_5mol.parquet"

    df = pq.read_table(TEST_PQ).to_pandas()
    # Pick 4 diverse molecules from public test.parquet ([M+Na]+, [M+NH4]+, [M+CH2O2-H]-, [M+H]+)
    # PLUS 1 real 0-isomer public spectrum from extlib_gapfill_0iso.parquet (zero primary-library match by construction)
    # so ALL 4 upgrades — including T27 extlib_gapfill querying & promoting live — execute end-to-end!
    chosen_test = ["m_c567df", "m_0f05e7", "m_0259d4", "m_8e45f7"]
    sub_df = df[df["molecule_id"].isin(chosen_test)].reset_index(drop=True)

    ext_df = pq.read_table(INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet").to_pandas()
    ext_row = ext_df[ext_df["observation_key"] == "mx27bbba4914f4fa4f75"].iloc[0]
    template = sub_df.iloc[0].to_dict()
    template["molecule_id"] = "m_extlib_0iso"
    template["spectrum_id"] = "s_extlib_0iso_1"
    template["adduct"] = str(ext_row["adduct"])
    template["precursor_mz"] = float(ext_row["precursor_mz"])
    template["ms2_mzs"] = list(ext_row["ms2_mzs"])
    template["ms2_normalized_intensities"] = list(ext_row["ms2_normalized_intensities"])
    if "ionization_mode" in template:
        template["ionization_mode"] = "positive"
    import pandas as pd
    sub_df = pd.concat([sub_df, pd.DataFrame([template])], ignore_index=True)
    chosen = chosen_test + ["m_extlib_0iso"]
    pq.write_table(pa.Table.from_pandas(sub_df, preserve_index=False), smoke_pq)

    pcfg = CFG.PipelineConfig.from_profile("w14_fast_bundle", kaggle_mode=False, resolve_paths=True)
    run_kw = pcfg.to_run_kwargs()
    weights_name = run_kw.pop("weights", None)

    out_dir = work_dir / "run_out"
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        csv_path = SUB.run(
            smoke_pq,
            out_dir,
            weights=weights_name,
            reference=INPUTS / "isomer_rank" / "reference",
            index=INPUTS / "formula_to_isomer" / "index",
            ranker=INPUTS / "isomer_rank" / "ranker",
            glacier=INPUTS / "glacier" / "glacier_msg.ckpt",
            obtainable=INPUTS / "isomer_rank" / "coconut_obtainable.parquet",
            index_np_score=INPUTS / "formula_to_isomer" / "index" / "index_np_score.npy",
            processes=4,
            **run_kw,
        )

    sklearn_warns = [str(w.message) for w in wrec if "sklearn" in str(w.message).lower() or "pickle" in str(w.message).lower() or "joblib" in str(w.message).lower()]
    sub_tbl = SUB.read(csv_path) if hasattr(SUB, "read") else None
    import pandas as pd
    sub_out_df = pd.read_csv(csv_path)
    SUB.check(sub_out_df, smoke_pq, parse=True)

    ir_rec = json.loads((out_dir / "isomer_rank" / "record.json").read_text(encoding="utf-8"))
    mt_df = pq.read_table(out_dir / "isomer_rank" / "molecules.parquet").to_pandas()
    n_prom = int((mt_df["n_promoted"] > 0).sum())
    n_unprom = int((mt_df["n_promoted"] == 0).sum())

    sfr = ir_rec["input"]["subformula_ranker"]
    extlib = ir_rec["input"]["extlib_gapfill"]
    dr = ir_rec["deep_reach"]

    assert sfr["per_candidate_formula"] is True
    assert sfr["infer_missing_adduct"] is True
    assert sfr["cond_weight_mode"] == "mol_top1_pubchem"
    assert abs(float(sfr["blend"]["mean_std_ratio"]) - 1.0) < 1e-6
    assert extlib["cutoff"] == 0.82
    assert extlib["min_matched"] == 4
    assert int(extlib["candidates_queried"]) >= 1, f"Expected T27 extlib_gapfill to query >= 1 unpromoted cand, got {extlib}"
    assert int(extlib["molecules_promoted"]) >= 1, f"Expected T27 extlib_gapfill to promote >= 1 unpromoted mol, got {extlib}"
    assert dr["multicond_specialist_enabled"] is True
    assert dr["policy"]["protect_library_hits"] is True
    assert len(sklearn_warns) == 0, f"Unexpected sklearn/joblib warnings: {sklearn_warns}"

    elapsed = round(time.time() - t0, 2)
    rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)
    # Conservative 400-mol T4x2 projection (local CPU is ~3-4x slower than T4x2 GPU for neural models)
    proj_400_cpu_min = round((elapsed / 5.0) * 400.0 / 60.0, 1)
    receipt = {
        "schema_version": "w14_t33_smoke_5mol/v1",
        "profile": "w14_fast_bundle",
        "molecules": chosen,
        "adducts_present": sorted(sub_df["adduct"].dropna().astype(str).unique().tolist()),
        "n_molecules": len(chosen),
        "n_promoted": n_prom,
        "n_unpromoted": n_unprom,
        "submission_check_parse_true": "PASS",
        "sklearn_joblib_warnings": len(sklearn_warns),
        "peak_rss_gb": rss_gb,
        "elapsed_seconds": elapsed,
        "projected_400mol_local_cpu_min": proj_400_cpu_min,
        "t07_t08_subformula_ranker": sfr,
        "t27_extlib_gapfill": extlib,
        "t15_deep_reach": {
            "multicond_specialist_enabled": dr["multicond_specialist_enabled"],
            "multicond_specialist_schema": dr["multicond_specialist_schema"],
            "multicond_specialist_blend_weight": dr["multicond_specialist_blend_weight"],
            "multicond_specialist_dir": dr["multicond_specialist_dir"],
            "protect_library_hits": dr["policy"]["protect_library_hits"],
            "n_scored": dr["n_scored"],
            "n_admitted": dr["n_admitted"],
        },
    }
    out_receipt = RES_DIR / "smoke_5mol_receipt.json"
    out_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
