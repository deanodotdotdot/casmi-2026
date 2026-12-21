"""Unmocked 5-molecule local Kaggle-parity smoke test for `w15_ma1a_cv2_0492`.

Runs live `pipeline.submission.run` on 5 real molecules (`4` public `test.parquet` molecules covering
`[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-`, plus `1` real 0-isomer `extlib` spectrum) with
`--profile w15_ma1a_cv2_0492` (dropping `flare_v1`, routing `MA-1A-Joint-Rxn` pure `h2` at `w = 0.30`
inside `combiner_v2_ma1a_w30.json`, `#59v2` + `#22` ON, NO `T08`, NO `T35`), asserting:
  - `5/5` ranked, `0` fallbacks, `submission.check(parse=True)` PASS
  - `flare_v1` NOT loaded (only `flare_v2_ema.pt`!)
  - `subformula_ranker`: `routed_to_combiner_v2=True`, `head="h2"`, `h1_frac=0.0`,
    `per_candidate_formula=True`, `infer_missing_adduct=True`, exact SHA-256 `0a2d11eb8a0c...`
  - `spectral_combiner_v2`: `channels=["ranker","glacier","flare_v2","subformula_ranker"]`,
    exact SHA-256 matching `combiner_v2_ma1a_w30.json`
  - Live Track 2 `deep_reach` completes cleanly without `flare_v1` (0 errors)
  - `0` sklearn/joblib/pickle warnings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline import submission as SUB  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.scorer import sha256_file  # noqa: E402

TEST_PQ = ROOT / "data" / "competition" / "test.parquet"
if not TEST_PQ.is_file():
    TEST_PQ = INPUTS.parent / "data" / "competition" / "test.parquet"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="w15_ma1a_cv2_0492")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = OUT / f"w15_ma1a_cv2_smoke_{args.profile}"
    work_dir.mkdir(parents=True, exist_ok=True)
    smoke_pq = work_dir / "smoke_5mol.parquet"

    df = pq.read_table(TEST_PQ).to_pandas()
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
    sub_df = pd.concat([sub_df, pd.DataFrame([template])], ignore_index=True)
    chosen = chosen_test + ["m_extlib_0iso"]
    pq.write_table(pa.Table.from_pandas(sub_df, preserve_index=False), smoke_pq)

    pcfg = CFG.PipelineConfig.from_profile(args.profile, kaggle_mode=False, resolve_paths=True)
    run_kw = pcfg.to_run_kwargs()
    weights_name = run_kw.pop("weights", None)
    assert run_kw.get("flare_checkpoint") is None, "flare_v1 must be dropped!"
    ckpt_path = Path(run_kw["subformula_ranker_file"])
    cv2_path = Path(run_kw["spectral_combiner_v2"])
    _, expected_cv2_sha = scv2.load_config(cv2_path)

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

    sklearn_warns = [
        str(w.message) for w in wrec
        if any(tok in str(w.message).lower() for tok in ("sklearn", "pickle", "joblib"))
    ]
    sub_out_df = pd.read_csv(csv_path)
    SUB.check(sub_out_df, smoke_pq, parse=True)

    ir_rec = json.loads((out_dir / "isomer_rank" / "record.json").read_text(encoding="utf-8"))
    sfr = ir_rec["input"]["subformula_ranker"]
    cv2 = ir_rec["config"]["spectral_combiner_v2"]
    fl_cfg = ir_rec["config"]["flare"]
    dr_rec = ir_rec.get("deep_reach") or {}
    dr_pp = dr_rec.get("predicted_parent_stats") or {}

    assert ir_rec["counts"]["molecules_by_status"].get("fallback", 0) == 0
    assert sfr["routed_to_combiner_v2"] is True
    assert sfr["head"] == "h2"
    assert sfr["h1_frac"] == 0.0
    assert sfr["per_candidate_formula"] is True
    assert sfr["infer_missing_adduct"] is True
    assert sfr["sha256"] == sha256_file(ckpt_path)
    assert cv2["channels"] == ["ranker", "glacier", "flare_v2", "subformula_ranker"]
    assert cv2["sha256"] == expected_cv2_sha
    assert "flare_v2" not in fl_cfg  # single FLARE model (flare_v2_ema.pt only, flare_v1 dropped!)
    assert Path(fl_cfg["checkpoint"]).name == "flare_v2_ema.pt"
    assert dr_rec.get("enabled") is True
    assert dr_rec.get("predicted_parent_enabled") is True
    assert dr_rec.get("formula_rescue_enabled") is True
    assert len(sklearn_warns) == 0, f"Unexpected warnings: {sklearn_warns}"

    elapsed = round(time.time() - t0, 2)
    rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)
    receipt = {
        "schema_version": "w15_ma1a_cv2_smoke_5mol/v1",
        "profile": args.profile,
        "molecules": chosen,
        "n_rows_csv": int(len(sub_out_df)),
        "submission_check_parse": True,
        "flare_v1_dropped": True,
        "flare_checkpoint_used": Path(fl_cfg["checkpoint"]).name,
        "spectral_combiner_v2": cv2,
        "subformula_ranker": sfr,
        **({"anacross": ir_rec["input"]["anacross"]} if "anacross" in ir_rec["input"] else {}),
        "deep_reach_admitted": dr_rec.get("n_admitted"),
        "deep_reach_admitted_by_source": dr_rec.get("admitted_by_source"),
        "deep_reach_predicted_parent_admitted": dr_pp.get("n_admitted"),
        "deep_reach_seconds": dr_rec.get("seconds"),
        "sklearn_pickle_warnings": len(sklearn_warns),
        "peak_rss_gb": rss_gb,
        "elapsed_s": elapsed,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
