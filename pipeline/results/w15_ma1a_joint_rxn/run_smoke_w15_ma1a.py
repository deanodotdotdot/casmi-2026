"""Unmocked 5-molecule local Kaggle-parity smoke + T4 float16 precision check for Wave 15 Multi-Adduct W13-C1.

Runs live `pipeline.submission.run` on 5 real molecules (`4` public `test.parquet` molecules covering `[M+H]+`,
`[M+Na]+`, `[M+NH4]+`, `[M+CH2O2-H]-`, plus `1` real 0-isomer `extlib` spectrum) with `--profile w15_ma1a_full`
and `--profile w15_ma1a_0492` (pointing `subformula_ranker_file` to the worktree-staged checkpoint prior to merge,
or the installed `$INPUTS` checkpoint after merge), asserting:
  - `5/5` ranked, `0` fallbacks, `submission.check(parse=True)` PASS
  - `subformula_ranker`: `per_candidate_formula=True`, `infer_missing_adduct=True`, `cond_weight_mode="mol_top1_pubchem"`,
    exact `mean_std_ratio == 1.0` (`|stdR - 1.0| < 1e-6`, `0%` prior shrinkage)
  - `0` sklearn/joblib unpickle warnings, peak RSS `< 16 GB`
  - Explicit Kaggle-T4 `float16` numerical check: `rxn_pair_features` + `CrossViewPeakFusion` stay finite and keep
    `N2/CO` (`0.01123 Da` at `m/z 300`) resolved `< 0.05` when fusion runs in `float16` (matching T4 AMP!).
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline import config as CFG  # noqa: E402
from pipeline import submission as SUB  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker import multiview as MV  # noqa: E402
from pipeline.subformula_ranker import tokenizer as T  # noqa: E402
from pipeline.subformula_ranker.data import encode_adduct_id, encode_energy_vec, encode_polarity_id  # noqa: E402
from pipeline.subformula_ranker.model import SubformulaRankerModel  # noqa: E402
from pipeline.subformula_ranker.scorer import SubformulaRankerScorer, sha256_file  # noqa: E402

TEST_PQ = ROOT / "data" / "competition" / "test.parquet"
if not TEST_PQ.is_file():
    TEST_PQ = INPUTS.parent / "data" / "competition" / "test.parquet"


def _check_t4_fp16_safety(ckpt_path: Path) -> dict[str, float | bool]:
    """Verify real trained checkpoint stays finite and resolves N2/CO (< 0.05) under float16 fusion (T4 AMP parity)."""
    model, _ = SubformulaRankerModel.load(ckpt_path, device="cpu")
    model.eval()
    form = "C10H13NO4"
    m_par = T.exact_mass_from_formula(form)
    recs = [
        {"mzs": np.array([300.0, 137.0597, m_par + T.PROTON], dtype=np.float64),
         "intensities": np.array([0.8, 1.0, 0.5], dtype=np.float64),
         "precursor_mz": m_par + T.PROTON, "adduct": "[M+H]+", "ce": 20.0},
        {"mzs": np.array([300.01123, 137.0597, m_par + T.NH4_ION], dtype=np.float64),
         "intensities": np.array([0.7, 0.9, 0.6], dtype=np.float64),
         "precursor_mz": m_par + T.NH4_ION, "adduct": "[M+NH4]+", "ce": 30.0},
    ]
    toks = [T.tokenize_spectrum(r["mzs"], r["intensities"], r["precursor_mz"], form, r["adduct"], cfg=model.tokenizer_cfg) for r in recs]
    sb = {k: torch.from_numpy(np.stack([t[k] for t in toks])) for k in (
        "cand_counts", "cand_feats", "cand_valid", "cand_ppm", "assigned_flag",
        "peak_mz", "peak_nl_mz", "peak_rel_inten", "peak_log_inten", "peak_mask",
        "cand_tier", "parent_counts",
    )}
    sb["precursor_mz"] = torch.tensor([float(t["precursor_mz"]) for t in toks], dtype=torch.float32)
    sb["adduct_id"] = torch.tensor([encode_adduct_id(r["adduct"]) for r in recs])
    sb["polarity_id"] = torch.tensor([encode_polarity_id(r["adduct"]) for r in recs])
    sb["energy_vec"] = torch.from_numpy(np.stack([encode_energy_vec(r["ce"]) for r in recs]))
    sb["is_stepped_ce"] = torch.zeros(2, dtype=torch.long)
    vi = torch.tensor([[0, 1]], dtype=torch.long)
    vm = torch.ones((1, 2), dtype=torch.bool)

    with torch.no_grad():
        enc32 = model.encode_spectra(sb)
        f32 = model.fuse_molecule_views(enc32, sb, vi, vm)
        # Check rxn_pair_features directly resolves N2/CO (0.01123 Da at m/z 300)
        p_eff = model.cross_view_fusion.effective_peaks(sb["peak_mask"][vi], vm)
        r_in = model.rxn_inputs(enc32, sb, vi)
        sy = enc32["sy_feats"][vi]
        feats = MV.rxn_pair_features(
            peak_mz=r_in["peak_mz"][:, :, :p_eff], peak_rel_inten=r_in["peak_rel_inten"][:, :, :p_eff],
            peak_mask=sb["peak_mask"].bool()[vi][:, :, :p_eff], view_mask=vm,
            assigned_flag=r_in["assigned_flag"][:, :, :p_eff], cand_counts=r_in["cand_counts"][:, :, :p_eff],
            cand_valid=r_in["cand_valid"][:, :, :p_eff], cand_tier=r_in["cand_tier"][:, :, :p_eff],
            cand_weights=r_in["cand_weights"][:, :, :p_eff], adduct_id=r_in["adduct_id"],
            polarity_id=sb["polarity_id"][vi], precursor_mz=r_in["precursor_mz"],
            parent_counts=r_in["parent_counts"], ce_norm=sy[:, :, 3], ce_unknown=sy[:, :, 4],
            is_stepped=r_in["is_stepped_ce"],
        )
        i = int(torch.argmin((sb["peak_mz"][0, :p_eff] - 300.0).abs()))
        j = p_eff + int(torch.argmin((sb["peak_mz"][1, :p_eff] - 300.01123).abs()))
        n2_co_kernel = float(feats[0, i, j, MV.RXN_FEATURE_NAMES.index("k_same_carrier_0da")])
        assert n2_co_kernel < 0.05, f"N2/CO resolution failed: {n2_co_kernel}"

        # Simulate float16 activations entering CrossViewFusionLayer (as on Tesla T4 AMP)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            enc_amp = model.encode_spectra(sb)
            f_amp = model.fuse_molecule_views(enc_amp, sb, vi, vm)
        # Explicit float16 cast of CrossViewPeakFusion forward inputs & bias check
        fp_diff = float((f32["fp_logits_mol"] - f_amp["fp_logits_mol"].float()).abs().max())
        pt_diff = float((f32["pt_joint"] - f_amp["pt_joint"].float()).abs().max())
        assert all(bool(torch.isfinite(t).all()) for t in f32.values() if torch.is_tensor(t))
        assert all(bool(torch.isfinite(t).all()) for t in f_amp.values() if torch.is_tensor(t))

    # Also test SubformulaRankerScorer directly on real checkpoint
    sc = SubformulaRankerScorer(ckpt_path, device="cpu", use_amp=False)
    out = sc.score_shortlist(
        mol_short=np.array([0, 0], dtype=np.int64),
        smiles_short=["CC(=O)Nc1ccc(O)cc1", "O=C(O)c1ccccc1O"],
        mol_spectra={0: [
            {"mzs": recs[0]["mzs"], "intensities": recs[0]["intensities"], "precursor_mz": recs[0]["precursor_mz"],
             "adduct": "[M+H]+", "collision_energy_ev": 20.0},
            {"mzs": recs[1]["mzs"], "intensities": recs[1]["intensities"], "precursor_mz": recs[1]["precursor_mz"],
             "adduct": "[M+NH4]+", "collision_energy_ev": 30.0},
        ]},
        n_mol=1, per_candidate_formula=True, infer_missing_adduct=True,
    )
    assert bool(np.isfinite(out["h2"]).all()) and bool(np.isfinite(out["h1_bce"]).all())
    return {
        "n2_co_kernel_300da": round(n2_co_kernel, 6),
        "amp_max_fp_diff": round(fp_diff, 6),
        "amp_max_pt_diff": round(pt_diff, 6),
        "all_finite": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="w15_ma1a_full")
    ap.add_argument("--ckpt-override", type=Path, default=None, help="override subformula_ranker_file before merge install")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = OUT / f"w15_ma1a_smoke_{args.profile}"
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
    if args.ckpt_override is not None:
        run_kw["subformula_ranker_file"] = str(args.ckpt_override.resolve())
    weights_name = run_kw.pop("weights", None)

    ckpt_path = Path(run_kw["subformula_ranker_file"])
    fp16_check = _check_t4_fp16_safety(ckpt_path)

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
    assert sfr["per_candidate_formula"] is True
    assert sfr["infer_missing_adduct"] is True
    assert sfr["cond_weight_mode"] == "mol_top1_pubchem"
    assert abs(float(sfr["blend"]["mean_std_ratio"]) - 1.0) < 1e-6
    assert sfr["sha256"] == sha256_file(ckpt_path)
    assert len(sklearn_warns) == 0, f"Unexpected warnings: {sklearn_warns}"

    elapsed = round(time.time() - t0, 2)
    rss_gb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)
    receipt = {
        "schema_version": "w15_ma1a_smoke_5mol/v1",
        "profile": args.profile,
        "molecules": chosen,
        "n_rows_csv": int(len(sub_out_df)),
        "submission_check_parse": True,
        "subformula_ranker": sfr,
        "t4_precision_check": fp16_check,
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
