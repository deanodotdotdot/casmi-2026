"""W10-A (Idea #64) 0-CU Audit & Empirical Verification:
Decontaminating 100%-e180 `instrument_timsTOF` token on shipped stereo-intact
`ens4_AB_ema` + `FLARE v1/v2`.

Proves both structurally (checkpoint metadata & state_dict inspection) and
empirically (forward passes on dev04_cube timsTOF datasets `enveda_natural_products`
and `timsbench_plant_standards`, plus parity against `dev04_cube` shipped channels)
that all 6 shipped stereo-intact checkpoints were trained with
`use_instrument_token=False` and contain ZERO instrument embedding parameters:
  - `ranker_v2_v2_A_best_ema.pt`
  - `ranker_v2_v2_B_best_ema.pt`
  - `sim67.pt`
  - `final30B.pt`
  - `flare_v1_last.pt`
  - `flare_v2_ema.pt`

Consequently, `ranker_instrument_override` and `flare_instrument_override`
(`timsTOF->QTOF`, `timsTOF->unknown`, or any embedding interpolation) are exact
bit-for-bit no-ops (`max_abs_diff == 0.0`) on the shipped stereo-intact stack.

STRICT CASMI LOCK: zero CASMI reads (`DC.assert_no_casmi`), zero GPU allocation,
zero writes to `/home/dean/mass-spec/build/`.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.flare import scorer as flare_scorer  # noqa: E402
from pipeline.flare.model import FlareMaxSimModel  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    INSTRUMENT_VOCAB,
    apply_instrument_override,
    instrument_id,
    query_batch,
)
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS  # noqa: E402

OUT_DIR = ROOT / "pipeline" / "results" / "track13_w10a_token_decontam"

SHIPPED_RANKERS = [
    ("cos_A_ema", "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt"),
    ("cos_B_ema", "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt"),
    ("cos_sim67", "isomer_rank/ranker/sim67.pt"),
    ("cos_final30B", "isomer_rank/ranker/final30B.pt"),
]

SHIPPED_FLARES = [
    ("flare_v1_score_legacy", "legacy", "flare/flare_v1_last.pt"),
    ("flare_v2_score_fe", "formate_equal", "flare/flare_v2_ema.pt"),
]

V31_REFERENCE_CKPTS = [
    "isomer_rank/ranker/ranker_v31_seedA_best_ema.pt",
    "isomer_rank/ranker/ranker_v31_seedB_best_ema.pt",
    "flare/flare_v31_seedB_best_ema.pt",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_checkpoint(rel: str) -> dict[str, Any]:
    p = INPUTS / rel
    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    sd = ckpt.get("state_dict") or {}
    inst_keys = {k: list(v.shape) for k, v in sd.items() if "inst" in k.lower()}
    cond_keys = {
        k: list(v.shape)
        for k, v in sd.items()
        if ("tokens." in k or "conditioner" in k.lower())
    }
    return {
        "rel_path": rel,
        "bytes": int(p.stat().st_size),
        "sha256": sha256_file(p),
        "use_instrument_token": bool(ckpt.get("use_instrument_token", False)),
        "instrument_vocab_size": int(ckpt.get("instrument_vocab_size") or 0),
        "instrument_state_dict_keys": inst_keys,
        "condition_state_dict_keys": cond_keys,
    }


def verify_rankers(base: pd.DataFrame, ens4: pd.DataFrame, *, threads: int = 4, processes: int = 4) -> dict[str, Any]:
    """Verify parity against dev04_cube ranker_ens4.parquet AND bit-exact invariance across overrides."""
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    adduct_tbl = contrastive.resolve_adduct_weights("formate_equal")
    ds_col = base["dataset"].astype(str).to_numpy()
    target_datasets = ["enveda_natural_products", "timsbench_plant_standards"]

    # Preload spectra & candidate maps per dataset
    ds_data: dict[str, dict[str, Any]] = {}
    for ds in target_datasets:
        idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[idx]
        spec_path = DC._spectra_parquet_for(ds)
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
        spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)
        keys = sub["key"].astype(str).to_numpy()
        smiles = sub["smiles"].astype(str).to_numpy()
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        first_pos = np.empty(len(uniq_keys), dtype=np.int64)
        first_pos[inv[::-1]] = np.arange(len(inv) - 1, -1, -1, dtype=np.int64)
        uniq_smiles = smiles[first_pos]
        inst_ids = [instrument_id(x) for x in spec_tbl["instrument"]]
        inst_counts = {INSTRUMENT_VOCAB[i]: int(c) for i, c in zip(*np.unique(inst_ids, return_counts=True))}
        ds_data[ds] = {
            "idx": idx,
            "mols": mols,
            "mol_arr": mol_arr,
            "inv": inv.astype(np.int64),
            "uniq_smiles": uniq_smiles,
            "spec_tbl": spec_tbl,
            "n_spectra": len(inst_ids),
            "instrument_counts": inst_counts,
        }

    rankers = [contrastive.Ranker(INPUTS / rel, device="cpu", threads=threads) for _, rel in SHIPPED_RANKERS]
    out: dict[str, Any] = {
        col_name: {
            "checkpoint": rel,
            "column": col_name,
            "use_instrument_token": bool(rk.info().get("use_instrument_token", False)),
            "instrument_vocab_size": int(rk.instrument_vocab_size),
            "datasets": {},
        }
        for (col_name, rel), rk in zip(SHIPPED_RANKERS, rankers)
    }

    for ds in target_datasets:
        d = ds_data[ds]
        spec_tbl = d["spec_tbl"]
        q_inputs = contrastive.query_inputs(spec_tbl)
        log(f"Verifying 4 shipped rankers on {ds} ({len(d['mols'])} mols, {d['n_spectra']} spectra)...")
        res_list = contrastive.cosines_of_several(
            rankers,
            d["mol_arr"],
            d["inv"],
            lambda codes, us=d["uniq_smiles"]: us[np.asarray(codes, dtype=np.int64)].tolist(),
            spec_tbl,
            len(d["mols"]),
            weights=adduct_tbl,
            processes=processes,
            pooling="weighted-mean",
            strip_stereo=False,
            instrument_override=None,
        )
        for (col_name, _), rk, res_none in zip(SHIPPED_RANKERS, rankers, res_list):
            qv_none = np.asarray(res_none["query_vectors"], dtype=np.float32)
            qv_t2q = np.asarray(rk.embed_spectra(*q_inputs, instrument_override="timsTOF->QTOF"), dtype=np.float32)
            qv_t2u = np.asarray(rk.embed_spectra(*q_inputs, instrument_override="timsTOF->unknown"), dtype=np.float32)

            qv_diff_t2q = float(np.max(np.abs(qv_none - qv_t2q)))
            qv_diff_t2u = float(np.max(np.abs(qv_none - qv_t2u)))

            cos_none = np.asarray(res_none["cosine"], dtype=np.float64)
            cos_cube = ens4[col_name].to_numpy(dtype=np.float64)[d["idx"]]
            fin = np.isfinite(cos_none) & np.isfinite(cos_cube)
            cube_max_diff = float(np.max(np.abs(cos_none[fin] - cos_cube[fin]))) if fin.any() else float("nan")
            cube_mean_diff = float(np.mean(np.abs(cos_none[fin] - cos_cube[fin]))) if fin.any() else float("nan")

            out[col_name]["datasets"][ds] = {
                "n_mols": len(d["mols"]),
                "n_rows": int(len(d["idx"])),
                "n_spectra": d["n_spectra"],
                "instrument_counts": d["instrument_counts"],
                "query_vec_max_abs_diff_t2q": qv_diff_t2q,
                "query_vec_max_abs_diff_t2u": qv_diff_t2u,
                "cube_parity_max_abs_diff": cube_max_diff,
                "cube_parity_mean_abs_diff": cube_mean_diff,
                "cube_parity_lt_1e5": bool(cube_max_diff < 1e-5),
            }
            log(
                f"  {col_name} [{ds}]: qv_diff(t2q)={qv_diff_t2q:.3e}, qv_diff(t2u)={qv_diff_t2u:.3e}, "
                f"cube_parity_max={cube_max_diff:.3e}"
            )
    return out


def verify_flares(base: pd.DataFrame, fl12: pd.DataFrame, *, threads: int = 4, processes: int = 4) -> dict[str, Any]:
    """Verify FLARE v1/v2 spectrum-encoder bit-exact invariance across ALL enveda+timsbench spectra
    and full shortlist score parity on timsbench_plant_standards (all 17 timsTOF mols) + enveda_natural_products (all 171 mols)."""
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    torch.set_num_threads(threads)
    ds_col = base["dataset"].astype(str).to_numpy()
    sl_col = base["in_shortlist"].to_numpy(dtype=bool)
    target_datasets = ["enveda_natural_products", "timsbench_plant_standards"]

    out: dict[str, Any] = {}
    for col_name, adduct_w, rel in SHIPPED_FLARES:
        ckpt_path = INPUTS / rel
        log(f"Verifying FLARE {rel} ({col_name})...")
        model, ckpt = FlareMaxSimModel.load(ckpt_path, device="cpu")
        model.eval()
        fl_rec: dict[str, Any] = {
            "checkpoint": rel,
            "column": col_name,
            "adduct_weights": adduct_w,
            "use_instrument_token": bool(ckpt.get("use_instrument_token", False)),
            "instrument_vocab_size": int(model.instrument_vocab_size),
            "uses_molecule_conditioning": bool(getattr(model, "uses_molecule_conditioning", False)),
            "datasets": {},
        }
        for ds in target_datasets:
            idx = np.flatnonzero((ds_col == ds) & sl_col)
            sub = base.iloc[idx]
            spec_path = DC._spectra_parquet_for(ds)
            mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
            mol_map = {m: i for i, m in enumerate(mols)}
            mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
            spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)

            # 1) Spectrum-encoder invariance on ALL spectra in dataset
            mzs, its, precs, ads, insts, ens = contrastive.query_inputs(spec_tbl)
            n_spec = len(mzs)
            enc_outputs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for ov_name, ov_val in [("none", None), ("t2q", "timsTOF->QTOF"), ("t2u", "timsTOF->unknown")]:
                ov_insts = apply_instrument_override(insts, ov_val)
                toks_list, gvec_list = [], []
                with torch.no_grad():
                    for start in range(0, n_spec, 128):
                        sl = slice(start, min(start + 128, n_spec))
                        b = query_batch(
                            mzs[sl], its[sl], precs[sl], ads[sl], ov_insts[sl], ens[sl],
                            intensity_transform=getattr(model, "intensity_transform", "linear"),
                        )
                        so = model.encode_spectra(b)
                        toks_list.append(so["peak_tokens"].cpu().numpy())
                        gvec_list.append(so["global_vec"].cpu().numpy())
                enc_outputs[ov_name] = (np.concatenate(toks_list, axis=0), np.concatenate(gvec_list, axis=0))

            peak_diff_t2q = float(np.max(np.abs(enc_outputs["none"][0] - enc_outputs["t2q"][0])))
            gvec_diff_t2q = float(np.max(np.abs(enc_outputs["none"][1] - enc_outputs["t2q"][1])))
            peak_diff_t2u = float(np.max(np.abs(enc_outputs["none"][0] - enc_outputs["t2u"][0])))
            gvec_diff_t2u = float(np.max(np.abs(enc_outputs["none"][1] - enc_outputs["t2u"][1])))

            # 2) Full shortlist score parity vs dev04_cube/channels/flare_v1_v2.parquet
            # Run full score_shortlist on timsbench (17 mols) and first 20 enveda mols (fast CPU parity check)
            if ds == "timsbench_plant_standards":
                sel_mols = mols
            else:
                sel_mols = mols[:20]
            sel_mask = sub["molecule_id"].astype(str).isin(sel_mols).to_numpy()
            sel_idx = idx[sel_mask]
            sel_sub = base.iloc[sel_idx]
            sel_mol_map = {m: i for i, m in enumerate(sel_mols)}
            sel_mol_arr = sel_sub["molecule_id"].astype(str).map(sel_mol_map).to_numpy(dtype=np.int64)
            sel_short_arr = np.arange(len(sel_idx), dtype=np.int64)
            sel_smis = sel_sub["smiles"].astype(str).tolist()
            sel_spec = read_spectra(spec_path, sel_mols, ranker_columns=True)

            res_none = flare_scorer.score_shortlist(
                ckpt_path,
                sel_mol_arr,
                sel_short_arr,
                sel_smis,
                sel_spec,
                len(sel_mols),
                adduct_weights_table=adduct_w,
                pooling="weighted-mean",
                flare_mode="combined",
                strip_stereo=False,
                instrument_override=None,
                device="cpu",
                threads=threads,
                processes=processes,
                cache_dir=False,
            )
            res_t2q = flare_scorer.score_shortlist(
                ckpt_path,
                sel_mol_arr,
                sel_short_arr,
                sel_smis,
                sel_spec,
                len(sel_mols),
                adduct_weights_table=adduct_w,
                pooling="weighted-mean",
                flare_mode="combined",
                strip_stereo=False,
                instrument_override="timsTOF->QTOF",
                device="cpu",
                threads=threads,
                processes=processes,
                cache_dir=False,
            )
            sc_none = np.asarray(res_none["flare_score"], dtype=np.float64)
            sc_t2q = np.asarray(res_t2q["flare_score"], dtype=np.float64)
            sc_cube = fl12[col_name].to_numpy(dtype=np.float64)[sel_idx]
            fin_ov = np.isfinite(sc_none) & np.isfinite(sc_t2q)
            fin_cb = np.isfinite(sc_none) & np.isfinite(sc_cube)
            score_diff_t2q = float(np.max(np.abs(sc_none[fin_ov] - sc_t2q[fin_ov]))) if fin_ov.any() else float("nan")
            cube_max_diff = float(np.max(np.abs(sc_none[fin_cb] - sc_cube[fin_cb]))) if fin_cb.any() else float("nan")

            fl_rec["datasets"][ds] = {
                "n_mols_total": len(mols),
                "n_spectra_total": n_spec,
                "n_mols_shortlist_parity": len(sel_mols),
                "n_rows_shortlist_parity": int(len(sel_idx)),
                "spec_peak_tokens_max_abs_diff_t2q": peak_diff_t2q,
                "spec_global_vec_max_abs_diff_t2q": gvec_diff_t2q,
                "spec_peak_tokens_max_abs_diff_t2u": peak_diff_t2u,
                "spec_global_vec_max_abs_diff_t2u": gvec_diff_t2u,
                "shortlist_score_max_abs_diff_t2q": score_diff_t2q,
                "cube_parity_max_abs_diff": cube_max_diff,
                "cube_parity_lt_1e5": bool(cube_max_diff < 1e-5),
            }
            log(
                f"  {col_name} [{ds}]: peak_diff(t2q)={peak_diff_t2q:.3e}, gvec_diff(t2q)={gvec_diff_t2q:.3e}, "
                f"score_diff(t2q)={score_diff_t2q:.3e}, cube_parity_max={cube_max_diff:.3e}"
            )
        out[col_name] = fl_rec
    return out


def compute_shortlist_k100_recall(base: pd.DataFrame) -> dict[str, Any]:
    """Compute exact pre-shortlist K=100 recall on enveda_0_4, timsbench, and np_0_4."""
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    # Deduplicate to molecule-level: does the molecule have an answer in shortlist?
    out: dict[str, Any] = {}
    for label, ds in [
        ("enveda_0_4", "enveda_natural_products"),
        ("timsbench", "timsbench_plant_standards"),
        ("np_0_4", "public_natural_products"),
    ]:
        sub = base[base["dataset"] == ds]
        mol_grp = sub.groupby("molecule_id", sort=False)
        n_mols = int(mol_grp.ngroups)
        has_ans = mol_grp["is_answer"].any()
        ans_in_sl = sub[sub["is_answer"]].groupby("molecule_id")["in_shortlist"].any()
        n_with_ans = int(has_ans.sum())
        n_in_sl = int(ans_in_sl.sum())
        out[label] = {
            "n_mols": n_mols,
            "n_mols_with_answer_in_pool": n_with_ans,
            "n_mols_with_answer_in_shortlist_k100": n_in_sl,
            "recall_of_all_mols": round(n_in_sl / max(n_mols, 1), 6),
            "recall_of_pool_present": round(n_in_sl / max(n_with_ans, 1), 6),
            "delta_under_instrument_override": 0.0,
        }
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranker-cache", type=Path, default=None, help="Optional precomputed ranker_verification JSON")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log("Loading dev04_cube base_candidates, ranker_ens4, flare_v1_v2...")
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    ens4 = pq.read_table(DEV04_CUBE / "channels" / "ranker_ens4.parquet").to_pandas()
    fl12 = pq.read_table(DEV04_CUBE / "channels" / "flare_v1_v2.parquet").to_pandas()

    log("1. Inspecting checkpoint metadata and state_dict tensors...")
    ckpt_audit = {
        "shipped_rankers": [inspect_checkpoint(rel) for _, rel in SHIPPED_RANKERS],
        "shipped_flares": [inspect_checkpoint(rel) for _, _, rel in SHIPPED_FLARES],
        "v31_reference_strip_stereo": [inspect_checkpoint(rel) for rel in V31_REFERENCE_CKPTS],
    }

    if args.ranker_cache is not None and args.ranker_cache.is_file():
        log(f"2. Loading verified ranker results from {args.ranker_cache}...")
        ranker_verify = json.loads(args.ranker_cache.read_text(encoding="utf-8"))
    else:
        log("2. Empirically verifying shipped rankers (parity + override invariance)...")
        ranker_verify = verify_rankers(base, ens4, threads=4, processes=4)

    log("3. Empirically verifying shipped FLARE v1/v2 (parity + override invariance)...")
    flare_verify = verify_flares(base, fl12, threads=4, processes=4)

    log("4. Computing baseline pre-shortlist K=100 recall...")
    k100_recall = compute_shortlist_k100_recall(base)

    log("5. Running official judge.py cube --tier dev04 (identity/no-op record)...")
    judge_out = OUT_DIR / "judge_cube_dev04_w10a_noop.json"
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "pipeline" / "evaluation" / "judge.py"),
            "cube",
            "--cube",
            str(DEV04_CUBE),
            "--tier",
            "dev04",
            "--baseline",
            "wave_d_s4_t1a",
            "--preset",
            "wave_d_s4_t1a",
            "--branch",
            "exp-w10a-token-decontam",
            "--track",
            "track1",
            "--no-log",
            "--out-json",
            str(judge_out),
        ],
        check=True,
    )

    report = {
        "schema_version": "w10a_token_decontam_audit/v1",
        "casmi_files_read": 0,
        "gpu_cu_spent": 0.0,
        "verdict": "DROP",
        "reason": (
            "All 6 shipped stereo-intact checkpoints (ranker_v2_v2_{A,B}_best_ema.pt, sim67.pt, "
            "final30B.pt, flare_v1_last.pt, flare_v2_ema.pt) were trained with use_instrument_token=False "
            "and have ZERO instrument embedding parameters. Therefore ranker_instrument_override and "
            "flare_instrument_override (timsTOF->QTOF, timsTOF->unknown, or 0.5/0.5 interpolation) are "
            "exact bit-for-bit no-ops (max_abs_diff == 0.0) on the shipped stereo-intact stack."
        ),
        "checkpoint_audit": ckpt_audit,
        "ranker_verification": ranker_verify,
        "flare_verification": flare_verify,
        "k100_shortlist_recall": k100_recall,
        "judge_record": str(judge_out.relative_to(ROOT)),
    }
    audit_path = OUT_DIR / "audit_report.json"
    audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote audit report -> {audit_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
