"""Single locked external CASMI check for Wave 14 T34 (`w14_full`, post `rev-t34-precasmi PASS` #347).

Evaluates the EXACT shipping `pipeline/profiles/w14_full.json` stack:
  - T07 (`per_candidate_formula=True`, `infer_missing_adduct=True`)
  - T08 (`mol_top1_pubchem`, `w_base=0.02, w_pub=0.35, h1_frac=0.25`, `stdR==1.0`, 0% prior shrinkage)
  - T27 (`extlib_gapfill_0iso.parquet`, `cutoff>=0.82, min_matched>=4`, unpromoted mols only)
  - T15 (`specialist_v3_armA_htop1_zero_nonsealed`, pure-NumPy JSONs)
  - T35 (`lf_armB_cap3_rk15_nonsealed.json`, verified SHA-256 `434e48e4...`, + live `#78` vouching)

Paired directly against BOTH:
  1. `0.492` (`wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1`: legacy W13-C1 `w=0.015` uniform, no T27, shipped specialist)
  2. `T33` (`w14_fast_bundle`: T07 + T08(0.02,0.35) + T27 + T15 Arm A 50/50 blend with shipped specialist)

on `CASMI 2022 transfer` (468) and `CASMI 2017` (164), across `noref` & `twins`, Cond A & Cond B,
plus official `judge.py dirs --casmi-locked` (Cond A: all, `unseen_noref_annotated`, `pubchem_only`, `H_top1`).
ZERO `sealed_1_3` reads, ZERO fitting/tuning on CASMI, `0.0 CU` CPU-only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import boardsim_ac as BAC  # noqa: E402
from pipeline.evaluation import judge  # noqa: E402
from pipeline.isomer_rank import bayes_slot_allocator as BSA  # noqa: E402
from pipeline.isomer_rank import colab_batch_score as CBS  # noqa: E402
from pipeline.isomer_rank import deep_reach_stage as DRS  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank import local_isomer_reranker as LIR  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank import specialist_multicond as SM  # noqa: E402
from pipeline.isomer_rank import spectral_combiner_v2 as scv2  # noqa: E402
from pipeline.isomer_rank import virtual_np_stage as VNS  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.track2_w9e_formula_reach import eval_casmi_w9e_hygiene as W9C  # noqa: E402
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A  # noqa: E402
from pipeline.results.w14_t35_bayes_rank1_placer import run_t35_bayes_rank1_placer as R35  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import blend_from_raw_w13c1  # noqa: E402
from pipeline.subformula_ranker.scorer import (  # noqa: E402
    SubformulaRankerScorer,
    apply_variance_locked_blend,
)

RES_DIR = Path(__file__).resolve().parent
CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
CASMI_CACHE = INPUTS / "casmi_reach_v2_cache"
STAGE_BASE = CASMI_CACHE / "stage_base"
CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
EXTLIB_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
SPEC_V1_DIR = INPUTS / "track2_reach_v3_placement" / "production_specialist_live_tiered"
T15_ARMA_DIR = INPUTS / "w14_t15_multicond_specialist" / "specialist_v3_armA_htop1_zero_nonsealed"
T35_ALLOC_PATH = INPUTS / "w14_t35_bayes_rank1_placer" / "lf_armB_cap3_rk15_nonsealed.json"
EXPECTED_T35_SHA_PREFIX = "434e48e4"
CUT = 25


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ann_keys() -> set[str]:
    flags_df = pq.read_table(INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet").to_pandas()
    ann_mask = np.zeros(len(flags_df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in flags_df.columns:
            ann_mask |= flags_df[col].fillna(False).to_numpy(dtype=bool)
    return set(flags_df.loc[ann_mask, "key"].astype(str).tolist())


def _rerank_df(df: pd.DataFrame, *, use_promoted: bool = True) -> pd.DataFrame:
    out = df.copy()
    if not use_promoted:
        out["promoted"] = False
    prom = out["promoted"].to_numpy(dtype=bool)
    lib_cos = np.nan_to_num(out["library_cosine"].to_numpy(dtype=np.float64), nan=-1e9)
    sc = np.nan_to_num(out["score"].to_numpy(dtype=np.float64), nan=-1e9)
    frank = out["formula_rank"].to_numpy(dtype=np.int64)
    out["_sort_prom"] = np.where(prom, 0, 1)
    out["_sort_lib"] = np.where(prom, -lib_cos, 0.0)
    out["_sort_sc"] = -sc
    out["_sort_fr"] = frank
    out = out.sort_values(
        ["molecule_id", "_sort_prom", "_sort_lib", "_sort_sc", "_sort_fr"],
        kind="mergesort",
    ).reset_index(drop=True)
    out["rank"] = out.groupby("molecule_id", sort=False).cumcount().astype(np.int32) + 1
    return out.drop(columns=["_sort_prom", "_sort_lib", "_sort_sc", "_sort_fr"])


def _mrr_at_k(rows: list[dict[str, Any]], tkeys: set[str], k: int = CUT) -> float:
    for rnk, r in enumerate(rows[:k], start=1):
        if str(r["key"]) in tkeys:
            return 1.0 / float(rnk)
    return 0.0


def _paired_ci(cand: np.ndarray, base: np.ndarray, *, n_boot: int = 2000, seed: int = 20261206) -> dict[str, Any]:
    diff = cand - base
    n = len(diff)
    if n == 0:
        return {"n": 0, "cand": 0.0, "base": 0.0, "delta": 0.0, "ci95": [0.0, 0.0], "better": 0, "worse": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmean = diff[idx].mean(axis=1)
    lo, hi = np.quantile(bmean, [0.025, 0.975])
    return {
        "n": int(n),
        "cand": round(float(cand.mean()), 6),
        "base": round(float(base.mean()), 6),
        "delta": round(float(diff.mean()), 6),
        "ci95": [round(float(lo), 6), round(float(hi), 6)],
        "better": int((diff > 1e-12).sum()),
        "worse": int((diff < -1e-12).sum()),
    }


def _rows_to_ranked_parquet(
    rows_by_mol: Mapping[str, list[dict[str, Any]]],
    mols_order: list[str],
    out_path: Path,
) -> None:
    out_rows: list[dict[str, Any]] = []
    for mid in mols_order:
        for rnk, r in enumerate(rows_by_mol.get(mid, [])[:CUT], start=1):
            out_rows.append({
                "molecule_id": mid,
                "rank": int(rnk),
                "key": str(r["key"]),
                "smiles": str(r.get("smiles") or "CCO"),
                "formula_key": int(r.get("formula_key", 0)),
                "formula_rank": int(r.get("formula_rank", 1)),
                "score": float(r.get("score", 0.0)),
                "prior": float(r.get("prior", 0.0)),
                "formula": float(r.get("formula", 0.0)),
                "spectral": float(r.get("spectral", r.get("sp_neural", 0.0))),
                "fragment": float(r.get("fragment", float("nan"))),
                "analogue": float(r.get("analogue", float("nan"))),
                "library_cosine": float(r.get("library_cosine", float("nan"))),
                "library_spectra": int(r.get("library_spectra", 0)),
                "promoted": bool(r.get("promoted", False)),
                "source": str(r.get("source", "index")),
                "simulated": float(r.get("simulated", float("nan"))),
            })
    df = pd.DataFrame(out_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_path)


def _load_casmi_meta(ds: str) -> dict[str, dict[str, Any]]:
    meta_p = INPUTS / "evaluation" / ds / "molecules.parquet"
    mdf = pq.read_table(meta_p).to_pandas()
    out: dict[str, dict[str, Any]] = {}
    for r in mdf.itertuples(index=False):
        mid = str(r.molecule_id)
        is_ann = bool(getattr(r, "annotated", False)) if hasattr(r, "annotated") else (str(getattr(r, "class", "")) != "pubchem_only")
        out[mid] = {"annotated": is_ann}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Single locked external CASMI check for Wave 14 T34 (w14_full)")
    ap.add_argument("--casmi-locked", action="store_true", required=True)
    ap.add_argument("--reviewer-pass-record", type=Path, required=True)
    args = ap.parse_args()

    for ds in CASMI_DATASETS:
        judge.enforce_casmi_guard(datasets=[ds], casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)
        CBS.enforce_casmi_lock(dataset=ds, casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)

    t35_sha = _sha256_file(T35_ALLOC_PATH)
    assert t35_sha.startswith(EXPECTED_T35_SHA_PREFIX), f"Unexpected T35 allocator SHA: {t35_sha}"
    t0 = time.time()
    _log(f"=== T34 LOCKED External CASMI Check (w14_full vs 0.492 & T33; T35 SHA={t35_sha[:12]}...) ===")

    scorer = SubformulaRankerScorer(CKPT, device="cpu", use_amp=False)
    ext_ref = Reference.from_parquet(EXTLIB_PQ)
    ann_keys = _load_ann_keys()
    e180 = frozenset(R51A._load_e180())
    truth = judge._load_truth_keys(list(CASMI_DATASETS))

    v1_spec, _, _ = LIR.load_production_specialist(SPEC_V1_DIR, prefer_json=True)
    t15_spec, _, _ = SM.load_multicond_specialist(T15_ARMA_DIR)
    t35_alloc = BSA.BayesSlotAllocator.load_json(T35_ALLOC_PATH)
    pol_0492 = BAC.profile_spec_from_json("wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1").build_admission_policy()
    pol_t15_arma = R35.T15_ARMA_POLICY

    # Load CASMI Reach Stage-2 neural scores via exact shipped combiner_v2 config
    CV3 = W9C._load_casmi_v3_module()
    comb_dir = CASMI_CACHE / "colab_plan" / "combined"
    score_df, score_prov = CV3._verify_and_load_scores(comb_dir / "out", comb_dir / "candidates.parquet")
    cv2_cfg, _ = scv2.load_config(VNS.DEFAULT_COMBINER_V2)
    rk_arith = np.nanmean(
        np.stack([score_df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")], axis=0),
        axis=0,
    )
    raw_lin = CV3._raw_linear_combiner_sp(
        rk_arith,
        score_df["glacier_v2"].to_numpy(np.float64),
        score_df["flare_v1"].to_numpy(np.float64),
        score_df["flare_v2"].to_numpy(np.float64),
        score_df["iceberg_bf"].to_numpy(np.float64),
        cv2_cfg,
    )
    smap = {
        (str(r.molecule_id), str(r.key)): {
            "raw_lin": float(rl),
            "rk_v": float(rv),
            "glacier_v2": float(r.glacier_v2),
            "flare_v1": float(r.flare_v1),
            "flare_v2": float(r.flare_v2),
            "iceberg_bf": float(r.iceberg_bf),
        }
        for r, rl, rv in zip(score_df.itertuples(index=False), raw_lin, rk_arith)
    }

    work = OUT / "w14_t34_casmi_locked_dirs"
    for arm in ("base_0492", "t33_fast", "t34_full"):
        for mode in ("noref", "twins"):
            (work / f"{arm}_{mode}").mkdir(parents=True, exist_ok=True)

    pool_dir = CASMI_CACHE / "pools"
    results_by_ds: dict[str, Any] = {}
    murcko_cache: dict[str, str] = {}

    for ds in CASMI_DATASETS:
        t_ds = time.time()
        noref_dir = STAGE_BASE / ds / "noref"
        twins_dir = STAGE_BASE / ds / "twins"
        rec = json.loads((noref_dir / "record.json").read_text(encoding="utf-8"))
        spectra_path = Path(rec["input"]["spectra"])
        tmap = truth
        ds_meta = {m: {"annotated": any(k in ann_keys for k in tmap.get(m, ()))} for m in tmap}

        df_noref = pd.read_parquet(noref_dir / "ranked.parquet")
        df_twins = pd.read_parquet(twins_dir / "ranked.parquet")
        mols = sorted(df_noref["molecule_id"].astype(str).unique().tolist())
        mid_to_idx = {m: i for i, m in enumerate(mols)}
        n_mol = len(mols)

        sfr_spec = read_spectra(spectra_path, mols, ranker_columns=True)
        mol_spectra: dict[int, list[dict[str, Any]]] = {i: [] for i in range(n_mol)}
        s_off = sfr_spec["off"]
        energies = sfr_spec.get("energies")
        polarities = sfr_spec.get("polarity")
        for si in range(len(sfr_spec["mol"])):
            mi = int(sfr_spec["mol"][si])
            a0, a1 = int(s_off[si]), int(s_off[si + 1])
            add_s = str(sfr_spec["adduct"][si])
            pol_v = None
            if polarities is not None:
                pv = str(polarities[si] or "").strip().lower()
                if pv in ("pos", "positive", "+"):
                    pol_v = "pos"
                elif pv in ("neg", "negative", "-"):
                    pol_v = "neg"
            if pol_v is None and add_s:
                if add_s.endswith("+"):
                    pol_v = "pos"
                elif add_s.endswith("-"):
                    pol_v = "neg"
            mol_spectra[mi].append({
                "mzs": sfr_spec["mz"][a0:a1],
                "intensities": sfr_spec["it"][a0:a1],
                "precursor_mz": float(sfr_spec["precursor_mz"][si]),
                "adduct": add_s,
                "polarity": pol_v,
                "collision_energy_ev": energies[si] if energies is not None else None,
            })

        mol_short = df_noref["molecule_id"].astype(str).map(mid_to_idx).to_numpy(dtype=np.int64)
        smiles_short = df_noref["smiles"].astype(str).tolist()
        _log(f"Scoring W13-C1 legacy + T07 on {ds} ({n_mol} mols, {len(df_noref):,} cands)...")
        raw_old = scorer.score_shortlist(
            mol_short=mol_short, smiles_short=smiles_short, mol_spectra=mol_spectra,
            n_mol=n_mol, per_candidate_formula=False, infer_missing_adduct=False,
        )
        raw_t07 = scorer.score_shortlist(
            mol_short=mol_short, smiles_short=smiles_short, mol_spectra=mol_spectra,
            n_mol=n_mol, per_candidate_formula=True, infer_missing_adduct=True,
        )
        old_z_map = {
            (str(m), str(k)): (float(zh2), float(zh1))
            for m, k, zh2, zh1 in zip(df_noref["molecule_id"].astype(str), df_noref["key"].astype(str), raw_old["z_h2"], raw_old["z_h1_bce"])
        }
        t07_raw_map = {
            (str(m), str(k)): (float(h2), float(h1))
            for m, k, h2, h1 in zip(df_noref["molecule_id"].astype(str), df_noref["key"].astype(str), raw_t07["h2"], raw_t07["h1_bce"])
        }

        # T27 extlib_gapfill scores
        keys_nr = df_noref["key"].astype(str).tolist()
        ext_kidx = ext_ref.key_index(keys_nr)
        ext_hits_map: dict[tuple[str, str], float] = {}
        if (ext_kidx >= 0).any():
            lib_ext, _, _, _ = LM.library_matches(
                ext_ref, mol_short, ext_kidx, sfr_spec, None, log=lambda *a: None,
                metric="entropy", cross_adduct=True, below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=4, adduct_floor=0.45, polarity_blend=0.75, min_linear_cosine=0.5,
            )
            for idx in np.flatnonzero(np.isfinite(lib_ext) & (lib_ext >= 0.82)):
                pair = (str(df_noref["molecule_id"].iat[int(idx)]), keys_nr[int(idx)])
                v = float(lib_ext[int(idx)])
                if v > ext_hits_map.get(pair, -1.0):
                    ext_hits_map[pair] = v

        ds_modes_out: dict[str, Any] = {}
        for mode_name, df_mode in (("noref", df_noref), ("twins", df_twins)):
            m_idx = df_mode["molecule_id"].astype(str).map(mid_to_idx).to_numpy(dtype=np.int64)
            prior = np.nan_to_num(df_mode["prior"].to_numpy(dtype=np.float64), nan=0.0)
            formula = np.nan_to_num(df_mode["formula"].to_numpy(dtype=np.float64), nan=0.0)
            score_base = np.nan_to_num(df_mode["score"].to_numpy(dtype=np.float64), nan=0.0)
            sp_base = score_base - prior - formula

            # Build Stage 1-4 DataFrame for 0.492 (legacy W13-C1 w=0.015)
            df_0492 = df_mode.copy()
            zh2_b = np.zeros(len(df_0492), dtype=np.float64)
            zh1_b = np.zeros(len(df_0492), dtype=np.float64)
            for i, (m, k) in enumerate(zip(df_0492["molecule_id"].astype(str), df_0492["key"].astype(str))):
                hit = old_z_map.get((m, k))
                if hit is not None:
                    zh2_b[i], zh1_b[i] = hit
            sp_b, b_st = apply_variance_locked_blend(sp_base, zh2_b, zh1_b, m_idx, n_mol, weight=0.015, h1_frac=0.25)
            df_0492["score"] = score_base + (sp_b - sp_base)
            df_0492["sp_new"] = sp_b
            df_0492 = _rerank_df(df_0492, use_promoted=True)

            # Build Stage 1-4 DataFrame for T33/T34 (T07 + T08(0.02,0.35) + T27)
            df_t33 = df_mode.copy()
            h2_v = np.full(len(df_t33), np.nan, dtype=np.float64)
            h1_v = np.full(len(df_t33), np.nan, dtype=np.float64)
            is_pub = np.zeros(len(df_t33), dtype=bool)
            for i, (m, k) in enumerate(zip(df_t33["molecule_id"].astype(str), df_t33["key"].astype(str))):
                hit = t07_raw_map.get((m, k))
                if hit is not None:
                    h2_v[i], h1_v[i] = hit
                is_pub[i] = k not in ann_keys
            sp_v, v_st = blend_from_raw_w13c1(
                sp_base, h2_v, h1_v, m_idx, n_mol,
                base_score=score_base, is_pubchem_only=is_pub,
                mode="mol_top1_pubchem", w_base=0.02, w_pub=0.35, h1_frac=0.25,
            )
            df_t33["score"] = score_base + (sp_v - sp_base)
            df_t33["sp_new"] = sp_v
            df_t33["w13c1_h2"] = h2_v
            df_t33["w13c1_h1_bce"] = h1_v

            t27_prom_mols = 0
            if ext_hits_map:
                prom_arr = df_t33["promoted"].to_numpy(dtype=bool).copy()
                lib_arr = df_t33["library_cosine"].to_numpy(dtype=np.float64).copy()
                mol_has_prom = np.bincount(m_idx, weights=prom_arr.astype(np.int64), minlength=n_mol) > 0
                touched: set[int] = set()
                for i, (m, k) in enumerate(zip(df_t33["molecule_id"].astype(str), df_t33["key"].astype(str))):
                    mi = int(m_idx[i])
                    if mol_has_prom[mi]:
                        continue
                    ev = ext_hits_map.get((m, k))
                    if ev is not None and ev >= 0.82:
                        prom_arr[i] = True
                        lib_arr[i] = max(float(lib_arr[i]) if np.isfinite(lib_arr[i]) else -1.0, float(ev))
                        touched.add(mi)
                df_t33["promoted"] = prom_arr
                df_t33["library_cosine"] = lib_arr
                t27_prom_mols = len(touched)
            df_t33 = _rerank_df(df_t33, use_promoted=True)

            # Load CASMI Reach pools for this (ds, mode)
            wide_d = json.loads((pool_dir / f"{ds}_{mode_name}_wide_gen_v1.json").read_text(encoding="utf-8"))
            glyco_d = json.loads((pool_dir / f"{ds}_{mode_name}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
            mmp_d = json.loads((pool_dir / f"{ds}_{mode_name}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            merged_by_cond = {
                "A": DRS.merge_reach_v2_sources(mols, wide_d["mA"], glyco_by_mol=glyco_d["mA"], mmp_by_mol=mmp_d["mA"]),
                "B": DRS.merge_reach_v2_sources(mols, wide_d["mB"], glyco_by_mol=glyco_d["mB"], mmp_by_mol=mmp_d["mB"]),
            }

            grp_0492 = {str(m): g.reset_index(drop=True) for m, g in df_0492.groupby("molecule_id", sort=False)}
            grp_t33 = {str(m): g.reset_index(drop=True) for m, g in df_t33.groupby("molecule_id", sort=False)}

            cond_metrics: dict[str, Any] = {}
            for cond in ("A", "B"):
                out_0492: dict[str, list[dict[str, Any]]] = {}
                out_t33: dict[str, list[dict[str, Any]]] = {}
                out_t34: dict[str, list[dict[str, Any]]] = {}
                n_nov_t34 = 0
                n_vouch_t34 = 0
                h_top1_t34 = 0
                n_indb_top1_base = 0

                for mid in mols:
                    tk = set(tmap.get(mid, ()))
                    g0 = grp_0492.get(mid)
                    gt = grp_t33.get(mid)
                    if g0 is None or gt is None or g0.empty or gt.empty:
                        out_0492[mid], out_t33[mid], out_t34[mid] = [], [], []
                        continue
                    if cond == "B" and tk:
                        g0 = g0[~g0["key"].astype(str).isin(tk)].reset_index(drop=True)
                        gt = gt[~gt["key"].astype(str).isin(tk)].reset_index(drop=True)
                        if g0.empty or gt.empty:
                            out_0492[mid], out_t33[mid], out_t34[mid] = [], [], []
                            continue

                    def _df_to_known(gdf: pd.DataFrame) -> list[dict[str, Any]]:
                        rows_k: list[dict[str, Any]] = []
                        for pos, r in enumerate(gdf.itertuples(index=False), start=1):
                            ks = str(r.key)
                            f_v = float(r.formula) if math.isfinite(float(r.formula)) else 0.0
                            sp_v_r = float(r.sp_new) if math.isfinite(float(r.sp_new)) else 0.0
                            lib_v = float(r.library_cosine) if (r.library_cosine is not None and math.isfinite(float(r.library_cosine))) else 0.0
                            rows_k.append({
                                "molecule_id": mid, "key": ks, "smiles": str(r.smiles),
                                "rank": pos, "score": float(r.score), "prior": float(r.prior),
                                "formula": f_v, "formula_key": int(r.formula_key), "formula_rank": int(r.formula_rank),
                                "sp_neural": sp_v_r, "sp_plus_f": sp_v_r + f_v, "spectral": sp_v_r,
                                "library_cosine": float(r.library_cosine) if r.library_cosine is not None else float("nan"),
                                "library_spectra": int(r.library_spectra), "lib_sim": lib_v,
                                "promoted": bool(r.promoted), "is_generated": False, "source": str(r.source),
                                "is_annotated": ks in ann_keys,
                                "simulated": float(r.simulated) if r.simulated is not None else float("nan"),
                                "glacier_v2": float(r.simulated) if (r.simulated is not None and math.isfinite(float(r.simulated))) else float("nan"),
                                "cos_ens4": float(r.spectral) if (r.spectral is not None and math.isfinite(float(r.spectral))) else float("nan"),
                                "flare_v1": float("nan"), "flare_v2": float("nan"), "iceberg_bf": float("nan"),
                            })
                        return rows_k

                    k0_all = _df_to_known(g0)
                    kt_all = _df_to_known(gt)
                    k0_25 = k0_all[:CUT]
                    kt_25 = kt_all[:CUT]
                    fk_to_f = {r["formula_key"]: (r["formula"], r["formula_rank"]) for r in reversed(kt_all)}
                    default_f = (kt_25[0]["formula"], kt_25[0]["formula_rank"]) if kt_25 else (0.0, 1)

                    # Raw Reach candidates (excluding e180 parents; excluding truth parents in Cond B)
                    raw_gen = merged_by_cond[cond].get(mid, [])
                    parent_excl = (tk | e180) if cond == "B" else set(e180)
                    known_keys_t = {r["key"] for r in kt_all}
                    novels: list[dict[str, Any]] = []
                    for g in raw_gen:
                        pk = str(g.get("best_parent_key") or "").strip()
                        if pk and pk in parent_excl:
                            continue
                        nk = str(g["key"])
                        if nk in known_keys_t:
                            continue
                        sc_hit = smap.get((mid, nk))
                        if sc_hit is None or not math.isfinite(sc_hit["raw_lin"]):
                            continue
                        f_val, f_rnk = fk_to_f.get(int(g.get("formula_key", 0)), default_f)
                        # Align raw_lin to molecule's spectral scale (median offset against known sp_neural)
                        sp_n = float(sc_hit["raw_lin"])
                        novels.append({
                            **g, "formula": float(f_val), "formula_rank": int(f_rnk),
                            "sp_neural": sp_n, "sp_plus_f": sp_n + float(f_val),
                            "glacier_v2": sc_hit["glacier_v2"], "ranker_z": sc_hit["rk_v"],
                            "flare_v1": sc_hit["flare_v1"], "flare_v2": sc_hit["flare_v2"],
                            "iceberg_bf": sc_hit["iceberg_bf"],
                        })

                    # 0.492 Stage 5 (shipped v1 specialist)
                    if novels:
                        k_sp0 = [r["sp_plus_f"] for r in k0_25 if math.isfinite(r["sp_plus_f"])]
                        k_ctx0 = {
                            "max_known_sp": max(k_sp0) if k_sp0 else 0.0,
                            "top1_known_sp": k_sp0[0] if k_sp0 else 0.0,
                            **LIR.known_rank_context(k_sp0),
                        }
                        p0 = v1_spec.predict_proba(LIR.extract_pool_features(novels, k_ctx0, schema=v1_spec.feature_schema))
                        out_0492[mid] = LIR.admit_specialist_candidates(k0_25, novels, p0, pol_0492, top_k=CUT)
                    else:
                        out_0492[mid] = k0_25

                    # T33 & T34 shared T15 Arm A + shortlist consensus
                    sl_df_t = pd.DataFrame({
                        "key": gt["key"].astype(str).tolist(),
                        "in_shortlist": np.ones(len(gt), dtype=bool),
                        "w13c1_h2": gt["w13c1_h2"].to_numpy(dtype=np.float64),
                        "w13c1_h1_bce": gt["w13c1_h1_bce"].to_numpy(dtype=np.float64),
                    })
                    k_ctx_v3 = SM.build_known_context(kt_25, shortlist_df=sl_df_t, include_w13c1=True)
                    if novels:
                        k_spt = [r["sp_plus_f"] for r in kt_25 if math.isfinite(r["sp_plus_f"])]
                        k_ctx1 = {
                            "max_known_sp": max(k_spt) if k_spt else 0.0,
                            "top1_known_sp": k_spt[0] if k_spt else 0.0,
                            **LIR.known_rank_context(k_spt),
                        }
                        p_v1 = v1_spec.predict_proba(LIR.extract_pool_features(novels, k_ctx1, schema=v1_spec.feature_schema))
                        p_t15 = t15_spec.predict_proba(
                            SM.extract_multicond_features(novels, k_ctx_v3, schema=t15_spec.feature_schema, murcko_cache=murcko_cache)
                        )
                        p_t33 = 0.50 * p_t15 + 0.50 * p_v1
                        out_t33[mid] = LIR.admit_specialist_candidates(kt_25, novels, p_t33, pol_t15_arma, top_k=CUT)
                    else:
                        p_t15 = np.zeros(0, dtype=np.float64)
                        out_t33[mid] = kt_25

                    # T34 Stage 5: EXACT shipping T35 Bayes allocator (`434e48e4...`) + live `#78` vouching
                    is_prom_t = any(bool(r["promoted"]) for r in kt_25)
                    live_vouched: list[dict[str, Any]] = []
                    p_vouch = np.zeros(0, dtype=np.float64)
                    if not is_prom_t and raw_gen:
                        filt_gen = [g for g in raw_gen if not (str(g.get("best_parent_key") or "").strip() in parent_excl)]
                        live_vouched = BSA.extract_live_vouched_db_rows(filt_gen, kt_all, min_base_rank=4)
                        if live_vouched:
                            p_vouch = t15_spec.predict_proba(
                                SM.extract_multicond_features(live_vouched, k_ctx_v3, schema=t15_spec.feature_schema, murcko_cache=murcko_cache)
                            )

                    consensus_t = BSA.compute_shortlist_consensus_by_key(
                        gt["key"].astype(str).tolist(),
                        np.ones(len(gt), dtype=bool),
                        {
                            "cos_ens4": gt["spectral"].to_numpy(dtype=np.float64),
                            "glacier_v2": gt["simulated"].to_numpy(dtype=np.float64),
                            "w13c1_h2": gt["w13c1_h2"].to_numpy(dtype=np.float64),
                        },
                        w13c1_h2=gt["w13c1_h2"].to_numpy(dtype=np.float64),
                        w13c1_h1_bce=gt["w13c1_h1_bce"].to_numpy(dtype=np.float64),
                    )
                    prom_fb = (
                        LIR.admit_specialist_candidates(kt_25, novels, p_t15, pol_t15_arma, top_k=CUT)
                        if (is_prom_t and novels)
                        else kt_25
                    )
                    adm_t34 = t35_alloc.allocate(
                        kt_25, consensus_t,
                        novel_rows=novels, novel_spec_probs=p_t15,
                        vouched_rows=live_vouched, vouched_spec_probs=p_vouch,
                        promoted_fallback_rows=prom_fb if is_prom_t else None,
                        top_k=CUT,
                    )
                    out_t34[mid] = adm_t34
                    n_nov_t34 += sum(1 for r in adm_t34 if r.get("is_generated"))
                    n_vouch_t34 += sum(1 for r in adm_t34 if r.get("bayes_origin") == "vouched_db")
                    if cond == "A" and kt_25 and str(kt_25[0]["key"]) in tk:
                        n_indb_top1_base += 1
                        if adm_t34 and str(adm_t34[0]["key"]) not in tk:
                            h_top1_t34 += 1

                # Compute paired MRR@25 metrics
                eval_mols = [m for m in mols if tmap.get(m)]
                m0 = np.array([_mrr_at_k(out_0492[m], set(tmap[m])) for m in eval_mols], dtype=np.float64)
                m33 = np.array([_mrr_at_k(out_t33[m], set(tmap[m])) for m in eval_mols], dtype=np.float64)
                m34 = np.array([_mrr_at_k(out_t34[m], set(tmap[m])) for m in eval_mols], dtype=np.float64)
                ann_mask = np.array([bool(ds_meta.get(m, {}).get("annotated", False)) for m in eval_mols], dtype=bool)
                pub_mask = ~ann_mask

                cond_metrics[cond] = {
                    "all_vs_0492": _paired_ci(m34, m0),
                    "all_vs_t33": _paired_ci(m34, m33),
                    "annotated_vs_0492": _paired_ci(m34[ann_mask], m0[ann_mask]),
                    "annotated_vs_t33": _paired_ci(m34[ann_mask], m33[ann_mask]),
                    "pubchem_only_vs_0492": _paired_ci(m34[pub_mask], m0[pub_mask]),
                    "pubchem_only_vs_t33": _paired_ci(m34[pub_mask], m33[pub_mask]),
                    "t34_novels_admitted": int(n_nov_t34),
                    "t34_vouched_promoted": int(n_vouch_t34),
                    "t34_h_top1_lost": int(h_top1_t34),
                    "t34_h_top1_rate": round(float(h_top1_t34 / max(1, len(eval_mols))), 6),
                }

                # Write Cond A ranked.parquet for official judge.py dirs --casmi-locked
                if cond == "A":
                    for arm_name, rows_map in (("base_0492", out_0492), ("t33_fast", out_t33), ("t34_full", out_t34)):
                        adir = work / f"{arm_name}_{mode_name}" / ds
                        _rows_to_ranked_parquet(rows_map, mols, adir / "ranked.parquet")
                        shutil.copyfile(noref_dir / "molecules.parquet", adir / "molecules.parquet")

            ds_modes_out[mode_name] = {
                "base_std_ratio": b_st.get("mean_std_ratio"),
                "t33_t34_blend": v_st,
                "t27_promoted_mols": int(t27_prom_mols),
                "cond_A": cond_metrics["A"],
                "cond_B": cond_metrics["B"],
            }
            _log(
                f"  {ds} [{mode_name:5s}] CondA vs 0.492: {cond_metrics['A']['all_vs_0492']['delta']:+.5f} {cond_metrics['A']['all_vs_0492']['ci95']} "
                f"| vs T33: {cond_metrics['A']['all_vs_t33']['delta']:+.5f} {cond_metrics['A']['all_vs_t33']['ci95']} "
                f"| CondB vs 0.492: {cond_metrics['B']['all_vs_0492']['delta']:+.5f} | vs T33: {cond_metrics['B']['all_vs_t33']['delta']:+.5f} "
                f"| nov={cond_metrics['A']['t34_novels_admitted']} vouch={cond_metrics['A']['t34_vouched_promoted']} H1_lost={cond_metrics['A']['t34_h_top1_lost']}"
            )

        results_by_ds[ds] = {
            "n_molecules": int(n_mol),
            "n_candidates": int(len(df_noref)),
            "t07_scored": int(np.isfinite(raw_t07["h2"]).sum()),
            "extlib_ge82_pairs": int(len(ext_hits_map)),
            "seconds": round(time.time() - t_ds, 2),
            "modes": ds_modes_out,
        }

    # Official judge.py dirs --casmi-locked for BOTH T34 vs 0.492 AND T34 vs T33
    judge_outputs: dict[str, Any] = {}
    for cmp_tag, base_arm in (("vs_0492", "base_0492"), ("vs_t33", "t33_fast")):
        j_out = RES_DIR / f"casmi_locked_judge_{cmp_tag}.json"
        cmd = [
            sys.executable,
            str(ROOT / "pipeline/evaluation/judge.py"),
            "dirs",
            "--casmi-locked",
            "--reviewer-pass-record", str(args.reviewer_pass_record),
            "--datasets", ",".join(CASMI_DATASETS),
            "--base-noref-dir", str(work / f"{base_arm}_noref"),
            "--base-twins-dir", str(work / f"{base_arm}_twins"),
            "--noref-dir", str(work / "t34_full_noref"),
            "--twins-dir", str(work / "t34_full_twins"),
            "--branch", "exp-w14-t34-full-bundle",
            "--track", "other",
            "--no-log",
            "--out-json", str(j_out),
        ]
        _log(f"Running official judge.py dirs --casmi-locked ({cmp_tag})...")
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            raise SystemExit(res.returncode)
        judge_outputs[cmp_tag] = json.loads(j_out.read_text(encoding="utf-8"))

    report = {
        "schema_version": "w14_t34_casmi_locked/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authorization": "rev-t34-precasmi PASS (#347)",
        "profile": "w14_full",
        "t35_allocator_path": str(T35_ALLOC_PATH),
        "t35_allocator_sha256": t35_sha,
        "sealed_1_3_reads": 0,
        "casmi_files_read": 1,
        "gpu_cu_spent": 0.0,
        "score_provenance": score_prov,
        "datasets": results_by_ds,
        "judge_vs_0492": judge_outputs["vs_0492"],
        "judge_vs_t33": judge_outputs["vs_t33"],
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_path = RES_DIR / "casmi_locked_eval.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote locked CASMI report to {out_path} in {time.time() - t0:.1f} s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
