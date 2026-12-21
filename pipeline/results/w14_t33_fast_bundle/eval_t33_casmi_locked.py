"""Single locked external CASMI check for Wave 14 T33 (`w14_fast_bundle`, post `rev-t33-precasmi-v4 PASS`).

Evaluates `T07` (per-candidate neutral formula + 51-vocab adduct inference) + `T08` (`mol_top1_pubchem`
conditional blend at `w_base=0.02, w_pub=0.35`, `stdR==1.0`) + `T27` (`extlib_gapfill_0iso.parquet`,
`cutoff>=0.82, min_matched>=4`, firing ONLY on unpromoted molecules, `hidden=None` by design)
paired against the shipped `0.492` W13-C1 baseline (`w=0.015`, uniform, legacy formula/adduct, no T27)
on `CASMI 2022 transfer` (468) and `CASMI 2017` (164) across `noref`, `twins`, `nolib`,
using official `judge.py dirs --casmi-locked`.
Zero fitting or tuning on CASMI; 0.0 CU CPU-only.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import judge  # noqa: E402
from pipeline.isomer_rank import library_match as LM  # noqa: E402
from pipeline.isomer_rank import score as rank_score  # noqa: E402
from pipeline.isomer_rank.cosine import BELOW_PRECURSOR  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.subformula_ranker.conditional_blend import blend_from_raw_w13c1  # noqa: E402
from pipeline.subformula_ranker.scorer import (  # noqa: E402
    SubformulaRankerScorer,
    apply_variance_locked_blend,
)

RES_DIR = Path(__file__).resolve().parent
CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
STAGE_BASE = INPUTS / "casmi_reach_v2_cache" / "stage_base"
CKPT = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
EXTLIB_PQ = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
REVIEW_REC = RES_DIR / "rev_t33_precasmi_v4_pass.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _rerank_df(df: pd.DataFrame, *, use_promoted: bool) -> pd.DataFrame:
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


def _load_ann_keys() -> set[str]:
    flags_df = pq.read_table(INPUTS / "eval_boardsim_ac" / "candidate_index_flags.parquet").to_pandas()
    ann_mask = np.zeros(len(flags_df), dtype=bool)
    for col in rank_score.ANNOTATION_FLAGS:
        if col in flags_df.columns:
            ann_mask |= flags_df[col].fillna(False).to_numpy(dtype=bool)
    return set(flags_df.loc[ann_mask, "key"].astype(str).tolist())


def main() -> int:
    judge.enforce_casmi_guard(
        CASMI_DATASETS,
        casmi_locked=True,
        reviewer_pass_record=REVIEW_REC,
    )
    t0 = time.time()
    _log("=== T33 LOCKED External CASMI Check (CASMI 2022 transfer + CASMI 2017) ===")

    scorer = SubformulaRankerScorer(CKPT, device="cpu", use_amp=False)
    ext_ref = Reference.from_parquet(EXTLIB_PQ)
    ann_keys = _load_ann_keys()
    _log(f"Loaded W13-C1 scorer, T27 extlib ({ext_ref.n:,} spectra, {len(ext_ref.keys):,} keys), {len(ann_keys):,} ann keys")

    work = OUT / "w14_t33_casmi_locked_dirs"
    for sub in ("base_noref", "base_twins", "base_nolib", "var_noref", "var_twins", "var_nolib"):
        (work / sub).mkdir(parents=True, exist_ok=True)

    meta_by_ds: dict[str, Any] = {}
    for ds in CASMI_DATASETS:
        t_ds = time.time()
        noref_dir = STAGE_BASE / ds / "noref"
        twins_dir = STAGE_BASE / ds / "twins"
        rec = json.loads((noref_dir / "record.json").read_text(encoding="utf-8"))
        spectra_path = Path(rec["input"]["spectra"])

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

        # Score BOTH legacy (0.492 baseline) AND T07 (per_candidate_formula=True, infer_missing_adduct=True)
        raw_old = scorer.score_shortlist(
            mol_short=mol_short,
            smiles_short=smiles_short,
            mol_spectra=mol_spectra,
            n_mol=n_mol,
            per_candidate_formula=False,
            infer_missing_adduct=False,
        )
        raw_t07 = scorer.score_shortlist(
            mol_short=mol_short,
            smiles_short=smiles_short,
            mol_spectra=mol_spectra,
            n_mol=n_mol,
            per_candidate_formula=True,
            infer_missing_adduct=True,
        )
        old_z_map = {
            (str(m), str(k)): (float(zh2), float(zh1))
            for m, k, zh2, zh1 in zip(df_noref["molecule_id"].astype(str), df_noref["key"].astype(str), raw_old["z_h2"], raw_old["z_h1_bce"])
        }
        t07_raw_map = {
            (str(m), str(k)): (float(h2), float(h1))
            for m, k, h2, h1 in zip(df_noref["molecule_id"].astype(str), df_noref["key"].astype(str), raw_t07["h2"], raw_t07["h1_bce"])
        }

        # T27 extlib_gapfill scores (hidden=None by design: 0iso parquet contains zero isomers of primary ref)
        keys_nr = df_noref["key"].astype(str).tolist()
        ext_kidx = ext_ref.key_index(keys_nr)
        ext_hits_map: dict[tuple[str, str], float] = {}
        if (ext_kidx >= 0).any():
            lib_ext, _, _, _ = LM.library_matches(
                ext_ref,
                mol_short,
                ext_kidx,
                sfr_spec,
                None,
                log=lambda *a: None,
                metric="entropy",
                cross_adduct=True,
                below_precursor=BELOW_PRECURSOR,
                min_matched_peaks=4,
                adduct_floor=0.45,
                polarity_blend=0.75,
                min_linear_cosine=0.5,
            )
            for idx in np.flatnonzero(np.isfinite(lib_ext) & (lib_ext >= 0.82)):
                pair = (str(df_noref["molecule_id"].iat[int(idx)]), keys_nr[int(idx)])
                v = float(lib_ext[int(idx)])
                if v > ext_hits_map.get(pair, -1.0):
                    ext_hits_map[pair] = v

        mode_stats: dict[str, Any] = {}
        for mode_name, df_mode, use_prom in (
            ("noref", df_noref, True),
            ("twins", df_twins, True),
            ("nolib", df_noref, False),
        ):
            m_idx = df_mode["molecule_id"].astype(str).map(mid_to_idx).to_numpy(dtype=np.int64)
            prior = np.nan_to_num(df_mode["prior"].to_numpy(dtype=np.float64), nan=0.0)
            formula = np.nan_to_num(df_mode["formula"].to_numpy(dtype=np.float64), nan=0.0)
            score_base = np.nan_to_num(df_mode["score"].to_numpy(dtype=np.float64), nan=0.0)
            sp_base = score_base - prior - formula

            # 1) Baseline 0.492: legacy W13-C1 w=0.015 uniform, no T27
            df_b = df_mode.copy()
            zh2_b = np.zeros(len(df_b), dtype=np.float64)
            zh1_b = np.zeros(len(df_b), dtype=np.float64)
            for i, (m, k) in enumerate(zip(df_b["molecule_id"].astype(str), df_b["key"].astype(str))):
                hit = old_z_map.get((m, k))
                if hit is not None:
                    zh2_b[i], zh1_b[i] = hit
            sp_b, b_st = apply_variance_locked_blend(sp_base, zh2_b, zh1_b, m_idx, n_mol, weight=0.015, h1_frac=0.25)
            df_b["score"] = score_base + (sp_b - sp_base)
            df_b = _rerank_df(df_b, use_promoted=use_prom)
            b_dir = work / f"base_{mode_name}" / ds
            b_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(df_b, preserve_index=False), b_dir / "ranked.parquet")
            shutil.copyfile(noref_dir / "molecules.parquet", b_dir / "molecules.parquet")

            # 2) Variant w14_fast_bundle (T07 + T08 + T27):
            df_v = df_mode.copy()
            h2_v = np.full(len(df_v), np.nan, dtype=np.float64)
            h1_v = np.full(len(df_v), np.nan, dtype=np.float64)
            is_pub = np.zeros(len(df_v), dtype=bool)
            for i, (m, k) in enumerate(zip(df_v["molecule_id"].astype(str), df_v["key"].astype(str))):
                hit = t07_raw_map.get((m, k))
                if hit is not None:
                    h2_v[i], h1_v[i] = hit
                is_pub[i] = k not in ann_keys
            sp_v, v_st = blend_from_raw_w13c1(
                sp_base,
                h2_v,
                h1_v,
                m_idx,
                n_mol,
                base_score=score_base,
                is_pubchem_only=is_pub,
                mode="mol_top1_pubchem",
                w_base=0.02,
                w_pub=0.35,
                h1_frac=0.25,
            )
            df_v["score"] = score_base + (sp_v - sp_base)

            t27_prom_mols = 0
            t27_prom_cands = 0
            if use_prom and ext_hits_map:
                prom_arr = df_v["promoted"].to_numpy(dtype=bool).copy()
                lib_arr = df_v["library_cosine"].to_numpy(dtype=np.float64).copy()
                mol_has_prom = np.bincount(m_idx, weights=prom_arr.astype(np.int64), minlength=n_mol) > 0
                touched_mols: set[int] = set()
                for i, (m, k) in enumerate(zip(df_v["molecule_id"].astype(str), df_v["key"].astype(str))):
                    mi = int(m_idx[i])
                    if mol_has_prom[mi]:
                        continue
                    ev = ext_hits_map.get((m, k))
                    if ev is not None and ev >= 0.82:
                        prom_arr[i] = True
                        lib_arr[i] = max(float(lib_arr[i]) if np.isfinite(lib_arr[i]) else -1.0, float(ev))
                        t27_prom_cands += 1
                        touched_mols.add(mi)
                df_v["promoted"] = prom_arr
                df_v["library_cosine"] = lib_arr
                t27_prom_mols = len(touched_mols)

            df_v = _rerank_df(df_v, use_promoted=use_prom)
            v_dir = work / f"var_{mode_name}" / ds
            v_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(df_v, preserve_index=False), v_dir / "ranked.parquet")
            shutil.copyfile(noref_dir / "molecules.parquet", v_dir / "molecules.parquet")

            mode_stats[mode_name] = {
                "base_std_ratio": b_st.get("mean_std_ratio"),
                "var_blend": v_st,
                "t27_promoted_cands": t27_prom_cands,
                "t27_promoted_mols": t27_prom_mols,
            }

        meta_by_ds[ds] = {
            "n_molecules": n_mol,
            "n_candidates": len(df_noref),
            "t07_scored": int(np.isfinite(raw_t07["h2"]).sum()),
            "extlib_ge82_pairs": len(ext_hits_map),
            "seconds": round(time.time() - t_ds, 2),
            "modes": mode_stats,
        }
        _log(
            f"  {ds}: {n_mol} mols, {len(df_noref):,} cands, t27_prom_mols(noref/twins)="
            f"{mode_stats['noref']['t27_promoted_mols']}/{mode_stats['twins']['t27_promoted_mols']} in {meta_by_ds[ds]['seconds']} s"
        )

    judge_out = RES_DIR / "casmi_external_locked_judge.json"
    cmd = [
        sys.executable,
        str(ROOT / "pipeline/evaluation/judge.py"),
        "dirs",
        "--casmi-locked",
        "--reviewer-pass-record", str(REVIEW_REC),
        "--datasets", ",".join(CASMI_DATASETS),
        "--base-noref-dir", str(work / "base_noref"),
        "--base-twins-dir", str(work / "base_twins"),
        "--base-nolib-dir", str(work / "base_nolib"),
        "--noref-dir", str(work / "var_noref"),
        "--twins-dir", str(work / "var_twins"),
        "--nolib-dir", str(work / "var_nolib"),
        "--branch", "exp-w14-t33-fast-bundle",
        "--track", "other",
        "--no-log",
        "--out-json", str(judge_out),
    ]
    _log("Running official judge.py dirs --casmi-locked ...")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)

    judge_payload = json.loads(judge_out.read_text(encoding="utf-8"))
    report = {
        "schema_version": "w14_t33_casmi_external_locked/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authorization": "rev-t33-precasmi-v4 PASS (#253)",
        "profile": "w14_fast_bundle",
        "baseline": "wave_d_s4_t1a_v2_t1c_reach_v4_shift_p59v2_fb_w13c1",
        "scope_note": (
            "Evaluates T07 + T08 (0.02, 0.35) + T27 (extlib_gapfill_0iso.parquet >=0.82, min_matched>=4, "
            "hidden=None by design because 0iso contains zero isomers of primary reference) on "
            "casmi_reach_v2_cache/stage_base (known-candidate Stage 1-4) paired against 0.492 W13-C1 baseline. "
            "T15 Arm A Stage 5 was independently verified on CASMI in T15 (H_top1 == 0.0)."
        ),
        "t27_hidden_design_note": "hidden=None by design: extlib_gapfill_0iso.parquet only fires on molecules with zero primary-library promotion at >=0.82, min_matched>=4; CASMI external spectra are not excluded from extlib_gapfill_0iso.parquet, so T27 noref/twins promotion counts are explicitly reported per dataset.",
        "datasets_meta": meta_by_ds,
        "judge": judge_payload,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path = RES_DIR / "casmi_external_locked_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
