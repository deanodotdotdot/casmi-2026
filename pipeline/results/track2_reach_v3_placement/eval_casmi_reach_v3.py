"""Single locked external CASMI LAO evaluation for Reach v3 tiered placement (Idea #15).

Every subcommand enforces BOTH `judge.enforce_casmi_guard` and `colab_batch_score.enforce_casmi_lock`
with `--casmi-locked --reviewer-pass-record <path>` BEFORE reading any CASMI file.

Zero fitting or tuning on CASMI: loads the frozen `dev04` production specialists and compares:
  - `reach_v2_shipped`: frozen `INPUTS/track2_deep_reach_wide/production_specialist` + `REACH_V2_POLICY`
  - `reach_v3_tiered`:  frozen `production_specialist_live_tiered` (pure-NumPy JSON HGBR) + shipped tiered policy
  - `reach_v3_spec_v2_policy` (info only): `production_specialist_live_tiered` + `REACH_V2_POLICY`

Pre-registered external stop rule (fixed before pre-run review and before any CASMI read):
  HARD FAIL (do not merge) if any of the following holds across `casmi2022_transfer` / `casmi2017`:
    1. Any generated candidate at place 1 (`place1_gen > 0`) or any place-1 loss (`H_top1 < 0.0`) in any mode.
    2. `mean_gen_in_top25 > 2.0` on any stratum in any mode.
    3. `casmi2022_transfer` `pubchem_only` Condition A harm `H_mrr25 < -0.0050` (either mode), OR paired
       `delta_H_mrr25 < -0.0030` vs. `reach_v2_shipped` with 95% CI wholly below 0.
    4. `casmi2022_transfer` `pubchem_only` (`noref`) paired `delta_net25 < -0.0030` vs. `reach_v2_shipped`
       with 95% CI wholly below 0.
    5. Overall regression vs. `reach_v2_shipped`: paired `delta_net25 < -0.0020` with 95% CI wholly below 0
       on `casmi2022_transfer` `all` (`noref`), `casmi2022_transfer` `annotated` (`noref`), or
       `casmi2017` `all` (`noref`).
    6. `reach_v3_tiered` absolute `net_p25 <= 0.0` on `casmi2022_transfer` `all` (`noref`) or `casmi2017` `all` (`noref`).

Subcommands (all require `--casmi-locked --reviewer-pass-record <path>`):
  base        Run `stage.py --profile wave_d_s4_t1a` (noref + twins in one pass) on CASMI 2022 and CASMI 2017.
  pools       Build the shipped `live` Stage-1 pools (wide 10/6/10 + glyco_live + mmp_live), Conditions A & B,
              both modes; write 0-CU Colab plan if > 10,000 unique pairs (else ready for `score-local`).
  score-local Score <= 10,000 unique CASMI pairs on local CPU via `colab_batch_score.py --mode local`.
  evaluate    Verify Stage-2 score provenance, place both policies on identical pools, write
              `casmi_external_lao.json`, and apply the pre-registered stop rule.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import catalog as eval_catalog
from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge
from pipeline.formula_to_isomer import glyco_recomb as GR
from pipeline.formula_to_isomer import mmp_edit_gen as MEG
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import deep_reach_wide as DRW
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import spectral_combiner_v2 as scv2
from pipeline.isomer_rank import stage as rank_stage
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.isomer_rank.stage import read_spectra
from pipeline.paths import INPUTS, OUT

RES_DIR = Path(__file__).resolve().parent
DEFAULT_CASMI_DATASETS: tuple[str, ...] = ("casmi2022_transfer", "casmi2017")
DEFAULT_MODES: tuple[str, ...] = ("noref", "twins")
DEFAULT_OUT = OUT / "track2_reach_v3_placement" / "casmi_external"
DEFAULT_OUT_JSON = RES_DIR / "casmi_external_lao.json"
DEFAULT_V2_MODEL_DIR = INPUTS / "track2_deep_reach_wide" / "production_specialist"
DEFAULT_V3_MODEL_DIR = OUT / "track2_reach_v3_placement" / "production_specialist_live_tiered"
WIDE_CFG = DRW.WideStage1Config(vnp1_cap=10, vnp2_cap=6, regio_cap=10, use_flare_v2=True)
REACH_V2_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2,
    protect_top_m=2,
    min_place=4,
    protect_library_hits=True,
    prob_threshold_slot1=0.12,
    prob_threshold_slot2=0.12,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.5,
)
REACH_V3_POLICY = LIR.SpecialistAdmissionPolicy(
    kmax=2,
    protect_top_m=2,
    min_place=4,
    protect_library_hits=True,
    prob_threshold_slot1=0.16,
    prob_threshold_slot2=0.16,
    min_sp_minus_maxk=-3.0,
    sp_slot_margin=1.0,
    regio_slot_margin=2.5,
    tier3_prob=0.70,
    tier3_margin=None,
    tier2_prob=0.90,
    tier2_margin=1.5,
)
PROFILE = "wave_d_s4_t1a"
SCORERS_REQUIRED = frozenset({"ens4", "glacier_v2", "flare_v1", "flare_v2", "iceberg"})
STAGE2_COLS = [
    "molecule_id",
    "key",
    "smiles",
    "cos_A_ema",
    "cos_B_ema",
    "cos_sim67",
    "cos_final30B",
    "flare_v1",
    "flare_v2",
    "glacier_v2",
    "iceberg_bf",
]
RENAME = {
    "glacier_v2_hybrid": "glacier_v2",
    "flare_v1_score": "flare_v1",
    "flare_v2_score": "flare_v2",
    "iceberg_hybrid": "iceberg_bf",
}
BOOT_SEED = 2026
N_BOOT = 10_000
GEN_PREFIXES = ("local_spec_", "deep_reach_")

# Pre-registered CASMI external stop rule thresholds (fixed before any CASMI read).
CASMI_STOP_RULE: dict[str, Any] = {
    "max_place1_gen": 0,
    "min_H_top1": 0.0,
    "max_mean_gen_in_top25": 2.0,
    "min_pubchem_condA_H": -0.0050,
    "min_pubchem_delta_H_ci_upper": -0.0030,
    "min_pubchem_delta_net25_ci_upper": -0.0030,
    "min_primary_delta_net25_ci_upper": -0.0020,
    "require_positive_abs_net25_all_noref": True,
}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _enforce_locks(datasets: Sequence[str], *, casmi_locked: bool, reviewer_pass_record: Path | None) -> None:
    """Enforce BOTH judge and colab_batch_score CASMI locks before touching any CASMI path."""
    judge.enforce_casmi_guard(
        datasets,
        casmi_locked=bool(casmi_locked),
        reviewer_pass_record=reviewer_pass_record,
    )
    for ds in datasets:
        ev_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        CBS.enforce_casmi_lock(
            dataset=ds,
            spectra_path=ev_dir / "spectra" / "spectra.parquet",
            casmi_locked=bool(casmi_locked),
            reviewer_pass_record=reviewer_pass_record,
        )


def _write_ranked_dir(out_dir: Path, mols_df: pd.DataFrame, rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["molecule_id", "key", "rank", "source", "is_generated", "prior"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "ranked.parquet", compression="zstd")


def _place_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    c = {"place_1": 0, "place_2": 0, "place_3": 0, "place_4": 0, "places_5_to_25": 0, "total_top25": 0}
    for r in rows:
        rnk = int(r.get("rank", 999))
        if rnk > LIR.CUT:
            continue
        is_g = bool(r.get("is_generated", False)) or str(r.get("source", "")).startswith(GEN_PREFIXES)
        if not is_g:
            continue
        c["total_top25"] += 1
        if rnk == 1:
            c["place_1"] += 1
        elif rnk == 2:
            c["place_2"] += 1
        elif rnk == 3:
            c["place_3"] += 1
        elif rnk == 4:
            c["place_4"] += 1
        else:
            c["places_5_to_25"] += 1
    return c


def _raw_linear_combiner_sp(
    rk: np.ndarray,
    gl: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    ic: np.ndarray,
    cv2_cfg: Mapping[str, Any],
) -> np.ndarray:
    ch_scales = cv2_cfg["channel_scales"]
    gw = cv2_cfg["global_weights"]
    grenorm = float(cv2_cfg["global_renorm"])
    ib_scale = float(cv2_cfg.get("iceberg_backfill_scale", 1.0))

    gl_eff = np.where(np.isfinite(gl), gl, np.where(np.isfinite(ic), ic * ib_scale, np.nan))
    raw_lin = np.zeros(len(rk), np.float64)
    w_tot = np.zeros(len(rk), np.float64)
    for cname, vals in (("ranker", rk), ("glacier", gl_eff), ("flare_v1", f1), ("flare_v2", f2)):
        w_c = float(gw[cname])
        s_c = float(ch_scales[cname])
        ok = np.isfinite(vals)
        raw_lin += np.where(ok, w_c * (vals / s_c), 0.0)
        w_tot += np.where(ok, w_c, 0.0)
    return np.where(w_tot > 0, (raw_lin / np.maximum(w_tot, 1e-12)) * grenorm, np.nan)


def _casmi_strata_masks(ds: str, mids: list[str]) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {"all": np.ones(len(mids), dtype=bool)}
    pop = eval_catalog.population(ds)
    id_col = "case_id" if "case_id" in pop.columns else "molecule_id"
    pop_u = pop.assign(_id_str=pop[id_col].astype(str)).drop_duplicates(subset=["_id_str"])
    p_idx = pop_u.set_index("_id_str").reindex(mids)
    in_pop = p_idx[id_col].notna().to_numpy()
    has_pub = "pubchem_only" in p_idx.columns
    has_tr = all(c in p_idx.columns for c in ("in_cleaned_reference", "in_legacy_tier1", "in_legacy_tier2"))
    has_nr = "n_target_references_surviving" in p_idx.columns
    pub = p_idx["pubchem_only"].fillna(False).astype(bool).to_numpy() if has_pub else np.zeros(len(mids), dtype=bool)
    if has_pub:
        masks["annotated"] = in_pop & (~pub)
        masks["pubchem_only"] = in_pop & pub
    if has_tr and has_nr:
        trained = (
            p_idx["in_cleaned_reference"].fillna(False).astype(bool).to_numpy()
            & (~p_idx["in_legacy_tier1"].fillna(False).astype(bool).to_numpy())
            & (~p_idx["in_legacy_tier2"].fillna(False).astype(bool).to_numpy())
        )
        reachable = (
            p_idx["structure_availability"].eq("independently_available").to_numpy()
            if "structure_availability" in p_idx.columns
            else np.ones(len(mids), dtype=bool)
        )
        no_ref = p_idx["n_target_references_surviving"].fillna(0).to_numpy(np.float64) == 0.0
        unseen_nr = in_pop & (~trained) & reachable & no_ref
        masks["unseen_noref"] = unseen_nr
        if has_pub:
            masks["unseen_noref_annotated"] = unseen_nr & (~pub)
            masks["unseen_noref_pubchem_only"] = unseen_nr & pub
    return masks


def _boot_ci(vec: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> list[float]:
    n = len(vec)
    if n == 0 or np.all(np.abs(vec) <= 1e-15) or n_boot <= 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, 1000):
        k = min(1000, n_boot - s)
        means[s : s + k] = vec[rng.integers(0, n, size=(k, n))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def _summarize_variant(
    ds: str,
    base_df: pd.DataFrame,
    var_a_df: pd.DataFrame,
    var_b_df: pd.DataFrame,
    ref_a_df: pd.DataFrame | None = None,
    ref_b_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    mids = base_df["molecule_id"].astype(str).tolist()
    bA = base_df.set_index(base_df["molecule_id"].astype(str)).reindex(mids)
    vA = var_a_df.set_index(var_a_df["molecule_id"].astype(str)).reindex(mids)
    vB = var_b_df.set_index(var_b_df["molecule_id"].astype(str)).reindex(mids)

    rr_bA = np.nan_to_num(bA["rr"].to_numpy(np.float64), nan=0.0)
    rr_vA = np.nan_to_num(vA["rr"].to_numpy(np.float64), nan=0.0)
    rr_vB = np.nan_to_num(vB["rr"].to_numpy(np.float64), nan=0.0)
    pl_bA = bA["place"].to_numpy(np.float64)
    pl_vA = vA["place"].to_numpy(np.float64)
    pl_vB = vB["place"].to_numpy(np.float64)
    n_gen_A = vA["n_gen_in_top25"].to_numpy(np.float64) if "n_gen_in_top25" in vA.columns else np.zeros(len(mids))

    ref_t = None
    if ref_a_df is not None and ref_b_df is not None:
        rA = ref_a_df.set_index(ref_a_df["molecule_id"].astype(str)).reindex(mids)
        rB = ref_b_df.set_index(ref_b_df["molecule_id"].astype(str)).reindex(mids)
        rrA = np.nan_to_num(rA["rr"].to_numpy(np.float64), nan=0.0)
        rrB = np.nan_to_num(rB["rr"].to_numpy(np.float64), nan=0.0)
        plB = rB["place"].to_numpy(np.float64)
        ref_t = (rrA - rr_bA, rrB, (np.isfinite(plB) & (plB <= LIR.CUT)).astype(np.float64))

    masks = _casmi_strata_masks(ds, mids)
    strata_out: dict[str, Any] = {}
    for sname, m in masks.items():
        n = int(m.sum())
        if n == 0:
            strata_out[sname] = {"n": 0}
            continue
        h_vec = rr_vA[m] - rr_bA[m]
        g_vec = rr_vB[m]
        h_top1 = float(((pl_vA[m] == 1).mean()) - ((pl_bA[m] == 1).mean()))
        hit_vec = (np.isfinite(pl_vB[m]) & (pl_vB[m] <= LIR.CUT)).astype(np.float64)
        net25_vec = 0.75 * h_vec + 0.25 * g_vec
        net35_vec = 0.65 * h_vec + 0.35 * g_vec
        rec: dict[str, Any] = {
            "n": n,
            "base_mrr25": round(float(rr_bA[m].mean()), 4),
            "condA_mrr25": round(float(rr_vA[m].mean()), 4),
            "H_mrr25": round(float(h_vec.mean()), 4),
            "H_mrr25_ci95": _boot_ci(h_vec),
            "H_top1": round(h_top1, 4),
            "harmed_count": int((h_vec < -1e-12).sum()),
            "G_mrr25": round(float(g_vec.mean()), 4),
            "G_hit25": round(float(hit_vec.mean()), 4),
            "mean_gen_in_top25": round(float(np.nanmean(n_gen_A[m])), 3),
            "net_p25": round(float(net25_vec.mean()), 4),
            "net_p25_ci95": _boot_ci(net25_vec),
            "net_p35": round(float(net35_vec.mean()), 4),
            "net_p35_ci95": _boot_ci(net35_vec),
        }
        if ref_t is not None:
            rh, rg, rhit = ref_t
            d_net25 = net25_vec - (0.75 * rh[m] + 0.25 * rg[m])
            d_net35 = net35_vec - (0.65 * rh[m] + 0.35 * rg[m])
            d_h = h_vec - rh[m]
            d_g = g_vec - rg[m]
            d_hit = hit_vec - rhit[m]
            rec["vs_reach_v2_shipped"] = {
                "delta_net25": round(float(d_net25.mean()), 4),
                "delta_net25_ci95": _boot_ci(d_net25),
                "delta_net35": round(float(d_net35.mean()), 4),
                "delta_net35_ci95": _boot_ci(d_net35),
                "delta_H_mrr25": round(float(d_h.mean()), 4),
                "delta_H_mrr25_ci95": _boot_ci(d_h),
                "delta_G_mrr25": round(float(d_g.mean()), 4),
                "delta_G_hit25": round(float(d_hit.mean()), 4),
                "better_count": int((d_net25 > 1e-12).sum()),
                "worse_count": int((d_net25 < -1e-12).sum()),
            }
        strata_out[sname] = rec
    return strata_out


def evaluate_casmi_stop_rule(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered CASMI external stop rule to the `reach_v3_tiered` summary."""
    failures: list[str] = []
    rule = CASMI_STOP_RULE
    v3_ds = payload.get("variants", {}).get("reach_v3_tiered", {}).get("datasets", {})
    place_counts = payload.get("variants", {}).get("reach_v3_tiered", {}).get("place_counts", {})

    for ds in ("casmi2022_transfer", "casmi2017"):
        if ds not in v3_ds:
            failures.append(f"missing dataset {ds} in reach_v3_tiered results")
            continue
        for mode in ("noref", "twins"):
            if mode not in v3_ds[ds]:
                failures.append(f"missing mode {ds}/{mode}")
                continue
            pc_m = place_counts.get(ds, {}).get(mode)
            if not isinstance(pc_m, Mapping):
                failures.append(f"missing place_counts for {ds}/{mode}")
            else:
                for cond in ("A", "B"):
                    if cond not in pc_m or "place_1" not in pc_m[cond]:
                        failures.append(f"missing place_counts for {ds}/{mode}/{cond}")
                        continue
                    p1 = int(pc_m[cond]["place_1"])
                    if p1 > int(rule["max_place1_gen"]):
                        failures.append(f"{ds}/{mode}/{cond}: place_1 generated count={p1} > {rule['max_place1_gen']}")
            strata = v3_ds[ds][mode]
            req_strata = ("all", "annotated", "pubchem_only") if ds == "casmi2022_transfer" else ("all",)
            for rsn in req_strata:
                if rsn not in strata or int(strata[rsn].get("n", 0)) <= 0:
                    failures.append(f"missing or empty required stratum {ds}/{mode}/{rsn}")
            for sname, rec in strata.items():
                if int(rec.get("n", 0)) == 0:
                    continue
                if float(rec.get("H_top1", 0.0)) < float(rule["min_H_top1"]):
                    failures.append(f"{ds}/{mode}/{sname}: H_top1={rec['H_top1']} < 0")
                if float(rec.get("mean_gen_in_top25", 0.0)) > float(rule["max_mean_gen_in_top25"]):
                    failures.append(f"{ds}/{mode}/{sname}: mean_gen_in_top25={rec['mean_gen_in_top25']} > 2.0")

            if ds == "casmi2022_transfer" and "pubchem_only" in strata and int(strata["pubchem_only"].get("n", 0)) > 0:
                pub = strata["pubchem_only"]
                if float(pub["H_mrr25"]) < float(rule["min_pubchem_condA_H"]):
                    failures.append(
                        f"casmi2022_transfer/{mode}/pubchem_only: H_mrr25={pub['H_mrr25']} < {rule['min_pubchem_condA_H']}"
                    )
                vs = pub.get("vs_reach_v2_shipped")
                if not isinstance(vs, Mapping):
                    failures.append(f"casmi2022_transfer/{mode}/pubchem_only: missing vs_reach_v2_shipped")
                else:
                    dh_ci = vs.get("delta_H_mrr25_ci95", [0.0, 0.0])
                    if float(vs.get("delta_H_mrr25", 0.0)) < float(rule["min_pubchem_delta_H_ci_upper"]) and float(dh_ci[1]) < 0.0:
                        failures.append(
                            f"casmi2022_transfer/{mode}/pubchem_only: delta_H={vs['delta_H_mrr25']} CI={dh_ci} below floor"
                        )
                    if mode == "noref":
                        dn_ci = vs.get("delta_net25_ci95", [0.0, 0.0])
                        if (
                            float(vs.get("delta_net25", 0.0)) < float(rule["min_pubchem_delta_net25_ci_upper"])
                            and float(dn_ci[1]) < 0.0
                        ):
                            failures.append(
                                f"casmi2022_transfer/noref/pubchem_only: delta_net25={vs['delta_net25']} CI={dn_ci} below floor"
                            )

            if mode == "noref":
                all_rec = strata.get("all", {})
                if rule["require_positive_abs_net25_all_noref"] and float(all_rec.get("net_p25", 0.0)) <= 0.0:
                    failures.append(f"{ds}/noref/all: net_p25={all_rec.get('net_p25')} <= 0")
                check_strata = ("all", "annotated") if ds == "casmi2022_transfer" else ("all",)
                for sn in check_strata:
                    sr = strata.get(sn, {})
                    vs = sr.get("vs_reach_v2_shipped")
                    if not isinstance(vs, Mapping):
                        failures.append(f"{ds}/noref/{sn}: missing vs_reach_v2_shipped")
                        continue
                    ci = vs.get("delta_net25_ci95", [0.0, 0.0])
                    if (
                        float(vs.get("delta_net25", 0.0)) < float(rule["min_primary_delta_net25_ci_upper"])
                        and float(ci[1]) < 0.0
                    ):
                        failures.append(f"{ds}/noref/{sn}: delta_net25={vs['delta_net25']} CI={ci} regressed vs Reach v2")

    return {
        "rule": rule,
        "passed": len(failures) == 0,
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
    }


def _top2_formulas(df_m: pd.DataFrame) -> list[int]:
    sf: list[int] = []
    for fk in df_m.sort_values("formula_rank", kind="mergesort")["formula_key"].to_numpy(np.uint64):
        fki = int(fk)
        if fki not in sf:
            sf.append(fki)
            if len(sf) >= 2:
                break
    return sf


def _seeds_from_df(df_m: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {
            "smiles": str(r["smiles"]),
            "formula_key": int(r["formula_key"]),
            "rank": i,
            "score": float(r["score"]),
            "key": str(r["key"]),
        }
        for i, (_, r) in enumerate(df_m.head(5).iterrows(), start=1)
    ]


def cmd_base(args: argparse.Namespace) -> int:
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    _enforce_locks(datasets, casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)

    out_root = args.out.expanduser().resolve()
    for ds in datasets:
        ev_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        nr_out = out_root / "stage_base" / ds / "noref"
        tw_out = out_root / "stage_base" / ds / "twins"
        if (nr_out / "ranked.parquet").is_file() and (tw_out / "ranked.parquet").is_file() and not args.force:
            _log(f"[{ds}] stage_base already exists; skipping (pass --force to rebuild)")
            continue
        t0 = time.time()
        _log(f"[{ds}] Running stage.run profile={PROFILE} (noref + twins in one pass)...")
        rank_stage.run(
            ev_dir / "formula_to_isomer",
            ev_dir / "spectra",
            nr_out,
            hide=ev_dir / "hide_noref.parquet",
            extra_hides={"twins": (ev_dir / "hide_twins.parquet", tw_out)},
            processes=int(args.processes),
            threads=int(args.threads),
            profile=PROFILE,
        )
        _log(f"[{ds}] stage_base done in {time.time() - t0:.1f}s")
    return 0


def cmd_pools(args: argparse.Namespace) -> int:
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    _enforce_locks(datasets, casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)

    out_root = args.out.expanduser().resolve()
    pool_dir = out_root / "pools"
    pool_dir.mkdir(parents=True, exist_ok=True)
    truth = judge._load_truth_keys(datasets, base=None)
    ref = Reference()
    idx = Index()
    pidx = VNG.RefParentIndex(idx, ref, np_only=False)
    mmp_lib = MEG.MMPLibrary.from_json(INPUTS / "track2_mmp_edit" / "coconut_mmp_lib.json")
    _log(f"Loaded Reference ({ref.n:,}), RefParentIndex ({pidx.n_parents:,}), MMPLibrary")

    all_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    pair_ds: dict[tuple[str, str], str] = {}
    seen_mols_global: set[str] = set()
    summary: dict[str, Any] = {"datasets": {}}

    for ds in datasets:
        spectra_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        nr_dir = out_root / "stage_base" / ds / "noref"
        mols_df = pq.read_table(nr_dir / "molecules.parquet").to_pandas()
        mols = mols_df["molecule_id"].astype(str).tolist()
        overlap = seen_mols_global & set(mols)
        if overlap:
            raise ValueError(f"Duplicate molecule_id across datasets ({ds}): {sorted(overlap)[:5]}")
        seen_mols_global.update(mols)
        flat_spec = VNS.load_flat_spectra(spectra_path, mols)
        spec_rk = read_spectra(spectra_path, mols, ranker_columns=True)
        ms2_ev = GR.detect_ms2_conjugate_evidence(mols, flat_spec)
        rk_stats = [{"b_std": 0.0, "z_std": 0.0} for _ in mols]
        max_known_rk = {m: -1e9 for m in mols}
        del_map = {m: set(truth.get(m, set())) for m in mols}

        ens4_cache: dict[tuple[str, str], float] = {}
        flare2_cache: dict[tuple[str, str], float] = {}
        exact_key_cache: dict[tuple[str, int], str | None] = {}
        ds_pairs: dict[tuple[str, str], dict[str, Any]] = {}
        ds_stats: dict[str, Any] = {"n_mols": len(mols), "modes": {}}

        for mode in modes:
            sdir = out_root / "stage_base" / ds / mode
            rk_df = pq.read_table(sdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }
            hide_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / f"hide_{mode}.parquet"
            hidden, _ = read_hide(hide_p, mols, ref)

            top_f: dict[str, dict[str, list[int]]] = {"A": {}, "B": {}}
            seeds: dict[str, dict[str, list[dict[str, Any]]]] = {"A": {}, "B": {}}
            for mid in mols:
                df_m = by_mid.get(mid)
                if df_m is None or df_m.empty:
                    top_f["A"][mid], top_f["B"][mid], seeds["A"][mid], seeds["B"][mid] = [], [], [], []
                    continue
                top_f["A"][mid] = _top2_formulas(df_m)
                seeds["A"][mid] = _seeds_from_df(df_m)
                df_b = df_m[~df_m["key"].astype(str).isin(del_map[mid])]
                top_f["B"][mid] = _top2_formulas(df_b) if not df_b.empty else []
                seeds["B"][mid] = _seeds_from_df(df_b) if not df_b.empty else []

                # Include top-5 known anchors for BOTH Cond A and Cond B (and up to 5 unpromoted)
                # so Condition B never reads deleted-truth scores for comb_offset or max_known_*.
                for df_sub in (df_m, df_b):
                    if df_sub.empty:
                        continue
                    unp_sub = df_sub[~df_sub["promoted"].fillna(False).astype(bool)] if "promoted" in df_sub.columns else df_sub
                    anchor_rows = pd.concat([df_sub.head(5), unp_sub.head(5)], ignore_index=True).drop_duplicates(subset=["key"])
                    for _, ar in anchor_rows.iterrows():
                        smi = str(ar.get("smiles") or "").strip()
                        if not smi:
                            continue
                        pk = (mid, str(ar["key"]))
                        ds_pairs.setdefault(pk, {"molecule_id": mid, "key": str(ar["key"]), "smiles": smi})

            wide_p = pool_dir / f"{ds}_{mode}_wide_gen_v1.json"
            glyco_p = pool_dir / f"{ds}_{mode}_glyco_live_gen_v1.json"
            mmp_p = pool_dir / f"{ds}_{mode}_mmp_live_gen_v1.json"

            if wide_p.is_file() and not args.force:
                wide_d = json.loads(wide_p.read_text(encoding="utf-8"))
            else:
                wide_d = {}
                for cond in ("A", "B"):
                    excl = del_map if cond == "B" else None
                    p1, _ = VNG.find_grounded_parents(
                        mols, top_f[cond], flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=excl,
                        max_parents_per_mol=WIDE_CFG.max_vnp1_parents, min_modcos=WIDE_CFG.min_gen_vnp1_modcos,
                    )
                    v1, _ = VNG.generate_grounded_virtual_candidates(
                        p1, idx, deleted_keys_by_mol=excl, max_virtual_per_mol=WIDE_CFG.max_raw_vnp1_per_mol, processes=args.processes,
                    )
                    p2, _ = DRW.find_grounded_2step_parents(
                        mols, top_f[cond], flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=excl,
                        max_parents_per_mol=WIDE_CFG.max_vnp2_parents, min_modcos=WIDE_CFG.min_gen_vnp2_modcos,
                    )
                    v2, _ = DRW.generate_raw_2step_candidates(
                        p2, idx, deleted_keys_by_mol=excl, max_virtual_per_mol=WIDE_CFG.max_raw_vnp2_per_mol, processes=args.processes,
                    )
                    vr, _ = DRW.generate_raw_regio_swap_candidates(
                        seeds[cond], idx, deleted_keys_by_mol=excl,
                        max_candidates_per_mol=WIDE_CFG.max_raw_regio_per_mol,
                        paired_cap_per_seed=WIDE_CFG.paired_cap_per_seed,
                        include_paired=WIDE_CFG.include_paired,
                        processes=args.processes,
                    )
                    wide_d[f"m{cond}"], _ = DRW.prefilter_wide_stage1(
                        f"{ds}/{mode}/{cond}/wide", mols, v1, v2, vr, spectra_path, rk_stats, max_known_rk, idx, WIDE_CFG,
                        deleted_keys_by_mol=excl, ens4_cache=ens4_cache, flare2_cache=flare2_cache,
                        exact_key_cache=exact_key_cache, spec_rk=spec_rk, processes=args.processes, log=_log,
                    )
                DC._atomic_write_json(wide_p, wide_d)

            if glyco_p.is_file() and not args.force:
                glyco_d = json.loads(glyco_p.read_text(encoding="utf-8"))
            else:
                glyco_d = {}
                for cond in ("A", "B"):
                    excl = del_map if cond == "B" else None
                    gpar, _ = GR.find_grounded_conjugate_parents(
                        mols, top_f[cond], flat_spec, ref, pidx, hidden=hidden, excluded_parent_keys_by_mol=excl,
                        max_parents_per_mol=8, min_modcos=0.55,
                    )
                    gp_c, _ = GR.generate_conjugate_recomb_candidates(
                        gpar, idx, ms2_evidence_by_mol=ms2_ev, deleted_keys_by_mol=excl, max_virtual_per_mol=4, processes=args.processes,
                    )
                    gc_c, _ = GR.generate_core_recomb_candidates(
                        seeds[cond], idx, deleted_keys_by_mol=excl, max_candidates_per_mol=4, processes=args.processes,
                    )
                    glyco_d[f"m{cond}"] = GR.merge_glyco_sources(mols, gp_c, gc_c)
                DC._atomic_write_json(glyco_p, glyco_d)

            if mmp_p.is_file() and not args.force:
                mmp_d = json.loads(mmp_p.read_text(encoding="utf-8"))
            else:
                mmp_d = {}
                for cond in ("A", "B"):
                    excl = del_map if cond == "B" else None
                    gp, _ = MEG.find_mmp_grounded_parents(
                        mols, top_f[cond], flat_spec, ref, pidx, mmp_lib, hidden=hidden, excluded_parent_keys_by_mol=excl,
                        max_parents_per_mol=12, min_modcos=0.50,
                    )
                    vp, _ = MEG.generate_mmp_parent_edits(gp, idx, mmp_lib, deleted_keys_by_mol=excl, max_candidates_per_mol=4, max_products_per_parent=8)
                    vc, _ = MEG.generate_mmp_seed_edits(seeds[cond], idx, mmp_lib, deleted_keys_by_mol=excl, max_candidates_per_mol=4, max_products_per_seed=12)
                    mmp_d[f"m{cond}"] = MEG.merge_mmp_sources(mols, vp, vc)
                DC._atomic_write_json(mmp_p, mmp_d)

            mode_n = {"A": 0, "B": 0}
            for cond in ("A", "B"):
                merged_c = DRS.merge_reach_v2_sources(
                    mols, wide_d[f"m{cond}"], glyco_by_mol=glyco_d[f"m{cond}"], mmp_by_mol=mmp_d[f"m{cond}"],
                )
                for mid, clist in merged_c.items():
                    mode_n[cond] += len(clist)
                    for r in clist:
                        pk = (str(mid), str(r["key"]))
                        ds_pairs.setdefault(pk, {"molecule_id": str(mid), "key": str(r["key"]), "smiles": str(r["smiles"])})
            ds_stats["modes"][mode] = mode_n

        for pk, row in ds_pairs.items():
            if pk not in all_pairs:
                all_pairs[pk] = row
                pair_ds[pk] = ds
        ds_stats["unique_pairs_with_anchors"] = len(ds_pairs)
        summary["datasets"][ds] = ds_stats
        _log(f"[{ds}] unique pairs (with anchors): {len(ds_pairs):,}")

    comb_dir = out_root / "colab_plan" / "combined"
    comb_dir.mkdir(parents=True, exist_ok=True)
    cdf = pd.DataFrame(list(all_pairs.values()), columns=["molecule_id", "key", "smiles"])
    spec_frames = []
    for ds in datasets:
        mset = {pk[0] for pk, d in pair_ds.items() if d == ds}
        sdf = pq.read_table(INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet").to_pandas()
        spec_frames.append(sdf[sdf["molecule_id"].astype(str).isin(mset)])
    DC._atomic_write_parquet(comb_dir / "candidates.parquet", cdf)
    DC._atomic_write_parquet(comb_dir / "spectra.parquet", pd.concat(spec_frames, ignore_index=True))

    summary["total_unique_pairs"] = len(cdf)
    summary["local_score_cap"] = int(DRW.LOCAL_SCORE_CAP)
    summary["needs_colab"] = len(cdf) > int(DRW.LOCAL_SCORE_CAP)
    if summary["needs_colab"]:
        cplan = CBS.build_plan(
            comb_dir / "candidates.parquet",
            comb_dir / "out",
            spectra_path=comb_dir / "spectra.parquet",
            profile=PROFILE,
            gpu="L4",
            fallback_gpu="T4",
            timeout_seconds=2400,
            max_cu_budget=2.5,
            session="reach-v3-casmi",
            casmi_locked=True,
            reviewer_pass_record=args.reviewer_pass_record,
        )
        summary["colab_plan"] = cplan
    DC._atomic_write_json(out_root / "casmi_pools_summary.json", summary)
    _log(f"Wrote {out_root / 'casmi_pools_summary.json'} | total_unique_pairs={len(cdf):,} | needs_colab={summary['needs_colab']}")
    return 0


def cmd_score_local(args: argparse.Namespace) -> int:
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    _enforce_locks(datasets, casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)
    out_root = args.out.expanduser().resolve()
    comb_dir = out_root / "colab_plan" / "combined"
    cdf = pq.read_table(comb_dir / "candidates.parquet").to_pandas()
    if len(cdf) > int(DRW.LOCAL_SCORE_CAP) and not args.allow_over_cap:
        raise RuntimeError(f"{len(cdf):,} pairs exceed local cap {DRW.LOCAL_SCORE_CAP:,}; score via Colab GPU")
    cmd = [
        sys.executable,
        "-I",
        str(ROOT / "pipeline" / "isomer_rank" / "colab_batch_score.py"),
        "--mode",
        "local",
        "--candidates",
        str(comb_dir / "candidates.parquet"),
        "--spectra",
        str(comb_dir / "spectra.parquet"),
        "--out",
        str(comb_dir / "out"),
        "--profile",
        PROFILE,
        "--processes",
        str(int(args.processes)),
        "--casmi-locked",
        "--reviewer-pass-record",
        str(args.reviewer_pass_record),
    ]
    subprocess.run(cmd, check=True)
    return 0


def _verify_and_load_scores(scores_dir: Path, candidates_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    sp = scores_dir / "scores.parquet"
    rp = scores_dir / "scores.record.json"
    if not sp.is_file() or not rp.is_file():
        raise FileNotFoundError(f"Missing scores.parquet or scores.record.json in {scores_dir}")
    rec = json.loads(rp.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(sp)
    rec_sha = (
        (rec.get("output") or {}).get("scores_sha256")
        or (rec.get("outputs") or {}).get("scores_sha256")
        or rec.get("scores_sha256")
    )
    if not rec_sha or actual_sha != rec_sha:
        raise ValueError(f"scores.parquet SHA-256 mismatch or missing: {actual_sha} != {rec_sha!r}")
    if rec.get("profile") != PROFILE:
        raise ValueError(f"Unexpected score profile {rec.get('profile')!r}, expected {PROFILE!r}")
    if not (rec.get("parity_config") or {}).get("tf32_disabled", False):
        raise ValueError("Stage-2 scores must have tf32_disabled=True")
    scorers_used = set(rec.get("scorers") or [])
    if not SCORERS_REQUIRED.issubset(scorers_used):
        raise ValueError(f"Missing scorers in scores.record.json: {sorted(SCORERS_REQUIRED - scorers_used)}")
    cand_sha = _sha256_file(candidates_path)
    rec_csha = (rec.get("inputs") or {}).get("candidates_sha256")
    if not rec_csha or cand_sha != rec_csha:
        raise ValueError(f"candidates.parquet SHA-256 mismatch or missing: {cand_sha} != {rec_csha!r}")
    ckpts = rec.get("checkpoints") or {}
    if not ckpts:
        raise ValueError("scores.record.json lists no checkpoints")

    df = pq.read_table(sp).to_pandas().rename(columns=RENAME)[STAGE2_COLS].copy()
    df["molecule_id"] = df["molecule_id"].astype(str)
    df["key"] = df["key"].astype(str)
    for col in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B", "flare_v1", "flare_v2"):
        if not np.all(np.isfinite(df[col].to_numpy(np.float64))):
            raise ValueError(f"Non-finite values in Stage-2 column {col}")
    sim_ok = np.isfinite(df["glacier_v2"].to_numpy(np.float64)) | np.isfinite(df["iceberg_bf"].to_numpy(np.float64))
    if not np.all(sim_ok):
        raise ValueError(f"{int((~sim_ok).sum())} rows have neither finite glacier_v2 nor finite iceberg_bf")
    return df, {
        "scores_path": str(sp),
        "scores_sha256": actual_sha,
        "candidates_sha256": cand_sha,
        "n_rows": len(df),
        "record_sha256": _sha256_file(rp),
        "checkpoints": {str(k): v.get("sha256") for k, v in sorted(ckpts.items()) if isinstance(v, Mapping)},
    }


def _build_cond_ctx_and_offset(
    mid: str,
    krows: Sequence[Mapping[str, Any]],
    smap: Mapping[tuple[str, str], Mapping[str, float]],
    *,
    fallback_offset: float = -30.0,
) -> tuple[dict[str, float], float, bool]:
    """Compute specialist context & combiner_v2 offset strictly from `krows` (zero Condition-B truth leakage)."""
    ksp = [LIR.known_pure_sp_plus_f(r) for r in krows]
    fin_all = [x for x in ksp if math.isfinite(x)]
    fin_top5 = [x for x in ksp[:5] if math.isfinite(x)]
    k_gl = [
        float(r["simulated"])
        for r in krows
        if r.get("simulated") is not None and math.isfinite(float(r["simulated"]))
    ]
    unp = [r for r in krows if not bool(r.get("promoted", False))]
    anchor_pool = list(unp[:5]) + [r for r in krows[:5] if r not in unp[:5]]

    offs: list[float] = []
    rk_vals: list[float] = []
    f1_vals: list[float] = []
    f2_vals: list[float] = []
    gl_vals: list[float] = list(k_gl)
    for kr in anchor_pool:
        sc = smap.get((mid, str(kr["key"])))
        if sc is None:
            continue
        sp_k = (
            float(kr.get("spectral", 0.0) or 0.0)
            - float(kr.get("fragment", 0.0) or 0.0)
            - float(kr.get("analogue", 0.0) or 0.0)
        )
        if math.isfinite(sc["raw_lin"]) and math.isfinite(sp_k):
            offs.append(float(sp_k - sc["raw_lin"]))
        if math.isfinite(sc["rk_v"]):
            rk_vals.append(float(sc["rk_v"]))
        if math.isfinite(sc["flare_v1"]):
            f1_vals.append(float(sc["flare_v1"]))
        if math.isfinite(sc["flare_v2"]):
            f2_vals.append(float(sc["flare_v2"]))
        if math.isfinite(sc["glacier_v2"]):
            gl_vals.append(float(sc["glacier_v2"]))

    used_fallback = len(offs) == 0
    off_m = float(np.median(offs)) if offs else float(fallback_offset)
    ctx = {
        "max_known_sp": max(fin_all) if fin_all else 0.0,
        "top5_known_sp": max(fin_top5) if fin_top5 else (max(fin_all) if fin_all else 0.0),
        "med_known_sp": float(np.median(fin_all)) if fin_all else 0.0,
        "top1_known_sp": fin_all[0] if fin_all else 0.0,
        "max_known_glacier_v2": max(gl_vals) if gl_vals else 0.0,
        "max_known_rk_v": max(rk_vals) if rk_vals else 0.0,
        "max_known_flare_v1": max(f1_vals) if f1_vals else 0.0,
        "max_known_flare_v2": max(f2_vals) if f2_vals else 0.0,
    }
    return ctx, off_m, used_fallback


def cmd_evaluate(args: argparse.Namespace) -> int:
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    _enforce_locks(datasets, casmi_locked=args.casmi_locked, reviewer_pass_record=args.reviewer_pass_record)

    t0 = time.time()
    out_root = args.out.expanduser().resolve()
    pool_dir = out_root / "pools"
    comb_dir = out_root / "colab_plan" / "combined"
    scores_dir = (args.scores_dir or (comb_dir / "out")).expanduser().resolve()
    score_df, score_prov = _verify_and_load_scores(scores_dir, comb_dir / "candidates.parquet")

    v2_spec, _, v2_rec = LIR.load_production_specialist(args.v2_model_dir)
    v3_spec, v3_saved_pol, v3_rec = LIR.load_production_specialist(args.v3_model_dir, prefer_json=True)
    if not isinstance(v3_spec.hgbr_, LIR.NumpyHGBClassifier):
        raise RuntimeError(f"Expected NumpyHGBClassifier (monotone_hgbr.json) for v3 model at {args.v3_model_dir}")
    if v2_spec.feature_schema != LIR.FEATURE_SCHEMA_V1 or v3_spec.feature_schema != LIR.FEATURE_SCHEMA_V1:
        raise ValueError(f"Expected schema v1 for v2/v3 specialists, got {v2_spec.feature_schema}/{v3_spec.feature_schema}")
    if v3_saved_pol != REACH_V3_POLICY:
        raise ValueError(f"Saved v3 policy {v3_saved_pol} != expected {REACH_V3_POLICY}")
    REACH_V2_POLICY.validate()
    REACH_V3_POLICY.validate()

    cv2_cfg, _ = scv2.load_config(VNS.DEFAULT_COMBINER_V2)
    truth = judge._load_truth_keys(datasets, base=None)

    rk_arith = np.nanmean(
        np.stack([score_df[c].to_numpy(np.float64) for c in ("cos_A_ema", "cos_B_ema", "cos_sim67", "cos_final30B")], axis=0),
        axis=0,
    )
    score_df["rk_v"] = rk_arith
    score_df["raw_lin"] = _raw_linear_combiner_sp(
        rk_arith,
        score_df["glacier_v2"].to_numpy(np.float64),
        score_df["flare_v1"].to_numpy(np.float64),
        score_df["flare_v2"].to_numpy(np.float64),
        score_df["iceberg_bf"].to_numpy(np.float64),
        cv2_cfg,
    )
    smap = {
        (str(r.molecule_id), str(r.key)): {
            "raw_lin": float(r.raw_lin),
            "rk_v": float(r.rk_v),
            "cos_A_ema": float(r.cos_A_ema),
            "cos_B_ema": float(r.cos_B_ema),
            "cos_sim67": float(r.cos_sim67),
            "cos_final30B": float(r.cos_final30B),
            "glacier_v2": float(r.glacier_v2),
            "flare_v1": float(r.flare_v1),
            "flare_v2": float(r.flare_v2),
            "iceberg_bf": float(r.iceberg_bf),
        }
        for r in score_df.itertuples(index=False)
    }

    variant_specs = {
        "reach_v2_shipped": (v2_spec, REACH_V2_POLICY),
        "reach_v3_tiered": (v3_spec, REACH_V3_POLICY),
        "reach_v3_spec_v2_policy": (v3_spec, REACH_V2_POLICY),
    }

    payload: dict[str, Any] = {
        "schema_version": "casmi_reach_v3_lao/v1",
        "reviewer_pass_record": str(args.reviewer_pass_record.expanduser().resolve()),
        "reviewer_pass_record_sha256": _sha256_file(args.reviewer_pass_record),
        "profile_base": PROFILE,
        "score_provenance": score_prov,
        "v2_model_dir": str(args.v2_model_dir.expanduser().resolve()),
        "v3_model_dir": str(args.v3_model_dir.expanduser().resolve()),
        "v2_policy": asdict(REACH_V2_POLICY),
        "v3_policy": asdict(REACH_V3_POLICY),
        "v3_artifacts": v3_rec.get("artifacts", {}),
        "fallback_offset_counts": {},
        "variants": {vn: {"datasets": {}, "place_counts": {}} for vn in variant_specs},
    }

    for ds in datasets:
        payload["fallback_offset_counts"][ds] = {}
        for vn in variant_specs:
            payload["variants"][vn]["datasets"][ds] = {}
            payload["variants"][vn]["place_counts"][ds] = {}

        for mode in modes:
            sdir = out_root / "stage_base" / ds / mode
            mols_df = pq.read_table(sdir / "molecules.parquet").to_pandas()
            mols = mols_df["molecule_id"].astype(str).tolist()
            rk_df = pq.read_table(sdir / "ranked.parquet").to_pandas()
            by_mid = {
                str(mid): grp.sort_values("rank", kind="mergesort").reset_index(drop=True)
                for mid, grp in rk_df.groupby("molecule_id", sort=False)
            }
            wide_d = json.loads((pool_dir / f"{ds}_{mode}_wide_gen_v1.json").read_text(encoding="utf-8"))
            glyco_d = json.loads((pool_dir / f"{ds}_{mode}_glyco_live_gen_v1.json").read_text(encoding="utf-8"))
            mmp_d = json.loads((pool_dir / f"{ds}_{mode}_mmp_live_gen_v1.json").read_text(encoding="utf-8"))
            merged_A = DRS.merge_reach_v2_sources(mols, wide_d["mA"], glyco_by_mol=glyco_d["mA"], mmp_by_mol=mmp_d["mA"])
            merged_B = DRS.merge_reach_v2_sources(mols, wide_d["mB"], glyco_by_mol=glyco_d["mB"], mmp_by_mol=mmp_d["mB"])

            # Verify every pooled candidate has a finite Stage-2 score.
            missing_pairs = 0
            for md in (merged_A, merged_B):
                for mid, clist in md.items():
                    for g in clist:
                        sc = smap.get((str(mid), str(g["key"])))
                        if sc is None or not math.isfinite(sc["raw_lin"]):
                            missing_pairs += 1
            if missing_pairs > 0:
                raise RuntimeError(f"{ds}/{mode}: {missing_pairs} pooled pairs lack finite Stage-2 scores")

            # Compute dataset median offset per condition from valid anchors as fallback only.
            cond_ctx_off: dict[tuple[str, str], tuple[dict[str, float], float]] = {}
            fb_counts = {"A": 0, "B": 0}
            for cond in ("A", "B"):
                raw_offs: list[float] = []
                prelim: dict[str, tuple[dict[str, float], float, bool]] = {}
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        continue
                    tkeys = truth.get(mid, set())
                    krows = (
                        df_m.to_dict(orient="records")
                        if cond == "A"
                        else df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")
                    )
                    ctx, off_m, used_fb = _build_cond_ctx_and_offset(mid, krows, smap)
                    prelim[mid] = (ctx, off_m, used_fb)
                    if not used_fb:
                        raw_offs.append(off_m)
                med_off = float(np.median(raw_offs)) if raw_offs else -30.0
                for mid, (ctx, off_m, used_fb) in prelim.items():
                    if used_fb:
                        fb_counts[cond] += 1
                        cond_ctx_off[(cond, mid)] = (ctx, med_off)
                    else:
                        cond_ctx_off[(cond, mid)] = (ctx, off_m)
            payload["fallback_offset_counts"][ds][mode] = fb_counts

            df_bA = judge.score_ranked_dir(sdir, truth)
            scored_dfs: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

            for vn, (spec_obj, pol_obj) in variant_specs.items():
                rows_A_all: list[dict[str, Any]] = []
                rows_B_all: list[dict[str, Any]] = []
                for mid in mols:
                    df_m = by_mid.get(mid)
                    if df_m is None or df_m.empty:
                        continue
                    tkeys = truth.get(mid, set())
                    krows_A = df_m.to_dict(orient="records")
                    krows_B = df_m[~df_m["key"].astype(str).isin(tkeys)].reset_index(drop=True).to_dict(orient="records")

                    def _place(cond: str, krows: list[dict[str, Any]], glist: list[dict[str, Any]]) -> list[dict[str, Any]]:
                        ctx, off_m = cond_ctx_off[(cond, mid)]
                        fk_to_f: dict[int, tuple[float, int]] = {}
                        for kr in krows:
                            fki = int(kr["formula_key"])
                            if fki not in fk_to_f:
                                fk_to_f[fki] = (float(kr.get("formula", 0.0) or 0.0), int(kr.get("formula_rank", 1)))
                        def_f = fk_to_f[int(krows[0]["formula_key"])] if krows else (0.0, 1)
                        novels = []
                        for g in glist:
                            sc = smap[(mid, str(g["key"]))]
                            sp_n = float(sc["raw_lin"] + off_m)
                            f_val, f_rnk = fk_to_f.get(int(g["formula_key"]), def_f)
                            gc = dict(g)
                            gc.update(sc)
                            gc["sp_neural"] = sp_n
                            gc["formula"] = f_val
                            gc["formula_rank"] = f_rnk
                            gc["sp_plus_f"] = sp_n + f_val
                            novels.append(gc)
                        X = LIR.extract_pool_features(novels, ctx, schema=spec_obj.feature_schema)
                        probs = spec_obj.predict_proba(X) if len(novels) > 0 else np.zeros(0, dtype=np.float64)
                        return LIR.admit_specialist_candidates(krows, novels, probs, pol_obj, top_k=LIR.CUT)

                    rows_A_all.extend(_place("A", krows_A, merged_A.get(mid, [])))
                    rows_B_all.extend(_place("B", krows_B, merged_B.get(mid, [])))

                dA = out_root / "ranked" / vn / "cond_a" / mode / ds
                dB = out_root / "ranked" / vn / "cond_b" / mode / ds
                _write_ranked_dir(dA, mols_df, rows_A_all)
                _write_ranked_dir(dB, mols_df, rows_B_all)
                payload["variants"][vn]["place_counts"][ds][mode] = {
                    "A": _place_counts(rows_A_all),
                    "B": _place_counts(rows_B_all),
                }
                scored_dfs[vn] = (judge.score_ranked_dir(dA, truth), judge.score_ranked_dir(dB, truth))

            refA, refB = scored_dfs["reach_v2_shipped"]
            for vn in variant_specs:
                vA, vB = scored_dfs[vn]
                payload["variants"][vn]["datasets"][ds][mode] = _summarize_variant(
                    ds,
                    df_bA,
                    vA,
                    vB,
                    refA if vn != "reach_v2_shipped" else None,
                    refB if vn != "reach_v2_shipped" else None,
                )

    payload["stop_rule_decision"] = evaluate_casmi_stop_rule(payload)
    payload["elapsed_s"] = round(time.time() - t0, 2)
    DC._atomic_write_json(args.out_json.expanduser().resolve(), payload)
    _log(f"Wrote {args.out_json} in {payload['elapsed_s']}s | stop_rule={payload['stop_rule_decision']['verdict']}")
    for ds in datasets:
        for mode in modes:
            _log(f"=== {ds} ({mode}) reach_v3_tiered vs reach_v2_shipped ===")
            for sn, r in payload["variants"]["reach_v3_tiered"]["datasets"][ds][mode].items():
                if int(r.get("n", 0)) == 0:
                    continue
                vs = r.get("vs_reach_v2_shipped", {})
                _log(
                    f"  {sn:26s} (n={r['n']:3d}) | H={r['H_mrr25']:+.4f} H_t1={r['H_top1']:+.4f} "
                    f"| G={r['G_mrr25']:.4f} Hit25={r['G_hit25']*100:5.2f}% gen={r['mean_gen_in_top25']:.3f} "
                    f"| Net25={r['net_p25']:+.4f}{r['net_p25_ci95']} "
                    f"| dNet25={vs.get('delta_net25', 0):+.4f}{vs.get('delta_net25_ci95')} "
                    f"({vs.get('better_count', 0)}/{vs.get('worse_count', 0)})"
                )
    return 0 if payload["stop_rule_decision"]["passed"] else 2


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Locked external CASMI LAO runner for Reach v3 tiered placement.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--datasets", default=",".join(DEFAULT_CASMI_DATASETS))
        p.add_argument("--modes", default=",".join(DEFAULT_MODES))
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
        p.add_argument("--casmi-locked", action="store_true")
        p.add_argument("--reviewer-pass-record", type=Path, default=None)

    p_base = sub.add_parser("base")
    _add_common(p_base)
    p_base.add_argument("--processes", type=int, default=4)
    p_base.add_argument("--threads", type=int, default=1)
    p_base.add_argument("--force", action="store_true")

    p_pools = sub.add_parser("pools")
    _add_common(p_pools)
    p_pools.add_argument("--processes", type=int, default=4)
    p_pools.add_argument("--force", action="store_true")

    p_loc = sub.add_parser("score-local")
    _add_common(p_loc)
    p_loc.add_argument("--processes", type=int, default=4)
    p_loc.add_argument("--allow-over-cap", action="store_true")

    p_ev = sub.add_parser("evaluate")
    _add_common(p_ev)
    p_ev.add_argument("--v2-model-dir", type=Path, default=DEFAULT_V2_MODEL_DIR)
    p_ev.add_argument("--v3-model-dir", type=Path, default=DEFAULT_V3_MODEL_DIR)
    p_ev.add_argument("--scores-dir", type=Path, default=None)
    p_ev.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "base":
        return cmd_base(args)
    if args.cmd == "pools":
        return cmd_pools(args)
    if args.cmd == "score-local":
        return cmd_score_local(args)
    if args.cmd == "evaluate":
        return cmd_evaluate(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
