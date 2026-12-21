"""Wave 14-2 Task Card T16 — Step 3 (dev04): Official `judge.py lao --tier dev04` &
Section 6.1 Real Bruker `timsTOF` Joint Expected MRR (`0.635 * dMRR_CondA + 0.365 * dMRR_CondB`).

Strictly folds 0..4 (excluding `fold == -1` / `external_check`), 0 CU, 0 CASMI reads,
0 `sealed_1_3` reads. Computes 4-family shortlist ranks strictly within `in_shortlist == True`.
"""
from __future__ import annotations

from dataclasses import replace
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

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A
from pipeline.results.track2_w12_coconut_glacier_parents import run_phase4b_stack_on_v4_shift as P4B

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "w14_t16_selective_risk_tiers"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
W13C1_SCORES_PATH = INPUTS / "w13c1_subformula_v2" / "w13c1_v2_dev04_scores.parquet"
MODES: tuple[str, ...] = ("noref", "twins")
FOLDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CUT = 25

SHIPPED_REACH_V4_POLICY = replace(
    P1.REACH_V3_P12,
    tier1_prob=0.96,
    tier1_margin=2.5,
    tier2_prob=0.90,
    tier2_margin=1.5,
    tier3_prob=0.70,
    tail_kmax=5,
    tail_prob_threshold=0.04,
    tail_min_place=8,
    tail_slot_margin=0.0,
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _mrr_from_place(pl: np.ndarray) -> np.ndarray:
    arr = np.asarray(pl, dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    ok = np.isfinite(arr) & (arr >= 1.0) & (arr <= float(CUT))
    out[ok] = 1.0 / arr[ok]
    return out


def _paired_boot_ci(
    diff: np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 20261205,
) -> dict[str, Any]:
    d = np.asarray(diff, dtype=np.float64)
    n = len(d)
    if n == 0:
        return {"n": 0, "delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    mean_d = float(np.mean(d))
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    b_means = np.mean(d[idx], axis=1)
    lo, hi = np.quantile(b_means, [0.025, 0.975])
    return {
        "n": int(n),
        "delta": mean_d,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n_improved": int(np.sum(d > 1e-12)),
        "n_worsened": int(np.sum(d < -1e-12)),
    }


def load_dev04_4fam_shortlist_maps() -> dict[str, dict[str, Any]]:
    """Load per-molecule `in_shortlist` 4-family channel arrays on dev04 (0 CASMI reads)."""
    cdir = DC.resolve_cube_dir(None)
    _, cube_mols, cube_base, cube_chans = DC.load_cube(
        cdir,
        channels=["ranker_ens4", "glacier_v2", "flare_v1_v2"],
    )
    # Load W13-C1 h2 scores (strictly non-CASMI)
    w_tbl = pq.read_table(W13C1_SCORES_PATH, columns=["dataset", "molecule_id", "key", "h2"])
    wdf = w_tbl.to_pandas()
    wdf = wdf[~wdf["dataset"].astype(str).str.contains("casmi", case=False, na=False)].copy()
    w13_by_mol: dict[str, dict[str, float]] = {}
    for mid, grp in wdf.groupby("molecule_id", sort=False):
        w13_by_mol[str(mid)] = dict(zip(grp["key"].astype(str), grp["h2"].to_numpy(dtype=np.float64)))

    # Keep only shortlist rows from dev04_cube (strictly non-CASMI)
    ds_arr = cube_base["dataset"].astype(str).to_numpy()
    assert not any("casmi" in d.lower() for d in np.unique(ds_arr)), "CASMI found in dev04 cube!"
    sl_mask = cube_base["in_shortlist"].to_numpy(dtype=bool)
    sl_idx = np.flatnonzero(sl_mask)

    sl_df = pd.DataFrame(
        {
            "molecule_id": cube_base["molecule_id"].astype(str).to_numpy()[sl_idx],
            "key": cube_base["key"].astype(str).to_numpy()[sl_idx],
            "cos_ens4": cube_chans["ranker_ens4"]["cos_ens4_zscore_mean"].to_numpy(dtype=np.float64)[sl_idx],
            "glacier_v2": cube_chans["glacier_v2"]["g2_hybrid"].to_numpy(dtype=np.float64)[sl_idx],
            "flare_v2": cube_chans["flare_v1_v2"]["flare_v2_score_fe"].to_numpy(dtype=np.float64)[sl_idx],
        }
    )

    by_mol: dict[str, dict[str, Any]] = {}
    for mid, grp in sl_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        keys = grp["key"].to_numpy(dtype=object)
        wmap = w13_by_mol.get(mid_s, {})
        h2 = np.array([wmap.get(str(k), np.nan) for k in keys], dtype=np.float64)
        by_mol[mid_s] = {
            "keys": keys,
            "cos_ens4": grp["cos_ens4"].to_numpy(dtype=np.float64),
            "glacier_v2": grp["glacier_v2"].to_numpy(dtype=np.float64),
            "flare_v2": grp["flare_v2"].to_numpy(dtype=np.float64),
            "w13c1_h2": h2,
        }
    return by_mol


def consensus_for_item(
    sl_rec: Mapping[str, Any] | None,
    rows: Sequence[Mapping[str, Any]],
    *,
    exclude_keys: set[str] | None = None,
) -> dict[int, dict[str, float]]:
    """Compute zero-prior 4-family rank consensus for Known Ranks 1..3 strictly over surviving shortlist."""
    if sl_rec is None or not rows:
        return {}
    keys = sl_rec["keys"]
    if exclude_keys:
        keep = np.array([str(k) not in exclude_keys for k in keys], dtype=bool)
    else:
        keep = np.ones(len(keys), dtype=bool)
    if not keep.any():
        return {}
    k_kept = keys[keep]
    key_to_pos = {str(k): i for i, k in enumerate(k_kept)}
    sl_vals = {ch: sl_rec[ch][keep] for ch in LIR.FOUR_FAMILY_CHANNELS}
    fam_ranks = LIR.compute_shortlist_family_ranks(sl_vals)
    out: dict[int, dict[str, float]] = {}
    for k_rank in (1, 2, 3):
        if k_rank <= len(rows):
            rk_key = str(rows[k_rank - 1]["key"])
            pos = key_to_pos.get(rk_key)
            out[k_rank] = LIR.compute_known_rank_consensus(pos, fam_ranks)
    return out


def eval_config(
    items: Sequence[Mapping[str, Any]],
    pA: Sequence[np.ndarray],
    pB: Sequence[np.ndarray],
    consA: Sequence[Mapping[int, Mapping[str, float]]],
    consB: Sequence[Mapping[int, Mapping[str, float]]],
    policy: LIR.SpecialistAdmissionPolicy,
    gate: LIR.SelectiveRiskTierGate | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mid": [],
        "plA": [],
        "plB": [],
        "ngA": [],
        "admA": [],
        "admB": [],
        "cond_a_tier1": [],
        "cond_b_tier1": [],
    }
    use_gate = gate is not None and gate.enabled
    for it, a, b, cA, cB in zip(items, pA, pB, consA, consB):
        mA = LIR.admit_specialist_candidates(
            it["rows_A"], it["novA"], a, policy, top_k=CUT,
            selective_risk_gate=gate, known_consensus=cA if use_gate else None,
        )
        mB = LIR.admit_specialist_candidates(
            it["rows_B"], it["novB"], b, policy, top_k=CUT,
            selective_risk_gate=gate, known_consensus=cB if use_gate else None,
        )
        out["mid"].append(it["molecule_id"])
        out["plA"].append(P2._place(mA, it["tkeys"]))
        out["plB"].append(P2._place(mB, it["tkeys"]))
        out["ngA"].append(sum(1 for r in mA if r.get("is_generated")))
        out["cond_a_tier1"].append(1 if (mA and bool(mA[0].get("is_generated", False))) else 0)
        out["cond_b_tier1"].append(1 if (mB and bool(mB[0].get("is_generated", False))) else 0)
        out["admA"].append(mA)
        out["admB"].append(mB)
    return out


def write_eval_dir(base_dir: Path, st: Mapping[str, Any], items: Sequence[Mapping[str, Any]], adm_list: Sequence[list[dict[str, Any]]]) -> None:
    """Write `judge.py lao` compatible per-dataset ranked & molecules parquet directories."""
    by_ds: dict[str, list[dict[str, Any]]] = {}
    mols_by_ds: dict[str, list[str]] = {}
    for it, rows in zip(items, adm_list):
        ds = str(it["dataset"])
        mid = str(it["molecule_id"])
        mols_by_ds.setdefault(ds, []).append(mid)
        lst = by_ds.setdefault(ds, [])
        for rnk, r in enumerate(rows[:CUT], start=1):
            lst.append(
                {
                    "molecule_id": mid,
                    "key": str(r["key"]),
                    "rank": int(rnk),
                    "score": float(r.get("score", 0.0)),
                    "is_generated": bool(r.get("is_generated", False)),
                }
            )
    base_dir.mkdir(parents=True, exist_ok=True)
    for ds, recs in by_ds.items():
        d = base_dir / ds
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(recs).to_parquet(d / "ranked.parquet", index=False)
        pd.DataFrame({"molecule_id": mols_by_ds[ds]}).to_parquet(d / "molecules.parquet", index=False)


def main() -> int:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    _log("Loading dev04 static cube, 4-family shortlist channels, and fitting strict 5-fold OOF v1 specialist...")
    sl_by_mol = load_dev04_4fam_shortlist_maps()
    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    mol_df = st["molecules"]
    fold_ok = mol_df["fold"].astype(str).isin({"0", "1", "2", "3", "4"}).to_numpy()
    masks = dict(st["masks"])
    masks["enveda_plus_timsbench"] = masks["enveda_0_4"] | masks["timsbench"]
    masks["np_0_4"] = (
        mol_df["dataset"].astype(str).isin({"enveda_natural_products", "public_natural_products", "timsbench_plant_standards"}).to_numpy()
        & fold_ok
    )

    items_by_mode: dict[str, list[dict[str, Any]]] = {}
    probs_by_mode: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    consA_by_mode: dict[str, list[dict[int, dict[str, float]]]] = {}
    consB_by_mode: dict[str, list[dict[int, dict[str, float]]]] = {}

    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        # Strictly exclude fold == -1 / external_check from OOF fitting & evaluation
        mol_fold = st["mol_fold"]
        hyg_04 = [it for it in hyg_it if str(mol_fold.get(str(it["molecule_id"]), "")) in {"0", "1", "2", "3", "4"}]
        _, pA, pB = P4B.fit_oof_models(hyg_04, LIR.FEATURE_SCHEMA_V1)
        items_by_mode[mode] = hyg_04
        probs_by_mode[mode] = (pA, pB)
        consA_by_mode[mode] = [consensus_for_item(sl_by_mol.get(str(it["molecule_id"])), it["rows_A"]) for it in hyg_04]
        consB_by_mode[mode] = [
            consensus_for_item(sl_by_mol.get(str(it["molecule_id"])), it["rows_B"], exclude_keys=set(it["tkeys"]))
            for it in hyg_04
        ]
        _log(f"  dev04 {mode}: {len(hyg_04)} folds 0-4 molecules ready")

    configs: dict[str, tuple[LIR.SpecialistAdmissionPolicy, LIR.SelectiveRiskTierGate | None]] = {
        "shipped_reach_v4": (SHIPPED_REACH_V4_POLICY, None),
        "reach_v4_tier_cal": (
            replace(
                SHIPPED_REACH_V4_POLICY,
                tier1_prob=0.82,
                tier1_margin=1.5,
                tier2_prob=0.70,
                tier2_margin=1.0,
                tier3_prob=0.60,
            ),
            None,
        ),
        "arm_a_sgr_modal": (
            replace(
                SHIPPED_REACH_V4_POLICY,
                tier1_prob=None,
                tier2_prob=0.90,
                tier2_margin=1.5,
                tier3_prob=0.70,
            ),
            LIR.SelectiveRiskTierGate(
                enabled=True,
                allow_place1=False,
                min_fams_for_protection=3,
                protect_max_fam_rank_p1=None,
                protect_max_fam_rank_p2=3.0,
                protect_max_fam_rank_p3=3.0,
            ),
        ),
        "arm_a_sgr_relaxed": (
            replace(
                SHIPPED_REACH_V4_POLICY,
                tier1_prob=None,
                tier2_prob=0.65,
                tier2_margin=1.0,
                tier3_prob=0.50,
            ),
            LIR.SelectiveRiskTierGate(
                enabled=True,
                allow_place1=False,
                min_fams_for_protection=3,
                protect_max_fam_rank_p1=None,
                protect_max_fam_rank_p2=30.0,
                protect_max_fam_rank_p3=15.0,
            ),
        ),
        "arm_b_p1_unlocked_modal": (
            replace(
                SHIPPED_REACH_V4_POLICY,
                tier1_prob=0.65,
                tier1_margin=0.5,
                tier1_require_multi_parent=True,
                tier2_prob=0.55,
                tier2_margin=1.0,
                tier3_prob=0.45,
            ),
            LIR.SelectiveRiskTierGate(
                enabled=True,
                allow_place1=True,
                min_fams_for_protection=3,
                protect_max_fam_rank_p1=8.0,
                protect_max_fam_rank_p2=5.0,
                protect_max_fam_rank_p3=5.0,
            ),
        ),
    }

    frames: dict[str, dict[str, pd.DataFrame]] = {k: {} for k in configs}
    raw_res: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in configs}
    for cname, (pol, gate) in configs.items():
        for mode in MODES:
            pA, pB = probs_by_mode[mode]
            r = eval_config(items_by_mode[mode], pA, pB, consA_by_mode[mode], consB_by_mode[mode], pol, gate)
            raw_res[cname][mode] = r
            frames[cname][mode] = P2.per_molecule_frame(st, r, mode)

    # Compute exact paired CondA, CondB, H_top1, LAO Net@25%, and Section 6.1 Joint Expected MRR
    # (0.635 * dMRR_CondA + 0.365 * dMRR_CondB) vs shipped_reach_v4 AND vs reach_v4_tier_cal
    eval_slices = ("enveda_0_4", "timsbench", "enveda_plus_timsbench", "np_annotated", "dev_0_4")
    summary_out: dict[str, Any] = {
        "schema_version": "w14_t16_dev04_lao_eval/v1",
        "casmi_files_read": 0,
        "elapsed_sec": 0.0,
        "comparisons": {},
    }

    for cname in ("arm_a_sgr_modal", "arm_a_sgr_relaxed", "arm_b_p1_unlocked_modal"):
        summary_out["comparisons"][cname] = {}
        for bname in ("shipped_reach_v4", "reach_v4_tier_cal"):
            summary_out["comparisons"][cname][f"vs_{bname}"] = {}
            for mode in MODES:
                df_c = frames[cname][mode]
                df_b = frames[bname][mode]
                mrr_a_c = _mrr_from_place(df_c["plA"].to_numpy())
                mrr_a_b = _mrr_from_place(df_b["plA"].to_numpy())
                mrr_b_c = _mrr_from_place(df_c["plB"].to_numpy())
                mrr_b_b = _mrr_from_place(df_b["plB"].to_numpy())
                d_a = mrr_a_c - mrr_a_b
                d_b = mrr_b_c - mrr_b_b
                d_joint = 0.635 * d_a + 0.365 * d_b
                d_net25 = df_c["net25"].to_numpy(dtype=np.float64) - df_b["net25"].to_numpy(dtype=np.float64)
                h_top1_c = (df_c["plA"].to_numpy() == 1).astype(np.float64) - (df_c["pl_base"].to_numpy() == 1).astype(np.float64)

                mode_d: dict[str, Any] = {}
                for sl in eval_slices:
                    m = masks[sl]
                    mode_d[sl] = {
                        "n": int(m.sum()),
                        "dMRR_CondA": _paired_boot_ci(d_a[m]),
                        "dMRR_CondB": _paired_boot_ci(d_b[m]),
                        "dMRR_joint_635_365": _paired_boot_ci(d_joint[m]),
                        "dNet25": _paired_boot_ci(d_net25[m]),
                        "H_top1_vs_base": float(np.mean(h_top1_c[m])) if m.any() else 0.0,
                        "H_top1_flips": int(np.sum(h_top1_c[m] < -0.5)),
                    }
                summary_out["comparisons"][cname][f"vs_{bname}"][mode] = mode_d

    # Run official `judge.py lao --tier dev04` for Arm A modal and Arm B modal vs shipped_reach_v4
    _log("Running official `judge.py lao --tier dev04` (noref & twins)...")
    judge_out: dict[str, Any] = {}
    for mode in MODES:
        write_eval_dir(WORK_DIR / "base_a" / mode, st, items_by_mode[mode], [it["rows_A"] for it in items_by_mode[mode]])
        write_eval_dir(WORK_DIR / "shipped_reach_v4" / "cond_a" / mode, st, items_by_mode[mode], raw_res["shipped_reach_v4"][mode]["admA"])
        write_eval_dir(WORK_DIR / "shipped_reach_v4" / "cond_b" / mode, st, items_by_mode[mode], raw_res["shipped_reach_v4"][mode]["admB"])
        base_pm = WORK_DIR / f"base_v4_{mode}_per_mol.parquet"
        base_j = RES_DIR / f"judge_lao_base_v4_{mode}_dev04.json"
        subprocess.run(
            [
                sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
                "--base-a-dir", str(WORK_DIR / "base_a" / mode),
                "--cond-a-dir", str(WORK_DIR / "shipped_reach_v4" / "cond_a" / mode),
                "--cond-b-dir", str(WORK_DIR / "shipped_reach_v4" / "cond_b" / mode),
                "--mode", mode, "--tier", "dev04",
                "--save-per-mol-parquet", str(base_pm),
                "--out-json", str(base_j), "--no-log",
            ],
            check=True,
        )
        for tag in ("arm_a_sgr_modal", "arm_b_p1_unlocked_modal"):
            write_eval_dir(WORK_DIR / tag / "cond_a" / mode, st, items_by_mode[mode], raw_res[tag][mode]["admA"])
            write_eval_dir(WORK_DIR / tag / "cond_b" / mode, st, items_by_mode[mode], raw_res[tag][mode]["admB"])
            j_path = RES_DIR / f"judge_lao_{tag}_vs_v4_{mode}_dev04.json"
            subprocess.run(
                [
                    sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
                    "--base-a-dir", str(WORK_DIR / "base_a" / mode),
                    "--cond-a-dir", str(WORK_DIR / tag / "cond_a" / mode),
                    "--cond-b-dir", str(WORK_DIR / tag / "cond_b" / mode),
                    "--baseline-lao", str(base_pm),
                    "--mode", mode, "--tier", "dev04",
                    "--out-json", str(j_path), "--no-log",
                ],
                check=True,
            )
            judge_out[f"{tag}_{mode}"] = json.loads(j_path.read_text(encoding="utf-8"))

    summary_out["judge_lao_verdicts"] = {k: v.get("verdict") for k, v in judge_out.items()}
    summary_out["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = RES_DIR / "step3_dev04_lao_eval.json"
    out_path.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    _log(f"Wrote {out_path} in {summary_out['elapsed_sec']}s")

    for cname in ("arm_a_sgr_modal", "arm_a_sgr_relaxed", "arm_b_p1_unlocked_modal"):
        for mode in MODES:
            ev_t = summary_out["comparisons"][cname]["vs_shipped_reach_v4"][mode]["enveda_plus_timsbench"]
            np_a = summary_out["comparisons"][cname]["vs_shipped_reach_v4"][mode]["np_annotated"]
            j = ev_t["dMRR_joint_635_365"]
            print(
                f"{cname:24s} {mode:5s} | env+tims joint={j['delta']:+.5f} [{j['ci_lo']:+.5f},{j['ci_hi']:+.5f}] "
                f"(CondA={ev_t['dMRR_CondA']['delta']:+.5f}, CondB={ev_t['dMRR_CondB']['delta']:+.5f}) | "
                f"np_ann dNet25={np_a['dNet25']['delta']:+.5f} H_top1_flips={np_a['H_top1_flips']}"
            )
    print("judge.py lao verdicts:", summary_out["judge_lao_verdicts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
