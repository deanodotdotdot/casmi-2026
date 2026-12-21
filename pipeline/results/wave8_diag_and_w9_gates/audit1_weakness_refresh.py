"""Audit 1: Refresh Condition A `weakness_map` and `a2_local_loss` buckets from
`wave_d_s4_t1a` (0.486) to `wave_d_s4_t1a_v2_t1c` (0.491 order base) on `dev04_cube`.

Strictly dev folds 0-4 only (zero CASMI files read). Never mutates `main/build/dev04_cube/`;
all intermediate per-molecule tables are written to this worktree's `build/wave8_diag/`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import judge as J
from pipeline.evaluation import weakness_map as WM
from pipeline.formula_to_isomer.lookup import Index
from pipeline.paths import OUT
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OUT_DIR = Path(__file__).resolve().parent
WORK_BUILD = OUT / "wave8_diag"


def _build_frame_from_per_mol(
    cdir: Path,
    manifest: dict[str, Any],
    molecules: pd.DataFrame,
    per_mol: pd.DataFrame,
    baseline_name: str,
    per_mol_sha256: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    DC.assert_no_casmi(molecules["dataset"].astype(str).unique().tolist())
    frame = molecules.merge(per_mol, on="molecule_id", how="left", validate="one_to_one")
    frame["element_class"] = DC.molecule_element_classes(frame)

    cand = pq.read_table(
        cdir / "base_candidates.parquet",
        columns=["molecule_id", "formula_key", "is_answer"],
    ).to_pandas()
    answer_formula = (
        cand.loc[cand["is_answer"].to_numpy(bool)]
        .drop_duplicates("molecule_id")
        .set_index("molecule_id")["formula_key"]
    )
    cand["answer_formula"] = cand["molecule_id"].map(answer_formula)
    same = cand.loc[cand["formula_key"] == cand["answer_formula"]].groupby("molecule_id").size()
    frame["same_formula_candidates"] = frame["molecule_id"].map(same)
    try:
        spans = Index().spans(answer_formula.to_numpy())
        known = pd.Series(spans[:, 1] - spans[:, 0], index=answer_formula.index, dtype="float64")
        isomers_from = "the isomer index (pipeline/formula_to_isomer)"
    except FileNotFoundError:
        known = pd.Series(dtype="float64")
        isomers_from = None
    frame["index_isomers"] = frame["molecule_id"].map(known)

    frame = frame.loc[frame["fold"].astype(str) != "external_check"].reset_index(drop=True)
    for mode in WM.MODES:
        frame[f"rr_{mode}"] = frame[f"rr_{mode}"].fillna(0.0)
    frame["mass_half"] = np.where(
        frame["is_light_le348"].to_numpy(bool),
        "light (348 Da or less)",
        "heavy (over 348 Da)",
    )
    frame["mass_band"] = pd.cut(frame["neutral_mass"], WM.MASS_EDGES, labels=WM.MASS_LABELS).astype(object)
    crowd = pd.cut(frame["same_formula_candidates"], WM.CROWD_EDGES, labels=WM.CROWD_LABELS).astype(object)
    frame["crowding"] = crowd.where(frame["same_formula_candidates"].notna(), WM.NOT_AMONG)
    isomers = pd.cut(frame["index_isomers"], WM.ISOMER_EDGES, labels=WM.ISOMER_LABELS).astype(object)
    frame["known_isomers"] = isomers.where(
        frame["index_isomers"].notna(),
        WM.NOT_AMONG if isomers_from else "no index installed",
    )
    frame["spectra"] = pd.cut(frame["n_spectra"], WM.SPECTRA_EDGES, labels=WM.SPECTRA_LABELS).astype(object)
    frame["class_and_half"] = frame["element_class"] + ", " + frame["mass_half"]
    source = {
        "cube": str(cdir),
        "cube_built_utc": manifest.get("built_utc"),
        "baseline": baseline_name,
        "baseline_per_mol_sha256": per_mol_sha256,
        "molecules_parquet_sha256": manifest.get("files", {}).get("molecules.parquet", {}).get("sha256"),
        "element_class_from": (
            "the cube's column"
            if "element_class" in molecules.columns
            else "the evaluation catalog's formula of the primary answer"
        ),
        "known_isomers_from": isomers_from,
    }
    return frame, source


def _build_weakness_record(frame: pd.DataFrame, source: dict[str, Any], n_boot: int = J.BOOT) -> dict[str, Any]:
    record: dict[str, Any] = {
        "what": "where the baseline loses score on development folds 0 to 4 (no CASMI set is read); score is MRR@25",
        "source": source,
        "bootstrap_draws": n_boot,
        "pools": {},
    }
    for pool_name, datasets in WM.POOLS.items():
        pool = frame.loc[frame["dataset"].isin(datasets)].reset_index(drop=True)
        if pool.empty:
            continue
        record["pools"][pool_name] = {
            "datasets": list(datasets),
            "all": WM.slice_row(pool, pool, n_boot),
            "by_element_class": WM.cut(pool, "element_class", n_boot),
            "by_element_class_and_mass_half": WM.cut(pool, "class_and_half", n_boot),
            "by_mass_half": WM.cut(pool, "mass_half", n_boot),
            "by_mass_band": WM.cut(pool, "mass_band", n_boot, order=WM.MASS_LABELS),
            "by_known_isomers": WM.cut(
                pool, "known_isomers", n_boot, order=(*WM.ISOMER_LABELS, WM.NOT_AMONG, "no index installed")
            ),
            "by_same_formula_candidates": WM.cut(
                pool, "crowding", n_boot, order=(*WM.CROWD_LABELS, WM.NOT_AMONG)
            ),
            "by_polarity": WM.cut(pool, "polarity", n_boot),
            "by_adduct_family": WM.cut(pool, "regime", n_boot),
            "by_spectra": WM.cut(pool, "spectra", n_boot, order=WM.SPECTRA_LABELS),
            "by_dataset": WM.cut(pool, "dataset", n_boot),
            "class_profile": WM.class_profile(pool),
            "cho_against_chno_inside_equal_cells": WM.class_gap_inside_cells(
                pool, n_boot, "known_isomers" if source["known_isomers_from"] else "crowding"
            ),
        }
    record["cho_against_chno_by_dataset"] = WM.class_gap_by_dataset(frame, n_boot)
    record["development_folds_beside_the_board"] = WM.dev_beside_board(frame)
    record["board_probe_power"] = WM.board_probe_power(
        frame, record["development_folds_beside_the_board"].get("public_board")
    )
    return record


def _condition_a_buckets(part: pd.DataFrame) -> dict[str, Any]:
    """Condition A (noref) loss decomposition for a slice of molecules."""
    n = int(len(part))
    rr_noref = part["rr_noref"].to_numpy(np.float64)
    rr_nolib = part["rr_nolib"].to_numpy(np.float64)
    pl_noref = part["place_noref"].to_numpy(np.float64)
    not_among = part["same_formula_candidates"].isna().to_numpy(bool)
    in_25 = np.isfinite(pl_noref) & (pl_noref <= J.CUT)

    # Wrong library promotion: library strictly lowered the answer's reciprocal rank under noref vs nolib
    wrong_lib = (rr_noref < rr_nolib - 1e-12)
    lib_hurt_loss = float(np.maximum(0.0, rr_nolib - rr_noref).sum())
    lib_net_delta = float((rr_noref - rr_nolib).mean()) if n > 0 else 0.0

    # Mutually exclusive Condition A outcome buckets (summing to n)
    b_place1 = (pl_noref == 1)
    b_not_among = (~b_place1) & not_among
    b_wrong_lib = (~b_place1) & (~b_not_among) & wrong_lib
    b_p2_3_clean = (~b_place1) & (~b_not_among) & (~b_wrong_lib) & (pl_noref >= 2) & (pl_noref <= 3)
    b_p4_25_clean = (~b_place1) & (~b_not_among) & (~b_wrong_lib) & (pl_noref >= 4) & in_25
    b_out25_clean = (~b_place1) & (~b_not_among) & (~b_wrong_lib) & (~in_25)

    lost = 1.0 - rr_noref
    total_lost = float(lost.sum())

    def _b(mask: np.ndarray) -> dict[str, Any]:
        c = int(mask.sum())
        l = float(lost[mask].sum())
        return {
            "count": c,
            "share_of_mols": round(c / n, 4) if n else 0.0,
            "lost_mrr_sum": round(l, 4),
            "share_of_lost": round(l / total_lost, 4) if total_lost > 0 else 0.0,
        }

    return {
        "n": n,
        "mrr_noref": round(float(rr_noref.mean()), 4) if n else 0.0,
        "mrr_nolib": round(float(rr_nolib.mean()), 4) if n else 0.0,
        "mrr_twins": round(float(part["rr_twins"].to_numpy(np.float64).mean()), 4) if n else 0.0,
        "library_cost_mean": round(lib_net_delta, 4),
        "wrong_lib_promotion_count": int(wrong_lib.sum()),
        "wrong_lib_promotion_mrr_loss_sum": round(lib_hurt_loss, 4),
        "wrong_lib_promotion_mrr_cost_mean": round(-lib_hurt_loss / n, 4) if n else 0.0,
        "buckets": {
            "place_1": _b(b_place1),
            "answer_not_among_candidates": _b(b_not_among),
            "wrong_library_promotion": _b(b_wrong_lib),
            "places_2_to_3_clean": _b(b_p2_3_clean),
            "places_4_to_25_clean": _b(b_p4_25_clean),
            "outside_25_in_candidates_clean": _b(b_out25_clean),
        },
    }


def main() -> None:
    t0 = time.time()
    WORK_BUILD.mkdir(parents=True, exist_ok=True)
    cdir = DC.resolve_cube_dir(None)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cdir)
    need_chans = sorted(set(J.needed_channels_for_spec(spec)))
    _, molecules, base, channels = DC.load_cube(cdir, channels=need_chans)

    # 1. Frozen wave_d_s4_t1a per_mol
    pm_t1a = J._load_frozen_baseline(cdir, manifest, "wave_d_s4_t1a")
    assert pm_t1a is not None

    # 2. Compute wave_d_s4_t1a_v2_t1c per_mol in worktree build/
    pm_v2_t1c = J.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", modes=J.LIB_MODES,
        hook=apply_t1a_v2_t1c, cube_dir=cdir,
    )
    pm_out_path = WORK_BUILD / "wave_d_s4_t1a_v2_t1c_per_mol.parquet"
    pq.write_table(pa.Table.from_pandas(pm_v2_t1c, preserve_index=False), pm_out_path)
    pm_sha = DC.file_sha256(pm_out_path)

    # 3. Build full weakness_map records for both baselines
    frame_t1a, src_t1a = _build_frame_from_per_mol(
        cdir, manifest, molecules, pm_t1a, "wave_d_s4_t1a", manifest["baselines"]["wave_d_s4_t1a"]["per_mol_sha256"]
    )
    frame_v2, src_v2 = _build_frame_from_per_mol(
        cdir, manifest, molecules, pm_v2_t1c, "wave_d_s4_t1a_v2_t1c", pm_sha
    )

    rec_v2 = _build_weakness_record(frame_v2, src_v2, n_boot=J.BOOT)
    rec_t1a = _build_weakness_record(frame_t1a, src_t1a, n_boot=J.BOOT)

    (OUT_DIR / "audit1_weakness_map_t1a_v2_t1c.json").write_text(
        json.dumps(rec_v2, indent=2) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "audit1_weakness_map_t1a_v2_t1c.md").write_text(
        WM.render(rec_v2), encoding="utf-8"
    )

    # 4. Compute key gaps & Condition A buckets comparison
    def _extract_key_metrics(rec: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
        np_p = rec["pools"]["natural_products"]
        cho = np_p["by_element_class"]["CHO"]
        chno = np_p["by_element_class"]["CHNO"]
        light = np_p["by_mass_half"]["light (348 Da or less)"]
        heavy = np_p["by_mass_half"]["heavy (over 348 Da)"]

        np_df = frame.loc[frame["dataset"].isin(WM.POOLS["natural_products"])]
        env_df = frame.loc[frame["dataset"] == "enveda_natural_products"]
        tims_df = frame.loc[frame["dataset"] == "timsbench_plant_standards"]
        env_tims_df = frame.loc[frame["dataset"].isin(["enveda_natural_products", "timsbench_plant_standards"])]

        cho_gap = WM._gap(
            np_df.loc[np_df["element_class"] == "CHO", "rr_noref"].to_numpy(np.float64),
            np_df.loc[np_df["element_class"] == "CHNO", "rr_noref"].to_numpy(np.float64),
            J.BOOT,
        )
        lh_gap = WM._gap(
            np_df.loc[np_df["is_light_le348"].to_numpy(bool), "rr_noref"].to_numpy(np.float64),
            np_df.loc[~np_df["is_light_le348"].to_numpy(bool), "rr_noref"].to_numpy(np.float64),
            J.BOOT,
        )
        env_lh_gap = WM._gap(
            env_df.loc[env_df["is_light_le348"].to_numpy(bool), "rr_noref"].to_numpy(np.float64),
            env_df.loc[~env_df["is_light_le348"].to_numpy(bool), "rr_noref"].to_numpy(np.float64),
            J.BOOT,
        )

        return {
            "np_0_4_all": np_p["all"],
            "cho_score_noref": cho["score_noref"],
            "chno_score_noref": chno["score_noref"],
            "cho_minus_chno": cho_gap,
            "cho_share_of_lost": cho["share_of_lost_score"],
            "cho_library_cost": cho["library_cost"],
            "light_score_noref": light["score_noref"],
            "heavy_score_noref": heavy["score_noref"],
            "light_minus_heavy_np": lh_gap,
            "light_minus_heavy_enveda": env_lh_gap,
            "np_library_cost": np_p["all"]["library_cost"],
            "np_library_cost_ci95": np_p["all"]["library_cost_ci95"],
            "condition_a_buckets": {
                "enveda_0_4": _condition_a_buckets(env_df),
                "timsbench": _condition_a_buckets(tims_df),
                "enveda_plus_timsbench": _condition_a_buckets(env_tims_df),
                "np_0_4": _condition_a_buckets(np_df),
            },
        }

    m_t1a = _extract_key_metrics(rec_t1a, frame_t1a)
    m_v2 = _extract_key_metrics(rec_v2, frame_v2)

    # Paired bootstrap diff of wave_d_s4_t1a_v2_t1c vs wave_d_s4_t1a
    cmp_vs_t1a = J.compare_per_molecule(molecules, pm_t1a, pm_v2_t1c, tier="dev04", modes=J.LIB_MODES, n_boot=J.BOOT)

    summary = {
        "schema_version": "audit1_weakness_refresh/v1",
        "elapsed_s": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "worktree_per_mol_parquet": str(pm_out_path),
        "worktree_per_mol_sha256": pm_sha,
        "wave_d_s4_t1a": m_t1a,
        "wave_d_s4_t1a_v2_t1c": m_v2,
        "paired_delta_t1a_v2_t1c_vs_t1a": {
            mode: {
                sl: cmp_vs_t1a[mode][sl]
                for sl in ("np_0_4", "enveda_0_4", "enveda_light_le348", "timsbench", "public_np_0_4", "gnps_0_4", "np_cho", "np_chno", "np_neg_only")
                if sl in cmp_vs_t1a[mode]
            }
            for mode in ("noref", "twins", "nolib")
        },
    }
    (OUT_DIR / "audit1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"[Audit 1] Done in {summary['elapsed_s']}s")
    print(f"  np_0_4 noref:  {m_t1a['np_0_4_all']['score_noref']:.4f} -> {m_v2['np_0_4_all']['score_noref']:.4f} "
          f"(lib cost {m_t1a['np_library_cost']:+.4f} -> {m_v2['np_library_cost']:+.4f})")
    print(f"  CHO vs CHNO:   {m_t1a['cho_score_noref']:.4f} vs {m_t1a['chno_score_noref']:.4f} ({m_t1a['cho_minus_chno']['gap']:+.4f}) "
          f"-> {m_v2['cho_score_noref']:.4f} vs {m_v2['chno_score_noref']:.4f} ({m_v2['cho_minus_chno']['gap']:+.4f})")
    print(f"  Light vs Heavy (NP): {m_t1a['light_score_noref']:.4f} vs {m_t1a['heavy_score_noref']:.4f} ({m_t1a['light_minus_heavy_np']['gap']:+.4f}) "
          f"-> {m_v2['light_score_noref']:.4f} vs {m_v2['heavy_score_noref']:.4f} ({m_v2['light_minus_heavy_np']['gap']:+.4f})")
    for sl in ("enveda_0_4", "timsbench", "enveda_plus_timsbench", "np_0_4"):
        b1 = m_t1a["condition_a_buckets"][sl]
        b2 = m_v2["condition_a_buckets"][sl]
        print(f"  [{sl}] n={b2['n']} noref={b1['mrr_noref']:.4f}->{b2['mrr_noref']:.4f} "
              f"wrong_lib_cnt={b1['wrong_lib_promotion_count']}->{b2['wrong_lib_promotion_count']} "
              f"wrong_lib_cost={b1['wrong_lib_promotion_mrr_cost_mean']:+.4f}->{b2['wrong_lib_promotion_mrr_cost_mean']:+.4f} "
              f"p1={b1['buckets']['place_1']['count']}->{b2['buckets']['place_1']['count']} "
              f"p2_3_clean={b1['buckets']['places_2_to_3_clean']['count']}->{b2['buckets']['places_2_to_3_clean']['count']}")


if __name__ == "__main__":
    main()
