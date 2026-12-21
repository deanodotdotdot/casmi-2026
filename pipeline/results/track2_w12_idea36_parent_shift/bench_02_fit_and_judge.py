"""W12 Idea #36 Bench 02 (0-CU):
1. Fit production `v1_shift` specialist strictly on #51a-filtered dev04 folds 0-4 and export as
   pure-NumPy `monotone_hgbr.json` (zero joblib unpickling on Kaggle; max_abs_diff == 0.0 verified)
   into worktree `build/track2_w12_idea36_parent_shift/production_specialist_v1_shift/`.
2. Verify 0.0 parity between production `pipeline.isomer_rank.parent_shift.attach_live_shift_features`
   and `run_part2_double_diff_shift.attach_shift_features`.
3. Run official `judge.py lao` (`noref`, `twins`) and `judge.py dirs` (vs `reach_v3_p12_hygiene`
   AND vs `reach_v4_unlocked`) for `ens_a50` (`0.50 * p_v1 + 0.50 * p_v1_shift`, strict 5-fold OOF
   via production `LIR.admit_specialist_candidates`, 0 CASMI reads).
"""
from __future__ import annotations

from dataclasses import replace
import json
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
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import local_isomer_reranker as LIR
from pipeline.isomer_rank import parent_shift as PS
from pipeline.isomer_rank import reference as REF
from pipeline.paths import INPUTS, OUT
from pipeline.results.track2_reach_v3_placement import run_phase2_eval as P2
from pipeline.results.track2_w12_idea36_parent_shift import bench_01_diagnose_and_ensemble as B1
from pipeline.results.track2_w8a_shift_slot import run_part1_slot_and_tier1 as P1
from pipeline.results.track2_w8a_shift_slot import run_part2_double_diff_shift as P36
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
WORK_DIR = OUT / "track2_w12_idea36_parent_shift"
SPEC_OUT_DIR = WORK_DIR / "production_specialist_v1_shift"
CACHE_DIR = INPUTS / "track2_reach_v2" / "score_cache"
MODES: tuple[str, ...] = ("noref", "twins")
SLICES = ("np_annotated", "np_0_4", "enveda_0_4", "timsbench", "np_cho", "dev_pubchem_only", "dev_0_4")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_variant_dirs(st: Mapping[str, Any], name: str, mode: str, items: Sequence[Mapping[str, Any]], res: Mapping[str, Any]) -> Path:
    root = WORK_DIR / "variants" / name
    by_ds_A: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    by_ds_B: dict[str, list] = {ds: [] for ds in DC.DEV_DATASETS}
    for it, a, b in zip(items, res["admA"], res["admB"]):
        by_ds_A[it["dataset"]].extend(a)
        by_ds_B[it["dataset"]].extend(b)
    for ds in DC.DEV_DATASETS:
        mols_df = pq.read_table(st["base_dirs"][(ds, mode)] / "molecules.parquet").to_pandas()
        for cond, rows in (("cond_a", by_ds_A[ds]), ("cond_b", by_ds_B[ds])):
            d = root / cond / mode / ds
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pandas(mols_df, preserve_index=False), d / "molecules.parquet", compression="zstd")
            df = pd.DataFrame(rows)
            keep = [
                c for c in (
                    "molecule_id", "key", "rank", "source", "is_generated", "prior",
                    "promoted", "smiles", "sp_plus_f", "specialist_prob", "tier_place",
                ) if c in df.columns
            ]
            pq.write_table(pa.Table.from_pandas(df[keep], preserve_index=False), d / "ranked.parquet", compression="zstd")
        ba = WORK_DIR / "base_a" / mode / ds
        ba.mkdir(parents=True, exist_ok=True)
        for fn in ("molecules.parquet", "ranked.parquet"):
            if not (ba / fn).is_file():
                (ba / fn).write_bytes((st["base_dirs"][(ds, mode)] / fn).read_bytes())
    return root


def run_judge_lao(name: str, root: Path, mode: str) -> dict[str, Any]:
    out_json = RES_DIR / f"judge_lao_{name}_{mode}_dev04.json"
    subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "lao",
            "--base-a-dir", str(WORK_DIR / "base_a" / mode),
            "--cond-a-dir", str(root / "cond_a" / mode),
            "--cond-b-dir", str(root / "cond_b" / mode),
            "--mode", mode, "--tier", "dev04",
            "--out-json", str(out_json), "--no-log",
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def run_judge_dirs(name: str, cand_root: Path, base_noref: Path, base_twins: Path, suffix: str) -> dict[str, Any]:
    out_json = RES_DIR / f"judge_dirs_{name}_{suffix}_dev04.json"
    subprocess.run(
        [
            sys.executable, "-I", str(ROOT / "pipeline" / "evaluation" / "judge.py"), "dirs",
            "--base-noref-dir", str(base_noref),
            "--noref-dir", str(cand_root / "cond_a" / "noref"),
            "--base-twins-dir", str(base_twins),
            "--twins-dir", str(cand_root / "cond_a" / "twins"),
            "--tier", "dev04", "--out-json", str(out_json), "--no-log",
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    e180 = R51A._load_e180()
    st = P2.load_static(CACHE_DIR)
    masks = st["masks"]

    items_hyg: dict[str, list[dict[str, Any]]] = {}
    probs_v1: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        raw_it = P2.build_items(st, "live", mode, LIR.FEATURE_SCHEMA_V1)
        hyg_it = R51A._filter_items_e180(raw_it, e180)
        items_hyg[mode] = hyg_it
        pA, pB, _ = P2.run_oof(hyg_it, LIR.FEATURE_SCHEMA_V1)
        probs_v1[mode] = (pA, pB)

    ref = REF.Reference()
    q_specs, hide_by_ds_mode = P36.load_query_spectra_and_hides(ref)
    sims_e35, parent_smiles, _ = B1.build_or_load_shift_sims(items_hyg, q_specs)
    all_csmis = {str(g.get("smiles", "")) for m in MODES for it in items_hyg[m] for novs in (it["novA"], it["novB"]) for g in novs if g.get("smiles")}
    mass_map = P36._exact_mass_map(sorted(set(parent_smiles.values()) | all_csmis))
    items_sh, _ = P36.attach_shift_features(items_hyg, ref, q_specs, hide_by_ds_mode, parent_smiles, sims_e35, mass_map)

    # 1. Verify 0.0 parity between production PS.attach_live_shift_features and P36.attach_shift_features on enveda noref
    ev_items = [it for it in items_sh["noref"] if it["dataset"] == "enveda_natural_products" and it["novB"]]
    mol_pos, hide_codes = hide_by_ds_mode[("enveda_natural_products", "noref")]
    live_novs = {str(it["molecule_id"]): [dict(g) for g in it["novB"]] for it in ev_items}
    PS.attach_live_shift_features(
        live_novs, q_specs, ref, parent_smiles,
        hide_mol_pos=mol_pos, hide_codes=hide_codes, precomputed_sims=sims_e35,
    )
    max_feat_diff = 0.0
    n_checked_rows = 0
    for it in ev_items:
        mid = str(it["molecule_id"])
        X_ref = it["XB"][:, len(LIR.SPECIALIST_FEATURES):]
        X_live = np.column_stack([
            np.array([float(g[col]) for g in live_novs[mid]], dtype=np.float64)
            for col in PS.SHIFT_EXTRA_FEATURES
        ])
        max_feat_diff = max(max_feat_diff, float(np.max(np.abs(X_ref - X_live))))
        n_checked_rows += len(X_ref)
    _log(f"Production parent_shift.attach_live_shift_features parity on Enveda noref ({n_checked_rows} rows): max_abs_diff = {max_feat_diff:.3e}")
    assert max_feat_diff <= 1e-12, f"Parity mismatch: {max_feat_diff}"

    # 2. Fit & export pure-NumPy production v1_shift specialist on dev04 folds 0-4 (#51a-filtered noref Cond B)
    X_list, y_list, w_list = [], [], []
    for it in items_sh["noref"]:
        if it["fold"] not in (0, 1, 2, 3, 4) or len(it["XB"]) == 0:
            continue
        y_b = np.array([1 if str(g["key"]) in it["tkeys"] else 0 for g in it["novB"]], dtype=np.int64)
        w_m = np.full(len(y_b), 2.0 if it["is_np"] else 0.5, dtype=np.float64)
        X_list.append(it["XB"])
        y_list.append(y_b)
        w_list.append(w_m)
    X_tr = np.vstack(X_list)
    y_tr = np.concatenate(y_list)
    w_tr = np.concatenate(w_list)

    spec = LIR.LocalIsomerSpecialist(random_state=42, feature_schema=LIR.FEATURE_SCHEMA_V1_SHIFT).fit(X_tr, y_tr, sample_weight=w_tr)
    rec = LIR.save_production_specialist(
        spec,
        SPEC_OUT_DIR,
        policy=B1.REACH_V4_POLICY,
        provenance={
            "experiment": "w12_idea36_parent_shift",
            "train_filter": "dev04_folds_0_4_51a_hygiene_noref_condB",
            "n_train_rows": int(len(y_tr)),
            "n_train_pos": int(y_tr.sum()),
            "ensemble_blend_weight_v1_shift": 0.5,
        },
        parity_X=X_tr,
        write_joblib=False,
    )
    # Verify reload from pure-NumPy JSON with zero joblib file present
    assert not (SPEC_OUT_DIR / "monotone_hgbr.joblib").exists()
    spec_reloaded, _, _ = LIR.load_production_specialist(SPEC_OUT_DIR, prefer_json=True)
    p_orig = spec.predict_proba(X_tr)
    p_json = spec_reloaded.predict_proba(X_tr)
    max_dp = float(np.max(np.abs(p_orig - p_json)))
    _log(f"Exported pure-NumPy v1_shift specialist -> {SPEC_OUT_DIR} (max |dp| vs sklearn = {max_dp:.3e}, mono_ok={rec['all_monotone_pos_ge_zero']})")
    assert max_dp <= 1e-12

    # 3. Official judge.py lao + judge.py dirs for ens_a50 vs reach_v3_p12_hygiene and reach_v4_unlocked
    probs_sh: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for mode in MODES:
        pA, pB, _ = P2.run_oof(items_sh[mode], LIR.FEATURE_SCHEMA_V1_SHIFT)
        probs_sh[mode] = (pA, pB)

    hyg_root = None
    v4_root = None
    ens_root = None
    judge_out: dict[str, Any] = {}
    for mode in MODES:
        res_hyg = B1.eval_with_policy(items_hyg[mode], probs_v1[mode][0], probs_v1[mode][1], P1.REACH_V3_P12)
        res_v4 = B1.eval_with_policy(items_hyg[mode], probs_v1[mode][0], probs_v1[mode][1], B1.REACH_V4_POLICY)
        pA_50 = B1.blend_probs(probs_v1[mode][0], probs_sh[mode][0], 0.50)
        pB_50 = B1.blend_probs(probs_v1[mode][1], probs_sh[mode][1], 0.50)
        res_ens = B1.eval_with_policy(items_sh[mode], pA_50, pB_50, B1.REACH_V4_POLICY)

        hyg_root = write_variant_dirs(st, "reach_v3_p12_hygiene", mode, items_hyg[mode], res_hyg)
        v4_root = write_variant_dirs(st, "reach_v4_unlocked", mode, items_hyg[mode], res_v4)
        ens_root = write_variant_dirs(st, "reach_v4_shift_ens50", mode, items_sh[mode], res_ens)

        lao_rec = run_judge_lao("reach_v4_shift_ens50", ens_root, mode)
        judge_out[f"lao_{mode}"] = {
            "verdict": lao_rec["verdict"],
            "slices": {s: lao_rec["slices"][s] for s in SLICES if s in lao_rec["slices"]},
        }

    dirs_hyg = run_judge_dirs("reach_v4_shift_ens50", ens_root, hyg_root / "cond_a" / "noref", hyg_root / "cond_a" / "twins", "condA_vs_hyg")
    dirs_v4 = run_judge_dirs("reach_v4_shift_ens50", ens_root, v4_root / "cond_a" / "noref", v4_root / "cond_a" / "twins", "condA_vs_v4")
    judge_out["dirs_vs_hyg"] = {"verdict": dirs_hyg.get("verdict"), "reasons": dirs_hyg.get("reasons")}
    judge_out["dirs_vs_v4"] = {"verdict": dirs_v4.get("verdict"), "reasons": dirs_v4.get("reasons")}

    summary = {
        "elapsed_seconds": round(time.time() - t0, 1),
        "live_shift_parity_max_abs_diff": max_feat_diff,
        "live_shift_parity_rows": n_checked_rows,
        "specialist_dir": str(SPEC_OUT_DIR),
        "specialist_record": rec,
        "specialist_json_reload_max_abs_dp": max_dp,
        "judge": judge_out,
    }
    DC._atomic_write_json(RES_DIR / "bench_02_fit_and_judge.json", summary)
    _log(
        f"DONE bench_02: lao_nr={judge_out['lao_noref']['verdict']} lao_tw={judge_out['lao_twins']['verdict']} "
        f"dirs_hyg={judge_out['dirs_vs_hyg']['verdict']} dirs_v4={judge_out['dirs_vs_v4']['verdict']} ({summary['elapsed_seconds']}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
