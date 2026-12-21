"""W12 Bench 01 (0-CU): #51b Novel-Formula Rescue at 350-400 Da using wired DRS._apply_novel_formula_rescue.

Tests exact production code path for Condition A (unmasked zero-harm) AND Condition C (Leave-Formula-Out)
on dev04 np_0_4 molecules in (350, 400] Da and > 400 Da across min_modcos in {0.65, 0.70, 0.72, 0.75}.
Zero CASMI reads; writes only to this worktree's pipeline/results/track2_w12_reach_v4_unlocked/.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(1)

import numpy as np
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import frozen_baselines as FB
from pipeline.evaluation import judge as J
from pipeline.formula import rules as frules
from pipeline.formula_to_isomer import virtual_np_grounded as VNG
from pipeline.formula_to_isomer.lookup import Index
from pipeline.isomer_rank import colab_batch_score as CBS
from pipeline.isomer_rank import deep_reach_stage as DRS
from pipeline.isomer_rank import virtual_np_stage as VNS
from pipeline.isomer_rank.library_match import read_hide
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS
from pipeline.results.track2_w9e_formula_reach import run_51a_e180_parents as R51A

RES_DIR = Path(__file__).resolve().parent
NP_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products")
MODCOS_GRID = (0.65, 0.70, 0.72, 0.75)
PROCESSES = 12


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    e180 = R51A._load_e180()
    idx = Index(INPUTS / "formula_to_isomer/index")
    ref = Reference(INPUTS / "isomer_rank/reference")
    pidx = R51A._build_filtered_pidx(idx, ref, e180)
    _log(f"Loaded e180-filtered RefParentIndex: {pidx.n_parents:,} parents")

    cdir = DC.resolve_cube_dir()
    _, molecules, base_eval, _ = DC.load_cube(cdir, channels=[])
    truth = J._load_truth_keys(list(NP_DATASETS), base=base_eval)
    base_dirs = FB.resolve_baseline_dirs("wave_d_s4_t1a", list(NP_DATASETS), ("noref",))
    fold_ok = set(molecules.loc[molecules["fold"].astype(str).isin({"0", "1", "2", "3", "4"}), "molecule_id"].astype(str))

    ds_data: dict[str, dict[str, Any]] = {}
    for ds in NP_DATASETS:
        CBS.enforce_casmi_lock(dataset=ds)
        eval_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra"
        spec_df = pq.read_table(eval_dir / "spectra" / "spectra.parquet").to_pandas()
        rk_df = pq.read_table(base_dirs[(ds, "noref")] / "ranked.parquet", columns=["molecule_id", "formula_key", "formula"]).to_pandas()
        best_llr = {str(m): float(g["formula"].max()) for m, g in rk_df.groupby("molecule_id", sort=False) if len(g)}

        sub_b = base_eval[base_eval["dataset"].astype(str) == ds]
        t_rows = {}
        for r in sub_b.itertuples(index=False):
            m = str(r.molecule_id)
            if m in fold_ok and str(r.key) in truth.get(m, set()) and m not in t_rows:
                fk = int(r.formula_key) & 0xFFFFFFFFFFFFFFFF
                mass = float(frules.mass_of(frules.unpack_keys(np.array([fk], dtype=np.uint64)))[0])
                if mass > 350.0:
                    t_rows[m] = {"molecule_id": m, "dataset": ds, "true_fk": fk, "mass": mass, "best_known_llr": best_llr.get(m, -1e9)}
        mids = sorted(t_rows)
        flat_spec = VNS.load_flat_spectra(eval_dir / "spectra" / "spectra.parquet", mids)
        hidden, _ = read_hide(eval_dir / "hide_noref.parquet", mids, ref)
        del_map = {m: set(truth[m]) for m in mids}
        excl_keys = {m: set(del_map[m]) for m in mids}
        if hidden is not None and len(hidden) > 0:
            hm = hidden // ref.n
            hr = hidden % ref.n
            h_kidx = ref.spectrum_key[hr]
            for mi_h, ki_h in zip(hm.tolist(), h_kidx.tolist()):
                kv = ref.keys[ki_h]
                ks = kv.decode("ascii") if isinstance(kv, (bytes, np.bytes_)) else str(kv)
                excl_keys.setdefault(mids[mi_h], set()).add(ks)
        ds_data[ds] = {
            "rows": t_rows, "mids": mids, "spectra_path": eval_dir / "spectra" / "spectra.parquet",
            "flat_spec": flat_spec, "hidden": hidden, "del_map": del_map, "excl_keys": excl_keys,
        }

    n_350_400 = sum(1 for ds in NP_DATASETS for r in ds_data[ds]["rows"].values() if r["mass"] <= 400.0)
    n_gt_400 = sum(1 for ds in NP_DATASETS for r in ds_data[ds]["rows"].values() if r["mass"] > 400.0)
    _log(f"np_0_4 mass bands: (350, 400] Da = {n_350_400} | > 400 Da = {n_gt_400}")

    res: dict[str, Any] = {"schema_version": "w12_bench01_51b_350da/v1", "configs": {}}

    for mc in MODCOS_GRID:
        tag = f"no_e180_mc{int(round(mc * 100))}"
        condA_350_400 = {"n": 0, "triggered_wired": 0}
        condA_gt400 = {"n": 0, "triggered_wired": 0}
        condC_350_400 = {"n": 0, "triggered": 0, "exact_top1": 0, "exact_top2": 0, "stage1_ik14": 0}
        condC_gt400 = {"n": 0, "triggered": 0, "exact_top1": 0, "exact_top2": 0, "stage1_ik14": 0}

        opts = {
            "reach_novel_formula_rescue": True,
            "reach_novel_formula_min_mass": 350.0,
            "reach_novel_formula_min_modcos": mc,
            "reach_novel_formula_max_formulas": 2,
            "ppm": 15.0,
            "timstof_ppm_offset": 1.45,
        }

        for ds in NP_DATASETS:
            dd = ds_data[ds]
            mids = dd["mids"]
            if not mids:
                continue

            # Condition A: exact wired DRS._apply_novel_formula_rescue with real best_known_llr
            top_f_A = {m: [dd["rows"][m]["true_fk"]] for m in mids}
            mol_fk_A: dict[tuple[str, int], tuple[float, int]] = {}
            best_llr_A = {m: dd["rows"][m]["best_known_llr"] for m in mids}
            DRS._apply_novel_formula_rescue(
                mids, top_f_A, mol_fk_A, best_llr_A, dd["spectra_path"], dd["flat_spec"], ref, pidx, idx,
                opts=opts, hidden=dd["hidden"], excluded_parent_keys_by_mol=None,
            )

            # Condition C: Leave-Formula-Out (mask all true_fks from idx.keys AND pass empty top_f_C / -inf best_known_llr)
            masked_fks = {dd["rows"][m]["true_fk"] for m in mids}
            class _MaskedIdx:
                keys = np.array([k for k in idx.keys if (int(k) & 0xFFFFFFFFFFFFFFFF) not in masked_fks], dtype=idx.keys.dtype)
            top_f_C: dict[str, list[int]] = {m: [] for m in mids}
            mol_fk_C: dict[tuple[str, int], tuple[float, int]] = {}
            DRS._apply_novel_formula_rescue(
                mids, top_f_C, mol_fk_C, {}, dd["spectra_path"], dd["flat_spec"], ref, pidx, _MaskedIdx(),
                opts=opts, hidden=dd["hidden"], excluded_parent_keys_by_mol=dd["excl_keys"],
            )

            p1_C, _ = VNG.find_grounded_parents(
                mids, top_f_C, dd["flat_spec"], ref, pidx,
                hidden=dd["hidden"], excluded_parent_keys_by_mol=dd["excl_keys"],
                max_parents_per_mol=12, min_modcos=mc, min_matched_peaks=2,
            )
            v1_C, _ = VNG.generate_grounded_virtual_candidates(
                p1_C, idx, deleted_keys_by_mol=dd["del_map"], max_virtual_per_mol=64, processes=PROCESSES,
            )

            for m in mids:
                r = dd["rows"][m]
                in_band = r["mass"] <= 400.0
                bA = condA_350_400 if in_band else condA_gt400
                bA["n"] += 1
                if len(top_f_A[m]) > 1:
                    bA["triggered_wired"] += 1

                bC = condC_350_400 if in_band else condC_gt400
                bC["n"] += 1
                fks_c = [int(x) & 0xFFFFFFFFFFFFFFFF for x in top_f_C[m]]
                if fks_c:
                    bC["triggered"] += 1
                if fks_c and fks_c[0] == r["true_fk"]:
                    bC["exact_top1"] += 1
                if r["true_fk"] in fks_c[:2]:
                    bC["exact_top2"] += 1
                if {str(c["key"]) for c in v1_C.get(m, [])} & truth[m]:
                    bC["stage1_ik14"] += 1

        res["configs"][tag] = {
            "min_modcos": mc,
            "condA_350_400": condA_350_400,
            "condA_gt400": condA_gt400,
            "condC_350_400": condC_350_400,
            "condC_gt400": condC_gt400,
        }
        _log(
            f"[{tag}] (350,400] Da (N={condC_350_400['n']}): CondA wired_trig={condA_350_400['triggered_wired']}/{condA_350_400['n']} | "
            f"CondC top1={condC_350_400['exact_top1']} ({100*condC_350_400['exact_top1']/max(1,condC_350_400['n']):.1f}%), "
            f"top2={condC_350_400['exact_top2']}, S1_IK14={condC_350_400['stage1_ik14']} ({100*condC_350_400['stage1_ik14']/max(1,condC_350_400['n']):.1f}%) | "
            f">400 Da CondA trig={condA_gt400['triggered_wired']}"
        )

    res["elapsed_seconds"] = round(time.time() - t0, 1)
    out_p = RES_DIR / "bench_01_51b_350da.json"
    DC._atomic_write_json(out_p, res)
    _log(f"Saved {out_p} in {res['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
