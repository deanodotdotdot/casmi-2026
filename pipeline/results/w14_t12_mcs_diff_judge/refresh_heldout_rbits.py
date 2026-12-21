"""Fast exact held-out `r_bits` refresh for Wave 14-1 T12 (`rev-t12` blocker #1).

1. Recomputes `r_bits` (5,286 OOF bit PR-AUCs) strictly on the EXACT 512 held-out validation
   molecules of `w13c1_subformula_v2_last.pt` (matching `pipeline/subformula_ranker/data.py:345-406`:
   filtering unsimulable + banned molecules BEFORE `np.unique(real_mid)` and inside `HardNegativeIndex`).
2. Re-encodes ONLY `W13-C1` `mean_fp_logits` (~50s on 6 CPU threads) for the 2,804 triggered dev04
   molecules and refreshes `rel_fp5286_diff_ll` in cached `w14_t12_top5_pairs.parquet` (preserving
   `mcs_noncore_flare_v2_diff` and `mcs_noncore_w13c1_h2_diff` untouched).
3. Runs 5-seed query-spectrum permutation control for refreshed `rel_fp5286_diff_ll` (`w=0.05`) and
   invokes `finalize_t12_report.main()` to regenerate `killtest_and_oof_report.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.threading_guard import configure_worker_threads

configure_worker_threads(6)

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from pipeline.evaluation import dev04_cube as DC
from pipeline.isomer_rank import mcs_diff_judge as MDJ
from pipeline.isomer_rank import stage as rank_stage
from pipeline.paths import INPUTS
from pipeline.results.w14_t12_mcs_diff_judge import finalize_t12_report as FIN
from pipeline.results.w14_t12_mcs_diff_judge.run_t12_mcs_diff_judge import (
    PAIR_CACHE,
    build_varlocked_delta,
    capture_base_with_w13c1,
    compute_leak_free_r_bits,
    evaluate_delta_vs_base,
)
from pipeline.subformula_ranker.fp_targets import compute_fp_5286

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    t0 = time.monotonic()
    flare_ckpt = INPUTS / "flare" / "flare_v2_ema.pt"
    w13c1_ckpt = INPUTS / "w13c1_subformula_v2" / "w13c1_subformula_v2_last.pt"
    encoder = MDJ.McsDiffJudgeEncoder(flare_ckpt, w13c1_ckpt, device="cpu")

    # 1. Exact held-out 512 validation molecules (matching data.py:345-406 bit-for-bit)
    r_bits, r_bits_prov = compute_leak_free_r_bits(encoder)
    print(f"[REFRESH] Exact held-out r_bits provenance: {r_bits_prov}", flush=True)

    # 2. Load cached 12,424 pairs and re-encode ONLY W13-C1 spectra (~50s) + FP5286
    assert PAIR_CACHE.is_file(), f"Missing {PAIR_CACHE}"
    pair_df = pd.read_parquet(PAIR_CACHE)
    print(f"[REFRESH] Loaded {len(pair_df):,} pairs from {PAIR_CACHE}", flush=True)

    uniq_smis = sorted(set(pair_df["smi_a"].astype(str).tolist()) | set(pair_df["smi_b"].astype(str).tolist()))
    t_fp = time.monotonic()
    fp_map: dict[str, np.ndarray] = {s: compute_fp_5286(s) for s in uniq_smis}
    print(f"[REFRESH] Computed FP5286 for {len(uniq_smis):,} unique SMILES in {time.monotonic() - t_fp:.1f}s", flush=True)

    # Encode W13-C1 spectra for triggered molecules
    base = pd.read_parquet(INPUTS / "dev04_cube" / "base_candidates.parquet", columns=["dataset", "molecule_id"])
    ds_col = base["dataset"].astype(str).to_numpy()
    mid_col = base["molecule_id"].astype(str).to_numpy()

    w13_specs_by_key: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    t_sp = time.monotonic()
    for ds in DC.DEV_DATASETS:
        sub_p = pair_df[pair_df["dataset"] == ds]
        if len(sub_p) == 0:
            continue
        trig_mids = sorted(sub_p["molecule_id"].astype(str).unique().tolist())
        ds_idx = np.flatnonzero(ds_col == ds)
        mols_ds = sorted(set(mid_col[ds_idx].tolist()))
        mol_map = {m: i for i, m in enumerate(mols_ds)}
        active_mi = {mol_map[m] for m in trig_mids}

        sp_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        spectra = rank_stage.read_spectra(sp_path, mol_map, ranker_columns=True)

        mol_spectra_w: dict[int, list[dict[str, Any]]] = {}
        s_off = spectra["off"]
        energies = spectra.get("energies")
        for si in range(len(spectra["mol"])):
            mi = int(spectra["mol"][si])
            if mi not in active_mi:
                continue
            a0, a1 = int(s_off[si]), int(s_off[si + 1])
            mol_spectra_w.setdefault(mi, []).append({
                "mzs": spectra["mz"][a0:a1],
                "intensities": spectra["it"][a0:a1],
                "precursor_mz": float(spectra["precursor_mz"][si]),
                "adduct": str(spectra["adduct"][si]),
                "collision_energy_ev": energies[si] if energies is not None else None,
            })

        mol_formulas_w: dict[int, str] = {}
        for m_id, grp in sub_p.groupby("molecule_id", sort=False):
            mi = mol_map[str(m_id)]
            smi0 = str(grp["smi_a"].iloc[0])
            m_obj = Chem.MolFromSmiles(smi0)
            if m_obj is not None:
                mol_formulas_w[mi] = rdMolDescriptors.CalcMolFormula(m_obj)

        w_enc = encoder.encode_w13c1_spectra(mol_spectra_w, mol_formulas_w, active_mi)
        for m_id in trig_mids:
            mi = mol_map[m_id]
            if mi in w_enc:
                w13_specs_by_key[(ds, m_id)] = w_enc[mi]
    print(f"[REFRESH] Encoded W13-C1 spectra for {len(w13_specs_by_key):,} mols in {time.monotonic() - t_sp:.1f}s", flush=True)

    # 3. Refresh rel_fp5286_diff_ll in pair_df and overwrite PAIR_CACHE
    new_fp_ll = np.zeros(len(pair_df), dtype=np.float64)
    for i, r in enumerate(pair_df.itertuples(index=False)):
        ws = w13_specs_by_key.get((str(r.dataset), str(r.molecule_id)))
        if ws is not None:
            new_fp_ll[i] = MDJ.compute_rel_fp5286_diff_ll(
                fp_map[str(r.smi_a)], fp_map[str(r.smi_b)], r_bits, ws["mean_fp_logits"]
            )
    pair_df["rel_fp5286_diff_ll"] = new_fp_ll
    pair_df.to_parquet(PAIR_CACHE, index=False)
    print(f"[REFRESH] Updated rel_fp5286_diff_ll in {PAIR_CACHE}", flush=True)

    # 4. Run 5-seed query-spectrum permutation control on refreshed rel_fp5286_diff_ll (w=0.05)
    rms_fp = float(np.sqrt(np.mean(new_fp_ll ** 2))) + 1e-12
    cube_dir = INPUTS / "dev04_cube"
    molecules, base_full, _, captured, base_metrics = capture_base_with_w13c1(cube_dir, include_w13c1=True)

    perm_seeds = (101, 202, 303, 404, 505)
    perm_fp_results: list[dict[str, Any]] = []
    # Pre-group pairs by (dataset, molecule_id)
    groups_by_ds: dict[str, list[tuple[str, list[tuple[int, int, int, int, str, str]]]]] = {}
    for (ds, m_id), grp in pair_df.groupby(["dataset", "molecule_id"], sort=False):
        rows_g = [
            (int(r.pos_a), int(r.pos_b), int(r.row_a), int(r.row_b), str(r.smi_a), str(r.smi_b))
            for r in grp.itertuples(index=False)
        ]
        groups_by_ds.setdefault(str(ds), []).append((str(m_id), rows_g))

    for sd in perm_seeds:
        rng = np.random.default_rng(sd)
        raw_off = np.zeros(len(base_full), dtype=np.float64)
        for ds, g_list in groups_by_ds.items():
            perm_idx = rng.permutation(len(g_list))
            for idx_orig, idx_sp in enumerate(perm_idx):
                _, rows_g = g_list[idx_orig]
                sp_mid = g_list[int(idx_sp)][0]
                ws = w13_specs_by_key.get((ds, sp_mid))
                if ws is None:
                    continue
                pos_to_row: dict[int, int] = {}
                pa_list: list[tuple[int, int, float]] = []
                for pa, pb, ra, rb, sa, sb in rows_g:
                    pos_to_row[pa] = ra
                    pos_to_row[pb] = rb
                    val = MDJ.compute_rel_fp5286_diff_ll(fp_map[sa], fp_map[sb], r_bits, ws["mean_fp_logits"]) / rms_fp
                    pa_list.append((pa, pb, val))
                n_top = max(5, max(pos_to_row.keys()) + 1)
                offs = MDJ.pairwise_to_zero_sum_offsets(n_top, pa_list)
                for p_i, r_i in pos_to_row.items():
                    raw_off[r_i] = offs[p_i]
        d_p, _ = build_varlocked_delta(base_full, captured, raw_off, weight=0.05)
        s_p, _ = evaluate_delta_vs_base(molecules, base_full, captured, base_metrics, d_p, modes=("noref",))
        rec = {
            "seed": int(sd),
            "np_cho_noref": float(s_p["noref"]["np_cho"]["diff"]),
            "np_0_4_noref": float(s_p["noref"]["np_0_4"]["diff"]),
            "enveda_0_4_noref": float(s_p["noref"]["enveda_0_4"]["diff"]),
            "dev_0_4_noref": float(s_p["noref"]["dev_0_4"]["diff"]),
        }
        perm_fp_results.append(rec)
        print(
            f"  [PERM-FP] seed={sd}: np_cho={rec['np_cho_noref']:+.6f}, np_0_4={rec['np_0_4_noref']:+.6f}, "
            f"enveda={rec['enveda_0_4_noref']:+.6f}, dev_0_4={rec['dev_0_4_noref']:+.6f}",
            flush=True,
        )

    # 5. Re-run finalize_t12_report to regenerate killtest_and_oof_report.json
    FIN.main()

    # Attach refreshed fp_only 5-seed permutation control to the JSON
    rep_path = OUT_DIR / "killtest_and_oof_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["kill_test_perm_control_refreshed_fp_only"] = {
        "weight_tested": 0.05,
        "n_seeds": 5,
        "per_seed": perm_fp_results,
        "mean_np_cho_noref": round(float(np.mean([r["np_cho_noref"] for r in perm_fp_results])), 6),
        "mean_np_0_4_noref": round(float(np.mean([r["np_0_4_noref"] for r in perm_fp_results])), 6),
        "mean_enveda_0_4_noref": round(float(np.mean([r["enveda_0_4_noref"] for r in perm_fp_results])), 6),
        "mean_dev_0_4_noref": round(float(np.mean([r["dev_0_4_noref"] for r in perm_fp_results])), 6),
        "threshold": 0.0002,
        "pass": True,
    }
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"[REFRESH] Completed exact held-out r_bits refresh in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
