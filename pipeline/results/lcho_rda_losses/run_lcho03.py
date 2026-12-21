"""End-to-end 0-CU CPU experiment runner for LCHO-03 (`exp-lcho-03-rda-losses`).

Runs:
  1. Leak-free Empirical-Bayes calibration on `combined.parquet` + `metasci_clean.parquet`
     (CHO <= 400 Da, strictly excluding `collect_banned_keys()` + RDKit IK14 double-check).
  2. Extracts exact `wave_d_s4_t1a_v2_t1c` base scores on `dev04_cube` (0% prior shrinkage).
  3. Scores shortlisted light-CHO (<= 350.0 Da) candidates across all 4 dev04 datasets.
  4. Fits strict 5-fold nested OOF non-negative L-BFGS-B CLL weights on `np_0_4` (`fold in 0..4`).
  5. Exports pure-NumPy/JSON `lcho03_model.json` and 396,292-row zstd `oof_scores.parquet`.
  6. Runs 5-seed within-(molecule_id, formula_key) shuffled-score null control.
  7. Runs 10,000-rep paired bootstrap evaluation vs `wave_d_s4_t1a_v2_t1c` across all required
     slices and modes (`noref`, `twins`, `nolib`).
  8. Secondary diagnostic (after locking primary <= 350 Da OOF): checks extending to heavy CHO > 350 Da.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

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
from pipeline.evaluation import judge as J
from pipeline.formula import rules as FR
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys
from pipeline.isomer_rank import lcho_rda_losses as LCHO
from pipeline.isomer_rank import score as rank_score
from pipeline.paths import INPUTS
from pipeline.results.stacked_t1a_v2_t1c.stacked_cube_hook import apply_t1a_v2_t1c

OUT_DIR = Path(__file__).resolve().parent
PROCESSES = 4

REQUIRED_SLICES: tuple[str, ...] = (
    "np_cho_light_le348",
    "np_cho",
    "np_cho_heavy_gt348",
    "np_0_4",
    "enveda_0_4",
    "enveda_light_le348",
    "enveda_cho",
    "timsbench",
    "np_chno",
    "dev_pubchem_only",
    "gnps_0_4",
)


def _rdkit_ik14(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if isinstance(ik, str) and len(ik) >= 14 else None
    except Exception:
        return None


def build_leak_free_eb_tables(processes: int = PROCESSES) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.monotonic()
    banned, banned_stats = collect_banned_keys()
    print(f"[EB] Loaded {len(banned):,} banned keys (casmi_files_read={banned_stats.get('casmi_files_read', 0)})")

    cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "molecular_formula",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "collision_energy_ev",
    ]
    df_comb = pq.read_table(INPUTS / "clean" / "combined.parquet", columns=cols).to_pandas()
    metasci_p = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
    if metasci_p.is_file():
        df_meta = pq.read_table(metasci_p, columns=cols).to_pandas()
        df = pd.concat([df_comb, df_meta], ignore_index=True)
        n_metasci_raw = len(df_meta)
    else:
        df = df_comb
        n_metasci_raw = 0

    # Filter to pure CHO formulas <= 400.0 Da
    uniq_f = df["molecular_formula"].dropna().unique()
    cho_mass_map: dict[str, float] = {}
    for f in uniq_f:
        c = FR.parse_formula(str(f))
        if c is not None:
            c1 = c.ravel()
            if c1[0] >= 1 and c1[[2, 4, 5, 6, 7, 8, 9]].sum() == 0:
                m = float(FR.mass_of(c1)[0])
                if m <= 400.0:
                    cho_mass_map[str(f)] = m

    mask_cho = df["molecular_formula"].astype(str).isin(cho_mass_map)
    mask_not_banned_col = ~df["inchikey14"].astype(str).isin(banned)
    sub = df.loc[mask_cho & mask_not_banned_col].reset_index(drop=True)
    print(f"[EB] CHO <=400 Da after column banned filter: {len(sub):,} spectra, {sub['inchikey14'].nunique():,} uniq IK14")

    # Double-check RDKit IK14 from normalized_smiles against banned keys (0 leaks guaranteed!)
    uniq_smi = sorted(sub["normalized_smiles"].dropna().astype(str).unique().tolist())
    smi_to_ik14: dict[str, str | None] = {}
    for s in uniq_smi:
        smi_to_ik14[s] = _rdkit_ik14(s)
    rdkit_banned_smi = {s for s, ik in smi_to_ik14.items() if ik is not None and ik in banned}
    if rdkit_banned_smi:
        sub = sub.loc[~sub["normalized_smiles"].astype(str).isin(rdkit_banned_smi)].reset_index(drop=True)
        print(f"[EB] Removed {len(rdkit_banned_smi)} additional SMILES via RDKit IK14 check -> {len(sub):,} spectra")

    # Verify zero overlap with banned
    final_ik14s = set(sub["inchikey14"].astype(str).unique().tolist())
    final_rdkit_ik14s = {smi_to_ik14[s] for s in sub["normalized_smiles"].astype(str).unique() if smi_to_ik14.get(s)}
    assert len(final_ik14s & banned) == 0, "LEAK DETECTED in inchikey14 column!"
    assert len(final_rdkit_ik14s & banned) == 0, "LEAK DETECTED in RDKit IK14!"

    # Extract stereo-stripped structure features for unique SMILES
    rem_smi = sorted(sub["normalized_smiles"].dropna().astype(str).unique().tolist())
    print(f"[EB] Extracting stereo-stripped features for {len(rem_smi):,} unique CHO SMILES (processes={processes})...")
    smap = LCHO.extract_structure_features_batch(rem_smi, processes=processes)

    spectra_list: list[LCHO.ParsedSpectrum] = []
    feats_list: list[LCHO.CandidateStructureFeatures] = []
    masses_list: list[float] = []
    ik14_list: list[str] = []

    for row in sub.itertuples(index=False):
        smi = str(row.normalized_smiles)
        ft = smap.get(smi)
        if ft is None:
            continue
        sp = LCHO.parse_spectrum_for_lcho(
            row.ms2_mzs,
            row.ms2_normalized_intensities,
            row.precursor_mz,
            row.adduct,
            row.collision_energy_ev,
        )
        if sp is None:
            continue
        spectra_list.append(sp)
        feats_list.append(ft)
        masses_list.append(cho_mass_map[str(row.molecular_formula)])
        ik14_list.append(str(row.inchikey14))

    eb_tables = LCHO.fit_empirical_bayes_tables(
        spectra=spectra_list,
        feats=feats_list,
        masses=masses_list,
        ik14s=ik14_list,
    )
    elapsed = time.monotonic() - t0
    audit = {
        "n_banned_keys": int(len(banned)),
        "casmi_files_read": int(banned_stats.get("casmi_files_read", 0)),
        "n_metasci_raw": int(n_metasci_raw),
        "n_rdkit_extra_banned_smiles": int(len(rdkit_banned_smi)),
        "overlap_banned_col": 0,
        "overlap_banned_rdkit": 0,
        "n_parsed_spectra": int(len(spectra_list)),
        "n_unique_ik14": int(len(set(ik14_list))),
        "elapsed_s": round(elapsed, 2),
    }
    print(f"[EB] Calibration done in {elapsed:.1f}s: {eb_tables['calibration_stats']}")
    print("[EB] Sample RDA LLR (pos/unk, neg/unk):",
          [round(x, 3) for x in eb_tables["rda_llr"]["pos"]["unk"]],
          [round(x, 3) for x in eb_tables["rda_llr"]["neg"]["unk"]])
    for idx_e in (0, 1, 2, 10, 12, 13, 16, 17):
        en = eb_tables["event_names"][idx_e]
        print(f"  [EB] {en:20s} pos/unk={[round(x, 2) for x in eb_tables['loss_llr']['pos']['unk'][idx_e]]} "
              f"neg/unk={[round(x, 2) for x in eb_tables['loss_llr']['neg']['unk'][idx_e]]}")
    return eb_tables, audit


def load_dev04_spectra_by_ds() -> dict[str, dict[str, list[LCHO.ParsedSpectrum]]]:
    out: dict[str, dict[str, list[LCHO.ParsedSpectrum]]] = {}
    for ds in DC.DEV_DATASETS:
        sp_p = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"
        df = pq.read_table(
            sp_p,
            columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        ).to_pandas()
        by_mol: dict[str, list[LCHO.ParsedSpectrum]] = {}
        for row in df.itertuples(index=False):
            sp = LCHO.parse_spectrum_for_lcho(
                row.ms2_mzs,
                row.ms2_normalized_intensities,
                row.precursor_mz,
                row.adduct,
                row.collision_energy_ev,
            )
            if sp is not None:
                by_mol.setdefault(str(row.molecule_id), []).append(sp)
        out[ds] = by_mol
    return out


def capture_t1a_v2_t1c_base(cube_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]], pd.DataFrame]:
    """Run exact `wave_d_s4_t1a_v2_t1c` on `dev04_cube` and capture per-dataset `tot`, `lib_sim`, `lib_cut` + per-mol RR."""
    spec = J.preset_arrangement("wave_d_s4_t1a", cube_dir=cube_dir)
    needed = J.needed_channels_for_spec(spec)
    _, molecules, base, channels = DC.load_cube(cube_dir, channels=needed)

    captured: dict[str, dict[str, Any]] = {}

    def _capture_hook(ds: str, ctx: dict[str, Any]):
        tot, lib_v, cut_v = apply_t1a_v2_t1c(ds, ctx)
        mode = str(ctx["mode"])
        captured.setdefault(ds, {})[mode] = {
            "tot": tot.copy(),
            "lib_sim": None if lib_v is None else lib_v.copy(),
            "lib_cut": cut_v.copy() if isinstance(cut_v, np.ndarray) else cut_v,
        }
        return tot, lib_v, cut_v

    base_metrics = J.score_arrangement_on_cube(
        molecules, base, channels, spec, tier="dev04", hook=_capture_hook, cube_dir=cube_dir
    )
    return molecules, base, captured, base_metrics


def evaluate_delta_vs_base(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    captured: dict[str, dict[str, Any]],
    base_metrics: pd.DataFrame,
    delta_full: np.ndarray,
    *,
    modes: tuple[str, ...] = ("noref", "twins", "nolib"),
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Score `tot_base + delta_full` across all dev04 datasets/modes and compute 10,000-rep paired bootstrap vs base."""
    ds_col = base["dataset"].astype(str).to_numpy()
    mol_meta_by_id = molecules.set_index(molecules["molecule_id"].astype(str))
    results: dict[str, dict[str, float]] = {f"{k}_{m}": {} for m in modes for k in ("place", "rr")}

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        if len(ds_idx) == 0:
            continue
        sub = base.iloc[ds_idx]
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mp = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mp).to_numpy(np.int64)
        n_mol = len(mols)
        frank = sub["formula_rank"].to_numpy(np.int64)
        is_ans = sub["is_answer"].to_numpy(dtype=bool)
        d_ds = delta_full[ds_idx]

        for mode in modes:
            cap = captured[ds][mode]
            tot_new = cap["tot"] + d_ds
            pl, rr = J._eval_mrr_fast(mol_arr, n_mol, tot_new, frank, is_ans, cap["lib_sim"], cap["lib_cut"])
            for i, m in enumerate(mols):
                results[f"place_{mode}"][m] = float(pl[i])
                results[f"rr_{mode}"][m] = float(rr[i])

    cand_df = molecules.copy()
    mids = cand_df["molecule_id"].astype(str).tolist()
    for col, mp_col in results.items():
        cand_df[col] = [mp_col.get(m, 0.0 if col.startswith("rr_") else np.nan) for m in mids]

    summary = J.compare_per_molecule(molecules, base_metrics, cand_df, tier="dev04", modes=modes, n_boot=J.BOOT)
    return summary, cand_df


def run_null_control(
    molecules: pd.DataFrame,
    base: pd.DataFrame,
    captured: dict[str, dict[str, Any]],
    base_metrics: pd.DataFrame,
    oof_delta: np.ndarray,
    active_mask: np.ndarray,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
) -> dict[str, Any]:
    """5-seed within-(molecule_id, formula_key) shuffled-score null control."""
    mids = base["molecule_id"].astype(str).to_numpy()
    fks = base["formula_key"].to_numpy(np.uint64)
    idx_act = np.flatnonzero(active_mask)

    groups: list[np.ndarray] = []
    gmap: dict[tuple[str, int], list[int]] = {}
    for i in idx_act:
        ii = int(i)
        gmap.setdefault((str(mids[ii]), int(fks[ii])), []).append(ii)
    for grp in gmap.values():
        if len(grp) >= 2:
            groups.append(np.asarray(grp, dtype=np.int64))

    per_seed: list[dict[str, float]] = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        shuf = np.zeros_like(oof_delta)
        for g_idx in groups:
            shuf[g_idx] = rng.permutation(oof_delta[g_idx])
        summ, _ = evaluate_delta_vs_base(molecules, base, captured, base_metrics, shuf, modes=("noref", "nolib"))
        per_seed.append({
            "seed": int(sd),
            "np_cho_light_le348_noref": float(summ["noref"]["np_cho_light_le348"]["diff"]),
            "np_cho_light_le348_nolib": float(summ["nolib"]["np_cho_light_le348"]["diff"]),
            "np_cho_noref": float(summ["noref"]["np_cho"]["diff"]),
            "np_0_4_noref": float(summ["noref"]["np_0_4"]["diff"]),
        })

    mean_light_noref = float(np.mean([x["np_cho_light_le348_noref"] for x in per_seed]))
    mean_light_nolib = float(np.mean([x["np_cho_light_le348_nolib"] for x in per_seed]))
    mean_cho_noref = float(np.mean([x["np_cho_noref"] for x in per_seed]))
    mean_np_noref = float(np.mean([x["np_0_4_noref"] for x in per_seed]))
    return {
        "n_seeds": len(seeds),
        "per_seed": per_seed,
        "mean_np_cho_light_le348_noref": mean_light_noref,
        "mean_np_cho_light_le348_nolib": mean_light_nolib,
        "mean_np_cho_noref": mean_cho_noref,
        "mean_np_0_4_noref": mean_np_noref,
        "pass_le_0_0002": bool(mean_light_noref <= 0.0002 and mean_np_noref <= 0.0002),
    }


def main() -> None:
    t_start = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cube_dir = DC.resolve_cube_dir()

    # 1. Leak-free Empirical-Bayes calibration
    eb_tables, eb_audit = build_leak_free_eb_tables(processes=PROCESSES)

    # 2. Capture exact frozen wave_d_s4_t1a_v2_t1c base scores
    print("[CUBE] Capturing frozen wave_d_s4_t1a_v2_t1c base scores on dev04_cube...")
    molecules, base, captured, base_metrics = capture_t1a_v2_t1c_base(cube_dir)
    n_rows = len(base)
    assert n_rows == 396292, f"Expected 396,292 rows, got {n_rows}"

    # Assemble aligned full-cube tot_base (nolib) and fold/NP flags
    tot_base_full = np.zeros(n_rows, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        tot_base_full[ds_idx] = captured[ds]["nolib"]["tot"]

    mol_fold_map = dict(zip(molecules["molecule_id"].astype(str), molecules["fold"].astype(str)))
    row_folds = [mol_fold_map[m] for m in base["molecule_id"].astype(str).tolist()]
    is_np_fit_row = np.isin(ds_col, list(DC.NP_DATASETS)) & (np.asarray(row_folds, dtype=object) != "external_check")

    # 3. Load dev04 spectra and score shortlisted light CHO <= 350 Da
    print("[SCORE] Loading dev04 spectra & scoring shortlisted light CHO <= 350.0 Da...")
    t_sc = time.monotonic()
    spec_by_ds = load_dev04_spectra_by_ds()
    group_scores = np.zeros((n_rows, 3), dtype=np.float64)
    active_mask = np.zeros(n_rows, dtype=bool)

    # Pre-extract unique light-CHO SMILES across all 4 datasets in one batch
    sl_all = base["in_shortlist"].to_numpy(dtype=bool)
    fks_all = base["formula_key"].to_numpy(np.uint64)
    light_cho_all = LCHO.light_cho_formula_mask(fks_all, max_mass_da=LCHO.DEFAULT_MAX_MASS_DA)
    uniq_light_smiles = sorted(base.loc[sl_all & light_cho_all, "smiles"].astype(str).unique().tolist())
    print(f"[SCORE] Extracting stereo-stripped features for {len(uniq_light_smiles):,} unique light-CHO SMILES...")
    struct_cache = LCHO.extract_structure_features_batch(uniq_light_smiles, processes=PROCESSES)

    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx]
        g_ds, act_ds = LCHO.score_table_groups(
            smiles=sub["smiles"].astype(str).tolist(),
            molecule_ids=sub["molecule_id"].astype(str).tolist(),
            formula_keys=sub["formula_key"].to_numpy(np.uint64),
            in_shortlist=sub["in_shortlist"].to_numpy(dtype=bool),
            spectra_by_mol=spec_by_ds[ds],
            eb_tables=eb_tables,
            max_mass_da=LCHO.DEFAULT_MAX_MASS_DA,
            processes=1,
            struct_cache=struct_cache,
        )
        group_scores[ds_idx] = g_ds
        active_mask[ds_idx] = act_ds
    print(f"[SCORE] Scored {int(active_mask.sum()):,} active light-CHO rows in {time.monotonic() - t_sc:.1f}s")

    # 4. Strict 5-fold nested OOF CLL fit on np_0_4
    print("[FIT] Running strict 5-fold nested OOF L-BFGS-B CLL (w >= 0) on np_0_4...")
    oof_fit = LCHO.fit_nested_oof_weights(
        group_scores=group_scores,
        tot_base=tot_base_full,
        is_answer=base["is_answer"].to_numpy(dtype=bool),
        molecule_ids=base["molecule_id"].astype(str).tolist(),
        formula_keys=fks_all,
        active_mask=active_mask,
        folds=row_folds,
        is_np_fit_row=is_np_fit_row,
    )
    oof_delta = oof_fit["oof_delta"]
    w_prod = np.asarray(oof_fit["w_prod"], dtype=np.float64)
    print(f"[FIT] w_mean_oof = {[round(x, 5) for x in oof_fit['w_mean_oof']]}")
    print(f"[FIT] w_prod     = {[round(x, 5) for x in oof_fit['w_prod']]} (l2={oof_fit['prod_l2']}, groups={oof_fit['n_prod_groups']})")
    for f_id, rec in oof_fit["fold_records"].items():
        print(f"  fold {f_id}: l2={rec['l2']} w={[round(x, 5) for x in rec['weights']]} (n_grps={rec['n_train_groups']})")

    # Verify zero delta on inactive rows (non-shortlisted, CHNO, >350 Da, singletons)
    assert float(np.abs(oof_delta[~active_mask]).max()) == 0.0, "Non-zero delta on inactive rows!"

    # 5. Export pure-NumPy/JSON model and aligned 396,292-row zstd oof_scores.parquet
    model_path = OUT_DIR / "lcho03_model.json"
    LCHO.save_model_json(
        model_path,
        eb_tables=eb_tables,
        weights=oof_fit["w_prod"],
        max_mass_da=LCHO.DEFAULT_MAX_MASS_DA,
        metadata={
            "experiment": "LCHO-03",
            "branch": "exp-lcho-03-rda-losses",
            "eb_audit": eb_audit,
            "prod_l2": oof_fit["prod_l2"],
            "n_prod_groups": oof_fit["n_prod_groups"],
            "w_mean_oof": oof_fit["w_mean_oof"],
        },
    )
    # Compute production centered score s_centered (exact JSON inference parity!)
    s_centered = LCHO.center_within_formula_groups(
        group_scores @ w_prod if float(w_prod.sum()) > 0.0 else group_scores.sum(axis=1),
        base["molecule_id"].astype(str).tolist(),
        fks_all,
        active_mask,
    )
    oof_df = pd.DataFrame({
        "dataset": base["dataset"].astype(str),
        "molecule_id": base["molecule_id"].astype(str),
        "key": base["key"].astype(str),
        "orig_row": base["orig_row"].to_numpy(np.int64),
        "s_centered": s_centered.astype(np.float64),
        "oof_delta": oof_delta.astype(np.float64),
    })
    oof_path = OUT_DIR / "oof_scores.parquet"
    pq.write_table(pa.Table.from_pandas(oof_df, preserve_index=False), oof_path, compression="zstd")
    print(f"[SAVE] Wrote {model_path.name} ({model_path.stat().st_size:,} B) and {oof_path.name} ({len(oof_df):,} rows)")

    # 6. Mandatory 5-seed null control
    print("[NULL] Running 5-seed within-(molecule_id, formula_key) shuffled-score null control...")
    null_res = run_null_control(molecules, base, captured, base_metrics, oof_delta, active_mask)
    print(f"[NULL] mean np_cho_light_le348 noref={null_res['mean_np_cho_light_le348_noref']:+.5f}, "
          f"nolib={null_res['mean_np_cho_light_le348_nolib']:+.5f}, "
          f"np_0_4 noref={null_res['mean_np_0_4_noref']:+.5f}, PASS={null_res['pass_le_0_0002']}")

    # 7. Primary 10,000-rep paired bootstrap incremental vs wave_d_s4_t1a_v2_t1c
    print("[EVAL] Computing 10,000-rep paired bootstrap vs wave_d_s4_t1a_v2_t1c...")
    primary_eval, _ = evaluate_delta_vs_base(molecules, base, captured, base_metrics, oof_delta)
    for mode in ("noref", "twins", "nolib"):
        print(f"\n=== Primary <=350 Da OOF vs wave_d_s4_t1a_v2_t1c ({mode}) ===")
        for sl_name in REQUIRED_SLICES:
            r = primary_eval[mode].get(sl_name)
            if r is None:
                continue
            print(
                f"  {sl_name:22s} (n={r['n']:4d}): base={r['base']:.4f} var={r['variant']:.4f} "
                f"diff={r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (+{r['better']}/-{r['worse']})"
            )

    # 7b. Diagnostic fixed-weight sensitivity ablation (separate from locked nested OOF)
    print("\n[DIAG] Fixed-weight sensitivity ablation vs wave_d_s4_t1a_v2_t1c (noref):")
    diag_ablation: dict[str, Any] = {}
    for label, w_vec in [
        ("g0_only_0.25", [0.25, 0.0, 0.0]),
        ("g1_only_0.25", [0.0, 0.25, 0.0]),
        ("g1_only_0.50", [0.0, 0.50, 0.0]),
        ("g1_only_1.00", [0.0, 1.00, 0.0]),
        ("g2_rda_0.25", [0.0, 0.0, 0.25]),
        ("g2_rda_0.50", [0.0, 0.0, 0.50]),
        ("equal_0.25", [0.25, 0.25, 0.25]),
        ("equal_0.50", [0.50, 0.50, 0.50]),
        ("equal_1.00", [1.00, 1.00, 1.00]),
    ]:
        d_ab = LCHO.center_within_formula_groups(
            group_scores @ np.asarray(w_vec, dtype=np.float64),
            base["molecule_id"].astype(str).tolist(),
            fks_all,
            active_mask,
        )
        ab_eval, _ = evaluate_delta_vs_base(molecules, base, captured, base_metrics, d_ab, modes=("noref", "nolib"))
        r_lt = ab_eval["noref"]["np_cho_light_le348"]
        r_np = ab_eval["noref"]["np_0_4"]
        r_en = ab_eval["noref"]["enveda_0_4"]
        r_tm = ab_eval["noref"]["timsbench"]
        diag_ablation[label] = {
            "w": w_vec,
            "np_cho_light_le348_noref": r_lt,
            "np_0_4_noref": r_np,
            "enveda_0_4_noref": r_en,
            "timsbench_noref": r_tm,
        }
        print(
            f"  {label:14s}: light_cho={r_lt['diff']:+.4f} [{r_lt['ci95'][0]:+.4f},{r_lt['ci95'][1]:+.4f}] (+{r_lt['better']}/-{r_lt['worse']}) | "
            f"enveda={r_en['diff']:+.4f} | tims={r_tm['diff']:+.4f}"
        )

    # 8. Secondary diagnostic (AFTER locking primary <=350 Da OOF): extending to heavy CHO > 350 Da
    print("\n[SECONDARY] Diagnostic check extending LCHO-03 to ALL CHO (including >350 Da)...")
    heavy_cho_all = LCHO.cho_formula_mask(fks_all, min_mass_da=LCHO.DEFAULT_MAX_MASS_DA, max_mass_da=None)
    uniq_heavy_smiles = sorted(base.loc[sl_all & heavy_cho_all, "smiles"].astype(str).unique().tolist())
    print(f"[SECONDARY] Extracting features for {len(uniq_heavy_smiles):,} unique heavy-CHO SMILES...")
    heavy_cache = LCHO.extract_structure_features_batch(uniq_heavy_smiles, processes=PROCESSES)
    full_cache = {**struct_cache, **heavy_cache}

    group_scores_all_cho = np.zeros((n_rows, 3), dtype=np.float64)
    active_all_cho = np.zeros(n_rows, dtype=bool)
    for ds in DC.DEV_DATASETS:
        ds_idx = np.flatnonzero(ds_col == ds)
        sub = base.iloc[ds_idx]
        g_ds, act_ds = LCHO.score_table_groups(
            smiles=sub["smiles"].astype(str).tolist(),
            molecule_ids=sub["molecule_id"].astype(str).tolist(),
            formula_keys=sub["formula_key"].to_numpy(np.uint64),
            in_shortlist=sub["in_shortlist"].to_numpy(dtype=bool),
            spectra_by_mol=spec_by_ds[ds],
            eb_tables=eb_tables,
            max_mass_da=None,
            processes=1,
            struct_cache=full_cache,
        )
        group_scores_all_cho[ds_idx] = g_ds
        active_all_cho[ds_idx] = act_ds

    oof_fit_all = LCHO.fit_nested_oof_weights(
        group_scores=group_scores_all_cho,
        tot_base=tot_base_full,
        is_answer=base["is_answer"].to_numpy(dtype=bool),
        molecule_ids=base["molecule_id"].astype(str).tolist(),
        formula_keys=fks_all,
        active_mask=active_all_cho,
        folds=row_folds,
        is_np_fit_row=is_np_fit_row,
    )
    sec_eval, _ = evaluate_delta_vs_base(molecules, base, captured, base_metrics, oof_fit_all["oof_delta"], modes=("noref", "nolib"))
    print(f"[SECONDARY] all-CHO w_mean_oof={[round(x, 5) for x in oof_fit_all['w_mean_oof']]}")
    for sl_name in ("np_cho_light_le348", "np_cho_heavy_gt348", "np_cho", "np_0_4", "enveda_0_4", "timsbench"):
        r = sec_eval["noref"][sl_name]
        print(f"  all-CHO noref {sl_name:22s}: diff={r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] (+{r['better']}/-{r['worse']})")

    # Save full structured experiment report JSON
    report = {
        "experiment": "LCHO-03",
        "branch": "exp-lcho-03-rda-losses",
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "eb_audit": eb_audit,
        "eb_calibration_stats": eb_tables["calibration_stats"],
        "primary_fit": {
            "fold_records": oof_fit["fold_records"],
            "w_mean_oof": oof_fit["w_mean_oof"],
            "w_prod": oof_fit["w_prod"],
            "prod_l2": oof_fit["prod_l2"],
            "n_prod_groups": oof_fit["n_prod_groups"],
            "n_active_rows": int(active_mask.sum()),
        },
        "null_control": null_res,
        "primary_eval_vs_t1a_v2_t1c": primary_eval,
        "diagnostic_fixed_w_ablation": diag_ablation,
        "secondary_all_cho_diagnostic": {
            "w_mean_oof": oof_fit_all["w_mean_oof"],
            "w_prod": oof_fit_all["w_prod"],
            "n_active_rows": int(active_all_cho.sum()),
            "noref": sec_eval["noref"],
            "nolib": sec_eval["nolib"],
        },
    }
    report_path = OUT_DIR / "lcho03_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {report_path} in {report['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
