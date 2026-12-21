"""Build zero-leakage GLACIER v2 positive and negative training tables with RDKit chemical-class & MW metadata.

Positive table (`build/glacier_v2/pos_table/`):
  - All 4 positive protonated H-family adducts: `[M+H]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`
  - Strict `simulable_smiles` enforcement (neutral, <=100 heavy atoms, >=3 heavy atoms, degree < 8, kekulizable)
  - Whole-formula holdouts aligned to the locked positive Gate (`group_a`, `group_a_cho`) + 2% whole-formula `val`
  - RDKit zero-leakage structural tags (`exact_mw`, `is_high_mw`, `is_steroid_terpene`, `is_lipid`, `is_flavonoid`, `is_glycoside`)

Negative table (`build/glacier_v2/neg_table/`):
  - All 4 negative N-family adducts: `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`
  - Strips the `pluskal_ms2` `[M+Cl]-` background contaminant peak at `m/z 173.54 (±0.02 Da)` BY DEFAULT
  - Strict `simulable_smiles` enforcement
  - Whole-formula holdouts aligned to the locked negative Gate (`neg_group_a`, `neg_group_a_cho`) + 2% whole-formula `val`
  - RDKit zero-leakage structural tags

Usage:
  .venv/bin/python -I pipeline/results/glacier_v2/scripts/build_v2_tables.py --polarity both --processes 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "glacier_neg" / "scripts"))

import build_table as POS_BT  # noqa: E402
import common as POS_C  # noqa: E402
import neg_common as NEG_C  # noqa: E402
import v2_common as V2  # noqa: E402
from pipeline.paths import lock  # noqa: E402

SEED_POS_VAL = 20261124
SEED_POS_FOLDS = 20261125
SEED_NEG_VAL = 20261132
SEED_NEG_FOLDS = 20261133
VAL_FRACTION = 0.02


def _mol_meta_chunk_v2(smiles_chunk: list[str]) -> list[tuple]:
    """Worker: strict `simulable_smiles` + RDKit InChIKey14 + chemical-class + exact MW."""
    from rdkit import Chem, RDLogger

    from pipeline.glacier._chem import form_from_smi
    from pipeline.glacier.timstof import simulable_smiles

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_chunk:
        gs = simulable_smiles(s, adduct="[M+H]+")
        if gs is None:
            out.append((s, None, 0, None, None, 0.0, False, False, False, False, False, False, 0))
            continue
        mol = Chem.MolFromSmiles(gs)
        if mol is None or mol.GetNumAtoms() == 0:
            out.append((s, None, 0, None, None, 0.0, False, False, False, False, False, False, 0))
            continue
        charge = int(Chem.GetFormalCharge(mol))
        if charge != 0:
            out.append((s, None, 0, None, None, 0.0, False, False, False, False, False, False, charge))
            continue
        form = form_from_smi(gs)
        rdkit_ik14 = Chem.MolToInchiKey(mol)[:14]
        cls = V2.classify_structure(gs)
        out.append((
            s,
            gs,
            int(cls["heavy_atoms"]),
            form,
            rdkit_ik14,
            float(cls["exact_mw"]),
            bool(cls["is_high_mw"]),
            bool(cls["cho_only"]),
            bool(cls["is_glycoside"]),
            bool(cls["is_steroid_terpene"]),
            bool(cls["is_lipid"]),
            bool(cls["is_flavonoid"]),
            charge,
        ))
    return out


def compute_mol_metadata_v2(unique_smiles: list[str], processes: int) -> dict[str, tuple]:
    chunk = max(1, (len(unique_smiles) + processes * 8 - 1) // (processes * 8))
    chunks = [unique_smiles[i : i + chunk] for i in range(0, len(unique_smiles), chunk)]
    out: dict[str, tuple] = {}
    if processes <= 1 or len(chunks) == 1:
        for ch in chunks:
            for row in _mol_meta_chunk_v2(ch):
                out[row[0]] = row[1:]
    else:
        with get_context("spawn").Pool(processes) as pool:
            for res in pool.imap(_mol_meta_chunk_v2, chunks, chunksize=1):
                for row in res:
                    out[row[0]] = row[1:]
    return out


def build_polarity_table(
    polarity: str,
    out_dir: Path,
    processes: int = 24,
    filter_pluskal_contaminant: bool = True,
) -> dict:
    if polarity not in ("positive", "negative"):
        raise ValueError(f"polarity must be 'positive' or 'negative', got {polarity!r}")
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    adduct_set = V2.POS_ADDUCT_SET if polarity == "positive" else V2.NEG_ADDUCT_SET
    adduct_tuple = V2.POS_ADDUCTS if polarity == "positive" else V2.NEG_ADDUCTS
    seed_val = SEED_POS_VAL if polarity == "positive" else SEED_NEG_VAL
    seed_folds = SEED_POS_FOLDS if polarity == "positive" else SEED_NEG_FOLDS

    with lock(out_dir):
        V2.log(f"[{polarity}] Step 1/6: Loading ALL mandatory exclusions & locked Gate holdout formulas...")
        excluded_blocks, holdout_formulas, excl_meta = V2.collect_all_v2_exclusions(polarity)
        V2.log(
            f"[{polarity}]   excluded 14-char blocks={len(excluded_blocks):,}, "
            f"locked holdout formulas={len(holdout_formulas):,}"
        )

        V2.log(f"[{polarity}] Step 2/6: Reading combined.parquet for adducts {adduct_tuple}...")
        cols = [
            "observation_key",
            "source_id",
            "ingest_lib",
            "molecule_key",
            "inchikey14",
            "normalized_smiles",
            "molecular_formula",
            "adduct",
            "instrument_class",
            "activation",
            "label_flags",
            "collision_energy_ev",
            "precursor_mz",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ]
        comb_sha = V2.sha256_file(V2.COMBINED)
        pf = pq.ParquetFile(V2.COMBINED)

        smap_tbl = (
            pq.read_table(V2.COMBINED, columns=["normalized_smiles", "molecule_key"])
            .to_pandas()
            .drop_duplicates("normalized_smiles")
        )
        comb_smap = dict(zip(smap_tbl["normalized_smiles"], smap_tbl["molecule_key"]))
        del smap_tbl
        msg_blocks, msg_meta = POS_BT.load_massspecgym_blocks(comb_smap, processes=processes)
        V2.log(f"[{polarity}]   MassSpecGym conservative 14-char blocks: {len(msg_blocks):,}")

        parts = []
        counts = {
            "combined_total_rows": int(pf.metadata.num_rows),
            "raw_adduct_rows": 0,
            "dropped_bad_label_flag": 0,
            "dropped_instrument_class": 0,
            "dropped_not_beam_cid_hcd": 0,
            "dropped_no_energy": 0,
            "dropped_multi_energy": 0,
            "kept_single_energy_clean_pre_mol": 0,
        }
        for rg in range(pf.metadata.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            df = df[df["adduct"].isin(adduct_set)].copy()
            counts["raw_adduct_rows"] += len(df)
            if df.empty:
                continue
            libs_lower = df["ingest_lib"].astype(str).str.lower()
            assert not libs_lower.str.contains("nist").any(), f"NIST source found: {df.loc[libs_lower.str.contains('nist'), 'ingest_lib'].unique()}"

            bad = df["label_flags"].map(POS_C.has_bad_flag).to_numpy()
            counts["dropped_bad_label_flag"] += int(bad.sum())
            df = df[~bad]

            ok_inst = df["instrument_class"].isin(V2.ALLOWED_INSTRUMENTS).to_numpy()
            counts["dropped_instrument_class"] += int((~ok_inst).sum())
            df = df[ok_inst]

            ok_act = df["activation"].isin(("CID", "HCD")).to_numpy()
            counts["dropped_not_beam_cid_hcd"] += int((~ok_act).sum())
            df = df[ok_act]

            parsed_e = [POS_C.parse_valid_energies(e) for e in df["collision_energy_ev"].tolist()]
            elens = np.array([len(e) for e in parsed_e], dtype=np.int32)
            counts["dropped_no_energy"] += int((elens == 0).sum())
            counts["dropped_multi_energy"] += int((elens >= 2).sum())
            single = elens == 1
            df = df[single].copy()
            df["energy"] = [parsed_e[i][0] for i in np.flatnonzero(single)]
            counts["kept_single_energy_clean_pre_mol"] += len(df)
            parts.append(df)

        df = pd.concat(parts, ignore_index=True)
        del parts
        V2.log(f"[{polarity}]   clean single-energy rows before molecule/exclusion checks: {len(df):,}")

        V2.log(f"[{polarity}] Step 3/6: Computing strict simulable_smiles, RDKit InChIKey14, MW & chemical classes...")
        uniq_sm = sorted(df["normalized_smiles"].dropna().unique().tolist())
        meta_map = compute_mol_metadata_v2(uniq_sm, processes=processes)
        fallback_row = (None, 0, None, None, 0.0, False, False, False, False, False, False, 0)
        meta_rows = [meta_map.get(s, fallback_row) for s in df["normalized_smiles"].tolist()]

        df["glacier_smiles"] = [r[0] for r in meta_rows]
        df["heavy_atoms"] = np.array([r[1] for r in meta_rows], dtype=np.int16)
        df["glacier_formula"] = [r[2] for r in meta_rows]
        df["rdkit_inchikey14"] = [r[3] for r in meta_rows]
        df["exact_mw"] = np.array([r[4] for r in meta_rows], dtype=np.float32)
        df["is_high_mw"] = np.array([r[5] for r in meta_rows], dtype=bool)
        df["cho_only"] = np.array([r[6] for r in meta_rows], dtype=bool)
        df["is_glycoside"] = np.array([r[7] for r in meta_rows], dtype=bool)
        df["is_steroid_terpene"] = np.array([r[8] for r in meta_rows], dtype=bool)
        df["is_lipid"] = np.array([r[9] for r in meta_rows], dtype=bool)
        df["is_flavonoid"] = np.array([r[10] for r in meta_rows], dtype=bool)
        df["formal_charge"] = np.array([r[11] for r in meta_rows], dtype=np.int8)

        ok_mol = (
            df["glacier_smiles"].notna()
            & df["glacier_formula"].notna()
            & df["rdkit_inchikey14"].notna()
            & (df["formal_charge"] == 0)
            & (df["heavy_atoms"] >= 3)
            & (df["heavy_atoms"] <= 100)
        )
        counts["dropped_unsimulatable_or_charged"] = int((~ok_mol).sum())
        df = df[ok_mol].reset_index(drop=True)

        # Strict exclusion by molecule_key[:14], inchikey14[:14], AND RDKit-recomputed InChIKey14!
        mk14 = df["molecule_key"].astype(str).str.slice(0, 14)
        ik14 = df["inchikey14"].astype(str).str.slice(0, 14)
        rik14 = df["rdkit_inchikey14"].astype(str).str.slice(0, 14)
        is_excl = mk14.isin(excluded_blocks) | ik14.isin(excluded_blocks) | rik14.isin(excluded_blocks)
        counts["dropped_mandatory_exclusions_rows"] = int(is_excl.sum())
        counts["dropped_mandatory_exclusions_mols"] = int(df.loc[is_excl, "molecule_key"].nunique())
        df = df[~is_excl].reset_index(drop=True)

        mk14 = df["molecule_key"].astype(str).str.slice(0, 14)
        ik14 = df["inchikey14"].astype(str).str.slice(0, 14)
        rik14 = df["rdkit_inchikey14"].astype(str).str.slice(0, 14)
        df["in_massspecgym"] = (mk14.isin(msg_blocks) | ik14.isin(msg_blocks) | rik14.isin(msg_blocks)).to_numpy()
        V2.log(f"[{polarity}]   after molecule & exclusion checks: {len(df):,} rows, {df['molecule_key'].nunique():,} molecules")

        V2.log(f"[{polarity}] Step 4/6: Extracting cleaned peaks (pluskal_cl_filter={filter_pluskal_contaminant and polarity == 'negative'})...")
        mzs_col = df["ms2_mzs"].tolist()
        its_col = df["ms2_normalized_intensities"].tolist()
        pmz_col = df["precursor_mz"].to_numpy(dtype=np.float64)
        add_col = df["adduct"].astype(str).tolist()
        lib_col = df["ingest_lib"].astype(str).tolist()

        keep_idx: list[int] = []
        peak_mz_parts: list[np.ndarray] = []
        peak_it_parts: list[np.ndarray] = []
        offsets: list[int] = [0]
        n_full_list: list[int] = []
        n_frag_list: list[int] = []
        prec_share_list: list[float] = []
        contam_removed_list: list[int] = []
        contam_flagged_spectra = contam_flagged_peaks = contam_cleaned_spectra = contam_removed_peaks = contam_dropped_empty = 0

        for i, (mz, it, pmz, ad, lib) in enumerate(zip(mzs_col, its_col, pmz_col, add_col, lib_col)):
            mz_use, it_use = mz, it
            n_rem = 0
            if polarity == "negative":
                mz_clean, it_clean, n_hit = NEG_C.filter_pluskal_cl_contaminant(mz, it, lib, ad)
                if n_hit > 0:
                    contam_flagged_spectra += 1
                    contam_flagged_peaks += n_hit
                    if filter_pluskal_contaminant:
                        mz_use, it_use = mz_clean, it_clean
                        n_rem = n_hit
                        contam_cleaned_spectra += 1
                        contam_removed_peaks += n_hit
            res = V2.full_peaks_for_adduct(mz_use, it_use, float(pmz), ad)
            if res is None:
                if n_rem > 0:
                    contam_dropped_empty += 1
                continue
            _, fmz, _, fit = res
            n_full = len(fmz)
            tcut = V2.term_cut_for_adduct(float(pmz), ad)
            frag_mask = fmz <= tcut
            n_frag = int(frag_mask.sum())
            tot_it = float(fit.sum())
            prec_it = float(fit[~frag_mask].sum())
            keep_idx.append(i)
            peak_mz_parts.append(fmz.astype(np.float64))
            peak_it_parts.append(fit.astype(np.float32))
            offsets.append(offsets[-1] + n_full)
            n_full_list.append(n_full)
            n_frag_list.append(n_frag)
            prec_share_list.append(prec_it / tot_it if tot_it > 0.0 else 0.0)
            contam_removed_list.append(n_rem)

        counts["dropped_empty_peaks"] = int(len(df) - len(keep_idx))
        if polarity == "negative":
            counts["pluskal_cl_contaminant_filter_enabled"] = bool(filter_pluskal_contaminant)
            counts["pluskal_cl_contaminant_flagged_spectra"] = int(contam_flagged_spectra)
            counts["pluskal_cl_contaminant_flagged_peaks"] = int(contam_flagged_peaks)
            counts["pluskal_cl_contaminant_cleaned_spectra"] = int(contam_cleaned_spectra)
            counts["pluskal_cl_contaminant_removed_peaks"] = int(contam_removed_peaks)
            counts["pluskal_cl_contaminant_dropped_empty_spectra"] = int(contam_dropped_empty)
            V2.log(
                f"[{polarity}]   pluskal_ms2 [M+Cl]- m/z 173.54 contaminant: "
                f"flagged={contam_flagged_spectra:,} ({contam_flagged_peaks:,} peaks), "
                f"cleaned={contam_cleaned_spectra:,} ({contam_removed_peaks:,} peaks)"
            )

        df = df.iloc[keep_idx].drop(columns=["ms2_mzs", "ms2_normalized_intensities"]).reset_index(drop=True)
        df["n_peaks_full"] = np.array(n_full_list, dtype=np.int16)
        df["n_peaks_frag"] = np.array(n_frag_list, dtype=np.int16)
        df["precursor_region_intensity_share"] = np.array(prec_share_list, dtype=np.float32)
        if polarity == "negative":
            df["pluskal_cl_contaminant_removed_peaks"] = np.array(contam_removed_list, dtype=np.int16)

        all_peaks_mz = np.concatenate(peak_mz_parts) if peak_mz_parts else np.zeros(0, dtype=np.float64)
        all_peaks_it = np.concatenate(peak_it_parts) if peak_it_parts else np.zeros(0, dtype=np.float32)
        all_offsets = np.array(offsets, dtype=np.int64)
        del peak_mz_parts, peak_it_parts, mzs_col, its_col

        V2.log(f"[{polarity}] Step 5/6: Excluding locked Gate holdout formulas and drawing whole-formula 2% val + 5 folds...")
        # Strictly exclude ALL rows whose formula or block overlaps locked holdout formulas!
        holdout_rows = df["glacier_formula"].isin(holdout_formulas)
        holdout_spill_blocks = (
            set(df.loc[holdout_rows, "molecule_key"].astype(str).str.slice(0, 14))
            | set(df.loc[holdout_rows, "inchikey14"].astype(str).str.slice(0, 14))
            | set(df.loc[holdout_rows, "rdkit_inchikey14"].astype(str).str.slice(0, 14))
        )
        in_holdout_spill = (
            holdout_rows
            | df["molecule_key"].astype(str).str.slice(0, 14).isin(holdout_spill_blocks)
            | df["inchikey14"].astype(str).str.slice(0, 14).isin(holdout_spill_blocks)
            | df["rdkit_inchikey14"].astype(str).str.slice(0, 14).isin(holdout_spill_blocks)
        )
        counts["dropped_locked_gate_holdout_formula_rows"] = int(in_holdout_spill.sum())
        counts["dropped_locked_gate_holdout_formula_mols"] = int(df.loc[in_holdout_spill, "molecule_key"].nunique())

        rem_mask = ~in_holdout_spill
        rem_mols = df.loc[rem_mask, ["molecule_key", "inchikey14", "rdkit_inchikey14", "glacier_formula"]].drop_duplicates("molecule_key")
        rem_form_counts = rem_mols.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        val_target = max(1, int(round(len(rem_mols) * VAL_FRACTION)))
        val_formulas, _ = POS_BT.draw_whole_formulas_target(rem_form_counts, val_target, seed_val)
        val_form_rows = rem_mask & df["glacier_formula"].isin(val_formulas)
        val_blocks = (
            set(df.loc[val_form_rows, "molecule_key"].astype(str).str.slice(0, 14))
            | set(df.loc[val_form_rows, "inchikey14"].astype(str).str.slice(0, 14))
            | set(df.loc[val_form_rows, "rdkit_inchikey14"].astype(str).str.slice(0, 14))
        )
        in_val = rem_mask & (
            df["glacier_formula"].isin(val_formulas)
            | df["molecule_key"].astype(str).str.slice(0, 14).isin(val_blocks)
            | df["inchikey14"].astype(str).str.slice(0, 14).isin(val_blocks)
            | df["rdkit_inchikey14"].astype(str).str.slice(0, 14).isin(val_blocks)
        )
        in_train = rem_mask & (~in_val)

        # Ensure any formula that spilled into val_blocks via block alias is also excluded from train!
        val_final_forms = set(df.loc[in_val, "glacier_formula"].dropna().astype(str))
        spill_to_val = in_train & df["glacier_formula"].isin(val_final_forms)
        if spill_to_val.any():
            in_val = in_val | spill_to_val
            in_train = rem_mask & (~in_val)

        train_mols = df.loc[in_train, ["molecule_key", "glacier_formula"]].drop_duplicates("molecule_key")
        train_form_counts = train_mols.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        fold_map = POS_BT.assign_balanced_folds(train_form_counts, 5, seed_folds)

        split_arr = np.full(len(df), "holdout_excluded", dtype=object)
        split_arr[in_train.to_numpy()] = "train"
        split_arr[in_val.to_numpy()] = "val"
        df["split"] = split_arr
        df["fold"] = np.array(
            [fold_map.get(f, -1) if s == "train" else -1 for f, s in zip(df["glacier_formula"], df["split"])],
            dtype=np.int8,
        )

        # Slice strictly to train + val and pack peaks compactly
        tv_idx = np.flatnonzero(df["split"].isin(("train", "val")).to_numpy())
        tv_df = df.iloc[tv_idx].reset_index(drop=True)
        tv_mz_parts = [all_peaks_mz[all_offsets[i] : all_offsets[i + 1]] for i in tv_idx]
        tv_it_parts = [all_peaks_it[all_offsets[i] : all_offsets[i + 1]] for i in tv_idx]
        tv_offsets = np.zeros(len(tv_idx) + 1, dtype=np.int64)
        for j, arr in enumerate(tv_mz_parts):
            tv_offsets[j + 1] = tv_offsets[j] + len(arr)
        tv_peaks_mz = np.concatenate(tv_mz_parts) if tv_mz_parts else np.zeros(0, dtype=np.float64)
        tv_peaks_it = np.concatenate(tv_it_parts) if tv_it_parts else np.zeros(0, dtype=np.float32)

        pq.write_table(pa.Table.from_pandas(tv_df, preserve_index=False), out_dir / "spectra.parquet", compression="zstd")
        np.save(out_dir / "peaks_mz.npy", tv_peaks_mz)
        np.save(out_dir / "peaks_it.npy", tv_peaks_it)
        np.save(out_dir / "offsets.npy", tv_offsets)

        excl_doc = {
            **excl_meta,
            "holdout_formulas_list": sorted(holdout_formulas),
            "val_formulas_count": int(tv_df.loc[tv_df["split"] == "val", "glacier_formula"].nunique()),
        }
        if polarity == "positive":
            excl_doc["group_a_formulas"] = sorted(holdout_formulas)
        else:
            excl_doc["neg_group_a_formulas"] = sorted(holdout_formulas)
        V2.write_json(excl_doc, out_dir / "exclusions.json")

        V2.log(f"[{polarity}] Step 6/6: Running standalone zero-leakage audit (keys + InChIKey14 + RDKit InChIKey14)...")
        audit = V2.audit_glacier_v2_leakage(out_dir, None, polarity, recompute_rdkit_ik14=True)
        V2.log(f"[{polarity}]   ZERO-LEAKAGE AUDIT PASSED: {audit}")

        # Summary & draw-weight diagnostics
        split_summary = {}
        for sp in ("train", "val"):
            sub = tv_df[tv_df["split"] == sp]
            split_summary[sp] = {
                "rows": int(len(sub)),
                "molecules": int(sub["molecule_key"].nunique()),
                "formulas": int(sub["glacier_formula"].nunique()),
                "cho_only_mols": int(sub.loc[sub["cho_only"], "molecule_key"].nunique()),
                "steroid_terpene_mols": int(sub.loc[sub["is_steroid_terpene"], "molecule_key"].nunique()),
                "lipid_mols": int(sub.loc[sub["is_lipid"], "molecule_key"].nunique()),
                "flavonoid_mols": int(sub.loc[sub["is_flavonoid"], "molecule_key"].nunique()),
                "glycoside_mols": int(sub.loc[sub["is_glycoside"], "molecule_key"].nunique()),
                "high_mw_500_mols": int(sub.loc[sub["is_high_mw"], "molecule_key"].nunique()),
                "by_adduct_rows": {k: int(v) for k, v in sub["adduct"].value_counts().items()},
                "by_adduct_mols": {k: int(g["molecule_key"].nunique()) for k, g in sub.groupby("adduct")},
                "by_instrument_rows": {k: int(v) for k, v in sub["instrument_class"].value_counts().items()},
                "enveda180_rows": int((sub["ingest_lib"] == "enveda-180").sum()),
            }

        tr_sub = tv_df[tv_df["split"] == "train"].reset_index(drop=True)
        probs = V2.compute_v2_draw_weights(tr_sub, polarity=polarity)
        draw_shares = {
            "enveda180": round(float(probs[tr_sub["ingest_lib"] == "enveda-180"].sum()), 4),
            "cho_only": round(float(probs[tr_sub["cho_only"]].sum()), 4),
            "steroid_terpene": round(float(probs[tr_sub["is_steroid_terpene"]].sum()), 4),
            "lipid": round(float(probs[tr_sub["is_lipid"]].sum()), 4),
            "high_mw_500": round(float(probs[tr_sub["is_high_mw"]].sum()), 4),
            "glycoside": round(float(probs[tr_sub["is_glycoside"]].sum()), 4),
            "by_adduct": {
                str(ad): round(float(probs[tr_sub["adduct"] == ad].sum()), 4)
                for ad in adduct_tuple
            },
        }

        rec = {
            "what": f"GLACIER v2 {polarity} zero-leakage training table",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": V2.git_commit(),
            "polarity": polarity,
            "adducts": list(adduct_tuple),
            "combined_sha256": comb_sha,
            "massspecgym": msg_meta,
            "filter_counts": counts,
            "splits": split_summary,
            "v2_default_draw_shares": draw_shares,
            "zero_leakage_audit": audit,
            "outputs": {
                name: {"bytes": int((out_dir / name).stat().st_size)}
                for name in ("spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy")
            },
            "seconds": round(time.time() - t0, 1),
        }
        V2.write_json(rec, out_dir / "record.json")
        V2.log(
            f"[{polarity}] Done in {rec['seconds']}s -> {V2.shown(out_dir)} | "
            f"train={split_summary['train']['rows']:,} rows ({split_summary['train']['molecules']:,} mols), "
            f"val={split_summary['val']['rows']:,} rows ({split_summary['val']['molecules']:,} mols)"
        )
        V2.log(f"[{polarity}]   adducts (train rows): {split_summary['train']['by_adduct_rows']}")
        V2.log(f"[{polarity}]   default v2 draw shares: {draw_shares}")
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--polarity", choices=("positive", "negative", "both"), default="both")
    ap.add_argument("--pos-out", default=str(V2.POS_TABLE_DIR))
    ap.add_argument("--neg-out", default=str(V2.NEG_TABLE_DIR))
    ap.add_argument("--processes", type=int, default=min(24, max(1, os.cpu_count() or 4)))
    ap.add_argument("--no-filter-pluskal-contaminant", dest="filter_pluskal_contaminant", action="store_false", default=True)
    args = ap.parse_args()

    if args.polarity in ("positive", "both"):
        build_polarity_table("positive", Path(args.pos_out), processes=args.processes)
    if args.polarity in ("negative", "both"):
        build_polarity_table(
            "negative",
            Path(args.neg_out),
            processes=args.processes,
            filter_pluskal_contaminant=args.filter_pluskal_contaminant,
        )


if __name__ == "__main__":
    main()
