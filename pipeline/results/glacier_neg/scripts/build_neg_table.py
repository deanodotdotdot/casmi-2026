"""Build the zero-leakage negative-mode GLACIER training table, whole-formula holdouts, and folds 0..4.

Reads shared inputs from pipeline.paths.INPUTS (`build/clean/combined.parquet`, exclusion lists,
CASMI 2017/2022 answer keys only — NEVER CASMI spectra — `placeholder_answers.parquet`, MassSpecGym
labels, and all never-seen dev evaluation dataset answers) and writes strictly to this worktree's
`build/glacier_neg/table/` under `paths.lock()`.

Usage:
  .venv/bin/python -I pipeline/results/glacier_neg/scripts/build_neg_table.py [--processes 16]
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import build_table as POS_BT  # noqa: E402
import neg_common as C  # noqa: E402
from pipeline.paths import lock  # noqa: E402

SEED_NEG_GROUP_A = 20261130
SEED_NEG_GROUP_A_CHO = 20261131
SEED_VAL = 20261132
SEED_FOLDS = 20261133
NEG_GROUP_A_TARGET = 2000
NEG_GROUP_A_CHO_MIN = 200
NEG_GROUP_A_CHO_MAX = 250
NEG_GROUP_A_CHO_TARGET = 225
VAL_FRACTION = 0.02


def _mol_meta_chunk_neg(smiles_chunk: list[str]) -> list[tuple[str, str | None, int, str | None, bool, bool, int, int]]:
    """Worker: normalize SMILES for GLACIER and compute heavy_atoms, formula, cho_only, is_glycoside, charge, max_heavy_deg."""
    from rdkit import Chem, RDLogger

    from pipeline.glacier._chem import form_from_smi, normalize_smiles

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_chunk:
        gs = normalize_smiles(s)
        if gs is None:
            out.append((s, None, 0, None, False, False, 0, 99))
            continue
        mol = Chem.MolFromSmiles(gs)
        if mol is None or mol.GetNumAtoms() == 0:
            out.append((s, None, 0, None, False, False, 0, 99))
            continue
        charge = int(Chem.GetFormalCharge(mol))
        n_heavy = int(mol.GetNumAtoms())
        # Guard GLACIER's degree_encoder (nn.Embedding(8, 256)): heavy degree must be in [0, 7]
        max_deg = max(int(a.GetTotalDegree() - a.GetTotalNumHs()) for a in mol.GetAtoms())
        form = form_from_smi(gs)
        elems = {a.GetSymbol() for a in mol.GetAtoms()}
        cho = bool(elems) and elems <= {"C", "H", "O"}
        glyc = C.is_glycoside(gs)
        out.append((s, gs, n_heavy, form, cho, glyc, charge, max_deg))
    return out


def compute_mol_metadata(unique_smiles: list[str], processes: int) -> dict[str, tuple]:
    chunk = max(1, (len(unique_smiles) + processes * 8 - 1) // (processes * 8))
    chunks = [unique_smiles[i : i + chunk] for i in range(0, len(unique_smiles), chunk)]
    out = {}
    if processes <= 1 or len(chunks) == 1:
        for ch in chunks:
            for row in _mol_meta_chunk_neg(ch):
                out[row[0]] = row[1:]
    else:
        with get_context("spawn").Pool(processes) as pool:
            for res in pool.imap(_mol_meta_chunk_neg, chunks, chunksize=1):
                for row in res:
                    out[row[0]] = row[1:]
    return out


def build(out_dir: Path, processes: int = 16, filter_pluskal_contaminant: bool = False) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        C.log("Step 1/6: Loading mandatory exclusions (final_slice_t1, CASMI 2017/2022, dev never-seen, placeholder)...")
        excluded_blocks, excl_meta = POS_BT.load_all_exclusions()
        C.log(f"  total excluded 14-char blocks: {len(excluded_blocks):,}")

        C.log(f"Step 2/6: Reading combined.parquet negative rows ({C.NEG_ADDUCTS})...")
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
        comb_sha = C.sha256_file(C.COMBINED)
        pf = pq.ParquetFile(C.COMBINED)

        smap_tbl = pq.read_table(C.COMBINED, columns=["normalized_smiles", "molecule_key"]).to_pandas().drop_duplicates("normalized_smiles")
        comb_smap = dict(zip(smap_tbl["normalized_smiles"], smap_tbl["molecule_key"]))
        del smap_tbl

        msg_blocks, msg_meta = POS_BT.load_massspecgym_blocks(comb_smap, processes=processes)
        C.log(f"  MassSpecGym conservative 14-char blocks: {len(msg_blocks):,}")

        parts = []
        counts = {
            "combined_total_rows": int(pf.metadata.num_rows),
            "neg_rows_raw": 0,
            "dropped_bad_label_flag": 0,
            "dropped_instrument_class": 0,
            "dropped_not_beam_cid_hcd": 0,
            "dropped_no_energy": 0,
            "dropped_multi_energy": 0,
            "kept_single_energy_clean_pre_mol": 0,
        }
        for rg in range(pf.metadata.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            df = df[df["adduct"].isin(C.NEG_ADDUCT_SET)].copy()
            counts["neg_rows_raw"] += len(df)
            if df.empty:
                continue
            # Assert zero NIST sources (other_data.md)
            libs_lower = df["ingest_lib"].astype(str).str.lower()
            assert not libs_lower.str.contains("nist").any(), f"NIST source found: {df.loc[libs_lower.str.contains('nist'), 'ingest_lib'].unique()}"

            bad = df["label_flags"].map(C.has_bad_flag).to_numpy()
            counts["dropped_bad_label_flag"] += int(bad.sum())
            df = df[~bad]

            ok_inst = df["instrument_class"].isin(C.ALLOWED_INSTRUMENTS).to_numpy()
            counts["dropped_instrument_class"] += int((~ok_inst).sum())
            df = df[ok_inst]

            ok_act = df["activation"].isin(("CID", "HCD")).to_numpy()
            counts["dropped_not_beam_cid_hcd"] += int((~ok_act).sum())
            df = df[ok_act]

            parsed_e = [C.parse_valid_energies(e) for e in df["collision_energy_ev"].tolist()]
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
        C.log(f"  clean high-res single-energy negative rows before molecule/exclusion checks: {len(df):,}")

        C.log("Step 3/6: Computing GLACIER SMILES, heavy atoms (<=100), degree (<8), formulas, C,H,O and glycoside flags...")
        uniq_sm = sorted(df["normalized_smiles"].dropna().unique().tolist())
        meta_map = compute_mol_metadata(uniq_sm, processes=processes)
        meta_rows = [meta_map.get(s, (None, 0, None, False, False, 0, 99)) for s in df["normalized_smiles"].tolist()]
        df["glacier_smiles"] = [r[0] for r in meta_rows]
        df["heavy_atoms"] = np.array([r[1] for r in meta_rows], dtype=np.int16)
        df["glacier_formula"] = [r[2] for r in meta_rows]
        df["cho_only"] = np.array([r[3] for r in meta_rows], dtype=bool)
        df["is_glycoside"] = np.array([r[4] for r in meta_rows], dtype=bool)
        df["formal_charge"] = np.array([r[5] for r in meta_rows], dtype=np.int8)
        df["max_heavy_degree"] = np.array([r[6] for r in meta_rows], dtype=np.int8)

        ok_mol = (
            df["glacier_smiles"].notna()
            & df["glacier_formula"].notna()
            & (df["formal_charge"] == 0)
            & (df["heavy_atoms"] <= 100)
            & (df["max_heavy_degree"] < 8)
        )
        counts["dropped_unsimulatable_or_charged_or_deg8"] = int((~ok_mol).sum())
        df = df[ok_mol].drop(columns=["max_heavy_degree"]).reset_index(drop=True)

        # Mandatory exclusions by BOTH molecule_key AND inchikey14
        mk14 = df["molecule_key"].astype(str).str.slice(0, 14)
        ik14 = df["inchikey14"].astype(str).str.slice(0, 14)
        is_excl = mk14.isin(excluded_blocks) | ik14.isin(excluded_blocks)
        counts["dropped_mandatory_exclusions_rows"] = int(is_excl.sum())
        counts["dropped_mandatory_exclusions_mols"] = int(df.loc[is_excl, "molecule_key"].nunique())
        df = df[~is_excl].reset_index(drop=True)

        mk14 = df["molecule_key"].astype(str).str.slice(0, 14)
        ik14 = df["inchikey14"].astype(str).str.slice(0, 14)
        df["in_massspecgym"] = (mk14.isin(msg_blocks) | ik14.isin(msg_blocks)).to_numpy()
        C.log(f"  after molecule & mandatory exclusion checks: {len(df):,} rows, {df['molecule_key'].nunique():,} molecules")

        C.log("Step 4/6: Extracting target peaks (<= [M-H]- + 0.05 Da for formate/Cl, <= prec + 0.05 Da for [M-H]-/[M-H2O-H]-)...")
        mzs_col = df["ms2_mzs"].tolist()
        its_col = df["ms2_normalized_intensities"].tolist()
        pmz_col = df["precursor_mz"].to_numpy(dtype=np.float64)
        add_col = df["adduct"].astype(str).tolist()
        lib_col = df["ingest_lib"].astype(str).tolist()
        keep_idx = []
        peak_mz_parts = []
        peak_it_parts = []
        offsets = [0]
        n_full_list = []
        n_frag_list = []
        prec_share_list = []
        contam_removed_list = []
        contam_flagged_spectra = 0
        contam_flagged_peaks = 0
        contam_cleaned_spectra = 0
        contam_removed_peaks = 0
        contam_dropped_empty_spectra = 0
        for i, (mz, it, pmz, ad, lib) in enumerate(zip(mzs_col, its_col, pmz_col, add_col, lib_col)):
            mz_clean, it_clean, n_hit = C.filter_pluskal_cl_contaminant(mz, it, lib, ad)
            if n_hit > 0:
                contam_flagged_spectra += 1
                contam_flagged_peaks += n_hit
            if filter_pluskal_contaminant and n_hit > 0:
                mz_use, it_use = mz_clean, it_clean
                n_rem = n_hit
                contam_cleaned_spectra += 1
                contam_removed_peaks += n_hit
            else:
                mz_use, it_use = mz, it
                n_rem = 0
            res = C.neg_full_cleaned_peaks(mz_use, it_use, float(pmz), ad)
            if res is None:
                if n_rem > 0:
                    contam_dropped_empty_spectra += 1
                continue
            _, fmz, _, fit = res
            n_full = len(fmz)
            tcut = C.neg_term_cut(float(pmz), ad)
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
            prec_share_list.append(prec_it / tot_it if tot_it > 0 else 0.0)
            contam_removed_list.append(n_rem)

        counts["dropped_empty_peaks"] = int(len(df) - len(keep_idx))
        counts["pluskal_cl_contaminant_filter_enabled"] = bool(filter_pluskal_contaminant)
        counts["pluskal_cl_contaminant_flagged_spectra"] = int(contam_flagged_spectra)
        counts["pluskal_cl_contaminant_flagged_peaks"] = int(contam_flagged_peaks)
        counts["pluskal_cl_contaminant_cleaned_spectra"] = int(contam_cleaned_spectra)
        counts["pluskal_cl_contaminant_removed_peaks"] = int(contam_removed_peaks)
        counts["pluskal_cl_contaminant_dropped_empty_spectra"] = int(contam_dropped_empty_spectra)
        C.log(
            f"  pluskal_ms2 [M+Cl]- m/z {C.PLUSKAL_CL_CONTAMINANT_MZ:.2f}±{C.PLUSKAL_CL_CONTAMINANT_TOL_DA:.2f} contaminant: "
            f"flagged={contam_flagged_spectra:,} spectra ({contam_flagged_peaks:,} peaks), "
            f"cleaned={contam_cleaned_spectra:,} spectra ({contam_removed_peaks:,} peaks, enabled={filter_pluskal_contaminant})"
        )
        df = df.iloc[keep_idx].drop(columns=["ms2_mzs", "ms2_normalized_intensities"]).reset_index(drop=True)
        df["n_peaks_full"] = np.array(n_full_list, dtype=np.int16)
        df["n_peaks_frag"] = np.array(n_frag_list, dtype=np.int16)
        df["precursor_region_intensity_share"] = np.array(prec_share_list, dtype=np.float32)
        df["pluskal_cl_contaminant_removed_peaks"] = np.array(contam_removed_list, dtype=np.int16)

        all_peaks_mz = np.concatenate(peak_mz_parts) if peak_mz_parts else np.zeros(0, dtype=np.float64)
        all_peaks_it = np.concatenate(peak_it_parts) if peak_it_parts else np.zeros(0, dtype=np.float32)
        all_offsets = np.array(offsets, dtype=np.int64)
        del peak_mz_parts, peak_it_parts, mzs_col, its_col

        C.log("Step 5/6: Drawing whole-formula holdouts (neg_group_a, neg_group_a_cho, 2% val) and train folds 0..4...")
        ga_cand = df[(df["ingest_lib"] == "enveda-180") & (~df["in_massspecgym"])][
            ["molecule_key", "inchikey14", "glacier_formula"]
        ].drop_duplicates("molecule_key")
        ga_form_counts = ga_cand.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        ga_formulas, _ = POS_BT.draw_whole_formulas_target(ga_form_counts, NEG_GROUP_A_TARGET, SEED_NEG_GROUP_A)
        ga_mol_keys = set(ga_cand[ga_cand["glacier_formula"].isin(ga_formulas)]["molecule_key"])
        ga_formula_rows = df["glacier_formula"].isin(ga_formulas)
        ga_all_blocks = set(df.loc[ga_formula_rows, "molecule_key"].str.slice(0, 14)) | set(
            df.loc[ga_formula_rows, "inchikey14"].str.slice(0, 14)
        )
        C.log(f"  neg_group_a: {len(ga_formulas):,} formulas, {len(ga_mol_keys):,} enveda-180 mols (blocks blocked: {len(ga_all_blocks):,})")

        cho_mask = (
            df["cho_only"]
            & (~df["in_massspecgym"])
            & (~df["glacier_formula"].isin(ga_formulas))
            & (~df["molecule_key"].str.slice(0, 14).isin(ga_all_blocks))
            & (~df["inchikey14"].str.slice(0, 14).isin(ga_all_blocks))
        )
        gacho_cand = df[cho_mask][["molecule_key", "inchikey14", "glacier_formula"]].drop_duplicates("molecule_key")
        gacho_form_counts = gacho_cand.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        gacho_formulas, _ = POS_BT.draw_whole_formulas_target(
            gacho_form_counts, NEG_GROUP_A_CHO_TARGET, SEED_NEG_GROUP_A_CHO, lo=NEG_GROUP_A_CHO_MIN, hi=NEG_GROUP_A_CHO_MAX
        )
        gacho_mol_keys = set(gacho_cand[gacho_cand["glacier_formula"].isin(gacho_formulas)]["molecule_key"])
        gacho_formula_rows = df["glacier_formula"].isin(gacho_formulas)
        gacho_all_blocks = set(df.loc[gacho_formula_rows, "molecule_key"].str.slice(0, 14)) | set(
            df.loc[gacho_formula_rows, "inchikey14"].str.slice(0, 14)
        )
        C.log(
            f"  neg_group_a_cho: {len(gacho_formulas):,} formulas, {len(gacho_mol_keys):,} C,H,O-only mols "
            f"(from {len(gacho_cand):,} available unseen C,H,O-only mols)"
        )

        gate_formulas = ga_formulas | gacho_formulas
        gate_blocks = ga_all_blocks | gacho_all_blocks
        in_ga = df["molecule_key"].isin(ga_mol_keys) & (df["ingest_lib"] == "enveda-180")
        in_gacho = df["molecule_key"].isin(gacho_mol_keys)
        in_gate_spillover = (
            df["glacier_formula"].isin(gate_formulas)
            | df["molecule_key"].str.slice(0, 14).isin(gate_blocks)
            | df["inchikey14"].str.slice(0, 14).isin(gate_blocks)
        )

        rem_mask = ~in_gate_spillover
        rem_mols = df.loc[rem_mask, ["molecule_key", "inchikey14", "glacier_formula"]].drop_duplicates("molecule_key")
        rem_form_counts = rem_mols.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        val_target = max(1, int(round(len(rem_mols) * VAL_FRACTION)))
        val_formulas, _ = POS_BT.draw_whole_formulas_target(rem_form_counts, val_target, SEED_VAL)
        val_formula_rows = rem_mask & df["glacier_formula"].isin(val_formulas)
        val_blocks = set(df.loc[val_formula_rows, "molecule_key"].str.slice(0, 14)) | set(
            df.loc[val_formula_rows, "inchikey14"].str.slice(0, 14)
        )
        in_val = rem_mask & (
            df["glacier_formula"].isin(val_formulas)
            | df["molecule_key"].str.slice(0, 14).isin(val_blocks)
            | df["inchikey14"].str.slice(0, 14).isin(val_blocks)
        )
        in_train = rem_mask & (~in_val)

        train_mols = df.loc[in_train, ["molecule_key", "glacier_formula"]].drop_duplicates("molecule_key")
        train_form_counts = train_mols.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        fold_map = POS_BT.assign_balanced_folds(train_form_counts, 5, SEED_FOLDS)

        split_arr = np.full(len(df), "spillover_excluded", dtype=object)
        split_arr[in_train.to_numpy()] = "train"
        split_arr[in_val.to_numpy()] = "val"
        split_arr[in_ga.to_numpy()] = "neg_group_a"
        split_arr[in_gacho.to_numpy()] = "neg_group_a_cho"
        df["split"] = split_arr
        df["fold"] = np.array([fold_map.get(f, -1) if s == "train" else -1 for f, s in zip(df["glacier_formula"], df["split"])], dtype=np.int8)

        C.log("Step 6/6: Running strict zero-leakage assertions and writing artifacts...")
        sets_by_split = {}
        split_names = ("train", "val", "neg_group_a", "neg_group_a_cho")
        for sp in split_names:
            sub = df[df["split"] == sp]
            sets_by_split[sp] = {
                "all_blocks": set(sub["molecule_key"].str.slice(0, 14)) | set(sub["inchikey14"].str.slice(0, 14)),
                "formulas": set(sub["glacier_formula"]),
            }
        for sp, d in sets_by_split.items():
            ov = d["all_blocks"] & excluded_blocks
            assert not ov, f"LEAKAGE: {sp} shares {len(ov)} blocks with mandatory exclusions"
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                a, b = split_names[i], split_names[j]
                ov_b = sets_by_split[a]["all_blocks"] & sets_by_split[b]["all_blocks"]
                ov_f = sets_by_split[a]["formulas"] & sets_by_split[b]["formulas"]
                assert not ov_b, f"LEAKAGE: {a} vs {b} share {len(ov_b)} molecule/inchikey14 blocks"
                assert not ov_f, f"LEAKAGE: {a} vs {b} share {len(ov_f)} formulas"
        train_df = df[df["split"] == "train"]
        fold_forms = [set(train_df.loc[train_df["fold"] == f, "glacier_formula"]) for f in range(5)]
        for i in range(5):
            for j in range(i + 1, 5):
                assert not (fold_forms[i] & fold_forms[j]), f"fold {i} and {j} share formulas"
        assert not df.loc[df["split"] == "neg_group_a", "in_massspecgym"].any(), "neg_group_a has MassSpecGym molecule"
        assert not df.loc[df["split"] == "neg_group_a_cho", "in_massspecgym"].any(), "neg_group_a_cho has MassSpecGym molecule"

        tv_mask = df["split"].isin(("train", "val")).to_numpy()
        tv_idx = np.flatnonzero(tv_mask)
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

        tmols = (
            tv_df[tv_df["split"] == "train"]
            .groupby("molecule_key", as_index=False)
            .agg(
                inchikey14=("inchikey14", "first"),
                glacier_smiles=("glacier_smiles", "first"),
                glacier_formula=("glacier_formula", "first"),
                heavy_atoms=("heavy_atoms", "first"),
                cho_only=("cho_only", "first"),
                is_glycoside=("is_glycoside", "first"),
                in_massspecgym=("in_massspecgym", "first"),
                fold=("fold", "first"),
                n_spectra=("observation_key", "size"),
                adducts=("adduct", lambda x: ",".join(sorted(set(x)))),
                libs=("ingest_lib", lambda x: ",".join(sorted(set(x)))),
                instruments=("instrument_class", lambda x: ",".join(sorted(set(x)))),
            )
            .sort_values("molecule_key")
            .reset_index(drop=True)
        )
        pq.write_table(pa.Table.from_pandas(tmols, preserve_index=False), out_dir / "training_molecules.parquet", compression="zstd")

        holdouts_df = df[df["split"].isin(("neg_group_a", "neg_group_a_cho"))].drop_duplicates("molecule_key")[
            [
                "split",
                "molecule_key",
                "inchikey14",
                "normalized_smiles",
                "glacier_smiles",
                "glacier_formula",
                "heavy_atoms",
                "cho_only",
                "is_glycoside",
                "in_massspecgym",
            ]
        ].sort_values(["split", "molecule_key"]).reset_index(drop=True)
        pq.write_table(pa.Table.from_pandas(holdouts_df, preserve_index=False), out_dir / "holdout_molecules.parquet", compression="zstd")

        C.write_json(
            {
                **excl_meta,
                "neg_group_a_formulas": sorted(ga_formulas),
                "neg_group_a_cho_formulas": sorted(gacho_formulas),
                "val_formulas_count": len(val_formulas),
            },
            out_dir / "exclusions.json",
        )

        split_summary = {}
        for sp in ("train", "val", "neg_group_a", "neg_group_a_cho", "spillover_excluded"):
            sub = df[df["split"] == sp]
            split_summary[sp] = {
                "rows": int(len(sub)),
                "molecules": int(sub["molecule_key"].nunique()),
                "formulas": int(sub["glacier_formula"].nunique()),
                "cho_only_molecules": int(sub.loc[sub["cho_only"], "molecule_key"].nunique()),
                "cho_only_rows": int(sub["cho_only"].sum()),
                "glycoside_molecules": int(sub.loc[sub["is_glycoside"], "molecule_key"].nunique()),
                "heavy_gt70_molecules": int(sub.loc[sub["heavy_atoms"] > 70, "molecule_key"].nunique()),
                "by_adduct_rows": {k: int(v) for k, v in sub["adduct"].value_counts().items()},
                "by_adduct_mols": {k: int(g["molecule_key"].nunique()) for k, g in sub.groupby("adduct")},
                "by_instrument_rows": {k: int(v) for k, v in sub["instrument_class"].value_counts().items()},
                "by_instrument_mols": {k: int(g["molecule_key"].nunique()) for k, g in sub.groupby("instrument_class")},
                "enveda180_rows": int((sub["ingest_lib"] == "enveda-180").sum()),
                "enveda180_molecules": int(sub.loc[sub["ingest_lib"] == "enveda-180", "molecule_key"].nunique()),
            }

        fold_summary = {
            str(f): {
                "molecules": int(tmols[tmols["fold"] == f].shape[0]),
                "formulas": int(tmols.loc[tmols["fold"] == f, "glacier_formula"].nunique()),
                "rows": int((tv_df["fold"] == f).sum()),
            }
            for f in range(5)
        }

        rec = {
            "what": "Experiment 3 native negative-mode timsTOF GLACIER training table, holdouts and folds",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": C.git_commit(),
            "adducts": list(C.NEG_ADDUCTS),
            "seeds": {
                "neg_group_a": SEED_NEG_GROUP_A,
                "neg_group_a_cho": SEED_NEG_GROUP_A_CHO,
                "val": SEED_VAL,
                "folds": SEED_FOLDS,
            },
            "inputs": {
                "combined_parquet": {"path": C.shown(C.COMBINED), "sha256": comb_sha},
                "glacier_ckpt": {"path": C.shown(C.GLACIER_CKPT), "sha256": C.sha256_file(C.GLACIER_CKPT)},
                "massspecgym": msg_meta,
                "exclusions": excl_meta,
            },
            "filter_counts": counts,
            "splits": split_summary,
            "train_folds": fold_summary,
            "outputs": {
                name: {
                    "path": C.shown(out_dir / name),
                    "bytes": int((out_dir / name).stat().st_size),
                    "sha256": C.sha256_file(out_dir / name),
                }
                for name in ("spectra.parquet", "peaks_mz.npy", "peaks_it.npy", "offsets.npy", "training_molecules.parquet", "holdout_molecules.parquet")
            },
            "leakage_checks_passed": True,
            "seconds": round(time.time() - t0, 1),
        }
        C.write_json(rec, out_dir / "record.json")
        C.log(
            f"Done in {rec['seconds']} s -> {C.shown(out_dir)} | "
            f"train={split_summary['train']['rows']:,} rows ({split_summary['train']['molecules']:,} mols), "
            f"val={split_summary['val']['rows']:,} rows ({split_summary['val']['molecules']:,} mols), "
            f"neg_group_a={split_summary['neg_group_a']['molecules']:,} mols, "
            f"neg_group_a_cho={split_summary['neg_group_a_cho']['molecules']:,} mols"
        )
        C.log(f"  train by adduct (rows): {split_summary['train']['by_adduct_rows']}")
        C.log(f"  train by adduct (mols): {split_summary['train']['by_adduct_mols']}")
        C.log(f"  train by instrument (rows): {split_summary['train']['by_instrument_rows']}")
        C.log(f"  train C,H,O-only: {split_summary['train']['cho_only_rows']:,} rows ({split_summary['train']['cho_only_molecules']:,} mols)")
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(C.TABLE_DIR))
    ap.add_argument("--processes", type=int, default=min(16, max(1, os.cpu_count() or 4)))
    ap.add_argument(
        "--filter-pluskal-contaminant",
        action="store_true",
        help="strip pluskal_ms2 [M+Cl]- background contaminant peak at m/z 173.54 (±0.02 Da)",
    )
    args = ap.parse_args()
    build(Path(args.out), processes=args.processes, filter_pluskal_contaminant=args.filter_pluskal_contaminant)


if __name__ == "__main__":
    main()
