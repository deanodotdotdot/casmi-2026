"""Build zero-leakage multi-adduct GLACIER v3 positive and negative training tables.

Upgrades over GLACIER v2 (`build_v2_tables.py`):
  - Positive table (`build/glacier_v3/pos_table/`): ALL 6 positive adducts:
      `[M+H]+`, `[M+Na]+`, `[M+NH4]+`, `[M-H2O+H]+`, `[M+K]+`, `[M-2H2O+H]+`.
  - Negative table (`build/glacier_v3/neg_table/`): ALL 4 negative adducts:
      `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`, with `pluskal_ms2` m/z 173.54 contaminant filter ON.
  - Native peak preservation (`preserve_adduct_ions=True` by default): keeps intact `[M-H]-` & `[F+Cl]-` fragments
    for negative mode and intact `[M+H]+` / `[F+NH4]+` / `[M+Na]+` / `[M+K]+` peaks for positive mode instead of
    stripping them via legacy `ION_LOSS`.
  - Optional `--include-merged` (default True): retains clean stepped/merged-CE spectra (`energy = NaN`,
    `is_merged = True`) alongside single-CE spectra so `collision_embed_merged` trains on real merged spectra.
  - Hardened zero-leakage hygiene via `v3_common.collect_all_v3_exclusions()` + `inspect_smiles_v3()`:
    rejects isotope-labeled molecules, canonicalizes tautomers (`TautomerEnumerator`), bans `final_slice_t1.txt`
    via `load_protected()`, ALL 6 eval sets, `identity_registry.parquet`, `placeholder_answers.parquet`, BOTH Gates,
    and locked holdout formulas; runs `audit_glacier_v3_leakage(..., recompute_rdkit_ik14=True)` before finishing.

Usage:
  .venv/bin/python -I pipeline/results/glacier_v3/scripts/build_v3_tables.py --polarity both --processes 24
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "glacier_neg" / "scripts"))

import build_table as POS_BT  # noqa: E402
import common as POS_C  # noqa: E402
import neg_common as NEG_C  # noqa: E402
import v3_common as V3  # noqa: E402
from pipeline.paths import lock  # noqa: E402

SEED_POS_VAL = 20261141
SEED_POS_FOLDS = 20261142
SEED_NEG_VAL = 20261151
SEED_NEG_FOLDS = 20261152
VAL_FRACTION = 0.02


def _mol_meta_chunk_v3(smiles_chunk: list[str]) -> list[tuple]:
    out = []
    for s in smiles_chunk:
        info = V3.inspect_smiles_v3(s)
        out.append((
            s,
            info["ok"],
            info["reason"],
            info["glacier_smiles"],
            int(info["heavy_atoms"]),
            info["formula"],
            info["rdkit_ik14"],
            info["tautomer_ik14"],
            float(info["exact_mw"]),
            bool(info["is_high_mw"]),
            bool(info["cho_only"]),
            bool(info["is_glycoside"]),
            bool(info["is_steroid_terpene"]),
            bool(info["is_lipid"]),
            bool(info["is_flavonoid"]),
            int(info["formal_charge"]),
        ))
    return out


def compute_mol_metadata_v3(unique_smiles: list[str], processes: int) -> dict[str, tuple]:
    chunk = max(1, (len(unique_smiles) + processes * 8 - 1) // (processes * 8))
    chunks = [unique_smiles[i : i + chunk] for i in range(0, len(unique_smiles), chunk)]
    out: dict[str, tuple] = {}
    if processes <= 1 or len(chunks) == 1:
        for ch in chunks:
            for row in _mol_meta_chunk_v3(ch):
                out[row[0]] = row[1:]
    else:
        with get_context("spawn").Pool(processes) as pool:
            for res in pool.imap(_mol_meta_chunk_v3, chunks, chunksize=1):
                for row in res:
                    out[row[0]] = row[1:]
    return out


def build_polarity_table_v3(
    polarity: str,
    out_dir: Path,
    *,
    processes: int = 24,
    include_merged: bool = True,
    preserve_adduct_ions: bool = True,
    filter_pluskal_contaminant: bool = True,
) -> dict:
    if polarity not in ("positive", "negative"):
        raise ValueError(f"polarity must be 'positive' or 'negative', got {polarity!r}")
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    adduct_set = V3.POS_V3_ADDUCT_SET if polarity == "positive" else V3.NEG_V3_ADDUCT_SET
    adduct_tuple = V3.POS_V3_ADDUCTS if polarity == "positive" else V3.NEG_V3_ADDUCTS
    seed_val = SEED_POS_VAL if polarity == "positive" else SEED_NEG_VAL
    seed_folds = SEED_POS_FOLDS if polarity == "positive" else SEED_NEG_FOLDS

    with lock(out_dir):
        V3.log(f"[v3 {polarity}] Step 1/6: Loading hardened zero-leakage exclusions & holdout formulas...")
        excluded_blocks, holdout_formulas, excl_meta = V3.collect_all_v3_exclusions(polarity)
        V3.log(
            f"[v3 {polarity}]   excluded 14-char blocks={len(excluded_blocks):,}, "
            f"locked holdout formulas={len(holdout_formulas):,}"
        )

        V3.log(f"[v3 {polarity}] Step 2/6: Reading combined.parquet for adducts {adduct_tuple} (include_merged={include_merged})...")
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
        comb_sha = V3.sha256_file(V3.COMBINED)
        pf = pq.ParquetFile(V3.COMBINED)

        parts = []
        counts = {
            "combined_total_rows": int(pf.metadata.num_rows),
            "raw_adduct_rows": 0,
            "dropped_bad_label_flag": 0,
            "dropped_instrument_class": 0,
            "dropped_not_beam_cid_hcd": 0,
            "dropped_no_energy": 0,
            "dropped_multi_energy": 0,
            "kept_single_energy_pre_mol": 0,
            "kept_merged_energy_pre_mol": 0,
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

            ok_inst = df["instrument_class"].isin(V3.ALLOWED_INSTRUMENTS).to_numpy()
            counts["dropped_instrument_class"] += int((~ok_inst).sum())
            df = df[ok_inst]

            ok_act = df["activation"].isin(("CID", "HCD")).to_numpy()
            counts["dropped_not_beam_cid_hcd"] += int((~ok_act).sum())
            df = df[ok_act]

            parsed_e = [POS_C.parse_valid_energies(e) for e in df["collision_energy_ev"].tolist()]
            elens = np.array([len(e) for e in parsed_e], dtype=np.int32)
            counts["dropped_no_energy"] += int((elens == 0).sum())
            if include_merged:
                keep_e = elens >= 1
                df = df[keep_e].copy()
                kept_idx = np.flatnonzero(keep_e)
                df["energy"] = np.array(
                    [parsed_e[i][0] if len(parsed_e[i]) == 1 else float("nan") for i in kept_idx],
                    dtype=np.float64,
                )
                df["is_merged"] = np.array([len(parsed_e[i]) >= 2 for i in kept_idx], dtype=bool)
                counts["kept_single_energy_pre_mol"] += int((elens == 1).sum())
                counts["kept_merged_energy_pre_mol"] += int((elens >= 2).sum())
            else:
                counts["dropped_multi_energy"] += int((elens >= 2).sum())
                single = elens == 1
                df = df[single].copy()
                df["energy"] = np.array([parsed_e[i][0] for i in np.flatnonzero(single)], dtype=np.float64)
                df["is_merged"] = np.zeros(len(df), dtype=bool)
                counts["kept_single_energy_pre_mol"] += len(df)
            parts.append(df)

        df = pd.concat(parts, ignore_index=True)
        del parts
        V3.log(
            f"[v3 {polarity}]   clean rows pre-mol: {len(df):,} "
            f"(1-CE={counts['kept_single_energy_pre_mol']:,}, merged={counts['kept_merged_energy_pre_mol']:,})"
        )

        V3.log(f"[v3 {polarity}] Step 3/6: Strict simulable_smiles, isotope rejection, tautomer-canonical IK14 & chemical classes...")
        uniq_sm = sorted(df["normalized_smiles"].dropna().unique().tolist())
        meta_map = compute_mol_metadata_v3(uniq_sm, processes=processes)
        fb = (False, "missing", None, 0, None, None, None, 0.0, False, False, False, False, False, False, 0)
        mrows = [meta_map.get(s, fb) for s in df["normalized_smiles"].tolist()]

        ok_arr = np.array([r[0] for r in mrows], dtype=bool)
        reasons = [r[1] for r in mrows]
        counts["dropped_isotope_labeled"] = int(sum(1 for x in reasons if x == "isotope_labeled"))
        counts["dropped_charged_or_unsimulatable"] = int((~ok_arr).sum() - counts["dropped_isotope_labeled"])

        df["glacier_smiles"] = [r[2] for r in mrows]
        df["heavy_atoms"] = np.array([r[3] for r in mrows], dtype=np.int16)
        df["glacier_formula"] = [r[4] for r in mrows]
        df["rdkit_inchikey14"] = [r[5] for r in mrows]
        df["tautomer_inchikey14"] = [r[6] for r in mrows]
        df["exact_mw"] = np.array([r[7] for r in mrows], dtype=np.float32)
        df["is_high_mw"] = np.array([r[8] for r in mrows], dtype=bool)
        df["cho_only"] = np.array([r[9] for r in mrows], dtype=bool)
        df["is_glycoside"] = np.array([r[10] for r in mrows], dtype=bool)
        df["is_steroid_terpene"] = np.array([r[11] for r in mrows], dtype=bool)
        df["is_lipid"] = np.array([r[12] for r in mrows], dtype=bool)
        df["is_flavonoid"] = np.array([r[13] for r in mrows], dtype=bool)
        df["formal_charge"] = np.array([r[14] for r in mrows], dtype=np.int8)

        df = df[ok_arr].reset_index(drop=True)

        # Strict exclusion on molecule_key[:14], inchikey14[:14], rdkit_inchikey14[:14], AND tautomer_inchikey14[:14]!
        mk14 = df["molecule_key"].astype(str).str.slice(0, 14)
        ik14 = df["inchikey14"].astype(str).str.slice(0, 14)
        rik14 = df["rdkit_inchikey14"].astype(str).str.slice(0, 14)
        tik14 = df["tautomer_inchikey14"].astype(str).str.slice(0, 14)
        is_excl = mk14.isin(excluded_blocks) | ik14.isin(excluded_blocks) | rik14.isin(excluded_blocks) | tik14.isin(excluded_blocks)
        counts["dropped_mandatory_exclusions_rows"] = int(is_excl.sum())
        counts["dropped_mandatory_exclusions_mols"] = int(df.loc[is_excl, "molecule_key"].nunique())
        df = df[~is_excl].reset_index(drop=True)
        V3.log(f"[v3 {polarity}]   after molecule & exclusion checks: {len(df):,} rows, {df['molecule_key'].nunique():,} molecules")

        V3.log(
            f"[v3 {polarity}] Step 4/6: Extracting cleaned peaks "
            f"(preserve_adduct_ions={preserve_adduct_ions}, pluskal_cl_filter={filter_pluskal_contaminant and polarity == 'negative'})..."
        )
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
        contam_flagged_spectra = contam_removed_peaks = 0

        for i, (mz, it, pmz, ad, lib) in enumerate(zip(mzs_col, its_col, pmz_col, add_col, lib_col)):
            mz_use, it_use = mz, it
            n_rem = 0
            if polarity == "negative":
                mz_clean, it_clean, n_hit = NEG_C.filter_pluskal_cl_contaminant(mz, it, lib, ad)
                if n_hit > 0:
                    contam_flagged_spectra += 1
                    if filter_pluskal_contaminant:
                        mz_use, it_use = mz_clean, it_clean
                        n_rem = n_hit
                        contam_removed_peaks += n_hit
            res = V3.full_peaks_v3(mz_use, it_use, float(pmz), ad, preserve_adduct_ions=preserve_adduct_ions)
            if res is None:
                continue
            _, fmz, _, fit = res
            n_full = len(fmz)
            tcut = V3.term_cut_v3(float(pmz), ad, preserve_adduct_ions=preserve_adduct_ions)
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
            counts["pluskal_cl_contaminant_flagged_spectra"] = int(contam_flagged_spectra)
            counts["pluskal_cl_contaminant_removed_peaks"] = int(contam_removed_peaks)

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

        V3.log(f"[v3 {polarity}] Step 5/6: Excluding locked Gate holdout formulas and drawing whole-formula 2% val + 5 folds...")
        holdout_rows = df["glacier_formula"].isin(holdout_formulas)
        holdout_spill_blocks = (
            set(df.loc[holdout_rows, "molecule_key"].astype(str).str.slice(0, 14))
            | set(df.loc[holdout_rows, "inchikey14"].astype(str).str.slice(0, 14))
            | set(df.loc[holdout_rows, "rdkit_inchikey14"].astype(str).str.slice(0, 14))
            | set(df.loc[holdout_rows, "tautomer_inchikey14"].astype(str).str.slice(0, 14))
        )
        in_holdout_spill = (
            holdout_rows
            | df["molecule_key"].astype(str).str.slice(0, 14).isin(holdout_spill_blocks)
            | df["inchikey14"].astype(str).str.slice(0, 14).isin(holdout_spill_blocks)
            | df["rdkit_inchikey14"].astype(str).str.slice(0, 14).isin(holdout_spill_blocks)
            | df["tautomer_inchikey14"].astype(str).str.slice(0, 14).isin(holdout_spill_blocks)
        )
        counts["dropped_locked_gate_holdout_formula_rows"] = int(in_holdout_spill.sum())
        counts["dropped_locked_gate_holdout_formula_mols"] = int(df.loc[in_holdout_spill, "molecule_key"].nunique())

        keep_mask = (~in_holdout_spill).to_numpy()
        keep_pos = np.flatnonzero(keep_mask)
        if len(keep_pos) < len(df):
            df = df.iloc[keep_pos].reset_index(drop=True)
            new_mz_parts, new_it_parts = [], []
            new_off = [0]
            for old_i in keep_pos:
                a, b = int(all_offsets[old_i]), int(all_offsets[old_i + 1])
                new_mz_parts.append(all_peaks_mz[a:b])
                new_it_parts.append(all_peaks_it[a:b])
                new_off.append(new_off[-1] + (b - a))
            all_peaks_mz = np.concatenate(new_mz_parts) if new_mz_parts else np.zeros(0, dtype=np.float64)
            all_peaks_it = np.concatenate(new_it_parts) if new_it_parts else np.zeros(0, dtype=np.float32)
            all_offsets = np.array(new_off, dtype=np.int64)

        # Whole-formula 2% val split (strictly disjoint in formula and all 14-char blocks, iterated to fixed point)
        rem_forms = sorted(df["glacier_formula"].unique().tolist())
        rng_v = np.random.default_rng(seed_val)
        n_val_f = max(1, int(round(len(rem_forms) * VAL_FRACTION)))
        val_forms = set(rng_v.choice(rem_forms, size=n_val_f, replace=False).tolist())
        is_val = df["glacier_formula"].isin(val_forms)
        mk_s = df["molecule_key"].astype(str).str.slice(0, 14)
        ik_s = df["inchikey14"].astype(str).str.slice(0, 14)
        rik_s = df["rdkit_inchikey14"].astype(str).str.slice(0, 14)
        tik_s = df["tautomer_inchikey14"].astype(str).str.slice(0, 14)
        while True:
            val_blocks = set(mk_s[is_val]) | set(ik_s[is_val]) | set(rik_s[is_val]) | set(tik_s[is_val])
            spill_to_val = (~is_val) & (
                mk_s.isin(val_blocks) | ik_s.isin(val_blocks) | rik_s.isin(val_blocks) | tik_s.isin(val_blocks)
            )
            if not spill_to_val.any():
                break
            val_forms |= set(df.loc[spill_to_val, "glacier_formula"].unique().tolist())
            is_val = df["glacier_formula"].isin(val_forms)

        df["split"] = np.where(is_val, "val", "train")
        tr_forms = sorted(df.loc[~is_val, "glacier_formula"].unique().tolist())
        rng_f = np.random.default_rng(seed_folds)
        perm_f = rng_f.permutation(len(tr_forms))
        form_to_fold = {tr_forms[idx]: int(rank % 5) for rank, idx in enumerate(perm_f)}
        df["fold"] = np.where(is_val, -1, df["glacier_formula"].map(form_to_fold).fillna(-1)).astype(np.int8)

        V3.log(f"[v3 {polarity}] Step 6/6: Writing table + running hardened zero-leakage audit...")
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_dir / "spectra.parquet", compression="zstd")
        np.save(out_dir / "peaks_mz.npy", all_peaks_mz)
        np.save(out_dir / "peaks_it.npy", all_peaks_it)
        np.save(out_dir / "offsets.npy", all_offsets)
        V3.write_json(
            {
                "polarity": polarity,
                "excluded_blocks": len(excluded_blocks),
                "holdout_formulas": len(holdout_formulas),
                "holdout_formulas_list": sorted(holdout_formulas),
                "meta": excl_meta,
            },
            out_dir / "exclusions.json",
        )

        audit = V3.audit_glacier_v3_leakage(out_dir, None, polarity, recompute_rdkit_ik14=True)
        by_adduct = {
            ad: {
                "rows": int((df["adduct"] == ad).sum()),
                "mols": int(df.loc[df["adduct"] == ad, "molecule_key"].nunique()),
                "train_rows": int(((df["adduct"] == ad) & (df["split"] == "train")).sum()),
                "val_rows": int(((df["adduct"] == ad) & (df["split"] == "val")).sum()),
                "merged_rows": int(((df["adduct"] == ad) & df["is_merged"]).sum()),
                "timstof_rows": int(((df["adduct"] == ad) & (df["instrument_class"] == "timsTOF")).sum()),
            }
            for ad in adduct_tuple
        }
        record = {
            "polarity": polarity,
            "adducts": list(adduct_tuple),
            "include_merged": bool(include_merged),
            "preserve_adduct_ions": bool(preserve_adduct_ions),
            "filter_pluskal_contaminant": bool(filter_pluskal_contaminant),
            "combined_sha256": comb_sha,
            "git_commit": V3.git_commit(),
            "rows_total": int(len(df)),
            "mols_total": int(df["molecule_key"].nunique()),
            "rows_train": int((df["split"] == "train").sum()),
            "rows_val": int((df["split"] == "val").sum()),
            "by_adduct": by_adduct,
            "counts": counts,
            "zero_leakage_audit": audit,
            "seconds": round(time.time() - t0, 1),
        }
        V3.write_json(record, out_dir / "record.json")
        V3.log(
            f"[v3 {polarity}] DONE in {record['seconds']}s: {record['rows_total']:,} rows ({record['mols_total']:,} mols), "
            f"audit={audit}"
        )
        return record


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage multi-adduct GLACIER v3 training tables.")
    ap.add_argument("--polarity", choices=("positive", "negative", "both"), default="both")
    ap.add_argument("--pos-out", default=str(V3.POS_TABLE_DIR))
    ap.add_argument("--neg-out", default=str(V3.NEG_TABLE_DIR))
    ap.add_argument("--processes", type=int, default=min(24, os.cpu_count() or 8))
    ap.add_argument("--no-merged", action="store_true", help="Exclude multi-CE merged spectra (keep single-CE only)")
    ap.add_argument("--strip-ion-loss", action="store_true", help="Legacy ION_LOSS cut (default: preserve native adduct ions)")
    ap.add_argument("--no-pluskal-filter", action="store_true")
    args = ap.parse_args(argv)

    if args.polarity in ("positive", "both"):
        build_polarity_table_v3(
            "positive",
            Path(args.pos_out),
            processes=args.processes,
            include_merged=not args.no_merged,
            preserve_adduct_ions=not args.strip_ion_loss,
        )
    if args.polarity in ("negative", "both"):
        build_polarity_table_v3(
            "negative",
            Path(args.neg_out),
            processes=args.processes,
            include_merged=not args.no_merged,
            preserve_adduct_ions=not args.strip_ion_loss,
            filter_pluskal_contaminant=not args.no_pluskal_filter,
        )


if __name__ == "__main__":
    main()
