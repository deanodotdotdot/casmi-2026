"""Build the Stage 0 / Stage 1 training table, whole-formula holdouts (Group A, Group A-CHO, 2% val) and folds 0..4.

Reads shared inputs from pipeline.paths.INPUTS (`build/clean/combined.parquet`, exclusion lists,
CASMI 2017/2022 answer keys only — never CASMI spectra — `placeholder_answers.parquet`, MassSpecGym
labels) and writes strictly to this worktree's `build/simulator_timstof/table/` under `paths.lock()`.

Usage:
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/build_table.py [--processes 16]
"""
from __future__ import annotations

import argparse
import hashlib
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

import common as C  # noqa: E402
from pipeline.paths import lock  # noqa: E402

SEED_GROUP_A = 20261122
SEED_GROUP_A_CHO = 20261123
SEED_VAL = 20261124
SEED_FOLDS = 20261125
GROUP_A_TARGET = 5000
GROUP_A_CHO_MIN = 200
GROUP_A_CHO_MAX = 250
GROUP_A_CHO_TARGET = 225
VAL_FRACTION = 0.02


def _read_key_lines(path: Path) -> set[str]:
    out = set()
    for line in path.read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.add(s[:14])
    return out


def load_all_exclusions() -> tuple[set[str], dict]:
    """Collect every excluded 14-char block (both molecule_key and plain inchikey14) + input hashes."""
    from clean.chem import normalize
    from pipeline.evaluation import catalog
    from pipeline.evaluation.identity import load_protected

    sources: dict[str, dict] = {}
    excluded: set[str] = set()

    # 1. Frozen exclude_keys.txt & exclude_alias_keys.txt
    for name in ("exclude_keys.txt", "exclude_alias_keys.txt"):
        p = C.FROZEN / name
        ks = _read_key_lines(p)
        excluded |= ks
        sources[name] = {"path": C.shown(p), "sha256": C.sha256_file(p), "keys": len(ks)}

    # 2. Frozen held-out list final_slice_t1.txt (resolved to keys + aliases)
    prot = load_protected(C.FROZEN)
    prot_keys = {k[:14] for k in prot["keys"] if isinstance(k, str) and k}
    excluded |= prot_keys
    sources["final_slice_t1.txt"] = {
        "path": C.shown(C.FROZEN / "final_slice_t1.txt"),
        "sha256": C.sha256_file(C.FROZEN / "final_slice_t1.txt"),
        "keys": len(prot_keys),
    }

    # 3. CASMI 2022 transfer & CASMI 2017 (answer keys ONLY — never read spectra) + any external_check fold rows across all 6 datasets
    casmi_keys: set[str] = set()
    for ds in C.EXTERNAL_DATASETS:
        ans = catalog.answers(ds)
        p = Path(catalog.entry(ds)["answers"])
        ks = set()
        for col in ("metric_key", "plain_ik14"):
            for v in ans[col].dropna():
                s = str(v).strip()
                if s:
                    ks.add(s[:14])
        casmi_keys |= ks
        sources[f"answers:{ds}"] = {"path": C.shown(p), "sha256": C.sha256_file(p), "keys": len(ks)}
    # Also exclude any external_check fold molecule in any of the 4 dev datasets (shared identity with CASMI)
    ext_extra_keys: set[str] = set()
    for ds in C.DEV_DATASETS:
        pop = catalog.population(ds)
        ext_ids = set(pop.loc[pop["fold"].astype(str) == "external_check", "case_id"])
        if not ext_ids:
            continue
        ans = catalog.answers(ds)
        sub = ans[ans["case_id"].isin(ext_ids)]
        for col in ("metric_key", "plain_ik14"):
            for v in sub[col].dropna():
                s = str(v).strip()
                if s:
                    ext_extra_keys.add(s[:14])
    casmi_keys |= ext_extra_keys
    sources["dev_external_check_fold"] = {"keys": len(ext_extra_keys)}
    excluded |= casmi_keys

    # 4. Never-seen answers of the 4 development evaluation datasets (Groups B, C, D)
    every = pd.read_parquet(C.ALL_MOLECULES, columns=["source_dataset", "molecule_id", "fold", "trained_on"])
    dev_never_seen_keys: set[str] = set()
    for ds in C.DEV_DATASETS:
        ns_ids = set(every[(every["source_dataset"] == ds) & (~every["trained_on"].astype(bool))]["molecule_id"])
        ans = catalog.answers(ds)
        sub = ans[ans["case_id"].isin(ns_ids)]
        for col in ("metric_key", "plain_ik14"):
            for v in sub[col].dropna():
                s = str(v).strip()
                if s:
                    dev_never_seen_keys.add(s[:14])
    excluded |= dev_never_seen_keys
    sources["dev_never_seen_answers"] = {
        "path": C.shown(C.ALL_MOLECULES),
        "sha256": C.sha256_file(C.ALL_MOLECULES),
        "keys": len(dev_never_seen_keys),
    }

    # 5. Placeholder test answers (400 molecules, both molecule_key and plain inchikey14)
    ph = pd.read_parquet(C.PLACEHOLDER)
    ph_keys: set[str] = set()
    for s in ph["smiles"]:
        n = normalize(s)
        if n is None:
            raise SystemExit(f"{C.PLACEHOLDER}: RDKit cannot parse placeholder SMILES {s!r}")
        ph_keys.add(n["molecule_key"][:14])
        ph_keys.add(n["inchikey14"][:14])
    excluded |= ph_keys
    sources["placeholder_answers.parquet"] = {
        "path": C.shown(C.PLACEHOLDER),
        "sha256": C.sha256_file(C.PLACEHOLDER),
        "molecules": int(len(ph)),
        "keys": len(ph_keys),
    }

    return excluded, {"total_excluded_blocks": len(excluded), "sources": sources}


def load_massspecgym_blocks(comb_smiles_to_key: dict[str, str], processes: int) -> tuple[set[str], dict]:
    """Return conservative set of all 14-char blocks (molecule_key and plain inchikey14) in MassSpecGym any split."""
    from clean.chem import normalize_many

    msg = pd.read_csv(C.MSG_LABELS, sep="\t", usecols=["spec", "smiles", "inchikey"])
    split = pd.read_csv(C.MSG_SPLIT, sep="\t")
    msg = msg.merge(split, left_on="spec", right_on="name", how="left", validate="1:1")
    if msg["split"].isna().any():
        raise SystemExit("MassSpecGym labels contain rows without a split")

    blocks: set[str] = set()
    for ik in msg["inchikey"].dropna():
        s = str(ik).strip()
        if len(s) >= 14:
            blocks.add(s[:14])

    known = dict(comb_smiles_to_key)
    if C.MSG_NORM_CACHE.exists():
        cd = pq.read_table(C.MSG_NORM_CACHE).to_pandas()
        for s, mk in zip(cd["s"], cd["molecule_key"]):
            if isinstance(mk, str) and mk:
                known.setdefault(s, mk)

    uniq_sm = sorted(set(msg["smiles"].dropna()))
    missing = [s for s in uniq_sm if s not in known]
    if missing:
        C.log(f"  normalizing {len(missing):,} MassSpecGym SMILES absent from cache")
        norm = normalize_many(missing, processes=processes)
        for s, res in norm.items():
            if res is not None:
                known[s] = res["molecule_key"]
                blocks.add(res["inchikey14"][:14])
    for s in uniq_sm:
        mk = known.get(s)
        if mk:
            blocks.add(mk[:14])

    meta = {
        "labels_path": C.shown(C.MSG_LABELS),
        "labels_sha256": C.sha256_file(C.MSG_LABELS),
        "split_path": C.shown(C.MSG_SPLIT),
        "split_sha256": C.sha256_file(C.MSG_SPLIT),
        "rows": int(len(msg)),
        "unique_smiles": int(len(uniq_sm)),
        "blocks": int(len(blocks)),
    }
    return blocks, meta


def _mol_meta_chunk(smiles_chunk: list[str]) -> list[tuple[str, str | None, int, str | None, bool, bool, int]]:
    """Worker: normalize SMILES for GLACIER and compute heavy_atoms, formula, cho_only, is_glycoside, formal_charge."""
    from rdkit import Chem, RDLogger

    from pipeline.glacier._chem import form_from_smi, normalize_smiles

    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles_chunk:
        gs = normalize_smiles(s)
        if gs is None:
            out.append((s, None, 0, None, False, False, 0))
            continue
        mol = Chem.MolFromSmiles(gs)
        if mol is None:
            out.append((s, None, 0, None, False, False, 0))
            continue
        charge = int(Chem.GetFormalCharge(mol))
        n_heavy = int(mol.GetNumAtoms())
        form = form_from_smi(gs)
        elems = {a.GetSymbol() for a in mol.GetAtoms()}
        cho = bool(elems) and elems <= {"C", "H", "O"}
        glyc = C.is_glycoside(gs)
        out.append((s, gs, n_heavy, form, cho, glyc, charge))
    return out


def compute_mol_metadata(unique_smiles: list[str], processes: int) -> dict[str, tuple]:
    chunk = max(1, (len(unique_smiles) + processes * 8 - 1) // (processes * 8))
    chunks = [unique_smiles[i : i + chunk] for i in range(0, len(unique_smiles), chunk)]
    out = {}
    if processes <= 1 or len(chunks) == 1:
        for ch in chunks:
            for row in _mol_meta_chunk(ch):
                out[row[0]] = row[1:]
    else:
        with get_context("spawn").Pool(processes) as pool:
            for res in pool.imap(_mol_meta_chunk, chunks, chunksize=1):
                for row in res:
                    out[row[0]] = row[1:]
    return out


def draw_whole_formulas_target(
    formula_counts: dict[str, int],
    target: int,
    seed: int,
    lo: int | None = None,
    hi: int | None = None,
) -> tuple[set[str], int]:
    """Draw whole formulas at random (fixed seed) until holding ~`target` molecules (respecting [lo, hi] if set)."""
    forms = sorted(formula_counts.keys())
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(forms))
    picked: set[str] = set()
    total = 0
    for idx in order:
        f = forms[int(idx)]
        cnt = int(formula_counts[f])
        if hi is not None and total + cnt > hi:
            # Skip oversized formula if we still haven't reached lo
            if lo is not None and total < lo:
                continue
            break
        picked.add(f)
        total += cnt
        if total >= target:
            break
    if lo is not None and total < lo:
        raise RuntimeError(f"could not reach minimum {lo} molecules by whole-formula draw (got {total})")
    if hi is not None and total > hi:
        raise RuntimeError(f"whole-formula draw exceeded maximum {hi} (got {total})")
    return picked, total


def assign_balanced_folds(formula_counts: dict[str, int], n_folds: int, seed: int) -> dict[str, int]:
    """Assign each whole formula to a fold in 0..n_folds-1 greedily on a seeded permutation to balance molecule counts."""
    forms = sorted(formula_counts.keys())
    rng = np.random.default_rng(seed)
    perm = [forms[int(i)] for i in rng.permutation(len(forms))]
    # Sort descending by count with seeded permutation as tiebreaker -> near-exact balance
    perm.sort(key=lambda f: -formula_counts[f])
    fold_sizes = [0] * n_folds
    out: dict[str, int] = {}
    for f in perm:
        best_fold = int(np.argmin(fold_sizes))
        out[f] = best_fold
        fold_sizes[best_fold] += int(formula_counts[f])
    return out


def build(out_dir: Path, processes: int = 16) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        C.log("Step 1/6: Loading mandatory exclusions...")
        excluded_blocks, excl_meta = load_all_exclusions()
        C.log(f"  total excluded 14-char blocks: {len(excluded_blocks):,}")

        C.log("Step 2/6: Reading combined.parquet [M+H]+ rows...")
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
        # Also build full smiles -> molecule_key map for MassSpecGym exposure
        smap_tbl = pq.read_table(C.COMBINED, columns=["normalized_smiles", "molecule_key"]).to_pandas().drop_duplicates("normalized_smiles")
        comb_smap = dict(zip(smap_tbl["normalized_smiles"], smap_tbl["molecule_key"]))
        del smap_tbl

        msg_blocks, msg_meta = load_massspecgym_blocks(comb_smap, processes=processes)
        C.log(f"  MassSpecGym conservative 14-char blocks: {len(msg_blocks):,}")

        # Read [M+H]+ rows in row groups to keep peak RAM modest
        mh_parts = []
        counts = {
            "combined_total_rows": int(pf.metadata.num_rows),
            "mh_rows": 0,
            "dropped_bad_label_flag": 0,
            "dropped_instrument_class": 0,
            "dropped_not_beam_cid_hcd": 0,
            "dropped_no_energy": 0,
            "dropped_multi_energy": 0,
            "kept_single_energy_clean_pre_mol": 0,
        }
        for rg in range(pf.metadata.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            df = df[df["adduct"] == "[M+H]+"].copy()
            counts["mh_rows"] += len(df)
            if df.empty:
                continue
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
            mh_parts.append(df)

        df = pd.concat(mh_parts, ignore_index=True)
        del mh_parts
        C.log(f"  clean high-res single-energy [M+H]+ rows before molecule/exclusion checks: {len(df):,}")

        C.log("Step 3/6: Computing GLACIER SMILES, heavy atoms (<=100), formulas, C,H,O and glycoside flags...")
        uniq_sm = sorted(df["normalized_smiles"].dropna().unique().tolist())
        meta_map = compute_mol_metadata(uniq_sm, processes=processes)
        meta_rows = [meta_map.get(s, (None, 0, None, False, False, 0)) for s in df["normalized_smiles"].tolist()]
        df["glacier_smiles"] = [r[0] for r in meta_rows]
        df["heavy_atoms"] = np.array([r[1] for r in meta_rows], dtype=np.int16)
        df["glacier_formula"] = [r[2] for r in meta_rows]
        df["cho_only"] = np.array([r[3] for r in meta_rows], dtype=bool)
        df["is_glycoside"] = np.array([r[4] for r in meta_rows], dtype=bool)
        df["formal_charge"] = np.array([r[5] for r in meta_rows], dtype=np.int8)

        ok_mol = df["glacier_smiles"].notna() & df["glacier_formula"].notna() & (df["formal_charge"] == 0) & (df["heavy_atoms"] <= 100)
        counts["dropped_unsimulatable_or_charged"] = int((~ok_mol).sum())
        df = df[ok_mol].reset_index(drop=True)

        # Check mandatory exclusions by BOTH molecule_key AND inchikey14
        mk14 = df["molecule_key"].astype(str).str.slice(0, 14)
        ik14 = df["inchikey14"].astype(str).str.slice(0, 14)
        is_excl = mk14.isin(excluded_blocks) | ik14.isin(excluded_blocks)
        counts["dropped_mandatory_exclusions_rows"] = int(is_excl.sum())
        counts["dropped_mandatory_exclusions_mols"] = int(df.loc[is_excl, "molecule_key"].nunique())
        df = df[~is_excl].reset_index(drop=True)

        # Conservative MassSpecGym membership
        mk14 = df["molecule_key"].astype(str).str.slice(0, 14)
        ik14 = df["inchikey14"].astype(str).str.slice(0, 14)
        df["in_massspecgym"] = (mk14.isin(msg_blocks) | ik14.isin(msg_blocks)).to_numpy()
        C.log(f"  after molecule & mandatory exclusion checks: {len(df):,} rows, {df['molecule_key'].nunique():,} molecules")

        C.log("Step 4/6: Extracting target peaks (top 100 cleaned peaks <= precursor + 0.05 Da, < 1500 Da)...")
        mzs_col = df["ms2_mzs"].tolist()
        its_col = df["ms2_normalized_intensities"].tolist()
        pmz_col = df["precursor_mz"].to_numpy(dtype=np.float64)
        keep_idx = []
        peak_mz_parts = []
        peak_it_parts = []
        offsets = [0]
        n_full_list = []
        n_frag_list = []
        prec_share_list = []
        for i, (mz, it, pmz) in enumerate(zip(mzs_col, its_col, pmz_col)):
            res = C.full_cleaned_peaks(mz, it, float(pmz))
            if res is None:
                continue
            _, fmz, _, fit = res
            n_full = len(fmz)
            frag_mask = fmz <= (float(pmz) - C.TERM_BELOW_PRECURSOR)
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

        counts["dropped_empty_peaks"] = int(len(df) - len(keep_idx))
        df = df.iloc[keep_idx].drop(columns=["ms2_mzs", "ms2_normalized_intensities"]).reset_index(drop=True)
        df["n_peaks_full"] = np.array(n_full_list, dtype=np.int16)
        df["n_peaks_frag"] = np.array(n_frag_list, dtype=np.int16)
        df["precursor_region_intensity_share"] = np.array(prec_share_list, dtype=np.float32)

        all_peaks_mz = np.concatenate(peak_mz_parts) if peak_mz_parts else np.zeros(0, dtype=np.float64)
        all_peaks_it = np.concatenate(peak_it_parts) if peak_it_parts else np.zeros(0, dtype=np.float32)
        all_offsets = np.array(offsets, dtype=np.int64)
        del peak_mz_parts, peak_it_parts, mzs_col, its_col

        C.log("Step 5/6: Drawing whole-formula holdouts (Group A, Group A-CHO, 2% val) and folds 0..4...")
        # Group A candidates: non-MSG enveda-180 molecules
        ga_cand = df[(df["ingest_lib"] == "enveda-180") & (~df["in_massspecgym"])][
            ["molecule_key", "inchikey14", "glacier_formula"]
        ].drop_duplicates("molecule_key")
        ga_form_counts = ga_cand.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        ga_formulas, ga_cand_n = draw_whole_formulas_target(ga_form_counts, GROUP_A_TARGET, SEED_GROUP_A)
        ga_mol_keys = set(ga_cand[ga_cand["glacier_formula"].isin(ga_formulas)]["molecule_key"])
        # All blocks of any molecule whose formula is in ga_formulas (across all libraries)
        ga_formula_rows = df["glacier_formula"].isin(ga_formulas)
        ga_all_blocks = set(df.loc[ga_formula_rows, "molecule_key"].str.slice(0, 14)) | set(
            df.loc[ga_formula_rows, "inchikey14"].str.slice(0, 14)
        )
        C.log(f"  Group A: {len(ga_formulas):,} formulas, {len(ga_mol_keys):,} enveda-180 molecules (blocks blocked: {len(ga_all_blocks):,})")

        # Group A-CHO candidates: non-MSG C,H,O-only molecules outside Group A formulas/blocks
        cho_mask = (
            df["cho_only"]
            & (~df["in_massspecgym"])
            & (~df["glacier_formula"].isin(ga_formulas))
            & (~df["molecule_key"].str.slice(0, 14).isin(ga_all_blocks))
            & (~df["inchikey14"].str.slice(0, 14).isin(ga_all_blocks))
        )
        gacho_cand = df[cho_mask][["molecule_key", "inchikey14", "glacier_formula"]].drop_duplicates("molecule_key")
        gacho_form_counts = gacho_cand.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        gacho_formulas, gacho_n = draw_whole_formulas_target(
            gacho_form_counts, GROUP_A_CHO_TARGET, SEED_GROUP_A_CHO, lo=GROUP_A_CHO_MIN, hi=GROUP_A_CHO_MAX
        )
        gacho_mol_keys = set(gacho_cand[gacho_cand["glacier_formula"].isin(gacho_formulas)]["molecule_key"])
        gacho_formula_rows = df["glacier_formula"].isin(gacho_formulas)
        gacho_all_blocks = set(df.loc[gacho_formula_rows, "molecule_key"].str.slice(0, 14)) | set(
            df.loc[gacho_formula_rows, "inchikey14"].str.slice(0, 14)
        )
        C.log(
            f"  Group A-CHO: {len(gacho_formulas):,} formulas, {len(gacho_mol_keys):,} C,H,O-only molecules "
            f"(from {len(gacho_cand):,} available unseen C,H,O-only molecules)"
        )

        # Identify rows blocked by gate holdouts (whole formula + molecule_key + inchikey14)
        gate_formulas = ga_formulas | gacho_formulas
        gate_blocks = ga_all_blocks | gacho_all_blocks
        in_ga = df["molecule_key"].isin(ga_mol_keys) & (df["ingest_lib"] == "enveda-180")
        in_gacho = df["molecule_key"].isin(gacho_mol_keys)
        in_gate_spillover = (
            df["glacier_formula"].isin(gate_formulas)
            | df["molecule_key"].str.slice(0, 14).isin(gate_blocks)
            | df["inchikey14"].str.slice(0, 14).isin(gate_blocks)
        )

        # Remaining pool -> train + 2% whole-formula validation
        rem_mask = ~in_gate_spillover
        rem_mols = df.loc[rem_mask, ["molecule_key", "inchikey14", "glacier_formula"]].drop_duplicates("molecule_key")
        rem_form_counts = rem_mols.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        val_target = max(1, int(round(len(rem_mols) * VAL_FRACTION)))
        val_formulas, val_n = draw_whole_formulas_target(rem_form_counts, val_target, SEED_VAL)
        val_formula_rows = rem_mask & df["glacier_formula"].isin(val_formulas)
        val_blocks = set(df.loc[val_formula_rows, "molecule_key"].str.slice(0, 14)) | set(
            df.loc[val_formula_rows, "inchikey14"].str.slice(0, 14)
        )
        # Ensure any molecule sharing a block with val is also kept out of train
        in_val = rem_mask & (
            df["glacier_formula"].isin(val_formulas)
            | df["molecule_key"].str.slice(0, 14).isin(val_blocks)
            | df["inchikey14"].str.slice(0, 14).isin(val_blocks)
        )
        in_train = rem_mask & (~in_val)

        # Assign folds 0..4 by whole formula across train (and -1 for val)
        train_mols = df.loc[in_train, ["molecule_key", "glacier_formula"]].drop_duplicates("molecule_key")
        train_form_counts = train_mols.groupby("glacier_formula")["molecule_key"].nunique().to_dict()
        fold_map = assign_balanced_folds(train_form_counts, 5, SEED_FOLDS)

        # Assign split labels on df
        split_arr = np.full(len(df), "spillover_excluded", dtype=object)
        split_arr[in_train.to_numpy()] = "train"
        split_arr[in_val.to_numpy()] = "val"
        split_arr[in_ga.to_numpy()] = "group_a"
        split_arr[in_gacho.to_numpy()] = "group_a_cho"
        df["split"] = split_arr
        df["fold"] = np.array([fold_map.get(f, -1) if s == "train" else -1 for f, s in zip(df["glacier_formula"], df["split"])], dtype=np.int8)

        # STRICT ZERO-LEAKAGE SELF-AUDIT before writing anything
        C.log("Step 6/6: Running strict zero-leakage assertions and writing artifacts...")
        sets_by_split = {}
        for sp in ("train", "val", "group_a", "group_a_cho"):
            sub = df[df["split"] == sp]
            sets_by_split[sp] = {
                "mk": set(sub["molecule_key"].str.slice(0, 14)),
                "ik": set(sub["inchikey14"].str.slice(0, 14)),
                "all_blocks": set(sub["molecule_key"].str.slice(0, 14)) | set(sub["inchikey14"].str.slice(0, 14)),
                "formulas": set(sub["glacier_formula"]),
            }
        # Assert zero overlap with mandatory exclusions
        for sp, d in sets_by_split.items():
            ov = d["all_blocks"] & excluded_blocks
            assert not ov, f"LEAKAGE: {sp} shares {len(ov)} blocks with mandatory exclusions"
        # Assert pairwise zero block AND zero formula overlap across train, val, group_a, group_a_cho
        split_names = ("train", "val", "group_a", "group_a_cho")
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                a, b = split_names[i], split_names[j]
                ov_b = sets_by_split[a]["all_blocks"] & sets_by_split[b]["all_blocks"]
                ov_f = sets_by_split[a]["formulas"] & sets_by_split[b]["formulas"]
                assert not ov_b, f"LEAKAGE: {a} vs {b} share {len(ov_b)} molecule/inchikey14 blocks"
                assert not ov_f, f"LEAKAGE: {a} vs {b} share {len(ov_f)} formulas"
        # Assert zero formula overlap across train folds 0..4
        train_df = df[df["split"] == "train"]
        fold_forms = [set(train_df.loc[train_df["fold"] == f, "glacier_formula"]) for f in range(5)]
        for i in range(5):
            for j in range(i + 1, 5):
                assert not (fold_forms[i] & fold_forms[j]), f"fold {i} and {j} share formulas"
        # Assert Group A and Group A-CHO are strictly non-MassSpecGym
        assert not df.loc[df["split"] == "group_a", "in_massspecgym"].any(), "Group A has MassSpecGym molecule"
        assert not df.loc[df["split"] == "group_a_cho", "in_massspecgym"].any(), "Group A-CHO has MassSpecGym molecule"

        # Slice ONLY train + val into training table arrays (compact, ready for Colab upload!)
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

        # Write training + val table files
        spectra_path = out_dir / "spectra.parquet"
        pq.write_table(pa.Table.from_pandas(tv_df, preserve_index=False), spectra_path, compression="zstd")
        np.save(out_dir / "peaks_mz.npy", tv_peaks_mz)
        np.save(out_dir / "peaks_it.npy", tv_peaks_it)
        np.save(out_dir / "offsets.npy", tv_offsets)

        # Write complete training molecules list with folds 0..4 (Section 2 handoff requirement!)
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
                libs=("ingest_lib", lambda x: ",".join(sorted(set(x)))),
                instruments=("instrument_class", lambda x: ",".join(sorted(set(x)))),
            )
            .sort_values("molecule_key")
            .reset_index(drop=True)
        )
        tmols_path = out_dir / "training_molecules.parquet"
        pq.write_table(pa.Table.from_pandas(tmols, preserve_index=False), tmols_path, compression="zstd")

        # Write holdout definitions for build_gate.py (Group A and Group A-CHO molecule lists & formulas)
        holdouts_df = df[df["split"].isin(("group_a", "group_a_cho"))].drop_duplicates("molecule_key")[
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
        holdouts_path = out_dir / "holdout_molecules.parquet"
        pq.write_table(pa.Table.from_pandas(holdouts_df, preserve_index=False), holdouts_path, compression="zstd")

        # Save exclusion metadata & holdout formula sets for independent verifier
        C.write_json(
            {
                **excl_meta,
                "group_a_formulas": sorted(ga_formulas),
                "group_a_cho_formulas": sorted(gacho_formulas),
                "val_formulas_count": len(val_formulas),
            },
            out_dir / "exclusions.json",
        )

        # Detailed split breakdown
        split_summary = {}
        for sp in ("train", "val", "group_a", "group_a_cho", "spillover_excluded"):
            sub = df[df["split"] == sp]
            split_summary[sp] = {
                "rows": int(len(sub)),
                "molecules": int(sub["molecule_key"].nunique()),
                "formulas": int(sub["glacier_formula"].nunique()),
                "cho_only_molecules": int(sub.loc[sub["cho_only"], "molecule_key"].nunique()),
                "glycoside_molecules": int(sub.loc[sub["is_glycoside"], "molecule_key"].nunique()),
                "heavy_gt70_molecules": int(sub.loc[sub["heavy_atoms"] > 70, "molecule_key"].nunique()),
                "by_instrument_rows": {k: int(v) for k, v in sub["instrument_class"].value_counts().items()},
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
            "what": "Stage 0 / Stage 1 timsTOF simulator training table, holdouts and folds",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": C.git_commit(),
            "seeds": {
                "group_a": SEED_GROUP_A,
                "group_a_cho": SEED_GROUP_A_CHO,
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
            f"group_a={split_summary['group_a']['molecules']:,} mols, "
            f"group_a_cho={split_summary['group_a_cho']['molecules']:,} mols"
        )
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(C.TABLE_DIR))
    ap.add_argument("--processes", type=int, default=min(16, max(1, os.cpu_count() or 4)))
    args = ap.parse_args()
    build(Path(args.out), processes=args.processes)


if __name__ == "__main__":
    main()
