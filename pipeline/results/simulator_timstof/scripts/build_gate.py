"""Build Gate evaluation datasets (Groups A, A-CHO, B, C, D), rivals (hard top-50 + random 50 + saved shortlists),
nearest-training-molecule Morgan Tanimoto strata, non-[M+H]+ proxy spectra, and the Colab GPU simulation manifest.

Reads:
  - worktree `build/simulator_timstof/table/{holdout_molecules,training_molecules,record}.parquet/json`
  - main checkout `build/clean/combined.parquet` (for Groups A and A-CHO spectra, incl. Group A merged & A-CHO proxy)
  - main checkout `build/formula_to_isomer/index` (for hard top-50 and random 50 rivals)
  - saved dev shortlists at `../mass-spec-dataset-answer-places-2-to-25/build/answers_at_places_2_to_25/capture/`
  - main checkout `build/evaluation/` (ONLY for the 4 dev datasets B, C, D; NEVER reads CASMI spectra!)

Writes to worktree `build/simulator_timstof/gate/` under `paths.lock()`.

Usage:
  .venv/bin/python -I pipeline/results/simulator_timstof/scripts/build_gate.py [--processes 16]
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

import common as C  # noqa: E402
from pipeline.paths import lock  # noqa: E402

RIVAL_HARD_K = 50
RIVAL_RAND_K = 50
RIVAL_SEED = 20261126
PARITY_N = 200
PARITY_SEED = 20261127
# Cap fingerprint comparisons on gigantic formulas (e.g. >15,000 isomers) with seeded candidate pre-sample?
# Wait: for exact hard top-50, RDKit BulkTanimotoSimilarity on 20k fps takes ~10 ms! Let's compute exact over ALL
# valid isomers of every formula! (Max isomers in index is 43,835 -> ~20 ms!)


def _load_dev_groups(capture_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Groups B (1,334), C (61), and D (601 NP + 589 GNPS) from saved capture + population metadata.

    Returns (mols_df, mh_spectra_df, proxy_spectra_df, shortlist_rivals_df).
    """
    from clean.adducts import norm_adduct
    from clean.instruments import instrument_class
    from pipeline.evaluation import catalog
    from pipeline.glacier._chem import form_from_smi, normalize_smiles

    every = pd.read_parquet(C.ALL_MOLECULES, columns=["source_dataset", "molecule_id", "fold", "trained_on"])
    dev_folds = {"0", "1", "2", "3", "4"}

    mol_rows = []
    mh_rows = []
    proxy_rows = []
    sl_rows = []

    for ds in C.DEV_DATASETS:
        capj = pq.read_table(capture_dir / ds / "candidates.parquet", columns=[
            "molecule_id", "key", "smiles", "formula_key", "rank", "shortlisted", "is_answer", "raw_glacier", "score"
        ]).to_pandas()
        import json
        meta = json.loads((capture_dir / ds / "capture.json").read_text())
        spectra_file = Path(meta["inputs"]["spectra"])
        sp = pd.read_parquet(spectra_file)

        mols_ds = every[every["source_dataset"] == ds].drop_duplicates("molecule_id").set_index("molecule_id")
        mols_ds = mols_ds[mols_ds["fold"].astype(str).isin(dev_folds)]
        mols_ds = mols_ds[~mols_ds["trained_on"].astype(bool)]

        pop = catalog.population(ds).set_index("case_id")
        ans_tbl = catalog.answers(ds)
        plain_by_case = ans_tbl.groupby("case_id")["plain_ik14"].first().to_dict()

        shortlist = capj[capj["shortlisted"] & capj["molecule_id"].isin(mols_ds.index)].copy()
        answers = shortlist[shortlist["is_answer"] & shortlist["raw_glacier"].notna()].copy()
        sp["norm_adduct"] = sp["adduct"].map(norm_adduct)
        mh_sp = sp[sp["norm_adduct"] == "[M+H]+"]
        usable_ids = sorted(set(answers["molecule_id"]).intersection(set(mh_sp["molecule_id"])))
        if not usable_ids:
            continue

        ans_by_id = answers.drop_duplicates("molecule_id").set_index("molecule_id")
        sp_usable = sp[sp["molecule_id"].isin(usable_ids)].copy()
        sl_usable = shortlist[shortlist["molecule_id"].isin(usable_ids)].copy()

        for mid in usable_ids:
            arow = ans_by_id.loc[mid]
            prow = pop.loc[mid]
            in_msg = bool(prow["in_massspecgym_any_split"])
            if in_msg:
                group = "group_d_gnps" if ds == "gnps_timstof_stress" else "group_d_np"
            else:
                group = "group_b" if ds == "gnps_timstof_stress" else "group_c"

            ans_smi = str(arow["smiles"])
            gs = normalize_smiles(ans_smi)
            gf = form_from_smi(gs) if gs else None
            mk = str(arow["key"])[:14]
            ik14 = str(plain_by_case.get(mid, mk))[:14]
            gate_mol_id = f"{group}:{ds}:{mid}"

            mol_rows.append({
                "gate_mol_id": gate_mol_id,
                "group": group,
                "source_dataset": ds,
                "source_molecule_id": str(mid),
                "molecule_key": mk,
                "inchikey14": ik14,
                "answer_smiles": ans_smi,
                "glacier_smiles": gs,
                "glacier_formula": gf,
                "answer_formula_key": int(arow["formula_key"]),
                "in_massspecgym": in_msg,
                "cho_only": C.is_cho_only(gs) if gs else False,
                "is_glycoside": C.is_glycoside(gs) if gs else False,
                "fold": str(mols_ds.loc[mid, "fold"]),
            })

            # Saved shortlist rivals of the answer's formula (excluding answer by competition key, inchikey14, AND glacier_smiles)
            from rdkit import Chem
            ans_rdkit_ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(gs))[:14] if gs else ""
            sub_sl = sl_usable[
                (sl_usable["molecule_id"] == mid)
                & (sl_usable["formula_key"] == arow["formula_key"])
                & (~sl_usable["is_answer"])
            ]
            for _, r in sub_sl.iterrows():
                rk = str(r["key"])[:14]
                if rk == mk or rk == ik14:
                    continue
                rgs = normalize_smiles(str(r["smiles"]))
                if rgs is not None:
                    if gs and rgs == gs:
                        continue
                    rmol = Chem.MolFromSmiles(rgs)
                    rik14 = Chem.MolToInchiKey(rmol)[:14] if rmol is not None else ""
                    if rik14 and rik14 in (mk, ik14, ans_rdkit_ik14):
                        continue
                else:
                    rik14 = ""
                sl_rows.append({
                    "gate_mol_id": gate_mol_id,
                    "group": group,
                    "rival_set": "shortlist",
                    "rival_rank": int(r["rank"]),
                    "rival_key": rk,
                    "rival_inchikey14": rik14,
                    "rival_smiles": str(r["smiles"]),
                    "rival_glacier_smiles": rgs,
                    "tanimoto": float("nan"),
                    "capture_score": float(r["score"]),
                    "capture_raw_glacier": float(r["raw_glacier"]) if pd.notna(r["raw_glacier"]) else float("nan"),
                })

        # Extract [M+H]+ spectra and non-[M+H]+ comparable proxy spectra for usable_ids
        id_to_gate = {r["source_molecule_id"]: (r["gate_mol_id"], r["group"]) for r in mol_rows if r["source_dataset"] == ds}
        for _, srow in sp_usable.iterrows():
            mid = str(srow["molecule_id"])
            gmid, grp = id_to_gate[mid]
            ad = str(srow["norm_adduct"])
            if ad not in C.FAMILY:
                continue
            ic = instrument_class(str(srow["instrument_type"]) if pd.notna(srow["instrument_type"]) else "")
            if ds == "gnps_timstof_stress" or ds in ("enveda_natural_products", "timsbench_plant_standards"):
                ic = "timsTOF"
            if ic not in C.ALLOWED_INSTRUMENTS:
                ic = "QTOF"
            ev = C.parse_valid_energies(srow["collision_energy_ev"])
            rec = {
                "gate_mol_id": gmid,
                "group": grp,
                "spectrum_id": str(srow["spectrum_id"]),
                "adduct": ad,
                "instrument_class": ic,
                "energies": ev,
                "is_merged": len(ev) > 1,
                "precursor_mz": float(srow["precursor_mz"]),
                "ms2_mzs": np.asarray(srow["ms2_mzs"], dtype=np.float64).tolist(),
                "ms2_normalized_intensities": np.asarray(srow["ms2_normalized_intensities"], dtype=np.float64).tolist(),
            }
            if ad == "[M+H]+":
                mh_rows.append(rec)
            else:
                proxy_rows.append(rec)

    return (
        pd.DataFrame(mol_rows),
        pd.DataFrame(mh_rows),
        pd.DataFrame(proxy_rows),
        pd.DataFrame(sl_rows),
    )


def _load_holdout_groups(table_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load Groups A (5,000) and A-CHO (200-250) and all their clean spectra from combined.parquet.

    Includes:
      - Group A: all clean enveda-180 [M+H]+ single-energy (20/40/60 eV) AND merged (20,40,60 eV) spectra.
      - Group A-CHO: all clean high-res [M+H]+ single-energy spectra AND comparable non-[M+H]+ proxy spectra!
    """
    from clean.adducts import norm_adduct

    hm = pd.read_parquet(table_dir / "holdout_molecules.parquet")
    ga_keys = set(hm.loc[hm["split"] == "group_a", "molecule_key"])
    gacho_keys = set(hm.loc[hm["split"] == "group_a_cho", "molecule_key"])
    all_keys = ga_keys | gacho_keys

    mol_rows = []
    key_to_gate = {}
    for _, r in hm.iterrows():
        grp = str(r["split"])
        mk = str(r["molecule_key"])
        gmid = f"{grp}:{mk}"
        key_to_gate[(grp, mk)] = gmid
        mol_rows.append({
            "gate_mol_id": gmid,
            "group": grp,
            "source_dataset": "enveda-180" if grp == "group_a" else "combined_cho",
            "source_molecule_id": mk,
            "molecule_key": mk[:14],
            "inchikey14": str(r["inchikey14"])[:14],
            "answer_smiles": str(r["normalized_smiles"]),
            "glacier_smiles": str(r["glacier_smiles"]),
            "glacier_formula": str(r["glacier_formula"]),
            "answer_formula_key": -1,
            "in_massspecgym": False,
            "cho_only": bool(r["cho_only"]),
            "is_glycoside": bool(r["is_glycoside"]),
            "fold": "holdout",
        })

    cols = [
        "observation_key",
        "ingest_lib",
        "molecule_key",
        "adduct",
        "instrument_class",
        "activation",
        "label_flags",
        "collision_energy_ev",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    pf = pq.ParquetFile(C.COMBINED)
    mh_rows = []
    proxy_rows = []
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        df = df[df["molecule_key"].isin(all_keys)].copy()
        if df.empty:
            continue
        df = df[~df["label_flags"].map(C.has_bad_flag)]
        df = df[df["instrument_class"].isin(C.ALLOWED_INSTRUMENTS) & df["activation"].isin(("CID", "HCD"))]
        for _, r in df.iterrows():
            mk = str(r["molecule_key"])
            ad = norm_adduct(str(r["adduct"]))
            if ad not in C.FAMILY:
                continue
            ev = C.parse_valid_energies(r["collision_energy_ev"])
            if mk in ga_keys:
                # Group A: enveda-180 [M+H]+ single-energy (20/40/60) AND merged (20,40,60)
                if r["ingest_lib"] != "enveda-180" or ad != "[M+H]+":
                    continue
                if not ev:
                    continue
                if len(ev) > 1 and set(ev) != {20.0, 40.0, 60.0}:
                    continue
                mh_rows.append({
                    "gate_mol_id": key_to_gate[("group_a", mk)],
                    "group": "group_a",
                    "spectrum_id": str(r["observation_key"]),
                    "adduct": ad,
                    "instrument_class": "timsTOF",
                    "energies": ev,
                    "is_merged": len(ev) > 1,
                    "precursor_mz": float(r["precursor_mz"]),
                    "ms2_mzs": np.asarray(r["ms2_mzs"], dtype=np.float64).tolist(),
                    "ms2_normalized_intensities": np.asarray(r["ms2_normalized_intensities"], dtype=np.float64).tolist(),
                })
            elif mk in gacho_keys:
                # Group A-CHO: single-energy [M+H]+ spectra + comparable non-[M+H]+ proxy spectra (with or without energy)
                if ad == "[M+H]+":
                    if len(ev) != 1:
                        continue
                    mh_rows.append({
                        "gate_mol_id": key_to_gate[("group_a_cho", mk)],
                        "group": "group_a_cho",
                        "spectrum_id": str(r["observation_key"]),
                        "adduct": ad,
                        "instrument_class": str(r["instrument_class"]),
                        "energies": ev,
                        "is_merged": False,
                        "precursor_mz": float(r["precursor_mz"]),
                        "ms2_mzs": np.asarray(r["ms2_mzs"], dtype=np.float64).tolist(),
                        "ms2_normalized_intensities": np.asarray(r["ms2_normalized_intensities"], dtype=np.float64).tolist(),
                    })
                else:
                    # Comparable non-[M+H]+ proxy spectrum
                    if len(ev) > 1:
                        continue
                    proxy_rows.append({
                        "gate_mol_id": key_to_gate[("group_a_cho", mk)],
                        "group": "group_a_cho",
                        "spectrum_id": str(r["observation_key"]),
                        "adduct": ad,
                        "instrument_class": str(r["instrument_class"]),
                        "energies": ev,
                        "is_merged": False,
                        "precursor_mz": float(r["precursor_mz"]),
                        "ms2_mzs": np.asarray(r["ms2_mzs"], dtype=np.float64).tolist(),
                        "ms2_normalized_intensities": np.asarray(r["ms2_normalized_intensities"], dtype=np.float64).tolist(),
                    })

    return pd.DataFrame(mol_rows), pd.DataFrame(mh_rows), pd.DataFrame(proxy_rows)


# ------------------------------------------------------------------------------------------------ isomer-index rivals


def _rival_worker(tasks: list[tuple]) -> list[dict]:
    """Worker: for a batch of formulas, query isomer index and pick hard top-50 + random 50 rivals per answer."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    from pipeline.formula.rules import pack_keys, parse_formula
    from pipeline.formula_to_isomer.lookup import Index
    from pipeline.glacier._chem import normalize_smiles

    RDLogger.DisableLog("rdApp.*")
    ix = Index(C.ISOMER_INDEX)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    out_rows = []
    for formula, mols in tasks:
        try:
            counts = parse_formula(formula)
            if counts is None:
                continue
            fk = int(pack_keys(counts)[0])
        except Exception:  # noqa: BLE001
            continue
        tbl = ix.entries(fk)
        if tbl.num_rows == 0:
            continue
        keys_col = tbl.column("key").to_pylist()
        smis_col = tbl.column("smiles").to_pylist()
        chg_col = tbl.column("charge").to_pylist()

        # Filter to neutral, GLACIER-simulatable (<=100 heavy atoms, valid elements), deduplicated by (key, glacier_smiles)
        cand_keys = []
        cand_smis = []
        cand_gs = []
        cand_ik14 = []
        cand_fps = []
        seen_gs = set()
        for k, s, chg in zip(keys_col, smis_col, chg_col):
            if chg != 0:
                continue
            gs = normalize_smiles(s)
            if gs is None or gs in seen_gs:
                continue
            mol = Chem.MolFromSmiles(gs)
            if mol is None or Chem.GetFormalCharge(mol) != 0:
                continue
            seen_gs.add(gs)
            cand_keys.append(str(k)[:14])
            cand_smis.append(s)
            cand_gs.append(gs)
            # Plain InChIKey14 computed lazily ONLY for collision-check candidates or on selected rivals?
            # Even better: compute MolToInchiKey for all candidates only if <=2000, else check competition_key AND verify plain InChIKey14 on top/random picks!
            cand_ik14.append(None)
            cand_fps.append(gen.GetFingerprint(mol))

        if not cand_fps:
            continue

        def get_ik14(idx: int) -> str:
            v = cand_ik14[idx]
            if v is None:
                v = Chem.MolToInchiKey(Chem.MolFromSmiles(cand_gs[idx]))[:14]
                cand_ik14[idx] = v
            return v

        for gate_mol_id, group, ans_mk, ans_ik14, ans_gs in mols:
            ans_mol = Chem.MolFromSmiles(ans_gs) if ans_gs else None
            if ans_mol is None:
                continue
            ans_fp = gen.GetFingerprint(ans_mol)
            sims = np.asarray(DataStructs.BulkTanimotoSimilarity(ans_fp, cand_fps), dtype=np.float64)

            # Exclude the answer by competition key, plain inchikey14, AND canonical glacier_smiles
            def is_answer_idx(idx: int) -> bool:
                if cand_gs[idx] == ans_gs or cand_keys[idx] == ans_mk or cand_keys[idx] == ans_ik14:
                    return True
                # If Tanimoto == 1.0 or selected, verify plain InChIKey14 explicitly so no tautomer/stereo duplicate slips in
                if sims[idx] >= 0.999999:
                    ik = get_ik14(idx)
                    if ik == ans_ik14 or ik == ans_mk:
                        return True
                return False

            # Hard top-50 rivals by Morgan Tanimoto (exact deterministic tie-break by key then smiles)
            order = np.lexsort((np.array(cand_gs, dtype=object), np.array(cand_keys, dtype=object), -sims))
            hard_picked = []
            for idx in order:
                idx = int(idx)
                if is_answer_idx(idx):
                    continue
                ik = get_ik14(idx)
                if ik == ans_ik14 or ik == ans_mk:
                    continue
                hard_picked.append((idx, float(sims[idx]), ik))
                if len(hard_picked) >= RIVAL_HARD_K:
                    break

            for rank_i, (idx, tan, ik) in enumerate(hard_picked, start=1):
                out_rows.append({
                    "gate_mol_id": gate_mol_id,
                    "group": group,
                    "rival_set": "hard",
                    "rival_rank": rank_i,
                    "rival_key": cand_keys[idx],
                    "rival_inchikey14": ik,
                    "rival_smiles": cand_smis[idx],
                    "rival_glacier_smiles": cand_gs[idx],
                    "tanimoto": tan,
                })

            # Random 50 rivals (seeded deterministically per gate_mol_id)
            seed_i = int.from_bytes(
                np.uint64(RIVAL_SEED).tobytes() + gate_mol_id.encode("utf-8"), "little"
            ) % (2**32 - 1)
            rng = np.random.default_rng(seed_i)
            perm = rng.permutation(len(cand_fps))
            rand_picked = []
            for idx in perm:
                idx = int(idx)
                if is_answer_idx(idx):
                    continue
                ik = get_ik14(idx)
                if ik == ans_ik14 or ik == ans_mk:
                    continue
                rand_picked.append((idx, float(sims[idx]), ik))
                if len(rand_picked) >= RIVAL_RAND_K:
                    break

            for rank_i, (idx, tan, ik) in enumerate(rand_picked, start=1):
                out_rows.append({
                    "gate_mol_id": gate_mol_id,
                    "group": group,
                    "rival_set": "random",
                    "rival_rank": rank_i,
                    "rival_key": cand_keys[idx],
                    "rival_inchikey14": ik,
                    "rival_smiles": cand_smis[idx],
                    "rival_glacier_smiles": cand_gs[idx],
                    "tanimoto": tan,
                })
    return out_rows


# ------------------------------------------------------------------------------------------------ nearest-train Tanimoto


def _fps_to_packed_uint8(smiles_list: list[str], processes: int) -> np.ndarray:
    """Compute 2048-bit Morgan fingerprints packed into uint8 [N, 256] across workers."""
    chunk = max(1, (len(smiles_list) + processes * 4 - 1) // (processes * 4))
    chunks = [smiles_list[i : i + chunk] for i in range(0, len(smiles_list), chunk)]
    if processes <= 1 or len(chunks) == 1:
        parts = [_pack_fp_chunk(ch) for ch in chunks]
    else:
        with get_context("spawn").Pool(processes) as pool:
            parts = list(pool.imap(_pack_fp_chunk, chunks, chunksize=1))
    return np.vstack(parts) if parts else np.zeros((0, 256), dtype=np.uint8)


def _pack_fp_chunk(smiles_chunk: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles_chunk), 256), dtype=np.uint8)
    for i, s in enumerate(smiles_chunk):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
        if m is None:
            continue
        arr = gen.GetFingerprintAsNumPy(m)
        out[i] = np.packbits(arr)
    return out


_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def nearest_train_tanimoto(gate_smiles: list[str], train_smiles: list[str], processes: int) -> np.ndarray:
    """Exact max Morgan Tanimoto similarity of each gate molecule to the entire training set using fast BLAS/popcount."""
    C.log(f"  computing Morgan fingerprints for {len(train_smiles):,} train and {len(gate_smiles):,} gate molecules...")
    tr_pack = _fps_to_packed_uint8(train_smiles, processes=processes)
    gt_pack = _fps_to_packed_uint8(gate_smiles, processes=processes)
    if len(tr_pack) == 0 or len(gt_pack) == 0:
        return np.full(len(gate_smiles), np.nan, dtype=np.float32)

    # Unpack into float32 in chunks and use SGEMM (BLIS/OpenBLAS on 32 cores!) -> exact intersection counts in ~5 seconds!
    tr_counts = _POPCNT_LUT[tr_pack].sum(axis=1).astype(np.float32)
    gt_counts = _POPCNT_LUT[gt_pack].sum(axis=1).astype(np.float32)
    gt_bits = np.unpackbits(gt_pack, axis=1).astype(np.float32)  # [G, 2048]
    max_tan = np.zeros(len(gate_smiles), dtype=np.float32)
    block = 16384
    for start in range(0, len(tr_pack), block):
        tr_b = np.unpackbits(tr_pack[start : start + block], axis=1).astype(np.float32)  # [B, 2048]
        inter = gt_bits @ tr_b.T  # [G, B]
        denom = gt_counts[:, None] + tr_counts[None, start : start + block] - inter
        tan = np.where(denom > 0, inter / np.maximum(denom, 1.0), 0.0)
        np.maximum(max_tan, tan.max(axis=1), out=max_tan)
    max_tan[gt_counts == 0] = np.nan
    return max_tan


# ------------------------------------------------------------------------------------------------ simulation manifest


def build_sim_manifest(
    mols_df: pd.DataFrame,
    mh_df: pd.DataFrame,
    proxy_df: pd.DataFrame,
    rivals_df: pd.DataFrame,
    sl_df: pd.DataFrame,
) -> pd.DataFrame:
    """Enumerate deduplicated (glacier_smiles, energy, instrument_tag) simulation jobs for BOTH baseline & candidate.

    Instrument tags:
      - `QTOF`: used for baseline on Group A, Group B, and timsTOF rows of Group C/D, AND both models on QTOF rows.
      - `Orbitrap`: used for both models on Orbitrap rows (Groups A-CHO, C, D).
      - `timsTOF`: used for candidate model on Groups A, B, and timsTOF rows of Group C/D.
    Each job row records `(glacier_smiles, energy, instrument)` so the batched GPU runner simulates each unique triple
    exactly once!
    """
    # Map gate_mol_id -> set of unique glacier_smiles (answer + hard rivals + random rivals + shortlist rivals)
    smis_by_mol: dict[str, set[str]] = {}
    for gmid, gs in zip(mols_df["gate_mol_id"], mols_df["glacier_smiles"]):
        if isinstance(gs, str) and gs:
            smis_by_mol.setdefault(gmid, set()).add(gs)
    for df_r in (rivals_df, sl_df):
        if len(df_r) == 0:
            continue
        for gmid, gs in zip(df_r["gate_mol_id"], df_r["rival_glacier_smiles"]):
            if isinstance(gs, str) and gs:
                smis_by_mol.setdefault(gmid, set()).add(gs)

    # Determine required (energy, instrument) settings per gate_mol_id per Section 7 rules:
    # - Group A: 20, 40, 60 (covers single-energy + merged) AND 35 eV, on QTOF (baseline) and timsTOF (new)
    # - Group A-CHO: each spectrum's matched instrument (Orbitrap/QTOF/timsTOF) at own energy AND 35 eV
    # - Group B: 35 eV on QTOF (baseline; NEVER NaN!) and 35 eV on timsTOF (new)
    # - Group C & D: matched instrument at own energy (fallback 35 eV) + 35 eV QTOF (and 35 eV timsTOF for timsTOF NPs/GNPS)
    settings_by_mol: dict[str, dict[tuple[float, str], list[bool]]] = {}

    def add_setting(gmid: str, energy: float, inst: str, need_base: bool, need_cand: bool) -> None:
        m = settings_by_mol.setdefault(gmid, {})
        key = (float(energy), inst)
        prev = m.get(key)
        if prev is None:
            m[key] = [need_base, need_cand]
        else:
            prev[0] = prev[0] or need_base
            prev[1] = prev[1] or need_cand

    def add_pair(gmid: str, energy: float, inst: str) -> None:
        if inst == "timsTOF":
            add_setting(gmid, energy, "QTOF", True, False)
            add_setting(gmid, energy, "timsTOF", False, True)
        else:
            add_setting(gmid, energy, inst, True, True)

    for _, r in mh_df.iterrows():
        gmid, grp, ic, ev = r["gate_mol_id"], r["group"], r["instrument_class"], r["energies"]
        if grp == "group_a":
            if len(ev) == 1:
                add_pair(gmid, float(ev[0]), "timsTOF")
                add_pair(gmid, 35.0, "timsTOF")
            else:
                for e in (20.0, 40.0, 60.0, 35.0):
                    add_pair(gmid, e, "timsTOF")
        elif grp == "group_a_cho":
            for e in ev:
                add_pair(gmid, e, ic)
            add_pair(gmid, 35.0, ic)
        elif grp == "group_b":
            add_pair(gmid, 35.0, "timsTOF")
        else:  # group_c, group_d_np, group_d_gnps
            if ev:
                for e in ev:
                    add_pair(gmid, e, ic)
            add_pair(gmid, 35.0, ic)

    for _, r in proxy_df.iterrows():
        gmid, grp, ic, ev = r["gate_mol_id"], r["group"], r["instrument_class"], r["energies"]
        if grp == "group_b":
            add_pair(gmid, 35.0, "timsTOF")
        else:
            if len(ev) == 1:
                add_pair(gmid, float(ev[0]), ic)
            else:
                add_pair(gmid, 35.0, ic)

    triples: dict[tuple[str, float, str], list[bool]] = {}
    for gmid, settings in settings_by_mol.items():
        smis = smis_by_mol.get(gmid, set())
        for s in smis:
            for (e, inst), (nb, nc) in settings.items():
                key = (s, e, inst)
                prev = triples.get(key)
                if prev is None:
                    triples[key] = [nb, nc]
                else:
                    prev[0] = prev[0] or nb
                    prev[1] = prev[1] or nc

    # Compute heavy_atoms for size-sorted GPU batching
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    uniq_smis = sorted({t[0] for t in triples})
    n_atoms_map = {s: Chem.MolFromSmiles(s).GetNumAtoms() for s in uniq_smis}
    rows = sorted(
        ((s, e, inst, n_atoms_map[s], flags[0], flags[1]) for (s, e, inst), flags in triples.items()),
        key=lambda x: (x[3], x[0], x[2], x[1]),
    )
    return pd.DataFrame(rows, columns=["glacier_smiles", "energy", "instrument", "heavy_atoms", "need_baseline", "need_candidate"])


def build(table_dir: Path, out_dir: Path, capture_dir: Path, processes: int = 16) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        C.log("Step 1/5: Loading Groups A & A-CHO from table holdouts and Groups B, C, D from saved capture...")
        ha_mols, ha_mh, ha_proxy = _load_holdout_groups(table_dir)
        dev_mols, dev_mh, dev_proxy, sl_df = _load_dev_groups(capture_dir)

        mols_df = pd.concat([ha_mols, dev_mols], ignore_index=True)
        mh_df = pd.concat([ha_mh, dev_mh], ignore_index=True)
        proxy_df = pd.concat([ha_proxy, dev_proxy], ignore_index=True) if (len(ha_proxy) or len(dev_proxy)) else pd.DataFrame(
            columns=mh_df.columns
        )
        C.log(
            f"  gate molecules: {len(mols_df):,} by group={mols_df['group'].value_counts().to_dict()} | "
            f"[M+H]+ spectra={len(mh_df):,} | proxy non-[M+H]+ spectra={len(proxy_df):,}"
        )

        # Verify ZERO leakage between Gate groups A, A-CHO, B, C and training molecules!
        tmols = pd.read_parquet(table_dir / "training_molecules.parquet", columns=["molecule_key", "inchikey14", "glacier_smiles", "glacier_formula"])
        tr_blocks = set(tmols["molecule_key"].str.slice(0, 14)) | set(tmols["inchikey14"].str.slice(0, 14))
        tr_forms = set(tmols["glacier_formula"])
        for grp in ("group_a", "group_a_cho", "group_b", "group_c", "group_d_np", "group_d_gnps"):
            sub = mols_df[mols_df["group"] == grp]
            g_blocks = set(sub["molecule_key"].str.slice(0, 14)) | set(sub["inchikey14"].str.slice(0, 14))
            ov = g_blocks & tr_blocks
            assert not ov, f"LEAKAGE: {grp} shares {len(ov)} molecule/inchikey14 blocks with training set!"
            if grp in ("group_a", "group_a_cho"):
                ov_f = set(sub["glacier_formula"].dropna()) & tr_forms
                assert not ov_f, f"LEAKAGE: {grp} shares {len(ov_f)} formulas with training set!"

        C.log("Step 2/5: Computing nearest-training-molecule Morgan Tanimoto for all gate molecules...")
        train_smis = sorted(tmols["glacier_smiles"].dropna().unique().tolist())
        mols_df["nearest_train_tanimoto"] = nearest_train_tanimoto(
            mols_df["glacier_smiles"].fillna("").tolist(), train_smis, processes=processes
        )

        C.log("Step 3/5: Building hard top-50 and random 50 rivals from build/formula_to_isomer/index...")
        by_form: dict[str, list[tuple]] = {}
        for _, r in mols_df.iterrows():
            f = r["glacier_formula"]
            if not isinstance(f, str) or not f:
                continue
            by_form.setdefault(f, []).append((r["gate_mol_id"], r["group"], r["molecule_key"], r["inchikey14"], r["glacier_smiles"]))
        form_tasks = sorted(by_form.items(), key=lambda x: x[0])
        chunk = max(1, (len(form_tasks) + processes * 8 - 1) // (processes * 8))
        chunks = [form_tasks[i : i + chunk] for i in range(0, len(form_tasks), chunk)]
        rival_rows = []
        if processes <= 1 or len(chunks) == 1:
            for ch in chunks:
                rival_rows.extend(_rival_worker(ch))
        else:
            with get_context("spawn").Pool(processes) as pool:
                for res in pool.imap(_rival_worker, chunks, chunksize=1):
                    rival_rows.extend(res)
        rivals_df = pd.DataFrame(rival_rows)
        C.log(
            f"  isomer-index rivals: {len(rivals_df):,} rows "
            f"(hard={(rivals_df['rival_set'] == 'hard').sum():,}, random={(rivals_df['rival_set'] == 'random').sum():,}) | "
            f"saved capture shortlist rivals: {len(sl_df):,}"
        )

        # Verify zero answer self-inclusion in BOTH isomer-index and saved capture shortlist rivals
        ans_lookup = mols_df.set_index("gate_mol_id")[["molecule_key", "inchikey14", "glacier_smiles"]].to_dict("index")
        for df_chk, label in ((rivals_df, "rivals_index"), (sl_df, "rivals_shortlist")):
            if len(df_chk) == 0:
                continue
            for gmid, rk, rik, rgs in zip(
                df_chk["gate_mol_id"], df_chk["rival_key"], df_chk["rival_inchikey14"], df_chk["rival_glacier_smiles"]
            ):
                a = ans_lookup[gmid]
                assert rk != a["molecule_key"] and rk != a["inchikey14"], f"self rival key in {label} {gmid}"
                if rik:
                    assert rik != a["inchikey14"] and rik != a["molecule_key"], f"self rival ik14 in {label} {gmid}"
                if rgs:
                    assert rgs != a["glacier_smiles"], f"self rival smiles in {label} {gmid}"

        C.log("Step 4/5: Building deduplicated GPU simulation manifest & 200-molecule CPU parity sample...")
        manifest = build_sim_manifest(mols_df, mh_df, proxy_df, rivals_df, sl_df)
        baseline_jobs = manifest[manifest["need_baseline"]]
        cand_jobs = manifest[manifest["need_candidate"]]

        # 200-molecule parity sample stratified across Group A (120), Group A-CHO (30), Group B (35), Group C (15)
        rng = np.random.default_rng(PARITY_SEED)
        parity_parts = []
        for grp, want in (("group_a", 120), ("group_a_cho", 30), ("group_b", 35), ("group_c", 15)):
            sub = mols_df[(mols_df["group"] == grp) & mols_df["glacier_smiles"].notna()].sort_values("gate_mol_id")
            take = min(want, len(sub))
            idx = np.sort(rng.choice(len(sub), take, replace=False)) if take else np.array([], dtype=int)
            for _, r in sub.iloc[idx].iterrows():
                sub_mh = mh_df[mh_df["gate_mol_id"] == r["gate_mol_id"]]
                if grp == "group_a":
                    inst = "timsTOF"
                    # Pick an energy this molecule actually has in mh_df (40 eV preferred, else 35 eV)
                    evs = [e for lst in sub_mh["energies"] for e in lst]
                    en = 40.0 if 40.0 in evs else 35.0
                elif grp == "group_b":
                    inst = "timsTOF"
                    en = 35.0
                else:  # group_a_cho, group_c: use molecule's actual instrument_class from mh_df at 35 eV
                    inst = str(sub_mh["instrument_class"].iloc[0]) if len(sub_mh) else "QTOF"
                    en = 35.0
                parity_parts.append({
                    "gate_mol_id": r["gate_mol_id"],
                    "group": grp,
                    "glacier_smiles": r["glacier_smiles"],
                    "energy": en,
                    "instrument_baseline": "QTOF" if inst == "timsTOF" else inst,
                    "instrument_candidate": inst,
                })
        parity_df = pd.DataFrame(parity_parts)

        # Verify 100% of parity_sample triples exist in BOTH baseline and candidate manifests!
        base_set = set(zip(baseline_jobs["glacier_smiles"], baseline_jobs["energy"], baseline_jobs["instrument"]))
        cand_set = set(zip(cand_jobs["glacier_smiles"], cand_jobs["energy"], cand_jobs["instrument"]))
        for _, pr in parity_df.iterrows():
            kb = (str(pr["glacier_smiles"]), float(pr["energy"]), str(pr["instrument_baseline"]))
            kc = (str(pr["glacier_smiles"]), float(pr["energy"]), str(pr["instrument_candidate"]))
            assert kb in base_set, f"parity baseline triple missing from manifest: {kb}"
            assert kc in cand_set, f"parity candidate triple missing from manifest: {kc}"

        C.log("Step 5/5: Writing gate parquet files and record.json...")
        files = {
            "molecules.parquet": mols_df,
            "spectra_mh.parquet": mh_df,
            "spectra_proxy.parquet": proxy_df,
            "rivals_index.parquet": rivals_df,
            "rivals_shortlist.parquet": sl_df,
            "sim_manifest.parquet": manifest,
            "parity_sample.parquet": parity_df,
        }
        out_meta = {}
        for name, df_w in files.items():
            p = out_dir / name
            pq.write_table(pa.Table.from_pandas(df_w, preserve_index=False), p, compression="zstd")
            out_meta[name] = {
                "path": C.shown(p),
                "rows": int(len(df_w)),
                "bytes": int(p.stat().st_size),
                "sha256": C.sha256_file(p),
            }

        # Group-level summary counts
        grp_summary = {}
        for grp, sub in mols_df.groupby("group"):
            tan = sub["nearest_train_tanimoto"].to_numpy()
            grp_summary[str(grp)] = {
                "molecules": int(len(sub)),
                "mh_spectra": int((mh_df["group"] == grp).sum()),
                "proxy_spectra": int((proxy_df["group"] == grp).sum()) if len(proxy_df) else 0,
                "cho_only": int(sub["cho_only"].sum()),
                "glycosides": int(sub["is_glycoside"].sum()),
                "tan_lt_050": int((tan < 0.50).sum()),
                "tan_lt_040": int((tan < 0.40).sum()),
                "median_nearest_train_tanimoto": round(float(np.nanmedian(tan)), 4) if len(tan) else None,
            }

        rec = {
            "what": "Stage 0 / Stage 1 gate evaluation datasets, rivals, strata and simulation manifest",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": C.git_commit(),
            "inputs": {
                "table_record": C.shown(table_dir / "record.json"),
                "isomer_index_record": C.shown(C.ISOMER_INDEX / "record.json"),
                "isomer_index_record_sha256": C.sha256_file(C.ISOMER_INDEX / "record.json"),
                "capture_dir": str(capture_dir),
            },
            "groups": grp_summary,
            "manifest_counts": {
                "total_unique_triples": int(len(manifest)),
                "baseline_unique_triples": int(len(baseline_jobs)),
                "candidate_unique_triples": int(len(cand_jobs)),
                "unique_smiles": int(manifest["glacier_smiles"].nunique()),
                "by_instrument": {str(k): int(v) for k, v in manifest["instrument"].value_counts().items()},
                "by_energy_top10": {str(k): int(v) for k, v in manifest["energy"].value_counts().head(10).items()},
            },
            "outputs": out_meta,
            "seconds": round(time.time() - t0, 1),
        }
        C.write_json(rec, out_dir / "record.json")
        C.log(
            f"Done in {rec['seconds']} s -> {C.shown(out_dir)} | "
            f"baseline sim jobs={len(baseline_jobs):,}, all sim jobs={len(manifest):,}, unique SMILES={manifest['glacier_smiles'].nunique():,}"
        )
        return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--table", default=str(C.TABLE_DIR))
    ap.add_argument("--out", default=str(C.GATE_DIR))
    ap.add_argument("--capture", default=str(C.CAPTURE_DEFAULT))
    ap.add_argument("--processes", type=int, default=min(16, max(1, os.cpu_count() or 4)))
    args = ap.parse_args()
    build(Path(args.table), Path(args.out), Path(args.capture), processes=args.processes)


if __name__ == "__main__":
    main()
