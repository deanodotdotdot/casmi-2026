"""Build the Locked Negative Gate (neg_group_a, neg_group_a_cho, neg_enveda, neg_public_np),
hard top-50 isomer-index rivals, saved capture shortlist rivals, nearest-training-molecule Morgan Tanimoto,
deduplicated simulation manifest (base_shift, base_neg, candidate), and 200-molecule CPU parity sample.

NEVER reads CASMI 2022 transfer or CASMI 2017 spectra.

Usage:
  .venv/bin/python -I pipeline/results/glacier_neg/scripts/build_neg_gate.py [--processes 16]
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "simulator_timstof" / "scripts"))

import build_gate as POS_BG  # noqa: E402
import neg_common as C  # noqa: E402
from pipeline.paths import lock  # noqa: E402

RIVAL_HARD_K = 50
PARITY_N = 200
PARITY_SEED = 20261134


def _is_gpu_safe_glacier_smiles(gs: str | None) -> bool:
    """Verify SMILES is neutral, <=100 heavy atoms, and max heavy-atom degree < 8 (safe for degree_encoder)."""
    from rdkit import Chem

    if not gs:
        return False
    mol = Chem.MolFromSmiles(gs)
    if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > 100:
        return False
    if Chem.GetFormalCharge(mol) != 0:
        return False
    return all(0 <= (a.GetTotalDegree() - a.GetTotalNumHs()) < 8 for a in mol.GetAtoms())


def _load_dev_neg_groups(capture_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load unseen folds 0..4 negative molecules for neg_enveda and neg_public_np + saved shortlist rivals."""
    from rdkit import Chem, RDLogger

    from clean.adducts import norm_adduct
    from clean.instruments import instrument_class
    from pipeline.evaluation import catalog
    from pipeline.glacier._chem import form_from_smi, normalize_smiles

    RDLogger.DisableLog("rdApp.*")
    every = pd.read_parquet(C.ALL_MOLECULES, columns=["source_dataset", "molecule_id", "fold", "trained_on"])
    dev_folds = {"0", "1", "2", "3", "4"}

    mol_rows = []
    spec_rows = []
    sl_rows = []

    for ds, grp in (("enveda_natural_products", "neg_enveda"), ("public_natural_products", "neg_public_np")):
        capj = pq.read_table(
            capture_dir / ds / "candidates.parquet",
            columns=["molecule_id", "key", "smiles", "formula_key", "rank", "shortlisted", "is_answer", "raw_glacier", "score"],
        ).to_pandas()
        meta = json.loads((capture_dir / ds / "capture.json").read_text())
        sp = pd.read_parquet(Path(meta["inputs"]["spectra"]))
        sp["norm_adduct"] = sp["adduct"].map(norm_adduct)

        mols_ds = every[every["source_dataset"] == ds].drop_duplicates("molecule_id").set_index("molecule_id")
        mols_ds = mols_ds[mols_ds["fold"].astype(str).isin(dev_folds)]
        mols_ds = mols_ds[~mols_ds["trained_on"].astype(bool)]

        pop = catalog.population(ds).set_index("case_id")
        ans_tbl = catalog.answers(ds)
        plain_by_case = ans_tbl.groupby("case_id")["plain_ik14"].first().to_dict()

        shortlist = capj[capj["shortlisted"] & capj["molecule_id"].isin(mols_ds.index)].copy()
        answers = shortlist[shortlist["is_answer"]].copy()
        neg_sp = sp[sp["norm_adduct"].isin(C.NEG_ADDUCT_SET)].copy()

        # Keep molecules that have >=1 negative spectrum with usable fragment peaks (term_peaks not None)
        usable_spec_ids = set()
        for mid, mzs, its, pmz, ad in zip(
            neg_sp["molecule_id"], neg_sp["ms2_mzs"], neg_sp["ms2_normalized_intensities"], neg_sp["precursor_mz"], neg_sp["norm_adduct"]
        ):
            if C.neg_term_peaks(mzs, its, float(pmz), str(ad)) is not None:
                usable_spec_ids.add(str(mid))

        usable_ids = sorted(set(answers["molecule_id"]).intersection(usable_spec_ids))
        ans_by_id = answers.drop_duplicates("molecule_id").set_index("molecule_id")
        sp_usable = neg_sp[neg_sp["molecule_id"].isin(usable_ids)].copy()
        sl_usable = shortlist[shortlist["molecule_id"].isin(usable_ids)].copy()

        kept_ids = {}
        for mid in usable_ids:
            arow = ans_by_id.loc[mid]
            prow = pop.loc[mid]
            ans_smi = str(arow["smiles"])
            gs = normalize_smiles(ans_smi)
            if not _is_gpu_safe_glacier_smiles(gs):
                continue
            gf = form_from_smi(gs)
            if not gf:
                continue
            mk = str(arow["key"])[:14]
            ik14 = str(plain_by_case.get(mid, mk))[:14]
            gmid = f"{grp}:{ds}:{mid}"
            kept_ids[str(mid)] = gmid
            mol_rows.append({
                "gate_mol_id": gmid,
                "group": grp,
                "source_dataset": ds,
                "source_molecule_id": str(mid),
                "molecule_key": mk,
                "inchikey14": ik14,
                "answer_smiles": ans_smi,
                "glacier_smiles": gs,
                "glacier_formula": gf,
                "answer_formula_key": int(arow["formula_key"]),
                "in_massspecgym": bool(prow["in_massspecgym_any_split"]),
                "cho_only": C.is_cho_only(gs),
                "is_glycoside": C.is_glycoside(gs),
                "fold": str(mols_ds.loc[mid, "fold"]),
            })

            ans_rdkit_ik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(gs))[:14]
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
                if not _is_gpu_safe_glacier_smiles(rgs):
                    rgs = None
                if rgs is not None:
                    if rgs == gs:
                        continue
                    rik14 = Chem.MolToInchiKey(Chem.MolFromSmiles(rgs))[:14]
                    if rik14 in (mk, ik14, ans_rdkit_ik14):
                        continue
                else:
                    rik14 = ""
                sl_rows.append({
                    "gate_mol_id": gmid,
                    "group": grp,
                    "rival_set": "shortlist",
                    "rival_rank": int(r["rank"]),
                    "rival_key": rk,
                    "rival_inchikey14": rik14,
                    "rival_smiles": str(r["smiles"]),
                    "rival_glacier_smiles": rgs,
                    "tanimoto": float("nan"),
                    "capture_score": float(r["score"]),
                })

        for _, srow in sp_usable.iterrows():
            mid = str(srow["molecule_id"])
            if mid not in kept_ids:
                continue
            gmid = kept_ids[mid]
            ad = str(srow["norm_adduct"])
            if C.neg_term_peaks(srow["ms2_mzs"], srow["ms2_normalized_intensities"], float(srow["precursor_mz"]), ad) is None:
                continue
            ic = instrument_class(str(srow["instrument_type"]) if pd.notna(srow["instrument_type"]) else "")
            if ds == "enveda_natural_products":
                ic = "timsTOF"
            if ic not in C.ALLOWED_INSTRUMENTS:
                ic = "QTOF"
            ev = C.parse_valid_energies(srow["collision_energy_ev"])
            spec_rows.append({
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
            })

    return pd.DataFrame(mol_rows), pd.DataFrame(spec_rows), pd.DataFrame(sl_rows)


def _load_holdout_neg_groups(table_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load neg_group_a (~2,000) and neg_group_a_cho (~225) and their clean negative spectra from combined.parquet."""
    hm = pd.read_parquet(table_dir / "holdout_molecules.parquet")
    ga_keys = set(hm.loc[hm["split"] == "neg_group_a", "molecule_key"])
    gacho_keys = set(hm.loc[hm["split"] == "neg_group_a_cho", "molecule_key"])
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
            "source_dataset": "enveda-180" if grp == "neg_group_a" else "combined_cho_neg",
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
    spec_rows = []
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        df = df[df["molecule_key"].isin(all_keys) & df["adduct"].isin(C.NEG_ADDUCT_SET)].copy()
        if df.empty:
            continue
        df = df[~df["label_flags"].map(C.has_bad_flag)]
        df = df[df["instrument_class"].isin(C.ALLOWED_INSTRUMENTS) & df["activation"].isin(("CID", "HCD"))]
        for _, r in df.iterrows():
            mk = str(r["molecule_key"])
            ad = str(r["adduct"])
            ev = C.parse_valid_energies(r["collision_energy_ev"])
            if mk in ga_keys:
                if r["ingest_lib"] != "enveda-180" or not ev:
                    continue
                if len(ev) > 1 and set(ev) != {20.0, 40.0, 60.0}:
                    continue
                spec_rows.append({
                    "gate_mol_id": key_to_gate[("neg_group_a", mk)],
                    "group": "neg_group_a",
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
                if len(ev) != 1:
                    continue
                spec_rows.append({
                    "gate_mol_id": key_to_gate[("neg_group_a_cho", mk)],
                    "group": "neg_group_a_cho",
                    "spectrum_id": str(r["observation_key"]),
                    "adduct": ad,
                    "instrument_class": str(r["instrument_class"]),
                    "energies": ev,
                    "is_merged": False,
                    "precursor_mz": float(r["precursor_mz"]),
                    "ms2_mzs": np.asarray(r["ms2_mzs"], dtype=np.float64).tolist(),
                    "ms2_normalized_intensities": np.asarray(r["ms2_normalized_intensities"], dtype=np.float64).tolist(),
                })

    return pd.DataFrame(mol_rows), pd.DataFrame(spec_rows)


def _hard_rival_worker(tasks: list[tuple]) -> list[dict]:
    """Build GPU-safe hard top-50 same-formula isomer-index rivals (degree < 8, neutral, <=100 atoms)."""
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

        cand_keys, cand_smis, cand_gs, cand_ik14, cand_fps = [], [], [], [], []
        seen_gs = set()
        for k, s, chg in zip(keys_col, smis_col, chg_col):
            if chg != 0:
                continue
            gs = normalize_smiles(s)
            if gs is None or gs in seen_gs:
                continue
            mol = Chem.MolFromSmiles(gs)
            if mol is None or mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > 100 or Chem.GetFormalCharge(mol) != 0:
                continue
            if any((a.GetTotalDegree() - a.GetTotalNumHs()) >= 8 for a in mol.GetAtoms()):
                continue
            seen_gs.add(gs)
            cand_keys.append(str(k)[:14])
            cand_smis.append(s)
            cand_gs.append(gs)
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

            def is_answer_idx(idx: int) -> bool:
                if cand_gs[idx] == ans_gs or cand_keys[idx] == ans_mk or cand_keys[idx] == ans_ik14:
                    return True
                if sims[idx] >= 0.999999:
                    ik = get_ik14(idx)
                    if ik == ans_ik14 or ik == ans_mk:
                        return True
                return False

            order = np.lexsort((np.array(cand_gs, dtype=object), np.array(cand_keys, dtype=object), -sims))
            picked = []
            for idx in order:
                idx = int(idx)
                if is_answer_idx(idx):
                    continue
                ik = get_ik14(idx)
                if ik == ans_ik14 or ik == ans_mk:
                    continue
                picked.append((idx, float(sims[idx]), ik))
                if len(picked) >= RIVAL_HARD_K:
                    break

            for rank_i, (idx, tan, ik) in enumerate(picked, start=1):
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
    return out_rows


def build_neg_sim_manifest(
    mols_df: pd.DataFrame,
    spec_df: pd.DataFrame,
    rivals_df: pd.DataFrame,
    sl_df: pd.DataFrame,
) -> pd.DataFrame:
    """Enumerate deduplicated (glacier_smiles, adduct, energy, instrument) jobs for base_shift, base_neg, and candidate."""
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

    # settings_by_mol[gmid][(adduct, energy, inst)] = [need_base_shift, need_base_neg, need_candidate]
    settings_by_mol: dict[str, dict[tuple[str, float, str], list[bool]]] = {}

    def add_job(gmid: str, adduct: str, energy: float, inst: str, b_shift: bool, b_neg: bool, cand: bool) -> None:
        m = settings_by_mol.setdefault(gmid, {})
        key = (adduct, float(energy), inst)
        prev = m.get(key)
        if prev is None:
            m[key] = [b_shift, b_neg, cand]
        else:
            prev[0] = prev[0] or b_shift
            prev[1] = prev[1] or b_neg
            prev[2] = prev[2] or cand

    def add_for_spec(gmid: str, adduct: str, energy: float, raw_inst: str, include_mh_universal: bool = False) -> None:
        base_inst = "QTOF" if raw_inst == "timsTOF" else raw_inst
        # Production baseline: [M+H]+ at QTOF/Orbitrap (evaluated with -2H+ shift)
        add_job(gmid, "[M+H]+", energy, base_inst, True, False, False)
        # Direct negative baseline: [M-H]- at QTOF/Orbitrap
        add_job(gmid, "[M-H]-", energy, base_inst, False, True, False)
        # Candidate: native adduct at matched instrument
        add_job(gmid, adduct, energy, raw_inst, False, False, True)
        # Optional universal [M-H]- candidate simulation for formate/Cl/water-loss comparison
        if include_mh_universal and adduct != "[M-H]-":
            add_job(gmid, "[M-H]-", energy, raw_inst, False, False, True)

    for _, r in spec_df.iterrows():
        gmid, grp, ad, ic, ev = r["gate_mol_id"], r["group"], str(r["adduct"]), str(r["instrument_class"]), r["energies"]
        if grp == "neg_group_a":
            if len(ev) == 1:
                add_for_spec(gmid, ad, float(ev[0]), "timsTOF")
                add_for_spec(gmid, ad, 35.0, "timsTOF", include_mh_universal=True)
            else:
                for e in (20.0, 40.0, 60.0):
                    add_for_spec(gmid, ad, e, "timsTOF")
                add_for_spec(gmid, ad, 35.0, "timsTOF", include_mh_universal=True)
        elif grp == "neg_group_a_cho":
            for e in ev:
                add_for_spec(gmid, ad, float(e), ic)
            add_for_spec(gmid, ad, 35.0, ic, include_mh_universal=True)
        else:  # neg_enveda, neg_public_np
            if ev:
                for e in ev:
                    add_for_spec(gmid, ad, float(e), ic)
            add_for_spec(gmid, ad, 35.0, ic, include_mh_universal=True)

    quads: dict[tuple[str, str, float, str], list[bool]] = {}
    for gmid, settings in settings_by_mol.items():
        smis = smis_by_mol.get(gmid, set())
        for s in smis:
            for (ad, e, inst), flags in settings.items():
                key = (s, ad, e, inst)
                prev = quads.get(key)
                if prev is None:
                    quads[key] = list(flags)
                else:
                    prev[0] = prev[0] or flags[0]
                    prev[1] = prev[1] or flags[1]
                    prev[2] = prev[2] or flags[2]

    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    uniq_smis = sorted({q[0] for q in quads})
    n_atoms_map = {s: Chem.MolFromSmiles(s).GetNumAtoms() for s in uniq_smis}
    rows = sorted(
        ((s, ad, e, inst, n_atoms_map[s], fl[0], fl[1], fl[2]) for (s, ad, e, inst), fl in quads.items()),
        key=lambda x: (x[4], x[0], x[3], x[1], x[2]),
    )
    return pd.DataFrame(
        rows,
        columns=["glacier_smiles", "adduct", "energy", "instrument", "heavy_atoms", "need_base_shift", "need_base_neg", "need_candidate"],
    )


def build(table_dir: Path, out_dir: Path, capture_dir: Path, processes: int = 16) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    with lock(out_dir):
        C.log("Step 1/5: Loading neg_group_a & neg_group_a_cho holdouts and neg_enveda & neg_public_np unseen dev sets...")
        ha_mols, ha_sp = _load_holdout_neg_groups(table_dir)
        dev_mols, dev_sp, sl_df = _load_dev_neg_groups(capture_dir)

        mols_df = pd.concat([ha_mols, dev_mols], ignore_index=True)
        spec_df = pd.concat([ha_sp, dev_sp], ignore_index=True)
        # Keep only molecules that actually have >=1 spectrum in spec_df
        have_sp = set(spec_df["gate_mol_id"])
        mols_df = mols_df[mols_df["gate_mol_id"].isin(have_sp)].reset_index(drop=True)
        sl_df = sl_df[sl_df["gate_mol_id"].isin(have_sp)].reset_index(drop=True) if len(sl_df) else sl_df
        C.log(
            f"  Negative Gate molecules: {len(mols_df):,} by group={mols_df['group'].value_counts().to_dict()} | "
            f"spectra={len(spec_df):,} by adduct={spec_df['adduct'].value_counts().to_dict()}"
        )

        # STRICT ZERO-LEAKAGE CHECK against BOTH train AND val of table_dir!
        tv = pd.read_parquet(table_dir / "spectra.parquet", columns=["split", "molecule_key", "inchikey14", "glacier_smiles", "glacier_formula"])
        tr_blocks = set(tv["molecule_key"].str.slice(0, 14)) | set(tv["inchikey14"].str.slice(0, 14))
        tr_forms = set(tv["glacier_formula"])
        for grp in ("neg_group_a", "neg_group_a_cho", "neg_enveda", "neg_public_np"):
            sub = mols_df[mols_df["group"] == grp]
            gb = set(sub["molecule_key"].str.slice(0, 14)) | set(sub["inchikey14"].str.slice(0, 14))
            ov = gb & tr_blocks
            assert not ov, f"LEAKAGE: {grp} shares {len(ov)} molecule_key/inchikey14 blocks with train+val!"
            if grp in ("neg_group_a", "neg_group_a_cho"):
                ov_f = set(sub["glacier_formula"].dropna()) & tr_forms
                assert not ov_f, f"LEAKAGE: {grp} shares {len(ov_f)} formulas with train+val!"
        C.log("  Zero-leakage audit PASSED (0 overlap with train+val across all 4 Negative Gate groups).")

        C.log("Step 2/5: Computing nearest-training-molecule Morgan Tanimoto...")
        train_smis = sorted(tv.loc[tv["split"] == "train", "glacier_smiles"].dropna().unique().tolist())
        mols_df["nearest_train_tanimoto"] = POS_BG.nearest_train_tanimoto(
            mols_df["glacier_smiles"].fillna("").tolist(), train_smis, processes=processes
        )

        C.log("Step 3/5: Building GPU-safe hard top-50 same-formula rivals from build/formula_to_isomer/index...")
        by_form: dict[str, list[tuple]] = {}
        for _, r in mols_df.iterrows():
            f = r["glacier_formula"]
            if isinstance(f, str) and f:
                by_form.setdefault(f, []).append((r["gate_mol_id"], r["group"], r["molecule_key"], r["inchikey14"], r["glacier_smiles"]))
        form_tasks = sorted(by_form.items(), key=lambda x: x[0])
        chunk = max(1, (len(form_tasks) + processes * 8 - 1) // (processes * 8))
        chunks = [form_tasks[i : i + chunk] for i in range(0, len(form_tasks), chunk)]
        rival_rows = []
        if processes <= 1 or len(chunks) == 1:
            for ch in chunks:
                rival_rows.extend(_hard_rival_worker(ch))
        else:
            with get_context("spawn").Pool(processes) as pool:
                for res in pool.imap(_hard_rival_worker, chunks, chunksize=1):
                    rival_rows.extend(res)
        rivals_df = pd.DataFrame(rival_rows)
        C.log(f"  isomer-index hard top-50 rivals: {len(rivals_df):,} | saved capture shortlist rivals: {len(sl_df):,}")

        # Verify zero answer self-inclusion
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
        manifest = build_neg_sim_manifest(mols_df, spec_df, rivals_df, sl_df)
        C.log(
            f"  manifest total={len(manifest):,} | base_shift={int(manifest['need_base_shift'].sum()):,} | "
            f"base_neg={int(manifest['need_base_neg'].sum()):,} | candidate={int(manifest['need_candidate'].sum()):,}"
        )

        # Stratified 200-molecule parity sample covering all 4 groups & all present negative adducts
        rng = np.random.default_rng(PARITY_SEED)
        parity_parts = []
        for grp, want in (("neg_group_a", 100), ("neg_group_a_cho", 25), ("neg_enveda", 25), ("neg_public_np", 50)):
            sub = mols_df[(mols_df["group"] == grp) & mols_df["glacier_smiles"].notna()].sort_values("gate_mol_id")
            take = min(want, len(sub))
            idx = np.sort(rng.choice(len(sub), take, replace=False)) if take else np.array([], dtype=int)
            for _, r in sub.iloc[idx].iterrows():
                sub_sp = spec_df[spec_df["gate_mol_id"] == r["gate_mol_id"]]
                ad = str(sub_sp["adduct"].iloc[0])
                inst = str(sub_sp["instrument_class"].iloc[0])
                en = 35.0
                parity_parts.append({
                    "gate_mol_id": r["gate_mol_id"],
                    "group": grp,
                    "glacier_smiles": r["glacier_smiles"],
                    "adduct_candidate": ad,
                    "energy": en,
                    "instrument_baseline": "QTOF" if inst == "timsTOF" else inst,
                    "instrument_candidate": inst,
                })
        parity_df = pd.DataFrame(parity_parts)

        # Verify 100% parity sample coverage in manifests
        cand_set = set(
            zip(
                manifest.loc[manifest["need_candidate"], "glacier_smiles"],
                manifest.loc[manifest["need_candidate"], "adduct"],
                manifest.loc[manifest["need_candidate"], "energy"],
                manifest.loc[manifest["need_candidate"], "instrument"],
            )
        )
        base_shift_set = set(
            zip(
                manifest.loc[manifest["need_base_shift"], "glacier_smiles"],
                manifest.loc[manifest["need_base_shift"], "energy"],
                manifest.loc[manifest["need_base_shift"], "instrument"],
            )
        )
        for _, pr in parity_df.iterrows():
            assert (str(pr["glacier_smiles"]), str(pr["adduct_candidate"]), float(pr["energy"]), str(pr["instrument_candidate"])) in cand_set
            assert (str(pr["glacier_smiles"]), float(pr["energy"]), str(pr["instrument_baseline"])) in base_shift_set

        # Also measure real Gate spectrum sparsity (for anti-peak-spraying reference!)
        real_sparsity = {}
        for grp, g in spec_df.groupby("group"):
            n1s, n5s, ehs = [], [], []
            for mzs, its, pmz, ad in zip(g["ms2_mzs"], g["ms2_normalized_intensities"], g["precursor_mz"], g["adduct"]):
                tv = C.neg_term_peaks(mzs, its, float(pmz), str(ad))
                if tv is not None:
                    n1, n5, eh = C.sparsity_metrics(tv[3])
                    n1s.append(n1)
                    n5s.append(n5)
                    ehs.append(eh)
            real_sparsity[str(grp)] = {
                "n_spectra": len(n1s),
                "mean_peaks_ge_1pct": round(float(np.mean(n1s)), 2) if n1s else None,
                "mean_peaks_ge_5pct": round(float(np.mean(n5s)), 2) if n5s else None,
                "mean_exp_entropy": round(float(np.mean(ehs)), 2) if ehs else None,
            }

        C.log("Step 5/5: Writing Negative Gate parquet files and record.json...")
        files = {
            "molecules.parquet": mols_df,
            "spectra_neg.parquet": spec_df,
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

        grp_summary = {}
        for grp, sub in mols_df.groupby("group"):
            tan = sub["nearest_train_tanimoto"].to_numpy()
            sub_sp = spec_df[spec_df["group"] == grp]
            grp_summary[str(grp)] = {
                "molecules": int(len(sub)),
                "spectra": int(len(sub_sp)),
                "by_adduct_spectra": {k: int(v) for k, v in sub_sp["adduct"].value_counts().items()},
                "cho_only": int(sub["cho_only"].sum()),
                "glycosides": int(sub["is_glycoside"].sum()),
                "tan_lt_050": int((tan < 0.50).sum()),
                "tan_lt_040": int((tan < 0.40).sum()),
                "median_nearest_train_tanimoto": round(float(np.nanmedian(tan)), 4) if len(tan) else None,
            }

        rec = {
            "what": "Experiment 3 Locked Negative Gate datasets, hard rivals, shortlists and simulation manifest",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": C.git_commit(),
            "groups": grp_summary,
            "real_spectrum_sparsity_term_region": real_sparsity,
            "manifest_counts": {
                "total": int(len(manifest)),
                "base_shift": int(manifest["need_base_shift"].sum()),
                "base_neg": int(manifest["need_base_neg"].sum()),
                "candidate": int(manifest["need_candidate"].sum()),
            },
            "outputs": out_meta,
            "leakage_checks_passed": True,
            "seconds": round(time.time() - t0, 1),
        }
        C.write_json(rec, out_dir / "record.json")
        C.log(f"Done in {rec['seconds']} s -> {C.shown(out_dir)}")
        C.log(f"  Real spectrum sparsity (term region): {json.dumps(real_sparsity)}")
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
