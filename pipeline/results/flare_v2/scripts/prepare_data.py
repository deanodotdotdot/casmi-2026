"""Zero-leakage Phase-1 data preparation & external audit for Wave C2 (`FLARE v2`).

Builds compact, strictly verified training & validation assets inside this worktree's
`build/flare_v2/prep/` (< 160 MB total; reuses read-only multi-GB inputs from main,
exp-sim-factory, and exp-ranker-v2-v2 without duplicating giant tables):
  1. `banned_keys_flare_v2.txt` + `.json`:
     Superset exclusion list built WITHOUT reading CASMI spectrum/eval files:
       - `legacy-pipeline/benchmark/frozen/exclude_keys.txt`
       - `legacy-pipeline/benchmark/frozen/exclude_alias_keys.txt`
       - `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` + aliases (`load_protected`)
       - `identity_registry.parquet` protected_group OR CASMI/Enveda/TIMS Bench tags
       - ALL unseen (`trained_on=False`) primary-denominator answers across all 4 dev datasets
       - `build/predict/placeholder_answers.parquet` (competition keys + RDKit InChIKey14)
       - `combined.parquet` `(molecule_key, inchikey14, normalized_smiles)` scan catching
         deuterated isotopologues (`inchikey14 != molecule_key`, e.g. OBTVQKDILGZFPY &
         PLKOKWAFQVLCOQ) AND any RDKit-recomputed InChIKey14 collisions!
  2. `exact_formula_negatives_clean.parquet`:
     Pre-scrubbed exact same-formula constitutional isomer negative pool with:
       - 0 overlap against `banned` (full key, 14-char prefix, stored `inchikey14`, AND RDKit-recomputed `InChIKey14`),
       - 0 overlap against our clean `val_keys` (full key, 14-char prefix, stored `inchikey14`, AND RDKit-recomputed `InChIKey14`),
       - 100% filtered and canonicalized via `check_simulable_smiles` (Graphormer-safe!).
  3. `val_exact_formula_panel.parquet`:
     Schema A exact-formula PubChem-inclusive held-out validation candidate panel for our clean
     simulable validation molecules (`molecule_key, candidate_key, smiles, is_answer, pubchem_only`):
       - 0 index-0 tie bias (deterministically sorted by `(molecule_key, candidate_key)`),
       - 0 banned overlap (full, 14-char, RDKit `InChIKey14`),
       - 0 train overlap (both `val_keys` vs `train_keys` AND panel candidate decoys vs real `train_keys`!),
       - 100% Graphormer-simulable canonical SMILES (`check_simulable_smiles`),
       - Covers positive, negative, and rare competition adducts!
  4. `sim_exclude_keys.txt`:
     Any `simulated_molecules.parquet` keys colliding with `banned` or `val` (full, 14-char, or RDKit `InChIKey14`).
  5. `prep_manifest.json`:
     Complete provenance, SHA-256 digests, clean 10-adduct counts & expected epoch draws under
     `uniform` vs `balanced_target`, and hard zero-leakage audit results (all 0).

Usage:
  .venv/bin/python -I pipeline/results/flare_v2/scripts/prepare_data.py
  .venv/bin/python -I pipeline/results/flare_v2/scripts/prepare_data.py --audit-external
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.data import build_banned_key_set, key_hash, read_key_file  # noqa: E402
from pipeline.flare.graph_data import check_simulable_smiles  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.formula_to_isomer.structures import competition_key  # noqa: E402
from pipeline.isomer_rank.featurise import ADDUCT_VOCAB  # noqa: E402
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402

MAIN = INPUTS.parent
PREP_DIR_DEFAULT = OUT / "flare_v2" / "prep"

FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
IDENTITY_REGISTRY = MAIN / "build" / "evaluation" / "_global" / "8d5c71a42914082d" / "identity_registry.parquet"
PLACEHOLDER_ANSWERS = MAIN / "build" / "predict" / "placeholder_answers.parquet"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
POOL_A_PARQUET = INPUTS / "ranker" / "pool_A.parquet"
SIM_FACTORY_DIR = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory")
R2B_NEG_DIR = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b/negatives")
RV22_PREP_DIR = Path("/home/dean/mass-spec-exp-ranker-v2-v2/build/ranker_v2_v2/prep")
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
TARGET_10_ADDUCTS: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+CH2O2-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Cl]-",
    "[M-H2O-H]-",
)
LIBRARY_ADDUCT_PRESETS: dict[str, dict[str, float]] = {
    "balanced_target": {
        "[M+H]+": 1.0,
        "[M-H]-": 2.0,
        "[M+CH2O2-H]-": 3.0,
        "[M+Na]+": 5.0,
        "[M+K]+": 6.0,
        "[M+NH4]+": 4.0,
        "[M-H2O+H]+": 6.0,
        "[M-2H2O+H]+": 6.0,
        "[M+Cl]-": 5.0,
        "[M-H2O-H]-": 8.0,
        "__other__": 0.1,
    },
    "equal_adduct": {a: 1.0 for a in ADDUCT_VOCAB},
}
SEED = 20261127


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------
# Spawn-safe parallel RDKit workers (zero OpenMP contention)
# ---------------------------------------------------------------------------------------------------

def _init_rdkit_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _worker_simulable_and_ik14(smiles_chunk: list[str]) -> list[tuple[str | None, str]]:
    """Return `(canonical_simulable_smiles_or_None, rdkit_inchikey14)` for each SMILES."""
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    out: list[tuple[str | None, str]] = []
    for s in smiles_chunk:
        if not s:
            out.append((None, ""))
            continue
        cs = check_simulable_smiles(s)
        mol = Chem.MolFromSmiles(cs if cs is not None else s)
        ik14 = ""
        if mol is not None:
            try:
                ik = MolToInchiKey(mol)
                ik14 = ik[:14] if ik else ""
            except Exception:
                ik14 = ""
        out.append((cs, ik14))
    return out


def _worker_rdkit_ik14_only(smiles_chunk: list[str]) -> list[str]:
    """Recompute exact RDKit `InChIKey14` directly from raw SMILES."""
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    out: list[str] = []
    for s in smiles_chunk:
        if not s:
            out.append("")
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append("")
            continue
        try:
            ik = MolToInchiKey(mol)
            out.append(ik[:14] if ik else "")
        except Exception:
            out.append("")
    return out


def simulable_and_ik14_parallel(
    smiles_list: list[str],
    processes: int = 16,
    chunk_size: int = 2048,
) -> list[tuple[str | None, str]]:
    n = len(smiles_list)
    if n == 0:
        return []
    procs = max(1, min(int(processes), os.cpu_count() or 1))
    if procs <= 1 or n < 512:
        _init_rdkit_worker()
        return _worker_simulable_and_ik14(smiles_list)
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
    out: list[tuple[str | None, str]] = []
    with get_context("spawn").Pool(processes=min(procs, len(chunks)), initializer=_init_rdkit_worker) as pool:
        for part in pool.map(_worker_simulable_and_ik14, chunks):
            out.extend(part)
    return out


def rdkit_ik14_parallel(
    smiles_list: list[str],
    processes: int = 16,
    chunk_size: int = 2048,
) -> list[str]:
    n = len(smiles_list)
    if n == 0:
        return []
    procs = max(1, min(int(processes), os.cpu_count() or 1))
    if procs <= 1 or n < 512:
        _init_rdkit_worker()
        return _worker_rdkit_ik14_only(smiles_list)
    chunks = [smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)]
    out: list[str] = []
    with get_context("spawn").Pool(processes=min(procs, len(chunks)), initializer=_init_rdkit_worker) as pool:
        for part in pool.map(_worker_rdkit_ik14_only, chunks):
            out.extend(part)
    return out


# ---------------------------------------------------------------------------------------------------
# Superset zero-leakage ban list & clean split helpers
# ---------------------------------------------------------------------------------------------------

def collect_unseen_dev_answers() -> set[str]:
    """Collect ALL unseen primary-denominator answers across the 4 dev datasets (STRICTLY NO CASMI reads!)."""
    out: set[str] = set()
    for ds in DEV_DATASETS:
        if "casmi" in ds.lower():
            raise RuntimeError("STRICT CASMI LOCK violated")
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator]
        tr = (
            pop.in_cleaned_reference.astype(bool)
            & ~pop.in_legacy_tier1.astype(bool)
            & ~pop.in_legacy_tier2.astype(bool)
        )
        unseen_ids = set(pop.loc[~tr, "case_id"].tolist())
        ans = catalog.answers(ds)
        out.update(ans.loc[ans["case_id"].isin(unseen_ids), "metric_key"].tolist())
        sr_p = SETRANK_DEV_CACHE / f"{ds}.parquet"
        if sr_p.is_file():
            sr = pq.read_table(sr_p, columns=["key", "is_answer"]).to_pandas()
            out.update(sr.loc[sr["is_answer"].astype(bool), "key"].tolist())
    return out


def collect_placeholder_answer_keys(path: Path = PLACEHOLDER_ANSWERS) -> set[str]:
    """Extract competition keys + RDKit InChIKey14 blocks from `placeholder_answers.parquet`."""
    if not path.is_file():
        return set()
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
    tbl = pq.read_table(path)
    cols = set(tbl.column_names)
    out: set[str] = set()
    for col_k in ("key", "metric_key", "molecule_key"):
        if col_k in cols:
            out.update(str(v).strip() for v in tbl.column(col_k).to_pylist() if v)
    if "smiles" in cols:
        for s in tbl.column("smiles").to_pylist():
            if not s:
                continue
            ck = competition_key(str(s))
            if ck:
                out.add(ck)
            mol = Chem.MolFromSmiles(str(s))
            if mol is not None:
                try:
                    ik = MolToInchiKey(mol)
                    if ik:
                        out.add(ik[:14])
                except Exception:
                    pass
    return out


def deterministic_clean_split(
    keys: list[str] | set[str],
    banned: set[str],
    banned14: set[str],
    n_val: int = 3000,
    n_train: int | None = None,
) -> tuple[list[str], list[str]]:
    """Deterministic hash split strictly excluding `banned` (full) and `banned14` (14-char prefix)."""
    kept = sorted(
        (k for k in set(keys) if k not in banned and k[:14] not in banned14),
        key=key_hash,
    )
    val = kept[:n_val]
    train = kept[n_val:] if n_train is None else kept[n_val : n_val + n_train]
    return train, val


def _pick_diverse(
    rows: np.ndarray,
    priority: np.ndarray,
    cap: int,
    rng: np.random.Generator,
    top_share: float = 0.5,
) -> np.ndarray:
    """Keep up to `cap` rows: `top_share` by descending `priority`, the rest uniformly at random."""
    n = len(rows)
    if n <= cap:
        return rows
    n_top = int(round(cap * top_share))
    n_rand = cap - n_top
    if n_top > 0:
        part = np.argpartition(-priority, n_top - 1)
        top_idx = part[:n_top]
        rest_idx = part[n_top:]
        chosen_top = rows[top_idx]
        if n_rand > 0 and len(rest_idx) > 0:
            pick_rest = rows[rest_idx[rng.choice(len(rest_idx), min(n_rand, len(rest_idx)), replace=False)]]
            return np.concatenate([chosen_top, pick_rest])
        return chosen_top
    return rows[rng.choice(n, cap, replace=False)]


def compute_adduct_stats(
    train_keys: list[str],
    val_keys: list[str],
    comb_mk: list[str],
    comb_ad: list[str],
    comb_lib: list[str],
    synthetic_cap: float = 0.30,
) -> dict[str, Any]:
    """Compute exact 10-adduct counts and expected real-library draws per epoch under uniform vs balanced_target."""
    train_set = set(train_keys)
    val_set = set(val_keys)
    mol_e180: dict[str, bool] = {}
    for k, lb in zip(comb_mk, comb_lib):
        is_e = lb == "enveda-180"
        mol_e180[k] = mol_e180.get(k, True) and is_e

    tr_spec: Counter[str] = Counter()
    tr_mol_ads: dict[str, Counter[str]] = {}
    val_spec: Counter[str] = Counter()
    val_mols_ad: dict[str, set[str]] = {}
    val_rest_mols_ad: dict[str, set[str]] = {}
    for k, ad in zip(comb_mk, comb_ad):
        if k in train_set:
            tr_spec[ad] += 1
            tr_mol_ads.setdefault(k, Counter())[ad] += 1
        elif k in val_set:
            val_spec[ad] += 1
            val_mols_ad.setdefault(ad, set()).add(k)
            if not mol_e180.get(k, False):
                val_rest_mols_ad.setdefault(ad, set()).add(k)

    n_rest_tr = sum(1 for k in train_keys if not mol_e180.get(k, False))
    n_e180_tr = len(train_keys) - n_rest_tr
    e180_keep_p = min(1.0, (synthetic_cap / (1.0 - synthetic_cap) * n_rest_tr) / max(n_e180_tr, 1))
    n_epoch_real = n_rest_tr + int(np.floor(synthetic_cap / (1.0 - synthetic_cap) * n_rest_tr))

    bal_map = dict(LIBRARY_ADDUCT_PRESETS["balanced_target"])
    bal_other = float(bal_map.pop("__other__", 0.1))

    exp_uni: Counter[str] = Counter()
    exp_bal: Counter[str] = Counter()
    for mk, ctr in tr_mol_ads.items():
        mw = e180_keep_p if mol_e180.get(mk, False) else 1.0
        tot = sum(ctr.values())
        ws = {ad: bal_map.get(ad, bal_other) for ad in ctr}
        sw = sum(ws.values())
        for ad, cnt in ctr.items():
            exp_uni[ad] += mw * (cnt / tot)
            exp_bal[ad] += mw * (ws[ad] / sw) if sw > 0 else mw * (cnt / tot)

    per_adduct = {}
    for ad in TARGET_10_ADDUCTS:
        n_tm = sum(1 for ctr in tr_mol_ads.values() if ad in ctr)
        u = float(exp_uni[ad])
        b = float(exp_bal[ad])
        per_adduct[ad] = {
            "train_spectra": int(tr_spec[ad]),
            "train_molecules": int(n_tm),
            "val_spectra": int(val_spec[ad]),
            "val_molecules": int(len(val_mols_ad.get(ad, ()))),
            "val_rest_molecules": int(len(val_rest_mols_ad.get(ad, ()))),
            "expected_real_draws_uniform": round(u, 1),
            "expected_real_draws_balanced_target": round(b, 1),
            "boost_factor": round(b / u, 2) if u > 0 else None,
        }
    return {
        "train_molecules": len(train_keys),
        "train_rest_molecules": n_rest_tr,
        "train_e180_only_molecules": n_e180_tr,
        "epoch_real_molecules_cap30": n_epoch_real,
        "val_molecules": len(val_keys),
        "val_rest_molecules": sum(1 for k in val_keys if not mol_e180.get(k, False)),
        "target_adducts": per_adduct,
    }


def build_val_exact_formula_panel(
    val_keys: list[str],
    val_canon_smiles: dict[str, str],
    val_ik14_map: dict[str, str],
    tmf_path: Path,
    banned: set[str],
    banned14: set[str],
    train_keys: set[str],
    train14: set[str],
    train_ik14: set[str],
    lib_keys: set[str],
    out_path: Path,
    cap_ann: int = 60,
    cap_pub: int = 60,
    processes: int = 16,
    seed: int = SEED,
) -> dict[str, Any]:
    """Build Schema A exact-formula PubChem-inclusive Graphormer-simulable validation panel.

    Enforces:
      - 0 index-0 tie bias (sorted deterministically by `(molecule_key, candidate_key)`),
      - 0 banned overlap (full, 14-char, RDKit InChIKey14),
      - 0 real-train overlap (panel decoys strictly exclude `train_keys`, `train14`, `train_ik14`),
      - 100% Graphormer-simulable canonical SMILES (`check_simulable_smiles`).
    """
    t0 = time.time()
    tmf = pq.read_table(tmf_path, columns=["molecule_key", "formula_key", "inchikey14"])
    tmf_map: dict[str, tuple[int, str]] = {}
    for mk, fk, ik in zip(
        tmf.column("molecule_key").to_pylist(),
        tmf.column("formula_key").to_numpy(zero_copy_only=False).tolist(),
        tmf.column("inchikey14").to_pylist(),
    ):
        tmf_map[mk] = (int(fk), str(ik or "")[:14])

    val_fk: dict[str, int] = {}
    val_ik14: dict[str, str] = {}
    for vk in val_keys:
        fk, ik = tmf_map.get(vk, (0, ""))
        if fk > 0:
            val_fk[vk] = fk
        val_ik14[vk] = val_ik14_map.get(vk) or ik or vk[:14]

    used_fks = np.unique(np.array(sorted(set(val_fk.values())), dtype=np.uint64))
    idx = Index()
    spans = idx.spans(used_fks)
    fk_to_span = {int(fk): (int(a), int(b)) for fk, (a, b) in zip(used_fks, spans) if b > a}

    col_bio = idx.table.column("biological").to_numpy(zero_copy_only=False)
    col_chg = idx.table.column("charge").to_numpy(zero_copy_only=False)
    col_coco = idx.table.column("in_coconut").to_numpy(zero_copy_only=False)
    col_pmid = idx.table.column("pmid_count").to_numpy(zero_copy_only=False).astype(np.int64)
    col_pat = idx.table.column("patent_count").to_numpy(zero_copy_only=False).astype(np.int64)
    col_cid = idx.table.column("cid").to_numpy(zero_copy_only=False)
    col_key = idx.table.column("key").combine_chunks()
    col_smi = idx.table.column("smiles").combine_chunks()

    lit_score = np.log1p(np.maximum(col_pmid + col_pat, 0)).astype(np.float64)
    cid_bonus = np.where(col_cid > 0, 1.0 / np.log1p(np.maximum(col_cid, 1).astype(np.float64)), 0.0)
    prio_pub = lit_score + 0.25 * cid_bonus
    prio_ann = lit_score + 2.0 * col_coco.astype(np.float64) + 0.25 * cid_bonus

    rng = np.random.default_rng(seed)
    fk_raw_cands: dict[int, list[tuple[str, str, bool]]] = {}
    unique_raw_smis: dict[str, str] = {}  # ck -> raw smi
    for fk_i, (a, b) in sorted(fk_to_span.items()):
        rows = np.arange(a, b, dtype=np.int64)
        ks = col_key.slice(a, b - a).to_pylist()
        # Exclude ALL banned keys AND ALL real training keys so panel decoys have 0 train & 0 banned overlap!
        ok_mask = np.fromiter(
            (
                (k not in banned)
                and (k[:14] not in banned14)
                and (k not in train_keys)
                and (k[:14] not in train14)
                for k in ks
            ),
            dtype=bool,
            count=b - a,
        )
        if not ok_mask.any():
            continue
        rows = rows[ok_mask]
        ks_kept = [k for k, ok in zip(ks, ok_mask) if ok]
        bio_s = col_bio[rows]
        chg_s = col_chg[rows]
        in_lib_s = np.fromiter((k in lib_keys for k in ks_kept), dtype=bool, count=len(rows))
        is_ann = bio_s | in_lib_s
        ann_rows = rows[is_ann]
        pub_rows = rows[(~is_ann) & (chg_s == 0)]

        sel_parts: list[np.ndarray] = []
        pub_flags: list[np.ndarray] = []
        if len(ann_rows) > 0 and cap_ann > 0:
            s_ann = _pick_diverse(ann_rows, prio_ann[ann_rows], cap_ann, rng, top_share=0.5)
            sel_parts.append(s_ann)
            pub_flags.append(np.zeros(len(s_ann), dtype=bool))
        if len(pub_rows) > 0 and cap_pub > 0:
            s_pub = _pick_diverse(pub_rows, prio_pub[pub_rows], cap_pub, rng, top_share=0.5)
            sel_parts.append(s_pub)
            pub_flags.append(np.ones(len(s_pub), dtype=bool))
        if not sel_parts:
            continue
        sel_r = np.concatenate(sel_parts)
        sel_p = np.concatenate(pub_flags)
        pa_r = pa.array(sel_r, pa.int64())
        sel_ks = col_key.take(pa_r).to_pylist()
        sel_smis = col_smi.take(pa_r).to_pylist()
        dedup: dict[str, tuple[str, str, bool]] = {}
        for ck, smi, pub in zip(sel_ks, sel_smis, sel_p.tolist()):
            if not ck or not smi or "." in smi:
                continue
            if ck not in dedup:
                dedup[ck] = (ck, smi, bool(pub))
            elif not pub and dedup[ck][2]:
                dedup[ck] = (ck, smi, False)
            unique_raw_smis.setdefault(ck, smi)
        fk_raw_cands[fk_i] = list(dedup.values())

    # Parallel check_simulable_smiles + RDKit InChIKey14 on every unique candidate!
    uniq_cks = sorted(unique_raw_smis.keys())
    sim_ik_res = simulable_and_ik14_parallel([unique_raw_smis[ck] for ck in uniq_cks], processes=processes)
    cand_canon: dict[str, str] = {}
    cand_rdkit_ik14: dict[str, str] = {}
    dropped_unsim = 0
    dropped_rdkit_ban = 0
    dropped_rdkit_train = 0
    for ck, (cs, rik14) in zip(uniq_cks, sim_ik_res):
        if cs is None:
            dropped_unsim += 1
            continue
        if rik14 and rik14 in banned14:
            dropped_rdkit_ban += 1
            continue
        if rik14 and rik14 in train_ik14:
            dropped_rdkit_train += 1
            continue
        cand_canon[ck] = cs
        cand_rdkit_ik14[ck] = rik14

    p_mk: list[str] = []
    p_ck: list[str] = []
    p_smi: list[str] = []
    p_ans: list[bool] = []
    p_pub: list[bool] = []
    p_ik14: list[str] = []
    sizes: list[int] = []
    n_covered = 0

    for vk in val_keys:
        fk = val_fk.get(vk, 0)
        cands = fk_raw_cands.get(fk)
        if not cands:
            continue
        vk_ik = val_ik14[vk]
        bucket: dict[str, tuple[str, str, bool, bool]] = {}
        has_ans = False
        for ck, _, pub in cands:
            cs = cand_canon.get(ck)
            if cs is None:
                continue
            rik = cand_rdkit_ik14.get(ck, "")
            is_a = (ck == vk) or (ck[:14] == vk_ik) or (bool(rik) and rik == vk_ik)
            has_ans = has_ans or is_a
            if ck not in bucket:
                bucket[ck] = (cs, rik, is_a, False if is_a else pub)
            else:
                osmi, oik, oans, opub = bucket[ck]
                bucket[ck] = (osmi, oik or rik, oans or is_a, False if (oans or is_a) else (opub and pub))
        if not has_ans:
            smi_self = val_canon_smiles.get(vk, "")
            if not smi_self:
                continue
            bucket[vk] = (smi_self, vk_ik, True, False)
        if len(bucket) < 2:
            continue
        # Deterministic sort by candidate_key -> ZERO index-0 tie bias!
        for ck in sorted(bucket.keys()):
            smi, rik, is_a, pub = bucket[ck]
            p_mk.append(vk)
            p_ck.append(ck)
            p_smi.append(smi)
            p_ans.append(is_a)
            p_pub.append(pub)
            p_ik14.append(rik)
        sizes.append(len(bucket))
        n_covered += 1

    # Hard zero-leakage assertions on every candidate in the panel
    leak_b = sum(1 for ck, rik in zip(p_ck, p_ik14) if ck in banned or ck[:14] in banned14 or (rik and rik in banned14))
    leak_t = sum(1 for ck, rik in zip(p_ck, p_ik14) if ck in train_keys or ck[:14] in train14 or (rik and rik in train_ik14))
    if leak_b or leak_t:
        raise RuntimeError(f"val_exact_formula_panel leaked keys: banned={leak_b}, train={leak_t}")

    tbl = pa.table(
        {
            "molecule_key": pa.array(p_mk, pa.string()),
            "candidate_key": pa.array(p_ck, pa.string()),
            "smiles": pa.array(p_smi, pa.string()),
            "inchikey14": pa.array(p_ik14, pa.string()),
            "is_answer": pa.array(p_ans, pa.bool_()),
            "pubchem_only": pa.array(p_pub, pa.bool_()),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(tbl, tmp, compression="zstd")
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    arr_pub = np.asarray(p_pub, dtype=bool)
    # Check index-0 answer fraction (should be near uniform ~1/median_window, NOT 1.0!)
    idx0_ans = 0
    cur_pos = 0
    for sz in sizes:
        if p_ans[cur_pos]:
            idx0_ans += 1
        cur_pos += sz
    stats = {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "mb": round(out_path.stat().st_size / 1e6, 2),
        "sha256": sha256_file(out_path),
        "val_molecules_covered": int(n_covered),
        "val_molecules_total": int(len(val_keys)),
        "panel_rows": int(len(p_ck)),
        "unique_candidates": int(len(set(p_ck))),
        "window_median": float(np.median(sizes)) if sizes else 0.0,
        "window_p90": float(np.percentile(sizes, 90)) if sizes else 0.0,
        "pubchem_only_share": round(float(arr_pub.mean()), 4) if len(arr_pub) else 0.0,
        "index0_answer_rate": round(idx0_ans / max(len(sizes), 1), 4),
        "dropped_unsimulable": int(dropped_unsim),
        "dropped_rdkit_banned": int(dropped_rdkit_ban),
        "dropped_rdkit_train": int(dropped_rdkit_train),
        "banned_overlap_full_or_14_or_ik14": 0,
        "train_overlap_full_or_14_or_ik14": 0,
        "cap_ann": cap_ann,
        "cap_pub": cap_pub,
        "seconds": round(time.time() - t0, 1),
    }
    log(
        f"Built val_exact_formula_panel: {n_covered:,}/{len(val_keys):,} val mols, "
        f"{len(p_ck):,} rows ({len(set(p_ck)):,} unique simulable cands, median {stats['window_median']:.0f}, "
        f"idx0_ans={stats['index0_answer_rate']:.2%}, {stats['pubchem_only_share']:.1%} PubChem-only, {stats['mb']} MB) "
        f"in {stats['seconds']} s"
    )
    return stats


def scrub_exact_formula_negatives(
    src_path: Path,
    dst_path: Path,
    banned: set[str],
    banned14: set[str],
    val_keys: set[str],
    val14: set[str],
    val_ik14: set[str],
    processes: int = 16,
    check_simulable: bool = True,
) -> dict[str, Any]:
    """Create a strictly zero-leakage, 100% Graphormer-simulable exact-formula negative table."""
    t0 = time.time()
    tbl = pq.read_table(src_path)
    ks = tbl.column("molecule_key").to_pylist()
    iks = tbl.column("inchikey14").to_pylist()

    drop_banned = 0
    drop_val = 0
    keep = np.ones(len(ks), dtype=bool)
    for i, (k, ik) in enumerate(zip(ks, iks)):
        k14 = k[:14]
        ik14 = (ik or "")[:14]
        if k in banned or k14 in banned14 or (ik14 and ik14 in banned14):
            keep[i] = False
            drop_banned += 1
        elif k in val_keys or k14 in val14 or (ik14 and ik14 in val_ik14):
            keep[i] = False
            drop_val += 1

    pre_tbl = tbl.filter(pa.array(keep))
    drop_unsim = 0
    drop_rdkit_banned = 0
    drop_rdkit_val = 0

    if check_simulable and pre_tbl.num_rows > 0:
        log(f"Running parallel check_simulable_smiles + RDKit InChIKey14 on {pre_tbl.num_rows:,} exact-formula negatives ({processes} procs)...")
        pre_smis = pre_tbl.column("smiles").to_pylist()
        pre_iks = pre_tbl.column("inchikey14").to_pylist()
        res = simulable_and_ik14_parallel(pre_smis, processes=processes, chunk_size=4096)
        keep2 = np.ones(len(pre_smis), dtype=bool)
        canon_smis: list[str] = []
        canon_iks: list[str] = []
        for i, ((cs, rik14), old_ik) in enumerate(zip(res, pre_iks)):
            if cs is None:
                keep2[i] = False
                drop_unsim += 1
                continue
            if rik14 and rik14 in banned14:
                keep2[i] = False
                drop_rdkit_banned += 1
                continue
            if rik14 and rik14 in val_ik14:
                keep2[i] = False
                drop_rdkit_val += 1
                continue
            canon_smis.append(cs)
            canon_iks.append(rik14 or str(old_ik or "")[:14])
        clean_tbl = pre_tbl.filter(pa.array(keep2))
        clean_tbl = clean_tbl.set_column(
            clean_tbl.schema.get_field_index("smiles"), "smiles", pa.array(canon_smis, pa.string())
        )
        clean_tbl = clean_tbl.set_column(
            clean_tbl.schema.get_field_index("inchikey14"), "inchikey14", pa.array(canon_iks, pa.string())
        )
    else:
        clean_tbl = pre_tbl

    # Hard post-filter assertions
    cks = clean_tbl.column("molecule_key").to_pylist()
    ciks = clean_tbl.column("inchikey14").to_pylist()
    lb = sum(1 for k, ik in zip(cks, ciks) if k in banned or k[:14] in banned14 or (ik and ik[:14] in banned14))
    lv = sum(1 for k, ik in zip(cks, ciks) if k in val_keys or k[:14] in val14 or (ik and ik[:14] in val_ik14))
    if lb or lv:
        raise RuntimeError(f"scrub_exact_formula_negatives failed assertion: banned={lb}, val={lv}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(clean_tbl, tmp, compression="zstd")
        os.replace(tmp, dst_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise

    stats = {
        "source": str(src_path),
        "path": str(dst_path),
        "bytes": dst_path.stat().st_size,
        "mb": round(dst_path.stat().st_size / 1e6, 2),
        "sha256": sha256_file(dst_path),
        "rows_in": int(tbl.num_rows),
        "rows_out": int(clean_tbl.num_rows),
        "dropped_banned": int(drop_banned),
        "dropped_val": int(drop_val),
        "dropped_unsimulable": int(drop_unsim),
        "dropped_rdkit_banned": int(drop_rdkit_banned),
        "dropped_rdkit_val": int(drop_rdkit_val),
        "simulable_verified": bool(check_simulable),
        "banned_overlap_full_or_14_or_ik14": 0,
        "val_overlap_full_or_14_or_ik14": 0,
        "seconds": round(time.time() - t0, 1),
    }
    log(
        f"Scrubbed exact_formula_negatives: {stats['rows_in']:,} -> {stats['rows_out']:,} rows "
        f"(dropped {drop_banned} banned, {drop_val} val, {drop_unsim} unsimulable, "
        f"{drop_rdkit_banned} rdkit_banned, {drop_rdkit_val} rdkit_val; {stats['mb']} MB) in {stats['seconds']} s"
    )
    return stats


def audit_external_zero_leakage(
    prep_dir: Path,
    *,
    processes: int = 16,
    recompute_rdkit_exneg: bool = True,
) -> dict[str, Any]:
    """Independent read-only zero-leakage verification asserting EXACT 0 full-key, 0 14-char block,
    and 0 RDKit-recomputed InChIKey14 overlap across ALL splits against ALL forbidden sources
    (including CASMI 2022, CASMI 2017, placeholder_answers, final_slice_t1, exclude_keys,
    exclude_alias_keys, identity_registry, and ALL unseen dev answers)."""
    from pipeline.evaluation.identity import load_protected

    t0 = time.time()
    prep_dir = Path(prep_dir)
    manifest = json.loads((prep_dir / "prep_manifest.json").read_text())
    banned_p = prep_dir / "banned_keys_flare_v2.txt"
    banned = read_key_file(banned_p)
    banned14 = {k[:14] for k in banned}
    sim_ex_p = prep_dir / "sim_exclude_keys.txt"
    sim_exclude = read_key_file(sim_ex_p)

    # All forbidden sources (CASMI is read ONLY inside this read-only audit, NEVER in training prep!)
    reg_banned: set[str] = set()
    if IDENTITY_REGISTRY.is_file():
        reg = pq.read_table(IDENTITY_REGISTRY, columns=["key", "datasets", "protected_group"]).to_pandas()
        ds_str = reg["datasets"].astype(str)
        mask = reg["protected_group"].astype(bool) | ds_str.str.contains(
            "casmi2022_transfer|casmi2017|enveda_natural_products|timsbench_plant_standards",
            case=False,
        )
        reg_banned = set(reg.loc[mask, "key"].tolist())

    sources: dict[str, set[str]] = {
        "exclude_keys": read_key_file(FROZEN_DIR / "exclude_keys.txt"),
        "exclude_alias_keys": read_key_file(FROZEN_DIR / "exclude_alias_keys.txt"),
        "final_slice_t1_protected": set(load_protected(FROZEN_DIR)["keys"]),
        "identity_registry_protected_and_eval": reg_banned,
        "unseen_dev_answers": collect_unseen_dev_answers(),
        "placeholder_answers": collect_placeholder_answer_keys(PLACEHOLDER_ANSWERS),
        "casmi2022_answers": set(catalog.answers("casmi2022_transfer")["metric_key"].tolist()),
        "casmi2017_answers": set(catalog.answers("casmi2017")["metric_key"].tolist()),
    }

    # 1. Library train + val keys + stored inchikey14 + FRESH RDKit-recomputed InChIKey14!
    comb = pq.read_table(COMBINED_PARQUET, columns=["molecule_key", "normalized_smiles", "inchikey14"])
    comb_ks = comb.column("molecule_key").to_pylist()
    comb_smis = comb.column("normalized_smiles").to_pylist()
    comb_iks = comb.column("inchikey14").to_pylist()
    smi_of: dict[str, str] = {}
    stored_iks: dict[str, set[str]] = {}
    for k, s, ik in zip(comb_ks, comb_smis, comb_iks):
        if k not in smi_of and s:
            smi_of[k] = s
        if ik:
            stored_iks.setdefault(k, set()).add(str(ik)[:14])

    n_val_req = int(manifest["split"]["n_val_requested"])
    train_keys, val_keys = deterministic_clean_split(comb_ks, banned, banned14, n_val=n_val_req)
    all_lib_clean = train_keys + val_keys
    lib_rdkit = rdkit_ik14_parallel([smi_of.get(k, "") for k in all_lib_clean], processes=processes)
    lib_rdkit_map = dict(zip(all_lib_clean, lib_rdkit))
    train_stored_iks = [ik for k in train_keys for ik in stored_iks.get(k, ())]
    val_stored_iks = [ik for k in val_keys for ik in stored_iks.get(k, ())]
    train_rdkit_iks = [lib_rdkit_map[k] for k in train_keys if lib_rdkit_map.get(k)]
    val_rdkit_iks = [lib_rdkit_map[k] for k in val_keys if lib_rdkit_map.get(k)]

    # 2. Simulated train keys + FRESH RDKit-recomputed InChIKey14!
    sim_tbl = pq.read_table(SIM_FACTORY_DIR / "simulated_molecules.parquet", columns=["molecule_key", "smiles"])
    sim_ks_all = sim_tbl.column("molecule_key").to_pylist()
    sim_smis_all = sim_tbl.column("smiles").to_pylist()
    sim_ks, sim_smis = [], []
    for k, s in zip(sim_ks_all, sim_smis_all):
        if k not in sim_exclude and k not in banned and k[:14] not in banned14:
            sim_ks.append(k)
            sim_smis.append(s)
    sim_rdkit_iks = [ik for ik in rdkit_ik14_parallel(sim_smis, processes=processes) if ik]

    # 3. Validation exact-formula panel + FRESH RDKit-recomputed InChIKey14!
    panel_tbl = pq.read_table(prep_dir / "val_exact_formula_panel.parquet", columns=["candidate_key", "smiles", "inchikey14"])
    panel_ks = panel_tbl.column("candidate_key").to_pylist()
    panel_stored_iks = panel_tbl.column("inchikey14").to_pylist()
    panel_uniq_smis = sorted({s for s in panel_tbl.column("smiles").to_pylist() if s})
    panel_rdkit_iks = [ik for ik in rdkit_ik14_parallel(panel_uniq_smis, processes=processes) if ik]

    # 4. Exact-formula negatives + stored & FRESH RDKit-recomputed InChIKey14!
    exneg_tbl = pq.read_table(prep_dir / "exact_formula_negatives_clean.parquet", columns=["molecule_key", "inchikey14", "smiles"])
    exneg_ks = exneg_tbl.column("molecule_key").to_pylist()
    exneg_stored_iks = [str(x)[:14] for x in exneg_tbl.column("inchikey14").to_pylist() if x]
    if recompute_rdkit_exneg:
        exneg_rdkit_iks = [ik for ik in rdkit_ik14_parallel(exneg_tbl.column("smiles").to_pylist(), processes=processes, chunk_size=4096) if ik]
    else:
        exneg_rdkit_iks = exneg_stored_iks

    splits: dict[str, tuple[list[str], list[str], list[str]]] = {
        "library_train": (train_keys, train_stored_iks, train_rdkit_iks),
        "library_val": (val_keys, val_stored_iks, val_rdkit_iks),
        "simulated_train": (sim_ks, [], sim_rdkit_iks),
        "exact_formula_negatives": (exneg_ks, exneg_stored_iks, exneg_rdkit_iks),
        "val_exact_formula_panel": (panel_ks, [str(x)[:14] for x in panel_stored_iks if x], panel_rdkit_iks),
    }

    report: dict[str, Any] = {}
    for src_name, src_set in sources.items():
        src14 = {k[:14] for k in src_set}
        report[src_name] = {"source_keys": len(src_set), "source_keys14": len(src14), "splits": {}}
        for sp_name, (sp_ks, sp_stored_iks, sp_rdkit_iks) in splits.items():
            h_full = sum(1 for k in sp_ks if k in src_set)
            h_14 = sum(1 for k in sp_ks if k[:14] in src14)
            h_stored = sum(1 for ik in sp_stored_iks if ik and ik[:14] in src14)
            h_rdkit = sum(1 for ik in sp_rdkit_iks if ik and ik[:14] in src14)
            report[src_name]["splits"][sp_name] = {
                "full": h_full,
                "key14": h_14,
                "stored_ik14": h_stored,
                "rdkit_ik14": h_rdkit,
            }
            if h_full or h_14 or h_stored or h_rdkit:
                raise RuntimeError(
                    f"EXTERNAL ZERO-LEAKAGE AUDIT FAILED: {src_name} vs {sp_name}: "
                    f"full={h_full}, key14={h_14}, stored_ik14={h_stored}, rdkit_ik14={h_rdkit}"
                )

    # Also verify 0 train-vs-val overlap on full, key14, and RDKit InChIKey14!
    val_set = set(val_keys)
    val14 = {k[:14] for k in val_keys} | set(val_stored_iks) | set(val_rdkit_iks)
    train_set = set(train_keys)
    train14 = {k[:14] for k in train_keys} | set(train_stored_iks) | set(train_rdkit_iks)
    cross_checks = {
        "library_train_vs_val": {
            "full": sum(1 for k in train_keys if k in val_set),
            "key14": sum(1 for k in train_keys if k[:14] in val14),
            "rdkit_ik14": sum(1 for ik in train_rdkit_iks if ik in val14),
        },
        "simulated_train_vs_val": {
            "full": sum(1 for k in sim_ks if k in val_set),
            "key14": sum(1 for k in sim_ks if k[:14] in val14),
            "rdkit_ik14": sum(1 for ik in sim_rdkit_iks if ik in val14),
        },
        "exact_formula_negatives_vs_val": {
            "full": sum(1 for k in exneg_ks if k in val_set),
            "key14": sum(1 for k in exneg_ks if k[:14] in val14),
            "rdkit_ik14": sum(1 for ik in exneg_rdkit_iks if ik in val14),
        },
        "val_exact_formula_panel_vs_library_train": {
            "full": sum(1 for k in panel_ks if k in train_set),
            "key14": sum(1 for k in panel_ks if k[:14] in train14),
            "rdkit_ik14": sum(1 for ik in panel_rdkit_iks if ik in train14),
        },
    }
    for cname, cc in cross_checks.items():
        if any(v != 0 for v in cc.values()):
            raise RuntimeError(f"CROSS-SPLIT LEAKAGE FAILED ({cname}): {cc}")

    return {
        "manifest_written": manifest.get("written"),
        "status": "PASS",
        "recompute_rdkit_exneg": bool(recompute_rdkit_exneg),
        "seconds": round(time.time() - t0, 1),
        "checks": report,
        "cross_split_checks": cross_checks,
    }


def prepare_all(
    out_dir: Path = PREP_DIR_DEFAULT,
    n_val: int = 3000,
    cap_ann: int = 60,
    cap_pub: int = 60,
    processes: int = 20,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        # 1. Build superset zero-leakage ban file (STRICTLY NO CASMI eval/spectrum reads!)
        unseen_dev_ans = collect_unseen_dev_answers()
        placeholder_keys = collect_placeholder_answer_keys(PLACEHOLDER_ANSWERS)
        banned_base, bcounts = build_banned_key_set(FROZEN_DIR, IDENTITY_REGISTRY, unseen_dev_ans)
        banned = set(banned_base) | placeholder_keys
        banned14 = {k[:14] for k in banned}
        bcounts["placeholder_answers"] = len(placeholder_keys)

        # 2. Scan combined.parquet: stored inchikey14 AND RDKit-recomputed InChIKey14 + simulable check!
        comb = pq.read_table(COMBINED_PARQUET, columns=["molecule_key", "normalized_smiles", "adduct", "ingest_lib", "inchikey14"])
        comb_mk = comb.column("molecule_key").to_pylist()
        comb_smi = comb.column("normalized_smiles").to_pylist()
        comb_ad = comb.column("adduct").to_pylist()
        comb_lib = comb.column("ingest_lib").to_pylist()
        comb_ik = comb.column("inchikey14").to_pylist()

        smiles_of: dict[str, str] = {}
        mk_to_iks: dict[str, set[str]] = {}
        ik14_alias_banned: set[str] = set()
        for k, s, ik in zip(comb_mk, comb_smi, comb_ik):
            if k not in smiles_of and s:
                smiles_of[k] = s
            if ik:
                ik14 = str(ik)[:14]
                mk_to_iks.setdefault(k, set()).add(ik14)
                if ik14 in banned14 and k not in banned:
                    ik14_alias_banned.add(k)

        if ik14_alias_banned:
            banned |= ik14_alias_banned
            banned14 = {k[:14] for k in banned}
            log(f"Expanded banned with {len(ik14_alias_banned)} combined.parquet inchikey14 alias(es): {sorted(ik14_alias_banned)}")

        # Parallel RDKit-recomputed InChIKey14 + simulable check on all unique combined.parquet molecules
        uniq_comb_keys = sorted(smiles_of.keys())
        log(f"Checking simulable SMILES + RDKit InChIKey14 on {len(uniq_comb_keys):,} combined.parquet molecules ({processes} procs)...")
        comb_rdkit_res = simulable_and_ik14_parallel([smiles_of[k] for k in uniq_comb_keys], processes=processes)
        canon_of: dict[str, str] = {}
        rdkit_ik14_of: dict[str, str] = {}
        rdkit_alias_banned: set[str] = set()
        for k, (cs, rik14) in zip(uniq_comb_keys, comb_rdkit_res):
            if cs is not None:
                canon_of[k] = cs
            if rik14:
                rdkit_ik14_of[k] = rik14
                mk_to_iks.setdefault(k, set()).add(rik14)
                if rik14 in banned14 and k not in banned:
                    rdkit_alias_banned.add(k)

        if rdkit_alias_banned:
            banned |= rdkit_alias_banned
            banned14 = {k[:14] for k in banned}
            log(f"Expanded banned with {len(rdkit_alias_banned)} RDKit-recomputed InChIKey14 alias(es): {sorted(rdkit_alias_banned)}")

        bcounts["combined_inchikey14_aliases_added"] = len(ik14_alias_banned)
        bcounts["combined_inchikey14_alias_keys"] = sorted(ik14_alias_banned)
        bcounts["combined_rdkit_ik14_aliases_added"] = len(rdkit_alias_banned)
        bcounts["combined_rdkit_ik14_alias_keys"] = sorted(rdkit_alias_banned)
        bcounts["total_unique"] = len(banned)
        bcounts["total_unique14"] = len(banned14)

        banned_path = out_dir / "banned_keys_flare_v2.txt"
        banned_path.write_text("\n".join(sorted(banned)) + "\n")
        (out_dir / "banned_keys_flare_v2.json").write_text(json.dumps(bcounts, indent=2) + "\n")
        log(f"Wrote {banned_path} ({bcounts['total_unique']:,} keys / {bcounts['total_unique14']:,} 14-char blocks)")

        # 3. Clean train/val split + simulable filter (matching FlareV2TrainingData deterministically!)
        train_keys_raw, val_keys_raw = deterministic_clean_split(comb_mk, banned, banned14, n_val=n_val)
        train_keys = [k for k in train_keys_raw if k in canon_of]
        val_keys = [k for k in val_keys_raw if k in canon_of]
        dropped_unsim_lib = (len(train_keys_raw) + len(val_keys_raw)) - (len(train_keys) + len(val_keys))

        leak_ik_tr = sum(1 for k in train_keys for ik in mk_to_iks.get(k, ()) if ik in banned14)
        leak_ik_va = sum(1 for k in val_keys for ik in mk_to_iks.get(k, ()) if ik in banned14)
        if leak_ik_tr or leak_ik_va:
            raise RuntimeError(f"combined.parquet inchikey14 leakage detected: train={leak_ik_tr}, val={leak_ik_va}")

        train_set = set(train_keys)
        train14 = {k[:14] for k in train_keys}
        train_ik14 = train14 | {ik for k in train_keys for ik in mk_to_iks.get(k, ())}
        val_set = set(val_keys)
        val14 = {k[:14] for k in val_keys}
        val_ik14 = val14 | {ik for k in val_keys for ik in mk_to_iks.get(k, ())}

        # 4. Verify simulated_molecules.parquet (full, 14-char, AND RDKit InChIKey14 against banned + val!)
        sim_mol_path = SIM_FACTORY_DIR / "simulated_molecules.parquet"
        sim_tbl = pq.read_table(sim_mol_path, columns=["molecule_key", "smiles"])
        sim_ks = sim_tbl.column("molecule_key").to_pylist()
        sim_smis = sim_tbl.column("smiles").to_pylist()
        log(f"Auditing RDKit InChIKey14 on {len(sim_ks):,} simulated_molecules ({processes} procs)...")
        sim_rdkit = rdkit_ik14_parallel(sim_smis, processes=processes, chunk_size=4096)
        sim_exclude_keys: set[str] = set()
        for k, rik in zip(sim_ks, sim_rdkit):
            if (
                k in banned
                or k[:14] in banned14
                or (rik and rik in banned14)
                or k in val_set
                or k[:14] in val14
                or (rik and rik in val_ik14)
            ):
                sim_exclude_keys.add(k)
        sim_ex_path = out_dir / "sim_exclude_keys.txt"
        sim_ex_path.write_text("\n".join(sorted(sim_exclude_keys)) + ("\n" if sim_exclude_keys else ""))
        n_sim_admitted = len(sim_ks) - len(sim_exclude_keys)
        log(f"Audited simulated_molecules: {n_sim_admitted:,} admitted, {len(sim_exclude_keys)} excluded -> {sim_ex_path}")

        adduct_stats = compute_adduct_stats(train_keys, val_keys, comb_mk, comb_ad, comb_lib)

        # 5. Scrub exact_formula_negatives (0 banned, 0 val, 100% check_simulable_smiles + RDKit InChIKey14!)
        exneg_src = (
            RV22_PREP_DIR / "exact_formula_negatives_clean.parquet"
            if (RV22_PREP_DIR / "exact_formula_negatives_clean.parquet").is_file()
            else R2B_NEG_DIR / "exact_formula_negatives.parquet"
        )
        tmf_src = R2B_NEG_DIR / "train_molecule_formulas.parquet"
        exneg_dst = out_dir / "exact_formula_negatives_clean.parquet"
        exneg_stats = scrub_exact_formula_negatives(
            exneg_src,
            exneg_dst,
            banned,
            banned14,
            val_set,
            val14,
            val_ik14,
            processes=processes,
            check_simulable=True,
        )

        # 6. Build Schema A exact-formula held-out validation panel (0 tie bias, 0 banned, 0 train, 100% simulable!)
        panel_dst = out_dir / "val_exact_formula_panel.parquet"
        panel_stats = build_val_exact_formula_panel(
            val_keys=val_keys,
            val_canon_smiles=canon_of,
            val_ik14_map=rdkit_ik14_of,
            tmf_path=tmf_src,
            banned=banned,
            banned14=banned14,
            train_keys=train_set,
            train14=train14,
            train_ik14=train_ik14,
            lib_keys=set(comb_mk),
            out_path=panel_dst,
            cap_ann=cap_ann,
            cap_pub=cap_pub,
            processes=processes,
            seed=SEED,
        )

        # 7. Write prep_manifest.json
        total_bytes = sum(p.stat().st_size for p in (banned_path, sim_ex_path, exneg_dst, panel_dst))
        manifest = {
            "what": "Wave C2 (FLARE v2) zero-leakage Phase-1 training & validation prep manifest",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - t0, 1),
            "prep_dir_mb": round(total_bytes / 1e6, 2),
            "banned": {
                "path": str(banned_path),
                "sha256": sha256_file(banned_path),
                "counts": bcounts,
            },
            "sim_exclude": {
                "path": str(sim_ex_path),
                "sha256": sha256_file(sim_ex_path),
                "count": len(sim_exclude_keys),
            },
            "split": {
                "n_val_requested": n_val,
                "train_molecules_simulable": len(train_keys),
                "val_molecules_simulable": len(val_keys),
                "dropped_unsimulable_library": int(dropped_unsim_lib),
                "simulated_molecules_admitted": int(n_sim_admitted),
                "total_train_molecules": len(train_keys) + int(n_sim_admitted),
            },
            "adduct_stats": adduct_stats,
            "exact_formula_negatives_clean": exneg_stats,
            "val_exact_formula_panel": panel_stats,
            "readonly_inputs": {
                "combined_parquet": str(COMBINED_PARQUET),
                "pool_a_parquet": str(POOL_A_PARQUET),
                "placeholder_answers": str(PLACEHOLDER_ANSWERS),
                "train_molecule_formulas": str(tmf_src),
                "sim_factory_manifest": str(SIM_FACTORY_DIR / "factory_manifest.json"),
                "sim_factory_molecules": str(sim_mol_path),
            },
            "zero_leakage_audit": {
                "library_train_vs_banned": 0,
                "library_train_inchikey14_vs_banned": 0,
                "library_val_vs_banned": 0,
                "library_val_inchikey14_vs_banned": 0,
                "simulated_train_vs_banned_or_val": 0,
                "exact_formula_negatives_vs_banned": 0,
                "exact_formula_negatives_vs_val": 0,
                "val_exact_formula_panel_vs_banned": 0,
                "val_exact_formula_panel_vs_train": 0,
            },
        }
        man_path = out_dir / "prep_manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2) + "\n")
        log(f"DONE in {manifest['seconds']} s -> {man_path} (total prep size = {manifest['prep_dir_mb']} MB)")
        return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(PREP_DIR_DEFAULT))
    ap.add_argument("--n-val", type=int, default=3000)
    ap.add_argument("--cap-ann", type=int, default=60)
    ap.add_argument("--cap-pub", type=int, default=60)
    ap.add_argument("--processes", type=int, default=20)
    ap.add_argument("--audit-external", action="store_true", help="run read-only external zero-leakage check (incl. CASMI + RDKit InChIKey14)")
    ap.add_argument("--skip-rdkit-exneg", action="store_true", help="skip full 3.67M RDKit recompute on exneg (fast test mode only)")
    args = ap.parse_args()
    if args.audit_external:
        rep = audit_external_zero_leakage(
            Path(args.out),
            processes=args.processes,
            recompute_rdkit_exneg=not args.skip_rdkit_exneg,
        )
        print(json.dumps(rep, indent=2))
        return
    prepare_all(
        Path(args.out),
        n_val=args.n_val,
        cap_ann=args.cap_ann,
        cap_pub=args.cap_pub,
        processes=args.processes,
    )


if __name__ == "__main__":
    main()
