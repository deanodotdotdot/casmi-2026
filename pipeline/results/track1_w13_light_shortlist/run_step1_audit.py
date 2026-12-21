"""W13-A2 Step 1: 0-CU Pre-Shortlist Recall, Pseudo-Unannotated NP Diagnostic & Cache Coverage Audit.

Evaluates unseen dev folds 0-4 (`enveda_natural_products`, `timsbench_plant_standards`,
`public_natural_products`, `gnps_timstof_stress`) on top of `wave_d_s4_t1a_v2_t1c`
(+ `metasci_clean.parquet`) with exact `stage.py` pre-shortlist parity.

STRICT RULES:
  - ZERO CASMI reads (hard-enforced).
  - ZERO GPU allocations (CPU-only, respecting `cpu-budget` & `OMP_NUM_THREADS=1`).
  - Writes ONLY under this worktree's `build/w13a2_shortlist/` and
    `pipeline/results/track1_w13_light_shortlist/`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from pipeline.isomer_rank import (
    REFERENCE_DIR,
    annotation_kind,
    combiner,
    contrastive,
    library_match,
    score,
    scorers,
    shortlist,
    stage as rstage,
    structure_prior,
)
from pipeline.isomer_rank.reference import Reference
from pipeline.paths import INPUTS, OUT
from pipeline.threading_guard import configure_worker_threads

DEV_DATASETS: tuple[str, ...] = (
    "timsbench_plant_standards",
    "enveda_natural_products",
    "public_natural_products",
    "gnps_timstof_stress",
)
NP_DATASETS: frozenset[str] = frozenset({
    "timsbench_plant_standards",
    "enveda_natural_products",
    "public_natural_products",
})
ENS4_WEIGHT_SET = (
    "ranker-mean-of-four-ens4-ab-ema-glacier-fragments-water-substructure-npshare-before-obtainable"
)
ENS4_CKPTS: tuple[str, ...] = (
    "ranker_v2_v2_A_best_ema.pt",
    "ranker_v2_v2_B_best_ema.pt",
    "sim67.pt",
    "final30B.pt",
)
METASCI_PARQUET = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
E180_KEYS_PATH = INPUTS / "isomer_rank" / "e180_only_keys.npy"
DEV04_CUBE_DIR = INPUTS / "dev04_cube"

WORK_OUT = OUT / "w13a2_shortlist"
FIX3_ROOT = WORK_OUT / "fix3"
DEV04_CAND_ROOT = WORK_OUT / "dev04_candidates"
ENS4_CACHE_ROOT = WORK_OUT / "ens4_cosines"
RESULT_DIR = ROOT / "pipeline" / "results" / "track1_w13_light_shortlist"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def assert_no_casmi(items) -> None:
    for x in items:
        if "casmi" in str(x).lower():
            raise PermissionError(f"STRICT CASMI LOCK violated: {x!r}")


def load_eval_answers(ds: str) -> dict[str, set[str]]:
    assert_no_casmi([ds])
    idx = json.loads((INPUTS / "evaluation" / "index.json").read_text())
    ans_path = Path(idx["datasets"][ds]["answers"])
    df = pd.read_parquet(ans_path)
    out: dict[str, set[str]] = {}
    id_col = "case_id" if "case_id" in df.columns else "molecule_id"
    key_col = "metric_key" if "metric_key" in df.columns else ("accepted_keys" if "accepted_keys" in df.columns else "key")
    for mid, val in zip(df[id_col].tolist(), df[key_col].tolist()):
        s = out.setdefault(str(mid), set())
        if isinstance(val, (list, tuple, np.ndarray)):
            s.update(str(k) for k in val if k is not None)
        elif val is not None:
            s.add(str(val))
    return out


def load_eval_cho_mols(ds: str) -> set[str]:
    assert_no_casmi([ds])
    idx = json.loads((INPUTS / "evaluation" / "index.json").read_text())
    ans_path = Path(idx["datasets"][ds]["answers"])
    df = pd.read_parquet(ans_path)
    out: set[str] = set()
    id_col = "case_id" if "case_id" in df.columns else "molecule_id"
    fcol = None
    for c in ("formula", "molecular_formula", "neutral_formula"):
        if c in df.columns:
            fcol = c
            break
    if fcol is None:
        return out
    import re
    pat = re.compile(r"^[CHO0-9]+$")
    for mid, f in zip(df[id_col].tolist(), df[fcol].tolist()):
        if isinstance(f, str) and pat.match(f) and "C" in f:
            out.add(str(mid))
    return out


def filter_candidates_to_dev04(ds: str, keep_mols: list[str]) -> Path:
    """Filter Fix 3 candidates.parquet to dev04 molecules once and save valid stage output."""
    out_dir = DEV04_CAND_ROOT / ds
    cand_out = out_dir / "candidates.parquet"
    mol_out = out_dir / "molecules.parquet"
    rec_out = out_dir / "record.json"
    if cand_out.exists() and mol_out.exists() and rec_out.exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = FIX3_ROOT / ds / "formula_to_isomer"
    src_cand = src_dir / "candidates.parquet"
    src_mol = src_dir / "molecules.parquet"
    src_rec = src_dir / "record.json"
    keep_set = pa.array(keep_mols, type=pa.string())
    t_mol = pq.read_table(src_mol)
    t_mol_f = t_mol.filter(pc.is_in(t_mol["molecule_id"], value_set=keep_set))
    t_cand = pq.read_table(src_cand)
    t_cand_f = t_cand.filter(pc.is_in(t_cand["molecule_id"], value_set=keep_set))
    pq.write_table(t_mol_f, mol_out)
    pq.write_table(t_cand_f, cand_out)
    rec = json.loads(src_rec.read_text())
    rec["w13a2_filtered_dev04"] = True
    rec["n_molecules_filtered"] = int(t_mol_f.num_rows)
    rec["n_candidates_filtered"] = int(t_cand_f.num_rows)
    rec_out.write_text(json.dumps(rec, indent=1) + "\n")
    log(f"  [{ds}] filtered Fix3 candidates: {t_cand.num_rows:,} -> {t_cand_f.num_rows:,} rows ({t_mol_f.num_rows} mols)")
    return out_dir


def compute_or_load_ens4(
    ds: str,
    cand_dir: Path,
    spec_dir: Path,
    molecules: list[str],
    mol: np.ndarray,
    keys: pa.Array,
    processes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (or load cached) exact ens4_AB_ema zscore_mean cosines matching stage.py."""
    ENS4_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    cache_path = ENS4_CACHE_ROOT / f"{ds}.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        if len(z["cos"]) == len(mol):
            return z["cos"], z["without_cosine"], z["per_ckpt"]
    log(f"  [{ds}] computing ens4_AB_ema cosines for {len(mol):,} rows on {processes} procs...")
    t0 = time.time()
    spec = rstage.read_spectra(spec_dir, molecules, ranker_columns=True)
    smiles_col = pq.read_table(cand_dir / "candidates.parquet", columns=["smiles"]).column("smiles")
    d = pc.dictionary_encode(keys.combine_chunks() if hasattr(keys, "combine_chunks") else keys)
    ki = d.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    n_uniq = len(d.dictionary)
    first_pos = np.empty(n_uniq, dtype=np.int64)
    first_pos[ki[::-1]] = np.arange(len(ki) - 1, -1, -1, dtype=np.int64)
    uniq_smiles = smiles_col.take(pa.array(first_pos))
    rankers = [
        contrastive.Ranker(INPUTS / "isomer_rank" / "ranker" / fn, threads=max(1, processes), log=lambda _m: None)
        for fn in ENS4_CKPTS
    ]
    res = contrastive.cosines_of_several(
        rankers,
        mol,
        ki,
        lambda codes: uniq_smiles.take(pa.array(codes)).to_pylist(),
        spec,
        len(molecules),
        "formate_equal",
        processes=processes,
        log=lambda m: log(f"    [{ds}] {m}"),
        pooling="weighted-mean",
    )
    parts = [np.asarray(x["cosine"], dtype=np.float64) for x in res]
    per_ckpt = np.stack(parts, axis=0).astype(np.float32)
    cos_raw = scorers.combine_checkpoint_cosines(parts, mol, mode="zscore_mean")
    cos, without_cosine, _ = scorers.fill_missing_cosines(cos_raw, mol, len(molecules))
    np.savez_compressed(cache_path, cos=cos, without_cosine=without_cosine, per_ckpt=per_ckpt)
    log(f"  [{ds}] ens4 cosines done in {time.time() - t0:.1f}s (without_cosine={int(without_cosine.sum())})")
    return cos, without_cosine, per_ckpt


def compute_noref_promoted_mask(
    ds: str,
    ref: Reference,
    molecules: list[str],
    mol: np.ndarray,
    keys: pa.Array,
    spec: dict,
) -> np.ndarray:
    """Compute exact wave_d_s4_t1a_v2_t1c (+ metasci) noref library promotion per molecule."""
    hide_path = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "hide_noref.parquet"
    res = library_match.apply_library_matching(
        reference=ref,
        mol=mol,
        keys=keys,
        molecules=molecules,
        spec=spec,
        hide=hide_path,
        total_score=np.zeros(len(mol), dtype=np.float64),
        library_mode="fragment_max",
        library_metric="entropy",
        library_cross_adduct=True,
        library_min_matched=4,
        library_polarity_blend=0.75,
        library_min_linear_cosine=0.50,
        lib_weight=0.0,
        lib_floor=0.0,
        multi_adduct_bonus=0.0,
        e180_exclude_keys=E180_KEYS_PATH,
        eff_e180_policy="high_gate",
        e180_high_gate_cutoff=0.90,
        e180_high_gate_min_matched=4,
        listnet_cfg=None,
        log=lambda _m: None,
    )
    library = res["library"]
    e180_mask = res["e180_mask"]
    order_cutoff = library_match.effective_library_cutoff(
        0.75,
        mol,
        spec,
        light_cutoff=0.80,
        light_precursor_mz=350.0,
        e180_mask=e180_mask,
        e180_high_gate_cutoff=0.90,
    )
    promoted_row = np.isfinite(library) & (library >= order_cutoff)
    mol_promoted = np.zeros(len(molecules), dtype=bool)
    if promoted_row.any():
        mol_promoted[np.unique(mol[promoted_row])] = True
    return mol_promoted


def load_cache_sets() -> dict[str, Any]:
    """Load exact cached keys/SMILES sets from GLACIER v2, ICEBERG, FLARE cache, and dev04_cube."""
    t0 = time.time()
    out: dict[str, Any] = {}
    # 1. GLACIER v2 pos (timsTOF/e{20,35,40,60}) -> union of SMILES in pos store
    g2_pos_smiles: set[str] = set()
    g2_pos_by_e: dict[str, set[str]] = {}
    pos_root = INPUTS / "glacier_v2" / "simulations_pos" / "timsTOF"
    for ed in sorted(pos_root.iterdir()):
        if not ed.is_dir():
            continue
        s_e: set[str] = set()
        for p in ed.glob("*.parquet"):
            col = pq.read_table(p, columns=["smiles"]).column("smiles").to_pylist()
            s_e.update(col)
        g2_pos_by_e[ed.name] = s_e
        g2_pos_smiles.update(s_e)
    out["g2_pos_smiles"] = g2_pos_smiles
    out["g2_pos_by_e"] = g2_pos_by_e

    # 2. GLACIER v2 neg ({MH_neg,MFormate_neg,MCl_neg}/timsTOF/e*)
    g2_neg_smiles: set[str] = set()
    neg_root = INPUTS / "glacier_v2" / "simulations_neg"
    for p in neg_root.rglob("*.parquet"):
        col = pq.read_table(p, columns=["smiles"]).column("smiles").to_pylist()
        g2_neg_smiles.update(col)
    out["g2_neg_smiles"] = g2_neg_smiles

    # 3. ICEBERG timsTOF
    ice_smiles: set[str] = set()
    ice_root = INPUTS / "iceberg_timstof" / "simulations"
    for p in ice_root.rglob("*.parquet"):
        col = pq.read_table(p, columns=["smiles"]).column("smiles").to_pylist()
        ice_smiles.update(col)
    out["ice_smiles"] = ice_smiles

    # 4. FLARE cache: keyed by (molecule_id, key) per cache subdir (v1: aw=0.3, v2: aw=1.0)
    fl_v1_pairs: set[tuple[str, str]] = set()
    fl_v2_pairs: set[tuple[str, str]] = set()
    fc_root = INPUTS / "flare" / "cache"
    for d in sorted(fc_root.iterdir()):
        if not d.is_dir():
            continue
        meta = json.loads((d / "meta.json").read_text())
        aw = float(meta.get("adduct_weights", {}).get("[M+CH2O2-H]-", 0.3))
        tgt = fl_v2_pairs if aw >= 0.99 else fl_v1_pairs
        for p in d.glob("*.parquet"):
            t = pq.read_table(p, columns=["molecule_id", "smiles"])
            for m, smi in zip(t.column("molecule_id").to_pylist(), t.column("smiles").to_pylist()):
                tgt.add((m, smi))
    out["fl_v1_pairs"] = fl_v1_pairs
    out["fl_v2_pairs"] = fl_v2_pairs

    # 5. dev04_cube base_candidates (dataset, molecule_id, key)
    bc = pq.read_table(DEV04_CUBE_DIR / "base_candidates.parquet", columns=["dataset", "molecule_id", "key"])
    cube_pairs: set[tuple[str, str, str]] = set(
        zip(
            bc.column("dataset").to_pylist(),
            bc.column("molecule_id").to_pylist(),
            bc.column("key").to_pylist(),
        )
    )
    out["cube_pairs"] = cube_pairs
    log(
        f"Loaded cache indexes in {time.time() - t0:.1f}s: "
        f"g2_pos={len(g2_pos_smiles):,} smiles, g2_neg={len(g2_neg_smiles):,} smiles, "
        f"ice={len(ice_smiles):,} smiles, fl_v1={len(fl_v1_pairs):,}, fl_v2={len(fl_v2_pairs):,}, "
        f"cube={len(cube_pairs):,} pairs"
    )
    return out


def select_shortlist_variant(
    mol: np.ndarray,
    s1_base: np.ndarray,
    s1_soft: np.ndarray,
    formula_rank: np.ndarray,
    ann: np.ndarray,
    n_mol: int,
    mol_mask: np.ndarray | None,
    k_var: int,
    use_soft: bool,
    annotated_quota: int | None,
) -> np.ndarray:
    """Exact shortlist row selection supporting global or molecule-masked selective variants."""
    if mol_mask is None or bool(mol_mask.all()):
        s1_use = s1_soft if use_soft else s1_base
        return shortlist.rows(
            mol, s1_use, formula_rank, n=k_var,
            annotated=ann if annotated_quota is not None else None,
            annotated_quota=annotated_quota,
        )
    # Selective: molecules in mol_mask get (k_var, s1_soft/s1_base, aq); others get base_K100 (s1_base, K=100, aq=None)
    row_in = mol_mask[mol]
    idx_in = np.flatnonzero(row_in)
    idx_out = np.flatnonzero(~row_in)
    parts = []
    if len(idx_in):
        s1_use = s1_soft[idx_in] if use_soft else s1_base[idx_in]
        sel_in = shortlist.rows(
            mol[idx_in], s1_use, formula_rank[idx_in], n=k_var,
            annotated=ann[idx_in] if annotated_quota is not None else None,
            annotated_quota=annotated_quota,
        )
        parts.append(idx_in[sel_in])
    if len(idx_out):
        sel_out = shortlist.rows(mol[idx_out], s1_base[idx_out], formula_rank[idx_out], n=100)
        parts.append(idx_out[sel_out])
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return np.sort(np.concatenate(parts)).astype(np.int64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=7)
    args = ap.parse_args()
    configure_worker_threads(1)

    assert_no_casmi(DEV_DATASETS)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_OUT.mkdir(parents=True, exist_ok=True)

    mol_meta = pd.read_parquet(DEV04_CUBE_DIR / "molecules.parquet")
    log(f"Loaded dev04_cube molecules.parquet: {len(mol_meta)} total, {int(mol_meta['is_dev04'].sum())} is_dev04")

    cfg_base = combiner.configure(
        ENS4_WEIGHT_SET, [], score.Q, log=lambda _m: None,
        npflag_before_shortlist=True, npobt_before_shortlist=True,
    )
    sw = cfg_base.shortlist_weights
    base_fo = combiner.resolve(combiner.FORMULA_ONLY)

    # Open reference + MetaSci once
    log(f"Opening Reference({REFERENCE_DIR}) + MetaSci({METASCI_PARQUET})...")
    ref_full = Reference(REFERENCE_DIR).with_extra_parquet(METASCI_PARQUET)
    cache_sets = load_cache_sets()

    # Define variants: (name, K, use_soft, aq, selector)
    # selector in {"global", "light350", "unpromoted", "light350_unpromoted"}
    VARIANTS: list[tuple[str, int, bool, int | None, str]] = [
        ("base_K100", 100, False, None, "global"),
        ("global_K200_full", 200, False, None, "global"),
        ("global_K200_half_noobt", 200, True, None, "global"),
        ("global_K200_half_noobt_aq100", 200, True, 100, "global"),
        ("light350_K200_half_noobt", 200, True, None, "light350"),
        ("light350_K200_half_noobt_aq100", 200, True, 100, "light350"),
        ("unpromoted_K200_half_noobt", 200, True, None, "unpromoted"),
        ("unpromoted_K200_half_noobt_aq100", 200, True, 100, "unpromoted"),
        ("light350_unpromoted_K200_half_noobt", 200, True, None, "light350_unpromoted"),
        ("light350_unpromoted_K200_half_noobt_aq100", 200, True, 100, "light350_unpromoted"),
    ]

    # Per-molecule records for aggregation across all 4 datasets
    mol_records: list[dict[str, Any]] = []
    # Per-variant cache stats & boundary counts
    cache_stats: dict[str, dict[str, int]] = {
        v[0]: {
            "total_shortlist_rows": 0,
            "net_new_pairs": 0,
            "net_new_in_cube": 0,
            "net_new_fl_v1_hit": 0,
            "net_new_fl_v2_hit": 0,
            "net_new_g2_pos_hit": 0,
            "net_new_g2_pos_needed": 0,
            "net_new_g2_neg_hit": 0,
            "net_new_g2_neg_needed": 0,
            "net_new_ice_hit": 0,
            "net_new_ice_needed": 0,
        }
        for v in VARIANTS
    }
    net_new_uniq_smiles: dict[str, set[str]] = {v[0]: set() for v in VARIANTS}
    net_new_uncached_g2_pos_smiles: dict[str, set[str]] = {v[0]: set() for v in VARIANTS}
    net_new_uncached_g2_neg_smiles: dict[str, set[str]] = {v[0]: set() for v in VARIANTS}
    net_new_uncached_ice_smiles: dict[str, set[str]] = {v[0]: set() for v in VARIANTS}

    # Pseudo-unannotated NP diagnostic accumulators (on np_0_4 is_dev04 molecules)
    pseudo_flag_hits: dict[str, list[int]] = {v[0]: [] for v in VARIANTS}
    pseudo_full_hits: dict[str, list[int]] = {v[0]: [] for v in VARIANTS}
    pseudo_flag_mols: list[dict[str, Any]] = []

    # Save exact transition molecules per variant for Step 2 analysis
    transitions_by_var: dict[str, list[dict[str, Any]]] = {v[0]: [] for v in VARIANTS}

    for ds in DEV_DATASETS:
        log(f"=== Processing {ds} ===")
        ds_meta = mol_meta[mol_meta["dataset"] == ds].copy()
        keep_mols = ds_meta["molecule_id"].tolist()
        meta_by_mid = ds_meta.set_index("molecule_id").to_dict(orient="index")
        cho_mols = load_eval_cho_mols(ds)

        cand_dir = filter_candidates_to_dev04(ds, keep_mols)
        spec_dir = INPUTS / "evaluation_runs" / ds / "up_to_3_spectra" / "spectra" / "spectra.parquet"

        # Load candidates table
        t_cand = pq.read_table(
            cand_dir / "candidates.parquet",
            columns=[
                "molecule_id", "formula_key", "formula_rank", "formula_llr", "key", "smiles",
                "pmid_count", "patent_count", "n_taxa", "np_score", *score.ANNOTATION_FLAGS,
            ],
        )
        t_mol = pq.read_table(cand_dir / "molecules.parquet", columns=["molecule_id"])
        molecules = t_mol.column("molecule_id").to_pylist()
        n_mol = len(molecules)
        mid_to_idx = {m: i for i, m in enumerate(molecules)}
        cand_mids = t_cand.column("molecule_id").to_pylist()
        mol = np.array([mid_to_idx[m] for m in cand_mids], dtype=np.int64)
        keys = t_cand.column("key").combine_chunks().cast(pa.string())
        keys_np = np.asarray(keys.to_pylist(), dtype=object)
        smiles_list = t_cand.column("smiles").to_pylist()

        col = {
            "formula_rank": t_cand.column("formula_rank").to_numpy(zero_copy_only=False).astype(np.int64),
            "formula_llr": t_cand.column("formula_llr").to_numpy(zero_copy_only=False).astype(np.float64),
            "pmid_count": t_cand.column("pmid_count").to_numpy(zero_copy_only=False).astype(np.float64),
            "patent_count": t_cand.column("patent_count").to_numpy(zero_copy_only=False).astype(np.float64),
            "n_taxa": t_cand.column("n_taxa").to_numpy(zero_copy_only=False).astype(np.float64),
        }
        for fl_name in score.ANNOTATION_FLAGS:
            col[fl_name] = t_cand.column(fl_name).to_numpy(zero_copy_only=False).astype(bool)

        # 1. ens4 cosines
        cos, without_cosine, _ = compute_or_load_ens4(ds, cand_dir, spec_dir, molecules, mol, keys, args.processes)
        spec = rstage.read_spectra(spec_dir, molecules, ranker_columns=True)

        # 2. Library promotion status under wave_d_s4_t1a_v2_t1c (+ metasci) noref
        mol_promoted = compute_noref_promoted_mask(ds, ref_full, molecules, mol, keys, spec)
        mol_mass = np.array([float(meta_by_mid[m]["neutral_mass"]) for m in molecules], dtype=np.float64)
        mol_light350 = mol_mass <= 350.0
        mol_unprom = ~mol_promoted
        mol_light_unprom = mol_light350 & mol_unprom
        mol_is_dev04 = np.array([bool(meta_by_mid[m]["is_dev04"]) for m in molecules], dtype=bool)
        mol_has_pos = np.array([bool(meta_by_mid[m]["has_pos_query"]) for m in molecules], dtype=bool)
        mol_has_neg = np.array([bool(meta_by_mid[m]["has_neg_query"]) for m in molecules], dtype=bool)
        mol_has_nak = np.array([bool(meta_by_mid[m]["has_na_k"]) for m in molecules], dtype=bool)

        log(
            f"  [{ds}] n_mol={n_mol} (is_dev04={int(mol_is_dev04.sum())}), "
            f"promoted={int(mol_promoted[mol_is_dev04].sum())}, "
            f"light<=350={int(mol_light350[mol_is_dev04].sum())}, "
            f"light&!prom={int(mol_light_unprom[mol_is_dev04].sum())}"
        )

        # 3. Pre-shortlist spreads & s1 scores (exact stage.py parity)
        ann = score.annotated(col)
        np_vals = t_cand.column("np_score").to_numpy(zero_copy_only=False).astype(np.float64)
        wa, wp = float(cfg_base.weights["np_annotated"]), float(cfg_base.weights["np_pubchem_only"])
        share = structure_prior.share_spread(mol, ann, np_vals, wa, wp)

        fl = annotation_kind.flagged(col)
        flag_np = annotation_kind.spread(ann, fl, cfg_base.weights["npflag"])
        ob = annotation_kind.obtainable(keys, annotation_kind.default_table())
        flag_obt = annotation_kind.spread(ann, ob, cfg_base.weights["npobt"])

        a_arr = np.where(without_cosine, float(base_fo["a"]), float(sw["a"]))
        lam_arr = np.where(without_cosine, float(base_fo["lambda"]), float(sw["lambda"]))
        b_arr = np.where(without_cosine, 0.0, float(sw["b"]))
        c_clean = np.where(without_cosine[mol], 0.0, cos)

        s1_base = score.terms(
            ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
            a_arr, lam_arr, score.Q, n_mol,
            cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0,
            spread=share * (flag_np * flag_obt),
        )["score"]
        s1_soft = score.terms(
            ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
            a_arr, lam_arr, score.Q, n_mol,
            cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0,
            spread=share * (flag_np ** 0.5),
        )["score"]

        # Ground truth answer row mask
        acc_by_mid = load_eval_answers(ds)
        is_ans_row = np.zeros(len(mol), dtype=bool)
        for i in range(len(mol)):
            if keys_np[i] in acc_by_mid.get(molecules[mol[i]], set()):
                is_ans_row[i] = True
        mol_in_cands = np.zeros(n_mol, dtype=bool)
        if is_ans_row.any():
            mol_in_cands[np.unique(mol[is_ans_row])] = True

        # Run all variants
        selector_masks = {
            "global": None,
            "light350": mol_light350,
            "unpromoted": mol_unprom,
            "light350_unpromoted": mol_light_unprom,
        }
        short_by_var: dict[str, np.ndarray] = {}
        hit_by_var: dict[str, np.ndarray] = {}
        for vname, k_var, use_soft, aq, sel_name in VARIANTS:
            short_idx = select_shortlist_variant(
                mol, s1_base, s1_soft, col["formula_rank"], ann, n_mol,
                selector_masks[sel_name], k_var, use_soft, aq,
            )
            short_by_var[vname] = short_idx
            hit_m = np.zeros(n_mol, dtype=bool)
            ans_in_short = short_idx[is_ans_row[short_idx]]
            if len(ans_in_short):
                hit_m[np.unique(mol[ans_in_short])] = True
            hit_by_var[vname] = hit_m

        # Record per-molecule recall & transitions (for is_dev04 molecules)
        base_hit = hit_by_var["base_K100"]
        for mi, mid in enumerate(molecules):
            if not mol_is_dev04[mi]:
                continue
            mm = meta_by_mid[mid]
            rec = {
                "dataset": ds,
                "molecule_id": mid,
                "is_np": ds in NP_DATASETS,
                "pubchem_only": bool(mm["pubchem_only"]),
                "neutral_mass": float(mm["neutral_mass"]),
                "is_light_le348": bool(mm["is_light_le348"]),
                "is_light_le350": bool(mol_light350[mi]),
                "is_promoted": bool(mol_promoted[mi]),
                "is_cho": mid in cho_mols,
                "in_cands": bool(mol_in_cands[mi]),
            }
            for vname, *_ in VARIANTS:
                rec[f"hit_{vname}"] = bool(hit_by_var[vname][mi])
                if vname != "base_K100" and (hit_by_var[vname][mi] != base_hit[mi]):
                    transitions_by_var[vname].append({
                        "dataset": ds,
                        "molecule_id": mid,
                        "delta": 1 if hit_by_var[vname][mi] else -1,
                        "pubchem_only": bool(mm["pubchem_only"]),
                        "neutral_mass": float(mm["neutral_mass"]),
                        "is_promoted": bool(mol_promoted[mi]),
                        "is_np": ds in NP_DATASETS,
                    })
            mol_records.append(rec)

        # Cache coverage audit on net-new boundary rows (only is_dev04 molecules!)
        base_set = set(short_by_var["base_K100"].tolist())
        for vname, *_ in VARIANTS:
            sh = short_by_var[vname]
            sh_dev = sh[mol_is_dev04[mol[sh]]]
            cs = cache_stats[vname]
            cs["total_shortlist_rows"] += int(len(sh_dev))
            if vname == "base_K100":
                continue
            net_new_idx = np.array([r for r in sh_dev.tolist() if r not in base_set], dtype=np.int64)
            cs["net_new_pairs"] += int(len(net_new_idx))
            for r in net_new_idx.tolist():
                mi = int(mol[r])
                mid = molecules[mi]
                k = str(keys_np[r])
                smi = str(smiles_list[r])
                net_new_uniq_smiles[vname].add(smi)
                if (ds, mid, k) in cache_sets["cube_pairs"]:
                    cs["net_new_in_cube"] += 1
                if (mid, smi) in cache_sets["fl_v1_pairs"]:
                    cs["net_new_fl_v1_hit"] += 1
                if (mid, smi) in cache_sets["fl_v2_pairs"]:
                    cs["net_new_fl_v2_hit"] += 1
                if mol_has_pos[mi]:
                    cs["net_new_g2_pos_needed"] += 1
                    if smi in cache_sets["g2_pos_smiles"]:
                        cs["net_new_g2_pos_hit"] += 1
                    else:
                        net_new_uncached_g2_pos_smiles[vname].add(smi)
                if mol_has_neg[mi]:
                    cs["net_new_g2_neg_needed"] += 1
                    if smi in cache_sets["g2_neg_smiles"]:
                        cs["net_new_g2_neg_hit"] += 1
                    else:
                        net_new_uncached_g2_neg_smiles[vname].add(smi)
                if mol_has_nak[mi] and not mol_has_neg[mi]:
                    # ICEBERG backfill runs on Na/K-only / no_g2 molecules
                    cs["net_new_ice_needed"] += 1
                    if smi in cache_sets["ice_smiles"]:
                        cs["net_new_ice_hit"] += 1
                    else:
                        net_new_uncached_ice_smiles[vname].add(smi)

        # Pseudo-unannotated NP diagnostic (np_0_4 only!)
        if ds in NP_DATASETS:
            # (a) mask_flags: mask in_coconut, in_taxonomy, obtainable on answer rows at pre-shortlist time
            fl_masked = fl.copy()
            ob_masked = ob.copy()
            fl_masked[is_ans_row] = False
            ob_masked[is_ans_row] = False
            flag_np_m = annotation_kind.spread(ann, fl_masked, cfg_base.weights["npflag"])
            flag_obt_m = annotation_kind.spread(ann, ob_masked, cfg_base.weights["npobt"])
            s1_base_mf = score.terms(
                ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
                a_arr, lam_arr, score.Q, n_mol,
                cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0,
                spread=share * (flag_np_m * flag_obt_m),
            )["score"]
            s1_soft_mf = score.terms(
                ann, mol, col["formula_llr"], col["pmid_count"], col["patent_count"],
                a_arr, lam_arr, score.Q, n_mol,
                cosine=c_clean, b=b_arr, n_taxa=col["n_taxa"], organism=0.0,
                spread=share * (flag_np_m ** 0.5),
            )["score"]

            # (b) mask_full_pubonly: mask answer rows to completely unannotated PubChem-only at pre-shortlist time
            ann_mp = ann.copy()
            ann_mp[is_ans_row] = False
            pmid_mp = col["pmid_count"].copy()
            pat_mp = col["patent_count"].copy()
            taxa_mp = col["n_taxa"].copy()
            pmid_mp[is_ans_row] = 0.0
            pat_mp[is_ans_row] = 0.0
            taxa_mp[is_ans_row] = 0.0
            share_mp = structure_prior.share_spread(mol, ann_mp, np_vals, wa, wp)
            flag_np_mp = annotation_kind.spread(ann_mp, fl_masked, cfg_base.weights["npflag"])
            flag_obt_mp = annotation_kind.spread(ann_mp, ob_masked, cfg_base.weights["npobt"])
            s1_base_mp = score.terms(
                ann_mp, mol, col["formula_llr"], pmid_mp, pat_mp,
                a_arr, lam_arr, score.Q, n_mol,
                cosine=c_clean, b=b_arr, n_taxa=taxa_mp, organism=0.0,
                spread=share_mp * (flag_np_mp * flag_obt_mp),
            )["score"]
            s1_soft_mp = score.terms(
                ann_mp, mol, col["formula_llr"], pmid_mp, pat_mp,
                a_arr, lam_arr, score.Q, n_mol,
                cosine=c_clean, b=b_arr, n_taxa=taxa_mp, organism=0.0,
                spread=share_mp * (flag_np_mp ** 0.5),
            )["score"]

            for vname, k_var, use_soft, aq, sel_name in VARIANTS:
                sh_mf = select_shortlist_variant(
                    mol, s1_base_mf, s1_soft_mf, col["formula_rank"], ann, n_mol,
                    selector_masks[sel_name], k_var, use_soft, aq,
                )
                hm_mf = np.zeros(n_mol, dtype=bool)
                a_mf = sh_mf[is_ans_row[sh_mf]]
                if len(a_mf):
                    hm_mf[np.unique(mol[a_mf])] = True

                sh_mp = select_shortlist_variant(
                    mol, s1_base_mp, s1_soft_mp, col["formula_rank"], ann_mp, n_mol,
                    selector_masks[sel_name], k_var, use_soft, aq,
                )
                hm_mp = np.zeros(n_mol, dtype=bool)
                a_mp = sh_mp[is_ans_row[sh_mp]]
                if len(a_mp):
                    hm_mp[np.unique(mol[a_mp])] = True

                for mi in range(n_mol):
                    if mol_is_dev04[mi]:
                        pseudo_flag_hits[vname].append(int(hm_mf[mi]))
                        pseudo_full_hits[vname].append(int(hm_mp[mi]))

            for mi, mid in enumerate(molecules):
                if mol_is_dev04[mi]:
                    pseudo_flag_mols.append({
                        "dataset": ds,
                        "molecule_id": mid,
                        "is_light_le350": bool(mol_light350[mi]),
                        "is_promoted": bool(mol_promoted[mi]),
                    })

    # Aggregate recall summary across slices
    df = pd.DataFrame(mol_records)
    slice_defs = {
        "enveda_0_4": df["dataset"] == "enveda_natural_products",
        "timsbench": df["dataset"] == "timsbench_plant_standards",
        "public_np_0_4": df["dataset"] == "public_natural_products",
        "np_0_4": df["is_np"],
        "gnps_0_4": df["dataset"] == "gnps_timstof_stress",
        "dev_0_4": np.ones(len(df), dtype=bool),
        "dev_annotated": ~df["pubchem_only"],
        "dev_pubchem_only": df["pubchem_only"],
        "np_light_le348": df["is_np"] & df["is_light_le348"],
        "np_cho": df["is_np"] & df["is_cho"],
        "dev_light_le350": df["is_light_le350"],
        "dev_unpromoted": ~df["is_promoted"],
        "dev_light350_unpromoted": df["is_light_le350"] & (~df["is_promoted"]),
    }

    recall_summary: dict[str, dict[str, Any]] = {}
    base_col = df["hit_base_K100"].to_numpy(bool)
    for vname, *_ in VARIANTS:
        v_col = df[f"hit_{vname}"].to_numpy(bool)
        s_out = {}
        for sname, mask in slice_defs.items():
            m = np.asarray(mask, bool)
            n_s = int(m.sum())
            h_s = int(v_col[m].sum())
            gained = int((v_col[m] & ~base_col[m]).sum())
            evicted = int((~v_col[m] & base_col[m]).sum())
            s_out[sname] = {
                "n": n_s,
                "hits": h_s,
                "recall": round(h_s / max(1, n_s), 5),
                "gained": gained,
                "evicted": evicted,
            }
        recall_summary[vname] = s_out

    # Pseudo-unannotated NP summary
    pseudo_df = pd.DataFrame(pseudo_flag_mols)
    pseudo_summary: dict[str, dict[str, Any]] = {}
    pf_base = np.array(pseudo_flag_hits["base_K100"], dtype=bool)
    pp_base = np.array(pseudo_full_hits["base_K100"], dtype=bool)
    n_np = len(pf_base)
    light_np_mask = pseudo_df["is_light_le350"].to_numpy(bool)
    for vname, *_ in VARIANTS:
        pf_v = np.array(pseudo_flag_hits[vname], dtype=bool)
        pp_v = np.array(pseudo_full_hits[vname], dtype=bool)
        pseudo_summary[vname] = {
            "np_0_4_n": n_np,
            "mask_flags_hits": int(pf_v.sum()),
            "mask_flags_recall": round(float(pf_v.mean()), 5),
            "mask_flags_gained": int((pf_v & ~pf_base).sum()),
            "mask_flags_evicted": int((~pf_v & pf_base).sum()),
            "mask_flags_light350_gained": int((pf_v[light_np_mask] & ~pf_base[light_np_mask]).sum()),
            "mask_full_pubonly_hits": int(pp_v.sum()),
            "mask_full_pubonly_recall": round(float(pp_v.mean()), 5),
            "mask_full_pubonly_gained": int((pp_v & ~pp_base).sum()),
            "mask_full_pubonly_evicted": int((~pp_v & pp_base).sum()),
            "mask_full_pubonly_light350_gained": int((pp_v[light_np_mask] & ~pp_base[light_np_mask]).sum()),
        }

    # Finalize cache stats with unique uncached SMILES counts & hit rates
    base_rows = cache_stats["base_K100"]["total_shortlist_rows"]
    cache_summary: dict[str, dict[str, Any]] = {}
    for vname, *_ in VARIANTS:
        cs = dict(cache_stats[vname])
        nn = cs["net_new_pairs"]
        cs["shortlist_multiplier"] = round(cs["total_shortlist_rows"] / max(1, base_rows), 4)
        cs["net_new_unique_smiles"] = len(net_new_uniq_smiles[vname])
        cs["net_new_uncached_g2_pos_smiles"] = len(net_new_uncached_g2_pos_smiles[vname])
        cs["net_new_uncached_g2_neg_smiles"] = len(net_new_uncached_g2_neg_smiles[vname])
        cs["net_new_uncached_ice_smiles"] = len(net_new_uncached_ice_smiles[vname])
        cs["net_new_fl_v1_hit_rate"] = round(cs["net_new_fl_v1_hit"] / max(1, nn), 4)
        cs["net_new_fl_v2_hit_rate"] = round(cs["net_new_fl_v2_hit"] / max(1, nn), 4)
        cs["net_new_g2_pos_hit_rate"] = round(cs["net_new_g2_pos_hit"] / max(1, cs["net_new_g2_pos_needed"]), 4)
        cs["net_new_g2_neg_hit_rate"] = round(cs["net_new_g2_neg_hit"] / max(1, cs["net_new_g2_neg_needed"]), 4)
        cs["net_new_ice_hit_rate"] = round(cs["net_new_ice_hit"] / max(1, cs["net_new_ice_needed"]), 4)
        cs["net_new_in_cube_rate"] = round(cs["net_new_in_cube"] / max(1, nn), 4)
        cache_summary[vname] = cs

    out_obj = {
        "schema_version": "w13a2_step1_audit/v1",
        "baseline_profile": "wave_d_s4_t1a_v2_t1c + metasci_clean.parquet",
        "n_dev04_molecules": int(len(df)),
        "recall_summary": recall_summary,
        "pseudo_unannotated_np": pseudo_summary,
        "cache_coverage": cache_summary,
        "transitions_count": {k: len(v) for k, v in transitions_by_var.items()},
        "transitions": transitions_by_var,
    }
    out_json = RESULT_DIR / "step1_audit.json"
    out_json.write_text(json.dumps(out_obj, indent=2) + "\n")
    log(f"Wrote {out_json}")

    # Pretty-print concise summary tables
    print("\n=== STEP 1 RECALL SUMMARY (dev04, N=3,370) ===")
    hdr = f"{'Variant':<42} {'NP04':>11} {'Env':>7} {'Dev04':>12} {'PubOnly':>11} {'Dev+/-':>9} {'Pub+/-':>8} {'SL_Mult':>7}"
    print(hdr)
    for vname, *_ in VARIANTS:
        r = recall_summary[vname]
        c = cache_summary[vname]
        print(
            f"{vname:<42} "
            f"{r['np_0_4']['recall']*100:6.2f}%({r['np_0_4']['gained']:+d}/{-r['np_0_4']['evicted']:d}) "
            f"{r['enveda_0_4']['recall']*100:6.2f}% "
            f"{r['dev_0_4']['recall']*100:6.2f}% "
            f"{r['dev_pubchem_only']['recall']*100:6.2f}% "
            f"{r['dev_0_4']['gained']:+4d}/{-r['dev_0_4']['evicted']:<3d} "
            f"{r['dev_pubchem_only']['gained']:+3d}/{-r['dev_pubchem_only']['evicted']:<3d} "
            f"{c['shortlist_multiplier']:6.3f}x"
        )

    print("\n=== PSEUDO-UNANNOTATED NP DIAGNOSTIC (np_0_4, N=1,029) ===")
    for vname, *_ in VARIANTS:
        p = pseudo_summary[vname]
        print(
            f"{vname:<42} mask_flags: {p['mask_flags_recall']*100:6.2f}% ({p['mask_flags_gained']:+d}/{-p['mask_flags_evicted']:d}, light350={p['mask_flags_light350_gained']:+d}) | "
            f"mask_full_pubonly: {p['mask_full_pubonly_recall']*100:6.2f}% ({p['mask_full_pubonly_gained']:+d}/{-p['mask_full_pubonly_evicted']:d}, light350={p['mask_full_pubonly_light350_gained']:+d})"
        )

    print("\n=== NET-NEW BOUNDARY CACHE COVERAGE (dev04) ===")
    for vname, *_ in VARIANTS:
        if vname == "base_K100":
            continue
        c = cache_summary[vname]
        print(
            f"{vname:<42} net_new={c['net_new_pairs']:>7,} (in_cube={c['net_new_in_cube_rate']*100:4.1f}%) | "
            f"fl_v1_hit={c['net_new_fl_v1_hit_rate']*100:4.1f}% fl_v2_hit={c['net_new_fl_v2_hit_rate']*100:4.1f}% | "
            f"g2_pos_hit={c['net_new_g2_pos_hit_rate']*100:4.1f}% (uncached_smi={c['net_new_uncached_g2_pos_smiles']:>6,}) | "
            f"g2_neg_hit={c['net_new_g2_neg_hit_rate']*100:4.1f}% (uncached_smi={c['net_new_uncached_g2_neg_smiles']:>6,})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
