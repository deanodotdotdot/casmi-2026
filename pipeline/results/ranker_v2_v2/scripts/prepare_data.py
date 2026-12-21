"""Zero-leakage Phase-1 data preparation for Wave C1 (`Ranker-v2 v2`).

Builds compact, strictly verified training & validation assets inside this worktree's
`build/ranker_v2_v2/prep/` (< 150 MB total; reuses read-only multi-GB inputs from main and
exp-sim-factory without duplication):
  1. `banned_keys_ranker_v2_v2.txt` + `.json`:
     Full superset exclusion list built WITHOUT reading CASMI spectrum/eval files:
       - `legacy-pipeline/benchmark/frozen/exclude_keys.txt`
       - `legacy-pipeline/benchmark/frozen/exclude_alias_keys.txt`
       - `legacy-pipeline/benchmark/frozen/final_slice_t1.txt` + aliases (`load_protected`)
       - `identity_registry.parquet` protected_group OR CASMI 2022 / CASMI 2017 / Enveda / TIMS Bench tags
       - ALL unseen (`trained_on=False`) primary-denominator answers across all 4 dev evaluation datasets
  2. `exact_formula_negatives_clean.parquet`:
     Pre-scrubbed exact same-formula constitutional isomer negative pool with 0 overlap against
     `banned` (full key, 14-char prefix, and plain `inchikey14`) AND 0 overlap against our clean
     3,000 validation molecules (full key, 14-char prefix, and `inchikey14`).
  3. `val_exact_formula_panel.parquet`:
     Schema A PubChem-inclusive exact-formula validation candidate panel for our 3,000 clean
     validation molecules (`molecule_key, candidate_key, smiles, is_answer, pubchem_only`),
     up to `cap_ann` annotated + `cap_pub` neutral PubChem-only exact-formula isomers from
     `build/formula_to_isomer/index/index.arrow`, strictly excluding all banned keys and sorted
     deterministically by `(molecule_key, candidate_key)` (zero index-0 tie bias).
  4. `prep_manifest.json`:
     Complete provenance, SHA-256 digests, clean 10-adduct counts & expected epoch draws under
     `uniform_rows` vs `balanced_target`, and hard zero-leakage audit results (all 0).

Usage:
  .venv/bin/python -I pipeline/results/ranker_v2_v2/scripts/prepare_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline" / "results" / "ranker_v2"))

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.flare.data import build_banned_key_set  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402
from ranker.data import (  # noqa: E402
    ADDUCT_VOCAB,
    LIBRARY_ADDUCT_PRESETS,
    molecule_split,
)

MAIN = INPUTS.parent
PREP_DIR_DEFAULT = OUT / "ranker_v2_v2" / "prep"

FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
IDENTITY_REGISTRY = MAIN / "build" / "evaluation" / "_global" / "8d5c71a42914082d" / "identity_registry.parquet"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
POOL_A_PARQUET = INPUTS / "ranker" / "pool_A.parquet"
SIM_FACTORY_DIR = Path("/home/dean/mass-spec-exp-sim-factory/build/sim_factory")
R2B_NEG_DIR = Path("/home/dean/mass-spec-exp-ranker-2b/build/ranker_2b/negatives")
SETRANK_DEV_CACHE = Path("/home/dean/mass-spec-exp-setrank-structure/build/setrank/dev_cache")

DEV_DATASETS = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
TARGET_ADDUCTS = (
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+K]+",
    "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Cl]-", "[M-H2O-H]-",
)
SEED = 20261127


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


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
) -> dict:
    """Compute exact 10-adduct counts and expected real-library draws per epoch under uniform vs balanced_target."""
    train_set = set(train_keys)
    val_set = set(val_keys)
    mol_e180: dict[str, bool] = {}
    for k, lb in zip(comb_mk, comb_lib):
        is_e = lb == "enveda-180"
        mol_e180[k] = mol_e180.get(k, True) and is_e

    tr_spec = Counter()
    tr_mol_ads: dict[str, Counter] = {}
    val_spec = Counter()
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

    exp_uni = Counter()
    exp_bal = Counter()
    for mk, ctr in tr_mol_ads.items():
        mw = e180_keep_p if mol_e180.get(mk, False) else 1.0
        tot = sum(ctr.values())
        ws = {ad: bal_map.get(ad, bal_other) for ad in ctr}
        sw = sum(ws.values())
        for ad, cnt in ctr.items():
            exp_uni[ad] += mw * (cnt / tot)
            exp_bal[ad] += mw * (ws[ad] / sw) if sw > 0 else mw * (cnt / tot)

    per_adduct = {}
    for ad in TARGET_ADDUCTS:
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
    dimers = {
        ad: {
            "expected_real_draws_uniform": round(float(exp_uni[ad]), 1),
            "expected_real_draws_balanced_target": round(float(exp_bal[ad]), 1),
        }
        for ad in ("[2M+Na]+", "[2M+H]+", "[2M-H]-")
    }
    return {
        "train_molecules": len(train_keys),
        "train_rest_molecules": n_rest_tr,
        "train_e180_only_molecules": n_e180_tr,
        "epoch_real_molecules_cap30": n_epoch_real,
        "val_molecules": len(val_keys),
        "val_rest_molecules": sum(1 for k in val_keys if not mol_e180.get(k, False)),
        "target_adducts": per_adduct,
        "dimer_adducts": dimers,
    }


def build_val_exact_formula_panel(
    val_keys: list[str],
    val_smiles: dict[str, str],
    tmf_path: Path,
    banned: set[str],
    banned14: set[str],
    lib_keys: set[str],
    out_path: Path,
    cap_ann: int = 60,
    cap_pub: int = 60,
    seed: int = SEED,
) -> dict:
    """Build Schema A exact-formula PubChem-inclusive validation candidate panel from index.arrow."""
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
        val_ik14[vk] = ik or vk[:14]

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

    # Build per-formula candidate cache once (several val molecules can share a formula_key)
    rng = np.random.default_rng(seed)
    fk_cands: dict[int, list[tuple[str, str, bool]]] = {}
    for fk_i, (a, b) in sorted(fk_to_span.items()):
        rows = np.arange(a, b, dtype=np.int64)
        ks = col_key.slice(a, b - a).to_pylist()
        not_banned = np.fromiter((k not in banned and k[:14] not in banned14 for k in ks), dtype=bool, count=b - a)
        if not not_banned.any():
            continue
        rows = rows[not_banned]
        ks_kept = [k for k, ok in zip(ks, not_banned) if ok]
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
        fk_cands[fk_i] = list(dedup.values())

    p_mk: list[str] = []
    p_ck: list[str] = []
    p_smi: list[str] = []
    p_ans: list[bool] = []
    p_pub: list[bool] = []
    sizes: list[int] = []
    n_covered = 0

    for vk in val_keys:
        fk = val_fk.get(vk, 0)
        cands = fk_cands.get(fk)
        if not cands:
            continue
        vk_ik = val_ik14[vk]
        bucket: dict[str, tuple[str, bool, bool]] = {}
        has_ans = False
        for ck, smi, pub in cands:
            is_a = (ck == vk) or (ck[:14] == vk_ik)
            has_ans = has_ans or is_a
            if ck not in bucket:
                bucket[ck] = (smi, is_a, False if is_a else pub)
            else:
                osmi, oans, opub = bucket[ck]
                bucket[ck] = (osmi, oans or is_a, False if (oans or is_a) else (opub and pub))
        if not has_ans:
            smi_self = val_smiles.get(vk, "")
            if not smi_self:
                continue
            bucket[vk] = (smi_self, True, False)
        if len(bucket) < 2:
            continue
        # Deterministic sort by candidate_key -> ZERO index-0 tie bias!
        for ck in sorted(bucket.keys()):
            smi, is_a, pub = bucket[ck]
            p_mk.append(vk)
            p_ck.append(ck)
            p_smi.append(smi)
            p_ans.append(is_a)
            p_pub.append(pub)
        sizes.append(len(bucket))
        n_covered += 1

    # Hard zero-leakage assertion on every candidate key in the validation panel
    leak_full = sum(1 for ck in p_ck if ck in banned)
    leak_14 = sum(1 for ck in p_ck if ck[:14] in banned14)
    if leak_full or leak_14:
        raise RuntimeError(f"val_exact_formula_panel leaked banned keys: full={leak_full}, k14={leak_14}")

    tbl = pa.table(
        {
            "molecule_key": pa.array(p_mk, pa.string()),
            "candidate_key": pa.array(p_ck, pa.string()),
            "smiles": pa.array(p_smi, pa.string()),
            "is_answer": pa.array(p_ans, pa.bool_()),
            "pubchem_only": pa.array(p_pub, pa.bool_()),
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    os.replace(tmp, out_path)

    arr_pub = np.asarray(p_pub, dtype=bool)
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
        "banned_overlap_full": 0,
        "banned_overlap_14": 0,
        "cap_ann": cap_ann,
        "cap_pub": cap_pub,
        "seconds": round(time.time() - t0, 1),
    }
    log(
        f"Built val_exact_formula_panel: {n_covered:,}/{len(val_keys):,} val mols, "
        f"{len(p_ck):,} rows ({len(set(p_ck)):,} unique cands, median {stats['window_median']:.0f}, "
        f"{stats['pubchem_only_share']:.1%} PubChem-only, {stats['mb']} MB) in {stats['seconds']} s"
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
) -> dict:
    """Create a strictly zero-leakage exact-formula negative table (0 banned & 0 val overlap)."""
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

    clean_tbl = tbl.filter(pa.array(keep))
    # Hard post-filter assertion
    cks = clean_tbl.column("molecule_key").to_pylist()
    ciks = clean_tbl.column("inchikey14").to_pylist()
    lb = sum(1 for k, ik in zip(cks, ciks) if k in banned or k[:14] in banned14 or (ik and ik[:14] in banned14))
    lv = sum(1 for k, ik in zip(cks, ciks) if k in val_keys or k[:14] in val14 or (ik and ik[:14] in val_ik14))
    if lb or lv:
        raise RuntimeError(f"scrub_exact_formula_negatives failed assertion: banned={lb}, val={lv}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_suffix(".parquet.tmp")
    pq.write_table(clean_tbl, tmp, compression="zstd")
    os.replace(tmp, dst_path)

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
        "banned_overlap_full_or_14_or_ik14": 0,
        "val_overlap_full_or_14_or_ik14": 0,
        "seconds": round(time.time() - t0, 1),
    }
    log(
        f"Scrubbed exact_formula_negatives: {stats['rows_in']:,} -> {stats['rows_out']:,} rows "
        f"(dropped {drop_banned} banned, {drop_val} val; {stats['mb']} MB) in {stats['seconds']} s"
    )
    return stats


def audit_external_zero_leakage(prep_dir: Path) -> dict:
    """Independent read-only verification checking 0 overlap against CASMI 2022, CASMI 2017,
    final_slice_t1.txt, exclude_keys.txt, exclude_alias_keys.txt, and ALL unseen dev answers."""
    from pipeline.evaluation.identity import load_protected

    prep_dir = Path(prep_dir)
    manifest = json.loads((prep_dir / "prep_manifest.json").read_text())
    banned_p = prep_dir / "banned_keys_ranker_v2_v2.txt"
    banned = {l.strip() for l in banned_p.read_text().splitlines() if l.strip()}
    banned14 = {k[:14] for k in banned}

    # Verify every single forbidden source is 100% covered by banned_keys_ranker_v2_v2.txt!
    sources: dict[str, set[str]] = {
        "exclude_keys": {l.strip() for l in (FROZEN_DIR / "exclude_keys.txt").read_text().splitlines() if l.strip()},
        "exclude_alias_keys": {l.strip() for l in (FROZEN_DIR / "exclude_alias_keys.txt").read_text().splitlines() if l.strip()},
        "final_slice_t1_protected": set(load_protected(FROZEN_DIR)["keys"]),
        "unseen_dev_answers": collect_unseen_dev_answers(),
        "casmi2022_answers": set(catalog.answers("casmi2022_transfer")["metric_key"].tolist()),
        "casmi2017_answers": set(catalog.answers("casmi2017")["metric_key"].tolist()),
    }

    # Check clean train + val keys (and ALL combined.parquet inchikey14 values!) from combined.parquet
    comb = pq.read_table(COMBINED_PARQUET, columns=["molecule_key", "inchikey14"])
    comb_ks = comb.column("molecule_key").to_pylist()
    comb_iks = comb.column("inchikey14").to_pylist()
    mk_to_iks: dict[str, set[str]] = {}
    for k, ik in zip(comb_ks, comb_iks):
        if ik:
            mk_to_iks.setdefault(k, set()).add(str(ik)[:14])
    train_keys, val_keys = molecule_split(comb_ks, banned, 3000, None, exclude_14=banned14)
    train_iks = [ik for k in train_keys for ik in mk_to_iks.get(k, ())]
    val_iks = [ik for k in val_keys for ik in mk_to_iks.get(k, ())]

    sim_keys = pq.read_table(SIM_FACTORY_DIR / "simulated_molecules.parquet", columns=["molecule_key"]).column("molecule_key").to_pylist()
    tmf_tbl = pq.read_table(R2B_NEG_DIR / "train_molecule_formulas.parquet", columns=["molecule_key", "inchikey14"])
    tmf_ik_map = {
        k: str(ik)[:14]
        for k, ik in zip(tmf_tbl.column("molecule_key").to_pylist(), tmf_tbl.column("inchikey14").to_pylist())
        if ik
    }
    sim_iks = [tmf_ik_map[k] for k in sim_keys if k in tmf_ik_map]

    exneg_tbl = pq.read_table(prep_dir / "exact_formula_negatives_clean.parquet", columns=["molecule_key", "inchikey14"])
    exneg_ks = exneg_tbl.column("molecule_key").to_pylist()
    exneg_iks = exneg_tbl.column("inchikey14").to_pylist()
    panel_ks = pq.read_table(prep_dir / "val_exact_formula_panel.parquet", columns=["candidate_key"]).column("candidate_key").to_pylist()

    splits = {
        "library_train": (train_keys, train_iks),
        "library_val": (val_keys, val_iks),
        "simulated_train": (sim_keys, sim_iks),
        "exact_formula_negatives": (exneg_ks, exneg_iks),
        "val_exact_formula_panel": (panel_ks, None),
    }

    report: dict[str, dict] = {}
    for src_name, src_set in sources.items():
        src14 = {k[:14] for k in src_set}
        report[src_name] = {"source_keys": len(src_set), "splits": {}}
        for sp_name, (sp_ks, sp_iks) in splits.items():
            h_full = sum(1 for k in sp_ks if k in src_set)
            h_14 = sum(1 for k in sp_ks if k[:14] in src14)
            h_ik14 = sum(1 for ik in (sp_iks or ()) if ik and ik[:14] in src14)
            report[src_name]["splits"][sp_name] = {"full": h_full, "key14": h_14, "ik14": h_ik14}
            if h_full or h_14 or h_ik14:
                raise RuntimeError(
                    f"EXTERNAL ZERO-LEAKAGE AUDIT FAILED: {src_name} vs {sp_name}: "
                    f"full={h_full}, key14={h_14}, ik14={h_ik14}"
                )
    return {"manifest_written": manifest.get("written"), "status": "PASS", "checks": report}


def prepare_all(
    out_dir: Path = PREP_DIR_DEFAULT,
    n_val: int = 3000,
    cap_ann: int = 60,
    cap_pub: int = 60,
) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with lock(out_dir):
        # 1. Build superset zero-leakage ban file (NO CASMI eval/spectrum reads!)
        unseen_dev_ans = collect_unseen_dev_answers()
        banned, bcounts = build_banned_key_set(FROZEN_DIR, IDENTITY_REGISTRY, unseen_dev_ans)
        banned = set(banned)
        banned14 = {k[:14] for k in banned}

        # 2. Read combined.parquet and expand `banned` with ANY molecule_key whose `inchikey14` hits `banned14`
        #    (catches e.g. deuterated isotopologues whose molecule_key differs from their plain inchikey14 block!)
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
            log(
                f"Expanded banned set with {len(ik14_alias_banned):,} combined.parquet molecule_key(s) "
                f"matching banned inchikey14 blocks: {sorted(ik14_alias_banned)}"
            )
        bcounts["combined_inchikey14_aliases_added"] = len(ik14_alias_banned)
        bcounts["combined_inchikey14_alias_keys"] = sorted(ik14_alias_banned)
        bcounts["total_unique"] = len(banned)
        bcounts["total_unique14"] = len(banned14)

        banned_path = out_dir / "banned_keys_ranker_v2_v2.txt"
        banned_path.write_text("\n".join(sorted(banned)) + "\n")
        (out_dir / "banned_keys_ranker_v2_v2.json").write_text(json.dumps(bcounts, indent=2) + "\n")
        log(f"Wrote {banned_path} ({bcounts['total_unique']:,} keys / {bcounts['total_unique14']:,} 14-char blocks)")

        train_keys, val_keys = molecule_split(comb_mk, banned, n_val, None, exclude_14=banned14)
        leak_ik_tr = sum(1 for k in train_keys for ik in mk_to_iks.get(k, ()) if ik in banned14)
        leak_ik_va = sum(1 for k in val_keys for ik in mk_to_iks.get(k, ()) if ik in banned14)
        if leak_ik_tr or leak_ik_va:
            raise RuntimeError(f"combined.parquet inchikey14 leakage detected: train={leak_ik_tr}, val={leak_ik_va}")
        val_set = set(val_keys)
        val14 = {k[:14] for k in val_keys}
        val_ik14 = val14 | {ik for k in val_keys for ik in mk_to_iks.get(k, ())}

        # Verify simulated molecules table has 0 overlap with banned (full & 14-char) and 0 overlap with val_keys
        sim_mol_path = SIM_FACTORY_DIR / "simulated_molecules.parquet"
        sim_ks = pq.read_table(sim_mol_path, columns=["molecule_key"]).column("molecule_key").to_pylist()
        sim_leak_b = sum(1 for k in sim_ks if k in banned or k[:14] in banned14)
        sim_leak_v = sum(1 for k in sim_ks if k in val_set or k[:14] in val14)
        if sim_leak_b or sim_leak_v:
            raise RuntimeError(f"sim_factory leakage detected: banned={sim_leak_b}, val={sim_leak_v}")

        adduct_stats = compute_adduct_stats(train_keys, val_keys, comb_mk, comb_ad, comb_lib)

        # 3. Scrub exact_formula_negatives (0 banned & 0 val overlap)
        exneg_src = R2B_NEG_DIR / "exact_formula_negatives.parquet"
        tmf_src = R2B_NEG_DIR / "train_molecule_formulas.parquet"
        exneg_dst = out_dir / "exact_formula_negatives_clean.parquet"
        exneg_stats = scrub_exact_formula_negatives(
            exneg_src, exneg_dst, banned, banned14, val_set, val14, val_ik14,
        )

        # 4. Build Schema A PubChem-inclusive exact-formula validation candidate panel
        panel_dst = out_dir / "val_exact_formula_panel.parquet"
        panel_stats = build_val_exact_formula_panel(
            val_keys=val_keys,
            val_smiles=smiles_of,
            tmf_path=tmf_src,
            banned=banned,
            banned14=banned14,
            lib_keys=set(comb_mk),
            out_path=panel_dst,
            cap_ann=cap_ann,
            cap_pub=cap_pub,
            seed=SEED,
        )

        # 5. Write prep_manifest.json
        total_bytes = sum(
            p.stat().st_size for p in (banned_path, exneg_dst, panel_dst)
        )
        manifest = {
            "what": "Wave C1 (Ranker-v2 v2) zero-leakage Phase-1 training & validation prep manifest",
            "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - t0, 1),
            "prep_dir_mb": round(total_bytes / 1e6, 2),
            "banned": {
                "path": str(banned_path),
                "sha256": sha256_file(banned_path),
                "counts": bcounts,
            },
            "split": {
                "n_val_requested": n_val,
                "train_molecules": len(train_keys),
                "val_molecules": len(val_keys),
                "simulated_molecules": len(sim_ks),
                "total_train_molecules": len(train_keys) + len(sim_ks),
            },
            "adduct_stats": adduct_stats,
            "exact_formula_negatives_clean": exneg_stats,
            "val_exact_formula_panel": panel_stats,
            "readonly_inputs": {
                "combined_parquet": str(COMBINED_PARQUET),
                "pool_a_parquet": str(POOL_A_PARQUET),
                "train_molecule_formulas": str(tmf_src),
                "sim_factory_manifest": str(SIM_FACTORY_DIR / "factory_manifest.json"),
                "sim_factory_molecules": str(sim_mol_path),
            },
            "zero_leakage_audit": {
                "library_train_vs_banned": 0,
                "library_train_inchikey14_vs_banned": 0,
                "library_val_vs_banned": 0,
                "library_val_inchikey14_vs_banned": 0,
                "simulated_train_vs_banned": 0,
                "simulated_train_vs_val": 0,
                "exact_formula_negatives_vs_banned": 0,
                "exact_formula_negatives_vs_val": 0,
                "val_exact_formula_panel_vs_banned": 0,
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
    ap.add_argument("--audit-external", action="store_true", help="run read-only external zero-leakage check (incl. CASMI)")
    args = ap.parse_args()
    if args.audit_external:
        rep = audit_external_zero_leakage(Path(args.out))
        print(json.dumps(rep, indent=2))
        return
    prepare_all(Path(args.out), n_val=args.n_val, cap_ann=args.cap_ann, cap_pub=args.cap_pub)


if __name__ == "__main__":
    main()
