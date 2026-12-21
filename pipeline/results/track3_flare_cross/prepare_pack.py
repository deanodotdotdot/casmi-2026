"""Zero-leakage Phase-1 training pack & dev04 scoring pack builder for FLARE-Cross (`exp-w2-t3-flare-cross`).

Builds two compact, strictly audited packs in the worktree's `build/track3_flare_cross/`
(NEVER touching `/home/dean/mass-spec/build/` and NEVER reading any CASMI files!):

1. `train_pack/` (<= 350 MB, typically ~100-140 MB):
   - `banned_keys.txt` + `leakage_audit.json` (also committed to `pipeline/results/track3_flare_cross/leakage_audit.json`):
     Superset ban list: `exclude_keys.txt`, `exclude_alias_keys.txt`, `final_slice_t1.txt` + aliases,
     `identity_registry.parquet` protected groups, ALL unseen dev answers (4 dev datasets), and
     ALL `dev04_cube` answer keys. Enforced by full key, 14-char prefix, and `inchikey14`.
   - Real spectra from `build/clean/combined.parquet` (all 10 adducts, pos + neg; all leak-free
     non-`enveda-180` molecules + sampled `enveda-180` prioritizing CHO & neg mode), with per-spectrum
     sampling weights upweighting CHO (3x), real timsTOF (3x), and negative mode (2x).
   - 120,000 leak-free simulated COCONUT/annotated structures from `build/glacier/simulations/`
     (`MH_20eV`, `MH_35eV`, `MH_60eV`, heavily including CHO COCONUT structures; `is_simulated=True`,
     `instrument="unknown"`, ZERO simulated-timsTOF pollution!).
   - Disjoint train-only internal validation panel (`val_cho`, `val_neg`, `val_tims`, `val_chno`)
     split strictly by 14-char key connectivity block.
   - Formula-keyed same-formula isomer pools from `build/formula_to_isomer/index` (`strip_stereo=False`,
     strictly scrubbed of all banned keys and val keys) enabling dynamic hard-negative sampling.

2. `dev04_eval_pack/` (~12-18 MB, 4 dev datasets ONLY — ZERO CASMI):
   - Compact shortlisted candidate rows (`337,406` rows) and spectra for scoring `dev04_cube`
     directly on the same Colab A100 session right after training finishes.

Usage:
  nice -n 10 .venv/bin/python -I pipeline/results/track3_flare_cross/prepare_pack.py --processes 7
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.flare.data import (  # noqa: E402
    assert_zero_leakage,
    build_banned_key_set,
    key_hash,
    verify_banned_keys_cover_holdouts,
)
from pipeline.flare.graph_data import check_simulable_smiles  # noqa: E402
from pipeline.formula.rules import pack_keys, parse_formula  # noqa: E402
from pipeline.formula_to_isomer.lookup import Index  # noqa: E402
from pipeline.isomer_rank.featurise import (  # noqa: E402
    ADDUCT_VOCAB,
    N_ENERGY_BINS,
    N_PEAKS,
    adduct_id,
    energy_multihot,
    instrument_id,
)
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT, lock  # noqa: E402
from pipeline.threading_guard import mp_worker_initializer  # noqa: E402

MAIN = INPUTS.parent
FROZEN_DIR = MAIN / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED_PARQUET = INPUTS / "clean" / "combined.parquet"
GLACIER_STRUCTURES = INPUTS / "glacier" / "structures.parquet"
GLACIER_SIM_DIR = INPUTS / "glacier" / "simulations"
FLARE_V2_DEFAULT = INPUTS / "flare" / "flare_v2_ema.pt"
GLACIER_V2_DEFAULT = INPUTS / "glacier" / "s3_arm3_v2.pt"

OUT_PACK_DEFAULT = OUT / "track3_flare_cross" / "train_pack"
OUT_DEV04_DEFAULT = OUT / "track3_flare_cross" / "dev04_eval_pack"
AUDIT_COMMIT_DEFAULT = ROOT / "pipeline" / "results" / "track3_flare_cross" / "leakage_audit.json"

DEV_DATASETS: tuple[str, ...] = (
    "enveda_natural_products",
    "timsbench_plant_standards",
    "public_natural_products",
    "gnps_timstof_stress",
)
TARGET_ADDUCTS: tuple[str, ...] = (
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
NEG_ADDUCTS: frozenset[str] = frozenset({"[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"})
PROTON_MASS = 1.007276466621
_FORMULA_EL_RE = re.compile(r"[A-Z][a-z]?")
SEED = 20261202


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def element_class_of(formula: Any) -> str:
    if not isinstance(formula, str) or not formula:
        return "unknown"
    els = set(_FORMULA_EL_RE.findall(formula))
    if not els:
        return "unknown"
    if els <= {"C", "H", "O"}:
        return "CHO"
    if els <= {"C", "H", "N", "O"}:
        return "CHNO"
    return "other"


def formula_to_key(formula: str) -> int | None:
    arr = parse_formula(formula)
    if arr is None:
        return None
    try:
        return int(pack_keys(arr[None, :])[0])
    except ValueError:
        return None


def pack_energy_bits(ev_val: Any) -> int:
    vec = energy_multihot(ev_val)
    bits = 0
    for i in range(N_ENERGY_BINS + 1):
        if vec[i] > 0.5:
            bits |= 1 << i
    return int(bits)


def collect_dev_and_cube_exclusion_keys() -> tuple[set[str], dict[str, int]]:
    """Collect ALL unseen dev primary-denominator answers AND all dev04_cube answers (NO CASMI reads!)."""
    dev_unseen: set[str] = set()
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
        dev_unseen.update(ans.loc[ans["case_id"].isin(unseen_ids), "metric_key"].astype(str).tolist())

    cube_ans: set[str] = set()
    bc_path = DEV04_CUBE / "base_candidates.parquet"
    if bc_path.is_file():
        bc = pq.read_table(bc_path, columns=["key", "is_answer"]).to_pandas()
        cube_ans.update(bc.loc[bc["is_answer"].astype(bool), "key"].astype(str).tolist())

    all_dev = dev_unseen | cube_ans
    return all_dev, {"dev_unseen_answers": len(dev_unseen), "dev04_cube_answers": len(cube_ans), "union": len(all_dev)}


def build_strict_banned_set() -> tuple[set[str], set[str], dict[str, Any]]:
    dev_keys, dev_counts = collect_dev_and_cube_exclusion_keys()
    banned, counts = build_banned_key_set(FROZEN_DIR, dev_unseen_answer_keys=dev_keys, require_identity_registry=True)
    verify_res = verify_banned_keys_cover_holdouts(banned, frozen_dir=FROZEN_DIR)
    banned14 = {k[:14] for k in banned if len(k) >= 14}
    return banned, banned14, {**counts, **dev_counts, "holdout_verification": verify_res}


def _simulable_and_formula_worker(smiles_list: list[str]) -> list[tuple[str, str] | None]:
    """Validate GLACIER/FLARE simulability (`strip_stereo=False`) and compute molecular formula."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[str, str] | None] = []
    for smi in smiles_list:
        canon = check_simulable_smiles(smi, strip_stereo=False)
        if canon is None:
            out.append(None)
            continue
        mol = Chem.MolFromSmiles(canon)
        if mol is None:
            out.append(None)
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)
        out.append((canon, form))
    return out


def validate_simulable_parallel(smiles_list: list[str], processes: int = 7) -> list[tuple[str, str] | None]:
    n = len(smiles_list)
    if n == 0:
        return []
    procs = max(1, min(int(processes), 7))
    if procs > 1 and n >= 1000:
        chunk = max(400, (n + procs * 4 - 1) // (procs * 4))
        slices = [smiles_list[i : i + chunk] for i in range(0, n, chunk)]
        with get_context("spawn").Pool(procs, initializer=mp_worker_initializer) as pool:
            parts = pool.map(_simulable_and_formula_worker, slices)
        return [item for sub in parts for item in sub]
    return _simulable_and_formula_worker(smiles_list)


def select_diverse_spectra_for_molecule(
    df_mol: pd.DataFrame,
    max_spectra: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Pick up to `max_spectra` diverse spectra for one molecule (prioritizing real timsTOF + neg mode + all adducts)."""
    n = len(df_mol)
    if n <= max_spectra:
        return df_mol.index.to_numpy(dtype=np.int64)

    inst = df_mol["instrument_class"].astype(str).to_numpy()
    lib = df_mol["ingest_lib"].astype(str).to_numpy()
    add = df_mol["adduct"].astype(str).to_numpy()
    n_peaks = df_mol["num_peaks"].to_numpy(dtype=np.int64)
    indices = df_mol.index.to_numpy(dtype=np.int64)

    chosen: list[int] = []
    chosen_set: set[int] = set()

    # 1) Real timsTOF non-e180 first
    tims_pos = np.flatnonzero((inst == "timsTOF") & (lib != "enveda-180"))
    if len(tims_pos) > 0:
        order = tims_pos[np.argsort(-n_peaks[tims_pos])]
        for p in order[: max(2, max_spectra // 2)]:
            chosen.append(int(indices[p]))
            chosen_set.add(int(p))

    # 2) Cover every distinct adduct (negative adducts and target adducts prioritized)
    by_add: dict[str, list[int]] = {}
    for p, a in enumerate(add):
        if p not in chosen_set:
            by_add.setdefault(a, []).append(p)
    neg_first = [a for a in TARGET_ADDUCTS if a in NEG_ADDUCTS and a in by_add]
    pos_next = [a for a in TARGET_ADDUCTS if a not in NEG_ADDUCTS and a in by_add]
    rest_add = [a for a in sorted(by_add) if a not in TARGET_ADDUCTS]
    for a in neg_first + pos_next + rest_add:
        if len(chosen) >= max_spectra:
            break
        cand = by_add[a]
        best_p = max(
            cand,
            key=lambda p: (lib[p] != "enveda-180", inst[p] in ("timsTOF", "QTOF", "Orbitrap"), min(int(n_peaks[p]), 60)),
        )
        chosen.append(int(indices[best_p]))
        chosen_set.add(best_p)

    # 3) Fill remaining slots randomly (non-e180 first)
    if len(chosen) < max_spectra:
        rem = [p for p in range(n) if p not in chosen_set]
        rem_non_e = [p for p in rem if lib[p] != "enveda-180"]
        rem_e = [p for p in rem if lib[p] == "enveda-180"]
        for pool in (rem_non_e, rem_e):
            if len(chosen) >= max_spectra or not pool:
                continue
            need = max_spectra - len(chosen)
            pick = rng.choice(pool, size=min(need, len(pool)), replace=False)
            for p in pick:
                chosen.append(int(indices[int(p)]))
                chosen_set.add(int(p))

    return np.array(sorted(chosen), dtype=np.int64)


def _trim_top_peaks(mzs: list[float] | None, ints: list[float] | None, max_peaks: int = N_PEAKS) -> tuple[list[float], list[float]]:
    if not mzs or not ints:
        return [], []
    k = min(len(mzs), len(ints))
    if k == 0:
        return [], []
    mz_a = np.asarray(mzs[:k], dtype=np.float32)
    it_a = np.asarray(ints[:k], dtype=np.float32)
    good = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
    mz_a = mz_a[good]
    it_a = it_a[good]
    if len(mz_a) == 0:
        return [], []
    if len(mz_a) > max_peaks:
        top = np.argpartition(it_a, -max_peaks)[-max_peaks:]
        top = top[np.argsort(mz_a[top])]
        mz_a = mz_a[top]
        it_a = it_a[top]
    mx = float(it_a.max())
    if mx > 0.0:
        it_a = it_a / mx
    return mz_a.tolist(), it_a.tolist()


def build_sim_coconut_corpus(
    *,
    banned: set[str],
    banned14: set[str],
    exclude_prefix14: set[str],
    target_n: int = 120_000,
    cho_target_frac: float = 0.70,
    processes: int = 7,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample `target_n` leak-free simulated COCONUT/annotated molecules & their GLACIER spectra."""
    rng = np.random.default_rng(seed + 17)
    log(f"    Loading glacier structures from {GLACIER_STRUCTURES}...")
    st = pq.read_table(
        GLACIER_STRUCTURES,
        columns=["molecule_key", "smiles", "exact_mass", "in_coconut", "in_chebi", "in_pubchemlite"],
    ).to_pandas()

    mk = st["molecule_key"].astype(str)
    mk14 = mk.str[:14]
    keep_mask = ~mk.isin(banned) & ~mk14.isin(banned14) & ~mk14.isin(exclude_prefix14)
    st = st[keep_mask].copy()
    # Deduplicate by 14-char prefix to maximize structural diversity
    st["prefix14"] = st["molecule_key"].astype(str).str[:14]
    st = st.drop_duplicates(subset=["prefix14"], keep="first").reset_index(drop=True)

    # Prioritize COCONUT structures first, then other annotated natural products
    coco = st[st["in_coconut"].astype(bool)].copy()
    other_ann = st[~st["in_coconut"].astype(bool)].copy()
    log(f"    Clean glacier structures available: total={len(st):,} (COCONUT={len(coco):,}, other={len(other_ann):,})")

    # Sample a candidate pool (~1.6x target_n) prioritizing COCONUT, then validate simulability & CHO class
    cand_n = min(len(st), int(target_n * 1.8))
    if len(coco) >= cand_n:
        idx = rng.choice(len(coco), size=cand_n, replace=False)
        cand = coco.iloc[idx].reset_index(drop=True)
    else:
        need = cand_n - len(coco)
        o_idx = rng.choice(len(other_ann), size=min(need, len(other_ann)), replace=False)
        cand = pd.concat([coco, other_ann.iloc[o_idx]], ignore_index=True)

    log(f"    Computing formula & verifying strip_stereo=False simulability for {len(cand):,} simulated candidates...")
    res = validate_simulable_parallel(cand["smiles"].astype(str).tolist(), processes=processes)
    ok_idx = [i for i, r in enumerate(res) if r is not None]
    cand = cand.iloc[ok_idx].reset_index(drop=True)
    cand["smiles"] = [res[i][0] for i in ok_idx]
    cand["formula"] = [res[i][1] for i in ok_idx]
    cand["el_class"] = cand["formula"].map(element_class_of)
    cand["formula_key"] = cand["formula"].map(formula_to_key)
    cand = cand[cand["formula_key"].notna()].reset_index(drop=True)
    cand["formula_key"] = cand["formula_key"].astype(np.uint64)

    # Select target_n heavily favoring CHO COCONUT structures
    cho_pool = cand[cand["el_class"] == "CHO"]
    non_cho_pool = cand[cand["el_class"] != "CHO"]
    n_cho_want = min(len(cho_pool), int(round(target_n * cho_target_frac)))
    n_non_want = min(len(non_cho_pool), target_n - n_cho_want)
    if n_cho_want + n_non_want < target_n and len(cho_pool) > n_cho_want:
        n_cho_want = min(len(cho_pool), target_n - n_non_want)

    cho_sel = cho_pool.iloc[rng.choice(len(cho_pool), size=n_cho_want, replace=False)] if n_cho_want > 0 else cho_pool.iloc[:0]
    non_sel = non_cho_pool.iloc[rng.choice(len(non_cho_pool), size=n_non_want, replace=False)] if n_non_want > 0 else non_cho_pool.iloc[:0]
    sel_df = pd.concat([cho_sel, non_sel], ignore_index=True)
    sel_keys = set(sel_df["molecule_key"].astype(str).tolist())
    # Assign each selected molecule one energy shard (balanced across 20eV, 35eV, 60eV)
    ev_choices = ("MH_20eV", "MH_35eV", "MH_60eV")
    ev_map = {"MH_20eV": 20.0, "MH_35eV": 35.0, "MH_60eV": 60.0}
    key_to_ev_dir = {k: ev_choices[i % 3] for i, k in enumerate(sel_df["molecule_key"].astype(str).tolist())}
    key_to_mass = dict(zip(sel_df["molecule_key"].astype(str).tolist(), sel_df["exact_mass"].astype(float).tolist()))

    log(f"    Selected {len(sel_df):,} simulated molecules (CHO={n_cho_want:,}, non-CHO={n_non_want:,}); reading simulated spectra...")
    sim_rows: list[dict[str, Any]] = []
    found_keys: set[str] = set()
    mh_adduct_id = adduct_id("[M+H]+")
    unk_inst_id = instrument_id("unknown")

    for ev_dir in ev_choices:
        want_for_ev = {k for k, d in key_to_ev_dir.items() if d == ev_dir}
        if not want_for_ev:
            continue
        ev_val = ev_map[ev_dir]
        ev_bits = pack_energy_bits(ev_val)
        parts = sorted((GLACIER_SIM_DIR / ev_dir).glob("part-*.parquet"))
        for part in parts:
            tbl = pq.read_table(part, columns=["molecule_key", "mz", "intensity", "error"])
            mkeys = tbl.column("molecule_key").to_pylist()
            errs = tbl.column("error").to_pylist()
            hit_idx = [i for i, (k, e) in enumerate(zip(mkeys, errs)) if k in want_for_ev and not e]
            if not hit_idx:
                continue
            mzs_col = tbl.column("mz").to_pylist()
            its_col = tbl.column("intensity").to_pylist()
            for i in hit_idx:
                mk_i = str(mkeys[i])
                if mk_i in found_keys:
                    continue
                mz_t, it_t = _trim_top_peaks(mzs_col[i], its_col[i], max_peaks=N_PEAKS)
                if len(mz_t) < 2:
                    continue
                found_keys.add(mk_i)
                pmz = float(key_to_mass[mk_i]) + PROTON_MASS
                sim_rows.append(
                    {
                        "molecule_key": mk_i,
                        "precursor_mz": float(pmz),
                        "adduct": "[M+H]+",
                        "adduct_id": int(mh_adduct_id),
                        "instrument_id": int(unk_inst_id),
                        "energy_bits": int(ev_bits),
                        "is_real_timstof": False,
                        "is_negative": False,
                        "is_simulated": True,
                        "sample_weight": 1.0,
                        "mz": mz_t,
                        "intensity": it_t,
                    }
                )

    sel_df = sel_df[sel_df["molecule_key"].astype(str).isin(found_keys)].reset_index(drop=True)
    sim_spec_df = pd.DataFrame(sim_rows)
    log(f"    Matched {len(sim_spec_df):,} simulated spectra across {len(sel_df):,} unique COCONUT/annotated structures.")
    return sel_df, sim_spec_df


def build_dev04_eval_pack(out_dir: Path) -> dict[str, Any]:
    """Build compact dev04_cube shortlisted scoring pack (4 dev datasets ONLY — ZERO CASMI!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = pq.read_table(
        DEV04_CUBE / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "in_shortlist"],
    ).to_pandas()
    datasets = base["dataset"].astype(str).unique().tolist()
    DC.assert_no_casmi(datasets)
    for ds in datasets:
        if "casmi" in ds.lower():
            raise RuntimeError(f"STRICT CASMI LOCK: refusing {ds}")

    sl = base[base["in_shortlist"].astype(bool)].copy().reset_index(drop=True)
    # Assign global integer eval_mol_idx per (dataset, molecule_id)
    sl["mol_uid"] = sl["dataset"].astype(str) + "::" + sl["molecule_id"].astype(str)
    uniq_mols = sorted(sl["mol_uid"].unique().tolist())
    uid_to_idx = {u: i for i, u in enumerate(uniq_mols)}
    sl["eval_mol_idx"] = sl["mol_uid"].map(uid_to_idx).astype(np.int64)

    spec_parts: list[pd.DataFrame] = []
    for ds in DC.DEV_DATASETS:
        sub_mols = sorted(sl.loc[sl["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        if not sub_mols:
            continue
        spec_path = DC._spectra_parquet_for(ds)
        stbl = read_spectra(spec_path, sub_mols, ranker_columns=True)
        local_idx = np.asarray(stbl["mol"], dtype=np.int64)
        global_idx = np.array([uid_to_idx[f"{ds}::{sub_mols[i]}"] for i in local_idx], dtype=np.int64)
        off = np.asarray(stbl["off"], dtype=np.int64)
        mz_flat = np.asarray(stbl["mz"], dtype=np.float32)
        it_flat = np.asarray(stbl["it"], dtype=np.float32)
        mzs_trim, its_trim = [], []
        for s_i in range(len(local_idx)):
            lo, hi = int(off[s_i]), int(off[s_i + 1])
            mt, it = _trim_top_peaks(mz_flat[lo:hi].tolist(), it_flat[lo:hi].tolist(), max_peaks=N_PEAKS)
            mzs_trim.append(mt)
            its_trim.append(it)
        sdf = pd.DataFrame(
            {
                "eval_mol_idx": global_idx,
                "dataset": ds,
                "precursor_mz": np.asarray(stbl["precursor_mz"], dtype=np.float32),
                "adduct": [str(a or "") for a in stbl["adduct"]],
                "instrument_class": [str(x or "unknown") for x in stbl.get("instrument", ["unknown"] * len(local_idx))],
                "collision_energy_ev": list(stbl.get("energies", [None] * len(local_idx))),
                "mz": mzs_trim,
                "intensity": its_trim,
            }
        )
        spec_parts.append(sdf)

    spec_all = pd.concat(spec_parts, ignore_index=True)
    sl_out = sl[["dataset", "molecule_id", "key", "orig_row", "eval_mol_idx", "smiles"]]
    pq.write_table(pa.Table.from_pandas(sl_out, preserve_index=False), out_dir / "shortlist.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(spec_all, preserve_index=False), out_dir / "spectra.parquet", compression="zstd")
    meta = {
        "datasets": list(DC.DEV_DATASETS),
        "n_shortlist_rows": int(len(sl_out)),
        "n_unique_eval_mols": int(len(uniq_mols)),
        "n_unique_smiles": int(sl_out["smiles"].nunique()),
        "n_eval_spectra": int(len(spec_all)),
        "total_bytes": sum(p.stat().st_size for p in out_dir.glob("*.parquet")),
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(
        f"    dev04_eval_pack ready: {meta['n_shortlist_rows']:,} rows, {meta['n_unique_smiles']:,} unique SMILES, "
        f"{meta['n_eval_spectra']:,} spectra ({meta['total_bytes'] / (1024*1024):.1f} MB)"
    )
    return meta


def build_pack(
    *,
    out_dir: Path,
    dev04_out_dir: Path | None,
    audit_commit_path: Path | None,
    flare_v2_ckpt: Path,
    glacier_v2_ckpt: Path,
    max_spectra_per_mol: int = 8,
    max_e180_mols: int = 12_000,
    n_sim_coconut: int = 120_000,
    max_isomers_per_formula: int = 64,
    processes: int = 7,
    seed: int = SEED,
) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify base checkpoints exist and flare_v2 has strip_stereo=False, use_instrument_token=False
    ckpt_meta = torch.load(flare_v2_ckpt, map_location="cpu", weights_only=True)
    if bool(ckpt_meta.get("strip_stereo", False)):
        raise RuntimeError(f"Base checkpoint {flare_v2_ckpt} has strip_stereo=True; expected False!")
    if bool(ckpt_meta.get("use_instrument_token", False)):
        raise RuntimeError(f"Base checkpoint {flare_v2_ckpt} has use_instrument_token=True; expected False!")
    if not glacier_v2_ckpt.is_file():
        raise FileNotFoundError(f"Missing GLACIER v2 checkpoint: {glacier_v2_ckpt}")

    log("1/7 Building strict zero-leakage banned key set (NO CASMI reads)...")
    banned, banned14, ban_stats = build_strict_banned_set()
    log(f"    banned={len(banned):,} keys ({len(banned14):,} unique 14-char prefixes)")

    log("2/7 Scanning combined.parquet for ALL leak-free real molecules (all 10 adducts, pos + neg)...")
    meta_cols = [
        "molecule_key",
        "inchikey14",
        "normalized_smiles",
        "molecular_formula",
        "adduct",
        "instrument_class",
        "ingest_lib",
        "num_peaks",
        "precursor_mz",
    ]
    df_meta = pq.read_table(COMBINED_PARQUET, columns=meta_cols).to_pandas()
    df_meta["row_idx"] = np.arange(len(df_meta), dtype=np.int64)

    valid_adducts = set(ADDUCT_VOCAB[:-1])
    valid_mask = (
        df_meta["molecule_key"].notna()
        & df_meta["normalized_smiles"].notna()
        & (df_meta["normalized_smiles"].astype(str).str.len() > 0)
        & df_meta["molecular_formula"].notna()
        & df_meta["adduct"].isin(valid_adducts)
        & df_meta["precursor_mz"].notna()
        & np.isfinite(df_meta["precursor_mz"].to_numpy(dtype=np.float64, na_value=np.nan))
    )
    df_meta = df_meta[valid_mask].copy()

    mk_s = df_meta["molecule_key"].astype(str)
    ik_s = df_meta["inchikey14"].fillna("").astype(str)
    clean_mask = ~mk_s.isin(banned) & ~mk_s.str[:14].isin(banned14) & ~ik_s.str[:14].isin(banned14)
    df_meta = df_meta[clean_mask].copy()
    df_meta["el_class"] = df_meta["molecular_formula"].map(element_class_of)
    df_meta["is_non_e180"] = df_meta["ingest_lib"].astype(str) != "enveda-180"
    df_meta["is_real_timstof"] = (df_meta["instrument_class"].astype(str) == "timsTOF") & df_meta["is_non_e180"]
    df_meta["is_negative"] = df_meta["adduct"].astype(str).isin(NEG_ADDUCTS)

    mol_agg = (
        df_meta.groupby("molecule_key", sort=True)
        .agg(
            inchikey14=("inchikey14", "first"),
            smiles=("normalized_smiles", "first"),
            formula=("molecular_formula", "first"),
            el_class=("el_class", "first"),
            has_non_e180=("is_non_e180", "any"),
            has_real_timstof=("is_real_timstof", "any"),
            has_negative=("is_negative", "any"),
            n_spec=("row_idx", "count"),
        )
        .reset_index()
    )

    # Keep ALL non-e180 molecules + up to max_e180_mols e180-only molecules (prioritizing CHO & negative mode)
    non_e180_mols = mol_agg[mol_agg["has_non_e180"]].copy()
    e180_only_mols = mol_agg[~mol_agg["has_non_e180"]].copy()
    if len(e180_only_mols) > max_e180_mols:
        e180_prio = e180_only_mols[(e180_only_mols["el_class"] == "CHO") | e180_only_mols["has_negative"]]
        e180_rest = e180_only_mols[~((e180_only_mols["el_class"] == "CHO") | e180_only_mols["has_negative"])]
        if len(e180_prio) >= max_e180_mols:
            e180_keep = e180_prio.iloc[rng.choice(len(e180_prio), size=max_e180_mols, replace=False)]
        else:
            need = max_e180_mols - len(e180_prio)
            e180_keep = pd.concat(
                [e180_prio, e180_rest.iloc[rng.choice(len(e180_rest), size=min(need, len(e180_rest)), replace=False)]],
                ignore_index=True,
            )
    else:
        e180_keep = e180_only_mols

    real_mols = pd.concat([non_e180_mols, e180_keep], ignore_index=True)
    log(
        f"    Validating strip_stereo=False simulability for {len(real_mols):,} real molecules "
        f"(non-e180={len(non_e180_mols):,}, e180-only={len(e180_keep):,})..."
    )
    pos_res = validate_simulable_parallel(real_mols["smiles"].astype(str).tolist(), processes=processes)
    ok_idx = [i for i, r in enumerate(pos_res) if r is not None]
    real_mols = real_mols.iloc[ok_idx].reset_index(drop=True)
    real_mols["smiles"] = [pos_res[i][0] for i in ok_idx]
    real_mols["formula_key"] = real_mols["formula"].map(formula_to_key)
    real_mols = real_mols[real_mols["formula_key"].notna()].reset_index(drop=True)
    real_mols["formula_key"] = real_mols["formula_key"].astype(np.uint64)
    real_mols["prefix14"] = real_mols["molecule_key"].astype(str).str[:14]

    # Deterministic train / disjoint internal-val split by 14-char prefix hash
    # Select ~1,100 disjoint val prefixes covering CHO, neg-mode, real-timsTOF, and CHNO
    p14_df = (
        real_mols.groupby("prefix14", sort=True)
        .agg(
            el_class=("el_class", "first"),
            has_real_timstof=("has_real_timstof", "any"),
            has_negative=("has_negative", "any"),
            has_non_e180=("has_non_e180", "any"),
        )
        .reset_index()
    )
    p14_df["h"] = [key_hash(f"{seed}:{p}") % 1000 for p in p14_df["prefix14"].tolist()]
    # Hold out deterministic ~6% of non-e180 prefixes for internal validation (strictly disjoint!)
    val_p14_set: set[str] = set()
    # 1) val_cho (~400)
    cand_cho = p14_df[(p14_df["el_class"] == "CHO") & p14_df["has_non_e180"]].sort_values("h")
    val_p14_set.update(cand_cho["prefix14"].iloc[:400].tolist())
    # 2) val_neg (~300 additional)
    cand_neg = p14_df[p14_df["has_negative"] & p14_df["has_non_e180"] & ~p14_df["prefix14"].isin(val_p14_set)].sort_values("h")
    val_p14_set.update(cand_neg["prefix14"].iloc[:300].tolist())
    # 3) val_tims (~200 additional)
    cand_tims = p14_df[p14_df["has_real_timstof"] & ~p14_df["prefix14"].isin(val_p14_set)].sort_values("h")
    val_p14_set.update(cand_tims["prefix14"].iloc[:200].tolist())
    # 4) val_chno (~200 additional)
    cand_chno = p14_df[(p14_df["el_class"] == "CHNO") & p14_df["has_non_e180"] & ~p14_df["prefix14"].isin(val_p14_set)].sort_values("h")
    val_p14_set.update(cand_chno["prefix14"].iloc[:200].tolist())

    real_mols["split"] = np.where(real_mols["prefix14"].isin(val_p14_set), "val", "train")
    real_mols["is_simulated"] = False
    real_mols["in_coconut"] = False
    log(
        f"    Real molecules: train={(real_mols['split']=='train').sum():,} "
        f"(CHO={((real_mols['split']=='train') & (real_mols['el_class']=='CHO')).sum():,}, "
        f"neg={((real_mols['split']=='train') & real_mols['has_negative']).sum():,}, "
        f"tims={((real_mols['split']=='train') & real_mols['has_real_timstof']).sum():,}), "
        f"val={(real_mols['split']=='val').sum():,}"
    )

    log("3/7 Extracting diverse real spectra with CHO (3x), timsTOF (3x), and neg-mode (2x) weights...")
    keep_real_keys = set(real_mols["molecule_key"].astype(str).tolist())
    key_to_el = dict(zip(real_mols["molecule_key"].astype(str).tolist(), real_mols["el_class"].astype(str).tolist()))
    df_spec_meta = df_meta[df_meta["molecule_key"].astype(str).isin(keep_real_keys)].copy()

    chosen_row_indices: list[int] = []
    for _, grp in df_spec_meta.groupby("molecule_key", sort=False):
        sel_idx = select_diverse_spectra_for_molecule(grp, max_spectra=max_spectra_per_mol, rng=rng)
        chosen_row_indices.extend(df_spec_meta.loc[sel_idx, "row_idx"].tolist())
    chosen_row_indices = sorted(set(int(x) for x in chosen_row_indices))
    log(f"    Reading {len(chosen_row_indices):,} selected real spectra from combined.parquet...")

    full_tbl = pq.read_table(
        COMBINED_PARQUET,
        columns=[
            "molecule_key",
            "precursor_mz",
            "adduct",
            "instrument_class",
            "ingest_lib",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    ).take(pa.array(chosen_row_indices, type=pa.int64()))

    r_mk = full_tbl.column("molecule_key").to_pylist()
    r_pmz = full_tbl.column("precursor_mz").to_numpy(zero_copy_only=False).astype(np.float64)
    r_add = full_tbl.column("adduct").to_pylist()
    r_inst = full_tbl.column("instrument_class").to_pylist()
    r_lib = full_tbl.column("ingest_lib").to_pylist()
    r_ev = full_tbl.column("collision_energy_ev").to_pylist()
    r_mz = full_tbl.column("ms2_mzs").to_pylist()
    r_it = full_tbl.column("ms2_normalized_intensities").to_pylist()

    real_spec_rows: list[dict[str, Any]] = []
    for i in range(len(r_mk)):
        mz_t, it_t = _trim_top_peaks(r_mz[i], r_it[i], max_peaks=N_PEAKS)
        if len(mz_t) < 2:
            continue
        mk_i = str(r_mk[i])
        add_i = str(r_add[i])
        is_tims = (str(r_inst[i]) == "timsTOF") and (str(r_lib[i]) != "enveda-180")
        is_neg = add_i in NEG_ADDUCTS
        is_cho = key_to_el.get(mk_i) == "CHO"
        w = 1.0
        if is_cho:
            w *= 3.0
        if is_tims:
            w *= 3.0
        if is_neg:
            w *= 2.0
        w = min(w, 12.0)
        real_spec_rows.append(
            {
                "molecule_key": mk_i,
                "precursor_mz": float(r_pmz[i]),
                "adduct": add_i,
                "adduct_id": int(adduct_id(add_i)),
                "instrument_id": int(instrument_id(str(r_inst[i] or ""))),
                "energy_bits": int(pack_energy_bits(r_ev[i])),
                "is_real_timstof": bool(is_tims),
                "is_negative": bool(is_neg),
                "is_simulated": False,
                "sample_weight": float(w),
                "mz": mz_t,
                "intensity": it_t,
            }
        )
    real_spec_df = pd.DataFrame(real_spec_rows)
    # Keep only real molecules with >= 1 valid spectrum
    has_spec_keys = set(real_spec_df["molecule_key"].astype(str).unique().tolist())
    real_mols = real_mols[real_mols["molecule_key"].astype(str).isin(has_spec_keys)].reset_index(drop=True)

    log(f"4/7 Building simulated COCONUT/annotated diversity corpus (target={n_sim_coconut:,})...")
    real_prefix14 = set(real_mols["prefix14"].astype(str).tolist())
    sim_mols_raw, sim_spec_df = build_sim_coconut_corpus(
        banned=banned,
        banned14=banned14,
        exclude_prefix14=real_prefix14 | val_p14_set,
        target_n=n_sim_coconut,
        cho_target_frac=0.70,
        processes=processes,
        seed=seed,
    )
    sim_mols = pd.DataFrame(
        {
            "molecule_key": sim_mols_raw["molecule_key"].astype(str),
            "inchikey14": sim_mols_raw["molecule_key"].astype(str).str[:14],
            "smiles": sim_mols_raw["smiles"].astype(str),
            "formula": sim_mols_raw["formula"].astype(str),
            "formula_key": sim_mols_raw["formula_key"].astype(np.uint64),
            "el_class": sim_mols_raw["el_class"].astype(str),
            "has_real_timstof": False,
            "has_negative": False,
            "split": "train",
            "is_simulated": True,
            "in_coconut": sim_mols_raw["in_coconut"].astype(bool),
        }
    )

    real_mols_out = real_mols[
        [
            "molecule_key",
            "inchikey14",
            "smiles",
            "formula",
            "formula_key",
            "el_class",
            "has_real_timstof",
            "has_negative",
            "split",
            "is_simulated",
            "in_coconut",
        ]
    ].copy()
    all_mols = pd.concat([real_mols_out, sim_mols], ignore_index=True)
    all_mols["mol_id"] = np.arange(len(all_mols), dtype=np.int64)
    key_to_mol_id = dict(zip(all_mols["molecule_key"].astype(str).tolist(), all_mols["mol_id"].tolist()))

    all_specs = pd.concat([real_spec_df, sim_spec_df], ignore_index=True)
    all_specs["mol_id"] = all_specs["molecule_key"].map(key_to_mol_id).astype(np.int64)

    log("5/7 Mining dynamic same-formula isomer pools from formula_to_isomer/index (strip_stereo=False)...")
    idx_lookup = Index()
    unique_fkeys = sorted(set(int(x) for x in all_mols["formula_key"].tolist()))
    log(f"    Unique formulas across train+val: {len(unique_fkeys):,}")

    # Collect candidate isomers per formula (scrubbed of banned keys & val prefixes)
    val_keys_all = set(all_mols.loc[all_mols["split"] == "val", "molecule_key"].astype(str).tolist())
    val_p14_all = {k[:14] for k in val_keys_all}

    raw_pool_smis: dict[str, tuple[str, bool]] = {}  # key -> (smiles, is_annotated)
    fkey_to_keys: dict[int, list[str]] = {}
    for fk in unique_fkeys:
        rows = idx_lookup.entries(int(fk))
        if rows is None or rows.num_rows == 0:
            continue
        keys_c = rows["key"].to_pylist()
        smis_c = rows["smiles"].to_pylist()
        bio_c = rows["biological"].to_pylist() if "biological" in rows.column_names else [False] * len(keys_c)
        coco_c = rows["in_coconut"].to_pylist() if "in_coconut" in rows.column_names else [False] * len(keys_c)
        chg_c = rows["charge"].to_pylist() if "charge" in rows.column_names else [0] * len(keys_c)
        lab_c = rows["labelled"].to_pylist() if "labelled" in rows.column_names else [False] * len(keys_c)

        ann_cands: list[tuple[str, str]] = []
        pub_cands: list[tuple[str, str]] = []
        seen_k14: set[str] = set()
        for k, s, is_bio, is_coco, chg, is_lab in zip(keys_c, smis_c, bio_c, coco_c, chg_c, lab_c):
            if not k or not s or int(chg or 0) != 0 or bool(is_lab):
                continue
            ks = str(k)
            k14 = ks[:14]
            if ks in banned or k14 in banned14 or k14 in seen_k14:
                continue
            seen_k14.add(k14)
            if bool(is_bio) or bool(is_coco):
                ann_cands.append((ks, str(s)))
            else:
                pub_cands.append((ks, str(s)))

        picked = ann_cands[:max_isomers_per_formula]
        rem = max_isomers_per_formula - len(picked)
        if rem > 0 and pub_cands:
            if len(pub_cands) > rem:
                sel_p = rng.choice(len(pub_cands), size=rem, replace=False)
                picked.extend(pub_cands[int(i)] for i in np.sort(sel_p))
            else:
                picked.extend(pub_cands)
        if picked:
            kept: list[str] = []
            for ks, sm in picked:
                kept.append(ks)
                if ks not in raw_pool_smis:
                    raw_pool_smis[ks] = (sm, True)
            fkey_to_keys[fk] = kept

    # Validate simulability of mined decoy SMILES not already in all_mols
    known_key_to_smi = dict(zip(all_mols["molecule_key"].astype(str).tolist(), all_mols["smiles"].astype(str).tolist()))
    need_val_keys = [k for k in raw_pool_smis if k not in known_key_to_smi]
    log(f"    Validating strip_stereo=False simulability for {len(need_val_keys):,} mined index decoy structures...")
    val_decoy_res = validate_simulable_parallel([raw_pool_smis[k][0] for k in need_val_keys], processes=processes)
    for k, r in zip(need_val_keys, val_decoy_res):
        if r is not None:
            known_key_to_smi[k] = r[0]

    # Build unified structures table (all positives + all valid mined decoys)
    all_struct_keys = sorted(known_key_to_smi.keys())
    struct_key_to_sid = {k: i for i, k in enumerate(all_struct_keys)}
    struct_df = pd.DataFrame(
        {
            "struct_id": np.arange(len(all_struct_keys), dtype=np.int64),
            "molecule_key": all_struct_keys,
            "smiles": [known_key_to_smi[k] for k in all_struct_keys],
        }
    )
    all_mols["struct_id"] = all_mols["molecule_key"].map(struct_key_to_sid).astype(np.int64)

    # Build formula isomer pools (scrubbing val prefixes from train pools!)
    pool_rows: list[dict[str, Any]] = []
    for fk, keys_l in sorted(fkey_to_keys.items()):
        train_sids = [
            struct_key_to_sid[k]
            for k in keys_l
            if k in struct_key_to_sid and (k not in val_keys_all) and (k[:14] not in val_p14_all)
        ]
        val_sids = [struct_key_to_sid[k] for k in keys_l if k in struct_key_to_sid]
        if train_sids or val_sids:
            pool_rows.append(
                {
                    "formula_key": np.uint64(fk),
                    "train_struct_ids": train_sids,
                    "val_struct_ids": val_sids,
                }
            )
    pool_df = pd.DataFrame(pool_rows)
    val_pool_map = dict(zip(pool_df["formula_key"].tolist(), pool_df["val_struct_ids"].tolist()))

    # Build internal validation panel (disjoint train-only molecules with up to 32 same-formula decoys)
    val_mols = all_mols[all_mols["split"] == "val"].copy()
    val_specs = all_specs[all_specs["mol_id"].isin(set(val_mols["mol_id"].tolist()))].copy()
    val_mol_to_spec = val_specs.groupby("mol_id").first().reset_index()
    val_panel_rows: list[dict[str, Any]] = []
    mol_info_map = val_mols.set_index("mol_id").to_dict(orient="index")
    for _, srow in val_mol_to_spec.iterrows():
        mid = int(srow["mol_id"])
        minfo = mol_info_map[mid]
        pos_sid = int(minfo["struct_id"])
        fk = int(minfo["formula_key"])
        cands = [s for s in val_pool_map.get(fk, []) if s != pos_sid][:32]
        if len(cands) < 3:
            continue
        val_panel_rows.append(
            {
                "mol_id": mid,
                "molecule_key": str(minfo["molecule_key"]),
                "pos_struct_id": pos_sid,
                "neg_struct_ids": cands,
                "el_class": str(minfo["el_class"]),
                "is_real_timstof": bool(minfo["has_real_timstof"]),
                "is_negative": bool(srow["is_negative"]),
                "precursor_mz": float(srow["precursor_mz"]),
                "adduct_id": int(srow["adduct_id"]),
                "instrument_id": int(srow["instrument_id"]),
                "energy_bits": int(srow["energy_bits"]),
                "mz": list(srow["mz"]),
                "intensity": list(srow["intensity"]),
            }
        )
    val_panel_df = pd.DataFrame(val_panel_rows)

    log("6/7 Running HARD zero-leakage assertions on every output table...")
    assert_zero_leakage(
        "all_mols",
        all_mols["molecule_key"].astype(str).tolist(),
        banned,
        banned14,
        ik14s=all_mols["inchikey14"].fillna("").astype(str).tolist(),
    )
    assert_zero_leakage("all_specs", all_specs["molecule_key"].astype(str).tolist(), banned, banned14)
    assert_zero_leakage("structures", struct_df["molecule_key"].astype(str).tolist(), banned, banned14)
    assert_zero_leakage("val_panel", val_panel_df["molecule_key"].astype(str).tolist(), banned, banned14)

    # Verify zero prefix14 overlap between train and val
    train_p14 = set(all_mols.loc[all_mols["split"] == "train", "molecule_key"].astype(str).str[:14].tolist())
    val_p14_chk = set(all_mols.loc[all_mols["split"] == "val", "molecule_key"].astype(str).str[:14].tolist())
    if train_p14 & val_p14_chk:
        raise RuntimeError(f"Train/Val 14-char overlap detected: {len(train_p14 & val_p14_chk)}")

    # Write pack files (float32 peak lists for compact zstd size <= 350 MB)
    (out_dir / "banned_keys.txt").write_text("\n".join(sorted(banned)) + "\n")
    pq.write_table(pa.Table.from_pandas(all_mols, preserve_index=False), out_dir / "molecules.parquet", compression="zstd")
    spec_schema = pa.schema(
        [
            ("molecule_key", pa.string()),
            ("mol_id", pa.int64()),
            ("precursor_mz", pa.float32()),
            ("adduct", pa.string()),
            ("adduct_id", pa.int16()),
            ("instrument_id", pa.int16()),
            ("energy_bits", pa.int64()),
            ("is_real_timstof", pa.bool_()),
            ("is_negative", pa.bool_()),
            ("is_simulated", pa.bool_()),
            ("sample_weight", pa.float32()),
            ("mz", pa.list_(pa.float32())),
            ("intensity", pa.list_(pa.float32())),
        ]
    )
    pq.write_table(
        pa.Table.from_pandas(all_specs[[f.name for f in spec_schema]], schema=spec_schema, preserve_index=False),
        out_dir / "spectra.parquet",
        compression="zstd",
    )
    pq.write_table(pa.Table.from_pandas(struct_df, preserve_index=False), out_dir / "structures.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(pool_df, preserve_index=False), out_dir / "isomer_pools.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(val_panel_df, preserve_index=False), out_dir / "val_panel.parquet", compression="zstd")

    file_sizes = {p.name: int(p.stat().st_size) for p in sorted(out_dir.iterdir()) if p.is_file()}
    total_bytes = sum(file_sizes.values())
    if total_bytes > 250 * 1024 * 1024:
        raise RuntimeError(f"Pack exceeded 250 MB cap: {total_bytes / (1024*1024):.1f} MB")

    audit = {
        "schema": "flare_cross_pack_audit/v1",
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "casmi_files_read": 0,
        "strip_stereo": False,
        "use_instrument_token": False,
        "banned_stats": ban_stats,
        "leakage_hits": {
            "all_mols": 0,
            "all_specs": 0,
            "structures": 0,
            "val_panel": 0,
            "train_val_prefix14_overlap": 0,
        },
        "counts": {
            "train_real_mols": int(((all_mols["split"] == "train") & (~all_mols["is_simulated"])).sum()),
            "train_sim_mols": int(((all_mols["split"] == "train") & (all_mols["is_simulated"])).sum()),
            "train_sim_coconut_mols": int(((all_mols["split"] == "train") & (all_mols["is_simulated"]) & (all_mols["in_coconut"])).sum()),
            "train_cho_mols": int(((all_mols["split"] == "train") & (all_mols["el_class"] == "CHO")).sum()),
            "val_mols": int((all_mols["split"] == "val").sum()),
            "val_panel_size": int(len(val_panel_df)),
            "val_panel_cho": int((val_panel_df["el_class"] == "CHO").sum()),
            "val_panel_neg": int(val_panel_df["is_negative"].sum()),
            "val_panel_tims": int(val_panel_df["is_real_timstof"].sum()),
            "val_panel_chno": int((val_panel_df["el_class"] == "CHNO").sum()),
            "real_spectra": int((~all_specs["is_simulated"]).sum()),
            "sim_spectra": int(all_specs["is_simulated"].sum()),
            "real_timstof_spectra": int(all_specs["is_real_timstof"].sum()),
            "real_neg_spectra": int(all_specs["is_negative"].sum()),
            "total_unique_structures": int(len(struct_df)),
            "formula_isomer_pools": int(len(pool_df)),
        },
        "pack_size_bytes": int(total_bytes),
        "pack_size_mb": round(total_bytes / (1024 * 1024), 2),
        "files": file_sizes,
    }

    if dev04_out_dir is not None:
        log("7/7 Building compact dev04_eval_pack (4 dev datasets ONLY — ZERO CASMI)...")
        audit["dev04_eval_pack"] = build_dev04_eval_pack(dev04_out_dir)

    (out_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if audit_commit_path is not None:
        audit_commit_path.parent.mkdir(parents=True, exist_ok=True)
        audit_commit_path.write_text(json.dumps(audit, indent=2) + "\n")

    log(
        f"DONE in {audit['elapsed_seconds']:.1f}s! Pack={audit['pack_size_mb']:.2f} MB | "
        f"train_real={audit['counts']['train_real_mols']:,} + train_sim={audit['counts']['train_sim_mols']:,} | "
        f"real_spec={audit['counts']['real_spectra']:,} + sim_spec={audit['counts']['sim_spectra']:,} | "
        f"val_panel={audit['counts']['val_panel_size']:,} | leakage_hits=0"
    )
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build zero-leakage FLARE-Cross real+COCONUT training pack.")
    ap.add_argument("--out", type=Path, default=OUT_PACK_DEFAULT)
    ap.add_argument("--dev04-out", type=Path, default=OUT_DEV04_DEFAULT)
    ap.add_argument("--audit-out", type=Path, default=AUDIT_COMMIT_DEFAULT)
    ap.add_argument("--flare-v2-ckpt", type=Path, default=FLARE_V2_DEFAULT)
    ap.add_argument("--glacier-v2-ckpt", type=Path, default=GLACIER_V2_DEFAULT)
    ap.add_argument("--max-spectra-per-mol", type=int, default=5)
    ap.add_argument("--max-e180-mols", type=int, default=12_000)
    ap.add_argument("--n-sim-coconut", type=int, default=120_000)
    ap.add_argument("--max-isomers-per-formula", type=int, default=32)
    ap.add_argument("--processes", type=int, default=7)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    with lock(args.out):
        build_pack(
            out_dir=args.out,
            dev04_out_dir=args.dev04_out,
            audit_commit_path=args.audit_out,
            flare_v2_ckpt=args.flare_v2_ckpt,
            glacier_v2_ckpt=args.glacier_v2_ckpt,
            max_spectra_per_mol=args.max_spectra_per_mol,
            max_e180_mols=args.max_e180_mols,
            n_sim_coconut=args.n_sim_coconut,
            max_isomers_per_formula=args.max_isomers_per_formula,
            processes=args.processes,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
