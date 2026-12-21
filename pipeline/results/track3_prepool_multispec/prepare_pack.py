"""The training pack of PrePool-MultiSpec (exp-w5-prepool-multispec), with its leakage audit. CPU only.

Writes this worktree's build/track3_prepool_multispec/train_pack/ (never the main checkout's build/) and
pipeline/results/track3_prepool_multispec/leakage_audit.json.

A training item is a GROUP: the spectra of one molecule (14-character block) on one instrument class.
  real  the cleaned table (build/clean/combined.parquet) after the bans: rows with an adduct of the ranker's vocabulary
        (featurise.ADDUCT_VOCAB, `unknown` excluded), a usable precursor m/z, at least one peak and a formula that
        parses; grouped by (block, instrument class); groups with at least two spectra. At most MAX_SPECTRA spectra
        per group, each (polarity, adduct, energy) combination first. At most N_REAL groups: half timsTOF, half the
        other instruments; in each half both polarities first, then several adducts or energies, then the rest, CHO
        molecules first inside each level, then at random.
  sim   GLACIER v1 (build/glacier/simulations, [M+H]+, the QTOF label) at 20, 35 and 60 eV: one group of three spectra
        per structure (the multi-energy replay). Structures after the bans, outside the validation blocks, N_SIM of
        them in a fixed random order of the store's parts. Precursor m/z: RDKit's exact mass plus a proton. GLACIER v2's
        negative stores are not used: they hold simulated candidates of the development molecules (README).

Validation panel: the real groups of the molecules that ranker B never trained on. B's run (ranker_v2/ranker/train.py
`molecule_split`) ordered the library's molecule keys after its bans by a blake2b hash and kept the first 3,000 as its
validation molecules. With this pack's bans (a superset of B's), the first N_VAL_B_UNSEEN keys of the same order are
inside B's 3,000 as long as fewer than 3,000 - N_VAL_B_UNSEEN of B's first 3,000 are banned here only (audit:
`b_unseen_margin`). No validation block appears in a training group or in a training pool.

Bans (both keys of every molecule: the full key and the 14-character block, and the plain 14-character block):
  * every answer of the four development datasets, every fold and external_check (catalog.answers: metric_key and
    plain_ik14);
  * pipeline.flare.data.build_banned_key_set: exclude_keys, their aliases, the held-out list final_slice_t1 with its
    aliases (load_protected), the identity registry's protected groups and its CASMI / Enveda / TIMS Bench members;
    verify_banned_keys_cover_holdouts must pass. No CASMI file is read.

Pools: same-formula structures from the isomer index (build/formula_to_isomer/index): neutral, not labelled, not
banned, one per block, annotated (biological or COCONUT) first, then PubChem at random; up to MAX_DECOYS + 1 per
formula for training (no validation block) and for validation (all). The trainer's cache stage mines each training
group's hardest decoys under ranker B from its pool; validation uses the whole pool. Structures are identified by their 14-character block;
their Morgan count fingerprints (the ranker's, fingerprint.py) are stored sparse, so that B's frozen structure tower
runs once at the session's start.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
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

from clean.adducts import ADDUCTS, PROTON  # noqa: E402
from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.formula.rules import KEY_MAX, pack_keys, parse_formula, unpack_keys  # noqa: E402
from pipeline.isomer_rank.featurise import ADDUCT_VOCAB, N_PEAKS, energy_multihot  # noqa: E402
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402

EXP = "track3_prepool_multispec"
RESULTS = ROOT / "pipeline" / "results" / EXP
PACK_DIR = OUT / EXP / "train_pack"
FROZEN = INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED = INPUTS / "clean" / "combined.parquet"
GLACIER_V1 = INPUTS / "glacier" / "simulations"
SIM_ENERGIES = ("MH_20eV", "MH_35eV", "MH_60eV")
SEED = 20261202
MAX_SPECTRA = 8
N_REAL = 90_000
N_SIM = 30_000
N_VAL_B_UNSEEN = 2_800
B_VAL_SIZE = 3_000
MAX_DECOYS = 63  # pools keep up to 64 structures per formula: the trainer mines B's hardest from them
MIN_DECOYS = 3
PACK_FILES = ("groups.parquet", "spectra.parquet", "peaks_mz.npy", "peaks_int.npy", "structures.parquet", "fp_off.npy",
              "fp_idx.npy", "fp_cnt.npy", "pools.parquet", "manifest.json")
DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key_hash(key: str) -> int:
    """ranker_v2/ranker/data.py key_hash: the order of B's molecule split."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def formula_keys(formulas) -> tuple[np.ndarray, np.ndarray]:
    """(uint64 keys of the formulas that parse, mask). Never through a float (the low bits hold Cl, Br, I)."""
    formulas = list(formulas)
    ok = np.zeros(len(formulas), bool)
    rows = []
    for i, f in enumerate(formulas):
        a = parse_formula(f) if isinstance(f, str) and f else None
        if a is None or (a < 0).any() or (a > KEY_MAX).any():
            continue
        ok[i] = True
        rows.append(a)
    keys = pack_keys(np.stack(rows)).astype(np.uint64) if rows else np.zeros(0, np.uint64)
    return keys, ok


def polarity_of(adduct: str) -> int:
    return 0 if ADDUCTS[adduct][0] > 0 else 1


def energy_bits(ev) -> int:
    mh = energy_multihot(ev)
    return int(sum(1 << int(i) for i in np.flatnonzero(mh)))


def energy_tag(ev) -> str:
    try:
        vals = [float(x) for x in (ev if ev is not None else [])]
    except TypeError:
        vals = []
    vals = [v for v in vals if math.isfinite(v)]
    return ",".join(f"{v:g}" for v in sorted(vals))


def element_class(formula: str) -> str:
    return DC.element_class_of(formula)


# --------------------------------------------------------------------------------------------------------- bans


def build_bans() -> tuple[set[str], set[str], dict[str, Any]]:
    from pipeline.flare.data import build_banned_key_set, verify_banned_keys_cover_holdouts
    dev_keys: set[str] = set()
    per_ds = {}
    for ds in DEV_DATASETS:
        DC.assert_no_casmi([ds])
        ans = catalog.answers(ds)
        ks = set()
        for c in ("metric_key", "plain_ik14"):
            ks |= {str(k).strip() for k in ans[c].dropna() if str(k).strip() and str(k).strip().lower() not in ("none", "nan")}
        per_ds[ds] = len(ks)
        dev_keys |= ks
    banned, counts = build_banned_key_set(FROZEN, dev_unseen_answer_keys=dev_keys, require_identity_registry=True)
    cover = verify_banned_keys_cover_holdouts(banned, frozen_dir=FROZEN)
    b14 = {k[:14] for k in banned if len(k) >= 14}
    rec = {**counts, "dev_answer_keys_all_folds_both_keys": len(dev_keys), "dev_answer_keys_per_dataset": per_ds,
           "banned_blocks14": len(b14), "holdout_cover": cover, "casmi_files_read": 0}
    return banned, b14, rec


def is_banned(full: str, block: str, banned: set[str], b14: set[str]) -> bool:
    full = str(full or "")
    block = str(block or full[:14])
    return full in banned or block in banned or full[:14] in b14 or block in b14


# --------------------------------------------------------------------------------------------- real groups


META_COLS = ["molecule_key", "inchikey", "inchikey14", "normalized_smiles", "molecular_formula", "ionization_mode", "adduct",
             "precursor_mz", "collision_energy_ev", "instrument_class", "num_peaks", "ingest_lib"]


def b_bans_subset() -> set[str]:
    """A subset of ranker B's exclusion list, rebuilt as pipeline/results/ranker_v2_v2/scripts/prepare_data.py built it
    (the frozen lists, the identity registry and the development answers the archived ranker never saw), without the
    parts that are not on this box (its setrank cache, its alias expansion over the cleaned table). No CASMI file."""
    from pipeline.flare.data import build_banned_key_set
    unseen: set[str] = set()
    for ds in DEV_DATASETS:
        DC.assert_no_casmi([ds])
        pop = catalog.population(ds)
        pop = pop[pop.in_primary_denominator]
        seen = pop.in_cleaned_reference.astype(bool) & ~pop.in_legacy_tier1.astype(bool) & ~pop.in_legacy_tier2.astype(bool)
        ids = set(pop.loc[~seen, "case_id"].tolist())
        ans = catalog.answers(ds)
        unseen |= set(ans.loc[ans["case_id"].isin(ids), "metric_key"].tolist())
    banned, _ = build_banned_key_set(FROZEN, dev_unseen_answer_keys=unseen, require_identity_registry=True)
    return set(banned)


def b_split_position_bound(all_keys: set[str], last_key: str, b_subset: set[str]) -> int:
    """An upper bound on the place of `last_key` in B's validation order: the library keys before it in the hash order
    that a SUBSET of B's bans leaves (B kept no more keys than that). Below B_VAL_SIZE, every key up to it was in B's
    validation molecules or excluded by B: never a training molecule of B."""
    b14 = {k[:14] for k in b_subset}
    h = key_hash(last_key)
    return sum(1 for k in all_keys if key_hash(k) < h and k not in b_subset and k[:14] not in b14)


def b_unseen_blocks(all_keys: set[str], banned: set[str], b14: set[str], n: int, b_subset: set[str] | None = None) -> tuple[list[str], dict[str, Any]]:
    """The first n library keys after the bans in ranker_v2's hash order (inside B's validation 3,000; module doc)."""
    kept = sorted((k for k in all_keys if k not in banned and k[:14] not in b14), key=key_hash)
    rec = {"library_keys": len(all_keys), "kept_after_bans": len(kept), "taken": n, "b_val_size": B_VAL_SIZE, "b_unseen_margin": B_VAL_SIZE - n}
    if b_subset is not None and n > 0:
        bound = b_split_position_bound(all_keys, kept[n - 1], b_subset)
        rec.update({"last_key_b_position_upper_bound": int(bound), "inside_b_validation": bool(bound < B_VAL_SIZE),
                    "b_bans_subset_size": len(b_subset),
                    "assumption": "the cleaned table B read held no library key that the current table lacks"})
    return kept[:n], rec


def read_real(banned: set[str], b14: set[str], log=log) -> tuple[pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    t = pq.read_table(COMBINED, columns=META_COLS).to_pandas()
    t["row"] = np.arange(len(t), dtype=np.int64)
    n0 = len(t)
    ik = t.inchikey.fillna("").astype(str)
    blk = t.molecule_key.fillna("").astype(str)
    ik14 = t.inchikey14.fillna("").astype(str)
    bad = ik.isin(banned) | blk.isin(banned) | blk.isin(b14) | ik.str[:14].isin(b14) | ik14.isin(b14)
    vocab = set(ADDUCT_VOCAB) - {"unknown"}
    prec = pd.to_numeric(t.precursor_mz, errors="coerce")
    keep = (~bad) & t.adduct.isin(vocab) & np.isfinite(prec) & (prec > 0) & (t.num_peaks.fillna(0) > 0) & (blk.str.len() == 14)
    t = t[keep].copy()
    uf = t.molecular_formula.fillna("").astype(str).unique().tolist()
    fk, ok = formula_keys(uf)
    fk_of = {f: int(k) for f, k in zip([f for f, o in zip(uf, ok) if o], fk.tolist())}
    t = t[t.molecular_formula.isin(fk_of)].copy()
    t["formula_key"] = np.array([fk_of[f] for f in t.molecular_formula], dtype=np.uint64)
    t["block"] = t.molecule_key.astype(str)
    t["polarity"] = [polarity_of(a) for a in t.adduct]
    t["etag"] = [energy_tag(v) for v in t.collision_energy_ev]
    t["instrument_class"] = t.instrument_class.fillna("unknown").astype(str)
    rec = {"rows_read": int(n0), "rows_banned": int(bad.sum()), "rows_kept": int(len(t)), "seconds": round(time.time() - t0, 1)}
    log(f"  real: {n0:,} rows read, {int(bad.sum()):,} banned, {len(t):,} usable ({rec['seconds']} s)")
    return t, rec


def select_groups(t: pd.DataFrame, val_blocks: set[str], rng: np.random.Generator, n_real: int) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """(chosen spectra rows, groups, stats). Diversity first within a group; priority between groups."""
    t = t.copy()
    t["gkey"] = t.block + "|" + t.instrument_class
    t["rnd"] = rng.random(len(t))
    t["combo"] = t.polarity.astype(str) + "|" + t.adduct + "|" + t.etag
    t = t.sort_values(["gkey", "rnd"], kind="mergesort")
    t["combo_rank"] = t.groupby(["gkey", "combo"], sort=False).cumcount()
    t = t.sort_values(["gkey", "combo_rank", "rnd"], kind="mergesort")
    n_in = t.groupby("gkey", sort=False).size()
    t = t[t.gkey.map(n_in) >= 2]
    t = t.groupby("gkey", sort=False).head(MAX_SPECTRA)
    g = t.groupby("gkey", sort=False).agg(block=("block", "first"), instrument_class=("instrument_class", "first"),
                                         formula=("molecular_formula", "first"), smiles=("normalized_smiles", "first"),
                                         n_spec=("row", "size"), n_pol=("polarity", "nunique"), n_add=("adduct", "nunique"),
                                         n_e=("etag", "nunique")).reset_index()
    g["formula_key"] = t.groupby("gkey", sort=False).formula_key.first().to_numpy(dtype=np.uint64)
    g["split"] = np.where(g.block.isin(val_blocks), "val", "train")
    ecls = {f: element_class(f) for f in g.formula.unique().tolist()}
    g["cho"] = g.formula.map(ecls).eq("CHO")
    tr = g[g.split == "train"].copy()
    tims = (tr.instrument_class == "timsTOF").to_numpy()
    # strata: half timsTOF (the test's instrument; mostly the enveda-180 library), half the other instruments (the
    # public libraries, where most natural products are); within each, both polarities first, then several adducts or
    # energies, then the rest; CHO molecules first inside each level (the gate's slice); then at random
    pri = np.where(tr.n_pol == 2, 1, np.where((tr.n_add > 1) | (tr.n_e > 1), 2, 3))
    tr["pri"] = pri
    tr["rnd"] = rng.random(len(tr))
    tr["notcho"] = (~tr.cho).astype(int)
    n_avail = len(tr)
    q_tims = min(int(tims.sum()), n_real // 2)
    q_other = min(int((~tims).sum()), n_real - q_tims)
    q_tims = min(int(tims.sum()), n_real - q_other)
    pick = lambda d, q: d.sort_values(["pri", "notcho", "rnd"], kind="mergesort").head(q)  # noqa: E731
    tr = pd.concat([pick(tr[tims], q_tims), pick(tr[~tims], q_other)])
    stats = {"groups_available_train": int(n_avail), "groups_available_timsTOF": int(tims.sum()), "groups_available_other": int((~tims).sum()),
             "taken_timsTOF": int(q_tims), "taken_other": int(q_other),
             "train_priority_available": {str(k): int(v) for k, v in sorted(Counter(pri.tolist()).items())},
             "train_priority_taken": {str(k): int(v) for k, v in sorted(Counter(tr.pri.tolist()).items())},
             "cho_available": int(g.loc[g.split == "train", "cho"].sum()), "cho_taken": int(tr.cho.sum()),
             "priority_meaning": {"1": "both polarities", "2": "several adducts or energies", "3": "other"},
             "strata": "half timsTOF, half the other instruments; CHO first inside each priority level"}
    g = pd.concat([tr.drop(columns=["pri", "rnd", "notcho"]), g[g.split == "val"]], ignore_index=True)
    t = t[t.gkey.isin(set(g.gkey))]
    stats.update({"groups_train": int((g.split == "train").sum()), "groups_val": int((g.split == "val").sum())})
    return t, g, stats


def read_peaks(rows: np.ndarray, log=log) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The peaks of the given rows of the cleaned table (top N_PEAKS by intensity, in m/z order), in `rows` order."""
    want = np.zeros(pq.ParquetFile(COMBINED).metadata.num_rows, bool)
    want[rows] = True
    out_mz: dict[int, np.ndarray] = {}
    out_it: dict[int, np.ndarray] = {}
    start = 0
    f = pq.ParquetFile(COMBINED)
    for b in f.iter_batches(batch_size=100_000, columns=["ms2_mzs", "ms2_normalized_intensities"]):
        n = b.num_rows
        idx = np.flatnonzero(want[start:start + n])
        if len(idx):
            mzc, itc = b.column(0), b.column(1)
            for i in idx.tolist():
                mz = np.asarray(mzc[i].as_py() or [], np.float64)
                it = np.asarray(itc[i].as_py() or [], np.float64)
                okm = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                mz, it = mz[okm], it[okm]
                if len(mz) > N_PEAKS:
                    k = np.sort(np.argsort(it, kind="stable")[-N_PEAKS:])
                    mz, it = mz[k], it[k]
                o = np.argsort(mz, kind="stable")
                out_mz[start + i] = mz[o].astype(np.float32)
                out_it[start + i] = it[o].astype(np.float32)
        start += n
    log(f"  peaks of {len(rows):,} rows read")
    return [out_mz[int(r)] for r in rows], [out_it[int(r)] for r in rows]


# ---------------------------------------------------------------------------------------------- simulated groups


def _sim_meta(smiles: list[str]) -> list[tuple[str, float] | None]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None or Chem.GetFormalCharge(m) != 0:
            out.append(None)
            continue
        out.append((CalcMolFormula(m), float(ExactMolWt(m))))
    return out


def read_sim(banned: set[str], b14: set[str], val_blocks: set[str], n_sim: int, rng: np.random.Generator, processes: int,
             log=log) -> tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    parts = sorted(p.name for p in (GLACIER_V1 / SIM_ENERGIES[0]).glob("part-*.parquet"))
    order = rng.permutation(len(parts))
    keys: list[str] = []
    smi: list[str] = []
    spectra: list[list[tuple[np.ndarray, np.ndarray]]] = []
    n_banned = n_val = 0
    for pi in order.tolist():
        if len(keys) >= n_sim:
            break
        tabs = [pq.read_table(GLACIER_V1 / e / parts[pi], columns=["molecule_key", "smiles", "mz", "intensity", "error"]) for e in SIM_ENERGIES]
        k0 = tabs[0].column("molecule_key").to_pylist()
        if any(tb.column("molecule_key").to_pylist() != k0 for tb in tabs[1:]):
            raise RuntimeError(f"GLACIER v1 parts {parts[pi]} are not aligned across energies")
        errs = [tb.column("error").to_pylist() for tb in tabs]
        s0 = tabs[0].column("smiles").to_pylist()
        cols = [(tb.column("mz"), tb.column("intensity")) for tb in tabs]
        for i, k in enumerate(k0):
            if len(keys) >= n_sim:
                break
            if not k or any(e[i] for e in errs):
                continue
            if k in banned or k[:14] in b14:
                n_banned += 1
                continue
            if k[:14] in val_blocks:
                n_val += 1
                continue
            sp = []
            for mzc, itc in cols:
                mz = np.asarray(mzc[i].as_py() or [], np.float64)
                it = np.asarray(itc[i].as_py() or [], np.float64)
                okm = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
                mz, it = mz[okm], it[okm]
                if len(mz) > N_PEAKS:
                    kk = np.sort(np.argsort(it, kind="stable")[-N_PEAKS:])
                    mz, it = mz[kk], it[kk]
                o = np.argsort(mz, kind="stable")
                sp.append((mz[o].astype(np.float32), it[o].astype(np.float32)))
            if any(len(x[0]) == 0 for x in sp):
                continue
            keys.append(k[:14])
            smi.append(s0[i])
            spectra.append(sp)
    chunks = [smi[i:i + 2000] for i in range(0, len(smi), 2000)]
    with get_context("spawn").Pool(max(1, processes)) as pool:
        meta = [x for part in pool.map(_sim_meta, chunks) for x in part]
    rows = []
    mzs: list[np.ndarray] = []
    its: list[np.ndarray] = []
    n_bad = 0
    for k, s, sp, me in zip(keys, smi, spectra, meta):
        if me is None:
            n_bad += 1
            continue
        fk, ok = formula_keys([me[0]])
        if not ok[0]:
            n_bad += 1
            continue
        prec = me[1] + PROTON
        for (mz, it), e in zip(sp, (20.0, 35.0, 60.0)):
            rows.append({"block": k, "smiles": s, "formula": me[0], "formula_key": int(fk[0]), "precursor_mz": prec, "adduct": "[M+H]+",
                         "polarity": 0, "energies": [e], "instrument_class": "simulated_QTOF"})
            mzs.append(mz)
            its.append(it)
    df = pd.DataFrame(rows)
    stats = {"structures_taken": len(set(df.block)) if len(df) else 0, "banned_skipped": n_banned, "val_blocks_skipped": n_val,
             "unparsable_or_charged": n_bad, "energies_ev": [20, 35, 60], "store": str(GLACIER_V1)}
    log(f"  sim: {stats['structures_taken']:,} GLACIER v1 structures with three energies")
    return df, mzs, its, stats


# ----------------------------------------------------------------------------------------------------------- pools


def build_pools(fkeys: np.ndarray, banned: set[str], b14: set[str], val_blocks: set[str], rng: np.random.Generator,
                log=log) -> tuple[dict[int, list[tuple[str, str]]], dict[str, Any]]:
    """formula key -> [(block, smiles)] of decoys: annotated first, then PubChem at random; at most MAX_DECOYS + 9
    kept here (the training and validation pools are cut from it)."""
    from pipeline.formula_to_isomer.lookup import Index
    idx = Index()
    fk = np.unique(np.asarray(fkeys, np.uint64))
    spans = idx.spans(fk)
    tbl = idx.table
    pools: dict[int, list[tuple[str, str]]] = {}
    n_ban = 0
    for k, (a, b) in zip(fk.tolist(), spans.tolist()):
        if b <= a:
            continue
        rows = tbl.slice(a, b - a)
        ann, pub = [], []
        seen = set()
        for key, s, bio, coco, chg, lab in zip(rows.column("key").to_pylist(), rows.column("smiles").to_pylist(), rows.column("biological").to_pylist(),
                                               rows.column("in_coconut").to_pylist(), rows.column("charge").to_pylist(), rows.column("labelled").to_pylist()):
            if not key or not s or int(chg or 0) != 0 or bool(lab):
                continue
            key = str(key)
            blk = key[:14]
            if key in banned or blk in b14 or blk in banned:
                n_ban += 1
                continue
            if blk in seen:
                continue
            seen.add(blk)
            (ann if (bool(bio) or bool(coco)) else pub).append((blk, str(s)))
        cap = MAX_DECOYS + 9  # a margin for validation blocks and fingerprint failures; the pools keep MAX_DECOYS + 1
        picked = ann[:cap]
        if len(picked) < cap and pub:
            r = cap - len(picked)
            sel = np.sort(rng.choice(len(pub), size=min(r, len(pub)), replace=False))
            picked += [pub[int(i)] for i in sel]
        if picked:
            pools[int(k)] = picked
    log(f"  pools: {len(fk):,} formulas, {len(pools):,} with decoys")
    return pools, {"formulas": int(len(fk)), "formulas_with_decoys": len(pools), "index_rows_banned": n_ban}


# ------------------------------------------------------------------------------------------------------------- main


def build(args) -> dict[str, Any]:
    global PACK_DIR
    PACK_DIR = Path(args.out)
    rng = np.random.default_rng(SEED)
    t_start = time.time()
    banned, b14, ban_rec = build_bans()
    log(f"bans: {ban_rec['total_unique']:,} keys, {ban_rec['banned_blocks14']:,} blocks")
    real, real_rec = read_real(banned, b14)
    all_keys = set(pq.read_table(COMBINED, columns=["molecule_key"]).column(0).to_pylist())
    val_list, val_rec = b_unseen_blocks({k for k in all_keys if k}, banned, b14, args.n_val, b_bans_subset())
    log(f"  B-unseen validation: {val_rec}")
    val_blocks = set(val_list)
    rows_t, groups, grp_rec = select_groups(real, val_blocks, rng, args.n_real)
    log(f"  real groups: {grp_rec['groups_train']:,} training, {grp_rec['groups_val']:,} validation")
    sim, sim_mz, sim_it, sim_rec = read_sim(banned, b14, val_blocks, args.n_sim, rng, args.processes)
    # pools over every formula
    all_fk = np.concatenate([groups.formula_key.to_numpy(np.uint64), sim.formula_key.to_numpy(np.uint64) if len(sim) else np.zeros(0, np.uint64)])
    pools_raw, pool_rec = build_pools(all_fk, banned, b14, val_blocks, rng)
    # structures: answers and decoys, one per block
    struct_smiles: dict[str, str] = {}
    for b, s in zip(groups.block, groups.smiles):
        struct_smiles.setdefault(str(b), str(s))
    for b, s in zip(sim.block if len(sim) else [], sim.smiles if len(sim) else []):
        struct_smiles.setdefault(str(b), str(s))
    for lst in pools_raw.values():
        for b, s in lst:
            struct_smiles.setdefault(b, s)
    from pipeline.isomer_rank import fingerprint
    keys_sorted = sorted(struct_smiles)
    log(f"  fingerprints of {len(keys_sorted):,} structures ({args.processes} processes)")
    fps = fingerprint.fingerprints([struct_smiles[k] for k in keys_sorted], processes=args.processes)
    ok_keys = [k for k, o in zip(keys_sorted, fps.ok.tolist()) if o]
    sid = {k: i for i, k in enumerate(ok_keys)}
    lens = np.diff(fps.offsets)[fps.ok]
    fp_off = np.r_[0, np.cumsum(lens)].astype(np.int64)
    keep_entries = np.repeat(fps.ok, np.diff(fps.offsets))
    fp_idx = fps.idx[keep_entries].astype(np.uint16)
    fp_cnt = fps.cnt[keep_entries].astype(np.uint16)
    # pools by formula: training (no validation block) and validation; decoys must have a fingerprint
    p_fk, p_tr, p_va = [], [], []
    for fk, lst in sorted(pools_raw.items()):
        cand = [b for b, _ in lst if b in sid]
        tr = [sid[b] for b in cand if b not in val_blocks][:MAX_DECOYS + 1]
        va = [sid[b] for b in cand][:MAX_DECOYS + 1]
        p_fk.append(fk)
        p_tr.append(tr)
        p_va.append(va)
    pools = pd.DataFrame({"formula_key": np.array(p_fk, dtype=np.uint64), "train_struct_ids": p_tr, "val_struct_ids": p_va})
    pool_of = {int(k): (tr, va) for k, tr, va in zip(p_fk, p_tr, p_va)}
    # groups table: real then sim; a group needs its own structure and MIN_DECOYS decoys of another block
    g_rows = []
    s_rows = []
    peaks_mz: list[np.ndarray] = []
    peaks_it: list[np.ndarray] = []
    r_mz, r_it = read_peaks(rows_t.row.to_numpy(np.int64))
    rows_t = rows_t.assign(peak_i=np.arange(len(rows_t)))
    by_g = {gk: df for gk, df in rows_t.groupby("gkey", sort=False)}
    n_drop = Counter()
    for g in groups.itertuples(index=False):
        if g.block not in sid:
            n_drop["no_fingerprint"] += 1
            continue
        tr, va = pool_of.get(int(g.formula_key), ([], []))
        pool = va if g.split == "val" else tr
        if sum(1 for s in pool if ok_keys[s] != g.block) < MIN_DECOYS:
            n_drop["too_few_decoys"] += 1
            continue
        df = by_g[g.gkey]
        gid = len(g_rows)
        start = len(s_rows)
        for r in df.itertuples(index=False):
            s_rows.append({"group_id": gid, "precursor_mz": float(r.precursor_mz), "adduct": r.adduct, "polarity": int(r.polarity),
                           "energy_bits": energy_bits(r.collision_energy_ev), "peak_off": 0, "n_peaks": 0, "source_row": int(r.row)})
            peaks_mz.append(r_mz[r.peak_i])
            peaks_it.append(r_it[r.peak_i])
        g_rows.append({"group_id": gid, "block": g.block, "struct_id": sid[g.block], "formula": g.formula, "formula_key": int(g.formula_key),
                       "source": "real", "instrument_class": g.instrument_class, "split": g.split, "spec_off": start,
                       "n_spec": len(s_rows) - start, "n_pol": int(g.n_pol), "n_add": int(g.n_add), "n_e": int(g.n_e),
                       "element_class": element_class(g.formula)})
    if len(sim):
        for blk, df in sim.groupby("block", sort=False):
            if blk not in sid:
                n_drop["sim_no_fingerprint"] += 1
                continue
            fk = int(df.formula_key.iloc[0])
            tr, _ = pool_of.get(fk, ([], []))
            if sum(1 for s in tr if ok_keys[s] != blk) < MIN_DECOYS:
                n_drop["sim_too_few_decoys"] += 1
                continue
            gid = len(g_rows)
            start = len(s_rows)
            for i in df.index.tolist():
                r = sim.loc[i]
                s_rows.append({"group_id": gid, "precursor_mz": float(r.precursor_mz), "adduct": "[M+H]+", "polarity": 0,
                               "energy_bits": energy_bits(r.energies), "peak_off": 0, "n_peaks": 0, "source_row": -1})
                peaks_mz.append(sim_mz[i])
                peaks_it.append(sim_it[i])
            g_rows.append({"group_id": gid, "block": blk, "struct_id": sid[blk], "formula": df.formula.iloc[0], "formula_key": fk,
                           "source": "sim", "instrument_class": "simulated_QTOF", "split": "train", "spec_off": start, "n_spec": 3,
                           "n_pol": 1, "n_add": 1, "n_e": 3, "element_class": element_class(df.formula.iloc[0])})
    gt = pd.DataFrame(g_rows)
    gt["formula_key"] = np.array([int(x) for x in gt.formula_key], dtype=np.uint64)
    st = pd.DataFrame(s_rows)
    lens_p = np.array([len(x) for x in peaks_mz], np.int64)
    st["peak_off"] = np.r_[0, np.cumsum(lens_p)][:-1]
    st["n_peaks"] = lens_p
    mz_all = np.concatenate(peaks_mz).astype(np.float32)
    it_all = np.concatenate(peaks_it).astype(np.float32)
    structs = pd.DataFrame({"struct_id": np.arange(len(ok_keys), dtype=np.int64), "block": ok_keys})
    audit = leakage_audit(gt, structs, pools, banned, b14, val_blocks, ban_rec, val_rec)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    with lock(PACK_DIR):
        pq.write_table(pa.Table.from_pandas(gt, preserve_index=False), PACK_DIR / "groups.parquet")
        pq.write_table(pa.Table.from_pandas(st, preserve_index=False), PACK_DIR / "spectra.parquet")
        np.save(PACK_DIR / "peaks_mz.npy", mz_all)
        np.save(PACK_DIR / "peaks_int.npy", it_all)
        pq.write_table(pa.Table.from_pandas(structs, preserve_index=False), PACK_DIR / "structures.parquet")
        np.save(PACK_DIR / "fp_off.npy", fp_off)
        np.save(PACK_DIR / "fp_idx.npy", fp_idx)
        np.save(PACK_DIR / "fp_cnt.npy", fp_cnt)
        pq.write_table(pa.Table.from_pandas(pools, preserve_index=False), PACK_DIR / "pools.parquet")
        stats = {
            "groups": {"train_real": int(((gt.split == "train") & (gt.source == "real")).sum()), "train_sim": int((gt.source == "sim").sum()),
                       "val": int((gt.split == "val").sum())},
            "spectra": int(len(st)), "peaks": int(len(mz_all)), "structures": int(len(structs)), "pools": int(len(pools)),
            "dropped": dict(n_drop), "real": real_rec, "real_groups": grp_rec, "sim": sim_rec, "pools_build": pool_rec, "b_unseen": val_rec,
            "k_hist_train_real": {str(k): int(v) for k, v in sorted(Counter(gt.loc[(gt.split == 'train') & (gt.source == 'real'), 'n_spec']).items())},
            "k_hist_val": {str(k): int(v) for k, v in sorted(Counter(gt.loc[gt.split == 'val', 'n_spec']).items())},
            "both_polarities_train_real": int(((gt.split == "train") & (gt.source == "real") & (gt.n_pol == 2)).sum()),
            "both_polarities_val": int(((gt.split == "val") & (gt.n_pol == 2)).sum()),
            "timsTOF_train_real": int(((gt.split == "train") & (gt.instrument_class == "timsTOF")).sum()),
            "cho_train": int(((gt.split == "train") & (gt.element_class == "CHO")).sum()), "cho_val": int(((gt.split == "val") & (gt.element_class == "CHO")).sum()),
        }
        manifest = {"experiment": EXP, "schema": "prepool_pack/v1", "seed": SEED, "max_spectra": MAX_SPECTRA, "max_decoys": MAX_DECOYS,
                    "min_decoys": MIN_DECOYS, "n_real": args.n_real, "n_sim": args.n_sim, "n_val_b_unseen": args.n_val, "stats": stats,
                    "inputs": {"combined": str(COMBINED), "glacier_v1": str(GLACIER_V1)}, "leakage_audit_ok": audit["ok"],
                    "seconds": round(time.time() - t_start, 1)}
        (PACK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        manifest["files"] = {n: {"bytes": (PACK_DIR / n).stat().st_size, "sha256": sha256_file(PACK_DIR / n)} for n in PACK_FILES if n != "manifest.json"}
        (PACK_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    audit["pack_files"] = manifest["files"]
    Path(args.audit_out).write_text(json.dumps(audit, indent=1) + "\n")
    if not audit["ok"]:
        raise SystemExit(f"leakage audit failed: {audit['checks']}")
    log(f"pack written to {PACK_DIR} ({manifest['seconds']} s): {stats['groups']}")
    return manifest


def leakage_audit(gt: pd.DataFrame, structs: pd.DataFrame, pools: pd.DataFrame, banned: set[str], b14: set[str], val_blocks: set[str],
                  ban_rec: dict[str, Any], val_rec: dict[str, Any]) -> dict[str, Any]:
    """Zero-leakage checks, every one a count that must be 0 (or True)."""
    from pipeline.evaluation.identity import load_protected
    prot = {str(k) for k in load_protected(FROZEN)["keys"]}
    prot14 = {k[:14] for k in prot}
    blocks_all = set(structs.block)
    train_blocks = set(gt.loc[gt.split == "train", "block"])
    val_g_blocks = set(gt.loc[gt.split == "val", "block"])
    sid_block = structs.block.to_numpy()
    train_pool_blocks = {sid_block[i] for lst in pools.train_struct_ids for i in lst}
    dev14: set[str] = set()
    for ds in DEV_DATASETS:
        ans = catalog.answers(ds)
        for c in ("metric_key", "plain_ik14"):
            dev14 |= {str(k).strip()[:14] for k in ans[c].dropna() if str(k).strip() and str(k).strip().lower() not in ("none", "nan")}
    checks = {
        "banned_blocks_in_structures": len(blocks_all & b14) + len(blocks_all & banned),
        "banned_blocks_in_groups": len(set(gt.block) & b14),
        "dev_answer_blocks_in_structures": len(blocks_all & dev14),
        "held_out_final_slice_blocks_in_structures": len(blocks_all & prot14),
        "val_blocks_in_training_groups": len(train_blocks & val_blocks),
        "val_group_blocks_outside_b_unseen": len(val_g_blocks - val_blocks),
        "val_blocks_in_training_pools": len(train_pool_blocks & val_blocks),
        "formula_keys_not_uint64": int(gt.formula_key.dtype != np.uint64) + int(pools.formula_key.dtype != np.uint64),
        "val_blocks_possibly_in_b_training": 0 if val_rec.get("inside_b_validation") else len(val_blocks),
        "casmi_files_read": 0,
    }
    ok = all(v == 0 for v in checks.values()) and bool(ban_rec.get("holdout_cover"))
    return {"experiment": EXP, "ok": ok, "checks": checks, "bans": ban_rec, "b_unseen_validation": val_rec,
            "keys": "both keys of every molecule: the full InChIKey and the 14-character block (the library's molecule_key, "
                    "inchikey and inchikey14; the index's key and its block; catalog answers' metric_key and plain_ik14)",
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-real", type=int, default=N_REAL)
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    ap.add_argument("--n-val", type=int, default=N_VAL_B_UNSEEN)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--out", type=Path, default=PACK_DIR, help="the pack directory (in this worktree's build/)")
    ap.add_argument("--audit-out", type=Path, default=RESULTS / "leakage_audit.json")
    a = ap.parse_args(argv)
    if a.processes > 4:
        raise SystemExit("at most 4 processes")
    build(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
