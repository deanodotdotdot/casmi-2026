"""The two training packs of #14a (exp-w5-timstof-ssl) and their leakage audit. CPU only, at most 4 processes.

Inputs (read-only): the unlabelled timsTOF spectra of Phase 0 (build/track3_timstof_ssl/unlabelled/, this worktree);
the shared training pack of the queue (the main checkout's build/track3_train_pack_glacier_v1/train_pack/: 99,137 real
molecules with 442,455 real spectra, 805,342 GLACIER v1 simulated molecules at three energies, 3,128,890 structures,
isomer pools of up to 24 per formula); the cleaned table's molecule keys (B's validation order); the frozen lists.

Bans, both keys of every molecule (the 14-character block and the full key where one exists):
  * the shared pack's own list (banned_keys.txt: the frozen exclusion lists, the held-out list final_slice_t1 with its
    aliases, the identity registry's CASMI / Enveda / TIMS Bench members, the dev04 cube's answers);
  * pipeline.flare.data.build_banned_key_set again (verify_banned_keys_cover_holdouts must pass; no CASMI file read);
  * every answer of the four development datasets, all folds and external_check (catalog.answers: metric_key and
    plain_ik14). This is stricter than the shared pack, which trains on 8,357 development answers outside the cube: here
    none of them is trained on (they are dropped from training, from the pools and from the replay).

Validation panel of Stage B (and of the Stage A replay): real molecules of the shared pack that ranker B never trained on.
B's run ordered the cleaned table's molecule keys after its bans by a blake2b hash and kept the first 3,000 as its
validation molecules. The first N_VAL_KEYS keys of the same order after this pack's bans (a superset of B's) lie inside
B's 3,000 as long as the bound below holds (`b_unseen`: an upper bound on the last key's place in B's order, from a
rebuilt subset of B's bans; the method of exp-w5-prepool-multispec). Panel molecules = those keys that are real molecules
of the shared pack. Their blocks are kept out of every training item, every training pool and the Stage A replay; the
shared pack's own validation molecules (849) are kept out of training too.

Pack A (Stage A, build/track3_timstof_ssl/pack_a/): the kept unlabelled spectra (positive mode, 20 eV, adduct unknown),
split by run (VAL_RUNS runs held out, chosen by a hash of the run name); the replay: every real spectrum of the training
molecules (all instruments, both polarities), REPLAY_VAL of them held out at random for validation.

Pack B (Stage B, build/track3_timstof_ssl/pack_b/): items = every real spectrum of the training molecules plus one
simulated spectrum per simulated molecule (its energy drawn with a fixed seed among 20, 35 and 60 eV); each item's
isomer pool (the shared pack's train_struct_ids of its formula, without banned, panel or held-out-validation blocks and
without the answer's own block); the panel (its real spectra and candidates: the answer and the pack's val_struct_ids of
its formula, without the answer's block); the Morgan count fingerprints of every structure used (the ranker's,
fingerprint.py), sparse, so that ranker B's frozen structure tower runs once on the GPU at the session's start.

    nice -n 10 .venv/bin/python -I pipeline/results/track3_timstof_ssl/prepare_packs.py --processes 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from pipeline.evaluation import catalog  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.isomer_rank.featurise import UNKNOWN_ID, adduct_id  # noqa: E402
from pipeline.paths import INPUTS, OUT, lock  # noqa: E402

EXP = "track3_timstof_ssl"
HERE = Path(__file__).resolve().parent
SHARED = INPUTS / "track3_train_pack_glacier_v1" / "train_pack"
SHARED_SHA256 = {  # INSTALLED.json of the shared pack
    "banned_keys.txt": "e820904b77971eca44c7ffbc080cdc1dd50c8946bd74b61a3b6f0b6c1b8b3a6a",
    "isomer_pools.parquet": "9f41c3d35ddcf5fd3694d3d415ea86de365f545cc028018e91a7bf0fc7daf00c",
    "molecules.parquet": "f02de6b0db022c473cebb4586e190e338b593c7287f5c9ca77c8d2976a997118",
    "peaks_int.npy": "443c3115355a474c62549dbf05c1c1283269c6ebc33edc0569427bef0898c1b4",
    "peaks_mz.npy": "69d3c016db1969e023306f829428c9719573dc5115d32aed13269ee60927ca2d",
    "spectra_meta.parquet": "655548356fb812657da8ebe44b2282fdc2be4202de8114b7f393839e08a4bafc",
    "structures.parquet": "09d735e22d38135df132d69cdfac995faf6ff6f8acbd1d9d4edc6a416fa7d64f",
    "val_panel.parquet": "2ac11780176117cad681ec1315e6447782188624b850c08e4ea67d454cbc99cf",
}
UNLABELLED = OUT / EXP / "unlabelled"
FROZEN = INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED = INPUTS / "clean" / "combined.parquet"
PACK_A = OUT / EXP / "pack_a"
PACK_B = OUT / EXP / "pack_b"
SEED = 20261203
N_VAL_KEYS = 2800
B_VAL_SIZE = 3000
VAL_RUNS = 2  # runs held out whole for Stage A's validation (retention-order pairs need whole runs)
REPLAY_VAL = 2000
POOL_MAX = 24
ENERGY_BIT = {20.0: 1 << 4, 35.0: 1 << 7, 60.0: 1 << 12}  # featurise.energy_multihot bins of 5 eV
# Ranker B was trained with the enveda-180 library (timsTOF, the Enamine screening set) capped at 30% of each epoch's
# molecules (pipeline/results/ranker_v2/ranker/train.py, synthetic_cap 0.3). The shared pack has none of it, so Stage B
# adds one spectrum per enveda-180 molecule, as many as make 30% of the real items, to keep B's own mix of instruments
# (the shared pack's real spectra hold no timsTOF spectrum once the development answers are banned).
E180_SHARE = 0.30
E180_LIB = "enveda-180"
N_PEAKS_KEPT = 100
DEV_DATASETS = DC.DEV_DATASETS
FILES_A = ("unl_meta.parquet", "unl_mz.npy", "unl_int.npy", "rep_meta.parquet", "rep_mz.npy", "rep_int.npy")
FILES_B = ("items.parquet", "peaks_mz.npy", "peaks_int.npy", "pools.npy", "val_spectra.parquet", "val_mz.npy", "val_int.npy",
           "val_cands.npy", "fp_off.npy", "fp_idx.npy", "fp_cnt.npy")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def key_hash(key: str) -> int:
    """ranker_v2/ranker/data.py key_hash: the order of B's molecule split."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def val_runs(runs: list[str], n_val: int) -> set[str]:
    """The n_val runs whose SHA-256 of the name is smallest: held out for Stage A's validation."""
    return set(sorted(runs, key=lambda r: hashlib.sha256(r.encode()).hexdigest())[:n_val])


# --------------------------------------------------------------------------------------------------------- bans


def build_bans() -> tuple[set[str], set[str], dict[str, Any]]:
    from pipeline.flare.data import build_banned_key_set, verify_banned_keys_cover_holdouts
    dev_keys: set[str] = set()
    per_ds = {}
    for ds in DEV_DATASETS:
        DC.assert_no_casmi([ds])
        ans = catalog.answers(ds)
        ks: set[str] = set()
        for c in ("metric_key", "plain_ik14"):
            ks |= {str(k).strip() for k in ans[c].dropna() if str(k).strip() and str(k).strip().lower() not in ("none", "nan")}
        per_ds[ds] = len(ks)
        dev_keys |= ks
    banned, counts = build_banned_key_set(FROZEN, dev_unseen_answer_keys=dev_keys, require_identity_registry=True)
    cover = verify_banned_keys_cover_holdouts(banned, frozen_dir=FROZEN)
    shared = {ln.strip() for ln in (SHARED / "banned_keys.txt").read_text().splitlines() if ln.strip()}
    b14 = {k[:14] for k in banned if len(k) >= 14} | {k[:14] for k in shared}
    rec = {**{k: int(v) for k, v in counts.items()}, "dev_answer_keys_all_folds_both_keys": len(dev_keys), "dev_answer_keys_per_dataset": per_ds,
           "shared_pack_banned_blocks": len(shared), "banned_blocks14_total": len(b14), "holdout_cover": cover, "casmi_files_read": 0}
    return set(banned) | shared, b14, rec


def b_bans_subset() -> set[str]:
    """A subset of ranker B's exclusion list (exp-w5-prepool-multispec's method): the frozen lists, the identity registry
    and the development answers the archived ranker never saw. No CASMI file."""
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


def b_unseen_keys(all_keys: set[str], banned: set[str], b14: set[str], n: int, b_subset: set[str]) -> tuple[list[str], dict[str, Any]]:
    kept = sorted((k for k in all_keys if k not in banned and k[:14] not in b14), key=key_hash)
    take = kept[:n]
    sub14 = {k[:14] for k in b_subset}
    h = key_hash(take[-1])
    bound = sum(1 for k in all_keys if key_hash(k) < h and k not in b_subset and k[:14] not in sub14)
    rec = {"library_keys": len(all_keys), "kept_after_bans": len(kept), "taken": len(take), "b_val_size": B_VAL_SIZE,
           "last_key_b_position_upper_bound": int(bound), "inside_b_validation": bool(bound < B_VAL_SIZE), "b_bans_subset_size": len(b_subset),
           "assumption": "the cleaned table B read held no library key that the current table lacks"}
    return take, rec


# --------------------------------------------------------------------------------------------------------- helpers


def gather_peaks(meta: pd.DataFrame, mz_all: np.ndarray, it_all: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The peaks of `meta`'s rows (off, n_peaks into the shared arrays), concatenated; returns (mz, it, new offsets)."""
    off = meta["off"].to_numpy(np.int64)
    n = meta["n_peaks"].to_numpy(np.int64)
    idx = np.repeat(off, n) + (np.arange(int(n.sum())) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n))
    return np.asarray(mz_all[idx], np.float32), np.asarray(it_all[idx], np.float16), np.r_[0, np.cumsum(n)].astype(np.int64)


def write_table(df: pd.DataFrame, path: Path) -> None:
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)


def el_class(formula: str) -> str:
    """The shared pack's element classes: CHO, CHNO or other."""
    import re
    els = set(re.findall(r"[A-Z][a-z]?", str(formula)))
    if els == {"C", "H", "O"}:
        return "CHO"
    if els == {"C", "H", "N", "O"}:
        return "CHNO"
    return "other"


def energy_bits(energies) -> int:
    from pipeline.isomer_rank.featurise import energy_multihot
    vals = [float(e) for e in (energies if energies is not None else []) if e is not None and np.isfinite(float(e))]
    m = energy_multihot(vals if vals else None)
    return int(sum(1 << i for i in np.flatnonzero(m)))


def enveda180_items(exclude14: set[str], n_target: int, struct_of_block: dict[str, int], first_new_id: int,
                    fk_of_formula: dict[str, int], rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    """One random spectrum of each of up to n_target enveda-180 molecules of the cleaned table (not banned, not held out,
    not charged), its 100 most intense peaks. A molecule whose block is a structure of the shared pack keeps that
    structure's id (so that the trainer's equal-structure mask sees it); the others get new ids from first_new_id.
    Returns (items, new structures, mz, intensity, record)."""
    import pyarrow.compute as pc
    cols = ["ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode", "adduct", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "label_flags"]
    t = pq.read_table(COMBINED, columns=cols)
    t = t.filter(pc.equal(t.column("ingest_lib"), E180_LIB))
    meta = t.select(["normalized_smiles", "inchikey14", "molecular_formula", "ionization_mode", "adduct", "precursor_mz", "label_flags"]).to_pandas()
    meta["row"] = np.arange(len(meta))
    n_rows, n_mols = len(meta), int(meta.inchikey14.nunique())
    charged = meta.label_flags.fillna("").astype(str).str.contains("charged_structure", regex=False)
    npk = pc.list_value_length(t.column("ms2_mzs")).to_numpy(zero_copy_only=False)
    ok = ~meta.inchikey14.astype(str).isin(exclude14) & ~charged & (npk > 0) & meta.precursor_mz.notna()
    cand = meta[ok]
    blocks = np.array(sorted(cand.inchikey14.astype(str).unique()))
    take = set(rng.permutation(blocks)[:n_target].tolist())
    cand = cand[cand.inchikey14.isin(take)]
    pick = cand.assign(r=rng.random(len(cand))).sort_values(["inchikey14", "r"]).groupby("inchikey14", sort=False).head(1).sort_values("row")
    rows = pick.row.to_numpy()
    mzs = t.column("ms2_mzs").take(pa.array(rows)).to_pylist()
    its = t.column("ms2_normalized_intensities").take(pa.array(rows)).to_pylist()
    ces = t.column("collision_energy_ev").take(pa.array(rows)).to_pylist()
    out_mz, out_it, n_out = [], [], []
    for mz, it in zip(mzs, its):
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        if len(mz) > N_PEAKS_KEPT:
            keep = np.sort(np.argsort(it, kind="stable")[-N_PEAKS_KEPT:])
            mz, it = mz[keep], it[keep]
        out_mz.append(mz.astype(np.float32))
        out_it.append(it.astype(np.float16))
        n_out.append(len(mz))
    n_out = np.asarray(n_out, np.int64)
    new_blocks = [b for b in pick.inchikey14.astype(str) if b not in struct_of_block]
    new_ids = {b: first_new_id + i for i, b in enumerate(dict.fromkeys(new_blocks))}
    sid = np.array([struct_of_block.get(b, new_ids.get(b, -1)) for b in pick.inchikey14.astype(str)], np.int64)
    fk = np.array([fk_of_formula.get(str(f), 0) for f in pick.molecular_formula], np.uint64)
    items = pd.DataFrame({"struct_id": sid, "formula_key": fk, "precursor_mz": pick.precursor_mz.to_numpy(np.float64),
                          "adduct": pick.adduct.astype(str).to_numpy(), "energy_bits": [energy_bits(c) for c in ces],
                          "is_real_timstof": True, "is_negative": pick.ionization_mode.astype(str).str.lower().eq("negative").to_numpy(),
                          "el_class": [el_class(f) for f in pick.molecular_formula], "block": pick.inchikey14.astype(str).to_numpy(),
                          "off": np.r_[0, np.cumsum(n_out)[:-1]].astype(np.int64), "n_peaks": n_out, "src": "e180"})
    first = pick.drop_duplicates("inchikey14").set_index("inchikey14")
    new_structs = pd.DataFrame({"struct_id": list(new_ids.values()), "molecule_key": list(new_ids.keys()),
                                "smiles": [str(first.loc[b, "normalized_smiles"]) for b in new_ids],
                                "formula_key": [np.uint64(fk_of_formula.get(str(first.loc[b, "molecular_formula"]), 0)) for b in new_ids]})
    rec = {"library": E180_LIB, "rows": n_rows, "molecules": n_mols, "rows_excluded_banned_or_held_out": int((meta.inchikey14.astype(str).isin(exclude14)).sum()),
           "rows_excluded_charged": int(charged.sum()), "molecules_available": int(len(blocks)), "n_target": int(n_target),
           "items": int(len(items)), "items_negative": int(items.is_negative.sum()), "items_with_formula_pool_key": int((fk > 0).sum()),
           "structures_shared_with_the_pack": int(len(items) - len(new_blocks)), "structures_new": int(len(new_ids))}
    return items, new_structs, (np.concatenate(out_mz) if out_mz else np.zeros(0, np.float32)), (np.concatenate(out_it) if out_it else np.zeros(0, np.float16)), rec


# --------------------------------------------------------------------------------------------------------- build


def build(args) -> dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    if not args.skip_shared_check:
        for n, sha in SHARED_SHA256.items():
            if sha256_file(SHARED / n) != sha:
                raise RuntimeError(f"{SHARED / n} does not match the shared pack's INSTALLED.json")
        log("shared pack: SHA-256 of every file matches INSTALLED.json")
    banned, b14, ban_rec = build_bans()
    log(f"bans: {ban_rec['banned_blocks14_total']:,} blocks; holdout cover {ban_rec['holdout_cover']}")
    mols = pq.read_table(SHARED / "molecules.parquet", columns=["mol_id", "molecule_key", "inchikey14", "formula", "formula_key", "el_class", "split",
                                                                "is_simulated", "struct_id", "has_real_timstof"]).to_pandas()
    spec = pq.read_table(SHARED / "spectra_meta.parquet").to_pandas()
    structs = pq.read_table(SHARED / "structures.parquet", columns=["struct_id", "molecule_key", "smiles", "formula_key"]).to_pandas()
    pools = pq.read_table(SHARED / "isomer_pools.parquet").to_pandas()
    shared_val = pq.read_table(SHARED / "val_panel.parquet", columns=["mol_id", "molecule_key"]).to_pandas()
    if not (structs.struct_id.to_numpy() == np.arange(len(structs))).all():
        raise RuntimeError("structures.parquet is not indexed by struct_id")
    s_block = structs.molecule_key.astype(str).to_numpy()
    mols["block"] = mols.molecule_key.astype(str).str[:14]
    mol_banned = mols.block.isin(b14) | mols.molecule_key.isin(banned) | mols.inchikey14.astype(str).isin(b14)
    # the panel: B-unseen keys of the cleaned table that are real molecules of the shared pack
    lib_keys = {k for k in pq.read_table(COMBINED, columns=["molecule_key"]).column(0).to_pylist() if k}
    val_keys, val_rec = b_unseen_keys(lib_keys, banned, b14, args.n_val_keys, b_bans_subset())
    log(f"B-unseen keys: {val_rec}")
    if not val_rec["inside_b_validation"]:
        raise RuntimeError(f"the B-unseen bound fails: {val_rec}")
    val_blocks = {k[:14] for k in val_keys}
    real = mols[~mols.is_simulated & ~mol_banned]
    panel = real[real.block.isin(val_blocks) & real.split.eq("train")]
    held_blocks = val_blocks | set(shared_val.molecule_key.astype(str).str[:14])
    train_m = mols[~mol_banned & ~mols.block.isin(held_blocks) & mols.split.eq("train")]
    log(f"molecules: {len(mols):,}; banned {int(mol_banned.sum()):,}; panel {len(panel):,}; training {len(train_m):,} "
        f"({int((~train_m.is_simulated).sum()):,} real, {int(train_m.is_simulated.sum()):,} simulated)")
    # spectra
    spec = spec.merge(mols[["mol_id", "block", "struct_id", "formula_key", "el_class"]], on="mol_id", how="left")
    tr_ids = set(train_m.mol_id.tolist())
    real_sp = spec[~spec.is_simulated & spec.mol_id.isin(tr_ids)].reset_index(drop=True)
    sim_sp = spec[spec.is_simulated & spec.mol_id.isin(tr_ids)]
    pick = sim_sp.assign(r=rng.random(len(sim_sp))).sort_values(["mol_id", "r"]).groupby("mol_id", sort=False).head(1).drop(columns="r")
    pick = pick.sort_values("spec_id").reset_index(drop=True)
    pan_sp = spec[~spec.is_simulated & spec.mol_id.isin(set(panel.mol_id))].reset_index(drop=True)
    log(f"spectra: real training {len(real_sp):,}; simulated (one energy each) {len(pick):,}; panel {len(pan_sp):,}")
    # enveda-180 (timsTOF), as ranker B's own training mixed it in: 30% of the real items
    n_e180 = int(round(E180_SHARE / (1.0 - E180_SHARE) * len(real_sp)))
    fk_of_formula = dict(zip(mols.formula.astype(str), mols.formula_key.astype(np.uint64)))
    struct_of_block = dict(zip(s_block.tolist(), structs.struct_id.astype(np.int64).tolist()))
    e180, e_structs, e_mz, e_it, e180_rec = enveda180_items(b14 | held_blocks, n_e180, struct_of_block, len(structs), fk_of_formula, rng)
    log(f"enveda-180: {e180_rec}")
    structs = pd.concat([structs, e_structs], ignore_index=True)
    s_block = structs.molecule_key.astype(str).to_numpy()
    if not (structs.struct_id.to_numpy() == np.arange(len(structs))).all():
        raise RuntimeError("the structures are not indexed by struct_id after adding enveda-180")
    # pools: training pools without banned, held-out or answer blocks; panel candidates from val_struct_ids
    bad_struct = pd.Series(s_block).isin(b14 | held_blocks).to_numpy()
    pool_of = dict(zip(pools.formula_key.astype(np.uint64).tolist(), zip(pools.train_struct_ids, pools.val_struct_ids)))
    items = pd.concat([real_sp.assign(is_sim=False, src="shared"), pick.assign(is_sim=True, src="shared"), e180.assign(is_sim=False)], ignore_index=True)
    fk_items = items.formula_key.astype(np.uint64).to_numpy()
    uniq_fk, inv = np.unique(fk_items, return_inverse=True)
    pool_rows = np.full((len(uniq_fk), POOL_MAX), -1, np.int64)
    n_removed = 0
    for i, fk in enumerate(uniq_fk.tolist()):
        tr = np.asarray(pool_of.get(int(fk), ([], []))[0], np.int64)
        ok = tr[~bad_struct[tr]].tolist() if len(tr) else []
        n_removed += len(tr) - len(ok)
        pool_rows[i, :min(POOL_MAX, len(ok))] = ok[:POOL_MAX]
    items["pool_row"] = inv.astype(np.int64)
    # panel candidates
    pan_m = panel.reset_index(drop=True)
    cands = np.full((len(pan_m), POOL_MAX + 1), -1, np.int64)
    for i, (sid, fk, blk) in enumerate(zip(pan_m.struct_id, pan_m.formula_key.astype(np.uint64), pan_m.block)):
        va = [int(s) for s in pool_of.get(int(fk), ([], []))[1] if s_block[int(s)] != blk and s_block[int(s)] not in b14]
        cands[i, 0] = int(sid)
        cands[i, 1:1 + min(POOL_MAX, len(va))] = va[:POOL_MAX]
    pan_m["val_index"] = np.arange(len(pan_m))
    pan_sp = pan_sp.merge(pan_m[["mol_id", "val_index"]], on="mol_id", how="left")
    # structures used, renumbered
    used = np.unique(np.r_[items.struct_id.to_numpy(np.int64), pool_rows[pool_rows >= 0], cands[cands >= 0]])
    new_id = np.full(len(structs), -1, np.int64)
    new_id[used] = np.arange(len(used))
    items["struct"] = new_id[items.struct_id.to_numpy(np.int64)]
    pool_new = np.where(pool_rows >= 0, new_id[np.clip(pool_rows, 0, None)], -1).astype(np.int32)
    cand_new = np.where(cands >= 0, new_id[np.clip(cands, 0, None)], -1).astype(np.int32)
    # pools without the item's own block (the answer can sit in its own formula's pool)
    log(f"structures used: {len(used):,}; pool entries removed by bans or held-out blocks: {n_removed:,}")
    from pipeline.isomer_rank import fingerprint
    t_fp = time.time()
    fps = fingerprint.fingerprints(structs.smiles.to_numpy()[used].tolist(), processes=args.processes)
    log(f"fingerprints of {len(used):,} structures in {time.time() - t_fp:.0f} s; {int((~fps.ok).sum()):,} not parsed")
    fp_ok = np.asarray(fps.ok, bool)
    # an item whose answer has no fingerprint is dropped; a decoy without one is dropped from its pool
    items = items[fp_ok[items.struct.to_numpy()]].reset_index(drop=True)
    pool_new = np.where((pool_new >= 0) & fp_ok[np.clip(pool_new, 0, None)], pool_new, -1).astype(np.int32)
    cand_ok = (cand_new >= 0) & fp_ok[np.clip(cand_new, 0, None)]
    cand_new = np.where(cand_ok, cand_new, -1).astype(np.int32)
    keep_pan = cand_new[:, 0] >= 0
    fp_off = np.asarray(fps.offsets, np.int64)  # rows without a fingerprint have no entries
    cnt_max = int(fps.cnt.max()) if len(fps.cnt) else 0
    fp_idx = np.asarray(fps.idx, np.uint16)
    fp_cnt = np.asarray(fps.cnt, np.uint8 if cnt_max <= 255 else np.uint16)
    # peaks
    mz_all = np.load(SHARED / "peaks_mz.npy", mmap_mode="r")
    it_all = np.load(SHARED / "peaks_int.npy", mmap_mode="r")
    src = items.src.astype(str).to_numpy()
    if (src == "e180").any() and not (np.flatnonzero(src == "e180").min() > np.flatnonzero(src == "shared").max()):
        raise RuntimeError("the enveda-180 items must follow the shared pack's items")
    s_mz, s_it, s_off = gather_peaks(items[src == "shared"], mz_all, it_all)
    x_mz, x_it, x_off = gather_peaks(items[src == "e180"], e_mz, e_it)
    b_mz, b_it = np.concatenate([s_mz, x_mz]), np.concatenate([s_it, x_it])
    b_off = np.r_[s_off, s_off[-1] + x_off[1:]].astype(np.int64)
    v_mz, v_it, v_off = gather_peaks(pan_sp, mz_all, it_all)
    items_out = pd.DataFrame({
        "item": np.arange(len(items), dtype=np.int64), "struct": items.struct.to_numpy(np.int32), "pool_row": items.pool_row.to_numpy(np.int32),
        "precursor_mz": items.precursor_mz.to_numpy(np.float64), "adduct_id": [adduct_id(a) for a in items.adduct],
        "energy_bits": items.energy_bits.to_numpy(np.int64), "is_sim": items.is_sim.to_numpy(bool),
        "is_real_timstof": items.is_real_timstof.to_numpy(bool), "is_negative": items.is_negative.to_numpy(bool),
        "el_class": items.el_class.astype(str).to_numpy(), "block": items.block.astype(str).to_numpy(),
        "is_e180": src == "e180", "off": b_off[:-1], "n_peaks": np.diff(b_off)})
    val_out = pd.DataFrame({
        "val_index": pan_sp.val_index.to_numpy(np.int32), "precursor_mz": pan_sp.precursor_mz.to_numpy(np.float64),
        "adduct": pan_sp.adduct.astype(str).to_numpy(), "adduct_id": [adduct_id(a) for a in pan_sp.adduct],
        "energy_bits": pan_sp.energy_bits.to_numpy(np.int64), "is_real_timstof": pan_sp.is_real_timstof.to_numpy(bool),
        "is_negative": pan_sp.is_negative.to_numpy(bool), "el_class": pan_sp.el_class.astype(str).to_numpy(),
        "block": pan_sp.block.astype(str).to_numpy(), "off": v_off[:-1], "n_peaks": np.diff(v_off)})
    val_out = val_out[keep_pan[val_out.val_index.to_numpy()]].reset_index(drop=True)
    # ---- pack A
    unl = pq.read_table(UNLABELLED / "spectra.parquet").to_pandas()
    if "excluded_overlap" not in unl.columns:
        raise RuntimeError("spectra.parquet has no excluded_overlap column: run phase0_extract.py again")
    n_excl = int((unl.kept & unl.excluded_overlap).sum())
    unl = unl[unl.kept & ~unl.excluded_overlap].reset_index(drop=True)
    vr = val_runs(sorted(unl.run.unique().tolist()), VAL_RUNS)
    u_mz = np.concatenate([np.asarray(x, np.float32) for x in unl.mz]) if len(unl) else np.zeros(0, np.float32)
    u_it = np.concatenate([np.asarray(x, np.float16) for x in unl.intensity]) if len(unl) else np.zeros(0, np.float16)
    u_off = np.r_[0, np.cumsum(unl.mz.map(len).to_numpy())].astype(np.int64)
    run_codes = {r: i for i, r in enumerate(sorted(unl.run.unique()))}
    unl_out = pd.DataFrame({"run_id": unl.run.map(run_codes).to_numpy(np.int32), "run": unl.run.astype(str).to_numpy(),
                            "rt_s": unl.rt_s.to_numpy(np.float64), "precursor_mz": unl.precursor_mz.to_numpy(np.float64),
                            "adduct_id": np.full(len(unl), UNKNOWN_ID["adduct"], np.int32),
                            "energy_bits": [sum(1 << min(int(e // 5), 29) for e in [ce]) for ce in unl.collision_energy_ev],
                            "split": np.where(unl.run.isin(vr), "val", "train"), "off": u_off[:-1], "n_peaks": np.diff(u_off)})
    rep = items_out[~items_out.is_sim].reset_index(drop=True)
    rv = np.zeros(len(rep), bool)
    rv[rng.choice(len(rep), size=min(REPLAY_VAL, len(rep)), replace=False)] = True
    r_idx = np.repeat(rep.off.to_numpy(), rep.n_peaks.to_numpy()) + (np.arange(int(rep.n_peaks.sum())) - np.repeat(np.r_[0, np.cumsum(rep.n_peaks.to_numpy())[:-1]], rep.n_peaks.to_numpy()))
    r_mz, r_it = b_mz[r_idx], b_it[r_idx]
    r_off = np.r_[0, np.cumsum(rep.n_peaks.to_numpy())].astype(np.int64)
    rep_out = pd.DataFrame({"precursor_mz": rep.precursor_mz.to_numpy(), "adduct_id": rep.adduct_id.to_numpy(np.int32),
                            "energy_bits": rep.energy_bits.to_numpy(np.int64), "block": rep.block.to_numpy(),
                            "split": np.where(rv, "val", "train"), "off": r_off[:-1], "n_peaks": np.diff(r_off)})
    audit = leakage_audit(items_out, val_out, rep_out, pool_new, cand_new, structs, used, banned, b14, held_blocks, val_blocks, ban_rec, val_rec)
    audit["checks"]["overlap_matched_unlabelled_spectra_in_pack_a"] = int(unl.excluded_overlap.sum())
    audit["info"]["unlabelled_spectra_excluded_by_the_overlap_audit"] = n_excl
    audit["ok"] = bool(audit["ok"] and audit["checks"]["overlap_matched_unlabelled_spectra_in_pack_a"] == 0)
    for d, files, arrays in ((Path(args.pack_a), FILES_A, {"unl_mz.npy": u_mz, "unl_int.npy": u_it, "rep_mz.npy": r_mz, "rep_int.npy": r_it}),
                             (Path(args.pack_b), FILES_B, {"peaks_mz.npy": b_mz, "peaks_int.npy": b_it, "pools.npy": pool_new, "val_mz.npy": v_mz,
                                                          "val_int.npy": v_it, "val_cands.npy": cand_new, "fp_off.npy": fp_off, "fp_idx.npy": fp_idx,
                                                          "fp_cnt.npy": fp_cnt})):
        d.mkdir(parents=True, exist_ok=True)
        with lock(d):
            for n, arr in arrays.items():
                np.save(d / n, arr)
            if d == Path(args.pack_a):
                write_table(unl_out, d / "unl_meta.parquet")
                write_table(rep_out, d / "rep_meta.parquet")
            else:
                write_table(items_out, d / "items.parquet")
                write_table(val_out, d / "val_spectra.parquet")
            man = {"experiment": EXP, "schema": "timstof_ssl_pack/v1", "pack": d.name, "seed": SEED,
                   "files": {n: {"bytes": (d / n).stat().st_size, "sha256": sha256_file(d / n)} for n in files}}
            if d == Path(args.pack_a):
                man["stats"] = {"unlabelled_train": int((unl_out.split == "train").sum()), "unlabelled_val": int((unl_out.split == "val").sum()),
                                "unlabelled_excluded_overlap": n_excl,
                                "unlabelled_runs": len(run_codes), "val_runs": sorted(vr), "replay_train": int((rep_out.split == "train").sum()),
                                "replay_val": int((rep_out.split == "val").sum()), "replay_e180": int(rep.is_e180.sum()),
                                "unlabelled_manifest_sha256": sha256_file(UNLABELLED / "manifest.json")}
            else:
                man["stats"] = {"items": int(len(items_out)), "items_real": int((~items_out.is_sim).sum()), "items_sim": int(items_out.is_sim.sum()),
                                "items_real_timstof": int(items_out.is_real_timstof.sum()), "items_e180": int(items_out.is_e180.sum()),
                                "items_e180_with_pool": int(((pool_new[items_out.pool_row.to_numpy()] >= 0).sum(1) > 0)[items_out.is_e180.to_numpy()].sum()),
                                "enveda180": e180_rec, "items_negative": int(items_out.is_negative.sum()),
                                "items_cho": int((items_out.el_class == "CHO").sum()), "structures": int(len(used)),
                                "structures_without_fingerprint": int((~fp_ok).sum()), "pools": int(len(pool_new)),
                                "pool_size_mean": round(float((pool_new >= 0).sum(1).mean()), 2) if len(pool_new) else 0.0,
                                "items_with_empty_pool": int(((pool_new[items_out.pool_row.to_numpy()] >= 0).sum(1) == 0).sum()),
                                "panel_molecules": int(keep_pan.sum()), "panel_spectra": int(len(val_out)),
                                "panel_candidates_mean": round(float((cand_new[keep_pan] >= 0).sum(1).mean()), 2) if keep_pan.any() else 0.0,
                                "panel_real_timstof_molecules": int(val_out.loc[val_out.is_real_timstof, "val_index"].nunique()),
                                "panel_cho_molecules": int(val_out.loc[val_out.el_class == "CHO", "val_index"].nunique()),
                                "fp_count_dtype": str(fp_cnt.dtype)}
            (d / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
            log(f"{d.name}: {man['stats']}")
    audit["pack_manifests"] = {Path(args.pack_a).name: sha256_file(Path(args.pack_a) / "manifest.json"),
                               Path(args.pack_b).name: sha256_file(Path(args.pack_b) / "manifest.json")}
    audit["seconds"] = round(time.time() - t0, 1)
    Path(args.audit_out).write_text(json.dumps(audit, indent=1, default=str) + "\n")
    if not audit["ok"]:
        raise SystemExit(f"leakage audit failed: {audit['checks']}")
    log(f"packs written ({audit['seconds']} s); audit ok")
    return audit


def leakage_audit(items: pd.DataFrame, val: pd.DataFrame, rep: pd.DataFrame, pools: np.ndarray, cands: np.ndarray, structs: pd.DataFrame,
                  used: np.ndarray, banned: set[str], b14: set[str], held_blocks: set[str], val_blocks: set[str], ban_rec: dict, val_rec: dict) -> dict:
    """Every check a count that must be 0 (or True)."""
    from pipeline.evaluation.identity import load_protected
    prot = {str(k) for k in load_protected(FROZEN)["keys"]}
    prot14 = {k[:14] for k in prot}
    used_blocks = structs.molecule_key.astype(str).to_numpy()[used]
    train_struct_blocks = set(used_blocks[np.unique(np.r_[items.struct.to_numpy(), pools[pools >= 0]])])
    dev14: set[str] = set()
    for ds in DEV_DATASETS:
        ans = catalog.answers(ds)
        for c in ("metric_key", "plain_ik14"):
            dev14 |= {str(k).strip()[:14] for k in ans[c].dropna() if str(k).strip() and str(k).strip().lower() not in ("none", "nan")}
    item_blocks = set(items.block)
    checks = {
        "banned_blocks_in_training_items": len(item_blocks & b14),
        "banned_blocks_in_training_structures": len(train_struct_blocks & b14),
        "banned_blocks_in_panel_candidates": len(set(used_blocks[cands[cands >= 0]]) & b14),
        "dev_answer_blocks_in_training_structures_all_folds": len(train_struct_blocks & dev14),
        "dev_answer_blocks_in_panel_candidates": len(set(used_blocks[cands[cands >= 0]]) & dev14),
        "held_out_final_slice_blocks_in_any_structure": len(set(used_blocks) & prot14),
        "panel_blocks_in_training_items": len(item_blocks & set(val.block)),
        "panel_blocks_in_training_pools": len(set(used_blocks[pools[pools >= 0]]) & set(val.block)),
        "held_out_blocks_in_training_items": len(item_blocks & held_blocks),
        "panel_blocks_in_replay_train": len(set(rep.loc[rep.split == "train", "block"]) & set(val.block)),
        "panel_blocks_outside_b_unseen_keys": len(set(val.block) - val_blocks),
        "casmi_files_read": 0,
    }
    pr = pools[items.pool_row.to_numpy()]
    info = {"items_whose_answer_sits_in_its_formula_pool": int((pr == items.struct.to_numpy()[:, None]).any(1).sum()),
            "note": "the trainer masks a pool entry equal to the item's own structure (same block), so the answer is never its own decoy"}
    ok = all(int(v) == 0 for v in checks.values()) and bool(ban_rec.get("holdout_cover")) and bool(val_rec.get("inside_b_validation"))
    return {"experiment": EXP, "ok": ok, "checks": checks, "info": info, "bans": ban_rec, "b_unseen_validation": val_rec,
            "unlabelled_sets": "MSV000090327 (Piper plants, timsTOF fleX, CC0); no evaluation dataset or competition file is built from it; "
                               "every kept spectrum that matches a spectrum of an evaluation dataset or a competition file (phase0_extract.json, "
                               "overlap) is left out of pack A",
            "keys": "both keys of every molecule: the full InChIKey and the 14-character block",
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--n-val-keys", type=int, default=N_VAL_KEYS)
    ap.add_argument("--pack-a", type=Path, default=PACK_A)
    ap.add_argument("--pack-b", type=Path, default=PACK_B)
    ap.add_argument("--audit-out", type=Path, default=HERE / "leakage_audit.json")
    ap.add_argument("--skip-shared-check", action="store_true", help="skip the SHA-256 check of the shared pack (tests only)")
    a = ap.parse_args(argv)
    if a.processes > 4:
        raise SystemExit("at most 4 processes")
    build(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
