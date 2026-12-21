"""The training pack of exp-w5-conformer-bde (Deep Research idea #28), with its leakage audit. CPU only.

Source: the shared, reviewed pack of experiment #18, installed read-only in the main checkout
(build/track3_train_pack_glacier_v1/train_pack/, INSTALLED.json beside it: every file's SHA-256 is checked first). It
holds GLACIER v1 simulations ([M+H]+, QTOF label, 20/35/60 eV) of 795k structures of the 814k simulated set and the
real trainable molecules, same-formula isomer pools from the isomer index (annotated first, then PubChem), and its ban
list (banned_keys.txt). Nothing else is read except the cleaned table's molecule keys (for ranker B's split) and the
evaluation catalog's answer keys (for the same split's bans; no CASMI file).

Writes this worktree's build/track3_conformer_bde/train_pack/ and pipeline/results/track3_conformer_bde/leakage_audit.json.

The pack (all of it fits the GPU run's upload):
  * VALIDATION: the pack's real molecules that ranker B never trained on: the first N_VAL_B_UNSEEN keys of B's split
    order after the bans (B kept the first 3,000 as its validation molecules; the bound is checked as in
    exp-w5-prepool-multispec's prepare_pack.py, whose functions `key_hash`, `b_bans_subset`, `b_split_position_bound`
    and `b_unseen_blocks` are copied below). One group per validation molecule: its own structure and up to
    VAL_MAX_DECOYS same-formula decoys (the pool first, then the formula's other pack molecules). Validation chooses
    the checkpoint; it never trains.
  * TRAINING: items are pack molecules (real and simulated) outside the validation keys; a GROUP is one formula: its
    pool (the shared pack's `val_struct_ids`, all members) and the structures of its chosen items, less every
    validation key. At most MAX_ITEMS_PER_FORMULA items a formula (real first, then at random). Formulas are taken in
    order of item value per structure (ITEM_WEIGHTS: real CHO first) until STRUCT_BUDGET structures: the 3D features
    cost about 0.1 s of CPU a structure (Phase 0), so the budget is what the CPU computes in about an hour on 8 cores.
  * every structure's Morgan count fingerprint (fingerprint.py: the ranker's own input) and its 3D features
    (conformer_bde.featurize, on the SMILES as given; the features strip stereo themselves);
  * the items' spectra (peaks as in the shared pack) and their conditions.

Leakage (both keys of every molecule: the full key when there is one and the 14-character block): no banned key and no
held-out key (legacy-pipeline/benchmark/frozen/final_slice_t1.txt with its aliases, through identity.load_protected)
among the items or the structures; no validation key among the training items or in a training group; no development
answer of the dev04 cube in the validation panel. Each check is counted in leakage_audit.json and must be 0.

  OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python -I pipeline/results/track3_conformer_bde/prepare_pack.py --processes 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from pipeline.isomer_rank import conformer_bde as C  # noqa: E402
from pipeline.paths import DEV04_CUBE, INPUTS, OUT, lock  # noqa: E402

EXP = "track3_conformer_bde"
RESULTS = ROOT / "pipeline" / "results" / EXP
SHARED = INPUTS / "track3_train_pack_glacier_v1" / "train_pack"
SHARED_INSTALLED = INPUTS / "track3_train_pack_glacier_v1" / "INSTALLED.json"
PACK_DIR = OUT / EXP / "train_pack"
FROZEN = INPUTS.parent / "legacy-pipeline" / "benchmark" / "frozen"
COMBINED = INPUTS / "clean" / "combined.parquet"
SEED = 20261202
STRUCT_BUDGET = 150_000
MAX_ITEMS_PER_FORMULA = 48
MIN_GROUP = 4  # an answer and at least three decoys
N_VAL_B_UNSEEN = 2_800
B_VAL_SIZE = 3_000
VAL_MAX_DECOYS = 31
ITEM_WEIGHTS = {"real_cho": 4.0, "real_timstof": 3.0, "real": 2.0, "sim_cho": 1.0, "sim": 0.5}
DEV_DATASETS = ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products", "gnps_timstof_stress")
PACK_FILES = ("items.parquet", "groups.parquet", "structures.parquet", "spectra.parquet", "peaks_mz.npy", "peaks_int.npy",
              "fp_off.npy", "fp_idx.npy", "fp_cnt.npy", "x3d.npy", "x3d_status.npy")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------- ranker B's split (copied from exp-w5-prepool-multispec, f87ce254)


def key_hash(key: str) -> int:
    """ranker_v2/ranker/data.py key_hash: the order of B's molecule split."""
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def b_bans_subset() -> set[str]:
    """A subset of ranker B's exclusion list, rebuilt as pipeline/results/ranker_v2_v2/scripts/prepare_data.py built it
    (the frozen lists, the identity registry and the development answers the archived ranker never saw). No CASMI file."""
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
    that a SUBSET of B's bans leaves. Below B_VAL_SIZE, every key up to it was in B's validation molecules or excluded
    by B: never a training molecule of B."""
    b14 = {k[:14] for k in b_subset}
    h = key_hash(last_key)
    return sum(1 for k in all_keys if key_hash(k) < h and k not in b_subset and k[:14] not in b14)


def b_unseen_blocks(all_keys: set[str], banned: set[str], b14: set[str], n: int, b_subset: set[str]) -> tuple[list[str], dict[str, Any]]:
    """The first n library keys after the bans in ranker_v2's hash order (inside B's validation 3,000)."""
    kept = sorted((k for k in all_keys if k not in banned and k[:14] not in b14), key=key_hash)
    bound = b_split_position_bound(all_keys, kept[n - 1], b_subset)
    rec = {"library_keys": len(all_keys), "kept_after_bans": len(kept), "taken": n, "b_val_size": B_VAL_SIZE,
           "last_key_b_position_upper_bound": int(bound), "inside_b_validation": bool(bound < B_VAL_SIZE),
           "b_bans_subset_size": len(b_subset), "assumption": "the cleaned table B read held no library key that the current table lacks"}
    if not rec["inside_b_validation"]:
        raise RuntimeError(f"the validation keys are not provably inside B's validation molecules: {rec}")
    return kept[:n], rec


# ------------------------------------------------------------------------------------------------------- inputs


def check_shared() -> dict[str, Any]:
    """Every file of the shared pack against INSTALLED.json (SHA-256)."""
    inst = json.loads(SHARED_INSTALLED.read_text())
    out = {}
    for f in inst["files"]:
        p = Path(f["path"])
        got = C.sha256_file(p)
        if got != f["sha256"] or p.stat().st_size != int(f["bytes"]):
            raise RuntimeError(f"{p}: does not match {SHARED_INSTALLED}")
        out[p.name] = got
    return {"installed_record": str(SHARED_INSTALLED), "files_checked": len(out), "all_match": True}


def load_bans() -> tuple[set[str], set[str], dict[str, Any]]:
    """The shared pack's ban list, and the held-out list's keys that it must cover."""
    from pipeline.evaluation.identity import load_protected
    from pipeline.flare.data import verify_banned_keys_cover_holdouts
    banned = {ln.strip() for ln in (SHARED / "banned_keys.txt").read_text().splitlines() if ln.strip()}
    b14 = {k[:14] for k in banned if len(k) >= 14}
    held = {str(k) for k in load_protected(FROZEN)["keys"]}
    held_missing = sum(1 for k in held if k not in banned and k[:14] not in b14)
    cover = verify_banned_keys_cover_holdouts(banned, frozen_dir=FROZEN)
    final_lines = sum(1 for ln in (FROZEN / "final_slice_t1.txt").read_text().splitlines() if ln.strip())
    return banned, b14 | {k[:14] for k in held}, {"banned_keys": len(banned), "banned_blocks14": len(b14), "held_out_keys": len(held),
                                                 "held_out_keys_not_covered_by_the_ban_list": int(held_missing),
                                                 "final_slice_t1_lines": final_lines, "holdout_cover": cover}


def cube_answer_blocks() -> set[str]:
    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet", columns=["key", "is_answer"]).to_pandas()
    return set(base.loc[base.is_answer.astype(bool), "key"].astype(str).str[:14])


def dev_answer_blocks() -> set[str]:
    out: set[str] = set()
    for ds in DEV_DATASETS:
        DC.assert_no_casmi([ds])
        ans = catalog.answers(ds)
        for c in ("metric_key", "plain_ik14"):
            out |= {str(k).strip()[:14] for k in ans[c].dropna() if str(k).strip() and str(k).strip().lower() not in ("none", "nan")}
    return out


# ------------------------------------------------------------------------------------------------------- selection


def item_weight(m: pd.DataFrame) -> np.ndarray:
    real = ~m.is_simulated.to_numpy(bool)
    cho = (m.el_class.astype(str) == "CHO").to_numpy()
    tims = m.has_real_timstof.to_numpy(bool)
    w = np.where(real, np.where(cho, ITEM_WEIGHTS["real_cho"], np.where(tims, ITEM_WEIGHTS["real_timstof"], ITEM_WEIGHTS["real"])),
                 np.where(cho, ITEM_WEIGHTS["sim_cho"], ITEM_WEIGHTS["sim"]))
    return w.astype(np.float64)


def select(mols: pd.DataFrame, pool_of: dict[int, list[int]], key_of_struct: np.ndarray, val_keys: set[str], rng: np.random.Generator,
           budget: int) -> tuple[pd.DataFrame, list[tuple[int, list[int]]], dict[str, Any]]:
    """(training items, training groups [(formula_key, struct ids)], stats). Module doc, TRAINING."""
    m = mols[~mols.molecule_key.astype(str).str[:14].isin(val_keys)].copy()
    m["w"] = item_weight(m)
    m["r"] = rng.random(len(m))
    m = m.sort_values(["formula_key", "is_simulated", "r"], kind="stable")
    cand = []
    for fk, g in m.groupby("formula_key", sort=True):
        g = g.head(MAX_ITEMS_PER_FORMULA)
        s = [int(x) for x in pool_of.get(int(fk), [])] + g.struct_id.astype(int).tolist()
        s = sorted({x for x in s if key_of_struct[x][:14] not in val_keys})
        sset = set(s)
        g = g[g.struct_id.astype(int).isin(sset)]
        if len(s) < MIN_GROUP or not len(g):
            continue
        cand.append((int(fk), g.index.to_numpy(), s, float(g.w.sum()), len(s)))
    order = sorted(range(len(cand)), key=lambda i: (-cand[i][3] / cand[i][4], cand[i][0]))
    used = 0
    take_items: list[np.ndarray] = []
    groups: list[tuple[int, list[int]]] = []
    for i in order:
        fk, idx, s, v, c = cand[i]
        if used + c > budget:
            continue
        used += c
        take_items.append(idx)
        groups.append((fk, s))
    items = m.loc[np.concatenate(take_items)] if take_items else m.iloc[:0]
    stats = {"formulas_available": len(cand), "formulas_taken": len(groups), "structures": int(used),
             "items": int(len(items)), "items_real": int((~items.is_simulated).sum()),
             "items_real_cho": int(((~items.is_simulated) & (items.el_class == "CHO")).sum()),
             "items_real_timstof": int(((~items.is_simulated) & items.has_real_timstof).sum()),
             "items_sim": int(items.is_simulated.sum()), "items_sim_cho": int((items.is_simulated & (items.el_class == "CHO")).sum()),
             "items_by_el_class": items.el_class.value_counts().to_dict()}
    return items, groups, stats


def val_groups(mols: pd.DataFrame, pool_of: dict[int, list[int]], val_keys: set[str], rng: np.random.Generator,
               exclude_blocks: set[str]) -> tuple[pd.DataFrame, list[list[int]], dict[str, Any]]:
    """One group per validation molecule: its structure first, then up to VAL_MAX_DECOYS decoys (pool first, then the
    formula's other pack molecules, each list in a fixed random order). A molecule whose key is in `exclude_blocks`
    (any answer of the four development datasets, all folds) is not a validation molecule: the checkpoint is chosen on
    no molecule of an evaluation dataset."""
    v = mols[(~mols.is_simulated) & mols.molecule_key.astype(str).str[:14].isin(val_keys)].copy()
    n_before = len(v)
    v = v[~v.molecule_key.astype(str).str[:14].isin(exclude_blocks)]
    by_fk = mols.groupby("formula_key").struct_id.apply(list).to_dict()
    keep, groups = [], []
    for i, r in v.iterrows():
        own = int(r.struct_id)
        pool = [int(x) for x in pool_of.get(int(r.formula_key), []) if int(x) != own]
        others = [int(x) for x in by_fk.get(r.formula_key, []) if int(x) != own and int(x) not in set(pool)]
        pool = [pool[j] for j in rng.permutation(len(pool))]
        others = [others[j] for j in rng.permutation(len(others))]
        dec = (pool + others)[:VAL_MAX_DECOYS]
        if len(dec) < MIN_GROUP - 1:
            continue
        keep.append(i)
        groups.append([own] + dec)
    vv = v.loc[keep]
    return vv, groups, {"validation_molecules_in_pack": int(n_before), "dropped_as_development_answers": int(n_before - len(v)), "validation_items": int(len(vv)),
                        "validation_cho": int((vv.el_class == "CHO").sum()), "validation_real_timstof": int(vv.has_real_timstof.sum()),
                        "mean_group": round(float(np.mean([len(g) for g in groups])) if groups else 0.0, 2)}


# ------------------------------------------------------------------------------------------------------- build


def build(args) -> dict[str, Any]:
    t_start = time.time()
    out = Path(args.out)
    rng = np.random.default_rng(SEED)
    rec: dict[str, Any] = {"schema": "conformer_bde_pack/v1", "seed": SEED, "source": str(SHARED), "casmi_files_read": 0,
                           "args": {"budget": int(args.budget), "n_val": int(args.n_val), "max_val_items": int(args.max_val_items),
                                    "max_items_per_formula": MAX_ITEMS_PER_FORMULA, "val_max_decoys": VAL_MAX_DECOYS, "item_weights": ITEM_WEIGHTS}}
    log("checking the shared pack's digests")
    rec["shared_pack"] = check_shared()
    banned, b14, ban_rec = load_bans()
    rec["bans"] = ban_rec
    log(f"bans: {ban_rec}")
    mols = pq.read_table(SHARED / "molecules.parquet").to_pandas()
    structs = pq.read_table(SHARED / "structures.parquet").to_pandas().sort_values("struct_id").reset_index(drop=True)
    if not (structs.struct_id.to_numpy() == np.arange(len(structs))).all():
        raise RuntimeError("the shared structures are not indexed 0..n-1")
    pools = pq.read_table(SHARED / "isomer_pools.parquet").to_pandas()
    pool_of = {int(fk): list(v) for fk, v in zip(pools.formula_key.to_numpy(np.uint64).tolist(), pools.val_struct_ids)}
    key_of_struct = structs.molecule_key.astype(str).to_numpy()
    # B-unseen validation keys
    all_keys = {k for k in pq.read_table(COMBINED, columns=["molecule_key"]).column(0).to_pylist() if k}
    val_list, val_rec = b_unseen_blocks(all_keys, banned, b14, args.n_val, b_bans_subset())
    val_keys = {k[:14] for k in val_list}
    rec["validation_split"] = val_rec
    log(f"B-unseen validation keys: {val_rec}")
    vitems, vgroups, vstats = val_groups(mols, pool_of, val_keys, rng, dev_answer_blocks())
    if args.max_val_items and len(vitems) > args.max_val_items:  # a smoke pack only
        vitems, vgroups = vitems.iloc[:args.max_val_items], vgroups[:args.max_val_items]
        vstats["validation_items_capped_to"] = int(args.max_val_items)
    titems, tgroups, tstats = select(mols, pool_of, key_of_struct, val_keys, rng, args.budget)
    rec["validation"] = vstats
    rec["training"] = tstats
    log(f"validation: {vstats}")
    log(f"training: {tstats}")
    # structures of both
    sids = sorted({s for _, g in tgroups for s in g} | {s for g in vgroups for s in g})
    sid_of = {s: i for i, s in enumerate(sids)}
    st = structs.iloc[sids].reset_index(drop=True)
    st["sid"] = np.arange(len(st), dtype=np.int64)
    train_s = {sid_of[s] for _, g in tgroups for s in g}
    val_s = {sid_of[s] for g in vgroups for s in g}
    st["in_train"] = st.sid.isin(train_s)
    st["in_val"] = st.sid.isin(val_s)
    # items and groups in the pack's own ids
    gl = [{"group_id": i, "split": "train", "formula_key": np.uint64(fk), "sids": [sid_of[s] for s in g]} for i, (fk, g) in enumerate(tgroups)]
    g_of_fk = {fk: i for i, (fk, _) in enumerate(tgroups)}
    n_tg = len(gl)
    for j, g in enumerate(vgroups):
        gl.append({"group_id": n_tg + j, "split": "val", "formula_key": np.uint64(vitems.formula_key.iloc[j]), "sids": [sid_of[s] for s in g]})
    groups = pd.DataFrame(gl)
    titems = titems.assign(split="train", group_id=[g_of_fk[int(fk)] for fk in titems.formula_key])
    vitems = vitems.assign(split="val", group_id=np.arange(n_tg, n_tg + len(vitems)))
    items = pd.concat([titems, vitems], ignore_index=True)
    items["item_id"] = np.arange(len(items), dtype=np.int64)
    items["answer_sid"] = [sid_of[int(s)] for s in items.struct_id]
    # spectra of the items
    sp = pq.read_table(SHARED / "spectra_meta.parquet").to_pandas()
    sp = sp[sp.mol_id.isin(set(items.mol_id.astype(int)))].copy()
    item_of_mol = dict(zip(items.mol_id.astype(int), items.item_id.astype(int)))
    sp["item_id"] = sp.mol_id.map(item_of_mol).astype(np.int64)
    sp = sp.sort_values(["item_id", "spec_id"], kind="stable").reset_index(drop=True)
    mz_all = np.load(SHARED / "peaks_mz.npy", mmap_mode="r")
    it_all = np.load(SHARED / "peaks_int.npy", mmap_mode="r")
    n_pk = sp.n_peaks.to_numpy(np.int64)
    new_off = np.r_[0, np.cumsum(n_pk)].astype(np.int64)
    pk_mz = np.empty(int(new_off[-1]), np.float32)
    pk_it = np.empty(int(new_off[-1]), np.float16)
    for i, (o, n) in enumerate(zip(sp.off.to_numpy(np.int64), n_pk)):
        pk_mz[new_off[i]:new_off[i] + n] = mz_all[o:o + n]
        pk_it[new_off[i]:new_off[i] + n] = it_all[o:o + n]
    sp["peak_off"] = new_off[:-1]
    first = sp.groupby("item_id").cumcount() == 0
    items = items.merge(sp.loc[first, ["item_id"]].assign(spec_row=sp.index[first].to_numpy()), on="item_id", how="left")
    items["n_spec"] = items.item_id.map(sp.groupby("item_id").size()).fillna(0).astype(np.int64)
    if (items.n_spec == 0).any():
        raise RuntimeError(f"{int((items.n_spec == 0).sum())} items without spectra")
    log(f"spectra: {len(sp):,} spectra, {len(pk_mz):,} peaks for {len(items):,} items")
    # fingerprints (the ranker's own input)
    from pipeline.isomer_rank import fingerprint
    t0 = time.time()
    fps = fingerprint.fingerprints(st.smiles.astype(str).tolist(), processes=max(1, args.processes))
    st["fp_ok"] = fps.ok
    log(f"fingerprints: {len(st):,} structures, {int((~fps.ok).sum())} without one ({time.time() - t0:.0f} s)")
    # 3D features
    t0 = time.time()
    r = C.featurize_to_store(st.smiles.astype(str).tolist(), out.parent / "train_pack_feature_shards", processes=args.processes, shard=10_000, log=log)
    st["x3d_status"] = r["status"]
    feat_rec = {"status": C.status_counts(r["status"]), "features_used_share": round(float(C.features_ok(r["status"]).mean()), 5),
                "seconds_per_molecule_mean": round(float(r["seconds"].mean()), 4), "cpu_s": round(float(r["seconds"].sum()), 1),
                "wall_s": round(time.time() - t0, 1), "processes": args.processes}
    rec["features"] = feat_rec
    log(f"features: {feat_rec}")
    # write
    out.mkdir(parents=True, exist_ok=True)
    items_cols = ["item_id", "split", "group_id", "answer_sid", "mol_id", "molecule_key", "formula_key", "el_class", "is_simulated",
                  "has_real_timstof", "has_negative", "spec_row", "n_spec"]
    pq.write_table(pa.Table.from_pandas(items[items_cols], preserve_index=False), out / "items.parquet")
    pq.write_table(pa.Table.from_pandas(groups, preserve_index=False), out / "groups.parquet")
    pq.write_table(pa.Table.from_pandas(st[["sid", "struct_id", "molecule_key", "smiles", "formula_key", "in_train", "in_val", "fp_ok", "x3d_status"]],
                                        preserve_index=False), out / "structures.parquet")
    pq.write_table(pa.Table.from_pandas(sp[["item_id", "spec_id", "precursor_mz", "adduct", "instrument", "energy_bits", "is_simulated",
                                            "is_real_timstof", "is_negative", "peak_off", "n_peaks"]], preserve_index=False), out / "spectra.parquet")
    np.save(out / "peaks_mz.npy", pk_mz, allow_pickle=False)
    np.save(out / "peaks_int.npy", pk_it, allow_pickle=False)
    np.save(out / "fp_off.npy", fps.offsets.astype(np.int64), allow_pickle=False)
    np.save(out / "fp_idx.npy", fps.idx.astype(np.uint16), allow_pickle=False)
    np.save(out / "fp_cnt.npy", fps.cnt.astype(np.uint16), allow_pickle=False)
    np.save(out / "x3d.npy", r["x"].astype(np.float32), allow_pickle=False)
    np.save(out / "x3d_status.npy", r["status"].astype(np.int8), allow_pickle=False)
    audit = leakage_audit(items, st, groups, banned, b14, val_keys)
    rec["leakage"] = audit
    rec["counts"] = {"items": int(len(items)), "items_train": int((items.split == "train").sum()), "items_val": int((items.split == "val").sum()),
                     "groups_train": int(n_tg), "groups_val": int(len(vgroups)), "structures": int(len(st)),
                     "structures_train": int(st.in_train.sum()), "structures_val": int(st.in_val.sum()), "spectra": int(len(sp)), "peaks": int(len(pk_mz))}
    rec["feature_version"] = C.FEATURE_VERSION
    rec["feature_spec_sha256"] = C.feature_spec_digest()
    rec["files"] = {n: {"bytes": (out / n).stat().st_size, "sha256": C.sha256_file(out / n)} for n in PACK_FILES}
    rec["seconds"] = round(time.time() - t_start, 1)
    rec["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "manifest.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    if args.audit_out:
        Path(args.audit_out).write_text(json.dumps({"ok": audit["ok"], "checks": audit["checks"], "detail": audit, "bans": ban_rec,
                                                     "validation_split": val_rec, "counts": rec["counts"], "casmi_files_read": 0,
                                                     "pack_manifest_sha256": C.sha256_file(out / "manifest.json"),
                                                     "written_utc": rec["written_utc"]}, indent=1, default=str) + "\n")
    log(f"pack written to {out} ({rec['seconds']} s); leakage ok={audit['ok']}")
    return rec


def leakage_audit(items: pd.DataFrame, st: pd.DataFrame, groups: pd.DataFrame, banned: set[str], b14: set[str], val_keys: set[str]) -> dict[str, Any]:
    ik = items.molecule_key.astype(str)
    sk = st.molecule_key.astype(str)
    is_ban = lambda s: s.isin(banned) | s.str[:14].isin(b14)  # noqa: E731
    held = {str(k)[:14] for k in __import__("pipeline.evaluation.identity", fromlist=["load_protected"]).load_protected(FROZEN)["keys"]}
    tr = items[items.split == "train"]
    va = items[items.split == "val"]
    train_sids = {s for g in groups.loc[groups.split == "train", "sids"] for s in g}
    cube_ans = cube_answer_blocks()
    dev_ans = dev_answer_blocks()
    checks = {
        "banned_keys_in_items": int(is_ban(ik).sum()),
        "banned_keys_in_structures": int(is_ban(sk).sum()),
        "held_out_keys_in_items": int(ik.str[:14].isin(held).sum()),
        "held_out_keys_in_structures": int(sk.str[:14].isin(held).sum()),
        "validation_keys_in_training_items": int(tr.molecule_key.astype(str).str[:14].isin(val_keys).sum()),
        "validation_keys_in_training_groups": int(sum(1 for s in train_sids if sk.iloc[s][:14] in val_keys)),
        "validation_answers_in_training_groups": int(sum(1 for s in va.answer_sid if s in train_sids)),
        "cube_answers_in_items": int(ik.str[:14].isin(cube_ans).sum()),
        "cube_answers_in_structures": int(sk.str[:14].isin(cube_ans).sum()),
        "dev_answers_all_folds_in_validation": int(va.molecule_key.astype(str).str[:14].isin(dev_ans).sum()),
        "answers_outside_their_group": int(sum(1 for a, g in zip(items.answer_sid, items.group_id) if a not in set(groups.sids.iloc[int(g)]))),
    }
    info = {"dev_answers_all_folds_in_training_items": int(tr.molecule_key.astype(str).str[:14].isin(dev_ans).sum()),
            "dev_answers_all_folds_in_structures": int(sk.str[:14].isin(dev_ans).sum()),
            "note": ("the shared pack trains on development answers outside the dev04 cube (Public natural products and GNPS timsTOF "
                     "stress, as the shipped models did; its leakage_audit.json, dev_answers_outside_cube_trained_on): the judge reads "
                     "only the cube's molecules, whose answers are banned (cube_answers_in_* above)")}
    return {"ok": all(v == 0 for v in checks.values()), "checks": checks, "info": info, "held_out_blocks": len(held),
            "cube_answer_blocks": len(cube_ans), "dev_answer_blocks_all_folds": len(dev_ans)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=PACK_DIR)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--budget", type=int, default=STRUCT_BUDGET)
    ap.add_argument("--n-val", type=int, default=N_VAL_B_UNSEEN)
    ap.add_argument("--audit-out", type=Path, default=RESULTS / "leakage_audit.json")
    ap.add_argument("--max-val-items", type=int, default=0, help="a smoke pack only: at most this many validation items")
    a = ap.parse_args(argv)
    if a.audit_out and str(a.audit_out).lower() in ("", "none"):
        a.audit_out = None
    with lock(a.out):
        rec = build(a)
    if not rec["leakage"]["ok"]:
        print(f"LEAKAGE AUDIT FAILED: {rec['leakage']['checks']}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
