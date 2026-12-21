"""Build the leak-free F7-AnaCross training pack (CPU only, zero compute units).

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 10 \\
        .venv/bin/python -I pipeline/orth_anacross/pack_builder.py --out build/orth_anacross --n-proc 14

Inputs (every read through `retrieval.Manifest`: CASMI, sealed_1_3 and external-check paths are refused; each file is
recorded with its size and SHA-256):
  - pack_diffcross_v2 (branch s1b-diffcross-v2): its molecules (stereo-free SMILES, ik14, split 0 train / 1 val with
    zero formula, scaffold and ik14 overlap), its 436,803 anchor-free training slates and 4,112 validation slates, its
    49,021 train / 24,550 val S0-2 measured close-isomer spectrum pairs and its 583,800 real query spectra. The
    slates, pairs and query spectra are copied unchanged (SHA-256 recorded).
  - the stereo-free reference structure table of F7-AnalogueDiff (274,785 keys) and the reference spectra
    (pipeline/isomer_rank/reference.Reference, memory-mapped) with their enveda-180 and collision-energy metadata from
    the cleaned table (observation_key, ingest_lib, collision_energy_ev only).

Rules:
  1. Ban: the same 15,953-key union as pack_diffcross_v2 (collect_banned_keys(include_dev04=False) + the protected
     held-out keys + metric_key / plain_ik14 of the 4 dev04 answers files, read for exclusion only). A reference row is
     out of the relative pool when its key, its key's first 14 characters or its ik14 is banned.
  2. Validation: a reference row is out of the relative pool when its key or ik14 equals the ik14 (pack or RDKit) of
     any split == 1 molecule. Asserted over every stored relative: zero banned and zero validation identities, for the
     train and the validation molecules alike.
  3. The pool also needs at least one usable reference spectrum (monomer, singly charged adduct, with peaks).
  4. Relatives: per pack molecule the N_STORE = 16 pool rows of highest stereo-free Morgan r2 Tanimoto >= 0.35 within
     |dM| <= 200 Da, strictly non-self (key and ik14 differ from the molecule's pack ik14 and RDKit ik14). The trainer
     masks, per slate, every relative equal to any slate member (cross-slate exclusion) and keeps the first M = 8 left;
     16 >= M + K_max - 1 makes that exact.
  5. Per (molecule, relative): T_r1, T_r2, T_r3 and Murcko-scaffold Tanimoto (float16); element counts and masses are
     stored per molecule and per relative, so the trainer derives the edit features (common.edit_features).
  6. Relative spectra: per used relative, one representative positive and one negative spectrum
     (retrieval.RefSpectra.representative), top-48 peaks, max-normalized.

Outputs: <out>/pack_anacross/{anacross.npz, rel_spectra.npz, spectra.npz, slates.npz, pairs.npz, molecules.parquet,
manifest.json} and <out>/pack_anacross.tar.gz (deterministic). Every .npz is read with allow_pickle=False.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline.orth_anacross import common as C  # noqa: E402
from pipeline.orth_anacross import retrieval as R  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

PACK_NAME = "pack_anacross"
PACK_VERSION = "orth_anacross_pack/v1"
SEED = 20261207
V2_PACK = Path("/home/dean/mass-spec-2-544246-s1b-diffcross-v2/build/orth_diffcross_v2/pack_diffcross_v2")
COPY_FILES = ("spectra.npz", "slates.npz", "pairs.npz", "molecules.parquet")
DEV_DATASETS = {
    "enveda_natural_products": "3a087f5cd97bb869",
    "timsbench_plant_standards": "8b1bbda511116c24",
    "public_natural_products": "f242d50756e10c63",
    "gnps_timstof_stress": "39e5eb4ccb6b1cca",
}
EXPECTED_BAN_CANONICAL = 15330
EXPECTED_BAN_FULL = 15953
MAX_TAR_BYTES = 250 * 2**20


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(type(o))


# ----------------------------------------------------------------------------- ban


def build_ban(man: R.Manifest) -> tuple[set[str], dict[str, Any]]:
    """The 15,953-key ban union of pack_diffcross_v2. `collect_banned_keys(include_dev04=True)` is never called."""
    from pipeline.evaluation import identity as ID
    from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys

    frozen = ROOT / "legacy-pipeline/benchmark/frozen"
    for f in ("final_slice_t1.txt", "tier1.json", "alias_keys_t1.json", "exclude_keys.txt", "exclude_alias_keys.txt"):
        man.record(frozen / f, "ban_source")
    banned, st = collect_banned_keys(ROOT, include_dev04=False)
    prot = ID.load_protected(frozen)
    assert set(prot["keys"]) <= banned
    metric: set[str] = set()
    plain: set[str] = set()
    for ds, h in DEV_DATASETS.items():
        a = man.read_parquet(INPUTS / "evaluation" / ds / h / "answers.parquet", columns=["metric_key", "plain_ik14"])
        metric |= set(a["metric_key"].dropna().astype(str))
        plain |= set(a["plain_ik14"].dropna().astype(str))
    canonical = banned | metric
    full = canonical | plain
    assert len(canonical) == EXPECTED_BAN_CANONICAL, len(canonical)
    assert len(full) == EXPECTED_BAN_FULL, len(full)
    st = dict(st, protected_keys=prot["n_keys"], dev04_metric_keys=len(metric), canonical_total=len(canonical),
              plain_ik14_extra=len(full - canonical), applied_total=len(full), include_dev04_called=False)
    return full, st


def banned_mask(names: list[np.ndarray], banned: set[str]) -> np.ndarray:
    """True where any of the parallel name arrays (keys, ik14s) is banned (full string or first 14 characters)."""
    b14 = {b[:14] for b in banned}
    out = np.zeros(len(names[0]), bool)
    for arr in names:
        s = np.asarray([str(x) if isinstance(x, str) else "" for x in arr], dtype=object)
        out |= np.array([(x in banned) or (x != "" and x[:14] in b14) for x in s], bool)
    return out


# ----------------------------------------------------------------------------- writing


def make_tarball(pack_dir: Path, tar_path: Path, arc_root: str = PACK_NAME) -> dict[str, Any]:
    """Deterministic tar.gz (sorted names, zeroed mtimes and owners) of the pack directory under `arc_root/`."""
    import gzip

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tar_path.with_suffix(".tmp")
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for p in sorted(Path(pack_dir).iterdir()):
                    if not p.is_file():
                        continue
                    ti = tf.gettarinfo(str(p), arcname=f"{arc_root}/{p.name}")
                    ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname, ti.mode = 0, 0, 0, "", "", 0o644
                    with open(p, "rb") as fh:
                        tf.addfile(ti, fh)
    os.replace(tmp, tar_path)
    return {"path": str(tar_path), "bytes": tar_path.stat().st_size, "sha256": sha256_file(tar_path)}


def write_manifest(pack_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    files = {}
    for p in sorted(Path(pack_dir).iterdir()):
        if p.is_file() and p.name != "manifest.json":
            files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    manifest = dict(manifest, files=files)
    manifest.setdefault("pack_version", PACK_VERSION)
    manifest["vocab"] = {"adducts": list(C.ADDUCTS), "polarities": list(C.POLARITIES), "ce_kinds": list(C.CE_KINDS),
                         "max_q_peaks": C.MAX_Q_PEAKS, "max_r_peaks": C.MAX_R_PEAKS, "m_rel": C.M_REL,
                         "n_store": C.N_STORE, "edit_features": list(C.EDIT_FEATURES), "elements": list(C.ELEM_COLS),
                         "use_instrument_token": C.USE_INSTRUMENT_TOKEN}
    (Path(pack_dir) / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, default=_json_default))
    return manifest


# ----------------------------------------------------------------------------- synthetic pack (tests)


def build_synthetic_pack(out_dir: Path, *, seed: int = 0, n_mol: int = 60, n_slates: int = 48, n_rel: int = 80) -> Path:
    """A small random pack in the real format (no RDKit, no reference): 5 formula groups, group 4 is the val split,
    every molecule has 2 query spectra (some enveda-180), relatives with random spectra (some without), measured pairs
    within groups (some acyclic)."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    group = np.arange(n_mol) % 5
    split = (group == 4).astype(np.int8)
    mass = 300.0 + 14.0 * group + rng.normal(0, 1e-3, n_mol)
    elem = np.stack([10 + group, 12 + 2 * group, 3 + 0 * group, group % 2, 0 * group, 0 * group, 0 * group], 1).astype(np.int16)
    mol_key = rng.integers(-2**62, 2**62, n_mol)
    idh = rng.integers(-2**62, 2**62, (n_mol, 2))
    rmass = 250.0 + rng.uniform(0, 150, n_rel)
    relem = rng.integers(0, 20, (n_rel, 7)).astype(np.int16)
    ridh = rng.integers(-2**62, 2**62, (n_rel, 2))
    # a few relatives share identity with molecules (exercise the cross-slate mask)
    ridh[:5] = idh[:5]
    rel_idx = np.full((n_mol, C.N_STORE), -1, np.int32)
    rel_T = np.zeros((n_mol, C.N_STORE, C.N_T), np.float16)
    for i in range(n_mol):
        k = int(rng.integers(0, C.N_STORE + 1)) if i % 7 else 0
        rr = rng.choice(np.arange(5, n_rel), size=k, replace=False)
        if i % 3 == 0 and k:
            rr[0] = int(rng.integers(0, 5))
        rel_idx[i, :k] = rr
        rel_T[i, :k] = np.sort(rng.uniform(0.35, 0.95, (k, C.N_T)), 0)[::-1]
    specs = []
    for i in range(n_mol):
        for j in range(2):
            n = int(rng.integers(3, 40))
            specs.append({"mz": np.sort(rng.uniform(50, mass[i], n)).astype(np.float32),
                          "int": rng.uniform(0.01, 1, n).astype(np.float32), "prec_mz": float(mass[i] + 1.007),
                          "adduct": int(rng.integers(0, 11)), "polarity": int(rng.integers(0, 3)),
                          "ce_kind": int(rng.integers(0, 3)), "ce_val": float(rng.uniform(0, 60)),
                          "ce_known": bool(rng.random() < 0.7)})
    sp = C.pack_spectra(specs)
    sp["spec_mol"] = np.repeat(np.arange(n_mol), 2).astype(np.int32)
    sp["is_e180"] = (np.arange(len(specs)) % 4 == 1)
    sp["source"] = np.zeros(len(specs), np.int8)
    rspecs, rpos, rneg = [], np.full(n_rel, -1, np.int32), np.full(n_rel, -1, np.int32)
    for r in range(n_rel):
        for sgn, arr in ((1, rpos), (2, rneg)):
            if rng.random() < 0.75:
                n = int(rng.integers(2, C.MAX_R_PEAKS + 1))
                arr[r] = len(rspecs)
                rspecs.append({"mz": np.sort(rng.uniform(50, rmass[r], n)).astype(np.float32),
                               "int": rng.uniform(0.01, 1, n).astype(np.float32), "prec_mz": float(rmass[r] + 1.007),
                               "adduct": 1 if sgn == 1 else 7, "polarity": sgn, "ce_kind": 1, "ce_val": 30.0,
                               "ce_known": True})
    rs = C.pack_spectra(rspecs)
    # slates within a group, K in [2, 8]
    ptr, mem, ap, ssplit = [0], [], [], []
    for s in range(n_slates):
        g = s % 5
        pool = np.flatnonzero(group == g)
        k = int(rng.integers(2, min(8, len(pool)) + 1))
        m = rng.choice(pool, k, replace=False)
        mem += m.tolist()
        ptr.append(len(mem))
        ap.append(int(rng.integers(0, k)))
        ssplit.append(int(g == 4))
    ans_spec_ptr = np.arange(0, 2 * n_mol + 1, 2, dtype=np.int64)
    slates = {"slate_ptr": np.asarray(ptr, np.int64), "slate_members": np.asarray(mem, np.int32),
              "slate_answer_pos": np.asarray(ap, np.int16), "slate_split": np.asarray(ssplit, np.int8),
              "slate_hardneg": np.zeros(n_slates, bool), "slate_tani_tier": np.zeros(n_slates, np.int8),
              "ans_spec_ptr": ans_spec_ptr, "ans_spec_idx": np.arange(2 * n_mol, dtype=np.int32)}
    pa, pb, sa, sb, psplit, pac, puid = [], [], [], [], [], [], []
    u = 0
    for g in range(5):
        pool = np.flatnonzero(group == g)
        for t in range(6):
            a, b = rng.choice(pool, 2, replace=False)
            for _ in range(2):
                pa.append(a)
                pb.append(b)
                sa.append(2 * a + (0 if sp["is_e180"][2 * a] == 0 else 0))
                sb.append(2 * b)
                psplit.append(int(g == 4))
                pac.append(bool(t % 4 == 0))
                puid.append(u)
            u += 1
    pairs = {"pair_mol_a": np.asarray(pa, np.int32), "pair_mol_b": np.asarray(pb, np.int32),
             "pair_spec_a": np.asarray(sa, np.int32), "pair_spec_b": np.asarray(sb, np.int32),
             "pair_split": np.asarray(psplit, np.int8), "pair_acyclic": np.asarray(pac, bool),
             "pair_uid": np.asarray(puid, np.int32)}
    an = {"mol_split": split, "mol_formula": group.astype(np.int32), "mol_key": mol_key.astype(np.int64),
          "mol_mass": mass, "mol_elem": elem, "mol_idh": idh.astype(np.int64), "mol_ok": np.ones(n_mol, bool),
          "rel_idx": rel_idx, "rel_T": rel_T, "rel_mass": rmass, "rel_elem": relem, "rel_idh": ridh.astype(np.int64),
          "rel_nspec": rng.integers(1, 30, n_rel).astype(np.int32), "rel_e180": rng.random(n_rel) < 0.3,
          "rel_sp_pos": rpos, "rel_sp_neg": rneg, "rel_ref_row": np.arange(n_rel, dtype=np.int32),
          "formula_table": np.asarray([f"C{10 + g}H{12 + 2 * g}O3" for g in range(5)], dtype=str)}
    np.savez(out_dir / "anacross.npz", **an)
    np.savez(out_dir / "rel_spectra.npz", **rs)
    np.savez(out_dir / "spectra.npz", **sp)
    np.savez(out_dir / "slates.npz", **slates)
    np.savez(out_dir / "pairs.npz", **pairs)
    write_manifest(out_dir, {"synthetic": True, "seed": seed})
    return out_dir


# ----------------------------------------------------------------------------- the real build


def build(out_root: Path, *, n_proc: int, v2_pack: Path = V2_PACK, reference_dir: Path | None = None,
          max_molecules: int | None = None, make_tar: bool = True,
          ref_structs: Path = R.ANADIFF_REF_TABLE) -> dict[str, Any]:
    from pipeline.isomer_rank import REFERENCE_DIR

    t0 = time.time()
    out_root = Path(out_root)
    pack_dir = out_root / PACK_NAME
    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True)
    reference_dir = Path(reference_dir or REFERENCE_DIR)
    man = R.Manifest()
    rep: dict[str, Any] = {"seed": SEED, "n_proc": n_proc, "v2_pack": str(v2_pack), "simulated_spectra_read": 0}

    log("ban union")
    banned, ban_st = build_ban(man)
    rep["ban"] = ban_st

    log("pack_diffcross_v2 molecules")
    mt = man.read_parquet(v2_pack / "molecules.parquet", columns=["ik14", "smiles_sf", "split"])
    mz = man.read_npz(v2_pack / "molecules.npz", keys=["mol_key", "formula_id", "split", "formula_table"])
    n_mol = len(mt)
    assert n_mol == len(mz["mol_key"]) and np.array_equal(mt["split"].to_numpy(), mz["split"].astype(np.int64))
    v2_manifest = man.read_json(v2_pack / "manifest.json")
    rep["v2_pack_manifest"] = {k: v2_manifest.get(k) for k in ("pack_version", "counts", "overlap_asserts_train_vs_val",
                                                               "files", "slates_drawn", "ban")}
    n_take = n_mol if max_molecules is None else min(n_mol, max_molecules)
    log(f"  {n_mol:,} molecules ({int((mt['split'] == 1).sum()):,} val); chemistry of {n_take:,}")
    t = time.time()
    chem_m = C.ChemTable(C.parallel_chem(mt["smiles_sf"].astype(str).tolist()[:n_take], processes=n_proc))
    if n_take < n_mol:  # smoke builds: the rest have no chemistry and no relatives
        pad = C.ChemTable([None] * (n_mol - n_take))
        for k in chem_m.fp:
            chem_m.fp[k] = np.concatenate([chem_m.fp[k], pad.fp[k]])
        chem_m.ok = np.concatenate([chem_m.ok, pad.ok])
        chem_m.ik14 = np.concatenate([chem_m.ik14, pad.ik14])
        chem_m.mass = np.concatenate([chem_m.mass, pad.mass])
        chem_m.elem = np.concatenate([chem_m.elem, pad.elem])
    rep["molecule_chemistry"] = {"seconds": round(time.time() - t, 1), "unreadable": int((~chem_m.ok[:n_take]).sum())}
    pack_ik = mt["ik14"].astype(str).to_numpy()
    rd_ik = chem_m.ik14.astype(object)
    split = mt["split"].to_numpy().astype(np.int8)
    ik_mismatch = int(sum(1 for a, b in zip(pack_ik[:n_take], rd_ik[:n_take]) if b and a[:14] != b))
    rep["molecule_chemistry"]["pack_vs_rdkit_ik14_mismatch"] = ik_mismatch

    log("reference structures and spectra")
    rs = R.RefStructs.load(man, ref_structs)
    ref = R.open_reference(man, reference_dir)
    meta = R.read_reference_meta(man, INPUTS / R.COMBINED_TABLE_NAME)
    rsp = R.RefSpectra(ref, meta, log=log)
    del meta
    ref_kidx = np.array([rsp.key_index.get(str(k), -1) for k in rs.keys], np.int64)
    n_usable = np.array([len(rsp.positions(k)) if k >= 0 else 0 for k in ref_kidx], np.int64)

    log("relative pool (ban, validation, usable spectrum)")
    is_banned = banned_mask([rs.keys, rs.ik14], banned)
    val_names = set(pack_ik[split == 1].tolist()) | {x for x in rd_ik[split == 1].tolist() if x}
    is_val = np.array([(str(k) in val_names) or (str(i) in val_names) for k, i in zip(rs.keys, rs.ik14)], bool)
    readable = np.array([isinstance(s, str) and bool(s) for s in rs.smiles]) & np.isfinite(rs.mass) & (rs.pop > 0)
    allowed = (~is_banned) & (~is_val) & (n_usable > 0) & readable
    rep["pool"] = {"reference_keys": int(len(rs)), "banned": int(is_banned.sum()), "validation_identity": int(is_val.sum()),
                   "no_usable_spectrum": int((n_usable == 0).sum()), "unreadable": int((~readable).sum()),
                   "allowed": int(allowed.sum())}
    log(f"  pool: {json.dumps(rep['pool'])}")

    log("structural search (top 16 strictly non-self)")
    t = time.time()
    ids = np.array([rs.identity_codes(a, b) for a, b in zip(pack_ik, rd_ik)], np.int64)
    rel_rows, rel_t = R.struct_topm(rs, chem_m.fp["fp2"], np.where(chem_m.ok, chem_m.mass, np.nan), ids, allowed,
                                    m=C.N_STORE, threads=n_proc)
    rep["search_seconds"] = round(time.time() - t, 1)
    log(f"  search {rep['search_seconds']} s")

    uniq = np.unique(rel_rows[rel_rows >= 0])
    log(f"  {len(uniq):,} unique relatives; chemistry")
    t = time.time()
    chem_r = C.ChemTable(C.parallel_chem(rs.smiles[uniq].astype(str).tolist(), processes=n_proc))
    rep["relative_chemistry_seconds"] = round(time.time() - t, 1)
    rel_of_row = np.full(len(rs), -1, np.int64)
    rel_of_row[uniq] = np.arange(len(uniq))
    rel_idx = np.where(rel_rows >= 0, rel_of_row[np.maximum(rel_rows, 0)], -1).astype(np.int32)
    # the analogue-table Tanimoto must equal the recomputed r2 Tanimoto (same stripped SMILES, same generator)
    mi, si = np.nonzero(rel_idx >= 0)
    T4 = C.pair_tanimotos(chem_m, mi, chem_r, rel_idx[mi, si])
    t_diff = float(np.max(np.abs(T4[:, 1] - rel_t[mi, si]))) if len(mi) else 0.0
    rel_T = np.zeros((n_mol, C.N_STORE, C.N_T), np.float16)
    rel_T[mi, si] = T4.astype(np.float16)
    rep["t_r2_recompute_max_abs_diff"] = t_diff

    log("relative spectra (representative positive and negative)")
    t = time.time()
    rspecs: list[dict] = []
    sp_pos = np.full(len(uniq), -1, np.int32)
    sp_neg = np.full(len(uniq), -1, np.int32)
    nspec = np.zeros(len(uniq), np.int32)
    e180 = np.zeros(len(uniq), bool)
    for j, row in enumerate(uniq):
        k = int(ref_kidx[row])
        nspec[j] = rsp.n_visible(k)
        e180[j] = rsp.e180_only(k)
        for sgn, arr in ((1, sp_pos), (-1, sp_neg)):
            p = rsp.representative(k, sgn)
            if p >= 0:
                arr[j] = len(rspecs)
                rspecs.append(rsp.record(p))
    rep["relative_spectra"] = {"seconds": round(time.time() - t, 1), "n_spectra": len(rspecs),
                               "relatives_with_pos": int((sp_pos >= 0).sum()), "relatives_with_neg": int((sp_neg >= 0).sum()),
                               "relatives_e180_only": int(e180.sum()), "relatives": int(len(uniq))}

    log("leakage asserts")
    rel_keys = rs.keys[uniq].astype(str)
    rel_ik = rs.ik14[uniq].astype(str)
    b14 = {b[:14] for b in banned}
    rel_banned = np.array([(k in banned) or (k[:14] in b14) or (i in banned) or (i != "" and i[:14] in b14)
                           for k, i in zip(rel_keys, rel_ik)], bool)
    rel_val = np.array([(k in val_names) or (i in val_names) for k, i in zip(rel_keys, rel_ik)], bool)
    has = rel_idx >= 0
    tr = (split == 0)[:, None] & has
    va = (split == 1)[:, None] & has
    rid = np.maximum(rel_idx, 0)
    self_viol = int(sum(1 for i, s in zip(mi, si)
                        if rel_keys[rel_idx[i, s]] in (pack_ik[i], rd_ik[i]) or rel_ik[rel_idx[i, s]] in (pack_ik[i], rd_ik[i])))
    asserts = {"train_rel_ban_overlap": int((tr & rel_banned[rid]).sum()),
               "train_rel_val_overlap": int((tr & rel_val[rid]).sum()),
               "val_rel_ban_overlap": int((va & rel_banned[rid]).sum()),
               "val_rel_val_overlap": int((va & rel_val[rid]).sum()),
               "nonself_violations": self_viol,
               "relatives_below_tmin": int((has & (rel_t < C.STRUCT_MIN_T - 1e-12)).sum()),
               "relatives_outside_window": int((has & (np.abs(chem_m.mass[:, None] - chem_r.mass[rid]) > C.STRUCT_WINDOW_DA + 1e-6)).sum())}
    rep["leakage_asserts"] = asserts
    for k, v in asserts.items():
        assert v == 0, (k, v)

    n_has = has.sum(1)
    rep["relatives"] = {"frac_molecules_with_ge1": float((n_has > 0).mean()), "mean_per_molecule": float(n_has.mean()),
                        "frac_at_16": float((n_has == C.N_STORE).mean()),
                        "frac_train_with_ge8": float((n_has[split == 0] >= C.M_REL).mean()),
                        "mean_T_r2_first": float(rel_t[n_has > 0, 0].mean()) if (n_has > 0).any() else None,
                        "frac_pairs_rel_e180_only": float(e180[rel_idx[has]].mean()) if has.any() else None}

    log("writing the pack")
    idh_m = np.array([[C.h64(a[:14]) if a else 0, C.h64(b) if b else C.h64(a[:14])] for a, b in zip(pack_ik, rd_ik)], np.int64)
    idh_r = np.array([[C.h64(k[:14]), C.h64(i) if i else C.h64(k[:14])] for k, i in zip(rel_keys, rel_ik)], np.int64)
    an = {"mol_split": split, "mol_formula": mz["formula_id"].astype(np.int32), "mol_key": mz["mol_key"].astype(np.int64),
          "mol_mass": chem_m.mass, "mol_elem": chem_m.elem, "mol_idh": idh_m, "mol_ok": chem_m.ok,
          "rel_idx": rel_idx, "rel_T": rel_T, "rel_mass": chem_r.mass, "rel_elem": chem_r.elem, "rel_idh": idh_r,
          "rel_nspec": nspec, "rel_e180": e180, "rel_sp_pos": sp_pos, "rel_sp_neg": sp_neg,
          "rel_ref_row": uniq.astype(np.int32), "formula_table": mz["formula_table"].astype(str)}
    np.savez(pack_dir / "anacross.npz", **an)
    np.savez(pack_dir / "rel_spectra.npz", **C.pack_spectra(rspecs))
    copies = {}
    for f in COPY_FILES:
        src = man.record(v2_pack / f, "copied")
        shutil.copyfile(src, pack_dir / f)
        a, b = sha256_file(src), sha256_file(pack_dir / f)
        assert a == b
        copies[f] = {"sha256": a, "bytes": (pack_dir / f).stat().st_size}
    rep["copied_from_v2"] = copies
    om = man.to_json()
    assert om["n_locked_paths_opened"] == 0
    rep["opened_path_manifest"] = om
    rep["n_locked_paths_opened"] = om["n_locked_paths_opened"]
    rep["build_seconds"] = round(time.time() - t0, 1)
    rep["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest = write_manifest(pack_dir, rep)
    if make_tar:
        log("tarball")
        tb = make_tarball(pack_dir, out_root / f"{PACK_NAME}.tar.gz")
        manifest["tarball"] = tb
        (out_root / "pack_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, default=_json_default))
        assert tb["bytes"] <= MAX_TAR_BYTES, f"tarball {tb['bytes']} > {MAX_TAR_BYTES}"
    log(f"done in {time.time() - t0:.0f} s")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT / "orth_anacross")
    ap.add_argument("--n-proc", type=int, default=14)
    ap.add_argument("--max-molecules", type=int, default=None, help="smoke builds only")
    ap.add_argument("--no-tar", action="store_true")
    ap.add_argument("--ref-structs", type=Path, default=R.ANADIFF_REF_TABLE, help="reference structure table")
    a = ap.parse_args(argv)
    if a.n_proc > 14:
        raise SystemExit("at most 14 processes (shared box)")
    build(a.out, n_proc=a.n_proc, max_molecules=a.max_molecules, make_tar=not a.no_tar, ref_structs=a.ref_structs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
