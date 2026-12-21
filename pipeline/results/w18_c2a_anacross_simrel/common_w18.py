"""Shared pool loaders, strict read-time Manifest, and ExpandedBuilder for Wave 18 Class 2A Exp 3
(`w18-c2a-anacross-simrel`).

Strict locks:
  - is_dev04 == True (folds 0-4) and DEV_DATASETS only.
  - ZERO CASMI, ZERO sealed_1_3, ZERO external_check reads.
  - Strictly excludes self, hide_noref hidden keys, and ALL shortlisted candidate keys / stereo-free ik14s.
"""
from __future__ import annotations

import hashlib
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.evaluation import dev04_cube as DC
from pipeline.evaluation import orthogonal_scorecard as OS
from pipeline.isomer_rank import REFERENCE_DIR
from pipeline.isomer_rank import analogue as A
from pipeline.orth_anacross import common as C
from pipeline.orth_anacross import retrieval as R
from pipeline.orth_anacross.contexts import Builder
from pipeline.orth_anacross.train import Stores
from pipeline.paths import INPUTS, OUT

PROTON_MASS = 1.007276466812

ASSET_DIR = INPUTS / "orth_anacross"
REF_STRUCTS = ASSET_DIR / "ref_structs_v1.parquet"
REF_META = ASSET_DIR / "ref_meta.npz"
METASCI_PATH = INPUTS / "track1_w9g_metasci_timstof" / "metasci_clean.parquet"
EXTLIB_PATH = INPUTS / "w14_t27_extlib_gapfill" / "extlib_gapfill_0iso.parquet"
COCONUT_G2_PATH = INPUTS / "w12_coconut_glacier_parents" / "coconut_glacier_parents.parquet"

CACHE_DIR = OUT / "w18_c2a_anacross_simrel" / "cache"
COCONUT_RS_CACHE = CACHE_DIR / "coconut_ref_structs_v1.parquet"


def log(msg: str) -> None:
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"[{time.strftime('%H:%M:%S')} | {rss_gb:.2f}GB] {msg}", flush=True)


def make_manifest(*, allow_glacier_v2: bool = False) -> R.Manifest:
    roots: list[Path] = [
        REFERENCE_DIR,
        REF_STRUCTS,
        REF_META,
        METASCI_PATH,
        EXTLIB_PATH,
        COCONUT_G2_PATH,
        CACHE_DIR,
        INPUTS / "dev04_cube",
        INPUTS / "evaluation",
        INPUTS / "evaluation_runs",
    ]
    if allow_glacier_v2:
        roots.append(INPUTS / "glacier_v2")
    return R.Manifest(allowed_roots=roots)


def load_dev04_molecules_and_shortlist(
    man: R.Manifest,
    *,
    max_molecules: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read-time filtered dev04 molecules (is_dev04==True, fold in 0..4, DEV_DATASETS) and shortlisted candidates."""
    cube = INPUTS / "dev04_cube"
    ds_list = sorted(DC.DEV_DATASETS)
    mols = man.read_parquet(
        cube / "molecules.parquet",
        filters=[
            ("is_dev04", "==", True),
            ("fold", "in", ["0", "1", "2", "3", "4"]),
            ("dataset", "in", ds_list),
        ],
    ).reset_index(drop=True)
    if max_molecules is not None:
        env_m = mols[mols["dataset"] == "enveda_natural_products"].sort_values("molecule_id").head(max(1, max_molecules - 2))
        tims_m = mols[mols["dataset"] == "timsbench_plant_standards"].sort_values("molecule_id").head(min(2, max_molecules))
        mols = pd.concat([env_m, tims_m], ignore_index=True).head(max_molecules)
    dev_pairs = set(zip(mols["dataset"].astype(str), mols["molecule_id"].astype(str)))
    want_mids = sorted({m for _, m in dev_pairs})
    cands_raw = man.read_parquet(
        cube / "base_candidates.parquet",
        columns=["dataset", "molecule_id", "key", "orig_row", "smiles", "formula_key", "in_shortlist", "is_answer"],
        filters=[
            ("in_shortlist", "==", True),
            ("dataset", "in", ds_list),
            ("molecule_id", "in", want_mids),
        ],
    )
    cands = cands_raw[
        [p in dev_pairs for p in zip(cands_raw["dataset"].astype(str), cands_raw["molecule_id"].astype(str))]
    ].reset_index(drop=True)
    return mols, cands


def load_hides_dev04(
    man: R.Manifest,
    ref,
    mols_by_ds: dict[str, set[str]],
    *,
    mode: str = "noref",
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], frozenset[str]]]:
    """Read hide_{mode}.parquet with read-time molecule_id predicate filtering.
    Returns:
      - hides_pos: {(ds, mid): sorted unique hidden ref spectrum positions}
      - hides_keys: {(ds, mid): frozenset of hidden ref keys (decoded strings)} for leak-free external pool exclusion
    """
    hides_pos: dict[tuple[str, str], np.ndarray] = {}
    hides_keys: dict[tuple[str, str], frozenset[str]] = {}
    ref_keys_str = np.array([k.decode() if isinstance(k, bytes) else str(k) for k in ref.keys], dtype=object)
    spec_key = np.asarray(ref.spectrum_key, np.int64)
    for ds, ids in mols_by_ds.items():
        if not ids:
            continue
        p = INPUTS / "evaluation_runs" / ds / OS.QUERY_TIER / f"hide_{mode}.parquet"
        t = man.read_parquet(
            p,
            columns=["molecule_id", "observation_key"],
            filters=[("molecule_id", "in", sorted(ids))],
        )
        if t.empty:
            continue
        mids = t["molecule_id"].astype(str).to_numpy()
        obs_keys = t["observation_key"].astype(str).tolist()
        pos = ref.spectra_of_observation_keys(obs_keys)
        ok = pos >= 0
        df_ok = pd.DataFrame({"molecule_id": mids[ok], "pos": pos[ok].astype(np.int64)})
        for mid, g in df_ok.groupby("molecule_id", sort=False):
            arr = np.unique(g["pos"].to_numpy(dtype=np.int64))
            hides_pos[(ds, str(mid))] = arr
            k_ids = np.unique(spec_key[arr])
            hides_keys[(ds, str(mid))] = frozenset(str(ref_keys_str[ki]) for ki in k_ids)
    return hides_pos, hides_keys


def load_query_spectra_dev04(
    man: R.Manifest,
    mols_by_ds: dict[str, set[str]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for ds, ids in mols_by_ds.items():
        if not ids:
            continue
        h = OS.DEV_DATASET_HASHES[ds]
        p = INPUTS / "evaluation" / ds / h / "queries" / f"{OS.QUERY_TIER}.parquet"
        q = man.read_parquet(
            p,
            columns=[
                "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
                "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
            ],
            filters=[("molecule_id", "in", sorted(ids))],
        )
        q = q.sort_values(["molecule_id", "spectrum_id"])
        for r in q.itertuples(index=False):
            rec = C.spectrum_record(
                r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz,
                r.adduct, r.ionization_mode, r.collision_energy_ev,
            )
            if len(rec["mz"]):
                out.setdefault((ds, str(r.molecule_id)), []).append(rec)
    return out


# ----------------------------------------------------------------------------- Arm A1: Expanded Real Pool


class ExpandedRefSpectra:
    """Drop-in RefSpectra wrapper augmenting base `Reference` spectra (`0 .. ref.n - 1`) with extra real
    spectra (`ref.n .. ref.n + n_extra - 1`) from `metasci_clean.parquet` and `extlib_gapfill_0iso.parquet`.

    Base spectrum indices match `rsp_base` 1-to-1 so `hide_noref` positions apply identically.
    Extra spectra are always non-e180 (`is_e180=False`) and automatically preferred over e180 by `_choose`.
    """

    def __init__(self, rsp_base: R.RefSpectra, extra_df: pd.DataFrame) -> None:
        self.base = rsp_base
        self.n_base = int(rsp_base.ref.n)
        self.key_index: dict[str, int] = dict(rsp_base.key_index)

        # Validate adducts via exact analogue.monomer_adducts rule
        uniq_add = sorted(set(extra_df["adduct"].dropna().astype(str)))
        ok_a, sign_a, _ = A.monomer_adducts(uniq_add)
        add_sign = {a: (int(s) if ok else 0) for a, ok, s in zip(uniq_add, ok_a, sign_a)}

        extra_recs: list[dict[str, Any]] = []
        extra_by_kidx: dict[int, list[int]] = {}
        extra_sign: list[int] = []
        extra_canonical: list[bool] = []
        extra_ce_kind: list[int] = []
        extra_ce_val: list[float] = []
        extra_ce_known: list[bool] = []
        extra_n_peaks: list[int] = []
        extra_spec_key: list[int] = []
        extra_source: list[str] = []

        for r in extra_df.itertuples(index=False):
            ad = str(r.adduct) if r.adduct is not None else ""
            sg = add_sign.get(ad, 0)
            if sg == 0:
                continue
            mz, it = C.prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, C.MAX_R_PEAKS)
            if len(mz) == 0:
                continue
            k_str = str(r.molecule_key)
            if k_str not in self.key_index:
                self.key_index[k_str] = len(self.key_index)
            kidx = self.key_index[k_str]
            ce_k, ce_v, ce_kn = C.ce_features(r.collision_energy_ev)
            prec = float(r.precursor_mz) if r.precursor_mz is not None and np.isfinite(r.precursor_mz) else 0.0
            pos = self.n_base + len(extra_recs)
            extra_recs.append({
                "mz": mz,
                "int": it,
                "prec_mz": prec,
                "adduct": int(C.adduct_id(ad)),
                "polarity": 1 if sg > 0 else 2,
                "ce_kind": int(ce_k),
                "ce_val": float(ce_v),
                "ce_known": bool(ce_kn),
            })
            extra_by_kidx.setdefault(kidx, []).append(pos)
            extra_sign.append(sg)
            extra_canonical.append((ad == C.CANONICAL_ADDUCT[1]) or (ad == C.CANONICAL_ADDUCT[-1]))
            extra_ce_kind.append(ce_k)
            extra_ce_val.append(ce_v)
            extra_ce_known.append(ce_kn)
            extra_n_peaks.append(len(mz))
            extra_spec_key.append(kidx)
            extra_source.append(str(r.ext_source))

        self.extra_recs = extra_recs
        self.extra_by_kidx = {k: np.asarray(v, np.int64) for k, v in extra_by_kidx.items()}
        self.extra_source = np.asarray(extra_source, dtype=object)
        n_ex = len(extra_recs)

        self.sign = np.concatenate([rsp_base.sign, np.asarray(extra_sign, np.int8)])
        self.is_e180 = np.concatenate([rsp_base.is_e180, np.zeros(n_ex, bool)])
        self.canonical = np.concatenate([rsp_base.canonical, np.asarray(extra_canonical, bool)])
        self.ce_kind = np.concatenate([rsp_base.ce_kind, np.asarray(extra_ce_kind, np.int8)])
        self.ce_val = np.concatenate([rsp_base.ce_val, np.asarray(extra_ce_val, np.float32)])
        self.ce_known = np.concatenate([rsp_base.ce_known, np.asarray(extra_ce_known, bool)])
        self.n_peaks = np.concatenate([rsp_base.n_peaks, np.asarray(extra_n_peaks, np.int64)])
        self.spec_key = np.concatenate([rsp_base.spec_key, np.asarray(extra_spec_key, np.int64)])
        self.n_base_keys = int(len(rsp_base.ref.keys))
        self._rep_cache: dict[tuple[int, int], int] = {}

    def positions(self, kidx: int) -> np.ndarray:
        if kidx < 0:
            return np.zeros(0, np.int64)
        p_base = self.base.positions(kidx) if kidx < self.n_base_keys else np.zeros(0, np.int64)
        p_ext = self.extra_by_kidx.get(kidx)
        if p_ext is None:
            return p_base
        if len(p_base) == 0:
            return p_ext
        return np.concatenate([p_base, p_ext])

    def _choose(self, p: np.ndarray) -> int:
        if not len(p):
            return -1
        ne = p[~self.is_e180[p]]
        p = ne if len(ne) else p
        ca = p[self.canonical[p]]
        p = ca if len(ca) else p
        known = self.ce_known[p]
        if known.any():
            med = float(np.median(self.ce_val[p[known]]))
            dist = np.where(known, np.abs(self.ce_val[p] - med), np.inf)
        else:
            dist = np.zeros(len(p))
        o = np.lexsort((p, -self.n_peaks[p], dist))
        return int(p[o[0]])

    def representative(self, kidx: int, sign: int, hidden: np.ndarray | None = None) -> int:
        p = self.positions(kidx)
        p = p[self.sign[p] == sign]
        if hidden is not None and len(hidden) and len(p):
            vis = ~np.isin(p, hidden)
            if not vis.all():
                return self._choose(p[vis])
        key = (int(kidx), int(sign))
        if key not in self._rep_cache:
            self._rep_cache[key] = self._choose(p)
        return self._rep_cache[key]

    def n_visible(self, kidx: int, hidden: np.ndarray | None = None) -> int:
        p = self.positions(kidx)
        if hidden is not None and len(hidden) and len(p):
            p = p[~np.isin(p, hidden)]
        return int(len(p))

    def e180_only(self, kidx: int, hidden: np.ndarray | None = None) -> bool:
        p = self.positions(kidx)
        if hidden is not None and len(hidden) and len(p):
            p = p[~np.isin(p, hidden)]
        return bool(len(p) and self.is_e180[p].all())

    def record(self, pos: int, top_k: int = C.MAX_R_PEAKS) -> dict[str, Any]:
        if pos < self.n_base:
            return self.base.record(pos, top_k=top_k)
        return self.extra_recs[pos - self.n_base]


def load_real_and_extlib_pools(
    man: R.Manifest,
    *,
    n_proc: int = 6,
) -> dict[str, Any]:
    """Load exact baseline (`combined`) and Arm A1 (`combined ∪ metasci ∪ extlib_gapfill_0iso`) pools."""
    t0 = time.time()
    rs_base = R.RefStructs.load(man, REF_STRUCTS)
    ref = R.open_reference(man, REFERENCE_DIR)
    man.record(REF_META, "npz")
    rsp_base = R.RefSpectra(ref, ref_meta_npz=REF_META, log=lambda *_: None)
    ref_kidx_base = np.array([rsp_base.key_index.get(str(k), -1) for k in rs_base.keys], np.int64)
    n_usable_base = np.diff(np.r_[0, np.cumsum(rsp_base.sign != 0)][rsp_base.key_start])
    readable_base = np.array([isinstance(s, str) and bool(s) for s in rs_base.smiles]) & np.isfinite(rs_base.mass) & (rs_base.pop > 0)
    allowed_base = readable_base & (ref_kidx_base >= 0) & (n_usable_base[np.maximum(ref_kidx_base, 0)] > 0)

    # Read metasci + extlib_gapfill_0iso
    cols = [
        "molecule_key", "normalized_smiles", "inchikey14", "adduct",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
    ]
    df_ms = man.read_parquet(METASCI_PATH, columns=cols)
    df_ms["ext_source"] = "metasci"
    df_ex = man.read_parquet(EXTLIB_PATH, columns=cols)
    df_ex["ext_source"] = "extlib_0iso"
    extra_df = pd.concat([df_ms, df_ex], ignore_index=True)

    rsp_ext = ExpandedRefSpectra(rsp_base, extra_df)

    # Identify new keys in extra_df not already in rs_base.row
    existing_keys = set(rs_base.row.keys())
    extra_first = extra_df.drop_duplicates("molecule_key", keep="first")
    new_df = extra_first[~extra_first["molecule_key"].astype(str).isin(existing_keys)].reset_index(drop=True)
    new_smis = new_df["normalized_smiles"].astype(str).tolist()
    new_keys = new_df["molecule_key"].astype(str).tolist()
    new_recs = C.parallel_chem(new_smis, processes=n_proc, include_smiles=True)

    add_keys, add_smiles, add_ik14, add_mass, add_fp = [], [], [], [], []
    for k, rec in zip(new_keys, new_recs):
        if rec is None:
            continue
        add_keys.append(k)
        add_smiles.append(rec["smiles"])
        add_ik14.append(rec["ik14"])
        add_mass.append(rec["mass"])
        add_fp.append(rec["fp2"])

    if add_keys:
        rs_ext = R.RefStructs(
            keys=np.concatenate([rs_base.keys, np.asarray(add_keys, dtype=object)]),
            smiles=np.concatenate([rs_base.smiles, np.asarray(add_smiles, dtype=object)]),
            ik14=np.concatenate([rs_base.ik14, np.asarray(add_ik14, dtype=object)]),
            mass=np.concatenate([rs_base.mass, np.asarray(add_mass, np.float64)]),
            fp=np.vstack([rs_base.fp, np.asarray(add_fp, np.uint8)]),
        )
    else:
        rs_ext = rs_base

    ref_kidx_ext = np.array([rsp_ext.key_index.get(str(k), -1) for k in rs_ext.keys], np.int64)
    n_base_usable_by_kidx = np.diff(np.r_[0, np.cumsum(rsp_base.sign != 0)][rsp_base.key_start])
    n_usable_ext = np.zeros(len(rs_ext), dtype=np.int64)
    for i, k in enumerate(ref_kidx_ext):
        if k < 0:
            continue
        cnt = int(n_base_usable_by_kidx[k]) if k < rsp_ext.n_base_keys else 0
        p_ex = rsp_ext.extra_by_kidx.get(int(k))
        if p_ex is not None:
            cnt += len(p_ex)
        n_usable_ext[i] = cnt
    readable_ext = np.array([isinstance(s, str) and bool(s) for s in rs_ext.smiles]) & np.isfinite(rs_ext.mass) & (rs_ext.pop > 0)
    allowed_ext = readable_ext & (ref_kidx_ext >= 0) & (n_usable_ext > 0)

    # Track how many base keys were upgraded from e180-only -> real, or gained missing polarity
    extra_key_set = set(extra_first["molecule_key"].astype(str))
    n_base_keys_in_ext = int(len(existing_keys & extra_key_set))
    log(
        f"Pools loaded in {time.time() - t0:.1f}s: "
        f"base={int(allowed_base.sum()):,}/{len(rs_base):,} | "
        f"ext={int(allowed_ext.sum()):,}/{len(rs_ext):,} "
        f"(+{len(add_keys):,} new structs, {n_base_keys_in_ext:,} existing keys augmented, "
        f"+{len(rsp_ext.extra_recs):,} usable extra real spectra)"
    )
    return {
        "ref": ref,
        "rs_base": rs_base,
        "rsp_base": rsp_base,
        "ref_kidx_base": ref_kidx_base,
        "allowed_base": allowed_base,
        "rs_ext": rs_ext,
        "rsp_ext": rsp_ext,
        "ref_kidx_ext": ref_kidx_ext,
        "allowed_ext": allowed_ext,
        "n_new_ext_structs": len(add_keys),
        "n_extra_usable_spectra": len(rsp_ext.extra_recs),
        "n_existing_keys_augmented": n_base_keys_in_ext,
    }


# ----------------------------------------------------------------------------- Arm A2: COCONUT-839k GLACIER v2 Pool


class CoconutGlacierPool:
    """Stereo-free RefStructs + lazy spectrum loader for the 839,012-row (419,506 pos + 419,506 neg)
    COCONUT 2.0 GLACIER v2 predicted parent store (`coconut_glacier_parents.parquet`).
    """

    def __init__(
        self,
        rs: R.RefStructs,
        allowed: np.ndarray,
        pos_row: np.ndarray,
        neg_row: np.ndarray,
        parquet_path: Path,
    ) -> None:
        self.rs = rs
        self.allowed = allowed
        self.pos_row = pos_row  # row index in coconut_glacier_parents.parquet (-1 if none)
        self.neg_row = neg_row
        self.parquet_path = parquet_path

    @classmethod
    def load(
        cls,
        man: R.Manifest,
        exclude_real_rs: R.RefStructs,
        *,
        n_proc: int = 6,
    ) -> "CoconutGlacierPool":
        t0 = time.time()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        man.record(COCONUT_G2_PATH, "parquet")

        if COCONUT_RS_CACHE.is_file():
            df = man.read_parquet(COCONUT_RS_CACHE)
        else:
            log("Building cached stereo-free RefStructs for COCONUT-839k GLACIER v2 parents (one-time ~40s)...")
            raw = pq.read_table(
                COCONUT_G2_PATH,
                columns=["ik14", "smiles", "exact_mass", "polarity"],
            ).to_pandas()
            raw["row_idx"] = np.arange(len(raw), dtype=np.int64)
            pos_df = raw[raw["polarity"] == "pos"].drop_duplicates("ik14", keep="first")
            neg_df = raw[raw["polarity"] == "neg"].drop_duplicates("ik14", keep="first")
            pos_map = dict(zip(pos_df["ik14"].astype(str), pos_df["row_idx"].to_numpy(np.int64)))
            neg_map = dict(zip(neg_df["ik14"].astype(str), neg_df["row_idx"].to_numpy(np.int64)))
            uniq = raw.drop_duplicates("ik14", keep="first").reset_index(drop=True)
            smis = uniq["smiles"].astype(str).tolist()
            keys = uniq["ik14"].astype(str).tolist()
            recs = C.parallel_chem(smis, processes=n_proc, include_smiles=False)
            out_keys, out_smi, out_ik, out_mass, out_fp, out_pos, out_neg = [], [], [], [], [], [], []
            for k, orig_s, rec in zip(keys, smis, recs):
                if rec is None:
                    continue
                out_keys.append(k)
                out_smi.append(C.strip_smiles(orig_s) if ("@" in orig_s or "/" in orig_s or "\\" in orig_s) else orig_s)
                out_ik.append(rec["ik14"] or k)
                out_mass.append(float(rec["mass"]))
                out_fp.append(bytes(rec["fp2"].tobytes()))
                out_pos.append(int(pos_map.get(k, -1)))
                out_neg.append(int(neg_map.get(k, -1)))
            df = pd.DataFrame({
                "key": out_keys,
                "smiles": out_smi,
                "ik14": out_ik,
                "mass": np.asarray(out_mass, np.float64),
                "fp": out_fp,
                "pos_row": np.asarray(out_pos, np.int64),
                "neg_row": np.asarray(out_neg, np.int64),
            })
            tmp = COCONUT_RS_CACHE.with_suffix(".parquet.tmp")
            df.to_parquet(tmp, index=False)
            os.replace(tmp, COCONUT_RS_CACHE)
            man.record(COCONUT_RS_CACHE, "parquet")
            log(f"Cached COCONUT RefStructs ({len(df):,} rows) in {time.time() - t0:.1f}s -> {COCONUT_RS_CACHE}")

        fp = np.frombuffer(b"".join(df["fp"].tolist()), np.uint8).reshape(len(df), C.FP_BYTES)
        rs = R.RefStructs(
            df["key"].astype(str).to_numpy(),
            df["smiles"].to_numpy(),
            df["ik14"].to_numpy(),
            df["mass"].to_numpy(np.float64),
            fp,
        )
        pos_row = df["pos_row"].to_numpy(np.int64)
        neg_row = df["neg_row"].to_numpy(np.int64)

        # Strictly exclude any key or stereo-free ik14 already in the real pool (zero duplication!)
        real_names = set(exclude_real_rs.id_space.keys())
        in_real = np.array(
            [(str(k) in real_names) or (bool(ik) and str(ik) in real_names) for k, ik in zip(rs.keys, rs.ik14)],
            dtype=bool,
        )
        readable = np.array([isinstance(s, str) and bool(s) for s in rs.smiles]) & np.isfinite(rs.mass) & (rs.pop > 0)
        has_spec = (pos_row >= 0) | (neg_row >= 0)
        allowed = readable & has_spec & (~in_real)
        log(
            f"COCONUT GLACIER v2 pool ready in {time.time() - t0:.1f}s: "
            f"{int(allowed.sum()):,}/{len(rs):,} allowed ({int(in_real.sum()):,} overlapped real pool excluded)"
        )
        return cls(rs, allowed, pos_row, neg_row, COCONUT_G2_PATH)

    def load_spectra_records(
        self,
        coco_rows: Sequence[int],
        *,
        top_k: int = C.MAX_R_PEAKS,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        """Lazy-load top-k spectrum records ONLY for the requested COCONUT RefStructs row indices.
        Returns {(coco_rs_row, pol_sign [+1/-1]): spectrum_record_dict}.
        """
        want_pidx: dict[int, tuple[int, int]] = {}  # parquet_row -> (coco_rs_row, sign)
        for r in sorted(set(int(x) for x in coco_rows)):
            pr = int(self.pos_row[r])
            nr = int(self.neg_row[r])
            if pr >= 0:
                want_pidx[pr] = (r, 1)
            if nr >= 0:
                want_pidx[nr] = (r, -1)
        if not want_pidx:
            return {}

        want_sorted = sorted(want_pidx.keys())
        pf = pq.ParquetFile(self.parquet_path)
        out: dict[tuple[int, int], dict[str, Any]] = {}
        ce_k, ce_v, ce_kn = C.ce_features([20.0, 40.0, 60.0])  # merge204060 stepped timsTOF
        add_pos = C.adduct_id("[M+H]+")
        add_neg = C.adduct_id("[M-H]-")

        ptr = 0
        row_off = 0
        n_want = len(want_sorted)
        for rg_i in range(pf.num_row_groups):
            rg_n = pf.metadata.row_group(rg_i).num_rows
            rg_end = row_off + rg_n
            if ptr >= n_want:
                break
            if want_sorted[ptr] >= rg_end:
                row_off = rg_end
                continue
            # Collect local indices in this row group
            loc_idx = []
            while ptr < n_want and want_sorted[ptr] < rg_end:
                loc_idx.append(want_sorted[ptr] - row_off)
                ptr += 1
            tbl = pf.read_row_group(rg_i, columns=["exact_mass", "polarity", "mz", "inten"])
            sub = tbl.take(pa.array(loc_idx, type=pa.int64()))
            masses = sub.column("exact_mass").to_pylist()
            pols = sub.column("polarity").to_pylist()
            mzs = sub.column("mz").to_pylist()
            its = sub.column("inten").to_pylist()
            for li, m_ex, pol_s, mz_l, it_l in zip(loc_idx, masses, pols, mzs, its):
                p_row = row_off + li
                cr, sg = want_pidx[p_row]
                pm, pi = C.prep_peaks(mz_l, it_l, top_k)
                if len(pm) == 0:
                    continue
                em = float(m_ex) if m_ex is not None and np.isfinite(m_ex) else float(self.rs.mass[cr])
                prec = (em + PROTON_MASS) if sg > 0 else max(0.0, em - PROTON_MASS)
                out[(cr, sg)] = {
                    "mz": pm,
                    "int": pi,
                    "prec_mz": float(prec),
                    "adduct": int(add_pos if sg > 0 else add_neg),
                    "polarity": 1 if sg > 0 else 2,
                    "ce_kind": int(ce_k),
                    "ce_val": float(ce_v),
                    "ce_known": bool(ce_kn),
                }
            row_off = rg_end
        return out


# ----------------------------------------------------------------------------- Arm A2: Hybrid Real + COCONUT Builder


class HybridRealCoconutBuilder(Builder):
    """Builder supporting Arm A2 policies combining Real (`combined ∪ metasci ∪ extlib`) + COCONUT-839k GLACIER v2
    predicted relatives:
      - `backfill_only_missing`: fill up to M_REL=8 with COCONUT ONLY when n_real == 0.
      - `backfill_below_t060`: if max_T_real >= 0.60 and n_real >= 8 -> real only; if max_T_real >= 0.60 and n_real < 8 ->
        keep real first then backfill empty slots with COCONUT; if max_T_real < 0.60 -> merge real ∪ COCONUT by Tanimoto
        (top M_REL=8, breaking ties in favor of real) so strong COCONUT neighbors (e.g. T=0.75) aren't buried behind
        weak T=0.38 real relatives!
      - `backfill_slots_only`: always keep all real relatives first (up to 8), backfill ONLY remaining empty slots (< 8)
        with COCONUT.
      - `union_top8`: take top M_REL=8 by Morgan r2 Tanimoto across real ∪ COCONUT (real wins ties).
    """

    VALID_POLICIES = ("backfill_only_missing", "backfill_below_t060", "backfill_slots_only", "union_top8")

    def __init__(
        self,
        rs_real: R.RefStructs,
        rsp_real: ExpandedRefSpectra | R.RefSpectra,
        ref_kidx_real: np.ndarray,
        allowed_real: np.ndarray,
        coco: CoconutGlacierPool,
        node_chem: C.ChemTable,
        node_smiles: np.ndarray,
        n_proc: int,
        *,
        policy: str = "backfill_below_t060",
        coco_is_e180: bool = False,
        coco_nspec: int = 2,
    ) -> None:
        if policy not in self.VALID_POLICIES:
            raise ValueError(f"Unknown policy {policy!r}; expected one of {self.VALID_POLICIES}")
        super().__init__(rs_real, rsp_real, ref_kidx_real, allowed_real, node_chem, node_smiles, n_proc)
        self.coco = coco
        self.policy = policy
        self.coco_is_e180 = bool(coco_is_e180)
        self.coco_nspec = int(coco_nspec)
        self.search_cache_coco: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        # rel_rows entries: (is_coco: bool, row_in_rs: int, pos_spec: int, neg_spec: int, nspec: int, e180: bool)
        # Note: for real entries, (False, rs_row, sp_pos, sp_neg, ns, e); for coco entries, (True, coco_row, 1/0, 1/0, ns, e)
        self.rel_of: dict[tuple, int] = {}
        self.rel_rows: list[tuple] = []

    def _search_coco(self, nodes: Sequence[int], excl_names: frozenset) -> tuple[np.ndarray, np.ndarray]:
        key = (tuple(nodes), excl_names)
        if key not in self.search_cache_coco:
            t = time.time()
            allowed = self.coco.allowed.copy()
            allowed[self.coco.rs.rows_of_names(excl_names)] = False
            nodes_a = np.asarray(nodes, np.int64)
            ids = np.array([self.coco.rs.identity_codes(self.nc.ik14[n]) for n in nodes_a], np.int64).reshape(
                len(nodes_a), -1
            )
            mass = np.where(self.nc.ok[nodes_a], self.nc.mass[nodes_a], np.nan)
            rows, tt = R.struct_topm(
                self.coco.rs, self.nc.fp["fp2"][nodes_a], mass, ids, allowed, m=C.N_STORE, threads=self.n_proc
            )
            self.search_cache_coco[key] = (rows, tt)
            self.search_seconds += time.time() - t
        return self.search_cache_coco[key]

    def _resolve_real_entry(self, rs_row: int, hidden: np.ndarray | None) -> int:
        k = int(self.ref_kidx[rs_row])
        if hidden is None:
            if k not in self.rep_cache:
                self.rep_cache[k] = (
                    self.rsp.representative(k, 1),
                    self.rsp.representative(k, -1),
                    self.rsp.n_visible(k),
                    self.rsp.e180_only(k),
                )
            sp, sn, ns, e = self.rep_cache[k]
        else:
            sp = self.rsp.representative(k, 1, hidden)
            sn = self.rsp.representative(k, -1, hidden)
            ns = self.rsp.n_visible(k, hidden)
            e = self.rsp.e180_only(k, hidden)
        if sp < 0 and sn < 0:
            return -1
        t = (False, int(rs_row), int(sp), int(sn), int(ns), bool(e))
        if t not in self.rel_of:
            self.rel_of[t] = len(self.rel_rows)
            self.rel_rows.append(t)
        return self.rel_of[t]

    def _resolve_coco_entry(self, coco_row: int) -> int:
        has_p = 1 if self.coco.pos_row[coco_row] >= 0 else -1
        has_n = 1 if self.coco.neg_row[coco_row] >= 0 else -1
        if has_p < 0 and has_n < 0:
            return -1
        t = (True, int(coco_row), has_p, has_n, self.coco_nspec, self.coco_is_e180)
        if t not in self.rel_of:
            self.rel_of[t] = len(self.rel_rows)
            self.rel_rows.append(t)
        return self.rel_of[t]

    def cand_rows_for(self, nodes: Sequence[int], excl_names: frozenset, hidden: np.ndarray) -> list[int]:
        rows_r, tt_r = self._search(nodes, excl_names)
        rows_c, tt_c = self._search_coco(nodes, excl_names)
        hid_k = set(np.unique(self.rsp.spec_key[hidden]).tolist()) if len(hidden) else set()
        out = []
        for i, n in enumerate(nodes):
            valid_r = rows_r[i] >= 0
            rr = rows_r[i][valid_r]
            tr = tt_r[i][valid_r]
            valid_c = rows_c[i] >= 0
            rc = rows_c[i][valid_c]
            tc = tt_c[i][valid_c]

            affected = bool(hid_k) and any(int(self.ref_kidx[r]) in hid_k for r in rr)
            bkey = (int(n), excl_names)
            if not affected and bkey in self.base_rows:
                out.append(self.base_rows[bkey])
                continue

            # Resolve visible real relatives
            real_pairs: list[tuple[float, int]] = []
            for r_val, t_val in zip(rr, tr):
                e = self._resolve_real_entry(int(r_val), hidden if affected else None)
                if e >= 0:
                    real_pairs.append((float(t_val), e))
            n_real = len(real_pairs)
            max_t_real = real_pairs[0][0] if n_real else 0.0

            coco_pairs: list[tuple[float, int]] = []
            for c_val, t_val in zip(rc, tc):
                e = self._resolve_coco_entry(int(c_val))
                if e >= 0:
                    coco_pairs.append((float(t_val), e))

            rel: list[int]
            if self.policy == "backfill_only_missing":
                if n_real == 0:
                    rel = [e for _, e in coco_pairs[: C.M_REL]]
                else:
                    rel = [e for _, e in real_pairs[: C.M_REL]]
            elif self.policy == "backfill_slots_only":
                rel = [e for _, e in real_pairs[: C.M_REL]]
                if len(rel) < C.M_REL:
                    rel += [e for _, e in coco_pairs[: C.M_REL - len(rel)]]
            elif self.policy == "backfill_below_t060":
                if max_t_real >= 0.60:
                    rel = [e for _, e in real_pairs[: C.M_REL]]
                    if len(rel) < C.M_REL:
                        rel += [e for _, e in coco_pairs[: C.M_REL - len(rel)]]
                else:
                    merged = [(t, 0, idx, e) for idx, (t, e) in enumerate(real_pairs)] + [
                        (t, 1, idx, e) for idx, (t, e) in enumerate(coco_pairs)
                    ]
                    merged.sort(key=lambda x: (-x[0], x[1], x[2]))
                    rel = [x[3] for x in merged[: C.M_REL]]
            else:  # union_top8
                merged = [(t, 0, idx, e) for idx, (t, e) in enumerate(real_pairs)] + [
                    (t, 1, idx, e) for idx, (t, e) in enumerate(coco_pairs)
                ]
                merged.sort(key=lambda x: (-x[0], x[1], x[2]))
                rel = [x[3] for x in merged[: C.M_REL]]

            cid = len(self.cand_rows)
            self.cand_rows.append((int(n), rel))
            if not affected:
                self.base_rows[bkey] = cid
            out.append(cid)
        return out

    def stores(
        self,
        qspecs: list[dict[str, Any]],
        chem_cache: dict[tuple[bool, int], Any] | None = None,
    ) -> tuple[Stores, dict[str, Any]]:
        t0 = time.time()
        # Unique (is_coco, rs_row) structures
        uniq_structs = sorted({(bool(t[0]), int(t[1])) for t in self.rel_rows})
        if chem_cache is None:
            chem_cache = {}
        todo_real = [r for is_c, r in uniq_structs if (not is_c) and ((False, r) not in chem_cache)]
        todo_coco = [r for is_c, r in uniq_structs if is_c and ((True, r) not in chem_cache)]
        if todo_real:
            recs = C.parallel_chem(self.rs.smiles[todo_real].astype(str).tolist(), processes=self.n_proc, include_smiles=False)
            for r, rec in zip(todo_real, recs):
                chem_cache[(False, r)] = rec
        if todo_coco:
            recs = C.parallel_chem(
                self.coco.rs.smiles[todo_coco].astype(str).tolist(), processes=self.n_proc, include_smiles=False
            )
            for r, rec in zip(todo_coco, recs):
                chem_cache[(True, r)] = rec
        rchem = C.ChemTable([chem_cache[k] for k in uniq_structs])
        chem_s = time.time() - t0
        spos = {k: i for i, k in enumerate(uniq_structs)}

        # Pack relative spectra: real spectra + lazy-loaded COCONUT spectra
        real_positions = sorted({p for t_ in self.rel_rows if not t_[0] for p in (t_[2], t_[3]) if p >= 0})
        coco_rows_needed = sorted({int(t_[1]) for t_ in self.rel_rows if t_[0]})
        coco_recs = self.coco.load_spectra_records(coco_rows_needed, top_k=C.MAX_R_PEAKS)

        spec_list: list[dict[str, Any]] = []
        real_ppos: dict[int, int] = {}
        for p in real_positions:
            real_ppos[p] = len(spec_list)
            spec_list.append(self.rsp.record(p))
        coco_ppos: dict[tuple[int, int], int] = {}
        for cr in coco_rows_needed:
            for sg in (1, -1):
                rec = coco_recs.get((cr, sg))
                if rec is not None:
                    coco_ppos[(cr, sg)] = len(spec_list)
                    spec_list.append(rec)
        rspec = C.pack_spectra(spec_list) if spec_list else C.pack_spectra([])

        nr = len(self.rel_rows)
        ri = np.array([spos[(bool(t_[0]), int(t_[1]))] for t_ in self.rel_rows], np.int64) if nr else np.zeros(0, np.int64)
        keys = np.array(
            [str(self.coco.rs.keys[t_[1]] if t_[0] else self.rs.keys[t_[1]]) for t_ in self.rel_rows],
            dtype=object,
        ) if nr else np.zeros(0, dtype=object)
        iks = np.array(
            [str(self.coco.rs.ik14[t_[1]] if t_[0] else self.rs.ik14[t_[1]]) for t_ in self.rel_rows],
            dtype=object,
        ) if nr else np.zeros(0, dtype=object)
        sp_pos = np.array(
            [coco_ppos.get((int(t_[1]), 1), -1) if t_[0] else real_ppos.get(int(t_[2]), -1) for t_ in self.rel_rows],
            np.int32,
        ) if nr else np.zeros(0, np.int32)
        sp_neg = np.array(
            [coco_ppos.get((int(t_[1]), -1), -1) if t_[0] else real_ppos.get(int(t_[3]), -1) for t_ in self.rel_rows],
            np.int32,
        ) if nr else np.zeros(0, np.int32)
        is_coco_arr = np.array([bool(t_[0]) for t_ in self.rel_rows], bool) if nr else np.zeros(0, bool)

        rel = {
            "mass": rchem.mass[ri],
            "elem": rchem.elem[ri],
            "idh": np.array(
                [[C.h64(k[:14]), C.h64(i) if i else C.h64(k[:14])] for k, i in zip(keys, iks)], np.int64
            ).reshape(nr, 2),
            "nspec": np.array([t_[4] for t_ in self.rel_rows], np.int32),
            "e180": np.array([t_[5] for t_ in self.rel_rows], bool),
            "sp_pos": sp_pos,
            "sp_neg": sp_neg,
        }
        nc = len(self.cand_rows)
        nodes = np.array([c[0] for c in self.cand_rows], np.int64)
        rel_idx = np.full((nc, C.N_STORE), -1, np.int32)
        for i, (_, rl) in enumerate(self.cand_rows):
            rel_idx[i, : len(rl)] = rl[: C.N_STORE]
        mi, si = np.nonzero(rel_idx >= 0)
        rel_T = np.zeros((nc, C.N_STORE, C.N_T), np.float16)
        if len(mi):
            rel_T[mi, si] = C.pair_tanimotos(self.nc, nodes[mi], rchem, ri[rel_idx[mi, si]]).astype(np.float16)
        cand = {
            "key": self.node_key[nodes],
            "mass": np.where(self.nc.ok[nodes], self.nc.mass[nodes], np.nan),
            "elem": self.nc.elem[nodes],
            "idh": np.array(
                [[C.h64(self.nc.ik14[n]) if self.nc.ik14[n] else self.node_key[n]] * 2 for n in nodes], np.int64
            ).reshape(nc, 2),
            "rel_idx": rel_idx,
            "rel_T": rel_T,
        }
        q = C.pack_spectra(qspecs)
        self._last_rel_is_coco = is_coco_arr
        info = {
            "policy": self.policy,
            "n_relative_entries": nr,
            "n_relative_entries_coco": int(is_coco_arr.sum()),
            "n_relative_entries_real": int((~is_coco_arr).sum()),
            "n_relative_structures": len(uniq_structs),
            "n_relative_spectra": len(spec_list),
            "n_candidate_rows": nc,
            "relative_chemistry_seconds": round(chem_s, 1),
            "frac_candidate_rows_with_ge1_relative": float((rel_idx[:, 0] >= 0).mean()) if nc else None,
            "mean_relatives_per_candidate_row_capped8": float(np.minimum((rel_idx >= 0).sum(1), C.M_REL).mean()) if nc else None,
        }
        return Stores(q, rspec, rel, cand), info
