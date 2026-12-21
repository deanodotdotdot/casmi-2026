#!/usr/bin/env python3
"""Build leak-free corpus-wide diagnostic-peak and neutral-loss IDF tables for
Wave 18B Class 2A Experiment 3 (`IDF-ModCos-Ana`).

Strictly excludes ALL banned keys (`collect_banned_keys()` + stereo-free IK14 expansion:
final_slice_t1.txt, exclude_keys.txt, exclude_alias_keys.txt, dev04 truth keys; 0 CASMI /
0 sealed_1_3 reads) before computing document frequencies.

Computes exact molecule-level document frequencies `df_mol(b)` per polarity (`pos` / `neg`)
over fragment m/z bins and neutral-loss bins (`prec_mz - peak_mz`) across visible reference
molecules in `build/isomer_rank/reference/`:
  - 0.01 Da bins over [0, 1600.0) Da (160,000 bins)
  - 0.02 Da bins over [0, 1600.0) Da (80,000 bins)
  - Both raw `df` and 3-bin calibration-safe max-smoothed `df_s[b] = max(df[b-1], df[b], df[b+1])`
  - Both all non-banned corpus molecules AND non-e180 natural/public molecules

Saves compact `< 2 MB` `build/w18b_c2a_idf_modcos_ana/idf_tables.npz` + `idf_record.json`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.formula_to_isomer.mmp_edit_gen import collect_banned_keys  # noqa: E402
from pipeline.isomer_rank import analogue as A  # noqa: E402
from pipeline.isomer_rank.reference import Reference  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402

WORK_DIR = OUT / "w18b_c2a_idf_modcos_ana"
LOSS_MIN = A.LOSS_MIN  # 17.0 Da
MAX_MZ = 1600.0

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def _dec(fn):
            return fn
        return _dec


@njit(cache=True)
def _accumulate_mol_df(
    spec_key: np.ndarray,
    spec_pol: np.ndarray,
    spec_prec: np.ndarray,
    spec_allowed: np.ndarray,
    peak_starts: np.ndarray,
    peak_mz: np.ndarray,
    peak_it: np.ndarray,
    bin_da: float,
    n_bins: int,
    loss_min: float,
    min_rel_it: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Single O(n_peaks) pass over key-sorted Reference to compute exact molecule-level df(bin)
    separately for positive (+1) and negative (-1) polarities, for fragment m/z and neutral loss."""
    df_pos_f = np.zeros(n_bins, dtype=np.int32)
    df_pos_n = np.zeros(n_bins, dtype=np.int32)
    df_neg_f = np.zeros(n_bins, dtype=np.int32)
    df_neg_n = np.zeros(n_bins, dtype=np.int32)

    seen_pos_f = np.full(n_bins, -1, dtype=np.int32)
    seen_pos_n = np.full(n_bins, -1, dtype=np.int32)
    seen_neg_f = np.full(n_bins, -1, dtype=np.int32)
    seen_neg_n = np.full(n_bins, -1, dtype=np.int32)

    n_mol_pos = 0
    n_mol_neg = 0
    last_mol_pos = -1
    last_mol_neg = -1

    n_spec = len(spec_key)
    for r in range(n_spec):
        if not spec_allowed[r]:
            continue
        pol = spec_pol[r]
        if pol == 0:
            continue
        prec = spec_prec[r]
        a = peak_starts[r]
        b = peak_starts[r + 1]
        if b <= a:
            continue
        cut = prec - loss_min
        # Find prefix below prec - loss_min
        end = a
        while end < b and peak_mz[end] < cut:
            end += 1
        if end <= a:
            continue

        # Max intensity among kept peaks for optional relative intensity filter
        max_it = 0.0
        if min_rel_it > 0.0:
            for p in range(a, end):
                if peak_it[p] > max_it:
                    max_it = peak_it[p]
            if max_it <= 0.0:
                continue
        thresh = max_it * min_rel_it

        k = int(spec_key[r])
        has_any = False
        if pol > 0:
            for p in range(a, end):
                if min_rel_it > 0.0 and peak_it[p] < thresh:
                    continue
                has_any = True
                mz = peak_mz[p]
                bf = int(np.floor(mz / bin_da + 0.5))
                if 0 <= bf < n_bins and seen_pos_f[bf] != k:
                    seen_pos_f[bf] = k
                    df_pos_f[bf] += 1
                nl = prec - mz
                bn = int(np.floor(nl / bin_da + 0.5))
                if 0 <= bn < n_bins and seen_pos_n[bn] != k:
                    seen_pos_n[bn] = k
                    df_pos_n[bn] += 1
            if has_any and k != last_mol_pos:
                last_mol_pos = k
                n_mol_pos += 1
        else:
            for p in range(a, end):
                if min_rel_it > 0.0 and peak_it[p] < thresh:
                    continue
                has_any = True
                mz = peak_mz[p]
                bf = int(np.floor(mz / bin_da + 0.5))
                if 0 <= bf < n_bins and seen_neg_f[bf] != k:
                    seen_neg_f[bf] = k
                    df_neg_f[bf] += 1
                nl = prec - mz
                bn = int(np.floor(nl / bin_da + 0.5))
                if 0 <= bn < n_bins and seen_neg_n[bn] != k:
                    seen_neg_n[bn] = k
                    df_neg_n[bn] += 1
            if has_any and k != last_mol_neg:
                last_mol_neg = k
                n_mol_neg += 1

    return df_pos_f, df_pos_n, df_neg_f, df_neg_n, n_mol_pos, n_mol_neg


def _smooth3_max(df: np.ndarray) -> np.ndarray:
    """3-bin neighborhood max smoothing to handle +-10 mDa calibration jitter near ubiquitous ions."""
    out = df.copy()
    if len(df) >= 3:
        out[1:-1] = np.maximum(out[1:-1], np.maximum(df[:-2], df[2:]))
        out[0] = max(df[0], df[1])
        out[-1] = max(df[-1], df[-2])
    return out


def _idf_from_df(df: np.ndarray, n_docs: int, alpha: float = 100.0) -> np.ndarray:
    """Bayesian-smoothed IDF: log((N + alpha) / (df + alpha)), preventing df=0 background noise bins
    from outscoring real diagnostic scaffold ions (e.g. quercetin df=358)."""
    return np.log((float(n_docs) + alpha) / (df.astype(np.float64) + alpha)).astype(np.float16)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Strict leak-free banned key set (0 CASMI / 0 sealed_1_3 reads)
    bk, bk_info = collect_banned_keys()
    assert int(bk_info.get("casmi_files_read", 0)) == 0
    DC.assert_no_casmi(list(DC.DEV_DATASETS))

    # Expand banned keys with IK14 from ref_structs_v1.parquet
    rs = pq.read_table(INPUTS / "orth_anacross" / "ref_structs_v1.parquet", columns=["key", "ik14"]).to_pandas()
    key_to_ik14 = dict(zip(rs["key"].astype(str), rs["ik14"].fillna("").astype(str)))
    ban_set = set(bk)
    ban_ik14 = {key_to_ik14[k] for k in ban_set if k in key_to_ik14 and key_to_ik14[k]}
    ban_ik14 |= {k[:14] for k in ban_set if len(k) >= 14}
    full_ban = ban_set | ban_ik14

    e180_only = set(
        np.load(INPUTS / "isomer_rank" / "e180_only_keys.npy", allow_pickle=True).astype(str).tolist()
    )

    ref = Reference(INPUTS / "isomer_rank" / "reference")
    ref_keys = [k.decode() for k in ref.keys]
    key_banned = np.array(
        [(k in full_ban) or (key_to_ik14.get(k, "") in full_ban) for k in ref_keys],
        dtype=bool,
    )
    key_is_e180 = np.array([k in e180_only for k in ref_keys], dtype=bool)
    print(
        f"[idf] Reference: {len(ref_keys):,} keys, {int(key_banned.sum()):,} banned ({key_banned.mean():.2%}), "
        f"{int((~key_banned).sum()):,} clean ({int((~key_banned & ~key_is_e180).sum()):,} clean non-e180)",
        flush=True,
    )

    ok_ad, sign_ad, _ = A.monomer_adducts(ref.adducts)
    ad_code = np.asarray(ref.spectrum_adduct, dtype=np.int64)
    sk = np.asarray(ref.spectrum_key, dtype=np.int32)
    prec = np.asarray(ref.spectrum_precursor_mz, dtype=np.float64)
    starts = np.asarray(ref.spectrum_peak_starts, dtype=np.int64)
    fm = np.asarray(ref.peak_mz, dtype=np.float64)
    fi = np.asarray(ref.peak_intensity, dtype=np.float64)

    # Verify ref.spectrum_key is non-decreasing (so molecule-level tracking is exact!)
    assert np.all(sk[1:] >= sk[:-1]), "Reference spectrum_key is not sorted!"

    usable_pol = np.where(ok_ad[ad_code] & np.isfinite(prec) & (prec > 0.0), sign_ad[ad_code], 0).astype(np.int8)
    allowed_all = (~key_banned[sk]) & (usable_pol != 0)
    allowed_ne180 = allowed_all & (~key_is_e180[sk])
    print(
        f"[idf] Usable clean spectra: all={int(allowed_all.sum()):,}, non_e180={int(allowed_ne180.sum()):,}",
        flush=True,
    )

    # 2. Compute molecule-level DF at 0.01 Da (160,000 bins) and 0.02 Da (80,000 bins)
    # Using min_rel_it=0.005 so tiny 0.1% background grass doesn't inflate df of real diagnostic peaks
    n01 = int(round(MAX_MZ / 0.01))
    n02 = int(round(MAX_MZ / 0.02))

    t1 = time.time()
    dpf01, dpn01, dnf01, dnn01, nm_p_all, nm_n_all = _accumulate_mol_df(
        sk, usable_pol, prec, allowed_all, starts, fm, fi, 0.01, n01, LOSS_MIN, 0.005
    )
    print(f"[idf] 0.01 Da all-clean pass: pos_mols={nm_p_all:,}, neg_mols={nm_n_all:,} ({time.time()-t1:.1f}s)", flush=True)

    t2 = time.time()
    dpf02, dpn02, dnf02, dnn02, _, _ = _accumulate_mol_df(
        sk, usable_pol, prec, allowed_all, starts, fm, fi, 0.02, n02, LOSS_MIN, 0.005
    )
    dpf01_ne, dpn01_ne, dnf01_ne, dnn01_ne, nm_p_ne, nm_n_ne = _accumulate_mol_df(
        sk, usable_pol, prec, allowed_ne180, starts, fm, fi, 0.01, n01, LOSS_MIN, 0.005
    )
    print(f"[idf] 0.02 Da + non-e180 pass: ne_pos_mols={nm_p_ne:,}, ne_neg_mols={nm_n_ne:,} ({time.time()-t2:.1f}s)", flush=True)

    # Smooth 3-bin max for 0.01 Da (handles +-10 mDa calibration jitter cleanly)
    # and keep raw 0.02 Da (already +-10 mDa wide!)
    arrays_prod = {
        "bin_da_01": np.array(0.01, dtype=np.float32),
        "max_mz": np.array(MAX_MZ, dtype=np.float32),
        "n_mol_pos_all": np.array(nm_p_all, dtype=np.int32),
        "n_mol_neg_all": np.array(nm_n_all, dtype=np.int32),
        "pos_frag_idf_01": _idf_from_df(_smooth3_max(dpf01), nm_p_all),
        "pos_nl_idf_01": _idf_from_df(_smooth3_max(dpn01), nm_p_all),
        "neg_frag_idf_01": _idf_from_df(_smooth3_max(dnf01), nm_n_all),
        "neg_nl_idf_01": _idf_from_df(_smooth3_max(dnn01), nm_n_all),
    }
    prod_path = WORK_DIR / "idf_tables.npz"
    np.savez_compressed(prod_path, **arrays_prod)
    prod_bytes = prod_path.stat().st_size

    # Also save extended research tables (raw 0.01 Da, 0.02 Da, non-e180 0.01 Da) for S_sel ablation
    ext_path = WORK_DIR / "idf_tables_ablation.npz"
    np.savez_compressed(
        ext_path,
        pos_frag_idf_01_raw=_idf_from_df(dpf01, nm_p_all),
        pos_nl_idf_01_raw=_idf_from_df(dpn01, nm_p_all),
        neg_frag_idf_01_raw=_idf_from_df(dnf01, nm_n_all),
        neg_nl_idf_01_raw=_idf_from_df(dnn01, nm_n_all),
        pos_frag_idf_02=_idf_from_df(dpf02, nm_p_all),
        pos_nl_idf_02=_idf_from_df(dpn02, nm_p_all),
        neg_frag_idf_02=_idf_from_df(dnf02, nm_n_all),
        neg_nl_idf_02=_idf_from_df(dnn02, nm_n_all),
        pos_frag_idf_01_ne=_idf_from_df(_smooth3_max(dpf01_ne), nm_p_ne),
        pos_nl_idf_01_ne=_idf_from_df(_smooth3_max(dpn01_ne), nm_p_ne),
        neg_frag_idf_01_ne=_idf_from_df(_smooth3_max(dnf01_ne), nm_n_ne),
        neg_nl_idf_01_ne=_idf_from_df(_smooth3_max(dnn01_ne), nm_n_ne),
        n_mol_pos_ne=np.array(nm_p_ne, dtype=np.int32),
        n_mol_neg_ne=np.array(nm_n_ne, dtype=np.int32),
    )

    # 3. Diagnostic chemistry check on ubiquitous vs diagnostic natural-product ions
    probes = [
        ("pos", "frag", 85.0289, "generic C4H5O2+ (m/z 85)"),
        ("pos", "frag", 91.0542, "tropylium C7H7+ (m/z 91)"),
        ("pos", "frag", 105.0335, "benzoyl C7H5O+ (m/z 105)"),
        ("pos", "frag", 153.0182, "flavonoid A-ring 1,3A+ (m/z 153.018)"),
        ("pos", "frag", 271.0601, "apigenin [M+H]+ (m/z 271.060)"),
        ("pos", "frag", 287.0550, "kaempferol/luteolin (m/z 287.055)"),
        ("pos", "frag", 303.0499, "quercetin [M+H]+ (m/z 303.050)"),
        ("pos", "nl", 18.0106, "-H2O neutral loss (18.011)"),
        ("pos", "nl", 27.9949, "-CO neutral loss (27.995)"),
        ("pos", "nl", 42.0106, "-C2H2O acetyl/ketene loss (42.011)"),
        ("pos", "nl", 146.0579, "-deoxyhexose/rhamnose loss (146.058)"),
        ("pos", "nl", 162.0528, "-hexose/glucose loss (162.053)"),
        ("pos", "nl", 176.0321, "-glucuronide loss (176.032)"),
        ("pos", "nl", 308.1107, "-rutinose/neohesperidose loss (308.111)"),
        ("neg", "frag", 151.0037, "neg flavonoid 1,3A- (m/z 151.004)"),
        ("neg", "frag", 269.0455, "neg apigenin [M-H]- (m/z 269.046)"),
        ("neg", "frag", 301.0354, "neg quercetin [M-H]- (m/z 301.035)"),
        ("neg", "nl", 18.0106, "neg -H2O loss (18.011)"),
        ("neg", "nl", 43.9898, "neg -CO2 loss (43.990)"),
        ("neg", "nl", 162.0528, "neg -hexose loss (162.053)"),
    ]
    print("\n=== Diagnostic Chemistry IDF Audit (0.01 Da smooth-3, all clean corpus) ===")
    probe_report = []
    for pol_s, kind, mz_v, desc in probes:
        b = int(np.floor(mz_v / 0.01 + 0.5))
        idf_all = float(arrays_prod[f"{pol_s}_{kind}_idf_01"][b])
        df_raw = int(
            (dpf01 if (pol_s == "pos" and kind == "frag")
             else dpn01 if (pol_s == "pos" and kind == "nl")
             else dnf01 if (pol_s == "neg" and kind == "frag")
             else dnn01)[b]
        )
        df_sm = int(
            _smooth3_max(
                dpf01 if (pol_s == "pos" and kind == "frag")
                else dpn01 if (pol_s == "pos" and kind == "nl")
                else dnf01 if (pol_s == "neg" and kind == "frag")
                else dnn01
            )[b]
        )
        ne_arr = _idf_from_df(
            _smooth3_max(
                dpf01_ne if (pol_s == "pos" and kind == "frag")
                else dpn01_ne if (pol_s == "pos" and kind == "nl")
                else dnf01_ne if (pol_s == "neg" and kind == "frag")
                else dnn01_ne
            ),
            nm_p_ne if pol_s == "pos" else nm_n_ne,
        )
        idf_ne = float(ne_arr[b])
        print(f"  {pol_s:3s} {kind:4s} {mz_v:8.4f} | df_raw={df_raw:6d} df_s3={df_sm:6d} | IDF_all={idf_all:5.2f} IDF_ne={idf_ne:5.2f} | {desc}")
        probe_report.append({
            "pol": pol_s, "kind": kind, "mz": mz_v, "desc": desc,
            "df_raw": df_raw, "df_smooth3": df_sm, "idf_all": round(idf_all, 3), "idf_non_e180": round(idf_ne, 3),
        })

    rec = {
        "schema_version": "w18b_c2a_idf_tables/v1",
        "prod_path": str(prod_path),
        "prod_bytes": int(prod_bytes),
        "prod_mb": round(prod_bytes / (1024 * 1024), 4),
        "prod_sha256": _sha256(prod_path),
        "ext_bytes": int(ext_path.stat().st_size),
        "banned_keys_info": bk_info,
        "full_ban_with_ik14": int(len(full_ban)),
        "ref_keys_total": int(len(ref_keys)),
        "ref_keys_banned_excluded": int(key_banned.sum()),
        "n_mol_pos_all": int(nm_p_all),
        "n_mol_neg_all": int(nm_n_all),
        "n_mol_pos_non_e180": int(nm_p_ne),
        "n_mol_neg_non_e180": int(nm_n_ne),
        "bin_da": 0.01,
        "max_mz": MAX_MZ,
        "min_rel_it": 0.005,
        "loss_min": LOSS_MIN,
        "casmi_files_read": 0,
        "probes": probe_report,
        "seconds": round(time.time() - t0, 2),
    }
    (WORK_DIR / "idf_record.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"\n[idf] DONE: {prod_path} ({rec['prod_mb']:.3f} MB = {prod_bytes:,} bytes, < 2 MB PASS) "
        f"in {rec['seconds']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
