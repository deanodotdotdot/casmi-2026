#!/usr/bin/env python3
"""0-CU Local Packer for Wave 18 Class 2A Exp 4 (`up_to_16` Per-Scan Scoring).

Packs strictly `is_dev04 == True` (folds 0-4, DEV_DATASETS only, ZERO CASMI / external_check):
  1. `up16_shortlist.parquet`: exact 334,208 shortlisted candidate rows (cand_row_idx 0..N-1).
  2. `up16_scans_meta.parquet` & `up16_scans_full.parquet`: all 12,684 `up_to_16` query scans
     with strictly spectrum-side quality features (`P3 blind == 0.0` exact) + `in_up_to_3` flag.
     (`timsbench_plant_standards` uses conditional_adducts parity file + records raw `<null>` audit.)
  3. `anacross_up16.npz` + `anacross_up16_layout.json` + `anacross_up16_meta.parquet`:
     exact `F7-AnaCross` full-shortlist bundle on `up_to_16` spectra (with `scan_global_ids` in
     context layout so per-scan LS potentials `phis[si]` are reconstructed without naive 1/V mean!).

Strict CPU discipline: `nice -n 10`, `n_proc <= 5`, `OMP_NUM_THREADS=1`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from clean.adducts import norm_adduct  # noqa: E402
from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.evaluation import orthogonal_scorecard as OS  # noqa: E402
from pipeline.isomer_rank import REFERENCE_DIR  # noqa: E402
from pipeline.isomer_rank import simulated as SIM  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.orth_anacross import common as C  # noqa: E402
from pipeline.orth_anacross import retrieval as R  # noqa: E402
from pipeline.orth_anacross import scoring as SC  # noqa: E402
from pipeline.orth_anacross.contexts import Builder  # noqa: E402
from pipeline.paths import INPUTS, OUT  # noqa: E402
from pipeline.results.w16_anacross_audit.pack_bundles import (  # noqa: E402
    REF_META,
    REF_STRUCTS,
    compute_recon_digest,
    load_hides_dev04,
    make_manifest,
)

DEFAULT_OUT = OUT / "w18_c2a_full16_w13c1" / "up16_pack"


def log(msg: str) -> None:
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"[{time.strftime('%H:%M:%S')} | {rss_gb:.2f}GB] {msg}", flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_energies(val: Any) -> list[float]:
    if val is None or isinstance(val, bool):
        return []
    if isinstance(val, (list, tuple, np.ndarray)):
        out = []
        for x in val:
            if x is None or isinstance(x, bool):
                continue
            try:
                fx = float(x)
                if math.isfinite(fx) and fx > 0.0:
                    out.append(fx)
            except (TypeError, ValueError):
                continue
        return out
    try:
        fx = float(val)
        return [fx] if (math.isfinite(fx) and fx > 0.0) else []
    except (TypeError, ValueError):
        return []


def _shannon_entropy(intensities: np.ndarray) -> float:
    if len(intensities) == 0:
        return 0.0
    s = float(np.sum(intensities))
    if not math.isfinite(s) or s <= 0.0:
        return 0.0
    p = intensities / s
    p = p[p > 0.0]
    if len(p) == 0:
        return 0.0
    h = float(-np.sum(p * np.log(p)))
    return max(0.0, h) if math.isfinite(h) else 0.0


def _compute_scan_features(
    mzs_raw: Any,
    its_raw: Any,
    prec_mz: float,
    adduct: str,
    ce_raw: Any,
    bpi_raw: Any,
) -> dict[str, Any]:
    """Strictly spectrum-side scan quality & information-content features (P3 blind == 0.0 exact)."""
    mz = np.asarray(mzs_raw if mzs_raw is not None else [], dtype=np.float64)
    it = np.asarray(its_raw if its_raw is not None else [], dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    mz, it = mz[ok], it[ok]
    if len(mz) > 1 and (np.diff(mz) < 0).any():
        o = np.argsort(mz, kind="stable")
        mz, it = mz[o], it[o]

    n_raw = int(len(mz))
    if n_raw > 0:
        it_max = float(it.max())
        rel = it / it_max if it_max > 0 else it
        n_gt1 = int((rel >= 0.01).sum())
        n_gt5 = int((rel >= 0.05).sum())
        tot_it = float(it.sum())
        h_all = _shannon_entropy(it)
        if math.isfinite(prec_mz) and prec_mz > 0.0:
            frag_m = mz <= (prec_mz - 1.5)
        else:
            frag_m = np.ones(n_raw, dtype=bool)
        f_it = it[frag_m]
        f_rel = rel[frag_m]
        n_frag = int(frag_m.sum())
        n_frag_gt1 = int((f_rel >= 0.01).sum())
        n_frag_gt5 = int((f_rel >= 0.05).sum())
        frag_tic = float(f_it.sum() / tot_it) if tot_it > 0.0 else 0.0
        h_frag = _shannon_entropy(f_it)
    else:
        n_gt1 = n_gt5 = n_frag = n_frag_gt1 = n_frag_gt5 = 0
        frag_tic = h_all = h_frag = 0.0

    es = sorted({round(e, 3) for e in _parse_energies(ce_raw)})
    is_null_ce = len(es) == 0
    is_stepped = len(es) > 1
    ce_mean = float(np.mean(es)) if es else -1.0
    ce_min = float(es[0]) if es else -1.0
    ce_max = float(es[-1]) if es else -1.0
    is_extreme_ce = (not is_null_ce) and (not is_stepped) and (ce_min >= 70.0 or ce_max <= 12.0)

    try:
        bpi_v = float(bpi_raw) if bpi_raw is not None else float("nan")
        if not math.isfinite(bpi_v) or bpi_v <= 0.0:
            bpi_v = float("nan")
    except (TypeError, ValueError):
        bpi_v = float("nan")

    gl_comp = SIM.comparable(mz, it, prec_mz, adduct) is not None
    pol = "neg" if str(adduct).endswith("-") else "pos"
    return {
        "polarity": pol,
        "ce_mean": float(ce_mean),
        "ce_min": float(ce_min),
        "ce_max": float(ce_max),
        "n_ce_steps": int(len(es)),
        "is_stepped_ce": bool(is_stepped),
        "is_null_ce": bool(is_null_ce),
        "is_extreme_ce": bool(is_extreme_ce),
        "n_peaks_raw": n_raw,
        "n_peaks_gt1pct": n_gt1,
        "n_peaks_gt5pct": n_gt5,
        "n_frag_peaks": n_frag,
        "n_frag_peaks_gt1pct": n_frag_gt1,
        "n_frag_peaks_gt5pct": n_frag_gt5,
        "frag_tic_frac": float(frag_tic),
        "spectral_entropy": float(h_all),
        "frag_entropy": float(h_frag),
        "n_eff_peaks": float(math.exp(h_all)) if n_raw > 0 else 0.0,
        "n_eff_frag_peaks": float(math.exp(h_frag)) if n_frag > 0 else 0.0,
        "base_peak_intensity": float(bpi_v),
        "glacier_comparable": bool(gl_comp),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-proc", type=int, default=5)
    ap.add_argument("--skip-anacross", action="store_true", default=False)
    args = ap.parse_args()

    n_proc = max(1, min(5, int(args.n_proc)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    man = make_manifest()
    ds_list = sorted(DC.DEV_DATASETS)

    # 1. Load dev04 molecules (strict read-time predicate filter -> ZERO CASMI / external_check!)
    cube = INPUTS / "dev04_cube"
    mols = man.read_parquet(
        cube / "molecules.parquet",
        filters=[
            ("is_dev04", "==", True),
            ("fold", "in", ["0", "1", "2", "3", "4"]),
            ("dataset", "in", ds_list),
        ],
    ).reset_index(drop=True)
    assert set(mols["dataset"].astype(str)) <= set(ds_list)
    mols["mol_idx"] = np.arange(len(mols), dtype=np.int32)
    pair_to_midx = {
        (str(d), str(m)): int(i)
        for d, m, i in zip(mols["dataset"], mols["molecule_id"], mols["mol_idx"])
    }
    dev_pairs = set(pair_to_midx.keys())
    want_mids = sorted({m for _, m in dev_pairs})
    log(f"Loaded {len(mols):,} is_dev04==True molecules across {len(ds_list)} dev datasets")

    # 2. Load shortlisted candidates (exact dev04_cube shortlist, read-time filtered)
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
    del cands_raw
    cands["mol_idx"] = [pair_to_midx[(str(d), str(m))] for d, m in zip(cands["dataset"], cands["molecule_id"])]
    cands["cand_row_idx"] = np.arange(len(cands), dtype=np.int32)
    sl_path = args.out_dir / "up16_shortlist.parquet"
    cands.to_parquet(sl_path, index=False, compression="zstd")
    log(f"Saved {sl_path.name}: {len(cands):,} shortlist rows, {cands['smiles'].nunique():,} unique SMILES, {cands['mol_idx'].nunique():,} mols")

    # 3. Load all 4 up_to_16 query spectra files + in_up_to_3 provenance + timsbench raw audit
    scan_rows_full: list[dict[str, Any]] = []
    scan_rows_meta: list[dict[str, Any]] = []
    tb_raw_audit: dict[str, Any] = {}

    for ds in ds_list:
        h = OS.DEV_DATASET_HASHES[ds]
        ids = sorted(mols.loc[mols["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        qdir = INPUTS / "evaluation" / ds / h / "queries"
        if ds == "timsbench_plant_standards":
            p16 = qdir / "up_to_16_spectra__conditional_adducts.parquet"
            p3 = qdir / "up_to_3_spectra__conditional_adducts.parquet"
            p16_raw = qdir / "up_to_16_spectra.parquet"
            raw_sp = read_spectra(p16_raw, ids, ranker_columns=True)
            tb_raw_audit = {
                "raw_file": str(p16_raw),
                "parity_file": str(p16),
                "read_spectra_raw_counts": raw_sp["counts"],
                "read_spectra_raw_kept": int(len(raw_sp["mol"])),
            }
            log(f"TIMS Bench raw audit: {tb_raw_audit['read_spectra_raw_counts']} (kept={tb_raw_audit['read_spectra_raw_kept']})")
        else:
            p16 = qdir / "up_to_16_spectra.parquet"
            p3 = qdir / "up_to_3_spectra.parquet"

        t3 = man.read_parquet(p3, columns=["molecule_id", "spectrum_id"], filters=[("molecule_id", "in", ids)])
        up3_keys = set(zip(t3["molecule_id"].astype(str), t3["spectrum_id"].astype(str)))

        cols = [
            "molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities",
            "base_peak_intensity", "adduct", "ionization_mode", "instrument_type",
            "precursor_mz", "collision_energy_ev",
        ]
        q16 = man.read_parquet(p16, columns=cols, filters=[("molecule_id", "in", ids)])
        q16 = q16.sort_values(["molecule_id", "spectrum_id"], kind="mergesort").reset_index(drop=True)

        per_mol_ctr: dict[str, int] = {}
        for r in q16.itertuples(index=False):
            mid = str(r.molecule_id)
            sid = str(r.spectrum_id)
            mi = pair_to_midx[(ds, mid)]
            s_idx = per_mol_ctr.get(mid, 0)
            per_mol_ctr[mid] = s_idx + 1
            ad = norm_adduct(r.adduct)
            pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
            feats = _compute_scan_features(
                r.ms2_mzs, r.ms2_normalized_intensities, pmz, ad, r.collision_energy_ev, r.base_peak_intensity
            )
            sgid = len(scan_rows_meta)
            meta_rec = {
                "scan_global_id": int(sgid),
                "dataset": ds,
                "molecule_id": mid,
                "mol_idx": int(mi),
                "scan_idx": int(s_idx),
                "spectrum_id": sid,
                "in_up_to_3": bool((mid, sid) in up3_keys),
                "adduct": ad,
                "ionization_mode": str(r.ionization_mode) if r.ionization_mode is not None else "",
                "instrument_type": str(r.instrument_type) if r.instrument_type is not None else "",
                "precursor_mz": pmz,
                **feats,
            }
            scan_rows_meta.append(meta_rec)
            # Clean/sorted peaks for full parquet
            mz_a = np.asarray(r.ms2_mzs if r.ms2_mzs is not None else [], dtype=np.float64)
            it_a = np.asarray(r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [], dtype=np.float64)
            ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
            mz_a, it_a = mz_a[ok], it_a[ok]
            if len(mz_a) > 1 and (np.diff(mz_a) < 0).any():
                o = np.argsort(mz_a, kind="stable")
                mz_a, it_a = mz_a[o], it_a[o]
            ce_list = _parse_energies(r.collision_energy_ev)
            scan_rows_full.append({
                **meta_rec,
                "ms2_mzs": mz_a.astype(np.float32).tolist(),
                "ms2_normalized_intensities": it_a.astype(np.float32).tolist(),
                "collision_energy_ev": [float(x) for x in ce_list],
            })

    scans_meta_df = pd.DataFrame(scan_rows_meta)
    scans_full_df = pd.DataFrame(scan_rows_full)
    meta_p = args.out_dir / "up16_scans_meta.parquet"
    full_p = args.out_dir / "up16_scans_full.parquet"
    scans_meta_df.to_parquet(meta_p, index=False, compression="zstd")
    scans_full_df.to_parquet(full_p, index=False, compression="zstd")
    log(
        f"Saved {meta_p.name} & {full_p.name}: {len(scans_meta_df):,} scans "
        f"({int(scans_meta_df['in_up_to_3'].sum()):,} in_up_to_3), "
        f"full size={full_p.stat().st_size / 1e6:.2f} MB"
    )

    anacross_info: dict[str, Any] = {}
    if not args.skip_anacross:
        log("Packing F7-AnaCross up_to_16 full-shortlist bundle locally (0 CU, shipped all-relatives, hide_noref)...")
        rs = R.RefStructs.load(man, REF_STRUCTS)
        ref = R.open_reference(man, REFERENCE_DIR)
        man.record(REF_META, "npz")
        rsp_all = R.RefSpectra(ref, ref_meta_npz=REF_META, log=lambda *_: None)
        ref_kidx = np.array([rsp_all.key_index.get(str(k), -1) for k in rs.keys], np.int64)
        n_usable_all = np.diff(np.r_[0, np.cumsum(rsp_all.sign != 0)][rsp_all.key_start])
        readable = np.array([isinstance(s, str) and bool(s) for s in rs.smiles]) & np.isfinite(rs.mass) & (rs.pop > 0)
        allowed_all = readable & (ref_kidx >= 0) & (n_usable_all[np.maximum(ref_kidx, 0)] > 0)

        uniq_smi = sorted(set(cands["smiles"].dropna().astype(str)))
        log(f"  Computing stereo-free chemistry for {len(uniq_smi):,} unique shortlist SMILES (n_proc={n_proc})...")
        recs = C.parallel_chem(uniq_smi, processes=n_proc)
        smi_to_rec = {s: r for s, r in zip(uniq_smi, recs) if r is not None}
        rec_of: dict[str, dict] = {}
        for r in smi_to_rec.values():
            rec_of.setdefault(r["smiles"], r)
        node_smiles = np.array(sorted(rec_of), dtype=object)
        node_of = {s: i for i, s in enumerate(node_smiles)}
        nc = C.ChemTable([rec_of[s] for s in node_smiles])

        mols_by_ds: dict[str, set[str]] = {}
        for ds, mid in dev_pairs:
            mols_by_ds.setdefault(ds, set()).add(mid)
        hides = load_hides_dev04(man, ref, mols_by_ds)

        # Build qspecs aligned with scan_global_id so each context tracks exact scan_global_ids!
        qspecs: list[dict[str, Any]] = []
        spec_ids: dict[tuple[str, str], list[int]] = {}
        spec_sgids: dict[tuple[str, str], list[int]] = {}
        for r in scans_full_df.itertuples(index=False):
            ce_v = r.collision_energy_ev if len(r.collision_energy_ev) else None
            rec = C.spectrum_record(
                r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz,
                r.adduct, r.ionization_mode or None, ce_v,
            )
            if len(rec["mz"]):
                q_pos = len(qspecs)
                qspecs.append(rec)
                key_dm = (str(r.dataset), str(r.molecule_id))
                spec_ids.setdefault(key_dm, []).append(q_pos)
                spec_sgids.setdefault(key_dm, []).append(int(r.scan_global_id))

        cands["node"] = np.array(
            [node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in cands["smiles"].astype(str)],
            np.int64,
        )
        B = Builder(rs, rsp_all, ref_kidx, allowed_all, nc, node_smiles, n_proc)
        empty = np.zeros(0, np.int64)
        row_meta: list[dict[str, Any]] = []
        for m_i, ((ds, mid), g) in enumerate(cands.groupby(["dataset", "molecule_id"], sort=False), 1):
            if m_i % 500 == 0:
                log(f"  anacross_up16: {m_i:,} mols ({len(B.contexts):,} ctx, {len(B.jobs):,} jobs, search={B.search_seconds:.1f}s)")
            ds_s, mid_s = str(ds), str(mid)
            sids = spec_ids.get((ds_s, mid_s), [])
            sgids = spec_sgids.get((ds_s, mid_s), [])
            if not sids:
                continue
            nn = g["node"].to_numpy(dtype=np.int64)
            valid_nodes = sorted(set(nn[nn >= 0].tolist()))
            excl = frozenset({str(k) for k in g["key"].astype(str) if k} | {nc.ik14[n] for n in valid_nodes if nc.ik14[n]})
            hidden = hides.get((ds_s, mid_s), empty)
            fk_arr = g["formula_key"].astype(str).to_numpy()
            for fk in sorted(set(fk_arr.tolist())):
                sub = g[fk_arr == fk]
                sub_nn = sub["node"].to_numpy(dtype=np.int64)
                nodes = sorted(set(sub_nn[sub_nn >= 0].tolist()))
                if len(nodes) < 2:
                    continue
                ci = B.add_context("prod", nodes, excl, hidden, [sids], {"ds": ds_s, "mid": mid_s, "fk": fk, "scan_global_ids": sgids})
                cx = B.contexts[ci]
                pos_of = {n: idx for idx, n in enumerate(cx["nodes"])}
                for r in sub.itertuples(index=False):
                    n = int(r.node)
                    if n >= 0 and n in pos_of:
                        p = pos_of[n]
                        row_meta.append({
                            "cand_row_idx": int(r.cand_row_idx),
                            "dataset": ds_s,
                            "molecule_id": mid_s,
                            "key": str(r.key),
                            "orig_row": int(r.orig_row),
                            "formula_key": fk,
                            "is_answer": bool(r.is_answer),
                            "ctx_id": ci,
                            "node_pos": p,
                            "cand_row": int(cx["cand_rows"][p]),
                        })

        t_st = time.time()
        st, sinfo = B.stores(qspecs)
        uq, uc, ju = B.unit_arrays()
        n_jobs = int(len(ju))
        ctx_layout = {
            "refs": np.asarray(B.refs, np.int64).tolist(),
            "contexts": [
                {
                    "ci": ci,
                    "nodes": [int(x) for x in cx["nodes"]],
                    "slates": [[int(x) for x in sl] for sl in cx["slates"]],
                    "n_specs": len(cx["queries"][0]) if cx["queries"] else 0,
                    "scan_global_ids": [int(x) for x in cx["scan_global_ids"]],
                }
                for ci, cx in enumerate(B.contexts)
            ],
        }
        meta_df = pd.DataFrame(row_meta)
        layout_str = json.dumps(ctx_layout, sort_keys=True, separators=(",", ":"))
        recon_digest = compute_recon_digest(meta_df, layout_str)
        digest = SC.bundle_digest("anacross_up16", n_jobs, uq, uc, ju, st, recon_digest=recon_digest)
        extra = {
            "population": np.array(["anacross_up16"]),
            "n_real_jobs": np.array([n_jobs], np.int64),
            "bundle_digest": np.array([digest]),
            "recon_digest": np.array([recon_digest]),
        }
        b_path = args.out_dir / "anacross_up16.npz"
        m_path = args.out_dir / "anacross_up16_meta.parquet"
        l_path = args.out_dir / "anacross_up16_layout.json"
        SC.save_bundle(b_path, st, uq, uc, ju, extra=extra)
        meta_df.to_parquet(m_path, index=False, compression="zstd")
        l_path.write_text(layout_str)
        anacross_info = {
            "bundle_path": str(b_path),
            "bundle_bytes": int(b_path.stat().st_size),
            "bundle_digest": digest,
            "recon_digest": recon_digest,
            "n_contexts": int(len(B.contexts)),
            "n_units": int(len(uq)),
            "n_jobs": n_jobs,
            "n_meta_rows": int(len(meta_df)),
            "stores_info": sinfo,
            "pack_seconds": round(time.time() - t_st, 1),
        }
        log(
            f"Saved anacross_up16.npz: {anacross_info['n_contexts']:,} ctx, {anacross_info['n_units']:,} units, "
            f"{anacross_info['n_jobs']:,} jobs, {anacross_info['bundle_bytes']/1e6:.1f} MB"
        )

    manifest_out = {
        "schema_version": "w18_c2a_full16_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "external_check_rows_read": 0,
        "n_molecules": int(len(mols)),
        "n_shortlist_rows": int(len(cands)),
        "n_unique_smiles": int(cands["smiles"].nunique()),
        "n_scans_up16": int(len(scans_meta_df)),
        "n_scans_in_up3": int(scans_meta_df["in_up_to_3"].sum()),
        "timsbench_raw_audit": tb_raw_audit,
        "anacross_up16": anacross_info,
        "sha256": {
            "up16_shortlist.parquet": _sha256(sl_path),
            "up16_scans_meta.parquet": _sha256(meta_p),
            "up16_scans_full.parquet": _sha256(full_p),
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (args.out_dir / "pack_manifest.json").write_text(json.dumps(manifest_out, indent=2) + "\n")
    log(f"ALL PACKING COMPLETE in {manifest_out['elapsed_seconds']}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
