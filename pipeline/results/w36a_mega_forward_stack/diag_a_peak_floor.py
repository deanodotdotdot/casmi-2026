#!/usr/bin/env python3
"""Wave 36A Diagnostic A (0.0 CU): Query-Peak Intensity-Floor & Top-K Denoising on `Enveda 168` + `TIMS Bench 17`.

Fast 0-CU check answering whether applying an inference query peak intensity floor
`min_rel_int in {0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05}` or `top_k in {32, 48, 60, 64, 100, 300}`
improves standalone forward-simulator `hybrid` / `entropy` MRR@25 on `Enveda 168` and `TIMS Bench 17`!

Key codebase discovery (documented explicitly):
  - `clean/peaks.py` uses `floor = 0.001, cap = 300`;
  - `pipeline/isomer_rank/simulated.py` (`GLACIER v2`), `pipeline/fiora_timstof/scoring.py` (`FIORA v2`),
    AND `pipeline/fiora_g3/scoring.py` (`FIORA-G3`) ALL ALREADY apply `FLOOR = 0.005` (`0.5%` of base peak)
    and `MEASURED_TOP = 60` (`below_precursor = 1.5 Da`)!

Evaluates TWO independent checks in `< 90s` CPU (`0.0 CU`):
  1. **100% of `Enveda 168` (`168` mols) + `100%` of `TIMS Bench 17` (`17` mols) on precomputed `GLACIER v2`**
     (`build/glacier_v2/simulations_{pos,neg}`, exact `merge204060` + neg `35ev`, `0` neural passes, `~15s`!),
     sweeping all 15 `(floor, top_k)` configs against production `(floor=0.005, top_k=60)` with paired 10k-bootstrap CIs.
  2. **Exact `FIORA-G3 s15` (`fiora_g3_s15_best.pt`, `merge204060`)** on **100% of `TIMS Bench 17` (`17` mols)**
     PLUS a deterministic **`24`-molecule Enveda grass-peak diagnostic panel** (top 12 highest-peak-count grassy
     Enveda mols [`median 300–900 raw peaks`] + 12 median-peak Enveda mols, `~60–90s` CPU using 12 workers,
     caching each candidate's neural prediction ONCE and sweeping all 15 `(floor, top_k)` configs!).

Zero GPU compute (`0.0 CU`), zero CASMI reads, zero `sealed_1_3` reads.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.fiora_g3.chemistry import (  # noqa: E402
    adduct_id,
    ce_features,
    featurize_molecule,
    instrument_id,
    polarity_id,
    strip_stereo,
)
from pipeline.fiora_g3.model import BELOW_PRECURSOR_DA, load_checkpoint  # noqa: E402
from pipeline.fiora_g3.scoring import (  # noqa: E402
    MERGE_204060,
    predict_spectra_batch,
    score_spectrum_pair,
)

RES_DIR = Path(__file__).resolve().parent
DEV04_BUNDLE = Path("/home/dean/mass-spec-w28a-massformer-bidir-np/build/w28a_massformer_bidir_np/dev04_bundle")
S15_CKPT = Path("/home/dean/mass-spec/build/w29a_fiora_g3_graphormer/fiora_g3_s15_best.pt")
S15_SCORES = Path(
    "/home/dean/mass-spec-w29a-fiora-g3-graphormer/build/w29a_fiora_g3_graphormer/colab_out_s15_s2/stage15/dev04_scores_full_s15.parquet"
)
G2_POS_ROOT = Path("/home/dean/mass-spec/build/glacier_v2/simulations_pos/timsTOF")
G2_NEG_ROOT = Path("/home/dean/mass-spec/build/glacier_v2/simulations_neg")
OUT_JSON = RES_DIR / "diag_a_peak_floor_report.json"

CONFIGS: tuple[tuple[str, float, int], ...] = (
    ("f0.000_k300", 0.0, 300),
    ("f0.001_k300", 0.001, 300),
    ("f0.002_k300", 0.002, 300),
    ("f0.002_k60", 0.002, 60),
    ("f0.005_k300", 0.005, 300),
    ("f0.005_k60_prod", 0.005, 60),
    ("f0.005_k48", 0.005, 48),
    ("f0.005_k32", 0.005, 32),
    ("f0.005_k64", 0.005, 64),
    ("f0.010_k60", 0.01, 60),
    ("f0.010_k48", 0.01, 48),
    ("f0.010_k32", 0.01, 32),
    ("f0.020_k60", 0.02, 60),
    ("f0.020_k32", 0.02, 32),
    ("f0.050_k60", 0.05, 60),
)


def _prep_custom(mz: Any, inten: Any, prec_mz: float, floor: float, top_k: int) -> tuple[np.ndarray, np.ndarray, float] | None:
    if mz is None or inten is None or not (np.isfinite(prec_mz) and prec_mz > 0.0):
        return None
    m = np.asarray(mz, dtype=np.float64)
    it = np.asarray(inten, dtype=np.float64)
    n = min(len(m), len(it))
    if n == 0:
        return None
    m, it = m[:n], it[:n]
    ok = np.isfinite(m) & np.isfinite(it) & (it > 0.0) & (m > 0.0)
    m, it = m[ok], it[ok]
    if len(it) == 0:
        return None
    mx = float(it.max())
    if mx <= 0.0:
        return None
    it = it / mx
    cut = float(prec_mz) - BELOW_PRECURSOR_DA
    keep = (it >= floor) & (m <= cut)
    m, it = m[keep], it[keep]
    if len(it) == 0:
        return None
    if len(it) > top_k:
        idx = np.argsort(-it, kind="stable")[:top_k]
        m, it = m[idx], it[idx]
    o = np.argsort(m, kind="stable")
    return np.ascontiguousarray(m[o], np.float64), np.ascontiguousarray(it[o], np.float64), cut


def _mrr25(df: pd.DataFrame, col: str) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for (ds, mid), g in df.groupby(["dataset", "molecule_id"], sort=False):
        ans_m = g["is_answer"].to_numpy(dtype=bool)
        if not ans_m.any():
            continue
        vals = g[col].to_numpy(dtype=np.float64)
        ord_i = np.argsort(-vals, kind="mergesort")
        pos = int(np.flatnonzero(ans_m[ord_i])[0]) + 1
        out[(str(ds), str(mid))] = (1.0 / pos) if pos <= 25 else 0.0
    return out


def _paired_ci(cand: dict[tuple[str, str], float], ref: dict[tuple[str, str], float], n_boot: int = 10_000) -> dict[str, Any]:
    keys = sorted(set(cand) & set(ref))
    va = np.array([cand[k] for k in keys], dtype=np.float64)
    vb = np.array([ref[k] for k in keys], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(20261214)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": len(keys),
        "cand": round(float(va.mean()), 5),
        "ref": round(float(vb.mean()), 5),
        "delta": round(float(diff.mean()), 5),
        "ci_lo": round(float(lo), 5),
        "ci_hi": round(float(hi), 5),
        "ci_positive": bool(lo > 0.0),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
    }


def _load_glacier_v2_lookup(need_keys: set[str], need_smis: set[str]) -> dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]:
    """Load precomputed `GLACIER v2` simulated spectra for `need_keys` or `need_smis`."""
    lut: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    for ev in (20, 35, 40, 60):
        d = G2_POS_ROOT / f"e{ev}"
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.parquet")):
            t = pq.read_table(fp, columns=["molecule_key", "smiles", "mz", "intensity"]).to_pandas()
            m_k = t["molecule_key"].astype(str).isin(need_keys)
            m_s = t["smiles"].astype(str).isin(need_smis)
            sub = t[m_k | m_s]
            for r in sub.itertuples(index=False):
                if r.mz is None or len(r.mz) == 0:
                    continue
                val = (np.ascontiguousarray(r.mz, np.float64), np.ascontiguousarray(r.intensity, np.float64))
                lut.setdefault((str(r.molecule_key), "pos", ev), val)
                lut.setdefault((str(r.smiles), "pos", ev), val)
    neg_dirs = {
        "[M-H]-": G2_NEG_ROOT / "MH_neg",
        "[M+CH2O2-H]-": G2_NEG_ROOT / "MFormate_neg",
        "[M+FA-H]-": G2_NEG_ROOT / "MFormate_neg",
        "[M+Cl]-": G2_NEG_ROOT / "MCl_neg",
    }
    for add_str, base_d in neg_dirs.items():
        if not base_d.is_dir():
            continue
        for fp in sorted(base_d.rglob("*.parquet")):
            t = pq.read_table(fp, columns=["molecule_key", "smiles", "energy", "mz", "intensity"]).to_pandas()
            m_k = t["molecule_key"].astype(str).isin(need_keys)
            m_s = t["smiles"].astype(str).isin(need_smis)
            sub = t[m_k | m_s]
            for r in sub.itertuples(index=False):
                if r.mz is None or len(r.mz) == 0:
                    continue
                ev = int(round(float(r.energy))) if r.energy is not None else 35
                val = (np.ascontiguousarray(r.mz, np.float64), np.ascontiguousarray(r.intensity, np.float64))
                lut.setdefault((str(r.molecule_key), add_str, ev), val)
                lut.setdefault((str(r.smiles), add_str, ev), val)
    return lut


def _run_glacier_v2_full_185(cand: pd.DataFrame, q_by_mk: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Run exact `GLACIER v2` sweep across 100% of `Enveda 168` + `TIMS Bench 17` (`0` neural passes!)."""
    t0 = time.time()
    need_keys = set(cand["key"].astype(str))
    need_smis = set(cand["smiles"].astype(str))
    g2_lut = _load_glacier_v2_lookup(need_keys, need_smis)
    print(f"[{time.strftime('%H:%M:%S')}] Loaded {len(g2_lut):,} precomputed GLACIER v2 entries in {time.time()-t0:.1f}s", flush=True)

    cfg_names = [c[0] for c in CONFIGS]
    q_parsed: dict[str, list[dict[str, Any]]] = {}
    for mk, specs in q_by_mk.items():
        plist = []
        for sp in specs:
            pmz = float(sp.get("precursor_mz") or 0.0)
            if _prep_custom(sp.get("mz"), sp.get("inten"), pmz, 0.0, 10_000) is None:
                continue
            pol = str(sp.get("ionization_mode") or "").lower()
            add = str(sp.get("adduct") or "")
            is_neg = ("neg" in pol) or add.endswith("-")
            _ck, _cmin, cmean, _cmax, ckn = ce_features(sp.get("ce_ev"), False)
            ce_f = float(cmean) if ckn else None
            plist.append({
                "is_neg": is_neg,
                "adduct": add,
                "ce": ce_f,
                "cfg_peaks": {cn: _prep_custom(sp.get("mz"), sp.get("inten"), pmz, fl, tk) for cn, fl, tk in CONFIGS},
            })
        if plist:
            q_parsed[mk] = plist

    n_rows = len(cand)
    accum = {cn: (np.zeros(n_rows), np.zeros(n_rows), np.zeros(n_rows, dtype=np.int32)) for cn in cfg_names}
    for ri, row in enumerate(cand.itertuples(index=False)):
        mk = f"{row.dataset}|{row.molecule_id}"
        plist = q_parsed.get(mk)
        if not plist:
            continue
        k14 = str(row.key)
        smi = str(row.smiles)
        for sp in plist:
            branches: list[tuple[tuple[np.ndarray, np.ndarray], float]] = []
            if sp["is_neg"]:
                add = sp["adduct"] if sp["adduct"] in ("[M-H]-", "[M+CH2O2-H]-", "[M+FA-H]-", "[M+Cl]-") else "[M-H]-"
                ev = 35 if sp["ce"] is None else min((20, 35, 40, 60), key=lambda e: abs(e - sp["ce"]))
                hit = (
                    g2_lut.get((k14, add, ev)) or g2_lut.get((smi, add, ev))
                    or g2_lut.get((k14, add, 35)) or g2_lut.get((smi, add, 35))
                    or g2_lut.get((k14, "[M-H]-", 35)) or g2_lut.get((smi, "[M-H]-", 35))
                )
                if hit is not None:
                    branches.append((hit, 1.0))
            else:
                if sp["ce"] is None:
                    for ev, w in ((20, 0.507), (40, 0.331), (60, 0.162)):
                        hit = g2_lut.get((k14, "pos", ev)) or g2_lut.get((smi, "pos", ev))
                        if hit is not None:
                            branches.append((hit, w))
                else:
                    ev = min((20, 35, 40, 60), key=lambda e: abs(e - sp["ce"]))
                    hit = g2_lut.get((k14, "pos", ev)) or g2_lut.get((smi, "pos", ev))
                    if hit is not None:
                        branches.append((hit, 1.0))
            if not branches:
                continue
            wsum = sum(w for _, w in branches)
            branches = [(s, w / wsum) for s, w in branches]
            for cn in cfg_names:
                pk = sp["cfg_peaks"][cn]
                if pk is None:
                    continue
                mmz, mit, cut = pk
                sc_e, sc_h = 0.0, 0.0
                for (smz, sit), w in branches:
                    _c, e_v, h_v = score_spectrum_pair(mmz, mit, cut, smz, sit)
                    sc_e += w * e_v
                    sc_h += w * h_v
                ah, ae, an = accum[cn]
                ah[ri] += sc_h
                ae[ri] += sc_e
                an[ri] += 1

    res_df = cand[["dataset", "molecule_id", "key", "orig_row", "is_answer"]].copy()
    for cn in cfg_names:
        ah, ae, an = accum[cn]
        res_df[f"{cn}_hyb"] = np.where(an > 0, ah / np.maximum(an, 1), 0.0)
        res_df[f"{cn}_ent"] = np.where(an > 0, ae / np.maximum(an, 1), 0.0)

    out: dict[str, Any] = {}
    for ds in ("enveda_natural_products", "timsbench_plant_standards"):
        sub = res_df[res_df["dataset"] == ds]
        ref_h = _mrr25(sub, "f0.005_k60_prod_hyb")
        ref_e = _mrr25(sub, "f0.005_k60_prod_ent")
        out[ds] = {}
        print(f"\n=== GLACIER v2 FULL {ds} (n={len(ref_h)}) vs PROD (floor=0.005, top_k=60) ===", flush=True)
        for cn, fl, tk in CONFIGS:
            dh = _paired_ci(_mrr25(sub, f"{cn}_hyb"), ref_h)
            de = _paired_ci(_mrr25(sub, f"{cn}_ent"), ref_e)
            out[ds][cn] = {"floor": fl, "top_k": tk, "hybrid": dh, "entropy": de}
            print(
                f"  {cn:16s} | hyb={dh['cand']:.5f} ({dh['delta']:+.5f} [{dh['ci_lo']:+.5f},{dh['ci_hi']:+.5f}] {dh['wins']}W/{dh['losses']}L) | "
                f"ent={de['cand']:.5f} ({de['delta']:+.5f} [{de['ci_lo']:+.5f},{de['ci_hi']:+.5f}] {de['wins']}W/{de['losses']}L)",
                flush=True,
            )
    return out


def _fg3_worker_shard(args: tuple[int, list[dict[str, Any]], dict[str, list[dict[str, Any]]], str]) -> list[dict[str, Any]]:
    _wid, cand_rows, q_sub, ckpt_str = args
    torch.set_num_threads(1)
    mdl, _ = load_checkpoint(ckpt_str, device="cpu", use_ema=True)
    max_frags = int(mdl.cfg.max_frags)
    max_spd = int(mdl.cfg.max_spd)

    canon_by_row = [strip_stereo(r["smiles"]) for r in cand_rows]
    gmap = {c: featurize_molecule(c, max_frags=max_frags, max_spd=max_spd) for c in sorted({x for x in canon_by_row if x is not None})}

    q_parsed: dict[str, list[dict[str, Any]]] = {}
    for mk, specs in q_sub.items():
        plist = []
        for sp in specs:
            pmz = float(sp.get("precursor_mz") or 0.0)
            if _prep_custom(sp.get("mz"), sp.get("inten"), pmz, 0.0, 10_000) is None:
                continue
            aid = adduct_id(sp.get("adduct"))
            iid = instrument_id(sp.get("instrument_class"), sp.get("instrument_type"))
            ck, cmin, cmean, cmax, ckn = ce_features(sp.get("ce_ev"), False)
            plist.append({
                "prec_mz": pmz,
                "adduct_id": aid,
                "polarity_raw": sp.get("ionization_mode"),
                "inst_id": iid,
                "ce_kind": ck,
                "ce_min": cmin,
                "ce_ev": cmean,
                "ce_max": cmax,
                "ce_known": ckn,
                "cfg_peaks": {cn: _prep_custom(sp.get("mz"), sp.get("inten"), pmz, fl, tk) for cn, fl, tk in CONFIGS},
            })
        if plist:
            q_parsed[mk] = plist

    sim_keys: dict[tuple[str, int, int, int, int, int, int, int], int] = {}
    sim_graphs, sim_add, sim_pol, sim_inst, sim_ck, sim_cmin, sim_cv, sim_cmax, sim_ckn, sim_pmz = (
        [], [], [], [], [], [], [], [], [], []
    )
    row_jobs: list[tuple[int, dict[str, Any], list[tuple[int, float]]]] = []

    def _reg(csmi, g, aid, pol, iid, ck, cmin, cmean, cmax, ckn, pmz):
        key = (csmi, aid, pol, iid, ck, int(round(cmin * 10)), int(round(cmean * 10)), int(round(cmax * 10)))
        idx = sim_keys.get(key)
        if idx is None:
            idx = len(sim_graphs)
            sim_keys[key] = idx
            sim_graphs.append(g); sim_add.append(aid); sim_pol.append(pol); sim_inst.append(iid)
            sim_ck.append(ck); sim_cmin.append(cmin); sim_cv.append(cmean); sim_cmax.append(cmax); sim_ckn.append(ckn); sim_pmz.append(pmz)
        return idx

    for ri, r in enumerate(cand_rows):
        csmi = canon_by_row[ri]
        if csmi is None or gmap.get(csmi) is None:
            continue
        g = gmap[csmi]
        plist = q_parsed.get(r["mk"])
        if not plist:
            continue
        for sp in plist:
            aid = sp["adduct_id"]
            pol = polarity_id(sp["polarity_raw"], aid)
            iid = sp["inst_id"]
            pmz = sp["prec_mz"]
            if not sp["ce_known"]:
                branches = [(_reg(csmi, g, aid, pol, iid, 1, float(ev), float(ev), float(ev), True, pmz), float(w)) for ev, w in MERGE_204060]
            else:
                branches = [(_reg(csmi, g, aid, pol, iid, sp["ce_kind"], sp["ce_min"], sp["ce_ev"], sp["ce_max"], True, pmz), 1.0)]
            row_jobs.append((ri, sp, branches))

    preds = predict_spectra_batch(
        mdl, sim_graphs, adducts=sim_add, instruments=sim_inst, ce_kinds=sim_ck,
        ce_mins=sim_cmin, ce_evs=sim_cv, ce_maxs=sim_cmax, ce_knowns=sim_ckn,
        polarities=sim_pol, precursor_mzs=sim_pmz, device="cpu", batch_size=64, use_amp=False,
    )
    cfg_names = [c[0] for c in CONFIGS]
    n_rows = len(cand_rows)
    accum = {cn: (np.zeros(n_rows), np.zeros(n_rows), np.zeros(n_rows, dtype=np.int32)) for cn in cfg_names}
    for ri, sp, branches in row_jobs:
        b_preds = [(preds[idx], w) for idx, w in branches]
        for cn in cfg_names:
            pk = sp["cfg_peaks"][cn]
            if pk is None:
                continue
            mmz, mit, cut = pk
            sc_e, sc_h = 0.0, 0.0
            for (smz, sit), w in b_preds:
                _c, e_v, h_v = score_spectrum_pair(mmz, mit, cut, smz, sit)
                sc_e += w * e_v
                sc_h += w * h_v
            ah, ae, an = accum[cn]
            ah[ri] += sc_h; ae[ri] += sc_e; an[ri] += 1

    out_rows: list[dict[str, Any]] = []
    for ri, r in enumerate(cand_rows):
        rec = {"dataset": r["dataset"], "molecule_id": r["molecule_id"], "key": r["key"], "orig_row": r["orig_row"], "is_answer": r["is_answer"]}
        for cn in cfg_names:
            ah, ae, an = accum[cn]
            cnt = int(an[ri])
            rec[f"{cn}_hyb"] = float(ah[ri] / cnt) if cnt > 0 else 0.0
            rec[f"{cn}_ent"] = float(ae[ri] / cnt) if cnt > 0 else 0.0
        out_rows.append(rec)
    return out_rows


def main() -> int:
    t0 = time.time()
    target_ds = ["enveda_natural_products", "timsbench_plant_standards"]
    cand = pq.read_table(
        DEV04_BUNDLE / "candidates.parquet",
        filters=[("dataset", "in", target_ds)],
        columns=["dataset", "molecule_id", "key", "orig_row", "is_answer", "smiles"],
    ).to_pandas()
    q16 = pq.read_table(
        DEV04_BUNDLE / "queries_up_to_16_spectra.parquet",
        filters=[("dataset", "in", target_ds)],
    ).to_pandas()

    q_by_mk: dict[str, list[dict[str, Any]]] = {}
    peak_stats: dict[str, dict[str, Any]] = {}
    for ds in target_ds:
        sub = q16[q16["dataset"] == ds]
        peak_stats[ds] = {"n_spectra": int(len(sub)), "n_mols": int(sub["molecule_id"].nunique())}
        for cname, fl, tk in CONFIGS:
            cnts = [0 if (p := _prep_custom(mzs, ints, float(pmz or 0.0), fl, tk)) is None else int(len(p[0]))
                    for mzs, ints, pmz in zip(sub["ms2_mzs"], sub["ms2_normalized_intensities"], sub["precursor_mz"])]
            peak_stats[ds][cname] = {
                "median_peaks": round(float(np.median(cnts)), 1),
                "p90_peaks": round(float(np.percentile(cnts, 90)), 1),
                "empty_frac": round(float(np.mean([c == 0 for c in cnts])), 4),
            }

    for row in q16.itertuples(index=False):
        mk = f"{row.dataset}|{row.molecule_id}"
        inst = getattr(row, "instrument_type", None)
        q_by_mk.setdefault(mk, []).append({
            "mz": row.ms2_mzs,
            "inten": row.ms2_normalized_intensities,
            "precursor_mz": float(row.precursor_mz) if row.precursor_mz is not None else 0.0,
            "adduct": row.adduct,
            "ionization_mode": row.ionization_mode,
            "instrument_class": inst,
            "instrument_type": inst,
            "ce_ev": getattr(row, "collision_energy_ev", None),
        })

    # 1. FULL 185-mol `GLACIER v2` sweep (100% Enveda 168 + 100% TIMS Bench 17, ~15s!)
    g2_res = _run_glacier_v2_full_185(cand, q_by_mk)

    # 2. Exact `FIORA-G3 s15` sweep on 100% TIMS Bench 17 (17 mols) + 24-mol grass-peak Enveda panel (~75s CPU!)
    ev_q = q16[q16["dataset"] == "enveda_natural_products"].copy()
    ev_q["n_pks"] = [len(x) for x in ev_q["ms2_normalized_intensities"]]
    med_by_ev = ev_q.groupby("molecule_id")["n_pks"].median().sort_values(ascending=False)
    # Top 12 grassiest Enveda mols + 12 evenly spaced across the rest
    top12_grassy = med_by_ev.head(12).index.astype(str).tolist()
    rest_ev = med_by_ev.iloc[12:].index.astype(str).tolist()
    step = max(1, len(rest_ev) // 12)
    mid12_ev = rest_ev[::step][:12]
    ev_panel_mids = set(top12_grassy + mid12_ev)

    cand["mk"] = cand["dataset"].astype(str) + "|" + cand["molecule_id"].astype(str)
    fg3_sub = cand[
        (cand["dataset"] == "timsbench_plant_standards")
        | ((cand["dataset"] == "enveda_natural_products") & cand["molecule_id"].astype(str).isin(ev_panel_mids))
    ].copy()
    all_mks = sorted(fg3_sub["mk"].unique().tolist())
    n_workers = 12
    shards = [set(all_mks[i::n_workers]) for i in range(n_workers)]
    tasks = []
    for wi, mset in enumerate(shards):
        if not mset:
            continue
        sub_c = fg3_sub[fg3_sub["mk"].isin(mset)]
        sub_rows = sub_c[["dataset", "molecule_id", "key", "orig_row", "is_answer", "smiles", "mk"]].to_dict("records")
        sub_q = {m: q_by_mk[m] for m in mset if m in q_by_mk}
        tasks.append((wi, sub_rows, sub_q, str(S15_CKPT)))

    print(
        f"\n[{time.strftime('%H:%M:%S')}] FIORA-G3 s15 check on 100% TIMS Bench 17 + 24-mol Enveda grassy panel "
        f"({len(all_mks)} mols, {len(fg3_sub):,} rows, {len(tasks)} workers)...",
        flush=True,
    )
    fg3_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(tasks)) as ex:
        for part in ex.map(_fg3_worker_shard, tasks):
            fg3_rows.extend(part)
    fg3_df = pd.DataFrame(fg3_rows)

    s15_ref = pq.read_table(
        S15_SCORES,
        filters=[("dataset", "in", target_ds)],
        columns=["dataset", "molecule_id", "key", "orig_row", "fg3_u16_hybrid", "fg3_u16_entropy"],
    ).to_pandas()
    mchk = fg3_df.merge(s15_ref, on=["dataset", "molecule_id", "key", "orig_row"], how="inner", validate="one_to_one")
    par_r_hyb = float(np.corrcoef(mchk["f0.005_k60_prod_hyb"], mchk["fg3_u16_hybrid"])[0, 1])
    par_r_ent = float(np.corrcoef(mchk["f0.005_k60_prod_ent"], mchk["fg3_u16_entropy"])[0, 1])

    fg3_res: dict[str, Any] = {}
    for label, sub in (
        ("timsbench_17_full", fg3_df[fg3_df["dataset"] == "timsbench_plant_standards"]),
        ("enveda_24_grassy_panel", fg3_df[fg3_df["dataset"] == "enveda_natural_products"]),
        ("enveda_top12_grassiest", fg3_df[fg3_df["molecule_id"].astype(str).isin(set(top12_grassy))]),
    ):
        ref_h = _mrr25(sub, "f0.005_k60_prod_hyb")
        ref_e = _mrr25(sub, "f0.005_k60_prod_ent")
        fg3_res[label] = {}
        print(f"\n=== FIORA-G3 s15 {label} (n={len(ref_h)}) vs PROD (floor=0.005, top_k=60) ===", flush=True)
        for cn, fl, tk in CONFIGS:
            dh = _paired_ci(_mrr25(sub, f"{cn}_hyb"), ref_h)
            de = _paired_ci(_mrr25(sub, f"{cn}_ent"), ref_e)
            fg3_res[label][cn] = {"floor": fl, "top_k": tk, "hybrid": dh, "entropy": de}
            print(
                f"  {cn:16s} | hyb={dh['cand']:.5f} ({dh['delta']:+.5f} [{dh['ci_lo']:+.5f},{dh['ci_hi']:+.5f}] {dh['wins']}W/{dh['losses']}L) | "
                f"ent={de['cand']:.5f} ({de['delta']:+.5f} [{de['ci_lo']:+.5f},{de['ci_hi']:+.5f}] {de['wins']}W/{de['losses']}L)",
                flush=True,
            )

    rep = {
        "schema_version": "w36a_diag_a_peak_floor/v2",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "production_defaults_found": {
            "clean_peaks_py": {"floor": 0.001, "cap": 300},
            "simulated_py_and_fiora_scoring_py": {"FLOOR": 0.005, "MEASURED_TOP": 60, "BELOW_PRECURSOR_DA": 1.5},
        },
        "peak_count_stats": peak_stats,
        "glacier_v2_full_185_vs_prod": g2_res,
        "fiora_g3_s15_panel_vs_prod": fg3_res,
        "fiora_g3_gpu_vs_cpu_prod_parity": {
            "n_rows": int(len(mchk)),
            "pearson_r_hybrid": round(par_r_hyb, 8),
            "pearson_r_entropy": round(par_r_ent, 8),
        },
        "enveda_top12_grassiest_mids": top12_grassy,
        "enveda_24_panel_mids": sorted(ev_panel_mids),
        "casmi_files_read": 0,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n[{time.strftime('%H:%M:%S')}] Saved {OUT_JSON} in {rep['elapsed_seconds']}s (FG3 parity r={par_r_hyb:.7f}/{par_r_ent:.7f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
