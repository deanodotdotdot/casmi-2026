#!/usr/bin/env python3
"""Step 2 (0.0 CU, Local CPU, nice -n 10, <= 4 workers): Score all 5 permitted public models on MetaSci + dev04 cohort.

Models scored (ALL loaded strictly with weights_only=True, with per-family disk caching):
  1. fr3to25 (taeyangg4/casmi26-fr3to25-clean, FRNet)
  2. fpnet_oof, fpnet_fold0, fpnet_ens5 (dmitriigluzdov/casmi26-fold-safe-fpnet, 5 folds)
  3. sanpier_v1_val, sanpier_v1_final (sanpier/casmi-spectrum-model-v1)
  4. v80_val, v80_final (popwenman/casmi26-scorer-train-v80)
  5. x1full_final (ishankarnick/casmi-scorer-x1full)
"""
from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from pipeline.paths import OUT  # noqa: E402

DL_DIR = OUT / "w32b_permitted_public_scorers" / "downloads"
COHORT_DIR = OUT / "w32b_permitted_public_scorers" / "cohort"
SCORE_DIR = OUT / "w32b_permitted_public_scorers" / "scores"
CACHE_DIR = SCORE_DIR / "family_cache"
NUMBA_CACHE = OUT / "w32b_permitted_public_scorers" / "numba_cache_clean"

N_WORKERS = 4


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Worker functions (top-level for multiprocessing)
# --------------------------------------------------------------------------------------
_SP_WORKER: dict[str, Any] = {}


def _sp_worker_init() -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    _SP_WORKER["Chem"] = Chem
    _SP_WORKER["taut"] = rdMolStandardize.TautomerEnumerator()
    _SP_WORKER["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _sp_worker_fp(smiles_chunk: list[str]) -> tuple[list[tuple[str, bytes | None]], list[float]]:
    Chem = _SP_WORKER["Chem"]
    taut = _SP_WORKER["taut"]
    gen = _SP_WORKER["gen"]
    out: list[tuple[str, bytes | None]] = []
    times: list[float] = []
    for s in smiles_chunk:
        t0 = time.perf_counter()
        try:
            mol = Chem.MolFromSmiles(str(s))
            if mol is None:
                out.append((s, None))
            else:
                Chem.RemoveStereochemistry(mol)
                mol = taut.Canonicalize(mol)
                fp = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
                out.append((s, np.packbits(fp).tobytes()))
        except Exception:
            out.append((s, None))
        times.append((time.perf_counter() - t0) * 1000.0)
    return out, times


_FPNET_WORKER: dict[str, Any] = {}


def _fpnet_worker_init(code_dir: str, fp_bits_path: str) -> None:
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from casmi import chem as cchem
    _FPNET_WORKER["chem"] = cchem
    _FPNET_WORKER["bits"] = np.load(fp_bits_path)


def _fpnet_worker_fp(smiles_chunk: list[str]) -> tuple[list[tuple[str, bytes | None]], list[float]]:
    cchem = _FPNET_WORKER["chem"]
    bits = _FPNET_WORKER["bits"]
    out: list[tuple[str, bytes | None]] = []
    times: list[float] = []
    for s in smiles_chunk:
        t0 = time.perf_counter()
        try:
            rf = cchem.raw_fingerprint(str(s))
            if rf is None:
                out.append((s, None))
            else:
                out.append((s, np.packbits(rf[bits].astype(np.uint8)).tobytes()))
        except Exception:
            out.append((s, None))
        times.append((time.perf_counter() - t0) * 1000.0)
    return out, times


_FR_WORKER: dict[str, Any] = {}


def _fr_worker_init(fr_dir: str, numba_cache: str) -> None:
    os.environ["NUMBA_CACHE_DIR"] = numba_cache
    if fr_dir not in sys.path:
        sys.path.insert(0, fr_dir)
    import fragfeat  # type: ignore
    import model as fr_model  # type: ignore
    assert fragfeat.HAVE_NUMBA and fragfeat.warmup()
    torch.set_num_threads(1)
    ck = torch.load(Path(fr_dir) / "fr_model.pt", map_location="cpu", weights_only=True)
    a = ck.get("args", {})
    net = fr_model.FRNet(d=int(a.get("d", 128)), layers=int(a.get("layers", 5)), no_frag=bool(a.get("no_frag", False)))
    net.load_state_dict(ck["state"])
    net.eval()
    _FR_WORKER["fragfeat"] = fragfeat
    _FR_WORKER["net"] = net


def _fr_worker_score_mol(task: tuple[str, list[dict[str, Any]], list[str]]) -> tuple[str, np.ndarray, float, float, int]:
    key_id, specs, smiles_list = task
    ff = _FR_WORKER["fragfeat"]
    net = _FR_WORKER["net"]
    out = np.full(len(smiles_list), np.nan, dtype=np.float32)
    t0 = time.perf_counter()
    spec = ff.merge_spectra(specs) if specs else None
    if spec is None or len(spec["mz"]) < 3:
        return key_id, out, time.perf_counter() - t0, 0.0, 0
    qtab = ff.query_table(spec)
    feats, errs = [], 0
    for s in smiles_list:
        try:
            feats.append(ff.featurize(spec, qtab, s) if isinstance(s, str) and s else None)
        except Exception:
            feats.append(None)
            errs += 1
    t_feat = time.perf_counter() - t0
    pos = [i for i, f in enumerate(feats) if f is not None]
    if not pos:
        return key_id, out, t_feat, 0.0, errs
    t1 = time.perf_counter()
    fs = [feats[i] for i in pos]
    nn_ = np.array([f["node_cat"].shape[0] for f in fs], dtype=np.int32)
    ne = np.array([f["edge"].shape[0] for f in fs], dtype=np.int32)
    npk = np.array([f["peak_x"].shape[0] for f in fs], dtype=np.int32)
    nsh = np.concatenate([[0], np.cumsum(nn_)[:-1]])
    edge = np.concatenate([f["edge"] for f in fs], axis=0).astype(np.int64) + np.repeat(nsh, ne)[:, None]
    P = int(npk.max())
    px = np.zeros((len(fs), P, 7), dtype=np.float32)
    pm = np.zeros((len(fs), P), dtype=bool)
    rr = np.repeat(np.arange(len(fs)), npk)
    cc = np.arange(int(npk.sum())) - np.repeat(np.concatenate([[0], np.cumsum(npk[:-1])]), npk)
    px[rr, cc] = np.concatenate([f["peak_x"] for f in fs], axis=0)
    pm[rr, cc] = True
    b = dict(
        node_cat=torch.as_tensor(np.concatenate([f["node_cat"] for f in fs]).astype(np.int64)),
        node_x=torch.as_tensor(np.concatenate([f["node_x"] for f in fs]).astype(np.float32)),
        edge=torch.as_tensor(edge),
        edge_cat=torch.as_tensor(np.concatenate([f["edge_cat"] for f in fs]).astype(np.int64)),
        edge_x=torch.as_tensor(np.concatenate([f["edge_x"] for f in fs]).astype(np.float32)),
        peak_x=torch.as_tensor(px),
        peak_mask=torch.as_tensor(pm),
        glob_x=torch.as_tensor(np.stack([f["glob_x"] for f in fs]).astype(np.float32)),
        graph=torch.as_tensor(np.repeat(np.arange(len(fs)), nn_).astype(np.int64)),
        n_graphs=len(fs),
    )
    with torch.inference_mode():
        logits = net(b).float().numpy()
    for i, v in zip(pos, logits):
        out[i] = float(v) if math.isfinite(float(v)) else np.nan
    t_nn = time.perf_counter() - t1
    return key_id, out, t_feat, t_nn, errs


# --------------------------------------------------------------------------------------
# Helpers & caching
# --------------------------------------------------------------------------------------
def _chunks(lst: list[str], n_chunks: int) -> list[list[str]]:
    if not lst:
        return []
    k = max(1, (len(lst) + n_chunks - 1) // n_chunks)
    return [lst[i:i + k] for i in range(0, len(lst), k)]


def _unpack_bits(b: bytes, nbits: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))[:nbits].astype(np.float32)


def _scan_to_dict(r: Any) -> dict[str, Any]:
    add = str(r.adduct)
    ion = str(getattr(r, "ionization_mode", "") or "").lower()
    mode = 1 if ion.startswith("pos") else (-1 if ion.startswith("neg") else (1 if add.endswith("+") else -1))
    ce = getattr(r, "collision_energy_ev", None)
    if ce is None:
        ce_arr = np.zeros(0, dtype=np.float64)
    else:
        try:
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=np.float64))
            ce_arr = ce_arr[np.isfinite(ce_arr)]
        except Exception:
            ce_arr = np.zeros(0, dtype=np.float64)
    return dict(
        mz=np.asarray(r.ms2_mzs, dtype=np.float64),
        it=np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
        adduct=add,
        mode=mode,
        prec=float(r.precursor_mz),
        ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
        ce_n=max(1, len(ce_arr)),
        raw_ion=ion,
        raw_ce=ce,
    )


def _save_family_cache(name: str, scores: dict[str, dict[str, np.ndarray]], timing: dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    flat = {f"{ds}__{col}": arr for ds, d in scores.items() for col, arr in d.items()}
    np.savez_compressed(CACHE_DIR / f"{name}.npz", **flat)
    (CACHE_DIR / f"{name}_timing.json").write_text(json.dumps(timing, indent=2))
    _log(f"Cached family '{name}' to {CACHE_DIR / f'{name}.npz'}")


def _load_family_cache(name: str, datasets_keys: list[str]) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]] | None:
    p_npz = CACHE_DIR / f"{name}.npz"
    p_tm = CACHE_DIR / f"{name}_timing.json"
    if not (p_npz.is_file() and p_tm.is_file()):
        return None
    z = np.load(p_npz)
    scores: dict[str, dict[str, np.ndarray]] = {ds: {} for ds in datasets_keys}
    for k in z.files:
        ds, col = k.split("__", 1)
        scores[ds][col] = z[k]
    timing = json.loads(p_tm.read_text())
    _log(f"Loaded cached family '{name}' from disk!")
    return scores, timing


# --------------------------------------------------------------------------------------
# Family scorers
# --------------------------------------------------------------------------------------
def score_fr3to25(
    datasets: dict[str, tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    cached = _load_family_cache("fr3to25", list(datasets.keys()))
    if cached is not None:
        return cached
    fr_dir = str((DL_DIR / "fr3to25").resolve())
    if NUMBA_CACHE.exists():
        shutil.rmtree(NUMBA_CACHE)
    NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(NUMBA_CACHE.resolve())
    if fr_dir not in sys.path:
        sys.path.insert(0, fr_dir)
    import fragfeat as ff_main  # type: ignore
    assert ff_main.HAVE_NUMBA and ff_main.warmup()

    tasks: list[tuple[str, list[dict[str, Any]], list[str]]] = []
    idx_lookup: dict[str, tuple[str, np.ndarray]] = {}
    total_pairs = 0
    for ds_name, (cands_df, scan_map) in datasets.items():
        for mid, g in cands_df.groupby("_gid", sort=False):
            tid = f"{ds_name}::{mid}"
            specs = [
                dict(mz=s["mz"], it=s["it"], adduct=s["adduct"], mode=s["mode"], prec=s["prec"])
                for s in scan_map.get(mid, [])
            ]
            smis = g["smiles"].astype(str).tolist()
            tasks.append((tid, specs, smis))
            idx_lookup[tid] = (ds_name, g.index.to_numpy())
            total_pairs += len(smis)

    _log(f"[fr3to25] Scoring {len(tasks)} molecule groups ({total_pairs:,} pairs) across {N_WORKERS} workers...")
    t0 = time.perf_counter()
    scores_out: dict[str, dict[str, np.ndarray]] = {
        ds: {"fr3to25": np.full(len(df), np.nan, dtype=np.float32)} for ds, (df, _) in datasets.items()
    }
    feat_sum = 0.0
    nn_sum = 0.0
    err_sum = 0
    done = 0
    with mp.get_context("spawn").Pool(N_WORKERS, initializer=_fr_worker_init, initargs=(fr_dir, str(NUMBA_CACHE.resolve()))) as pool:
        for tid, sc_arr, tf, tn, errs in pool.imap_unordered(_fr_worker_score_mol, tasks, chunksize=4):
            ds_name, idxs = idx_lookup[tid]
            scores_out[ds_name]["fr3to25"][idxs] = sc_arr
            feat_sum += tf
            nn_sum += tn
            err_sum += errs
            done += 1
            if done % 150 == 0 or done == len(tasks):
                _log(f"  [fr3to25] {done}/{len(tasks)} groups ({time.perf_counter()-t0:.1f}s elapsed)")
    wall = time.perf_counter() - t0
    timing = {
        "wall_s": round(wall, 2),
        "total_pairs": total_pairs,
        "wall_ms_per_pair": round(wall / max(1, total_pairs) * 1000.0, 3),
        "cpu_feat_s_sum": round(feat_sum, 2),
        "cpu_nn_s_sum": round(nn_sum, 2),
        "feat_ms_per_pair_1core": round(feat_sum / max(1, total_pairs) * 1000.0, 3),
        "nn_ms_per_pair_1core": round(nn_sum / max(1, total_pairs) * 1000.0, 3),
        "featurize_errors": int(err_sum),
    }
    _log(f"[fr3to25] Done in {wall:.1f}s ({timing['wall_ms_per_pair']:.2f} ms/pair wall, errors={err_sum})")
    _save_family_cache("fr3to25", scores_out, timing)
    return scores_out, timing


def score_fpnet_family(
    datasets: dict[str, tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]],
    oof_fold_maps: dict[str, dict[str, int]],
    all5_unseen_sets: dict[str, set[str]],
    unique_smiles: list[str],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    cached = _load_family_cache("fpnet_family", list(datasets.keys()))
    if cached is not None:
        return cached
    code_dir = str((DL_DIR / "fpnet/code").resolve())
    fp_bits_path = str((DL_DIR / "fpnet/fp_bits.npy").resolve())
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from casmi import chem as cchem, fpnet as cfp, spectra as cspec
    fp_bits = np.load(fp_bits_path)
    nbits = len(fp_bits)

    _log(f"[fpnet] Computing 10,226-bit composite FPs for {len(unique_smiles):,} unique SMILES ({N_WORKERS} workers)...")
    t0 = time.perf_counter()
    fp_map: dict[str, bytes | None] = {}
    all_ms: list[float] = []
    with mp.get_context("spawn").Pool(N_WORKERS, initializer=_fpnet_worker_init, initargs=(code_dir, fp_bits_path)) as pool:
        for res, times in pool.imap_unordered(_fpnet_worker_fp, _chunks(unique_smiles, N_WORKERS * 32)):
            for s, b in res:
                fp_map[s] = b
            all_ms.extend(times)
    t_fp = time.perf_counter() - t0
    ms_arr = np.asarray(all_ms, dtype=np.float64)
    _log(f"[fpnet] Shared FP done in {t_fp:.1f}s | p50={np.percentile(ms_arr,50):.2f}ms max={ms_arr.max():.1f}ms")

    # Build spectrum items per (ds, gid)
    key_items: dict[tuple[str, str], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for ds_name, (cands_df, scan_map) in datasets.items():
        for mid in cands_df["_gid"].unique():
            specs = scan_map.get(mid, [])[:16]
            s_it = []
            for s in specs:
                pm, pi = cfp.prep_peaks(s["mz"], s["it"], s["prec"])
                ce_ok = not np.isnan(s["ce"])
                s_it.append(dict(
                    mz=pm, it=pi, prec=s["prec"], adduct_ix=cchem.adduct_index(s["adduct"]),
                    ce=s["ce"] if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                    n_merged=min(int(s["ce_n"]), 8), mode=float(s["mode"]),
                ))
            m_it = []
            for md in (1, -1):
                grp = [s for s in specs if s["mode"] == md]
                if not grp:
                    continue
                mm, ii = cspec.merge_spectra([(s["mz"], s["it"]) for s in grp])
                prec = float(np.median([s["prec"] for s in grp]))
                pm, pi = cfp.prep_peaks(mm, ii, prec)
                ces = [s["ce"] for s in grp if not np.isnan(s["ce"])]
                ads = [s["adduct"] for s in grp]
                ad = max(ads, key=ads.count)
                m_it.append(dict(
                    mz=pm, it=pi, prec=prec, adduct_ix=cchem.adduct_index(ad),
                    ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                    n_merged=min(sum(int(s["ce_n"]) for s in grp), 8), mode=float(md),
                ))
            key_items[(ds_name, mid)] = (s_it, m_it)

    torch.set_num_threads(N_WORKERS)
    fold_logits: dict[int, dict[tuple[str, str], np.ndarray | None]] = {k: {} for k in range(5)}
    t_nn_per_fold: dict[str, float] = {}
    items_per_fold: dict[str, int] = {}

    for k in range(5):
        # Fold 0 encodes ALL keys (for fpnet_fold0 + fold0 OOF + ens5); folds 1..4 encode only fold-k OOF keys + all5_unseen keys!
        want_keys = [
            key for key in key_items
            if (k == 0)
            or (oof_fold_maps[key[0]].get(key[1], 0) == k)
            or (key[1] in all5_unseen_sets[key[0]])
        ]
        s_flat, s_sp, m_flat, m_sp = [], [], [], []
        for key in want_keys:
            si, mi = key_items[key]
            s_sp.append((len(s_flat), len(s_flat) + len(si)))
            s_flat.extend(si)
            m_sp.append((len(m_flat), len(m_flat) + len(mi)))
            m_flat.extend(mi)

        t1 = time.perf_counter()
        ck = torch.load(DL_DIR / f"fpnet/fpnet_fold{k}.pt", map_location="cpu", weights_only=True)
        net = cfp.FPNet(ck["nbits"], d=ck["d"], layers=ck["layers"], heads=ck.get("heads", 8))
        net.load_state_dict(ck["model"])
        net.eval()

        def _run_items(items: list[dict[str, Any]]) -> np.ndarray:
            parts = []
            with torch.inference_mode():
                for st in range(0, len(items), 64):
                    inp = cfp.collate(items[st:st + 64], "cpu")
                    parts.append(net(*inp)[0].float().numpy())
            return np.concatenate(parts, axis=0) if parts else np.zeros((0, nbits), np.float32)

        zs_all = _run_items(s_flat)
        zm_all = _run_items(m_flat)
        for key, (s0, s1), (m0, m1) in zip(want_keys, s_sp, m_sp):
            if s1 > s0 and m1 > m0:
                z = (1.5 * 0.5 * (zs_all[s0:s1].mean(0) + zm_all[m0:m1].mean(0))).astype(np.float32)
            elif s1 > s0:
                z = (1.5 * zs_all[s0:s1].mean(0)).astype(np.float32)
            else:
                z = None
            fold_logits[k][key] = z
        dt = time.perf_counter() - t1
        t_nn_per_fold[str(k)] = round(dt, 2)
        items_per_fold[str(k)] = len(s_flat) + len(m_flat)
        _log(f"  [fpnet_fold{k}] encoded {len(want_keys)} mols ({len(s_flat)} single + {len(m_flat)} merged items) in {dt:.1f}s")

    t_dot0 = time.perf_counter()
    scores_out: dict[str, dict[str, np.ndarray]] = {ds: {} for ds in datasets}
    for ds_name, (cands_df, _) in datasets.items():
        n = len(cands_df)
        arr_oof = np.full(n, np.nan, dtype=np.float32)
        arr_f0 = np.full(n, np.nan, dtype=np.float32)
        arr_ens5 = np.full(n, np.nan, dtype=np.float32)
        fmap = oof_fold_maps[ds_name]
        u5_set = all5_unseen_sets[ds_name]
        for mid, g in cands_df.groupby("_gid", sort=False):
            key = (ds_name, mid)
            kf = int(fmap.get(mid, 0))
            z_oof = fold_logits[kf].get(key)
            z_f0 = fold_logits[0].get(key)
            if z_oof is None or z_f0 is None:
                continue
            has_ens5 = (mid in u5_set) and all(fold_logits[j].get(key) is not None for j in range(5))
            z_ens5 = np.mean([fold_logits[j][key] for j in range(5)], axis=0).astype(np.float32) if has_ens5 else None
            idxs = g.index.to_numpy()
            c_smis = g["smiles"].astype(str).tolist()
            valid_pos = [i for i, s in enumerate(c_smis) if fp_map.get(s) is not None]
            if not valid_pos:
                continue
            F = np.stack([_unpack_bits(fp_map[c_smis[i]], nbits) for i in valid_pos], axis=0)
            arr_oof[idxs[valid_pos]] = (F @ z_oof).astype(np.float32)
            arr_f0[idxs[valid_pos]] = (F @ z_f0).astype(np.float32)
            if z_ens5 is not None:
                arr_ens5[idxs[valid_pos]] = (F @ z_ens5).astype(np.float32)
        scores_out[ds_name]["fpnet_oof"] = arr_oof
        scores_out[ds_name]["fpnet_fold0"] = arr_f0
        scores_out[ds_name]["fpnet_ens5"] = arr_ens5
    t_dot = time.perf_counter() - t_dot0
    _log(f"[fpnet] Dot-product scoring finished in {t_dot:.2f}s")

    timing = {
        "shared_fp_wall_s": round(t_fp, 2),
        "fp_ms_p50": round(float(np.percentile(ms_arr, 50)), 3),
        "fp_ms_p95": round(float(np.percentile(ms_arr, 95)), 3),
        "fp_ms_max": round(float(ms_arr.max()), 3),
        "nn_wall_s_per_fold": t_nn_per_fold,
        "items_per_fold": items_per_fold,
        "dot_wall_s": round(t_dot, 2),
        "n_single_items": sum(len(v[0]) for v in key_items.values()),
        "n_merged_items": sum(len(v[1]) for v in key_items.values()),
    }
    _save_family_cache("fpnet_family", scores_out, timing)
    return scores_out, timing


def score_sanpier_family(
    datasets: dict[str, tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]],
    unique_smiles: list[str],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    cached = _load_family_cache("sanpier_family", list(datasets.keys()))
    if cached is not None:
        return cached
    kit = DL_DIR / "sanpier_v1/casmi_spectrum_model_v1"
    pkg = types.ModuleType("_sp_kit")
    pkg.__path__ = [str(kit)]
    sys.modules["_sp_kit"] = pkg
    for nm in ("features", "model"):
        sp = importlib.util.spec_from_file_location(f"_sp_kit.{nm}", kit / f"{nm}.py")
        m = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = m
        sp.loader.exec_module(m)
    sp_feat = sys.modules["_sp_kit.features"]
    sp_mod = sys.modules["_sp_kit.model"]
    cfg = json.loads((kit / "config.json").read_text())

    _log(f"[sanpier family] Computing shared Morgan-2048 tautomer-canonical FPs for {len(unique_smiles):,} unique SMILES ({N_WORKERS} workers)...")
    t0 = time.perf_counter()
    fp_map: dict[str, bytes | None] = {}
    all_ms: list[float] = []
    with mp.get_context("spawn").Pool(N_WORKERS, initializer=_sp_worker_init) as pool:
        for res, times in pool.imap_unordered(_sp_worker_fp, _chunks(unique_smiles, N_WORKERS * 32)):
            for s, b in res:
                fp_map[s] = b
            all_ms.extend(times)
    t_fp = time.perf_counter() - t0
    ms_arr = np.asarray(all_ms, dtype=np.float64)
    _log(
        f"[sanpier family] Shared FP done in {t_fp:.1f}s | p50={np.percentile(ms_arr,50):.2f}ms "
        f"p95={np.percentile(ms_arr,95):.2f}ms p99={np.percentile(ms_arr,99):.2f}ms max={ms_arr.max():.1f}ms"
    )

    for s in unique_smiles[:10]:
        if fp_map[s] is not None:
            ref = sp_feat.structure(s, cfg["fp_bits"])[-1].astype(np.uint8)
            got = np.unpackbits(np.frombuffer(fp_map[s], dtype=np.uint8))[: cfg["fp_bits"]]
            assert np.array_equal(ref, got), f"FP parity mismatch on {s}"

    mol_spec_tensors: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None] = {}
    for ds_name, (cands_df, scan_map) in datasets.items():
        for mid in cands_df["_gid"].unique():
            recs = []
            for s in scan_map.get(mid, []):
                try:
                    pk, n = sp_feat.peaks(s["mz"], s["it"], s["prec"], cfg["max_peaks"])
                    if n >= cfg["min_peaks"]:
                        mt, ad = sp_feat.metadata(s["prec"], s["adduct"], s["raw_ion"], s["raw_ce"])
                        recs.append((pk, n, mt, ad))
                except (ValueError, TypeError):
                    continue
            if not recs:
                mol_spec_tensors[(ds_name, mid)] = None
            else:
                mol_spec_tensors[(ds_name, mid)] = (
                    torch.tensor(np.stack([v[0] for v in recs]), dtype=torch.float32),
                    torch.tensor([v[1] for v in recs], dtype=torch.long),
                    torch.tensor(np.stack([v[2] for v in recs]), dtype=torch.float32),
                    torch.tensor([v[3] for v in recs], dtype=torch.long),
                )

    valid_smiles = [s for s in unique_smiles if fp_map[s] is not None]
    smi_to_idx = {s: i for i, s in enumerate(valid_smiles)}
    F_all = np.stack([_unpack_bits(fp_map[s], cfg["fp_bits"]) for s in valid_smiles], axis=0)

    ckpts = {
        "sanpier_v1_val": DL_DIR / "sanpier_v1/casmi_spectrum_model_v1/best_validation_model.pt",
        "sanpier_v1_final": DL_DIR / "sanpier_v1/casmi_spectrum_model_v1/final_model.pt",
        "v80_val": DL_DIR / "v80/casmi_spectrum_model_ours_v80/best_validation_model.pt",
        "v80_final": DL_DIR / "v80/casmi_spectrum_model_ours_v80/final_model.pt",
        "x1full_final": DL_DIR / "x1full/final_model.pt",
    }

    torch.set_num_threads(N_WORKERS)
    scores_out: dict[str, dict[str, np.ndarray]] = {ds: {} for ds in datasets}
    nn_times: dict[str, float] = {}

    for mname, ck_path in ckpts.items():
        t1 = time.perf_counter()
        net = sp_mod.SpectrumCandidateModel(cfg)
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        net.load_state_dict(ck["state_dict"])
        net.eval()

        M_parts = []
        with torch.inference_mode():
            for st in range(0, len(F_all), 4096):
                M_parts.append(net.encode_molecules(torch.from_numpy(F_all[st:st + 4096])).numpy())
        M_all = np.concatenate(M_parts, axis=0)

        with torch.inference_mode():
            for ds_name, (cands_df, _) in datasets.items():
                arr = np.full(len(cands_df), np.nan, dtype=np.float32)
                for mid, g in cands_df.groupby("_gid", sort=False):
                    st_t = mol_spec_tensors[(ds_name, mid)]
                    if st_t is None:
                        continue
                    Z, P = net.encode_spectra(*st_t)
                    z_mean = Z.numpy().mean(axis=0)
                    p_mean = P.numpy().mean(axis=0)
                    idxs = g.index.to_numpy()
                    c_smis = g["smiles"].astype(str).tolist()
                    valid_pos = [k for k, s in enumerate(c_smis) if s in smi_to_idx]
                    if not valid_pos:
                        continue
                    u_idx = np.array([smi_to_idx[c_smis[k]] for k in valid_pos], dtype=np.int64)
                    cos_s = M_all[u_idx] @ z_mean
                    fp_s = (F_all[u_idx] @ p_mean) / float(cfg["fp_bits"])
                    comb = cos_s / float(cfg["temperature"]) + float(cfg["fp_score_weight"]) * fp_s
                    arr[idxs[valid_pos]] = comb.astype(np.float32)
                scores_out[ds_name][mname] = arr
        dt = time.perf_counter() - t1
        nn_times[mname] = round(dt, 2)
        _log(f"  [{mname}] scored all cohorts in {dt:.2f}s")

    timing = {
        "shared_fp_wall_s": round(t_fp, 2),
        "n_unique_smiles": len(unique_smiles),
        "n_valid_smiles": len(valid_smiles),
        "fp_ms_p50": round(float(np.percentile(ms_arr, 50)), 3),
        "fp_ms_p95": round(float(np.percentile(ms_arr, 95)), 3),
        "fp_ms_p99": round(float(np.percentile(ms_arr, 99)), 3),
        "fp_ms_max": round(float(ms_arr.max()), 3),
        "nn_wall_s_per_model": nn_times,
    }
    _save_family_cache("sanpier_family", scores_out, timing)
    return scores_out, timing


def main() -> None:
    t_all = time.perf_counter()
    SCORE_DIR.mkdir(parents=True, exist_ok=True)

    d04_mols = pd.read_parquet(COHORT_DIR / "dev04_cohort_mols.parquet")
    d04_cands = pd.read_parquet(COHORT_DIR / "dev04_cohort_cands.parquet")
    d04_scans = pd.read_parquet(COHORT_DIR / "dev04_cohort_scans.parquet")
    d04_cands["_gid"] = d04_cands["dataset"].astype(str) + "|" + d04_cands["molecule_id"].astype(str)
    d04_mols["_gid"] = d04_mols["dataset"].astype(str) + "|" + d04_mols["molecule_id"].astype(str)
    d04_scans["_gid"] = d04_scans["dataset"].astype(str) + "|" + d04_scans["molecule_id"].astype(str)

    ms_mols = pd.read_parquet(COHORT_DIR / "metasci_mols.parquet")
    ms_cands = pd.read_parquet(COHORT_DIR / "metasci_cands_top50.parquet")
    ms_sub = pd.read_parquet(COHORT_DIR / "metasci_sub_top25.parquet")
    ms_scans = pd.read_parquet(COHORT_DIR / "metasci_scans.parquet")
    ms_cands["_gid"] = ms_cands["molecule_id"].astype(str)
    ms_sub["_gid"] = ms_sub["molecule_id"].astype(str)
    ms_scans["_gid"] = ms_scans["molecule_id"].astype(str)

    d04_scan_map = {gid: [_scan_to_dict(r) for r in g.itertuples(index=False)] for gid, g in d04_scans.groupby("_gid", sort=False)}
    ms_scan_map = {gid: [_scan_to_dict(r) for r in g.itertuples(index=False)] for gid, g in ms_scans.groupby("_gid", sort=False)}

    datasets = {
        "dev04": (d04_cands, d04_scan_map),
        "metasci_top50": (ms_cands, ms_scan_map),
        "metasci_sub25": (ms_sub, ms_scan_map),
    }
    oof_fold_maps = {
        "dev04": dict(zip(d04_mols["_gid"], d04_mols["fp_eval_fold"].astype(int))),
        "metasci_top50": dict(zip(ms_mols["molecule_id"].astype(str), ms_mols["fp_eval_fold"].astype(int))),
        "metasci_sub25": dict(zip(ms_mols["molecule_id"].astype(str), ms_mols["fp_eval_fold"].astype(int))),
    }
    # Molecules strictly unseen by ALL 5 folds of fpnet (for 100%-unseen fpnet_ens5!):
    all5_unseen_sets = {
        "dev04": set(d04_mols.loc[d04_mols["fp_oof_fold"] < 0, "_gid"].astype(str)),
        "metasci_top50": set(ms_mols["molecule_id"].astype(str)),
        "metasci_sub25": set(ms_mols["molecule_id"].astype(str)),
    }

    all_smis = sorted(
        set(d04_cands["smiles"].dropna().astype(str))
        | set(ms_cands["smiles"].dropna().astype(str))
        | set(ms_sub["smiles"].dropna().astype(str))
    )
    _log(f"Loaded cohorts: dev04={len(d04_cands):,} rows ({d04_mols['_gid'].nunique()} mols, "
         f"fpnet_all5_unseen={len(all5_unseen_sets['dev04'])}), metasci_top50={len(ms_cands):,}, "
         f"metasci_sub25={len(ms_sub):,}, unique SMILES={len(all_smis):,}")

    # Run fr3to25 FIRST (tests Numba fix immediately!), then fpnet, then sanpier — each cached immediately!
    fr_scores, fr_time = score_fr3to25(datasets)
    fp_scores, fp_time = score_fpnet_family(datasets, oof_fold_maps, all5_unseen_sets, all_smis)
    sp_scores, sp_time = score_sanpier_family(datasets, all_smis)

    for ds_name, (df, _) in datasets.items():
        keep_cols = [c for c in ("dataset", "molecule_id", "key", "orig_row", "org_key", "rank", "base_rank", "source", "smiles", "is_answer") if c in df.columns]
        out_df = df[keep_cols].copy()
        for src in (fp_scores[ds_name], fr_scores[ds_name], sp_scores[ds_name]):
            for col, arr in src.items():
                out_df[col] = arr
        out_path = SCORE_DIR / f"{ds_name}_scores.parquet"
        out_df.to_parquet(out_path, index=False)
        _log(f"Wrote {out_path.name}: shape={out_df.shape}")

    timings = {
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "n_workers": N_WORKERS,
        "fr3to25": fr_time,
        "fpnet_family": fp_time,
        "sanpier_family": sp_time,
    }
    (SCORE_DIR / "scoring_timings.json").write_text(json.dumps(timings, indent=2))
    _log(f"ALL SCORING COMPLETE in {timings['total_wall_s']}s!")


if __name__ == "__main__":
    main()
