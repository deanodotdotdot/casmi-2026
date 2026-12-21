"""Local `dev04_cube` Evaluator for W12 FLARE v2 Upgrades (`eval_w12_dev04.py`).

STRICT CASMI LOCK: refuses any CASMI dataset (`DC.assert_no_casmi`, 0 CASMI reads).
Supports both standard `flare_maxsim_v1` checkpoints (post-SSL `#14a`) AND `flare_maxsim_w12`
checkpoints with `MultiSpecPeakCrossAttention` (`#17` mechanism).

Evaluates:
  1. Step-0 parity check (`max_abs_diff <= 1e-5` vs `dev04_cube/channels/flare_v1_v2.parquet`
     `flare_v2_score_fe` when scoring `flare_v2_ema.pt` or a step-0 `FlareW12Model`).
  2. Gate #4 within-molecule std parity ratio vs shipped `flare_v2_score_fe`.
  3. Three 0%-shrinkage, frozen-prior integration modes (per 4 Dec 2026 ruling):
       - `replace_vm`: 100% variance-matched replacement
       - `oof_add_vm`: 5-fold OOF non-negative additive channel (`w >= 0` in `[0.0, 0.25]`)
       - `oof_regime_vm`: 5-fold OOF regime-gated additive channel (`w_heavy_cho` on `mw > 348 Da & CHO`,
         `w_other` elsewhere, both in `[0.0, 0.25]`, exact `0.0%` per-molecule shrinkage)
  4. Official `pipeline/evaluation/judge.py cube --tier dev04 --baseline wave_d_s4_t1a`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shutil
import subprocess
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
import torch  # noqa: E402

from pipeline.evaluation import dev04_cube as DC  # noqa: E402
from pipeline.flare.graph_data import (  # noqa: E402
    check_simulable_smiles,
    collate_compact_graphs,
    featurize_compact_graph,
    move_graph_batch,
)
from pipeline.flare.multispec_attn import FlareW12Model  # noqa: E402
from pipeline.isomer_rank import contrastive  # noqa: E402
from pipeline.isomer_rank.featurise import Batch, query_batch  # noqa: E402
from pipeline.isomer_rank.stage import read_spectra  # noqa: E402
from pipeline.paths import DEV04_CUBE, OUT  # noqa: E402

ADDITIVE_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
GATE4_MAX_STD_RATIO = 1.25


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mean_within_mol_std(scores: np.ndarray, mol: np.ndarray) -> float:
    x = np.asarray(scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    fin = np.isfinite(x)
    if not fin.any():
        return 0.0
    mf, xf = m[fin], x[fin]
    n_mol = int(mf.max()) + 1
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0
    if not valid.any():
        return 0.0
    mu = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    diff = xf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    return float(np.mean(np.sqrt(np.maximum(var[valid], 0.0))))


def _per_mol_zscore(x: np.ndarray, m: np.ndarray, n_mol: int) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return out
    mf, xf = m[fin], x[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    mu = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    diff = xf - mu[mf]
    var = np.bincount(mf, weights=diff * diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0)
    sd = np.sqrt(np.maximum(var, 0.0))
    ok = (cnt >= 2.0) & (sd > 1e-12)
    out[fin] = np.where(ok[mf], diff / np.where(ok[mf], sd[mf], 1.0), 0.0)
    return out


def match_per_mol_mean_std(raw: np.ndarray, ref: np.ndarray, mol: np.ndarray) -> np.ndarray:
    """Exact per-molecule mean & sample-std matching to `ref` (0.0% spectral-to-prior shrinkage)."""
    m = np.asarray(mol, dtype=np.int64)
    if len(raw) == 0:
        return raw.copy()
    n_mol = int(m.max()) + 1
    fin = np.isfinite(raw) & np.isfinite(ref)
    if not fin.any():
        return ref.copy()

    mf = m[fin]
    cnt = np.bincount(mf, minlength=n_mol).astype(np.float64)
    valid = cnt >= 2.0

    rf = ref[fin]
    r_mean = np.bincount(mf, weights=rf, minlength=n_mol) / np.maximum(cnt, 1.0)
    r_diff = rf - r_mean[mf]
    r_std = np.sqrt(np.maximum(np.bincount(mf, weights=r_diff * r_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))

    xf = raw[fin]
    x_mean = np.bincount(mf, weights=xf, minlength=n_mol) / np.maximum(cnt, 1.0)
    x_diff = xf - x_mean[mf]
    x_std = np.sqrt(np.maximum(np.bincount(mf, weights=x_diff * x_diff, minlength=n_mol) / np.maximum(cnt - 1.0, 1.0), 0.0))

    ok = valid & (r_std > 1e-12) & (x_std > 1e-12)
    scale = np.where(ok, r_std / np.where(ok, x_std, 1.0), 1.0)
    matched = np.where(ok[mf], r_mean[mf] + x_diff * scale[mf], rf)
    out = ref.copy()
    out[fin] = matched
    return out


def variance_matched_blend(ref_scores: np.ndarray, new_scores: np.ndarray, mol: np.ndarray, *, w_new: float) -> np.ndarray:
    ref = np.asarray(ref_scores, dtype=np.float64)
    new = np.asarray(new_scores, dtype=np.float64)
    m = np.asarray(mol, dtype=np.int64)
    n_mol = int(m.max()) + 1 if len(m) else 0
    z_ref = _per_mol_zscore(ref, m, n_mol)
    z_new = _per_mol_zscore(new, m, n_mol)
    both = np.isfinite(z_ref) & np.isfinite(z_new)
    raw = np.where(both, (1.0 - float(w_new)) * z_ref + float(w_new) * z_new, np.where(np.isfinite(z_ref), z_ref, z_new))
    return match_per_mol_mean_std(raw, ref, m)


def _fast_mrr(scores: np.ndarray, mol: np.ndarray, is_ans: np.ndarray) -> float:
    ans_pos = np.flatnonzero(is_ans & np.isfinite(scores))
    if len(ans_pos) == 0:
        return 0.0
    mrr_sum = 0.0
    for ap in ans_pos:
        mi = mol[ap]
        row_s = scores[mol == mi]
        rank = 1 + int(np.sum(row_s > scores[ap]))
        mrr_sum += 1.0 / rank
    return mrr_sum / len(ans_pos)


def oof_additive_blend(
    ref_scores: np.ndarray,
    new_scores: np.ndarray,
    is_answer: np.ndarray,
    mol_keys: np.ndarray,
    mol_idx: np.ndarray,
    *,
    regime_mask: np.ndarray | None = None,
    grid: tuple[float, ...] = ADDITIVE_GRID,
    n_folds: int = 5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """5-fold OOF non-negative additive channel (`w >= 0` in `[0.0, 0.25]`), optionally regime-gated."""
    ref = np.asarray(ref_scores, dtype=np.float64)
    new = np.asarray(new_scores, dtype=np.float64)
    ans = np.asarray(is_answer, dtype=bool)
    m = np.asarray(mol_idx, dtype=np.int64)
    n_mol = int(m.max()) + 1 if len(m) else 0
    z_ref = _per_mol_zscore(ref, m, n_mol)
    z_new = _per_mol_zscore(new, m, n_mol)

    uniq_mols = np.unique(mol_keys)
    mol_fold = {
        str(k): int.from_bytes(hashlib.blake2b(str(k).encode("utf-8"), digest_size=4).digest(), "little") % n_folds
        for k in uniq_mols
    }
    row_fold = np.array([mol_fold[str(k)] for k in mol_keys], dtype=np.int64)

    oof_raw = np.full(len(ref), np.nan, dtype=np.float64)
    fold_weights: dict[str, Any] = {}

    for f in range(n_folds):
        tr = row_fold != f
        va = row_fold == f

        if regime_mask is None:
            best_w = 0.0
            best_mrr = -1.0
            both_tr = np.isfinite(z_ref[tr]) & np.isfinite(z_new[tr])
            for w in grid:
                sc = np.where(both_tr, (1.0 - w) * z_ref[tr] + w * z_new[tr], np.where(np.isfinite(z_ref[tr]), z_ref[tr], z_new[tr]))
                mrr = _fast_mrr(sc, m[tr], ans[tr])
                if mrr > best_mrr:
                    best_mrr = mrr
                    best_w = float(w)
            fold_weights[f"fold_{f}"] = best_w
            both_va = np.isfinite(z_ref[va]) & np.isfinite(z_new[va])
            oof_raw[va] = np.where(
                both_va,
                (1.0 - best_w) * z_ref[va] + best_w * z_new[va],
                np.where(np.isfinite(z_ref[va]), z_ref[va], z_new[va]),
            )
        else:
            rm = np.asarray(regime_mask, dtype=bool)
            chosen: dict[str, float] = {}
            for rname, rflag in (("heavy_cho", True), ("other", False)):
                sub_tr = tr & (rm == rflag)
                sub_va = va & (rm == rflag)
                best_w = 0.0
                best_mrr = -1.0
                both_tr = np.isfinite(z_ref[sub_tr]) & np.isfinite(z_new[sub_tr])
                for w in grid:
                    sc = np.where(both_tr, (1.0 - w) * z_ref[sub_tr] + w * z_new[sub_tr], np.where(np.isfinite(z_ref[sub_tr]), z_ref[sub_tr], z_new[sub_tr]))
                    mrr = _fast_mrr(sc, m[sub_tr], ans[sub_tr])
                    if mrr > best_mrr:
                        best_mrr = mrr
                        best_w = float(w)
                chosen[rname] = best_w
                both_va = np.isfinite(z_ref[sub_va]) & np.isfinite(z_new[sub_va])
                oof_raw[sub_va] = np.where(
                    both_va,
                    (1.0 - best_w) * z_ref[sub_va] + best_w * z_new[sub_va],
                    np.where(np.isfinite(z_ref[sub_va]), z_ref[sub_va], z_new[sub_va]),
                )
            fold_weights[f"fold_{f}"] = chosen

    matched = match_per_mol_mean_std(oof_raw, ref, m)
    return matched, fold_weights


def score_w12_on_cube(
    ckpt_path: Path,
    base: pd.DataFrame,
    *,
    datasets: tuple[str, ...] = DC.DEV_DATASETS,
    device: str = "cpu",
    threads: int = 4,
    processes: int = 4,
    mol_batch_size: int = 256,
) -> np.ndarray:
    """Score a `FlareW12Model` checkpoint (with or without `MultiSpecPeakCrossAttention`) on `dev04_cube`."""
    DC.assert_no_casmi(list(datasets))
    torch.set_num_threads(max(1, int(threads)))
    dev = torch.device(device if device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model, rec = FlareW12Model.load(ckpt_path, device=dev)
    model.eval()

    # Fast path for standard flare_maxsim_v1 checkpoints (e.g. Arm B without MultiSpec): use flare_scorer.score_shortlist
    if not model.use_multispec_attn and rec.get("checkpoint_kind") in ("flare_maxsim_v1", "flare_maxsim_v3"):
        from pipeline.flare import scorer as flare_scorer

        del model
        out = np.full(len(base), np.nan, dtype=np.float64)
        ds_col = base["dataset"].astype(str).to_numpy()
        sl_col = base["in_shortlist"].to_numpy(dtype=bool)
        for ds in datasets:
            idx = np.flatnonzero((ds_col == ds) & sl_col)
            if len(idx) == 0:
                continue
            sub = base.iloc[idx]
            spec_path = DC._spectra_parquet_for(ds)
            mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
            mol_map = {m: i for i, m in enumerate(mols)}
            mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
            short_arr = np.arange(len(idx), dtype=np.int64)
            smis = sub["smiles"].astype(str).tolist()
            spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)
            log(f"  FLARE fast-path scoring {ds}: {len(mols)} mols, {len(idx):,} shortlisted rows (threads={threads}, procs={processes})...")
            res = flare_scorer.score_shortlist(
                ckpt_path,
                mol_arr,
                short_arr,
                smis,
                spec_tbl,
                len(mols),
                adduct_weights_table="formate_equal",
                pooling="weighted-mean",
                flare_mode="combined",
                strip_stereo=False,
                device=device,
                threads=threads,
                processes=processes,
                cache_dir=False,
            )
            out[idx] = res["flare_score"]
        return out

    adduct_tbl = contrastive.resolve_adduct_weights("formate_equal")

    out = np.full(len(base), np.nan, dtype=np.float64)
    ds_col = base["dataset"].astype(str).to_numpy()
    sl_col = base["in_shortlist"].to_numpy(dtype=bool)

    def _feat_one(s: str) -> dict[str, Any] | None:
        c = check_simulable_smiles(s, strip_stereo=False)
        return featurize_compact_graph(c, canonicalized=True, strip_stereo=False, fp16_x=True) if c is not None else None

    for ds in datasets:
        idx = np.flatnonzero((ds_col == ds) & sl_col)
        if len(idx) == 0:
            continue
        sub = base.iloc[idx]
        spec_path = DC._spectra_parquet_for(ds)
        mols = sorted(sub["molecule_id"].astype(str).unique().tolist())
        mol_map = {m: i for i, m in enumerate(mols)}
        mol_arr = sub["molecule_id"].astype(str).map(mol_map).to_numpy(dtype=np.int64)
        smis = sub["smiles"].astype(str).tolist()
        spec_tbl = read_spectra(spec_path, mols, ranker_columns=True)

        # 1. Encode all spectra (grouped by molecule when multispec_attn is enabled!)
        mzs, its, precs, ads, insts, ens = contrastive.query_inputs(spec_tbl)
        spec_mols = np.asarray(spec_tbl["mol"], dtype=np.int64)
        has_peaks = np.array([len(m) > 0 for m in mzs], dtype=bool)
        w_all = contrastive.adduct_weights(ads, adduct_tbl)
        keep_idx = np.flatnonzero(has_peaks & (w_all > 0))
        if len(keep_idx) == 0:
            continue

        # Sort kept spectra by molecule so each molecule's sibling spectra stay in one batch
        order_s = keep_idx[np.argsort(spec_mols[keep_idx], kind="mergesort")]
        s_mols = spec_mols[order_s]
        s_weights = w_all[order_s]

        spec_enc_by_mol: dict[int, list[tuple[float, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            start = 0
            while start < len(order_s):
                end = min(start + 128, len(order_s))
                while end < len(order_s) and s_mols[end] == s_mols[end - 1]:
                    end += 1
                sl_idx = order_s[start:end]
                b = query_batch(
                    [mzs[i] for i in sl_idx],
                    [its[i] for i in sl_idx],
                    [precs[i] for i in sl_idx],
                    [ads[i] for i in sl_idx],
                    [insts[i] for i in sl_idx],
                    [ens[i] for i in sl_idx],
                    intensity_transform=getattr(model.base, "intensity_transform", "linear"),
                )
                b_dev = Batch(b.spec.to(dev), b.adduct.to(dev), b.instrument.to(dev), b.energy.to(dev))
                mids_t = torch.tensor(s_mols[start:end], dtype=torch.long, device=dev)
                so = model.encode_spectra(b_dev, mol_ids=mids_t)
                pt = so["peak_tokens"].cpu()
                pw = so["peak_weights"].cpu()
                gv = so["global_vec"].cpu()
                pm = so["peak_mask"].cpu()
                for j in range(end - start):
                    mi = int(s_mols[start + j])
                    valid = pm[j]
                    spec_enc_by_mol.setdefault(mi, []).append((float(s_weights[start + j]), pt[j, valid], pw[j, valid], gv[j]))
                start = end

        # 2. Featurize & encode unique SMILES in parallel via ThreadPoolExecutor (RDKit releases GIL)
        uniq_smis, inv_smi = np.unique(np.asarray(smis, dtype=object), return_inverse=True)
        uniq_list = uniq_smis.tolist()
        n_feat_w = max(1, int(processes))
        if n_feat_w > 1 and len(uniq_list) > 64:
            with ThreadPoolExecutor(max_workers=n_feat_w) as ex:
                graphs = list(ex.map(_feat_one, uniq_list))
        else:
            graphs = [_feat_one(s) for s in uniq_list]
        valid_u = [ui for ui, g in enumerate(graphs) if g is not None]

        mol_enc: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=False):
            for bi in range(0, len(valid_u), mol_batch_size):
                bu = valid_u[bi : bi + mol_batch_size]
                gb = move_graph_batch(collate_compact_graphs([graphs[u] for u in bu]), dev)
                mo = model.encode_molecules(gb)
                at = mo["atom_tokens"].cpu().to(torch.float16).float()
                gv = mo["global_vec"].cpu()
                for j, ui in enumerate(bu):
                    na = int(graphs[ui]["num_atoms"])
                    mol_enc[ui] = (at[j, :na], gv[j])

        # 3. Score shortlisted rows per molecule & adduct-weight pool
        alpha_f = float(model.base.scorer.alpha.detach().item())
        gamma_f = float(model.base.scorer.gamma.detach().item())
        ds_scores = np.full(len(idx), np.nan, dtype=np.float64)
        for mi in range(len(mols)):
            slist = spec_enc_by_mol.get(mi)
            if not slist:
                continue
            r_pos = np.flatnonzero(mol_arr == mi)
            if len(r_pos) == 0:
                continue
            w_sum = sum(w for w, _, _, _ in slist)
            if w_sum <= 0.0:
                continue
            for rp in r_pos:
                ui = int(inv_smi[rp])
                me = mol_enc.get(ui)
                if me is None:
                    continue
                at_m, gv_m = me
                acc = 0.0
                for w, pt_s, pw_s, gv_s in slist:
                    if pt_s.shape[0] == 0 or at_m.shape[0] == 0:
                        continue
                    sim = torch.matmul(pt_s, at_m.t())
                    p2a = float((sim.max(dim=1).values * pw_s).sum().item())
                    a2p = float(sim.max(dim=0).values.mean().item())
                    ms = alpha_f * p2a + (1.0 - alpha_f) * a2p
                    gl = float(torch.dot(gv_s, gv_m).item())
                    sc = ms + gamma_f * gl
                    acc += w * sc
                ds_scores[rp] = acc / w_sum
        out[idx] = ds_scores
        log(f"  Scored {ds}: {len(mols)} mols, {len(idx):,} shortlisted rows.")
    return out


def compute_standalone_mrr25(
    scores: np.ndarray,
    ref_scores: np.ndarray,
    base: pd.DataFrame,
    mols_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute standalone raw MRR@25 (shortlist rows) on key dev04 slices vs shipped FLARE v2."""
    dev_mask = mols_df["fold"].astype(str).to_numpy() != "external_check"
    el_all = DC.molecule_element_classes(mols_df)
    meta_map = {
        (str(d), str(m)): (str(d), str(el), bool(pub))
        for d, m, el, pub, keep in zip(
            mols_df["dataset"], mols_df["molecule_id"], el_all, mols_df["pubchem_only"], dev_mask
        )
        if keep
    }
    sl = base["in_shortlist"].to_numpy(dtype=bool)
    sub_idx = np.flatnonzero(sl)
    ds_arr = base["dataset"].astype(str).to_numpy()[sub_idx]
    mid_arr = base["molecule_id"].astype(str).to_numpy()[sub_idx]
    ans_arr = base["is_answer"].to_numpy(dtype=bool)[sub_idx]
    s_new = scores[sub_idx]
    s_ref = ref_scores[sub_idx]

    by_mol: dict[tuple[str, str], list[int]] = {}
    for pos, (d, m) in enumerate(zip(ds_arr, mid_arr)):
        k = (d, m)
        if k in meta_map:
            by_mol.setdefault(k, []).append(pos)

    def _mrr25_one(vals: np.ndarray, ans_m: np.ndarray) -> float:
        fin = np.isfinite(vals)
        if not (fin & ans_m).any():
            return 0.0
        a_score = float(np.max(vals[fin & ans_m]))
        rank = 1 + int(np.sum(vals[fin] > a_score))
        return (1.0 / rank) if rank <= 25 else 0.0

    slices: dict[str, list[tuple[float, float]]] = {
        "np_0_4": [], "np_cho": [], "enveda_0_4": [], "timsbench": [], "gnps_0_4": [], "dev_pubchem_only": []
    }
    for k, idxs in by_mol.items():
        d, el, pub = meta_map[k]
        ia = np.asarray(idxs, dtype=np.int64)
        an = ans_arr[ia]
        m_new = _mrr25_one(s_new[ia], an)
        m_ref = _mrr25_one(s_ref[ia], an)
        if d in ("enveda_natural_products", "timsbench_plant_standards", "public_natural_products"):
            slices["np_0_4"].append((m_ref, m_new))
            if el == "CHO":
                slices["np_cho"].append((m_ref, m_new))
        if d == "enveda_natural_products":
            slices["enveda_0_4"].append((m_ref, m_new))
        if d == "timsbench_plant_standards":
            slices["timsbench"].append((m_ref, m_new))
        if d == "gnps_timstof_stress":
            slices["gnps_0_4"].append((m_ref, m_new))
        if pub:
            slices["dev_pubchem_only"].append((m_ref, m_new))

    out: dict[str, Any] = {}
    for sname, pairs in slices.items():
        if not pairs:
            continue
        b_m = float(np.mean([p[0] for p in pairs]))
        v_m = float(np.mean([p[1] for p in pairs]))
        out[sname] = {"n": len(pairs), "base_mrr25": round(b_m, 4), "new_mrr25": round(v_m, 4), "diff": round(v_m - b_m, 4)}
    return out


def clone_cube_writable(src_cube: Path, dst_cube: Path) -> Path:
    if dst_cube.exists():
        shutil.rmtree(dst_cube)
    shutil.copytree(src_cube, dst_cube)
    for p in [dst_cube] + list(dst_cube.rglob("*")):
        try:
            mode = p.stat().st_mode
            p.chmod(mode | 0o200 | (0o100 if p.is_dir() else 0))
        except OSError:
            pass
    return dst_cube


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate W12 FLARE v2 upgrades on dev04_cube (0 CASMI reads).")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--scores-cache", type=Path, default=None, help="Optional raw_scores.npy save/reuse path")
    ap.add_argument("--parity-only", action="store_true", help="Fast step-0 parity check on timsbench_plant_standards")
    ap.add_argument("--work-cube", type=Path, default=OUT / "track3_w12_flare_v2_upgrades" / "dev04_cube")
    ap.add_argument("--out-json", type=Path, default=ROOT / "pipeline" / "results" / "track3_w12_flare_v2_upgrades" / "eval_dev04.json")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args(argv)

    base = pq.read_table(DEV04_CUBE / "base_candidates.parquet").to_pandas()
    DC.assert_no_casmi(base["dataset"].astype(str).unique().tolist())
    fl12 = pq.read_table(DEV04_CUBE / "channels" / "flare_v1_v2.parquet").to_pandas()
    fl_ref = fl12["flare_v2_score_fe"].to_numpy(dtype=np.float64)

    if args.parity_only:
        ds_list = ("timsbench_plant_standards",)
        sc = score_w12_on_cube(args.ckpt, base, datasets=ds_list, device=args.device, threads=args.threads, processes=args.processes)
        fin = np.isfinite(sc) & np.isfinite(fl_ref)
        max_diff = float(np.max(np.abs(sc[fin] - fl_ref[fin]))) if fin.any() else float("nan")
        mean_diff = float(np.mean(np.abs(sc[fin] - fl_ref[fin]))) if fin.any() else float("nan")
        rec = {
            "schema_version": "w12_flare_step0_parity/v1",
            "ckpt": str(args.ckpt),
            "datasets": list(ds_list),
            "n_rows_compared": int(fin.sum()),
            "max_abs_diff": max_diff,
            "mean_abs_diff": mean_diff,
            "passed_le_1e5": bool(max_diff <= 1e-5),
            "casmi_files_read": 0,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        log(f"Step-0 parity ({ds_list}): max_abs_diff={max_diff:.3e}, passed={rec['passed_le_1e5']}")
        return 0 if rec["passed_le_1e5"] else 1

    # Build molecule metadata masks: heavy_cho, np_only, multispec (n_spectra >= 2)
    mols_df = pq.read_table(DEV04_CUBE / "molecules.parquet").to_pandas()
    el_classes = DC.molecule_element_classes(mols_df)
    mol_meta = {
        (str(d), str(m)): (bool(not l), str(el) == "CHO", int(ns) >= 2, str(d) in DC.NP_DATASETS)
        for d, m, l, el, ns in zip(
            mols_df["dataset"], mols_df["molecule_id"], mols_df["is_light_le348"], el_classes, mols_df["n_spectra"]
        )
    }
    heavy_cho_mask = np.array(
        [
            (mol_meta.get((str(d), str(m)), (False, False, False, False))[:2] == (True, True))
            for d, m in zip(base["dataset"], base["molecule_id"])
        ],
        dtype=bool,
    )
    multispec_k2_mask = np.array(
        [
            bool(mol_meta.get((str(d), str(m)), (False, False, False, False))[2])
            for d, m in zip(base["dataset"], base["molecule_id"])
        ],
        dtype=bool,
    )
    np_only_mask = np.array(
        [
            bool(mol_meta.get((str(d), str(m)), (False, False, False, False))[3])
            for d, m in zip(base["dataset"], base["molecule_id"])
        ],
        dtype=bool,
    )

    mols_all = (base["dataset"].astype(str) + "::" + base["molecule_id"].astype(str)).to_numpy()
    _, mol_idx = np.unique(mols_all, return_inverse=True)
    is_ans = base["is_answer"].to_numpy(dtype=bool)

    if args.scores_cache is not None and args.scores_cache.is_file():
        log(f"Loading cached raw scores from {args.scores_cache}...")
        fl_new = np.load(args.scores_cache)
        if len(fl_new) != len(base):
            raise ValueError(f"Cached scores len {len(fl_new)} != base len {len(base)}")
    else:
        fl_new = score_w12_on_cube(
            args.ckpt, base, datasets=DC.DEV_DATASETS,
            device=args.device, threads=args.threads, processes=args.processes,
        )
        if args.scores_cache is not None:
            args.scores_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(args.scores_cache, fl_new)
            log(f"Saved raw scores cache -> {args.scores_cache}")

    standalone = compute_standalone_mrr25(fl_new, fl_ref, base, mols_df)
    log(f"Standalone raw MRR@25 vs shipped FLARE v2: {standalone}")

    new_std = mean_within_mol_std(fl_new, mol_idx)
    base_std = mean_within_mol_std(fl_ref, mol_idx)
    ratio = new_std / max(base_std, 1e-12)
    gate4 = {
        "new_std": round(new_std, 6),
        "base_std": round(base_std, 6),
        "ratio": round(ratio, 4),
        "passed": bool(max(ratio, 1.0 / max(ratio, 1e-12)) <= GATE4_MAX_STD_RATIO),
    }

    fl_replace_vm = variance_matched_blend(fl_ref, fl_new, mol_idx, w_new=1.0)
    fl_blend50_vm = variance_matched_blend(fl_ref, fl_new, mol_idx, w_new=0.50)
    fl_w05_vm = variance_matched_blend(fl_ref, fl_new, mol_idx, w_new=0.05)
    fl_w10_vm = variance_matched_blend(fl_ref, fl_new, mol_idx, w_new=0.10)
    fl_w15_vm = variance_matched_blend(fl_ref, fl_new, mol_idx, w_new=0.15)
    fl_oof_add_vm, w_add = oof_additive_blend(fl_ref, fl_new, is_ans, mols_all, mol_idx, regime_mask=None)
    fl_oof_reg_vm, w_reg = oof_additive_blend(fl_ref, fl_new, is_ans, mols_all, mol_idx, regime_mask=heavy_cho_mask)

    # 5-fold OOF fit on np_0_4 molecules ONLY (avoids 70% GNPS dominating OOF weight selection)
    fl_oof_np_only_vm, w_np_only = oof_additive_blend(
        fl_ref, fl_new, is_ans & np_only_mask, mols_all, mol_idx, regime_mask=None
    )

    # K >= 2 multi-spectrum regime gating (w > 0 ONLY on molecules with >= 2 query spectra; w = 0 on single-spec)
    fl_k2_oof_raw, w_k2_oof = oof_additive_blend(
        fl_ref, fl_new, is_ans & np_only_mask & multispec_k2_mask, mols_all, mol_idx, regime_mask=None
    )
    fl_oof_k2_vm = np.where(multispec_k2_mask, fl_k2_oof_raw, fl_ref)
    fl_w10_k2_vm = np.where(multispec_k2_mask, fl_w10_vm, fl_ref)

    chan_df = pd.DataFrame({
        "dataset": base["dataset"],
        "molecule_id": base["molecule_id"],
        "key": base["key"],
        "orig_row": base["orig_row"],
        "w12_raw": fl_new,
        "w12_replace_vm": fl_replace_vm,
        "w12_blend50_vm": fl_blend50_vm,
        "w12_w05_vm": fl_w05_vm,
        "w12_w10_vm": fl_w10_vm,
        "w12_w15_vm": fl_w15_vm,
        "w12_oof_add_vm": fl_oof_add_vm,
        "w12_oof_regime_vm": fl_oof_reg_vm,
        "w12_oof_np_only_vm": fl_oof_np_only_vm,
        "w12_oof_k2_vm": fl_oof_k2_vm,
        "w12_w10_k2_vm": fl_w10_k2_vm,
    })
    work_cube = clone_cube_writable(DEV04_CUBE, args.work_cube)
    chan_path = work_cube.parent / "w12_flare_channel.parquet"
    pq.write_table(pa.Table.from_pandas(chan_df, preserve_index=False), chan_path, compression="zstd")
    subprocess.run(
        [
            sys.executable, "-I",
            str(ROOT / "pipeline" / "evaluation" / "dev04_cube.py"),
            "register-channel", "--cube", str(work_cube), "--name", "w12_flare", "--parquet", str(chan_path),
        ],
        check=True,
    )

    variants = {
        "replace_vm": 'flare_v2_col=["w12_flare","w12_replace_vm"]',
        "blend50_vm": 'flare_v2_col=["w12_flare","w12_blend50_vm"]',
        "w05_vm": 'flare_v2_col=["w12_flare","w12_w05_vm"]',
        "w10_vm": 'flare_v2_col=["w12_flare","w12_w10_vm"]',
        "w15_vm": 'flare_v2_col=["w12_flare","w12_w15_vm"]',
        "oof_add_vm": 'flare_v2_col=["w12_flare","w12_oof_add_vm"]',
        "oof_regime_vm": 'flare_v2_col=["w12_flare","w12_oof_regime_vm"]',
        "oof_np_only_vm": 'flare_v2_col=["w12_flare","w12_oof_np_only_vm"]',
        "oof_k2_vm": 'flare_v2_col=["w12_flare","w12_oof_k2_vm"]',
        "w10_k2_vm": 'flare_v2_col=["w12_flare","w12_w10_k2_vm"]',
    }
    judge_results: dict[str, Any] = {}
    for vname, ov in variants.items():
        v_out = work_cube.parent / f"judge_{vname}.json"
        subprocess.run(
            [
                sys.executable, "-I",
                str(ROOT / "pipeline" / "evaluation" / "judge.py"),
                "cube", "--cube", str(work_cube), "--tier", "dev04",
                "--baseline", "wave_d_s4_t1a", "--preset", "wave_d_s4_t1a",
                "--branch", "exp-w12-flare-v2-upgrades", "--track", "track3",
                "--override", ov, "--out-json", str(v_out),
            ],
            check=True,
        )
        judge_results[vname] = json.loads(v_out.read_text(encoding="utf-8"))

    report = {
        "schema_version": "w12_flare_dev04_eval/v2",
        "ckpt": str(args.ckpt),
        "casmi_files_read": 0,
        "standalone_mrr25": standalone,
        "gate4_std_parity": gate4,
        "oof_add_weights": w_add,
        "oof_regime_weights": w_reg,
        "oof_np_only_weights": w_np_only,
        "oof_k2_weights": w_k2_oof,
        "judge_baseline_note": "Official dev04_cube baseline wave_d_s4_t1a (batch_delta_net/lib_t1a_v2 channels not in dev04_cube; nolib mode is library-independent).",
        "judge": judge_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote W12 dev04_cube evaluation report -> {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
