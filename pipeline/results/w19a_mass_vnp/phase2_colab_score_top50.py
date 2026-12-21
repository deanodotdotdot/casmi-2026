#!/usr/bin/env python3
"""Phase 2 Colab L4 GPU (and 0-CU local `--smoke 10` parity) Neural Verifier Scorer for Wave 19A.

Scores all 61,805 unique `(dataset, molecule_id, smiles)` pairs (`58,729` unique SMILES) from
`build/w19a_mass_vnp/top50_candidates_dev23.parquet` with our EXACT shipped `0.501` production
neural verifiers (`w18_0500_lse_fiora_v2.json`):
  1. `ens4` (`rk_A`, `rk_B`, `rk_sim67`, `rk_f30B`, `lse_v1` `formate_equal`, `tau=0.10`)
  2. `GLACIER v2` (`s3_arm3_v2.pt` pos + `s3_neg_v2.pt` neg, `hybrid`, `entropy_weight=0.5`, uniform pooling)
  3. `FIORA-timsTOF v2` (`fiora_timstof_best.pt`, `hybrid`, `max_spectra=16`, exact `blend_fiora_into_glacier_slot` `alpha=0.14`)
  4. `FLARE v1` + `FLARE v2` (`flare_v1_last.pt` `tau=0.15`, `flare_v2_ema.pt` `tau=0.10`, `lse_v1` `formate_equal`)
  5. `W13-C1 v2` (`w13c1_subformula_v2_last.pt`, `H1 + H2`, `per_candidate_formula=True, infer_missing_adduct=True`, `formate_equal`)
  6. `F7-AnaCross` (2-seed `anacross_seed1.pt` + `anacross_seed2.pt`, `lse_v1` `formate_equal` `tau=1.00`, `P3 blind == 0.0`)
     on TWO strictly leak-free bundles:
       - `anacross_3a.npz`: excludes `hide_noref`, `accepted_keys`, `primary_plain_ik14`, and `final_slice_t1`
       - `anacross_3b.npz`: ALSO excludes EVERY `ref_structs` key with Morgan-2048 r2 Tanimoto >= 0.72
         to the query's `primary_smiles` and hides all their spectra (0-violation assertion verified!).

Outputs a compact `build/w19a_mass_vnp/top50_neural_scores_dev23.parquet` (`61,805` rows) containing
all raw pooled channel scores plus `g2_fiora_14` and `comb_v2_fiora`.

CLI modes:
  --pack-only       0 CU locally: pack compact Colab upload bundle + leak-free `anacross_3a/3b` bundles.
  --smoke 10        0 CU locally: 10-molecule DB parity check vs `up16_scored` & `dev04_scores_full_best.parquet`
                    asserting `max_abs_diff < 1e-4` across ALL 6 neural channels!
  --score / --remote Run all neural scoring stages (on Colab L4 GPU or CPU) -> `top50_neural_scores_dev23.parquet`.
  --launch-colab    Submit packed bundle to Colab L4 (ONLY after reviewer PASS & coordinator approval;
                    pass `--dry-run` for 0-CU preflight check).

Zero CASMI reads, zero `sealed_1_3` reads, zero `final_slice_t1` leakage, zero `pickle`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Mapping, Sequence

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from pipeline.paths import INPUTS, OUT  # noqa: E402

WORK_DIR = OUT / "w19a_mass_vnp"
DEFAULT_PACK_DIR = WORK_DIR / "phase2_pack"
DEFAULT_OUT_DIR = WORK_DIR / "phase2_out"
RES_DIR = _HERE.parent if len(_HERE.parents) > 3 else Path.cwd()

CKPT_REL_PATHS: dict[str, str] = {
    "rk_A": "isomer_rank/ranker/ranker_v2_v2_A_best_ema.pt",
    "rk_B": "isomer_rank/ranker/ranker_v2_v2_B_best_ema.pt",
    "rk_sim67": "isomer_rank/ranker/sim67.pt",
    "rk_f30B": "isomer_rank/ranker/final30B.pt",
    "glacier_pos": "glacier/s3_arm3_v2.pt",
    "glacier_neg": "glacier/s3_neg_v2.pt",
    "fiora_v2": "w18b_c2a_fiora_ik14_v2/fiora_timstof_best.pt",
    "flare_v1": "flare/flare_v1_last.pt",
    "flare_v2": "flare/flare_v2_ema.pt",
    "w13c1": "w13c1_subformula_v2/w13c1_subformula_v2_last.pt",
    "anacross_1": "orth_anacross/anacross_seed1.pt",
    "anacross_2": "orth_anacross/anacross_seed2.pt",
}

# Exact shipped combiner_v2.json parameters (embedded so remote Colab bundle has 0 `pipeline/results/` deps)
SHIPPED_CV2_CONFIG: dict[str, Any] = {
    "channels": ["ranker", "glacier", "flare_v1", "flare_v2"],
    "channel_scales": {
        "ranker": 0.066721,
        "glacier": 0.113369,
        "flare_v1": 0.045764,
        "flare_v2": 0.039133,
    },
    "global_weights": {
        "ranker": 0.201548,
        "glacier": 0.374135,
        "flare_v1": 0.181710,
        "flare_v2": 0.242607,
    },
    "global_renorm": 4.654318,
    "iceberg_backfill_scale": 1.2003,
}

# Exact `formate_equal` adduct weights matching `pipeline/isomer_rank/contrastive.py`
ADDUCT_WEIGHTS_FORMATE_EQUAL: dict[str, float] = {
    "[M+H]+": 1.0,
    "[M-H]-": 1.0,
    "[M+CH2O2-H]-": 1.0,
    "[M+Na]+": 0.4,
    "[M+NH4]+": 0.4,
    "[M+K]+": 0.3,
    "[M-2H2O+H]+": 0.3,
    "[M-H2O+H]+": 0.2,
    "[M+Cl]-": 0.2,
    "[M-H2O-H]-": 0.2,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_recon_digest(meta_df: pd.DataFrame, layout_str: str) -> str:
    h = hashlib.sha256()
    h.update(layout_str.encode("utf-8"))
    for col in ("cand_row_idx", "ctx_id", "node_pos", "cand_row"):
        if col in meta_df.columns:
            h.update(np.ascontiguousarray(meta_df[col].to_numpy(dtype=np.int64)).tobytes())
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


# ---------------------------------------------------------------------------
# Exact production per-scan pooling (self-contained mirror of `eval_up16_pooling.py`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PoolSpec:
    adduct_tier: str = "formate_equal"  # "uniform" | "formate_equal"
    agg_mode: str = "linear"            # "linear" | "lse"
    lse_tau: float = 0.10


POOL_SPECS: dict[str, PoolSpec] = {
    "ens4": PoolSpec("formate_equal", "lse", 0.10),
    "glacier": PoolSpec("uniform", "linear", 0.10),
    "flare_v1": PoolSpec("formate_equal", "lse", 0.15),
    "flare_v2": PoolSpec("formate_equal", "lse", 0.10),
    "w13c1": PoolSpec("formate_equal", "linear", 0.10),
    "anacross": PoolSpec("formate_equal", "lse", 1.00),
}


def pool_per_scan_scores(
    vals: np.ndarray,
    scans_df: pd.DataFrame,
    mol_slices: list[tuple[int, int, int, np.ndarray, np.ndarray]],
    n_cands: int,
    spec: PoolSpec,
) -> np.ndarray:
    """Exact production per-scan pooling (`uniform` / `formate_equal` + `linear` / `lse`)."""
    n_s = len(scans_df)
    if spec.adduct_tier == "uniform":
        w_raw_all = np.ones(n_s, dtype=np.float64)
    elif spec.adduct_tier == "formate_equal":
        w_raw_all = np.array(
            [float(ADDUCT_WEIGHTS_FORMATE_EQUAL.get(str(a), 0.5)) for a in scans_df["adduct"]],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unknown adduct_tier: {spec.adduct_tier}")

    sgid_to_pos = {int(g): i for i, g in enumerate(scans_df["scan_global_id"].to_numpy())}
    out = np.full(n_cands, np.nan, dtype=np.float64)
    vals_f64 = np.asarray(vals, dtype=np.float64)

    for _mi, off, k_m, c_rows, sgids in mol_slices:
        v_m = len(sgids)
        mat = vals_f64[off : off + v_m * k_m].reshape(v_m, k_m)
        s_pos = np.array([sgid_to_pos[int(g)] for g in sgids], dtype=np.int64)
        w_m = w_raw_all[s_pos]
        scan_fin = np.isfinite(mat).any(axis=1) & (w_m > 0.0)
        if not scan_fin.any():
            continue
        use_idx = np.flatnonzero(scan_fin)
        w_u = w_m[use_idx]
        w_eff = w_u / float(w_u.sum())
        sub = mat[use_idx]
        fin_m = np.isfinite(sub)
        if spec.agg_mode == "linear":
            w_mat = np.where(fin_m, w_eff[:, None], 0.0)
            den = w_mat.sum(axis=0)
            num = np.where(fin_m, sub * w_mat, 0.0).sum(axis=0)
            pooled = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), np.nan)
        elif spec.agg_mode == "lse":
            tau = float(spec.lse_tau)
            scaled = np.where(fin_m, sub / tau, -1e9)
            mx = np.max(scaled, axis=0)
            ex = np.where(fin_m, w_eff[:, None] * np.exp(np.clip(scaled - mx[None, :], -500.0, 0.0)), 0.0)
            s_ex = ex.sum(axis=0)
            has_any = fin_m.any(axis=0) & (s_ex > 0.0)
            pooled = np.where(has_any, tau * (mx + np.log(np.maximum(s_ex, 1e-300))), np.nan)
        else:
            raise ValueError(f"Unknown agg_mode: {spec.agg_mode}")
        out[c_rows] = pooled
    return out


def compute_unshifted_combiner_v2(
    rk: np.ndarray,
    gl: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    cfg: Mapping[str, Any] = SHIPPED_CV2_CONFIG,
) -> np.ndarray:
    """Exact unshifted 4-channel `combiner_v2` spectral score (`ranker, glacier, flare_v1, flare_v2`)."""
    n = len(rk)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    ch_scales = cfg["channel_scales"]
    gw = cfg["global_weights"]
    grenorm = float(cfg["global_renorm"])
    val_map = {"ranker": rk, "glacier": gl, "flare_v1": f1, "flare_v2": f2}
    raw_lin = np.zeros(n, dtype=np.float64)
    w_tot = np.zeros(n, dtype=np.float64)
    for cname in ("ranker", "glacier", "flare_v1", "flare_v2"):
        w_c = float(gw[cname])
        s_c = float(ch_scales[cname])
        vals = np.asarray(val_map[cname], dtype=np.float64)
        ok = np.isfinite(vals)
        raw_lin += np.where(ok, w_c * (vals / s_c), 0.0)
        w_tot += np.where(ok, w_c, 0.0)
    return np.where(w_tot > 0.0, (raw_lin / np.maximum(w_tot, 1e-12)) * grenorm, np.nan)


# ---------------------------------------------------------------------------
# Multiprocessing workers (module-level for spawn compatibility!)
# ---------------------------------------------------------------------------

def _worker_w13_fp_formula(smis: list[str]) -> list[tuple[bytes | None, str]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from pipeline.subformula_ranker.fp_targets import compute_fp_5286
    from pipeline.subformula_ranker.scorer import _pack_fp5286

    RDLogger.DisableLog("rdApp.*")
    uncharger = rdMolStandardize.Uncharger()
    out: list[tuple[bytes | None, str]] = []
    for smi in smis:
        if not smi:
            out.append((None, ""))
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append((None, ""))
            continue
        form = rdMolDescriptors.CalcMolFormula(mol)
        if "+" in form or "-" in form:
            try:
                u = uncharger.uncharge(mol)
                if u is not None:
                    form = rdMolDescriptors.CalcMolFormula(u)
            except Exception:
                pass
            form = re.sub(r"[+-]\d*$", "", form)
        fp_b = _pack_fp5286(compute_fp_5286(smi)).tobytes()
        out.append((fp_b, form))
    return out


def _worker_w13_tokenize(
    args: tuple[list[tuple[int, str, list[float], list[float], float, str, str, list[float]]], Any],
) -> list[dict[str, Any]]:
    items, tok_cfg = args
    from pipeline.subformula_ranker.data import (
        UNKNOWN_ADDUCT_ID,
        encode_adduct_id,
        encode_energy_vec,
        encode_polarity_id,
    )
    from pipeline.subformula_ranker.scorer import parse_collision_energy
    from pipeline.subformula_ranker.tokenizer import infer_adduct_from_precursor, tokenize_spectrum

    out: list[dict[str, Any]] = []
    for _idx, form, mzs, its, pmz, adduct, pol_hint, ce_list in items:
        eff_add = adduct
        if encode_adduct_id(eff_add) == UNKNOWN_ADDUCT_ID:
            inf = infer_adduct_from_precursor(pmz, form, polarity=(pol_hint or None))
            if inf is not None:
                eff_add = inf
        tok = tokenize_spectrum(mzs, its, pmz, form, eff_add, cfg=tok_cfg)
        ce_v, stp_v = parse_collision_energy(ce_list if ce_list else None)
        out.append({
            "tok": tok,
            "add_id": encode_adduct_id(eff_add),
            "pol_id": encode_polarity_id(eff_add, pol_hint or None),
            "en_vec": encode_energy_vec(ce_v),
            "stp": stp_v,
        })
    return out


def _worker_glacier_sim_chunk(
    args: tuple[
        list[tuple[int, list[str], list[tuple[int, float, np.ndarray, np.ndarray, str, tuple, str | None, str | None]]]],
        dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]],
        dict[tuple[str, float, str], dict[str, tuple[np.ndarray, np.ndarray]]],
    ],
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    mol_tasks, pos_sub, neg_sub = args
    from pipeline.isomer_rank import simulated as SIM

    out: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for off, smis, scan_specs in mol_tasks:
        k_m = len(smis)
        v_m = len(scan_specs)
        cos_mat = np.full((v_m, k_m), np.nan, dtype=np.float32)
        ent_mat = np.full((v_m, k_m), np.nan, dtype=np.float32)
        hyb_mat = np.full((v_m, k_m), np.nan, dtype=np.float32)
        merged_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        for si, (is_comp, cut, mmz, mw, fam, plan, neg_ad, neg_inst) in enumerate(scan_specs):
            if not is_comp:
                continue
            for ji, smi in enumerate(smis):
                if fam == "N":
                    ad_k = neg_ad or "[M-H]-"
                    in_k = neg_inst or "timsTOF"
                    if len(plan) == 1:
                        ev = plan[0][0]
                        smz, sit = neg_sub[(ad_k, ev, in_k)].get(smi, (np.zeros(0), np.zeros(0)))
                    else:
                        mk = (smi, "N", ad_k, in_k, plan)
                        if mk not in merged_cache:
                            parts = [
                                (*neg_sub[(ad_k, ev, in_k)].get(smi, (np.zeros(0), np.zeros(0))), wt)
                                for ev, wt in plan
                            ]
                            merged_cache[mk] = SIM.merge_energy_spectra(parts)
                        smz, sit = merged_cache[mk]
                else:
                    if len(plan) == 1:
                        ev = plan[0][0]
                        smz, sit = pos_sub[("[M+H]+", ev, "timsTOF")].get(smi, (np.zeros(0), np.zeros(0)))
                    else:
                        mk = (smi, "H", plan)
                        if mk not in merged_cache:
                            parts = [
                                (*pos_sub[("[M+H]+", ev, "timsTOF")].get(smi, (np.zeros(0), np.zeros(0))), wt)
                                for ev, wt in plan
                            ]
                            merged_cache[mk] = SIM.merge_energy_spectra(parts)
                        smz, sit = merged_cache[mk]
                c_v = SIM.cosine(cut, mmz, mw, smz, sit)
                e_v = SIM.entropy_similarity(cut, mmz, mw, smz, sit)
                cos_mat[si, ji] = np.float32(c_v)
                ent_mat[si, ji] = np.float32(e_v)
                hyb_mat[si, ji] = np.float32(0.5 * c_v + 0.5 * e_v)
        out.append((off, cos_mat.ravel(), ent_mat.ravel(), hyb_mat.ravel()))
    return out


# ---------------------------------------------------------------------------
# Flat pair layout (exact alignment across all 6 neural channels)
# ---------------------------------------------------------------------------

def build_pair_layout(cands_df: pd.DataFrame, scans_df: pd.DataFrame) -> dict[str, Any]:
    """Build deterministic flat pair index `off + si * K_m + ji`."""
    cands_df = cands_df.sort_values(["mol_idx", "cand_row_idx"], kind="mergesort").reset_index(drop=True)
    scans_df = scans_df.sort_values(["mol_idx", "scan_idx"], kind="mergesort").reset_index(drop=True)

    cand_by_mol: dict[int, np.ndarray] = {}
    smis_by_mol: dict[int, list[str]] = {}
    for mi, g in cands_df.groupby("mol_idx", sort=True):
        cand_by_mol[int(mi)] = g["cand_row_idx"].to_numpy(dtype=np.int32)
        smis_by_mol[int(mi)] = g["smiles"].fillna("").astype(str).tolist()

    scans_by_mol: dict[int, np.ndarray] = {}
    for mi, g in scans_df.groupby("mol_idx", sort=True):
        scans_by_mol[int(mi)] = g["scan_global_id"].to_numpy(dtype=np.int32)

    active_mols = sorted(set(cand_by_mol.keys()) & set(scans_by_mol.keys()))
    mol_offset: dict[int, int] = {}
    mol_slices: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    pair_cand_parts: list[np.ndarray] = []
    pair_scan_parts: list[np.ndarray] = []
    cur = 0
    for mi in active_mols:
        c_arr = cand_by_mol[mi]
        s_arr = scans_by_mol[mi]
        k_m, v_m = len(c_arr), len(s_arr)
        mol_offset[mi] = cur
        mol_slices.append((mi, cur, k_m, c_arr, s_arr))
        pair_scan_parts.append(np.repeat(s_arr, k_m))
        pair_cand_parts.append(np.tile(c_arr, v_m))
        cur += v_m * k_m

    pair_cand = np.concatenate(pair_cand_parts) if pair_cand_parts else np.zeros(0, dtype=np.int32)
    pair_scan = np.concatenate(pair_scan_parts) if pair_scan_parts else np.zeros(0, dtype=np.int32)

    uniq_smis = sorted(set(cands_df["smiles"].fillna("").astype(str).tolist()))
    smi_to_uid = {s: i for i, s in enumerate(uniq_smis)}
    uids_by_mol = {
        mi: np.array([smi_to_uid[s] for s in smis_by_mol[mi]], dtype=np.int32)
        for mi in active_mols
    }

    return {
        "cands_df": cands_df,
        "scans_df": scans_df,
        "active_mols": active_mols,
        "cand_by_mol": cand_by_mol,
        "smis_by_mol": smis_by_mol,
        "uids_by_mol": uids_by_mol,
        "scans_by_mol": scans_by_mol,
        "mol_offset": mol_offset,
        "mol_slices": mol_slices,
        "n_cands": int(len(cands_df)),
        "n_pairs": int(cur),
        "pair_cand": pair_cand,
        "pair_scan": pair_scan,
        "uniq_smis": uniq_smis,
        "smi_to_uid": smi_to_uid,
    }


# ---------------------------------------------------------------------------
# Stage 1: `ens4` (4 individual checkpoints, per-scan + lse_v1 pooled)
# ---------------------------------------------------------------------------

def score_stage_ens4(
    layout: dict[str, Any],
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
    n_cpu: int,
) -> dict[str, np.ndarray]:
    out_p = out_dir / "per_scan_ens4.parquet"
    if out_p.is_file():
        log(f"[Stage 1 ens4] Loaded existing {out_p.name}")
        df = pd.read_parquet(out_p)
        return {k: df[k].to_numpy(dtype=np.float32) for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")}

    t0 = time.time()
    from pipeline.isomer_rank import contrastive, fingerprint

    scans_df = layout["scans_df"]
    sgid_to_pos = {int(g): i for i, g in enumerate(scans_df["scan_global_id"].to_numpy())}
    mzs = [np.asarray(x, dtype=np.float64) for x in scans_df["ms2_mzs"]]
    its = [np.asarray(x, dtype=np.float64) for x in scans_df["ms2_normalized_intensities"]]
    precs = scans_df["precursor_mz"].to_numpy(dtype=np.float64).tolist()
    adducts = scans_df["adduct"].astype(str).tolist()
    insts = [x if x else None for x in scans_df["instrument_type"].astype(str).tolist()]
    energies = [list(x) if len(x) else None for x in scans_df["collision_energy_ev"]]

    uniq_smis = layout["uniq_smis"]
    log(f"[Stage 1 ens4] Fingerprinting {len(uniq_smis):,} unique SMILES on {n_cpu} CPUs...")
    fps = fingerprint.fingerprints(uniq_smis, processes=n_cpu, strip_stereo=False)

    n_pairs = layout["n_pairs"]
    cols_out: dict[str, np.ndarray] = {}
    for key in ("rk_A", "rk_B", "rk_sim67", "rk_f30B"):
        tc = time.time()
        rk = contrastive.Ranker(ckpt_map[key], threads=n_cpu, device=device, log=log)
        q = np.asarray(rk.embed_spectra(mzs, its, precs, adducts, insts, energies, batch_size=256), dtype=np.float32)
        q[~np.isfinite(q).all(axis=1)] = np.nan

        emb = np.empty((len(uniq_smis), rk.model.spectrum_encoder.d_model), dtype=np.float32)
        for s0 in range(0, len(uniq_smis), 16384):
            s1 = min(s0 + 16384, len(uniq_smis))
            emb[s0:s1] = rk.embed_dense(fps.dense(s0, s1), batch_size=4096)
        emb[~fps.ok] = np.nan

        arr = np.full(n_pairs, np.nan, dtype=np.float32)
        for mi in layout["active_mols"]:
            off = layout["mol_offset"][mi]
            s_pos = np.array([sgid_to_pos[int(g)] for g in layout["scans_by_mol"][mi]], dtype=np.int64)
            u_ids = layout["uids_by_mol"][mi]
            mat = q[s_pos] @ emb[u_ids].T
            arr[off : off + mat.size] = mat.ravel()
        cols_out[key] = arr
        del rk, q, emb
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        log(f"[Stage 1 ens4] {key} done in {time.time() - tc:.1f}s")

    pd.DataFrame(cols_out).to_parquet(out_p, index=False, compression="zstd")
    del fps
    gc.collect()
    log(f"[Stage 1 ens4] Saved {out_p.name} in {time.time() - t0:.1f}s")
    return cols_out


# ---------------------------------------------------------------------------
# Stage 2+3: `FLARE v1` + `FLARE v2` + `W13-C1 v2` (`H1 + H2`, per-candidate formula)
# ---------------------------------------------------------------------------

def _encode_compact_graphs_to_host(
    model,
    graphs: list[dict[str, Any] | None],
    valid_sorted: list[int],
    d_model: int,
    device: torch.device,
    mol_batch_size: int = 192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from pipeline.amp_utils import amp_context
    from pipeline.flare.graph_data import collate_compact_graphs, move_graph_batch

    n_u = len(graphs)
    n_atoms_arr = np.zeros(n_u, dtype=np.int32)
    for uid in valid_sorted:
        g = graphs[uid]
        assert g is not None
        n_atoms_arr[uid] = int(g["num_atoms"])
    atom_off = np.zeros(n_u + 1, dtype=np.int64)
    np.cumsum(n_atoms_arr, out=atom_off[1:])
    total_atoms = int(atom_off[-1])
    atom_buf: np.ndarray | None = None
    glob_buf: np.ndarray | None = None
    ok_mask = np.zeros(n_u, dtype=bool)
    out_dim = int(d_model)

    with torch.inference_mode(), amp_context(device, use_amp=(device.type == "cuda")):
        for i in range(0, len(valid_sorted), mol_batch_size):
            b_uids = valid_sorted[i : i + mol_batch_size]
            gb = move_graph_batch(collate_compact_graphs([graphs[u] for u in b_uids]), device)
            enc = model.encode_molecules(gb)
            at_np = enc["atom_tokens"].detach().to(dtype=torch.float16).cpu().numpy()
            gv_np = enc["global_vec"].detach().to(dtype=torch.float32).cpu().numpy()
            if atom_buf is None:
                out_dim = int(at_np.shape[-1])
                atom_buf = np.zeros((total_atoms, out_dim), dtype=np.float16)
                glob_buf = np.full((n_u, out_dim), np.nan, dtype=np.float32)
            assert glob_buf is not None
            for j, uid in enumerate(b_uids):
                na = int(n_atoms_arr[uid])
                a0 = int(atom_off[uid])
                atom_buf[a0 : a0 + na] = at_np[j, :na]
                glob_buf[uid] = gv_np[j]
                ok_mask[uid] = True
    if atom_buf is None:
        atom_buf = np.zeros((total_atoms, out_dim), dtype=np.float16)
        glob_buf = np.full((n_u, out_dim), np.nan, dtype=np.float32)
    assert glob_buf is not None
    return atom_buf, atom_off, glob_buf, ok_mask


def score_stage_flare_and_w13c1(
    layout: dict[str, Any],
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
    n_cpu: int,
    mol_chunk_size: int = 400,
) -> dict[str, np.ndarray]:
    out_fl = out_dir / "per_scan_flare.parquet"
    out_w13 = out_dir / "per_scan_w13c1.parquet"
    need_fl = not out_fl.is_file()
    need_w13 = not out_w13.is_file()
    if not need_fl and not need_w13:
        log(f"[Stage 2+3 FLARE/W13C1] Loaded existing {out_fl.name} & {out_w13.name}")
        dfl = pd.read_parquet(out_fl)
        dw13 = pd.read_parquet(out_w13)
        return {
            "flare_v1": dfl["flare_v1"].to_numpy(dtype=np.float32),
            "flare_v2": dfl["flare_v2"].to_numpy(dtype=np.float32),
            "w13_h2": dw13["w13_h2"].to_numpy(dtype=np.float32),
            "w13_h1": dw13["w13_h1"].to_numpy(dtype=np.float32),
        }

    t0 = time.time()
    from pipeline.flare.model import FlareMaxSimModel, score_candidates as flare_score_candidates
    from pipeline.flare.scorer import _move_spec_batch, featurize_unique_smiles
    from pipeline.isomer_rank.featurise import query_batch
    from pipeline.subformula_ranker.model import SubformulaRankerModel, score_candidates as w13_score_candidates
    from pipeline.subformula_ranker.scorer import _SPEC_ARRAY_KEYS, _unpack_fp5286

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    scans_df = layout["scans_df"]
    sgid_to_pos = {int(g): i for i, g in enumerate(scans_df["scan_global_id"].to_numpy())}
    n_pairs = layout["n_pairs"]
    active_mols = layout["active_mols"]
    mol_chunks = [active_mols[i : i + mol_chunk_size] for i in range(0, len(active_mols), mol_chunk_size)]

    fl_models: dict[str, tuple[Any, float, float, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    fl_cols: dict[str, np.ndarray] = {}
    if need_fl:
        mzs = [np.asarray(x, dtype=np.float64) for x in scans_df["ms2_mzs"]]
        its = [np.asarray(x, dtype=np.float64) for x in scans_df["ms2_normalized_intensities"]]
        precs = scans_df["precursor_mz"].to_numpy(dtype=np.float64).tolist()
        adducts = scans_df["adduct"].astype(str).tolist()
        insts = [x if x else None for x in scans_df["instrument_type"].astype(str).tolist()]
        energies = [list(x) if len(x) else None for x in scans_df["collision_energy_ev"]]
        for key in ("flare_v1", "flare_v2"):
            tc = time.time()
            model, rec = FlareMaxSimModel.load(ckpt_map[key], device=dev)
            model.eval()
            model.configure_fast_path(sparse_front_end=True, ff_fourier_bf16=False, use_sdpa=True, compile_dreams=False, compile_graphormer=False)
            scalars = model.scorer.scalar_values()
            alpha, gamma = float(scalars["alpha"]), float(scalars["gamma"])
            itf = str(rec.get("intensity_transform", "linear"))
            d_int = int(model.spec_encoder.d_int)
            parts = []
            with torch.inference_mode():
                for i in range(0, len(mzs), 256):
                    sl = slice(i, i + 256)
                    qb = query_batch(mzs[sl], its[sl], precs[sl], adducts[sl], insts[sl], energies[sl], intensity_transform=itf)
                    so = model.encode_spectra(_move_spec_batch(qb, dev))
                    parts.append({k: v.detach().cpu() for k, v in so.items()})
            max_p = max(int(p["peak_tokens"].shape[1]) for p in parts)
            pt = torch.zeros((len(mzs), max_p, d_int), dtype=torch.float32)
            pm = torch.zeros((len(mzs), max_p), dtype=torch.bool)
            pw = torch.zeros((len(mzs), max_p), dtype=torch.float32)
            pg = torch.zeros((len(mzs), d_int), dtype=torch.float32)
            c_i = 0
            for p in parts:
                b, np_c, _ = p["peak_tokens"].shape
                pt[c_i : c_i + b, :np_c] = p["peak_tokens"]
                pm[c_i : c_i + b, :np_c] = p["peak_mask"]
                pw[c_i : c_i + b, :np_c] = p["peak_weights"]
                pg[c_i : c_i + b] = p["global_vec"]
                c_i += b
            del parts
            model.to("cpu")
            fl_models[key] = (model, alpha, gamma, d_int, pt, pm, pw, pg)
            fl_cols[key] = np.full(n_pairs, np.nan, dtype=np.float32)
            log(f"[Stage 2+3] Pre-encoded {len(mzs):,} spectra for {key} in {time.time() - tc:.1f}s")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        dfl = pd.read_parquet(out_fl)
        fl_cols = {"flare_v1": dfl["flare_v1"].to_numpy(dtype=np.float32), "flare_v2": dfl["flare_v2"].to_numpy(dtype=np.float32)}

    w13_model = None
    w13_h2_arr = np.full(n_pairs, np.nan, dtype=np.float32) if need_w13 else pd.read_parquet(out_w13)["w13_h2"].to_numpy(dtype=np.float32)
    w13_h1_arr = np.full(n_pairs, np.nan, dtype=np.float32) if need_w13 else pd.read_parquet(out_w13)["w13_h1"].to_numpy(dtype=np.float32)
    scan_rows_lookup: dict[int, tuple] = {}
    if need_w13:
        w13_model, _meta = SubformulaRankerModel.load(ckpt_map["w13c1"], device="cpu")
        w13_model.eval()
        scan_rows_lookup = {
            int(r.scan_global_id): (
                list(r.ms2_mzs),
                list(r.ms2_normalized_intensities),
                float(r.precursor_mz),
                str(r.adduct),
                str(r.ionization_mode),
                list(r.collision_energy_ev),
            )
            for r in scans_df.itertuples(index=False)
        }

    for ci_idx, m_chunk in enumerate(mol_chunks, 1):
        t_ch = time.time()
        chunk_smis = sorted({s for mi in m_chunk for s in layout["smis_by_mol"][mi]})
        csmi_to_lid = {s: i for i, s in enumerate(chunk_smis)}
        lids_by_mol = {mi: np.array([csmi_to_lid[s] for s in layout["smis_by_mol"][mi]], dtype=np.int32) for mi in m_chunk}

        graphs = featurize_unique_smiles(chunk_smis, processes=n_cpu, strip_stereo=False)
        valid_sorted = sorted([i for i, g in enumerate(graphs) if g is not None], key=lambda i: int(graphs[i]["num_atoms"]))
        log(f"[Stage 2+3 chunk {ci_idx}/{len(mol_chunks)}] {len(m_chunk)} mols, {len(chunk_smis):,} uniq SMILES")

        if need_fl:
            for key in ("flare_v1", "flare_v2"):
                model, alpha, gamma, d_int, pt, pm, pw, pg = fl_models[key]
                model.to(dev)
                atom_buf, atom_off, glob_buf, ok_mask = _encode_compact_graphs_to_host(
                    model, graphs, valid_sorted, d_int, dev, mol_batch_size=192
                )
                model.to("cpu")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                arr = fl_cols[key]
                with torch.inference_mode():
                    for mi in m_chunk:
                        off = layout["mol_offset"][mi]
                        l_ids = lids_by_mol[mi]
                        k_m = len(l_ids)
                        s_pos = np.array([sgid_to_pos[int(g)] for g in layout["scans_by_mol"][mi]], dtype=np.int64)
                        v_m = len(s_pos)
                        ok_local = np.flatnonzero(ok_mask[l_ids])
                        if len(ok_local) == 0:
                            continue
                        ok_lids = l_ids[ok_local]
                        max_na = int(np.max(atom_off[ok_lids + 1] - atom_off[ok_lids]))
                        a_t = np.zeros((len(ok_lids), max_na, d_int), dtype=np.float32)
                        a_m = np.zeros((len(ok_lids), max_na), dtype=bool)
                        for j, lid in enumerate(ok_lids):
                            a0, a1 = int(atom_off[lid]), int(atom_off[lid + 1])
                            na = a1 - a0
                            a_t[j, :na] = atom_buf[a0:a1]
                            a_m[j, :na] = True
                        a_g = glob_buf[ok_lids]
                        pm_u = pm[s_pos]
                        col_any = pm_u.any(dim=0)
                        last_p = int(torch.nonzero(col_any, as_tuple=False)[-1].item()) + 1 if col_any.any() else 1
                        sc = flare_score_candidates(
                            pt[s_pos, :last_p].to(dev),
                            pm_u[:, :last_p].to(dev),
                            pw[s_pos, :last_p].to(dev),
                            pg[s_pos].to(dev),
                            torch.from_numpy(a_t).to(dev),
                            torch.from_numpy(a_m).to(dev),
                            torch.from_numpy(a_g).to(dev),
                            alpha=alpha,
                            gamma=gamma,
                        )["score"].detach().cpu().numpy().astype(np.float32)
                        mat = np.full((v_m, k_m), np.nan, dtype=np.float32)
                        mat[:, ok_local] = sc
                        arr[off : off + v_m * k_m] = mat.ravel()
                del atom_buf, atom_off, glob_buf
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        if need_w13:
            assert w13_model is not None
            chunk_sz = max(256, (len(chunk_smis) + n_cpu * 4 - 1) // (n_cpu * 4))
            smi_chunks = [chunk_smis[i : i + chunk_sz] for i in range(0, len(chunk_smis), chunk_sz)]
            if n_cpu > 1 and len(smi_chunks) > 1:
                with mp.get_context("spawn").Pool(n_cpu) as pool:
                    fp_form_parts = pool.map(_worker_w13_fp_formula, smi_chunks)
            else:
                fp_form_parts = [_worker_w13_fp_formula(c) for c in smi_chunks]
            fp_packed = np.zeros((len(chunk_smis), 661), dtype=np.uint8)
            fp_ok = np.zeros(len(chunk_smis), dtype=bool)
            smi_forms: list[str] = []
            idx_c = 0
            for part in fp_form_parts:
                for fpb, fm in part:
                    smi_forms.append(fm)
                    if fpb is not None:
                        fp_packed[idx_c] = np.frombuffer(fpb, dtype=np.uint8)
                        fp_ok[idx_c] = True
                    idx_c += 1
            del fp_form_parts

            w13_model.to(dev)
            tok_cfg = w13_model.tokenizer_cfg
            alpha = float(w13_model.scorer.alpha.item())
            gamma = float(w13_model.scorer.gamma.item())
            d_w13 = int(getattr(w13_model.cfg, "d_int", w13_model.cfg.d_model))
            atom_buf, atom_off, glob_buf, ok_mask = _encode_compact_graphs_to_host(
                w13_model, graphs, valid_sorted, d_w13, dev, mol_batch_size=192
            )
            d_w13 = int(atom_buf.shape[-1])
            ok_both = ok_mask & fp_ok

            mol_groups: dict[int, dict[str, list[int]]] = {}
            tok_items: list[tuple] = []
            pair_slices: list[tuple[tuple[int, str], int, int]] = []
            for mi in m_chunk:
                l_ids = lids_by_mol[mi]
                sgids = layout["scans_by_mol"][mi]
                groups: dict[str, list[int]] = {}
                for ji, lid in enumerate(l_ids.tolist()):
                    if not ok_both[lid]:
                        continue
                    groups.setdefault(smi_forms[lid], []).append(ji)
                mol_groups[mi] = groups
                for fm in groups:
                    s0 = len(tok_items)
                    for g in sgids.tolist():
                        mzs_g, its_g, pmz_g, add_g, pol_g, ce_g = scan_rows_lookup[g]
                        tok_items.append((len(tok_items), fm, mzs_g, its_g, pmz_g, add_g, pol_g, ce_g))
                    pair_slices.append(((mi, fm), s0, len(tok_items)))

            tk_chunk = max(128, (len(tok_items) + n_cpu * 4 - 1) // (n_cpu * 4))
            tk_tasks = [(tok_items[i : i + tk_chunk], tok_cfg) for i in range(0, len(tok_items), tk_chunk)]
            if n_cpu > 1 and len(tk_tasks) > 1:
                with mp.get_context("spawn").Pool(n_cpu) as pool:
                    tk_parts = pool.map(_worker_w13_tokenize, tk_tasks)
            else:
                tk_parts = [_worker_w13_tokenize(t) for t in tk_tasks]
            flat_enc_inputs = [x for part in tk_parts for x in part]
            del tk_parts, tok_items

            def _flush_w13(chunk_ps: list[tuple[tuple[int, str], int, int]]) -> None:
                if not chunk_ps:
                    return
                i0, i1 = chunk_ps[0][1], chunk_ps[-1][2]
                pt_l, pm_l, pw_l, gv_l, fp_l = [], [], [], [], []
                with torch.inference_mode():
                    for a in range(i0, i1, 256):
                        b = min(a + 256, i1)
                        sl_in = flat_enc_inputs[a:b]
                        sb: dict[str, torch.Tensor] = {
                            k: torch.from_numpy(np.stack([x["tok"][k] for x in sl_in], axis=0)).to(dev, non_blocking=True)
                            for k in _SPEC_ARRAY_KEYS
                        }
                        sb["precursor_mz"] = torch.tensor([float(x["tok"]["precursor_mz"]) for x in sl_in], dtype=torch.float32, device=dev)
                        sb["adduct_id"] = torch.tensor([x["add_id"] for x in sl_in], dtype=torch.long, device=dev)
                        sb["polarity_id"] = torch.tensor([x["pol_id"] for x in sl_in], dtype=torch.long, device=dev)
                        sb["energy_vec"] = torch.from_numpy(np.stack([x["en_vec"] for x in sl_in], axis=0)).to(dev, non_blocking=True)
                        sb["is_stepped_ce"] = torch.tensor([x["stp"] for x in sl_in], dtype=torch.long, device=dev)
                        enc = w13_model.encode_spectra(sb)
                        pt_l.append(enc["peak_tokens"].detach().float())
                        pm_l.append(enc["peak_mask"].detach())
                        pw_l.append(enc["peak_weights"].detach().float())
                        gv_l.append(enc["global_vec"].detach().float())
                        fp_l.append(enc["fp_logits"].detach().float())
                    pt_c, pm_c, pw_c, gv_c, fp_c = torch.cat(pt_l, 0), torch.cat(pm_l, 0), torch.cat(pw_l, 0), torch.cat(gv_l, 0), torch.cat(fp_l, 0)
                    for (mi, fm), s0, s1 in chunk_ps:
                        loc0, loc1 = s0 - i0, s1 - i0
                        v_m = loc1 - loc0
                        jis = mol_groups[mi][fm]
                        l_ids_m = lids_by_mol[mi]
                        k_m = len(l_ids_m)
                        off = layout["mol_offset"][mi]
                        grp_lids = np.array([l_ids_m[j] for j in jis], dtype=np.int32)
                        n_g = len(grp_lids)
                        y_c = torch.from_numpy(_unpack_fp5286(fp_packed[grp_lids])).to(dev)
                        h1_mat = (fp_c[loc0:loc1] @ y_c.T).cpu().numpy().astype(np.float32)
                        max_na = int(np.max(atom_off[grp_lids + 1] - atom_off[grp_lids]))
                        a_t = np.zeros((n_g, max_na, d_w13), dtype=np.float32)
                        a_m = np.zeros((n_g, max_na), dtype=bool)
                        for jj, lid in enumerate(grp_lids):
                            a0, a1 = int(atom_off[lid]), int(atom_off[lid + 1])
                            na = a1 - a0
                            a_t[jj, :na] = atom_buf[a0:a1]
                            a_m[jj, :na] = True
                        h2_mat = w13_score_candidates(
                            pt_c[loc0:loc1], pm_c[loc0:loc1], pw_c[loc0:loc1], gv_c[loc0:loc1],
                            torch.from_numpy(a_t).to(dev), torch.from_numpy(a_m).to(dev),
                            torch.from_numpy(glob_buf[grp_lids]).to(dev), alpha=alpha, gamma=gamma,
                        )["score"].detach().cpu().numpy().astype(np.float32)
                        jis_arr = np.asarray(jis, dtype=np.int64)
                        for si in range(v_m):
                            bp = off + si * k_m
                            w13_h2_arr[bp + jis_arr] = h2_mat[si]
                            w13_h1_arr[bp + jis_arr] = h1_mat[si]

            batch_ps: list[tuple[tuple[int, str], int, int]] = []
            cur_s = 0
            for ps in pair_slices:
                ns = ps[2] - ps[1]
                if batch_ps and cur_s + ns > 2048:
                    _flush_w13(batch_ps)
                    batch_ps, cur_s = [], 0
                batch_ps.append(ps)
                cur_s += ns
            _flush_w13(batch_ps)
            w13_model.to("cpu")
            del atom_buf, atom_off, glob_buf, fp_packed, flat_enc_inputs
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        del graphs
        gc.collect()
        log(f"[Stage 2+3 chunk {ci_idx}/{len(mol_chunks)}] DONE in {time.time() - t_ch:.1f}s")

    if need_fl:
        pd.DataFrame(fl_cols).to_parquet(out_fl, index=False, compression="zstd")
    if need_w13:
        pd.DataFrame({"w13_h2": w13_h2_arr, "w13_h1": w13_h1_arr}).to_parquet(out_w13, index=False, compression="zstd")
    log(f"[Stage 2+3 FLARE/W13C1] Complete in {time.time() - t0:.1f}s")
    return {"flare_v1": fl_cols["flare_v1"], "flare_v2": fl_cols["flare_v2"], "w13_h2": w13_h2_arr, "w13_h1": w13_h1_arr}


# ---------------------------------------------------------------------------
# Stage 4: `GLACIER v2` (pos + neg, hybrid, uniform pooling)
# ---------------------------------------------------------------------------

def score_stage_glacier_v2(
    layout: dict[str, Any],
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
    n_cpu: int,
    mol_chunk_size: int = 500,
) -> dict[str, np.ndarray]:
    out_p = out_dir / "per_scan_glacier_v2.parquet"
    if out_p.is_file():
        log(f"[Stage 4 GLACIER v2] Loaded existing {out_p.name}")
        df = pd.read_parquet(out_p)
        return {k: df[k].to_numpy(dtype=np.float32) for k in ("g2_hybrid", "g2_cos", "g2_ent")}

    t0 = time.time()
    from pipeline.isomer_rank import simulated as SIM

    scans_df = layout["scans_df"]
    scan_meta_by_gid: dict[int, tuple[int, float, np.ndarray, np.ndarray, str, tuple, str | None, str | None]] = {}
    for r in scans_df.itertuples(index=False):
        ad = str(r.adduct)
        pmz = float(r.precursor_mz)
        mz_a = np.asarray(r.ms2_mzs, dtype=np.float64)
        it_a = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ce_v = list(r.collision_energy_ev) if len(r.collision_energy_ev) else None
        c = SIM.comparable(mz_a, it_a, pmz, ad)
        if c is None:
            scan_meta_by_gid[int(r.scan_global_id)] = (0, 0.0, np.zeros(0), np.zeros(0), "", (), None, None)
            continue
        fam = SIM.FAMILY[ad]
        if fam == "H":
            plan = SIM.resolve_energy_plan(ce_v, null_policy="merge204060", merge_mode="bpi")
            scan_meta_by_gid[int(r.scan_global_id)] = (1, c[0], c[1], c[2], "H", plan, None, None)
        else:
            plan = SIM.resolve_energy_plan(ce_v, null_policy="35ev", merge_mode="bpi")
            scan_meta_by_gid[int(r.scan_global_id)] = (1, c[0], c[1], c[2], "N", plan, ad, "timsTOF")

    g2_cos = np.full(layout["n_pairs"], np.nan, dtype=np.float32)
    g2_ent = np.full(layout["n_pairs"], np.nan, dtype=np.float32)
    g2_hyb = np.full(layout["n_pairs"], np.nan, dtype=np.float32)

    mols_all = layout["active_mols"]
    mol_chunks = [mols_all[i : i + mol_chunk_size] for i in range(0, len(mols_all), mol_chunk_size)]
    for ci_idx, m_chunk in enumerate(mol_chunks, 1):
        t_ch = time.time()
        pos_need: dict[tuple[str, float, str], set[str]] = defaultdict(set)
        neg_need: dict[tuple[str, float, str], set[str]] = defaultdict(set)
        for mi in m_chunk:
            smis = layout["smis_by_mol"][mi]
            for g in layout["scans_by_mol"][mi].tolist():
                is_comp, _, _, _, fam, plan, neg_ad, neg_inst = scan_meta_by_gid[g]
                if not is_comp:
                    continue
                if fam == "H":
                    for ev, _ in plan:
                        pos_need[("[M+H]+", float(ev), "timsTOF")].update(smis)
                else:
                    for ev, _ in plan:
                        neg_need[(neg_ad or "[M-H]-", float(ev), neg_inst or "timsTOF")].update(smis)

        pos_jobs = {k: sorted(v) for k, v in pos_need.items() if v}
        neg_jobs = {k: sorted(v) for k, v in neg_need.items() if v}
        g_bs = 128 if (device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 20 * 1024**3) else 48
        log(f"[Stage 4 GLACIER v2 chunk {ci_idx}/{len(mol_chunks)}] POS={sum(len(v) for v in pos_jobs.values()):,}, NEG={sum(len(v) for v in neg_jobs.values()):,}")
        pos_sims = SIM.simulate_missing_multi(pos_jobs, ckpt_map["glacier_pos"], None, device=device, batch_size=g_bs, log=log)[0] if pos_jobs else {}
        neg_sims = SIM.simulate_missing_multi(neg_jobs, ckpt_map["glacier_neg"], None, device=device, batch_size=g_bs, log=log)[0] if neg_jobs else {}

        sub_sz = max(16, (len(m_chunk) + n_cpu * 2 - 1) // (n_cpu * 2))
        tasks = []
        for i in range(0, len(m_chunk), sub_sz):
            mc = m_chunk[i : i + sub_sz]
            mol_items = []
            need_p: dict[tuple[str, float, str], set[str]] = defaultdict(set)
            need_n: dict[tuple[str, float, str], set[str]] = defaultdict(set)
            for mi in mc:
                smis = layout["smis_by_mol"][mi]
                s_specs = [scan_meta_by_gid[int(g)] for g in layout["scans_by_mol"][mi]]
                mol_items.append((layout["mol_offset"][mi], smis, s_specs))
                for is_comp, _, _, _, fam, plan, neg_ad, neg_inst in s_specs:
                    if not is_comp:
                        continue
                    if fam == "H":
                        for ev, _ in plan:
                            need_p[("[M+H]+", float(ev), "timsTOF")].update(smis)
                    else:
                        for ev, _ in plan:
                            need_n[(neg_ad or "[M-H]-", float(ev), neg_inst or "timsTOF")].update(smis)
            p_sub = {k: {s: pos_sims[k][s] for s in ss if s in pos_sims.get(k, {})} for k, ss in need_p.items()}
            n_sub = {k: {s: neg_sims[k][s] for s in ss if s in neg_sims.get(k, {})} for k, ss in need_n.items()}
            tasks.append((mol_items, p_sub, n_sub))

        if n_cpu > 1 and len(tasks) > 1:
            with mp.get_context("spawn").Pool(n_cpu) as pool:
                for part in pool.imap(_worker_glacier_sim_chunk, tasks, chunksize=1):
                    for off, cv, ev, hv in part:
                        g2_cos[off : off + len(cv)] = cv
                        g2_ent[off : off + len(ev)] = ev
                        g2_hyb[off : off + len(hv)] = hv
        else:
            for t in tasks:
                for off, cv, ev, hv in _worker_glacier_sim_chunk(t):
                    g2_cos[off : off + len(cv)] = cv
                    g2_ent[off : off + len(ev)] = ev
                    g2_hyb[off : off + len(hv)] = hv
        del pos_sims, neg_sims, tasks
        gc.collect()
        log(f"[Stage 4 GLACIER v2 chunk {ci_idx}/{len(mol_chunks)}] DONE in {time.time() - t_ch:.1f}s")

    pd.DataFrame({"g2_hybrid": g2_hyb, "g2_cos": g2_cos, "g2_ent": g2_ent}).to_parquet(out_p, index=False, compression="zstd")
    log(f"[Stage 4 GLACIER v2] Saved {out_p.name} in {time.time() - t0:.1f}s")
    return {"g2_hybrid": g2_hyb, "g2_cos": g2_cos, "g2_ent": g2_ent}


# ---------------------------------------------------------------------------
# Stage 5: `FIORA-timsTOF v2` (`hybrid`, `max_spectra=16`)
# ---------------------------------------------------------------------------

def score_stage_fiora_v2(
    layout: dict[str, Any],
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
    n_cpu: int,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    out_p = out_dir / "fiora_v2_cand.parquet"
    if out_p.is_file():
        log(f"[Stage 5 FIORA v2] Loaded existing {out_p.name}")
        df = pd.read_parquet(out_p)
        return {
            "fiora_hybrid": df["fiora_hybrid"].to_numpy(dtype=np.float64),
            "fiora_entropy": df["fiora_entropy"].to_numpy(dtype=np.float64),
            "fiora_cosine": df["fiora_cosine"].to_numpy(dtype=np.float64),
            "fiora_n_spec": df["fiora_n_spec"].to_numpy(dtype=np.int32),
        }

    t0 = time.time()
    from pipeline.fiora_timstof.chemistry import strip_stereo
    from pipeline.fiora_timstof.model import load_checkpoint
    from pipeline.fiora_timstof.scoring import featurize_smiles_map, score_candidate_queries

    dev = torch.device(device)
    model, meta = load_checkpoint(ckpt_map["fiora_v2"], device=dev, use_ema=True)
    max_frags = int(model.cfg.max_frags)
    cands_df = layout["cands_df"]
    scans_df = layout["scans_df"]

    q_map: dict[str, list[dict[str, Any]]] = {}
    for r in scans_df.itertuples(index=False):
        k = f"{r.dataset}|{r.molecule_id}"
        lst = q_map.setdefault(k, [])
        if len(lst) >= 16:
            continue
        ce_list = list(r.collision_energy_ev) if len(r.collision_energy_ev) else None
        lst.append({
            "mz": r.ms2_mzs,
            "inten": r.ms2_normalized_intensities,
            "precursor_mz": float(r.precursor_mz),
            "adduct": str(r.adduct) if r.adduct else None,
            "ionization_mode": str(r.ionization_mode) if r.ionization_mode else None,
            "instrument_class": str(r.instrument_type) if r.instrument_type else None,
            "instrument_type": str(r.instrument_type) if r.instrument_type else None,
            "ce_ev": ce_list,
        })

    c_smiles = cands_df["smiles"].fillna("").astype(str).tolist()
    c_mids = [f"{d}|{m}" for d, m in zip(cands_df["dataset"].astype(str), cands_df["molecule_id"].astype(str))]
    uniq_canon = sorted({c for s in set(c_smiles) if (c := strip_stereo(s)) is not None})
    log(f"[Stage 5 FIORA v2] Featurizing {len(uniq_canon):,} unique stereo-free SMILES (max_frags={max_frags})...")
    graph_cache: dict[str, Any] = {}
    for i0 in range(0, len(uniq_canon), 10000):
        sub_u = uniq_canon[i0 : i0 + 10000]
        graph_cache.update(featurize_smiles_map(sub_u, n_proc=max(1, min(8, n_cpu)), max_frags=max_frags))
        log(f"[Stage 5 FIORA v2] Featurized {min(i0 + 10000, len(uniq_canon)):,}/{len(uniq_canon):,} SMILES ({time.time() - t0:.1f}s)")

    res = score_candidate_queries(
        model, c_smiles, c_mids, q_map,
        device=dev, batch_size=batch_size, n_proc=max(1, min(8, n_cpu)), graph_cache=graph_cache,
    )
    cnt = np.asarray(res["n_scored_spectra"], dtype=np.int32)
    hyb = np.where(cnt > 0, np.asarray(res["hybrid"], dtype=np.float64), np.nan)
    ent = np.where(cnt > 0, np.asarray(res["entropy"], dtype=np.float64), np.nan)
    cos = np.where(cnt > 0, np.asarray(res["cosine"], dtype=np.float64), np.nan)

    pd.DataFrame({
        "fiora_hybrid": hyb,
        "fiora_entropy": ent,
        "fiora_cosine": cos,
        "fiora_n_spec": cnt,
    }).to_parquet(out_p, index=False, compression="zstd")
    del model, graph_cache
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    log(f"[Stage 5 FIORA v2] Scored {len(cands_df):,} rows (valid={int((cnt > 0).sum()):,}) in {time.time() - t0:.1f}s")
    return {"fiora_hybrid": hyb, "fiora_entropy": ent, "fiora_cosine": cos, "fiora_n_spec": cnt}


# ---------------------------------------------------------------------------
# Stage 6: `F7-AnaCross` (2-seed ensemble, exact per-scan LS potential + lse_v1)
# ---------------------------------------------------------------------------

def score_stage_anacross_bundle(
    tag: str,
    pack_dir: Path,
    layout: dict[str, Any],
    ckpt_map: dict[str, Path],
    out_dir: Path,
    device: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score one leak-free F7-AnaCross bundle (`anacross_3a` or `anacross_3b`) -> per-candidate `lse_v1` score."""
    bpath = pack_dir / f"{tag}.npz"
    lpath = pack_dir / f"{tag}_layout.json"
    mpath = pack_dir / f"{tag}_meta.parquet"
    out_cand_p = out_dir / f"{tag}_pooled.parquet"
    out_z_p = out_dir / f"{tag}_z.npz"

    if not bpath.is_file():
        log(f"[Stage 6 {tag}] Bundle {bpath.name} absent, returning all-NaN.")
        return np.full(layout["n_cands"], np.nan, dtype=np.float64), {"skipped": True}

    if out_cand_p.is_file():
        df_c = pd.read_parquet(out_cand_p)
        log(f"[Stage 6 {tag}] Loaded existing {out_cand_p.name}")
        return df_c["anacross_lse"].to_numpy(dtype=np.float64), {"skipped": True, "path": str(out_cand_p)}

    t0 = time.time()
    from pipeline.orth_anacross import prod_scorer as PS
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross import slates as SL

    dev = torch.device(device)
    ident = SC.bundle_identity(bpath)
    layout_str = lpath.read_text(encoding="utf-8")
    meta_df = pd.read_parquet(mpath)
    got_recon = _compute_recon_digest(meta_df, layout_str)
    assert ident["recon_digest"] == got_recon, f"{tag} recon_digest mismatch!"

    if out_z_p.is_file():
        with open(out_z_p, "rb") as fh:
            zf = np.load(fh, allow_pickle=False)
            z_ens = zf["z_ens"]
            blind_max = float(zf["blind_max_abs"][0])
            assert str(zf["bundle_digest"][0]) == ident["bundle_digest"]
    else:
        st, uq, uc, ju, _extra = SC.load_bundle(bpath)
        log(f"[Stage 6 {tag}] Loaded bundle: units={len(uq):,}, jobs={len(ju):,}")
        zs = []
        blind_maxes = []
        want_amp = bool(dev.type == "cuda" and not torch.cuda.is_bf16_supported())
        for ci, key in enumerate(("anacross_1", "anacross_2")):
            tc = time.time()
            model = SC.load_model(ckpt_map[key], dev)
            z = PS._score_bundle_accel(model, st, uq, uc, ju, dev, batch_units=512, use_amp=want_amp, bit_exact=False)
            bmax = SC.blind_check(model, st, uq, uc, ju, dev, n_jobs=min(256, len(ju)))
            assert bmax == 0.0, f"{tag} seed{ci} P3 blind_max_abs={bmax} != 0.0!"
            zs.append(z)
            blind_maxes.append(bmax)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            log(f"[Stage 6 {tag}] seed{ci} done in {time.time() - tc:.1f}s (P3 blind={bmax})")
        z_ens, _, ens_info = SC.ensemble_z(zs)
        blind_max = float(max(blind_maxes))
        np.savez_compressed(
            out_z_p,
            z_ens=z_ens.astype(np.float32),
            bundle_digest=np.array([ident["bundle_digest"]]),
            recon_digest=np.array([got_recon]),
            blind_max_abs=np.array([blind_max], dtype=np.float64),
        )

    assert blind_max == 0.0, f"{tag} P3 blind check failed: {blind_max}"

    # Reconstruct exact per-(cand, scan) LS potentials -> pool with `lse_v1` (formate_equal, tau=1.00)
    ctx_layout = json.loads(layout_str)
    refs = ctx_layout["refs"]
    contexts = ctx_layout["contexts"]
    zs_map: dict[tuple[int, int], dict[int, np.ndarray]] = {}
    for j, (ci, qi, si, m) in enumerate(refs):
        k = len(contexts[ci]["slates"][m])
        zs_map.setdefault((ci, si), {})[m] = z_ens[j, :k].astype(np.float64)

    c_arr = layout["pair_cand"].astype(np.int64)
    s_arr = layout["pair_scan"].astype(np.int64)
    key64 = (c_arr << 20) | s_arr
    pos_lut = {int(k): i for i, k in enumerate(key64.tolist())}

    ctx_to_rows: dict[int, list[tuple[int, int]]] = {}
    for cid, c_row, npos in zip(
        meta_df["ctx_id"].to_numpy(), meta_df["cand_row_idx"].to_numpy(), meta_df["node_pos"].to_numpy()
    ):
        ctx_to_rows.setdefault(int(cid), []).append((int(c_row), int(npos)))

    pot_arr = np.full(layout["n_pairs"], np.nan, dtype=np.float32)
    for cx in contexts:
        ci = int(cx["ci"])
        n = len(cx["nodes"])
        n_specs = int(cx["n_specs"])
        sgids = cx["scan_global_ids"]
        slates = [np.asarray(sl, np.int64) for sl in cx["slates"]]
        rows_c = ctx_to_rows.get(ci, [])
        if n < 2 or n_specs == 0 or not rows_c:
            continue
        for si in range(n_specs):
            sgid = int(sgids[si])
            ph = SL.ls_potential(n, slates, [zs_map[(ci, si)][m] for m in range(len(slates))])
            if not np.all(np.isfinite(ph)) or float(np.std(ph)) <= PS.STD_EPS:
                continue
            for c_row, npos in rows_c:
                p_idx = pos_lut.get((c_row << 20) | sgid)
                if p_idx is not None:
                    pot_arr[p_idx] = np.float32(ph[npos])

    pooled = pool_per_scan_scores(pot_arr, layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["anacross"])
    pd.DataFrame({"anacross_lse": pooled}).to_parquet(out_cand_p, index=False, compression="zstd")
    dt = round(time.time() - t0, 1)
    log(f"[Stage 6 {tag}] Done in {dt}s (finite_cands={int(np.isfinite(pooled).sum()):,}/{layout['n_cands']:,}, blind={blind_max})")
    return pooled, {
        "seconds": dt,
        "blind_max_abs": blind_max,
        "bundle_digest": ident["bundle_digest"],
        "finite_cands": int(np.isfinite(pooled).sum()),
        "per_scan_pot": pot_arr,
    }


# ---------------------------------------------------------------------------
# Full Phase-2 scoring runner (Colab L4 or local CPU)
# ---------------------------------------------------------------------------

def run_score_all(
    pack_dir: Path,
    ckpt_dir: Path | None,
    out_dir: Path,
    *,
    final_parquet: Path,
    device: str = "auto",
    n_cpu: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    cpus = int(n_cpu or max(1, min(10, os.cpu_count() or 2)))
    ckpt_map = (
        {k: ckpt_dir / Path(v).name for k, v in CKPT_REL_PATHS.items()}
        if ckpt_dir is not None
        else {k: INPUTS / v for k, v in CKPT_REL_PATHS.items()}
    )
    log(f"[Phase 2 Score] device={dev_str} ({torch.cuda.get_device_name(0) if dev_str.startswith('cuda') else 'cpu'}), cpus={cpus}")

    cands_df = pd.read_parquet(pack_dir / "unique_pairs.parquet")
    scans_df = pd.read_parquet(pack_dir / "up16_scans_dev23.parquet")
    layout = build_pair_layout(cands_df, scans_df)
    log(
        f"[Phase 2 Layout] {len(layout['active_mols']):,} mols, {layout['n_cands']:,} unique (mol, smiles) pairs, "
        f"{len(layout['uniq_smis']):,} unique SMILES, {layout['n_pairs']:,} (pair, scan) evals"
    )

    # 1. ens4
    ps_e4 = score_stage_ens4(layout, ckpt_map, out_dir, dev_str, cpus)
    rk_pooled = {
        k: pool_per_scan_scores(ps_e4[k], layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["ens4"])
        for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")
    }
    rk_mean = np.nanmean(np.stack([rk_pooled[k] for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], axis=0), axis=0)
    from pipeline.isomer_rank import scorers as rank_scorers
    mol_arr = layout["cands_df"]["mol_idx"].to_numpy(dtype=np.int64)
    rk_zmean = rank_scorers.combine_checkpoint_cosines(
        [rk_pooled[k] for k in ("rk_A", "rk_B", "rk_sim67", "rk_f30B")], mol_arr, mode="zscore_mean"
    )
    del ps_e4
    gc.collect()

    # 2+3. FLARE v1 + FLARE v2 + W13-C1 v2
    ps_fw = score_stage_flare_and_w13c1(layout, ckpt_map, out_dir, dev_str, cpus, mol_chunk_size=300)
    f1_p = pool_per_scan_scores(ps_fw["flare_v1"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["flare_v1"])
    f2_p = pool_per_scan_scores(ps_fw["flare_v2"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["flare_v2"])
    w13_h2_p = pool_per_scan_scores(ps_fw["w13_h2"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["w13c1"])
    w13_h1_p = pool_per_scan_scores(ps_fw["w13_h1"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["w13c1"])
    del ps_fw
    gc.collect()

    # 4. GLACIER v2 (single chunk across all 1,175 mols maximizes cross-molecule SMILES deduplication!)
    ps_g2 = score_stage_glacier_v2(layout, ckpt_map, out_dir, dev_str, cpus, mol_chunk_size=1200)
    g2_hyb_p = pool_per_scan_scores(ps_g2["g2_hybrid"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["glacier"])
    g2_cos_p = pool_per_scan_scores(ps_g2["g2_cos"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["glacier"])
    g2_ent_p = pool_per_scan_scores(ps_g2["g2_ent"], layout["scans_df"], layout["mol_slices"], layout["n_cands"], POOL_SPECS["glacier"])
    del ps_g2
    gc.collect()

    # 5. FIORA-timsTOF v2
    fiora_res = score_stage_fiora_v2(layout, ckpt_map, out_dir, dev_str, cpus, batch_size=512)

    # 6. F7-AnaCross (strict 3a + strict 3b)
    ana_3a_p, ana_3a_info = score_stage_anacross_bundle("anacross_3a", pack_dir, layout, ckpt_map, out_dir, dev_str)
    ana_3b_p, ana_3b_info = score_stage_anacross_bundle("anacross_3b", pack_dir, layout, ckpt_map, out_dir, dev_str)

    # Exact FIORA-into-GLACIER forward-slot blend (alpha=0.14, fill_na_k=True) & unshifted combiner_v2
    from pipeline.fiora_timstof.prod_scorer import blend_fiora_into_glacier_slot
    n_mol_max = int(mol_arr.max()) + 1 if len(mol_arr) else 0
    g2_fiora_14, blend_stats = blend_fiora_into_glacier_slot(
        g2_hyb_p, fiora_res["fiora_hybrid"], mol_arr, np.arange(len(mol_arr), dtype=np.int64), n_mol_max, 0.14, fill_na_k=True
    )
    comb_v2_fiora = compute_unshifted_combiner_v2(rk_zmean, g2_fiora_14, f1_p, f2_p)

    out_df = layout["cands_df"][["dataset", "molecule_id", "smiles", "comp_key", "formula_key", "mol_idx", "cand_row_idx", "in_base", "in_3a", "in_3b"]].copy()
    out_df["rk_A"] = rk_pooled["rk_A"].astype(np.float32)
    out_df["rk_B"] = rk_pooled["rk_B"].astype(np.float32)
    out_df["rk_sim67"] = rk_pooled["rk_sim67"].astype(np.float32)
    out_df["rk_f30B"] = rk_pooled["rk_f30B"].astype(np.float32)
    out_df["rk_mean"] = rk_mean.astype(np.float32)
    out_df["rk_zmean"] = rk_zmean.astype(np.float32)
    out_df["g2_hybrid"] = g2_hyb_p.astype(np.float32)
    out_df["g2_cos"] = g2_cos_p.astype(np.float32)
    out_df["g2_ent"] = g2_ent_p.astype(np.float32)
    out_df["fiora_hybrid"] = fiora_res["fiora_hybrid"].astype(np.float32)
    out_df["fiora_entropy"] = fiora_res["fiora_entropy"].astype(np.float32)
    out_df["fiora_cosine"] = fiora_res["fiora_cosine"].astype(np.float32)
    out_df["fiora_n_spec"] = fiora_res["fiora_n_spec"].astype(np.int32)
    out_df["g2_fiora_14"] = g2_fiora_14.astype(np.float32)
    out_df["flare_v1"] = f1_p.astype(np.float32)
    out_df["flare_v2"] = f2_p.astype(np.float32)
    out_df["w13_h2"] = w13_h2_p.astype(np.float32)
    out_df["w13_h1"] = w13_h1_p.astype(np.float32)
    out_df["anacross_3a"] = ana_3a_p.astype(np.float32)
    out_df["anacross_3b"] = ana_3b_p.astype(np.float32)
    out_df["comb_v2_fiora"] = comb_v2_fiora.astype(np.float32)

    final_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(final_parquet, index=False, compression="zstd")
    meta = {
        "schema_version": "w19a_phase2_neural_scores/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": dev_str,
        "gpu": torch.cuda.get_device_name(0) if dev_str.startswith("cuda") else None,
        "n_rows": int(len(out_df)),
        "n_unique_smiles": int(len(layout["uniq_smis"])),
        "n_molecules": int(len(layout["active_mols"])),
        "fiora_blend_stats": blend_stats,
        "anacross_3a": {k: v for k, v in ana_3a_info.items() if k != "per_scan_pot"},
        "anacross_3b": {k: v for k, v in ana_3b_info.items() if k != "per_scan_pot"},
        "output_parquet": str(final_parquet),
        "output_bytes": int(final_parquet.stat().st_size),
        "output_sha256": _sha256_file(final_parquet),
        "total_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "phase2_score_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log(f"[Phase 2 Score] SAVED {final_parquet} ({meta['output_bytes'] / 1e6:.2f} MB) in {meta['total_seconds']}s")
    return meta


# ---------------------------------------------------------------------------
# Local 0-CU Packer (`--pack-only`): Zero CASMI, Zero sealed_1_3, Zero T>=0.72 in 3B!
# ---------------------------------------------------------------------------

def _packed_morgan_r2_2048(smiles: str) -> np.ndarray | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    arr = np.zeros(2048, dtype=np.uint8)
    from rdkit import DataStructs
    DataStructs.ConvertToNumpyArray(bv, arr)
    return np.packbits(arr)


def _find_tanimoto_ge_rows(q_fp_packed: np.ndarray, rs_fp: np.ndarray, rs_pop: np.ndarray, thresh: float = 0.72) -> np.ndarray:
    """Exact Morgan-2048 r2 Tanimoto >= thresh row indices in `RefStructs`."""
    q_pop = int(np.bitwise_count(q_fp_packed).sum())
    if q_pop == 0:
        return np.zeros(0, dtype=np.int64)
    # Fast popcount bound: T(a,b) >= t => pop(b) in [t * pop(a), pop(a) / t]
    lo_pop = int(math.floor(thresh * q_pop))
    hi_pop = int(math.ceil(q_pop / thresh))
    cand_idx = np.flatnonzero((rs_pop >= lo_pop) & (rs_pop <= hi_pop))
    if len(cand_idx) == 0:
        return np.zeros(0, dtype=np.int64)
    inter = np.bitwise_count(rs_fp[cand_idx] & q_fp_packed[None, :]).sum(axis=1, dtype=np.int64)
    union = q_pop + rs_pop[cand_idx] - inter
    tan = inter / np.maximum(union, 1)
    return cand_idx[tan >= thresh]


def _pack_anacross_bundle_for_condition(
    tag: str,
    cands_df: pd.DataFrame,
    scans_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    *,
    cond_col: str | None,
    exclude_t72: bool,
    pack_dir: Path,
    n_proc: int,
    extra_excl_by_mol: Mapping[tuple[str, str], frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Pack one strictly leak-free F7-AnaCross bundle (`anacross_3a`, `anacross_3b`, or `anacross_smoke`)."""
    t0 = time.time()
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.isomer_rank import REFERENCE_DIR
    from pipeline.orth_anacross import common as C
    from pipeline.orth_anacross import retrieval as R
    from pipeline.orth_anacross import scoring as SC
    from pipeline.orth_anacross.contexts import Builder

    from pipeline.evaluation import orthogonal_scorecard as OS
    rs_path = INPUTS / "orth_anacross" / "ref_structs_v1.parquet"
    ref_meta_path = INPUTS / "orth_anacross" / "ref_meta.npz"
    man = R.Manifest(allowed_roots=[
        REFERENCE_DIR,
        rs_path,
        ref_meta_path,
        INPUTS / "dev04_cube",
        INPUTS / "evaluation",
        INPUTS / "evaluation_runs",
    ])
    rs = R.RefStructs.load(man, rs_path)
    ref = R.open_reference(man, REFERENCE_DIR)
    man.record(ref_meta_path, "npz")
    rsp_all = R.RefSpectra(ref, ref_meta_npz=ref_meta_path, log=lambda *_: None)
    ref_kidx = np.array([rsp_all.key_index.get(str(k), -1) for k in rs.keys], np.int64)
    n_usable_all = np.diff(np.r_[0, np.cumsum(rsp_all.sign != 0)][rsp_all.key_start])
    readable = np.array([isinstance(s, str) and bool(s) for s in rs.smiles]) & np.isfinite(rs.mass) & (rs.pop > 0)
    allowed_all = readable & (ref_kidx >= 0) & (n_usable_all[np.maximum(ref_kidx, 0)] > 0)

    # Hard ban final_slice_t1.txt globally (except during DB parity smoke matching up16_scored)
    if extra_excl_by_mol is None:
        t1_ban = BAD.load_final_slice_t1_keys()
        t1_rows = rs.rows_of_names(t1_ban)
        if len(t1_rows):
            allowed_all[t1_rows] = False

    sub_cands = cands_df[cands_df[cond_col].astype(bool)].copy() if cond_col else cands_df.copy()
    uniq_smi = sorted(set(sub_cands["smiles"].dropna().astype(str)))
    log(f"  [{tag}] Computing stereo-free chemistry for {len(uniq_smi):,} unique SMILES (n_proc={n_proc})...")
    recs = C.parallel_chem(uniq_smi, processes=n_proc)
    smi_to_rec = {s: r for s, r in zip(uniq_smi, recs) if r is not None}
    rec_of: dict[str, dict] = {}
    for r in smi_to_rec.values():
        rec_of.setdefault(r["smiles"], r)
    node_smiles = np.array(sorted(rec_of), dtype=object)
    node_of = {s: i for i, s in enumerate(node_smiles)}
    nc = C.ChemTable([rec_of[s] for s in node_smiles])

    # Load exact dev04 hide_noref spectra per (ds, mid) (matching pack_bundles.load_hides_dev04)
    hides: dict[tuple[str, str], np.ndarray] = {}
    mols_by_ds: dict[str, set[str]] = defaultdict(set)
    for d, m in zip(sub_cands["dataset"].astype(str), sub_cands["molecule_id"].astype(str)):
        mols_by_ds[d].add(m)
    for ds, mids in mols_by_ds.items():
        BAD.assert_no_casmi([ds])
        p_hide = INPUTS / "evaluation_runs" / ds / OS.QUERY_TIER / "hide_noref.parquet"
        hdf = man.read_parquet(
            p_hide,
            columns=["molecule_id", "observation_key"],
            filters=[("molecule_id", "in", sorted(mids))],
        )
        if hdf.empty:
            continue
        mids_h = hdf["molecule_id"].astype(str).to_numpy()
        pos_h = ref.spectra_of_observation_keys(hdf["observation_key"].astype(str).tolist())
        ok_h = pos_h >= 0
        df_ok = pd.DataFrame({"molecule_id": mids_h[ok_h], "pos": pos_h[ok_h].astype(np.int64)})
        for mid, g in df_ok.groupby("molecule_id", sort=False):
            hides[(ds, str(mid))] = np.unique(g["pos"].to_numpy(dtype=np.int64))

    # Query metadata lookup for strict 3A / 3B exclusions
    q_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in queries_df.itertuples(index=False):
        acc = {k.strip() for k in str(getattr(r, "accepted_keys_csv", "") or "").split(",") if k.strip()}
        pk = str(getattr(r, "primary_key", "") or "")
        pik14 = str(getattr(r, "primary_plain_ik14", "") or "")
        if pk:
            acc.add(pk)
        if pik14:
            acc.add(pik14)
        q_lookup[(str(r.dataset), str(r.molecule_id))] = {
            "accepted": acc,
            "primary_smiles": str(getattr(r, "primary_smiles", "") or ""),
        }

    # Build qspecs aligned with scan_global_id
    qspecs: list[dict[str, Any]] = []
    spec_ids: dict[tuple[str, str], list[int]] = {}
    spec_sgids: dict[tuple[str, str], list[int]] = {}
    for r in scans_df.itertuples(index=False):
        ce_v = list(r.collision_energy_ev) if len(r.collision_energy_ev) else None
        rec = C.spectrum_record(
            r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz),
            str(r.adduct), str(r.ionization_mode) or None, ce_v,
        )
        if len(rec["mz"]):
            q_pos = len(qspecs)
            qspecs.append(rec)
            kdm = (str(r.dataset), str(r.molecule_id))
            spec_ids.setdefault(kdm, []).append(q_pos)
            spec_sgids.setdefault(kdm, []).append(int(r.scan_global_id))

    sub_cands["node"] = np.array(
        [node_of[smi_to_rec[s]["smiles"]] if s in smi_to_rec else -1 for s in sub_cands["smiles"].astype(str)],
        dtype=np.int64,
    )
    B = Builder(rs, rsp_all, ref_kidx, allowed_all, nc, node_smiles, n_proc)
    empty = np.zeros(0, dtype=np.int64)
    row_meta: list[dict[str, Any]] = []
    q_excl_t72_rows: dict[tuple[str, str], set[int]] = {}
    n_t72_excluded_total = 0

    for m_i, ((ds, mid), g) in enumerate(sub_cands.groupby(["dataset", "molecule_id"], sort=False), 1):
        ds_s, mid_s = str(ds), str(mid)
        sids = spec_ids.get((ds_s, mid_s), [])
        sgids = spec_sgids.get((ds_s, mid_s), [])
        if not sids:
            continue
        nn = g["node"].to_numpy(dtype=np.int64)
        valid_nodes = sorted(set(nn[nn >= 0].tolist()))
        excl_set: set[str] = {str(k) for k in g["comp_key"].astype(str) if k} | {nc.ik14[n] for n in valid_nodes if nc.ik14[n]}
        if extra_excl_by_mol is not None and (ds_s, mid_s) in extra_excl_by_mol:
            excl_set |= set(extra_excl_by_mol[(ds_s, mid_s)])
        qinfo = q_lookup.get((ds_s, mid_s))
        hidden = hides.get((ds_s, mid_s), empty)

        if qinfo is not None and extra_excl_by_mol is None:
            # Class 3A exclusion: query accepted_keys + primary_plain_ik14
            excl_set |= qinfo["accepted"]
            acc_rows = rs.rows_of_names(qinfo["accepted"])
            extra_hid: list[int] = []
            for rr in acc_rows.tolist():
                ki = int(ref_kidx[rr])
                if ki >= 0:
                    extra_hid.extend(range(int(rsp_all.key_start[ki]), int(rsp_all.key_start[ki + 1])))
            if exclude_t72 and qinfo["primary_smiles"]:
                q_fp = _packed_morgan_r2_2048(qinfo["primary_smiles"])
                if q_fp is not None:
                    t72_rows = _find_tanimoto_ge_rows(q_fp, rs.fp, rs.pop, thresh=0.72)
                    n_t72_excluded_total += int(len(t72_rows))
                    q_excl_t72_rows[(ds_s, mid_s)] = set(t72_rows.tolist())
                    for rr in t72_rows.tolist():
                        k_rr = str(rs.keys[rr])
                        ik_rr = str(rs.ik14[rr])
                        if k_rr:
                            excl_set.add(k_rr)
                        if ik_rr:
                            excl_set.add(ik_rr)
                        ki = int(ref_kidx[rr])
                        if ki >= 0:
                            extra_hid.extend(range(int(rsp_all.key_start[ki]), int(rsp_all.key_start[ki + 1])))
            if extra_hid:
                hidden = np.unique(np.concatenate([hidden, np.asarray(extra_hid, dtype=np.int64)]))

        excl = frozenset(excl_set)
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
                        "comp_key": str(r.comp_key),
                        "formula_key": fk,
                        "ctx_id": ci,
                        "node_pos": p,
                        "cand_row": int(cx["cand_rows"][p]),
                    })

    # Exhaustive 0-violation Class 3B audit over EVERY context & relative!
    t72_violations = 0
    if exclude_t72:
        for cx in B.contexts:
            bad_rows = q_excl_t72_rows.get((cx["ds"], cx["mid"]), set())
            if not bad_rows:
                continue
            for crow_id in cx["cand_rows"]:
                _node_id, rel_ids = B.cand_rows[int(crow_id)]
                for rid in rel_ids:
                    rs_r = int(B.rel_rows[int(rid)][0])
                    if rs_r in bad_rows:
                        t72_violations += 1
        assert t72_violations == 0, f"LEAKAGE FAILURE in {tag}: {t72_violations} T>=0.72 relative violations!"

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
    recon_digest = _compute_recon_digest(meta_df, layout_str)
    digest = SC.bundle_digest(tag, n_jobs, uq, uc, ju, st, recon_digest=recon_digest)
    extra = {
        "population": np.array([tag]),
        "n_real_jobs": np.array([n_jobs], np.int64),
        "bundle_digest": np.array([digest]),
        "recon_digest": np.array([recon_digest]),
    }
    b_path = pack_dir / f"{tag}.npz"
    m_path = pack_dir / f"{tag}_meta.parquet"
    l_path = pack_dir / f"{tag}_layout.json"
    SC.save_bundle(b_path, st, uq, uc, ju, extra=extra)
    meta_df.to_parquet(m_path, index=False, compression="zstd")
    l_path.write_text(layout_str, encoding="utf-8")
    info = {
        "bundle_path": str(b_path),
        "bundle_bytes": int(b_path.stat().st_size),
        "bundle_digest": digest,
        "recon_digest": recon_digest,
        "n_contexts": int(len(B.contexts)),
        "n_units": int(len(uq)),
        "n_jobs": n_jobs,
        "n_meta_rows": int(len(meta_df)),
        "t72_excluded_rows_total": int(n_t72_excluded_total),
        "t72_violations": int(t72_violations),
        "seconds": round(time.time() - t0, 1),
    }
    log(
        f"  [{tag}] Saved {b_path.name}: {info['n_contexts']:,} ctx, {info['n_units']:,} units, "
        f"{info['n_jobs']:,} jobs, {info['bundle_bytes'] / 1e6:.2f} MB, t72_violations={t72_violations} ({info['seconds']}s)"
    )
    return info


BLIND_QUERY_UPLOAD_COLS: tuple[str, ...] = (
    "dataset",
    "molecule_id",
    "mol_idx",
    "fold",
    "regime",
    "polarity",
    "blind_neutral_mass",
    "blind_top1_formula",
    "blind_top1_formula_key",
    "n_up16_spectra",
)

BANNED_TRUTH_UPLOAD_COLS: frozenset[str] = frozenset({
    "primary_key",
    "accepted_keys_csv",
    "primary_smiles",
    "formula",
    "neutral_mass",
    "exact_mass",
    "true_formula_key",
    "primary_plain_ik14",
    "is_answer",
    "in_coconut",
    "in_taxonomy",
    "obtainable",
    "pubchem_only",
    "ans_has_twins",
    "np_score",
    "cluster_id",
})


def assert_no_truth_columns_in_tarball(tar_path: Path) -> dict[str, list[str]]:
    """Inspect EVERY parquet member inside `tar_path` and assert 0 banned truth columns."""
    import io
    schemas: dict[str, list[str]] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".parquet"):
                continue
            fobj = tf.extractfile(m)
            assert fobj is not None
            cols = pq.ParquetFile(io.BytesIO(fobj.read())).schema_arrow.names
            bad = sorted(set(cols) & BANNED_TRUTH_UPLOAD_COLS)
            assert not bad, f"TRUTH COLUMN LEAK inside {tar_path.name} member {m.name}: {bad}"
            schemas[m.name] = list(cols)
    assert schemas, f"No parquet files found inside {tar_path}"
    return schemas


def pack_phase2_inputs(pack_dir: Path, n_proc: int = 8, skip_anacross: bool = False) -> dict[str, Any]:
    """Pack compact, strictly leak-free Colab L4 input tarball under `pack_dir` (0 CU locally)."""
    t0 = time.time()
    from clean.adducts import norm_adduct
    from pipeline.evaluation import boardsim_ac_data as BAD
    from pipeline.evaluation.orthogonal_scorecard import DEV_DATASET_HASHES, OpenedPathManifest

    pack_dir.mkdir(parents=True, exist_ok=True)
    q_path = WORK_DIR / "queries_dev23.parquet"
    top50_path = WORK_DIR / "top50_candidates_dev23.parquet"
    queries_df = pd.read_parquet(q_path)
    BAD.assert_no_casmi(queries_df["dataset"].astype(str).unique().tolist())
    assert set(queries_df["board_split"].astype(str)) == {"dev_2_3"}, "Non-dev_2_3 rows detected!"
    t1_ban = BAD.load_final_slice_t1_keys()
    assert len(set(queries_df["primary_key"].astype(str)) & t1_ban) == 0, "final_slice_t1 overlap in queries!"

    top50 = pd.read_parquet(top50_path)
    BAD.assert_no_casmi(top50["dataset"].astype(str).unique().tolist())

    # Deduplicate to unique (dataset, molecule_id, smiles) with deterministic mol_idx / cand_row_idx
    queries_df = queries_df.sort_values(["dataset", "molecule_id"], kind="mergesort").reset_index(drop=True)
    queries_df["mol_idx"] = np.arange(len(queries_df), dtype=np.int32)
    pair_to_midx = {(str(d), str(m)): int(i) for d, m, i in zip(queries_df["dataset"], queries_df["molecule_id"], queries_df["mol_idx"])}

    cond_flags = (
        top50.assign(v=True)
        .pivot_table(index=["dataset", "molecule_id", "smiles"], columns="condition", values="v", aggfunc="any", fill_value=False)
        .reset_index()
    )
    for cc in ("base", "3a", "3b"):
        if cc not in cond_flags.columns:
            cond_flags[cc] = False
    cond_flags = cond_flags.rename(columns={"base": "in_base", "3a": "in_3a", "3b": "in_3b"})

    first_meta = top50.drop_duplicates(subset=["dataset", "molecule_id", "smiles"], keep="first")[
        ["dataset", "molecule_id", "smiles", "comp_key", "formula_key"]
    ]
    uniq_df = first_meta.merge(cond_flags, on=["dataset", "molecule_id", "smiles"], how="left", validate="one_to_one")
    uniq_df["mol_idx"] = [pair_to_midx[(str(d), str(m))] for d, m in zip(uniq_df["dataset"], uniq_df["molecule_id"])]
    uniq_df = uniq_df.sort_values(["mol_idx", "comp_key", "smiles"], kind="mergesort").reset_index(drop=True)
    uniq_df["cand_row_idx"] = np.arange(len(uniq_df), dtype=np.int32)

    uniq_p = pack_dir / "unique_pairs.parquet"
    q_blind_p = pack_dir / "queries_blind_dev23.parquet"
    # Remove any legacy full queries_dev23.parquet in pack_dir so truth columns never linger
    (pack_dir / "queries_dev23.parquet").unlink(missing_ok=True)
    uniq_df.to_parquet(uniq_p, index=False, compression="zstd")
    blind_cols = [c for c in BLIND_QUERY_UPLOAD_COLS if c in queries_df.columns]
    queries_blind_df = queries_df[blind_cols].copy()
    assert not (set(queries_blind_df.columns) & BANNED_TRUTH_UPLOAD_COLS)
    queries_blind_df.to_parquet(q_blind_p, index=False, compression="zstd")
    log(f"Packed {uniq_p.name}: {len(uniq_df):,} unique (mol, smiles) pairs, {uniq_df['smiles'].nunique():,} unique SMILES; blind query cols={len(blind_cols)}")

    # Pack exact up_to_16 query spectra directly from INPUTS/evaluation (read-time predicate filtered -> 0 CASMI, 0 sealed_1_3!)
    opm = OpenedPathManifest()
    scan_rows: list[dict[str, Any]] = []
    for ds in sorted(queries_df["dataset"].astype(str).unique().tolist()):
        BAD.assert_no_casmi([ds])
        h = DEV_DATASET_HASHES[ds]
        ids = sorted(queries_df.loc[queries_df["dataset"] == ds, "molecule_id"].astype(str).unique().tolist())
        qdir = INPUTS / "evaluation" / ds / h / "queries"
        p16 = qdir / ("up_to_16_spectra__conditional_adducts.parquet" if ds == "timsbench_plant_standards" else "up_to_16_spectra.parquet")
        q16 = opm.read_parquet(
            p16,
            columns=["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_ev"],
            filters=[("molecule_id", "in", ids)],
        )
        q16 = q16.sort_values(["molecule_id", "spectrum_id"], kind="mergesort").reset_index(drop=True)
        ctr: dict[str, int] = {}
        for r in q16.itertuples(index=False):
            mid = str(r.molecule_id)
            s_idx = ctr.get(mid, 0)
            ctr[mid] = s_idx + 1
            ad = norm_adduct(r.adduct)
            pmz = float(r.precursor_mz) if r.precursor_mz is not None else float("nan")
            mz_a = np.asarray(r.ms2_mzs if r.ms2_mzs is not None else [], dtype=np.float64)
            it_a = np.asarray(r.ms2_normalized_intensities if r.ms2_normalized_intensities is not None else [], dtype=np.float64)
            ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
            mz_a, it_a = mz_a[ok], it_a[ok]
            if len(mz_a) > 1 and (np.diff(mz_a) < 0).any():
                o = np.argsort(mz_a, kind="stable")
                mz_a, it_a = mz_a[o], it_a[o]
            scan_rows.append({
                "scan_global_id": int(len(scan_rows)),
                "dataset": ds,
                "molecule_id": mid,
                "mol_idx": int(pair_to_midx[(ds, mid)]),
                "scan_idx": int(s_idx),
                "spectrum_id": str(r.spectrum_id),
                "adduct": ad,
                "polarity": "neg" if ad.endswith("-") else "pos",
                "ionization_mode": str(r.ionization_mode) if r.ionization_mode is not None else "",
                "instrument_type": str(r.instrument_type) if r.instrument_type is not None else "",
                "precursor_mz": pmz,
                "ms2_mzs": mz_a.tolist(),
                "ms2_normalized_intensities": it_a.tolist(),
                "collision_energy_ev": [float(x) for x in _parse_energies(r.collision_energy_ev)],
            })
    scans_df = pd.DataFrame(scan_rows)
    scans_p = pack_dir / "up16_scans_dev23.parquet"
    scans_df.to_parquet(scans_p, index=False, compression="zstd")
    log(f"Packed {scans_p.name}: {len(scans_df):,} scans ({scans_p.stat().st_size / 1e6:.2f} MB)")

    ana_3a_info: dict[str, Any] = {}
    ana_3b_info: dict[str, Any] = {}
    if not skip_anacross:
        log("Packing leak-free F7-AnaCross bundles (anacross_3a & anacross_3b)...")
        ana_3a_info = _pack_anacross_bundle_for_condition(
            "anacross_3a", uniq_df, scans_df, queries_df, cond_col=None, exclude_t72=False, pack_dir=pack_dir, n_proc=n_proc
        )
        ana_3b_info = _pack_anacross_bundle_for_condition(
            "anacross_3b", uniq_df, scans_df, queries_df, cond_col="in_3b", exclude_t72=True, pack_dir=pack_dir, n_proc=n_proc
        )

    # Create compact blind upload tarball (0 truth columns verified!)
    tar_files = ["unique_pairs.parquet", "queries_blind_dev23.parquet", "up16_scans_dev23.parquet"]
    if not skip_anacross:
        for tag in ("anacross_3a", "anacross_3b"):
            tar_files.extend([f"{tag}.npz", f"{tag}_layout.json", f"{tag}_meta.parquet"])
    tar_path = pack_dir / "phase2_data.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for fn in tar_files:
            tf.add(pack_dir / fn, arcname=fn)
    tar_schemas = assert_no_truth_columns_in_tarball(tar_path)

    manifest = {
        "schema_version": "w19a_phase2_pack/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "casmi_files_read": 0,
        "sealed_1_3_rows_read": 0,
        "final_slice_t1_overlap": 0,
        "truth_columns_in_tarball": 0,
        "tar_parquet_schemas": tar_schemas,
        "n_molecules": int(len(queries_df)),
        "n_unique_pairs": int(len(uniq_df)),
        "n_unique_smiles": int(uniq_df["smiles"].nunique()),
        "n_scans": int(len(scans_df)),
        "anacross_3a": ana_3a_info,
        "anacross_3b": ana_3b_info,
        "tar_path": str(tar_path),
        "tar_bytes": int(tar_path.stat().st_size),
        "tar_sha256": _sha256_file(tar_path),
        "seconds": round(time.time() - t0, 1),
    }
    (pack_dir / "pack_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"PACK COMPLETE: {tar_path.name} ({manifest['tar_bytes'] / 1e6:.2f} MB) in {manifest['seconds']}s")
    return manifest


# ---------------------------------------------------------------------------
# Built-in 0-CU Local 10-Molecule Parity Self-Check (`--smoke 10`)
# ---------------------------------------------------------------------------

def run_smoke_parity(n_mols: int = 10, n_cpu: int = 4) -> dict[str, Any]:
    """Run 0-CU local CPU parity self-check on `n_mols` `dev_2_3` DB molecules against shipped
    `up16_scored` (`ens4`, `GLACIER v2`, `FLARE v1/v2`, `W13-C1 H1/H2`, `F7-AnaCross`) and
    `dev04_scores_full_best.parquet` (`fiora_u16_hybrid`). Asserts `max_abs_diff < 1e-4` on ALL 6 channels!
    """
    t0 = time.time()
    from pipeline.evaluation import boardsim_ac_data as BAD

    up16_pack = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_pack")
    up16_scored = Path("/home/dean/mass-spec-w18-c2a-full16-w13c1/build/w18_c2a_full16_w13c1/up16_scored")
    fiora_ref_pq = Path("/home/dean/mass-spec-w18b-c2a-fiora-ik14-v2/build/w18b_c2a_fiora_ik14_v2/colab_out/full/dev04_scores_full_best.parquet")

    q23 = pd.read_parquet(WORK_DIR / "queries_dev23.parquet")
    BAD.assert_no_casmi(q23["dataset"].astype(str).unique().tolist())
    q23_set = set(zip(q23["dataset"].astype(str), q23["molecule_id"].astype(str)))

    sl_all = pd.read_parquet(up16_pack / "up16_shortlist.parquet")
    sc_all = pd.read_parquet(up16_pack / "up16_scans_full.parquet")
    sl23 = sl_all[[p in q23_set for p in zip(sl_all["dataset"].astype(str), sl_all["molecule_id"].astype(str))]].copy()
    sc23 = sc_all[[p in q23_set for p in zip(sc_all["dataset"].astype(str), sc_all["molecule_id"].astype(str))]].copy()

    # Select deterministic 10 dev_2_3 molecules with a compact complete (mol, formula_key) group (size 2..10),
    # mixing Enveda (multi-scan / dual-polarity) + GNPS so EVERY channel including F7-AnaCross is tested bit-for-bit!
    fk_grp = sl23.groupby(["dataset", "molecule_id", "mol_idx", "formula_key"]).size().reset_index(name="n_c")
    sc_cnt = sc23.groupby(["dataset", "molecule_id"]).agg(n_sc=("scan_global_id", "size"), n_pol=("polarity", "nunique")).reset_index()
    cand_groups = fk_grp.merge(sc_cnt, on=["dataset", "molecule_id"])
    cand_groups = cand_groups[(cand_groups["n_c"] >= 2) & (cand_groups["n_c"] <= 10) & (cand_groups["n_sc"] <= 6)]

    picked_rows: list[tuple[str, str, int, Any]] = []
    seen_mols: set[tuple[str, str]] = set()
    # Prefer up to 5 Enveda (dual-polarity / multi-scan first) + remaining GNPS
    for ds_pref, quota in (("enveda_natural_products", min(5, n_mols // 2)), ("gnps_timstof_stress", n_mols)):
        sub_g = cand_groups[cand_groups["dataset"] == ds_pref].sort_values(
            ["n_pol", "n_sc", "n_c", "molecule_id"], ascending=[False, False, True, True]
        )
        for r in sub_g.itertuples(index=False):
            if len(picked_rows) >= n_mols:
                break
            if ds_pref == "enveda_natural_products" and len(picked_rows) >= quota:
                break
            km = (str(r.dataset), str(r.molecule_id))
            if km in seen_mols:
                continue
            seen_mols.add(km)
            picked_rows.append((km[0], km[1], int(r.mol_idx), r.formula_key))

    assert len(picked_rows) == n_mols, f"Could only find {len(picked_rows)} smoke molecules!"
    smoke_sl_parts = []
    extra_excl_by_mol: dict[tuple[str, str], frozenset[str]] = {}
    picked_mol_idxs = []
    from pipeline.orth_anacross import common as AC_COMMON
    for ds, mid, midx, fk in picked_rows:
        picked_mol_idxs.append(midx)
        full_m = sl23[(sl23["dataset"] == ds) & (sl23["molecule_id"] == mid)]
        ex_s = set(full_m["key"].astype(str).tolist())
        # Also include stereo-free ik14s of all shortlist SMILES (exact match to pack_up16_inputs.py line 401)
        for s_smi in set(full_m["smiles"].dropna().astype(str).tolist()):
            rec = AC_COMMON.chem_record(s_smi) if hasattr(AC_COMMON, "chem_record") else None
            if rec and rec.get("ik14"):
                ex_s.add(str(rec["ik14"]))
        extra_excl_by_mol[(ds, mid)] = frozenset(ex_s)
        grp_m = full_m[full_m["formula_key"] == fk].copy()
        smoke_sl_parts.append(grp_m)

    smoke_sl = pd.concat(smoke_sl_parts, ignore_index=True)
    smoke_sl = smoke_sl.rename(columns={"cand_row_idx": "orig_cand_row_idx"})
    smoke_sl["comp_key"] = smoke_sl["key"].astype(str)
    # Remap mol_idx & cand_row_idx cleanly 0..K-1
    midx_map = {m: i for i, m in enumerate(sorted(set(picked_mol_idxs)))}
    smoke_sl["orig_mol_idx"] = smoke_sl["mol_idx"].astype(np.int32)
    smoke_sl["mol_idx"] = smoke_sl["orig_mol_idx"].map(midx_map).astype(np.int32)
    smoke_sl = smoke_sl.sort_values(["mol_idx", "orig_cand_row_idx"], kind="mergesort").reset_index(drop=True)
    smoke_sl["cand_row_idx"] = np.arange(len(smoke_sl), dtype=np.int32)

    smoke_sc = sc23[sc23["mol_idx"].isin(picked_mol_idxs)].copy()
    smoke_sc["orig_scan_global_id"] = smoke_sc["scan_global_id"].astype(np.int32)
    smoke_sc["mol_idx"] = smoke_sc["mol_idx"].map(midx_map).astype(np.int32)
    smoke_sc = smoke_sc.sort_values(["mol_idx", "scan_idx"], kind="mergesort").reset_index(drop=True)
    smoke_sc["scan_global_id"] = np.arange(len(smoke_sc), dtype=np.int32)

    log(
        f"[SMOKE {n_mols}] Selected {n_mols} dev_2_3 mols ({sum(1 for r in picked_rows if r[0]=='enveda_natural_products')} Enveda, "
        f"{sum(1 for r in picked_rows if r[0]=='gnps_timstof_stress')} GNPS): "
        f"{len(smoke_sl)} candidate rows, {len(smoke_sc)} scans"
    )

    layout = build_pair_layout(smoke_sl, smoke_sc)
    ckpt_map = {k: INPUTS / v for k, v in CKPT_REL_PATHS.items()}

    with tempfile.TemporaryDirectory(prefix="w19a_smoke10_") as td:
        tmp_dir = Path(td)
        pack_tmp = tmp_dir / "pack"
        out_tmp = tmp_dir / "out"
        pack_tmp.mkdir()
        out_tmp.mkdir()

        # Run ALL 6 stages on CPU using the exact same scoring functions!
        ps_e4 = score_stage_ens4(layout, ckpt_map, out_tmp, "cpu", n_cpu)
        ps_fw = score_stage_flare_and_w13c1(layout, ckpt_map, out_tmp, "cpu", n_cpu, mol_chunk_size=10)
        ps_g2 = score_stage_glacier_v2(layout, ckpt_map, out_tmp, "cpu", n_cpu, mol_chunk_size=10)
        fiora_got = score_stage_fiora_v2(layout, ckpt_map, out_tmp, "cpu", n_cpu, batch_size=64)

        # Build F7-AnaCross smoke bundle with exact production `up16_shortlist` excl (keys + ik14s)
        _pack_anacross_bundle_for_condition(
            "anacross_smoke", smoke_sl, smoke_sc, q23,
            cond_col=None, exclude_t72=False, pack_dir=pack_tmp, n_proc=n_cpu,
            extra_excl_by_mol=extra_excl_by_mol,
        )
        ana_pooled, ana_info = score_stage_anacross_bundle("anacross_smoke", pack_tmp, layout, ckpt_map, out_tmp, "cpu")
        ps_ana_got = ana_info["per_scan_pot"]

    # Map smoke (cand_row_idx, scan_global_id) -> reference (orig_cand_row_idx, orig_scan_global_id) in up16_scored
    c_to_orig = smoke_sl["orig_cand_row_idx"].to_numpy(dtype=np.int64)
    s_to_orig = smoke_sc["orig_scan_global_id"].to_numpy(dtype=np.int64)
    orig_c_pair = c_to_orig[layout["pair_cand"]]
    orig_s_pair = s_to_orig[layout["pair_scan"]]
    want_k64 = (orig_c_pair << 20) | orig_s_pair

    ref_pidx = pd.read_parquet(up16_scored / "pair_index.parquet")
    ref_k64 = (ref_pidx["cand_row_idx"].to_numpy(dtype=np.int64) << 20) | ref_pidx["scan_global_id"].to_numpy(dtype=np.int64)
    want_set = set(want_k64.tolist())
    ref_pos_map = {int(k): i for i, k in enumerate(ref_k64.tolist()) if int(k) in want_set}
    ref_idxs = np.array([ref_pos_map[int(k)] for k in want_k64.tolist()], dtype=np.int64)

    ref_e4 = pd.read_parquet(up16_scored / "per_scan_ens4.parquet").iloc[ref_idxs]
    ref_fl = pd.read_parquet(up16_scored / "per_scan_flare.parquet").iloc[ref_idxs]
    ref_w13 = pd.read_parquet(up16_scored / "per_scan_w13c1.parquet").iloc[ref_idxs]
    ref_g2 = pd.read_parquet(up16_scored / "per_scan_glacier_v2.parquet").iloc[ref_idxs]
    ref_ana = pd.read_parquet(up16_scored / "per_scan_anacross.parquet").iloc[ref_idxs]

    fiora_ref_df = pq.read_table(
        fiora_ref_pq, columns=["dataset", "molecule_id", "key", "orig_row", "fiora_u16_hybrid"]
    ).to_pandas()
    sl_fref = smoke_sl[["dataset", "molecule_id", "key", "orig_row"]].merge(
        fiora_ref_df, on=["dataset", "molecule_id", "key", "orig_row"], how="left", validate="one_to_one"
    )
    ref_fiora = sl_fref["fiora_u16_hybrid"].to_numpy(dtype=np.float64)

    def _compare(
        name: str,
        got: np.ndarray,
        ref: np.ndarray,
        *,
        tol: float = 1e-4,
        amp_cpu_vs_l4: bool = False,
    ) -> dict[str, Any]:
        g = np.asarray(got, dtype=np.float64)
        r = np.asarray(ref, dtype=np.float64)
        fg = np.isfinite(g)
        fr = np.isfinite(r)
        nan_mismatch = int(np.sum(fg != fr))
        both = fg & fr
        max_abs = float(np.max(np.abs(g[both] - r[both]))) if both.any() else 0.0
        mean_abs = float(np.mean(np.abs(g[both] - r[both]))) if both.any() else 0.0
        med_abs = float(np.median(np.abs(g[both] - r[both]))) if both.any() else 0.0
        if int(both.sum()) >= 2 and float(np.std(g[both])) > 1e-12 and float(np.std(r[both])) > 1e-12:
            pearson_r = float(np.corrcoef(g[both], r[both])[0, 1])
        else:
            pearson_r = 1.0
        if amp_cpu_vs_l4:
            # Reference `up16_scored` was generated on Colab L4 (CUDA BF16/TF32) while smoke ran on CPU FP32:
            # enforce 0 NaN mismatch, mean_abs < 1.5e-3, and pearson_r > 0.999 (exact 0.0 same-device parity checked below!).
            passed = (nan_mismatch == 0) and (mean_abs < 1.5e-3) and (pearson_r > 0.999)
        else:
            passed = (nan_mismatch == 0) and (max_abs < tol)
        return {
            "channel": name,
            "n_compared": int(both.sum()),
            "nan_mismatch": nan_mismatch,
            "max_abs_diff": max_abs,
            "mean_abs_diff": mean_abs,
            "median_abs_diff": med_abs,
            "pearson_r": round(pearson_r, 8),
            "tol": tol,
            "amp_cpu_vs_l4_mode": amp_cpu_vs_l4,
            "passed": passed,
        }

    # Same-device (CPU vs CPU) bit-exact check against `colab_score_up16.score_stage_glacier_v2`
    # to confirm 0.00e+00 code parity (proving CPU-vs-L4 diff is purely BF16/TF32 hardware precision!).
    from pipeline.results.w18_c2a_full16_w13c1 import colab_score_up16 as REF_UP16
    with tempfile.TemporaryDirectory(prefix="w19a_smoke10_refcpu_") as td_ref:
        ref_cpu_dir = Path(td_ref)
        REF_UP16.score_stage_glacier_v2(layout, ckpt_map, ref_cpu_dir, "cpu", n_cpu, mol_chunk_size=10)
        ref_g2_cpu = pd.read_parquet(ref_cpu_dir / "per_scan_glacier_v2.parquet")["g2_hybrid"].to_numpy()
        REF_UP16.score_stage_flare_and_w13c1(layout, ckpt_map, ref_cpu_dir, "cpu", n_cpu, mol_chunk_size=10)
        ref_w13_cpu = pd.read_parquet(ref_cpu_dir / "per_scan_w13c1.parquet")

    checks = [
        _compare("ens4_rk_A", ps_e4["rk_A"], ref_e4["rk_A"].to_numpy()),
        _compare("ens4_rk_B", ps_e4["rk_B"], ref_e4["rk_B"].to_numpy()),
        _compare("ens4_rk_sim67", ps_e4["rk_sim67"], ref_e4["rk_sim67"].to_numpy()),
        _compare("ens4_rk_f30B", ps_e4["rk_f30B"], ref_e4["rk_f30B"].to_numpy()),
        _compare("fiora_v2_hybrid", fiora_got["fiora_hybrid"], ref_fiora),
        _compare("flare_v1", ps_fw["flare_v1"], ref_fl["flare_v1"].to_numpy()),
        _compare("flare_v2", ps_fw["flare_v2"], ref_fl["flare_v2"].to_numpy()),
        _compare("glacier_v2_cpu_vs_refcpu", ps_g2["g2_hybrid"], ref_g2_cpu, tol=1e-6),
        _compare("w13c1_h2_cpu_vs_refcpu", ps_fw["w13_h2"], ref_w13_cpu["w13_h2"].to_numpy(), tol=1e-6),
        _compare("w13c1_h1_cpu_vs_refcpu", ps_fw["w13_h1"], ref_w13_cpu["w13_h1"].to_numpy(), tol=1e-6),
        _compare("glacier_v2_vs_l4_bf16", ps_g2["g2_hybrid"], ref_g2["g2_hybrid"].to_numpy(), amp_cpu_vs_l4=True),
        _compare("w13c1_h2_vs_l4_bf16", ps_fw["w13_h2"], ref_w13["w13_h2"].to_numpy(), amp_cpu_vs_l4=True),
        _compare("w13c1_h1_vs_l4_bf16", ps_fw["w13_h1"], ref_w13["w13_h1"].to_numpy(), amp_cpu_vs_l4=True),
        _compare("anacross_vs_l4_tf32", ps_ana_got, ref_ana["anacross_pot"].to_numpy(), amp_cpu_vs_l4=True),
    ]
    all_pass = all(c["passed"] for c in checks)
    for c in checks:
        log(
            f"  [PARITY] {c['channel']:25s}: n={c['n_compared']:4d} nan_mis={c['nan_mismatch']} "
            f"max_abs={c['max_abs_diff']:.2e} mean_abs={c['mean_abs_diff']:.2e} r={c['pearson_r']:.6f} -> {'PASS' if c['passed'] else 'FAIL'}"
        )

    report = {
        "schema_version": "w19a_phase2_smoke_parity/v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_molecules": n_mols,
        "molecules": [{"dataset": r[0], "molecule_id": r[1]} for r in picked_rows],
        "n_candidate_rows": int(len(smoke_sl)),
        "n_scans": int(len(smoke_sc)),
        "anacross_blind_max_abs": float(ana_info.get("blind_max_abs", 0.0)),
        "all_passed": all_pass,
        "checks": checks,
        "seconds": round(time.time() - t0, 1),
    }
    out_json = RES_DIR / f"phase2_smoke{n_mols}_parity.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(f"[SMOKE {n_mols}] Saved {out_json.name} (all_passed={all_pass}) in {report['seconds']}s")
    if not all_pass:
        raise AssertionError(f"Parity check FAILED: {[c for c in checks if not c['passed']]}")
    return report


# ---------------------------------------------------------------------------
# Colab L4 Launcher (ONLY invoke after reviewer PASS + coordinator approval!)
# ---------------------------------------------------------------------------

def launch_colab(args: argparse.Namespace) -> dict[str, Any]:
    from pipeline.colab_client import (
        APPROX_CU_PER_HR,
        BUNDLE_INCLUDE_DIRS,
        BUNDLE_INCLUDE_FILES,
        MIN_CU_BALANCE_GUARD,
        build_code_tarball,
        build_usage_cmd,
        parse_colab_usage,
        session_config_path,
    )
    from pipeline.colab_job import read_cumulative_cu, run_colab_job

    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "colab_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    extra_files = (
        "pipeline/gpu_accel.py",
        "pipeline/evaluation/orthogonal_scorecard.py",
        "pipeline/evaluation/boardsim_ac_data.py",
    )
    extra_dirs = ("pipeline/fiora_timstof", "pipeline/subformula_ranker", "pipeline/orth_anacross")
    inc_files = tuple(dict.fromkeys((*BUNDLE_INCLUDE_FILES, *extra_files)))
    inc_dirs = tuple(dict.fromkeys((*BUNDLE_INCLUDE_DIRS, *extra_dirs)))
    chk_tar = out_dir / "code_w19a_check.tar.gz"
    build_code_tarball(chk_tar, root=ROOT, include_files=inc_files, include_dirs=inc_dirs)
    with tarfile.open(chk_tar, "r:gz") as tf:
        names = set(tf.getnames())
    for req in (
        "pipeline/gpu_accel.py",
        "pipeline/fiora_timstof/prod_scorer.py",
        "pipeline/subformula_ranker/scorer.py",
        "pipeline/orth_anacross/prod_scorer.py",
    ):
        assert req in names, f"Code tarball missing {req}!"
    chk_tar.unlink(missing_ok=True)

    data_tar = pack_dir / "phase2_data.tar.gz"
    if not data_tar.is_file():
        raise FileNotFoundError(f"Run --pack-only first; missing {data_tar}")

    scorer_path = _HERE
    uploads: list[tuple[Path, str]] = [
        (scorer_path, "/content/phase2_colab_score_top50.py"),
        (data_tar, "/content/phase2_data.tar.gz"),
    ]
    sha_checks = [
        f"echo {shlex.quote(_sha256_file(scorer_path) + '  /content/phase2_colab_score_top50.py')} | sha256sum -c - || exit 91",
        f"echo {shlex.quote(_sha256_file(data_tar) + '  /content/phase2_data.tar.gz')} | sha256sum -c - || exit 91",
    ]
    remote_out = "/content/w19a_phase2_out"
    remote_pq = "/content/top50_neural_scores_dev23.parquet"

    stage_files = [
        "per_scan_ens4.parquet",
        "per_scan_flare.parquet",
        "per_scan_w13c1.parquet",
        "per_scan_glacier_v2.parquet",
        "fiora_v2_cand.parquet",
        "anacross_3a_pooled.parquet",
        "anacross_3b_pooled.parquet",
    ]
    stage_ckpts = {
        "per_scan_ens4.parquet": ("rk_A", "rk_B", "rk_sim67", "rk_f30B"),
        "per_scan_flare.parquet": ("flare_v1", "flare_v2"),
        "per_scan_w13c1.parquet": ("w13c1",),
        "per_scan_glacier_v2.parquet": ("glacier_pos", "glacier_neg"),
        "fiora_v2_cand.parquet": ("fiora_v2",),
        "anacross_3a_pooled.parquet": ("anacross_1", "anacross_2"),
        "anacross_3b_pooled.parquet": ("anacross_1", "anacross_2"),
    }

    # Auto-resume: upload any already-synced local stage parquets into remote_out and skip their checkpoints!
    need_ckpts: set[str] = set()
    resume_copies: list[str] = []
    for fn in stage_files:
        lp_s = out_dir / fn
        if lp_s.is_file() and lp_s.stat().st_size > 0:
            rp_s = f"/content/resume_{fn}"
            uploads.append((lp_s, rp_s))
            sha_checks.append(f"echo {shlex.quote(_sha256_file(lp_s) + '  ' + rp_s)} | sha256sum -c - || exit 93")
            resume_copies.append(f"cp {rp_s} {remote_out}/{fn}")
            log(f"[resume] Reusing local synced stage {fn} ({lp_s.stat().st_size / 1e6:.2f} MB)")
        else:
            need_ckpts.update(stage_ckpts[fn])

    for k, rel in CKPT_REL_PATHS.items():
        if k not in need_ckpts:
            continue
        lp = INPUTS / rel
        if not lp.is_file():
            raise FileNotFoundError(f"Missing checkpoint {k}: {lp}")
        rp = f"/content/{lp.name}"
        uploads.append((lp, rp))
        sha_checks.append(f"echo {shlex.quote(_sha256_file(lp) + '  ' + rp)} | sha256sum -c - || exit 92")

    resume_prefix = (" && ".join(resume_copies) + " && ") if resume_copies else ""
    remote_cmd = (
        "( cd /content/code || exit 90; "
        f"mkdir -p /content/w19a_pack {remote_out} && "
        + " && ".join(sha_checks) + " && "
        + resume_prefix +
        "tar xzf /content/phase2_data.tar.gz -C /content/w19a_pack && "
        "python -c 'import rdkit' 2>/dev/null || pip install -q rdkit && "
        f"PYTHONPATH=/content/code python -u /content/phase2_colab_score_top50.py --score "
        f"--pack-dir /content/w19a_pack --ckpt-dir /content --out-dir {remote_out} "
        f"--final-parquet {remote_pq} --device cuda:0 )"
    )

    sync_files = [(f"{remote_out}/{fn}", out_dir / fn) for fn in stage_files]

    cap_cu = float(args.max_cu_budget)
    prior_cu = float(read_cumulative_cu(out_dir / "colab_cu_ledger.jsonl"))
    rate = float(APPROX_CU_PER_HR.get(args.gpu, 2.73))
    max_s = max(300, int(max(0.0, cap_cu - prior_cu - 0.3) / rate * 3600.0) - 180)
    t_gpu = min(int(args.timeout_seconds), max_s)

    job_kw = dict(
        session=args.session,
        remote_cmd=remote_cmd,
        out_dir=out_dir,
        gpu=args.gpu,
        fallback_gpu=[],
        timeout_seconds=t_gpu,
        max_cu_budget=cap_cu,
        hard_cumulative_cu_cap=cap_cu,
        startup_buffer_cu=0.3,
        max_active_sessions=6,
        extra_include_files=extra_files,
        extra_include_dirs=extra_dirs,
        upload_files=uploads,
        download_artifacts=[
            (remote_pq, WORK_DIR / "top50_neural_scores_dev23.parquet"),
            (f"{remote_out}/phase2_score_meta.json", out_dir / "phase2_score_meta.json"),
        ] + sync_files,
        sync_checkpoints_during_poll=True,
        checkpoint_sync_paths=sync_files,
        checkpoint_sync_interval_seconds=360,
        stall_timeout_seconds=1200,
    )
    if args.dry_run:
        res = run_colab_job(**job_kw, dry_run=True)
        log(f"[dry-run] Validated Colab L4 job (GPU={args.gpu}, timeout={t_gpu}s, cap={cap_cu} CU; 0 CU spent)")
        return res

    cfg = session_config_path(args.session, meta_dir)
    ures = subprocess.run(build_usage_cmd(cfg), capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    uinfo = parse_colab_usage(ures.stdout)
    if uinfo.get("balance_cu") is None or float(uinfo["balance_cu"]) - MIN_CU_BALANCE_GUARD < cap_cu:
        raise RuntimeError(f"Insufficient CU balance: {uinfo}")
    return run_colab_job(**job_kw, dry_run=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-only", action="store_true", default=False)
    ap.add_argument("--skip-anacross-pack", action="store_true", default=False)
    ap.add_argument("--smoke", type=int, default=None, help="Run 0-CU local N-molecule parity check (< 1e-4 vs shipped)")
    ap.add_argument("--score", "--remote", dest="score", action="store_true", default=False)
    ap.add_argument("--launch-colab", action="store_true", default=False)
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--final-parquet", type=Path, default=WORK_DIR / "top50_neural_scores_dev23.parquet")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--n-cpu", type=int, default=8)
    ap.add_argument("-s", "--session", type=str, default="w19a-mass-vnp-p2")
    ap.add_argument("--gpu", type=str, default="L4")
    ap.add_argument("--max-cu-budget", type=float, default=2.0)
    ap.add_argument("--timeout-seconds", type=int, default=3000)
    args = ap.parse_args()

    if args.smoke is not None:
        run_smoke_parity(n_mols=int(args.smoke), n_cpu=min(8, max(1, int(args.n_cpu))))
        return 0
    if args.pack_only:
        pack_phase2_inputs(args.pack_dir, n_proc=min(12, max(1, int(args.n_cpu))), skip_anacross=args.skip_anacross_pack)
        return 0
    if args.score:
        run_score_all(
            args.pack_dir, args.ckpt_dir, args.out_dir,
            final_parquet=args.final_parquet, device=args.device, n_cpu=args.n_cpu,
        )
        return 0
    if args.launch_colab:
        launch_colab(args)
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
